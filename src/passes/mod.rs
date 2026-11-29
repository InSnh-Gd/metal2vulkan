//! Retained-SPIR-V transformation pipeline. The native emitter (`native/`, with its primary
//! structured-control-flow planning in `native/cfg/`) produces crate-owned Logical GLSL450 SPIR-V.
//! These passes then close both the Vulkan interface and residual AIR semantics. They:
//!   1. turn entry parameters into Vulkan interface variables by their AIR role
//!      (varying -> Input@Location, texture -> UniformConstant image, sampler -> UniformConstant
//!      sampler, buffer -> StorageBuffer Block@set/binding);
//!   2. turn the entry's return value into Output variable(s) @Location (MRT = struct split);
//!   3. lower the residual `air.*` OpFunctionCalls (sample -> OpImageSample*, math -> GLSL.std.450,
//!      dfdx/dfdy -> OpDPdx/OpDPdy, discard -> OpKill, ...);
//!   4. normalize typed access and Workgroup memory; and
//!   5. synthesize OpEntryPoint + OpExecutionMode, close capabilities, and remove dead declarations.
//!
//! Everything operates on the crate-owned module representation (`crate::spirv_module::Module`),
//! whose instructions, operands, functions, and blocks are crate-owned nodes.

use crate::meta::{
    AirScalar, AirType, FragMeta, FragRole, KernMeta, KernRole, VertMeta, VertOutRole, VertRole,
};
use crate::reflect::{
    RuntimeSamplerState, RuntimeStorageImageState, StaticSamplerState,
    SAMPLER_ARGUMENT_COUNT_USIZE, TEXTURE_ARGUMENT_COUNT_USIZE,
    THREADGROUP_BUFFER_ARGUMENT_COUNT_USIZE,
};
use crate::spirv_module::{is_block_terminator, Block, Function, Instruction, Module, Operand};
use spirv::{
    BuiltIn, Decoration, Dim, FunctionControl, ImageFormat, MemorySemantics, Op, Scope,
    StorageClass, Word,
};
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    Vertex,
    Fragment,
    /// Metal compute kernel (`!air.kernel`). GLCompute entry, LocalSize (64,1,1) default, compute
    /// thread/grid builtins -> Vulkan builtins or local-size constants, `air.buffer` -> SSBO.
    Kernel,
    /// Metal 3 object shader (`!air.object`). TaskEXT entry (`SPV_EXT_mesh_shader`),
    /// `TaskPayloadWorkgroupEXT` payload, `OpEmitMeshTasksEXT`.
    Object,
    /// Metal 3 mesh shader (`!air.mesh`). MeshEXT entry (`SPV_EXT_mesh_shader`),
    /// `OpSetMeshOutputsEXT`, vertex + `PerPrimitiveEXT` outputs and primitive indices.
    Mesh,
}

/// Backend strategy for an existing fragment LOD-query extension whose runtime image/sampler
/// selection can diverge within a quad.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QueryLodReplay {
    /// Preserve the one-pair query only when its operands and control flow are provably uniform.
    #[default]
    UniformOnly,
    /// Replay four quad-broadcast descriptor-index tuples. Requires the backend to expose
    /// `VK_SUBGROUP_FEATURE_QUAD_BIT` for fragment execution with subgroup size at least four.
    QuadBroadcast,
    /// Replay a uniform bounded descriptor-tuple enumeration. This is the fallback for a backend
    /// without fragment quad subgroup operations.
    DescriptorEnumeration,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransformOptions {
    /// Complete descriptor-set and binding layout for this independently translated stage.
    pub descriptor_layout: crate::reflect::DescriptorLayout,
    pub kernel_local_size: [u32; 3],
    /// Explicit kernel dispatch contract. `None` selects dynamic exact-thread region decomposition
    /// with its payload at offset zero. `Workgroups` explicitly asserts that every dispatched
    /// workgroup is complete.
    pub kernel_dispatch: Option<crate::reflect::KernelDispatch>,
    /// AIR `air.compile.denorms_disable` requests flush-to-zero behavior for floating-point
    /// denormals. Vulkan exposes this only through optional float-controls features, so the native
    /// path records the request but does not emit a portability-breaking execution mode.
    pub denorm_flush_to_zero_f32: bool,
    /// Raster sample count selected by the graphics pipeline. AIR can query this through
    /// `air.get_num_samples.i32`, while Vulkan has no shader instruction for the same pipeline
    /// state. Supply the exact pipeline value when translating such a module; leaving it `None`
    /// keeps unknown state honest and makes the intrinsic fail visibly.
    pub raster_sample_count: Option<u32>,
    /// Pipeline sampler state by Metal `[[sampler(n)]]` index. AIR does not carry dynamically bound
    /// sampler state, but pixel-coordinate samplers require operation-aware shader specialization
    /// to remain legal in Vulkan. Unspecified slots retain ordinary runtime sampling.
    pub runtime_sampler_states: [Option<RuntimeSamplerState>; SAMPLER_ARGUMENT_COUNT_USIZE],
    /// Select the ABI 8 normalized sampler-coordinate contract.
    ///
    /// Dynamic direct samplers read one runtime flag word from the translator-owned SSBO at
    /// [`crate::reflect::SAMPLER_COORDINATE_FLAGS_BINDING`]. Static pixel-coordinate samplers are
    /// converted to normalized coordinates at compile time. GPU argument tables advance to ABI 8.
    /// The default keeps the legacy unnormalized-coordinate lowering so existing library users
    /// preserve their prior SPIR-V.
    pub normalized_sampler_coordinates: bool,
    pub query_lod_replay: QueryLodReplay,
    /// Runtime surface format and host features by top-level Metal `[[texture(n)]]` index or
    /// reflected synthetic embedded-texture index. Only storage-image bindings consume these
    /// entries; sampled textures retain their AIR-derived image type.
    pub runtime_storage_image_states:
        [Option<RuntimeStorageImageState>; TEXTURE_ARGUMENT_COUNT_USIZE],
    /// Vertex amplification count the render pass encodes, which AIR reads back through
    /// `[[amplification_id]]` and `[[amplification_count]]`.
    ///
    /// Metal's own default is 1 and only `setVertexAmplificationCount:viewMappings:` raises it, so
    /// 1 here is the API's default rather than an assumption about unknown state. At 1 the
    /// amplification id is zero at every vertex by definition, so both roles bind constants and the
    /// module declares no multiview interface. Above 1 the id becomes `BuiltIn ViewIndex`, which is
    /// the same feature under the other name -- but note that an entry which ALSO writes
    /// `[[render_target_array_index]]` then carries `ViewIndex` beside `Layer`, and SPIRV-Cross
    /// renders a second `[[render_target_array_index]]` member for the view index, which Metal
    /// refuses to compile. 27 of 14579 corpus vertex entries do both.
    pub vertex_amplification_count: u32,
    /// Byte length the pipeline allocates for each `[[threadgroup(n)]]` buffer parameter. Metal
    /// sets this at encode time with `setThreadgroupMemoryLength:`, but Vulkan fixes a `Workgroup`
    /// array's length in the module, so it has to be chosen here. Supply the largest length this
    /// pipeline will ever bind; a slot left `None` keeps whichever length the
    /// module was built with -- the fixed-size array the stage-input pass builds, or native
    /// emission's 2048-word raw array -- which silently truncates a longer binding.
    pub threadgroup_memory_lengths: [Option<u32>; THREADGROUP_BUFFER_ARGUMENT_COUNT_USIZE],
    /// Lower Metal `air.intersect.*` calls and acceleration structures to hardware
    /// `SPV_KHR_ray_query` (`OpTypeAccelerationStructureKHR`, `OpTypeRayQueryKHR`,
    /// `OpRayQuery*KHR`) instead of the legacy software StorageBuffer shadow.
    pub hardware_ray_query: bool,
    /// Lower Metal 3 Object+Mesh pipelines for GFX-ring emulation when the Vulkan device exposes
    /// `meshShader=true && taskShader=false`:
    /// - `Stage::Object` emits `GLCompute` reading grid params (set 0, binding 673), writing
    ///   payload words to SSBO (set 0, binding 674), and writing `VkDrawMeshTasksIndirectCommandEXT`
    ///   to SSBO (set 0, binding 675).
    /// - `Stage::Mesh` with a payload emits `MeshEXT` with `DrawParameters` + `BuiltIn DrawIndex`
    ///   reading its payload from set 0 bindings 673/674 instead of `TaskPayloadWorkgroupEXT`.
    pub emulated_mesh_payload: bool,
    /// Enable GPU lookup of per-primitive `primitiveDataBuffer` pointers for hardware ray queries
    /// (`intersector`, `intersection_query`, and `[[intersection]]` callbacks) via set-0 binding 676.
    pub rt_primitive_data: bool,
    /// Enable Metal 3.1 curve geometry analytic solver & `curve_parameter` lowering (`GARNETX_CAP_RT_CURVES`).
    pub rt_curves: bool,
    /// Enable Metal 3 primitive/instance motion blur lowering (`GARNETX_CAP_RT_MOTION_BLUR`).
    pub rt_motion: bool,
    /// Preserve native 64-bit integer arithmetic (`OpIAdd`/`OpISub`/`OpIMul` on `OpTypeInt 64`)
    /// instead of expanding scalar 64-bit ops into 32-bit/16-bit halves (`GARNETX_CAP_NATIVE_INT64`).
    pub native_int64: bool,
}

impl Default for TransformOptions {
    fn default() -> Self {
        Self {
            descriptor_layout: crate::reflect::DescriptorLayout::default(),
            kernel_local_size: [64, 1, 1],
            kernel_dispatch: None,
            denorm_flush_to_zero_f32: false,
            raster_sample_count: None,
            vertex_amplification_count: 1,
            runtime_sampler_states: [None; SAMPLER_ARGUMENT_COUNT_USIZE],
            normalized_sampler_coordinates: false,
            query_lod_replay: QueryLodReplay::UniformOnly,
            runtime_storage_image_states: [None; TEXTURE_ARGUMENT_COUNT_USIZE],
            threadgroup_memory_lengths: [None; THREADGROUP_BUFFER_ARGUMENT_COUNT_USIZE],
            hardware_ray_query: false,
            emulated_mesh_payload: false,
            rt_primitive_data: false,
            rt_curves: false,
            rt_motion: false,
            native_int64: false,
        }
    }
}

impl TransformOptions {
    /// Enable hardware `SPV_KHR_ray_query` lowering for `air.intersect.*` and acceleration structures.
    pub fn with_hardware_ray_query(mut self) -> Self {
        self.hardware_ray_query = true;
        self
    }

    /// Enable GFX-ring emulated Object+Mesh payload mode (bindings 673/674/675).
    pub fn with_emulated_mesh_payload(mut self) -> Self {
        self.emulated_mesh_payload = true;
        self
    }

    /// Enable RT `primitiveDataBuffer` GPU lookup via binding 676 (`GARNETX_CAP_RT_PRIMITIVE_DATA`).
    pub fn with_rt_primitive_data(mut self) -> Self {
        self.rt_primitive_data = true;
        self
    }

    /// Enable Metal 3.1 curve geometry lowering (`GARNETX_CAP_RT_CURVES`).
    pub fn with_rt_curves(mut self) -> Self {
        self.rt_curves = true;
        self
    }

    /// Enable Metal 3 primitive/instance motion blur lowering (`GARNETX_CAP_RT_MOTION_BLUR`).
    pub fn with_rt_motion(mut self) -> Self {
        self.rt_motion = true;
        self
    }

    /// Preserve native 64-bit integer arithmetic (`GARNETX_CAP_NATIVE_INT64`).
    pub fn with_native_int64(mut self) -> Self {
        self.native_int64 = true;
        self
    }

    /// Select the ABI 8 normalized sampler-coordinate contract described on the field.
    pub fn with_normalized_sampler_coordinates(mut self) -> Self {
        self.normalized_sampler_coordinates = true;
        self
    }

    /// Select how an indirect fragment LOD query handles a dynamically selected descriptor pair.
    pub fn with_query_lod_replay(mut self, replay: QueryLodReplay) -> Self {
        self.query_lod_replay = replay;
        self
    }

    /// Select the complete kernel dispatch/grid contract. Push-constant offsets are validated before
    /// translation mutates the module.
    pub fn with_kernel_dispatch(
        mut self,
        dispatch: crate::reflect::KernelDispatch,
    ) -> Result<Self, String> {
        dispatch.validate()?;
        self.kernel_dispatch = Some(dispatch);
        Ok(self)
    }

    pub fn with_descriptor_layout(
        mut self,
        layout: crate::reflect::DescriptorLayout,
    ) -> Result<Self, crate::reflect::DescriptorLayoutError> {
        layout.validate()?;
        self.descriptor_layout = layout;
        Ok(self)
    }

    /// Specialize one dynamically bound Metal sampler. Indices outside the Metal sampler argument
    /// table and malformed numeric state fail before translation mutates the module.
    pub fn with_runtime_sampler(
        mut self,
        metal_index: u32,
        state: RuntimeSamplerState,
    ) -> Result<Self, String> {
        state.validate()?;
        let slot = usize::try_from(metal_index)
            .ok()
            .filter(|slot| *slot < SAMPLER_ARGUMENT_COUNT_USIZE)
            .ok_or_else(|| {
                format!(
                    "Metal sampler index {metal_index} exceeds runtime specialization range 0..{}",
                    SAMPLER_ARGUMENT_COUNT_USIZE
                )
            })?;
        self.runtime_sampler_states[slot] = Some(state);
        Ok(self)
    }

    pub(crate) fn validate_runtime_samplers(self) -> Result<(), String> {
        for (index, state) in self.runtime_sampler_states.iter().copied().enumerate() {
            if let Some(state) = state {
                state
                    .validate()
                    .map_err(|error| format!("runtime sampler {index}: {error}"))?;
            }
        }
        Ok(())
    }

    /// Specialize one dynamically bound Metal storage texture. Use the Metal texture index for a
    /// top-level binding, or the reflected synthetic `metal_index` for an embedded argument-buffer
    /// texture. The runtime format and host feature facts are validated before translation mutates
    /// the module.
    pub fn with_runtime_storage_image(
        mut self,
        metal_index: u32,
        state: RuntimeStorageImageState,
    ) -> Result<Self, String> {
        state.validate()?;
        let slot = usize::try_from(metal_index)
            .ok()
            .filter(|slot| *slot < TEXTURE_ARGUMENT_COUNT_USIZE)
            .ok_or_else(|| {
                format!(
                    "storage-image resource index {metal_index} exceeds runtime specialization range 0..{}",
                    TEXTURE_ARGUMENT_COUNT_USIZE
                )
            })?;
        self.runtime_storage_image_states[slot] = Some(state);
        Ok(self)
    }

    /// Fix the byte length one `[[threadgroup(n)]]` buffer parameter is bound with, so its
    /// `Workgroup` array holds exactly that many bytes instead of the default element count.
    /// Indices outside the Metal threadgroup argument table fail before translation mutates the
    /// module; a length of zero is refused, because SPIR-V has no zero-length array and an empty
    /// binding is a caller mistake rather than a shape to emit.
    pub fn with_threadgroup_memory_length(
        mut self,
        metal_index: u32,
        length: u32,
    ) -> Result<Self, String> {
        let slot = usize::try_from(metal_index)
            .ok()
            .filter(|slot| *slot < THREADGROUP_BUFFER_ARGUMENT_COUNT_USIZE)
            .ok_or_else(|| {
                format!(
                    "Metal threadgroup buffer index {metal_index} exceeds the threadgroup argument range 0..{}",
                    THREADGROUP_BUFFER_ARGUMENT_COUNT_USIZE
                )
            })?;
        if length == 0 {
            return Err(format!(
                "threadgroup buffer {metal_index} was given a zero byte length"
            ));
        }
        self.threadgroup_memory_lengths[slot] = Some(length);
        Ok(self)
    }

    pub(crate) fn validate_runtime_storage_images(self) -> Result<(), String> {
        for (index, state) in self
            .runtime_storage_image_states
            .iter()
            .copied()
            .enumerate()
        {
            if let Some(state) = state {
                state
                    .validate()
                    .map_err(|error| format!("runtime storage image {index}: {error}"))?;
            }
        }
        Ok(())
    }
}

pub(crate) fn validate_kernel_dispatch_options(
    stage: Stage,
    options: TransformOptions,
) -> Result<(), String> {
    if !matches!(stage, Stage::Kernel | Stage::Object | Stage::Mesh) {
        return Ok(());
    }
    if options.kernel_local_size.contains(&0) {
        return Err("kernel LocalSize dimensions must be non-zero".to_string());
    }
    Ok(())
}

/// The sampled component type of a texture (the `OpTypeImage` "Sampled Type"). Metal integer
/// textures (`air.read_texture_2d.u.v4i32` / `.s.v4i32`) must produce an int-typed image so the
/// OpImageFetch result is `v4uint`/`v4int` and matches the AIR result struct member — a float image
/// (the common case) would emit `v4float` and fail spirv-val on the struct construct.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum ImageComp {
    Float,
    Uint,
    Sint,
}

/// Coordinate domain attached to one sampler SSA value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::passes) enum SamplerCoordinateSource {
    Normalized,
    Pixel,
    /// Load word `n` from the stage-local ABI 8 flag SSBO.
    RuntimeWord(u32),
    /// A precomputed boolean where true selects pixel coordinates.
    RuntimeFlag(Word),
}

/// Image type facts attached to a runtime descriptor selected from a GPU argument table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::passes) struct SampledDescriptorShape {
    pub dim: Dim,
    pub arrayed: bool,
    pub depth: bool,
    pub comp: ImageComp,
    pub storage: bool,
    pub multisampled: bool,
}

/// The table coordinate and image type attached to a loaded image or sampler value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::passes) struct SampledDescriptorAccess {
    pub category: u32,
    /// Index in the category's ordinary token list.
    pub token_index: Word,
    /// Index used to load the descriptor; comparison samplers add the token count.
    pub physical_index: Word,
    pub shape: Option<SampledDescriptorShape>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RuntimeStorageImageUse {
    Read,
    Write,
    Atomic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FragmentImageblockFormat {
    image_format: ImageFormat,
    component: ImageComp,
    bits: u32,
    lanes: u32,
}

fn fragment_imageblock_format(type_name: &str) -> Option<FragmentImageblockFormat> {
    let (image_format, component, bits, lanes) = match type_name {
        "half" => (ImageFormat::R16f, ImageComp::Float, 16, 1),
        "half4" => (ImageFormat::Rgba16f, ImageComp::Float, 16, 4),
        "uchar4" => (ImageFormat::Rgba8ui, ImageComp::Uint, 8, 4),
        "ushort" => (ImageFormat::R16ui, ImageComp::Uint, 16, 1),
        _ => return None,
    };
    Some(FragmentImageblockFormat {
        image_format,
        component,
        bits,
        lanes,
    })
}

/// Typed cache key for the singleton types the finalize pass synthesizes (cleanup-plan S4). Each has
/// at most one instance per module and carries its own scan predicate in `finalize.rs`, so keying the
/// memo by this enum replaces the former ad-hoc `"fnvoid"`/`"uchar"`/`"ushort"` string keys.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::passes) enum SingletonType {
    /// `OpTypeFunction` returning void with no parameters (`void ()`).
    FnVoid,
    /// `OpTypeInt 8 0` (unsigned char).
    Int8,
    /// `OpTypeInt 16 0` (unsigned short).
    Int16,
}

/// How an image descriptor is consumed. `UniformTexel` and `StorageTexel` are kept distinct from
/// sampled/storage images because `Dim::Buffer` has no multisample or depth form and Vulkan gives
/// buffer views a different descriptor compatibility class.
///
/// The bit values are the ABI-9 wire encoding; do not renumber them independently of the native
/// decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub(in crate::passes) enum ImageAccess {
    Sampled = 0,
    Storage = 1,
    UniformTexel = 2,
    StorageTexel = 3,
}

impl ImageAccess {
    const fn from_bits(bits: u32) -> Option<Self> {
        match bits {
            0 => Some(Self::Sampled),
            1 => Some(Self::Storage),
            2 => Some(Self::UniformTexel),
            3 => Some(Self::StorageTexel),
            _ => None,
        }
    }

    const fn is_texel(self) -> bool {
        matches!(self, Self::UniformTexel | Self::StorageTexel)
    }

    const fn spirv_sampled(self) -> u32 {
        match self {
            Self::Sampled | Self::UniformTexel => 1,
            Self::Storage | Self::StorageTexel => 2,
        }
    }
}

/// The complete structural identity of an image as far as null placeholders and descriptor
/// compatibility are concerned.
///
/// `access` is not derivable from `dim`: a 2D image may be sampled or storage, and a buffer image
/// may be uniform-texel or storage-texel. `Dim::Buffer` therefore still needs its access bit in the
/// canonical ABI-9 shape word.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::passes) struct ImageShape {
    pub(in crate::passes) dim: Dim,
    pub(in crate::passes) arrayed: bool,
    pub(in crate::passes) depth: bool,
    pub(in crate::passes) comp: ImageComp,
    pub(in crate::passes) multisampled: bool,
    pub(in crate::passes) access: ImageAccess,
}

/// Typed cache key for the synthesized array type + numeric constants the lowering passes memoize
/// (cleanup-plan C3): replaces the former prefix-namespaced string keys (`arr_…`, `ci_…`, `cf_…`,
/// `ch_…`) with a structural enum. Each builder keeps its exact scan / no-scan behavior — this only
/// changes the key representation, not when an instance is minted vs reused — so it is byte-neutral.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::passes) enum SynthCacheKey {
    /// `OpTypeArray <elem> <len-const>` (keyed by element type + the length `OpConstant` id).
    Array { elem: Word, len_const: Word },
    /// `OpConstant <int_ty> <value>` synthesized by `const_int_of` (reuses an existing match).
    ConstInt { int_ty: Word, value: i64 },
    /// `OpConstant <float> <bits>` synthesized by `const_float`, keyed by the f32 bit pattern.
    ConstFloat { bits: u32 },
    /// `OpConstant <half> <bits>` synthesized by `const_half`, keyed by the binary16 bit pattern.
    ConstHalf { bits: u16 },
    /// `OpTypeInt <bits> <signed>` synthesized by `conversions::integer_type` (reuses an existing
    /// match).
    IntType { bits: u32, signed: bool },
    /// `OpTypeVector <elem> <lanes>` synthesized by `conversions::vector_type`.
    VecType { elem: Word, lanes: u32 },
    /// The singleton `SubgroupLocalInvocationId` builtin Input variable (`matrix_shuffle`).
    SubgroupLocalInvocationIdInputVar,
}

/// The entry body AIR-call lowering is walking, and its block dominance.
///
/// A lowering that substitutes an SSA value it found elsewhere in the body for an operand it could
/// not resolve in place owes a dominance proof: the substitute has to dominate the call it is
/// standing in for, or the module it produces references a definition that does not reach the use.
/// Computed once per [`air_calls::lower_air_calls`] run -- that pass rewrites instruction lists
/// inside blocks and adds none, so the block graph it measures does not move under it.
struct AirCallBody {
    /// Index into `Ctx::module.functions` of the entry function being lowered.
    function: usize,
    /// Dominance over that function's positional block order.
    dominance: spirv_cfg::BlockDominance,
}

/// All state needed while rewriting; the module owns result-id allocation.
struct Ctx {
    module: Module,
    emit_sidecar: crate::emit_sidecar::EmitSidecar,
    /// The AIR stage currently being lowered. Sampling rules differ by execution model: GLCompute
    /// cannot use implicit-LOD sampling unless derivative-group execution modes are present.
    stage: Stage,
    /// id of the GLSL.std.450 ext-inst import, created lazily.
    glsl_ext: Option<Word>,
    /// interface variable ids to list on OpEntryPoint (Input/Output for <=1.3; everything for 1.4+).
    interface: Vec<Word>,
    /// new type/constant/variable instructions to append to types_global_values.
    new_globals: Vec<Instruction>,
    /// memoized synthesized array-type + numeric-constant ids, keyed structurally by
    /// [`SynthCacheKey`]. `ty_array` mints fresh on a miss (an array type is keyed by its length
    /// CONSTANT id, which the scan cannot reconstruct); the three numeric-constant builders
    /// (`const_int_of`, `const_float`, `const_half`) now all delegate to `get_or_create`, so a
    /// constant the native emitter already declared is reused rather than declared a second time.
    synth_cache: HashMap<SynthCacheKey, Word>,
    /// Singleton finalize-synthesized types, memoized by their typed identity rather than a string key
    /// (cleanup-plan S4): the `void ()` function type, and the `i8`/`i16` scalar int types. Each carries
    /// its own module scan predicate (a `void ()` OpTypeFunction; an OpTypeInt of the given width) so it
    /// reuses an existing matching type before minting one; at most one of each exists per module.
    singleton_types: HashMap<SingletonType, Word>,
    /// Memoized `get_or_create` results keyed structurally by the exact `(op, result_type, operands)`
    /// tuple, replacing the hand-written textual keys the ~23 `ty_*`/`const_*` builders used to pass
    /// (refactor S11). Memoization-only: `get_or_create` still linear-scans `types_global_values` +
    /// `new_globals` on a cache miss, so the returned id (and thus output bytes) is unchanged; the
    /// structural key merely unifies builders that previously used distinct strings for the same type.
    struct_cache: HashMap<(Op, Option<Word>, Vec<Operand>), Word>,
    /// Selected-function result types indexed for a pass that performs repeated structural value
    /// queries. The index is installed only while that pass runs and misses fall through to the
    /// module, so lazily synthesized globals retain their ordinary lookup behavior.
    phase_value_types: Option<HashMap<Word, Word>>,
    /// Compact positions for type definitions during the module-wide memory phase. Lookups verify
    /// the result id at the recorded position, so an insertion that shifts either vector safely
    /// falls back to the ordinary search.
    phase_type_positions: Option<HashMap<Word, (bool, usize)>>,
    /// loaded-image id -> (Dim, arrayed), so the sample lowering builds the matching sampled-image
    /// type + coordinate shape.
    image_dims: HashMap<Word, (Dim, bool)>,
    /// loaded-image id -> sampled component type (default Float), so integer textures fetch/sample
    /// into a matching int vector.
    image_comp: HashMap<Word, ImageComp>,
    /// loaded-image ids whose AIR texture type is multisampled (`texture*_ms`), so reads use an MS
    /// image type and pass a Sample image operand instead of treating the sample id as a mip LOD.
    image_multisampled: HashSet<Word>,
    /// loaded-image ids that are STORAGE images (`OpTypeImage Sampled=2` with an explicit ImageFormat),
    /// the write-texture binding. `air.write_texture_*` lowers to `OpImageWrite` only on these.
    image_storage: HashSet<Word>,
    /// texture-array descriptor variable id -> (element `OpTypeImage` id, (Dim, arrayed), comp, MS). Set
    /// by the interface `ParamBinding::ImageArray` binding for runtime-indexed texture-handle arrays.
    /// `materialize_texture_array_loads` reads it to turn each `OpLoad` of a handle from a
    /// dynamically-indexed array element into `OpAccessChain %arrayvar %idx` + `OpLoad %image`.
    image_array_vars: HashMap<Word, (Word, (Dim, bool), ImageComp, bool)>,
    /// Direct sampler-array root variable -> (base Metal sampler index, per-slot sampler variables).
    sampler_array_vars: HashMap<Word, (u32, Vec<Word>)>,
    /// StorageBuffer descriptor variables introduced for AIR buffer parameters. Retained until the
    /// memory phase has consumed every source-shaped access so resource construction can omit only
    /// dead pointer projections rooted at an exact bound buffer.
    bound_buffer_vars: HashSet<Word>,
    /// loaded-image ids synthesized by `air.get_null_texture_*()`.
    null_image_values: HashSet<Word>,
    /// Typed shape and nullness facts carried through copies, memory aliases, aggregates,
    /// selects, and phis. The legacy image_* maps above remain mirrored for existing lowerings.
    image_facts: HashMap<Word, ImageFacts>,
    /// Field-wise evidence gathered from stable AIR intrinsic families. It is merged before
    /// `image_facts` is finalized so a `get_null_texture_2d` does not permanently claim Float /
    /// Sampled before a later integer or storage use supplies the stronger fact.
    image_shape_evidence: HashMap<Word, ImageShapeEvidence>,
    /// Facts for an image stored at a path inside a non-image aggregate value.
    image_field_facts: HashMap<(Word, Vec<u32>), ImageFacts>,
    /// Shape evidence at an aggregate field path. Kept separate until all field-wise AIR evidence
    /// has been joined and can be materialized into a complete `ImageShape`.
    image_field_shape_evidence: HashMap<(Word, Vec<u32>), ImageShapeEvidence>,
    /// Materialized `bool` value for an image's null predicate. A phi-select expression must be
    /// materialized where its SSA inputs are available; a consumer in a later block cannot rebuild it
    /// by scanning backwards.
    materialized_null_predicates: HashMap<Word, Word>,
    /// Sorted stage-local ABI9 registry; native metadata supplies merged per-access ordinals.
    null_shape_registry: NullShapeRegistry,
    /// composite type ids already given explicit Offset/ArrayStride layout (dedup; a type decorated
    /// twice is a validation error).
    laid_out: HashSet<Word>,
    /// Struct type ids reconstructed from `air.struct_type_info`, with their exact AIR member offsets.
    air_struct_offsets: HashMap<Word, Vec<u32>>,
    air_data_layout: Option<crate::layout::AirDataLayout>,
    descriptor_layout: crate::reflect::DescriptorLayout,
    /// GLCompute LocalSize and the value exposed to AIR `[[threads_per_threadgroup]]`.
    kernel_local_size: [u32; 3],
    /// Per-dimension constants used by the execution mode and shader-visible local-size values.
    /// Exact-thread dispatches use specialization constants; whole-workgroup dispatches use
    /// ordinary constants.
    kernel_local_size_ids: Option<[Word; 3]>,
    kernel_workgroup_size_id: Option<Word>,
    /// Shared source for AIR grid builtins and exact boundary-region decomposition.
    kernel_dispatch: crate::reflect::KernelDispatch,
    /// Exact graphics-pipeline sample count used to lower `air.get_num_samples.i32`.
    raster_sample_count: Option<u32>,
    /// Vertex amplification count the render pass encodes (see
    /// [`TransformOptions::vertex_amplification_count`]).
    vertex_amplification_count: u32,
    runtime_sampler_states: [Option<RuntimeSamplerState>; SAMPLER_ARGUMENT_COUNT_USIZE],
    /// Select the ABI 8 normalized-coordinate backend.
    normalized_sampler_coordinates: bool,
    query_lod_replay: QueryLodReplay,
    argument_table_version: u32,
    runtime_storage_image_states: [Option<RuntimeStorageImageState>; TEXTURE_ARGUMENT_COUNT_USIZE],
    /// Byte length the pipeline allocates per `[[threadgroup(n)]]` buffer, sizing its `Workgroup`
    /// array (see [`TransformOptions::threadgroup_memory_lengths`]).
    threadgroup_memory_lengths: [Option<u32>; THREADGROUP_BUFFER_ARGUMENT_COUNT_USIZE],
    /// Storage-image variable/load ids carrying caller-provided runtime format state.
    runtime_storage_image_values: HashMap<Word, (u32, RuntimeStorageImageState)>,
    /// Metal texture indices whose storage-image binding consumed its specialization entry.
    applied_runtime_storage_image_indices: HashSet<u32>,
    /// lazily-created default sampler variable id, for `air.get_read_sampler()` (a sampler-less
    /// `texture.read` still passes a sampler operand AIR-side; we synthesize one valid sampler).
    default_sampler_var: Option<Word>,
    /// Result ids of `air.get_read_sampler()` calls in the entry body, collected before AIR-call
    /// lowering rewrites them. These are the only pointer-shaped sampler operands whose state the
    /// translator may replace with its own default: AIR itself declares no state for them. Every
    /// other pointer-shaped sampler operand carries a state the shader chose, so substituting the
    /// default would silently sample with the wrong filter/address mode
    /// (see [`air_calls::images::gather::valid_sampler_value`]).
    read_sampler_values: HashSet<Word>,
    /// The body AIR-call lowering is walking, set for the whole of
    /// [`air_calls::lower_air_calls`] and unset outside it. See [`AirCallBody`].
    air_call_body: Option<AirCallBody>,
    /// Positional index of the block whose calls are being lowered. Meaningful only while
    /// `air_call_body` is set.
    air_call_block: usize,
    /// Resource handles the stage's argument buffers declare inside a nested `air.struct_type_info`
    /// member, which the embedded-argument walk does not surface (see
    /// `meta::embedded::unsurfaced_embedded_resources`). While this is non-empty a texture operand
    /// the resource binding could not recover may be a declared resource rather than an absent one,
    /// so the "absent resource samples zero" fold has to refuse instead of answering.
    unsurfaced_embedded_resources: Vec<String>,
    /// The Private placeholder variables standing in for texture arguments the variant this module
    /// describes declares no slot for.
    ///
    /// Metal reads zero through such a resource and stores nowhere, and this translator has a
    /// contract for exactly that (`lower_null_texture_result`, `lower_absent_texture_write`). But
    /// the placeholder is the SAME shape as the one an unmodeled pointer parameter gets, so without
    /// this set "the module's only same-shaped image" is an equally good explanation and the
    /// recovery in `recovered_image_for_private_operand` takes it -- reading and writing a texture
    /// the shader never named. Recording the variable at the one point that knows which argument it
    /// stands for is what keeps the two apart.
    pub(in crate::passes) variant_absent_texture_values: HashSet<Word>,
    /// Descriptor variables the translator invented to give an AIR value a legal SPIR-V type, with
    /// no Metal argument behind them, mapped to the binding each was decorated with. Retracted when
    /// unconsumed (see [`stage_input::drop_unconsumed_placeholder_descriptor_loads`]); the ones that
    /// survive are reported to reflection, since no Metal argument would otherwise describe them.
    placeholder_descriptor_vars: HashMap<Word, u32>,
    /// Loaded sampler value ids with an exact static or pipeline-provided state.
    sampler_states: HashMap<Word, StaticSamplerState>,
    /// Sampler values whose coordinate domain is known independently of the complete sampler state.
    sampler_coordinate_sources: HashMap<Word, SamplerCoordinateSource>,
    /// Loaded image/sampler values whose descriptor was selected from a GPU argument table.
    sampled_descriptor_accesses: HashMap<Word, SampledDescriptorAccess>,
    /// Lazily-created ABI 8 stage-local sampler coordinate-flag SSBO.
    sampler_coordinate_flags_var: Option<Word>,
    /// Direct loads of runtime sampler bindings that were given pipeline state.
    specialized_runtime_sampler_values: HashSet<Word>,
    /// Sampler-typed aliases whose incoming values do not share one exact state. A sampling
    /// operation cannot soundly specialize one of these values without cloning the operation per
    /// incoming state, so it must fail visibly instead of falling back to native sampling.
    ambiguous_sampler_states: HashSet<Word>,
    /// Descriptor variables keyed by the complete null-image shape.
    null_arrays: HashMap<ImageShape, Word>,
    /// Unique constant ids relocated to final global registry positions after liveness.
    null_index_fixups: HashMap<Word, ImageShape>,
    /// `(render-target attachment, AIR imageblock data rate)` -> storage-image variable/type/format.
    /// The image is 2D-arrayed; the AIR color/sample index selects its array layer.
    implicit_imageblock_vars: HashMap<(u32, u32), (Word, Word, ImageFormat)>,
    /// Custom fragment-imageblock master member -> storage-image variable/type. Unlike implicit
    /// attachment imageblocks these slots are selected by master-field ordinal.
    fragment_imageblock_vars: HashMap<u32, (Word, Word)>,
    /// The custom fragment imageblock contract requires ordered per-pixel access.
    uses_fragment_imageblock: bool,
    /// Fragment resource `[[raster_order_group(n)]]` also requires ordered per-pixel access.
    uses_raster_order_groups: bool,
    fragment_imageblock_coord_var: Option<Word>,
    /// Fragment output rewrite created a `BuiltIn FragDepth` Output variable.
    writes_frag_depth: bool,
    /// Undecorated `{ u32, texel_ty }` struct types cached for `OpImageSparse*` instructions.
    sparse_result_types: HashMap<Word, Word>,
    /// `TaskPayloadWorkgroupEXT` (or `Workgroup` when `emulated_mesh_payload`) variable for `Stage::Object` / `Stage::Mesh`.
    pub(in crate::passes) task_payload_var: Option<Word>,
    /// Declared/inferred byte size of `task_payload_var`, when present.
    pub(in crate::passes) task_payload_byte_size: Option<u32>,
    /// Workgroup `[3 x uint]` variable holding `set_threadgroups_per_grid` in `Stage::Object`.
    pub(in crate::passes) task_mesh_grid_var: Option<Word>,
    /// Whether hardware `SPV_KHR_ray_query` lowering is enabled.
    pub(in crate::passes) hardware_ray_query: bool,
    /// Whether GFX-ring emulated Object+Mesh payload mode (bindings 673/674/675) is enabled.
    pub(in crate::passes) emulated_mesh_payload: bool,
    /// Whether native 64-bit integer arithmetic is preserved (`GARNETX_CAP_NATIVE_INT64`).
    pub(in crate::passes) native_int64: bool,
}

impl Ctx {
    #[cfg(test)]
    fn new(module: Module) -> Self {
        Self::with_options(module, Stage::Kernel, TransformOptions::default())
    }

    #[cfg(test)]
    fn with_options(module: Module, stage: Stage, options: TransformOptions) -> Self {
        Self::with_options_and_sidecar(
            module,
            crate::emit_sidecar::EmitSidecar::default(),
            stage,
            options,
        )
    }

    fn with_options_and_sidecar(
        module: Module,
        emit_sidecar: crate::emit_sidecar::EmitSidecar,
        stage: Stage,
        options: TransformOptions,
    ) -> Self {
        let mut module = module;
        module.sync_id_bound_from_instructions();
        let air_struct_offsets = emit_sidecar.air_struct_offsets.clone();
        let air_data_layout = emit_sidecar.air_data_layout.clone();
        Ctx {
            module,
            emit_sidecar,
            stage,
            glsl_ext: None,
            interface: vec![],
            new_globals: vec![],
            synth_cache: HashMap::new(),
            singleton_types: HashMap::new(),
            struct_cache: HashMap::new(),
            phase_value_types: None,
            phase_type_positions: None,
            image_dims: HashMap::new(),
            image_comp: HashMap::new(),
            image_multisampled: HashSet::new(),
            image_storage: HashSet::new(),
            image_array_vars: HashMap::new(),
            sampler_array_vars: HashMap::new(),
            bound_buffer_vars: HashSet::new(),
            null_image_values: HashSet::new(),
            image_facts: HashMap::new(),
            image_shape_evidence: HashMap::new(),
            image_field_facts: HashMap::new(),
            image_field_shape_evidence: HashMap::new(),
            materialized_null_predicates: HashMap::new(),
            null_shape_registry: NullShapeRegistry::default(),
            laid_out: HashSet::new(),
            air_struct_offsets,
            air_data_layout,
            descriptor_layout: options.descriptor_layout,
            kernel_local_size: options.kernel_local_size,
            kernel_local_size_ids: None,
            kernel_workgroup_size_id: None,
            kernel_dispatch: if matches!(stage, Stage::Object | Stage::Mesh) {
                crate::reflect::KernelDispatch::Workgroups
            } else {
                options
                    .kernel_dispatch
                    .unwrap_or_else(crate::reflect::KernelDispatch::safe_default)
            },
            raster_sample_count: options.raster_sample_count,
            vertex_amplification_count: options.vertex_amplification_count,
            runtime_sampler_states: options.runtime_sampler_states,
            normalized_sampler_coordinates: options.normalized_sampler_coordinates,
            query_lod_replay: options.query_lod_replay,
            argument_table_version: 9,
            runtime_storage_image_states: options.runtime_storage_image_states,
            threadgroup_memory_lengths: options.threadgroup_memory_lengths,
            runtime_storage_image_values: HashMap::new(),
            applied_runtime_storage_image_indices: HashSet::new(),
            default_sampler_var: None,
            read_sampler_values: HashSet::new(),
            air_call_body: None,
            air_call_block: 0,
            unsurfaced_embedded_resources: Vec::new(),
            variant_absent_texture_values: HashSet::new(),
            sampler_states: HashMap::new(),
            sampler_coordinate_sources: HashMap::new(),
            sampled_descriptor_accesses: HashMap::new(),
            sampler_coordinate_flags_var: None,
            specialized_runtime_sampler_values: HashSet::new(),
            ambiguous_sampler_states: HashSet::new(),
            null_arrays: HashMap::new(),
            null_index_fixups: HashMap::new(),
            placeholder_descriptor_vars: HashMap::new(),
            implicit_imageblock_vars: HashMap::new(),
            fragment_imageblock_vars: HashMap::new(),
            uses_fragment_imageblock: false,
            uses_raster_order_groups: false,
            fragment_imageblock_coord_var: None,
            writes_frag_depth: false,
            sparse_result_types: HashMap::new(),
            task_payload_var: None,
            task_payload_byte_size: None,
            task_mesh_grid_var: None,
            hardware_ray_query: options.hardware_ray_query,
            emulated_mesh_payload: options.emulated_mesh_payload,
            native_int64: options.native_int64,
        }
    }

    /// Return a dedicated undecorated `OpTypeStruct %uint %texel_ty` for `OpImageSparse*`.
    pub(in crate::passes) fn ty_sparse_result(&mut self, texel_ty: Word) -> Word {
        if let Some(&id) = self.sparse_result_types.get(&texel_ty) {
            return id;
        }
        let uint_ty = self.ty_uint();
        let id = self.module.fresh_id();
        self.new_globals.push(Instruction::new(
            Op::TypeStruct,
            None,
            Some(id),
            vec![Operand::IdRef(uint_ty), Operand::IdRef(texel_ty)],
        ));
        self.sparse_result_types.insert(texel_ty, id);
        id
    }

    pub(in crate::passes) fn needs_pixel_interlock(&self) -> bool {
        self.uses_fragment_imageblock || self.uses_raster_order_groups
    }

    fn add_capability(&mut self, capability: spirv::Capability) {
        if matches!(
            capability,
            spirv::Capability::ShaderNonUniform
                | spirv::Capability::RuntimeDescriptorArray
                | spirv::Capability::InputAttachmentArrayDynamicIndexing
                | spirv::Capability::UniformTexelBufferArrayDynamicIndexing
                | spirv::Capability::StorageTexelBufferArrayDynamicIndexing
                | spirv::Capability::UniformBufferArrayNonUniformIndexing
                | spirv::Capability::SampledImageArrayNonUniformIndexing
                | spirv::Capability::StorageBufferArrayNonUniformIndexing
                | spirv::Capability::StorageImageArrayNonUniformIndexing
                | spirv::Capability::InputAttachmentArrayNonUniformIndexing
                | spirv::Capability::UniformTexelBufferArrayNonUniformIndexing
                | spirv::Capability::StorageTexelBufferArrayNonUniformIndexing
        ) {
            let ext = Operand::LiteralString("SPV_EXT_descriptor_indexing".into());
            if !self
                .module
                .extensions
                .iter()
                .any(|inst| inst.operands.first() == Some(&ext))
            {
                self.module
                    .extensions
                    .push(Instruction::new(Op::Extension, None, None, vec![ext]));
            }
        }
        if self.module.capabilities.iter().any(|instruction| {
            instruction.operands.first() == Some(&Operand::Capability(capability))
        }) {
            return;
        }
        self.module.capabilities.push(Instruction::new(
            Op::Capability,
            None,
            None,
            vec![Operand::Capability(capability)],
        ));
    }

    fn specialize_storage_image_format(
        &mut self,
        metal_index: u32,
        air_format: ImageFormat,
        component: ImageComp,
    ) -> Result<(ImageFormat, Option<RuntimeStorageImageState>), String> {
        let Some(state) = usize::try_from(metal_index)
            .ok()
            .and_then(|index| self.runtime_storage_image_states.get(index))
            .copied()
            .flatten()
        else {
            return Ok((air_format, None));
        };
        let air_component = crate::meta::TextureComponent::from_image_comp(component);
        let runtime_component = state.format.component();
        if air_component != runtime_component {
            return Err(format!(
                "runtime storage image {metal_index}: AIR texels are {air_component:?}, but runtime format {:?} is {runtime_component:?}",
                state.format
            ));
        }
        self.applied_runtime_storage_image_indices
            .insert(metal_index);
        let format = state
            .format
            .explicit_format()
            .map(crate::meta::TextureFormat::to_spirv_format)
            .unwrap_or(ImageFormat::Unknown);
        if storage_image_format_needs_extended_capability(format) {
            self.add_capability(spirv::Capability::StorageImageExtendedFormats);
        }
        Ok((format, Some(state)))
    }

    fn register_runtime_storage_image_value(
        &mut self,
        value: Word,
        metal_index: u32,
        state: Option<RuntimeStorageImageState>,
    ) {
        if let Some(state) = state {
            self.runtime_storage_image_values
                .insert(value, (metal_index, state));
        }
    }

    fn require_runtime_storage_image_use(
        &mut self,
        image: Word,
        usage: RuntimeStorageImageUse,
    ) -> Result<(), String> {
        let specializations = self.runtime_storage_image_origins(image);
        if specializations.is_empty() {
            return Ok(());
        }
        let first_format = specializations[0].1.format.explicit_format();
        if specializations
            .iter()
            .any(|(_, state)| state.format.explicit_format() != first_format)
        {
            return Err(
                "differently formatted runtime storage images cannot be selected into one image value"
                    .into(),
            );
        }
        for (metal_index, state) in specializations {
            if usage == RuntimeStorageImageUse::Atomic {
                if !state.format.supports_atomics() {
                    return Err(format!(
                        "runtime storage image {metal_index}: format {:?} cannot implement storage-image atomics",
                        state.format
                    ));
                }
                if !state.capabilities.storage_image_atomic {
                    return Err(format!(
                        "runtime storage image {metal_index}: format {:?} lacks storage-image atomic support",
                        state.format
                    ));
                }
            }
            if state.format.explicit_format().is_some() {
                continue;
            }
            let (supported, capability, operation) = match usage {
                RuntimeStorageImageUse::Read => (
                    state.capabilities.read_without_format,
                    spirv::Capability::StorageImageReadWithoutFormat,
                    "read",
                ),
                RuntimeStorageImageUse::Write => (
                    state.capabilities.write_without_format,
                    spirv::Capability::StorageImageWriteWithoutFormat,
                    "write",
                ),
                RuntimeStorageImageUse::Atomic => {
                    return Err(format!(
                        "runtime storage image {metal_index}: formatless storage-image atomics are unsupported"
                    ));
                }
            };
            if !supported {
                return Err(format!(
                    "runtime storage image {metal_index}: format {:?} requires host {operation}-without-format support",
                    state.format
                ));
            }
            self.add_capability(capability);
        }
        Ok(())
    }

    fn runtime_storage_image_origins(&self, image: Word) -> Vec<(u32, RuntimeStorageImageState)> {
        let mut pending = vec![image];
        let mut visited = HashSet::new();
        let mut origins = Vec::new();
        while let Some(value) = pending.pop() {
            if !visited.insert(value) {
                continue;
            }
            if let Some(origin) = self.runtime_storage_image_values.get(&value).copied() {
                if !origins.contains(&origin) {
                    origins.push(origin);
                }
                continue;
            }
            let Some(instruction) = self
                .module
                .types_global_values
                .iter()
                .chain(self.new_globals.iter())
                .chain(
                    self.module
                        .functions
                        .iter()
                        .flat_map(|function| function.blocks.iter())
                        .flat_map(|block| block.instructions.iter()),
                )
                .find(|instruction| instruction.result_id == Some(value))
            else {
                continue;
            };
            match instruction.class.opcode {
                Op::CopyObject | Op::Load => {
                    if let Some(Operand::IdRef(source)) = instruction.operands.first() {
                        pending.push(*source);
                    }
                }
                Op::Select => {
                    pending.extend(instruction.operands.iter().skip(1).filter_map(|operand| {
                        match operand {
                            Operand::IdRef(source) => Some(*source),
                            _ => None,
                        }
                    }))
                }
                Op::Phi => pending.extend(instruction.operands.iter().enumerate().filter_map(
                    |(index, operand)| match (index % 2, operand) {
                        (0, Operand::IdRef(source)) => Some(*source),
                        _ => None,
                    },
                )),
                _ => {}
            }
        }
        origins.sort_unstable_by_key(|(metal_index, _)| *metal_index);
        origins
    }

    fn validate_runtime_storage_image_bindings(&self) -> Result<(), String> {
        for (metal_index, state) in self
            .runtime_storage_image_states
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(index, state)| Some((u32::try_from(index).ok()?, state?)))
        {
            if !self
                .applied_runtime_storage_image_indices
                .contains(&metal_index)
            {
                return Err(format!(
                    "runtime storage image {metal_index}: no storage-image binding exists for runtime format {:?}",
                    state.format
                ));
            }
        }
        Ok(())
    }
}

fn storage_image_format_needs_extended_capability(format: ImageFormat) -> bool {
    matches!(
        format,
        ImageFormat::Rg32f
            | ImageFormat::Rg16f
            | ImageFormat::R11fG11fB10f
            | ImageFormat::R16f
            | ImageFormat::Rgba16
            | ImageFormat::Rgb10A2
            | ImageFormat::Rg16
            | ImageFormat::Rg8
            | ImageFormat::R16
            | ImageFormat::R8
            | ImageFormat::Rgba16Snorm
            | ImageFormat::Rg16Snorm
            | ImageFormat::Rg8Snorm
            | ImageFormat::R16Snorm
            | ImageFormat::R8Snorm
            | ImageFormat::Rg32i
            | ImageFormat::Rg16i
            | ImageFormat::Rg8i
            | ImageFormat::R16i
            | ImageFormat::R8i
            | ImageFormat::Rgb10a2ui
            | ImageFormat::Rg32ui
            | ImageFormat::Rg16ui
            | ImageFormat::Rg8ui
            | ImageFormat::R16ui
            | ImageFormat::R8ui
    )
}

/// A small helper to build a type/constant instruction and register it in the cache + new_globals.
fn type_inst(op: Op, result: Word, operands: Vec<Operand>) -> Instruction {
    Instruction::new(op, None, Some(result), operands)
}

/// Find the entry function by name (the Vulkan backend does NOT inline helpers, so a module has many
/// functions with bodies; only one is the AIR stage entry). Falls back to the first bodied function.
fn find_entry_index(module: &Module, entry_name: Option<&str>) -> Option<usize> {
    if let Some(name) = entry_name {
        // match via OpName <id> "<name>" -> the function whose def result_id is that id.
        let mut id_for_name = None;
        for inst in &module.debug_names {
            if inst.class.opcode == Op::Name {
                if let (Some(Operand::IdRef(id)), Some(Operand::LiteralString(s))) =
                    (inst.operands.first(), inst.operands.get(1))
                {
                    if s == name {
                        id_for_name = Some(*id);
                    }
                }
            }
        }
        if let Some(id) = id_for_name {
            if let Some(p) = module.functions.iter().position(|f| {
                !f.blocks.is_empty() && f.def.as_ref().and_then(|d| d.result_id) == Some(id)
            }) {
                return Some(p);
            }
        }
    }
    module.functions.iter().position(|f| !f.blocks.is_empty())
}

/// Carry exact sampler state through the sampler-typed SSA joins that can remain after interface
/// binding. A join is usable only when every incoming value has the same known state; mixing a
/// specialized sampler with an unspecialized or differently specialized sampler is recorded as
/// ambiguous and rejected by the image-call lowering.
fn propagate_sampler_state_aliases(ctx: &mut Ctx, entry_idx: usize) {
    let sampler_ty = ctx.ty_sampler();
    let aliases = ctx.module.functions[entry_idx]
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|instruction| {
            if instruction.result_type != Some(sampler_ty) {
                return None;
            }
            let result = instruction.result_id?;
            let sources = match instruction.class.opcode {
                Op::CopyObject => instruction
                    .operands
                    .first()
                    .and_then(|operand| match operand {
                        Operand::IdRef(source) => Some(vec![*source]),
                        _ => None,
                    })
                    .unwrap_or_default(),
                Op::Select => instruction
                    .operands
                    .iter()
                    .skip(1)
                    .filter_map(|operand| match operand {
                        Operand::IdRef(source) => Some(*source),
                        _ => None,
                    })
                    .collect(),
                Op::Phi => instruction
                    .operands
                    .iter()
                    .step_by(2)
                    .filter_map(|operand| match operand {
                        Operand::IdRef(source) => Some(*source),
                        _ => None,
                    })
                    .collect(),
                _ => return None,
            };
            (!sources.is_empty()).then_some((result, sources))
        })
        .collect::<Vec<_>>();
    // Blocks need not be serialized in dominance order. Seed the aliases that directly consume a
    // classified state, then visit their dependents once. This is bounded by the sampler-alias graph
    // rather than a whole-module fixpoint. An unresolved sibling input is conservatively ambiguous,
    // which is the same contract as an unspecialized input at a join.
    let mut dependents = HashMap::<Word, Vec<usize>>::new();
    for (index, (_, sources)) in aliases.iter().enumerate() {
        for source in sources {
            dependents.entry(*source).or_default().push(index);
        }
    }
    let mut queued = vec![false; aliases.len()];
    let mut queue = VecDeque::new();
    for (index, (_, sources)) in aliases.iter().enumerate() {
        if sources.iter().any(|source| {
            ctx.sampler_states.contains_key(source) || ctx.ambiguous_sampler_states.contains(source)
        }) {
            queued[index] = true;
            queue.push_back(index);
        }
    }
    while let Some(index) = queue.pop_front() {
        let (result, sources) = &aliases[index];
        let mut exact = None;
        let mut saw_known = false;
        let mut conflict = false;
        for source in sources {
            if ctx.ambiguous_sampler_states.contains(source) {
                conflict = true;
                saw_known = true;
                continue;
            }
            let Some(state) = ctx.sampler_states.get(source).copied() else {
                conflict = true;
                continue;
            };
            saw_known = true;
            if exact.is_some_and(|existing| existing != state) {
                conflict = true;
            } else {
                exact = Some(state);
            }
        }
        if !saw_known {
            continue;
        }
        if conflict {
            ctx.ambiguous_sampler_states.insert(*result);
        } else if let Some(state) = exact {
            ctx.sampler_states.insert(*result, state);
        }
        for dependent in dependents.get(result).into_iter().flatten() {
            if !queued[*dependent] {
                queued[*dependent] = true;
                queue.push_back(*dependent);
            }
        }
    }

    // Coordinate provenance is independent of the complete sampler state: an unspecialized
    // `[[sampler(n)]]` has no filter/address facts but still has one ABI 8 flag word. Propagate that
    // fact through copies and joins only when every incoming value names the same source.
    for _ in 0..aliases.len() {
        let mut changed = false;
        for (result, sources) in &aliases {
            if ctx.sampler_coordinate_sources.contains_key(result) {
                continue;
            }
            let mut exact = None;
            let mut complete = true;
            let mut conflict = false;
            for source in sources {
                let coordinate =
                    ctx.sampler_coordinate_sources
                        .get(source)
                        .copied()
                        .or_else(|| {
                            ctx.sampler_states.get(source).map(|state| {
                                if state.uses_pixel_coordinates() {
                                    SamplerCoordinateSource::Pixel
                                } else {
                                    SamplerCoordinateSource::Normalized
                                }
                            })
                        });
                let Some(coordinate) = coordinate else {
                    complete = false;
                    continue;
                };
                if exact.is_some_and(|existing| existing != coordinate) {
                    conflict = true;
                } else {
                    exact = Some(coordinate);
                }
            }
            if complete && !conflict {
                if let Some(coordinate) = exact {
                    ctx.sampler_coordinate_sources.insert(*result, coordinate);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

#[cfg(test)]
mod sampler_state_alias_tests {
    use super::*;
    use crate::spirv_module::ModuleHeader;

    #[test]
    fn pass_context_allocator_advances_past_definitions_missing_from_the_header_bound() {
        let mut module = Module::new();
        module.header = Some(ModuleHeader::new(2));
        let mut ctx = Ctx::new(module);
        ctx.new_globals.push(Instruction::new(
            Op::TypePointer,
            None,
            Some(7),
            vec![
                Operand::StorageClass(StorageClass::Workgroup),
                Operand::IdRef(1),
            ],
        ));

        assert_eq!(ctx.ty_sampler(), 8);
        assert_eq!(
            ctx.module.header.as_ref().map(|header| header.bound),
            Some(9)
        );
    }

    #[test]
    fn propagation_follows_alias_sources_in_later_blocks() {
        let mut module = Module::new();
        module
            .types_global_values
            .push(Instruction::new(Op::TypeSampler, None, Some(1), vec![]));
        module.functions.push(Function {
            def: None,
            parameters: vec![],
            blocks: vec![
                Block {
                    label: None,
                    instructions: vec![Instruction::new(
                        Op::CopyObject,
                        Some(1),
                        Some(5),
                        vec![Operand::IdRef(4)],
                    )],
                },
                Block {
                    label: None,
                    instructions: vec![Instruction::new(
                        Op::CopyObject,
                        Some(1),
                        Some(4),
                        vec![Operand::IdRef(3)],
                    )],
                },
            ],
            end: None,
        });
        let state = StaticSamplerState::from_air_words([34901797601020416, 0])
            .expect("decode sampler state");
        let mut ctx = Ctx::new(module);
        ctx.sampler_states.insert(3, state);

        propagate_sampler_state_aliases(&mut ctx, 0);

        assert_eq!(ctx.sampler_states.get(&4), Some(&state));
        assert_eq!(ctx.sampler_states.get(&5), Some(&state));
        assert!(ctx.ambiguous_sampler_states.is_empty());
    }
}

/// Map every existing type id -> its defining instruction (clone), for type inspection.
fn type_defs(module: &Module) -> HashMap<Word, Instruction> {
    let mut m = HashMap::new();
    for inst in &module.types_global_values {
        if let Some(rid) = inst.result_id {
            m.insert(rid, inst.clone());
        }
    }
    m
}

/// The element type of a pointer type id, if it is OpTypePointer.
fn ptr_pointee(defs: &HashMap<Word, Instruction>, ptr: Word) -> Option<Word> {
    let inst = defs.get(&ptr)?;
    if inst.class.opcode == Op::TypePointer {
        if let Operand::IdRef(p) = inst.operands[1] {
            return Some(p);
        }
    }
    None
}

/// The storage class of a pointer type id.
fn ptr_storage(defs: &HashMap<Word, Instruction>, ptr: Word) -> Option<StorageClass> {
    let inst = defs.get(&ptr)?;
    if inst.class.opcode == Op::TypePointer {
        if let Operand::StorageClass(sc) = inst.operands[0] {
            return Some(sc);
        }
    }
    None
}

impl Ctx {
    /// Whether `value`'s definition dominates the AIR call currently being lowered.
    ///
    /// Answers `false` outside AIR-call lowering: with no call site there is nothing a substitution
    /// could be justified against, and an unjustified substitution is exactly what this exists to
    /// refuse. A value with no definition in the entry body is a module-scope declaration, which
    /// dominates every use in it; anything else -- a definition in another function, or none at all
    /// -- does not reach this call and is refused.
    fn dominates_air_call_site(&self, value: Word) -> bool {
        let Some(body) = self.air_call_body.as_ref() else {
            return false;
        };
        let Some(function) = self.module.functions.get(body.function) else {
            return false;
        };
        match function.blocks.iter().position(|block| {
            block
                .instructions
                .iter()
                .any(|inst| inst.result_id == Some(value))
        }) {
            Some(block) => body.dominance.dominates(block, self.air_call_block),
            None => self
                .module
                .types_global_values
                .iter()
                .chain(self.new_globals.iter())
                .any(|inst| inst.result_id == Some(value)),
        }
    }

    /// Get-or-create skeleton shared by the `ty_*`/`const_*` synthesizers (refactor S6/S11): return
    /// the cached id for the structural `(op, result_type, operands)` key; else the id of the first
    /// existing `types_global_values`/`new_globals` instruction with exactly that shape; else allocate
    /// a fresh id, append the instruction, and cache it. `result_type` is `None` for type declarations
    /// (matching `type_inst`) and `Some(ty)` for constants. Because every foldable opcode here is
    /// fixed-arity, full-operand equality reproduces each caller's original per-operand scan predicate
    /// exactly. S11 replaced the caller-supplied textual key with this structural key: it is
    /// memoization-only (the linear scan still decides the returned id), so it is byte-identical while
    /// removing the ~23 hand-maintained key strings and collapsing builders that shared a shape.
    fn get_or_create(&mut self, op: Op, result_type: Option<Word>, operands: Vec<Operand>) -> Word {
        let key = (op, result_type, operands.clone());
        if let Some(&id) = self.struct_cache.get(&key) {
            return id;
        }
        let mut highest_definition = 0;
        let mut existing = None;
        for inst in self
            .module
            .types_global_values
            .iter()
            .chain(self.new_globals.iter())
        {
            highest_definition = highest_definition.max(inst.result_id.unwrap_or(0));
            if inst.class.opcode == op
                && inst.result_type == result_type
                && inst.operands == operands
            {
                if let Some(rid) = inst.result_id {
                    existing.get_or_insert(rid);
                }
            }
        }
        if self.module.id_bound() <= highest_definition {
            self.module
                .set_id_bound(highest_definition.saturating_add(1));
        }
        if let Some(id) = existing {
            self.struct_cache.insert(key, id);
            return id;
        }
        let id = self.module.fresh_id();
        self.new_globals
            .push(Instruction::new(op, result_type, Some(id), operands));
        self.struct_cache.insert(key, id);
        id
    }

    /// Get or create OpTypeFloat 32. (Width matters: a half shader has an `OpTypeFloat 16` that must
    /// not be mistaken for `float`.)
    fn ty_float(&mut self) -> Word {
        self.get_or_create(Op::TypeFloat, None, vec![Operand::LiteralBit32(32)])
    }

    /// Get or create OpTypeBool.
    fn ty_bool(&mut self) -> Word {
        self.get_or_create(Op::TypeBool, None, vec![])
    }

    /// Get or create OpTypeVector bool N.
    fn ty_vec_bool(&mut self, n: u32) -> Word {
        let b = self.ty_bool();
        self.get_or_create(
            Op::TypeVector,
            None,
            vec![Operand::IdRef(b), Operand::LiteralBit32(n)],
        )
    }

    /// Get or create OpTypeVector float N.
    fn ty_vecf(&mut self, n: u32) -> Word {
        let f = self.ty_float();
        self.get_or_create(
            Op::TypeVector,
            None,
            vec![Operand::IdRef(f), Operand::LiteralBit32(n)],
        )
    }

    /// Get or create OpTypeVector half N.
    fn ty_vech(&mut self, n: u32) -> Word {
        let h = self.ty_half();
        self.get_or_create(
            Op::TypeVector,
            None,
            vec![Operand::IdRef(h), Operand::LiteralBit32(n)],
        )
    }

    /// Get or create OpTypeVector unsigned 16-bit int N.
    fn ty_vec_u16(&mut self, n: u32) -> Word {
        let u16_ty = self.ty_int16();
        self.get_or_create(
            Op::TypeVector,
            None,
            vec![Operand::IdRef(u16_ty), Operand::LiteralBit32(n)],
        )
    }

    /// Get or create OpTypePointer <sc> <pointee>.
    fn ty_ptr(&mut self, sc: StorageClass, pointee: Word) -> Word {
        self.get_or_create(
            Op::TypePointer,
            None,
            vec![Operand::StorageClass(sc), Operand::IdRef(pointee)],
        )
    }

    /// Get or create OpTypeArray <elem> <len-const>.
    fn ty_array(&mut self, elem: Word, len: u32) -> Word {
        let len_c = self.const_uint(len);
        let key = SynthCacheKey::Array {
            elem,
            len_const: len_c,
        };
        if let Some(&id) = self.synth_cache.get(&key) {
            return id;
        }
        let id = self.module.fresh_id();
        self.new_globals.push(type_inst(
            Op::TypeArray,
            id,
            vec![Operand::IdRef(elem), Operand::IdRef(len_c)],
        ));
        self.synth_cache.insert(key, id);
        id
    }

    /// Build the SPIR-V type for a reconstructed AIR aggregate (`air.struct_type_info`). Mirrors the
    /// original Metal layout so flattened access-chain indices land correctly: a matrix
    /// `floatCxR` becomes `{ [cols x vec(rows)] }` (the `metal::matrix` wrapper struct), a struct
    /// becomes an `OpTypeStruct` of its members in order.
    fn build_air_type(&mut self, t: &AirType) -> Word {
        match t {
            AirType::Scalar(scalar) => self.ty_air_scalar(*scalar),
            AirType::Vec { scalar, lanes } => self.ty_air_vec(*scalar, *lanes),
            AirType::PackedVec { scalar, lanes } => {
                let elem = self.ty_air_scalar(*scalar);
                self.ty_array(elem, *lanes)
            }
            AirType::Array { elem, len } => {
                let elem_ty = self.build_air_type(elem);
                self.ty_array(elem_ty, *len)
            }
            AirType::Matrix { scalar, cols, rows } => {
                let col = self.ty_air_vec(*scalar, *rows);
                let arr = self.ty_array(col, *cols);
                let st = self.module.fresh_id();
                self.new_globals
                    .push(type_inst(Op::TypeStruct, st, vec![Operand::IdRef(arr)]));
                st
            }
            AirType::Struct(members) => {
                let mtys: Vec<Word> = members.iter().map(|m| self.build_air_type(&m.ty)).collect();
                let st = self.module.fresh_id();
                let offsets: Vec<u32> = members.iter().map(|m| m.offset).collect();
                if offsets.windows(2).all(|w| w[1] > w[0]) {
                    self.air_struct_offsets.insert(st, offsets);
                }
                self.new_globals.push(type_inst(
                    Op::TypeStruct,
                    st,
                    mtys.into_iter().map(Operand::IdRef).collect(),
                ));
                st
            }
            // Size is the only fact; build the storage shape that occupies it.
            AirType::Opaque { size } => {
                self.build_air_type(&crate::meta::storage_air_type_for_size(*size))
            }
        }
    }

    fn ty_air_scalar(&mut self, scalar: AirScalar) -> Word {
        match scalar {
            AirScalar::Float => self.ty_float(),
            AirScalar::Half => self.ty_half(),
            AirScalar::UInt => self.ty_uint(),
            AirScalar::ULong | AirScalar::SLong => self.ty_ulong(),
            AirScalar::UShort | AirScalar::SShort => self.ty_int16(),
            // LLVM integer values are signless. Keep buffer storage leaves as unsigned words so
            // reconstructed `int`/`packed_intN` layouts type-check against emitted loads/stores;
            // signed interpretation is carried by the signed SPIR-V opcodes.
            AirScalar::SInt => self.ty_uint(),
            AirScalar::UChar | AirScalar::Bool => self.ty_int8(),
        }
    }

    fn ty_air_vec(&mut self, scalar: AirScalar, lanes: u32) -> Word {
        match scalar {
            AirScalar::Float => self.ty_vecf(lanes),
            AirScalar::Half => self.ty_vech(lanes),
            AirScalar::UInt => self.ty_vec_uint(lanes),
            AirScalar::ULong | AirScalar::SLong => self.ty_vec_ulong(lanes),
            AirScalar::UShort | AirScalar::SShort => self.ty_vec_u16(lanes),
            AirScalar::SInt => self.ty_vec_uint(lanes),
            AirScalar::UChar | AirScalar::Bool => {
                let elem = self.ty_int8();
                self.ty_array(elem, lanes)
            }
        }
    }

    /// Get or create OpTypeRuntimeArray <elem>. Used to wrap a `device T*` (or a homogeneous struct
    /// emitted as a bare element pointer) as a StorageBuffer Block `{ RuntimeArray<T> }`
    /// so Logical SPIR-V can express `buf[i]`.
    fn ty_runtime_array(&mut self, elem: Word) -> Word {
        self.get_or_create(Op::TypeRuntimeArray, None, vec![Operand::IdRef(elem)])
    }

    /// Get or create OpTypeImage with the given sampled component type, 2D/1D, sampled.
    fn ty_image(&mut self, dim: Dim, arrayed: bool, comp: ImageComp) -> Word {
        self.ty_image_ms(dim, arrayed, comp, false, false)
    }

    fn ty_image_ms(
        &mut self,
        dim: Dim,
        arrayed: bool,
        comp: ImageComp,
        multisampled: bool,
        depth: bool,
    ) -> Word {
        let f = match comp {
            ImageComp::Float => self.ty_float(),
            ImageComp::Uint => self.ty_uint(),
            ImageComp::Sint => self.ty_sint(),
        };
        self.get_or_create(
            Op::TypeImage,
            None,
            vec![
                Operand::IdRef(f),
                Operand::Dim(dim),
                Operand::LiteralBit32(depth as u32),   // Depth
                Operand::LiteralBit32(arrayed as u32), // Arrayed
                Operand::LiteralBit32(multisampled as u32), // MS
                Operand::LiteralBit32(1),              // Sampled: 1 = used with sampler
                Operand::ImageFormat(ImageFormat::Unknown),
            ],
        )
    }

    fn ty_image_shape(&mut self, shape: ImageShape) -> Word {
        shape
            .validate()
            .expect("callers validate image shapes before creating their SPIR-V type");
        let f = match shape.comp {
            ImageComp::Float => self.ty_float(),
            ImageComp::Uint => self.ty_uint(),
            ImageComp::Sint => self.ty_sint(),
        };
        let format = match shape.access {
            ImageAccess::StorageTexel => match shape.comp {
                ImageComp::Float => ImageFormat::R32f,
                ImageComp::Uint => ImageFormat::R32ui,
                ImageComp::Sint => ImageFormat::R32i,
            },
            _ => ImageFormat::Unknown,
        };
        self.get_or_create(
            Op::TypeImage,
            None,
            vec![
                Operand::IdRef(f),
                Operand::Dim(shape.dim),
                Operand::LiteralBit32(shape.depth as u32), // Depth
                Operand::LiteralBit32(shape.arrayed as u32), // Arrayed
                Operand::LiteralBit32(shape.multisampled as u32), // MS
                Operand::LiteralBit32(shape.spirv_sampled()), // Sampled
                Operand::ImageFormat(format),
            ],
        )
    }

    /// Get or create an input-attachment image type (`subpassInput`/`SubpassData`).
    fn ty_input_attachment(&mut self, sampled: Word) -> Word {
        self.get_or_create(
            Op::TypeImage,
            None,
            vec![
                Operand::IdRef(sampled),
                Operand::Dim(Dim::DimSubpassData),
                Operand::LiteralBit32(0), // Depth
                Operand::LiteralBit32(0), // Arrayed
                Operand::LiteralBit32(0), // MS
                Operand::LiteralBit32(2), // Sampled: 2 = read without sampler
                Operand::ImageFormat(ImageFormat::Unknown),
            ],
        )
    }

    /// Get or create a STORAGE `OpTypeImage` (Sampled=2) with an explicit `ImageFormat`, the
    /// write-texture binding. The sampled component type must match the storage image format so
    /// `OpImageWrite` accepts float, uint, or sint texels.
    fn ty_storage_image(
        &mut self,
        dim: Dim,
        arrayed: bool,
        fmt: ImageFormat,
        comp: ImageComp,
    ) -> Word {
        let sampled = match (fmt, comp) {
            (ImageFormat::R64ui, _) => self.get_or_create(
                Op::TypeInt,
                None,
                vec![Operand::LiteralBit32(64), Operand::LiteralBit32(0)],
            ),
            (ImageFormat::R64i, _) => self.get_or_create(
                Op::TypeInt,
                None,
                vec![Operand::LiteralBit32(64), Operand::LiteralBit32(1)],
            ),
            (_, ImageComp::Float) => self.ty_float(),
            (_, ImageComp::Uint) => self.ty_uint(),
            (_, ImageComp::Sint) => self.ty_sint(),
        };
        self.get_or_create(
            Op::TypeImage,
            None,
            vec![
                Operand::IdRef(sampled),
                Operand::Dim(dim),
                Operand::LiteralBit32(0),              // Depth
                Operand::LiteralBit32(arrayed as u32), // Arrayed
                Operand::LiteralBit32(0),              // MS
                Operand::LiteralBit32(2),              // Sampled: 2 = read/write (storage)
                Operand::ImageFormat(fmt),
            ],
        )
    }

    fn ty_sampler(&mut self) -> Word {
        self.get_or_create(Op::TypeSampler, None, vec![])
    }

    fn ty_sampled_image(&mut self, image: Word) -> Word {
        self.get_or_create(Op::TypeSampledImage, None, vec![Operand::IdRef(image)])
    }

    fn ty_void(&mut self) -> Word {
        self.get_or_create(Op::TypeVoid, None, vec![])
    }

    /// OpTypeInt 32 unsigned.
    fn ty_uint(&mut self) -> Word {
        self.get_or_create(
            Op::TypeInt,
            None,
            vec![Operand::LiteralBit32(32), Operand::LiteralBit32(0)],
        )
    }

    /// OpTypeInt 64 unsigned.
    fn ty_ulong(&mut self) -> Word {
        self.get_or_create(
            Op::TypeInt,
            None,
            vec![Operand::LiteralBit32(64), Operand::LiteralBit32(0)],
        )
    }

    /// OpTypeInt 32 signed.
    fn ty_sint(&mut self) -> Word {
        self.get_or_create(
            Op::TypeInt,
            None,
            vec![Operand::LiteralBit32(32), Operand::LiteralBit32(1)],
        )
    }

    /// Get or create OpTypeVector sint N.
    fn ty_vec_sint(&mut self, n: u32) -> Word {
        let s = self.ty_sint();
        self.get_or_create(
            Op::TypeVector,
            None,
            vec![Operand::IdRef(s), Operand::LiteralBit32(n)],
        )
    }

    /// Get or create OpTypeVector uint N (e.g. v3uint for the GlobalInvocationId builtin).
    fn ty_vec_uint(&mut self, n: u32) -> Word {
        let u = self.ty_uint();
        self.get_or_create(
            Op::TypeVector,
            None,
            vec![Operand::IdRef(u), Operand::LiteralBit32(n)],
        )
    }

    /// Get or create OpTypeVector ulong N.
    fn ty_vec_ulong(&mut self, n: u32) -> Word {
        let u = self.ty_ulong();
        self.get_or_create(
            Op::TypeVector,
            None,
            vec![Operand::IdRef(u), Operand::LiteralBit32(n)],
        )
    }

    /// OpConstant uint <v>.
    fn const_uint(&mut self, v: u32) -> Word {
        let uint = self.ty_uint();
        self.get_or_create(Op::Constant, Some(uint), vec![Operand::LiteralBit32(v)])
    }

    /// A constant composite of `constituents`, shaped like `ty`.
    ///
    /// Every caller here builds a pure value out of ids the module already declares, so two requests
    /// for the same shape are one constant. Routing through `get_or_create` also finds the composite
    /// the native emitter (or an earlier pass) has already declared, which the four mint-fresh
    /// callers could not: 19,183 redundant `OpConstantComposite` over 1,173 corpus modules.
    fn const_composite(&mut self, ty: Word, constituents: Vec<Word>) -> Word {
        let operands = constituents.into_iter().map(Operand::IdRef).collect();
        self.get_or_create(Op::ConstantComposite, Some(ty), operands)
    }

    /// The threadgroup size the dispatch asked for, as plain constants.
    ///
    /// `kernel_local_size` is `TransformOptions::kernel_local_size`, which is exactly the value a
    /// caller decomposes with `KernelDispatchPlan::new`, so the requested size is fixed at
    /// translation time even when the grid is not. It deliberately does NOT go through the region
    /// spec constants: those carry the EXECUTING size, and a tail region specializes them smaller.
    fn kernel_requested_local_size_ids(&mut self) -> [Word; 3] {
        self.kernel_local_size.map(|value| self.const_uint(value))
    }

    fn kernel_local_size_ids(&mut self) -> [Word; 3] {
        if let Some(ids) = self.kernel_local_size_ids {
            return ids;
        }
        let ids = if matches!(
            self.kernel_dispatch,
            crate::reflect::KernelDispatch::Workgroups
        ) {
            self.kernel_local_size.map(|value| self.const_uint(value))
        } else {
            let uint_ty = self.ty_uint();
            std::array::from_fn(|dimension| {
                let id = self.module.fresh_id();
                self.new_globals.push(Instruction::new(
                    Op::SpecConstant,
                    Some(uint_ty),
                    Some(id),
                    vec![Operand::LiteralBit32(self.kernel_local_size[dimension])],
                ));
                self.module.annotations.push(Instruction::new(
                    Op::Decorate,
                    None,
                    None,
                    vec![
                        Operand::IdRef(id),
                        Operand::Decoration(Decoration::SpecId),
                        Operand::LiteralBit32(
                            crate::reflect::KERNEL_LOCAL_SIZE_SPEC_IDS[dimension],
                        ),
                    ],
                ));
                id
            })
        };
        self.kernel_local_size_ids = Some(ids);
        ids
    }

    fn kernel_workgroup_size_id(&mut self) -> Word {
        if let Some(id) = self.kernel_workgroup_size_id {
            return id;
        }
        let ids = self.kernel_local_size_ids();
        let vector_ty = self.ty_vec_uint(3);
        let id = self.module.fresh_id();
        self.new_globals.push(Instruction::new(
            Op::SpecConstantComposite,
            Some(vector_ty),
            Some(id),
            ids.into_iter().map(Operand::IdRef).collect(),
        ));
        self.module.annotations.push(Instruction::new(
            Op::Decorate,
            None,
            None,
            vec![
                Operand::IdRef(id),
                Operand::Decoration(Decoration::BuiltIn),
                Operand::BuiltIn(BuiltIn::WorkgroupSize),
            ],
        ));
        self.kernel_workgroup_size_id = Some(id);
        id
    }

    /// OpConstantTrue/OpConstantFalse of an existing bool type.
    fn const_bool_of(&mut self, bool_ty: Word, value: bool) -> Word {
        let op = if value {
            Op::ConstantTrue
        } else {
            Op::ConstantFalse
        };
        self.get_or_create(op, Some(bool_ty), vec![])
    }

    /// Constant integer `v` of the given integer type `int_ty` (any width/signedness). Reuses an
    /// existing matching `OpConstant`. Used to synthesize `0`/`1` of a value's own int type for
    /// bool<->int convert lowerings.
    fn const_int_of(&mut self, int_ty: Word, v: i64) -> Word {
        let key = SynthCacheKey::ConstInt { int_ty, value: v };
        if let Some(&id) = self.synth_cache.get(&key) {
            return id;
        }
        let (bits, signed) = self
            .module
            .types_global_values
            .iter()
            .chain(self.new_globals.iter())
            .find_map(|inst| {
                if inst.class.opcode == Op::TypeInt && inst.result_id == Some(int_ty) {
                    match (inst.operands.first(), inst.operands.get(1)) {
                        (Some(Operand::LiteralBit32(bits)), Some(Operand::LiteralBit32(sign))) => {
                            Some((*bits, *sign == 1))
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            })
            .unwrap_or((32, false));
        let lit = match bits {
            64 => Operand::LiteralBit64(v as u64),
            // SPIR-V 2.2.1: a literal narrower than a word has zero high-order bits when the type's
            // Signedness is 0, and is sign-extended when it is 1. `v as u32` sign-extends, which for
            // `const_int_of(i16, -8)` wrote `OpConstant %ushort 4294967288` -- spirv-val rejects the
            // whole module. `air.get_descriptor_size_tensor` is the reachable caller; it asks for an
            // i16 alignment mask of -8.
            bits if bits < 32 && !signed => {
                Operand::LiteralBit32((v as u32) & ((1u32 << bits) - 1))
            }
            _ => Operand::LiteralBit32(v as u32),
        };
        let id = self.get_or_create(Op::Constant, Some(int_ty), vec![lit]);
        self.synth_cache.insert(key, id);
        id
    }

    /// Constant float 0.0/1.0 etc.
    fn const_float(&mut self, bits: f32) -> Word {
        let key = SynthCacheKey::ConstFloat {
            bits: bits.to_bits(),
        };
        if let Some(&id) = self.synth_cache.get(&key) {
            return id;
        }
        let f = self.ty_float();
        // Scan as well as memoize. The native emitter has already declared most of the float
        // constants a pass then asks for, and minting a second `OpConstant %float <same bits>`
        // leaves two ids standing for one value -- 5113 redundant f32 constants over 3071 corpus
        // modules before this scan.
        let id = self.get_or_create(
            Op::Constant,
            Some(f),
            vec![Operand::LiteralBit32(bits.to_bits())],
        );
        self.synth_cache.insert(key, id);
        id
    }

    /// Get or create OpTypeFloat 16 (`half`). Reuses an existing type and adds the `Float16`
    /// capability requirement implicitly (asserted in finalize).
    fn ty_half(&mut self) -> Word {
        self.get_or_create(Op::TypeFloat, None, vec![Operand::LiteralBit32(16)])
    }

    /// Constant `half` of value `v` (0.0/1.0 etc.), encoded as the IEEE-754 binary16 bit pattern.
    fn const_half(&mut self, v: f32) -> Word {
        let bits = crate::float16::f32_to_f16_bits(v);
        let key = SynthCacheKey::ConstHalf { bits };
        if let Some(&id) = self.synth_cache.get(&key) {
            return id;
        }
        let h = self.ty_half();
        let id = self.get_or_create(
            Op::Constant,
            Some(h),
            vec![Operand::LiteralBit32(bits as u32)],
        );
        self.synth_cache.insert(key, id);
        id
    }

    fn glsl(&mut self) -> Word {
        if let Some(id) = self.glsl_ext {
            return id;
        }
        // reuse if present
        for inst in &self.module.ext_inst_imports {
            if let Some(Operand::LiteralString(s)) = inst.operands.first() {
                if s == "GLSL.std.450" {
                    let id = inst.result_id.unwrap();
                    self.glsl_ext = Some(id);
                    return id;
                }
            }
        }
        let id = self.module.fresh_id();
        self.module.ext_inst_imports.push(Instruction::new(
            Op::ExtInstImport,
            None,
            Some(id),
            vec![Operand::LiteralString("GLSL.std.450".into())],
        ));
        self.glsl_ext = Some(id);
        id
    }
}

mod access;
mod air_calls;
mod aliased_imageblock;
mod emitted_inline;
mod finalize;
pub mod icb_stage;
mod image_facts;
mod mesh_stage;
mod ray_query;
mod null_shapes;
pub(crate) use image_facts::validate_canonical_null_shape_word;
use image_facts::*;
pub(crate) mod loop_budget;
#[cfg(test)]
mod lowering_regression_tests;
mod module_cleanup;
mod subgroup_materialize;
pub(crate) use module_cleanup::{
    drop_dangling_debug, drop_unreferenced_global_variables, drop_unreferenced_scalar_types,
    drop_unrequired_capabilities, drop_unused_scalar_width_capabilities,
};
mod prune;
mod resources;
pub use resources::{
    lower_argument_resource_tables, lower_argument_resource_tables_versioned,
    lower_argument_resource_tables_versioned_with_query_lod_replay,
    lower_argument_resource_tables_with_table_version,
    lower_argument_resource_tables_with_table_version_and_uniform_control_proof,
    validate_argument_resource_tables, ArgumentResourceField, ARGUMENT_RESOURCE_FIRST_SET,
    ARGUMENT_RESOURCE_ROOT_BINDING, ARGUMENT_RESOURCE_TABLE_BINDING,
};
mod spirv_cfg;
mod stage_input;
mod stage_output;
mod type_singletons;
mod value_queries;
mod workgroup;

use access::{
    compose_derived_access_chains, decorate_ptr_access_chain_base_strides,
    drop_overindexed_zero_tail, drop_writeonly_dead_local_array_stores,
    expose_nullable_memory_bases, fold_block_view_element_offsets, guard_integer_division_by_zero,
    hoist_function_variables, insert_single_member_wrapper_zero, lower_cross_member_subword_load,
    lower_cross_member_subword_store,
    lower_private_byte_aggregate_reinterpret, lower_private_low_byte_word_load,
    lower_private_memory_atomics, lower_scalar_i64_arithmetic_to_u32_halves,
    lower_subword_scalar_store, materialize_inlined_local_pointer_field_stores,
    narrow_access_chain_indices, neutralize_null_access_chains,
    neutralize_private_placeholder_access_chains, recover_inlined_local_dynamic_pointer_fields,
    recover_inlined_local_pointer_fields, recover_unique_local_pointer_field_loads,
    remap_dynamic_word_index_to_array_member, remap_dynamic_word_index_to_array_struct_field,
    remap_overflow_word_index_to_outer_member, remap_word_index_to_struct_member,
    remodel_workgroup_flatword_aggregate, remodel_workgroup_floatarray_atomic_as_uint,
    remodel_workgroup_single_field_struct_array, reroot_demoted_array_element_overindex,
    retype_demoted_copymemory_placeholder, retype_private_direct_memory_placeholders,
    rewrite_byte_buffer_chained_reinterpret, rewrite_chained_element_reinterpret,
    rewrite_dynamic_homogeneous_struct_index_load, rewrite_dynamic_struct_index_reinterpret,
    rewrite_dynamic_struct_index_subword_reinterpret,
    rewrite_dynamic_struct_index_vector_reinterpret,
    rewrite_dynamic_struct_index_wide_word_reinterpret, rewrite_exact_raw_byte_block_memory,
    rewrite_flat_scalar_ptr_access_through_vector_array, rewrite_raw_byte_pointer_direct_loads,
    rewrite_raw_byte_pointer_wide_loads, rewrite_raw_byte_pointer_wide_stores,
    rewrite_reinterpret_scalar_loads, rewrite_scalar_pointer_arithmetic_access_chains,
    rewrite_scalar_slot_array_overindex, rewrite_strided_descent_access_chains,
    rewrite_thread_local_aggregate_prefix_stores, split_workgroup_ptr_access_chain_descent,
};
use air_calls::lower_air_calls;
use emitted_inline::{
    compose_chained_access_chains, inline_selected_helpers, prune_unreferenced_functions,
};
use finalize::finalize;
use prune::prune_unreachable_blocks;
use resources::rewrites::{rewrite_affine_raw_word_loads, rewrite_exact_raw_word_loads};
use resources::*;
use stage_input::{
    build_stage_input, load_kernel_dispatch_component, materialize_kernel_dispatch_field,
};
use stage_output::rewrite_return;
use subgroup_materialize::materialize_selected_subgroup_results;
use value_queries::*;
use workgroup::*;

/// OpName id -> string for every residual intrinsic function. Shared by the inline pass (to skip
/// calls that must be lowered, not inlined) and the lowering pass. Lives in the parent so both
/// submodules reach it without a sibling dependency.
fn air_names(module: &Module) -> HashMap<Word, String> {
    let mut m = HashMap::new();
    for inst in &module.debug_names {
        if inst.class.opcode == Op::Name {
            if let (Some(Operand::IdRef(id)), Some(Operand::LiteralString(s))) =
                (inst.operands.first(), inst.operands.get(1))
            {
                if s.starts_with("air.")
                    || s.starts_with("llvm.fabs.")
                    || s.starts_with("llvm.fmuladd.")
                    || is_agx2_matmad_symbol(s)
                    || s == "llvm.agx3.edgecheck"
                    || s == "llvm.agx3.yield"
                    || s == "llvm.agx3.igemm.v8i32.i64.i64.v8i32"
                    || s == "llvm.agx2.cluster.num"
                    || s.starts_with("llvm.agx3.load.with.emask.global.")
                    || s.starts_with("llvm.agx3.store.with.emask.global.")
                    || s.starts_with("llvm.bswap.")
                    || s.starts_with("llvm.maxnum.")
                    || s.starts_with("llvm.minnum.")
                    || s == "llvm.assume"
                {
                    m.insert(*id, s.clone());
                }
            }
        }
    }
    m
}

fn is_agx2_matmad_symbol(name: &str) -> bool {
    matches!(
        name,
        "llvm.agx2.f16matmad4x4.v2f16"
            | "llvm.agx2.f32matmad4x4.v2f32"
            | "llvm.agx2.f16matmad8x8.v2f16"
            | "llvm.agx2.f32matmad8x8.v2f32"
    )
}

/// Apply every bodied helper splice to the native emitter's completed typed SPIR-V graph before it
/// is handed to the final passes.
///
/// This producer-side invocation does not prune functions or run module-wide post-inline recovery.
/// Those cleanup operations retain their downstream phase in the final passes.
pub(crate) fn inline_all_emitted_helpers(
    mut module: Module,
    emit_sidecar: crate::emit_sidecar::EmitSidecar,
    entry_name: Option<&str>,
) -> Result<(Module, crate::emit_sidecar::EmitSidecar), String> {
    // Some emitter CFG paths retain later `OpLabel`s inside the first SPIR-V block until the first
    // serialize/load boundary. Reproduce the loader's block partition in memory so this invocation
    // and the former residual invocation saw the same graph.
    let (partitioned, changed) = partition_embedded_blocks(module);
    module = partitioned;
    // `stage` and transform options are not consulted by the inliner. Supplying the ordinary kernel
    // defaults constructs the same allocation/type caches the later residual Ctx starts with.
    let mut ctx = Ctx::with_options_and_sidecar(
        module,
        emit_sidecar,
        Stage::Kernel,
        TransformOptions::default(),
    );
    let entry_idx = find_entry_index(&ctx.module, entry_name)
        .ok_or_else(|| "no entry function with a body found before emitted inlining".to_string())?;
    let entry_id = ctx.module.functions[entry_idx]
        .def
        .as_ref()
        .and_then(|instruction| instruction.result_id);
    let selected_ids = ctx
        .module
        .functions
        .iter()
        .filter(|function| !function.blocks.is_empty())
        .filter_map(|function| {
            let id = function
                .def
                .as_ref()
                .and_then(|instruction| instruction.result_id)?;
            (Some(id) != entry_id).then_some(id)
        })
        .collect::<HashSet<_>>();
    if !changed || selected_ids.is_empty() {
        emitted_inline::complete_inlined_access_chain_descent(&mut ctx, entry_idx);
        ctx.module.types_global_values.append(&mut ctx.new_globals);
        return Ok((ctx.module, ctx.emit_sidecar));
    }
    inline_selected_helpers(&mut ctx, entry_idx, &selected_ids)?;
    crate::native::close_inlined_bda_pointer_tables_module(&mut ctx.module);
    emitted_inline::complete_inlined_access_chain_descent(&mut ctx, entry_idx);
    if let Some((function, block, terminator, instructions)) =
        first_detached_instruction(&ctx.module)
    {
        return Err(format!(
            "emitted inliner produced instructions after a terminator \
             (reason=emitted_inline_detached_instruction, function={function}, block={block}, \
             first_terminator={terminator}, instructions={instructions})"
        ));
    }
    ctx.module.types_global_values.append(&mut ctx.new_globals);
    Ok((ctx.module, ctx.emit_sidecar))
}

/// Complete the function-constant prune/interface transaction by lowering any aggregate-stride
/// Workgroup pointer chain exposed by its new final pointer graph.
pub(crate) fn lower_specialized_workgroup_ptr_access_chains(module: Module) -> Module {
    let mut ctx = Ctx::with_options_and_sidecar(
        module,
        crate::emit_sidecar::EmitSidecar::default(),
        Stage::Kernel,
        TransformOptions::default(),
    );
    split_workgroup_ptr_access_chain_descent(&mut ctx, 0);
    ctx.module
}

/// Reproduce SPIR-V loader block partitioning without crossing the words boundary.
///
/// Consumes and returns the module plus `false` without mutation when the instruction stream would
/// not parse: every embedded label must immediately follow a block terminator, and every resulting
/// block must end in one.
fn partition_embedded_blocks(mut module: Module) -> (Module, bool) {
    let is_terminator = |instruction: &Instruction| is_block_terminator(instruction.class.opcode);
    let can_partition = module.functions.iter().all(|function| {
        function.blocks.iter().all(|block| {
            let mut segment_has_terminator = false;
            for instruction in &block.instructions {
                if instruction.class.opcode == Op::Label {
                    if !segment_has_terminator {
                        return false;
                    }
                    segment_has_terminator = false;
                } else if segment_has_terminator {
                    return false;
                } else if is_terminator(instruction) {
                    segment_has_terminator = true;
                }
            }
            segment_has_terminator
        })
    });
    if !can_partition {
        return (module, false);
    }

    module.functions = module
        .functions
        .into_iter()
        .map(|mut function| {
            let mut blocks = Vec::new();
            for block in function.blocks {
                let mut current = Block {
                    label: block.label,
                    instructions: Vec::new(),
                };
                for instruction in block.instructions {
                    if instruction.class.opcode == Op::Label {
                        blocks.push(current);
                        current = Block {
                            label: Some(instruction),
                            instructions: Vec::new(),
                        };
                    } else {
                        current.instructions.push(instruction);
                    }
                }
                blocks.push(current);
            }
            function.blocks = blocks;
            function
        })
        .collect();
    (module, true)
}

fn first_detached_instruction(module: &Module) -> Option<(usize, usize, usize, usize)> {
    for (function_index, function) in module.functions.iter().enumerate() {
        for (block_index, block) in function.blocks.iter().enumerate() {
            let terminator = block.instructions.iter().position(|instruction| {
                matches!(
                    instruction.class.opcode,
                    Op::Branch
                        | Op::BranchConditional
                        | Op::Switch
                        | Op::Return
                        | Op::ReturnValue
                        | Op::Kill
                        | Op::Unreachable
                )
            });
            if let Some(terminator) =
                terminator.filter(|index| index + 1 != block.instructions.len())
            {
                return Some((
                    function_index,
                    block_index,
                    terminator,
                    block.instructions.len(),
                ));
            }
        }
    }
    None
}

/// Replace every use of id `from` with `to` across a function body (operands only). Shared by the
/// inline + interface passes.
fn replace_id_in_function(func: &mut Function, from: Word, to: Word) {
    for blk in &mut func.blocks {
        for inst in &mut blk.instructions {
            for op in &mut inst.operands {
                if let Operand::IdRef(r) = op {
                    if *r == from {
                        *r = to;
                    }
                }
            }
        }
    }
}

/// Top-level driver: take the native emitter's SPIR-V module and produce a Vulkan entry-pointed module.
/// `entry_name` is the AIR stage entry function name (from `!air.<stage>` metadata) used to pick the
/// right function among the emitted functions.
/// Renumber every result id into a deterministic canonical form: walk all instructions in serialized
/// order and assign new sequential ids on first appearance, then remap every id reference (result id,
/// result type, and the three id-bearing operand kinds). The serialized order is fully Vec-ordered
/// (deterministic), so this makes the assembled bytes reproducible regardless of the HashMap-order-
/// sensitive id allocation during emission. Pure renumbering — semantically identical SPIR-V.
pub(crate) fn canonicalize_ids(module: &mut Module) {
    canonicalize_ids_and_remap(module, &mut []);
}

/// Canonicalize module ids while keeping a small caller-owned set of typed sidecar ids aligned with
/// the same remap. The tracked ids are not SPIR-V roots by themselves; callers use them to preserve
/// semantic sidecar facts through later in-memory rewrites after debug-marker removal.
pub(crate) fn canonicalize_ids_and_remap(module: &mut Module, tracked_ids: &mut [Word]) {
    let _ = canonicalize_ids_and_collect_remap(module, tracked_ids);
}

pub(crate) fn canonicalize_ids_and_remap_sidecar(
    module: &mut Module,
    tracked_ids: &mut [Word],
    sidecar: &mut crate::emit_sidecar::EmitSidecar,
) {
    let remap = canonicalize_ids_and_collect_remap(module, tracked_ids);
    sidecar.remap_ids(&remap);
}

fn canonicalize_ids_and_collect_remap(
    module: &mut Module,
    tracked_ids: &mut [Word],
) -> HashMap<Word, Word> {
    let mut remap: HashMap<Word, Word> = HashMap::new();
    let mut next: Word = 1;
    for inst in module.all_inst_iter() {
        if let Some(result_id) = inst.result_id {
            remap.entry(result_id).or_insert_with(|| {
                let id = next;
                next += 1;
                id
            });
        }
    }
    // An id this module never defines still reaches here whenever an earlier stage left a forward
    // reference unresolved -- the measured case is `phi_value_id` reserving an id for a phi incoming
    // whose definition is then never emitted. Leaving such an id UNCHANGED is not the same as
    // leaving it dangling: every defined id is renumbered into the dense range `1..next`, so the
    // stale number silently becomes a reference to whichever instruction now owns it. Measured on
    // four corpus sources, a phi's value operand became a block LABEL that way, and the module then
    // failed the owned contract with a type verdict about a store that was never the defect.
    // Giving each undefined id its own number above every mapped one keeps the reference visibly
    // undefined, so `owned_module_failure` names it instead of describing an unrelated instruction.
    for inst in module.all_inst_iter() {
        for operand in &inst.operands {
            let (Operand::IdRef(id) | Operand::IdMemorySemantics(id) | Operand::IdScope(id)) =
                operand
            else {
                continue;
            };
            remap.entry(*id).or_insert_with(|| {
                let id = next;
                next += 1;
                id
            });
        }
        for id in inst.result_type.iter() {
            remap.entry(*id).or_insert_with(|| {
                let id = next;
                next += 1;
                id
            });
        }
    }
    let map = |w: Word| remap.get(&w).copied().unwrap_or(w);
    for inst in module.all_inst_iter_mut() {
        if let Some(result_type) = inst.result_type.as_mut() {
            *result_type = map(*result_type);
        }
        if let Some(result_id) = inst.result_id.as_mut() {
            *result_id = map(*result_id);
        }
        for operand in &mut inst.operands {
            match operand {
                Operand::IdRef(w) | Operand::IdMemorySemantics(w) | Operand::IdScope(w) => {
                    *w = map(*w);
                }
                _ => {}
            }
        }
    }
    module.set_id_bound(next);
    for id in tracked_ids {
        *id = map(*id);
    }
    remap
}

#[cfg(test)]
mod canonicalize_tests {
    use super::*;
    use crate::spirv_module::ModuleHeader;

    #[test]
    fn canonicalize_remaps_typed_sidecar_ids_with_the_module() {
        let mut module = Module::new();
        module.header = Some(ModuleHeader::new(81));
        module.types_global_values = vec![
            Instruction::new(
                Op::TypeInt,
                None,
                Some(50),
                vec![Operand::LiteralBit32(64), Operand::LiteralBit32(0)],
            ),
            Instruction::new(Op::ConstantNull, Some(50), Some(80), vec![]),
        ];
        let mut tracked = [80];

        canonicalize_ids_and_remap(&mut module, &mut tracked);

        assert_eq!(tracked, [2]);
        assert_eq!(module.types_global_values[1].result_id, Some(2));
        assert_eq!(module.header.as_ref().map(|header| header.bound), Some(3));
    }

    /// An id nothing defines must not be renumbered onto an id something does.
    ///
    /// Canonicalization packs every DEFINED id into `1..bound`. An operand naming an id this module
    /// never defined therefore cannot keep its old number: whatever instruction the dense
    /// renumbering gives that number is what the operand then reads. Measured on four corpus
    /// sources, a phi value operand became a block label exactly this way, and the module failed
    /// the owned contract with a verdict about a store's value type -- a description of an
    /// instruction that was never the defect. The reference has to stay visibly undefined so
    /// `owned_module_failure` reports what is actually wrong.
    #[test]
    fn canonicalize_does_not_alias_an_undefined_id_onto_a_defined_one() {
        let mut module = Module::new();
        module.header = Some(ModuleHeader::new(81));
        module.types_global_values = vec![
            Instruction::new(
                Op::TypeInt,
                None,
                Some(50),
                vec![Operand::LiteralBit32(64), Operand::LiteralBit32(0)],
            ),
            Instruction::new(Op::ConstantNull, Some(50), Some(80), vec![]),
            // %1 is defined nowhere. Under a remap that leaves unmapped ids alone it stays %1,
            // which is the number `%50` (the TypeInt) is about to be given.
            Instruction::new(
                Op::ConstantComposite,
                Some(50),
                Some(70),
                vec![Operand::IdRef(1)],
            ),
        ];

        canonicalize_ids(&mut module);

        let type_id = module.types_global_values[0].result_id;
        let composite = &module.types_global_values[2];
        let Some(&Operand::IdRef(undefined)) = composite.operands.first() else {
            panic!("the composite kept its operand");
        };
        assert_ne!(
            Some(undefined),
            type_id,
            "an undefined operand was renumbered onto the TypeInt"
        );
        let defined = module
            .all_inst_iter()
            .filter_map(|inst| inst.result_id)
            .collect::<Vec<_>>();
        assert!(
            !defined.contains(&undefined),
            "an undefined operand was renumbered onto a defined id: {undefined} in {defined:?}"
        );
        assert!(
            module
                .header
                .as_ref()
                .is_some_and(|header| header.bound > undefined),
            "the id bound must cover the number the undefined reference was given"
        );
    }
}

#[cfg(test)]
mod emitted_inline_tests {
    use super::*;
    use crate::spirv_module::ModuleHeader;
    use spirv::FunctionControl;

    fn function(id: Word, label: Word, instructions: Vec<Instruction>) -> Function {
        Function {
            def: Some(Instruction::new(
                Op::Function,
                Some(2),
                Some(id),
                vec![
                    Operand::FunctionControl(FunctionControl::NONE),
                    Operand::IdRef(3),
                ],
            )),
            end: Some(Instruction::new(Op::FunctionEnd, None, None, vec![])),
            parameters: Vec::new(),
            blocks: vec![Block {
                label: Some(Instruction::new(Op::Label, None, Some(label), vec![])),
                instructions,
            }],
        }
    }

    #[test]
    fn emitted_selection_skips_a_prepass_intermediate_the_old_inliner_cannot_observe() {
        let entry_instructions = vec![
            Instruction::new(Op::FunctionCall, None, None, vec![Operand::IdRef(20)]),
            Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(11)]),
            Instruction::new(Op::UConvert, Some(5), Some(12), vec![Operand::IdRef(6)]),
            Instruction::new(Op::Return, None, None, vec![]),
        ];
        let mut module = Module::new();
        module.header = Some(ModuleHeader::new(100));
        module.debug_names = vec![
            Instruction::new(
                Op::Name,
                None,
                None,
                vec![
                    Operand::IdRef(10),
                    Operand::LiteralString("main".to_string()),
                ],
            ),
            Instruction::new(
                Op::Name,
                None,
                None,
                vec![
                    Operand::IdRef(20),
                    Operand::LiteralString("helper".to_string()),
                ],
            ),
        ];
        module.functions = vec![
            function(10, 11, entry_instructions.clone()),
            function(
                20,
                21,
                vec![Instruction::new(Op::Return, None, None, vec![])],
            ),
        ];

        let (module, _) = inline_all_emitted_helpers(
            module,
            crate::emit_sidecar::EmitSidecar::default(),
            Some("main"),
        )
        .expect("invalid intermediate follows the historical retry route");

        assert_eq!(
            module.functions[0].blocks[0].instructions,
            entry_instructions
        );
        assert_eq!(
            module.functions.len(),
            2,
            "the selected helper remains untouched"
        );
    }

    #[test]
    fn emitted_closure_partitions_embedded_labels_like_the_loader() {
        let mut module = Module::new();
        module.header = Some(ModuleHeader::new(100));
        module.debug_names = vec![Instruction::new(
            Op::Name,
            None,
            None,
            vec![
                Operand::IdRef(10),
                Operand::LiteralString("main".to_string()),
            ],
        )];
        module.functions = vec![
            function(
                10,
                11,
                vec![
                    Instruction::new(Op::FunctionCall, None, None, vec![Operand::IdRef(20)]),
                    Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(12)]),
                    Instruction::new(Op::Label, None, Some(12), vec![]),
                    Instruction::new(Op::Return, None, None, vec![]),
                ],
            ),
            function(
                20,
                21,
                vec![Instruction::new(Op::Return, None, None, vec![])],
            ),
        ];

        let (module, _) = inline_all_emitted_helpers(
            module,
            crate::emit_sidecar::EmitSidecar::default(),
            Some("main"),
        )
        .expect("complete emitted closure");

        assert_eq!(module.functions[0].blocks.len(), 2);
        assert_eq!(
            module.functions[0].blocks[1]
                .label
                .as_ref()
                .and_then(|label| label.result_id),
            Some(12)
        );
        assert!(
            module.functions[0]
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .all(|instruction| instruction.class.opcode != Op::FunctionCall),
            "the helper is spliced after reproducing the serialized block partition"
        );
    }

    #[test]
    fn emitted_closure_selects_bodied_function_ids_without_debug_names() {
        let mut module = Module::new();
        module.header = Some(ModuleHeader::new(100));
        module.debug_names = vec![Instruction::new(
            Op::Name,
            None,
            None,
            vec![
                Operand::IdRef(10),
                Operand::LiteralString("main".to_string()),
            ],
        )];
        module.functions = vec![
            function(
                10,
                11,
                vec![
                    Instruction::new(Op::FunctionCall, None, None, vec![Operand::IdRef(20)]),
                    Instruction::new(Op::Return, None, None, vec![]),
                ],
            ),
            function(
                20,
                21,
                vec![Instruction::new(Op::Return, None, None, vec![])],
            ),
        ];

        let (module, _) = inline_all_emitted_helpers(
            module,
            crate::emit_sidecar::EmitSidecar::default(),
            Some("main"),
        )
        .expect("complete emitted closure");

        assert!(
            module.functions[0].blocks[0]
                .instructions
                .iter()
                .all(|instruction| instruction.class.opcode != Op::FunctionCall),
            "all bodied function ids are selected independently of OpName"
        );
    }

    fn blocks_function(id: Word, blocks: Vec<(Word, Vec<Instruction>)>) -> Function {
        Function {
            def: Some(Instruction::new(
                Op::Function,
                Some(2),
                Some(id),
                vec![
                    Operand::FunctionControl(FunctionControl::NONE),
                    Operand::IdRef(3),
                ],
            )),
            end: Some(Instruction::new(Op::FunctionEnd, None, None, vec![])),
            parameters: Vec::new(),
            blocks: blocks
                .into_iter()
                .map(|(label, instructions)| Block {
                    label: Some(Instruction::new(Op::Label, None, Some(label), vec![])),
                    instructions,
                })
                .collect(),
        }
    }

    fn named(id: Word, name: &str) -> Instruction {
        Instruction::new(
            Op::Name,
            None,
            None,
            vec![Operand::IdRef(id), Operand::LiteralString(name.to_string())],
        )
    }

    /// Every `OpPhi` parent label in `function`, paired with whether that label really is a
    /// predecessor of the phi's own block.
    fn phi_parents_are_predecessors(function: &Function) -> Vec<(Word, Word, bool)> {
        let mut predecessors: HashMap<Word, HashSet<Word>> = HashMap::new();
        for (from, successors) in crate::spirv_module::block_successors_by_label(&function.blocks) {
            for to in successors {
                predecessors.entry(to).or_default().insert(from);
            }
        }
        let mut answers = Vec::new();
        for block in &function.blocks {
            let Some(here) = block.label.as_ref().and_then(|label| label.result_id) else {
                continue;
            };
            let empty = HashSet::new();
            let here_predecessors = predecessors.get(&here).unwrap_or(&empty);
            for instruction in &block.instructions {
                if instruction.class.opcode != Op::Phi {
                    continue;
                }
                for parent in instruction.operands.iter().skip(1).step_by(2) {
                    if let Operand::IdRef(parent) = parent {
                        answers.push((here, *parent, here_predecessors.contains(parent)));
                    }
                }
            }
        }
        answers
    }

    // A multi-block helper called from a loop LATCH. Splitting the latch at the call moves its back
    // edge onto the continuation, so the loop header's OpPhi -- which precedes the latch in the block
    // list -- has to be rewired too. Redirecting only the blocks that FOLLOW the split left that phi
    // naming a block that no longer branches to it, and the relooper answered the malformed phi by
    // demoting it to a Function variable stored once outside the loop: a loop-carried value that
    // stops carrying. Measured over the local corpus, 16 of 14579 sources produced such a phi and 13
    // of them changed bytes when this was fixed.
    #[test]
    fn a_header_phi_before_the_split_latch_follows_the_back_edge_to_the_continuation() {
        let mut module = Module::new();
        module.header = Some(ModuleHeader::new(100));
        module.debug_names = vec![named(10, "main"), named(20, "helper")];
        module.functions = vec![
            blocks_function(
                10,
                vec![
                    (
                        11,
                        vec![Instruction::new(
                            Op::Branch,
                            None,
                            None,
                            vec![Operand::IdRef(12)],
                        )],
                    ),
                    (
                        12,
                        vec![
                            Instruction::new(
                                Op::Phi,
                                Some(5),
                                Some(30),
                                vec![
                                    Operand::IdRef(40),
                                    Operand::IdRef(11),
                                    Operand::IdRef(41),
                                    Operand::IdRef(13),
                                ],
                            ),
                            Instruction::new(
                                Op::LoopMerge,
                                None,
                                None,
                                vec![
                                    Operand::IdRef(14),
                                    Operand::IdRef(13),
                                    Operand::LoopControl(spirv::LoopControl::NONE),
                                ],
                            ),
                            Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(13)]),
                        ],
                    ),
                    (
                        13,
                        vec![
                            Instruction::new(
                                Op::IAdd,
                                Some(5),
                                Some(41),
                                vec![Operand::IdRef(30), Operand::IdRef(30)],
                            ),
                            Instruction::new(
                                Op::FunctionCall,
                                None,
                                None,
                                vec![Operand::IdRef(20)],
                            ),
                            Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(12)]),
                        ],
                    ),
                    (14, vec![Instruction::new(Op::Return, None, None, vec![])]),
                ],
            ),
            blocks_function(
                20,
                vec![
                    (
                        21,
                        vec![Instruction::new(
                            Op::Branch,
                            None,
                            None,
                            vec![Operand::IdRef(22)],
                        )],
                    ),
                    (22, vec![Instruction::new(Op::Return, None, None, vec![])]),
                ],
            ),
        ];

        let (module, _) = inline_all_emitted_helpers(
            module,
            crate::emit_sidecar::EmitSidecar::default(),
            Some("main"),
        )
        .expect("complete emitted closure");

        let entry = &module.functions[0];
        assert!(
            entry
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .all(|instruction| instruction.class.opcode != Op::FunctionCall),
            "the multi-block helper is spliced into the latch"
        );
        let stale = phi_parents_are_predecessors(entry)
            .into_iter()
            .filter(|(_, _, is_predecessor)| !is_predecessor)
            .collect::<Vec<_>>();
        assert!(
            stale.is_empty(),
            "every phi parent must be a real predecessor after the splice, got {stale:?}"
        );
        let header_parents = entry
            .blocks
            .iter()
            .find(|block| block.label.as_ref().and_then(|label| label.result_id) == Some(12))
            .expect("the loop header survives")
            .instructions
            .iter()
            .find(|instruction| instruction.class.opcode == Op::Phi)
            .expect("the loop-carried phi survives")
            .operands
            .iter()
            .skip(1)
            .step_by(2)
            .cloned()
            .collect::<Vec<_>>();
        assert!(
            !header_parents.contains(&Operand::IdRef(13)),
            "the header phi must not keep naming the latch, which now branches into the callee:              {header_parents:?}"
        );
    }
}

#[cfg(test)]
pub(crate) fn transform(
    module: Module,
    stage: Stage,
    frag: Option<&FragMeta>,
    vert: Option<&VertMeta>,
    kern: Option<&KernMeta>,
    entry_name: Option<&str>,
) -> Result<Module, String> {
    transform_with_options(
        module,
        stage,
        frag,
        vert,
        kern,
        entry_name,
        TransformOptions {
            kernel_dispatch: matches!(stage, Stage::Kernel)
                .then_some(crate::reflect::KernelDispatch::Workgroups),
            ..TransformOptions::default()
        },
    )
}

#[cfg(test)]
pub(crate) fn transform_with_options(
    module: Module,
    stage: Stage,
    frag: Option<&FragMeta>,
    vert: Option<&VertMeta>,
    kern: Option<&KernMeta>,
    entry_name: Option<&str>,
    options: TransformOptions,
) -> Result<Module, String> {
    transform_with_options_and_sidecar(
        module,
        crate::emit_sidecar::EmitSidecar::default(),
        stage,
        frag,
        vert,
        kern,
        entry_name,
        options,
    )
    .map(
        |Transformed {
             module, sidecar, ..
         }| {
            let mut sidecar = sidecar;
            // This test-only byte boundary intentionally discards the sidecar. Drop its source-layout
            // oracle roots too so direct transform tests observe the same serialized type cleanup as a
            // completed product translation after main-pipeline exact-access replay.
            sidecar.buffer_root_source_types.clear();
            let mut ctx = Ctx::with_options_and_sidecar(module, sidecar, stage, options);
            module_cleanup::gc_dead_globals(&mut ctx);
            ctx.module
        },
    )
}

pub(crate) fn validate_descriptor_bindings(
    module: &Module,
    layout: crate::reflect::DescriptorLayout,
) -> Result<(), String> {
    resources::validate_descriptor_binding_classes(module, layout)
}

#[cfg(test)]
mod phase_contract_tests {
    use super::*;
    use crate::spirv_module::ModuleHeader;

    /// A module whose only pointer type is still staged in `new_globals`.
    ///
    /// Every phase between the interface pass and the splice looks like this, so if the verdict were
    /// taken from `ctx.module` alone it would read "references undefined id" for all of them and the
    /// trace would say nothing about where a real violation started.
    fn ctx_with_staged_pointer_type() -> Ctx {
        let mut module = Module::new();
        // `ModuleHeader::new` defaults to the grammar's 1.6; the owned contract is written against
        // the Vulkan 1.2 target environment, which caps SPIR-V at 1.5.
        let mut header = ModuleHeader::new(10);
        header.set_version(1, 5);
        module.header = Some(header);
        // `Linkage` rather than an entry point: the owned contract accepts either, and this fixture
        // exists to exercise the staged-globals merge, not to be a runnable shader.
        module.capabilities = [spirv::Capability::Shader, spirv::Capability::Linkage]
            .map(|capability| {
                Instruction::new(
                    Op::Capability,
                    None,
                    None,
                    vec![Operand::Capability(capability)],
                )
            })
            .to_vec();
        module.memory_model = Some(Instruction::new(
            Op::MemoryModel,
            None,
            None,
            vec![
                Operand::AddressingModel(spirv::AddressingModel::Logical),
                Operand::MemoryModel(spirv::MemoryModel::GLSL450),
            ],
        ));
        module.types_global_values = vec![
            Instruction::new(
                Op::TypeInt,
                None,
                Some(1),
                vec![Operand::LiteralBit32(32), Operand::LiteralBit32(0)],
            ),
            // Uses %2, which only exists in `new_globals` below.
            Instruction::new(
                Op::Variable,
                Some(2),
                Some(3),
                vec![Operand::StorageClass(StorageClass::Private)],
            ),
        ];
        let mut ctx = Ctx::new(module);
        ctx.new_globals.push(Instruction::new(
            Op::TypePointer,
            None,
            Some(2),
            vec![
                Operand::StorageClass(StorageClass::Private),
                Operand::IdRef(1),
            ],
        ));
        ctx
    }

    /// A constant the module already declares is reused, not declared a second time.
    ///
    /// The three numeric-constant builders memoize by value, which stops a pass from asking twice --
    /// but the native emitter has already declared most of what a pass then asks for, and a builder
    /// that only memoizes never sees it. That left 5,113 redundant `OpConstant %float` over 3,071
    /// corpus modules: two ids standing for one value, which is what an id-equality test elsewhere
    /// silently gets wrong.
    #[test]
    fn a_synthesized_constant_reuses_the_one_the_module_already_declares() {
        let mut module = Module::new();
        module.header = Some(ModuleHeader::new(10));
        module.types_global_values = vec![
            Instruction::new(
                Op::TypeFloat,
                None,
                Some(1),
                vec![Operand::LiteralBit32(32)],
            ),
            Instruction::new(
                Op::Constant,
                Some(1),
                Some(2),
                vec![Operand::LiteralBit32(1.5f32.to_bits())],
            ),
            Instruction::new(
                Op::TypeFloat,
                None,
                Some(3),
                vec![Operand::LiteralBit32(16)],
            ),
            Instruction::new(
                Op::Constant,
                Some(3),
                Some(4),
                vec![Operand::LiteralBit32(
                    crate::float16::f32_to_f16_bits(0.5) as u32
                )],
            ),
            Instruction::new(
                Op::TypeInt,
                None,
                Some(5),
                vec![Operand::LiteralBit32(32), Operand::LiteralBit32(0)],
            ),
            Instruction::new(
                Op::Constant,
                Some(5),
                Some(6),
                vec![Operand::LiteralBit32(7)],
            ),
        ];
        let mut ctx = Ctx::new(module);
        assert_eq!(ctx.const_float(1.5), 2, "float constant was declared twice");
        assert_eq!(ctx.const_half(0.5), 4, "half constant was declared twice");
        assert_eq!(ctx.const_int_of(5, 7), 6, "int constant was declared twice");
        assert!(
            ctx.new_globals
                .iter()
                .all(|inst| inst.class.opcode != Op::Constant),
            "a constant was staged even though the module already declared it"
        );
    }

    /// A composite constant is declared once per shape, whoever asks for it.
    ///
    /// Four builders minted a fresh `OpConstantComposite` per request and a fifth carried a
    /// hand-rolled splat-only scan, so a vector every pass wants -- a zero splat, a lane-index
    /// vector -- was declared once per ASK. That left 19,183 redundant `OpConstantComposite` over
    /// 1,173 corpus modules. The scan has to see `types_global_values` as well as `new_globals`:
    /// the composite a pass asks for is usually one the native emitter already declared.
    #[test]
    fn a_composite_constant_is_declared_once_however_many_callers_ask() {
        let mut module = Module::new();
        module.header = Some(ModuleHeader::new(10));
        module.types_global_values = vec![
            Instruction::new(
                Op::TypeInt,
                None,
                Some(1),
                vec![Operand::LiteralBit32(32), Operand::LiteralBit32(1)],
            ),
            Instruction::new(
                Op::TypeVector,
                None,
                Some(2),
                vec![Operand::IdRef(1), Operand::LiteralBit32(3)],
            ),
            Instruction::new(
                Op::Constant,
                Some(1),
                Some(3),
                vec![Operand::LiteralBit32(0)],
            ),
            Instruction::new(
                Op::ConstantComposite,
                Some(2),
                Some(4),
                vec![Operand::IdRef(3), Operand::IdRef(3), Operand::IdRef(3)],
            ),
        ];
        let mut ctx = Ctx::new(module);

        let splat = crate::passes::access::const_composite_splat(&mut ctx, 2, 3, 3);
        assert_eq!(
            splat, 4,
            "the splat the module already declares was declared again"
        );
        assert_eq!(
            ctx.const_composite(2, vec![3, 3, 3]),
            4,
            "a second caller with the same shape got a second id"
        );

        let mixed = ctx.const_int_of(1, 1);
        let first = ctx.const_composite(2, vec![3, mixed, 3]);
        assert_ne!(first, 4, "a different shape reused the zero splat");
        assert_eq!(
            ctx.const_composite(2, vec![3, mixed, 3]),
            first,
            "the new shape was declared twice"
        );
        assert_eq!(
            ctx.new_globals
                .iter()
                .filter(|inst| inst.class.opcode == Op::ConstantComposite)
                .count(),
            1,
            "more composites were staged than there are distinct shapes"
        );
    }

    /// The dump names its file after the phase, and the bytes are the assembled module.
    ///
    /// The whole point of the dump is that `spirv-dis` can read it, so a name that collided across
    /// phases -- or a payload that was not a module -- would leave the trace as uninformative as the
    /// verdict string it exists to supplement.
    #[test]
    fn a_phase_dump_is_named_for_its_phase_and_holds_the_module() {
        let ctx = ctx_with_staged_pointer_type();
        let prefix = std::env::temp_dir().join(format!(
            "m2v_phase_dump_test_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        write_phase_dump(&ctx, prefix.as_os_str(), 7, "air lowering start");
        let path = prefix.with_file_name(format!(
            "{}-07-air-lowering-start.spv",
            prefix.file_name().unwrap().to_string_lossy()
        ));
        let bytes = std::fs::read(&path).expect("phase dump written");
        let _ = std::fs::remove_file(&path);
        assert_eq!(
            bytes.get(..4),
            Some(&0x0723_0203u32.to_le_bytes()[..]),
            "dump must start with the SPIR-V magic number"
        );
        assert_eq!(
            bytes.len(),
            ctx.module.assemble().len() * 4,
            "dump must be the whole assembled module"
        );
    }

    /// An unwritable prefix must not change the translation, only report itself.
    #[test]
    fn a_phase_dump_that_cannot_be_written_is_not_an_error() {
        let ctx = ctx_with_staged_pointer_type();
        let prefix = std::env::temp_dir()
            .join("m2v_phase_dump_missing_dir")
            .join("x");
        write_phase_dump(&ctx, prefix.as_os_str(), 0, "cleanup start");
    }

    #[test]
    fn a_staged_global_counts_as_declared() {
        assert_eq!(
            phase_contract_verdict(&ctx_with_staged_pointer_type()),
            Vec::<String>::new()
        );
    }

    /// The same context with the staging buffer emptied: now %2 really is undefined, and the verdict
    /// must both fire and name the id, which is the whole reason the trace is worth reading.
    #[test]
    fn a_genuinely_missing_global_is_reported_by_id() {
        let mut ctx = ctx_with_staged_pointer_type();
        ctx.new_globals.clear();
        let verdicts = phase_contract_verdict(&ctx);
        assert!(
            verdicts
                .iter()
                .any(|verdict| verdict.contains("references undefined id %2")),
            "verdict must name the missing id, got: {verdicts:?}"
        );
    }

    /// Two independent violations at once: a debug name pointing at an id nothing defines, and a
    /// variable whose result type is another variable rather than a type declaration.
    ///
    /// Lowering leaves dangling debug names behind constantly and repairs them later, so a trace
    /// that stopped at the first failure would report only the name for every phase the name
    /// survived -- and the reader would blame whichever phase happens to run after the repair.
    #[test]
    fn a_transient_debug_name_does_not_hide_the_violation_under_it() {
        let mut ctx = ctx_with_staged_pointer_type();
        ctx.module.debug_names.push(Instruction::new(
            Op::Name,
            None,
            None,
            vec![
                Operand::IdRef(9),
                Operand::LiteralString("erased".to_string()),
            ],
        ));
        // Result type %3 is the Private variable declared above, not a type.
        ctx.module.types_global_values.push(Instruction::new(
            Op::Variable,
            Some(3),
            Some(4),
            vec![Operand::StorageClass(StorageClass::Private)],
        ));
        let verdicts = phase_contract_verdict(&ctx);
        assert!(
            verdicts
                .iter()
                .any(|verdict| verdict.contains("references undefined id %9")),
            "the dangling debug name must be reported, got: {verdicts:?}"
        );
        assert!(
            verdicts
                .iter()
                .any(|verdict| verdict.contains("result type is not a type declaration")),
            "the violation under it must be reported too, got: {verdicts:?}"
        );
    }
}

/// Every owned-construction verdict against the module a phase just produced, empty when it holds.
///
/// Phases stage new type/constant declarations in `new_globals` and only splice them into the module
/// at the end. Checking the module alone would therefore report an undefined id for every phase in
/// between, which drowns out the verdict this exists to show. Merging the staged globals in
/// reproduces the module the pipeline is actually building.
///
/// All of them, not just the first, because the first is routinely the least interesting: an
/// in-flight module often carries a transient violation a later phase repairs -- a debug `OpName`
/// left pointing at an id a rewrite replaced is the common one -- and the gate's first-failure
/// answer would report only that for every phase it survives, hiding the structural violation the
/// reader is trying to locate.
fn phase_contract_verdict(ctx: &Ctx) -> Vec<String> {
    let mut module = ctx.module.clone();
    module
        .types_global_values
        .extend(ctx.new_globals.iter().cloned());
    crate::native::owned_module_failures(&module, usize::MAX)
        .into_iter()
        .map(|failure| {
            let (kind, error) = match failure {
                crate::native::OwnedModuleFailure::Invalid(error) => ("invalid", error),
                crate::native::OwnedModuleFailure::TypeConstruction(error) => {
                    ("type-construction", error)
                }
                crate::native::OwnedModuleFailure::CfgConstruction(error) => {
                    ("cfg-construction", error)
                }
                crate::native::OwnedModuleFailure::RawBufferConstruction(error) => {
                    ("raw-buffer-construction", error)
                }
            };
            format!("{kind}: {error}")
        })
        .collect()
}

/// Print whether the in-flight module satisfies the owned construction contract, tagged with the
/// phase that just finished.
///
/// This is a debugging aid, not a gate. A module part-way through lowering is *allowed* to violate
/// the contract -- several phases exist precisely to repair what an earlier one left behind -- so a
/// single bad verdict means nothing on its own. What the trace gives you is the shape of the run:
/// the phase where a violation first appears and is never repaired is the one that introduced it,
/// and the message is the one the finished module would have failed with. Without it, a contract
/// failure reported at the end says nothing about which phase produced it.
/// Write the module a phase is about to run on, as `<prefix>-<ordinal>-<phase>.spv`.
///
/// The ordinal keeps the pipeline order readable after a directory listing sorts the names, and the
/// phase words are joined with `-` so the name stays a single shell-friendly token. Errors are
/// reported and otherwise ignored: this is a diagnostic, and a translation must not change its
/// result because a dump directory was not writable.
fn write_phase_dump(ctx: &Ctx, prefix: &std::ffi::OsStr, ordinal: usize, phase: &str) {
    let slug = phase
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect::<String>();
    let mut path = prefix.to_os_string();
    path.push(format!("-{ordinal:02}-{slug}.spv"));
    let words = ctx.module.assemble();
    let bytes = words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<u8>>();
    if let Err(err) = std::fs::write(&path, bytes) {
        eprintln!("[phase-dump] {phase}: {err}");
    }
}

fn report_phase_contract(ctx: &Ctx, phase: &str) {
    let verdicts = phase_contract_verdict(ctx);
    if verdicts.is_empty() {
        eprintln!("[pass-contract] {phase}: ok");
    }
    for verdict in verdicts {
        eprintln!("[pass-contract] {phase}: {verdict}");
    }
}

/// What `transform_with_options_and_sidecar` produced: the finished module, the emit-seam sidecar
/// it consumed, and the descriptor facts that only the passes are in a position to know.
pub(crate) struct Transformed {
    pub(crate) module: Module,
    pub(crate) sidecar: crate::emit_sidecar::EmitSidecar,
    /// Bindings of descriptors the passes synthesized with no Metal argument behind them, still
    /// present at this boundary. Reflection reports these; nothing else describes them.
    pub(crate) placeholder_descriptor_bindings: Vec<u32>,
    pub(crate) null_shapes: Vec<u32>,
}

pub(crate) fn transform_with_options_and_sidecar(
    module: Module,
    emit_sidecar: crate::emit_sidecar::EmitSidecar,
    stage: Stage,
    frag: Option<&FragMeta>,
    vert: Option<&VertMeta>,
    kern: Option<&KernMeta>,
    entry_name: Option<&str>,
    options: TransformOptions,
) -> Result<Transformed, String> {
    validate_kernel_dispatch_options(stage, options)?;
    // The entry states the largest threadgroup it was compiled to run. A dispatch wider than that
    // is outside the body's own contract -- Metal sizes its threadgroup allocations and simdgroup
    // reasoning against the declared ceiling -- so emitting the requested LocalSize anyway would
    // produce a module that validates and runs a shape the source ruled out.
    if matches!(stage, Stage::Kernel | Stage::Object | Stage::Mesh) {
        if let Some(ceiling) = kern.and_then(|meta| meta.max_work_group_size) {
            let [x, y, z] = options.kernel_local_size;
            let requested = x.saturating_mul(y).saturating_mul(z);
            if requested > ceiling {
                return Err(format!(
                    "kernel LocalSize {x}x{y}x{z} is {requested} threads, past the \
                     `air.max_work_group_size` ceiling of {ceiling} this entry was compiled for"
                ));
            }
        }
    }
    if let Some(dispatch) = options.kernel_dispatch {
        dispatch.validate()?;
    }
    if !matches!(stage, Stage::Kernel) && options.kernel_dispatch.is_some() {
        return Err("kernel dispatch bounds are only valid for kernel stages".to_string());
    }
    let mut ctx = Ctx::with_options_and_sidecar(module, emit_sidecar, stage, options);
    ctx.unsurfaced_embedded_resources = match stage {
        Stage::Fragment => frag.map(|m| m.unsurfaced_embedded_resources.clone()),
        Stage::Vertex => vert.map(|m| m.unsurfaced_embedded_resources.clone()),
        Stage::Kernel | Stage::Object | Stage::Mesh => {
            kern.map(|m| m.unsurfaced_embedded_resources.clone())
        }
    }
    .unwrap_or_default();
    let retry_debug = crate::env_vars::retry_debug();
    let pass_contract = crate::env_vars::pass_contract();
    let phase_dump = crate::env_vars::phase_dump();
    // A `Cell` rather than a plain counter: the macro that bumps it expands after the last phase
    // too, and a plain `+= 1` there is an assignment nothing reads.
    let phase_ordinal = std::cell::Cell::new(0usize);
    // A macro rather than a closure so it can read `ctx.module` at the point it is written: a closure
    // capturing `&ctx` would hold a borrow across the whole pipeline, which is exactly where the
    // phases need `&mut ctx`.
    macro_rules! debug_phase {
        ($phase:expr) => {
            if retry_debug {
                eprintln!("[retry-debug] passes: {}", $phase);
            }
            if pass_contract {
                report_phase_contract(&ctx, $phase);
            }
            if let Some(prefix) = phase_dump.as_deref() {
                write_phase_dump(&ctx, prefix, phase_ordinal.get(), $phase);
            }
            phase_ordinal.set(phase_ordinal.get() + 1);
        };
    }
    // The emitter can index a single-member byte-view wrapper as if its pointer already pointed at
    // the inner aggregate. Repair that shape before any phase reads the chain; member 0 is at byte
    // offset 0, so the repair is byte-identical.
    insert_single_member_wrapper_zero(&mut ctx);
    let mut entry_idx = find_entry_index(&ctx.module, entry_name)
        .ok_or_else(|| "no entry function with a body found".to_string())?;
    debug_phase!("fragment control preparation");
    resources::fragment_control::prepare_fragment_control(&mut ctx, entry_idx)?;
    debug_phase!("cleanup start");
    // Producer-side closure already made the entry self-contained. Preserve the former residual
    // inliner's two post-splice cleanup operations at this phase.
    compose_chained_access_chains(&mut ctx, entry_idx);
    prune_unreferenced_functions(&mut ctx, entry_idx);
    entry_idx = find_entry_index(&ctx.module, entry_name)
        .ok_or_else(|| "entry vanished after helper cleanup".to_string())?;
    recover_inlined_local_pointer_fields(&mut ctx, entry_idx);
    compose_derived_access_chains(&mut ctx, entry_idx);
    neutralize_null_access_chains(&mut ctx, entry_idx);

    debug_phase!("interface start");
    // 1a) decoded params -> stage-input/resource vars and entry-body replacements. Preserve the
    //     original type snapshot for the immediately-following return rewrite.
    let input_defs = build_stage_input(&mut ctx, entry_idx, &stage, frag, vert, kern)?;
    ctx.validate_runtime_storage_image_bindings()?;
    materialize_inlined_local_pointer_field_stores(&mut ctx, entry_idx);
    // 1b) return -> output vars.
    rewrite_return(&mut ctx, entry_idx, &stage, frag, vert, &input_defs)?;
    // Turn each runtime-indexed texture-array element handle load into an OpAccessChain+OpLoad
    // into the descriptor array declared by the interface `ImageArray` binding, so the sample/query
    // lowering below sees an ordinary loaded image (no-op unless an ImageArray binding exists). Runs
    // BEFORE `recover_inlined_local_pointer_fields`, which otherwise rewrites the per-element handle
    // load into a local-pointer-field marker and severs the access chain this pass keys on.
    resources::materialize_texture_array_loads(&mut ctx, entry_idx);
    resources::materialize_sampler_array_loads(&mut ctx, entry_idx);
    hoist_function_variables(&mut ctx, entry_idx);
    // Entry texture parameters become loaded image ids only after interface binding. Replay any
    // helper-field markers that still reference those parameters before image calls lower.
    recover_inlined_local_pointer_fields(&mut ctx, entry_idx);
    // The replay above can reveal that a helper-local runtime table is populated by fixed elements
    // of one descriptor array. Re-run the materializer so it can replace that table's pointer select
    // with a descriptor-array access using the exact recorded store mapping.
    resources::materialize_texture_array_loads(&mut ctx, entry_idx);
    resources::materialize_sampler_array_loads(&mut ctx, entry_idx);
    // Resource binding must get first refusal on pointer-shaped texture handles. Only after exact
    // single-image and descriptor-array roots have been materialized may remaining private
    // placeholders be neutralized as genuinely unmodeled memory.
    neutralize_private_placeholder_access_chains(&mut ctx, entry_idx)?;
    propagate_sampler_state_aliases(&mut ctx, entry_idx);
    prepare_image_facts(&mut ctx, entry_idx)?;

    if matches!(stage, Stage::Object | Stage::Mesh) {
        mesh_stage::lower_object_mesh_stage(&mut ctx, entry_idx, &stage, kern)?;
        ctx.module.types_global_values.append(&mut ctx.new_globals);
    }
    ray_query::lower_ray_query_calls(&mut ctx, entry_idx)?;
    ctx.module.types_global_values.append(&mut ctx.new_globals);

    debug_phase!("air lowering start");
    // 2) lower residual air.* calls inside the entry function.
    ctx.phase_value_types = Some(function_value_types(&ctx, entry_idx));
    let air_lowering = lower_air_calls(&mut ctx, entry_idx);
    ctx.phase_value_types = None;
    air_lowering?;
    resources::lower_argument_lod_queries(&mut ctx, entry_idx)?;
    ctx.module.types_global_values.append(&mut ctx.new_globals);
    // The staging array an aliased explicit imageblock lives in is undefined on entry and reaches
    // no attachment on return; give it the render-target planes the alias says it IS. Runs after
    // `lower_air_calls` because it lowers implicit-imageblock intrinsics of its own.
    aliased_imageblock::lower_aliased_imageblock(
        &mut ctx,
        entry_idx,
        &stage,
        &kern
            .and_then(|meta| {
                meta.aliased_implicit_imageblock_params
                    .first()
                    .and_then(|param| meta.aliased_implicit_imageblock_planes.get(param))
            })
            .cloned()
            .unwrap_or_default(),
    )?;
    // AIR calls can materialize opaque handles after interface binding's earlier resource-wrapper
    // collapse (notably `air.get_null_texture_*`). Re-establish the same aggregate invariant for
    // those late values before any subsequent pass observes their former pointer-shaped fields.
    resources::collapse_late_pointer_and_opaque_wrappers(&mut ctx, entry_idx)?;
    recover_unique_local_pointer_field_loads(&mut ctx, entry_idx);
    recover_inlined_local_dynamic_pointer_fields(&mut ctx, entry_idx)?;
    lower_private_memory_atomics(&mut ctx, entry_idx);

    // 2c) define otherwise-undefined integer divide-by-zero side arms before drivers can materialize
    //     divergent values from guarded select expressions.
    guard_integer_division_by_zero(&mut ctx, entry_idx);

    debug_phase!("memory lowering start");
    ctx.phase_type_positions = Some(
        ctx.new_globals
            .iter()
            .enumerate()
            .filter_map(|(index, instruction)| Some((instruction.result_id?, (true, index))))
            .chain(
                ctx.module
                    .types_global_values
                    .iter()
                    .enumerate()
                    .filter_map(|(index, instruction)| {
                        Some((instruction.result_id?, (false, index)))
                    }),
            )
            .collect(),
    );
    // 2d) narrow 64-bit access-chain INDEX operands to 32-bit. NVIDIA's SPIR-V->NVVM compiler crashes
    //     when an access-chain index is a 64-bit (`%ulong`) value (a driver-fragility class), so we
    //     value-preservingly rewrite each i64 index to a 32-bit equivalent. After this the i64 index
    //     constants/types are dead and `finalize` can drop the now-unused `OpCapability Int64`.
    for function_idx in 0..ctx.module.functions.len() {
        narrow_access_chain_indices(&mut ctx, function_idx);
    }
    for function_idx in 0..ctx.module.functions.len() {
        expose_nullable_memory_bases(&mut ctx, function_idx);
    }
    compose_derived_access_chains(&mut ctx, entry_idx);
    rewrite_scalar_pointer_arithmetic_access_chains(&mut ctx, entry_idx);
    for function_idx in 0..ctx.module.functions.len() {
        drop_overindexed_zero_tail(&mut ctx, function_idx);
    }
    for function_idx in 0..ctx.module.functions.len() {
        lower_private_low_byte_word_load(&mut ctx, function_idx);
    }
    reroot_demoted_array_element_overindex(&mut ctx, entry_idx);
    remap_word_index_to_struct_member(&mut ctx, entry_idx);
    remap_overflow_word_index_to_outer_member(&mut ctx, entry_idx);
    for function_idx in 0..ctx.module.functions.len() {
        remap_dynamic_word_index_to_array_member(&mut ctx, function_idx);
    }
    for function_idx in 0..ctx.module.functions.len() {
        remap_dynamic_word_index_to_array_struct_field(&mut ctx, function_idx);
    }
    drop_writeonly_dead_local_array_stores(&mut ctx, entry_idx);
    lower_cross_member_subword_load(&mut ctx, entry_idx)?;
    lower_cross_member_subword_store(&mut ctx, entry_idx);
    lower_subword_scalar_store(&mut ctx, entry_idx);
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_strided_descent_access_chains(&mut ctx, function_idx);
    }
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_dynamic_struct_index_reinterpret(&mut ctx, function_idx)?;
    }
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_dynamic_struct_index_subword_reinterpret(&mut ctx, function_idx)?;
    }
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_dynamic_struct_index_wide_word_reinterpret(&mut ctx, function_idx)?;
    }
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_dynamic_struct_index_vector_reinterpret(&mut ctx, function_idx)?;
    }
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_dynamic_homogeneous_struct_index_load(&mut ctx, function_idx)?;
    }
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_chained_element_reinterpret(&mut ctx, function_idx)?;
    }
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_byte_buffer_chained_reinterpret(&mut ctx, function_idx)?;
    }
    // The raw-byte replay introduces PtrAccessChain byte pointers.  Decorate their common uchar
    // base type immediately below, together with every pre-existing PtrAccessChain base.
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_raw_byte_pointer_direct_loads(&mut ctx, function_idx);
    }
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_raw_byte_pointer_wide_loads(&mut ctx, function_idx);
    }
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_raw_byte_pointer_wide_stores(&mut ctx, function_idx);
    }
    // The three rewrites above reach a wide value's parts as `OpPtrAccessChain %view %k`. When the
    // base is an invalid dynamic Block view, that offset has to be folded back into the view's own
    // index before the subword rewrite can take the family -- and the rewrite has to run a second
    // time, because the parts these produce did not exist when it first ran.
    for function_idx in 0..ctx.module.functions.len() {
        fold_block_view_element_offsets(&mut ctx, function_idx);
    }
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_dynamic_struct_index_subword_reinterpret(&mut ctx, function_idx)?;
    }
    decorate_ptr_access_chain_base_strides(&mut ctx);
    // Runs AFTER the stride decoration so the byte-buffer (PtrAccessChain) widen can read the base
    // pointer's ArrayStride to prove slot contiguity.
    rewrite_reinterpret_scalar_loads(&mut ctx, entry_idx);
    rewrite_scalar_slot_array_overindex(&mut ctx, entry_idx)?;
    remodel_workgroup_flatword_aggregate(&mut ctx, entry_idx);
    remodel_workgroup_single_field_struct_array(&mut ctx, entry_idx);
    remodel_workgroup_floatarray_atomic_as_uint(&mut ctx, entry_idx)?;
    lower_private_byte_aggregate_reinterpret(&mut ctx, entry_idx)?;
    retype_private_direct_memory_placeholders(&mut ctx);
    retype_demoted_copymemory_placeholder(&mut ctx, entry_idx);
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_thread_local_aggregate_prefix_stores(&mut ctx, function_idx);
    }
    // Memory/interface rewrites above can expose a concrete pointer only after the first late
    // wrapper pass ran. Re-close the no-pointer-carrier invariant before finalization so an exact
    // insert/extract round trip cannot retain the aggregate field's stale opaque-pointer type.
    resources::collapse_late_pointer_and_opaque_wrappers(&mut ctx, entry_idx)?;
    // The newly concrete root can be a canonical raw-byte buffer block. Replay wide loads that were
    // formerly hidden behind the stale private pointer, then decorate the PtrAccessChains introduced
    // by that replay just as in the primary raw-memory phase above.
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_exact_raw_byte_block_memory(&mut ctx, function_idx);
    }
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_raw_byte_pointer_wide_loads(&mut ctx, function_idx);
    }
    rewrite_flat_scalar_ptr_access_through_vector_array(&mut ctx, entry_idx);
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_exact_raw_word_loads(&mut ctx, function_idx);
    }
    for function_idx in 0..ctx.module.functions.len() {
        rewrite_affine_raw_word_loads(&mut ctx, function_idx);
    }
    let bound_buffer_vars = ctx.bound_buffer_vars.clone();
    resources::retire_dead_pointer_projections(
        &mut ctx,
        entry_idx,
        bound_buffer_vars.iter().copied(),
    );
    decorate_ptr_access_chain_base_strides(&mut ctx);
    // Every consumer of the discarded aggregate layout has now replayed its exact byte address.
    // Release the source-only type roots so final global GC can remove that obsolete type graph.
    ctx.emit_sidecar.buffer_root_source_types.clear();
    // Late raw-memory rewrites can introduce new access chains rooted in the same unnamed,
    // null-initialized Private placeholders that represent absent optional resources. Reapply the
    // structural placeholder closure after every pointer-producing memory pass has run.
    neutralize_private_placeholder_access_chains(&mut ctx, entry_idx)?;
    // The memory phase now owns the final caller/helper access paths. Publish its synthesized type
    // dependencies and close every packed Private-vector word view before later phases can observe
    // an unrepresentable Logical access chain. A late pointer phi retains the established
    // address-domain construction, while general select fallback waits for final module construction.
    ctx.phase_type_positions = None;
    ctx.module.types_global_values.append(&mut ctx.new_globals);
    // This is the last memory phase that can expose Workgroup pointer uses. Construct the complete
    // module-wide float-as-int atomic storage graph here, including nested pointee trees and retained
    // helper functions, so final assembly never needs a generic atomic repair sweep.
    // Close liveness first: structurization can leave pure pointer phis and their access chains after
    // every observable consumer was removed. Those dead references are not part of the storage
    // contract and must not make the constructor reject an otherwise-complete live use graph.
    let preserved_pointer_facts = ctx
        .emit_sidecar
        .local_pointer_field_stores
        .iter()
        .map(|fact| fact.id)
        .collect::<HashSet<_>>();
    crate::native::eliminate_dead_pointer_values_module(&mut ctx.module, &preserved_pointer_facts);
    crate::native::construct_workgroup_atomic_floats_module(&mut ctx.module);
    crate::native::close_private_vector_word_views_module(&mut ctx.module);
    if let Some(address_table) =
        crate::native::construct_interface_cross_binding_pointer_phis_module(
            &mut ctx.module,
            ctx.descriptor_layout,
        )
    {
        ctx.interface_buffer_var(address_table);
    }
    // Cross-binding pointer construction is the final memory transform that can introduce a
    // PtrAccessChain after the primary storage/stride closure. Reapply that opcode's base-storage
    // invariant to the newly constructed address-domain graph before finalization.
    decorate_ptr_access_chain_base_strides(&mut ctx);

    debug_phase!("integer lowering start");
    // 2i) Some conformant Vulkan devices expose `shaderInt64` but execute scalar 64-bit arithmetic
    //     via a fragile native path. Rebuild add/sub/mul from 32-bit/16-bit pieces; this is the same
    //     modular result as the original `ulong` arithmetic and is structural over integer width.
    lower_scalar_i64_arithmetic_to_u32_halves(&mut ctx);

    debug_phase!("workgroup/finalize start");
    // 2g) deterministic threadgroup memory: zero-fill every Workgroup variable at kernel entry
    //     (stores of OpConstantNull + one control barrier), the candidate half of the harness's
    //     defined refinement of Metal's undefined threadgroup contents. Kernel-only: Workgroup
    //     variables exist only in compute, and the barrier is only legal there.
    if matches!(stage, Stage::Kernel | Stage::Object | Stage::Mesh) {
        workgroup::unroll_small_workgroup_atomic_loops(&mut ctx, entry_idx);
        workgroup::zero_initialize_workgroup_memory(&mut ctx, entry_idx);
    }
    if ctx.emulated_mesh_payload && matches!(stage, Stage::Object | Stage::Mesh) {
        mesh_stage::finalize_emulated_object_mesh_stage(&mut ctx, entry_idx, &stage)?;
        ctx.module.types_global_values.append(&mut ctx.new_globals);
    }
    // 2f) Drop blocks made unreachable by typed pruning and specialization. spirv-val tolerates
    //     them; SPIRV-Cross (MoltenVK) throws on them at pipeline creation. See `prune.rs`.
    prune_unreachable_blocks(&mut ctx.module);
    // 2e) A subgroup instruction read exactly once, by an OpSelect in its own block, is forwarded
    //     by SPIRV-Cross into an MSL ternary arm -- where only the lanes taking that arm execute
    //     it, silently breaking Metal's requirement that a shuffle's source lane take part in the
    //     call. Spill those results through a Function variable so the call stays a statement.
    materialize_selected_subgroup_results(&mut ctx);

    resources::sink_loop_header_texture_array_loads(&mut ctx, entry_idx);
    // Every local-pointer marker consumer has run. These facts exist only across the emitter/pass
    // seam; keeping their sentinel ids rooted through final global collection can serialize a dead
    // pointer-typed null after later type reconstruction. Retire the consumed facts before final
    // liveness is computed.
    ctx.emit_sidecar.local_pointer_field_stores.clear();
    ctx.emit_sidecar.aggregate_pointer_values.clear();
    // 3) finalize: append synthesized globals, drop dead air.* decls, add entry point + exec modes,
    //    bump the bound.
    finalize(&mut ctx, entry_idx, &stage, frag, vert, kern)?;
    // Interface finalization can replace an optional scalar parameter with a Private scalar slot
    // while retaining LLVM's zero-only GEP descent. Close those identity chains on the complete
    // interface graph before the owned type check.
    for function_idx in 0..ctx.module.functions.len() {
        drop_overindexed_zero_tail(&mut ctx, function_idx);
    }
    for function_idx in 0..ctx.module.functions.len() {
        lower_private_low_byte_word_load(&mut ctx, function_idx);
    }
    // Finalization and the interface closures above can synthesize access chains after the primary
    // memory phase. Re-establish the portable index-width invariant on every retained function at
    // the last pointer-producing boundary.
    for function_idx in 0..ctx.module.functions.len() {
        narrow_access_chain_indices(&mut ctx, function_idx);
    }
    // Run on the complete type graph: retained helper functions can carry a Workgroup aggregate
    // stride that entry-focused lowering could not see until all synthesized globals were appended.
    split_workgroup_ptr_access_chain_descent(&mut ctx, entry_idx);
    // Finalization and the last Workgroup split are pointer-producing boundaries. Seal
    // PtrAccessChain storage against the complete value graph, then publish any pointer types that
    // sealing synthesized before global liveness runs.
    decorate_ptr_access_chain_base_strides(&mut ctx);
    ctx.module.types_global_values.append(&mut ctx.new_globals);
    // `air.get_read_sampler()` and `air.get_null_texture_*()` each needed a real descriptor to type
    // their result; where nothing ever consumed that value, retract the synthesis before liveness
    // runs so the descriptor goes too.
    null_shapes::prune_dead_null_value_scaffolding(&mut ctx);
    stage_input::drop_unconsumed_placeholder_descriptor_loads(&mut ctx);
    resources::guard_argument_texel_accesses(&mut ctx)?;
    resources::protect_argument_sampling(&mut ctx)?;
    ctx.module.types_global_values.append(&mut ctx.new_globals);
    let sampler_usage_changed = resources::select_sampler_operation_usage(&mut ctx)?;
    ctx.module.types_global_values.append(&mut ctx.new_globals);
    if sampler_usage_changed {
        // A comparison-only sampler leaves the ordinary descriptor's load unused. Remove that dead
        // path before global liveness decides whether the ordinary descriptor variable exists.
        crate::native::eliminate_dead_values_module(&mut ctx.module, &HashSet::new());
        module_cleanup::drop_unreferenced_global_variables(&mut ctx.module);
    }
    resources::prune_unused_buffer_address_scaffolding(&mut ctx);
    // The closures above are the last of this boundary's instruction changes, and any of them can
    // delete a variable's last use. Re-establish global liveness against the finished bodies before
    // the collection that would otherwise root a stranded variable at its own interface entry.
    module_cleanup::drop_unreferenced_global_variables(&mut ctx.module);
    module_cleanup::gc_dead_globals(&mut ctx);
    debug_phase!("complete");

    resources::decorate_nonuniform_descriptor_accesses(&mut ctx);
    resources::lower_argument_implicit_lod(&mut ctx)?;
    ctx.module.types_global_values.append(&mut ctx.new_globals);

    null_shapes::finalize_null_shape_indices(&mut ctx)?;
    ctx.module.types_global_values.append(&mut ctx.new_globals);
    let null_shapes = ctx.null_shape_registry.all_words();
    let placeholder_descriptor_bindings = surviving_placeholder_bindings(&ctx);
    Ok(Transformed {
        module: ctx.module,
        sidecar: ctx.emit_sidecar,
        placeholder_descriptor_bindings,
        null_shapes,
    })
}

/// The bindings of the synthesized placeholder descriptors that still exist in the finished module.
///
/// A placeholder whose loads were retracted has already lost its variable to
/// `drop_unreferenced_global_variables`; asking the module which ones remain is what keeps this
/// list from claiming a descriptor that is no longer there.
fn surviving_placeholder_bindings(ctx: &Ctx) -> Vec<u32> {
    let mut bindings = ctx
        .module
        .types_global_values
        .iter()
        .filter(|instruction| instruction.class.opcode == Op::Variable)
        .filter_map(|instruction| instruction.result_id)
        .filter_map(|variable| ctx.placeholder_descriptor_vars.get(&variable).copied())
        .collect::<Vec<_>>();
    bindings.sort_unstable();
    bindings.dedup();
    bindings
}
