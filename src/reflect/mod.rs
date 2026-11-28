//! Public shader-reflection facade.
//!
//! The translator already parses everything a downstream consumer needs to bind a shader — the
//! stage-interface metadata in [`crate::meta`] (`FragMeta`/`VertMeta`/`KernMeta`) plus the selected
//! descriptor-ABI convention the stage-input/output passes apply (`crate::passes::stage_input` and
//! `crate::passes::stage_output`). Historically
//! that knowledge was DROPPED at the crate boundary: `translate_*` returned bare `Result<Vec<u8>,
//! String>`, forcing consumers to re-reflect the produced SPIR-V and re-hardcode the ABI bases.
//!
//! This module exposes that knowledge as one consumer-shaped [`ShaderReflection`] value. Interface
//! declarations come from the parser-shaped AIR metadata and the ABI constants below; buffer access
//! footprints are then derived from the final constructed SPIR-V module before its owned carrier is
//! released. The binding numbers here are the SAME ones the interface pass decorates. The default uses
//! [`RESOURCE_DESCRIPTOR_SET`] and the
//! exported default ranges; [`DescriptorLayout`] can select a complete stage-local alternative.
//! Reflection never mutates the module, so reflected and non-reflected
//! translation remain byte-identical.

use crate::float16::f16_bits_to_f32;
use crate::meta::{
    texture_shape_from_name, AirType, BufferAccess, FragMeta, FragRole, FunctionConstant, KernMeta,
    KernRole, TextureComponent, TextureDimension, TextureShape, VertMeta, VertOutRole, VertRole,
};
use crate::spirv_module::Module;

mod footprint;
mod nonwritable;

/// Decorate every descriptor the finished module provably never writes `NonWritable`.
///
/// This states a fact about the module *in* the module rather than reflecting one out of it. It
/// lives beside reflection because the buffer half of the proof is the access walk
/// `add_buffer_footprints` already performs, and two implementations of "did any instruction write
/// through this descriptor" would be two answers to drift apart. See `reflect::nonwritable` for what
/// makes each walk's silence a proof rather than an absence of evidence.
pub(crate) fn decorate_unwritten_descriptors(module: &mut Module) {
    nonwritable::decorate_unwritten_descriptors(module);
}

/// Schema version of [`ShaderReflection`]. Bump on any breaking change to the serialized shape so a
/// consumer's persisted reflection cache invalidates cleanly rather than deserializing stale fields.
///
/// Notable schema milestones (see `CHANGELOG.md` for release-level history):
///
/// v2 added the core consumer-readiness fields — per-binding typed
/// `texture_shape` (dimension/arrayed/multisampled/component/writable/storage_format) and
/// `embedded_source`; stage-level `vertex_builtins`, `imageblock_layouts`, `function_constants`, and
/// the source `datalayout`; plus fragment/vertex buffer `address_space`/`declared_size` population.
///
/// v3 reports AIR-embedded constexpr samplers as `StaticSampler` bindings with their decoded state.
///
/// v4 adds conservative buffer extent classes, all-stage buffer type names / declared sizes, and
/// declared buffer access (including write-only).
///
/// v5 adds the Metal argument-encoder index for embedded argument-buffer textures.
///
/// v6 adds descriptor counts and fixed texture-handle array lengths.
///
/// v7 exposes kernel stage-input attributes as reflected read-only buffer resources, including both
/// their AIR attribute location and the shared synthetic Metal/Vulkan buffer slot.
///
/// v14 exposes device buffers embedded in AIR argument buffers and their nested Metal resource
/// index, enabling consumers to encode the Metal handle and populate the Vulkan device address.
/// v18 preserves each function constant's Metal ABI type encoding so consumers can bind exact
/// signed scalar/vector values rather than guessing from LLVM's signless integer types.
///
/// v21 adds conservative static and invocation-strided buffer access footprints. The footprint is
/// derived from the same finished owned SPIR-V module that supplies the returned bytes.
///
/// v22 replaces the overlapping 32-wide descriptor bases with checked, non-overlapping resource
/// bands and reserves a separate high range for translator-owned descriptors.
/// v24 records caller-provided runtime storage-image format specialization and the exact explicit
/// SPIR-V format (or formatless `Unknown`) emitted for each Metal texture index.
/// v25 extends that runtime specialization contract to writable textures embedded in argument
/// buffers, keyed by their reflected synthetic resource index.
/// v26 rejects component-incompatible runtime formats at the metadata-only reflection boundary,
/// matching executable translation's specialization contract.
/// v27 records the versioned effective descriptor layout used by the returned SPIR-V.
/// v28 records the original kernel dispatch-bound contract.
/// v29 makes that per-dispatch push-constant grid the safe default for every kernel; whole-workgroup
/// dispatch is now an explicit caller assertion.
/// v30 replaces surplus-invocation culling with exact boundary-region decomposition. Exact-thread
/// kernels expose three local-size specialization constants and a complete logical-grid payload.
/// v31 reports implicit imageblock render-target planes at every stage whose module carries the
/// `air.load/store.implicit_imageblock.*` intrinsics, not only in kernels. The interface pass
/// materializes the plane from the call, which is a property of the body rather than of the stage.
/// Reflected translation also reports the buffer-address table the finished module declares instead
/// of the one an AIR text scan predicted.
/// v37 reports a buffer member AIR names without describing as `AirType::Opaque { size }`. Earlier
/// versions reported every such member as a 32-bit `Float`, which named a type AIR never stated and
/// understated members of any other size.
/// v38 decides `reflect_sanitized`'s buffer-address table with the emitter's own device-address
/// predicate instead of an AIR text scan. Over 2880 corpus sources the scan disagreed with the
/// finished module 63 times and the predicate disagrees 8 times; reflected translation, which reads
/// the table off the module, is unchanged.
/// v40 reports a fixed `array<texture..., N>` at its declared length `N` rather than at the
/// descriptor-ABI ceiling, and the module declares the same `OpTypeArray`. Both now derive from
/// `TextureShape::descriptor_count`. Only a runtime `array_ref`, whose length is not in the type
/// name, still reports the ceiling.
/// v41 stops reporting a constexpr sampler the finished module does not bind. A state no sample
/// reads leaves a variable nothing references, which the module drops; reflection still asked a
/// consumer to create a `VkSampler` there. 112 such bindings in 60 of the 2880-source sample.
/// v42 reports a function-constant-gated `air.sampler` argument as the descriptor it is, in every
/// stage. The fragment decode always did; kernel and vertex read the wrapped role through a
/// promoted-role list that named `texture` but not `sampler`, so the same declaration produced a
/// texture descriptor and no sampler descriptor. 9 such arguments in 6 of 14579 local corpus
/// sources are kernel or vertex.
/// v43 reports a function-constant-gated `air.vertex_output` as the varying it is. A vertex return
/// struct and the fragment parameter list it feeds are one Metal declaration compiled twice, and
/// the two are linked by `Location`; the fragment decode read a gated member as a varying and the
/// vertex output decode dropped it, so every varying declared behind a gated one was numbered one
/// lower on the vertex side. 106 of 14579 local corpus sources declare the shape that shifts.
/// v44 reports a function-constant-gated `air.vertex_input` as the attribute it is. The wrapper
/// says when a parameter is live, not whether it exists; the vertex decode read its roles through a
/// resource-promotion list that named no stage-input role, so the argument became no input variable
/// at all and reflection omitted the attribute an application had to bind. 573 such arguments in 89
/// of 14579 local corpus sources; 59 attributes gained in 15 of the 2880-source sample, none lost.
/// v45 reports a function-constant-gated `air.stage_in` as the descriptor-backed stream it is. The
/// kernel decode collapsed it to the wrapper, so the parameter lowered to `OpUndef` and the kernel
/// read nothing where the runtime had a vertex stream. 120 such arguments in 52 of 14579 local
/// corpus sources; 12 of the 2880-source sample gain 24 `KernelStageInput` bindings and the same 24
/// descriptors in the module.
/// v46 stops reporting a texture whose Metal slot is a function-constant RUNNING SUM and whose own
/// gate this module's initializers drive to zero. The sum is that argument's slot only while the
/// argument is one the variant enables; for one it leaves out the global holds a LIVE argument's
/// slot, so reflection named two different textures at one Metal index and the module decorated both
/// with one descriptor. 338 of 14579 local corpus sources emitted a colliding slot; 92 remain, and
/// those either state the shared slot as a literal (Metal's mutually exclusive alternatives) or are
/// degenerate for a reason of their own.
/// v47 folds the ordered `icmp` predicates and the remaining integer opcodes in an AIR static
/// initializer, so a function-constant gate built from one is answered rather than guessed. An
/// unevaluated predicate reads as "not enabled by default", and two corpus fragment shaders
/// reported -- and emitted -- NO color attachment at all because their only `air.render_target` sat
/// behind an `icmp ult`. 648 of the 10938 `icmp`s in the local corpus's static initializers are
/// ordered comparisons.
/// v48 derives the footprint of a descriptor the finished module never declares from the module's
/// ADDRESSING MODEL rather than from what AIR declared about the buffer. Under Logical addressing
/// every access reaches memory through a declared variable, so a binding with no variable executes
/// zero bytes; the previous fallback only said that for a binding AIR already called `Unused` and
/// answered `has_unbounded_access` for every other one. Measured over 2880 corpus sources, 2261
/// reflected descriptors are absent from their module and 704 of them carried a non-`Unused`
/// declared access; 251 of those, in 144 modules, are in modules that lower no pointer to a device
/// address and are therefore provably untouched. `PhysicalStorageBuffer64` modules are unchanged:
/// there a device address can reach a buffer that has no descriptor.
/// v49 gives a descriptor the finished Logical module never declares the ACCESS its own footprint
/// already proves. v48 answered zero bytes for exactly this binding while `access` kept AIR's
/// declared `ReadOnly`/`ReadWrite`, so one function reported two incompatible facts about the same
/// resource: nothing can reach a binding with no variable, and a consumer staging or barriering it
/// on the strength of that access is serving an access the module cannot perform. Measured over the
/// 2659 of 2880 sampled corpus sources that translate, 407 reflected buffer descriptors in 182
/// modules carried a non-`Unused` access with no variable to reach them. `PhysicalStorageBuffer64`
/// modules are unchanged, for the same reason v48 left their footprint conservative.
/// v50 reads a static sampler's `lod_min_clamp` from the whole 16-bit half AIR stores at bits
/// 24-39 of `words[0]`, not from the byte at 32-39 with a zero low byte assumed. Compiling one
/// kernel per `constexpr sampler` option with metalfe-32023.883 shows the low byte is the encoding
/// and not padding: `lod_clamp(3.7f, 4.0f)` emits the half `0x4366`, which v49 read as 3.5.
/// **Measured reach over the 14579-source corpus: zero.** All 5499 static-sampler sites hold
/// `lod_min_clamp` 0, so no reflection this corpus can produce changes; this is the field's
/// derivation being made right rather than a reflection any local module reads differently.
/// v51 widens the signed storage-image default to 16 bits for a `<short` texture, mirroring the
/// `<ushort` branch that already widened the unsigned one. A `texture2d<short, write>` was
/// decorated `Rgba8i` -- an 8-bit storage image for a 16-bit texture -- so every component a
/// shader wrote through it was truncated to the signed byte range, and the reflected
/// `storage_format` named the truncating format as though it were the right one.
/// **Measured reach over the 14579-source corpus: 5 modules change SPIR-V and reflection, 0 change
/// status.** The same fact is derived a second time from the intrinsic name in resource discovery,
/// which is corrected to match; that branch has zero reach today, so it is parity, not the fix.
/// v52 removes the four-byte floor on a struct's alignment in `spirv_size_align`, the third and last
/// copy of one rule -- `9993cca8` took it out of `raw_size_align` and `1c2d724d` out of
/// `memcpy_size_align`. `struct { short a[5]; uchar b[7]; }` is 17 bytes of members aligned to 2, so
/// Metal's sizeof is 18, and Metal states it twice: `air.arg_type_size, i32 18` on the buffer and
/// `sizeof` inside the shader. The floor made it 20, which became the buffer's `OpDecorate
/// ArrayStride 20`, so every element but the zeroth was addressed two bytes per record too far
/// along; the reflected footprints were rounded up to match.
/// **Measured reach over the 14579-source corpus: 59 modules change SPIR-V, 11 change reflection, 0
/// change status.** Device-proven by the authored case
/// `a-record-whose-size-is-not-a-multiple-of-four`, which is MoltenVK Mismatch before and Match
/// after with only `src/layout.rs` different between the two runs.
/// v54 surfaces one embedded resource per element of a C-array argument-buffer member. AIR states a
/// member's length in its `air.struct_type_info` tuple's `array_len` slot, and for a C array that is
/// the ONLY statement of it -- the type name is the element type and the node's
/// `air.location_index` count operand stays `1`. `device half4* bufs[2] [[id(12)]]` is two device
/// addresses at ids 12 and 13 in consecutive 8-byte slots, and only the first was named, so a
/// consumer left the second slot unwritten and a runtime index into the member read an address
/// nothing populated. A texture array is NOT repeated in `argument_buffer_fields`: `01003197` gave
/// `EmbeddedTexture::array_length` its count and every consumer derives the elements from that.
/// **Measured reach over the 14579-source corpus: 0 modules change SPIR-V, 2 change reflection, 0
/// change status.**
/// v55 reports the ACCESS the walk saw, not the walk's answer ORed onto AIR's declaration, wherever
/// the walk is provably complete. `widen_access` only ever widens because a store through a device
/// address it cannot attribute would be missed -- but that risk has a boundary, and the boundary was
/// already being computed. Under Logical addressing, with no pointer rooted at the descriptor
/// escaping into an operand slot the walk does not model, there is nowhere else for an access to
/// come from, and that is the same proof under which the module now decorates the descriptor
/// `NonWritable` (`d1e8e223`). Reporting the wider answer beside that decoration made one function
/// state two incompatible facts: the module told the driver the buffer is read-only while
/// reflection told the consumer to stage it, barrier it, and read it back. AIR's `air.read_write`
/// on a buffer the body only stores to describes the parameter, not the program.
/// **Measured reach over the 14579-source corpus: 2258 buffer bindings in 1727 modules change
/// access -- 1846 `ReadWrite`->`WriteOnly`, 388 `ReadWrite`->`ReadOnly`, 21 `WriteOnly`->`Unused`,
/// 3 `ReadOnly`->`Unused`. No SPIR-V, no other reflected field, and no status changes.**
/// v56 adds descriptor-backed flat argument-buffer sampler fields and their owner coordinates.
/// v57 adds token-backed image dimensions without requiring a typed image descriptor.
/// v58 guards token-backed texel reads and writes before loading an image descriptor, and retracts
/// embedded texture/sampler reflection entries whose descriptors the final module discarded.
/// v60 allocates constexpr sampler reflection after token-backed argument samplers leave the stage
/// descriptor band, matching the bindings emitted for mixed static and dynamic resource graphs.
/// v61 distinguishes float, unsigned and signed null sampling descriptors in argument table ABI 5.
/// v63 distinguishes ordinary and comparison sampler descriptors and marks GPU argument tables
/// whose sampler array carries both representations.
/// v64 adds the ABI 8 sampler-coordinate contract: dynamic direct samplers read a stage-local
/// 32-word flag SSBO at binding 674, GPU argument-table version 8 appends one flag word per sampler
/// token, and static pixel samplers use normalized coordinate conversion in shader code.
/// v66 retains AIR-declared argument-buffer roots after opaque resource graph lowering.
pub const REFLECTION_VERSION: u32 = 66;

/// Size in bytes of the twelve tightly packed `u32` values used by exact-thread dispatches: thread
/// grid, thread base, threadgroup base, and total threadgroup grid (three dimensions each).
pub const KERNEL_DISPATCH_PUSH_CONSTANT_SIZE: u32 = 48;

/// Vulkan specialization-constant ids which select the exact local size of a decomposed dispatch
/// region. Consumers must specialize all three values when creating each region pipeline.
pub const KERNEL_LOCAL_SIZE_SPEC_IDS: [u32; 3] = [0, 1, 2];

/// Default byte offset of the exact-thread dispatch-region payload.
pub const DEFAULT_KERNEL_DISPATCH_PUSH_CONSTANT_OFFSET: u32 = 0;

/// Reflected byte range occupied by the dynamic kernel grid in Vulkan push-constant storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KernelDispatchPushConstantRange {
    pub offset: u32,
    pub size: u32,
}

/// How a translated compute kernel obtains the exact Metal execution grid.
///
/// Vulkan gives one pipeline a fixed workgroup size. Metal `dispatchThreads` can make each boundary
/// workgroup smaller, so exact-thread launches are decomposed into at most eight rectangular
/// regions. Each region gets its exact local size plus logical thread and threadgroup bases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum KernelDispatch {
    /// The caller used whole workgroups. `[[threads_per_grid]]` is derived as
    /// `NumWorkgroups * LocalSize`, and no invocation cull is needed.
    Workgroups,
    /// A fixed Metal `dispatchThreads` grid baked into this module.
    ThreadsFixed { threads_per_grid: [u32; 3] },
    /// A Metal `dispatchThreads` grid selected at dispatch time.
    ThreadsDynamic { offset: u32 },
}

impl KernelDispatch {
    /// Safe default for a kernel whose per-dispatch launch form is not fixed at translation time.
    pub const fn safe_default() -> Self {
        Self::ThreadsDynamic {
            offset: DEFAULT_KERNEL_DISPATCH_PUSH_CONSTANT_OFFSET,
        }
    }
}

impl KernelDispatch {
    pub fn validate(self) -> Result<(), String> {
        let offset = match self {
            Self::Workgroups => return Ok(()),
            Self::ThreadsFixed { .. } => DEFAULT_KERNEL_DISPATCH_PUSH_CONSTANT_OFFSET,
            Self::ThreadsDynamic { offset } => offset,
        };
        if offset % 4 != 0 {
            return Err(format!(
                "kernel grid push-constant offset {offset} is not 4-byte aligned"
            ));
        }
        offset
            .checked_add(KERNEL_DISPATCH_PUSH_CONSTANT_SIZE)
            .ok_or_else(|| "kernel grid push-constant range overflows u32".to_string())?;
        Ok(())
    }

    /// Push-constant byte range the consumer must make visible to the compute stage.
    pub const fn push_constant_range(self) -> Option<KernelDispatchPushConstantRange> {
        match self {
            Self::ThreadsDynamic { offset }
                if offset
                    .checked_add(KERNEL_DISPATCH_PUSH_CONSTANT_SIZE)
                    .is_some() =>
            {
                Some(KernelDispatchPushConstantRange {
                    offset,
                    size: KERNEL_DISPATCH_PUSH_CONSTANT_SIZE,
                })
            }
            Self::ThreadsFixed { .. } => Some(KernelDispatchPushConstantRange {
                offset: DEFAULT_KERNEL_DISPATCH_PUSH_CONSTANT_OFFSET,
                size: KERNEL_DISPATCH_PUSH_CONSTANT_SIZE,
            }),
            Self::Workgroups => None,
            Self::ThreadsDynamic { .. } => None,
        }
    }

    /// Build the exact sequence of Vulkan dispatch regions for this Metal launch.
    pub fn plan(
        self,
        nominal_local_size: [u32; 3],
        dynamic_threads_per_grid: Option<[u32; 3]>,
    ) -> Result<KernelDispatchPlan, String> {
        if nominal_local_size.contains(&0) {
            return Err("kernel local-size dimensions must be non-zero".to_string());
        }
        let threads_per_grid = match self {
            Self::Workgroups => {
                return Err("whole-workgroup dispatches do not use an exact-thread plan".to_string())
            }
            Self::ThreadsFixed { threads_per_grid } => {
                if dynamic_threads_per_grid.is_some_and(|grid| grid != threads_per_grid) {
                    return Err(
                        "runtime thread grid does not match fixed kernel dispatch".to_string()
                    );
                }
                threads_per_grid
            }
            Self::ThreadsDynamic { .. } => dynamic_threads_per_grid
                .ok_or_else(|| "dynamic kernel dispatch requires a thread grid".to_string())?,
        };
        KernelDispatchPlan::new(threads_per_grid, nominal_local_size)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KernelDispatchRegion {
    pub local_size: [u32; 3],
    pub group_count: [u32; 3],
    pub thread_base: [u32; 3],
    pub threadgroup_base: [u32; 3],
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KernelDispatchPlan {
    pub threads_per_grid: [u32; 3],
    pub threadgroups_per_grid: [u32; 3],
    pub regions: Vec<KernelDispatchRegion>,
}

impl KernelDispatchPlan {
    /// Encode one returned region's complete push-constant payload.
    pub fn push_constants(&self, region: KernelDispatchRegion) -> [u32; 12] {
        let mut words = [0; 12];
        words[0..3].copy_from_slice(&self.threads_per_grid);
        words[3..6].copy_from_slice(&region.thread_base);
        words[6..9].copy_from_slice(&region.threadgroup_base);
        words[9..12].copy_from_slice(&self.threadgroups_per_grid);
        words
    }

    fn new(threads_per_grid: [u32; 3], nominal_local_size: [u32; 3]) -> Result<Self, String> {
        let threadgroups_per_grid = std::array::from_fn(|dimension| {
            threads_per_grid[dimension].div_ceil(nominal_local_size[dimension])
        });
        let mut regions = Vec::with_capacity(8);
        for mask in 0_u8..8 {
            let mut local_size = nominal_local_size;
            let mut group_count = [0; 3];
            let mut thread_base = [0; 3];
            let mut threadgroup_base = [0; 3];
            let mut nonempty = true;
            for dimension in 0..3 {
                let full = threads_per_grid[dimension] / nominal_local_size[dimension];
                let tail = threads_per_grid[dimension] % nominal_local_size[dimension];
                if mask & (1 << dimension) == 0 {
                    group_count[dimension] = full;
                } else if tail == 0 {
                    nonempty = false;
                } else {
                    local_size[dimension] = tail;
                    group_count[dimension] = 1;
                    thread_base[dimension] = full * nominal_local_size[dimension];
                    threadgroup_base[dimension] = full;
                }
                nonempty &= group_count[dimension] != 0;
            }
            if nonempty {
                regions.push(KernelDispatchRegion {
                    local_size,
                    group_count,
                    thread_base,
                    threadgroup_base,
                });
            }
        }
        Ok(Self {
            threads_per_grid,
            threadgroups_per_grid,
            regions,
        })
    }
}

/// Version of the descriptor-layout contract and its default values.
pub const DESCRIPTOR_LAYOUT_VERSION: u32 = 1;

/// Default descriptor set for every Metal-facing resource.
pub const RESOURCE_DESCRIPTOR_SET: u32 = 0;

/// One half-open descriptor-binding band. `binding(index)` projects a Metal resource index into the
/// selected ABI band; out-of-band indices remain unsupported
/// instead of saturating into another resource class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DescriptorBindingRange {
    pub start: u32,
    pub end: u32,
}

impl DescriptorBindingRange {
    pub const fn from_base_count(base: u32, count: u32) -> Result<Self, DescriptorLayoutError> {
        match base.checked_add(count) {
            Some(end) => Ok(Self { start: base, end }),
            None => Err(DescriptorLayoutError::RangeOverflow { base, count }),
        }
    }

    pub const fn binding(self, index: u32) -> Option<u32> {
        let Some(width) = self.end.checked_sub(self.start) else {
            return None;
        };
        if index < width {
            Some(self.start + index)
        } else {
            None
        }
    }

    pub const fn contains(self, binding: u32) -> bool {
        binding >= self.start && binding < self.end
    }

    pub const fn len(self) -> Option<u32> {
        self.end.checked_sub(self.start)
    }

    pub const fn is_empty(self) -> bool {
        self.start == self.end
    }
}

/// Descriptor binding base for `[[buffer(n)]]` resources: the binding is the Metal buffer index `n`
/// directly (range `0..32`).
pub const BUFFER_BINDING_BASE: u32 = 0;
pub const BUFFER_BINDING_RANGE: DescriptorBindingRange =
    DescriptorBindingRange { start: 0, end: 32 };
/// Descriptor binding base for `[[texture(n)]]` resources: binding = `TEXTURE_BINDING_BASE + n`.
pub const TEXTURE_BINDING_BASE: u32 = 32;
/// Number of texture argument-table entries exposed by the Metal ABI. This source limit is
/// independent of the selected descriptor layout's capacity.
pub const TEXTURE_ARGUMENT_COUNT: u32 = 128;
pub const TEXTURE_ARGUMENT_COUNT_USIZE: usize = TEXTURE_ARGUMENT_COUNT as usize;
pub const TEXTURE_BINDING_RANGE: DescriptorBindingRange = DescriptorBindingRange {
    start: TEXTURE_BINDING_BASE,
    end: TEXTURE_BINDING_BASE + TEXTURE_ARGUMENT_COUNT,
};
/// Descriptor binding base for `[[sampler(n)]]` resources: binding = `SAMPLER_BINDING_BASE + n`.
pub const SAMPLER_BINDING_BASE: u32 = TEXTURE_BINDING_RANGE.end;
pub const SAMPLER_BINDING_RANGE: DescriptorBindingRange = DescriptorBindingRange {
    start: SAMPLER_BINDING_BASE,
    end: 192,
};
/// The comparison representation of sampler `n` occupies `n + 576` in the same stage-local set.
pub const COMPARISON_SAMPLER_BINDING_OFFSET: u32 = 576;
pub const COMPARISON_SAMPLER_BINDING_BASE: u32 =
    SAMPLER_BINDING_BASE + COMPARISON_SAMPLER_BINDING_OFFSET;
pub const COMPARISON_SAMPLER_BINDING_RANGE: DescriptorBindingRange = DescriptorBindingRange {
    start: COMPARISON_SAMPLER_BINDING_BASE,
    end: COMPARISON_SAMPLER_BINDING_BASE + SAMPLER_ARGUMENT_COUNT + 16,
};
/// Stage-local read-only SSBO carrying one runtime coordinate-flag word per sampler-band entry.
pub const SAMPLER_COORDINATE_FLAGS_BINDING: u32 = 674;
/// GFX-ring emulated Object+Mesh set-0 read-only SSBO: `{ obj_grid_x, obj_grid_y, obj_grid_z, payload_stride_bytes }`.
pub const MESH_EMULATED_GRID_PARAMS_BINDING: u32 = 673;
/// GFX-ring emulated Object+Mesh set-0 SSBO holding `N * (payload_stride_bytes / 4)` payload words.
pub const MESH_EMULATED_PAYLOAD_BINDING: u32 = 674;
/// GFX-ring emulated Object set-0 write-only SSBO holding `N` `VkDrawMeshTasksIndirectCommandEXT` (3x u32) entries.
pub const MESH_EMULATED_INDIRECT_BINDING: u32 = 675;
/// Stage-local read-only SSBO carrying the RT `primitiveDataBuffer` lookup table header (`[33 x u64]`, 264 bytes).
pub const RT_PRIM_DATA_BINDING: u32 = 676;

/// Align an emulated Object+Mesh payload size up to a 16-byte stride (minimum 16 bytes).
pub const fn align_up_emulated_payload_stride(byte_size: u32) -> u32 {
    let min_bytes = if byte_size < 16 { 16 } else { byte_size };
    (min_bytes + 15) & !15
}
/// Number of sampler argument-table entries exposed by the Metal ABI. The remainder of
/// [`SAMPLER_BINDING_RANGE`] is reserved for synthesized static samplers.
pub const SAMPLER_ARGUMENT_COUNT: u32 = 16;
pub const SAMPLER_ARGUMENT_COUNT_USIZE: usize = SAMPLER_ARGUMENT_COUNT as usize;
/// Descriptor binding base for `[[color(n)]]` framebuffer-fetch inputs (Vulkan input attachments):
/// binding = `COLOR_INPUT_BINDING_BASE + n`.
pub const COLOR_INPUT_BINDING_BASE: u32 = SAMPLER_BINDING_RANGE.end;
pub const COLOR_INPUT_BINDING_RANGE: DescriptorBindingRange = DescriptorBindingRange {
    start: COLOR_INPUT_BINDING_BASE,
    end: 200,
};
/// Descriptor binding base for implicit imageblock render-target planes. Each attachment occupies
/// three storage-image bindings, one for AIR data rates 0 (default), 1 (color), and 2 (sample).
pub const IMAGEBLOCK_BINDING_BASE: u32 = COLOR_INPUT_BINDING_RANGE.end;
pub const IMAGEBLOCK_DATA_RATE_STRIDE: u32 = 3;
pub const IMAGEBLOCK_BINDING_RANGE: DescriptorBindingRange = DescriptorBindingRange {
    start: IMAGEBLOCK_BINDING_BASE,
    end: 224,
};
/// Descriptor binding base for custom fragment `[[imageblock_data]]` master fields. Each master
/// member occupies one storage-image binding, preserving independent formats and raster-order
/// groups without conflating custom tile data with color-attachment imageblocks.
pub const FRAGMENT_IMAGEBLOCK_BINDING_BASE: u32 = IMAGEBLOCK_BINDING_RANGE.end;
pub const FRAGMENT_IMAGEBLOCK_BINDING_RANGE: DescriptorBindingRange = DescriptorBindingRange {
    start: FRAGMENT_IMAGEBLOCK_BINDING_BASE,
    end: 480,
};
/// Descriptor band for Metal textures emitted as Vulkan storage images. Sampled and storage
/// images are distinct Vulkan descriptor types, so even conditional AIR arguments cannot share the
/// sampled-texture binding for the same Metal index.
pub const STORAGE_TEXTURE_BINDING_BASE: u32 = FRAGMENT_IMAGEBLOCK_BINDING_RANGE.end;
pub const STORAGE_TEXTURE_BINDING_RANGE: DescriptorBindingRange = DescriptorBindingRange {
    start: STORAGE_TEXTURE_BINDING_BASE,
    end: STORAGE_TEXTURE_BINDING_BASE + TEXTURE_ARGUMENT_COUNT,
};
/// Start of the default translator-owned descriptor range (currently direct-buffer address tables),
/// after every fixed Metal-facing band.
pub const SYNTHETIC_BINDING_BASE: u32 = 640;

/// Complete descriptor layout selected for one independently translated stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DescriptorLayout {
    pub version: u32,
    pub set: u32,
    pub buffers: DescriptorBindingRange,
    pub sampled_textures: DescriptorBindingRange,
    pub samplers: DescriptorBindingRange,
    pub color_inputs: DescriptorBindingRange,
    pub imageblocks: DescriptorBindingRange,
    pub fragment_imageblocks: DescriptorBindingRange,
    pub storage_textures: DescriptorBindingRange,
    pub synthetic: DescriptorBindingRange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorLayoutError {
    UnsupportedVersion {
        actual: u32,
        expected: u32,
    },
    ReversedRange {
        class: &'static str,
        start: u32,
        end: u32,
    },
    OverlappingRanges {
        left: &'static str,
        left_range: DescriptorBindingRange,
        right: &'static str,
        right_range: DescriptorBindingRange,
    },
    RangeOverflow {
        base: u32,
        count: u32,
    },
}

impl std::fmt::Display for DescriptorLayoutError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedVersion { actual, expected } => write!(
                formatter,
                "descriptor layout version {actual} is unsupported; expected {expected}"
            ),
            Self::ReversedRange { class, start, end } => write!(
                formatter,
                "descriptor layout {class} range [{start},{end}) is reversed"
            ),
            Self::OverlappingRanges {
                left,
                left_range,
                right,
                right_range,
            } => write!(
                formatter,
                "descriptor layout ranges {left} [{},{}) and {right} [{},{}) overlap",
                left_range.start, left_range.end, right_range.start, right_range.end
            ),
            Self::RangeOverflow { base, count } => write!(
                formatter,
                "descriptor binding range base {base} plus count {count} overflows u32"
            ),
        }
    }
}

impl std::error::Error for DescriptorLayoutError {}

pub const DEFAULT_DESCRIPTOR_LAYOUT: DescriptorLayout = DescriptorLayout {
    version: DESCRIPTOR_LAYOUT_VERSION,
    set: RESOURCE_DESCRIPTOR_SET,
    buffers: BUFFER_BINDING_RANGE,
    sampled_textures: TEXTURE_BINDING_RANGE,
    samplers: SAMPLER_BINDING_RANGE,
    color_inputs: COLOR_INPUT_BINDING_RANGE,
    imageblocks: IMAGEBLOCK_BINDING_RANGE,
    fragment_imageblocks: FRAGMENT_IMAGEBLOCK_BINDING_RANGE,
    storage_textures: STORAGE_TEXTURE_BINDING_RANGE,
    synthetic: DescriptorBindingRange {
        start: SYNTHETIC_BINDING_BASE,
        end: SYNTHETIC_BINDING_BASE + 32,
    },
};

impl Default for DescriptorLayout {
    fn default() -> Self {
        DEFAULT_DESCRIPTOR_LAYOUT
    }
}

impl DescriptorLayout {
    pub fn validate(self) -> Result<(), DescriptorLayoutError> {
        if self.version != DESCRIPTOR_LAYOUT_VERSION {
            return Err(DescriptorLayoutError::UnsupportedVersion {
                actual: self.version,
                expected: DESCRIPTOR_LAYOUT_VERSION,
            });
        }
        let ranges = [
            ("buffers", self.buffers),
            ("sampled textures", self.sampled_textures),
            ("samplers", self.samplers),
            ("color inputs", self.color_inputs),
            ("imageblocks", self.imageblocks),
            ("fragment imageblocks", self.fragment_imageblocks),
            ("storage textures", self.storage_textures),
            ("synthetic descriptors", self.synthetic),
        ];
        for (name, range) in ranges {
            if range.start > range.end {
                return Err(DescriptorLayoutError::ReversedRange {
                    class: name,
                    start: range.start,
                    end: range.end,
                });
            }
        }
        for (index, (left_name, left)) in ranges.iter().copied().enumerate() {
            if left.is_empty() {
                continue;
            }
            for (right_name, right) in ranges.iter().copied().skip(index + 1) {
                if !right.is_empty() && left.start < right.end && right.start < left.end {
                    return Err(DescriptorLayoutError::OverlappingRanges {
                        left: left_name,
                        left_range: left,
                        right: right_name,
                        right_range: right,
                    });
                }
            }
        }
        Ok(())
    }

    pub const fn buffer_binding(self, index: u32) -> Option<u32> {
        self.buffers.binding(index)
    }

    pub const fn sampled_texture_binding(self, index: u32) -> Option<u32> {
        self.sampled_textures.binding(index)
    }

    pub const fn storage_texture_binding(self, index: u32) -> Option<u32> {
        self.storage_textures.binding(index)
    }

    pub const fn sampler_binding(self, index: u32) -> Option<u32> {
        if index < SAMPLER_ARGUMENT_COUNT {
            self.samplers.binding(index)
        } else {
            None
        }
    }

    pub const fn color_input_binding(self, index: u32) -> Option<u32> {
        self.color_inputs.binding(index)
    }

    pub const fn imageblock_binding(self, attachment: u32, data_rate: u32) -> Option<u32> {
        if data_rate >= IMAGEBLOCK_DATA_RATE_STRIDE {
            return None;
        }
        let Some(offset) = attachment.checked_mul(IMAGEBLOCK_DATA_RATE_STRIDE) else {
            return None;
        };
        let Some(offset) = offset.checked_add(data_rate) else {
            return None;
        };
        self.imageblocks.binding(offset)
    }

    pub const fn fragment_imageblock_binding(self, member: u32) -> Option<u32> {
        self.fragment_imageblocks.binding(member)
    }
}

// The default-layout descriptor binding for one Metal resource index.
//
// Each of these is the same question [`DescriptorLayout`] answers for an arbitrary layout, asked of
// [`DEFAULT_DESCRIPTOR_LAYOUT`], and it is asked through that type rather than spelled again over
// the range constants the default layout is built from. Reflection assigns default bindings first
// and `apply_descriptor_layout` rewrites them for a caller-selected layout, so the two answers are
// compared against each other on every reconfigured module: a second spelling here is a second
// place for the sampler-argument bound, or a band's extent, to be stated differently.

pub const fn buffer_resource_binding(index: u32) -> Option<u32> {
    DEFAULT_DESCRIPTOR_LAYOUT.buffer_binding(index)
}

pub const fn texture_resource_binding(index: u32) -> Option<u32> {
    DEFAULT_DESCRIPTOR_LAYOUT.sampled_texture_binding(index)
}

pub const fn storage_texture_resource_binding(index: u32) -> Option<u32> {
    DEFAULT_DESCRIPTOR_LAYOUT.storage_texture_binding(index)
}

pub const fn sampler_resource_binding(index: u32) -> Option<u32> {
    DEFAULT_DESCRIPTOR_LAYOUT.sampler_binding(index)
}

pub const fn comparison_sampler_resource_binding(index: u32) -> Option<u32> {
    match DEFAULT_DESCRIPTOR_LAYOUT.sampler_binding(index) {
        Some(binding) => Some(binding + COMPARISON_SAMPLER_BINDING_OFFSET),
        None => None,
    }
}

pub const fn color_input_resource_binding(index: u32) -> Option<u32> {
    DEFAULT_DESCRIPTOR_LAYOUT.color_input_binding(index)
}

/// Storage-image descriptor used to emulate one implicit imageblock render-target/data-rate plane.
pub const fn imageblock_resource_binding(attachment: u32, data_rate: u32) -> Option<u32> {
    DEFAULT_DESCRIPTOR_LAYOUT.imageblock_binding(attachment, data_rate)
}

pub const fn fragment_imageblock_resource_binding(master_member: u32) -> Option<u32> {
    FRAGMENT_IMAGEBLOCK_BINDING_RANGE.binding(master_member)
}

/// AIR address space 1 = device memory (`device`) — a descriptor-backed storage buffer.
pub const ADDRESS_SPACE_DEVICE: u32 = 1;
/// AIR address space 2 = constant memory (`constant` / `const device`) — a read-only buffer.
pub const ADDRESS_SPACE_CONSTANT: u32 = 2;
/// AIR address space 3 = threadgroup memory. A `[[buffer(n)]]` in this space becomes a Workgroup
/// `OpVariable` and consumes NO descriptor (its [`ResourceBinding::descriptor`] is `None`).
pub const ADDRESS_SPACE_THREADGROUP: u32 = 3;
/// Number of threadgroup-buffer argument-table entries exposed by the Metal ABI
/// (`air.max_threadgroup_buffers` is 31, so indices run 0..=30). Threadgroup buffers take no
/// descriptor, so this bounds the runtime-length specialization table rather than a binding band.
pub const THREADGROUP_BUFFER_ARGUMENT_COUNT: u32 = 32;
pub const THREADGROUP_BUFFER_ARGUMENT_COUNT_USIZE: usize =
    THREADGROUP_BUFFER_ARGUMENT_COUNT as usize;

/// The shader stage of a reflected module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ShaderStage {
    Vertex,
    TessellationEvaluation,
    Fragment,
    Kernel,
    Object,
    Mesh,
}

impl From<crate::passes::Stage> for ShaderStage {
    fn from(stage: crate::passes::Stage) -> Self {
        match stage {
            crate::passes::Stage::Vertex => ShaderStage::Vertex,
            crate::passes::Stage::Fragment => ShaderStage::Fragment,
            crate::passes::Stage::Kernel => ShaderStage::Kernel,
            crate::passes::Stage::Object => ShaderStage::Object,
            crate::passes::Stage::Mesh => ShaderStage::Mesh,
        }
    }
}

/// The kind of a bound shader resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ResourceKind {
    /// A `[[buffer(n)]]` device/constant buffer. Bound at `BUFFER_BINDING_BASE + n`.
    Buffer,
    /// A `[[buffer(n)]]` in threadgroup address space — a Workgroup variable, no descriptor.
    ThreadgroupBuffer,
    /// A kernel `[[stage_in]]` attribute array. `metal_index` is the synthetic Metal buffer slot,
    /// and `stage_input_location` is its AIR attribute location.
    KernelStageInput,
    /// A `[[texture(n)]]` sampled image. Bound at `TEXTURE_BINDING_BASE + n`.
    Texture,
    /// A runtime-indexed texture descriptor array. See [`ResourceBinding::access`] to select the
    /// sampled- or storage-texture binding band.
    TextureArray,
    /// A write-capable storage image (`texture` with `access::write` or `access::read_write`). Bound
    /// at `STORAGE_TEXTURE_BINDING_BASE + n`.
    StorageImage,
    /// A `[[sampler(n)]]`. Bound at `SAMPLER_BINDING_BASE + n`.
    Sampler,
    /// An AIR-embedded constexpr sampler. It has no Metal argument index and is populated from
    /// [`ResourceBinding::static_sampler`] at the reflected descriptor location.
    StaticSampler,
    /// A `[[color(n)]]` framebuffer-fetch input (Vulkan input attachment). Bound at
    /// `COLOR_INPUT_BINDING_BASE + n`.
    ColorInput,
    /// A host-populated StorageBuffer shadow of an opaque acceleration structure. Bound at the
    /// resource's Metal buffer index.
    AccelerationStructureShadow,
    /// A hardware `SPV_KHR_ray_query` acceleration structure (`OpTypeAccelerationStructureKHR`),
    /// bound as `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR` at `BUFFER_BINDING_BASE + n`.
    AccelerationStructure,
    /// An authored primitive acceleration structure. Metal binds the native object. Its descriptor
    /// is present only when Vulkan intersection lowering consumes the triangle-geometry shadow.
    PrimitiveAccelerationStructure,
    /// An authored Metal visible-function table resolved during dependency linking. It consumes no
    /// Vulkan descriptor after indirect calls are specialized to linked functions.
    VisibleFunctionTable,
    /// An authored Metal intersection-function table resolved during dependency linking.
    IntersectionFunctionTable,
    /// A texture embedded inside an `air.indirect_buffer` argument buffer, surfaced as a standalone
    /// sampled or storage image in the corresponding texture binding band.
    EmbeddedArgBufferTexture,
    /// A flat sampler field surfaced as a descriptor; embedded_source identifies its owner.
    EmbeddedArgBufferSampler,
    /// A device buffer embedded inside an `air.indirect_buffer`. The Vulkan module dereferences the
    /// device address written into the owner field, so this consumes no descriptor of its own.
    EmbeddedArgBufferBuffer,
    /// Synthesized table of Vulkan buffer device addresses indexed by Metal buffer location. Used
    /// by the BDA retry tier for direct device-buffer parameters.
    BufferAddressTable,
    /// Translator-owned read-only StorageBuffer holding runtime sampler-coordinate flags.
    ///
    /// Bit 0 of word `n` selects Metal pixel coordinates for the direct sampler resources whose
    /// ordinary binding is `SAMPLER_BINDING_BASE + n`; the matching comparison binding maps to the
    /// same word. Bit zero means normalized coordinates.
    SamplerCoordinateFlags,
    /// ABI 9 readonly sampler flags followed by 64 stage-local null-shape remap words.
    StageResourceMetadata,
    /// A placeholder sampled image the translator binds for `air.get_null_texture_*()`, at the first
    /// binding in the sampled-texture band no Metal texture claims.
    ///
    /// No Metal argument corresponds to it. It exists because a function-constant-gated optional
    /// attachment still has to yield a texture handle, and it is reported only when the shader
    /// actually reads through that handle -- an unread one is retracted during translation. A
    /// consumer must bind an image of [`ResourceBinding::texture_shape`] here; what it contains is
    /// not observed, since Metal's null texture reads as zero.
    SynthesizedNullTexture,
    /// A placeholder sampler the translator binds for `air.get_read_sampler()`, at the first binding
    /// in the sampler band no Metal sampler claims.
    ///
    /// No Metal argument corresponds to it. It exists because AIR threads a sampler pointer into
    /// the sampler-less `texture.read(coord)`, and it is reported only when something consumes that
    /// value -- otherwise it is retracted during translation. A consumer must bind a sampler here.
    SynthesizedReadSampler,
    /// Emulated GFX-ring Object+Mesh read-only grid/stride parameters SSBO (set 0, binding 673).
    MeshEmulatedGridParams,
    /// Emulated GFX-ring Object+Mesh payload SSBO (set 0, binding 674).
    MeshEmulatedPayload,
    /// Emulated GFX-ring Object indirect draw command SSBO (set 0, binding 675).
    MeshEmulatedIndirect,
    /// Translator-owned read-only StorageBuffer holding the RT `primitiveDataBuffer` table header (`[33 x u64]`, set 0, binding 676).
    RTPrimDataTable,
}

/// The descriptor location the interface pass decorates a resource with. Absent for resources that
/// consume no descriptor (threadgroup buffers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DescriptorLocation {
    pub set: u32,
    pub binding: u32,
    /// Number of descriptors occupied at this binding. Top-level texture-handle arrays use the
    /// reflected ABI capacity, embedded fixed arrays use their exact length, and scalar resources
    /// use `1`.
    pub count: u32,
}

/// Per-binding access classification. Populated at translate time from Metal's declared access and
/// tightened by specialized-entry parameter attributes (`readnone`, `readonly`, `writeonly`).
/// Ambiguous device buffers retain the conservative declared result or `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ResourceAccess {
    /// The specialized entry does not dereference this buffer. Its descriptor may still be bound,
    /// but no buffer contents need to be staged for this shader invocation.
    Unused,
    /// A buffer read but never written by the shader.
    ReadOnly,
    /// A buffer written but never read by the shader.
    WriteOnly,
    /// A buffer both read and written by the shader, or conservatively declared for both.
    ReadWrite,
    /// A sampled texture (`OpTypeImage Sampled=1`), read through a sampler.
    Sampled,
    /// A storage image (`OpTypeImage Sampled=2`), read/written directly.
    Storage,
}

/// Conservative byte-extent classification for a buffer binding.
///
/// Consumers may narrow a staged buffer window only for [`BufferExtent::Object`]. `Unbounded` and
/// `Unknown` both require retaining the complete caller-provided window. Every classification is an
/// over-approximation: an uncertain pointer must never be reported as a bounded object, because an
/// understated extent silently corrupts shader reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BufferExtent {
    /// AIR declares a reference-like object whose reachable extent is exactly `bytes`.
    Object { bytes: u32 },
    /// AIR declares a pointer/array element size but carries no array length.
    Unbounded,
    /// The metadata does not distinguish a bounded object from an unbounded pointer.
    Unknown,
}

/// Conservative byte footprint of every memory access rooted at one reflected buffer descriptor.
///
/// A consumer may narrow staging to the union of [`Self::static_ranges`] and the ranges obtained by
/// bounding [`Self::strided_accesses`] only when [`Self::has_unbounded_access`] is false. A true
/// unbounded flag means at least one reachable dereference could not be expressed by this schema;
/// the complete caller-provided buffer window must then remain available.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BufferFootprint {
    /// Coalesced half-open byte ranges whose addresses are independent of draw/dispatch indices.
    pub static_ranges: Vec<BufferByteRange>,
    /// Accesses whose byte address is an affine expression of stable Vulkan invocation builtins.
    pub strided_accesses: Vec<BufferStridedAccess>,
    /// Whether any access rooted at this binding could not be represented conservatively above.
    pub has_unbounded_access: bool,
}

/// One half-open byte interval `[offset, offset + size)` in a buffer binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BufferByteRange {
    pub offset: u64,
    pub size: u64,
}

/// One buffer access at `base_offset + sum(index * stride)`, spanning `access_size` bytes.
///
/// Terms are sorted by [`BufferIndexSource`] and duplicate sources are combined. The expression is
/// deliberately limited to stable invocation inputs whose bounds a draw/dispatch consumer knows;
/// data-dependent indices are reported through [`BufferFootprint::has_unbounded_access`] instead.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BufferStridedAccess {
    pub base_offset: u64,
    pub access_size: u64,
    pub terms: Vec<BufferStrideTerm>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BufferStrideTerm {
    /// Draw/dispatch index used by this address term.
    pub source: BufferIndexSource,
    /// Bytes added to the address for each increment of `source`.
    pub stride: u64,
}

/// Stable draw/dispatch index that participates in a reflected affine buffer address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BufferIndexSource {
    VertexIndex,
    InstanceIndex,
    GlobalInvocationIdX,
    GlobalInvocationIdY,
    GlobalInvocationIdZ,
    LocalInvocationIdX,
    LocalInvocationIdY,
    LocalInvocationIdZ,
    WorkgroupIdX,
    WorkgroupIdY,
    WorkgroupIdZ,
    LocalInvocationIndex,
}

/// Minification or magnification filtering encoded in an AIR constexpr sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SamplerFilter {
    Nearest,
    Linear,
    Bicubic,
}

/// Mipmap filtering encoded in an AIR constexpr sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SamplerMipFilter {
    None,
    Nearest,
    Linear,
}

/// Texture-coordinate addressing encoded in an AIR constexpr sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SamplerAddressMode {
    ClampToZero,
    ClampToEdge,
    Repeat,
    MirroredRepeat,
    ClampToBorder,
}

/// Coordinate convention encoded in an AIR constexpr sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SamplerCoordinates {
    Normalized,
    Pixel,
}

/// Comparison mode encoded in an AIR constexpr sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SamplerCompareFunction {
    None,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,
    Always,
    Never,
}

/// Border color encoded in an AIR constexpr sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SamplerBorderColor {
    TransparentBlack,
    OpaqueBlack,
    OpaqueWhite,
}

/// Reduction mode encoded in an AIR constexpr sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SamplerReduction {
    WeightedAverage,
    Minimum,
    Maximum,
}

/// Fully decoded AIR constexpr sampler state.
///
/// The raw words remain available for forward-compatible diagnostics. Consumers should use the
/// typed fields and reject unsupported modes rather than reinterpret the AIR ABI themselves.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StaticSamplerState {
    pub min_filter: SamplerFilter,
    pub mag_filter: SamplerFilter,
    pub mip_filter: SamplerMipFilter,
    pub address_mode_s: SamplerAddressMode,
    pub address_mode_t: SamplerAddressMode,
    pub address_mode_r: SamplerAddressMode,
    pub coordinates: SamplerCoordinates,
    pub compare_function: SamplerCompareFunction,
    pub max_anisotropy: u32,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub border_color: SamplerBorderColor,
    pub reduction: SamplerReduction,
    pub lod_bias: f32,
    pub raw_words: [u64; 2],
}

/// Pipeline-provided state for one dynamically bound Metal sampler.
///
/// AIR carries the sampler's Metal index but not the state selected when the pipeline is created.
/// Supplying this state lets translation replace operations that Vulkan forbids with an
/// unnormalized-coordinate sampler by equivalent shader-side image fetches. Unlike
/// [`StaticSamplerState`], this has no AIR-encoded raw words because it comes from the caller.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuntimeSamplerState {
    pub min_filter: SamplerFilter,
    pub mag_filter: SamplerFilter,
    pub mip_filter: SamplerMipFilter,
    pub address_mode_s: SamplerAddressMode,
    pub address_mode_t: SamplerAddressMode,
    pub address_mode_r: SamplerAddressMode,
    pub coordinates: SamplerCoordinates,
    pub compare_function: SamplerCompareFunction,
    pub max_anisotropy: u32,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub border_color: SamplerBorderColor,
    pub reduction: SamplerReduction,
    pub lod_bias: f32,
}

impl RuntimeSamplerState {
    /// Reject pipeline-provided state the sampler lowering cannot reproduce, before translation
    /// mutates anything. The emulation constraints live on [`StaticSamplerState`] -- the type the
    /// lowering actually consumes -- so caller-supplied and AIR-encoded state answer to one rule.
    pub(crate) fn validate(self) -> Result<(), String> {
        if self.max_anisotropy == 0 {
            return Err("runtime sampler max_anisotropy must be at least 1".into());
        }
        if !self.lod_min_clamp.is_finite()
            || !self.lod_max_clamp.is_finite()
            || !self.lod_bias.is_finite()
        {
            return Err("runtime sampler LOD bounds and bias must be finite".into());
        }
        if self.lod_min_clamp > self.lod_max_clamp {
            return Err(format!(
                "runtime sampler minimum LOD {} exceeds maximum LOD {}",
                self.lod_min_clamp, self.lod_max_clamp
            ));
        }
        self.lowering_state().validate_lowering()
    }

    /// Project pipeline-provided state into the sampler-lowering representation shared by the
    /// translator and consumers that create the matching Vulkan sampler. `raw_words` is zeroed
    /// because runtime state has no AIR constexpr encoding.
    pub fn lowering_state(self) -> StaticSamplerState {
        StaticSamplerState {
            min_filter: self.min_filter,
            mag_filter: self.mag_filter,
            mip_filter: self.mip_filter,
            address_mode_s: self.address_mode_s,
            address_mode_t: self.address_mode_t,
            address_mode_r: self.address_mode_r,
            coordinates: self.coordinates,
            compare_function: self.compare_function,
            max_anisotropy: self.max_anisotropy,
            lod_min_clamp: self.lod_min_clamp,
            lod_max_clamp: self.lod_max_clamp,
            border_color: self.border_color,
            reduction: self.reduction,
            lod_bias: self.lod_bias,
            raw_words: [0; 2],
        }
    }
}

impl StaticSamplerState {
    /// The state a consumer must bind for a [`ResourceKind::SynthesizedReadSampler`].
    ///
    /// This descriptor answers to no Metal argument -- the translator invents it because SPIR-V has
    /// no cube texel fetch (`OpImageFetch` forbids `Dim Cube`) and no sampler-free LOD query, so a
    /// texel READ that AIR spells exactly becomes a SAMPLE, and a sample needs a sampler. It is
    /// only equal to the read AIR asked for when that sampler filters nothing: nearest at both
    /// magnification and minification, nearest between mip levels, and no LOD bias. The cube
    /// direction is built to pass through the exact centre of the named texel, so nearest returns
    /// that texel's bytes unchanged -- and a LINEAR sampler bound here silently returns a blend of
    /// four texels instead, in a module that validates, binds and reflects cleanly.
    ///
    /// Addressing is clamp-to-edge, which for a cube direction and a normalized in-range coordinate
    /// never selects a different texel than any other mode; it is named so the descriptor has one
    /// answer rather than a caller's choice. `raw_words` is zero because no AIR constexpr encodes
    /// this sampler -- the same convention [`RuntimeSamplerState::lowering_state`] uses.
    pub const fn synthesized_read_sampler() -> Self {
        Self {
            min_filter: SamplerFilter::Nearest,
            mag_filter: SamplerFilter::Nearest,
            mip_filter: SamplerMipFilter::Nearest,
            address_mode_s: SamplerAddressMode::ClampToEdge,
            address_mode_t: SamplerAddressMode::ClampToEdge,
            address_mode_r: SamplerAddressMode::ClampToEdge,
            coordinates: SamplerCoordinates::Normalized,
            // What AIR's own constexpr default decodes to, so this state reads like every other
            // sampler in the reflection. Neither field can move a result: the translator only ever
            // samples through this descriptor at an explicit LOD with a nearest mip filter.
            compare_function: SamplerCompareFunction::Never,
            max_anisotropy: 1,
            lod_min_clamp: 0.0,
            lod_max_clamp: 65504.0,
            border_color: SamplerBorderColor::TransparentBlack,
            reduction: SamplerReduction::WeightedAverage,
            lod_bias: 0.0,
            raw_words: [0; 2],
        }
    }
}

/// One runtime sampler state applied to every AIR sampler parameter at the same Metal index.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuntimeSamplerSpecialization {
    pub metal_index: u32,
    pub state: RuntimeSamplerState,
}

/// Concrete storage-image format supplied by the pipeline for a dynamically bound Metal texture.
///
/// Most formats have an exact SPIR-V `ImageFormat`. `Bgra8Unorm` deliberately does not: SPIR-V has
/// no BGRA storage-image format token, so it can be used only through `ImageFormat::Unknown` when the
/// host exposes the operation-specific formatless storage-image features.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RuntimeStorageImageFormat {
    R8Unorm,
    Rgba8Unorm,
    Bgra8Unorm,
    R16Float,
    Rg16Float,
    Rg32Float,
    Rgba16Float,
    R32Float,
    Rgba32Float,
    R16Uint,
    R32Uint,
    Rgba8Uint,
    Rgba16Uint,
    Rgba32Uint,
    R32Sint,
    Rgba8Sint,
    Rgba16Sint,
    Rgba32Sint,
}

impl RuntimeStorageImageFormat {
    pub(crate) fn component(self) -> crate::meta::TextureComponent {
        use crate::meta::TextureComponent;
        match self {
            Self::R8Unorm
            | Self::Rgba8Unorm
            | Self::Bgra8Unorm
            | Self::R16Float
            | Self::Rg16Float
            | Self::Rg32Float
            | Self::Rgba16Float
            | Self::R32Float
            | Self::Rgba32Float => TextureComponent::Float,
            Self::R16Uint
            | Self::R32Uint
            | Self::Rgba8Uint
            | Self::Rgba16Uint
            | Self::Rgba32Uint => TextureComponent::Uint,
            Self::R32Sint | Self::Rgba8Sint | Self::Rgba16Sint | Self::Rgba32Sint => {
                TextureComponent::Sint
            }
        }
    }

    pub(crate) fn explicit_format(self) -> Option<crate::meta::TextureFormat> {
        use crate::meta::TextureFormat;
        match self {
            Self::R8Unorm => Some(TextureFormat::R8),
            Self::Rgba8Unorm => Some(TextureFormat::Rgba8),
            Self::R16Float => Some(TextureFormat::R16f),
            Self::Rg16Float => Some(TextureFormat::Rg16f),
            Self::Rg32Float => Some(TextureFormat::Rg32f),
            Self::Rgba16Float => Some(TextureFormat::Rgba16f),
            Self::R32Float => Some(TextureFormat::R32f),
            Self::Rgba32Float => Some(TextureFormat::Rgba32f),
            Self::R16Uint => Some(TextureFormat::R16ui),
            Self::R32Uint => Some(TextureFormat::R32ui),
            Self::Rgba8Uint => Some(TextureFormat::Rgba8ui),
            Self::Rgba16Uint => Some(TextureFormat::Rgba16ui),
            Self::Rgba32Uint => Some(TextureFormat::Rgba32ui),
            Self::R32Sint => Some(TextureFormat::R32i),
            Self::Rgba8Sint => Some(TextureFormat::Rgba8i),
            Self::Rgba16Sint => Some(TextureFormat::Rgba16i),
            Self::Rgba32Sint => Some(TextureFormat::Rgba32i),
            Self::Bgra8Unorm => None,
        }
    }

    pub(crate) fn supports_atomics(self) -> bool {
        matches!(self, Self::R32Uint | Self::R32Sint)
    }
}

/// Host features relevant to one runtime storage-image specialization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuntimeStorageImageCapabilities {
    /// The runtime format supports Vulkan storage-image usage.
    pub storage_image: bool,
    /// The runtime format supports storage-image atomics.
    pub storage_image_atomic: bool,
    /// `shaderStorageImageReadWithoutFormat` is enabled on the target device.
    pub read_without_format: bool,
    /// `shaderStorageImageWriteWithoutFormat` is enabled on the target device.
    pub write_without_format: bool,
}

/// Pipeline-provided state for one dynamically bound Metal storage texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuntimeStorageImageState {
    pub format: RuntimeStorageImageFormat,
    pub capabilities: RuntimeStorageImageCapabilities,
}

impl RuntimeStorageImageState {
    pub(crate) fn validate(self) -> Result<(), String> {
        if !self.capabilities.storage_image {
            return Err(format!(
                "runtime format {:?} lacks storage-image format support",
                self.format
            ));
        }
        Ok(())
    }
}

/// One runtime storage-image specialization reflected alongside the executable SPIR-V.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuntimeStorageImageSpecialization {
    /// Metal texture index for a top-level binding, or the translator-assigned synthetic index
    /// reported by the matching `EmbeddedArgBufferTexture` binding.
    pub metal_index: u32,
    pub state: RuntimeStorageImageState,
    /// Exact explicit SPIR-V format, or `None` when the emitted `OpTypeImage` uses `Unknown`.
    pub spirv_format: Option<crate::meta::TextureFormat>,
}

impl StaticSamplerState {
    /// Decode the two `i64` words AIR stores for a `constexpr sampler`.
    ///
    /// The complete bit map, so that what is read and what is not are both stated rather than
    /// implied by the shifts below. Every field below is what the Metal frontend emits for the
    /// matching `constexpr sampler` option, measured one option at a time; the table lives in
    /// `every_metal_constexpr_sampler_option_decodes_to_what_the_frontend_emits`. Counts are over
    /// the 5499 static-sampler sites in the 14579-source corpus.
    ///
    /// | `words[0]` | Field |
    /// |---|---|
    /// | 0-2, 3-5, 6-8 | `address_mode_s` / `_t` / `_r` |
    /// | 9-10, 11-12, 13-14 | `mag_filter` / `min_filter` / `mip_filter` |
    /// | 15 | `coordinates` |
    /// | 16-19 | `compare_function` |
    /// | 20-23 | `max_anisotropy - 1` |
    /// | 24-39 | `lod_min_clamp` half |
    /// | 40-55 | `lod_max_clamp` half |
    /// | 56-57, 58-59 | `border_color` / `reduction` |
    /// | 60-62 | **not read** (always zero) |
    /// | 63 | **not read**; set on every sampler the 2.6.0 frontend emits and none the 2.8.0 one does |
    ///
    /// | `words[1]` | Field |
    /// |---|---|
    /// | 0-15 | `lod_bias` half, which the `bias(f)` option sets |
    /// | 16-63 | **not read** (always zero) |
    ///
    /// Bit 63 is not a sampler property: the metalfe-32023.850 frontend (`air.version` 2.6.0, which
    /// spells the state as one `i64`) sets it on every sampler it emits and metalfe-32023.884
    /// (2.8.0, `[2 x i64]`) never does, so ignoring it is a conclusion rather than a gap.
    /// An unrecognized *enum code* in a field this does read is
    /// a different matter and returns `Err`, since the alternative would be inventing a filter or
    /// address mode. `raw_words` is retained so a consumer can act on a bit this does not decode.
    pub(crate) fn from_air_words(words: [u64; 2]) -> Result<Self, String> {
        let word = words[0];
        let border_color = match (word >> 56) & 0x3 {
            0 => SamplerBorderColor::TransparentBlack,
            1 => SamplerBorderColor::OpaqueBlack,
            2 => SamplerBorderColor::OpaqueWhite,
            value => return Err(format!("unsupported AIR sampler border-color code {value}")),
        };
        let address = |shift: u32| match (word >> shift) & 0x7_u64 {
            0 if border_color != SamplerBorderColor::TransparentBlack => {
                Ok(SamplerAddressMode::ClampToBorder)
            }
            0 => Ok(SamplerAddressMode::ClampToZero),
            1 => Ok(SamplerAddressMode::ClampToEdge),
            2 => Ok(SamplerAddressMode::Repeat),
            3 => Ok(SamplerAddressMode::MirroredRepeat),
            value => Err(format!("unsupported AIR sampler address code {value}")),
        };
        let filter = |shift: u32| match (word >> shift) & 0x3_u64 {
            0 => Ok(SamplerFilter::Nearest),
            1 => Ok(SamplerFilter::Linear),
            2 => Ok(SamplerFilter::Bicubic),
            value => Err(format!("unsupported AIR sampler filter code {value}")),
        };
        let mip_filter = match (word >> 13) & 0x3 {
            0 => SamplerMipFilter::None,
            1 => SamplerMipFilter::Nearest,
            2 => SamplerMipFilter::Linear,
            value => return Err(format!("unsupported AIR sampler mip-filter code {value}")),
        };
        let coordinates = match (word >> 15) & 0x1 {
            0 => SamplerCoordinates::Normalized,
            _ => SamplerCoordinates::Pixel,
        };
        let compare_function = match (word >> 16) & 0xf {
            0 => SamplerCompareFunction::None,
            1 => SamplerCompareFunction::Less,
            2 => SamplerCompareFunction::LessEqual,
            3 => SamplerCompareFunction::Greater,
            4 => SamplerCompareFunction::GreaterEqual,
            5 => SamplerCompareFunction::Equal,
            6 => SamplerCompareFunction::NotEqual,
            7 => SamplerCompareFunction::Always,
            8 => SamplerCompareFunction::Never,
            value => {
                return Err(format!(
                    "unsupported AIR sampler compare-function code {value}"
                ))
            }
        };
        let reduction = match (word >> 58) & 0x3 {
            0 => SamplerReduction::WeightedAverage,
            1 => SamplerReduction::Minimum,
            2 => SamplerReduction::Maximum,
            value => return Err(format!("unsupported AIR sampler reduction code {value}")),
        };
        let min_half = ((word >> 24) & 0xffff) as u16;
        let max_half = ((word >> 40) & 0xffff) as u16;
        let bias_half = (words[1] & 0xffff) as u16;
        Ok(Self {
            min_filter: filter(11)?,
            mag_filter: filter(9)?,
            mip_filter,
            address_mode_s: address(0)?,
            address_mode_t: address(3)?,
            address_mode_r: address(6)?,
            coordinates,
            compare_function,
            max_anisotropy: (((word >> 20) & 0xf) as u32) + 1,
            lod_min_clamp: f16_bits_to_f32(min_half),
            lod_max_clamp: f16_bits_to_f32(max_half),
            border_color,
            reduction,
            lod_bias: f16_bits_to_f32(bias_half),
            raw_words: words,
        })
    }

    /// Reject state the sampler lowering cannot reproduce exactly.
    ///
    /// Vulkan has no unnormalized-coordinate sampler with Metal's semantics, so a
    /// `coord::pixel` sampler is emulated with shader-side image fetches at level zero. Anything
    /// the fetch cannot express has to fail the translation rather than be silently dropped: the
    /// emitted module would sample the right texture with the wrong filter, the wrong anisotropy,
    /// or the wrong border, and validate either way.
    ///
    /// Both sources of sampler state answer to this: pipeline-provided state through
    /// [`RuntimeSamplerState::validate`], and AIR's constexpr encoding where the static sampler is
    /// lowered. Two copies of these rules drift, and they had -- the caller's copy refused a LOD
    /// maximum the AIR path accepted 531 times over the corpus.
    pub(crate) fn validate_lowering(self) -> Result<(), String> {
        if self.coordinates != SamplerCoordinates::Pixel {
            return Ok(());
        }
        if self.min_filter != self.mag_filter {
            return Err(
                "pixel-coordinate samplers with mixed min/mag filters are unsupported because AIR does not expose the pipeline derivative state needed to select the filter"
                    .into(),
            );
        }
        if self.mip_filter == SamplerMipFilter::Linear {
            return Err(
                "pixel-coordinate samplers with linear mip filtering are unsupported".into(),
            );
        }
        if self.max_anisotropy > 1 {
            return Err("pixel-coordinate sampler anisotropy cannot be emulated exactly".into());
        }
        if self.lod_bias != 0.0 {
            return Err("pixel-coordinate sampler LOD bias cannot be emulated exactly".into());
        }
        // Only the minimum matters. The fetch reads level zero, so a minimum above zero excludes
        // the level the emulation reads; a maximum cannot, since it is never below the minimum.
        // Metal's default maximum is the half-precision limit rather than zero -- 531 of the 535
        // pixel-coordinate static samplers in the corpus carry exactly that -- so demanding zero
        // rejected the ordinary case.
        if self.lod_min_clamp != 0.0 {
            return Err(format!(
                "pixel-coordinate sampler minimum LOD clamp {} excludes the level zero the emulation reads",
                self.lod_min_clamp
            ));
        }
        if self.reduction != SamplerReduction::WeightedAverage {
            return Err("pixel-coordinate sampler min/max reduction is unsupported".into());
        }
        if self.border_color != SamplerBorderColor::TransparentBlack
            && [
                self.address_mode_s,
                self.address_mode_t,
                self.address_mode_r,
            ]
            .contains(&SamplerAddressMode::ClampToBorder)
        {
            return Err(
                "pixel-coordinate samplers support only transparent-black border emulation".into(),
            );
        }
        Ok(())
    }

    pub(crate) fn uses_pixel_nearest(self) -> bool {
        self.uses_pixel_coordinates()
            && self.min_filter == SamplerFilter::Nearest
            && self.mag_filter == SamplerFilter::Nearest
    }

    pub(crate) fn uses_linear_filter(self) -> bool {
        self.min_filter == SamplerFilter::Linear && self.mag_filter == SamplerFilter::Linear
    }

    pub(crate) fn uses_bicubic_filter(self) -> bool {
        self.min_filter == SamplerFilter::Bicubic && self.mag_filter == SamplerFilter::Bicubic
    }

    pub(crate) fn uses_pixel_coordinates(self) -> bool {
        self.coordinates == SamplerCoordinates::Pixel
    }

    pub(crate) fn spatial_clamps_to_zero(self, dimension: usize) -> bool {
        match self.spatial_address_mode(dimension) {
            Some(SamplerAddressMode::ClampToZero) => true,
            Some(SamplerAddressMode::ClampToBorder) => {
                self.border_color == SamplerBorderColor::TransparentBlack
            }
            _ => false,
        }
    }

    pub(crate) fn spatial_address_mode(self, dimension: usize) -> Option<SamplerAddressMode> {
        [
            self.address_mode_s,
            self.address_mode_t,
            self.address_mode_r,
        ]
        .get(dimension)
        .copied()
    }
}

/// The argument-buffer source of a translator-synthesized embedded texture: which
/// `air.indirect_buffer` kernel argument carries it and at what byte offset the texture handle sits.
/// Only the translator knows this mapping (the guest stream never names the synthetic texture), so a
/// consumer needs it to source/seed the texture the synthetic binding reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EmbeddedArgBuffer {
    /// Kernel parameter index of the owning `air.indirect_buffer`.
    pub buffer_param_index: u32,
    /// Kernel parameter index of the owning `air.indirect_buffer` argument.
    pub buffer_index: u32,
    /// Byte offset of the texture handle within the argument-buffer struct.
    pub field_offset: u32,
    /// Zero-based member ordinal used by the LLVM GEP that loads this handle.
    pub field_ordinal: u32,
    /// Metal argument-encoder index (`[[id(n)]]`) of the texture field.
    pub argument_index: u32,
    /// Nested Metal `[[buffer(n)]]` location when this field is an `air.buffer` resource handle.
    /// Consumers write that buffer's native handle/address into the owner argument buffer.
    pub resource_buffer_index: Option<u32>,
}

/// One bound shader resource: its Metal index, descriptor location, and any decoded layout facts.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ResourceBinding {
    pub kind: ResourceKind,
    /// The Metal resource index (`n` in `[[buffer(n)]]`/`[[texture(n)]]`/`[[sampler(n)]]`), or the
    /// synthetic index for an embedded argument-buffer texture or sampler.
    pub metal_index: u32,
    /// The SPIR-V descriptor location, or `None` for a resource that consumes no descriptor.
    pub descriptor: Option<DescriptorLocation>,
    /// For a sampler used by both ordinary and comparison operations: the comparison descriptor.
    ///
    /// The primary descriptor then stays in the ordinary sampler band. A comparison-only sampler
    /// reports its comparison binding as `descriptor` and leaves this field absent.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub comparison_descriptor: Option<DescriptorLocation>,
    /// The entry-parameter index this resource came from (SPIR-V `OpFunctionParameter` order), when
    /// applicable. `None` for synthesized resources, including embedded textures and samplers.
    pub param_index: Option<u32>,
    /// AIR attribute location for [`ResourceKind::KernelStageInput`]; `None` otherwise.
    pub stage_input_location: Option<u32>,
    /// For a buffer: the raw AIR address space (1 = device, 2 = constant, 3 = threadgroup). `None`
    /// for non-buffers or when metadata does not carry it.
    pub address_space: Option<u32>,
    /// For a buffer: the declared AIR argument byte size, when the metadata carries one.
    pub declared_size: Option<u32>,
    /// For a buffer: whether AIR bounds the binding to one object or leaves its array extent open.
    /// `None` for non-buffer resources.
    pub extent: Option<BufferExtent>,
    /// Final-module byte footprint for descriptor-backed `Buffer`, `KernelStageInput`, and
    /// `AccelerationStructureShadow` resources. `None` for other resources, threadgroup memory, and
    /// metadata-only reflection that did not translate a SPIR-V module.
    pub footprint: Option<BufferFootprint>,
    /// For a buffer with `air.struct_type_info`: the reconstructed AIR aggregate layout.
    pub type_layout: Option<AirType>,
    /// The AIR argument type name (`texture2d<uint, read>`, a struct name, `char`, …), when carried.
    pub type_name: Option<String>,
    /// For a texture binding: the decoded shape (dimensionality, arrayed, multisampled, component,
    /// access qualifier), so a consumer need not re-parse the type name or walk the emitted
    /// `OpTypeImage`. `None` for non-textures / when no type name was carried.
    pub texture_shape: Option<TextureShape>,
    /// Owner argument and field offset for embedded texture, sampler, and buffer resources.
    /// `None` for resources that do not originate in an argument-buffer field.
    pub embedded_source: Option<EmbeddedArgBuffer>,
    /// Declared or structurally tightened access classification; `None` when AIR does not provide
    /// enough information for a conservative classification.
    pub access: Option<ResourceAccess>,
    /// Decoded AIR state for [`ResourceKind::StaticSampler`]; `None` for every other kind.
    pub static_sampler: Option<StaticSamplerState>,
}

impl ResourceBinding {
    fn descriptor_at(binding: Option<u32>) -> Option<DescriptorLocation> {
        Some(DescriptorLocation {
            set: RESOURCE_DESCRIPTOR_SET,
            binding: binding?,
            count: 1,
        })
    }
}

/// A vertex-stage input attribute (`[[attribute(n)]]` / `[[stage_in]]`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VertexAttribute {
    /// SPIR-V input Location.
    pub location: u32,
    /// AIR type name (`float2`, `float4`, …), when carried.
    pub type_name: Option<String>,
    /// Metal argument name, when carried.
    pub name: Option<String>,
}

/// A varying: a fragment `[[stage_in]]` input, or a vertex user-varying output, at a Location.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Varying {
    /// SPIR-V Location.
    pub location: u32,
    /// AIR type name, when carried.
    pub type_name: Option<String>,
    /// Metal argument/field name, when carried.
    pub name: Option<String>,
    /// Metal user semantic (`user(texturecoord)`), when carried.
    pub user_semantic: Option<String>,
    /// Whether this varying is `PerPrimitiveEXT` (mesh primitive output / fragment primitive input).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "std::ops::Not::not")
    )]
    pub per_primitive: bool,
}

#[cfg(feature = "serde")]
fn is_false(v: &bool) -> bool {
    !*v
}

/// Object (`TaskEXT`, or `GLCompute` when `emulated_payload` is enabled) stage reflection metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ObjectReflection {
    /// Whether the object stage declares an `object_data` / `[[payload]]` output.
    pub has_payload: bool,
    /// Declared or inferred payload byte size (supports `>= 16,384` bytes).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub payload_size: Option<u32>,
    /// Fixed object threadgroup grid dimensions when declared by AIR metadata.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub object_grid_dims: Option<[u32; 3]>,
    /// `[[max_total_threadgroups_per_mesh_grid(N)]]`, when declared.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub max_total_threadgroups_per_mesh_grid: Option<u32>,
    /// True when compiled for GFX-ring emulated Object+Mesh (`GLCompute`, set-0 SSBO bindings 673/674/675).
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "is_false"))]
    pub emulated_payload: bool,
    /// 16-byte-aligned per-object-group payload stride in bytes when `emulated_payload && has_payload`.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub payload_stride: Option<u32>,
}

/// One vertex or primitive output location emitted by a mesh shader (`MeshEXT`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MeshOutputLocation {
    /// SPIR-V `Location` (matches the paired fragment stage's `[[stage_in]]` input).
    pub location: u32,
    /// True for `PerPrimitiveEXT` primitive outputs, false for per-vertex outputs.
    pub per_primitive: bool,
    /// AIR type name (`float4`, `uint`, ...), when carried.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub type_name: Option<String>,
    /// Metal field name, when carried.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub name: Option<String>,
    /// Metal user semantic (`user(...)`), when carried.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub user_semantic: Option<String>,
}

/// Mesh (`MeshEXT`) stage reflection metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MeshReflection {
    /// Output primitive topology (`Point`, `Line`, or `Triangle`).
    pub topology: crate::meta::MeshTopology,
    /// Maximum output vertex count (`OpExecutionMode OutputVertices`).
    pub max_vertices: u32,
    /// Maximum output primitive count (`OpExecutionMode OutputPrimitivesEXT`).
    pub max_primitives: u32,
    /// Whether the mesh stage consumes a `TaskPayloadWorkgroupEXT` payload from an object shader.
    pub has_payload: bool,
    /// Declared or inferred payload byte size.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub payload_size: Option<u32>,
    /// Whether the mesh shader writes vertex clip-space `Position`.
    pub writes_position: bool,
    /// Whether the mesh shader writes `CullPrimitiveEXT`.
    pub writes_cull_primitive: bool,
    /// Whether the mesh shader writes `Layer` (`[[render_target_array_index]]`).
    pub writes_layer: bool,
    /// Whether the mesh shader writes `ViewportIndex` (`[[viewport_array_index]]`).
    pub writes_viewport_index: bool,
    /// Per-vertex output locations (match fragment vertex-interpolated inputs).
    pub vertex_outputs: Vec<MeshOutputLocation>,
    /// Per-primitive (`PerPrimitiveEXT`) output locations (match fragment per-primitive inputs).
    pub primitive_outputs: Vec<MeshOutputLocation>,
    /// True when compiled for GFX-ring emulated payload mode (`DrawParameters`/`DrawIndex` + bindings 673/674).
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "is_false"))]
    pub emulated_payload: bool,
    /// 16-byte-aligned per-object-group payload stride in bytes when `emulated_payload && has_payload`.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub payload_stride: Option<u32>,
}

/// Kind of a Metal 3 ray-tracing acceleration structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AccelerationStructureKind {
    Instance,
    Primitive,
}

/// How the shader obtains a hardware `OpTypeAccelerationStructureKHR` handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AccelerationStructureBindingMode {
    /// Direct `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR` descriptor binding at `(set, binding)`.
    Descriptor,
    /// 64-bit GPU device address stored in an argument buffer (`OpConvertUToAccelerationStructureKHR`).
    BufferDeviceAddress,
}

/// Reflected hardware ray-query acceleration structure binding or argument-buffer BDA field.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AccelerationStructureReflection {
    pub kind: AccelerationStructureKind,
    pub binding_mode: AccelerationStructureBindingMode,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub param_index: Option<u32>,
    /// Metal `[[buffer(n)]]` slot for `Descriptor`, or `[[id(n)]]` for `BufferDeviceAddress`.
    pub metal_index: u32,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub descriptor: Option<DescriptorLocation>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub argument_buffer_index: Option<u32>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub byte_offset: Option<u32>,
    /// Exact BDA encoding contract when `binding_mode == BufferDeviceAddress` (`"u64_device_address"`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub bda_abi: Option<String>,
}

/// Vertex-stage builtin usage: which SPIR-V builtins the entry consumes or writes. Parsed into
/// `VertMeta` roles; a consumer uses these to decide whether to bind vertex/instance index sources
/// and whether the pipeline emits clip position, without walking the emitted module for `OpDecorate
/// BuiltIn`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VertexBuiltins {
    /// The entry reads `[[vertex_id]]` (SPIR-V `VertexIndex`).
    pub uses_vertex_index: bool,
    /// The entry reads `[[instance_id]]` (SPIR-V `InstanceIndex`).
    pub uses_instance_index: bool,
    /// The entry writes `[[position]]` (SPIR-V `Position`).
    pub writes_position: bool,
}

/// A fragment render-target output.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RenderTarget {
    /// Return-struct member index.
    pub member_index: u32,
    /// Color attachment Location.
    pub location: u32,
    /// AIR render-target type name (`float4`, `int4`, …), when carried.
    pub type_name: Option<String>,
}

/// A kernel `[[imageblock]]` threadgroup tile: the entry-parameter index and its reconstructed AIR
/// struct layout. An imageblock consumes NO descriptor (it is threadgroup-local storage), so it is
/// not a `ResourceBinding`; a consumer needs the layout to size the tile.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ImageblockLayout {
    /// Entry-parameter index of the imageblock argument.
    pub param_index: u32,
    /// The reconstructed AIR aggregate layout of the imageblock struct.
    pub type_layout: AirType,
}

/// One descriptor-backed implicit-imageblock render-target/data-rate plane. The storage image is
/// 2D-arrayed and the AIR color/sample index selects its array layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ImplicitImageblockAttachment {
    pub attachment: u32,
    pub data_rate: u32,
    pub max_index: Option<u32>,
    pub binding: u32,
    pub format: crate::meta::TextureFormat,
    pub access: ResourceAccess,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FragmentImageblockMember {
    pub offset: u32,
    pub size: u32,
    pub type_name: String,
    pub semantic: String,
    pub raster_order_group: u32,
    /// Storage-image binding when at least one entry projection accesses this member.
    pub binding: Option<u32>,
    pub access: ResourceAccess,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FragmentImageblock {
    pub sample_size: u32,
    pub members: Vec<FragmentImageblockMember>,
    pub inputs: Vec<crate::meta::FragmentImageblockProjection>,
    pub outputs: Vec<crate::meta::FragmentImageblockProjection>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TessellationInterface {
    pub domain: crate::meta::PatchDomain,
    pub control_point_count: u32,
    pub control_point_locations: Vec<u32>,
    pub patch_input_locations: Vec<u32>,
    pub control_point_attributes: Vec<TessellationAttribute>,
    pub patch_attributes: Vec<TessellationAttribute>,
    pub instance_id: Option<TessellationAttribute>,
    pub amplification_id: Option<TessellationAttribute>,
    pub amplification_count: Option<TessellationAttribute>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TessellationAttribute {
    pub location: u32,
    pub type_name: Option<String>,
}

fn tessellation_system_attribute(
    meta: &VertMeta,
    expected_role: &VertRole,
) -> Option<TessellationAttribute> {
    let (parameter, role) = meta
        .roles
        .iter()
        .find(|(_, role)| *role == *expected_role)?;
    Some(TessellationAttribute {
        location: meta.tessellation_system_input_location(role)?,
        type_name: meta.parameter_type_names.get(parameter).cloned(),
    })
}

/// Describe the implicit imageblock render-target planes the interface pass materializes for a
/// module's `air.load/store.implicit_imageblock.*` calls.
///
/// Those calls are detected from the module body, not from the stage, and the interface pass
/// materializes a descriptor wherever it lowers one. Every stage therefore reports them the same
/// way: a stage that reported nothing here would leave a consumer building a descriptor-set layout
/// that does not cover a binding the module it was handed declares.
fn implicit_imageblock_planes(
    attachments: &[crate::meta::ImplicitImageblockAttachment],
) -> Vec<ImplicitImageblockAttachment> {
    attachments
        .iter()
        .map(|attachment| ImplicitImageblockAttachment {
            attachment: attachment.attachment,
            data_rate: attachment.data_rate,
            max_index: attachment.max_index,
            binding: imageblock_resource_binding(attachment.attachment, attachment.data_rate)
                .unwrap_or(IMAGEBLOCK_BINDING_RANGE.end),
            format: attachment.format,
            access: match (attachment.reads, attachment.writes) {
                (true, true) => ResourceAccess::ReadWrite,
                (true, false) => ResourceAccess::ReadOnly,
                (false, true) => ResourceAccess::WriteOnly,
                (false, false) => ResourceAccess::Unused,
            },
        })
        .collect()
}

/// The `Binding` decoration on `variable`, if the module gives it one.
/// The image an emitted descriptor variable is declared with: what a consumer must match when it
/// creates the view it binds there.
#[derive(Clone, Copy, PartialEq, Eq)]
struct EmittedImage {
    dimension: TextureDimension,
    arrayed: bool,
    multisampled: bool,
    depth: bool,
    component: TextureComponent,
    writable: bool,
    storage_format: Option<crate::meta::TextureFormat>,
}

impl EmittedImage {
    fn of(
        types: &std::collections::HashMap<spirv::Word, &crate::spirv_module::Instruction>,
        image: spirv::Word,
    ) -> Option<Self> {
        let instruction = types.get(&image)?;
        if instruction.class.opcode != spirv::Op::TypeImage {
            return None;
        }
        let literal = |index: usize| match instruction.operands.get(index) {
            Some(crate::spirv_module::Operand::LiteralBit32(value)) => Some(*value),
            _ => None,
        };
        let dimension = match instruction.operands.get(1) {
            Some(crate::spirv_module::Operand::Dim(dim)) => TextureDimension::from_spirv_dim(*dim),
            _ => return None,
        };
        // The sampled type is the image's component class: a float, or an integer whose
        // signedness operand separates `Sint` from `Uint`.
        let sampled_type = match instruction.operands.first() {
            Some(crate::spirv_module::Operand::IdRef(scalar)) => types.get(scalar)?,
            _ => return None,
        };
        let component = match (sampled_type.class.opcode, sampled_type.operands.get(1)) {
            (spirv::Op::TypeFloat, _) => TextureComponent::Float,
            (spirv::Op::TypeInt, Some(crate::spirv_module::Operand::LiteralBit32(1))) => {
                TextureComponent::Sint
            }
            (spirv::Op::TypeInt, _) => TextureComponent::Uint,
            _ => return None,
        };
        let storage_format = match instruction.operands.get(6) {
            Some(crate::spirv_module::Operand::ImageFormat(format)) => {
                crate::meta::TextureFormat::from_spirv_format(*format)
            }
            _ => None,
        };
        Some(Self {
            dimension,
            depth: literal(2)? != 0,
            arrayed: literal(3)? != 0,
            multisampled: literal(4)? != 0,
            component,
            writable: literal(5)? == 2,
            storage_format,
        })
    }
}

/// The type a pointer type points at, looking through the array wrappers a descriptor array adds.
fn pointee_of(
    types: &std::collections::HashMap<spirv::Word, &crate::spirv_module::Instruction>,
    pointer: spirv::Word,
) -> Option<spirv::Word> {
    let instruction = types.get(&pointer)?;
    if instruction.class.opcode != spirv::Op::TypePointer {
        return None;
    }
    let mut pointee = match instruction.operands.get(1) {
        Some(crate::spirv_module::Operand::IdRef(pointee)) => *pointee,
        _ => return None,
    };
    while let Some(element) = types.get(&pointee).and_then(|instruction| {
        matches!(
            instruction.class.opcode,
            spirv::Op::TypeArray | spirv::Op::TypeRuntimeArray
        )
        .then(|| match instruction.operands.first() {
            Some(crate::spirv_module::Operand::IdRef(element)) => Some(*element),
            _ => None,
        })
        .flatten()
    }) {
        pointee = element;
    }
    Some(pointee)
}

impl EmittedImage {
    /// The reflected shape of this image on its own, for a descriptor with no AIR type name behind
    /// it. The two array fields describe a descriptor array, which a synthesized placeholder never
    /// is.
    fn texture_shape(self) -> TextureShape {
        TextureShape {
            dimension: self.dimension,
            arrayed: self.arrayed,
            multisampled: self.multisampled,
            depth: self.depth,
            component: self.component,
            writable: self.writable,
            array_ref: false,
            array_length: None,
            storage_format: self.storage_format,
        }
    }
}

fn descriptor_binding_of(module: &Module, variable: spirv::Word) -> Option<u32> {
    module.annotations.iter().find_map(|annotation| {
        match (
            annotation.class.opcode,
            annotation.operands.first(),
            annotation.operands.get(1),
            annotation.operands.get(2),
        ) {
            (
                spirv::Op::Decorate,
                Some(crate::spirv_module::Operand::IdRef(target)),
                Some(crate::spirv_module::Operand::Decoration(spirv::Decoration::Binding)),
                Some(crate::spirv_module::Operand::LiteralBit32(binding)),
            ) if *target == variable => Some(*binding),
            _ => None,
        }
    })
}

fn descriptor_set_of(module: &Module, variable: spirv::Word) -> Option<u32> {
    module.annotations.iter().find_map(|annotation| {
        match (
            annotation.class.opcode,
            annotation.operands.first(),
            annotation.operands.get(1),
            annotation.operands.get(2),
        ) {
            (
                spirv::Op::Decorate,
                Some(crate::spirv_module::Operand::IdRef(target)),
                Some(crate::spirv_module::Operand::Decoration(spirv::Decoration::DescriptorSet)),
                Some(crate::spirv_module::Operand::LiteralBit32(set)),
            ) if *target == variable => Some(*set),
            _ => None,
        }
    })
}

fn descriptor_variables(module: &Module) -> std::collections::HashMap<spirv::Word, (u32, u32)> {
    use crate::spirv_module::Operand;

    let mut sets = std::collections::HashMap::new();
    let mut bindings = std::collections::HashMap::new();
    for annotation in &module.annotations {
        if annotation.class.opcode != spirv::Op::Decorate {
            continue;
        }
        match annotation.operands.as_slice() {
            [Operand::IdRef(id), Operand::Decoration(spirv::Decoration::DescriptorSet), Operand::LiteralBit32(set)] =>
            {
                sets.insert(*id, *set);
            }
            [Operand::IdRef(id), Operand::Decoration(spirv::Decoration::Binding), Operand::LiteralBit32(binding)] =>
            {
                bindings.insert(*id, *binding);
            }
            _ => {}
        }
    }
    sets.into_iter()
        .filter_map(|(id, set)| Some((id, (set, *bindings.get(&id)?))))
        .collect()
}

fn is_comparison_sampler_operation(opcode: spirv::Op) -> bool {
    matches!(
        opcode,
        spirv::Op::ImageSampleDrefImplicitLod
            | spirv::Op::ImageSampleDrefExplicitLod
            | spirv::Op::ImageSampleProjDrefImplicitLod
            | spirv::Op::ImageSampleProjDrefExplicitLod
            | spirv::Op::ImageDrefGather
            | spirv::Op::ImageSparseSampleDrefImplicitLod
            | spirv::Op::ImageSparseSampleDrefExplicitLod
            | spirv::Op::ImageSparseSampleProjDrefImplicitLod
            | spirv::Op::ImageSparseSampleProjDrefExplicitLod
            | spirv::Op::ImageSparseDrefGather
    )
}

pub(crate) fn module_has_comparison_sampler_operation(module: &Module) -> bool {
    module.functions.iter().any(|function| {
        function
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|instruction| is_comparison_sampler_operation(instruction.class.opcode))
    })
}

/// GPU token-table and descriptor-array ABI for a nested argument resource graph.
pub const ARGUMENT_RESOURCE_NULL_SHAPES_VERSION: u32 = 9;
pub const ARGUMENT_RESOURCE_TABLE_VERSION: u32 = 10;
pub const ARGUMENT_RESOURCE_NULL_SHAPES_MAX: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArgumentResourceTables {
    pub version: u32,
    pub table_binding: u32,
    /// Sampled images (0), storage images (1), samplers (2), sorted without duplicates.
    pub categories: Vec<u32>,
    /// Whether the sampler array also carries one comparison representation after every token.
    ///
    /// Version 7 always emits this field. Versions 1 through 6 reject it.
    pub comparison_sampler: bool,
    /// ABI 3 aliases the token table at this binding to read exact resource dimensions.
    pub image_query_binding: Option<u32>,
    /// ABI 9 canonical image-shape words for null dummies. The list is strictly ascending over the
    /// full 32-bit word and must be present (possibly empty) for version 9.
    pub null_shapes: Vec<u32>,
}

#[cfg(feature = "serde")]
impl serde::Serialize for ArgumentResourceTables {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;

        let mut state = serializer.serialize_struct(
            "ArgumentResourceTables",
            if self.version >= ARGUMENT_RESOURCE_NULL_SHAPES_VERSION {
                6
            } else {
                5
            },
        )?;
        state.serialize_field("version", &self.version)?;
        state.serialize_field("table_binding", &self.table_binding)?;
        state.serialize_field("categories", &self.categories)?;
        if self.version >= 7 {
            state.serialize_field("comparison_sampler", &self.comparison_sampler)?;
        }
        if self.image_query_binding.is_some() {
            state.serialize_field("image_query_binding", &self.image_query_binding)?;
        }
        if self.version >= ARGUMENT_RESOURCE_NULL_SHAPES_VERSION {
            state.serialize_field("null_shapes", &self.null_shapes)?;
        }
        state.end()
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ArgumentResourceTables {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct Wire {
            version: u32,
            table_binding: u32,
            categories: Vec<u32>,
            comparison_sampler: Option<bool>,
            image_query_binding: Option<u32>,
            null_shapes: Option<Vec<u32>>,
        }

        let wire = Wire::deserialize(deserializer)?;
        if wire.version > ARGUMENT_RESOURCE_TABLE_VERSION {
            return Err(serde::de::Error::custom(format!(
                "unknown argument_resource_tables version {}",
                wire.version
            )));
        }
        let comparison_sampler = match (wire.version, wire.comparison_sampler) {
            (7.., Some(value)) => value,
            (7.., None) => {
                return Err(serde::de::Error::missing_field("comparison_sampler"));
            }
            (..=6, None) => false,
            (..=6, Some(_)) => {
                return Err(serde::de::Error::custom(
                    "comparison_sampler is not valid before table version 7",
                ));
            }
        };
        let null_shapes = match (
            wire.version >= ARGUMENT_RESOURCE_NULL_SHAPES_VERSION,
            wire.null_shapes,
        ) {
            (true, Some(words)) => words,
            (true, None) => {
                return Err(serde::de::Error::missing_field("null_shapes"));
            }
            (false, None) => Vec::new(),
            (false, Some(_)) => {
                return Err(serde::de::Error::custom(
                    "null_shapes is not valid before table version 9",
                ));
            }
        };
        validate_null_shapes(&null_shapes).map_err(serde::de::Error::custom)?;
        Ok(Self {
            version: wire.version,
            table_binding: wire.table_binding,
            categories: wire.categories,
            comparison_sampler,
            image_query_binding: wire.image_query_binding,
            null_shapes,
        })
    }
}

fn validate_null_shapes(words: &[u32]) -> Result<(), String> {
    if words.len() > ARGUMENT_RESOURCE_NULL_SHAPES_MAX {
        return Err(format!(
            "ABI-9 null_shapes has {} entries, exceeding the {ARGUMENT_RESOURCE_NULL_SHAPES_MAX}-entry limit",
            words.len()
        ));
    }
    let mut previous = None;
    for &word in words {
        crate::passes::validate_canonical_null_shape_word(word)?;
        if previous.is_some_and(|previous| word <= previous) {
            return Err("ABI-9 null_shapes must be strictly ascending with no duplicates".into());
        }
        previous = Some(word);
    }
    Ok(())
}

/// Consumer-shaped reflection of one translated shader.
///
/// Interface declarations are built from parser-shaped AIR metadata and the translator's shared
/// descriptor ABI. Successful reflected translation additionally analyzes the final constructed
/// SPIR-V for conservative buffer footprints before releasing its owned carrier. Every reported
/// binding number matches the module returned alongside this value.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ShaderReflection {
    /// Schema version, always [`REFLECTION_VERSION`] at build time.
    pub reflection_version: u32,
    /// Whether this module implements the ABI 8 normalized sampler-coordinate contract.
    #[cfg_attr(feature = "serde", serde(default))]
    pub normalized_sampler_coordinates: bool,
    /// Effective descriptor-set and binding-range ABI used by the returned SPIR-V module.
    #[cfg_attr(feature = "serde", serde(default))]
    pub descriptor_layout: DescriptorLayout,
    pub stage: ShaderStage,
    /// The ORIGINAL Metal entry-point function name (the emitted SPIR-V `OpEntryPoint` string is
    /// always `"main"`, so the meaningful identity a consumer keys on is this name).
    pub entry_point: Option<String>,
    /// Every bound resource: AIR entry resources first, followed by translator-synthesized resources.
    pub bindings: Vec<ResourceBinding>,
    /// All resource-handle fields declared inside shader argument buffers. Authored resources use
    /// this shared coordinate to obtain the Metal argument index without re-parsing AIR metadata.
    pub argument_buffer_fields: Vec<EmbeddedArgBuffer>,
    /// Metal buffer indices explicitly declared with `air.indirect_buffer`, sorted and unique.
    /// These roots survive when nested opaque fields have no static member coordinates.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub argument_buffer_roots: Vec<u32>,
    /// Additional runtime resource arrays at binding zero of sets 2..4. Version 2 resolves
    /// tokens read through the shader's actual pointer graph and needs no raw root descriptors.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub argument_resource_tables: Option<ArgumentResourceTables>,
    /// Vertex input attributes (vertex stage only).
    pub vertex_attributes: Vec<VertexAttribute>,
    /// Varyings: fragment `[[stage_in]]` inputs, or vertex user-varying outputs.
    pub varyings: Vec<Varying>,
    /// Fragment render-target outputs (fragment stage only).
    pub render_targets: Vec<RenderTarget>,
    /// Fragment return-struct members tagged `[[depth]]`.
    pub depth_members: Vec<u32>,
    /// AIR depth-output qualifier used to derive the graphics pipeline's depth comparison.
    pub depth_qualifier: Option<crate::meta::DepthQualifier>,
    /// Fragment return-struct members tagged `[[stencil]]`.
    pub stencil_members: Vec<u32>,
    /// Kernel GLCompute local size (`[x, y, z]`), when the stage is a kernel.
    pub local_size: Option<[u32; 3]>,
    /// `[[max_total_threads_per_threadgroup(N)]]`, when the kernel declares one.
    ///
    /// The largest threadgroup the entry was compiled to run. Translation refuses a
    /// `TransformOptions::kernel_local_size` whose product exceeds it, so a consumer choosing a
    /// dispatch shape reads this first: reflection reports the ceiling rather than enforcing it,
    /// because discovering the bound is the reason to ask.
    pub max_work_group_size: Option<u32>,
    /// Kernel dispatch/grid ABI, when the stage is a kernel. A push-constant grid must be populated
    /// before each dispatch using the reflected byte range.
    pub kernel_dispatch: Option<KernelDispatch>,
    /// Vertex-stage builtin usage (`Some` only for the vertex stage).
    pub vertex_builtins: Option<VertexBuiltins>,
    /// Vulkan tessellation-evaluation interface synthesized from Metal patch metadata.
    pub tessellation: Option<TessellationInterface>,
    /// Object (`TaskEXT`) stage metadata (`Some` only for `ShaderStage::Object`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub object: Option<ObjectReflection>,
    /// Mesh (`MeshEXT`) stage metadata (`Some` only for `ShaderStage::Mesh`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub mesh: Option<MeshReflection>,
    /// Hardware ray-query acceleration structures (top-level descriptors and argument-buffer BDA).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub acceleration_structures: Vec<AccelerationStructureReflection>,
    /// Kernel `[[imageblock]]` threadgroup tiles (kernel stage only), sorted by parameter index.
    pub imageblock_layouts: Vec<ImageblockLayout>,
    /// Implicit imageblock attachment planes consumed by stable AIR load/store intrinsics.
    pub implicit_imageblock_attachments: Vec<ImplicitImageblockAttachment>,
    /// Custom fragment imageblock master/projection ABI. Every master field maps to the reflected
    /// storage-image binding and is serialized independently from kernel/implicit imageblocks.
    pub fragment_imageblock: Option<FragmentImageblock>,
    /// The source LLVM-IR `target datalayout` string, when the reflected translate started from an
    /// unsanitized module (sanitization strips it). A consumer uses it to lay out struct members
    /// without re-reading the source `.ll`. `None` when translated from already-sanitized IR.
    pub datalayout: Option<String>,
    /// Pipeline-provided sampler states used to specialize dynamically bound Metal samplers.
    /// Entries are sorted by `metal_index`; each state applies to every runtime sampler binding at
    /// that index and describes the executable SPIR-V returned with this reflection.
    #[cfg_attr(feature = "serde", serde(default))]
    pub runtime_sampler_specializations: Vec<RuntimeSamplerSpecialization>,
    /// Pipeline-provided storage-image formats used to specialize dynamically bound Metal
    /// textures. The explicit/formatless choice matches the executable SPIR-V returned alongside
    /// this reflection.
    #[cfg_attr(feature = "serde", serde(default))]
    pub runtime_storage_image_specializations: Vec<RuntimeStorageImageSpecialization>,
    /// Metal `[[function_constant(N)]]` inventory (index/name/type), so a consumer can discover the
    /// module's spec-ids without scanning SPIR-V. Populated by the reflected translate paths; empty
    /// when reflection is built directly from meta (the `from_*` builders do not scan IR).
    pub function_constants: Vec<FunctionConstant>,
}

fn collect_embedded_acceleration_structures(
    embedded: &[crate::meta::EmbeddedAccelerationStructure],
    bindings: &[ResourceBinding],
) -> Vec<AccelerationStructureReflection> {
    let mut out = Vec::new();
    for binding in bindings {
        if binding.kind != ResourceKind::AccelerationStructure {
            continue;
        }
        let kind = if binding
            .type_name
            .as_deref()
            .is_some_and(|n| n.contains("instancing"))
        {
            AccelerationStructureKind::Instance
        } else {
            AccelerationStructureKind::Primitive
        };
        out.push(AccelerationStructureReflection {
            kind,
            binding_mode: AccelerationStructureBindingMode::Descriptor,
            param_index: binding.param_index,
            metal_index: binding.metal_index,
            descriptor: binding.descriptor,
            argument_buffer_index: None,
            byte_offset: None,
            bda_abi: None,
        });
    }
    for e in embedded {
        out.push(AccelerationStructureReflection {
            kind: if e.is_instance {
                AccelerationStructureKind::Instance
            } else {
                AccelerationStructureKind::Primitive
            },
            binding_mode: AccelerationStructureBindingMode::BufferDeviceAddress,
            param_index: Some(e.buffer_param_index),
            metal_index: e.argument_index,
            descriptor: None,
            argument_buffer_index: Some(e.buffer_index),
            byte_offset: Some(e.field_offset),
            bda_abi: Some("u64_device_address".to_string()),
        });
    }
    out
}

fn declared_argument_buffer_roots(params: &[u32], bindings: &[ResourceBinding]) -> Vec<u32> {
    let mut roots = bindings
        .iter()
        .filter(|binding| {
            binding.kind == ResourceKind::Buffer
                && binding
                    .param_index
                    .is_some_and(|param| params.contains(&param))
        })
        .map(|binding| binding.metal_index)
        .collect::<Vec<_>>();
    roots.sort_unstable();
    roots.dedup();
    roots
}

impl ShaderReflection {
    pub(crate) fn reconcile_argument_resource_tables(
        &mut self,
        module: &Module,
        normalized_sampler_coordinates: bool,
        null_shapes: &[u32],
    ) -> Result<(), String> {
        use crate::spirv_module::Operand;
        use std::collections::HashMap;
        let mut sets = HashMap::new();
        let mut bindings = HashMap::new();
        for inst in &module.annotations {
            if inst.class.opcode != spirv::Op::Decorate {
                continue;
            }
            match inst.operands.as_slice() {
                [Operand::IdRef(id), Operand::Decoration(spirv::Decoration::DescriptorSet), Operand::LiteralBit32(set)] =>
                {
                    sets.insert(*id, *set);
                }
                [Operand::IdRef(id), Operand::Decoration(spirv::Decoration::Binding), Operand::LiteralBit32(binding)] =>
                {
                    bindings.insert(*id, *binding);
                }
                _ => {}
            }
        }
        let has_table = bindings
            .iter()
            .any(|(id, binding)| *binding == 672 && sets.get(id) == Some(&0));
        let emulated_mesh = self.is_emulated_mesh_stage();
        let emulated_payload_ssbo = self.has_emulated_payload_ssbo();
        let has_metadata = !emulated_payload_ssbo
            && bindings
                .iter()
                .any(|(id, binding)| *binding == 674 && sets.get(id) == Some(&0));
        if !has_table && !has_metadata && null_shapes.is_empty() {
            return Ok(());
        }
        let mut categories = sets
            .iter()
            .filter(|(id, set)| (2..=4).contains(*set) && bindings.get(*id) == Some(&0))
            .map(|(_, set)| *set - 2)
            .collect::<Vec<_>>();
        categories.sort_unstable();
        categories.dedup();
        let comparison_sampler =
            categories.contains(&2) && module_has_comparison_sampler_operation(module);
        let image_query_binding = (!emulated_mesh
            && bindings
                .iter()
                .any(|(id, binding)| *binding == 673 && sets.get(id) == Some(&0)))
        .then_some(673);
        if categories.is_empty()
            && image_query_binding.is_none()
            && null_shapes.is_empty()
            && !has_metadata
        {
            return Ok(());
        }
        if has_table {
            self.bindings.retain(|resource| {
                !matches!(
                    resource.kind,
                    ResourceKind::EmbeddedArgBufferTexture | ResourceKind::EmbeddedArgBufferSampler
                )
            });
        }
        self.argument_resource_tables = Some(ArgumentResourceTables {
            version: if categories.iter().any(|category| *category >= 3) {
                ARGUMENT_RESOURCE_TABLE_VERSION
            } else if !null_shapes.is_empty() || normalized_sampler_coordinates || has_metadata {
                9
            } else {
                7
            },
            table_binding: 672,
            categories,
            comparison_sampler,
            image_query_binding,
            null_shapes: null_shapes.to_vec(),
        });
        validate_null_shapes(null_shapes)?;
        Ok(())
    }

    /// Report the stage-local runtime coordinate-flag SSBO when the finished module declares it.
    ///
    /// The pass that creates binding 674 knows why the buffer exists; reflection derives the exact
    /// descriptor from the module so a cached or linked result cannot carry a stale metadata claim.
    pub(crate) fn is_emulated_mesh_stage(&self) -> bool {
        self.object.as_ref().is_some_and(|o| o.emulated_payload)
            || self.mesh.as_ref().is_some_and(|m| m.emulated_payload)
    }

    pub(crate) fn has_emulated_payload_ssbo(&self) -> bool {
        self.object
            .as_ref()
            .is_some_and(|o| o.emulated_payload && o.has_payload)
            || self
                .mesh
                .as_ref()
                .is_some_and(|m| m.emulated_payload && m.has_payload)
    }

    pub(crate) fn reconcile_sampler_coordinate_flags(&mut self, module: &Module) {
        use crate::spirv_module::Operand;
        use std::collections::HashMap;

        if self.has_emulated_payload_ssbo() {
            return;
        }

        let mut sets = HashMap::new();
        let mut bindings = HashMap::new();
        for instruction in &module.annotations {
            if instruction.class.opcode != spirv::Op::Decorate {
                continue;
            }
            match instruction.operands.as_slice() {
                [Operand::IdRef(id), Operand::Decoration(spirv::Decoration::DescriptorSet), Operand::LiteralBit32(set)] =>
                {
                    sets.insert(*id, *set);
                }
                [Operand::IdRef(id), Operand::Decoration(spirv::Decoration::Binding), Operand::LiteralBit32(binding)] =>
                {
                    bindings.insert(*id, *binding);
                }
                _ => {}
            }
        }
        let declared = bindings.iter().any(|(id, binding)| {
            *binding == SAMPLER_COORDINATE_FLAGS_BINDING
                && sets.get(id) == Some(&self.descriptor_layout.set)
        });
        self.bindings.retain(|resource| {
            !matches!(
                resource.kind,
                ResourceKind::SamplerCoordinateFlags | ResourceKind::StageResourceMetadata
            )
        });
        if !declared {
            return;
        }
        let bytes = 384;
        self.bindings.push(ResourceBinding {
            kind: ResourceKind::StageResourceMetadata,
            metal_index: 0,
            descriptor: Some(DescriptorLocation {
                set: self.descriptor_layout.set,
                binding: SAMPLER_COORDINATE_FLAGS_BINDING,
                count: 1,
            }),
            comparison_descriptor: None,
            param_index: None,
            stage_input_location: None,
            address_space: None,
            declared_size: Some(bytes),
            extent: Some(BufferExtent::Object { bytes }),
            footprint: None,
            type_layout: None,
            type_name: None,
            texture_shape: None,
            embedded_source: None,
            access: Some(ResourceAccess::ReadOnly),
            static_sampler: None,
        });
    }

    /// Drop embedded texture and sampler entries whose descriptors the finished module discarded.
    ///
    /// AIR metadata names these fields even when the specialized entry never reads one. The
    /// interface pass then removes the unused descriptor, so reporting the metadata-only entry
    /// asks a consumer to bind a resource the returned module does not declare. Keep the owner
    /// fields in `argument_buffer_fields`: they describe the argument-buffer layout, not the set
    /// of descriptors that survived specialization.
    pub(crate) fn retract_unbound_embedded_resources(&mut self, module: &Module) {
        use crate::spirv_module::Operand;
        use std::collections::{BTreeSet, HashMap};

        if !self.bindings.iter().any(|resource| {
            matches!(
                resource.kind,
                ResourceKind::EmbeddedArgBufferTexture | ResourceKind::EmbeddedArgBufferSampler
            )
        }) {
            return;
        }
        let types = module
            .types_global_values
            .iter()
            .filter_map(|instruction| Some((instruction.result_id?, instruction)))
            .collect::<HashMap<_, _>>();
        let mut sets = HashMap::new();
        let mut bindings = HashMap::new();
        for instruction in &module.annotations {
            if instruction.class.opcode != spirv::Op::Decorate {
                continue;
            }
            match instruction.operands.as_slice() {
                [Operand::IdRef(id), Operand::Decoration(spirv::Decoration::DescriptorSet), Operand::LiteralBit32(set)] =>
                {
                    sets.insert(*id, *set);
                }
                [Operand::IdRef(id), Operand::Decoration(spirv::Decoration::Binding), Operand::LiteralBit32(binding)] =>
                {
                    bindings.insert(*id, *binding);
                }
                _ => {}
            }
        }
        let mut images = BTreeSet::new();
        let mut samplers = BTreeSet::new();
        for instruction in module
            .types_global_values
            .iter()
            .filter(|instruction| instruction.class.opcode == spirv::Op::Variable)
        {
            let Some(variable) = instruction.result_id else {
                continue;
            };
            let (Some(set), Some(binding)) = (sets.get(&variable), bindings.get(&variable)) else {
                continue;
            };
            let Some(pointee) = instruction
                .result_type
                .and_then(|pointer| pointee_of(&types, pointer))
            else {
                continue;
            };
            match types
                .get(&pointee)
                .map(|instruction| instruction.class.opcode)
            {
                Some(spirv::Op::TypeImage) => {
                    images.insert((*set, *binding));
                }
                Some(spirv::Op::TypeSampler) => {
                    samplers.insert((*set, *binding));
                }
                _ => {}
            }
        }
        self.bindings.retain(|resource| match resource.kind {
            ResourceKind::EmbeddedArgBufferTexture => resource
                .descriptor
                .is_none_or(|location| images.contains(&(location.set, location.binding))),
            ResourceKind::EmbeddedArgBufferSampler => resource.descriptor.is_none_or(|location| {
                samplers.contains(&(location.set, location.binding))
                    || samplers.contains(&(
                        location.set,
                        location.binding + COMPARISON_SAMPLER_BINDING_OFFSET,
                    ))
            }),
            _ => true,
        });
    }

    pub(crate) fn apply_descriptor_layout(
        &mut self,
        layout: DescriptorLayout,
    ) -> Result<(), String> {
        layout.validate().map_err(|error| error.to_string())?;
        for resource in &mut self.bindings {
            let Some(descriptor) = resource.descriptor.as_mut() else {
                continue;
            };
            let comparison_only = COMPARISON_SAMPLER_BINDING_RANGE.contains(descriptor.binding);
            let storage_texture = matches!(resource.kind, ResourceKind::StorageImage)
                || matches!(
                    resource.kind,
                    ResourceKind::TextureArray | ResourceKind::EmbeddedArgBufferTexture
                ) && resource.access == Some(ResourceAccess::Storage);
            let binding = match resource.kind {
                ResourceKind::Buffer
                | ResourceKind::KernelStageInput
                | ResourceKind::AccelerationStructure
                | ResourceKind::AccelerationStructureShadow
                | ResourceKind::PrimitiveAccelerationStructure => {
                    layout.buffer_binding(resource.metal_index)
                }
                ResourceKind::Texture
                | ResourceKind::TextureArray
                | ResourceKind::StorageImage
                | ResourceKind::EmbeddedArgBufferTexture => {
                    if storage_texture {
                        layout.storage_texture_binding(resource.metal_index)
                    } else {
                        layout.sampled_texture_binding(resource.metal_index)
                    }
                }
                ResourceKind::Sampler | ResourceKind::EmbeddedArgBufferSampler => {
                    layout.sampler_binding(resource.metal_index).map(|binding| {
                        if comparison_only {
                            binding + COMPARISON_SAMPLER_BINDING_OFFSET
                        } else {
                            binding
                        }
                    })
                }
                ResourceKind::ColorInput => layout.color_input_binding(resource.metal_index),
                ResourceKind::StaticSampler
                | ResourceKind::BufferAddressTable
                | ResourceKind::StageResourceMetadata
                | ResourceKind::SamplerCoordinateFlags
                | ResourceKind::SynthesizedNullTexture
                | ResourceKind::SynthesizedReadSampler
                | ResourceKind::MeshEmulatedGridParams
                | ResourceKind::MeshEmulatedPayload
                | ResourceKind::MeshEmulatedIndirect
                | ResourceKind::RTPrimDataTable => {
                    return Err(format!(
                        "cannot reconfigure reflection after synthesized {:?} resources were added",
                        resource.kind
                    ));
                }
                ResourceKind::ThreadgroupBuffer
                | ResourceKind::VisibleFunctionTable
                | ResourceKind::IntersectionFunctionTable
                | ResourceKind::EmbeddedArgBufferBuffer => None,
            }
            .ok_or_else(|| {
                format!(
                    "{:?} resource {} exceeds the selected descriptor layout",
                    resource.kind, resource.metal_index
                )
            })?;
            descriptor.set = layout.set;
            descriptor.binding = binding;
            if let Some(comparison) = resource.comparison_descriptor.as_mut() {
                comparison.set = layout.set;
                comparison.binding = descriptor.binding + COMPARISON_SAMPLER_BINDING_OFFSET;
            }
        }
        for attachment in &mut self.implicit_imageblock_attachments {
            attachment.binding = layout
                .imageblock_binding(attachment.attachment, attachment.data_rate)
                .ok_or_else(|| {
                    format!(
                        "implicit imageblock attachment {} rate {} exceeds the selected descriptor layout",
                        attachment.attachment, attachment.data_rate
                    )
                })?;
        }
        if let Some(imageblock) = &mut self.fragment_imageblock {
            for (index, member) in imageblock.members.iter_mut().enumerate() {
                if member.binding.is_some() {
                    member.binding = Some(
                        layout
                            .fragment_imageblock_binding(index as u32)
                            .ok_or_else(|| {
                                format!(
                                    "fragment imageblock member {index} exceeds the selected descriptor layout"
                                )
                            })?,
                    );
                }
            }
        }
        for entry in &mut self.acceleration_structures {
            if entry.binding_mode == AccelerationStructureBindingMode::Descriptor {
                if let Some(descriptor) = entry.descriptor.as_mut() {
                    let binding = layout.buffer_binding(entry.metal_index).ok_or_else(|| {
                        format!(
                            "AccelerationStructure resource {} exceeds the selected descriptor layout",
                            entry.metal_index
                        )
                    })?;
                    descriptor.set = layout.set;
                    descriptor.binding = binding;
                }
            }
        }
        self.descriptor_layout = layout;
        Ok(())
    }

    /// Validate the public descriptor ABI as a closed, collision-free mapping. Translation calls
    /// this before returning reflection; direct metadata-only users may call it after constructing
    /// a `ShaderReflection` with the `from_*` helpers.
    pub fn validate_descriptor_abi(&self) -> Result<(), String> {
        self.descriptor_layout
            .validate()
            .map_err(|error| error.to_string())?;
        if !self.argument_buffer_roots.is_empty()
            && (self.reflection_version != 66
                || self
                    .argument_buffer_roots
                    .windows(2)
                    .any(|pair| pair[0] >= pair[1])
                || self.argument_buffer_roots.iter().any(|root| {
                    *root >= 32
                        || !self.bindings.iter().any(|binding| {
                            binding.kind == ResourceKind::Buffer
                                && binding.metal_index == *root
                                && binding.param_index.is_some()
                                && binding.descriptor.is_some()
                        })
                }))
        {
            return Err("invalid declared argument-buffer roots".into());
        }
        if let Some(table) = &self.argument_resource_tables {
            validate_null_shapes(&table.null_shapes)?;
            if (table.version >= 9 && !matches!(self.reflection_version, 65 | 66))
                || (table.version == 8
                    && (self.reflection_version != 64 || !self.normalized_sampler_coordinates))
            {
                return Err("incoherent reflection and GPU argument table versions".into());
            }
            if table.version < 9 && !table.null_shapes.is_empty() {
                return Err("null shapes require ABI 9".into());
            }
            if !matches!(table.version, 7..=ARGUMENT_RESOURCE_TABLE_VERSION)
                || table.table_binding != 672
                || table
                    .image_query_binding
                    .is_some_and(|binding| binding != 673)
                || (table.categories.is_empty()
                    && table.image_query_binding.is_none()
                    && table.null_shapes.is_empty()
                    && table.version < 9)
                || table.categories.iter().any(|category| *category > 4)
                || (table.categories.iter().any(|category| *category >= 3)
                    && table.version < ARGUMENT_RESOURCE_TABLE_VERSION)
                || table.categories.windows(2).any(|pair| pair[0] >= pair[1])
                || (table.comparison_sampler && !table.categories.contains(&2))
                || self.bindings.iter().any(|binding| {
                    binding.descriptor.is_some_and(|location| {
                        location.binding == 672
                            || (location.binding == 673
                                && (binding.kind != ResourceKind::MeshEmulatedGridParams
                                    || table.image_query_binding.is_some()))
                            || location.set >= 2
                    })
                })
            {
                return Err("invalid GPU argument resource graph ABI".into());
            }
        }
        match (self.stage, self.kernel_dispatch) {
            (ShaderStage::Kernel, Some(dispatch)) => dispatch.validate()?,
            (ShaderStage::Kernel, None) => {
                return Err("kernel reflection is missing its dispatch-grid contract".to_string())
            }
            (_, Some(_)) => {
                return Err(
                    "non-kernel reflection carries a kernel dispatch-grid contract".to_string(),
                )
            }
            (_, None) => {}
        }
        // AIR states an argument's size (`air.arg_type_size`) and the member layout inside it
        // (`air.struct_type_info`) as two independent facts, reconstructed here independently. A
        // layout that reaches past the declared size is describing bytes the argument does not
        // have: some member's storage was mistaken, and every member after it sits at an offset
        // the shader never reads. A consumer packs its upload at these offsets, so the
        // disagreement is silent data corruption rather than anything a driver reports, and the
        // emitted SPIR-V does not settle it -- a buffer whose reconstruction is that far off is
        // represented as raw bytes and declares no struct type to compare against. Reaching short
        // is normal, since the declared size is a `sizeof` and carries tail padding.
        for resource in &self.bindings {
            let (Some(layout), Some(declared)) = (&resource.type_layout, resource.declared_size)
            else {
                continue;
            };
            let Some(extent) = crate::layout::air_metadata_extent(layout) else {
                continue;
            };
            if extent > u64::from(declared) {
                return Err(format!(
                    "reflection reports a {extent}-byte member layout for the {declared}-byte argument of {:?}({})",
                    resource.kind, resource.metal_index
                ));
            }
        }
        // A consumer walks `bindings` and acts once per entry: it allocates a descriptor, writes
        // it, and sizes its per-resource budgets from the count. Two entries equal in every field
        // therefore describe one resource twice and ask for that work twice, while carrying no
        // information the first entry did not. Genuinely distinct resources always differ
        // somewhere — the Metal index, the entry-parameter index, or, for an argument-buffer
        // resident, the field offset inside its owning buffer — so equality is the test, not the
        // `(set, binding)` pair, which raw-word alias buffers legitimately share.
        for (index, resource) in self.bindings.iter().enumerate() {
            if let Some(first) = self.bindings[..index]
                .iter()
                .position(|other| other == resource)
            {
                return Err(format!(
                    "reflection reports {:?}({}) twice, identically, at bindings[{first}] and bindings[{index}]",
                    resource.kind, resource.metal_index
                ));
            }
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum DescriptorClass {
            StorageBuffer,
            AccelerationStructure,
            SampledImage,
            UniformTexelBuffer,
            StorageImage,
            StorageTexelBuffer,
            Sampler,
            InputAttachment,
        }

        let mut occupied =
            std::collections::BTreeMap::<(u32, u32), (String, DescriptorClass, u32)>::new();
        let mut record = |location: DescriptorLocation,
                          owner: String,
                          class: DescriptorClass|
         -> Result<(), String> {
            if location.set != self.descriptor_layout.set {
                return Err(format!(
                    "{owner} uses descriptor set {}, expected {}",
                    location.set, self.descriptor_layout.set
                ));
            }
            if location.count == 0 {
                return Err(format!("{owner} has zero descriptor count"));
            }
            if let Some((previous, previous_class, previous_count)) = occupied.insert(
                (location.set, location.binding),
                (owner.clone(), class, location.count),
            ) {
                if previous_class != class {
                    return Err(format!(
                        "descriptor set {} binding {} is shared incompatibly by {previous} ({previous_class:?}, count {previous_count}) and {owner} ({class:?}, count {})",
                        location.set, location.binding, location.count
                    ));
                }
            }
            Ok(())
        };

        for resource in &self.bindings {
            let storage_texture = matches!(resource.kind, ResourceKind::StorageImage)
                || matches!(
                    resource.kind,
                    ResourceKind::TextureArray | ResourceKind::EmbeddedArgBufferTexture
                ) && resource.access == Some(ResourceAccess::Storage);
            let texel_buffer = resource
                .texture_shape
                .is_some_and(|shape| shape.dimension == TextureDimension::Buffer);
            let class = match resource.kind {
                ResourceKind::Buffer
                | ResourceKind::KernelStageInput
                | ResourceKind::AccelerationStructureShadow
                | ResourceKind::PrimitiveAccelerationStructure
                | ResourceKind::BufferAddressTable
                | ResourceKind::StageResourceMetadata
                | ResourceKind::SamplerCoordinateFlags
                | ResourceKind::MeshEmulatedGridParams
                | ResourceKind::MeshEmulatedPayload
                | ResourceKind::MeshEmulatedIndirect
                | ResourceKind::RTPrimDataTable => DescriptorClass::StorageBuffer,
                ResourceKind::AccelerationStructure => DescriptorClass::AccelerationStructure,
                ResourceKind::Texture
                | ResourceKind::TextureArray
                | ResourceKind::StorageImage
                | ResourceKind::EmbeddedArgBufferTexture => {
                    if storage_texture && texel_buffer {
                        DescriptorClass::StorageTexelBuffer
                    } else if storage_texture {
                        DescriptorClass::StorageImage
                    } else if texel_buffer {
                        DescriptorClass::UniformTexelBuffer
                    } else {
                        DescriptorClass::SampledImage
                    }
                }
                ResourceKind::Sampler
                | ResourceKind::EmbeddedArgBufferSampler
                | ResourceKind::StaticSampler
                | ResourceKind::SynthesizedReadSampler => DescriptorClass::Sampler,
                ResourceKind::SynthesizedNullTexture => DescriptorClass::SampledImage,
                ResourceKind::ColorInput => DescriptorClass::InputAttachment,
                ResourceKind::ThreadgroupBuffer
                | ResourceKind::VisibleFunctionTable
                | ResourceKind::IntersectionFunctionTable
                | ResourceKind::EmbeddedArgBufferBuffer => DescriptorClass::StorageBuffer,
            };
            let expected = match resource.kind {
                ResourceKind::Buffer
                | ResourceKind::KernelStageInput
                | ResourceKind::AccelerationStructure
                | ResourceKind::AccelerationStructureShadow => {
                    Some(self.descriptor_layout.buffer_binding(resource.metal_index))
                }
                ResourceKind::PrimitiveAccelerationStructure if resource.descriptor.is_some() => {
                    Some(self.descriptor_layout.buffer_binding(resource.metal_index))
                }
                ResourceKind::Texture
                | ResourceKind::TextureArray
                | ResourceKind::StorageImage
                | ResourceKind::EmbeddedArgBufferTexture => Some(if storage_texture {
                    self.descriptor_layout
                        .storage_texture_binding(resource.metal_index)
                } else {
                    self.descriptor_layout
                        .sampled_texture_binding(resource.metal_index)
                }),
                ResourceKind::Sampler | ResourceKind::EmbeddedArgBufferSampler => {
                    Some(self.descriptor_layout.sampler_binding(resource.metal_index))
                }
                ResourceKind::StaticSampler => Some(
                    self.descriptor_layout
                        .samplers
                        .binding(resource.metal_index),
                ),
                ResourceKind::ColorInput => Some(
                    self.descriptor_layout
                        .color_input_binding(resource.metal_index),
                ),
                // The two synthesized placeholders take the first binding in their band that no
                // Metal argument claims, so there is no index to recompute the expectation from.
                // The band check below is what constrains them.
                ResourceKind::BufferAddressTable
                | ResourceKind::StageResourceMetadata
                | ResourceKind::SamplerCoordinateFlags
                | ResourceKind::SynthesizedNullTexture
                | ResourceKind::SynthesizedReadSampler
                | ResourceKind::MeshEmulatedGridParams
                | ResourceKind::MeshEmulatedPayload
                | ResourceKind::MeshEmulatedIndirect
                | ResourceKind::RTPrimDataTable => None,
                ResourceKind::ThreadgroupBuffer
                | ResourceKind::PrimitiveAccelerationStructure
                | ResourceKind::VisibleFunctionTable
                | ResourceKind::IntersectionFunctionTable
                | ResourceKind::EmbeddedArgBufferBuffer => {
                    if resource.descriptor.is_some() {
                        return Err(format!(
                            "{:?} resource {} unexpectedly consumes a descriptor",
                            resource.kind, resource.metal_index
                        ));
                    }
                    continue;
                }
            };
            let owner = format!("{:?}({})", resource.kind, resource.metal_index);
            let sampler_resource = matches!(
                resource.kind,
                ResourceKind::Sampler
                    | ResourceKind::EmbeddedArgBufferSampler
                    | ResourceKind::StaticSampler
            );
            if resource.comparison_descriptor.is_some() && !sampler_resource {
                return Err(format!(
                    "{owner} carries a comparison descriptor but is not a sampler"
                ));
            }
            if let Some(band) = match resource.kind {
                ResourceKind::SynthesizedNullTexture => {
                    Some(self.descriptor_layout.sampled_textures)
                }
                ResourceKind::SynthesizedReadSampler => Some(self.descriptor_layout.samplers),
                _ => None,
            } {
                let location = resource
                    .descriptor
                    .ok_or_else(|| format!("{owner} is missing its descriptor"))?;
                if !band.contains(location.binding) {
                    return Err(format!(
                        "{owner} uses binding {}, outside its descriptor band [{},{})",
                        location.binding, band.start, band.end
                    ));
                }
                record(location, owner, class)?;
                continue;
            }
            if resource.kind == ResourceKind::BufferAddressTable {
                let location = resource
                    .descriptor
                    .ok_or_else(|| format!("{owner} is missing its descriptor"))?;
                if !self.descriptor_layout.synthetic.contains(location.binding) {
                    return Err(format!(
                        "{owner} uses binding {}, outside synthetic descriptor range [{},{})",
                        location.binding,
                        self.descriptor_layout.synthetic.start,
                        self.descriptor_layout.synthetic.end
                    ));
                }
                record(location, owner, class)?;
                continue;
            }
            if matches!(
                resource.kind,
                ResourceKind::SamplerCoordinateFlags | ResourceKind::StageResourceMetadata
            ) {
                let location = resource
                    .descriptor
                    .ok_or_else(|| format!("{owner} is missing its descriptor"))?;
                if location.set != self.descriptor_layout.set
                    || location.binding != SAMPLER_COORDINATE_FLAGS_BINDING
                    || location.count != 1
                {
                    return Err(format!(
                        "{owner} must be one descriptor at set {} binding {SAMPLER_COORDINATE_FLAGS_BINDING}",
                        self.descriptor_layout.set
                    ));
                }
                if resource.kind == ResourceKind::StageResourceMetadata
                    && (!matches!(self.reflection_version, 65 | 66)
                        || !self
                            .argument_resource_tables
                            .as_ref()
                            .is_some_and(|table| table.version >= 9)
                        || resource.declared_size != Some(384)
                        || resource.extent != Some(BufferExtent::Object { bytes: 384 })
                        || resource.access != Some(ResourceAccess::ReadOnly))
                {
                    return Err("StageResourceMetadata requires reflection65/66/table9 and a readonly 384-byte extent".into());
                }
                if resource.kind == ResourceKind::SamplerCoordinateFlags
                    && (self.reflection_version != 64
                        || !self.normalized_sampler_coordinates
                        || resource.declared_size != Some(128)
                        || resource.extent != Some(BufferExtent::Object { bytes: 128 })
                        || resource.access != Some(ResourceAccess::ReadOnly))
                {
                    return Err("SamplerCoordinateFlags requires reflection64 and a readonly 128-byte extent".into());
                }
                record(location, owner, class)?;
                continue;
            }
            if matches!(
                resource.kind,
                ResourceKind::MeshEmulatedGridParams
                    | ResourceKind::MeshEmulatedPayload
                    | ResourceKind::MeshEmulatedIndirect
            ) {
                let expected_binding = match resource.kind {
                    ResourceKind::MeshEmulatedGridParams => MESH_EMULATED_GRID_PARAMS_BINDING,
                    ResourceKind::MeshEmulatedPayload => MESH_EMULATED_PAYLOAD_BINDING,
                    ResourceKind::MeshEmulatedIndirect => MESH_EMULATED_INDIRECT_BINDING,
                    _ => unreachable!(),
                };
                let location = resource
                    .descriptor
                    .ok_or_else(|| format!("{owner} is missing its descriptor"))?;
                if location.set != self.descriptor_layout.set
                    || location.binding != expected_binding
                    || location.count != 1
                {
                    return Err(format!(
                        "{owner} must be one descriptor at set {} binding {expected_binding}",
                        self.descriptor_layout.set
                    ));
                }
                record(location, owner, class)?;
                continue;
            }
            if resource.kind == ResourceKind::RTPrimDataTable {
                let location = resource
                    .descriptor
                    .ok_or_else(|| format!("{owner} is missing its descriptor"))?;
                if location.set != self.descriptor_layout.set
                    || location.binding != RT_PRIM_DATA_BINDING
                    || location.count != 1
                {
                    return Err(format!(
                        "{owner} must be one descriptor at set {} binding {RT_PRIM_DATA_BINDING}",
                        self.descriptor_layout.set
                    ));
                }
                if resource.declared_size != Some(264)
                    || resource.extent != Some(BufferExtent::Object { bytes: 264 })
                    || resource.access != Some(ResourceAccess::ReadOnly)
                {
                    return Err(
                        "RTPrimDataTable requires a readonly 264-byte extent".into(),
                    );
                }
                record(location, owner, class)?;
                continue;
            }
            let expected = expected
                .flatten()
                .ok_or_else(|| format!("{owner} exceeds its descriptor ABI band"))?;
            let location = resource
                .descriptor
                .ok_or_else(|| format!("{owner} is missing its descriptor"))?;
            let comparison_binding =
                sampler_resource.then(|| expected + COMPARISON_SAMPLER_BINDING_OFFSET);
            if location.binding != expected && Some(location.binding) != comparison_binding {
                return Err(format!(
                    "{owner} uses binding {}, expected {expected} or {}",
                    location.binding,
                    expected + COMPARISON_SAMPLER_BINDING_OFFSET
                ));
            }
            record(location, owner.clone(), class)?;
            if let Some(comparison) = resource.comparison_descriptor {
                if !COMPARISON_SAMPLER_BINDING_RANGE.contains(comparison.binding)
                    || !SAMPLER_BINDING_RANGE.contains(location.binding)
                    || comparison.set != location.set
                    || comparison.binding != location.binding + COMPARISON_SAMPLER_BINDING_OFFSET
                    || comparison.count != location.count
                {
                    return Err(format!(
                        "{owner} has an invalid comparison descriptor {comparison:?} for {location:?}"
                    ));
                }
                record(
                    comparison,
                    format!("{owner} comparison"),
                    DescriptorClass::Sampler,
                )?;
            }
        }

        for attachment in &self.implicit_imageblock_attachments {
            let owner = format!(
                "implicit imageblock attachment {} rate {}",
                attachment.attachment, attachment.data_rate
            );
            let expected = self
                .descriptor_layout
                .imageblock_binding(attachment.attachment, attachment.data_rate)
                .ok_or_else(|| format!("{owner} exceeds its descriptor ABI band"))?;
            if attachment.binding != expected {
                return Err(format!(
                    "{owner} uses binding {}, expected {expected}",
                    attachment.binding
                ));
            }
            record(
                DescriptorLocation {
                    set: self.descriptor_layout.set,
                    binding: attachment.binding,
                    count: 1,
                },
                owner,
                DescriptorClass::StorageImage,
            )?;
        }
        if let Some(imageblock) = &self.fragment_imageblock {
            for (index, member) in imageblock.members.iter().enumerate() {
                let Some(binding) = member.binding else {
                    continue;
                };
                let owner = format!("fragment imageblock member {index}");
                let expected = self
                    .descriptor_layout
                    .fragment_imageblock_binding(index as u32)
                    .ok_or_else(|| format!("{owner} exceeds its descriptor ABI band"))?;
                if binding != expected {
                    return Err(format!(
                        "{owner} uses binding {binding}, expected {expected}"
                    ));
                }
                record(
                    DescriptorLocation {
                        set: self.descriptor_layout.set,
                        binding,
                        count: 1,
                    },
                    owner,
                    DescriptorClass::StorageImage,
                )?;
            }
        }
        let mut specialized_sampler_indices = std::collections::BTreeSet::new();
        for specialization in &self.runtime_sampler_specializations {
            specialization.state.validate().map_err(|error| {
                format!(
                    "runtime sampler {} specialization is invalid: {error}",
                    specialization.metal_index
                )
            })?;
            if specialization.metal_index >= SAMPLER_ARGUMENT_COUNT {
                return Err(format!(
                    "runtime sampler specialization index {} exceeds Metal sampler range 0..{SAMPLER_ARGUMENT_COUNT}",
                    specialization.metal_index
                ));
            }
            if !specialized_sampler_indices.insert(specialization.metal_index) {
                return Err(format!(
                    "runtime sampler {} is specialized more than once",
                    specialization.metal_index
                ));
            }
            if !self.bindings.iter().any(|binding| {
                binding.kind == ResourceKind::Sampler
                    && binding.metal_index == specialization.metal_index
            }) {
                return Err(format!(
                    "runtime sampler {} specialization has no matching AIR sampler binding",
                    specialization.metal_index
                ));
            }
        }
        Ok(())
    }

    /// Reconcile hardware `SPV_KHR_ray_query` acceleration-structure descriptors and BDA fields
    /// against the finished SPIR-V module.
    pub(crate) fn reconcile_ray_query_resources(&mut self, module: &Module) {
        use crate::spirv_operand::Operand;
        let types = module
            .types_global_values
            .iter()
            .filter_map(|inst| Some((inst.result_id?, inst)))
            .collect::<std::collections::HashMap<_, _>>();
        let mut as_bindings = std::collections::HashSet::<u32>::new();
        let mut has_rt_prim_data_table = false;
        for inst in module
            .types_global_values
            .iter()
            .filter(|i| i.class.opcode == spirv::Op::Variable)
        {
            let Some(var) = inst.result_id else {
                continue;
            };
            if descriptor_set_of(module, var) == Some(self.descriptor_layout.set)
                && descriptor_binding_of(module, var) == Some(RT_PRIM_DATA_BINDING)
            {
                has_rt_prim_data_table = true;
            }
            let is_as = inst
                .result_type
                .and_then(|ptr| pointee_of(&types, ptr))
                .and_then(|pt| types.get(&pt))
                .is_some_and(|d| d.class.opcode == spirv::Op::TypeAccelerationStructureKHR);
            if is_as {
                if let Some(binding) = descriptor_binding_of(module, var) {
                    as_bindings.insert(binding);
                }
            }
        }
        self.bindings
            .retain(|resource| resource.kind != ResourceKind::RTPrimDataTable);
        if has_rt_prim_data_table {
            let bytes = 264;
            self.bindings.push(ResourceBinding {
                kind: ResourceKind::RTPrimDataTable,
                metal_index: 0,
                descriptor: Some(DescriptorLocation {
                    set: self.descriptor_layout.set,
                    binding: RT_PRIM_DATA_BINDING,
                    count: 1,
                }),
                comparison_descriptor: None,
                param_index: None,
                stage_input_location: None,
                address_space: None,
                declared_size: Some(bytes),
                extent: Some(BufferExtent::Object { bytes }),
                footprint: None,
                type_layout: None,
                type_name: None,
                texture_shape: None,
                embedded_source: None,
                static_sampler: None,
                access: Some(ResourceAccess::ReadOnly),
            });
        }
        let has_bda_as = module
            .all_inst_iter()
            .any(|i| i.class.opcode == spirv::Op::ConvertUToAccelerationStructureKHR);
        if as_bindings.is_empty() && !has_bda_as {
            return;
        }
        for resource in &mut self.bindings {
            let matches_as_slot = matches!(
                resource.kind,
                ResourceKind::AccelerationStructure
                    | ResourceKind::AccelerationStructureShadow
                    | ResourceKind::PrimitiveAccelerationStructure
            );
            if !matches_as_slot {
                continue;
            }
            let expected_binding = self
                .descriptor_layout
                .buffer_binding(resource.metal_index);
            if let Some(binding) = expected_binding.filter(|b| as_bindings.contains(b)) {
                resource.kind = ResourceKind::AccelerationStructure;
                resource.descriptor = Some(DescriptorLocation {
                    set: self.descriptor_layout.set,
                    binding,
                    count: 1,
                });
                resource.access = Some(ResourceAccess::ReadOnly);
            }
        }
        // Keep `acceleration_structures` descriptor coordinates in sync with final layout.
        for entry in &mut self.acceleration_structures {
            if entry.binding_mode == AccelerationStructureBindingMode::Descriptor {
                if let Some(binding) = self.descriptor_layout.buffer_binding(entry.metal_index) {
                    entry.descriptor = Some(DescriptorLocation {
                        set: self.descriptor_layout.set,
                        binding,
                        count: 1,
                    });
                }
            }
        }
        // If any emitted `OpTypeAccelerationStructureKHR` binding wasn't already recorded, add it.
        for resource in &self.bindings {
            if resource.kind != ResourceKind::AccelerationStructure {
                continue;
            }
            let already = self.acceleration_structures.iter().any(|e| {
                e.binding_mode == AccelerationStructureBindingMode::Descriptor
                    && e.metal_index == resource.metal_index
            });
            if !already {
                let kind = if resource
                    .type_name
                    .as_deref()
                    .is_some_and(|n| n.contains("instancing"))
                {
                    AccelerationStructureKind::Instance
                } else {
                    AccelerationStructureKind::Primitive
                };
                self.acceleration_structures
                    .push(AccelerationStructureReflection {
                        kind,
                        binding_mode: AccelerationStructureBindingMode::Descriptor,
                        param_index: resource.param_index,
                        metal_index: resource.metal_index,
                        descriptor: resource.descriptor,
                        argument_buffer_index: None,
                        byte_offset: None,
                        bda_abi: None,
                    });
            }
        }
        // If the module uses `OpConvertUToAccelerationStructureKHR` without an explicit embedded
        // metadata declaration (e.g. raw u64 BDA address loaded from a plain buffer), record it.
        if has_bda_as
            && !self
                .acceleration_structures
                .iter()
                .any(|e| e.binding_mode == AccelerationStructureBindingMode::BufferDeviceAddress)
        {
            self.acceleration_structures
                .push(AccelerationStructureReflection {
                    kind: AccelerationStructureKind::Instance,
                    binding_mode: AccelerationStructureBindingMode::BufferDeviceAddress,
                    param_index: None,
                    metal_index: 0,
                    descriptor: None,
                    argument_buffer_index: None,
                    byte_offset: None,
                    bda_abi: Some("u64_device_address".to_string()),
                });
        }
        let _ = Operand::LiteralBit32(0);
    }

    /// Reconcile object/mesh reflection fields against the finished SPIR-V module so actual
    /// emitted builtins (`Position`, `CullPrimitiveEXT`, `Layer`, `ViewportIndex`), output
    /// limits, and `TaskPayloadWorkgroupEXT` presence match the serialized binary.
    pub(crate) fn reconcile_mesh_stage(&mut self, module: &Module) {
        use crate::spirv_operand::Operand;
        if self.object.is_none() && self.mesh.is_none() {
            return;
        }
        let has_payload_var = module.types_global_values.iter().any(|inst| {
            inst.class.opcode == spirv::Op::Variable
                && matches!(
                    inst.operands.first(),
                    Some(Operand::StorageClass(
                        spirv::StorageClass::TaskPayloadWorkgroupEXT
                    ))
                )
        });
        let mut writes_position = false;
        let mut writes_cull_primitive = false;
        let mut writes_layer = false;
        let mut writes_viewport_index = false;
        for inst in &module.annotations {
            let builtin = match inst.class.opcode {
                spirv::Op::Decorate => match inst.operands.as_slice() {
                    [_, Operand::Decoration(spirv::Decoration::BuiltIn), Operand::BuiltIn(b)] => {
                        Some(*b)
                    }
                    _ => None,
                },
                spirv::Op::MemberDecorate => match inst.operands.as_slice() {
                    [_, _, Operand::Decoration(spirv::Decoration::BuiltIn), Operand::BuiltIn(b)] => {
                        Some(*b)
                    }
                    _ => None,
                },
                _ => None,
            };
            match builtin {
                Some(spirv::BuiltIn::Position) => writes_position = true,
                Some(spirv::BuiltIn::CullPrimitiveEXT) => writes_cull_primitive = true,
                Some(spirv::BuiltIn::Layer) => writes_layer = true,
                Some(spirv::BuiltIn::ViewportIndex) => writes_viewport_index = true,
                _ => {}
            }
        }
        let mut desc_sets = std::collections::HashMap::new();
        let mut desc_bindings = std::collections::HashMap::new();
        for inst in &module.annotations {
            if inst.class.opcode == spirv::Op::Decorate {
                match inst.operands.as_slice() {
                    [Operand::IdRef(id), Operand::Decoration(spirv::Decoration::DescriptorSet), Operand::LiteralBit32(set)] =>
                    {
                        desc_sets.insert(*id, *set);
                    }
                    [Operand::IdRef(id), Operand::Decoration(spirv::Decoration::Binding), Operand::LiteralBit32(binding)] =>
                    {
                        desc_bindings.insert(*id, *binding);
                    }
                    _ => {}
                }
            }
        }
        let stage_set = self.descriptor_layout.set;
        let has_emulated_binding = |b: u32| {
            desc_bindings
                .iter()
                .any(|(id, binding)| *binding == b && desc_sets.get(id) == Some(&stage_set))
        };
        let has_grid_params_ssbo = self.is_emulated_mesh_stage()
            && has_emulated_binding(MESH_EMULATED_GRID_PARAMS_BINDING);
        let has_payload_ssbo = self.has_emulated_payload_ssbo()
            && has_emulated_binding(MESH_EMULATED_PAYLOAD_BINDING);
        let has_indirect_ssbo =
            self.is_emulated_mesh_stage() && has_emulated_binding(MESH_EMULATED_INDIRECT_BINDING);
        self.bindings.retain(|resource| {
            !matches!(
                resource.kind,
                ResourceKind::MeshEmulatedGridParams
                    | ResourceKind::MeshEmulatedPayload
                    | ResourceKind::MeshEmulatedIndirect
            )
        });
        let push_emulated_binding = |bindings: &mut Vec<ResourceBinding>,
                                     kind: ResourceKind,
                                     binding: u32,
                                     access: ResourceAccess,
                                     fixed_bytes: Option<u32>| {
            bindings.push(ResourceBinding {
                kind,
                metal_index: 0,
                descriptor: Some(DescriptorLocation {
                    set: stage_set,
                    binding,
                    count: 1,
                }),
                comparison_descriptor: None,
                param_index: None,
                stage_input_location: None,
                address_space: None,
                declared_size: fixed_bytes,
                extent: fixed_bytes.map(|bytes| BufferExtent::Object { bytes }),
                footprint: None,
                type_layout: None,
                type_name: None,
                texture_shape: None,
                embedded_source: None,
                access: Some(access),
                static_sampler: None,
            });
        };
        if has_grid_params_ssbo {
            push_emulated_binding(
                &mut self.bindings,
                ResourceKind::MeshEmulatedGridParams,
                MESH_EMULATED_GRID_PARAMS_BINDING,
                ResourceAccess::ReadOnly,
                Some(16),
            );
        }
        if has_payload_ssbo {
            let access = if self.object.is_some() {
                ResourceAccess::ReadWrite
            } else {
                ResourceAccess::ReadOnly
            };
            push_emulated_binding(
                &mut self.bindings,
                ResourceKind::MeshEmulatedPayload,
                MESH_EMULATED_PAYLOAD_BINDING,
                access,
                None,
            );
        }
        if has_indirect_ssbo {
            push_emulated_binding(
                &mut self.bindings,
                ResourceKind::MeshEmulatedIndirect,
                MESH_EMULATED_INDIRECT_BINDING,
                ResourceAccess::WriteOnly,
                None,
            );
        }

        if let Some(obj) = self.object.as_mut() {
            if has_payload_var || has_payload_ssbo {
                obj.has_payload = true;
            }
            if obj.emulated_payload {
                obj.payload_stride = obj
                    .has_payload
                    .then(|| align_up_emulated_payload_stride(obj.payload_size.unwrap_or(0)));
            }
        }
        if let Some(mesh) = self.mesh.as_mut() {
            if has_payload_var || has_payload_ssbo {
                mesh.has_payload = true;
            }
            if mesh.emulated_payload && !has_payload_ssbo {
                mesh.emulated_payload = false;
                mesh.payload_stride = None;
            } else if mesh.emulated_payload {
                mesh.payload_stride = Some(align_up_emulated_payload_stride(
                    mesh.payload_size.unwrap_or(0),
                ));
            }
            mesh.writes_position |= writes_position;
            mesh.writes_cull_primitive |= writes_cull_primitive;
            mesh.writes_layer |= writes_layer;
            mesh.writes_viewport_index |= writes_viewport_index;
            for mode in &module.execution_modes {
                if mode.class.opcode != spirv::Op::ExecutionMode {
                    continue;
                }
                match mode.operands.as_slice() {
                    [_, Operand::ExecutionMode(spirv::ExecutionMode::OutputVertices), Operand::LiteralBit32(n)] => {
                        mesh.max_vertices = *n;
                    }
                    [_, Operand::ExecutionMode(spirv::ExecutionMode::OutputPrimitivesEXT), Operand::LiteralBit32(n)] => {
                        mesh.max_primitives = *n;
                    }
                    [_, Operand::ExecutionMode(spirv::ExecutionMode::OutputPoints)] => {
                        mesh.topology = crate::meta::MeshTopology::Point;
                    }
                    [_, Operand::ExecutionMode(spirv::ExecutionMode::OutputLinesEXT)] => {
                        mesh.topology = crate::meta::MeshTopology::Line;
                    }
                    [_, Operand::ExecutionMode(spirv::ExecutionMode::OutputTrianglesEXT)] => {
                        mesh.topology = crate::meta::MeshTopology::Triangle;
                    }
                    _ => {}
                }
            }
        }
    }

    /// Enrich descriptor-backed buffer bindings from the final constructed SPIR-V module.
    pub(crate) fn add_buffer_footprints(&mut self, module: &Module) -> Result<(), String> {
        footprint::attach_buffer_footprints(self, module)
    }

    /// Report the buffer-address tables the finished module actually declares, replacing whatever
    /// `add_buffer_address_table` predicted.
    ///
    /// The table is a translator-owned descriptor: the emitter creates one when the constructed
    /// pointer graph needs it. Reflection predicted that from a text scan of the AIR — an
    /// `inttoptr`, or a `load ptr` through a device-address pointer — and two independent
    /// derivations of one fact disagree. Measured over 2880 corpus sources: 13 modules declared a
    /// table reflection omitted, and 26 reflected one the module never declared. The first
    /// under-binds a consumer's descriptor set; the second demands a buffer nothing reads.
    ///
    /// The module is the fact. Callers that have one observe it here; `reflect_sanitized`, which
    /// never builds a module, keeps the prediction and is documented as an approximation.
    /// Correct each reported `texture_shape` to the image the module actually declares at that
    /// binding.
    ///
    /// The shape is decoded from the AIR type name, and the emitter does not always bind the image
    /// that name implies. A `texturecube` that is only texel-read binds as a `Dim2D` ARRAY image,
    /// because SPIR-V has no cube texel fetch (`resources::discovery`); reflection still said
    /// `Cube`. A consumer that follows it creates a `VK_IMAGE_VIEW_TYPE_CUBE` view for a descriptor
    /// whose shader variable is a 2D array, and Vulkan requires the view type to match the image
    /// type's `Dim`/`Arrayed`, so the dispatch is invalid. Measured over 2880 corpus sources: 2
    /// modules, both cube textures reflected as `Cube` while the module declares 2D arrayed.
    ///
    /// Only a binding whose image variables all declare the SAME image type is corrected. A
    /// function-constant-gated texture argument can put several differently-shaped variables on one
    /// binding -- 67 corpus modules do -- and there the module has no single answer to read; the
    /// consumer selects one by choosing its function constants, and the metadata-derived shape is
    /// left alone.
    ///
    /// `array_ref` and `array_length` describe the descriptor array, not the image, and are left to
    /// the metadata that decides the descriptor count.
    pub(crate) fn reconcile_texture_shapes(&mut self, module: &Module) {
        let types = module
            .types_global_values
            .iter()
            .filter_map(|instruction| Some((instruction.result_id?, instruction)))
            .collect::<std::collections::HashMap<_, _>>();
        let mut declared = std::collections::HashMap::<u32, Option<EmittedImage>>::new();
        for instruction in module
            .types_global_values
            .iter()
            .filter(|instruction| instruction.class.opcode == spirv::Op::Variable)
        {
            let Some(variable) = instruction.result_id else {
                continue;
            };
            let Some(binding) = descriptor_binding_of(module, variable) else {
                continue;
            };
            let Some(image) = instruction
                .result_type
                .and_then(|pointer| pointee_of(&types, pointer))
                .and_then(|pointee| EmittedImage::of(&types, pointee))
            else {
                continue;
            };
            match declared.entry(binding) {
                std::collections::hash_map::Entry::Occupied(mut seen) => {
                    if seen.get() != &Some(image) {
                        seen.insert(None);
                    }
                }
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(Some(image));
                }
            }
        }
        for resource in &mut self.bindings {
            let Some(shape) = resource.texture_shape.as_mut() else {
                continue;
            };
            let Some(binding) = resource.descriptor.map(|location| location.binding) else {
                continue;
            };
            let Some(Some(image)) = declared.get(&binding) else {
                continue;
            };
            shape.dimension = image.dimension;
            shape.arrayed = image.arrayed;
            shape.multisampled = image.multisampled;
            shape.depth = image.depth;
            shape.component = image.component;
            shape.writable = image.writable;
            shape.storage_format = image.storage_format;
        }
    }

    /// Drop a constexpr sampler the finished module does not bind.
    ///
    /// `StaticSampler` is a descriptor the translator invents: nothing in Metal's API declares it,
    /// so the only reason a consumer creates a `VkSampler` at that binding is that this reflection
    /// asked for one. `add_static_samplers` names one per entry of the `!air.sampler_states` root,
    /// which is every constexpr sampler state the source wrote, and the interface pass gives each
    /// the same binding in the same order -- but a state no sample reads leaves a variable nothing
    /// references, and the module drops it. Reflection then describes a sampler that is not there.
    ///
    /// Measured over the 2880-source sample: 112 such bindings in 60 modules, and `StaticSampler`
    /// is the ONLY translator-invented kind still reported without the module declaring it --
    /// `reconcile_buffer_address_table` and `report_synthesized_placeholders` already close the
    /// same gap for the other three. In all 60 the surviving samplers keep their bindings, so this
    /// removes ghosts without moving anything: the pass allocates before the drop, so the states
    /// that remain are still on the bindings that carry them.
    ///
    /// `reflect_sanitized` builds no module and keeps the whole prediction, as it does elsewhere.
    pub(crate) fn retract_unbound_static_samplers(&mut self, module: &Module) {
        let types = module
            .types_global_values
            .iter()
            .filter_map(|instruction| Some((instruction.result_id?, instruction)))
            .collect::<std::collections::HashMap<_, _>>();
        let bound = module
            .types_global_values
            .iter()
            .filter(|instruction| instruction.class.opcode == spirv::Op::Variable)
            .filter_map(|instruction| {
                let variable = instruction.result_id?;
                let pointee = pointee_of(&types, instruction.result_type?)?;
                (types.get(&pointee)?.class.opcode == spirv::Op::TypeSampler)
                    .then(|| descriptor_binding_of(module, variable))
                    .flatten()
            })
            .collect::<std::collections::BTreeSet<_>>();
        self.bindings.retain(|resource| {
            resource.kind != ResourceKind::StaticSampler
                || resource.descriptor.is_none_or(|location| {
                    bound.contains(&location.binding)
                        || bound.contains(
                            &location
                                .binding
                                .saturating_add(COMPARISON_SAMPLER_BINDING_OFFSET),
                        )
                })
        });
    }

    /// Reconcile the ordinary/comparison descriptor pair from the sampler variables the finished
    /// module actually declares.
    ///
    /// Metadata names a sampler once, but the operation-aware lowering may keep only the ordinary
    /// descriptor, both descriptors, or only the comparison descriptor. The module is the fact:
    /// mixed use reports the ordinary primary plus `comparison_descriptor`; comparison-only use
    /// moves the primary to the comparison binding and reports no pair; ordinary-only use keeps the
    /// ordinary primary and reports no pair.
    pub(crate) fn reconcile_sampler_operation_usage(&mut self, module: &Module) {
        let types = module
            .types_global_values
            .iter()
            .filter_map(|instruction| Some((instruction.result_id?, instruction)))
            .collect::<std::collections::HashMap<_, _>>();
        let descriptors = descriptor_variables(module);
        let declared = module
            .types_global_values
            .iter()
            .filter(|instruction| instruction.class.opcode == spirv::Op::Variable)
            .filter_map(|instruction| {
                let variable = instruction.result_id?;
                let (set, binding) = descriptors.get(&variable).copied()?;
                let pointee = pointee_of(&types, instruction.result_type?)?;
                (types.get(&pointee)?.class.opcode == spirv::Op::TypeSampler)
                    .then_some((set, binding))
            })
            .collect::<std::collections::BTreeSet<_>>();
        for resource in &mut self.bindings {
            if !matches!(
                resource.kind,
                ResourceKind::Sampler
                    | ResourceKind::EmbeddedArgBufferSampler
                    | ResourceKind::StaticSampler
            ) {
                continue;
            }
            let Some(mut primary) = resource.descriptor else {
                continue;
            };
            let ordinary_binding = if COMPARISON_SAMPLER_BINDING_RANGE.contains(primary.binding) {
                primary.binding - COMPARISON_SAMPLER_BINDING_OFFSET
            } else {
                primary.binding
            };
            let comparison_binding =
                ordinary_binding.saturating_add(COMPARISON_SAMPLER_BINDING_OFFSET);
            let has_ordinary = declared.contains(&(primary.set, ordinary_binding));
            let has_comparison = declared.contains(&(primary.set, comparison_binding));
            resource.comparison_descriptor = None;
            match (has_ordinary, has_comparison) {
                (true, true) => {
                    primary.binding = ordinary_binding;
                    resource.descriptor = Some(primary);
                    resource.comparison_descriptor = Some(DescriptorLocation {
                        binding: comparison_binding,
                        ..primary
                    });
                }
                (false, true) => {
                    primary.binding = comparison_binding;
                    resource.descriptor = Some(primary);
                }
                (true, false) => {
                    primary.binding = ordinary_binding;
                    resource.descriptor = Some(primary);
                }
                (false, false) => {}
            }
        }
    }

    /// Report the descriptors the passes synthesized with no Metal argument behind them.
    ///
    /// `air.get_read_sampler()` and `air.get_null_texture_*()` each make the interface pass bind a
    /// real resource so an AIR value has a legal SPIR-V type. Nothing in the AIR metadata describes
    /// those bindings, so reflection built from metadata alone reports a descriptor-set layout that
    /// does not cover the module -- the same shape of gap `reconcile_buffer_address_table` closes
    /// for the address table. `bindings` is what translation kept after retracting every
    /// placeholder nothing consumed, filtered to what the finished module still declares; the
    /// module supplies the resource class, so nothing here is inferred from binding numbers.
    pub(crate) fn report_synthesized_placeholders(&mut self, module: &Module, bindings: &[u32]) {
        self.bindings.retain(|resource| {
            !matches!(
                resource.kind,
                ResourceKind::SynthesizedNullTexture | ResourceKind::SynthesizedReadSampler
            )
        });
        let types = module
            .types_global_values
            .iter()
            .filter_map(|instruction| Some((instruction.result_id?, instruction)))
            .collect::<std::collections::HashMap<_, _>>();
        let mut null_textures = 0;
        let mut read_samplers = 0;
        for &binding in bindings {
            let Some(pointee) = module
                .types_global_values
                .iter()
                .filter(|instruction| instruction.class.opcode == spirv::Op::Variable)
                .filter(|instruction| {
                    instruction
                        .result_id
                        .map(|variable| descriptor_binding_of(module, variable) == Some(binding))
                        == Some(true)
                })
                .find_map(|instruction| pointee_of(&types, instruction.result_type?))
            else {
                continue;
            };
            let (kind, metal_index, texture_shape, access) = match types
                .get(&pointee)
                .map(|instruction| instruction.class.opcode)
            {
                Some(spirv::Op::TypeImage) => {
                    let index = null_textures;
                    null_textures += 1;
                    (
                        ResourceKind::SynthesizedNullTexture,
                        index,
                        EmittedImage::of(&types, pointee).map(EmittedImage::texture_shape),
                        Some(ResourceAccess::Sampled),
                    )
                }
                Some(spirv::Op::TypeSampler) => {
                    let index = read_samplers;
                    read_samplers += 1;
                    (ResourceKind::SynthesizedReadSampler, index, None, None)
                }
                _ => continue,
            };
            // A synthesized read sampler is only correct when it filters nothing, and until now the
            // only place that said so was a comment in the lowering that creates it. Report the
            // state, so a consumer binds it from the reflection rather than from a claim about what
            // some harness happens to do.
            let static_sampler = (kind == ResourceKind::SynthesizedReadSampler)
                .then(StaticSamplerState::synthesized_read_sampler);
            self.bindings.push(ResourceBinding {
                kind,
                metal_index,
                descriptor: Some(DescriptorLocation {
                    set: self.descriptor_layout.set,
                    binding,
                    count: 1,
                }),
                comparison_descriptor: None,
                param_index: None,
                stage_input_location: None,
                address_space: None,
                declared_size: None,
                extent: None,
                footprint: None,
                type_layout: None,
                type_name: None,
                texture_shape,
                embedded_source: None,
                access,
                static_sampler,
            });
        }
    }

    pub(crate) fn reconcile_buffer_address_table(&mut self, module: &Module) {
        let mut declared = module
            .types_global_values
            .iter()
            .filter(|instruction| instruction.class.opcode == spirv::Op::Variable)
            .filter_map(|instruction| instruction.result_id)
            .filter_map(|variable| descriptor_binding_of(module, variable))
            .filter(|binding| self.descriptor_layout.synthetic.contains(*binding))
            .collect::<Vec<_>>();
        declared.sort_unstable();
        declared.dedup();
        self.bindings
            .retain(|resource| resource.kind != ResourceKind::BufferAddressTable);
        for (index, binding) in declared.into_iter().enumerate() {
            self.bindings.push(ResourceBinding {
                kind: ResourceKind::BufferAddressTable,
                metal_index: index as u32,
                descriptor: Some(DescriptorLocation {
                    set: self.descriptor_layout.set,
                    binding,
                    count: 1,
                }),
                comparison_descriptor: None,
                param_index: None,
                stage_input_location: None,
                address_space: None,
                declared_size: None,
                extent: None,
                footprint: None,
                type_layout: None,
                type_name: None,
                texture_shape: None,
                embedded_source: None,
                access: Some(ResourceAccess::ReadOnly),
                static_sampler: None,
            });
        }
    }

    pub(crate) fn add_buffer_address_table(&mut self) -> Result<(), String> {
        if self
            .bindings
            .iter()
            .any(|binding| binding.kind == ResourceKind::BufferAddressTable)
        {
            return Ok(());
        }
        let occupied = self
            .bindings
            .iter()
            .filter_map(|resource| resource.descriptor.map(|location| location.binding))
            .chain(
                self.implicit_imageblock_attachments
                    .iter()
                    .map(|attachment| attachment.binding),
            )
            .chain(
                self.fragment_imageblock
                    .iter()
                    .flat_map(|imageblock| &imageblock.members)
                    .filter_map(|member| member.binding),
            )
            .collect::<std::collections::BTreeSet<_>>();
        let binding = (self.descriptor_layout.synthetic.start
            ..self.descriptor_layout.synthetic.end)
            .find(|binding| !occupied.contains(binding))
            .ok_or_else(|| {
                "descriptor binding space exhausted for buffer-address table".to_string()
            })?;
        self.bindings.push(ResourceBinding {
            kind: ResourceKind::BufferAddressTable,
            metal_index: 0,
            descriptor: Some(DescriptorLocation {
                set: self.descriptor_layout.set,
                binding,
                count: 1,
            }),
            comparison_descriptor: None,
            param_index: None,
            stage_input_location: None,
            address_space: None,
            declared_size: None,
            extent: None,
            footprint: None,
            type_layout: None,
            type_name: None,
            texture_shape: None,
            embedded_source: None,
            access: Some(ResourceAccess::ReadOnly),
            static_sampler: None,
        });
        Ok(())
    }

    /// Build reflection for a fragment shader from its parsed meta and (optional) entry name.
    pub fn from_fragment(meta: &FragMeta, entry_point: Option<&str>) -> Self {
        let mut bindings = Vec::new();
        for (idx, role) in &meta.roles {
            let idx = *idx;
            let binding = match role {
                FragRole::Buffer(n) => ResourceBinding {
                    kind: ResourceKind::Buffer,
                    metal_index: *n,
                    descriptor: ResourceBinding::descriptor_at(buffer_resource_binding(*n)),
                    comparison_descriptor: None,
                    param_index: Some(idx),
                    stage_input_location: None,
                    address_space: meta.buffer_address_spaces.get(&idx).copied(),
                    declared_size: meta.buffer_type_sizes.get(&idx).copied(),
                    extent: Some(buffer_extent(
                        meta.buffer_object_sizes.get(&idx).copied(),
                        meta.buffer_type_sizes.get(&idx).copied(),
                        meta.buffer_type_names.get(&idx),
                    )),
                    footprint: None,
                    type_layout: meta.buffer_layouts.get(&idx).cloned(),
                    type_name: meta.buffer_type_names.get(&idx).cloned(),
                    texture_shape: None,
                    embedded_source: None,
                    access: buffer_access(
                        meta.buffer_accesses.get(&idx).copied(),
                        meta.buffer_address_spaces.get(&idx).copied(),
                    ),
                    static_sampler: None,
                },
                FragRole::Texture(n) => texture_binding(*n, Some(idx), &meta.texture_type_names),
                FragRole::Sampler(n) => {
                    push_direct_sampler_bindings(
                        &mut bindings,
                        *n,
                        idx,
                        meta.declared_descriptor_count(idx).unwrap_or(1),
                    );
                    continue;
                }
                FragRole::VisibleFunctionTable(n) => {
                    function_table_binding(ResourceKind::VisibleFunctionTable, *n, idx)
                }
                FragRole::IntersectionFunctionTable(n) => {
                    function_table_binding(ResourceKind::IntersectionFunctionTable, *n, idx)
                }
                FragRole::InstanceAccelerationStructure(n) => ResourceBinding {
                    kind: ResourceKind::AccelerationStructure,
                    metal_index: *n,
                    descriptor: ResourceBinding::descriptor_at(buffer_resource_binding(*n)),
                    comparison_descriptor: None,
                    param_index: Some(idx),
                    stage_input_location: None,
                    address_space: None,
                    declared_size: None,
                    extent: None,
                    footprint: None,
                    type_layout: None,
                    type_name: Some("acceleration_structure<instancing>".into()),
                    texture_shape: None,
                    embedded_source: None,
                    access: Some(ResourceAccess::ReadOnly),
                    static_sampler: None,
                },
                FragRole::PrimitiveAccelerationStructure(n) => ResourceBinding {
                    kind: ResourceKind::AccelerationStructure,
                    metal_index: *n,
                    descriptor: ResourceBinding::descriptor_at(buffer_resource_binding(*n)),
                    comparison_descriptor: None,
                    param_index: Some(idx),
                    stage_input_location: None,
                    address_space: None,
                    declared_size: None,
                    extent: None,
                    footprint: None,
                    type_layout: None,
                    type_name: Some("acceleration_structure<>".into()),
                    texture_shape: None,
                    embedded_source: None,
                    access: Some(ResourceAccess::ReadOnly),
                    static_sampler: None,
                },
                FragRole::ColorInput(n) => ResourceBinding {
                    kind: ResourceKind::ColorInput,
                    metal_index: *n,
                    descriptor: ResourceBinding::descriptor_at(color_input_resource_binding(*n)),
                    comparison_descriptor: None,
                    param_index: Some(idx),
                    stage_input_location: None,
                    address_space: None,
                    declared_size: None,
                    extent: None,
                    footprint: None,
                    type_layout: None,
                    type_name: meta.color_input_type_names.get(n).cloned(),
                    texture_shape: None,
                    embedded_source: None,
                    access: None,
                    static_sampler: None,
                },
                FragRole::Position
                | FragRole::PointCoord
                | FragRole::FrontFacing
                | FragRole::BarycentricCoord { .. }
                | FragRole::PrimitiveId
                | FragRole::SampleId
                | FragRole::SampleMaskIn
                | FragRole::ViewportArrayIndex
                | FragRole::RenderTargetArrayIndex
                | FragRole::AmplificationId
                | FragRole::AmplificationCount
                | FragRole::Varying(_)
                | FragRole::ImageblockData
                | FragRole::ExecutionGroup { .. }
                | FragRole::VariantAbsentTexture
                | FragRole::Other => {
                    continue;
                }
            };
            bindings.push(binding);
        }
        append_embedded_resources(
            &mut bindings,
            &meta.embedded_textures,
            &meta.embedded_samplers,
            &meta.embedded_arguments,
        );
        let varyings = meta
            .varying_types
            .keys()
            .chain(meta.varying_names.keys())
            .chain(meta.varying_user_semantics.keys())
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|loc| Varying {
                location: loc,
                type_name: meta.varying_types.get(&loc).cloned(),
                name: meta.varying_names.get(&loc).cloned(),
                user_semantic: meta.varying_user_semantics.get(&loc).cloned(),
                per_primitive: meta.varying_interpolation(loc).per_primitive,
            })
            .collect();
        let render_targets = meta
            .render_target_members
            .iter()
            .map(|(member, location)| RenderTarget {
                member_index: *member,
                location: *location,
                type_name: meta.render_target_type_names.get(member).cloned(),
            })
            .collect();
        let acceleration_structures = collect_embedded_acceleration_structures(
            &meta.embedded_acceleration_structures,
            &bindings,
        );
        ShaderReflection {
            reflection_version: REFLECTION_VERSION,
            normalized_sampler_coordinates: false,
            descriptor_layout: DescriptorLayout::default(),
            stage: ShaderStage::Fragment,
            entry_point: entry_point.map(str::to_string),
            argument_buffer_roots: declared_argument_buffer_roots(
                &meta.argument_buffer_params,
                &bindings,
            ),
            bindings,
            argument_resource_tables: None,
            argument_buffer_fields: embedded_argument_fields(&meta.embedded_arguments),
            vertex_attributes: Vec::new(),
            varyings,
            render_targets,
            depth_members: meta.depth_members.clone(),
            depth_qualifier: meta.depth_qualifier,
            stencil_members: meta.stencil_members.clone(),
            local_size: None,
            max_work_group_size: None,
            kernel_dispatch: None,
            vertex_builtins: None,
            tessellation: None,
            object: None,
            mesh: None,
            acceleration_structures,
            imageblock_layouts: Vec::new(),
            implicit_imageblock_attachments: implicit_imageblock_planes(
                &meta.implicit_imageblock_attachments,
            ),
            fragment_imageblock: meta.fragment_imageblock.as_ref().map(|imageblock| {
                FragmentImageblock {
                    sample_size: imageblock.sample_size,
                    members: imageblock
                        .members
                        .iter()
                        .enumerate()
                        .map(|(index, member)| {
                            let index = index as u32;
                            let reads = imageblock.inputs.iter().any(|projection| {
                                projection
                                    .members
                                    .iter()
                                    .any(|projected| projected.master_member == index)
                            });
                            let writes = imageblock.outputs.iter().any(|projection| {
                                projection
                                    .members
                                    .iter()
                                    .any(|projected| projected.master_member == index)
                            });
                            FragmentImageblockMember {
                                offset: member.offset,
                                size: member.size,
                                type_name: member.type_name.clone(),
                                semantic: member.semantic.clone(),
                                raster_order_group: member.raster_order_group,
                                binding: (reads || writes)
                                    .then(|| fragment_imageblock_resource_binding(index))
                                    .flatten(),
                                access: match (reads, writes) {
                                    (true, true) => ResourceAccess::ReadWrite,
                                    (true, false) => ResourceAccess::ReadOnly,
                                    (false, true) => ResourceAccess::WriteOnly,
                                    (false, false) => ResourceAccess::Unused,
                                },
                            }
                        })
                        .collect(),
                    inputs: imageblock.inputs.clone(),
                    outputs: imageblock.outputs.clone(),
                }
            }),
            datalayout: None,
            runtime_sampler_specializations: Vec::new(),
            runtime_storage_image_specializations: Vec::new(),
            function_constants: Vec::new(),
        }
    }

    /// Build reflection for a vertex shader from its parsed meta and (optional) entry name.
    pub fn from_vertex(meta: &VertMeta, entry_point: Option<&str>) -> Self {
        let is_tessellation = meta.is_tessellation_evaluation();
        let vertex_builtins = VertexBuiltins {
            uses_vertex_index: meta.roles.iter().any(|(_, r)| *r == VertRole::VertexId),
            uses_instance_index: !is_tessellation
                && meta.roles.iter().any(|(_, r)| *r == VertRole::InstanceId),
            writes_position: meta.output_roles.contains(&VertOutRole::Position),
        };
        let mut bindings = Vec::new();
        for (idx, role) in &meta.roles {
            let idx = *idx;
            let binding = match role {
                VertRole::Buffer(n) => ResourceBinding {
                    kind: ResourceKind::Buffer,
                    metal_index: *n,
                    descriptor: ResourceBinding::descriptor_at(buffer_resource_binding(*n)),
                    comparison_descriptor: None,
                    param_index: Some(idx),
                    stage_input_location: None,
                    address_space: meta.buffer_address_spaces.get(&idx).copied(),
                    declared_size: meta.buffer_type_sizes.get(&idx).copied(),
                    extent: Some(buffer_extent(
                        meta.buffer_object_sizes.get(&idx).copied(),
                        meta.buffer_type_sizes.get(&idx).copied(),
                        meta.buffer_type_names.get(&idx),
                    )),
                    footprint: None,
                    type_layout: meta.buffer_layouts.get(&idx).cloned(),
                    type_name: meta.buffer_type_names.get(&idx).cloned(),
                    texture_shape: None,
                    embedded_source: None,
                    access: buffer_access(
                        meta.buffer_accesses.get(&idx).copied(),
                        meta.buffer_address_spaces.get(&idx).copied(),
                    ),
                    static_sampler: None,
                },
                VertRole::Texture(n) => texture_binding(*n, Some(idx), &meta.texture_type_names),
                VertRole::Sampler(n) => {
                    push_direct_sampler_bindings(
                        &mut bindings,
                        *n,
                        idx,
                        meta.declared_descriptor_count(idx).unwrap_or(1),
                    );
                    continue;
                }
                VertRole::VisibleFunctionTable(n) => {
                    function_table_binding(ResourceKind::VisibleFunctionTable, *n, idx)
                }
                VertRole::IntersectionFunctionTable(n) => {
                    function_table_binding(ResourceKind::IntersectionFunctionTable, *n, idx)
                }
                VertRole::InstanceAccelerationStructure(n) => ResourceBinding {
                    kind: ResourceKind::AccelerationStructure,
                    metal_index: *n,
                    descriptor: ResourceBinding::descriptor_at(buffer_resource_binding(*n)),
                    comparison_descriptor: None,
                    param_index: Some(idx),
                    stage_input_location: None,
                    address_space: None,
                    declared_size: None,
                    extent: None,
                    footprint: None,
                    type_layout: None,
                    type_name: Some("acceleration_structure<instancing>".into()),
                    texture_shape: None,
                    embedded_source: None,
                    access: Some(ResourceAccess::ReadOnly),
                    static_sampler: None,
                },
                VertRole::PrimitiveAccelerationStructure(n) => ResourceBinding {
                    kind: ResourceKind::AccelerationStructure,
                    metal_index: *n,
                    descriptor: ResourceBinding::descriptor_at(buffer_resource_binding(*n)),
                    comparison_descriptor: None,
                    param_index: Some(idx),
                    stage_input_location: None,
                    address_space: None,
                    declared_size: None,
                    extent: None,
                    footprint: None,
                    type_layout: None,
                    type_name: Some("acceleration_structure<>".into()),
                    texture_shape: None,
                    embedded_source: None,
                    access: Some(ResourceAccess::ReadOnly),
                    static_sampler: None,
                },
                VertRole::VertexInput(_)
                | VertRole::VertexId
                | VertRole::InstanceId
                | VertRole::PatchControlPoints
                | VertRole::PatchInput(_)
                | VertRole::PositionInPatch
                | VertRole::PatchId
                | VertRole::AmplificationId
                | VertRole::AmplificationCount
                | VertRole::ExecutionGroup { .. }
                | VertRole::VariantAbsentTexture
                | VertRole::Other => continue,
            };
            bindings.push(binding);
        }
        append_embedded_resources(
            &mut bindings,
            &meta.embedded_textures,
            &meta.embedded_samplers,
            &meta.embedded_arguments,
        );
        let vertex_attributes = meta
            .vertex_input_types
            .keys()
            .chain(meta.vertex_input_names.keys())
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|loc| VertexAttribute {
                location: loc,
                type_name: meta.vertex_input_types.get(&loc).cloned(),
                name: meta.vertex_input_names.get(&loc).cloned(),
            })
            .collect();
        let varyings = meta
            .output_roles
            .iter()
            .filter_map(|role| match role {
                VertOutRole::Varying(loc) => Some(Varying {
                    location: *loc,
                    type_name: meta.output_varying_types.get(loc).cloned(),
                    name: meta.output_varying_names.get(loc).cloned(),
                    user_semantic: meta.output_varying_user_semantics.get(loc).cloned(),
                    per_primitive: false,
                }),
                _ => None,
            })
            .collect();
        let acceleration_structures = collect_embedded_acceleration_structures(
            &meta.embedded_acceleration_structures,
            &bindings,
        );
        ShaderReflection {
            reflection_version: REFLECTION_VERSION,
            normalized_sampler_coordinates: false,
            descriptor_layout: DescriptorLayout::default(),
            stage: if is_tessellation {
                ShaderStage::TessellationEvaluation
            } else {
                ShaderStage::Vertex
            },
            entry_point: entry_point.map(str::to_string),
            argument_buffer_roots: declared_argument_buffer_roots(
                &meta.argument_buffer_params,
                &bindings,
            ),
            bindings,
            argument_resource_tables: None,
            argument_buffer_fields: embedded_argument_fields(&meta.embedded_arguments),
            vertex_attributes,
            varyings,
            render_targets: Vec::new(),
            depth_members: Vec::new(),
            depth_qualifier: None,
            stencil_members: Vec::new(),
            local_size: None,
            max_work_group_size: None,
            kernel_dispatch: None,
            vertex_builtins: Some(vertex_builtins),
            tessellation: meta.tessellation.as_ref().map(|tessellation| {
                let mut patch_input_locations = meta
                    .roles
                    .iter()
                    .filter_map(|(_, role)| match role {
                        VertRole::PatchInput(location) => Some(*location),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                patch_input_locations.sort_unstable();
                let patch_attributes = patch_input_locations
                    .iter()
                    .map(|location| TessellationAttribute {
                        location: *location,
                        type_name: meta.patch_input_types.get(location).cloned(),
                    })
                    .collect();
                TessellationInterface {
                    domain: tessellation.domain,
                    control_point_count: tessellation.control_point_count,
                    control_point_locations: tessellation
                        .control_point_fields
                        .iter()
                        .map(|field| field.location)
                        .collect(),
                    patch_input_locations,
                    control_point_attributes: tessellation
                        .control_point_fields
                        .iter()
                        .map(|field| TessellationAttribute {
                            location: field.location,
                            type_name: field.type_name.clone(),
                        })
                        .collect(),
                    patch_attributes,
                    instance_id: tessellation_system_attribute(meta, &VertRole::InstanceId),
                    amplification_id: tessellation_system_attribute(
                        meta,
                        &VertRole::AmplificationId,
                    ),
                    amplification_count: tessellation_system_attribute(
                        meta,
                        &VertRole::AmplificationCount,
                    ),
                }
            }),
            object: None,
            mesh: None,
            acceleration_structures,
            imageblock_layouts: Vec::new(),
            implicit_imageblock_attachments: implicit_imageblock_planes(
                &meta.implicit_imageblock_attachments,
            ),
            fragment_imageblock: None,
            datalayout: None,
            runtime_sampler_specializations: Vec::new(),
            runtime_storage_image_specializations: Vec::new(),
            function_constants: Vec::new(),
        }
    }

    /// Build reflection for a compute kernel from its parsed meta, entry name, and local size.
    pub fn from_kernel(meta: &KernMeta, entry_point: Option<&str>, local_size: [u32; 3]) -> Self {
        Self::from_threadgroup_stage(ShaderStage::Kernel, meta, entry_point, local_size)
    }

    /// Build reflection for a Metal 3 object shader (`TaskEXT`) from its parsed meta.
    pub fn from_object(meta: &KernMeta, entry_point: Option<&str>, local_size: [u32; 3]) -> Self {
        Self::from_threadgroup_stage(ShaderStage::Object, meta, entry_point, local_size)
    }

    /// Build reflection for a Metal 3 mesh shader (`MeshEXT`) from its parsed meta.
    pub fn from_mesh(meta: &KernMeta, entry_point: Option<&str>, local_size: [u32; 3]) -> Self {
        Self::from_threadgroup_stage(ShaderStage::Mesh, meta, entry_point, local_size)
    }

    fn from_threadgroup_stage(
        stage: ShaderStage,
        meta: &KernMeta,
        entry_point: Option<&str>,
        local_size: [u32; 3],
    ) -> Self {
        let mut bindings = Vec::new();
        let stage_input_bindings = meta.stage_input_bindings();
        for (idx, role) in &meta.roles {
            let idx = *idx;
            let binding = match role {
                KernRole::Buffer(n) => {
                    let address_space = meta.buffer_address_spaces.get(&idx).copied();
                    let threadgroup = address_space == Some(ADDRESS_SPACE_THREADGROUP);
                    let kind = if threadgroup {
                        ResourceKind::ThreadgroupBuffer
                    } else {
                        ResourceKind::Buffer
                    };
                    ResourceBinding {
                        kind,
                        metal_index: *n,
                        descriptor: if threadgroup {
                            None
                        } else {
                            ResourceBinding::descriptor_at(buffer_resource_binding(*n))
                        },
                        comparison_descriptor: None,
                        param_index: Some(idx),
                        stage_input_location: None,
                        address_space,
                        declared_size: meta.buffer_type_sizes.get(&idx).copied(),
                        extent: Some(buffer_extent(
                            meta.buffer_object_sizes.get(&idx).copied(),
                            meta.buffer_type_sizes.get(&idx).copied(),
                            meta.buffer_type_names.get(&idx),
                        )),
                        footprint: None,
                        type_layout: meta.buffer_layouts.get(&idx).cloned(),
                        type_name: meta.buffer_type_names.get(&idx).cloned(),
                        texture_shape: None,
                        embedded_source: None,
                        access: buffer_access(
                            meta.buffer_accesses.get(&idx).copied(),
                            address_space,
                        ),
                        static_sampler: None,
                    }
                }
                KernRole::Texture(n) => texture_binding(*n, Some(idx), &meta.texture_type_names),
                KernRole::Sampler(n) => {
                    push_direct_sampler_bindings(
                        &mut bindings,
                        *n,
                        idx,
                        meta.declared_descriptor_count(idx).unwrap_or(1),
                    );
                    continue;
                }
                KernRole::StageInput(location) => {
                    let metal_index = stage_input_bindings
                        .get(&idx)
                        .copied()
                        .expect("stage-input binding was allocated");
                    ResourceBinding {
                        kind: ResourceKind::KernelStageInput,
                        metal_index,
                        descriptor: ResourceBinding::descriptor_at(buffer_resource_binding(
                            metal_index,
                        )),
                        comparison_descriptor: None,
                        param_index: Some(idx),
                        stage_input_location: Some(*location),
                        address_space: None,
                        declared_size: None,
                        extent: Some(BufferExtent::Unbounded),
                        footprint: None,
                        type_layout: None,
                        type_name: meta.stage_input_type_names.get(&idx).cloned(),
                        texture_shape: None,
                        embedded_source: None,
                        access: Some(ResourceAccess::ReadOnly),
                        static_sampler: None,
                    }
                }
                KernRole::AccelerationStructureShadow(n) => ResourceBinding {
                    kind: ResourceKind::AccelerationStructureShadow,
                    metal_index: *n,
                    descriptor: ResourceBinding::descriptor_at(buffer_resource_binding(*n)),
                    comparison_descriptor: None,
                    param_index: Some(idx),
                    stage_input_location: None,
                    address_space: None,
                    declared_size: None,
                    extent: None,
                    footprint: None,
                    type_layout: None,
                    type_name: None,
                    texture_shape: None,
                    embedded_source: None,
                    access: None,
                    static_sampler: None,
                },
                KernRole::InstanceAccelerationStructure(n) => ResourceBinding {
                    kind: ResourceKind::AccelerationStructure,
                    metal_index: *n,
                    descriptor: ResourceBinding::descriptor_at(buffer_resource_binding(*n)),
                    comparison_descriptor: None,
                    param_index: Some(idx),
                    stage_input_location: None,
                    address_space: None,
                    declared_size: None,
                    extent: None,
                    footprint: None,
                    type_layout: None,
                    type_name: Some("acceleration_structure<instancing>".into()),
                    texture_shape: None,
                    embedded_source: None,
                    access: Some(ResourceAccess::ReadOnly),
                    static_sampler: None,
                },
                KernRole::PrimitiveAccelerationStructure(n) => ResourceBinding {
                    kind: ResourceKind::PrimitiveAccelerationStructure,
                    metal_index: *n,
                    descriptor: None,
                    comparison_descriptor: None,
                    param_index: Some(idx),
                    stage_input_location: None,
                    address_space: None,
                    declared_size: None,
                    extent: None,
                    footprint: None,
                    type_layout: None,
                    type_name: Some("acceleration_structure<>".into()),
                    texture_shape: None,
                    embedded_source: None,
                    access: Some(ResourceAccess::ReadOnly),
                    static_sampler: None,
                },
                KernRole::PrimitiveAccelerationStructureShadow(n) => ResourceBinding {
                    kind: ResourceKind::PrimitiveAccelerationStructure,
                    metal_index: *n,
                    descriptor: ResourceBinding::descriptor_at(buffer_resource_binding(*n)),
                    comparison_descriptor: None,
                    param_index: Some(idx),
                    stage_input_location: None,
                    address_space: None,
                    declared_size: None,
                    extent: Some(BufferExtent::Unbounded),
                    footprint: None,
                    type_layout: None,
                    type_name: Some("acceleration_structure<>".into()),
                    texture_shape: None,
                    embedded_source: None,
                    access: Some(ResourceAccess::ReadOnly),
                    static_sampler: None,
                },
                KernRole::VisibleFunctionTable(n) => {
                    function_table_binding(ResourceKind::VisibleFunctionTable, *n, idx)
                }
                KernRole::IntersectionFunctionTable(n) => {
                    function_table_binding(ResourceKind::IntersectionFunctionTable, *n, idx)
                }
                _ => continue,
            };
            bindings.push(binding);
        }
        append_embedded_resources(
            &mut bindings,
            &meta.embedded_textures,
            &meta.embedded_samplers,
            &meta.embedded_arguments,
        );
        let payload_role = meta.roles.iter().find_map(|(idx, role)| match role {
            KernRole::Payload { byte_size } => {
                let sz = (*byte_size > 0)
                    .then_some(*byte_size)
                    .or_else(|| meta.buffer_type_sizes.get(idx).copied());
                Some(sz)
            }
            _ => None,
        });
        let has_payload = payload_role.is_some();
        let role_payload_size = payload_role.flatten();
        let object = (stage == ShaderStage::Object).then(|| {
            let om = meta.object_meta.as_ref();
            ObjectReflection {
                has_payload: has_payload || om.is_some_and(|m| m.has_payload),
                payload_size: om
                    .and_then(|m| (m.payload_size > 0).then_some(m.payload_size))
                    .or(role_payload_size),
                object_grid_dims: om.and_then(|m| m.object_grid_dims),
                max_total_threadgroups_per_mesh_grid: om
                    .and_then(|m| m.max_total_threadgroups_per_mesh_grid),
                emulated_payload: false,
                payload_stride: None,
            }
        });
        let mut varyings = Vec::new();
        let mesh = (stage == ShaderStage::Mesh).then(|| {
            let mm = meta.mesh_meta.clone().unwrap_or_default();
            let mut vertex_outputs = Vec::new();
            let mut primitive_outputs = Vec::new();
            let mut writes_position = false;
            let mut writes_cull_primitive = false;
            let mut writes_layer = false;
            let mut writes_viewport_index = false;
            for member in &mm.vertex_outputs {
                match member.kind {
                    crate::meta::MeshOutputKind::Position => writes_position = true,
                    crate::meta::MeshOutputKind::VertexVarying(loc) => {
                        vertex_outputs.push(MeshOutputLocation {
                            location: loc,
                            per_primitive: false,
                            type_name: member.type_name.clone(),
                            name: member.name.clone(),
                            user_semantic: member.user_semantic.clone(),
                        });
                        varyings.push(Varying {
                            location: loc,
                            type_name: member.type_name.clone(),
                            name: member.name.clone(),
                            user_semantic: member.user_semantic.clone(),
                            per_primitive: false,
                        });
                    }
                    _ => {}
                }
            }
            for member in &mm.primitive_outputs {
                match member.kind {
                    crate::meta::MeshOutputKind::CullPrimitive => writes_cull_primitive = true,
                    crate::meta::MeshOutputKind::Layer => writes_layer = true,
                    crate::meta::MeshOutputKind::ViewportIndex => writes_viewport_index = true,
                    crate::meta::MeshOutputKind::PrimitiveVarying(loc) => {
                        primitive_outputs.push(MeshOutputLocation {
                            location: loc,
                            per_primitive: true,
                            type_name: member.type_name.clone(),
                            name: member.name.clone(),
                            user_semantic: member.user_semantic.clone(),
                        });
                        varyings.push(Varying {
                            location: loc,
                            type_name: member.type_name.clone(),
                            name: member.name.clone(),
                            user_semantic: member.user_semantic.clone(),
                            per_primitive: true,
                        });
                    }
                    _ => {}
                }
            }
            MeshReflection {
                topology: mm.topology,
                max_vertices: mm.max_vertices,
                max_primitives: mm.max_primitives,
                has_payload: has_payload || mm.has_payload,
                payload_size: (mm.payload_size > 0)
                    .then_some(mm.payload_size)
                    .or(role_payload_size),
                writes_position,
                writes_cull_primitive,
                writes_layer,
                writes_viewport_index,
                vertex_outputs,
                primitive_outputs,
                emulated_payload: false,
                payload_stride: None,
            }
        });
        let acceleration_structures = collect_embedded_acceleration_structures(
            &meta.embedded_acceleration_structures,
            &bindings,
        );
        ShaderReflection {
            reflection_version: REFLECTION_VERSION,
            normalized_sampler_coordinates: false,
            descriptor_layout: DescriptorLayout::default(),
            stage,
            entry_point: entry_point.map(str::to_string),
            argument_buffer_roots: declared_argument_buffer_roots(
                &meta.argument_buffer_params,
                &bindings,
            ),
            bindings,
            argument_resource_tables: None,
            argument_buffer_fields: embedded_argument_fields(&meta.embedded_arguments),
            vertex_attributes: Vec::new(),
            varyings,
            render_targets: Vec::new(),
            depth_members: Vec::new(),
            depth_qualifier: None,
            stencil_members: Vec::new(),
            local_size: Some(local_size),
            max_work_group_size: meta.max_work_group_size,
            kernel_dispatch: (stage == ShaderStage::Kernel).then(KernelDispatch::safe_default),
            vertex_builtins: None,
            tessellation: None,
            object,
            mesh,
            acceleration_structures,
            imageblock_layouts: {
                let mut ibs: Vec<ImageblockLayout> = meta
                    .imageblock_layouts
                    .iter()
                    .map(|(idx, ty)| ImageblockLayout {
                        param_index: *idx,
                        type_layout: ty.clone(),
                    })
                    .collect();
                ibs.sort_by_key(|ib| ib.param_index);
                ibs
            },
            implicit_imageblock_attachments: implicit_imageblock_planes(
                &meta.implicit_imageblock_attachments,
            ),
            fragment_imageblock: None,
            datalayout: None,
            runtime_sampler_specializations: Vec::new(),
            runtime_storage_image_specializations: Vec::new(),
            function_constants: Vec::new(),
        }
    }

    /// The binding for a given resource kind + Metal index, if present.
    pub fn binding_at(&self, kind: ResourceKind, metal_index: u32) -> Option<&ResourceBinding> {
        self.bindings
            .iter()
            .find(|b| b.kind == kind && b.metal_index == metal_index)
    }

    /// Tighten declared buffer access using LLVM parameter attributes on the translated entry.
    /// `readonly` / `writeonly` apply transitively to calls made by the function and are therefore
    /// stronger than AIR's sometimes-broad `air.read_write` metadata. A parameter absent from the
    /// body is classified `Unused`; ambiguous uses retain the conservative declared classification.
    pub(crate) fn refine_buffer_access_from_entry(&mut self, ll: &str) {
        let Some(entry) = self.entry_point.as_deref() else {
            return;
        };
        let Some((args, body)) = llvm_entry_args_and_body(ll, entry) else {
            return;
        };
        for binding in &mut self.bindings {
            if !matches!(
                binding.kind,
                ResourceKind::Buffer | ResourceKind::ThreadgroupBuffer
            ) {
                continue;
            }
            let Some(param_index) = binding
                .param_index
                .and_then(|idx| usize::try_from(idx).ok())
            else {
                continue;
            };
            let Some(arg) = args.get(param_index) else {
                continue;
            };
            let Some(name) = percent_tokens(arg).last().copied() else {
                continue;
            };
            if !ssa_token_occurs(body, name) || llvm_arg_has_attribute(arg, "readnone") {
                binding.access = Some(ResourceAccess::Unused);
            } else if llvm_arg_has_attribute(arg, "readonly") {
                binding.access = Some(ResourceAccess::ReadOnly);
            } else if llvm_arg_has_attribute(arg, "writeonly") {
                binding.access = Some(ResourceAccess::WriteOnly);
            }
        }
    }

    pub(crate) fn add_static_samplers(&mut self, ll: &str) -> Result<(), String> {
        let constants = parse_static_sampler_constants(ll)?;
        if constants.is_empty() {
            return Ok(());
        }
        let mut occupied = self
            .bindings
            .iter()
            .filter_map(|binding| binding.descriptor.map(|descriptor| descriptor.binding))
            .collect::<std::collections::BTreeSet<_>>();
        for words in constants {
            let binding = (self.descriptor_layout.samplers.start
                ..self.descriptor_layout.samplers.end)
                .find(|binding| !occupied.contains(binding))
                .ok_or_else(|| {
                    format!(
                        "AIR constexpr sampler count exceeds descriptor band \
                         [{},{})",
                        self.descriptor_layout.samplers.start, self.descriptor_layout.samplers.end
                    )
                })?;
            occupied.insert(binding);
            self.bindings.push(ResourceBinding {
                kind: ResourceKind::StaticSampler,
                metal_index: binding - self.descriptor_layout.samplers.start,
                descriptor: Some(DescriptorLocation {
                    set: self.descriptor_layout.set,
                    binding,
                    count: 1,
                }),
                comparison_descriptor: None,
                param_index: None,
                stage_input_location: None,
                address_space: None,
                declared_size: None,
                extent: None,
                footprint: None,
                type_layout: None,
                type_name: None,
                texture_shape: None,
                embedded_source: None,
                access: None,
                static_sampler: Some(StaticSamplerState::from_air_words(words)?),
            });
        }
        Ok(())
    }
}

fn llvm_entry_args_and_body<'a>(ll: &'a str, entry: &str) -> Option<(Vec<&'a str>, &'a str)> {
    let plain = format!("@{entry}(");
    let quoted = format!("@\"{entry}\"(");
    let start = ll.lines().position(|line| {
        line.trim_start().starts_with("define ")
            && (line.contains(&plain) || line.contains(&quoted))
    })?;
    let byte_start = ll
        .lines()
        .take(start)
        .map(|line| line.len() + 1)
        .sum::<usize>();
    let function = &ll[byte_start..];
    // Search from the entry symbol, rather than taking the first `{` / `(` in the header: an LLVM
    // function may return an aggregate such as `<{ i32, i32 }>`, and those delimiters precede its
    // parameter list.
    let symbol = function.find(&plain).or_else(|| function.find(&quoted))?;
    let open = function[symbol..].find('(')? + symbol;
    let mut depth = 0u32;
    let mut close = None;
    for (offset, character) in function[open..].char_indices() {
        match character {
            '(' => depth += 1,
            ')' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    close = Some(open + offset);
                    break;
                }
            }
            _ => {}
        }
    }
    let close = close?;
    let header_end = function[close + 1..].find('{')? + close + 1;
    let args = split_top_level_llvm(&function[open + 1..close]);
    let tail = &function[header_end + 1..];
    let body_end = tail.find("\n}").unwrap_or(tail.len());
    Some((args, &tail[..body_end]))
}

fn split_top_level_llvm(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0i32;
    for (index, character) in text.char_indices() {
        match character {
            '(' | '[' | '{' | '<' => depth += 1,
            ')' | ']' | '}' | '>' => depth -= 1,
            ',' if depth == 0 => {
                out.push(text[start..index].trim());
                start = index + 1;
            }
            _ => {}
        }
    }
    if !text[start..].trim().is_empty() {
        out.push(text[start..].trim());
    }
    out
}

fn percent_tokens(text: &str) -> Vec<&str> {
    text.split('%')
        .skip(1)
        .filter_map(|tail| {
            let token = tail
                .split(|character: char| {
                    !(character.is_ascii_alphanumeric() || character == '_' || character == '.')
                })
                .next()?;
            (!token.is_empty()).then_some(token)
        })
        .collect()
}

fn ssa_token_occurs(text: &str, name: &str) -> bool {
    percent_tokens(text).contains(&name)
}

fn llvm_arg_has_attribute(arg: &str, attribute: &str) -> bool {
    arg.split(|character: char| !(character.is_ascii_alphanumeric() || character == '_'))
        .any(|token| token == attribute)
}

pub(crate) const STATIC_SAMPLER_METADATA: &str = "!air.sampler_states = !{";

fn parse_static_sampler_constants(ll: &str) -> Result<Vec<[u64; 2]>, String> {
    let mut names = static_sampler_metadata_globals(ll)?;
    if names.is_empty() {
        return Ok(Vec::new());
    }
    let mut globals = std::collections::HashMap::<&str, [u64; 2]>::new();

    for raw in ll.lines() {
        let line = raw.trim();
        if line.starts_with('@') && line.contains(" constant ") {
            let Some((name, _)) = line.split_once(" = ") else {
                continue;
            };
            let mut values = line.split("i64 ").skip(1).filter_map(|tail| {
                tail.split(|ch: char| ch == ',' || ch == ']' || ch.is_whitespace())
                    .find(|token| !token.is_empty())
                    .and_then(|token| token.parse::<i64>().ok())
                    .map(|value| value as u64)
            });
            if let Some(first) = values.next() {
                globals.insert(name, [first, values.next().unwrap_or(0)]);
            }
        }
    }
    // The interface pass sorts the same globals with the same key, from SPIR-V `OpName` rather
    // than from this root. The key is total, so both sequences agree and the state reported here
    // belongs to the binding the module gave that global.
    names.sort_by_key(|name| crate::meta::static_sampler_name_order(name));
    names
        .into_iter()
        .map(|name| {
            globals.get(name).copied().ok_or_else(|| {
                format!("AIR sampler-state global {name} has no i64 initializer")
            })
        })
        .collect()
}

pub(crate) fn static_sampler_metadata_globals(ll: &str) -> Result<Vec<&str>, String> {
    if !ll.contains(STATIC_SAMPLER_METADATA) {
        return Ok(Vec::new());
    }
    let mut nodes = std::collections::HashMap::<u32, &str>::new();
    let mut root = None;
    for raw in ll.lines() {
        let line = raw.trim();
        if let Some(body) = line.strip_prefix(STATIC_SAMPLER_METADATA) {
            root = Some(metadata_refs(body));
            continue;
        }
        let Some(rest) = line.strip_prefix('!') else {
            continue;
        };
        let Some((id, body)) = rest.split_once(" = !{") else {
            continue;
        };
        if let Ok(id) = id.parse::<u32>() {
            nodes.insert(id, body.trim_end_matches('}'));
        }
    }

    let Some(root) = root else {
        return Ok(Vec::new());
    };
    let mut names = Vec::with_capacity(root.len());
    for node_id in root {
        let body = nodes
            .get(&node_id)
            .ok_or_else(|| format!("AIR sampler-state metadata node !{node_id} is missing"))?;
        if !body.contains("!\"air.sampler_state\"") {
            return Err(format!(
                "AIR sampler-state root references non-sampler node !{node_id}"
            ));
        }
        names.push(global_name(body)
            .ok_or_else(|| format!("AIR sampler-state node !{node_id} has no global"))?);
    }
    Ok(names)
}

fn metadata_refs(body: &str) -> Vec<u32> {
    body.split('!')
        .skip(1)
        .filter_map(|tail| {
            let digits = tail
                .chars()
                .take_while(|character| character.is_ascii_digit())
                .collect::<String>();
            (!digits.is_empty())
                .then(|| digits.parse::<u32>().ok())
                .flatten()
        })
        .collect()
}

fn global_name(body: &str) -> Option<&str> {
    let start = body.find('@')?;
    let rest = &body[start..];
    let end = rest
        .find(|character: char| {
            character.is_whitespace() || matches!(character, ',' | ')' | ']' | '}')
        })
        .unwrap_or(rest.len());
    Some(&rest[..end])
}

fn texture_binding(
    n: u32,
    param_index: Option<u32>,
    type_names: &std::collections::HashMap<u32, String>,
) -> ResourceBinding {
    let type_name = param_index.and_then(|idx| type_names.get(&idx).cloned());
    let texture_shape = type_name.as_deref().map(texture_shape_from_name);
    let (kind, access) = classify_texture(texture_shape.as_ref());
    let descriptor_binding = if access == ResourceAccess::Storage {
        storage_texture_resource_binding(n)
    } else {
        texture_resource_binding(n)
    };
    let mut descriptor = ResourceBinding::descriptor_at(descriptor_binding);
    if let (Some(location), Some(shape)) = (descriptor.as_mut(), texture_shape.as_ref()) {
        // Same derivation the interface pass sizes its `OpTypeArray` from, so what a consumer
        // allocates always matches what the module declares.
        location.count = shape.descriptor_count();
    }
    ResourceBinding {
        kind,
        metal_index: n,
        descriptor,
        comparison_descriptor: None,
        param_index,
        stage_input_location: None,
        address_space: None,
        declared_size: None,
        extent: None,
        footprint: None,
        type_layout: None,
        type_name,
        texture_shape,
        embedded_source: None,
        access: Some(access),
        static_sampler: None,
    }
}

/// Classify a texture argument from its decoded [`TextureShape`], matching the interface pass's
/// `texture_arg_storage` (M2). A `write`/`read_write` texture lowers to a storage image; texture
/// handle arrays are runtime-indexed descriptor arrays whose access follows the inner texture
/// qualifier; everything else is a sampled image. This is the DECLARED access — the authoritative
/// Metal qualifier — so it is translate-time exact for a top-level texture argument. No decoded
/// shape (no type name carried) falls back to a plain sampled 2D texture.
fn classify_texture(shape: Option<&TextureShape>) -> (ResourceKind, ResourceAccess) {
    let Some(shape) = shape else {
        return (ResourceKind::Texture, ResourceAccess::Sampled);
    };
    if shape.array_ref {
        (
            ResourceKind::TextureArray,
            if shape.writable {
                ResourceAccess::Storage
            } else {
                ResourceAccess::Sampled
            },
        )
    } else if shape.writable {
        (ResourceKind::StorageImage, ResourceAccess::Storage)
    } else {
        (ResourceKind::Texture, ResourceAccess::Sampled)
    }
}

fn buffer_extent(
    object_size: Option<u32>,
    declared_size: Option<u32>,
    type_name: Option<&String>,
) -> BufferExtent {
    match (object_size, declared_size, type_name) {
        (Some(bytes), _, _) => BufferExtent::Object { bytes },
        (None, Some(_), _) | (None, None, Some(_)) => BufferExtent::Unbounded,
        (None, None, None) => BufferExtent::Unknown,
    }
}

fn buffer_access(
    declared: Option<BufferAccess>,
    address_space: Option<u32>,
) -> Option<ResourceAccess> {
    match declared {
        Some(BufferAccess::ReadOnly) => Some(ResourceAccess::ReadOnly),
        Some(BufferAccess::WriteOnly) => Some(ResourceAccess::WriteOnly),
        Some(BufferAccess::ReadWrite) => Some(ResourceAccess::ReadWrite),
        None if address_space == Some(ADDRESS_SPACE_CONSTANT) => Some(ResourceAccess::ReadOnly),
        None => None,
    }
}

fn append_embedded_resources(
    bindings: &mut Vec<ResourceBinding>,
    textures: &[crate::meta::EmbeddedTexture],
    samplers: &[crate::meta::EmbeddedSampler],
    arguments: &[crate::meta::EmbeddedArgument],
) {
    for embedded in textures {
        let descriptor_binding = if embedded.storage_format.is_some() {
            storage_texture_resource_binding(embedded.synthetic_texture_index)
                .unwrap_or(STORAGE_TEXTURE_BINDING_RANGE.end)
        } else {
            texture_resource_binding(embedded.synthetic_texture_index)
                .unwrap_or(TEXTURE_BINDING_RANGE.end)
        };
        bindings.push(ResourceBinding {
            kind: ResourceKind::EmbeddedArgBufferTexture,
            metal_index: embedded.synthetic_texture_index,
            descriptor: Some(DescriptorLocation {
                set: RESOURCE_DESCRIPTOR_SET,
                binding: descriptor_binding,
                count: embedded.array_length.unwrap_or(1),
            }),
            comparison_descriptor: None,
            param_index: None,
            stage_input_location: None,
            address_space: None,
            declared_size: None,
            extent: None,
            footprint: None,
            type_layout: None,
            type_name: None,
            texture_shape: Some(TextureShape {
                dimension: TextureDimension::from_spirv_dim(embedded.dim),
                arrayed: embedded.arrayed,
                multisampled: false,
                depth: embedded.depth,
                component: TextureComponent::from_image_comp(embedded.comp),
                writable: embedded.storage_format.is_some(),
                array_ref: embedded.array_length.is_some(),
                array_length: embedded.array_length,
                storage_format: embedded.storage_format,
            }),
            embedded_source: Some(EmbeddedArgBuffer {
                buffer_param_index: embedded.buffer_param_index,
                buffer_index: embedded.buffer_index,
                field_offset: embedded.field_offset,
                field_ordinal: embedded.field_ordinal,
                argument_index: embedded.argument_index,
                resource_buffer_index: None,
            }),
            access: Some(if embedded.storage_format.is_some() {
                ResourceAccess::Storage
            } else {
                ResourceAccess::Sampled
            }),
            static_sampler: None,
        });
    }
    for sampler in samplers {
        let mut binding = sampler_binding(sampler.synthetic_sampler_index, None);
        if let Some(descriptor) = &mut binding.descriptor {
            descriptor.count = sampler.array_length.unwrap_or(1);
        }
        binding.kind = ResourceKind::EmbeddedArgBufferSampler;
        binding.embedded_source = Some(EmbeddedArgBuffer {
            buffer_param_index: sampler.buffer_param_index,
            buffer_index: sampler.buffer_index,
            field_offset: sampler.field_offset,
            field_ordinal: sampler.field_ordinal,
            argument_index: sampler.argument_index,
            resource_buffer_index: None,
        });
        bindings.push(binding);
    }
    for argument in arguments {
        let Some(resource_index) = argument.resource_buffer_index else {
            continue;
        };
        bindings.push(ResourceBinding {
            kind: ResourceKind::EmbeddedArgBufferBuffer,
            metal_index: resource_index,
            descriptor: None,
            comparison_descriptor: None,
            param_index: None,
            stage_input_location: None,
            address_space: argument.resource_address_space,
            declared_size: argument.resource_declared_size,
            extent: Some(buffer_extent(None, argument.resource_declared_size, None)),
            footprint: None,
            type_layout: None,
            type_name: None,
            texture_shape: None,
            embedded_source: Some(EmbeddedArgBuffer {
                buffer_param_index: argument.buffer_param_index,
                buffer_index: argument.buffer_index,
                field_offset: argument.field_offset,
                field_ordinal: argument.field_ordinal,
                argument_index: argument.argument_index,
                resource_buffer_index: Some(resource_index),
            }),
            access: buffer_access(argument.resource_access, argument.resource_address_space),
            static_sampler: None,
        });
    }
}

fn embedded_argument_fields(arguments: &[crate::meta::EmbeddedArgument]) -> Vec<EmbeddedArgBuffer> {
    arguments
        .iter()
        .map(|argument| EmbeddedArgBuffer {
            buffer_param_index: argument.buffer_param_index,
            buffer_index: argument.buffer_index,
            field_offset: argument.field_offset,
            field_ordinal: argument.field_ordinal,
            argument_index: argument.argument_index,
            resource_buffer_index: argument.resource_buffer_index,
        })
        .collect()
}

fn push_direct_sampler_bindings(
    bindings: &mut Vec<ResourceBinding>,
    base_slot: u32,
    param_index: u32,
    count: u32,
) {
    let fits = count > 0
        && base_slot
            .checked_add(count)
            .is_some_and(|end| end <= SAMPLER_ARGUMENT_COUNT);
    if !fits {
        let mut rejected = sampler_binding(base_slot, Some(param_index));
        rejected.descriptor = None;
        bindings.push(rejected);
        return;
    }
    for offset in 0..count {
        bindings.push(sampler_binding(base_slot + offset, Some(param_index)));
    }
}

fn sampler_binding(n: u32, param_index: Option<u32>) -> ResourceBinding {
    ResourceBinding {
        kind: ResourceKind::Sampler,
        metal_index: n,
        descriptor: ResourceBinding::descriptor_at(sampler_resource_binding(n)),
        comparison_descriptor: None,
        param_index,
        stage_input_location: None,
        address_space: None,
        declared_size: None,
        extent: None,
        footprint: None,
        type_layout: None,
        type_name: None,
        texture_shape: None,
        embedded_source: None,
        access: None,
        static_sampler: None,
    }
}

fn function_table_binding(
    kind: ResourceKind,
    metal_index: u32,
    param_index: u32,
) -> ResourceBinding {
    let type_name = match kind {
        ResourceKind::VisibleFunctionTable => "visible_function_table",
        ResourceKind::IntersectionFunctionTable => "intersection_function_table",
        _ => unreachable!("function-table helper requires a function-table kind"),
    };
    ResourceBinding {
        kind,
        metal_index,
        descriptor: None,
        comparison_descriptor: None,
        param_index: Some(param_index),
        stage_input_location: None,
        address_space: None,
        declared_size: None,
        extent: None,
        footprint: None,
        type_layout: None,
        type_name: Some(type_name.into()),
        texture_shape: None,
        embedded_source: None,
        access: Some(ResourceAccess::ReadOnly),
        static_sampler: None,
    }
}

#[cfg(test)]
mod tests;
