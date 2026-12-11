// SPDX-License-Identifier: LGPL-3.0-or-later
//! C ABI v5 translator entry points: full `metal2vulkan` descriptor parity + canonical
//! `VariantKey` JSON specialization bridge, coexisting cleanly with ABI v4.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_char;
use std::mem::size_of;
use std::ptr;
use std::slice;
use std::time::{Duration, Instant};

use metal2vulkan::cache::VariantKey;
use metal2vulkan::device::Device;
use metal2vulkan::metal::format::ExtendedRange;
use metal2vulkan::metal::sampler::AddressModeMap;
use metal2vulkan::metal::{
    BlendFactor, BlendOperation, ColorWriteMask, IndexType, PixelFormat, PrimitiveTopologyClass,
    SamplerAddressMode, TessellationControlPointIndexType, TessellationFactorFormat,
    TessellationFactorStepFunction, TessellationPartitionMode, TextureWriteRoundingMode, Winding,
};
use metal2vulkan::pipeline::{
    AmplificationDraws, BandPrimitive, ColorAttachmentDescriptor, ComputePipelineDescriptor,
    FunctionDescriptor, MeshPipelineDescriptor, PrivateRenderState, RenderPipelineDescriptor,
    SampledType, SlotClass, SlotRef, Stage, StageSource, StorageImageChoice, StorageImageClass,
    TessellationDescriptor, TileRenderPipelineDescriptor,
};
use metal2vulkan::{vk, Budget};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::air_inspect::AirCapabilitySummary;
use crate::device_profile::{
    self, GarnetProfileExtras, GarnetxV4DeviceProfile, GarnetxV5DeviceProfile,
    GARNETX_V5_ABI_VERSION,
};
use crate::metadata::{self, V5RuntimeFacts};
use crate::{
    alloc_out_buffer, ffi_guard, pixel_format_from_raw, populate_linked_library_resolved,
    read_bytes, read_opt_utf8, read_stage_input_descriptor, read_vertex_descriptor,
    resolve_handle_linked, try_emit_conv2d_from_decoded, try_emit_marker_from_decoded,
    try_emit_matmul2d_from_decoded, words_to_bytes, CachedDecoded, CachedModule,
    GarnetxV4LinkedHandle, GarnetxV4Module, GarnetxV4VertexDescriptor, DEFAULT_TIMEOUT_MS,
    GARNETX_RC_BAD_ARGS, GARNETX_RC_REFUSED, GARNETX_V4_OPT_NO_FOLD_MATMUL2D,
    GARNETX_V4_OPT_OPENCL_MODE, GARNETX_V4_OPT_PARTIAL_THREADGROUPS,
    GARNETX_V4_OPT_RASTERIZATION_DISABLED, GARNETX_V4_OPT_RT_CURVES, GARNETX_V4_OPT_RT_IFT,
    GARNETX_V4_OPT_RT_MOTION, GARNETX_V4_OPT_WIDE_BUFFERS, MAX_LINKED_MODULES,
};

pub const GARNETX_V5_MAX_COLORS: u32 = 8;
pub const GARNETX_V5_OPT_TRY_MATMUL2D: u32 = 1 << 10;
pub const GARNETX_V5_NO_EXPLICIT_VIS_GROUP: u32 = u32::MAX;
const MAX_VARIANT_JSON_BYTES: usize = 64 * 1024;

// ============================================================================
// Wire-ABI C structs (byte-identical to garnetxlate.h & garnet_xlate_v5.h)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV5ColorAttachment {
    pub pixel_format: u32,
    pub blending_enabled: u32,
    pub src_rgb: u32,
    pub dst_rgb: u32,
    pub rgb_op: u32,
    pub src_alpha: u32,
    pub dst_alpha: u32,
    pub alpha_op: u32,
    pub write_mask: u32,
}

impl Default for GarnetxV5ColorAttachment {
    fn default() -> Self {
        Self {
            pixel_format: 0,
            blending_enabled: 0,
            src_rgb: 1, // MTLBlendFactorOne
            dst_rgb: 0, // MTLBlendFactorZero
            rgb_op: 0,  // MTLBlendOperationAdd
            src_alpha: 1,
            dst_alpha: 0,
            alpha_op: 0,
            write_mask: 0,
        }
    }
}

impl GarnetxV5ColorAttachment {
    pub fn with_format(pixel_format: u32) -> Self {
        Self {
            pixel_format,
            write_mask: if pixel_format != 0 { 0xF } else { 0 },
            ..Self::default()
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV5TessellationDesc {
    pub partition_mode: u32,
    pub output_winding_order: u32,
    pub control_point_index_type: u32,
    pub step_function: u32,
    pub max_tessellation_factor: u32,
    pub factor_scale_enabled: u32,
    pub tessellation_factor_format: u32,
    pub reserved: u32,
}

impl Default for GarnetxV5TessellationDesc {
    fn default() -> Self {
        Self {
            partition_mode: 0,           // Pow2
            output_winding_order: 0,     // Clockwise
            control_point_index_type: 0, // None
            step_function: 0,            // Constant
            max_tessellation_factor: 16,
            factor_scale_enabled: 0,
            tessellation_factor_format: 0, // Half
            reserved: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV5PrivateRenderState {
    pub struct_size: u32,
    pub reserved: u32,
    pub sample_mask: u64,
    pub alpha_test_function: u64,
    pub logic_operation: u64,
    pub vertex_amplification_mode: u64,
    pub sample_coverage_bits: u32,
    pub sample_coverage_invert: u32,
    pub alpha_test_enabled: u32,
    pub logic_operation_enabled: u32,
    pub clip_distance_enable_mask: u32,
    pub point_smooth_enabled: u32,
    pub point_coord_lower_left: u32,
    pub point_size_output_vs: u32,
    pub two_side_enabled: u32,
    pub vertex_depth_compare_clamp_mask: u32,
    pub fragment_depth_compare_clamp_mask: u32,
    pub depth_stencil_write_disabled: u32,
    pub needs_custom_border_color_samplers: u32,
    pub explicit_visibility_group_id: u32,
    pub open_gl_mode_enabled: u32,
    pub padding: u32,
}

impl Default for GarnetxV5PrivateRenderState {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            reserved: 0,
            sample_mask: u64::MAX,
            alpha_test_function: 0,
            logic_operation: 0,
            vertex_amplification_mode: 0,
            sample_coverage_bits: 1.0f32.to_bits(),
            sample_coverage_invert: 0,
            alpha_test_enabled: 0,
            logic_operation_enabled: 0,
            clip_distance_enable_mask: 0xFF,
            point_smooth_enabled: 0,
            point_coord_lower_left: 0,
            point_size_output_vs: 0,
            two_side_enabled: 0,
            vertex_depth_compare_clamp_mask: 0,
            fragment_depth_compare_clamp_mask: 0,
            depth_stencil_write_disabled: 0,
            needs_custom_border_color_samplers: 0,
            explicit_visibility_group_id: GARNETX_V5_NO_EXPLICIT_VIS_GROUP,
            open_gl_mode_enabled: 0,
            padding: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV5StageSpec {
    pub module: *const GarnetxV4Module,
    pub air: *const u8,
    pub air_len: usize,
    pub entry_name: *const u8,
    pub entry_name_len: usize,
    pub linked: *const GarnetxV4LinkedHandle,
    pub nlinked: usize,
}

impl Default for GarnetxV5StageSpec {
    fn default() -> Self {
        Self {
            module: ptr::null(),
            air: ptr::null(),
            air_len: 0,
            entry_name: ptr::null(),
            entry_name_len: 0,
            linked: ptr::null(),
            nlinked: 0,
        }
    }
}

impl GarnetxV5StageSpec {
    fn is_empty(&self) -> bool {
        self.module.is_null() && self.air.is_null() && self.air_len == 0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV5ComputePipelineDesc {
    pub struct_size: u32,
    pub version: u32,
    pub flags: u32,
    pub timeout_ms: u32,
    pub kernel: GarnetxV5StageSpec,
    pub stage_input: *const GarnetxV4VertexDescriptor,
    pub max_total_threads_per_threadgroup: u32,
    pub tg_size_is_multiple_of_exec_width: u32,
    pub support_icb: u32,
    pub max_call_stack_depth: u32,
    pub open_cl_mode: u32,
    pub reserved: u32,
}

impl Default for GarnetxV5ComputePipelineDesc {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            version: GARNETX_V5_ABI_VERSION,
            flags: 0,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            kernel: GarnetxV5StageSpec::default(),
            stage_input: ptr::null(),
            max_total_threads_per_threadgroup: 0,
            tg_size_is_multiple_of_exec_width: 0,
            support_icb: 0,
            max_call_stack_depth: 1,
            open_cl_mode: 0,
            reserved: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV5TilePipelineDesc {
    pub struct_size: u32,
    pub version: u32,
    pub flags: u32,
    pub timeout_ms: u32,
    pub tile: GarnetxV5StageSpec,
    pub color_formats: [u32; 8],
    pub raster_sample_count: u32,
    pub threadgroup_size_matches_tile_size: u32,
    pub max_total_threads_per_threadgroup: u32,
    pub max_call_stack_depth: u32,
}

impl Default for GarnetxV5TilePipelineDesc {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            version: GARNETX_V5_ABI_VERSION,
            flags: 0,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            tile: GarnetxV5StageSpec::default(),
            color_formats: [0; 8],
            raster_sample_count: 1,
            threadgroup_size_matches_tile_size: 0,
            max_total_threads_per_threadgroup: 0,
            max_call_stack_depth: 1,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV5RenderPipelineDesc {
    pub struct_size: u32,
    pub version: u32,
    pub flags: u32,
    pub timeout_ms: u32,
    pub vertex: GarnetxV5StageSpec,
    pub fragment: GarnetxV5StageSpec,
    pub color_attachments: [GarnetxV5ColorAttachment; 8],
    pub depth_format: u32,
    pub stencil_format: u32,
    pub raster_sample_count: u32,
    pub alpha_to_coverage: u32,
    pub alpha_to_one: u32,
    pub rasterization_enabled: u32,
    pub input_primitive_topology: u32,
    pub max_vertex_amplification_count: u32,
    pub support_icb: u32,
    pub max_vertex_call_stack_depth: u32,
    pub max_fragment_call_stack_depth: u32,
    pub texture_write_rounding_mode: u32,
    pub reserved: u32,
    pub vertex_descriptor: *const GarnetxV4VertexDescriptor,
    pub tessellation: *const GarnetxV5TessellationDesc,
    pub private_state: *const GarnetxV5PrivateRenderState,
}

impl Default for GarnetxV5RenderPipelineDesc {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            version: GARNETX_V5_ABI_VERSION,
            flags: 0,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            vertex: GarnetxV5StageSpec::default(),
            fragment: GarnetxV5StageSpec::default(),
            color_attachments: [GarnetxV5ColorAttachment::default(); 8],
            depth_format: 0,
            stencil_format: 0,
            raster_sample_count: 1,
            alpha_to_coverage: 0,
            alpha_to_one: 0,
            rasterization_enabled: 1,
            input_primitive_topology: 0, // Unspecified
            max_vertex_amplification_count: 1,
            support_icb: 0,
            max_vertex_call_stack_depth: 1,
            max_fragment_call_stack_depth: 1,
            texture_write_rounding_mode: 0, // TowardZero
            reserved: 0,
            vertex_descriptor: ptr::null(),
            tessellation: ptr::null(),
            private_state: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV5MeshPipelineDesc {
    pub struct_size: u32,
    pub version: u32,
    pub flags: u32,
    pub timeout_ms: u32,
    pub object: GarnetxV5StageSpec,
    pub mesh: GarnetxV5StageSpec,
    pub fragment: GarnetxV5StageSpec,
    pub color_attachments: [GarnetxV5ColorAttachment; 8],
    pub depth_format: u32,
    pub stencil_format: u32,
    pub raster_sample_count: u32,
    pub rasterization_enabled: u32,
    pub alpha_to_coverage: u32,
    pub alpha_to_one: u32,
    pub support_icb: u32,
    pub texture_write_rounding_mode: u32,
    pub max_total_threads_per_object_tg: u32,
    pub max_total_threads_per_mesh_tg: u32,
    pub max_total_threadgroups_per_mesh_grid: u32,
    pub obj_tg_multiple_of_exec_width: u32,
    pub mesh_tg_multiple_of_exec_width: u32,
    pub payload_memory_length: u32,
    pub max_vertex_amplification_count: u32,
    pub reserved: u32,
}

impl Default for GarnetxV5MeshPipelineDesc {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            version: GARNETX_V5_ABI_VERSION,
            flags: 0,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            object: GarnetxV5StageSpec::default(),
            mesh: GarnetxV5StageSpec::default(),
            fragment: GarnetxV5StageSpec::default(),
            color_attachments: [GarnetxV5ColorAttachment::default(); 8],
            depth_format: 0,
            stencil_format: 0,
            raster_sample_count: 1,
            rasterization_enabled: 1,
            alpha_to_coverage: 0,
            alpha_to_one: 0,
            support_icb: 0,
            texture_write_rounding_mode: 0,
            max_total_threads_per_object_tg: 0,
            max_total_threads_per_mesh_tg: 0,
            max_total_threadgroups_per_mesh_grid: 0,
            obj_tg_multiple_of_exec_width: 0,
            mesh_tg_multiple_of_exec_width: 0,
            payload_memory_length: 0,
            max_vertex_amplification_count: 1,
            reserved: 0,
        }
    }
}

// ============================================================================
// Canonical VariantKey JSON parser & digest
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum SlotRefInput {
    Named(SlotRef),
    Tuple([u32; 3]),
}

impl SlotRefInput {
    fn into_slot_ref(self) -> Result<SlotRef, String> {
        match self {
            SlotRefInput::Named(s) => Ok(s),
            SlotRefInput::Tuple([stage_id, class_id, index]) => {
                let stage = match stage_id {
                    0 => Stage::Vertex,
                    1 => Stage::Fragment,
                    2 => Stage::Kernel,
                    3 => Stage::Object,
                    4 => Stage::Mesh,
                    other => return Err(format!("invalid slot stage id {other}")),
                };
                let class = match class_id {
                    0 => SlotClass::Buffer,
                    1 => SlotClass::Texture,
                    2 => SlotClass::Sampler,
                    other => return Err(format!("invalid slot class id {other}")),
                };
                Ok(SlotRef {
                    stage,
                    class,
                    index,
                })
            }
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum PixelFormatInput {
    Raw(u32),
    Named(PixelFormat),
}

impl PixelFormatInput {
    fn into_pixel_format(self) -> Result<PixelFormat, String> {
        match self {
            PixelFormatInput::Named(pf) => Ok(pf),
            PixelFormatInput::Raw(raw) => pixel_format_from_raw(raw).map_err(|(_, m)| m),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ZeroedColorsInput {
    Map(BTreeMap<String, PixelFormatInput>),
    Pairs(Vec<(u32, PixelFormatInput)>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ExtendedRangeInput {
    Native(ExtendedRange),
    Raw(u32),
    Named(String),
}

impl ExtendedRangeInput {
    fn into_extended_range(self) -> Result<ExtendedRange, String> {
        match self {
            ExtendedRangeInput::Native(er) => Ok(er),
            ExtendedRangeInput::Raw(raw) => {
                match raw {
                    1 => Ok(ExtendedRange::Bgr10 { srgb: false }),
                    2 => Ok(ExtendedRange::Bgra10 { srgb: false }),
                    3 => Ok(ExtendedRange::Planes { srgb: false }),
                    other => {
                        let pf = pixel_format_from_raw(other).map_err(|(_, m)| m)?;
                        ExtendedRange::of(pf).ok_or_else(|| {
                        format!("pixel format {pf:?} ({other}) is not an Apple extended-range format")
                    })
                    }
                }
            }
            ExtendedRangeInput::Named(s) => match s.as_str() {
                "Bgr10" | "BGR10_XR" => Ok(ExtendedRange::Bgr10 { srgb: false }),
                "Bgr10Srgb" | "BGR10_XR_sRGB" => Ok(ExtendedRange::Bgr10 { srgb: true }),
                "Bgra10" | "BGRA10_XR" => Ok(ExtendedRange::Bgra10 { srgb: false }),
                "Bgra10Srgb" | "BGRA10_XR_sRGB" => Ok(ExtendedRange::Bgra10 { srgb: true }),
                "Planes" | "RGB10A8_2P_XR10" => Ok(ExtendedRange::Planes { srgb: false }),
                "PlanesSrgb" | "RGB10A8_2P_XR10_sRGB" => Ok(ExtendedRange::Planes { srgb: true }),
                other => Err(format!("unknown extended_range variant '{other}'")),
            },
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum SampledTypeInput {
    Native(SampledType),
    Text(String),
}

impl SampledTypeInput {
    fn into_sampled_type(self) -> Result<SampledType, String> {
        match self {
            SampledTypeInput::Native(st) => Ok(st),
            SampledTypeInput::Text(s) => match s.as_str() {
                "Float" | "Half" | "float" | "half" => Ok(SampledType::Float),
                "Uint" | "uint" => Ok(SampledType::Uint),
                "Sint" | "sint" => Ok(SampledType::Sint),
                "Uint64" | "uint64" => Ok(SampledType::Uint64),
                other => Err(format!("unknown cross_class sampled type '{other}'")),
            },
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum IndexTypeInput {
    Native(IndexType),
    Raw(u32),
}

impl IndexTypeInput {
    fn into_index_type(self) -> Result<IndexType, String> {
        match self {
            IndexTypeInput::Native(it) => Ok(it),
            IndexTypeInput::Raw(raw) => IndexType::try_from(raw)
                .map_err(|_| format!("invalid primitive_id_indices raw IndexType {raw}")),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AddressModeMapInput {
    Native(AddressModeMap),
    Raw([u32; 6]),
}

impl AddressModeMapInput {
    fn into_address_mode_map(self) -> Result<AddressModeMap, String> {
        match self {
            AddressModeMapInput::Native(m) => Ok(m),
            AddressModeMapInput::Raw(raw) => {
                let mut map = AddressModeMap::IDENTITY;
                for (i, &target) in raw.iter().enumerate() {
                    let from = SamplerAddressMode::try_from(i as u32)
                        .map_err(|_| format!("invalid source SamplerAddressMode {i}"))?;
                    let to = SamplerAddressMode::try_from(target)
                        .map_err(|_| format!("invalid target SamplerAddressMode {target}"))?;
                    map = map.with(from, to);
                }
                Ok(map)
            }
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnisoSamplerInput {
    Slot(SlotRefInput),
    Pair(SlotRefInput, #[allow(dead_code)] u32),
}

#[derive(Debug, Deserialize)]
struct AmplificationDrawsInput {
    #[serde(default)]
    layered: bool,
    #[serde(default)]
    viewports: bool,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct GarnetxV5VariantInput {
    #[serde(default)]
    emulated_simdgroups: bool,
    #[serde(default)]
    flat_grid: bool,
    #[serde(default)]
    call_threadgroups: bool,
    #[serde(default)]
    folded_groups: bool,
    #[serde(default)]
    partial_threadgroups: bool,
    #[serde(default)]
    replay_bindings: bool,
    #[serde(default)]
    merged_draws: bool,
    #[serde(default)]
    depth_clamp_range: bool,
    #[serde(default)]
    rotated_weights: bool,
    #[serde(default)]
    quad_primitive_ids: bool,
    #[serde(default)]
    private_list: bool,
    #[serde(default)]
    addressed_function_tables: bool,
    #[serde(default)]
    region_viewports: bool,
    #[serde(default)]
    indirect_range: bool,

    #[serde(default)]
    kept_imageblock_bytes: Option<u32>,
    #[serde(default)]
    primitive_id_indices: Option<IndexTypeInput>,
    #[serde(default)]
    line_band: Option<BandPrimitive>,
    #[serde(default)]
    amplification_draws: Option<AmplificationDrawsInput>,
    #[serde(default)]
    max_call_stack_depth: Option<u32>,

    #[serde(default)]
    zeroed_colors: Option<ZeroedColorsInput>,
    #[serde(default)]
    dropped_colors: Vec<u32>,

    #[serde(default)]
    storage_images: Vec<(SlotRefInput, StorageImageChoice)>,
    #[serde(default)]
    srgb_textures: Vec<SlotRefInput>,
    #[serde(default)]
    srgb_storage: Vec<SlotRefInput>,
    #[serde(default)]
    swizzled_storage: Vec<SlotRefInput>,
    #[serde(default)]
    open_cl_lines: Vec<SlotRefInput>,
    #[serde(default)]
    psb_slots: Vec<SlotRefInput>,

    #[serde(default)]
    texel_buffer_parts: Vec<(SlotRefInput, u32)>,
    #[serde(default)]
    cubic_samplers: Vec<(SlotRefInput, u32)>,
    #[serde(default)]
    anisotropic_samplers: Vec<AnisoSamplerInput>,
    #[serde(default)]
    extended_range: Vec<(SlotRefInput, ExtendedRangeInput)>,
    #[serde(default)]
    cross_class: Vec<(SlotRefInput, SampledTypeInput)>,
    #[serde(default)]
    address_maps: Vec<(SlotRefInput, AddressModeMapInput)>,
}

/// Extra variant directives that sit on `LoweringInputs` or pipeline descriptors rather than
/// `VariantKey` itself, kept alongside `VariantKey` for canonical hashing and lowering.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
struct ExtraVariantDirectives {
    srgb_storage: BTreeSet<SlotRef>,
    indirect_range: bool,
    max_call_stack_depth: Option<u32>,
}

impl ExtraVariantDirectives {
    fn is_empty(&self) -> bool {
        self.srgb_storage.is_empty() && !self.indirect_range && self.max_call_stack_depth.is_none()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ParsedVariant {
    key: VariantKey,
    extra: ExtraVariantDirectives,
}

impl ParsedVariant {
    fn is_empty(&self) -> bool {
        self.key.is_empty() && self.extra.is_empty()
    }

    fn canonical_sha256(&self) -> Result<[u8; 32], String> {
        #[derive(Serialize)]
        struct Canonical<'a> {
            key: &'a VariantKey,
            extra: &'a ExtraVariantDirectives,
        }
        let canon = serde_json::to_vec(&Canonical {
            key: &self.key,
            extra: &self.extra,
        })
        .map_err(|e| format!("failed to canonicalize VariantKey: {e}"))?;
        let mut hasher = Sha256::new();
        hasher.update(b"garnetx-v5-variant\0");
        hasher.update(&canon);
        Ok(hasher.finalize().into())
    }
}

fn parse_variant_json(
    variant_json: *const u8,
    variant_json_len: usize,
) -> Result<ParsedVariant, (i32, String)> {
    if variant_json.is_null() {
        if variant_json_len != 0 {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!("variant_json is null with non-zero length {variant_json_len}"),
            ));
        }
        return Ok(ParsedVariant::default());
    }
    if variant_json_len == 0 {
        return Ok(ParsedVariant::default());
    }
    if variant_json_len > MAX_VARIANT_JSON_BYTES {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!("variant_json_len {variant_json_len} exceeds {MAX_VARIANT_JSON_BYTES}"),
        ));
    }
    let raw = unsafe { slice::from_raw_parts(variant_json, variant_json_len) };
    let trimmed = std::str::from_utf8(raw)
        .map_err(|_| {
            (
                GARNETX_RC_BAD_ARGS,
                "variant_json is not valid UTF-8".to_owned(),
            )
        })?
        .trim();
    if trimmed.is_empty() || trimmed == "{}" {
        return Ok(ParsedVariant::default());
    }

    let input: GarnetxV5VariantInput = serde_json::from_str(trimmed)
        .map_err(|e| (GARNETX_RC_BAD_ARGS, format!("invalid variant_json: {e}")))?;

    let mut key = VariantKey::new();
    let mut extra = ExtraVariantDirectives::default();

    key.emulated_simdgroups = input.emulated_simdgroups;
    key.flat_grid = input.flat_grid;
    key.call_threadgroups = input.call_threadgroups;
    key.folded_groups = input.folded_groups;
    key.partial_threadgroups = input.partial_threadgroups;
    key.replay_bindings = input.replay_bindings;
    key.merged_draws = input.merged_draws;
    key.depth_clamp_range = input.depth_clamp_range;
    key.rotated_weights = input.rotated_weights;
    key.quad_primitive_ids = input.quad_primitive_ids;
    key.private_list = input.private_list;
    key.addressed_function_tables = input.addressed_function_tables;
    key.region_viewports = input.region_viewports;
    key.kept_imageblock_bytes = input.kept_imageblock_bytes;
    key.line_band = input.line_band;

    if let Some(it) = input.primitive_id_indices {
        key.primitive_id_indices =
            Some(it.into_index_type().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?);
    }
    if let Some(amp) = input.amplification_draws {
        key.amplification_draws = Some(AmplificationDraws::new(amp.layered, amp.viewports));
    }
    extra.indirect_range = input.indirect_range;
    extra.max_call_stack_depth = input.max_call_stack_depth.filter(|&d| d > 1);

    if let Some(zc) = input.zeroed_colors {
        match zc {
            ZeroedColorsInput::Map(m) => {
                for (k, pf) in m {
                    let idx: u32 = k.parse().map_err(|_| {
                        (
                            GARNETX_RC_BAD_ARGS,
                            format!("zeroed_colors key '{k}' is not a valid u32"),
                        )
                    })?;
                    if idx >= GARNETX_V5_MAX_COLORS {
                        return Err((
                            GARNETX_RC_BAD_ARGS,
                            format!("zeroed_colors index {idx} >= 8"),
                        ));
                    }
                    let fmt = pf
                        .into_pixel_format()
                        .map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
                    key.zeroed_colors.insert(idx, fmt);
                }
            }
            ZeroedColorsInput::Pairs(pairs) => {
                for (idx, pf) in pairs {
                    if idx >= GARNETX_V5_MAX_COLORS {
                        return Err((
                            GARNETX_RC_BAD_ARGS,
                            format!("zeroed_colors index {idx} >= 8"),
                        ));
                    }
                    let fmt = pf
                        .into_pixel_format()
                        .map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
                    key.zeroed_colors.insert(idx, fmt);
                }
            }
        }
    }
    for idx in input.dropped_colors {
        if idx >= GARNETX_V5_MAX_COLORS {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!("dropped_colors index {idx} >= 8"),
            ));
        }
        key.dropped_colors.insert(idx);
    }

    for (slot, choice) in input.storage_images {
        let sr = slot.into_slot_ref().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        key.storage_images.insert(sr, choice);
    }
    for slot in input.srgb_storage {
        let sr = slot.into_slot_ref().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        extra.srgb_storage.insert(sr);
        key.storage_images.entry(sr).or_insert_with(|| {
            StorageImageChoice::new(vk::Format::UNDEFINED, StorageImageClass::SrgbEncode)
        });
    }
    for slot in input.srgb_textures {
        let sr = slot.into_slot_ref().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        key.srgb_textures.insert(sr);
    }
    for slot in input.swizzled_storage {
        let sr = slot.into_slot_ref().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        key.swizzled_storage.insert(sr);
    }
    for slot in input.open_cl_lines {
        let sr = slot.into_slot_ref().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        key.open_cl_lines.insert(sr);
    }
    for slot in input.psb_slots {
        let sr = slot.into_slot_ref().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        key.psb_slots.insert(sr);
    }
    for (slot, parts) in input.texel_buffer_parts {
        let sr = slot.into_slot_ref().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        if parts < 2 {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!("texel_buffer_parts must be >= 2, got {parts}"),
            ));
        }
        key.texel_buffer_parts.insert(sr, parts);
    }
    for (slot, word) in input.cubic_samplers {
        let sr = slot.into_slot_ref().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        key.cubic_samplers.insert(sr, word);
    }
    for item in input.anisotropic_samplers {
        let sr = match item {
            AnisoSamplerInput::Slot(s) | AnisoSamplerInput::Pair(s, _) => {
                s.into_slot_ref().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?
            }
        };
        key.anisotropic_samplers.insert(sr);
    }
    for (slot, er) in input.extended_range {
        let sr = slot.into_slot_ref().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        let ex = er
            .into_extended_range()
            .map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        key.extended_range.insert(sr, ex);
    }
    for (slot, st) in input.cross_class {
        let sr = slot.into_slot_ref().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        let ty = st
            .into_sampled_type()
            .map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        key.cross_class.insert(sr, ty);
    }
    for (slot, am) in input.address_maps {
        let sr = slot.into_slot_ref().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        let map = am
            .into_address_mode_map()
            .map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        key.address_maps.insert(sr, map);
    }

    Ok(ParsedVariant { key, extra })
}

// ============================================================================
// Descriptor & Stage helpers
// ============================================================================

fn read_profile_v5(
    profile: *const GarnetxV5DeviceProfile,
) -> Result<(Device, GarnetProfileExtras, GarnetxV4DeviceProfile), (i32, String)> {
    let p5 = if profile.is_null() {
        GarnetxV5DeviceProfile::default_radv()
    } else {
        unsafe { *profile }
    };
    let (device, extras) =
        device_profile::build_device_v5(&p5).map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
    Ok((device, extras, p5.to_v4()))
}

fn make_budget(timeout_ms: u32) -> Budget {
    let ms = if timeout_ms == 0 {
        DEFAULT_TIMEOUT_MS
    } else {
        timeout_ms
    };
    Budget::with_deadline(Instant::now().checked_add(Duration::from_millis(u64::from(ms))))
}

fn validate_raster_samples(raw: u32) -> Result<u32, (i32, String)> {
    if raw == 0 {
        return Ok(1);
    }
    if raw > 64 || !raw.is_power_of_two() {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!("invalid raster_sample_count {raw} (expected 0 or power-of-two 1..=64)"),
        ));
    }
    Ok(raw)
}

fn build_color_attachments(
    raw: &[GarnetxV5ColorAttachment; 8],
) -> Result<[Option<ColorAttachmentDescriptor>; 8], (i32, String)> {
    let mut out = [None; 8];
    for (i, ca) in raw.iter().enumerate() {
        if ca.pixel_format == 0 {
            continue;
        }
        let pf = pixel_format_from_raw(ca.pixel_format)?;
        let mut desc = ColorAttachmentDescriptor::new(pf);
        desc.blending_enabled = ca.blending_enabled != 0;
        desc.source_rgb_blend_factor = BlendFactor::try_from(ca.src_rgb).map_err(|_| {
            (
                GARNETX_RC_BAD_ARGS,
                format!("color[{i}]: unknown src_rgb BlendFactor {}", ca.src_rgb),
            )
        })?;
        desc.destination_rgb_blend_factor = BlendFactor::try_from(ca.dst_rgb).map_err(|_| {
            (
                GARNETX_RC_BAD_ARGS,
                format!("color[{i}]: unknown dst_rgb BlendFactor {}", ca.dst_rgb),
            )
        })?;
        desc.rgb_blend_operation = BlendOperation::try_from(ca.rgb_op).map_err(|_| {
            (
                GARNETX_RC_BAD_ARGS,
                format!("color[{i}]: unknown rgb_op BlendOperation {}", ca.rgb_op),
            )
        })?;
        desc.source_alpha_blend_factor = BlendFactor::try_from(ca.src_alpha).map_err(|_| {
            (
                GARNETX_RC_BAD_ARGS,
                format!("color[{i}]: unknown src_alpha BlendFactor {}", ca.src_alpha),
            )
        })?;
        desc.destination_alpha_blend_factor =
            BlendFactor::try_from(ca.dst_alpha).map_err(|_| {
                (
                    GARNETX_RC_BAD_ARGS,
                    format!("color[{i}]: unknown dst_alpha BlendFactor {}", ca.dst_alpha),
                )
            })?;
        desc.alpha_blend_operation = BlendOperation::try_from(ca.alpha_op).map_err(|_| {
            (
                GARNETX_RC_BAD_ARGS,
                format!(
                    "color[{i}]: unknown alpha_op BlendOperation {}",
                    ca.alpha_op
                ),
            )
        })?;
        desc.write_mask = ColorWriteMask::try_from(ca.write_mask).map_err(|_| {
            (
                GARNETX_RC_BAD_ARGS,
                format!("color[{i}]: invalid write_mask {:#x}", ca.write_mask),
            )
        })?;
        out[i] = Some(desc);
    }
    Ok(out)
}

fn read_tessellation(
    ptr: *const GarnetxV5TessellationDesc,
) -> Result<Option<TessellationDescriptor>, (i32, String)> {
    if ptr.is_null() {
        return Ok(None);
    }
    let t = unsafe { *ptr };
    if t.reserved != 0 {
        return Err((
            GARNETX_RC_BAD_ARGS,
            "GarnetxV5TessellationDesc reserved must be 0".to_owned(),
        ));
    }
    let partition_mode = TessellationPartitionMode::try_from(t.partition_mode).map_err(|_| {
        (
            GARNETX_RC_BAD_ARGS,
            format!("unknown TessellationPartitionMode {}", t.partition_mode),
        )
    })?;
    let output_winding_order = Winding::try_from(t.output_winding_order).map_err(|_| {
        (
            GARNETX_RC_BAD_ARGS,
            format!("unknown Winding {}", t.output_winding_order),
        )
    })?;
    let control_point_index_type =
        TessellationControlPointIndexType::try_from(t.control_point_index_type).map_err(|_| {
            (
                GARNETX_RC_BAD_ARGS,
                format!(
                    "unknown TessellationControlPointIndexType {}",
                    t.control_point_index_type
                ),
            )
        })?;
    let factor_step_function =
        TessellationFactorStepFunction::try_from(t.step_function).map_err(|_| {
            (
                GARNETX_RC_BAD_ARGS,
                format!("unknown TessellationFactorStepFunction {}", t.step_function),
            )
        })?;
    let factor_format =
        TessellationFactorFormat::try_from(t.tessellation_factor_format).map_err(|_| {
            (
                GARNETX_RC_BAD_ARGS,
                format!(
                    "unknown TessellationFactorFormat {}",
                    t.tessellation_factor_format
                ),
            )
        })?;
    let mut desc = TessellationDescriptor::default();
    desc.partition_mode = partition_mode;
    desc.output_winding_order = output_winding_order;
    desc.control_point_index_type = control_point_index_type;
    desc.factor_step_function = factor_step_function;
    desc.max_tessellation_factor = if t.max_tessellation_factor == 0 {
        16
    } else {
        t.max_tessellation_factor
    };
    desc.factor_scale_enabled = t.factor_scale_enabled != 0;
    desc.factor_format = factor_format;
    Ok(Some(desc))
}

fn read_private_state(
    ptr: *const GarnetxV5PrivateRenderState,
) -> Result<PrivateRenderState, (i32, String)> {
    if ptr.is_null() {
        return Ok(PrivateRenderState::new());
    }
    let ps = unsafe { *ptr };
    if ps.struct_size as usize != size_of::<GarnetxV5PrivateRenderState>() {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!(
                "GarnetxV5PrivateRenderState struct_size {} != expected {}",
                ps.struct_size,
                size_of::<GarnetxV5PrivateRenderState>()
            ),
        ));
    }
    if ps.reserved != 0 || ps.padding != 0 {
        return Err((
            GARNETX_RC_BAD_ARGS,
            "GarnetxV5PrivateRenderState reserved/padding must be 0".to_owned(),
        ));
    }
    let mut out = PrivateRenderState::new();
    out.sample_mask = ps.sample_mask;
    out.sample_coverage = f32::from_bits(ps.sample_coverage_bits);
    out.sample_coverage_invert = ps.sample_coverage_invert != 0;
    out.alpha_test_enabled = ps.alpha_test_enabled != 0;
    out.alpha_test_function = ps.alpha_test_function;
    out.logic_operation_enabled = ps.logic_operation_enabled != 0;
    out.logic_operation = ps.logic_operation;
    out.clip_distance_enable_mask = ps.clip_distance_enable_mask as u8;
    out.point_smooth_enabled = ps.point_smooth_enabled != 0;
    out.point_coord_lower_left = ps.point_coord_lower_left != 0;
    out.point_size_output_vs = ps.point_size_output_vs != 0;
    out.two_side_enabled = ps.two_side_enabled != 0;
    out.vertex_depth_compare_clamp_mask = ps.vertex_depth_compare_clamp_mask;
    out.fragment_depth_compare_clamp_mask = ps.fragment_depth_compare_clamp_mask;
    out.depth_stencil_write_disabled = ps.depth_stencil_write_disabled != 0;
    out.needs_custom_border_color_samplers = ps.needs_custom_border_color_samplers != 0;
    out.vertex_amplification_mode = ps.vertex_amplification_mode;
    out.explicit_visibility_group_id = ps.explicit_visibility_group_id;
    out.open_gl_mode_enabled = ps.open_gl_mode_enabled != 0;
    Ok(out)
}

fn resolve_stage_spec(
    spec: &GarnetxV5StageSpec,
    label: &str,
    budget: &Budget,
) -> Result<(FunctionDescriptor, CachedDecoded, String), (i32, String)> {
    if spec.nlinked > MAX_LINKED_MODULES {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!(
                "{label}: nlinked {} exceeds {MAX_LINKED_MODULES}",
                spec.nlinked
            ),
        ));
    }
    if spec.nlinked > 0 && spec.linked.is_null() {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!("{label}: non-zero nlinked with null linked pointer"),
        ));
    }
    let entry_name = read_opt_utf8(spec.entry_name, spec.entry_name_len, label)?;

    let owned_cm: Option<CachedModule>;
    let cm: &CachedModule = if !spec.module.is_null() {
        unsafe { &(*spec.module).inner }
    } else {
        let bytes = read_bytes(spec.air, spec.air_len, label)?;
        owned_cm = Some(CachedModule::parse(bytes, budget)?);
        owned_cm.as_ref().expect("just constructed")
    };

    let (func, cd) = cm.select_and_decode(entry_name, budget)?;
    let resolved_name = func.info().name.to_owned();
    let mut fdesc = FunctionDescriptor::new(func);

    if spec.nlinked > 0 {
        let linked_slice = unsafe { slice::from_raw_parts(spec.linked, spec.nlinked) };
        let entries = resolve_handle_linked(linked_slice)?;
        if let Some((lf, dlibs)) = populate_linked_library_resolved(&entries, budget)? {
            fdesc = fdesc.with_linked(lf).with_libraries(dlibs);
        } else {
            return Err((
                GARNETX_RC_REFUSED,
                format!("{label}: unable to resolve linked handle library"),
            ));
        }
    }

    Ok((fdesc, cd, resolved_name))
}

fn merge_caps(a: &AirCapabilitySummary, b: &AirCapabilitySummary) -> AirCapabilitySummary {
    let mut out = a.clone();
    out.merge(b);
    out
}

fn inject_empty_v5_facts_into_meta(meta_bytes: Vec<u8>) -> Result<Vec<u8>, (i32, String)> {
    let mut val: serde_json::Value = serde_json::from_slice(&meta_bytes)
        .map_err(|e| (GARNETX_RC_REFUSED, format!("invalid WMMA meta JSON: {e}")))?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert(
            "v5_runtime_facts".to_owned(),
            serde_json::to_value(V5RuntimeFacts::default())
                .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?,
        );
    }
    serde_json::to_vec(&val).map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))
}

// ============================================================================
// Exported C ABI v5 symbols
// ============================================================================

#[no_mangle]
pub extern "C" fn garnetx_v5_abi_version() -> u32 {
    GARNETX_V5_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn garnetx_v5_profile_fingerprint(
    profile: *const GarnetxV5DeviceProfile,
    out_sha256: *mut u8,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(err, err_len, || {
        if out_sha256.is_null() {
            return Err((GARNETX_RC_BAD_ARGS, "out_sha256 is null".to_owned()));
        }
        let (device, extras, _) = read_profile_v5(profile)?;
        let fp = device_profile::profile_fingerprint_v5_bytes(&device, extras);
        unsafe {
            ptr::copy_nonoverlapping(fp.as_ptr(), out_sha256, 32);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn garnetx_v5_variant_digest(
    variant_json: *const u8,
    variant_json_len: usize,
    out_sha256: *mut u8,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(err, err_len, || {
        if out_sha256.is_null() {
            return Err((GARNETX_RC_BAD_ARGS, "out_sha256 is null".to_owned()));
        }
        let parsed = parse_variant_json(variant_json, variant_json_len)?;
        let digest = parsed
            .canonical_sha256()
            .map_err(|e| (GARNETX_RC_REFUSED, e))?;
        unsafe {
            ptr::copy_nonoverlapping(digest.as_ptr(), out_sha256, 32);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn garnetx_v5_compile_compute(
    desc: *const GarnetxV5ComputePipelineDesc,
    profile: *const GarnetxV5DeviceProfile,
    variant_json: *const u8,
    variant_json_len: usize,
    out_spv: *mut *mut u8,
    out_spv_len: *mut usize,
    out_meta: *mut *mut u8,
    out_meta_len: *mut usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(err, err_len, || {
        if out_spv.is_null()
            || out_spv_len.is_null()
            || out_meta.is_null()
            || out_meta_len.is_null()
        {
            return Err((GARNETX_RC_BAD_ARGS, "null output pointer".to_owned()));
        }
        unsafe {
            *out_spv = ptr::null_mut();
            *out_spv_len = 0;
            *out_meta = ptr::null_mut();
            *out_meta_len = 0;
        }
        if desc.is_null() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "GarnetxV5ComputePipelineDesc is null".to_owned(),
            ));
        }
        let d = unsafe { *desc };
        if d.struct_size as usize != size_of::<GarnetxV5ComputePipelineDesc>() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!(
                    "GarnetxV5ComputePipelineDesc struct_size {} != expected {}",
                    d.struct_size,
                    size_of::<GarnetxV5ComputePipelineDesc>()
                ),
            ));
        }
        if d.version != GARNETX_V5_ABI_VERSION {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!(
                    "GarnetxV5ComputePipelineDesc version {} != expected {}",
                    d.version, GARNETX_V5_ABI_VERSION
                ),
            ));
        }
        if d.reserved != 0 {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "GarnetxV5ComputePipelineDesc reserved must be 0".to_owned(),
            ));
        }
        if d.kernel.is_empty() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "compute descriptor missing kernel stage".to_owned(),
            ));
        }

        let (device, extras, raw_v4) = read_profile_v5(profile)?;
        let parsed_var = parse_variant_json(variant_json, variant_json_len)?;
        let budget = make_budget(d.timeout_ms);
        let stage_input = read_stage_input_descriptor(d.stage_input)?;
        let (fdesc, cd, resolved_name) = resolve_stage_spec(&d.kernel, "compute.kernel", &budget)?;

        let open_cl = d.open_cl_mode != 0 || (d.flags & GARNETX_V4_OPT_OPENCL_MODE) != 0;
        let partial_tg = parsed_var.key.partial_threadgroups
            || (d.flags & GARNETX_V4_OPT_PARTIAL_THREADGROUPS) != 0;
        let wide_buffers = (d.flags & GARNETX_V4_OPT_WIDE_BUFFERS) != 0;
        let rt_curves = (d.flags & GARNETX_V4_OPT_RT_CURVES) != 0;
        let rt_motion = (d.flags & GARNETX_V4_OPT_RT_MOTION) != 0;
        let rt_ift = (d.flags & GARNETX_V4_OPT_RT_IFT) != 0;

        // Optional cooperative-matrix / SWMMAC / conv2d fast path when explicitly requested.
        let try_matmul = (d.flags & GARNETX_V5_OPT_TRY_MATMUL2D) != 0
            && (d.flags & GARNETX_V4_OPT_NO_FOLD_MATMUL2D) == 0
            && d.kernel.nlinked == 0
            && stage_input.is_none()
            && !open_cl
            && !partial_tg
            && parsed_var.is_empty();
        if try_matmul {
            if let Some((spv, meta)) =
                try_emit_marker_from_decoded(&cd.decoded, &resolved_name, &raw_v4)
            {
                let meta = inject_empty_v5_facts_into_meta(meta)?;
                alloc_out_buffer(spv, out_spv, out_spv_len);
                alloc_out_buffer(meta, out_meta, out_meta_len);
                return Ok(());
            }
            if cd.has_matmul2d_decl {
                if let Ok((spv, meta)) =
                    try_emit_matmul2d_from_decoded(&cd.decoded, Some(&resolved_name), &raw_v4)
                {
                    let meta = inject_empty_v5_facts_into_meta(meta)?;
                    alloc_out_buffer(spv, out_spv, out_spv_len);
                    alloc_out_buffer(meta, out_meta, out_meta_len);
                    return Ok(());
                }
            }
            if cd.has_conv2d_decl {
                if let Ok((spv, meta)) =
                    try_emit_conv2d_from_decoded(&cd.decoded, Some(&resolved_name), &raw_v4)
                {
                    let meta = inject_empty_v5_facts_into_meta(meta)?;
                    alloc_out_buffer(spv, out_spv, out_spv_len);
                    alloc_out_buffer(meta, out_meta, out_meta_len);
                    return Ok(());
                }
            }
        }

        let max_call_stack = parsed_var
            .extra
            .max_call_stack_depth
            .unwrap_or_else(|| d.max_call_stack_depth.max(1));

        let mut inputs = parsed_var.key.lowering_inputs(Stage::Kernel);
        inputs.stage_input = stage_input.clone();
        inputs.open_cl_mode = open_cl;
        inputs.partial_threadgroups = partial_tg;
        inputs.max_call_stack_depth = (max_call_stack > 1).then_some(max_call_stack);
        inputs.rt_curves = rt_curves;
        inputs.rt_motion = rt_motion;
        inputs.rt_ift = rt_ift;
        inputs.indirect_range = parsed_var.extra.indirect_range;
        for &slot in &parsed_var.extra.srgb_storage {
            if slot.stage == Stage::Kernel {
                inputs.srgb_storage.insert(slot);
            }
        }
        if wide_buffers {
            for idx in 0..31u32 {
                inputs.psb_slots.insert(SlotRef {
                    stage: Stage::Kernel,
                    class: SlotClass::Buffer,
                    index: idx,
                });
            }
        }

        let compiled = device
            .compile_function(&fdesc, &inputs, &budget)
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;

        let mut cdesc = ComputePipelineDescriptor::new(StageSource::Compiled(compiled));
        cdesc.stage_input = stage_input;
        cdesc.max_total_threads_per_threadgroup = (d.max_total_threads_per_threadgroup > 0)
            .then_some(d.max_total_threads_per_threadgroup);
        cdesc.threadgroup_size_is_multiple_of_execution_width =
            d.tg_size_is_multiple_of_exec_width != 0;
        cdesc.support_indirect_command_buffers = d.support_icb != 0;
        cdesc.max_call_stack_depth = max_call_stack;
        cdesc.open_cl_mode_enabled = open_cl;

        let pipeline = device
            .compile_compute_pipeline(&cdesc, &budget)
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;

        let spv = pipeline.stage.spirv_bytes();
        let meta = metadata::serialize_compute_meta_v5(
            &device, &raw_v4, &pipeline, &cd.caps, extras, "compute",
        )
        .map_err(|e| (GARNETX_RC_REFUSED, e))?;

        alloc_out_buffer(spv, out_spv, out_spv_len);
        alloc_out_buffer(meta, out_meta, out_meta_len);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn garnetx_v5_compile_tile(
    desc: *const GarnetxV5TilePipelineDesc,
    profile: *const GarnetxV5DeviceProfile,
    variant_json: *const u8,
    variant_json_len: usize,
    out_spv: *mut *mut u8,
    out_spv_len: *mut usize,
    out_meta: *mut *mut u8,
    out_meta_len: *mut usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(err, err_len, || {
        if out_spv.is_null()
            || out_spv_len.is_null()
            || out_meta.is_null()
            || out_meta_len.is_null()
        {
            return Err((GARNETX_RC_BAD_ARGS, "null output pointer".to_owned()));
        }
        unsafe {
            *out_spv = ptr::null_mut();
            *out_spv_len = 0;
            *out_meta = ptr::null_mut();
            *out_meta_len = 0;
        }
        if desc.is_null() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "GarnetxV5TilePipelineDesc is null".to_owned(),
            ));
        }
        let d = unsafe { *desc };
        if d.struct_size as usize != size_of::<GarnetxV5TilePipelineDesc>() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!(
                    "GarnetxV5TilePipelineDesc struct_size {} != expected {}",
                    d.struct_size,
                    size_of::<GarnetxV5TilePipelineDesc>()
                ),
            ));
        }
        if d.version != GARNETX_V5_ABI_VERSION {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!(
                    "GarnetxV5TilePipelineDesc version {} != expected {}",
                    d.version, GARNETX_V5_ABI_VERSION
                ),
            ));
        }
        if d.tile.is_empty() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "tile descriptor missing tile stage".to_owned(),
            ));
        }

        let (device, extras, raw_v4) = read_profile_v5(profile)?;
        let parsed_var = parse_variant_json(variant_json, variant_json_len)?;
        let budget = make_budget(d.timeout_ms);
        let (fdesc, cd, _) = resolve_stage_spec(&d.tile, "tile.stage", &budget)?;

        let mut tdesc = TileRenderPipelineDescriptor::new(StageSource::Function(fdesc));
        for (i, &raw_pf) in d.color_formats.iter().enumerate() {
            if raw_pf != 0 {
                tdesc.color_attachment_formats[i] = Some(pixel_format_from_raw(raw_pf)?);
            }
        }
        tdesc.raster_sample_count = validate_raster_samples(d.raster_sample_count)?;
        tdesc.threadgroup_size_matches_tile_size = d.threadgroup_size_matches_tile_size != 0;
        tdesc.max_total_threads_per_threadgroup = (d.max_total_threads_per_threadgroup > 0)
            .then_some(d.max_total_threads_per_threadgroup);
        tdesc.max_call_stack_depth = parsed_var
            .extra
            .max_call_stack_depth
            .unwrap_or_else(|| d.max_call_stack_depth.max(1));

        let pipeline = device
            .compile_tile_pipeline_variant(&tdesc, &parsed_var.key, &budget)
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;

        let spv = pipeline.stage.spirv_bytes();
        let meta = metadata::serialize_compute_meta_v5(
            &device, &raw_v4, &pipeline, &cd.caps, extras, "tile",
        )
        .map_err(|e| (GARNETX_RC_REFUSED, e))?;

        alloc_out_buffer(spv, out_spv, out_spv_len);
        alloc_out_buffer(meta, out_meta, out_meta_len);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn garnetx_v5_compile_render(
    desc: *const GarnetxV5RenderPipelineDesc,
    profile: *const GarnetxV5DeviceProfile,
    variant_json: *const u8,
    variant_json_len: usize,
    out_vert_spv: *mut *mut u8,
    out_vert_spv_len: *mut usize,
    out_frag_spv: *mut *mut u8,
    out_frag_spv_len: *mut usize,
    out_meta: *mut *mut u8,
    out_meta_len: *mut usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(err, err_len, || {
        if out_vert_spv.is_null()
            || out_vert_spv_len.is_null()
            || out_meta.is_null()
            || out_meta_len.is_null()
        {
            return Err((GARNETX_RC_BAD_ARGS, "null output pointer".to_owned()));
        }
        unsafe {
            *out_vert_spv = ptr::null_mut();
            *out_vert_spv_len = 0;
            if !out_frag_spv.is_null() {
                *out_frag_spv = ptr::null_mut();
            }
            if !out_frag_spv_len.is_null() {
                *out_frag_spv_len = 0;
            }
            *out_meta = ptr::null_mut();
            *out_meta_len = 0;
        }
        if desc.is_null() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "GarnetxV5RenderPipelineDesc is null".to_owned(),
            ));
        }
        let d = unsafe { *desc };
        if d.struct_size as usize != size_of::<GarnetxV5RenderPipelineDesc>() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!(
                    "GarnetxV5RenderPipelineDesc struct_size {} != expected {}",
                    d.struct_size,
                    size_of::<GarnetxV5RenderPipelineDesc>()
                ),
            ));
        }
        if d.version != GARNETX_V5_ABI_VERSION {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!(
                    "GarnetxV5RenderPipelineDesc version {} != expected {}",
                    d.version, GARNETX_V5_ABI_VERSION
                ),
            ));
        }
        if d.reserved != 0 {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "GarnetxV5RenderPipelineDesc reserved must be 0".to_owned(),
            ));
        }
        if d.vertex.is_empty() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "render descriptor missing vertex stage".to_owned(),
            ));
        }

        let (device, extras, raw_v4) = read_profile_v5(profile)?;
        let parsed_var = parse_variant_json(variant_json, variant_json_len)?;
        let budget = make_budget(d.timeout_ms);

        let (v_fdesc, v_cd, _) = resolve_stage_spec(&d.vertex, "render.vertex", &budget)?;
        let (f_fdesc, combined_caps) = if !d.fragment.is_empty() {
            let (fd, f_cd, _) = resolve_stage_spec(&d.fragment, "render.fragment", &budget)?;
            (Some(fd), merge_caps(&v_cd.caps, &f_cd.caps))
        } else {
            (None, v_cd.caps)
        };

        let mut rdesc = RenderPipelineDescriptor::new(StageSource::Function(v_fdesc));
        rdesc.fragment = f_fdesc.map(StageSource::Function);
        rdesc.color_attachments = build_color_attachments(&d.color_attachments)?;
        if d.depth_format != 0 {
            rdesc.depth_format = Some(pixel_format_from_raw(d.depth_format)?);
        }
        if d.stencil_format != 0 {
            rdesc.stencil_format = Some(pixel_format_from_raw(d.stencil_format)?);
        }
        rdesc.raster_sample_count = validate_raster_samples(d.raster_sample_count)?;
        rdesc.alpha_to_coverage = d.alpha_to_coverage != 0;
        rdesc.alpha_to_one = d.alpha_to_one != 0;
        rdesc.rasterization_enabled =
            d.rasterization_enabled != 0 && (d.flags & GARNETX_V4_OPT_RASTERIZATION_DISABLED) == 0;
        rdesc.input_primitive_topology =
            PrimitiveTopologyClass::try_from(d.input_primitive_topology).map_err(|_| {
                (
                    GARNETX_RC_BAD_ARGS,
                    format!(
                        "unknown input_primitive_topology {}",
                        d.input_primitive_topology
                    ),
                )
            })?;
        rdesc.max_vertex_amplification_count = d.max_vertex_amplification_count.max(1);
        rdesc.support_indirect_command_buffers =
            d.support_icb != 0 || parsed_var.extra.indirect_range;
        rdesc.max_vertex_call_stack_depth = d.max_vertex_call_stack_depth.max(1);
        rdesc.max_fragment_call_stack_depth = d.max_fragment_call_stack_depth.max(1);
        rdesc.texture_write_rounding_mode =
            TextureWriteRoundingMode::from_raw(u64::from(d.texture_write_rounding_mode))
                .map_err(|e| (GARNETX_RC_BAD_ARGS, e.to_string()))?;
        rdesc.vertex_descriptor = read_vertex_descriptor(d.vertex_descriptor)?;
        rdesc.tessellation = read_tessellation(d.tessellation)?;
        rdesc.private = read_private_state(d.private_state)?;

        let pipeline = device
            .compile_render_pipeline_variant(&rdesc, &parsed_var.key, &budget)
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;

        let vert_stage = pipeline
            .stages
            .iter()
            .find(|s| s.stage == vk::ShaderStage::VERTEX)
            .or_else(|| pipeline.stages.first())
            .ok_or_else(|| {
                (
                    GARNETX_RC_REFUSED,
                    "render pipeline produced no stages".to_owned(),
                )
            })?;
        let vert_spv = words_to_bytes(&vert_stage.spirv);

        let frag_spv = pipeline
            .stages
            .iter()
            .find(|s| s.stage == vk::ShaderStage::FRAGMENT)
            .map(|s| words_to_bytes(&s.spirv));

        if frag_spv.is_some() && (out_frag_spv.is_null() || out_frag_spv_len.is_null()) {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "fragment stage present but out_frag_spv/out_frag_spv_len is null".to_owned(),
            ));
        }

        let meta = metadata::serialize_render_meta_v5(
            &device,
            &raw_v4,
            &pipeline,
            &combined_caps,
            extras,
            "render",
            0,
        )
        .map_err(|e| (GARNETX_RC_REFUSED, e))?;

        alloc_out_buffer(vert_spv, out_vert_spv, out_vert_spv_len);
        if let Some(fspv) = frag_spv {
            alloc_out_buffer(fspv, out_frag_spv, out_frag_spv_len);
        }
        alloc_out_buffer(meta, out_meta, out_meta_len);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn garnetx_v5_compile_mesh(
    desc: *const GarnetxV5MeshPipelineDesc,
    profile: *const GarnetxV5DeviceProfile,
    variant_json: *const u8,
    variant_json_len: usize,
    out_obj_spv: *mut *mut u8,
    out_obj_spv_len: *mut usize,
    out_mesh_spv: *mut *mut u8,
    out_mesh_spv_len: *mut usize,
    out_frag_spv: *mut *mut u8,
    out_frag_spv_len: *mut usize,
    out_meta: *mut *mut u8,
    out_meta_len: *mut usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(err, err_len, || {
        if out_mesh_spv.is_null()
            || out_mesh_spv_len.is_null()
            || out_meta.is_null()
            || out_meta_len.is_null()
        {
            return Err((GARNETX_RC_BAD_ARGS, "null output pointer".to_owned()));
        }
        unsafe {
            if !out_obj_spv.is_null() {
                *out_obj_spv = ptr::null_mut();
            }
            if !out_obj_spv_len.is_null() {
                *out_obj_spv_len = 0;
            }
            *out_mesh_spv = ptr::null_mut();
            *out_mesh_spv_len = 0;
            if !out_frag_spv.is_null() {
                *out_frag_spv = ptr::null_mut();
            }
            if !out_frag_spv_len.is_null() {
                *out_frag_spv_len = 0;
            }
            *out_meta = ptr::null_mut();
            *out_meta_len = 0;
        }
        if desc.is_null() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "GarnetxV5MeshPipelineDesc is null".to_owned(),
            ));
        }
        let d = unsafe { *desc };
        if d.struct_size as usize != size_of::<GarnetxV5MeshPipelineDesc>() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!(
                    "GarnetxV5MeshPipelineDesc struct_size {} != expected {}",
                    d.struct_size,
                    size_of::<GarnetxV5MeshPipelineDesc>()
                ),
            ));
        }
        if d.version != GARNETX_V5_ABI_VERSION {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!(
                    "GarnetxV5MeshPipelineDesc version {} != expected {}",
                    d.version, GARNETX_V5_ABI_VERSION
                ),
            ));
        }
        if d.reserved != 0 {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "GarnetxV5MeshPipelineDesc reserved must be 0".to_owned(),
            ));
        }
        if d.mesh.is_empty() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "mesh descriptor missing mesh stage".to_owned(),
            ));
        }

        let (device, extras, raw_v4) = read_profile_v5(profile)?;
        let parsed_var = parse_variant_json(variant_json, variant_json_len)?;
        let budget = make_budget(d.timeout_ms);

        let (m_fdesc, m_cd, _) = resolve_stage_spec(&d.mesh, "mesh.mesh", &budget)?;
        let mut combined_caps = m_cd.caps;

        let obj_fdesc = if !d.object.is_empty() {
            let (fd, o_cd, _) = resolve_stage_spec(&d.object, "mesh.object", &budget)?;
            combined_caps = merge_caps(&combined_caps, &o_cd.caps);
            Some(fd)
        } else {
            None
        };
        let frag_fdesc = if !d.fragment.is_empty() {
            let (fd, f_cd, _) = resolve_stage_spec(&d.fragment, "mesh.fragment", &budget)?;
            combined_caps = merge_caps(&combined_caps, &f_cd.caps);
            Some(fd)
        } else {
            None
        };

        let mut mdesc = MeshPipelineDescriptor::new(StageSource::Function(m_fdesc));
        mdesc.object = obj_fdesc.map(StageSource::Function);
        mdesc.fragment = frag_fdesc.map(StageSource::Function);
        mdesc.color_attachments = build_color_attachments(&d.color_attachments)?;
        if d.depth_format != 0 {
            mdesc.depth_format = Some(pixel_format_from_raw(d.depth_format)?);
        }
        if d.stencil_format != 0 {
            mdesc.stencil_format = Some(pixel_format_from_raw(d.stencil_format)?);
        }
        mdesc.raster_sample_count = validate_raster_samples(d.raster_sample_count)?;
        mdesc.rasterization_enabled =
            d.rasterization_enabled != 0 && (d.flags & GARNETX_V4_OPT_RASTERIZATION_DISABLED) == 0;
        mdesc.alpha_to_coverage = d.alpha_to_coverage != 0;
        mdesc.alpha_to_one = d.alpha_to_one != 0;
        mdesc.support_indirect_command_buffers = d.support_icb != 0;
        mdesc.texture_write_rounding_mode =
            TextureWriteRoundingMode::from_raw(u64::from(d.texture_write_rounding_mode))
                .map_err(|e| (GARNETX_RC_BAD_ARGS, e.to_string()))?;
        mdesc.max_total_threads_per_object_threadgroup =
            (d.max_total_threads_per_object_tg > 0).then_some(d.max_total_threads_per_object_tg);
        mdesc.max_total_threads_per_mesh_threadgroup =
            (d.max_total_threads_per_mesh_tg > 0).then_some(d.max_total_threads_per_mesh_tg);
        mdesc.max_total_threadgroups_per_mesh_grid = (d.max_total_threadgroups_per_mesh_grid > 0)
            .then_some(d.max_total_threadgroups_per_mesh_grid);
        mdesc.object_threadgroup_size_is_multiple_of_thread_execution_width =
            d.obj_tg_multiple_of_exec_width != 0;
        mdesc.mesh_threadgroup_size_is_multiple_of_thread_execution_width =
            d.mesh_tg_multiple_of_exec_width != 0;
        mdesc.payload_memory_length =
            (d.payload_memory_length > 0).then_some(d.payload_memory_length);
        mdesc.max_vertex_amplification_count = d.max_vertex_amplification_count.max(1);

        let pipeline = device
            .compile_mesh_pipeline_variant(&mdesc, &parsed_var.key, &budget)
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;

        let obj_spv = pipeline
            .stages
            .iter()
            .find(|s| s.stage == vk::ShaderStage::TASK_EXT)
            .map(|s| words_to_bytes(&s.spirv));
        let mesh_stage = pipeline
            .stages
            .iter()
            .find(|s| s.stage == vk::ShaderStage::MESH_EXT)
            .ok_or_else(|| {
                (
                    GARNETX_RC_REFUSED,
                    "mesh pipeline produced no MESH_EXT stage".to_owned(),
                )
            })?;
        let mesh_spv = words_to_bytes(&mesh_stage.spirv);
        let frag_spv = pipeline
            .stages
            .iter()
            .find(|s| s.stage == vk::ShaderStage::FRAGMENT)
            .map(|s| words_to_bytes(&s.spirv));

        if obj_spv.is_some() && (out_obj_spv.is_null() || out_obj_spv_len.is_null()) {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "object stage present but out_obj_spv/out_obj_spv_len is null".to_owned(),
            ));
        }
        if frag_spv.is_some() && (out_frag_spv.is_null() || out_frag_spv_len.is_null()) {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "fragment stage present but out_frag_spv/out_frag_spv_len is null".to_owned(),
            ));
        }

        let meta = metadata::serialize_render_meta_v5(
            &device,
            &raw_v4,
            &pipeline,
            &combined_caps,
            extras,
            "mesh",
            d.payload_memory_length,
        )
        .map_err(|e| (GARNETX_RC_REFUSED, e))?;

        if let Some(ospv) = obj_spv {
            alloc_out_buffer(ospv, out_obj_spv, out_obj_spv_len);
        }
        alloc_out_buffer(mesh_spv, out_mesh_spv, out_mesh_spv_len);
        if let Some(fspv) = frag_spv {
            alloc_out_buffer(fspv, out_frag_spv, out_frag_spv_len);
        }
        alloc_out_buffer(meta, out_meta, out_meta_len);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    #[test]
    fn abi_v5_wire_struct_sizes_and_offsets_match_c_header() {
        assert_eq!(size_of::<GarnetxV5DeviceProfile>(), 80);
        assert_eq!(offset_of!(GarnetxV5DeviceProfile, feature_flags_lo), 56);
        assert_eq!(offset_of!(GarnetxV5DeviceProfile, feature_flags_hi), 64);
        assert_eq!(offset_of!(GarnetxV5DeviceProfile, vk_property_flags), 72);
        assert_eq!(offset_of!(GarnetxV5DeviceProfile, reserved), 76);

        assert_eq!(size_of::<GarnetxV5ColorAttachment>(), 36);
        assert_eq!(size_of::<GarnetxV5TessellationDesc>(), 32);

        assert_eq!(size_of::<GarnetxV5PrivateRenderState>(), 104);
        assert_eq!(offset_of!(GarnetxV5PrivateRenderState, sample_mask), 8);
        assert_eq!(
            offset_of!(GarnetxV5PrivateRenderState, sample_coverage_bits),
            40
        );
        assert_eq!(
            offset_of!(GarnetxV5PrivateRenderState, explicit_visibility_group_id),
            92
        );
        assert_eq!(
            offset_of!(GarnetxV5PrivateRenderState, open_gl_mode_enabled),
            96
        );
        assert_eq!(offset_of!(GarnetxV5PrivateRenderState, padding), 100);
    }

    #[test]
    fn variant_json_parses_both_native_and_compact_forms_identically() {
        let native = r#"{
            "emulated_simdgroups": true,
            "srgb_textures": [{"stage":"Fragment","class":"Texture","index":2}],
            "extended_range": [[{"stage":"Fragment","class":"Texture","index":0}, {"Bgra10":{"srgb":false}}]],
            "cross_class": [[{"stage":"Kernel","class":"Texture","index":1}, "Uint"]],
            "anisotropic_samplers": [{"stage":"Fragment","class":"Sampler","index":0}],
            "zeroed_colors": {"1": "BGRA8Unorm"},
            "dropped_colors": [2],
            "amplification_draws": {"layered": true, "viewports": false}
        }"#;
        let compact = r#"{
            "emulated_simdgroups": true,
            "srgb_textures": [[1, 1, 2]],
            "extended_range": [[[1, 1, 0], 552]],
            "cross_class": [[[2, 1, 1], "Uint"]],
            "anisotropic_samplers": [[[1, 2, 0], 1]],
            "zeroed_colors": [[1, 80]],
            "dropped_colors": [2],
            "amplification_draws": {"layered": true, "viewports": false}
        }"#;

        let p_native =
            parse_variant_json(native.as_ptr(), native.len()).expect("native variant JSON");
        let p_compact =
            parse_variant_json(compact.as_ptr(), compact.len()).expect("compact variant JSON");
        assert_eq!(p_native, p_compact);
        assert_eq!(
            p_native.canonical_sha256().unwrap(),
            p_compact.canonical_sha256().unwrap()
        );
    }

    #[test]
    fn variant_json_rejects_unknown_fields_and_out_of_range_colors() {
        let bad_field = r#"{"nonexistent_flag": true}"#;
        assert!(parse_variant_json(bad_field.as_ptr(), bad_field.len()).is_err());

        let bad_color = r#"{"dropped_colors": [8]}"#;
        assert!(parse_variant_json(bad_color.as_ptr(), bad_color.len()).is_err());

        let bad_parts = r#"{"texel_buffer_parts": [[[2, 1, 0], 1]]}"#;
        assert!(parse_variant_json(bad_parts.as_ptr(), bad_parts.len()).is_err());
    }
}
