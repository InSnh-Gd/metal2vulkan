// SPDX-License-Identifier: LGPL-3.0-or-later
//! Structured ABI v4 pipeline metadata serialization for GarnetMetal.

use metal2vulkan::device::{Device, DeviceProfile};
use metal2vulkan::library::CompiledFunction;
use metal2vulkan::pipeline::{
    Axis, BindingSource, ComputePipeline, ComputePipelineMetalInfo, GraphicsState,
    PipelineInterface, PipelineLayout, PrecisionNote, PushField, PushLoc, RenderPipeline,
    RuntimeDependency, RuntimeFact, SampledType, SlotClass, SlotInterface, SlotRef, SpecKey,
    SpecializationLayout, Stage, StageModule, VertexInputState, VertexStride,
};
use metal2vulkan::vk;
use serde::Serialize;

use crate::air_inspect::AirCapabilitySummary;
use crate::device_profile::{
    profile_fingerprint_bytes, profile_fingerprint_v5_bytes, GarnetProfileExtras,
    GarnetxV4DeviceProfile, FEAT_COMPUTE_FULL_SUBGROUPS, FEAT_SUBGROUP_SIZE_CONTROL,
    GARNETX_ABI_VERSION,
};

fn spirv_uses_group_non_uniform(words: &[u32]) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let w0 = words[i];
        let wc = (w0 >> 16) as usize;
        let op = w0 & 0xffff;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        // OpCapability (17): GroupNonUniform (61) .. GroupNonUniformQuad (68)
        if op == 17 && wc == 2 && (61..=68).contains(&words[i + 1]) {
            return true;
        }
        // Capabilities precede OpExtInstImport / OpMemoryModel / OpFunction (54).
        if op == 54 {
            break;
        }
        i += wc;
    }
    false
}

fn effective_compute_subgroup(sm: &StageModule, raw: &GarnetxV4DeviceProfile) -> (u32, u32, u32) {
    let mut req_sg = sm.required_subgroup_size.unwrap_or(0);
    let mut req_full = u32::from(
        sm.stage_flags
            .contains(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS),
    );
    let mut allow_var = u32::from(
        sm.stage_flags
            .contains(vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE),
    );
    if sm.stage == vk::ShaderStage::COMPUTE
        && req_sg == 0
        && spirv_uses_group_non_uniform(&sm.spirv)
        && (raw.feature_flags & FEAT_SUBGROUP_SIZE_CONTROL) != 0
        && raw.min_subgroup_size <= 32
        && raw.max_subgroup_size >= 32
    {
        req_sg = 32;
        allow_var = 0; // VUID-VkPipelineShaderStageCreateInfo-pNext-02755
        if (raw.feature_flags & FEAT_COMPUTE_FULL_SUBGROUPS) != 0 {
            req_full = 1;
        }
    }
    if req_sg != 0 {
        allow_var = 0;
    }
    (req_sg, req_full, allow_var)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn stage_label(stage: vk::ShaderStage) -> &'static str {
    match stage {
        vk::ShaderStage::VERTEX => "vertex",
        vk::ShaderStage::TESSELLATION_CONTROL => "tess_control",
        vk::ShaderStage::TESSELLATION_EVALUATION => "tess_eval",
        vk::ShaderStage::FRAGMENT => "fragment",
        vk::ShaderStage::COMPUTE => "compute",
        vk::ShaderStage::TASK_EXT => "object",
        vk::ShaderStage::MESH_EXT => "mesh",
        _ => "stage",
    }
}

fn stage_id(stage: Stage) -> u32 {
    match stage {
        Stage::Vertex => 0,
        Stage::Fragment => 1,
        Stage::Kernel => 2,
        Stage::Object => 3,
        Stage::Mesh => 4,
        _ => 2,
    }
}

fn vk_stage_to_id(stage: vk::ShaderStage) -> u32 {
    match stage {
        vk::ShaderStage::VERTEX => 0,
        vk::ShaderStage::FRAGMENT => 1,
        vk::ShaderStage::COMPUTE => 2,
        vk::ShaderStage::TASK_EXT => 3,
        vk::ShaderStage::MESH_EXT => 4,
        _ => 2,
    }
}

fn slot_class_id(class: SlotClass) -> u32 {
    match class {
        SlotClass::Buffer => 0,
        SlotClass::Texture => 1,
        SlotClass::Sampler => 2,
    }
}

fn extract_private_arena_slot_bytes(deps: &[RuntimeDependency]) -> u32 {
    for dep in deps {
        if let RuntimeFact::PrivateArena { slot_bytes } = dep.fact {
            return slot_bytes;
        }
    }
    0
}

fn interface_needs_zero_address(interface: &PipelineInterface) -> bool {
    interface.push.iter().any(|p| {
        p.fields
            .iter()
            .any(|f| matches!(f.field, PushField::ZeroAddress))
    })
}

#[derive(Serialize)]
pub struct BindSet0EntryV4 {
    pub binding: u32,
    pub vk_type: u32,
    pub count: u32,
    pub stage_mask: u32,
    pub source_kind: u32,
    pub slot_stage: u32,
    pub slot_index: u32,
}

#[derive(Serialize)]
pub struct BindSpecEntryV4 {
    pub id: u32,
    pub kind: u32,
    pub index: u32,
    pub default_val: u32,
}

#[derive(Serialize)]
pub struct BindPushEntryV4 {
    pub kind: u32,
    pub slot_stage: u32,
    pub slot_class: u32,
    pub slot_index: u32,
    pub in_arg_table: u32,
    pub offset: u32,
    pub size: u32,
}

#[derive(Serialize)]
pub struct BindConstexprSamplerV4 {
    pub set1_binding: u32,
    pub mag_filter: u32,
    pub min_filter: u32,
    pub mipmap_mode: u32,
    pub addr_u: u32,
    pub addr_v: u32,
    pub addr_w: u32,
    pub border_color: u32,
    pub compare_enable: u32,
    pub compare_op: u32,
    pub reduction_mode: u32,
    pub max_anisotropy: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub mip_lod_bias: f32,
}

#[derive(Serialize)]
pub struct BindStagePlanV4 {
    pub stage: u32,
    pub vk_stage: u32,
    pub entry: String,
    pub required_subgroup_size: u32,
    pub require_full_subgroups: u32,
    pub allow_varying_subgroup_size: u32,
    pub argument_table_size: u32,
    pub has_tail_word: u32,
    pub tail_word: u32,
    pub push_offset: u32,
    pub push_size: u32,
    pub spec: Vec<BindSpecEntryV4>,
    pub push: Vec<BindPushEntryV4>,
}

#[derive(Serialize)]
pub struct BindVertexBindingV4 {
    pub binding: u32,
    pub buffer_index: u32,
    pub stride: u32,
    pub per_instance: u32,
    pub dynamic_stride: u32,
}

#[derive(Serialize)]
pub struct BindVertexAttrV4 {
    pub location: u32,
    pub binding: u32,
    pub vk_format: u32,
    pub offset: u32,
}

#[derive(Serialize)]
pub struct BindPlanV4 {
    pub push_window: u32,
    pub push_range_offset: u32,
    pub push_range_size: u32,
    pub push_stage_mask: u32,
    pub uses_bindless_heap: u32,
    pub binds_kernel_buffers: u32,
    pub private_arena_slot_bytes: u32,
    pub needs_zero_address: u32,
    pub uses_multi_level_rt: u32,
    pub max_rt_levels: u32,
    pub uses_partial_threadgroups: u32,
    pub uses_grid_tiles: u32,
    pub set0: Vec<BindSet0EntryV4>,
    pub constexpr_samplers: Vec<BindConstexprSamplerV4>,
    pub stages: Vec<BindStagePlanV4>,
    pub vertex_bindings: Vec<BindVertexBindingV4>,
    pub vertex_attributes: Vec<BindVertexAttrV4>,
}

fn encode_spec_key(key: SpecKey, default_val: u64) -> (u32, u32, u32) {
    let def = default_val as u32;
    match key {
        SpecKey::LocalSize(Axis::X) => (0, 0, def),
        SpecKey::LocalSize(Axis::Y) => (1, 0, def),
        SpecKey::LocalSize(Axis::Z) => (2, 0, def),
        SpecKey::FlatLocalSize => (3, 0, def),
        SpecKey::DeepThreadgroup => (4, 0, def),
        SpecKey::WorkgroupSize(Axis::X) => (5, 0, def),
        SpecKey::WorkgroupSize(Axis::Y) => (6, 0, def),
        SpecKey::WorkgroupSize(Axis::Z) => (7, 0, def),
        SpecKey::MultiRegion => (8, 0, def),
        SpecKey::TgLength(i) => (9, i, def),
        SpecKey::SampleCount => (10, 0, def),
        SpecKey::AmplificationCount => (11, 0, def),
        SpecKey::SparseTexture(s) => (12, s.index, def),
        SpecKey::TextureSwizzle(s) => (13, s.index, def),
        SpecKey::ConstantLanes(s) => (14, s.index, def),
        SpecKey::SamplerMinLevel(s) => (15, s.index, def),
        _ => (16, 0, def),
    }
}

fn encode_push_field(
    field: PushField,
    profile: &DeviceProfile,
    constexpr_samplers: &mut Vec<BindConstexprSamplerV4>,
) -> (u32, u32, u32, u32) {
    match field {
        PushField::ArgumentTableAddress => (1, 0, 0, 0),
        PushField::SlotGuestBase(s) => (2, stage_id(s.stage), slot_class_id(s.class), s.index),
        PushField::SlotBounds(s) => (3, stage_id(s.stage), slot_class_id(s.class), s.index),
        PushField::SlotBindOffset(s) => (4, stage_id(s.stage), slot_class_id(s.class), s.index),
        PushField::ZeroAddress => (5, 0, 0, 0),
        PushField::PrivateArenaAddress => (6, 0, 0, 0),
        PushField::DispatchRegion => (7, 0, 0, 0),
        PushField::StageInRegion => (8, 0, 0, 0),
        PushField::TextureLevels(s) => (9, stage_id(s.stage), slot_class_id(s.class), s.index),
        PushField::TextureLevelBase(s) => (10, stage_id(s.stage), slot_class_id(s.class), s.index),
        PushField::TextureIntegerChannels(s) => {
            (11, stage_id(s.stage), slot_class_id(s.class), s.index)
        }
        PushField::BicubicTexels(s) => (12, stage_id(s.stage), slot_class_id(s.class), s.index),
        PushField::ConstexprSampler(cs) => {
            let su = cs.sampler_use();
            let set1_binding = if su.compare {
                3u32
            } else if su.integer_texture {
                4u32
            } else {
                2u32
            };
            let idx = constexpr_samplers.len() as u32;
            let desc = cs.constexpr_sampler(profile).ok().flatten();
            let entry = if let Some(d) = desc {
                BindConstexprSamplerV4 {
                    set1_binding,
                    mag_filter: d.mag_filter.as_raw() as u32,
                    min_filter: d.min_filter.as_raw() as u32,
                    mipmap_mode: d.mipmap_mode.as_raw() as u32,
                    addr_u: d.address_mode_u.as_raw() as u32,
                    addr_v: d.address_mode_v.as_raw() as u32,
                    addr_w: d.address_mode_w.as_raw() as u32,
                    border_color: d.border_color.as_raw() as u32,
                    compare_enable: u32::from(d.compare.is_some()),
                    compare_op: d.compare.map_or(0, |c| c.as_raw() as u32),
                    reduction_mode: d.reduction.as_raw() as u32,
                    max_anisotropy: d.max_anisotropy.unwrap_or(1.0),
                    min_lod: d.min_lod,
                    max_lod: d.max_lod,
                    mip_lod_bias: d.mip_lod_bias,
                }
            } else {
                BindConstexprSamplerV4 {
                    set1_binding,
                    mag_filter: 0,
                    min_filter: 0,
                    mipmap_mode: 0,
                    addr_u: 2,
                    addr_v: 2,
                    addr_w: 2,
                    border_color: 0,
                    compare_enable: u32::from(su.compare),
                    compare_op: 0,
                    reduction_mode: 0,
                    max_anisotropy: 1.0,
                    min_lod: 0.0,
                    max_lod: 1000.0,
                    mip_lod_bias: 0.0,
                }
            };
            constexpr_samplers.push(entry);
            (13, 0, set1_binding, idx)
        }
        PushField::VertexBufferStride(b) => (14, 0, 0, b),
        PushField::ViewportCount => (15, 0, 0, 0),
        PushField::RenderTargetArrayLength => (16, 0, 0, 0),
        PushField::StencilBit => (17, 0, 0, 0),
        PushField::AlphaTestReference => (18, 0, 0, 0),
        PushField::FetchedColor { color, .. } => (19, 1, 1, color),
        PushField::InstanceCount(s) => (20, stage_id(s.stage), slot_class_id(s.class), s.index),
        PushField::StageInStride(b) => (21, 2, 0, b),
        PushField::IndirectRange => (22, 0, 0, 0),
        PushField::IndirectSequence => (23, 0, 0, 0),
        PushField::IndirectBase => (24, 0, 0, 0),
        PushField::BaseVertexInstance => (25, 0, 0, 0),
        PushField::AmplificationId => (26, 0, 0, 0),
        PushField::AmplificationLayerOffset => (27, 0, 0, 0),
        PushField::AmplificationViewportOffset => (28, 0, 0, 0),
        PushField::DepthClampRange => (29, 0, 0, 0),
        PushField::HalfBlendColor => (30, 0, 0, 0),
        PushField::TailWord => (31, 0, 0, 0),
        PushField::RtSidecarAddress(s) => (32, stage_id(s.stage), slot_class_id(s.class), s.index),
        _ => (0, 0, 0, 0),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_bind_plan(
    profile: &DeviceProfile,
    raw_profile: &GarnetxV4DeviceProfile,
    caps: &AirCapabilitySummary,
    stages: &[&StageModule],
    layout: &PipelineLayout,
    interface: &PipelineInterface,
    deps: &[RuntimeDependency],
    vertex_input: Option<&VertexInputState>,
) -> BindPlanV4 {
    let mut push_min = u32::MAX;
    let mut push_max = 0u32;
    let mut push_stage_mask = 0u32;
    for r in &layout.push_constants {
        if r.size > 0 {
            push_min = push_min.min(r.offset);
            push_max = push_max.max(r.offset.saturating_add(r.size));
            push_stage_mask |= r.stages.as_raw();
        }
    }
    let (push_range_offset, push_range_size) = if push_max > push_min {
        (push_min, push_max - push_min)
    } else {
        (0, 0)
    };
    let uses_bindless_heap = u32::from(layout.sets.iter().any(|s| s.set == 1));
    let mut set0 = Vec::new();
    if let Some(s0) = layout.sets.iter().find(|s| s.set == 0) {
        for b in &s0.bindings {
            let (source_kind, slot_stage, slot_index) = match b.source {
                BindingSource::Buffer(s) => (1, stage_id(s.stage), s.index),
                BindingSource::AccelerationStructure { slot, .. } => {
                    (2, stage_id(slot.stage), slot.index)
                }
                BindingSource::InputAttachment(idx) => (3, 1, idx),
                _ => (4, 0, 0),
            };
            set0.push(BindSet0EntryV4 {
                binding: b.binding,
                vk_type: b.ty.as_raw() as u32,
                count: b.count,
                stage_mask: b.stages.as_raw(),
                source_kind,
                slot_stage,
                slot_index,
            });
        }
    }

    let mut constexpr_samplers = Vec::new();
    let mut stage_plans = Vec::with_capacity(stages.len());
    for sm in stages {
        let sid = vk_stage_to_id(sm.stage);
        let spec: Vec<BindSpecEntryV4> = sm
            .specialization
            .constants
            .iter()
            .map(|c| {
                let (kind, index, default_val) = encode_spec_key(c.key, c.default);
                BindSpecEntryV4 {
                    id: c.id,
                    kind,
                    index,
                    default_val,
                }
            })
            .collect();
        let placement = interface.push.iter().find(|p| stage_id(p.stage) == sid);
        let mut push_entries = Vec::new();
        let (arg_tbl_size, has_tail_word, tail_word, push_offset, push_size) =
            if let Some(p) = placement {
                for f in &p.fields {
                    let (kind, slot_stage, slot_class, slot_index) =
                        encode_push_field(f.field, profile, &mut constexpr_samplers);
                    let (in_arg_table, offset) = match f.loc {
                        PushLoc::Push { offset } => (0, offset),
                        PushLoc::ArgumentTable { offset } => (1, offset),
                        _ => (0, 0),
                    };
                    push_entries.push(BindPushEntryV4 {
                        kind,
                        slot_stage,
                        slot_class,
                        slot_index,
                        in_arg_table,
                        offset,
                        size: f.size,
                    });
                }
                let (po, ps) = p.push_range.unwrap_or((0, 0));
                (
                    p.argument_table_size,
                    u32::from(p.tail_word.is_some()),
                    p.tail_word.unwrap_or(0),
                    po,
                    ps,
                )
            } else {
                (0, 0, 0, 0, 0)
            };
        let (req_sg, req_full, allow_var) = effective_compute_subgroup(sm, raw_profile);
        stage_plans.push(BindStagePlanV4 {
            stage: sid,
            vk_stage: sm.stage.as_raw(),
            entry: sm.entry_point.clone(),
            required_subgroup_size: req_sg,
            require_full_subgroups: req_full,
            allow_varying_subgroup_size: allow_var,
            argument_table_size: arg_tbl_size,
            has_tail_word,
            tail_word,
            push_offset,
            push_size,
            spec,
            push: push_entries,
        });
    }

    let mut vertex_bindings = Vec::new();
    let mut vertex_attributes = Vec::new();
    if let Some(vi) = vertex_input {
        for b in &vi.bindings {
            let (stride, dynamic_stride) = match b.stride {
                VertexStride::Static(s) => (s, 0),
                VertexStride::PerBind => (0, 1),
            };
            vertex_bindings.push(BindVertexBindingV4 {
                binding: b.binding,
                buffer_index: b.buffer_index,
                stride,
                per_instance: u32::from(b.input_rate == vk::VertexInputRate::INSTANCE),
                dynamic_stride,
            });
        }
        for a in &vi.attributes {
            vertex_attributes.push(BindVertexAttrV4 {
                location: a.location,
                binding: a.binding,
                vk_format: a.format.as_raw() as u32,
                offset: a.offset,
            });
        }
    }

    let uses_partial_threadgroups = u32::from(
        deps.iter()
            .any(|d| matches!(d.fact, RuntimeFact::PartialThreadgroups)),
    );
    let uses_grid_tiles = u32::from(
        deps.iter()
            .any(|d| matches!(d.fact, RuntimeFact::GridTiles)),
    );

    BindPlanV4 {
        push_window: profile.push_window(),
        push_range_offset,
        push_range_size,
        push_stage_mask,
        uses_bindless_heap,
        binds_kernel_buffers: u32::from(profile.binds_kernel_buffers()),
        private_arena_slot_bytes: extract_private_arena_slot_bytes(deps),
        needs_zero_address: u32::from(interface_needs_zero_address(interface)),
        uses_multi_level_rt: u32::from(caps.uses_multi_level_rt),
        max_rt_levels: caps.max_rt_levels,
        uses_partial_threadgroups,
        uses_grid_tiles,
        set0,
        constexpr_samplers,
        stages: stage_plans,
        vertex_bindings,
        vertex_attributes,
    }
}

#[derive(Serialize)]
pub struct StageMetaV4<'a> {
    pub stage: &'static str,
    pub entry_point: &'a str,
    pub spirv_bytes: usize,
    pub specialization: &'a SpecializationLayout,
    pub required_subgroup_size: Option<u32>,
    pub stage_flags: vk::PipelineShaderStageCreateFlags,
    pub private_bytes: u64,
    pub precision_notes: &'a [PrecisionNote],
}

#[derive(Serialize)]
pub struct PipelineMetaV4<'a> {
    pub abi_version: u32,
    pub kind: &'static str,
    pub profile_fingerprint: String,
    pub push_window: u32,
    pub binds_kernel_buffers: bool,
    pub private_arena_slot_bytes: u32,
    pub needs_zero_address: bool,
    pub uses_multi_level_rt: bool,
    pub max_rt_levels: u32,
    pub device_multi_level_rt_enabled: bool,
    pub stages: Vec<StageMetaV4<'a>>,
    pub layout: &'a PipelineLayout,
    pub interface: &'a PipelineInterface,
    pub dependencies: &'a [RuntimeDependency],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metal_info: Option<&'a ComputePipelineMetalInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vertex_input: Option<&'a VertexInputState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graphics: Option<&'a GraphicsState>,
    pub variant_bits: u32,
    pub bind_plan: BindPlanV4,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub v5_runtime_facts: Option<V5RuntimeFacts>,
}

/// Per-slot runtime fact entry in ABI v5 metadata (`v5_runtime_facts.slots`).
/// Field names and integer encodings match `src/garnet-metal/garnet_xlate_v5.h`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct V5FactSlot {
    pub fact: u32,
    pub stage: u32,
    pub class: u32,
    pub index: u32,
    pub flags: u32,
}

/// Compact runtime-fact summary emitted in ABI v5 `.meta.json` under `v5_runtime_facts`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct V5RuntimeFacts {
    pub mask: u64,
    pub color_write_mask: u32,
    pub tile_imageblock_bytes: u32,
    pub tile_sized: u32,
    pub writes_depth: u32,
    pub reads_barycentric: u32,
    pub payload_bytes: u32,
    pub slots: Vec<V5FactSlot>,
}

const V5_FACT_BIT_SRGB_TEXTURE: u32 = 0;
const V5_FACT_BIT_SRGB_STORAGE: u32 = 1;
const V5_FACT_BIT_STORAGE_TEX_FORMAT: u32 = 2;
const V5_FACT_BIT_CONSTEXPR_SAMPLED: u32 = 3;
const V5_FACT_BIT_CUBIC_SAMPLER: u32 = 4;
const V5_FACT_BIT_ANISOTROPIC_SAMPLER: u32 = 5;
const V5_FACT_BIT_TEXEL_BUFFER_PARTS: u32 = 6;
const V5_FACT_BIT_TEXTURE_SWIZZLE: u32 = 7;
const V5_FACT_BIT_CROSS_CLASS_READS: u32 = 8;
const V5_FACT_BIT_OPENCL_LINE_TEXTURE: u32 = 9;
const V5_FACT_BIT_SIMDGROUP_EMULATION: u32 = 10;
const V5_FACT_BIT_FUNCTION_TABLE_RANGE: u32 = 11;
const V5_FACT_BIT_DEPTH_CLAMP_RANGE: u32 = 12;
const V5_FACT_BIT_ROTATED_WEIGHTS: u32 = 13;
const V5_FACT_BIT_AMPLIFICATION_DRAWS: u32 = 14;
const V5_FACT_BIT_PARTIAL_THREADGROUPS: u32 = 15;
const V5_FACT_BIT_GRID_TILES: u32 = 16;
const V5_FACT_BIT_FLAT_GRID: u32 = 17;
const V5_FACT_BIT_FOLDED_GROUPS: u32 = 18;
const V5_FACT_BIT_REPLAY_BINDINGS: u32 = 19;
const V5_FACT_BIT_STENCIL_BIT_DRAWS: u32 = 20;
const V5_FACT_BIT_ROBUST_STORAGE_BUFFERS: u32 = 21;
const V5_FACT_BIT_TILE_FUNCTION: u32 = 22;
const V5_FACT_BIT_IMAGEBLOCK_EXPLICIT: u32 = 23;
const V5_FACT_BIT_ZEROED_DROPPED_COLORS: u32 = 24;
const V5_FACT_BIT_QUAD_PRIMITIVE_IDS: u32 = 25;
const V5_FACT_BIT_PRIVATE_LIST: u32 = 26;
const V5_FACT_BIT_REGION_VIEWPORTS: u32 = 27;

fn sampled_type_id(st: SampledType) -> u32 {
    match st {
        SampledType::Float => 0,
        SampledType::Uint => 1,
        SampledType::Sint => 2,
        SampledType::Uint64 => 3,
        _ => 0,
    }
}

fn push_unique_fact_slot(slots: &mut Vec<V5FactSlot>, fact: u32, slot: SlotRef, flags: u32) {
    let entry = V5FactSlot {
        fact,
        stage: stage_id(slot.stage),
        class: slot_class_id(slot.class),
        index: slot.index,
        flags,
    };
    if !slots.iter().any(|s| {
        s.fact == entry.fact
            && s.stage == entry.stage
            && s.class == entry.class
            && s.index == entry.index
    }) {
        slots.push(entry);
    }
}

pub fn extract_v5_runtime_facts(
    deps: &[RuntimeDependency],
    graphics: Option<&GraphicsState>,
    interface: &PipelineInterface,
    explicit_payload_bytes: u32,
) -> V5RuntimeFacts {
    let mut facts = V5RuntimeFacts {
        payload_bytes: explicit_payload_bytes,
        ..V5RuntimeFacts::default()
    };

    if let Some(g) = graphics {
        facts.color_write_mask = g.color_outputs & 0xFF;
        if g.writes_depth {
            facts.writes_depth = 1;
            facts.mask |= 1u64 << V5_FACT_BIT_DEPTH_CLAMP_RANGE;
        }
        if g.reads_barycentric_coord {
            facts.reads_barycentric = 1;
            facts.mask |= 1u64 << V5_FACT_BIT_ROTATED_WEIGHTS;
        }
        if g.reads_primitive_id {
            facts.mask |= 1u64 << V5_FACT_BIT_QUAD_PRIMITIVE_IDS;
        }
        if g.max_vertex_amplification_count > 1 {
            facts.mask |= 1u64 << V5_FACT_BIT_AMPLIFICATION_DRAWS;
        }
    }

    for dep in deps {
        match dep.fact {
            RuntimeFact::SrgbTexture { slot } => {
                facts.mask |= 1u64 << V5_FACT_BIT_SRGB_TEXTURE;
                push_unique_fact_slot(&mut facts.slots, V5_FACT_BIT_SRGB_TEXTURE, slot, 0);
            }
            RuntimeFact::StorageTextureFormat { slot }
            | RuntimeFact::StorageTextureNumericType { slot } => {
                facts.mask |= 1u64 << V5_FACT_BIT_STORAGE_TEX_FORMAT;
                push_unique_fact_slot(&mut facts.slots, V5_FACT_BIT_STORAGE_TEX_FORMAT, slot, 0);
            }
            RuntimeFact::ConstexprSampled { slot, modes } => {
                facts.mask |= 1u64 << V5_FACT_BIT_CONSTEXPR_SAMPLED;
                let packed = (modes[0] as u32 & 0xF)
                    | ((modes[1] as u32 & 0xF) << 4)
                    | ((modes[2] as u32 & 0xF) << 8);
                push_unique_fact_slot(
                    &mut facts.slots,
                    V5_FACT_BIT_CONSTEXPR_SAMPLED,
                    slot,
                    packed,
                );
            }
            RuntimeFact::CubicSampler { slot } => {
                facts.mask |= 1u64 << V5_FACT_BIT_CUBIC_SAMPLER;
                push_unique_fact_slot(&mut facts.slots, V5_FACT_BIT_CUBIC_SAMPLER, slot, 0);
            }
            RuntimeFact::AnisotropicSampler { slot } => {
                facts.mask |= 1u64 << V5_FACT_BIT_ANISOTROPIC_SAMPLER;
                push_unique_fact_slot(&mut facts.slots, V5_FACT_BIT_ANISOTROPIC_SAMPLER, slot, 0);
            }
            RuntimeFact::TexelBufferParts { slot } => {
                facts.mask |= 1u64 << V5_FACT_BIT_TEXEL_BUFFER_PARTS;
                push_unique_fact_slot(&mut facts.slots, V5_FACT_BIT_TEXEL_BUFFER_PARTS, slot, 0);
            }
            RuntimeFact::TextureSwizzle { slot } => {
                facts.mask |= 1u64 << V5_FACT_BIT_TEXTURE_SWIZZLE;
                push_unique_fact_slot(&mut facts.slots, V5_FACT_BIT_TEXTURE_SWIZZLE, slot, 0);
            }
            RuntimeFact::CrossClassReads { slot } => {
                facts.mask |= 1u64 << V5_FACT_BIT_CROSS_CLASS_READS;
                let declared = match interface.slots.get(&slot) {
                    Some(SlotInterface::Texture(t)) => sampled_type_id(t.sampled_type),
                    _ => 0,
                };
                push_unique_fact_slot(
                    &mut facts.slots,
                    V5_FACT_BIT_CROSS_CLASS_READS,
                    slot,
                    declared,
                );
            }
            RuntimeFact::OpenClLineTexture { slot } => {
                facts.mask |= 1u64 << V5_FACT_BIT_OPENCL_LINE_TEXTURE;
                push_unique_fact_slot(&mut facts.slots, V5_FACT_BIT_OPENCL_LINE_TEXTURE, slot, 0);
            }
            RuntimeFact::SimdgroupEmulation { .. } | RuntimeFact::EmulatedSimdgroups => {
                facts.mask |= 1u64 << V5_FACT_BIT_SIMDGROUP_EMULATION;
            }
            RuntimeFact::FunctionTableRange { .. } => {
                facts.mask |= 1u64 << V5_FACT_BIT_FUNCTION_TABLE_RANGE;
            }
            RuntimeFact::DepthClampRange => {
                facts.mask |= 1u64 << V5_FACT_BIT_DEPTH_CLAMP_RANGE;
            }
            RuntimeFact::RotatedWeights => {
                facts.mask |= 1u64 << V5_FACT_BIT_ROTATED_WEIGHTS;
            }
            RuntimeFact::AmplificationDraws { .. } | RuntimeFact::AmplificationCount => {
                facts.mask |= 1u64 << V5_FACT_BIT_AMPLIFICATION_DRAWS;
            }
            RuntimeFact::PartialThreadgroups | RuntimeFact::PartialObjectThreadgroups => {
                facts.mask |= 1u64 << V5_FACT_BIT_PARTIAL_THREADGROUPS;
            }
            RuntimeFact::GridTiles => {
                facts.mask |= 1u64 << V5_FACT_BIT_GRID_TILES;
            }
            RuntimeFact::FlatGrid | RuntimeFact::CallThreadgroups => {
                facts.mask |= 1u64 << V5_FACT_BIT_FLAT_GRID;
            }
            RuntimeFact::FoldedGroups => {
                facts.mask |= 1u64 << V5_FACT_BIT_FOLDED_GROUPS;
            }
            RuntimeFact::ReplayBindings | RuntimeFact::MergedDraws => {
                facts.mask |= 1u64 << V5_FACT_BIT_REPLAY_BINDINGS;
            }
            RuntimeFact::StencilBitDraws => {
                facts.mask |= 1u64 << V5_FACT_BIT_STENCIL_BIT_DRAWS;
            }
            RuntimeFact::RobustStorageBuffers => {
                facts.mask |= 1u64 << V5_FACT_BIT_ROBUST_STORAGE_BUFFERS;
            }
            RuntimeFact::TileFunction => {
                facts.mask |= 1u64 << V5_FACT_BIT_TILE_FUNCTION;
            }
            RuntimeFact::TileImageblock { data_size, .. }
            | RuntimeFact::AliasedImageblock { data_size } => {
                facts.mask |= 1u64 << V5_FACT_BIT_IMAGEBLOCK_EXPLICIT;
                facts.tile_imageblock_bytes = facts.tile_imageblock_bytes.max(data_size);
            }
            RuntimeFact::ImageblockSize { cell_bytes } => {
                facts.mask |= 1u64 << V5_FACT_BIT_IMAGEBLOCK_EXPLICIT;
                facts.tile_imageblock_bytes = facts.tile_imageblock_bytes.max(cell_bytes);
            }
            RuntimeFact::TileThreadgroup { tile_sized } => {
                if tile_sized {
                    facts.tile_sized = 1;
                }
            }
            RuntimeFact::ZeroedColor { .. } | RuntimeFact::DroppedColor { .. } => {
                facts.mask |= 1u64 << V5_FACT_BIT_ZEROED_DROPPED_COLORS;
            }
            RuntimeFact::QuadPrimitiveIds => {
                facts.mask |= 1u64 << V5_FACT_BIT_QUAD_PRIMITIVE_IDS;
            }
            RuntimeFact::PrivateList => {
                facts.mask |= 1u64 << V5_FACT_BIT_PRIVATE_LIST;
            }
            RuntimeFact::RegionViewports => {
                facts.mask |= 1u64 << V5_FACT_BIT_REGION_VIEWPORTS;
            }
            RuntimeFact::ObjectThreadgroupArena { payload, .. } => {
                if let Some(bytes) = payload {
                    facts.payload_bytes = facts.payload_bytes.max(bytes);
                }
            }
            _ => {}
        }
    }

    // Surface texture slots for bind-time sRGB / extended-range / swizzled-storage detection
    // under IdentityDomains (where metal2vulkan handles standard sRGB via gpuResourceID views
    // but GarnetMetal still triggers BGRA10_XR/BGR10_XR/srgb_storage/swizzled_storage variants).
    for (&slot, iface) in &interface.slots {
        if let SlotInterface::Texture(tex) = iface {
            if tex.storage {
                if tex.sampled_type == SampledType::Float {
                    facts.mask |= 1u64 << V5_FACT_BIT_SRGB_STORAGE;
                    push_unique_fact_slot(&mut facts.slots, V5_FACT_BIT_SRGB_STORAGE, slot, 0);
                }
                facts.mask |= 1u64 << V5_FACT_BIT_TEXTURE_SWIZZLE;
                push_unique_fact_slot(&mut facts.slots, V5_FACT_BIT_TEXTURE_SWIZZLE, slot, 1);
            } else if !tex.depth_compare && tex.sampled_type == SampledType::Float {
                facts.mask |= 1u64 << V5_FACT_BIT_SRGB_TEXTURE;
                push_unique_fact_slot(&mut facts.slots, V5_FACT_BIT_SRGB_TEXTURE, slot, 0);
            }
        }
    }

    facts
}

#[derive(Serialize)]
pub struct StandaloneSlotEntry<'a> {
    pub slot: SlotRef,
    pub interface: &'a SlotInterface,
}

#[derive(Serialize)]
pub struct StandaloneMetaV4<'a> {
    pub abi_version: u32,
    pub kind: &'static str,
    pub profile_fingerprint: String,
    pub push_window: u32,
    pub binds_kernel_buffers: bool,
    pub uses_multi_level_rt: bool,
    pub max_rt_levels: u32,
    pub device_multi_level_rt_enabled: bool,
    pub stage: &'static str,
    pub entry_point: &'a str,
    pub spirv_bytes: usize,
    pub required_subgroup_size: Option<u32>,
    pub requires_full_subgroups: bool,
    pub fragment_push_base: u32,
    pub writes_memory: bool,
    pub layout: &'a PipelineLayout,
    pub slots: Vec<StandaloneSlotEntry<'a>>,
    pub precision_notes: &'a [PrecisionNote],
}

fn make_stage_meta<'a>(
    stage: &'a StageModule,
    raw_profile: &GarnetxV4DeviceProfile,
) -> StageMetaV4<'a> {
    let (req_sg, _, _) = effective_compute_subgroup(stage, raw_profile);
    StageMetaV4 {
        stage: stage_label(stage.stage),
        entry_point: &stage.entry_point,
        spirv_bytes: stage.spirv.len() * 4,
        specialization: &stage.specialization,
        required_subgroup_size: (req_sg != 0).then_some(req_sg),
        stage_flags: stage.stage_flags,
        private_bytes: stage.private_bytes,
        precision_notes: &stage.precision_notes,
    }
}

pub fn serialize_compute_meta(
    device: &Device,
    raw_profile: &GarnetxV4DeviceProfile,
    pipeline: &ComputePipeline,
    caps: &AirCapabilitySummary,
    device_extras: GarnetProfileExtras,
) -> Result<Vec<u8>, String> {
    let profile = device.profile();
    let bind_plan = build_bind_plan(
        profile,
        raw_profile,
        caps,
        &[&pipeline.stage],
        &pipeline.layout,
        &pipeline.interface,
        &pipeline.dependencies,
        None,
    );
    let meta = PipelineMetaV4 {
        abi_version: GARNETX_ABI_VERSION,
        kind: "compute",
        profile_fingerprint: hex(&profile_fingerprint_bytes(device, device_extras)),
        push_window: profile.push_window(),
        binds_kernel_buffers: profile.binds_kernel_buffers(),
        private_arena_slot_bytes: extract_private_arena_slot_bytes(&pipeline.dependencies),
        needs_zero_address: interface_needs_zero_address(&pipeline.interface),
        uses_multi_level_rt: caps.uses_multi_level_rt,
        max_rt_levels: caps.max_rt_levels,
        device_multi_level_rt_enabled: device_extras.multi_level_rt,
        stages: vec![make_stage_meta(&pipeline.stage, raw_profile)],
        layout: &pipeline.layout,
        interface: &pipeline.interface,
        dependencies: &pipeline.dependencies,
        metal_info: Some(&pipeline.metal_info),
        vertex_input: None,
        graphics: None,
        variant_bits: pipeline.variant_bits,
        bind_plan,
        v5_runtime_facts: None,
    };
    serde_json::to_vec(&meta).map_err(|e| e.to_string())
}

pub fn serialize_compute_meta_v5(
    device: &Device,
    raw_profile: &GarnetxV4DeviceProfile,
    pipeline: &ComputePipeline,
    caps: &AirCapabilitySummary,
    device_extras: GarnetProfileExtras,
    kind: &'static str,
) -> Result<Vec<u8>, String> {
    let profile = device.profile();
    let bind_plan = build_bind_plan(
        profile,
        raw_profile,
        caps,
        &[&pipeline.stage],
        &pipeline.layout,
        &pipeline.interface,
        &pipeline.dependencies,
        None,
    );
    let v5_facts = extract_v5_runtime_facts(&pipeline.dependencies, None, &pipeline.interface, 0);
    let meta = PipelineMetaV4 {
        abi_version: GARNETX_ABI_VERSION,
        kind,
        profile_fingerprint: hex(&profile_fingerprint_v5_bytes(device, device_extras)),
        push_window: profile.push_window(),
        binds_kernel_buffers: profile.binds_kernel_buffers(),
        private_arena_slot_bytes: extract_private_arena_slot_bytes(&pipeline.dependencies),
        needs_zero_address: interface_needs_zero_address(&pipeline.interface),
        uses_multi_level_rt: caps.uses_multi_level_rt,
        max_rt_levels: caps.max_rt_levels,
        device_multi_level_rt_enabled: device_extras.multi_level_rt,
        stages: vec![make_stage_meta(&pipeline.stage, raw_profile)],
        layout: &pipeline.layout,
        interface: &pipeline.interface,
        dependencies: &pipeline.dependencies,
        metal_info: Some(&pipeline.metal_info),
        vertex_input: None,
        graphics: None,
        variant_bits: pipeline.variant_bits,
        bind_plan,
        v5_runtime_facts: Some(v5_facts),
    };
    serde_json::to_vec(&meta).map_err(|e| e.to_string())
}

pub fn serialize_render_meta(
    device: &Device,
    raw_profile: &GarnetxV4DeviceProfile,
    pipeline: &RenderPipeline,
    caps: &AirCapabilitySummary,
    device_extras: GarnetProfileExtras,
) -> Result<Vec<u8>, String> {
    let profile = device.profile();
    let stage_refs: Vec<&StageModule> = pipeline.stages.iter().collect();
    let bind_plan = build_bind_plan(
        profile,
        raw_profile,
        caps,
        &stage_refs,
        &pipeline.layout,
        &pipeline.interface,
        &pipeline.dependencies,
        Some(&pipeline.vertex_input),
    );
    let meta = PipelineMetaV4 {
        abi_version: GARNETX_ABI_VERSION,
        kind: "render",
        profile_fingerprint: hex(&profile_fingerprint_bytes(device, device_extras)),
        push_window: profile.push_window(),
        binds_kernel_buffers: profile.binds_kernel_buffers(),
        private_arena_slot_bytes: extract_private_arena_slot_bytes(&pipeline.dependencies),
        needs_zero_address: interface_needs_zero_address(&pipeline.interface),
        uses_multi_level_rt: caps.uses_multi_level_rt,
        max_rt_levels: caps.max_rt_levels,
        device_multi_level_rt_enabled: device_extras.multi_level_rt,
        stages: pipeline
            .stages
            .iter()
            .map(|s| make_stage_meta(s, raw_profile))
            .collect(),
        layout: &pipeline.layout,
        interface: &pipeline.interface,
        dependencies: &pipeline.dependencies,
        metal_info: None,
        vertex_input: Some(&pipeline.vertex_input),
        graphics: Some(&pipeline.graphics),
        variant_bits: pipeline.variant_bits,
        bind_plan,
        v5_runtime_facts: None,
    };
    serde_json::to_vec(&meta).map_err(|e| e.to_string())
}

pub fn serialize_render_meta_v5(
    device: &Device,
    raw_profile: &GarnetxV4DeviceProfile,
    pipeline: &RenderPipeline,
    caps: &AirCapabilitySummary,
    device_extras: GarnetProfileExtras,
    kind: &'static str,
    explicit_payload_bytes: u32,
) -> Result<Vec<u8>, String> {
    let profile = device.profile();
    let stage_refs: Vec<&StageModule> = pipeline.stages.iter().collect();
    let bind_plan = build_bind_plan(
        profile,
        raw_profile,
        caps,
        &stage_refs,
        &pipeline.layout,
        &pipeline.interface,
        &pipeline.dependencies,
        Some(&pipeline.vertex_input),
    );
    let v5_facts = extract_v5_runtime_facts(
        &pipeline.dependencies,
        Some(&pipeline.graphics),
        &pipeline.interface,
        explicit_payload_bytes,
    );
    let meta = PipelineMetaV4 {
        abi_version: GARNETX_ABI_VERSION,
        kind,
        profile_fingerprint: hex(&profile_fingerprint_v5_bytes(device, device_extras)),
        push_window: profile.push_window(),
        binds_kernel_buffers: profile.binds_kernel_buffers(),
        private_arena_slot_bytes: extract_private_arena_slot_bytes(&pipeline.dependencies),
        needs_zero_address: interface_needs_zero_address(&pipeline.interface),
        uses_multi_level_rt: caps.uses_multi_level_rt,
        max_rt_levels: caps.max_rt_levels,
        device_multi_level_rt_enabled: device_extras.multi_level_rt,
        stages: pipeline
            .stages
            .iter()
            .map(|s| make_stage_meta(s, raw_profile))
            .collect(),
        layout: &pipeline.layout,
        interface: &pipeline.interface,
        dependencies: &pipeline.dependencies,
        metal_info: None,
        vertex_input: Some(&pipeline.vertex_input),
        graphics: Some(&pipeline.graphics),
        variant_bits: pipeline.variant_bits,
        bind_plan,
        v5_runtime_facts: Some(v5_facts),
    };
    serde_json::to_vec(&meta).map_err(|e| e.to_string())
}

pub fn serialize_standalone_meta(
    device: &Device,
    compiled: &CompiledFunction,
    layout: &PipelineLayout,
    entry_point: &str,
    spirv_bytes: usize,
    caps: &AirCapabilitySummary,
    device_extras: GarnetProfileExtras,
) -> Result<Vec<u8>, String> {
    let profile = device.profile();
    let stage = match compiled.stage() {
        Stage::Vertex => "vertex",
        Stage::Fragment => "fragment",
        Stage::Kernel => "compute",
        Stage::Object => "object",
        Stage::Mesh => "mesh",
        _ => "stage",
    };
    let slots = compiled
        .slots()
        .iter()
        .map(|(&slot, interface)| StandaloneSlotEntry { slot, interface })
        .collect();
    let meta = StandaloneMetaV4 {
        abi_version: GARNETX_ABI_VERSION,
        kind: "standalone",
        profile_fingerprint: hex(&profile_fingerprint_bytes(device, device_extras)),
        push_window: profile.push_window(),
        binds_kernel_buffers: profile.binds_kernel_buffers(),
        uses_multi_level_rt: caps.uses_multi_level_rt,
        max_rt_levels: caps.max_rt_levels,
        device_multi_level_rt_enabled: device_extras.multi_level_rt,
        stage,
        entry_point,
        spirv_bytes,
        required_subgroup_size: compiled.required_subgroup_size(),
        requires_full_subgroups: compiled.requires_full_subgroups(),
        fragment_push_base: compiled.fragment_push_base(),
        writes_memory: compiled.writes_memory(),
        layout,
        slots,
        precision_notes: compiled.precision_notes(),
    };
    serde_json::to_vec(&meta).map_err(|e| e.to_string())
}

pub fn serialize_wmma_meta(
    spec: &garnet_wmma_spv::KernelSpec,
    emitted: &garnet_wmma_spv::Emitted,
    raw_profile: &GarnetxV4DeviceProfile,
) -> Result<Vec<u8>, String> {
    let (entry, slots) = match &spec.iface {
        garnet_wmma_spv::Interface::GarnetTensorV1 { entry, slots } => (entry.as_str(), *slots),
        garnet_wmma_spv::Interface::VulkanPush48 => {
            return Err("WMMA ABI v4 metadata requires GarnetTensorV1 interface".to_owned());
        }
    };
    serialize_wmma_slots_meta(entry, slots, spec.bias_binding(), emitted, raw_profile)
}

pub fn serialize_conv2d_wmma_meta(
    spec: &garnet_wmma_spv::conv2d::Conv2dSpec,
    emitted: &garnet_wmma_spv::Emitted,
    raw_profile: &GarnetxV4DeviceProfile,
) -> Result<Vec<u8>, String> {
    serialize_wmma_slots_meta(
        &spec.entry,
        spec.slots,
        spec.bias_binding(),
        emitted,
        raw_profile,
    )
}

pub fn serialize_marker_wmma_meta(
    entry: &str,
    slots: &[u32],
    emitted: &garnet_wmma_spv::Emitted,
    raw_profile: &GarnetxV4DeviceProfile,
) -> Result<Vec<u8>, String> {
    serialize_wmma_slot_slice_meta(entry, slots, emitted, raw_profile)
}

fn serialize_wmma_slots_meta(
    entry: &str,
    slots: [u32; 3],
    bias_binding: Option<garnet_wmma_spv::BiasBinding>,
    emitted: &garnet_wmma_spv::Emitted,
    raw_profile: &GarnetxV4DeviceProfile,
) -> Result<Vec<u8>, String> {
    let mut all_slots = Vec::with_capacity(4);
    all_slots.extend_from_slice(&slots);
    if let Some(bias) = bias_binding {
        all_slots.push(bias.slot);
    }
    serialize_wmma_slot_slice_meta(entry, &all_slots, emitted, raw_profile)
}

fn serialize_wmma_slot_slice_meta(
    entry: &str,
    slots: &[u32],
    emitted: &garnet_wmma_spv::Emitted,
    raw_profile: &GarnetxV4DeviceProfile,
) -> Result<Vec<u8>, String> {
    let push_window = if raw_profile.max_push_constants_size == 0 {
        128
    } else {
        raw_profile.max_push_constants_size.clamp(128, 256)
    };
    let vk_compute = vk::ShaderStage::COMPUTE.as_raw();
    let vk_storage_buf = vk::DescriptorType::STORAGE_BUFFER.as_raw() as u32;
    let set0: Vec<BindSet0EntryV4> = slots
        .iter()
        .copied()
        .map(|slot| BindSet0EntryV4 {
            binding: slot,
            vk_type: vk_storage_buf,
            count: 1,
            stage_mask: vk_compute,
            source_kind: 1, // RDNA4X_V4_SET0_SRC_BUFFER
            slot_stage: 2,  // RDNA4X_V4_STAGE_KERNEL
            slot_index: slot,
        })
        .collect();
    let bind_plan = BindPlanV4 {
        push_window,
        push_range_offset: 0,
        push_range_size: 0,
        push_stage_mask: 0,
        uses_bindless_heap: 0,
        binds_kernel_buffers: 1,
        private_arena_slot_bytes: 0,
        needs_zero_address: 0,
        uses_multi_level_rt: 0,
        max_rt_levels: 0,
        uses_partial_threadgroups: 0,
        uses_grid_tiles: 0,
        set0,
        constexpr_samplers: Vec::new(),
        stages: vec![BindStagePlanV4 {
            stage: 2, // RDNA4X_V4_STAGE_KERNEL
            vk_stage: vk_compute,
            entry: entry.to_owned(),
            required_subgroup_size: emitted.required_subgroup_size,
            require_full_subgroups: 1,
            allow_varying_subgroup_size: 0,
            argument_table_size: 0,
            has_tail_word: 0,
            tail_word: 0,
            push_offset: 0,
            push_size: 0,
            spec: Vec::new(),
            push: Vec::new(),
        }],
        vertex_bindings: Vec::new(),
        vertex_attributes: Vec::new(),
    };

    let mut meta = emitted.meta_v3.clone();
    let obj = meta
        .as_object_mut()
        .ok_or_else(|| "WMMA metadata root is not a JSON object".to_owned())?;
    obj.insert(
        "abi_version".to_owned(),
        serde_json::json!(GARNETX_ABI_VERSION),
    );
    obj.insert("kind".to_owned(), serde_json::json!("compute"));
    obj.insert(
        "bind_plan".to_owned(),
        serde_json::to_value(&bind_plan).map_err(|e| e.to_string())?,
    );
    serde_json::to_vec(&meta).map_err(|e| e.to_string())
}
