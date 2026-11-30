// SPDX-License-Identifier: LGPL-3.0-or-later
//! Structured ABI v4 pipeline metadata serialization for GarnetMetal.

use metal2vulkan::device::Device;
use metal2vulkan::library::CompiledFunction;
use metal2vulkan::pipeline::{
    ComputePipeline, ComputePipelineMetalInfo, GraphicsState, PipelineInterface, PipelineLayout,
    PrecisionNote, PushField, RenderPipeline, RuntimeDependency, RuntimeFact, SlotInterface,
    SlotRef, SpecializationLayout, Stage, StageModule, VertexInputState,
};
use metal2vulkan::vk;
use serde::Serialize;

use crate::air_inspect::AirCapabilitySummary;
use crate::device_profile::{profile_fingerprint_bytes, GARNETX_ABI_VERSION};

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
        _ => "stage",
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
    interface
        .push
        .iter()
        .any(|p| p.fields.iter().any(|f| matches!(f.field, PushField::ZeroAddress)))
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

fn make_stage_meta(stage: &StageModule) -> StageMetaV4<'_> {
    StageMetaV4 {
        stage: stage_label(stage.stage),
        entry_point: &stage.entry_point,
        spirv_bytes: stage.spirv.len() * 4,
        specialization: &stage.specialization,
        required_subgroup_size: stage.required_subgroup_size,
        stage_flags: stage.stage_flags,
        private_bytes: stage.private_bytes,
        precision_notes: &stage.precision_notes,
    }
}

pub fn serialize_compute_meta(
    device: &Device,
    pipeline: &ComputePipeline,
    caps: &AirCapabilitySummary,
    device_multi_level_rt: bool,
) -> Result<Vec<u8>, String> {
    let profile = device.profile();
    let meta = PipelineMetaV4 {
        abi_version: GARNETX_ABI_VERSION,
        kind: "compute",
        profile_fingerprint: hex(&profile_fingerprint_bytes(device, device_multi_level_rt)),
        push_window: profile.push_window(),
        binds_kernel_buffers: profile.binds_kernel_buffers(),
        private_arena_slot_bytes: extract_private_arena_slot_bytes(&pipeline.dependencies),
        needs_zero_address: interface_needs_zero_address(&pipeline.interface),
        uses_multi_level_rt: caps.uses_multi_level_rt,
        max_rt_levels: caps.max_rt_levels,
        device_multi_level_rt_enabled: device_multi_level_rt,
        stages: vec![make_stage_meta(&pipeline.stage)],
        layout: &pipeline.layout,
        interface: &pipeline.interface,
        dependencies: &pipeline.dependencies,
        metal_info: Some(&pipeline.metal_info),
        vertex_input: None,
        graphics: None,
        variant_bits: pipeline.variant_bits,
    };
    serde_json::to_vec(&meta).map_err(|e| e.to_string())
}

pub fn serialize_render_meta(
    device: &Device,
    pipeline: &RenderPipeline,
    caps: &AirCapabilitySummary,
    device_multi_level_rt: bool,
) -> Result<Vec<u8>, String> {
    let profile = device.profile();
    let meta = PipelineMetaV4 {
        abi_version: GARNETX_ABI_VERSION,
        kind: "render",
        profile_fingerprint: hex(&profile_fingerprint_bytes(device, device_multi_level_rt)),
        push_window: profile.push_window(),
        binds_kernel_buffers: profile.binds_kernel_buffers(),
        private_arena_slot_bytes: extract_private_arena_slot_bytes(&pipeline.dependencies),
        needs_zero_address: interface_needs_zero_address(&pipeline.interface),
        uses_multi_level_rt: caps.uses_multi_level_rt,
        max_rt_levels: caps.max_rt_levels,
        device_multi_level_rt_enabled: device_multi_level_rt,
        stages: pipeline.stages.iter().map(make_stage_meta).collect(),
        layout: &pipeline.layout,
        interface: &pipeline.interface,
        dependencies: &pipeline.dependencies,
        metal_info: None,
        vertex_input: Some(&pipeline.vertex_input),
        graphics: Some(&pipeline.graphics),
        variant_bits: pipeline.variant_bits,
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
    device_multi_level_rt: bool,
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
        profile_fingerprint: hex(&profile_fingerprint_bytes(device, device_multi_level_rt)),
        push_window: profile.push_window(),
        binds_kernel_buffers: profile.binds_kernel_buffers(),
        uses_multi_level_rt: caps.uses_multi_level_rt,
        max_rt_levels: caps.max_rt_levels,
        device_multi_level_rt_enabled: device_multi_level_rt,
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
