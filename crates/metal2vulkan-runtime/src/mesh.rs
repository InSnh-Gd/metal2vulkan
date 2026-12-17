//! Mesh and object shader pipelines (`VK_EXT_mesh_shader`).
//!
//! Capabilities and limits are discovered exclusively from Vulkan queries
//! (`VK_EXT_mesh_shader`, `VkPhysicalDeviceMeshShaderFeaturesEXT`, and
//! `VkPhysicalDeviceMeshShaderPropertiesEXT`). When a device lacks `VK_EXT_mesh_shader` (or lacks
//! `taskShader` for an object+mesh pipeline), pipeline creation and mesh draws fail closed with a
//! typed [`Error`].

use std::ffi::{CStr, CString};
use std::sync::Arc;

use ash::vk;
use metal2vulkan::device::{EnableSet, VkExtension, VkFeature};
use metal2vulkan::pipeline::{MeshPipelineDescriptor, RenderPipeline};
use metal2vulkan::Budget;

use crate::buffer::{Buffer, BufferObject};
use crate::counters::Gauge;
use crate::device::{Core, Device};
use crate::error::{Error, Refusal};
use crate::extension::Link;
use crate::reaper::{Free, Job};
use crate::render_encoder::RenderCommandEncoder;

/// Device mesh/object shader capabilities and hardware limits from `VK_EXT_mesh_shader`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshCapabilities {
    /// `meshShader` feature enabled.
    pub mesh_shader: bool,
    /// `taskShader` feature enabled (Metal object shader stage).
    pub task_shader: bool,
    /// `maxTaskWorkGroupTotalCount`.
    pub max_task_work_group_total_count: u32,
    /// `maxTaskWorkGroupCount` `[x, y, z]`.
    pub max_task_work_group_count: [u32; 3],
    /// `maxTaskWorkGroupInvocations`.
    pub max_task_work_group_invocations: u32,
    /// `maxTaskWorkGroupSize` `[x, y, z]`.
    pub max_task_work_group_size: [u32; 3],
    /// `maxTaskPayloadSize` in bytes.
    pub max_task_payload_size: u32,
    /// `maxMeshWorkGroupTotalCount`.
    pub max_mesh_work_group_total_count: u32,
    /// `maxMeshWorkGroupCount` `[x, y, z]`.
    pub max_mesh_work_group_count: [u32; 3],
    /// `maxMeshWorkGroupInvocations`.
    pub max_mesh_work_group_invocations: u32,
    /// `maxMeshWorkGroupSize` `[x, y, z]`.
    pub max_mesh_work_group_size: [u32; 3],
    /// `maxMeshOutputVertices`.
    pub max_mesh_output_vertices: u32,
    /// `maxMeshOutputPrimitives`.
    pub max_mesh_output_primitives: u32,
    /// `maxPreferredTaskWorkGroupInvocations`.
    pub preferred_task_work_group_invocations: u32,
    /// `maxPreferredMeshWorkGroupInvocations`.
    pub preferred_mesh_work_group_invocations: u32,
}

impl MeshCapabilities {
    /// Whether hardware mesh shaders are supported.
    pub fn supports_mesh_shaders(self) -> bool {
        self.mesh_shader
    }

    /// Whether hardware object (task) + mesh shaders are both supported.
    pub fn supports_object_shaders(self) -> bool {
        self.mesh_shader && self.task_shader
    }
}

/// Optional `VK_EXT_mesh_shader` extension and feature chain for `vkCreateDevice`.
pub(crate) struct MeshEnablePlan {
    pub(crate) caps: MeshCapabilities,
    pub(crate) extensions: Vec<&'static CStr>,
    pub(crate) links: Vec<Box<dyn Link>>,
    pub(crate) translator_enables: EnableSet,
}

/// Queries physical-device mesh shader capabilities and limits.
///
/// # Safety
///
/// `physical` belongs to `instance` (Vulkan 1.3 or later).
pub(crate) unsafe fn probe(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    listed: &[vk::ExtensionProperties],
    mesh_already_enabled: bool,
) -> MeshEnablePlan {
    let has_ext = listed
        .iter()
        .any(|p| p.extension_name_as_c_str() == Ok(ash::ext::mesh_shader::NAME));
    if !has_ext {
        return MeshEnablePlan {
            caps: MeshCapabilities::default(),
            extensions: Vec::new(),
            links: Vec::new(),
            translator_enables: EnableSet::new(),
        };
    }

    let mut ms_feats = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
    let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut ms_feats);
    // SAFETY: caller contract; `VK_EXT_mesh_shader` is listed.
    unsafe { instance.get_physical_device_features2(physical, &mut feats2) };

    let mesh_ok = ms_feats.mesh_shader == vk::TRUE;
    let task_ok = mesh_ok && ms_feats.task_shader == vk::TRUE;

    let mut extensions = Vec::new();
    let mut links: Vec<Box<dyn Link>> = Vec::new();
    let mut translator_enables = EnableSet::new();
    let mut caps = MeshCapabilities::default();

    if mesh_ok {
        let mut ms_props = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut ms_props);
        // SAFETY: caller contract; `VK_EXT_mesh_shader` is listed.
        unsafe { instance.get_physical_device_properties2(physical, &mut props2) };

        if !mesh_already_enabled {
            extensions.push(ash::ext::mesh_shader::NAME);
            links.push(Box::new(
                vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
                    .mesh_shader(true)
                    .task_shader(task_ok),
            ));
            translator_enables
                .extensions
                .insert(VkExtension::ExtMeshShader);
            translator_enables.features.insert(VkFeature::MeshShader);
            if task_ok {
                translator_enables.features.insert(VkFeature::TaskShader);
            }
        }

        caps = MeshCapabilities {
            mesh_shader: true,
            task_shader: task_ok,
            max_task_work_group_total_count: ms_props.max_task_work_group_total_count,
            max_task_work_group_count: ms_props.max_task_work_group_count,
            max_task_work_group_invocations: ms_props.max_task_work_group_invocations,
            max_task_work_group_size: ms_props.max_task_work_group_size,
            max_task_payload_size: ms_props.max_task_payload_size,
            max_mesh_work_group_total_count: ms_props.max_mesh_work_group_total_count,
            max_mesh_work_group_count: ms_props.max_mesh_work_group_count,
            max_mesh_work_group_invocations: ms_props.max_mesh_work_group_invocations,
            max_mesh_work_group_size: ms_props.max_mesh_work_group_size,
            max_mesh_output_vertices: ms_props.max_mesh_output_vertices,
            max_mesh_output_primitives: ms_props.max_mesh_output_primitives,
            preferred_task_work_group_invocations: ms_props.max_preferred_task_work_group_invocations,
            preferred_mesh_work_group_invocations: ms_props.max_preferred_mesh_work_group_invocations,
        };
    }

    MeshEnablePlan {
        caps,
        extensions,
        links,
        translator_enables,
    }
}

/// Loaded `VK_EXT_mesh_shader` device dispatch state.
pub(crate) struct MeshState {
    pub(crate) caps: MeshCapabilities,
    pub(crate) ext: Option<ash::ext::mesh_shader::Device>,
}

impl MeshState {
    /// Creates mesh shader dispatch state from `caps`.
    pub(crate) fn new(
        instance: &ash::Instance,
        device: &ash::Device,
        caps: MeshCapabilities,
    ) -> MeshState {
        let ext = caps
            .mesh_shader
            .then(|| ash::ext::mesh_shader::Device::new(instance, device));
        MeshState { caps, ext }
    }
}

/// Clamped mesh dispatch dimensions respecting `VK_EXT_mesh_shader` limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshDispatchPlan {
    /// Workgroup count `[x, y, z]` passed to `vkCmdDrawMeshTasksEXT`.
    pub group_count: [u32; 3],
    /// Whether any axis or total count was clamped to hardware limits.
    pub clamped: bool,
}

/// Clamps `drawMeshThreadgroups:` dimensions against the active stage limits (task stage when
/// `has_object_stage` is true, mesh stage otherwise).
pub fn clamp_mesh_threadgroups(
    caps: &MeshCapabilities,
    groups: [u32; 3],
    has_object_stage: bool,
) -> MeshDispatchPlan {
    let max_xyz = if has_object_stage {
        caps.max_task_work_group_count
    } else {
        caps.max_mesh_work_group_count
    };
    let max_total = if has_object_stage {
        caps.max_task_work_group_total_count
    } else {
        caps.max_mesh_work_group_total_count
    };
    let mut out = [
        groups[0].min(max_xyz[0]),
        groups[1].min(max_xyz[1]),
        groups[2].min(max_xyz[2]),
    ];
    let mut clamped = out != groups;
    if max_total > 0 {
        let total = u64::from(out[0])
            .saturating_mul(u64::from(out[1]))
            .saturating_mul(u64::from(out[2]));
        if total > u64::from(max_total) {
            clamped = true;
            let xy = u64::from(out[0]).saturating_mul(u64::from(out[1]));
            if xy > u64::from(max_total) {
                out[2] = 1;
                if u64::from(out[0]) > u64::from(max_total) {
                    out[0] = max_total;
                    out[1] = 1;
                } else if out[0] > 0 {
                    out[1] = (u64::from(max_total) / u64::from(out[0])) as u32;
                }
            } else if xy > 0 {
                out[2] = (u64::from(max_total) / xy) as u32;
            }
        }
    }
    MeshDispatchPlan {
        group_count: out,
        clamped,
    }
}

/// Converts `drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:` into a
/// clamped workgroup count.
pub fn clamp_mesh_threads(
    caps: &MeshCapabilities,
    threads_per_grid: [u32; 3],
    threads_per_group: [u32; 3],
    has_object_stage: bool,
) -> Result<MeshDispatchPlan, Error> {
    if threads_per_group.contains(&0) {
        return Err(Error::Refused(Refusal::ThreadgroupSize {
            size: threads_per_group,
            max: 1024,
        }));
    }
    let groups = [
        threads_per_grid[0].div_ceil(threads_per_group[0]),
        threads_per_grid[1].div_ceil(threads_per_group[1]),
        threads_per_grid[2].div_ceil(threads_per_group[2]),
    ];
    Ok(clamp_mesh_threadgroups(caps, groups, has_object_stage))
}

/// `MTLRenderPipelineState` compiled from a [`MeshPipelineDescriptor`] (object/mesh/fragment).
#[derive(Clone)]
pub struct MeshPipelineState {
    inner: Arc<MeshPipelineInner>,
}

struct MeshPipelineInner {
    core: Arc<Core>,
    pipeline: vk::Pipeline,
    modules: Vec<vk::ShaderModule>,
    has_object_stage: bool,
    max_total_threads_per_object_threadgroup: u32,
    max_total_threads_per_mesh_threadgroup: u32,
    object_thread_execution_width: u32,
    mesh_thread_execution_width: u32,
}

impl Drop for MeshPipelineInner {
    fn drop(&mut self) {
        self.core.reaper.give(Job::Free(Free::Pipeline(self.pipeline)));
        for &m in &self.modules {
            self.core.reaper.give(Job::Free(Free::ShaderModule(m)));
        }
    }
}

impl MeshPipelineState {
    /// Whether this mesh pipeline includes an object (task) stage.
    pub fn has_object_stage(&self) -> bool {
        self.inner.has_object_stage
    }

    /// `maxTotalThreadsPerObjectThreadgroup`.
    pub fn max_total_threads_per_object_threadgroup(&self) -> u32 {
        self.inner.max_total_threads_per_object_threadgroup
    }

    /// `maxTotalThreadsPerMeshThreadgroup`.
    pub fn max_total_threads_per_mesh_threadgroup(&self) -> u32 {
        self.inner.max_total_threads_per_mesh_threadgroup
    }

    /// `objectThreadExecutionWidth`.
    pub fn object_thread_execution_width(&self) -> u32 {
        self.inner.object_thread_execution_width
    }

    /// `meshThreadExecutionWidth`.
    pub fn mesh_thread_execution_width(&self) -> u32 {
        self.inner.mesh_thread_execution_width
    }

    /// Raw Vulkan graphics pipeline handle.
    pub fn raw(&self) -> vk::Pipeline {
        self.inner.pipeline
    }

    pub(crate) fn is_of(&self, core: &Arc<Core>) -> bool {
        Arc::ptr_eq(&self.inner.core, core)
    }
}

impl Device {
    /// Device mesh/object shader capabilities and limits.
    pub fn mesh_capabilities(&self) -> MeshCapabilities {
        self.core().mesh_ext.caps
    }

    /// `supportsMeshShaders`: true only when `VK_EXT_mesh_shader` (`meshShader`) is enabled.
    pub fn supports_mesh_shaders(&self) -> bool {
        self.core().mesh_ext.caps.supports_mesh_shaders()
    }

    /// `newRenderPipelineStateWithMeshDescriptor:`: lowers the descriptor via `metal2vulkan` and
    /// builds a linked object/mesh/fragment `VkPipeline`. Fails closed when `VK_EXT_mesh_shader`
    /// (or `taskShader` when an object stage is present) is unavailable.
    pub fn new_mesh_pipeline_state(
        &self,
        descriptor: &MeshPipelineDescriptor,
    ) -> Result<MeshPipelineState, Error> {
        let core = self.core();
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let caps = core.mesh_ext.caps;
        let has_object = descriptor.object.is_some();
        if !caps.mesh_shader || (has_object && !caps.task_shader) {
            return Err(Error::Vulkan {
                call: "vkCreateGraphicsPipelines(MeshShader)",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        }
        let compiled: RenderPipeline = core
            .translator
            .compile_mesh_pipeline(descriptor, &Budget::standard())
            .map_err(Error::translation)?;

        let mut modules = Vec::with_capacity(compiled.stages.len());
        let mut entry_names = Vec::with_capacity(compiled.stages.len());
        let mut stages_info = Vec::with_capacity(compiled.stages.len());

        for stage in &compiled.stages {
            let vk_stage = vk::ShaderStageFlags::from(stage.stage);
            let mod_info = vk::ShaderModuleCreateInfo::default().code(&stage.spirv);
            // SAFETY: valid SPIR-V words produced by the translator for this device.
            let module = match unsafe { core.device.create_shader_module(&mod_info, None) } {
                Ok(m) => m,
                Err(res) => {
                    for prev in modules {
                        // SAFETY: destroying previously created modules on error.
                        unsafe { core.device.destroy_shader_module(prev, None) };
                    }
                    return Err(Error::Vulkan {
                        call: "vkCreateShaderModule",
                        result: res,
                    });
                }
            };
            modules.push(module);
            let name = CString::new(stage.entry_point.as_str()).unwrap_or_else(|_| c"main".to_owned());
            entry_names.push(name);
            stages_info.push((vk_stage, module));
        }

        let vk_stages: Vec<vk::PipelineShaderStageCreateInfo<'_>> = stages_info
            .iter()
            .zip(entry_names.iter())
            .map(|(&(stage, module), name)| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(stage)
                    .module(module)
                    .name(name.as_c_str())
            })
            .collect();

        let viewport_state = vk::PipelineViewportStateCreateInfo::default();
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .rasterizer_discard_enable(compiled.graphics.rasterizer_discard)
            .polygon_mode(vk::PolygonMode::FILL)
            .line_width(1.0);
        let samples = vk::SampleCountFlags::from(compiled.graphics.rasterization_samples);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(samples)
            .alpha_to_coverage_enable(compiled.graphics.alpha_to_coverage)
            .alpha_to_one_enable(compiled.graphics.alpha_to_one);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();

        let color_formats: Vec<vk::Format> = compiled
            .graphics
            .color_attachments
            .iter()
            .map(|opt| opt.map_or(vk::Format::UNDEFINED, |a| vk::Format::from(a.format)))
            .collect();
        let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = compiled
            .graphics
            .color_attachments
            .iter()
            .map(|opt| match opt {
                None => vk::PipelineColorBlendAttachmentState::default(),
                Some(a) => {
                    let mut state = vk::PipelineColorBlendAttachmentState::default()
                        .color_write_mask(vk::ColorComponentFlags::from(a.write_mask));
                    if let Some(blend) = a.blend {
                        state = state
                            .blend_enable(true)
                            .src_color_blend_factor(vk::BlendFactor::from(blend.src_color))
                            .dst_color_blend_factor(vk::BlendFactor::from(blend.dst_color))
                            .color_blend_op(vk::BlendOp::from(blend.color_op))
                            .src_alpha_blend_factor(vk::BlendFactor::from(blend.src_alpha))
                            .dst_alpha_blend_factor(vk::BlendFactor::from(blend.dst_alpha))
                            .alpha_blend_op(vk::BlendOp::from(blend.alpha_op));
                    }
                    state
                }
            })
            .collect();
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(&blend_attachments);

        let dynamic_states = [
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::DEPTH_BIAS,
            vk::DynamicState::DEPTH_BIAS_ENABLE,
            vk::DynamicState::BLEND_CONSTANTS,
        ];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(
                compiled
                    .graphics
                    .depth_format
                    .map_or(vk::Format::UNDEFINED, vk::Format::from),
            )
            .stencil_attachment_format(
                compiled
                    .graphics
                    .stencil_format
                    .map_or(vk::Format::UNDEFINED, vk::Format::from),
            );

        let mut flags = vk::PipelineCreateFlags::empty();
        if core.feedback_loop {
            flags |= vk::PipelineCreateFlags::COLOR_ATTACHMENT_FEEDBACK_LOOP_EXT;
        }
        let info = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .stages(&vk_stages)
            .viewport_state(&viewport_state)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic)
            .layout(core.layout)
            .push_next(&mut rendering);

        let creation = crate::cache::creation(core);
        let cache = creation.handle();
        // SAFETY: all referenced structs live across `vkCreateGraphicsPipelines`.
        let pipeline = match unsafe {
            core.device
                .create_graphics_pipelines(cache, std::slice::from_ref(&info), None)
        } {
            Ok(mut pipes) => pipes.pop().ok_or(Error::Vulkan {
                call: "vkCreateGraphicsPipelines",
                result: vk::Result::ERROR_UNKNOWN,
            })?,
            Err((_, res)) => {
                for m in modules {
                    // SAFETY: destroying modules on pipeline creation failure.
                    unsafe { core.device.destroy_shader_module(m, None) };
                }
                return Err(Error::Vulkan {
                    call: "vkCreateGraphicsPipelines",
                    result: res,
                });
            }
        };
        core.counters.rise(Gauge::Pipelines);

        let max_obj = caps.max_task_work_group_invocations.min(1024);
        let max_mesh = caps.max_mesh_work_group_invocations.min(1024);
        let obj_width = caps.preferred_task_work_group_invocations.clamp(32, max_obj.max(32));
        let mesh_width = caps.preferred_mesh_work_group_invocations.clamp(32, max_mesh.max(32));

        Ok(MeshPipelineState {
            inner: Arc::new(MeshPipelineInner {
                core: Arc::clone(core),
                pipeline,
                modules,
                has_object_stage: has_object,
                max_total_threads_per_object_threadgroup: max_obj,
                max_total_threads_per_mesh_threadgroup: max_mesh,
                object_thread_execution_width: obj_width,
                mesh_thread_execution_width: mesh_width,
            }),
        })
    }
}

impl RenderCommandEncoder {
    /// Direct raw [`MeshPipelineState`] dispatch (`vkCmdDrawMeshTasksEXT`) with hardware limit
    /// clamping.
    pub fn draw_mesh_pipeline_threadgroups(
        &mut self,
        state: &MeshPipelineState,
        threadgroups_per_grid: [u32; 3],
    ) -> Result<MeshDispatchPlan, Error> {
        let core = self.core_arc();
        if !state.is_of(&core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let Some(ext) = &core.mesh_ext.ext else {
            return Err(Error::Vulkan {
                call: "vkCmdDrawMeshTasksEXT",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        };
        let plan = clamp_mesh_threadgroups(
            &core.mesh_ext.caps,
            threadgroups_per_grid,
            state.has_object_stage(),
        );
        let cmd = self.active_render_command_buffer()?;
        // SAFETY: `cmd` is inside an active dynamic rendering pass on `core.device`.
        unsafe {
            core.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, state.raw());
            ext.cmd_draw_mesh_tasks(
                cmd,
                plan.group_count[0],
                plan.group_count[1],
                plan.group_count[2],
            );
        }
        Ok(plan)
    }

    /// Direct raw [`MeshPipelineState`] thread-grid dispatch.
    pub fn draw_mesh_pipeline_threads(
        &mut self,
        state: &MeshPipelineState,
        threads_per_grid: [u32; 3],
        threads_per_group: [u32; 3],
    ) -> Result<MeshDispatchPlan, Error> {
        let core = self.core_arc();
        let plan = clamp_mesh_threads(
            &core.mesh_ext.caps,
            threads_per_grid,
            threads_per_group,
            state.has_object_stage(),
        )?;
        self.draw_mesh_pipeline_threadgroups(state, plan.group_count)
    }

    /// Direct raw [`MeshPipelineState`] indirect dispatch (`vkCmdDrawMeshTasksIndirectEXT`).
    pub fn draw_mesh_pipeline_threadgroups_indirect(
        &mut self,
        state: &MeshPipelineState,
        indirect_buffer: &Buffer,
        indirect_offset: u64,
    ) -> Result<(), Error> {
        let core = self.core_arc();
        if !state.is_of(&core) || !indirect_buffer.is_of(&core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        if indirect_offset % 4 != 0 || indirect_offset.saturating_add(12) > indirect_buffer.length()
        {
            return Err(Error::Refused(Refusal::IndirectOffset {
                offset: indirect_offset,
                length: indirect_buffer.length(),
            }));
        }
        let Some(ext) = &core.mesh_ext.ext else {
            return Err(Error::Vulkan {
                call: "vkCmdDrawMeshTasksIndirectEXT",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        };
        let (vk_buf, vk_off) = indirect_buffer.vk_range(indirect_offset);
        let cmd = self.active_render_command_buffer()?;
        // SAFETY: `cmd` is inside an active dynamic rendering pass; `indirect_buffer` has >= 12 bytes.
        unsafe {
            core.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, state.raw());
            ext.cmd_draw_mesh_tasks_indirect(cmd, vk_buf, vk_off, 1, 12);
        }
        self.keep_mesh_indirect_buffer(indirect_buffer);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_threadgroup_clamping_enforces_axis_and_total_limits() {
        let caps = MeshCapabilities {
            mesh_shader: true,
            task_shader: true,
            max_task_work_group_count: [1024, 512, 64],
            max_task_work_group_total_count: 1000,
            max_mesh_work_group_count: [65535, 65535, 65535],
            max_mesh_work_group_total_count: 65535,
            ..Default::default()
        };
        let p = clamp_mesh_threadgroups(&caps, [2000, 10, 10], true);
        assert!(p.clamped);
        let total = u64::from(p.group_count[0])
            * u64::from(p.group_count[1])
            * u64::from(p.group_count[2]);
        assert!(total <= 1000);
        assert!(p.group_count[0] <= 1024);

        let p2 = clamp_mesh_threadgroups(&caps, [16, 8, 1], false);
        assert!(!p2.clamped);
        assert_eq!(p2.group_count, [16, 8, 1]);
    }

    #[test]
    fn mesh_threads_rejects_zero_threadgroup_axis() {
        let caps = MeshCapabilities {
            mesh_shader: true,
            max_mesh_work_group_count: [1024, 1024, 1024],
            max_mesh_work_group_total_count: 65535,
            ..Default::default()
        };
        assert!(clamp_mesh_threads(&caps, [64, 64, 1], [32, 0, 1], false).is_err());
        let ok = clamp_mesh_threads(&caps, [65, 33, 1], [32, 32, 1], false).unwrap();
        assert_eq!(ok.group_count, [3, 2, 1]);
        assert!(!ok.clamped);
    }
}
