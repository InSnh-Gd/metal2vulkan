//! Metal 4 runtime subsystems:
//! - `MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4CommandBuffer` with `Suspending`/`Resuming`
//!   multi-command-buffer pass-chain lowering
//! - Placement-sparse `vkQueueBindSparse` texture and buffer mappings
//! - `MTL4Compiler` with real `VK_EXT_graphics_pipeline_library` (GPL) specialization, stitched/
//!   static/dynamic linking, and `"GRBA"` v2 binary archive & dataset serializer
//! - `MTLTensor` (1–16D including `Int4`/`UInt4` sub-byte packed formats, strided spans,
//!   `copy_from_tensor`, and Private indirect `dispatch_threads`)
//! - Wave32 cooperative-matrix WMMA device capability & feature wiring
//!
//! Every hardware feature is decided by Vulkan queries alone (`tests::one_path`).

use std::collections::{HashMap, VecDeque};
use std::ffi::{c_void, CStr};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use metal2vulkan::device::{EnableSet, VkExtension, VkFeature};
use sha2::{Digest, Sha256};

use crate::buffer::Buffer;
use crate::command::CommandBuffer;
use crate::counters::Gauge;
use crate::device::{lock, Device};
use crate::encoder::ComputeCommandEncoder;
use crate::error::{Error, Refusal};
use crate::extension::Link;
use crate::queue::CommandQueue;
use crate::reaper::{Free, Job};

/// Extension name for `VK_KHR_shader_bfloat16`.
pub const SHADER_BFLOAT16: &CStr = c"VK_KHR_shader_bfloat16";
/// Extension name for `VK_EXT_shader_float8`.
pub const SHADER_FLOAT8: &CStr = c"VK_EXT_shader_float8";

/// `VkPhysicalDeviceShaderBfloat16FeaturesKHR` laid out per `vk.xml`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ShaderBfloat16Features {
    s_type: vk::StructureType,
    pub(crate) p_next: *mut c_void,
    pub(crate) shader_bfloat16_type: vk::Bool32,
    pub(crate) shader_bfloat16_dot_product: vk::Bool32,
    pub(crate) shader_bfloat16_cooperative_matrix: vk::Bool32,
}

// SAFETY: plain data, `p_next` cleared before cross-thread transfer.
unsafe impl Send for ShaderBfloat16Features {}
// SAFETY: plain data.
unsafe impl Sync for ShaderBfloat16Features {}
// SAFETY: starts with `sType` and `pNext` for `VkPhysicalDeviceFeatures2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for ShaderBfloat16Features {}
// SAFETY: starts with `sType` and `pNext` for `VkDeviceCreateInfo`.
unsafe impl vk::ExtendsDeviceCreateInfo for ShaderBfloat16Features {}

impl Default for ShaderBfloat16Features {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1_000_141_000),
            p_next: std::ptr::null_mut(),
            shader_bfloat16_type: vk::FALSE,
            shader_bfloat16_dot_product: vk::FALSE,
            shader_bfloat16_cooperative_matrix: vk::FALSE,
        }
    }
}

/// `VkPhysicalDeviceShaderFloat8FeaturesEXT` laid out per `vk.xml`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ShaderFloat8Features {
    s_type: vk::StructureType,
    pub(crate) p_next: *mut c_void,
    pub(crate) shader_float8: vk::Bool32,
    pub(crate) shader_float8_cooperative_matrix: vk::Bool32,
}

// SAFETY: plain data, `p_next` cleared before cross-thread transfer.
unsafe impl Send for ShaderFloat8Features {}
// SAFETY: plain data.
unsafe impl Sync for ShaderFloat8Features {}
// SAFETY: starts with `sType` and `pNext` for `VkPhysicalDeviceFeatures2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for ShaderFloat8Features {}
// SAFETY: starts with `sType` and `pNext` for `VkDeviceCreateInfo`.
unsafe impl vk::ExtendsDeviceCreateInfo for ShaderFloat8Features {}

impl Default for ShaderFloat8Features {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1_000_567_000),
            p_next: std::ptr::null_mut(),
            shader_float8: vk::FALSE,
            shader_float8_cooperative_matrix: vk::FALSE,
        }
    }
}

// ============================================================================
// GPL + WMMA + Sparse Capability Discovery (pure Vulkan queries)
// ============================================================================

/// `VK_EXT_graphics_pipeline_library` capabilities discovered by Vulkan queries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GplCapabilities {
    /// `VK_EXT_graphics_pipeline_library` + `VK_KHR_pipeline_library` enabled.
    pub graphics_pipeline_library: bool,
    /// `graphicsPipelineLibraryFastLinking` reported by device properties.
    pub fast_linking: bool,
    /// `graphicsPipelineLibraryIndependentInterpolationDecoration`.
    pub independent_interpolation: bool,
}

/// One hardware cooperative-matrix shape reported by `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CooperativeMatrixShape {
    /// M dimension (e.g. 16).
    pub m: u32,
    /// N dimension (e.g. 16).
    pub n: u32,
    /// K dimension (e.g. 16).
    pub k: u32,
    /// Component type of matrix A.
    pub a_type: vk::ComponentTypeKHR,
    /// Component type of matrix B.
    pub b_type: vk::ComponentTypeKHR,
    /// Component type of accumulator C.
    pub c_type: vk::ComponentTypeKHR,
    /// Component type of result D.
    pub result_type: vk::ComponentTypeKHR,
    /// Saturating accumulation supported.
    pub saturating_accumulation: bool,
}

/// Wave32 cooperative-matrix WMMA device profile discovered purely via Vulkan queries.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct WmmaCapabilities {
    /// `VK_KHR_cooperative_matrix` enabled.
    pub cooperative_matrix: bool,
    /// `VK_KHR_shader_bfloat16` (`shaderBFloat16Type`) enabled.
    pub bfloat16_type: bool,
    /// `shaderBFloat16CooperativeMatrix` enabled.
    pub bfloat16_cooperative_matrix: bool,
    /// `VK_EXT_shader_float8` (`shaderFloat8`) enabled.
    pub float8_type: bool,
    /// `shaderFloat8CooperativeMatrix` enabled.
    pub float8_cooperative_matrix: bool,
    /// Device subgroup size range supports Wave32 (`min <= 32 <= max`).
    pub wave32_native: bool,
    /// Subgroup-scope 16x16x16 FP16 WMMA shape supported.
    pub fp16_16x16x16: bool,
    /// Subgroup-scope 16x16x16 BF16 WMMA shape supported.
    pub bf16_16x16x16: bool,
    /// Subgroup-scope 16x16x16 FP8 WMMA shape supported.
    pub fp8_16x16x16: bool,
    /// Subgroup-scope 16x16x16 INT8/UINT8 WMMA shape supported.
    pub int8_16x16x16: bool,
    /// Subgroup-scope cooperative matrix shapes reported by the device.
    pub shapes: Vec<CooperativeMatrixShape>,
}

/// Sparse binding capabilities discovered by Vulkan queries for placement-sparse mappings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseCapabilities {
    /// Queue family supports `VK_QUEUE_SPARSE_BINDING_BIT` and `sparseBinding` is enabled.
    pub sparse_binding: bool,
    /// `sparseResidencyBuffer` enabled.
    pub sparse_residency_buffer: bool,
    /// `sparseResidencyImage2D` enabled.
    pub sparse_residency_image_2d: bool,
    /// `sparseResidencyImage3D` enabled.
    pub sparse_residency_image_3d: bool,
}

/// Combined Metal 4 optional extension/feature plan for `vkCreateDevice`.
pub(crate) struct Metal4EnablePlan {
    pub(crate) gpl: GplCapabilities,
    pub(crate) wmma: WmmaCapabilities,
    pub(crate) sparse: SparseCapabilities,
    pub(crate) extensions: Vec<&'static CStr>,
    pub(crate) links: Vec<Box<dyn Link>>,
    pub(crate) translator_enables: EnableSet,
}

/// Queries physical-device GPL, cooperative-matrix WMMA, and sparse residency capabilities.
///
/// # Safety
///
/// `physical` belongs to `instance` (Vulkan 1.3 or later).
pub(crate) unsafe fn probe(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    listed: &[vk::ExtensionProperties],
    queue_family: &vk::QueueFamilyProperties,
    gpl_already_enabled: bool,
) -> Metal4EnablePlan {
    let has_ext = |name: &CStr| {
        listed
            .iter()
            .any(|p| p.extension_name_as_c_str() == Ok(name))
    };

    let has_gpl = has_ext(ash::khr::pipeline_library::NAME)
        && has_ext(ash::ext::graphics_pipeline_library::NAME);
    let has_coop = has_ext(ash::khr::cooperative_matrix::NAME);
    let has_bf16 = has_ext(SHADER_BFLOAT16);
    let has_fp8 = has_ext(SHADER_FLOAT8);

    let mut gpl_feats = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
    let mut coop_feats = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut bf16_feats = ShaderBfloat16Features::default();
    let mut fp8_feats = ShaderFloat8Features::default();

    let mut feats2 = vk::PhysicalDeviceFeatures2::default();
    if has_gpl {
        feats2 = feats2.push_next(&mut gpl_feats);
    }
    if has_coop {
        feats2 = feats2.push_next(&mut coop_feats);
    }
    if has_bf16 {
        feats2 = feats2.push_next(&mut bf16_feats);
    }
    if has_fp8 {
        feats2 = feats2.push_next(&mut fp8_feats);
    }
    // SAFETY: caller contract; all chained structs match listed extensions.
    unsafe { instance.get_physical_device_features2(physical, &mut feats2) };
    let core_feats = feats2.features;

    let gpl_ok = has_gpl && gpl_feats.graphics_pipeline_library == vk::TRUE;
    let coop_ok = has_coop && coop_feats.cooperative_matrix == vk::TRUE;
    let bf16_type_ok = has_bf16 && bf16_feats.shader_bfloat16_type == vk::TRUE;
    let bf16_cm_ok =
        coop_ok && bf16_type_ok && bf16_feats.shader_bfloat16_cooperative_matrix == vk::TRUE;
    let fp8_type_ok = has_fp8 && fp8_feats.shader_float8 == vk::TRUE;
    let fp8_cm_ok =
        coop_ok && fp8_type_ok && fp8_feats.shader_float8_cooperative_matrix == vk::TRUE;

    let mut gpl_props = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
    let mut vk13_props = vk::PhysicalDeviceVulkan13Properties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut vk13_props);
    if gpl_ok {
        props2 = props2.push_next(&mut gpl_props);
    }
    // SAFETY: caller contract.
    unsafe { instance.get_physical_device_properties2(physical, &mut props2) };

    let wave32_native = vk13_props.min_subgroup_size <= 32 && vk13_props.max_subgroup_size >= 32;

    let mut extensions: Vec<&'static CStr> = Vec::new();
    let mut links: Vec<Box<dyn Link>> = Vec::new();
    let mut translator_enables = EnableSet::new();

    if gpl_ok && !gpl_already_enabled {
        extensions.push(ash::khr::pipeline_library::NAME);
        extensions.push(ash::ext::graphics_pipeline_library::NAME);
        links.push(Box::new(
            vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
                .graphics_pipeline_library(true),
        ));
    }

    let mut shapes = Vec::new();
    let mut fp16_16 = false;
    let mut bf16_16 = false;
    let mut fp8_16 = false;
    let mut int8_16 = false;

    if coop_ok {
        extensions.push(ash::khr::cooperative_matrix::NAME);
        links.push(Box::new(
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
                .cooperative_matrix(true)
                .cooperative_matrix_robust_buffer_access(
                    coop_feats.cooperative_matrix_robust_buffer_access == vk::TRUE,
                ),
        ));
        translator_enables
            .extensions
            .insert(VkExtension::KhrCooperativeMatrix);
        translator_enables
            .features
            .insert(VkFeature::CooperativeMatrix);

        let cm_inst = ash::khr::cooperative_matrix::Instance::new(entry, instance);
        // SAFETY: `VK_KHR_cooperative_matrix` is listed on `physical`.
        if let Ok(raw_shapes) =
            unsafe { cm_inst.get_physical_device_cooperative_matrix_properties(physical) }
        {
            for p in raw_shapes {
                if p.scope != vk::ScopeKHR::SUBGROUP {
                    continue;
                }
                let shape = CooperativeMatrixShape {
                    m: p.m_size,
                    n: p.n_size,
                    k: p.k_size,
                    a_type: p.a_type,
                    b_type: p.b_type,
                    c_type: p.c_type,
                    result_type: p.result_type,
                    saturating_accumulation: p.saturating_accumulation == vk::TRUE,
                };
                if shape.m == 16 && shape.n == 16 && shape.k == 16 {
                    if shape.a_type == vk::ComponentTypeKHR::FLOAT16
                        && shape.b_type == vk::ComponentTypeKHR::FLOAT16
                    {
                        fp16_16 = true;
                    }
                    // VK_COMPONENT_TYPE_BFLOAT16_KHR = 1000141000
                    if shape.a_type.as_raw() == 1_000_141_000
                        && shape.b_type.as_raw() == 1_000_141_000
                    {
                        bf16_16 = true;
                    }
                    // VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT = 1000491002, FLOAT8_E5M2_EXT = 1000491003
                    if matches!(shape.a_type.as_raw(), 1_000_491_002 | 1_000_491_003) {
                        fp8_16 = true;
                    }
                    if matches!(
                        shape.a_type,
                        vk::ComponentTypeKHR::SINT8 | vk::ComponentTypeKHR::UINT8
                    ) {
                        int8_16 = true;
                    }
                }
                shapes.push(shape);
            }
        }
    }

    if bf16_type_ok {
        extensions.push(SHADER_BFLOAT16);
        links.push(Box::new(ShaderBfloat16Features {
            shader_bfloat16_type: vk::TRUE,
            shader_bfloat16_dot_product: bf16_feats.shader_bfloat16_dot_product,
            shader_bfloat16_cooperative_matrix: vk::Bool32::from(bf16_cm_ok),
            ..Default::default()
        }));
        translator_enables
            .extensions
            .insert(VkExtension::KhrShaderBfloat16);
        translator_enables
            .features
            .insert(VkFeature::ShaderBFloat16Type);
        if bf16_cm_ok {
            translator_enables
                .features
                .insert(VkFeature::ShaderBFloat16CooperativeMatrix);
        }
    }

    if fp8_type_ok {
        extensions.push(SHADER_FLOAT8);
        links.push(Box::new(ShaderFloat8Features {
            shader_float8: vk::TRUE,
            shader_float8_cooperative_matrix: vk::Bool32::from(fp8_cm_ok),
            ..Default::default()
        }));
        translator_enables
            .extensions
            .insert(VkExtension::ExtShaderFloat8);
        translator_enables.features.insert(VkFeature::ShaderFloat8);
        if fp8_cm_ok {
            translator_enables
                .features
                .insert(VkFeature::ShaderFloat8CooperativeMatrix);
        }
    }

    let queue_sparse = queue_family
        .queue_flags
        .contains(vk::QueueFlags::SPARSE_BINDING);
    let sparse_binding = queue_sparse && core_feats.sparse_binding == vk::TRUE;
    let sparse = SparseCapabilities {
        sparse_binding,
        sparse_residency_buffer: sparse_binding && core_feats.sparse_residency_buffer == vk::TRUE,
        sparse_residency_image_2d: sparse_binding
            && core_feats.sparse_residency_image2_d == vk::TRUE,
        sparse_residency_image_3d: sparse_binding
            && core_feats.sparse_residency_image3_d == vk::TRUE,
    };

    Metal4EnablePlan {
        gpl: GplCapabilities {
            graphics_pipeline_library: gpl_ok,
            fast_linking: gpl_ok && gpl_props.graphics_pipeline_library_fast_linking == vk::TRUE,
            independent_interpolation: gpl_ok
                && gpl_props.graphics_pipeline_library_independent_interpolation_decoration
                    == vk::TRUE,
        },
        wmma: WmmaCapabilities {
            cooperative_matrix: coop_ok,
            bfloat16_type: bf16_type_ok,
            bfloat16_cooperative_matrix: bf16_cm_ok,
            float8_type: fp8_type_ok,
            float8_cooperative_matrix: fp8_cm_ok,
            wave32_native,
            fp16_16x16x16: fp16_16,
            bf16_16x16x16: bf16_16,
            fp8_16x16x16: fp8_16,
            int8_16x16x16: int8_16,
            shapes,
        },
        sparse,
        extensions,
        links,
        translator_enables,
    }
}

/// Device-owned Metal 4 runtime state.
pub(crate) struct Metal4State {
    pub(crate) gpl_caps: GplCapabilities,
    pub(crate) wmma_caps: WmmaCapabilities,
    pub(crate) sparse_caps: SparseCapabilities,
    pub(crate) gpl_cache: GplLibraryCache,
}

impl Metal4State {
    pub(crate) fn new(
        gpl_caps: GplCapabilities,
        wmma_caps: WmmaCapabilities,
        sparse_caps: SparseCapabilities,
    ) -> Self {
        Self {
            gpl_caps,
            wmma_caps,
            sparse_caps,
            gpl_cache: GplLibraryCache::new(512),
        }
    }
}

// ============================================================================
// 1. MTL4CommandQueue / Allocator / CommandBuffer + Suspending/Resuming
// ============================================================================

/// Dynamic rendering pass-chain flags for Metal 4 multi-command-buffer render passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PassChainFlag {
    /// Standalone render pass (neither suspending nor resuming).
    #[default]
    None,
    /// Suspends the render pass at the end of this command buffer (`VK_RENDERING_SUSPENDING_BIT`).
    Suspending,
    /// Resumes a previously suspended render pass (`VK_RENDERING_RESUMING_BIT`).
    Resuming,
    /// Both resumes from a prior command buffer and suspends for a subsequent command buffer.
    SuspendingAndResuming,
}

impl PassChainFlag {
    /// Converts to Vulkan 1.3 dynamic rendering flags.
    pub const fn vk_rendering_flags(self) -> vk::RenderingFlags {
        match self {
            Self::None => vk::RenderingFlags::empty(),
            Self::Suspending => vk::RenderingFlags::SUSPENDING,
            Self::Resuming => vk::RenderingFlags::RESUMING,
            Self::SuspendingAndResuming => vk::RenderingFlags::from_raw(
                vk::RenderingFlags::SUSPENDING.as_raw() | vk::RenderingFlags::RESUMING.as_raw(),
            ),
        }
    }
}

/// One pass-chain segment lowered from an `MTL4CommandBuffer` render encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassChainSegment {
    /// Command buffer ordinal in the submission batch.
    pub cb_index: u32,
    /// Pass chain flag lowered to `VkRenderingInfo::flags`.
    pub flag: PassChainFlag,
}

/// Validates and lowers a sequence of Metal 4 `Suspending`/`Resuming` pass-chain segments into
/// Vulkan `VkRenderingFlags`. Rejects unbalanced chains (e.g., `Resuming` without a prior
/// `Suspending`, or an unclosed `Suspending` at the end of a commit batch).
pub fn lower_pass_chain(segments: &[PassChainFlag]) -> Result<Vec<vk::RenderingFlags>, Error> {
    let mut out = Vec::with_capacity(segments.len());
    let mut suspended = false;
    for &seg in segments {
        let resumes = matches!(
            seg,
            PassChainFlag::Resuming | PassChainFlag::SuspendingAndResuming
        );
        let suspends = matches!(
            seg,
            PassChainFlag::Suspending | PassChainFlag::SuspendingAndResuming
        );
        if resumes != suspended {
            return Err(Error::Refused(Refusal::EncoderOpen));
        }
        out.push(seg.vk_rendering_flags());
        suspended = suspends;
    }
    if suspended {
        return Err(Error::Refused(Refusal::EncoderOpen));
    }
    Ok(out)
}

/// `MTL4CommandAllocator`: reusable recording budget for Metal 4 command buffers.
#[derive(Clone)]
pub struct Mtl4CommandAllocator {
    device: Device,
    allocated_bytes: Arc<AtomicU64>,
    generation: Arc<AtomicU64>,
}

impl Mtl4CommandAllocator {
    /// Creates a new Metal 4 command allocator on `device`.
    pub fn new(device: &Device) -> Result<Self, Error> {
        if device.core().closed() {
            return Err(Error::Quiesced);
        }
        Ok(Self {
            device: device.clone(),
            allocated_bytes: Arc::new(AtomicU64::new(0)),
            generation: Arc::new(AtomicU64::new(1)),
        })
    }

    /// `allocatedSize`: approximate bytes recorded since the last [`reset`](Self::reset).
    pub fn allocated_size(&self) -> u64 {
        self.allocated_bytes.load(Ordering::Relaxed)
    }

    /// `reset`: recycles recording space and advances the allocator generation.
    pub fn reset(&self) {
        self.allocated_bytes.store(0, Ordering::Relaxed);
        self.generation.fetch_add(1, Ordering::AcqRel);
    }

    /// Allocator generation counter.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Owning device.
    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// `MTL4CommandBuffer`: explicit begin/end recording lifecycle with `Suspending`/`Resuming`
/// pass-chain tracking.
pub struct Mtl4CommandBuffer {
    device: Device,
    allocator_gen: u64,
    active: bool,
    pass_chain: Vec<PassChainFlag>,
    inner: Option<CommandBuffer>,
}

impl Mtl4CommandBuffer {
    /// Creates a Metal 4 command buffer in the idle (unbegun) state.
    pub fn new(device: &Device) -> Result<Self, Error> {
        if device.core().closed() {
            return Err(Error::Quiesced);
        }
        Ok(Self {
            device: device.clone(),
            allocator_gen: 0,
            active: false,
            pass_chain: Vec::new(),
            inner: None,
        })
    }

    /// `beginCommandBufferWithAllocator:`: attaches `allocator` and opens recording.
    pub fn begin(
        &mut self,
        queue: &CommandQueue,
        allocator: &Mtl4CommandAllocator,
    ) -> Result<(), Error> {
        if self.active {
            return Err(Error::Refused(Refusal::EncoderOpen));
        }
        if !Arc::ptr_eq(self.device.core(), allocator.device.core()) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let cb = queue.command_buffer()?;
        self.allocator_gen = allocator.generation();
        self.pass_chain.clear();
        self.inner = Some(cb);
        self.active = true;
        allocator
            .allocated_bytes
            .fetch_add(4096, Ordering::Relaxed);
        Ok(())
    }

    /// Records a render pass chain segment flag for multi-CB Suspending/Resuming lowering.
    pub fn record_pass_chain(&mut self, flag: PassChainFlag) -> Result<(), Error> {
        if !self.active {
            return Err(Error::Refused(Refusal::Committed));
        }
        self.pass_chain.push(flag);
        Ok(())
    }

    /// Returns the pass-chain flags recorded on this command buffer.
    pub fn pass_chain(&self) -> &[PassChainFlag] {
        &self.pass_chain
    }

    /// Returns the underlying Metal runtime command buffer while recording.
    pub fn command_buffer(&self) -> Option<&CommandBuffer> {
        self.inner.as_ref()
    }

    /// `endCommandBuffer`: closes recording so the command buffer may be committed to an
    /// [`Mtl4CommandQueue`].
    pub fn end(&mut self) -> Result<(), Error> {
        if !self.active {
            return Err(Error::Refused(Refusal::Committed));
        }
        self.active = false;
        Ok(())
    }
}

/// Placement-sparse buffer page mapping operation for `MTL4CommandQueue::update_buffer_mappings`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseBufferMapping {
    /// Target sparse `VkBuffer`.
    pub buffer: vk::Buffer,
    /// Byte offset inside the sparse buffer.
    pub resource_offset: u64,
    /// Size in bytes to map or unmap.
    pub size: u64,
    /// Backing `VkDeviceMemory` (`vk::DeviceMemory::null()` to unmap).
    pub memory: vk::DeviceMemory,
    /// Byte offset inside `memory`.
    pub memory_offset: u64,
}

/// Placement-sparse texture tile mapping operation for `MTL4CommandQueue::update_texture_mappings`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseTextureTileMapping {
    /// Target sparse `VkImage`.
    pub image: vk::Image,
    /// Subresource mip level.
    pub mip_level: u32,
    /// Subresource array layer.
    pub array_layer: u32,
    /// Texel offset `[x, y, z]`.
    pub offset: [i32; 3],
    /// Texel extent `[w, h, d]`.
    pub extent: [u32; 3],
    /// Backing `VkDeviceMemory` (`vk::DeviceMemory::null()` to unmap).
    pub memory: vk::DeviceMemory,
    /// Byte offset inside `memory`.
    pub memory_offset: u64,
}

/// `MTL4CommandQueue`: batch-submitting Metal 4 command queue with pass-chain validation and
/// placement-sparse `vkQueueBindSparse` support.
#[derive(Clone)]
pub struct Mtl4CommandQueue {
    device: Device,
    inner: CommandQueue,
}

impl Mtl4CommandQueue {
    /// Creates an `MTL4CommandQueue` on `device`.
    pub fn new(device: &Device, max_command_buffers: u32) -> Result<Self, Error> {
        let inner = device.new_command_queue(max_command_buffers.max(1))?;
        Ok(Self {
            device: device.clone(),
            inner,
        })
    }

    /// Underlying runtime command queue.
    pub fn inner(&self) -> &CommandQueue {
        &self.inner
    }

    /// `commit:count:`: validates Suspending/Resuming pass chains across the batch and commits
    /// every command buffer in order.
    pub fn commit_batch(&self, buffers: &mut [Mtl4CommandBuffer]) -> Result<(), Error> {
        let mut all_flags = Vec::new();
        for cb in buffers.iter() {
            if cb.active {
                return Err(Error::Refused(Refusal::EncoderOpen));
            }
            all_flags.extend_from_slice(&cb.pass_chain);
        }
        let _lowered = lower_pass_chain(&all_flags)?;
        for cb in buffers.iter_mut() {
            if let Some(raw_cb) = cb.inner.take() {
                raw_cb.commit()?;
            }
        }
        Ok(())
    }

    /// Executes placement-sparse buffer mappings via `vkQueueBindSparse` on the runtime queue,
    /// failing closed when the device lacks `sparseBinding` / `sparseResidencyBuffer`.
    ///
    /// # Safety
    ///
    /// Every `VkBuffer` and `VkDeviceMemory` handle in `mappings` belongs to this device and
    /// respects the buffer's sparse memory alignment requirements.
    pub unsafe fn update_buffer_mappings(
        &self,
        mappings: &[SparseBufferMapping],
    ) -> Result<(), Error> {
        let core = self.device.core();
        if !core.metal4.sparse_caps.sparse_binding
            || !core.metal4.sparse_caps.sparse_residency_buffer
        {
            return Err(Error::Vulkan {
                call: "vkQueueBindSparse(Buffer)",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        }
        if mappings.is_empty() {
            return Ok(());
        }
        let mut raw_binds: Vec<vk::SparseMemoryBind> = Vec::with_capacity(mappings.len());
        for m in mappings {
            raw_binds.push(vk::SparseMemoryBind {
                resource_offset: m.resource_offset,
                size: m.size,
                memory: m.memory,
                memory_offset: m.memory_offset,
                flags: vk::SparseMemoryBindFlags::empty(),
            });
        }
        let buf_binds: Vec<vk::SparseBufferMemoryBindInfo<'_>> = mappings
            .iter()
            .enumerate()
            .map(|(i, m)| {
                vk::SparseBufferMemoryBindInfo::default()
                    .buffer(m.buffer)
                    .binds(std::slice::from_ref(&raw_binds[i]))
            })
            .collect();
        let bind_info = vk::BindSparseInfo::default().buffer_binds(&buf_binds);
        let queue = lock(&core.queue);
        // SAFETY: runtime queue is externally synchronized by its lock; caller validates handles.
        unsafe {
            core.device
                .queue_bind_sparse(*queue, std::slice::from_ref(&bind_info), vk::Fence::null())
        }
        .map_err(Error::vulkan("vkQueueBindSparse"))
    }

    /// Executes placement-sparse texture tile mappings via `vkQueueBindSparse` on the runtime
    /// queue, failing closed when the device lacks `sparseBinding` / `sparseResidencyImage2D`.
    ///
    /// # Safety
    ///
    /// Every `VkImage` and `VkDeviceMemory` handle in `mappings` belongs to this device and
    /// respects the image's sparse tile granularity.
    pub unsafe fn update_texture_mappings(
        &self,
        mappings: &[SparseTextureTileMapping],
    ) -> Result<(), Error> {
        let core = self.device.core();
        if !core.metal4.sparse_caps.sparse_binding
            || !core.metal4.sparse_caps.sparse_residency_image_2d
        {
            return Err(Error::Vulkan {
                call: "vkQueueBindSparse(Image)",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        }
        if mappings.is_empty() {
            return Ok(());
        }
        let mut raw_binds: Vec<vk::SparseImageMemoryBind> = Vec::with_capacity(mappings.len());
        for m in mappings {
            raw_binds.push(vk::SparseImageMemoryBind {
                subresource: vk::ImageSubresource {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: m.mip_level,
                    array_layer: m.array_layer,
                },
                offset: vk::Offset3D {
                    x: m.offset[0],
                    y: m.offset[1],
                    z: m.offset[2],
                },
                extent: vk::Extent3D {
                    width: m.extent[0],
                    height: m.extent[1],
                    depth: m.extent[2],
                },
                memory: m.memory,
                memory_offset: m.memory_offset,
                flags: vk::SparseMemoryBindFlags::empty(),
            });
        }
        let img_binds: Vec<vk::SparseImageMemoryBindInfo<'_>> = mappings
            .iter()
            .enumerate()
            .map(|(i, m)| {
                vk::SparseImageMemoryBindInfo::default()
                    .image(m.image)
                    .binds(std::slice::from_ref(&raw_binds[i]))
            })
            .collect();
        let bind_info = vk::BindSparseInfo::default().image_binds(&img_binds);
        let queue = lock(&core.queue);
        // SAFETY: runtime queue is externally synchronized by its lock; caller validates handles.
        unsafe {
            core.device
                .queue_bind_sparse(*queue, std::slice::from_ref(&bind_info), vk::Fence::null())
        }
        .map_err(Error::vulkan("vkQueueBindSparse"))
    }
}

// ============================================================================
// 2. Real VK_EXT_graphics_pipeline_library (GPL) Cache + MTL4Compiler
// ============================================================================

/// The four composable parts of a Vulkan Graphics Pipeline Library (`VK_EXT_graphics_pipeline_library`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GplPartKind {
    /// `VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT`.
    VertexInputInterface,
    /// `VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT`.
    PreRasterizationShaders,
    /// `VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT`.
    FragmentShader,
    /// `VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT`.
    FragmentOutputInterface,
}

impl GplPartKind {
    /// Vulkan `VkGraphicsPipelineLibraryFlagsEXT` bit for this part.
    pub const fn vk_flag(self) -> vk::GraphicsPipelineLibraryFlagsEXT {
        match self {
            Self::VertexInputInterface => {
                vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE
            }
            Self::PreRasterizationShaders => {
                vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS
            }
            Self::FragmentShader => vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER,
            Self::FragmentOutputInterface => {
                vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE
            }
        }
    }
}

/// Content-addressed key for one cached GPL pipeline library part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GplPartKey {
    /// Which of the 4 GPL pipeline parts this entry represents.
    pub kind: GplPartKind,
    /// SHA-256 content hash of the state/SPIR-V for this part.
    pub hash: [u8; 32],
}

/// Bounded LRU cache of `VkPipeline` graphics pipeline library parts.
pub struct GplLibraryCache {
    cap: usize,
    inner: Mutex<GplCacheInner>,
    hits: AtomicU64,
    misses: AtomicU64,
}

struct GplCacheInner {
    map: HashMap<GplPartKey, vk::Pipeline>,
    order: VecDeque<GplPartKey>,
}

impl GplLibraryCache {
    /// Creates a bounded GPL library cache holding at most `cap` parts.
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            inner: Mutex::new(GplCacheInner {
                map: HashMap::new(),
                order: VecDeque::new(),
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Looks up a cached GPL part, promoting it to MRU.
    pub fn get(&self, key: &GplPartKey) -> Option<vk::Pipeline> {
        let mut inner = lock(&self.inner);
        if let Some(&pipe) = inner.map.get(key) {
            if let Some(pos) = inner.order.iter().position(|k| k == key) {
                inner.order.remove(pos);
                inner.order.push_back(*key);
            }
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Some(pipe);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Inserts a compiled GPL part, returning any evicted `VkPipeline` for deferred destruction.
    pub fn insert(&self, key: GplPartKey, pipeline: vk::Pipeline) -> Option<vk::Pipeline> {
        let mut inner = lock(&self.inner);
        if let Some(prev) = inner.map.insert(key, pipeline) {
            return Some(prev);
        }
        inner.order.push_back(key);
        if inner.map.len() > self.cap {
            if let Some(oldest) = inner.order.pop_front() {
                return inner.map.remove(&oldest);
            }
        }
        None
    }

    /// Drains all cached `VkPipeline` handles (called during device teardown).
    pub fn drain_all(&self) -> Vec<vk::Pipeline> {
        let mut inner = lock(&self.inner);
        inner.order.clear();
        inner.map.drain().map(|(_, p)| p).collect()
    }

    /// Number of cached GPL parts.
    pub fn len(&self) -> usize {
        lock(&self.inner).map.len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Cache hit count.
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Cache miss count.
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }
}

/// Function linking mode for `MTL4Compiler`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Mtl4LinkMode {
    /// Static linking into one SPIR-V module.
    #[default]
    Static,
    /// Dynamic linking through visible-function tables / binary functions.
    Dynamic,
    /// Function stitching graph lowering (`MTL4StitchedFunctionDescriptor`).
    Stitched,
}

/// One node in a Metal 4 stitched function graph (`MTLFunctionStitchingGraph`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StitchedFunctionNode {
    /// Referenced function name in the source library.
    pub function_name: String,
    /// Indices of input nodes feeding this node.
    pub input_indices: Vec<u32>,
    /// Control-dependency node indices.
    pub control_dependencies: Vec<u32>,
}

/// Stitched function graph descriptor (`MTL4StitchedFunctionDescriptor`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StitchedFunctionGraph {
    /// Exported stitched function name.
    pub output_name: String,
    /// Ordered graph nodes (last node produces the stitched return value).
    pub nodes: Vec<StitchedFunctionNode>,
}

impl StitchedFunctionGraph {
    /// Validates acyclicity and index bounds of the stitched function graph.
    pub fn validate(&self) -> Result<(), Error> {
        if self.output_name.is_empty() || self.nodes.is_empty() {
            return Err(Error::Refused(Refusal::NoPipeline));
        }
        let n = self.nodes.len() as u32;
        for (idx, node) in self.nodes.iter().enumerate() {
            if node.function_name.is_empty() {
                return Err(Error::Refused(Refusal::NoPipeline));
            }
            for &dep in node
                .input_indices
                .iter()
                .chain(node.control_dependencies.iter())
            {
                if dep >= idx as u32 || dep >= n {
                    return Err(Error::Refused(Refusal::NoPipeline));
                }
            }
        }
        Ok(())
    }
}

/// `MTL4BinaryFunction`: compiled binary function metadata tracked by [`Mtl4Compiler`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mtl4BinaryFunction {
    /// Function entry name.
    pub name: String,
    /// Linking mode used to produce this binary function.
    pub link_mode: Mtl4LinkMode,
    /// Content hash (SHA-256) of the compiled SPIR-V payload.
    pub content_hash: [u8; 32],
    /// Compiled SPIR-V words.
    pub spirv: Vec<u32>,
}

/// `MTL4Compiler`: coordinates GPL pipeline library creation/fast-linking, stitched/static/dynamic
/// linking, and `"GRBA"` v2 archive serialization.
#[derive(Clone)]
pub struct Mtl4Compiler {
    device: Device,
    label: String,
}

impl Mtl4Compiler {
    /// Creates an `MTL4Compiler` bound to `device`.
    pub fn new(device: &Device, label: impl Into<String>) -> Result<Self, Error> {
        if device.core().closed() {
            return Err(Error::Quiesced);
        }
        Ok(Self {
            device: device.clone(),
            label: label.into(),
        })
    }

    /// Compiler label.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Whether real `VK_EXT_graphics_pipeline_library` specialization is active on this device.
    pub fn supports_gpl(&self) -> bool {
        self.device.core().metal4.gpl_caps.graphics_pipeline_library
    }

    /// Links 2..=4 GPL `VkPipeline` library parts into an executable graphics `VkPipeline` using
    /// `VkPipelineLibraryCreateInfoKHR` (+ `LINK_TIME_OPTIMIZATION_BIT_EXT` when `optimize` is
    /// true). Fails closed when the device lacks `VK_EXT_graphics_pipeline_library`.
    ///
    /// # Safety
    ///
    /// Every handle in `libraries` must be a valid graphics pipeline library created on this
    /// device with disjoint `VkGraphicsPipelineLibraryFlagsEXT` covering a complete graphics
    /// pipeline.
    pub unsafe fn link_gpl_libraries(
        &self,
        libraries: &[vk::Pipeline],
        optimize: bool,
    ) -> Result<vk::Pipeline, Error> {
        let core = self.device.core();
        if !core.metal4.gpl_caps.graphics_pipeline_library {
            return Err(Error::Vulkan {
                call: "vkCreateGraphicsPipelines(GPL)",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        }
        if libraries.is_empty() {
            return Err(Error::Refused(Refusal::NoPipeline));
        }
        let mut lib_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(libraries);
        let mut flags = vk::PipelineCreateFlags::empty();
        if optimize {
            flags |= vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT;
        }
        let create_info = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .layout(core.layout)
            .push_next(&mut lib_info);
        let creation = crate::cache::creation(core);
        let cache = creation.handle();
        // SAFETY: `libraries` are valid GPL libraries on `core.device` per caller contract.
        let mut pipes = unsafe {
            core.device
                .create_graphics_pipelines(cache, std::slice::from_ref(&create_info), None)
        }
        .map_err(|(_, res)| Error::Vulkan {
            call: "vkCreateGraphicsPipelines(GPLLink)",
            result: res,
        })?;
        let pipe = pipes.pop().ok_or(Error::Vulkan {
            call: "vkCreateGraphicsPipelines(GPLLink)",
            result: vk::Result::ERROR_UNKNOWN,
        })?;
        core.counters.rise(Gauge::Pipelines);
        Ok(pipe)
    }

    /// Creates and caches a GPL fragment-output-interface library part for a given attachment
    /// format & blend layout, returning the cached `VkPipeline` handle.
    pub fn get_or_create_gpl_fragment_output(
        &self,
        color_formats: &[vk::Format],
        depth_format: vk::Format,
        stencil_format: vk::Format,
        rasterization_samples: u32,
        blend_attachments: &[vk::PipelineColorBlendAttachmentState],
    ) -> Result<vk::Pipeline, Error> {
        let core = self.device.core();
        if !core.metal4.gpl_caps.graphics_pipeline_library {
            return Err(Error::Vulkan {
                call: "vkCreateGraphicsPipelines(GPLPart)",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        }
        let mut hasher = Sha256::new();
        hasher.update(b"gpl-frag-out-v1");
        hasher.update((color_formats.len() as u32).to_le_bytes());
        for &fmt in color_formats {
            hasher.update(fmt.as_raw().to_le_bytes());
        }
        hasher.update(depth_format.as_raw().to_le_bytes());
        hasher.update(stencil_format.as_raw().to_le_bytes());
        hasher.update(rasterization_samples.to_le_bytes());
        for b in blend_attachments {
            hasher.update(b.blend_enable.to_le_bytes());
            hasher.update(b.src_color_blend_factor.as_raw().to_le_bytes());
            hasher.update(b.dst_color_blend_factor.as_raw().to_le_bytes());
            hasher.update(b.color_blend_op.as_raw().to_le_bytes());
            hasher.update(b.src_alpha_blend_factor.as_raw().to_le_bytes());
            hasher.update(b.dst_alpha_blend_factor.as_raw().to_le_bytes());
            hasher.update(b.alpha_blend_op.as_raw().to_le_bytes());
            hasher.update(b.color_write_mask.as_raw().to_le_bytes());
        }
        let key = GplPartKey {
            kind: GplPartKind::FragmentOutputInterface,
            hash: hasher.finalize().into(),
        };
        if let Some(existing) = core.metal4.gpl_cache.get(&key) {
            return Ok(existing);
        }

        let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(GplPartKind::FragmentOutputInterface.vk_flag());
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(color_formats)
            .depth_attachment_format(depth_format)
            .stencil_attachment_format(stencil_format);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::from_raw(rasterization_samples.max(1)));
        let blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(blend_attachments);
        let create_info = vk::GraphicsPipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::LIBRARY_KHR)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .layout(core.layout)
            .push_next(&mut gpl_info)
            .push_next(&mut rendering);
        let creation = crate::cache::creation(core);
        let cache = creation.handle();
        // SAFETY: `VK_EXT_graphics_pipeline_library` is enabled; all structs live across the call.
        let mut pipes = unsafe {
            core.device
                .create_graphics_pipelines(cache, std::slice::from_ref(&create_info), None)
        }
        .map_err(|(_, res)| Error::Vulkan {
            call: "vkCreateGraphicsPipelines(GPLFragOut)",
            result: res,
        })?;
        let pipe = pipes.pop().ok_or(Error::Vulkan {
            call: "vkCreateGraphicsPipelines(GPLFragOut)",
            result: vk::Result::ERROR_UNKNOWN,
        })?;
        core.counters.rise(Gauge::Pipelines);
        if let Some(evicted) = core.metal4.gpl_cache.insert(key, pipe) {
            core.reaper.give(Job::Free(Free::Pipeline(evicted)));
        }
        Ok(pipe)
    }
}

// ============================================================================
// 3. "GRBA" v2 Binary Archive & Pipeline Data Set Serializer
// ============================================================================

/// Magic bytes of Garnet Binary Archive (`"GRBA"`).
pub const GRBA_MAGIC: [u8; 4] = *b"GRBA";
/// Current GRBA format version (v2: Metal 4 + GPL + pipeline cache support).
pub const GRBA_VERSION: u32 = 2;

/// Entry kind stored inside a `"GRBA"` v2 archive.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GrbaEntryKind {
    /// Compiled compute pipeline artifact.
    ComputePipeline = 1,
    /// Compiled render pipeline artifact.
    RenderPipeline = 2,
    /// Compiled mesh/object pipeline artifact.
    MeshPipeline = 3,
    /// Metal 4 binary function (`MTL4BinaryFunction`).
    BinaryFunction = 4,
    /// Graphics pipeline library part (`VK_EXT_graphics_pipeline_library`).
    GplPart = 5,
    /// Driver `VkPipelineCache` binary blob.
    PipelineCacheBlob = 6,
}

impl GrbaEntryKind {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::ComputePipeline),
            2 => Some(Self::RenderPipeline),
            3 => Some(Self::MeshPipeline),
            4 => Some(Self::BinaryFunction),
            5 => Some(Self::GplPart),
            6 => Some(Self::PipelineCacheBlob),
            _ => None,
        }
    }
}

/// One content-addressed entry in a `"GRBA"` v2 archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrbaEntry {
    /// Entry classification.
    pub kind: GrbaEntryKind,
    /// SHA-256 content/descriptor key.
    pub key: [u8; 32],
    /// Raw payload bytes (SPIR-V, serialized artifact, or pipeline cache blob).
    pub payload: Vec<u8>,
}

/// `"GRBA"` v2 binary archive (`MTLBinaryArchive` / `MTL4Archive`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GrbaArchive {
    entries: Vec<GrbaEntry>,
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

impl GrbaArchive {
    /// Creates an empty `"GRBA"` v2 archive.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces an entry keyed by `(kind, key)`.
    pub fn insert(&mut self, entry: GrbaEntry) {
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.kind == entry.kind && e.key == entry.key)
        {
            existing.payload = entry.payload;
        } else {
            self.entries.push(entry);
        }
    }

    /// Looks up an entry by `(kind, key)`.
    pub fn get(&self, kind: GrbaEntryKind, key: &[u8; 32]) -> Option<&[u8]> {
        self.entries
            .iter()
            .find(|e| e.kind == kind && &e.key == key)
            .map(|e| e.payload.as_slice())
    }

    /// Merges all entries from `other` into `self`.
    pub fn merge(&mut self, other: &GrbaArchive) {
        for entry in &other.entries {
            self.insert(entry.clone());
        }
    }

    /// Number of entries in this archive.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the archive contains no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Encodes the archive into `"GRBA"` v2 wire format with an IEEE CRC32 integrity trailer.
    ///
    /// Layout:
    /// - `[0..4]`: `"GRBA"` magic
    /// - `[4..8]`: `version` (`2u32` LE)
    /// - `[8..12]`: `entry_count` (`u32` LE)
    /// - `[12..16]`: `flags` (`0u32` LE)
    /// - Repeated `entry_count` times: `kind: u32`, `payload_len: u32`, `key: [u8; 32]`, `payload`
    /// - Final 4 bytes: IEEE CRC32 over all preceding bytes.
    pub fn encode(&self) -> Vec<u8> {
        let body_size: usize = 16
            + self
                .entries
                .iter()
                .map(|e| 4 + 4 + 32 + e.payload.len())
                .sum::<usize>();
        let mut buf = Vec::with_capacity(body_size + 4);
        buf.extend_from_slice(&GRBA_MAGIC);
        buf.extend_from_slice(&GRBA_VERSION.to_le_bytes());
        buf.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        for entry in &self.entries {
            buf.extend_from_slice(&(entry.kind as u32).to_le_bytes());
            buf.extend_from_slice(&(entry.payload.len() as u32).to_le_bytes());
            buf.extend_from_slice(&entry.key);
            buf.extend_from_slice(&entry.payload);
        }
        let crc = crc32_ieee(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf
    }

    /// Decodes and verifies a `"GRBA"` v2 archive from bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < 20 {
            return Err(Error::Refused(Refusal::NoPipeline));
        }
        if bytes[0..4] != GRBA_MAGIC {
            return Err(Error::Refused(Refusal::NoPipeline));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != GRBA_VERSION {
            return Err(Error::Refused(Refusal::NoPipeline));
        }
        let expected_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
        let actual_crc = crc32_ieee(&bytes[..bytes.len() - 4]);
        if expected_crc != actual_crc {
            return Err(Error::Refused(Refusal::NoPipeline));
        }
        let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let data = &bytes[..bytes.len() - 4];
        let mut at = 16usize;
        let mut archive = Self::new();
        for _ in 0..count {
            if at + 40 > data.len() {
                return Err(Error::Refused(Refusal::NoPipeline));
            }
            let kind_raw = u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
            let Some(kind) = GrbaEntryKind::from_u32(kind_raw) else {
                return Err(Error::Refused(Refusal::NoPipeline));
            };
            let len = u32::from_le_bytes(data[at + 4..at + 8].try_into().unwrap()) as usize;
            let mut key = [0u8; 32];
            key.copy_from_slice(&data[at + 8..at + 40]);
            at += 40;
            if at + len > data.len() {
                return Err(Error::Refused(Refusal::NoPipeline));
            }
            let payload = data[at..at + len].to_vec();
            at += len;
            archive.insert(GrbaEntry { kind, key, payload });
        }
        if at != data.len() {
            return Err(Error::Refused(Refusal::NoPipeline));
        }
        Ok(archive)
    }

    /// Atomically writes the encoded `"GRBA"` v2 archive to `path` via temp file + rename.
    pub fn write_atomic(&self, path: &Path) -> std::io::Result<()> {
        let encoded = self.encode();
        let tmp = path.with_extension("grba.tmp");
        let mut f = fs::File::create(&tmp)?;
        f.write_all(&encoded)?;
        let _ = f.sync_all();
        drop(f);
        fs::rename(&tmp, path)
    }

    /// Reads and verifies a `"GRBA"` v2 archive from `path`.
    pub fn read_file(path: &Path) -> Result<Self, Error> {
        let bytes = fs::read(path).map_err(Error::Fd)?;
        Self::decode(&bytes)
    }
}

/// `MTL4PipelineDataSetSerializer`: records compiled pipelines and binary functions into a
/// `"GRBA"` v2 archive or pipeline script manifest.
#[derive(Clone, Default)]
pub struct Mtl4PipelineDataSetSerializer {
    archive: Arc<Mutex<GrbaArchive>>,
}

impl Mtl4PipelineDataSetSerializer {
    /// Creates an empty dataset serializer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a pipeline or binary function entry into the dataset.
    pub fn record_entry(&self, kind: GrbaEntryKind, key: [u8; 32], payload: Vec<u8>) {
        lock(&self.archive).insert(GrbaEntry { kind, key, payload });
    }

    /// Serializes the recorded dataset into a `"GRBA"` v2 byte buffer.
    pub fn serialize_archive(&self) -> Vec<u8> {
        lock(&self.archive).encode()
    }

    /// Atomically flushes the `"GRBA"` v2 archive to `path`.
    pub fn flush_to_path(&self, path: &Path) -> std::io::Result<()> {
        lock(&self.archive).write_atomic(path)
    }

    /// Number of recorded dataset entries.
    pub fn entry_count(&self) -> usize {
        lock(&self.archive).len()
    }
}

// ============================================================================
// 4. MTLTensor (1-16D incl. Int4/UInt4, strided spans, copy_from_tensor, Private indirect)
// ============================================================================

/// Maximum rank of a Metal 4 `MTLTensor` (`MTL_TENSOR_MAX_RANK = 16`).
pub const MAX_TENSOR_RANK: usize = 16;

/// `MTLTensorDataType` including sub-byte `Int4` / `UInt4` and 8-bit / 16-bit ML formats.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorDataType {
    /// 32-bit IEEE float.
    Float32 = 3,
    /// 16-bit IEEE half float.
    Float16 = 16,
    /// 16-bit bfloat16.
    BFloat16 = 121,
    /// Signed 8-bit integer.
    Int8 = 45,
    /// Unsigned 8-bit integer.
    UInt8 = 49,
    /// Signed 16-bit integer.
    Int16 = 37,
    /// Unsigned 16-bit integer.
    UInt16 = 41,
    /// Signed 32-bit integer.
    Int32 = 29,
    /// Unsigned 32-bit integer.
    UInt32 = 33,
    /// Signed 64-bit integer.
    Int64 = 123,
    /// Unsigned 64-bit integer.
    UInt64 = 124,
    /// Signed 4-bit packed integer (2 elements per byte).
    Int4 = 125,
    /// Unsigned 4-bit packed integer (2 elements per byte).
    UInt4 = 126,
    /// 8-bit float E4M3.
    Float8E4M3 = 127,
    /// 8-bit float E5M2.
    Float8E5M2 = 128,
}

impl TensorDataType {
    /// Bit width of one element (4 for `Int4`/`UInt4`).
    pub const fn bit_width(self) -> u64 {
        match self {
            Self::Int4 | Self::UInt4 => 4,
            Self::Int8 | Self::UInt8 | Self::Float8E4M3 | Self::Float8E5M2 => 8,
            Self::Float16 | Self::BFloat16 | Self::Int16 | Self::UInt16 => 16,
            Self::Float32 | Self::Int32 | Self::UInt32 => 32,
            Self::Int64 | Self::UInt64 => 64,
        }
    }

    /// Whether this data type is sub-byte packed (`Int4`/`UInt4`).
    pub const fn is_sub_byte(self) -> bool {
        self.bit_width() < 8
    }

    /// Converts from raw Metal `MTLTensorDataType` integer.
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            3 => Some(Self::Float32),
            16 => Some(Self::Float16),
            29 => Some(Self::Int32),
            33 => Some(Self::UInt32),
            37 => Some(Self::Int16),
            41 => Some(Self::UInt16),
            45 => Some(Self::Int8),
            49 => Some(Self::UInt8),
            121 => Some(Self::BFloat16),
            123 => Some(Self::Int64),
            124 => Some(Self::UInt64),
            125 => Some(Self::Int4),
            126 => Some(Self::UInt4),
            127 => Some(Self::Float8E4M3),
            128 => Some(Self::Float8E5M2),
            _ => None,
        }
    }
}

/// `MTLTensorDescriptor` supporting 1 to 16 dimensions and packed or strided spans.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDescriptor {
    /// Element data type.
    pub data_type: TensorDataType,
    /// Extents per dimension (`1..=16`, dimension 0 is fastest-varying in Metal).
    pub extents: Vec<u64>,
    /// Optional element strides per dimension (`None` computes tightly packed strides).
    pub strides: Option<Vec<u64>>,
}

/// Validated tensor memory layout: resolved extents, element strides, and total byte span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorLayout {
    /// Element data type.
    pub data_type: TensorDataType,
    /// Extents (`1..=16`).
    pub extents: Vec<u64>,
    /// Resolved element strides (`1..=16`).
    pub strides: Vec<u64>,
    /// Total element span required in backing storage.
    pub element_span: u64,
    /// Total bytes required in backing storage (rounded up to whole bytes for `Int4`/`UInt4`).
    pub byte_size: u64,
    /// Whether the tensor is tightly packed (contiguous).
    pub is_contiguous: bool,
}

impl TensorDescriptor {
    /// Validates rank, extents, strides, and computes the overflow-checked [`TensorLayout`].
    pub fn validate(&self) -> Result<TensorLayout, Error> {
        let rank = self.extents.len();
        if rank == 0 || rank > MAX_TENSOR_RANK {
            return Err(Error::Refused(Refusal::EmptyBuffer));
        }
        if self.extents.iter().any(|&e| e == 0) {
            return Err(Error::Refused(Refusal::EmptyBuffer));
        }

        let mut packed_strides = Vec::with_capacity(rank);
        let mut acc = 1u64;
        for &ext in &self.extents {
            packed_strides.push(acc);
            acc = acc
                .checked_mul(ext)
                .ok_or(Error::Refused(Refusal::BufferTooLong {
                    length: u64::MAX,
                    max: crate::MAX_BUFFER_LENGTH,
                }))?;
        }

        let strides = match &self.strides {
            None => packed_strides.clone(),
            Some(s) => {
                if s.len() != rank {
                    return Err(Error::Refused(Refusal::EmptyBuffer));
                }
                if self.data_type.is_sub_byte() && s[0] != 1 {
                    return Err(Error::Refused(Refusal::BufferOffsetAlignment {
                        index: 0,
                        offset: s[0],
                        alignment: 1,
                    }));
                }
                for (i, &stride) in s.iter().enumerate() {
                    if self.extents[i] > 1 && stride == 0 {
                        return Err(Error::Refused(Refusal::EmptyBuffer));
                    }
                    if i > 0 && self.data_type.is_sub_byte() && stride % 2 != 0 {
                        // Sub-byte outer strides must stay byte-aligned so row copies land on whole bytes.
                        return Err(Error::Refused(Refusal::BufferOffsetAlignment {
                            index: i as u32,
                            offset: stride,
                            alignment: 2,
                        }));
                    }
                }
                s.clone()
            }
        };

        let mut max_elem_idx = 0u64;
        for (&ext, &stride) in self.extents.iter().zip(strides.iter()) {
            let term = (ext - 1)
                .checked_mul(stride)
                .ok_or(Error::Refused(Refusal::BufferTooLong {
                    length: u64::MAX,
                    max: crate::MAX_BUFFER_LENGTH,
                }))?;
            max_elem_idx =
                max_elem_idx
                    .checked_add(term)
                    .ok_or(Error::Refused(Refusal::BufferTooLong {
                        length: u64::MAX,
                        max: crate::MAX_BUFFER_LENGTH,
                    }))?;
        }
        let element_span =
            max_elem_idx
                .checked_add(1)
                .ok_or(Error::Refused(Refusal::BufferTooLong {
                    length: u64::MAX,
                    max: crate::MAX_BUFFER_LENGTH,
                }))?;

        let bits = element_span.checked_mul(self.data_type.bit_width()).ok_or(
            Error::Refused(Refusal::BufferTooLong {
                length: u64::MAX,
                max: crate::MAX_BUFFER_LENGTH,
            }),
        )?;
        let byte_size = bits.div_ceil(8);
        let is_contiguous = strides == packed_strides;

        Ok(TensorLayout {
            data_type: self.data_type,
            extents: self.extents.clone(),
            strides,
            element_span,
            byte_size,
            is_contiguous,
        })
    }
}

/// `MTLTensor`: a 1–16D typed tensor view backed by a runtime [`Buffer`].
#[derive(Clone)]
pub struct Tensor {
    buffer: Buffer,
    offset: u64,
    layout: TensorLayout,
}

impl Tensor {
    /// Creates a tensor view over `buffer` at byte `offset`.
    pub fn new(buffer: Buffer, offset: u64, descriptor: &TensorDescriptor) -> Result<Self, Error> {
        let layout = descriptor.validate()?;
        let end = offset
            .checked_add(layout.byte_size)
            .ok_or(Error::Refused(Refusal::BufferPastBlock {
                offset,
                length: layout.byte_size,
                block_len: buffer.length(),
            }))?;
        if end > buffer.length() {
            return Err(Error::Refused(Refusal::BufferPastBlock {
                offset,
                length: layout.byte_size,
                block_len: buffer.length(),
            }));
        }
        Ok(Self {
            buffer,
            offset,
            layout,
        })
    }

    /// Underlying backing buffer.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Byte offset inside the backing buffer.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Validated tensor layout.
    pub fn layout(&self) -> &TensorLayout {
        &self.layout
    }

    /// Device address (`gpuResourceID`) of the tensor's first byte.
    pub fn gpu_address(&self) -> u64 {
        self.buffer.gpu_address().wrapping_add(self.offset)
    }
}

/// One byte-span copy segment produced by [`plan_tensor_copy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorCopySpan {
    /// Byte offset inside source tensor.
    pub src_offset: u64,
    /// Byte offset inside destination tensor.
    pub dst_offset: u64,
    /// Bytes to copy in this span.
    pub size: u64,
}

/// Plans `copyFromTensor:` byte copy spans between `src` and `dst`, validating matching data
/// types and extents, and coalescing contiguous inner dimensions into minimal copy spans.
pub fn plan_tensor_copy(
    src: &TensorLayout,
    dst: &TensorLayout,
) -> Result<Vec<TensorCopySpan>, Error> {
    if src.data_type != dst.data_type || src.extents != dst.extents {
        return Err(Error::Refused(Refusal::BufferCopyRange {
            offset: 0,
            size: src.byte_size,
            len: dst.byte_size,
        }));
    }
    if src.is_contiguous && dst.is_contiguous {
        return Ok(vec![TensorCopySpan {
            src_offset: 0,
            dst_offset: 0,
            size: src.byte_size,
        }]);
    }
    let bit_w = src.data_type.bit_width();
    if src.strides[0] != 1 || dst.strides[0] != 1 {
        return Err(Error::Refused(Refusal::BufferOffsetAlignment {
            index: 0,
            offset: src.strides[0].max(dst.strides[0]),
            alignment: 1,
        }));
    }
    let row_bits = src.extents[0].saturating_mul(bit_w);
    if row_bits % 8 != 0 {
        return Err(Error::Refused(Refusal::BufferOffsetAlignment {
            index: 0,
            offset: row_bits,
            alignment: 8,
        }));
    }
    let row_bytes = row_bits / 8;
    let rank = src.extents.len();
    if rank == 1 {
        return Ok(vec![TensorCopySpan {
            src_offset: 0,
            dst_offset: 0,
            size: row_bytes,
        }]);
    }

    let mut spans = Vec::new();
    let mut coords = vec![0u64; rank];
    loop {
        let mut src_elem = 0u64;
        let mut dst_elem = 0u64;
        for d in 1..rank {
            src_elem += coords[d] * src.strides[d];
            dst_elem += coords[d] * dst.strides[d];
        }
        let src_bits = src_elem * bit_w;
        let dst_bits = dst_elem * bit_w;
        if src_bits % 8 != 0 || dst_bits % 8 != 0 {
            return Err(Error::Refused(Refusal::BufferOffsetAlignment {
                index: 1,
                offset: src_bits.max(dst_bits),
                alignment: 8,
            }));
        }
        spans.push(TensorCopySpan {
            src_offset: src_bits / 8,
            dst_offset: dst_bits / 8,
            size: row_bytes,
        });

        // Advance odometer across dimensions 1..rank.
        let mut dim = 1;
        while dim < rank {
            coords[dim] += 1;
            if coords[dim] < src.extents[dim] {
                break;
            }
            coords[dim] = 0;
            dim += 1;
        }
        if dim == rank {
            break;
        }
    }
    Ok(spans)
}

impl ComputeCommandEncoder {
    /// Metal 4 `copyFromTensor:`: copies elements from `src` to `dst` using coalesced Vulkan
    /// buffer copy regions with automatic synchronization2 barriers.
    pub fn copy_from_tensor(&mut self, src: &Tensor, dst: &Tensor) -> Result<usize, Error> {
        let spans = plan_tensor_copy(src.layout(), dst.layout())?;
        if spans.is_empty() {
            return Ok(0);
        }
        self.record_tensor_copy_spans(src.buffer(), src.offset(), dst.buffer(), dst.offset(), &spans)?;
        Ok(spans.len())
    }

    /// Metal 4 Private indirect `dispatchThreads`: dispatches a compute pipeline whose threadgroup
    /// dimensions reside in a Private GPU buffer (`MTLDispatchThreadgroupsIndirectArguments`).
    pub fn dispatch_threads_indirect_private(
        &mut self,
        indirect_buffer: &Buffer,
        indirect_offset: u64,
        threads_per_threadgroup: [u32; 3],
    ) -> Result<(), Error> {
        self.dispatch_threadgroups_with_indirect_buffer(
            indirect_buffer,
            indirect_offset,
            threads_per_threadgroup,
        )
    }
}

// ============================================================================
// Device query accessors for Metal 4, GPL, WMMA, and Sparse capabilities
// ============================================================================

impl Device {
    /// `VK_EXT_graphics_pipeline_library` capabilities discovered by Vulkan queries.
    pub fn gpl_capabilities(&self) -> GplCapabilities {
        self.core().metal4.gpl_caps
    }

    /// Whether `VK_EXT_graphics_pipeline_library` fast specialization is supported.
    pub fn supports_graphics_pipeline_library(&self) -> bool {
        self.core().metal4.gpl_caps.graphics_pipeline_library
    }

    /// Wave32 cooperative-matrix WMMA capabilities discovered by Vulkan queries.
    pub fn wmma_capabilities(&self) -> &WmmaCapabilities {
        &self.core().metal4.wmma_caps
    }

    /// Whether hardware cooperative-matrix WMMA is supported on this device.
    pub fn supports_cooperative_matrix(&self) -> bool {
        self.core().metal4.wmma_caps.cooperative_matrix
    }

    /// Sparse binding capabilities for placement-sparse buffers and textures.
    pub fn sparse_capabilities(&self) -> SparseCapabilities {
        self.core().metal4.sparse_caps
    }

    /// Creates an [`Mtl4CommandQueue`] on this device.
    pub fn new_mtl4_command_queue(
        &self,
        max_command_buffers: u32,
    ) -> Result<Mtl4CommandQueue, Error> {
        Mtl4CommandQueue::new(self, max_command_buffers)
    }

    /// Creates an [`Mtl4CommandAllocator`] on this device.
    pub fn new_mtl4_command_allocator(&self) -> Result<Mtl4CommandAllocator, Error> {
        Mtl4CommandAllocator::new(self)
    }

    /// Creates an [`Mtl4CommandBuffer`] on this device.
    pub fn new_mtl4_command_buffer(&self) -> Result<Mtl4CommandBuffer, Error> {
        Mtl4CommandBuffer::new(self)
    }

    /// Creates an [`Mtl4Compiler`] on this device.
    pub fn new_mtl4_compiler(&self, label: impl Into<String>) -> Result<Mtl4Compiler, Error> {
        Mtl4Compiler::new(self, label)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_chain_lowering_validates_balanced_suspending_resuming() {
        let ok = lower_pass_chain(&[
            PassChainFlag::None,
            PassChainFlag::Suspending,
            PassChainFlag::SuspendingAndResuming,
            PassChainFlag::Resuming,
        ])
        .unwrap();
        assert!(ok[0] == vk::RenderingFlags::empty());
        assert!(ok[1] == vk::RenderingFlags::SUSPENDING);
        assert!(ok[2] == (vk::RenderingFlags::SUSPENDING | vk::RenderingFlags::RESUMING));
        assert!(ok[3] == vk::RenderingFlags::RESUMING);

        // Unclosed Suspending fails closed.
        assert!(lower_pass_chain(&[PassChainFlag::Suspending]).is_err());
        // Resuming without prior Suspending fails closed.
        assert!(lower_pass_chain(&[PassChainFlag::Resuming]).is_err());
        // Double Suspending without Resuming fails closed.
        assert!(lower_pass_chain(&[PassChainFlag::Suspending, PassChainFlag::Suspending]).is_err());
    }

    #[test]
    fn grba_v2_archive_roundtrips_and_detects_corruption() {
        let mut archive = GrbaArchive::new();
        let key1 = [0x11u8; 32];
        let key2 = [0x22u8; 32];
        archive.insert(GrbaEntry {
            kind: GrbaEntryKind::ComputePipeline,
            key: key1,
            payload: vec![1, 2, 3, 4],
        });
        archive.insert(GrbaEntry {
            kind: GrbaEntryKind::GplPart,
            key: key2,
            payload: vec![9, 8, 7],
        });

        let mut encoded = archive.encode();
        assert_eq!(&encoded[0..4], b"GRBA");
        let decoded = GrbaArchive::decode(&encoded).expect("valid GRBA v2");
        assert_eq!(decoded.len(), 2);
        assert_eq!(
            decoded.get(GrbaEntryKind::ComputePipeline, &key1),
            Some(&[1, 2, 3, 4][..])
        );
        assert_eq!(
            decoded.get(GrbaEntryKind::GplPart, &key2),
            Some(&[9, 8, 7][..])
        );

        // Flip a byte -> CRC mismatch must fail closed.
        encoded[18] ^= 0xFF;
        assert!(GrbaArchive::decode(&encoded).is_err());
    }

    #[test]
    fn tensor_descriptor_supports_1_to_16d_and_sub_byte_int4_uint4() {
        // 16D tensor with Int4 packing.
        let desc = TensorDescriptor {
            data_type: TensorDataType::Int4,
            extents: vec![4, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2],
            strides: None,
        };
        let layout = desc.validate().unwrap();
        assert_eq!(layout.element_span, 16);
        assert_eq!(layout.byte_size, 8); // 16 * 4 bits = 64 bits = 8 bytes
        assert!(layout.is_contiguous);

        // Rank 0 and rank 17 fail closed.
        assert!(TensorDescriptor {
            data_type: TensorDataType::Float16,
            extents: vec![],
            strides: None,
        }
        .validate()
        .is_err());
        assert!(TensorDescriptor {
            data_type: TensorDataType::Float16,
            extents: vec![1; 17],
            strides: None,
        }
        .validate()
        .is_err());

        // Strided UInt4 tensor with byte-aligned row stride (stride[1] = 8 nibbles = 4 bytes).
        let strided = TensorDescriptor {
            data_type: TensorDataType::UInt4,
            extents: vec![4, 3],
            strides: Some(vec![1, 8]),
        };
        let s_layout = strided.validate().unwrap();
        assert!(!s_layout.is_contiguous);
        // Max element index = 3*1 + 2*8 = 19 -> span = 20 nibbles = 10 bytes.
        assert_eq!(s_layout.byte_size, 10);

        let packed = TensorDescriptor {
            data_type: TensorDataType::UInt4,
            extents: vec![4, 3],
            strides: None,
        }
        .validate()
        .unwrap();
        let spans = plan_tensor_copy(&s_layout, &packed).unwrap();
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0], TensorCopySpan { src_offset: 0, dst_offset: 0, size: 2 });
        assert_eq!(spans[1], TensorCopySpan { src_offset: 4, dst_offset: 2, size: 2 });
        assert_eq!(spans[2], TensorCopySpan { src_offset: 8, dst_offset: 4, size: 2 });
    }

    #[test]
    fn gpl_cache_evicts_lru_entry_past_capacity() {
        use ash::vk::Handle;
        let cache = GplLibraryCache::new(2);
        let k1 = GplPartKey { kind: GplPartKind::VertexInputInterface, hash: [1; 32] };
        let k2 = GplPartKey { kind: GplPartKind::FragmentShader, hash: [2; 32] };
        let k3 = GplPartKey { kind: GplPartKind::FragmentOutputInterface, hash: [3; 32] };
        assert!(cache.insert(k1, vk::Pipeline::from_raw(10)).is_none());
        assert!(cache.insert(k2, vk::Pipeline::from_raw(20)).is_none());
        // Touch k1 so k2 becomes LRU.
        assert!(cache.get(&k1) == Some(vk::Pipeline::from_raw(10)));
        assert!(cache.insert(k3, vk::Pipeline::from_raw(30)) == Some(vk::Pipeline::from_raw(20)));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.hits(), 1);
    }

    #[test]
    fn stitched_function_graph_validates_dag_ordering() {
        let good = StitchedFunctionGraph {
            output_name: "stitched_main".into(),
            nodes: vec![
                StitchedFunctionNode {
                    function_name: "fn_a".into(),
                    input_indices: vec![],
                    control_dependencies: vec![],
                },
                StitchedFunctionNode {
                    function_name: "fn_b".into(),
                    input_indices: vec![0],
                    control_dependencies: vec![],
                },
            ],
        };
        assert!(good.validate().is_ok());

        let cyclic = StitchedFunctionGraph {
            output_name: "bad".into(),
            nodes: vec![StitchedFunctionNode {
                function_name: "fn_a".into(),
                input_indices: vec![0],
                control_dependencies: vec![],
            }],
        };
        assert!(cyclic.validate().is_err());
    }
}
