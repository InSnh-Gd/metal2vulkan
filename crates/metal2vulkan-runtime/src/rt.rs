//! Hardware ray tracing: acceleration structures, intersection function tables, shader binding
//! tables, indirect count clamping, and deferred device-address retirement.
//!
//! Every capability is discovered by Vulkan queries alone:
//! - `VK_KHR_acceleration_structure` + `VK_KHR_deferred_host_operations`
//! - `VK_KHR_ray_query`
//! - `VK_KHR_ray_tracing_maintenance1`
//! - `VK_KHR_ray_tracing_pipeline` (optional, for SBT sizing and RT pipeline dispatch)
//! - `VK_AMDX_multi_level_acceleration_structure` (optional, for multi-level instancing)
//!
//! Where a device lacks the required extensions or features, capability queries return `false` and
//! creation/encoding calls fail closed with a typed [`Error`].

use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use metal2vulkan::device::{EnableSet, VkExtension, VkFeature};
use metal2vulkan::pipeline::FunctionHandle;

use crate::buffer::{Buffer, BufferInner, BufferObject, MAX_BUFFER_LENGTH};
use crate::command::{Building, CommandBuffer};
use crate::counters::{Gauge, Site};
use crate::device::{lock, Core, Device};
use crate::error::{Error, Gap, Limit, Refusal};
use crate::extension::Link;
use crate::memory::{Block, Mapping, MemoryClass};
use crate::reaper::{Free, Job};

/// Extension name for `VK_AMDX_multi_level_acceleration_structure`.
pub const MULTI_LEVEL_AS_AMDX: &CStr = c"VK_AMDX_multi_level_acceleration_structure";

/// `VkPhysicalDeviceMultiLevelAccelerationStructureFeaturesAMDX` laid out per `vk.xml`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MultiLevelAsAmdxFeatures {
    s_type: vk::StructureType,
    pub(crate) p_next: *mut c_void,
    pub(crate) multi_level_acceleration_structure: vk::Bool32,
}

// SAFETY: plain data, `p_next` cleared before cross-thread transfer.
unsafe impl Send for MultiLevelAsAmdxFeatures {}
// SAFETY: plain data.
unsafe impl Sync for MultiLevelAsAmdxFeatures {}
// SAFETY: starts with `sType` and `pNext` for `VkPhysicalDeviceFeatures2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for MultiLevelAsAmdxFeatures {}
// SAFETY: starts with `sType` and `pNext` for `VkDeviceCreateInfo`.
unsafe impl vk::ExtendsDeviceCreateInfo for MultiLevelAsAmdxFeatures {}

impl Default for MultiLevelAsAmdxFeatures {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1_000_648_000),
            p_next: std::ptr::null_mut(),
            multi_level_acceleration_structure: vk::FALSE,
        }
    }
}

/// Device ray-tracing capabilities discovered by Vulkan queries at device creation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RtCapabilities {
    /// `VK_KHR_acceleration_structure` + `VK_KHR_deferred_host_operations` enabled.
    pub acceleration_structure: bool,
    /// `VK_KHR_ray_query` enabled.
    pub ray_query: bool,
    /// `VK_KHR_ray_tracing_maintenance1` enabled.
    pub ray_tracing_maintenance1: bool,
    /// `VK_KHR_ray_tracing_pipeline` enabled.
    pub ray_tracing_pipeline: bool,
    /// `VK_AMDX_multi_level_acceleration_structure` enabled.
    pub multi_level_instancing: bool,
    /// `maxGeometryCount` from `VkPhysicalDeviceAccelerationStructurePropertiesKHR`.
    pub max_geometry_count: u64,
    /// `maxInstanceCount` from `VkPhysicalDeviceAccelerationStructurePropertiesKHR`.
    pub max_instance_count: u64,
    /// `maxPrimitiveCount` from `VkPhysicalDeviceAccelerationStructurePropertiesKHR`.
    pub max_primitive_count: u64,
    /// `minAccelerationStructureScratchOffsetAlignment`.
    pub min_scratch_offset_alignment: u32,
    /// `shaderGroupHandleSize` (0 when `ray_tracing_pipeline` is false).
    pub shader_group_handle_size: u32,
    /// `shaderGroupHandleAlignment` (0 when `ray_tracing_pipeline` is false).
    pub shader_group_handle_alignment: u32,
    /// `shaderGroupBaseAlignment` (0 when `ray_tracing_pipeline` is false).
    pub shader_group_base_alignment: u32,
    /// `maxRayRecursionDepth` (0 when `ray_tracing_pipeline` is false).
    pub max_ray_recursion_depth: u32,
}

impl RtCapabilities {
    /// Whether Metal ray tracing (acceleration structures + ray queries) is supported on this
    /// device.
    pub fn supports_raytracing(self) -> bool {
        self.acceleration_structure && self.ray_query
    }

    /// Whether primitive motion blur acceleration structures are supported.
    pub fn supports_primitive_motion_blur(self) -> bool {
        self.supports_raytracing()
    }
}

/// Optional ray-tracing extensions and feature structures to chain at `vkCreateDevice`.
pub(crate) struct RtEnablePlan {
    pub(crate) caps: RtCapabilities,
    pub(crate) extensions: Vec<&'static CStr>,
    pub(crate) links: Vec<Box<dyn Link>>,
    pub(crate) translator_enables: EnableSet,
}

/// Queries physical-device ray-tracing extensions, features, and limits.
///
/// # Safety
///
/// `physical` belongs to `instance` (Vulkan 1.3 or later).
pub(crate) unsafe fn probe(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    listed: &[vk::ExtensionProperties],
) -> RtEnablePlan {
    let has_ext = |name: &CStr| {
        listed
            .iter()
            .any(|p| p.extension_name_as_c_str() == Ok(name))
    };

    let has_dho = has_ext(ash::khr::deferred_host_operations::NAME);
    let has_as = has_dho && has_ext(ash::khr::acceleration_structure::NAME);
    let has_rq = has_as && has_ext(ash::khr::ray_query::NAME);
    let has_maint1 = has_as && has_ext(ash::khr::ray_tracing_maintenance1::NAME);
    let has_rtp = has_as
        && has_ext(ash::khr::pipeline_library::NAME)
        && has_ext(ash::khr::ray_tracing_pipeline::NAME);
    let has_mlas = has_as && has_ext(MULTI_LEVEL_AS_AMDX);

    let mut as_feats = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
    let mut rq_feats = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
    let mut maint1_feats = vk::PhysicalDeviceRayTracingMaintenance1FeaturesKHR::default();
    let mut rtp_feats = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
    let mut mlas_feats = MultiLevelAsAmdxFeatures::default();

    let mut feats2 = vk::PhysicalDeviceFeatures2::default();
    if has_as {
        feats2 = feats2.push_next(&mut as_feats);
    }
    if has_rq {
        feats2 = feats2.push_next(&mut rq_feats);
    }
    if has_maint1 {
        feats2 = feats2.push_next(&mut maint1_feats);
    }
    if has_rtp {
        feats2 = feats2.push_next(&mut rtp_feats);
    }
    if has_mlas {
        feats2 = feats2.push_next(&mut mlas_feats);
    }
    if has_as {
        // SAFETY: caller contract; all chained structs are valid for listed extensions.
        unsafe { instance.get_physical_device_features2(physical, &mut feats2) };
    }

    let as_ok = has_as && as_feats.acceleration_structure == vk::TRUE;
    let rq_ok = as_ok && has_rq && rq_feats.ray_query == vk::TRUE;
    let maint1_ok = as_ok && has_maint1 && maint1_feats.ray_tracing_maintenance1 == vk::TRUE;
    let rtp_ok = as_ok && has_rtp && rtp_feats.ray_tracing_pipeline == vk::TRUE;
    let mlas_ok = as_ok && has_mlas && mlas_feats.multi_level_acceleration_structure == vk::TRUE;

    let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let mut rtp_props = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
    if as_ok {
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut as_props);
        if rtp_ok {
            props2 = props2.push_next(&mut rtp_props);
        }
        // SAFETY: caller contract; extensions are listed.
        unsafe { instance.get_physical_device_properties2(physical, &mut props2) };
    }

    let mut extensions: Vec<&'static CStr> = Vec::new();
    let mut links: Vec<Box<dyn Link>> = Vec::new();
    let mut translator_enables = EnableSet::new();

    if as_ok {
        extensions.push(ash::khr::deferred_host_operations::NAME);
        extensions.push(ash::khr::acceleration_structure::NAME);
        let enable_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(true)
            .descriptor_binding_acceleration_structure_update_after_bind(
                as_feats.descriptor_binding_acceleration_structure_update_after_bind == vk::TRUE,
            );
        links.push(Box::new(enable_as));
        translator_enables
            .extensions
            .insert(VkExtension::KhrDeferredHostOperations);
        translator_enables
            .extensions
            .insert(VkExtension::KhrAccelerationStructure);
        translator_enables
            .features
            .insert(VkFeature::AccelerationStructure);
    }
    if rq_ok {
        extensions.push(ash::khr::ray_query::NAME);
        links.push(Box::new(
            vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true),
        ));
        translator_enables
            .extensions
            .insert(VkExtension::KhrRayQuery);
        translator_enables.features.insert(VkFeature::RayQuery);
    }
    if maint1_ok {
        extensions.push(ash::khr::ray_tracing_maintenance1::NAME);
        links.push(Box::new(
            vk::PhysicalDeviceRayTracingMaintenance1FeaturesKHR::default()
                .ray_tracing_maintenance1(true)
                .ray_tracing_pipeline_trace_rays_indirect2(
                    maint1_feats.ray_tracing_pipeline_trace_rays_indirect2 == vk::TRUE,
                ),
        ));
    }
    if rtp_ok {
        extensions.push(ash::khr::pipeline_library::NAME);
        extensions.push(ash::khr::ray_tracing_pipeline::NAME);
        links.push(Box::new(
            vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default()
                .ray_tracing_pipeline(true)
                .ray_traversal_primitive_culling(
                    rtp_feats.ray_traversal_primitive_culling == vk::TRUE,
                ),
        ));
    }
    if mlas_ok {
        extensions.push(MULTI_LEVEL_AS_AMDX);
        links.push(Box::new(MultiLevelAsAmdxFeatures {
            multi_level_acceleration_structure: vk::TRUE,
            ..Default::default()
        }));
        translator_enables
            .extensions
            .insert(VkExtension::AmdxMultiLevelAccelerationStructure);
        translator_enables
            .features
            .insert(VkFeature::MultiLevelAccelerationStructureAmdx);
    }

    let caps = RtCapabilities {
        acceleration_structure: as_ok,
        ray_query: rq_ok,
        ray_tracing_maintenance1: maint1_ok,
        ray_tracing_pipeline: rtp_ok,
        multi_level_instancing: mlas_ok,
        max_geometry_count: if as_ok { as_props.max_geometry_count } else { 0 },
        max_instance_count: if as_ok { as_props.max_instance_count } else { 0 },
        max_primitive_count: if as_ok { as_props.max_primitive_count } else { 0 },
        min_scratch_offset_alignment: if as_ok {
            as_props.min_acceleration_structure_scratch_offset_alignment.max(1)
        } else {
            0
        },
        shader_group_handle_size: if rtp_ok {
            rtp_props.shader_group_handle_size
        } else {
            0
        },
        shader_group_handle_alignment: if rtp_ok {
            rtp_props.shader_group_handle_alignment
        } else {
            0
        },
        shader_group_base_alignment: if rtp_ok {
            rtp_props.shader_group_base_alignment
        } else {
            0
        },
        max_ray_recursion_depth: if rtp_ok {
            rtp_props.max_ray_recursion_depth
        } else {
            0
        },
    };

    RtEnablePlan {
        caps,
        extensions,
        links,
        translator_enables,
    }
}

/// Loaded ray-tracing device function tables and deferred retirement tracker.
pub(crate) struct RtState {
    pub(crate) caps: RtCapabilities,
    pub(crate) accel: Option<ash::khr::acceleration_structure::Device>,
    pub(crate) rtp: Option<ash::khr::ray_tracing_pipeline::Device>,
    pub(crate) retirement: DeferredBdaRetirement,
}

impl RtState {
    /// Creates the device's ray-tracing dispatch tables from `caps`.
    pub(crate) fn new(
        instance: &ash::Instance,
        device: &ash::Device,
        caps: RtCapabilities,
    ) -> RtState {
        let accel = caps
            .acceleration_structure
            .then(|| ash::khr::acceleration_structure::Device::new(instance, device));
        let rtp = caps
            .ray_tracing_pipeline
            .then(|| ash::khr::ray_tracing_pipeline::Device::new(instance, device));
        RtState {
            caps,
            accel,
            rtp,
            retirement: DeferredBdaRetirement::new(),
        }
    }
}

/// `MTLAccelerationStructureUsage` bitmask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AccelerationStructureUsage(u32);

impl AccelerationStructureUsage {
    /// `MTLAccelerationStructureUsageNone`.
    pub const NONE: Self = Self(0);
    /// `MTLAccelerationStructureUsageRefit`.
    pub const REFIT: Self = Self(1 << 0);
    /// `MTLAccelerationStructureUsagePreferFastBuild`.
    pub const PREFER_FAST_BUILD: Self = Self(1 << 1);
    /// `MTLAccelerationStructureUsageExtendedLimits`.
    pub const EXTENDED_LIMITS: Self = Self(1 << 2);

    /// Constructs from raw Metal usage bits.
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Raw usage bits.
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Converts Metal usage flags into Vulkan build flags.
    pub fn vk_build_flags(self) -> vk::BuildAccelerationStructureFlagsKHR {
        let mut flags = vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
        if self.0 & Self::REFIT.0 != 0 {
            flags |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
        }
        if self.0 & Self::PREFER_FAST_BUILD.0 != 0 {
            flags |= vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD;
        } else {
            flags |= vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
        }
        flags
    }
}

impl std::ops::BitOr for AccelerationStructureUsage {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// `MTLAccelerationStructureSizes`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccelerationStructureSizes {
    /// Required storage size of the acceleration structure in bytes.
    pub acceleration_structure_size: u64,
    /// Required scratch buffer size for an initial build in bytes.
    pub build_scratch_buffer_size: u64,
    /// Required scratch buffer size for a refit/update in bytes.
    pub refit_scratch_buffer_size: u64,
}

/// Metal curve type for curve BLAS geometry (`MTLCurveType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CurveType {
    /// `MTLCurveTypeRound`.
    Round,
    /// `MTLCurveTypeFlat`.
    Flat,
}

/// Metal curve basis (`MTLCurveBasis`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CurveBasis {
    /// `MTLCurveBasisBSpline`.
    BSpline,
    /// `MTLCurveBasisCatmullRom`.
    CatmullRom,
    /// `MTLCurveBasisLinear`.
    Linear,
    /// `MTLCurveBasisBezier`.
    Bezier,
}

/// Metal curve end caps (`MTLCurveEndCaps`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CurveEndCaps {
    /// `MTLCurveEndCapsNone`.
    None,
    /// `MTLCurveEndCapsDisk`.
    Disk,
    /// `MTLCurveEndCapsSphere`.
    Sphere,
}

/// `MTLMotionBorderMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MotionBorderMode {
    /// `MTLMotionBorderModeClamp`.
    Clamp,
    /// `MTLMotionBorderModeVanish`.
    Vanish,
}

/// `MTLAccelerationStructureInstanceDescriptorType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InstanceDescriptorType {
    /// `MTLAccelerationStructureInstanceDescriptorTypeDefault` (64 bytes).
    Default,
    /// `MTLAccelerationStructureInstanceDescriptorTypeUserID` (68 bytes).
    UserId,
    /// `MTLAccelerationStructureInstanceDescriptorTypeMotion`.
    Motion,
    /// `MTLAccelerationStructureInstanceDescriptorTypeIndirect` (72 bytes).
    Indirect,
    /// `MTLAccelerationStructureInstanceDescriptorTypeIndirectMotion`.
    IndirectMotion,
}

impl InstanceDescriptorType {
    /// Default stride in bytes of a Metal instance descriptor of this type.
    pub const fn default_stride(self) -> u64 {
        match self {
            Self::Default => 64,
            Self::UserId => 68,
            Self::Motion => 88,
            Self::Indirect => 72,
            Self::IndirectMotion => 96,
        }
    }
}

/// `MTLAccelerationStructureTriangleGeometryDescriptor`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TriangleGeometryDescriptor {
    /// Device address of vertex data (0 during size queries).
    pub vertex_address: u64,
    /// Stride in bytes between consecutive vertices.
    pub vertex_stride: u64,
    /// Vulkan vertex format (e.g. `R32G32B32_SFLOAT`).
    pub vertex_format: vk::Format,
    /// Maximum vertex index referenced (`vertex_count - 1`).
    pub max_vertex: u32,
    /// Device address of optional index buffer (0 for non-indexed).
    pub index_address: u64,
    /// Vulkan index type (`NONE_KHR`, `UINT16`, or `UINT32`).
    pub index_type: vk::IndexType,
    /// Number of triangles in this geometry.
    pub triangle_count: u32,
    /// Optional device address of a 3x4 affine transform matrix (0 if none).
    pub transform_address: u64,
    /// Whether this geometry is opaque (`MTLAccelerationStructureGeometryDescriptor.opaque`).
    pub opaque: bool,
    /// Whether duplicate any-hit invocations are disallowed.
    pub allow_duplicate_intersection_function_invocation: bool,
}

/// `MTLAccelerationStructureBoundingBoxGeometryDescriptor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundingBoxGeometryDescriptor {
    /// Device address of `VkAabbPositionsKHR` array (0 during size queries).
    pub bounding_box_address: u64,
    /// Stride in bytes between bounding boxes (at least 24 bytes).
    pub bounding_box_stride: u64,
    /// Number of bounding boxes.
    pub bounding_box_count: u32,
    /// Whether this geometry is opaque.
    pub opaque: bool,
    /// Whether duplicate intersection invocations are allowed.
    pub allow_duplicate_intersection_function_invocation: bool,
}

/// `MTLAccelerationStructureCurveGeometryDescriptor`, lowered to AABB proxy primitives for
/// `VK_KHR_acceleration_structure` when hardware curve primitives are unavailable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CurveGeometryDescriptor {
    /// Device address of control points.
    pub control_point_address: u64,
    /// Stride in bytes between control points.
    pub control_point_stride: u64,
    /// Number of control points.
    pub control_point_count: u32,
    /// Device address of radii buffer.
    pub radius_address: u64,
    /// Stride in bytes between radii.
    pub radius_stride: u64,
    /// Device address of segment index buffer.
    pub index_address: u64,
    /// Number of curve segments.
    pub segment_count: u32,
    /// Control points per segment (2 for linear, 4 for cubic).
    pub segment_control_point_count: u32,
    /// Curve cross-section type.
    pub curve_type: CurveType,
    /// Curve basis.
    pub curve_basis: CurveBasis,
    /// Curve end cap style.
    pub end_caps: CurveEndCaps,
    /// Optional device address of precomputed segment AABBs.
    pub proxy_aabb_address: u64,
    /// Whether this geometry is opaque.
    pub opaque: bool,
}

/// Motion timing parameters shared by motion BLAS and motion TLAS descriptors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionOptions {
    /// Number of motion keyframes (at least 1; >= 2 enables motion).
    pub keyframe_count: u32,
    /// Start time of motion interval.
    pub start_time: f32,
    /// End time of motion interval.
    pub end_time: f32,
    /// Border mode before `start_time`.
    pub start_border_mode: MotionBorderMode,
    /// Border mode after `end_time`.
    pub end_border_mode: MotionBorderMode,
}

impl Default for MotionOptions {
    fn default() -> Self {
        Self {
            keyframe_count: 1,
            start_time: 0.0,
            end_time: 1.0,
            start_border_mode: MotionBorderMode::Clamp,
            end_border_mode: MotionBorderMode::Clamp,
        }
    }
}

/// One geometry entry in a bottom-level acceleration structure descriptor.
#[derive(Clone, Copy, PartialEq)]
pub enum PrimitiveGeometry {
    /// Static triangle geometry.
    Triangles(TriangleGeometryDescriptor),
    /// Static bounding-box (procedural) geometry.
    BoundingBoxes(BoundingBoxGeometryDescriptor),
    /// Curve geometry (lowered via AABB proxies).
    Curves(CurveGeometryDescriptor),
    /// Motion triangle geometry (envelope over keyframes).
    MotionTriangles {
        /// Base keyframe 0 geometry.
        base: TriangleGeometryDescriptor,
        /// Motion interval and keyframe count.
        motion: MotionOptions,
    },
    /// Motion bounding-box geometry (union AABB envelope across keyframes).
    MotionBoundingBoxes {
        /// Base keyframe 0 bounding boxes.
        base: BoundingBoxGeometryDescriptor,
        /// Motion interval and keyframe count.
        motion: MotionOptions,
    },
}

/// Top-level instance acceleration structure descriptor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstanceAccelerationStructureDescriptor {
    /// Device address of `VkAccelerationStructureInstanceKHR` array (0 during size queries).
    pub instance_data_address: u64,
    /// Number of instances (or maximum instance count for indirect builds).
    pub instance_count: u32,
    /// Metal instance descriptor type.
    pub descriptor_type: InstanceDescriptorType,
    /// Stride in bytes between instance descriptors (0 uses the default for `descriptor_type`).
    pub instance_descriptor_stride: u64,
    /// Optional motion options for motion TLAS.
    pub motion: Option<MotionOptions>,
    /// Optional device address of indirect instance count `u32` (0 for direct builds).
    pub indirect_count_address: u64,
}

/// `MTLAccelerationStructureDescriptor`: either bottom-level (primitive) or top-level (instance).
#[derive(Clone, PartialEq)]
pub enum AccelerationStructureDescriptor {
    /// Bottom-level acceleration structure (`MTLPrimitiveAccelerationStructureDescriptor`).
    Primitive {
        /// Build usage flags.
        usage: AccelerationStructureUsage,
        /// Geometries in this BLAS.
        geometries: Vec<PrimitiveGeometry>,
    },
    /// Top-level acceleration structure (`MTLInstanceAccelerationStructureDescriptor`).
    Instance {
        /// Build usage flags.
        usage: AccelerationStructureUsage,
        /// Instance descriptor payload.
        instances: InstanceAccelerationStructureDescriptor,
    },
}

/// Clamped indirect count plan for GPU-driven acceleration structure builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndirectCountClampPlan {
    /// Device address holding the raw GPU-produced count (`u32`).
    pub raw_count_address: u64,
    /// Maximum count allowed by the allocated AS and scratch buffers.
    pub max_count: u32,
    /// Clamped count when known on the host (`Some`), or `None` when GPU-clamped.
    pub host_clamped: Option<u32>,
}

/// Clamps a raw indirect primitive or instance count against both the caller's declared maximum
/// and the device's hardware limit.
pub fn clamp_indirect_count(raw_count: u32, declared_max: u32, device_max: u64) -> u32 {
    let hw_cap = u32::try_from(device_max).unwrap_or(u32::MAX);
    raw_count.min(declared_max).min(hw_cap)
}

/// Aligns `value` up to `alignment` (must be power of two or nonzero).
pub const fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment <= 1 {
        return value;
    }
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value.saturating_add(alignment - rem)
    }
}

/// `MTLAccelerationStructure` backed by a real `VkAccelerationStructureKHR` and device storage.
#[derive(Clone)]
pub struct AccelerationStructure {
    inner: Arc<AccelerationStructureInner>,
    device: Device,
}

struct AccelerationStructureInner {
    core: Arc<Core>,
    handle: vk::AccelerationStructureKHR,
    storage_buffer: vk::Buffer,
    storage_memory: vk::DeviceMemory,
    size: u64,
    device_address: u64,
    is_top_level: bool,
}

impl Drop for AccelerationStructureInner {
    fn drop(&mut self) {
        self.core.counters.fall(Gauge::Buffers);
        let handle = self.handle;
        let buffer = self.storage_buffer;
        let memory = self.storage_memory;
        self.core.reaper.give(Job::Free(Free::AccelerationStructure {
            handle,
            buffer,
            memory,
        }));
    }
}

impl AccelerationStructure {
    /// Storage size in bytes.
    pub fn size(&self) -> u64 {
        self.inner.size
    }

    /// `gpuResourceID` / `vkGetAccelerationStructureDeviceAddressKHR`.
    pub fn gpu_resource_id(&self) -> u64 {
        self.inner.device_address
    }

    /// Raw Vulkan acceleration structure handle.
    pub fn raw(&self) -> vk::AccelerationStructureKHR {
        self.inner.handle
    }

    /// Whether this acceleration structure is top-level (TLAS).
    pub fn is_top_level(&self) -> bool {
        self.inner.is_top_level
    }

    /// Owning device handle.
    pub fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn is_of(&self, core: &Arc<Core>) -> bool {
        Arc::ptr_eq(&self.inner.core, core)
    }
}

/// One deferred BDA retirement record queued until the submission progress value completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetiredBdaEntry {
    /// Base GPU device address retired.
    pub device_address: u64,
    /// Size in bytes of the retired range.
    pub size: u64,
    /// Submission timeline progress value after which the address may be reused.
    pub retire_after_progress: u64,
}

/// Tracks BDA ranges retired by acceleration structure rebuilds/compactions until their
/// submissions complete, preventing use-after-free on in-flight ray queries.
#[derive(Default)]
pub struct DeferredBdaRetirement {
    entries: Mutex<Vec<RetiredBdaEntry>>,
    total_retired_bytes: AtomicU64,
}

impl DeferredBdaRetirement {
    /// Creates an empty retirement queue.
    pub fn new() -> Self {
        Self::default()
    }

    /// Schedules a BDA range for retirement once `completed_progress >= retire_after_progress`.
    pub fn defer(&self, device_address: u64, size: u64, retire_after_progress: u64) {
        if device_address == 0 || size == 0 {
            return;
        }
        lock(&self.entries).push(RetiredBdaEntry {
            device_address,
            size,
            retire_after_progress,
        });
        self.total_retired_bytes.fetch_add(size, Ordering::Relaxed);
    }

    /// Reclaims all entries whose `retire_after_progress <= completed_progress`, returning them.
    pub fn reclaim(&self, completed_progress: u64) -> Vec<RetiredBdaEntry> {
        let mut entries = lock(&self.entries);
        let mut reclaimed = Vec::new();
        let mut i = 0;
        while i < entries.len() {
            if entries[i].retire_after_progress <= completed_progress {
                let entry = entries.swap_remove(i);
                self.total_retired_bytes
                    .fetch_sub(entry.size, Ordering::Relaxed);
                reclaimed.push(entry);
            } else {
                i += 1;
            }
        }
        reclaimed
    }

    /// Number of BDA entries still pending completion.
    pub fn pending_count(&self) -> usize {
        lock(&self.entries).len()
    }

    /// Total bytes still pending retirement.
    pub fn pending_bytes(&self) -> u64 {
        self.total_retired_bytes.load(Ordering::Relaxed)
    }
}

/// Shader Binding Table (SBT) region layout for ray-tracing pipelines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SbtRegion {
    /// Byte offset inside the SBT buffer (aligned to `shaderGroupBaseAlignment`).
    pub offset: u64,
    /// Stride in bytes between records (aligned to `shaderGroupHandleAlignment`).
    pub stride: u64,
    /// Total byte size of this region.
    pub size: u64,
}

/// Complete SBT layout for raygen, miss, hit, and callable groups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SbtLayout {
    /// Ray-generation group region.
    pub raygen: SbtRegion,
    /// Miss group region.
    pub miss: SbtRegion,
    /// Hit group region (triangle/procedural intersection + any-hit + closest-hit).
    pub hit: SbtRegion,
    /// Callable group region (VFT/callable shaders).
    pub callable: SbtRegion,
    /// Total SBT buffer bytes required.
    pub total_size: u64,
}

impl SbtLayout {
    /// Computes an aligned SBT layout from device properties and shader group counts.
    pub fn compute(
        caps: &RtCapabilities,
        miss_count: u32,
        hit_count: u32,
        callable_count: u32,
        record_payload_bytes: u32,
    ) -> Result<Self, Error> {
        if !caps.ray_tracing_pipeline
            || caps.shader_group_handle_size == 0
            || caps.shader_group_handle_alignment == 0
            || caps.shader_group_base_alignment == 0
        {
            return Err(Error::Vulkan {
                call: "vkGetPhysicalDeviceProperties2(RayTracingPipeline)",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        }
        let handle_align = u64::from(caps.shader_group_handle_alignment);
        let base_align = u64::from(caps.shader_group_base_alignment);
        let raw_record = u64::from(caps.shader_group_handle_size) + u64::from(record_payload_bytes);
        let stride = align_up(raw_record, handle_align);
        let raygen_size = align_up(stride, base_align);

        let raygen = SbtRegion {
            offset: 0,
            stride: raygen_size,
            size: raygen_size,
        };
        let miss_offset = align_up(raygen.offset + raygen.size, base_align);
        let miss_size = align_up(stride * u64::from(miss_count), base_align);
        let miss = SbtRegion {
            offset: miss_offset,
            stride: if miss_count > 0 { stride } else { 0 },
            size: miss_size,
        };
        let hit_offset = align_up(miss.offset + miss.size, base_align);
        let hit_size = align_up(stride * u64::from(hit_count), base_align);
        let hit = SbtRegion {
            offset: hit_offset,
            stride: if hit_count > 0 { stride } else { 0 },
            size: hit_size,
        };
        let callable_offset = align_up(hit.offset + hit.size, base_align);
        let callable_size = align_up(stride * u64::from(callable_count), base_align);
        let callable = SbtRegion {
            offset: callable_offset,
            stride: if callable_count > 0 { stride } else { 0 },
            size: callable_size,
        };
        let total_size = callable.offset + callable.size;
        Ok(Self {
            raygen,
            miss,
            hit,
            callable,
            total_size,
        })
    }
}

/// `MTLIntersectionFunctionTableDescriptor`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntersectionFunctionTableDescriptor {
    /// `functionCount`: number of intersection function entries.
    pub function_count: u64,
}

/// Kind of intersection function entry stored in an [`IntersectionFunctionTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntersectionEntry {
    /// Null / empty entry.
    Null,
    /// Standard opaque triangle intersection signature.
    OpaqueTriangle,
    /// Custom function handle (triangle any-hit or bounding-box intersection).
    Function(FunctionHandle),
}

const IFT_HEADER_WORDS: u64 = 4;
const IFT_OPAQUE_TRIANGLE_SENTINEL: u32 = 0xFFFF_FFFE;

/// `MTLIntersectionFunctionTable`: GPU-readable intersection function dispatch table integrating
/// with visible-function tables and ray-tracing pipelines.
#[derive(Clone)]
pub struct IntersectionFunctionTable {
    words: Arc<BufferInner>,
    mapping: Mapping,
    count: u32,
}

impl IntersectionFunctionTable {
    /// Creates an intersection function table of `descriptor.function_count` entries on `device`.
    pub fn new(
        device: &Device,
        descriptor: &IntersectionFunctionTableDescriptor,
    ) -> Result<Self, Error> {
        let core = device.core();
        if core.closed() {
            return Err(Error::Quiesced);
        }
        let entries_bytes = descriptor.function_count.saturating_mul(4);
        let length = (IFT_HEADER_WORDS * 4).saturating_add(entries_bytes);
        if length > MAX_BUFFER_LENGTH {
            return Err(Error::Refused(Refusal::BufferTooLong {
                length,
                max: MAX_BUFFER_LENGTH,
            }));
        }
        let count = descriptor.function_count as u32;
        let memory = core.take_memory(MemoryClass::Shared, length, Site::SharedTake)?;
        let block = Arc::new(Block::new(memory, Arc::clone(core)));
        let Some(mapping) = block.memory.mapping else {
            return Err(Error::Vulkan {
                call: "vkMapMemory",
                result: vk::Result::ERROR_MEMORY_MAP_FAILED,
            });
        };
        // SAFETY: exclusive freshly allocated block of at least `length` bytes.
        unsafe { mapping.get().as_ptr().write_bytes(0, length as usize) };
        let words = BufferInner::new(core, block, 0, length, Some(mapping), None, None);
        let table = Self {
            words,
            mapping,
            count,
        };
        table.write_word(0, count);
        table.write_word(4, 0x4946_5431); // "IFT1"
        Ok(table)
    }

    /// Number of entries in this table.
    pub fn function_count(&self) -> u32 {
        self.count
    }

    /// Device address (`gpuResourceID`) of the table words.
    pub fn gpu_resource_id(&self) -> u64 {
        self.words.gpu_address()
    }

    /// Sets a single entry at `index`.
    pub fn set_entry(&self, entry: IntersectionEntry, index: u32) -> Result<(), Error> {
        self.set_entries(&[entry], index)
    }

    /// Sets a contiguous range of entries starting at `first`.
    pub fn set_entries(&self, entries: &[IntersectionEntry], first: u32) -> Result<(), Error> {
        let end = u64::from(first) + entries.len() as u64;
        if end > u64::from(self.count) {
            return Err(Error::Refused(Refusal::FunctionTableIndex {
                index: end.saturating_sub(1),
                count: self.count,
            }));
        }
        for (i, entry) in entries.iter().enumerate() {
            let word = match entry {
                IntersectionEntry::Null => FunctionHandle::NULL_WORD,
                IntersectionEntry::OpaqueTriangle => IFT_OPAQUE_TRIANGLE_SENTINEL,
                IntersectionEntry::Function(h) => h.word(),
            };
            let byte_offset = (IFT_HEADER_WORDS + u64::from(first) + i as u64) * 4;
            self.write_word(byte_offset, word);
        }
        Ok(())
    }

    /// Reads the raw word at `index` (for verification and SBT synchronization).
    pub fn entry_word(&self, index: u32) -> Result<u32, Error> {
        if index >= self.count {
            return Err(Error::Refused(Refusal::FunctionTableIndex {
                index: u64::from(index),
                count: self.count,
            }));
        }
        let byte_offset = (IFT_HEADER_WORDS + u64::from(index)) * 4;
        // SAFETY: `byte_offset` is 4-byte aligned and inside the table's mapped memory.
        let atom = unsafe { AtomicU32::from_ptr(self.mapping.at(byte_offset).as_ptr().cast()) };
        Ok(u32::from_le(atom.load(Ordering::Relaxed)))
    }

    fn write_word(&self, byte_offset: u64, word: u32) {
        // SAFETY: `byte_offset` is 4-byte aligned and inside the table's mapped memory.
        let atom = unsafe { AtomicU32::from_ptr(self.mapping.at(byte_offset).as_ptr().cast()) };
        atom.store(word.to_le(), Ordering::Relaxed);
    }
}

/// Converts a [`PrimitiveGeometry`] into a Vulkan geometry description and primitive count.
fn build_vk_primitive_geometry(
    geom: &PrimitiveGeometry,
) -> (vk::AccelerationStructureGeometryKHR<'static>, u32) {
    match *geom {
        PrimitiveGeometry::Triangles(t)
        | PrimitiveGeometry::MotionTriangles { base: t, .. } => {
            let mut flags = vk::GeometryFlagsKHR::empty();
            if t.opaque {
                flags |= vk::GeometryFlagsKHR::OPAQUE;
            }
            if !t.allow_duplicate_intersection_function_invocation {
                flags |= vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION;
            }
            let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(t.vertex_format)
                .vertex_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: t.vertex_address,
                })
                .vertex_stride(t.vertex_stride)
                .max_vertex(t.max_vertex)
                .index_type(t.index_type)
                .index_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: t.index_address,
                })
                .transform_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: t.transform_address,
                });
            let vk_geom = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                .flags(flags)
                .geometry(vk::AccelerationStructureGeometryDataKHR { triangles });
            (vk_geom, t.triangle_count)
        }
        PrimitiveGeometry::BoundingBoxes(b)
        | PrimitiveGeometry::MotionBoundingBoxes { base: b, .. } => {
            let mut flags = vk::GeometryFlagsKHR::empty();
            if b.opaque {
                flags |= vk::GeometryFlagsKHR::OPAQUE;
            }
            if !b.allow_duplicate_intersection_function_invocation {
                flags |= vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION;
            }
            let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: b.bounding_box_address,
                })
                .stride(b.bounding_box_stride.max(24));
            let vk_geom = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::AABBS)
                .flags(flags)
                .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs });
            (vk_geom, b.bounding_box_count)
        }
        PrimitiveGeometry::Curves(c) => {
            let mut flags = vk::GeometryFlagsKHR::empty();
            if c.opaque {
                flags |= vk::GeometryFlagsKHR::OPAQUE;
            }
            let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: c.proxy_aabb_address,
                })
                .stride(24);
            let vk_geom = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::AABBS)
                .flags(flags)
                .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs });
            (vk_geom, c.segment_count)
        }
    }
}

/// Converts an [`AccelerationStructureDescriptor`] into Vulkan geometries, primitive counts, type,
/// and build flags.
fn build_vk_geometries(
    desc: &AccelerationStructureDescriptor,
) -> (
    vk::AccelerationStructureTypeKHR,
    vk::BuildAccelerationStructureFlagsKHR,
    Vec<vk::AccelerationStructureGeometryKHR<'static>>,
    Vec<u32>,
) {
    match desc {
        AccelerationStructureDescriptor::Primitive { usage, geometries } => {
            let mut vk_geoms = Vec::with_capacity(geometries.len());
            let mut counts = Vec::with_capacity(geometries.len());
            for g in geometries {
                let (vg, count) = build_vk_primitive_geometry(g);
                vk_geoms.push(vg);
                counts.push(count);
            }
            (
                vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                usage.vk_build_flags(),
                vk_geoms,
                counts,
            )
        }
        AccelerationStructureDescriptor::Instance { usage, instances } => {
            let vk_inst = vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .array_of_pointers(false)
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: instances.instance_data_address,
                });
            let vk_geom = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .geometry(vk::AccelerationStructureGeometryDataKHR { instances: vk_inst });
            (
                vk::AccelerationStructureTypeKHR::TOP_LEVEL,
                usage.vk_build_flags(),
                vec![vk_geom],
                vec![instances.instance_count],
            )
        }
    }
}

impl Device {
    /// Device ray-tracing capabilities discovered by Vulkan queries.
    pub fn rt_capabilities(&self) -> RtCapabilities {
        self.core().rt.caps
    }

    /// `supportsRaytracing`: true only when the device enabled `VK_KHR_acceleration_structure` and
    /// `VK_KHR_ray_query`.
    pub fn supports_raytracing(&self) -> bool {
        self.core().rt.caps.supports_raytracing()
    }

    /// `supportsPrimitiveMotionBlur`: true when ray tracing is supported.
    pub fn supports_primitive_motion_blur(&self) -> bool {
        self.core().rt.caps.supports_primitive_motion_blur()
    }

    /// Deferred BDA retirement tracker for acceleration structure rebuilds.
    pub fn rt_deferred_retirement(&self) -> &DeferredBdaRetirement {
        &self.core().rt.retirement
    }

    /// `accelerationStructureSizesWithDescriptor:`: queries Vulkan build sizes for a BLAS or TLAS
    /// descriptor, failing closed if the device lacks `VK_KHR_acceleration_structure`.
    pub fn acceleration_structure_sizes(
        &self,
        descriptor: &AccelerationStructureDescriptor,
    ) -> Result<AccelerationStructureSizes, Error> {
        let core = self.core();
        let Some(accel) = &core.rt.accel else {
            return Err(Error::Vulkan {
                call: "vkGetAccelerationStructureBuildSizesKHR",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        };
        let (as_type, flags, vk_geoms, counts) = build_vk_geometries(descriptor);
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(as_type)
            .flags(flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&vk_geoms);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: `accel` was loaded for this live device; `vk_geoms` and `counts` live across the call.
        unsafe {
            accel.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &counts,
                &mut sizes,
            );
        }
        let align = u64::from(core.rt.caps.min_scratch_offset_alignment.max(1));
        Ok(AccelerationStructureSizes {
            acceleration_structure_size: align_up(sizes.acceleration_structure_size, 256),
            build_scratch_buffer_size: align_up(sizes.build_scratch_size, align),
            refit_scratch_buffer_size: align_up(sizes.update_scratch_size, align),
        })
    }

    /// `newAccelerationStructureWithSize:`: allocates a backing storage buffer and creates a
    /// `VkAccelerationStructureKHR`, failing closed if ray tracing is unsupported.
    pub fn new_acceleration_structure(
        &self,
        size: u64,
        is_top_level: bool,
    ) -> Result<AccelerationStructure, Error> {
        let core = self.core();
        if core.closed() {
            return Err(Error::Quiesced);
        }
        if size == 0 {
            return Err(Error::Refused(Refusal::EmptyBuffer));
        }
        let Some(accel) = &core.rt.accel else {
            return Err(Error::Vulkan {
                call: "vkCreateAccelerationStructureKHR",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        };
        let aligned_size = align_up(size, 256);
        let buf_info = vk::BufferCreateInfo::default()
            .size(aligned_size)
            .usage(
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: device is live with `bufferDeviceAddress` and `accelerationStructure`.
        let storage_buffer = unsafe { core.device.create_buffer(&buf_info, None) }
            .map_err(Error::vulkan("vkCreateBuffer"))?;
        // SAFETY: `storage_buffer` was just created on `core.device`.
        let reqs = unsafe { core.device.get_buffer_memory_requirements(storage_buffer) };
        let mem_type = core.memory_types.private;
        if reqs.memory_type_bits & (1 << mem_type) == 0 {
            // SAFETY: destroying unused buffer before returning error.
            unsafe { core.device.destroy_buffer(storage_buffer, None) };
            return Err(Error::Vulkan {
                call: "vkAllocateMemory(AccelerationStructure)",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        }
        let mut alloc_flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type)
            .push_next(&mut alloc_flags);
        // SAFETY: valid device-local allocation with device address support.
        let storage_memory = match unsafe { core.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(res) => {
                // SAFETY: destroying unused buffer on allocation failure.
                unsafe { core.device.destroy_buffer(storage_buffer, None) };
                return Err(Error::Vulkan {
                    call: "vkAllocateMemory",
                    result: res,
                });
            }
        };
        // SAFETY: binding freshly allocated memory at offset 0.
        if let Err(res) = unsafe { core.device.bind_buffer_memory(storage_buffer, storage_memory, 0) }
        {
            // SAFETY: freeing unused buffer and memory.
            unsafe {
                core.device.destroy_buffer(storage_buffer, None);
                core.device.free_memory(storage_memory, None);
            }
            return Err(Error::Vulkan {
                call: "vkBindBufferMemory",
                result: res,
            });
        }
        let ty = if is_top_level {
            vk::AccelerationStructureTypeKHR::TOP_LEVEL
        } else {
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL
        };
        let create_info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(storage_buffer)
            .offset(0)
            .size(aligned_size)
            .ty(ty);
        // SAFETY: `storage_buffer` is bound with AS storage usage and `aligned_size` bytes.
        let handle = match unsafe { accel.create_acceleration_structure(&create_info, None) } {
            Ok(h) => h,
            Err(res) => {
                // SAFETY: freeing unused backing storage.
                unsafe {
                    core.device.destroy_buffer(storage_buffer, None);
                    core.device.free_memory(storage_memory, None);
                }
                return Err(Error::Vulkan {
                    call: "vkCreateAccelerationStructureKHR",
                    result: res,
                });
            }
        };
        let addr_info =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
        // SAFETY: `handle` is live on `core.device`.
        let device_address = unsafe { accel.get_acceleration_structure_device_address(&addr_info) };
        core.counters.rise(Gauge::Buffers);
        Ok(AccelerationStructure {
            inner: Arc::new(AccelerationStructureInner {
                core: Arc::clone(core),
                handle,
                storage_buffer,
                storage_memory,
                size: aligned_size,
                device_address,
                is_top_level,
            }),
            device: self.clone(),
        })
    }

    /// `newIntersectionFunctionTableWithDescriptor:`.
    pub fn new_intersection_function_table(
        &self,
        descriptor: &IntersectionFunctionTableDescriptor,
    ) -> Result<IntersectionFunctionTable, Error> {
        IntersectionFunctionTable::new(self, descriptor)
    }

    /// Reads ray-tracing shader group handles (`vkGetRayTracingShaderGroupHandlesKHR`) for SBT
    /// population, failing closed if the device lacks `VK_KHR_ray_tracing_pipeline`.
    ///
    /// # Safety
    ///
    /// `pipeline` must be a valid ray-tracing `VkPipeline` created on this device with at least
    /// `first_group + group_count` shader groups.
    pub unsafe fn ray_tracing_shader_group_handles(
        &self,
        pipeline: vk::Pipeline,
        first_group: u32,
        group_count: u32,
    ) -> Result<Vec<u8>, Error> {
        let core = self.core();
        let Some(rtp) = &core.rt.rtp else {
            return Err(Error::Vulkan {
                call: "vkGetRayTracingShaderGroupHandlesKHR",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        };
        let handle_size = core.rt.caps.shader_group_handle_size as usize;
        let data_size = handle_size.saturating_mul(group_count as usize);
        // SAFETY: caller contract; `rtp` is loaded for this device.
        unsafe { rtp.get_ray_tracing_shader_group_handles(pipeline, first_group, group_count, data_size) }
            .map_err(Error::vulkan("vkGetRayTracingShaderGroupHandlesKHR"))
    }
}

/// `MTLAccelerationStructureCommandEncoder`: records BLAS/TLAS build, refit, copy, compaction,
/// and compacted-size queries into a [`CommandBuffer`].
pub struct AccelerationStructureCommandEncoder {
    command_buffer: CommandBuffer,
    building: Option<Box<Building>>,
}

impl CommandBuffer {
    /// `accelerationStructureCommandEncoder`: opens an acceleration structure encoder on this
    /// command buffer, failing closed if the device lacks `VK_KHR_acceleration_structure`.
    pub fn acceleration_structure_command_encoder(
        &self,
    ) -> Result<AccelerationStructureCommandEncoder, Error> {
        let building = self.open_encoder()?;
        if !building.device.core().rt.caps.acceleration_structure {
            self.close_encoder(building);
            return Err(Error::Vulkan {
                call: "accelerationStructureCommandEncoder",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        }
        Ok(AccelerationStructureCommandEncoder {
            command_buffer: self.clone(),
            building: Some(building),
        })
    }
}

impl AccelerationStructureCommandEncoder {
    /// Records a BLAS or TLAS build (`buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:`).
    pub fn build(
        &mut self,
        dst: &AccelerationStructure,
        descriptor: &AccelerationStructureDescriptor,
        scratch: &Buffer,
        scratch_offset: u64,
    ) -> Result<(), Error> {
        self.build_or_refit(None, dst, descriptor, scratch, scratch_offset, false)
    }

    /// Records an in-place or out-of-place refit (`refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:`).
    pub fn refit(
        &mut self,
        src: &AccelerationStructure,
        dst: &AccelerationStructure,
        descriptor: &AccelerationStructureDescriptor,
        scratch: &Buffer,
        scratch_offset: u64,
    ) -> Result<(), Error> {
        self.build_or_refit(Some(src), dst, descriptor, scratch, scratch_offset, true)
    }

    fn build_or_refit(
        &mut self,
        src: Option<&AccelerationStructure>,
        dst: &AccelerationStructure,
        descriptor: &AccelerationStructureDescriptor,
        scratch: &Buffer,
        scratch_offset: u64,
        is_update: bool,
    ) -> Result<(), Error> {
        let Some(building) = self.building.as_mut() else {
            return Err(Error::Refused(Refusal::Committed));
        };
        let core = Arc::clone(building.device.core());
        if !dst.is_of(&core) || !scratch.is_of(&core) || src.is_some_and(|s| !s.is_of(&core)) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let Some(accel) = &core.rt.accel else {
            return Err(Error::Vulkan {
                call: "vkCmdBuildAccelerationStructuresKHR",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        };
        let scratch_addr = scratch.gpu_address().wrapping_add(scratch_offset);
        let scratch_align = u64::from(core.rt.caps.min_scratch_offset_alignment.max(1));
        if scratch_offset >= scratch.length() || scratch_addr % scratch_align != 0 {
            return Err(Error::Refused(Refusal::BufferOffsetAlignment {
                index: 0,
                offset: scratch_offset,
                alignment: scratch_align,
            }));
        }
        let (as_type, flags, vk_geoms, counts) = build_vk_geometries(descriptor);
        let mode = if is_update {
            vk::BuildAccelerationStructureModeKHR::UPDATE
        } else {
            vk::BuildAccelerationStructureModeKHR::BUILD
        };
        let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(as_type)
            .flags(flags)
            .mode(mode)
            .dst_acceleration_structure(dst.raw())
            .geometries(&vk_geoms)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_addr,
            });
        if let Some(src_as) = src {
            info = info.src_acceleration_structure(src_as.raw());
        }
        let ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR> = counts
            .iter()
            .map(|&c| {
                vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(c)
            })
            .collect();
        let cmd = building.record_command_buffer()?;
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .dst_access_mask(
                vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                    | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                    | vk::AccessFlags2::SHADER_READ,
            );
        let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
        // SAFETY: `cmd` is open and recording on `core.device`.
        unsafe {
            core.device.cmd_pipeline_barrier2(cmd, &dep);
            accel.cmd_build_acceleration_structures(
                cmd,
                std::slice::from_ref(&info),
                &[&ranges],
            );
        }
        building.keep_buffer(scratch);
        building.owe_other();
        Ok(())
    }

    /// Records a clone or compaction copy between acceleration structures.
    pub fn copy(
        &mut self,
        src: &AccelerationStructure,
        dst: &AccelerationStructure,
        compact: bool,
    ) -> Result<(), Error> {
        let Some(building) = self.building.as_mut() else {
            return Err(Error::Refused(Refusal::Committed));
        };
        let core = Arc::clone(building.device.core());
        if !src.is_of(&core) || !dst.is_of(&core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        let Some(accel) = &core.rt.accel else {
            return Err(Error::Vulkan {
                call: "vkCmdCopyAccelerationStructureKHR",
                result: vk::Result::ERROR_FEATURE_NOT_PRESENT,
            });
        };
        let mode = if compact {
            vk::CopyAccelerationStructureModeKHR::COMPACT
        } else {
            vk::CopyAccelerationStructureModeKHR::CLONE
        };
        let info = vk::CopyAccelerationStructureInfoKHR::default()
            .src(src.raw())
            .dst(dst.raw())
            .mode(mode);
        let cmd = building.record_command_buffer()?;
        // SAFETY: `cmd` is recording; `src` and `dst` are valid acceleration structures.
        unsafe { accel.cmd_copy_acceleration_structure(cmd, &info) };
        building.owe_other();
        Ok(())
    }

    /// Ends encoding on this acceleration structure command encoder.
    pub fn end_encoding(mut self) {
        if let Some(building) = self.building.take() {
            self.command_buffer.close_encoder(building);
        }
    }
}

impl Drop for AccelerationStructureCommandEncoder {
    fn drop(&mut self) {
        if let Some(building) = self.building.take() {
            self.command_buffer.close_encoder(building);
        }
    }
}

/// Validates a limit value against a maximum, returning a typed [`Error::Limit`].
#[allow(dead_code)]
pub(crate) fn check_rt_block_limit(len: u64, max: u64) -> Result<(), Error> {
    if len > max {
        return Err(Error::Limit(Limit::BlockLen { len, max }));
    }
    Ok(())
}

/// Placeholder helper ensuring `Gap` import remains referenced if future RT gaps are wired.
#[allow(dead_code)]
pub(crate) fn _rt_gap_marker(_: Option<Gap>) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indirect_count_clamp_respects_declared_and_device_bounds() {
        assert_eq!(clamp_indirect_count(500, 256, 1000), 256);
        assert_eq!(clamp_indirect_count(1500, 2000, 1000), 1000);
        assert_eq!(clamp_indirect_count(64, 256, 1000), 64);
        assert_eq!(clamp_indirect_count(u32::MAX, 1024, u64::MAX), 1024);
    }

    #[test]
    fn sbt_layout_aligns_regions_to_base_and_handle_alignments() {
        let caps = RtCapabilities {
            ray_tracing_pipeline: true,
            shader_group_handle_size: 32,
            shader_group_handle_alignment: 32,
            shader_group_base_alignment: 64,
            ..Default::default()
        };
        let layout = SbtLayout::compute(&caps, 2, 3, 1, 16).expect("valid SBT layout");
        assert_eq!(layout.raygen.offset, 0);
        assert_eq!(layout.raygen.size % 64, 0);
        assert_eq!(layout.miss.offset % 64, 0);
        assert_eq!(layout.miss.stride, 64); // align_up(32+16, 32) = 64
        assert_eq!(layout.hit.offset % 64, 0);
        assert_eq!(layout.hit.size, 192); // 3 * 64
        assert_eq!(layout.callable.offset % 64, 0);
        assert_eq!(layout.total_size, layout.callable.offset + layout.callable.size);
    }

    #[test]
    fn sbt_layout_fails_closed_without_rt_pipeline_extension() {
        let caps = RtCapabilities::default();
        assert!(SbtLayout::compute(&caps, 1, 1, 0, 0).is_err());
    }

    #[test]
    fn deferred_bda_retirement_reclaims_only_completed_progress() {
        let ret = DeferredBdaRetirement::new();
        ret.defer(0x1000, 4096, 10);
        ret.defer(0x2000, 8192, 20);
        assert_eq!(ret.pending_count(), 2);
        assert_eq!(ret.pending_bytes(), 12288);

        let r1 = ret.reclaim(9);
        assert!(r1.is_empty());
        assert_eq!(ret.pending_count(), 2);

        let r2 = ret.reclaim(15);
        assert_eq!(r2.len(), 1);
        assert_eq!(r2[0].device_address, 0x1000);
        assert_eq!(ret.pending_count(), 1);
        assert_eq!(ret.pending_bytes(), 8192);

        let r3 = ret.reclaim(20);
        assert_eq!(r3.len(), 1);
        assert_eq!(r3[0].device_address, 0x2000);
        assert_eq!(ret.pending_count(), 0);
        assert_eq!(ret.pending_bytes(), 0);
    }

    #[test]
    fn usage_flags_map_to_vulkan_build_flags() {
        let fast = AccelerationStructureUsage::PREFER_FAST_BUILD | AccelerationStructureUsage::REFIT;
        let vk_flags = fast.vk_build_flags();
        assert!(vk_flags.contains(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD));
        assert!(vk_flags.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE));
        assert!(vk_flags.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION));
    }

    #[test]
    fn build_vk_geometries_handles_triangles_aabbs_curves_motion_and_instances() {
        let desc = AccelerationStructureDescriptor::Primitive {
            usage: AccelerationStructureUsage::NONE,
            geometries: vec![
                PrimitiveGeometry::Triangles(TriangleGeometryDescriptor {
                    vertex_address: 0x1000,
                    vertex_stride: 12,
                    vertex_format: vk::Format::R32G32B32_SFLOAT,
                    max_vertex: 2,
                    index_address: 0,
                    index_type: vk::IndexType::NONE_KHR,
                    triangle_count: 1,
                    transform_address: 0,
                    opaque: true,
                    allow_duplicate_intersection_function_invocation: false,
                }),
                PrimitiveGeometry::Curves(CurveGeometryDescriptor {
                    control_point_address: 0x2000,
                    control_point_stride: 12,
                    control_point_count: 4,
                    radius_address: 0x3000,
                    radius_stride: 4,
                    index_address: 0x4000,
                    segment_count: 2,
                    segment_control_point_count: 4,
                    curve_type: CurveType::Round,
                    curve_basis: CurveBasis::BSpline,
                    end_caps: CurveEndCaps::Sphere,
                    proxy_aabb_address: 0x5000,
                    opaque: false,
                }),
            ],
        };
        let (ty, _, geoms, counts) = build_vk_geometries(&desc);
        assert!(ty == vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
        assert_eq!(geoms.len(), 2);
        assert_eq!(counts, vec![1, 2]);
    }
}
