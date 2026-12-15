// SPDX-License-Identifier: LGPL-3.0-or-later
//! RADV `DeviceDescription` and `Device` builder from `GarnetxV4DeviceProfile`.

use std::collections::BTreeSet;
use std::mem::size_of;

use metal2vulkan::device::{
    AllocationLimits, ApiVersion, Device, DeviceDescription, DevicePolicy, FloatControls,
    FloatWidthControls, FormatProperties, FormatSupport, Independence, Limits, MeshLimits,
    SubgroupProperties, VkExtension, VkFeature,
};
use metal2vulkan::vk;

pub const GARNETX_ABI_VERSION: u32 = 4;
pub const GARNETX_V5_ABI_VERSION: u32 = 5;

pub const FEAT_BUFFER_DEVICE_ADDRESS: u64 = 1 << 0;
pub const FEAT_SHADER_INT64: u64 = 1 << 1;
pub const FEAT_SHADER_FLOAT16: u64 = 1 << 2;
pub const FEAT_SHADER_INT16: u64 = 1 << 3;
pub const FEAT_SHADER_INT8: u64 = 1 << 4;
pub const FEAT_NULL_DESCRIPTOR: u64 = 1 << 5;
pub const FEAT_SCALAR_BLOCK_LAYOUT: u64 = 1 << 6;
pub const FEAT_SUBGROUP_SIZE_CONTROL: u64 = 1 << 7;
pub const FEAT_COMPUTE_FULL_SUBGROUPS: u64 = 1 << 8;
pub const FEAT_ZERO_INIT_WORKGROUP_MEM: u64 = 1 << 9;
pub const FEAT_PIPELINE_ROBUSTNESS: u64 = 1 << 10;
pub const FEAT_ROBUST_BUFFER_ACCESS2: u64 = 1 << 11;
pub const FEAT_ROBUST_BUFFER_UAB: u64 = 1 << 12;
pub const FEAT_ROBUST_IMAGE_ACCESS2: u64 = 1 << 13;
pub const FEAT_RAY_QUERY: u64 = 1 << 14;
pub const FEAT_ACCEL_STRUCT: u64 = 1 << 15;
pub const FEAT_MULTI_LEVEL_RT: u64 = 1 << 16;
pub const FEAT_MESH_SHADER: u64 = 1 << 17;
pub const FEAT_TESSELLATION: u64 = 1 << 18;
pub const FEAT_STORAGE_IMAGE_READ_WO: u64 = 1 << 19;
pub const FEAT_STORAGE_IMAGE_WRITE_WO: u64 = 1 << 20;
pub const FEAT_SHADER_RESOURCE_MIN_LOD: u64 = 1 << 21;
pub const FEAT_FRAGMENT_STORES_ATOMICS: u64 = 1 << 22;
pub const FEAT_VERTEX_STORES_ATOMICS: u64 = 1 << 23;
pub const FEAT_DESCRIPTOR_INDEXING: u64 = 1 << 24;
pub const FEAT_MAINTENANCE4: u64 = 1 << 25;
pub const FEAT_SYNCHRONIZATION2: u64 = 1 << 26;
pub const FEAT_VULKAN_MEMORY_MODEL: u64 = 1 << 27;
pub const FEAT_STORAGE_16BIT: u64 = 1 << 28;
pub const FEAT_STORAGE_8BIT: u64 = 1 << 29;
pub const FEAT_INT64_ATOMICS: u64 = 1 << 30;
pub const FEAT_COOPERATIVE_MATRIX: u64 = 1 << 31;
pub const FEAT_SHADER_BFLOAT16: u64 = 1 << 32;
pub const FEAT_SHADER_FLOAT8: u64 = 1 << 33;
pub const FEAT_FRAGMENT_SHADER_BARYCENTRIC: u64 = 1 << 34;
pub const FEAT_SHADER_RESOURCE_RESIDENCY: u64 = 1 << 35;
pub const FEAT_FRAGMENT_SHADER_PIXEL_INTERLOCK: u64 = 1 << 36;
pub const FEAT_SHADER_SPLIT_BARRIER: u64 = 1 << 37;
pub const FEAT_GARNET_SWMMAC: u64 = 1 << 38;
pub const FEAT_INT_DOT_PRODUCT: u64 = 1 << 39;
/// Inverted opt-out polarity (0 = `ShaderStorageImageMultisample` enabled, default on RDNA 4).
pub const FEAT_NO_STORAGE_IMAGE_MULTISAMPLE: u64 = 1 << 40;
pub const FEAT_DYNAMIC_RENDERING_LOCAL_READ: u64 = 1 << 41;
pub const FEAT_ATOMIC_FLOAT32: u64 = 1 << 42;
pub const FEAT_ATOMIC_FLOAT32_MINMAX: u64 = 1 << 43;
pub const FEAT_COMPUTE_DERIVATIVES: u64 = 1 << 44;
pub const FEAT_MAINTENANCE8: u64 = 1 << 45;
pub const FEAT_MAXIMAL_RECONVERGENCE: u64 = 1 << 46;
pub const FEAT_SUBGROUP_UNIFORM_CF: u64 = 1 << 47;
pub const FEAT_SHADER_FMA: u64 = 1 << 48;
pub const FEAT_SUBGROUP_ROTATE: u64 = 1 << 49;
pub const FEAT_WORKGROUP_EXPLICIT_LAYOUT: u64 = 1 << 50;
pub const FEAT_SHADER_QUAD_CONTROL: u64 = 1 << 51;
pub const FEAT_ROAA_COLOR: u64 = 1 << 52;
pub const FEAT_ATTACHMENT_FEEDBACK_LOOP: u64 = 1 << 53;
pub const FEAT_SHADER_STENCIL_EXPORT: u64 = 1 << 54;
pub const FEAT_PROVOKING_VERTEX_LAST: u64 = 1 << 55;
pub const FEAT_BORDER_COLOR_SWIZZLE: u64 = 1 << 56;
pub const FEAT_DEPTH_CLAMP_CLIP: u64 = 1 << 57;
pub const FEAT_SHADER_FLOAT64: u64 = 1 << 58;
pub const FEAT_STORAGE_IO16_PC: u64 = 1 << 59;
pub const FEAT_ATOMIC_FLOAT16: u64 = 1 << 60;
pub const FEAT_IMAGE_INT64_ATOMICS: u64 = 1 << 61;

const KNOWN_FEATURE_MASK: u64 = (1 << 62) - 1;
const FEAT_MATRIX_MASK: u64 = FEAT_COOPERATIVE_MATRIX
    | FEAT_SHADER_BFLOAT16
    | FEAT_SHADER_FLOAT8
    | FEAT_SHADER_SPLIT_BARRIER
    | FEAT_GARNET_SWMMAC
    | FEAT_INT_DOT_PRODUCT;

/// Garnet-specific device profile flags outside upstream `metal2vulkan::device::Device`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GarnetProfileExtras {
    pub multi_level_rt: bool,
    pub matrix_feature_bits: u64,
    pub simd_wmma_disabled: bool,
    pub feature_flags_hi: u64,
    pub vk_property_flags: u32,
}

fn parse_simd_wmma_disabled(val: Option<&std::ffi::OsStr>) -> bool {
    val.is_some_and(|v| v == "1")
}

fn simd_wmma_disabled() -> bool {
    parse_simd_wmma_disabled(std::env::var_os("GARNET_NO_SIMD_WMMA").as_deref())
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV4DeviceProfile {
    pub struct_size: u32,
    pub version: u32,
    pub api_version: u32,
    pub max_push_constants_size: u32,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_workgroup_invocations: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroup_size_y: u32,
    pub max_compute_workgroup_size_z: u32,
    pub min_storage_buffer_offset_alignment: u32,
    pub max_storage_buffer_range: u32,
    pub feature_flags: u64,
    pub reserved: u64,
}

impl GarnetxV4DeviceProfile {
    /// Conservative RDNA 4 / RADV baseline profile matching Mesa RADV Vulkan 1.3+.
    pub fn default_radv() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            version: GARNETX_ABI_VERSION,
            api_version: (1 << 22) | (3 << 12),
            max_push_constants_size: 256,
            subgroup_size: 32,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_shared_memory_size: 65536,
            max_compute_workgroup_invocations: 1024,
            max_compute_workgroup_size_x: 1024,
            max_compute_workgroup_size_y: 1024,
            max_compute_workgroup_size_z: 1024,
            min_storage_buffer_offset_alignment: 16,
            max_storage_buffer_range: u32::MAX,
            feature_flags: FEAT_BUFFER_DEVICE_ADDRESS
                | FEAT_SHADER_INT64
                | FEAT_SHADER_FLOAT16
                | FEAT_SHADER_INT16
                | FEAT_SHADER_INT8
                | FEAT_NULL_DESCRIPTOR
                | FEAT_SCALAR_BLOCK_LAYOUT
                | FEAT_SUBGROUP_SIZE_CONTROL
                | FEAT_COMPUTE_FULL_SUBGROUPS
                | FEAT_ZERO_INIT_WORKGROUP_MEM
                | FEAT_PIPELINE_ROBUSTNESS
                | FEAT_ROBUST_BUFFER_ACCESS2
                | FEAT_ROBUST_BUFFER_UAB
                | FEAT_ROBUST_IMAGE_ACCESS2
                | FEAT_STORAGE_IMAGE_READ_WO
                | FEAT_STORAGE_IMAGE_WRITE_WO
                | FEAT_SHADER_RESOURCE_MIN_LOD
                | FEAT_FRAGMENT_STORES_ATOMICS
                | FEAT_VERTEX_STORES_ATOMICS
                | FEAT_DESCRIPTOR_INDEXING
                | FEAT_MAINTENANCE4
                | FEAT_SYNCHRONIZATION2
                | FEAT_VULKAN_MEMORY_MODEL
                | FEAT_STORAGE_16BIT
                | FEAT_STORAGE_8BIT
                | FEAT_INT64_ATOMICS,
            reserved: 0,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.struct_size as usize != size_of::<Self>() {
            return Err(format!(
                "GarnetxV4DeviceProfile struct_size {} != expected {}",
                self.struct_size,
                size_of::<Self>()
            ));
        }
        if self.version != GARNETX_ABI_VERSION {
            return Err(format!(
                "GarnetxV4DeviceProfile version {} != expected {}",
                self.version, GARNETX_ABI_VERSION
            ));
        }
        if self.reserved != 0 {
            return Err("GarnetxV4DeviceProfile reserved field must be 0".to_owned());
        }
        if (self.feature_flags & !KNOWN_FEATURE_MASK) != 0 {
            return Err(format!(
                "GarnetxV4DeviceProfile contains unknown feature bits {:#x}",
                self.feature_flags & !KNOWN_FEATURE_MASK
            ));
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV5DeviceProfile {
    pub struct_size: u32,
    pub version: u32,
    pub api_version: u32,
    pub max_push_constants_size: u32,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_workgroup_invocations: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroup_size_y: u32,
    pub max_compute_workgroup_size_z: u32,
    pub min_storage_buffer_offset_alignment: u32,
    pub max_storage_buffer_range: u32,
    pub feature_flags_lo: u64,
    pub feature_flags_hi: u64,
    pub vk_property_flags: u32,
    pub reserved: u32,
}

impl GarnetxV5DeviceProfile {
    /// Conservative RDNA 4 / RADV baseline v5 profile matching Mesa RADV Vulkan 1.3+.
    pub fn default_radv() -> Self {
        Self::from_v4(&GarnetxV4DeviceProfile::default_radv())
    }

    /// Promote a v4 device profile to ABI v5 with zeroed extension/property words.
    pub fn from_v4(v4: &GarnetxV4DeviceProfile) -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            version: GARNETX_V5_ABI_VERSION,
            api_version: v4.api_version,
            max_push_constants_size: v4.max_push_constants_size,
            subgroup_size: v4.subgroup_size,
            min_subgroup_size: v4.min_subgroup_size,
            max_subgroup_size: v4.max_subgroup_size,
            max_compute_shared_memory_size: v4.max_compute_shared_memory_size,
            max_compute_workgroup_invocations: v4.max_compute_workgroup_invocations,
            max_compute_workgroup_size_x: v4.max_compute_workgroup_size_x,
            max_compute_workgroup_size_y: v4.max_compute_workgroup_size_y,
            max_compute_workgroup_size_z: v4.max_compute_workgroup_size_z,
            min_storage_buffer_offset_alignment: v4.min_storage_buffer_offset_alignment,
            max_storage_buffer_range: v4.max_storage_buffer_range,
            feature_flags_lo: v4.feature_flags,
            feature_flags_hi: 0,
            vk_property_flags: 0,
            reserved: 0,
        }
    }

    /// Lower to the equivalent v4 profile view (after validating v5-specific fields).
    pub fn to_v4(&self) -> GarnetxV4DeviceProfile {
        GarnetxV4DeviceProfile {
            struct_size: size_of::<GarnetxV4DeviceProfile>() as u32,
            version: GARNETX_ABI_VERSION,
            api_version: self.api_version,
            max_push_constants_size: self.max_push_constants_size,
            subgroup_size: self.subgroup_size,
            min_subgroup_size: self.min_subgroup_size,
            max_subgroup_size: self.max_subgroup_size,
            max_compute_shared_memory_size: self.max_compute_shared_memory_size,
            max_compute_workgroup_invocations: self.max_compute_workgroup_invocations,
            max_compute_workgroup_size_x: self.max_compute_workgroup_size_x,
            max_compute_workgroup_size_y: self.max_compute_workgroup_size_y,
            max_compute_workgroup_size_z: self.max_compute_workgroup_size_z,
            min_storage_buffer_offset_alignment: self.min_storage_buffer_offset_alignment,
            max_storage_buffer_range: self.max_storage_buffer_range,
            feature_flags: self.feature_flags_lo,
            reserved: 0,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.struct_size as usize != size_of::<Self>() {
            return Err(format!(
                "GarnetxV5DeviceProfile struct_size {} != expected {}",
                self.struct_size,
                size_of::<Self>()
            ));
        }
        if self.version != GARNETX_V5_ABI_VERSION {
            return Err(format!(
                "GarnetxV5DeviceProfile version {} != expected {}",
                self.version, GARNETX_V5_ABI_VERSION
            ));
        }
        if self.reserved != 0 {
            return Err("GarnetxV5DeviceProfile reserved field must be 0".to_owned());
        }
        if (self.feature_flags_lo & !KNOWN_FEATURE_MASK) != 0 {
            return Err(format!(
                "GarnetxV5DeviceProfile contains unknown feature_flags_lo bits {:#x}",
                self.feature_flags_lo & !KNOWN_FEATURE_MASK
            ));
        }
        if self.feature_flags_hi != 0 {
            return Err(format!(
                "GarnetxV5DeviceProfile contains unknown feature_flags_hi bits {:#x}",
                self.feature_flags_hi
            ));
        }
        if self.vk_property_flags != 0 {
            return Err(format!(
                "GarnetxV5DeviceProfile contains unknown vk_property_flags bits {:#x}",
                self.vk_property_flags
            ));
        }
        Ok(())
    }
}

/// Build a validated `DeviceDescription` and `Device` from `GarnetxV5DeviceProfile`.
pub fn build_device_v5(
    profile: &GarnetxV5DeviceProfile,
) -> Result<(Device, GarnetProfileExtras), String> {
    profile.validate()?;
    let v4 = profile.to_v4();
    let (device, mut extras) = build_device(&v4)?;
    extras.feature_flags_hi = profile.feature_flags_hi;
    extras.vk_property_flags = profile.vk_property_flags;
    Ok((device, extras))
}

fn decode_api_version(raw: u32) -> ApiVersion {
    if raw == 0 {
        return ApiVersion::V1_3;
    }
    let major = (raw >> 22) & 0x7f;
    let minor = (raw >> 12) & 0x3ff;
    ApiVersion { major, minor }
}

fn enable_feature(
    features: &mut BTreeSet<VkFeature>,
    extensions: &mut BTreeSet<VkExtension>,
    api: ApiVersion,
    feat: VkFeature,
) {
    features.insert(feat);
    let exp = feat.exposure();
    if !exp.exposed(api, extensions) {
        if let Some(&ext) = exp.extensions_at(api).first() {
            enable_extension(extensions, api, ext);
        }
    }
}

fn enable_extension(extensions: &mut BTreeSet<VkExtension>, api: ApiVersion, ext: VkExtension) {
    if extensions.insert(ext) {
        for dep in ext.requires(api) {
            enable_extension(extensions, api, dep);
        }
    }
}

/// Build a validated `DeviceDescription` and `Device` from `GarnetxV4DeviceProfile`.
pub fn build_device(
    profile: &GarnetxV4DeviceProfile,
) -> Result<(Device, GarnetProfileExtras), String> {
    build_device_with_simd_wmma_override(profile, simd_wmma_disabled())
}

fn build_device_with_simd_wmma_override(
    profile: &GarnetxV4DeviceProfile,
    no_simd_wmma: bool,
) -> Result<(Device, GarnetProfileExtras), String> {
    profile.validate()?;
    let api = decode_api_version(profile.api_version);
    if api < ApiVersion::V1_2 {
        return Err(format!(
            "Vulkan API version {}.{} is below the required 1.2 floor",
            api.major, api.minor
        ));
    }

    let f = profile.feature_flags;
    let mut desc = DeviceDescription::new(api);
    desc.vendor_id = 0x1002;
    desc.device_type = Some(vk::PhysicalDeviceType::DISCRETE_GPU);
    desc.filter_minmax_single_component_formats = true;
    desc.khr_format_feature_flags2 = api >= ApiVersion::V1_3;

    let mut features = BTreeSet::new();
    let mut extensions = BTreeSet::new();

    // Baseline Vulkan 1.2/1.3 features RADV always supports and the translator's identity domains expect.
    for core_feat in [
        VkFeature::UniformBufferStandardLayout,
        VkFeature::ShaderSubgroupExtendedTypes,
        VkFeature::ImageCubeArray,
        VkFeature::IndependentBlend,
        VkFeature::DualSrcBlend,
        VkFeature::LogicOp,
        VkFeature::AlphaToOne,
        VkFeature::SampleRateShading,
        VkFeature::DepthClamp,
        VkFeature::FillModeNonSolid,
        VkFeature::ShaderClipDistance,
        VkFeature::ShaderCullDistance,
        VkFeature::ShaderTessellationAndGeometryPointSize,
        VkFeature::ShaderOutputLayer,
        VkFeature::ShaderOutputViewportIndex,
        VkFeature::MultiViewport,
        VkFeature::Multiview,
        VkFeature::ShaderDrawParameters,
        VkFeature::DrawIndirectFirstInstance,
        VkFeature::MultiDrawIndirect,
        VkFeature::DrawIndirectCount,
        VkFeature::ShaderImageGatherExtended,
        VkFeature::SamplerAnisotropy,
        VkFeature::SamplerFilterMinmax,
        VkFeature::SamplerMirrorClampToEdge,
        VkFeature::ShaderStorageImageExtendedFormats,
        VkFeature::ShaderDemoteToHelperInvocation,
        VkFeature::ShaderTerminateInvocation,
        VkFeature::ExtendedDynamicState,
        VkFeature::ExtendedDynamicState2,
        VkFeature::RobustImageAccess,
        VkFeature::ShaderUniformBufferArrayDynamicIndexing,
        VkFeature::ShaderSampledImageArrayDynamicIndexing,
        VkFeature::ShaderStorageBufferArrayDynamicIndexing,
        VkFeature::ShaderStorageImageArrayDynamicIndexing,
        VkFeature::ShaderUniformTexelBufferArrayDynamicIndexing,
        VkFeature::ShaderStorageTexelBufferArrayDynamicIndexing,
        VkFeature::ShaderInputAttachmentArrayDynamicIndexing,
    ] {
        enable_feature(&mut features, &mut extensions, api, core_feat);
    }

    if (f & FEAT_BUFFER_DEVICE_ADDRESS) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::BufferDeviceAddress,
        );
    }
    if (f & FEAT_SHADER_INT64) != 0 {
        enable_feature(&mut features, &mut extensions, api, VkFeature::ShaderInt64);
    }
    if (f & FEAT_SHADER_FLOAT16) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ShaderFloat16,
        );
    }
    if (f & FEAT_SHADER_INT16) != 0 {
        enable_feature(&mut features, &mut extensions, api, VkFeature::ShaderInt16);
    }
    if (f & FEAT_SHADER_INT8) != 0 {
        enable_feature(&mut features, &mut extensions, api, VkFeature::ShaderInt8);
    }
    if (f & FEAT_STORAGE_16BIT) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::StorageBuffer16BitAccess,
        );
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::UniformAndStorageBuffer16BitAccess,
        );
    }
    if (f & FEAT_STORAGE_8BIT) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::StorageBuffer8BitAccess,
        );
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::UniformAndStorageBuffer8BitAccess,
        );
    }
    if (f & FEAT_INT64_ATOMICS) != 0 && (f & FEAT_SHADER_INT64) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ShaderBufferInt64Atomics,
        );
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ShaderSharedInt64Atomics,
        );
    }
    if (f & FEAT_NULL_DESCRIPTOR) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::NullDescriptor,
        );
    }
    if (f & FEAT_SCALAR_BLOCK_LAYOUT) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ScalarBlockLayout,
        );
    }
    if (f & FEAT_SUBGROUP_SIZE_CONTROL) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::SubgroupSizeControl,
        );
    }
    if (f & FEAT_COMPUTE_FULL_SUBGROUPS) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ComputeFullSubgroups,
        );
    }
    if (f & FEAT_ZERO_INIT_WORKGROUP_MEM) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ShaderZeroInitializeWorkgroupMemory,
        );
    }
    if (f & FEAT_PIPELINE_ROBUSTNESS) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::PipelineRobustness,
        );
    }
    if (f & FEAT_ROBUST_IMAGE_ACCESS2) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::RobustImageAccess2,
        );
    }
    if (f & FEAT_RAY_QUERY) != 0 && (f & FEAT_ACCEL_STRUCT) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::AccelerationStructure,
        );
        enable_feature(&mut features, &mut extensions, api, VkFeature::RayQuery);
        if (f & FEAT_MULTI_LEVEL_RT) != 0 {
            enable_feature(
                &mut features,
                &mut extensions,
                api,
                VkFeature::MultiLevelAccelerationStructureAmdx,
            );
        }
    }
    if (f & FEAT_MESH_SHADER) != 0 {
        for feat in [VkFeature::TaskShader, VkFeature::MeshShader] {
            enable_feature(&mut features, &mut extensions, api, feat);
        }
    }
    if (f & FEAT_TESSELLATION) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::TessellationShader,
        );
    }
    if (f & FEAT_STORAGE_IMAGE_READ_WO) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ShaderStorageImageReadWithoutFormat,
        );
    }
    if (f & FEAT_STORAGE_IMAGE_WRITE_WO) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ShaderStorageImageWriteWithoutFormat,
        );
    }
    if (f & FEAT_SHADER_RESOURCE_MIN_LOD) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ShaderResourceMinLod,
        );
    }
    if (f & FEAT_FRAGMENT_STORES_ATOMICS) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::FragmentStoresAndAtomics,
        );
    }
    if (f & FEAT_VERTEX_STORES_ATOMICS) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::VertexPipelineStoresAndAtomics,
        );
    }
    if (f & FEAT_DESCRIPTOR_INDEXING) != 0 {
        for di in [
            VkFeature::RuntimeDescriptorArray,
            VkFeature::DescriptorBindingPartiallyBound,
            VkFeature::DescriptorBindingVariableDescriptorCount,
            VkFeature::DescriptorBindingSampledImageUpdateAfterBind,
            VkFeature::DescriptorBindingStorageImageUpdateAfterBind,
            VkFeature::DescriptorBindingStorageBufferUpdateAfterBind,
            VkFeature::DescriptorBindingUniformTexelBufferUpdateAfterBind,
            VkFeature::DescriptorBindingStorageTexelBufferUpdateAfterBind,
            VkFeature::DescriptorBindingUpdateUnusedWhilePending,
            VkFeature::ShaderSampledImageArrayNonUniformIndexing,
            VkFeature::ShaderStorageImageArrayNonUniformIndexing,
            VkFeature::ShaderStorageBufferArrayNonUniformIndexing,
            VkFeature::ShaderUniformTexelBufferArrayNonUniformIndexing,
            VkFeature::ShaderStorageTexelBufferArrayNonUniformIndexing,
        ] {
            enable_feature(&mut features, &mut extensions, api, di);
        }
    }
    if (f & FEAT_MAINTENANCE4) != 0 {
        enable_feature(&mut features, &mut extensions, api, VkFeature::Maintenance4);
    }
    if (f & FEAT_SYNCHRONIZATION2) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::Synchronization2,
        );
    }
    if (f & FEAT_VULKAN_MEMORY_MODEL) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::VulkanMemoryModel,
        );
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::VulkanMemoryModelDeviceScope,
        );
    }
    if (f & FEAT_FRAGMENT_SHADER_BARYCENTRIC) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::FragmentShaderBarycentric,
        );
    }
    if (f & FEAT_SHADER_RESOURCE_RESIDENCY) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ShaderResourceResidency,
        );
    }
    if (f & FEAT_FRAGMENT_SHADER_PIXEL_INTERLOCK) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::FragmentShaderPixelInterlock,
        );
    }
    if (f & FEAT_NO_STORAGE_IMAGE_MULTISAMPLE) == 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ShaderStorageImageMultisample,
        );
    }
    if (f & FEAT_DYNAMIC_RENDERING_LOCAL_READ) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::DynamicRenderingLocalRead,
        );
    }
    if (f & FEAT_COOPERATIVE_MATRIX) != 0 && !no_simd_wmma {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::CooperativeMatrix,
        );
    }
    if (f & FEAT_SHADER_BFLOAT16) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ShaderBFloat16Type,
        );
        if (f & FEAT_COOPERATIVE_MATRIX) != 0 && !no_simd_wmma {
            enable_feature(
                &mut features,
                &mut extensions,
                api,
                VkFeature::ShaderBFloat16CooperativeMatrix,
            );
        }
    }
    if (f & FEAT_SHADER_FLOAT8) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ShaderFloat8,
        );
        if (f & FEAT_COOPERATIVE_MATRIX) != 0 && !no_simd_wmma {
            enable_feature(
                &mut features,
                &mut extensions,
                api,
                VkFeature::ShaderFloat8CooperativeMatrix,
            );
        }
    }

    const EXTENDED_FEATURES: &[(u64, &[VkFeature])] = &[
        (
            FEAT_ATOMIC_FLOAT32,
            &[
                VkFeature::ShaderBufferFloat32Atomics,
                VkFeature::ShaderBufferFloat32AtomicAdd,
                VkFeature::ShaderSharedFloat32Atomics,
                VkFeature::ShaderSharedFloat32AtomicAdd,
                VkFeature::ShaderImageFloat32Atomics,
                VkFeature::ShaderImageFloat32AtomicAdd,
            ],
        ),
        (
            FEAT_ATOMIC_FLOAT32_MINMAX,
            &[
                VkFeature::ShaderBufferFloat32AtomicMinMax,
                VkFeature::ShaderSharedFloat32AtomicMinMax,
                VkFeature::ShaderImageFloat32AtomicMinMax,
            ],
        ),
        (
            FEAT_COMPUTE_DERIVATIVES,
            &[
                VkFeature::ComputeDerivativeGroupLinear,
                VkFeature::ComputeDerivativeGroupQuads,
            ],
        ),
        (FEAT_MAINTENANCE8, &[VkFeature::Maintenance8]),
        (
            FEAT_MAXIMAL_RECONVERGENCE,
            &[VkFeature::ShaderMaximalReconvergence],
        ),
        (
            FEAT_SUBGROUP_UNIFORM_CF,
            &[VkFeature::ShaderSubgroupUniformControlFlow],
        ),
        (
            FEAT_SHADER_FMA,
            &[VkFeature::ShaderFmaFloat32, VkFeature::ShaderFmaFloat16],
        ),
        (
            FEAT_SUBGROUP_ROTATE,
            &[
                VkFeature::ShaderSubgroupRotate,
                VkFeature::ShaderSubgroupRotateClustered,
            ],
        ),
        (
            FEAT_WORKGROUP_EXPLICIT_LAYOUT,
            &[
                VkFeature::WorkgroupMemoryExplicitLayout,
                VkFeature::WorkgroupMemoryExplicitLayout8BitAccess,
                VkFeature::WorkgroupMemoryExplicitLayout16BitAccess,
                VkFeature::WorkgroupMemoryExplicitLayoutScalarBlockLayout,
            ],
        ),
        (
            FEAT_ROAA_COLOR,
            &[VkFeature::RasterizationOrderColorAttachmentAccess],
        ),
        (
            FEAT_ATTACHMENT_FEEDBACK_LOOP,
            &[VkFeature::AttachmentFeedbackLoopLayout],
        ),
        (
            FEAT_PROVOKING_VERTEX_LAST,
            &[VkFeature::ProvokingVertexLast],
        ),
        (
            FEAT_BORDER_COLOR_SWIZZLE,
            &[
                VkFeature::BorderColorSwizzle,
                VkFeature::BorderColorSwizzleFromImage,
            ],
        ),
        (
            FEAT_DEPTH_CLAMP_CLIP,
            &[VkFeature::DepthClampControl, VkFeature::DepthClipEnable],
        ),
        (FEAT_SHADER_FLOAT64, &[VkFeature::ShaderFloat64]),
        (
            FEAT_STORAGE_IO16_PC,
            &[
                VkFeature::StorageInputOutput16,
                VkFeature::StoragePushConstant8,
                VkFeature::StoragePushConstant16,
            ],
        ),
    ];
    for &(flag, feats) in EXTENDED_FEATURES {
        if (f & flag) != 0 {
            for &feat in feats {
                enable_feature(&mut features, &mut extensions, api, feat);
            }
        }
    }
    if (f & FEAT_SHADER_QUAD_CONTROL) != 0 && (f & FEAT_MAXIMAL_RECONVERGENCE) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ShaderQuadControl,
        );
    }
    if (f & FEAT_SHADER_STENCIL_EXPORT) != 0 {
        enable_extension(&mut extensions, api, VkExtension::ExtShaderStencilExport);
    }
    if (f & FEAT_ATOMIC_FLOAT16) != 0 && (f & FEAT_SHADER_FLOAT16) != 0 {
        for feat in [
            VkFeature::ShaderBufferFloat16Atomics,
            VkFeature::ShaderBufferFloat16AtomicAdd,
            VkFeature::ShaderSharedFloat16Atomics,
            VkFeature::ShaderSharedFloat16AtomicAdd,
            VkFeature::ShaderSharedFloat16AtomicMinMax,
        ] {
            enable_feature(&mut features, &mut extensions, api, feat);
        }
    }
    if (f & FEAT_IMAGE_INT64_ATOMICS) != 0 && (f & FEAT_SHADER_INT64) != 0 {
        enable_feature(
            &mut features,
            &mut extensions,
            api,
            VkFeature::ShaderImageInt64Atomics,
        );
    }

    desc.features = features;
    desc.extensions = extensions;

    let wg_x = if profile.max_compute_workgroup_size_x > 0 {
        profile.max_compute_workgroup_size_x
    } else {
        1024
    };
    let wg_y = if profile.max_compute_workgroup_size_y > 0 {
        profile.max_compute_workgroup_size_y
    } else {
        1024
    };
    let wg_z = if profile.max_compute_workgroup_size_z > 0 {
        profile.max_compute_workgroup_size_z
    } else {
        1024
    };
    let max_push = if profile.max_push_constants_size > 0 {
        profile.max_push_constants_size
    } else {
        256
    };
    let shared_mem = if profile.max_compute_shared_memory_size > 0 {
        profile.max_compute_shared_memory_size
    } else {
        65536
    };
    let max_invoc = if profile.max_compute_workgroup_invocations > 0 {
        profile.max_compute_workgroup_invocations
    } else {
        1024
    };
    let min_ssbo_align = if profile.min_storage_buffer_offset_alignment > 0 {
        u64::from(profile.min_storage_buffer_offset_alignment)
    } else {
        16
    };
    let max_ssbo_range = if profile.max_storage_buffer_range > 0 {
        profile.max_storage_buffer_range
    } else {
        u32::MAX
    };

    let mut limits = Limits::default();
    limits.max_compute_work_group_size = [wg_x, wg_y, wg_z];
    limits.max_compute_work_group_count = [65535, 65535, 65535];
    limits.max_compute_work_group_invocations = max_invoc;
    limits.max_compute_shared_memory_size = shared_mem;
    limits.max_push_constants_size = max_push;
    limits.max_push_descriptors = 32;
    limits.max_bound_descriptor_sets = 32;
    limits.max_per_stage_descriptor_samplers = 1_000_000;
    limits.max_per_stage_descriptor_uniform_buffers = 1_000_000;
    limits.max_per_stage_descriptor_storage_buffers = 1_000_000;
    limits.max_per_stage_descriptor_sampled_images = 1_000_000;
    limits.max_per_stage_descriptor_storage_images = 1_000_000;
    limits.max_per_stage_descriptor_input_attachments = 1_000_000;
    limits.max_per_stage_resources = 1_000_000;
    limits.max_descriptor_set_samplers = 1_000_000;
    limits.max_descriptor_set_uniform_buffers = 1_000_000;
    limits.max_descriptor_set_storage_buffers = 1_000_000;
    limits.max_descriptor_set_sampled_images = 1_000_000;
    limits.max_descriptor_set_storage_images = 1_000_000;
    limits.max_descriptor_set_input_attachments = 1_000_000;
    limits.max_descriptor_set_update_after_bind_samplers = 1_000_000;
    limits.max_descriptor_set_update_after_bind_sampled_images = 1_000_000;
    limits.max_descriptor_set_update_after_bind_storage_images = 1_000_000;
    limits.max_per_stage_descriptor_update_after_bind_samplers = 1_000_000;
    limits.max_per_stage_descriptor_update_after_bind_sampled_images = 1_000_000;
    limits.max_per_stage_descriptor_update_after_bind_storage_images = 1_000_000;
    limits.max_per_stage_update_after_bind_resources = 1_000_000;
    limits.max_per_stage_descriptor_update_after_bind_storage_buffers = 1_000_000;
    limits.max_descriptor_set_update_after_bind_storage_buffers = 1_000_000;
    limits.max_storage_buffer_range = max_ssbo_range;
    limits.max_uniform_buffer_range = 65536;
    limits.min_storage_buffer_offset_alignment = min_ssbo_align;
    limits.min_uniform_buffer_offset_alignment = 16;
    limits.min_texel_buffer_offset_alignment = 16;
    limits.max_texel_buffer_elements = 134_217_728;
    limits.max_sampler_lod_bias_bits = 16.0f32.to_bits();
    limits.max_sampler_anisotropy_bits = 16.0f32.to_bits();
    limits.min_texel_offset = -32;
    limits.max_texel_offset = 31;
    limits.min_texel_gather_offset = -32;
    limits.max_texel_gather_offset = 31;
    limits.min_interpolation_offset_bits = (-2.0f32).to_bits();
    limits.max_interpolation_offset_bits = 1.0f32.to_bits();
    limits.max_image_dimension_1d = 16384;
    limits.max_image_dimension_2d = 16384;
    limits.max_image_dimension_3d = 16384;
    limits.max_image_dimension_cube = 16384;
    limits.max_image_array_layers = 8192;
    limits.max_vertex_input_attributes = 32;
    limits.max_vertex_input_bindings = 32;
    limits.max_vertex_input_attribute_offset = 2047;
    limits.max_vertex_input_binding_stride = 2048;
    limits.max_vertex_output_components = 128;
    limits.max_tessellation_generation_level = if (f & FEAT_TESSELLATION) != 0 { 64 } else { 0 };
    limits.max_tessellation_evaluation_output_components =
        if (f & FEAT_TESSELLATION) != 0 { 128 } else { 0 };
    limits.max_tessellation_patch_size = if (f & FEAT_TESSELLATION) != 0 { 32 } else { 0 };
    limits.max_fragment_input_components = 128;
    limits.max_fragment_output_attachments = 8;
    limits.max_fragment_dual_src_attachments = 1;
    limits.max_fragment_combined_output_resources = 8;
    limits.max_color_attachments = 8;
    limits.max_clip_distances = 8;
    limits.max_cull_distances = 8;
    limits.max_combined_clip_and_cull_distances = 8;
    limits.max_vertex_attrib_divisor = u32::MAX;
    if (f & FEAT_ACCEL_STRUCT) != 0 {
        limits.max_per_stage_descriptor_acceleration_structures = 1_000_000;
        limits.max_descriptor_set_acceleration_structures = 1_000_000;
    }
    let samples = vk::SampleCountFlags::COUNT_1
        | vk::SampleCountFlags::COUNT_2
        | vk::SampleCountFlags::COUNT_4
        | vk::SampleCountFlags::COUNT_8;
    limits.framebuffer_color_sample_counts = samples;
    limits.framebuffer_depth_sample_counts = samples;
    limits.framebuffer_integer_color_sample_counts = samples;
    limits.framebuffer_stencil_sample_counts = samples;
    limits.framebuffer_no_attachments_sample_counts = samples;
    limits.storage_image_sample_counts = samples;
    limits.max_multiview_view_count = 8;
    limits.max_multiview_instance_index = (1 << 27) - 1;
    limits.max_framebuffer_width = 16384;
    limits.max_framebuffer_height = 16384;
    limits.max_framebuffer_layers = 8192;
    limits.max_draw_indexed_index_value = u32::MAX;
    limits.supported_depth_resolve_modes = vk::ResolveModeFlags::SAMPLE_ZERO
        | vk::ResolveModeFlags::AVERAGE
        | vk::ResolveModeFlags::MIN
        | vk::ResolveModeFlags::MAX;
    limits.supported_stencil_resolve_modes =
        vk::ResolveModeFlags::SAMPLE_ZERO | vk::ResolveModeFlags::MIN | vk::ResolveModeFlags::MAX;
    limits.independent_resolve_none = true;
    limits.independent_resolve = true;
    limits.max_point_size = 8191;
    limits.line_width_range_bits = [1.0f32.to_bits(), 8.0f32.to_bits()];
    limits.line_width_granularity_bits = 0.125f32.to_bits();
    limits.strict_lines = false;
    limits.sub_pixel_precision_bits = 8;
    limits.robust_buffer_access2 = (f & FEAT_ROBUST_BUFFER_ACCESS2) != 0;
    limits.robust_buffer_access_update_after_bind = (f & FEAT_ROBUST_BUFFER_UAB) != 0;
    limits.robust_storage_buffer_access_size_alignment = if (f & FEAT_ROBUST_BUFFER_ACCESS2) != 0 {
        4
    } else {
        0
    };
    if (f & FEAT_MESH_SHADER) != 0 {
        let mut mesh = MeshLimits::default();
        mesh.max_task_work_group_total_count = 1 << 22;
        mesh.max_task_work_group_count = [65535, 65535, 65535];
        mesh.max_task_work_group_invocations = 1024;
        mesh.max_task_work_group_size = [1024, 1024, 1024];
        mesh.max_task_payload_size = 16384;
        mesh.max_task_shared_memory_size = 65536;
        mesh.max_task_payload_and_shared_memory_size = 65536;
        mesh.max_mesh_work_group_total_count = 1 << 22;
        mesh.max_mesh_work_group_count = [65535, 65535, 65535];
        mesh.max_mesh_work_group_invocations = 256;
        mesh.max_mesh_work_group_size = [256, 256, 256];
        mesh.max_mesh_shared_memory_size = 28672;
        mesh.max_mesh_payload_and_shared_memory_size = 45056;
        mesh.max_mesh_output_memory_size = 32768;
        mesh.max_mesh_payload_and_output_memory_size = 49152;
        mesh.max_mesh_output_components = 128;
        mesh.max_mesh_output_vertices = 256;
        mesh.max_mesh_output_primitives = 256;
        mesh.max_mesh_output_layers = 8;
        mesh.max_mesh_multiview_view_count = 8;
        limits.mesh = mesh;
    }
    desc.limits = limits;

    let sg_size = if profile.subgroup_size > 0 {
        profile.subgroup_size
    } else {
        32
    };
    let sg_min = if profile.min_subgroup_size > 0 {
        profile.min_subgroup_size
    } else {
        32
    };
    let sg_max = if profile.max_subgroup_size > 0 {
        profile.max_subgroup_size
    } else {
        64
    };
    let mut sg = SubgroupProperties::default();
    sg.size = sg_size;
    sg.supported_stages = vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::FRAGMENT
        | vk::ShaderStageFlags::COMPUTE;
    if (f & FEAT_MESH_SHADER) != 0 {
        sg.supported_stages |= vk::ShaderStageFlags::TASK_EXT | vk::ShaderStageFlags::MESH_EXT;
    }
    sg.supported_operations = vk::SubgroupFeatureFlags::BASIC
        | vk::SubgroupFeatureFlags::VOTE
        | vk::SubgroupFeatureFlags::ARITHMETIC
        | vk::SubgroupFeatureFlags::BALLOT
        | vk::SubgroupFeatureFlags::SHUFFLE
        | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
        | vk::SubgroupFeatureFlags::CLUSTERED
        | vk::SubgroupFeatureFlags::QUAD;
    sg.quad_operations_in_all_stages = true;
    sg.min_size = sg_min;
    sg.max_size = sg_max;
    sg.max_compute_workgroup_subgroups = (max_invoc / sg_min.max(1)).max(1);
    sg.required_size_stages = vk::ShaderStageFlags::COMPUTE;
    desc.subgroup = sg;

    let mut fc = FloatControls::default();
    let mut radv_width = FloatWidthControls::default();
    radv_width.denorm_preserve = true;
    radv_width.denorm_flush_to_zero = true;
    radv_width.rounding_rte = true;
    radv_width.rounding_rtz = true;
    radv_width.signed_zero_inf_nan_preserve = true;
    fc.f16 = radv_width;
    fc.f32 = radv_width;
    fc.f64 = radv_width;
    fc.denorm_independence = Independence::All;
    fc.rounding_independence = Independence::All;
    desc.float_controls = fc;

    // Populate RADV format support for all formats exposed at this API version.
    let mut formats = FormatSupport::default();
    let img_bits = vk::FormatFeatureFlags2::SAMPLED_IMAGE
        | vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR
        | vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_MINMAX
        | vk::FormatFeatureFlags2::STORAGE_IMAGE
        | vk::FormatFeatureFlags2::STORAGE_IMAGE_ATOMIC
        | vk::FormatFeatureFlags2::COLOR_ATTACHMENT
        | vk::FormatFeatureFlags2::COLOR_ATTACHMENT_BLEND
        | vk::FormatFeatureFlags2::DEPTH_STENCIL_ATTACHMENT
        | vk::FormatFeatureFlags2::STORAGE_READ_WITHOUT_FORMAT
        | vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT;
    let buf_bits = vk::FormatFeatureFlags2::VERTEX_BUFFER
        | vk::FormatFeatureFlags2::UNIFORM_TEXEL_BUFFER
        | vk::FormatFeatureFlags2::STORAGE_TEXEL_BUFFER
        | vk::FormatFeatureFlags2::STORAGE_TEXEL_BUFFER_ATOMIC
        | vk::FormatFeatureFlags2::STORAGE_READ_WITHOUT_FORMAT
        | vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT;
    for fmt in FormatSupport::queries_for(api, &desc.extensions) {
        let mut props = FormatProperties::default();
        props.linear_tiling = img_bits;
        props.optimal_tiling = img_bits;
        props.buffer = buf_bits;
        props.color_attachment_sample_counts = samples;
        formats.formats.insert(fmt, props);
    }
    desc.formats = formats;
    // Do not hardcode a 16 GiB ceiling: BDA-capable RDNA4 SKUs (including 32 GiB R9700)
    // address buffers past 16 GiB via 64-bit PhysicalStorageBuffer addresses; without BDA
    // honor the caller-supplied max_storage_buffer_range.
    let alloc_cap = if (f & FEAT_BUFFER_DEVICE_ADDRESS) != 0 {
        (64u64 << 30).max(u64::from(max_ssbo_range))
    } else {
        u64::from(max_ssbo_range)
    };
    desc.allocation = AllocationLimits::new(alloc_cap, alloc_cap);

    let extras = GarnetProfileExtras {
        multi_level_rt: (f & FEAT_MULTI_LEVEL_RT) != 0,
        matrix_feature_bits: f & FEAT_MATRIX_MASK,
        simd_wmma_disabled: no_simd_wmma,
        feature_flags_hi: 0,
        vk_property_flags: 0,
    };
    let device = Device::from_queries(desc, DevicePolicy::default()).map_err(|e| e.to_string())?;
    Ok((device, extras))
}

fn profile_fingerprint_with_wmma_version(
    device: &Device,
    extras: GarnetProfileExtras,
    wmma_version: u32,
) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let base = device.profile().fingerprint();
    let mut hasher = Sha256::new();
    hasher.update(b"garnetx-v4-profile\0");
    hasher.update(GARNETX_ABI_VERSION.to_le_bytes());
    hasher.update(base);
    hasher.update([u8::from(extras.multi_level_rt)]);
    hasher.update(b"wmma-v\0");
    hasher.update(wmma_version.to_le_bytes());
    hasher.update((extras.matrix_feature_bits & FEAT_MATRIX_MASK).to_le_bytes());
    hasher.update([u8::from(extras.simd_wmma_disabled)]);
    hasher.finalize().into()
}

/// Computes the 32-byte ABI v4 device profile fingerprint, folding Garnet-specific extension
/// flags (RT-MLAS `multi_level_rt`, cooperative-matrix feature bits) and `WMMA_VERSION`
/// into the upstream `DeviceProfile::fingerprint()`.
pub fn profile_fingerprint_bytes(device: &Device, extras: GarnetProfileExtras) -> [u8; 32] {
    profile_fingerprint_with_wmma_version(device, extras, garnet_wmma_spv::WMMA_VERSION)
}

/// Computes the 32-byte ABI v5 device profile fingerprint, folding the v4 profile fingerprint
/// together with ABI v5 extension/property words.
pub fn profile_fingerprint_v5_bytes(device: &Device, extras: GarnetProfileExtras) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let v4 = profile_fingerprint_bytes(device, extras);
    let mut hasher = Sha256::new();
    hasher.update(b"garnetx-v5-profile\0");
    hasher.update(GARNETX_V5_ABI_VERSION.to_le_bytes());
    hasher.update(v4);
    hasher.update(extras.feature_flags_hi.to_le_bytes());
    hasher.update(extras.vk_property_flags.to_le_bytes());
    hasher.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprint_changes_on_matrix_feature_bits_and_wmma_version() {
        let base_p = GarnetxV4DeviceProfile::default_radv();
        let (dev_base, ex_base) = build_device(&base_p).expect("baseline profile");
        let fp_base = profile_fingerprint_bytes(&dev_base, ex_base);

        // Bumping WMMA_VERSION must invalidate the fingerprint.
        let fp_bumped = profile_fingerprint_with_wmma_version(
            &dev_base,
            ex_base,
            garnet_wmma_spv::WMMA_VERSION.wrapping_add(1),
        );
        assert_ne!(
            fp_base, fp_bumped,
            "WMMA_VERSION must fold into fingerprint"
        );

        // Each extended feature bit (17, 31..=61) must validate and yield a distinct fingerprint.
        let mut seen = vec![fp_base];
        for bit in [
            FEAT_MESH_SHADER,
            FEAT_COOPERATIVE_MATRIX,
            FEAT_SHADER_BFLOAT16,
            FEAT_SHADER_FLOAT8,
            FEAT_FRAGMENT_SHADER_BARYCENTRIC,
            FEAT_SHADER_RESOURCE_RESIDENCY,
            FEAT_FRAGMENT_SHADER_PIXEL_INTERLOCK,
            FEAT_SHADER_SPLIT_BARRIER,
            FEAT_GARNET_SWMMAC,
            FEAT_INT_DOT_PRODUCT,
            FEAT_NO_STORAGE_IMAGE_MULTISAMPLE,
            FEAT_DYNAMIC_RENDERING_LOCAL_READ,
            FEAT_ATOMIC_FLOAT32,
            FEAT_ATOMIC_FLOAT32_MINMAX,
            FEAT_COMPUTE_DERIVATIVES,
            FEAT_MAINTENANCE8,
            FEAT_MAXIMAL_RECONVERGENCE,
            FEAT_SUBGROUP_UNIFORM_CF,
            FEAT_SHADER_FMA,
            FEAT_SUBGROUP_ROTATE,
            FEAT_WORKGROUP_EXPLICIT_LAYOUT,
            FEAT_MAXIMAL_RECONVERGENCE | FEAT_SHADER_QUAD_CONTROL,
            FEAT_ROAA_COLOR,
            FEAT_ATTACHMENT_FEEDBACK_LOOP,
            FEAT_SHADER_STENCIL_EXPORT,
            FEAT_PROVOKING_VERTEX_LAST,
            FEAT_BORDER_COLOR_SWIZZLE,
            FEAT_DEPTH_CLAMP_CLIP,
            FEAT_SHADER_FLOAT64,
            FEAT_STORAGE_IO16_PC,
            FEAT_ATOMIC_FLOAT16,
            FEAT_IMAGE_INT64_ATOMICS,
            FEAT_COOPERATIVE_MATRIX | FEAT_SHADER_BFLOAT16 | FEAT_SHADER_FLOAT8,
        ] {
            let mut p = base_p;
            p.feature_flags |= bit;
            let (dev, ex) = build_device(&p).expect("feature profile");
            let fp = profile_fingerprint_bytes(&dev, ex);
            assert!(
                !seen.contains(&fp),
                "feature bit {bit:#x} did not change profile fingerprint"
            );
            seen.push(fp);
        }

        // All 62 known feature bits enabled together must succeed and satisfy Device::from_queries.
        let mut all_p = base_p;
        all_p.feature_flags = KNOWN_FEATURE_MASK;
        let (all_dev, all_ex) = build_device(&all_p).expect("all 62 feature bits must validate");
        assert!(all_dev
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::TaskShader));
        assert!(all_dev
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::MeshShader));
        assert!(all_dev
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::ShaderBufferFloat32AtomicAdd));
        assert!(all_dev
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::ShaderBufferFloat16AtomicAdd));
        assert!(all_dev
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::ShaderImageInt64Atomics));
        assert!(all_dev
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::ShaderQuadControl));
        assert!(all_dev
            .profile()
            .enabled()
            .extensions
            .contains(&VkExtension::ExtShaderStencilExport));
        assert!(!seen.contains(&profile_fingerprint_bytes(&all_dev, all_ex)));

        // Unknown feature bits above bit 61 remain rejected.
        let mut bad = base_p;
        bad.feature_flags |= 1u64 << 62;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn fragment_shader_pixel_interlock_enables_rog_feature_and_extension() {
        let base_p = GarnetxV4DeviceProfile::default_radv();
        let (dev_off, _) = build_device(&base_p).expect("baseline profile");
        assert!(
            !dev_off
                .profile()
                .enabled()
                .features
                .contains(&VkFeature::FragmentShaderPixelInterlock),
            "pixel interlock must stay off unless feature bit 36 is set"
        );
        assert!(!dev_off.profile().fragment().pixel_interlock);

        let mut on_p = base_p;
        on_p.feature_flags |= FEAT_FRAGMENT_SHADER_PIXEL_INTERLOCK;
        let (dev_on, _) = build_device(&on_p).expect("pixel interlock profile");
        assert!(
            dev_on
                .profile()
                .enabled()
                .features
                .contains(&VkFeature::FragmentShaderPixelInterlock),
            "bit 36 must enable VkFeature::FragmentShaderPixelInterlock"
        );
        assert!(
            dev_on
                .profile()
                .enabled()
                .extensions
                .contains(&VkExtension::ExtFragmentShaderInterlock),
            "bit 36 must enable VK_EXT_fragment_shader_interlock"
        );
        assert!(dev_on.profile().fragment().pixel_interlock);
    }

    #[test]
    fn allocation_limits_support_32_gib_skus_and_honor_storage_buffer_range() {
        let mut p = GarnetxV4DeviceProfile::default_radv();
        p.max_storage_buffer_range = 2u32 << 30;
        let (dev, _) = build_device(&p).expect("default RADV profile");
        assert!(
            dev.metal_properties().max_buffer_length >= 32u64 << 30,
            "BDA profile must not cap max_buffer_length below 32 GiB R9700 VRAM"
        );
        assert_eq!(dev.profile().limits().max_storage_buffer_range, 2u32 << 30);

        let mut no_bda = p;
        no_bda.feature_flags &= !FEAT_BUFFER_DEVICE_ADDRESS;
        assert!(build_device(&no_bda).is_err());
    }

    #[test]
    fn cooperative_matrix_default_on_and_kill_switch_disables() {
        use std::ffi::OsStr;

        assert!(!parse_simd_wmma_disabled(None));
        assert!(!parse_simd_wmma_disabled(Some(OsStr::new("0"))));
        assert!(parse_simd_wmma_disabled(Some(OsStr::new("1"))));

        let mut p = GarnetxV4DeviceProfile::default_radv();
        p.feature_flags |= FEAT_COOPERATIVE_MATRIX | FEAT_SHADER_BFLOAT16 | FEAT_SHADER_FLOAT8;

        let (dev_on, ex_on) =
            build_device_with_simd_wmma_override(&p, parse_simd_wmma_disabled(None))
                .expect("wmma enabled");
        assert!(!ex_on.simd_wmma_disabled);
        assert!(dev_on
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::CooperativeMatrix));
        assert!(dev_on
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::ShaderBFloat16Type));
        assert!(dev_on
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::ShaderBFloat16CooperativeMatrix));
        assert!(dev_on
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::ShaderFloat8));
        assert!(dev_on
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::ShaderFloat8CooperativeMatrix));
        let fp_on = profile_fingerprint_bytes(&dev_on, ex_on);

        let (dev_off, ex_off) = build_device_with_simd_wmma_override(
            &p,
            parse_simd_wmma_disabled(Some(OsStr::new("1"))),
        )
        .expect("wmma kill-switched");
        assert!(ex_off.simd_wmma_disabled);
        assert!(!dev_off
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::CooperativeMatrix));
        assert!(!dev_off
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::ShaderBFloat16CooperativeMatrix));
        assert!(dev_off
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::ShaderBFloat16Type));
        assert!(!dev_off
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::ShaderFloat8CooperativeMatrix));
        assert!(dev_off
            .profile()
            .enabled()
            .features
            .contains(&VkFeature::ShaderFloat8));
        let fp_off = profile_fingerprint_bytes(&dev_off, ex_off);
        assert_ne!(
            fp_on, fp_off,
            "kill-switch must invalidate cache fingerprint"
        );
    }

    #[test]
    fn baseline_radv_profile_enables_logic_op_and_core_opengl_features() {
        let p = GarnetxV4DeviceProfile::default_radv();
        let (dev, _) = build_device(&p).expect("default RADV profile");
        let enabled = &dev.profile().enabled().features;
        for feat in [
            VkFeature::LogicOp,
            VkFeature::AlphaToOne,
            VkFeature::ExtendedDynamicState2,
            VkFeature::ShaderTessellationAndGeometryPointSize,
        ] {
            assert!(
                enabled.contains(&feat),
                "default RADV profile must enable {feat:?}"
            );
        }
    }
}
