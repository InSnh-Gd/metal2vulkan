//! Thread-safe C11 ABI (`gm2vrt_*`) over `metal2vulkan-runtime`.
//!
//! Every exported symbol catches panics at the FFI boundary, validates pointers and struct sizes,
//! and records structured error/refusal details into thread-local storage readable via
//! `gm2vrt_last_error`.

#![allow(clippy::missing_safety_doc)]

pub mod air_inspect;
pub mod device_profile;
mod metadata;
pub mod pipeline_compile;
pub mod rt_pipeline;
pub mod shader_compiler;

pub use pipeline_compile::*;
pub use shader_compiler::*;

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr;
use std::slice;
use std::time::Duration;

use ash::vk::{self, Handle};
use metal2vulkan_runtime::{
    clamp_indirect_count, clamp_mesh_threadgroups, clamp_mesh_threads, lower_pass_chain,
    plan_tensor_copy, AccelerationStructure, Block, Buffer, CommandBuffer, CommandBufferStatus,
    CommandQueue, Device, DeviceOptions, DrmModifierImageSpec, DrmModifierPlaneLayout, Error,
    Event, ExternalTimelineSemaphore, Fence, GrbaArchive, GrbaEntry, GrbaEntryKind,
    ImportedDrmImage, Instance, IntersectionEntry, IntersectionFunctionTable,
    IntersectionFunctionTableDescriptor, Library, MemoryClass, MeshCapabilities,
    Mtl4CommandAllocator, Mtl4CommandQueue, Mtl4Compiler, Mtl4PipelineDataSetSerializer,
    PassChainFlag, RefusalBasis, RtCapabilities, SbtLayout, SharedEvent, Tensor, TensorDataType,
    TensorDescriptor, MAX_TENSOR_RANK,
};

pub const GM2VRT_ABI_VERSION: u32 = 2;
pub const GM2VRT_MAX_ERROR_MSG: usize = 512;
pub const GM2VRT_MAX_DRM_PLANES: usize = 4;

pub const GM2VRT_OK: i32 = 0;
pub const GM2VRT_ERR_INVALID_ARG: i32 = -1;
pub const GM2VRT_ERR_NULL_HANDLE: i32 = -2;
pub const GM2VRT_ERR_BELOW_FLOOR: i32 = -3;
pub const GM2VRT_ERR_VULKAN: i32 = -4;
pub const GM2VRT_ERR_REFUSED: i32 = -5;
pub const GM2VRT_ERR_LIMIT: i32 = -6;
pub const GM2VRT_ERR_UNSUPPORTED_GAP: i32 = -7;
pub const GM2VRT_ERR_TRANSLATION: i32 = -8;
pub const GM2VRT_ERR_QUIESCED: i32 = -9;
pub const GM2VRT_ERR_NO_SUCH_BLOCK: i32 = -10;
pub const GM2VRT_ERR_FEATURE_MISSING: i32 = -11;
pub const GM2VRT_ERR_LOADER: i32 = -12;
pub const GM2VRT_ERR_IO: i32 = -13;
pub const GM2VRT_ERR_INTERNAL_PANIC: i32 = -99;

pub const GM2VRT_BASIS_NONE: u32 = 0;
pub const GM2VRT_BASIS_METAL_MEASURED: u32 = 1;
pub const GM2VRT_BASIS_METAL_DOCUMENTED: u32 = 2;
pub const GM2VRT_BASIS_METAL_TAKES: u32 = 3;
pub const GM2VRT_BASIS_DEVICE: u32 = 4;
pub const GM2VRT_BASIS_OURS: u32 = 5;
pub const GM2VRT_BASIS_UNKNOWN: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Gm2vrtErrorInfo {
    pub status: i32,
    pub basis: u32,
    pub vk_result: i32,
    pub reserved: u32,
    pub message: [u8; GM2VRT_MAX_ERROR_MSG],
}

impl Default for Gm2vrtErrorInfo {
    fn default() -> Self {
        Self {
            status: GM2VRT_OK,
            basis: GM2VRT_BASIS_NONE,
            vk_result: 0,
            reserved: 0,
            message: [0; GM2VRT_MAX_ERROR_MSG],
        }
    }
}

thread_local! {
    static LAST_ERROR: RefCell<Gm2vrtErrorInfo> = RefCell::new(Gm2vrtErrorInfo::default());
}

fn write_error(status: i32, basis: u32, vk_result: i32, msg: &str) -> i32 {
    let mut info = Gm2vrtErrorInfo {
        status,
        basis,
        vk_result,
        reserved: 0,
        message: [0; GM2VRT_MAX_ERROR_MSG],
    };
    let bytes = msg.as_bytes();
    let copy_len = bytes.len().min(GM2VRT_MAX_ERROR_MSG - 1);
    info.message[..copy_len].copy_from_slice(&bytes[..copy_len]);
    info.message[copy_len] = 0;
    LAST_ERROR.with(|slot| *slot.borrow_mut() = info);
    status
}

fn basis_code(basis: Option<RefusalBasis>) -> u32 {
    match basis {
        None => GM2VRT_BASIS_NONE,
        Some(RefusalBasis::MetalMeasured) => GM2VRT_BASIS_METAL_MEASURED,
        Some(RefusalBasis::MetalDocumented) => GM2VRT_BASIS_METAL_DOCUMENTED,
        Some(RefusalBasis::Device) => GM2VRT_BASIS_DEVICE,
        Some(RefusalBasis::Ours) => GM2VRT_BASIS_OURS,
        Some(_) => GM2VRT_BASIS_UNKNOWN,
    }
}

fn record_runtime_error(err: Error) -> i32 {
    let basis = basis_code(err.basis());
    let (status, vk_res) = match &err {
        Error::Loader(_) => (GM2VRT_ERR_LOADER, 0),
        Error::NoDirectDriverLoading => (GM2VRT_ERR_FEATURE_MISSING, 0),
        Error::BelowFloor(_) => (GM2VRT_ERR_BELOW_FLOOR, 0),
        Error::Vulkan { result, .. } => {
            if *result == vk::Result::ERROR_FEATURE_NOT_PRESENT {
                (GM2VRT_ERR_FEATURE_MISSING, result.as_raw())
            } else {
                (GM2VRT_ERR_VULKAN, result.as_raw())
            }
        }
        Error::Refused(_) => (GM2VRT_ERR_REFUSED, 0),
        Error::Limit(_) => (GM2VRT_ERR_LIMIT, 0),
        Error::NoSuchBlock(_) => (GM2VRT_ERR_NO_SUCH_BLOCK, 0),
        Error::Thread(_) | Error::Fd(_) => (GM2VRT_ERR_IO, 0),
        Error::Translation { .. } => (GM2VRT_ERR_TRANSLATION, 0),
        Error::Unsupported(_) | Error::StageUnfilled(_) => (GM2VRT_ERR_UNSUPPORTED_GAP, 0),
        Error::Quiesced => (GM2VRT_ERR_QUIESCED, 0),
        _ => (GM2VRT_ERR_VULKAN, 0),
    };
    write_error(status, basis, vk_res, &err.to_string())
}

fn ffi_guard(f: impl FnOnce() -> i32) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(_) => write_error(
            GM2VRT_ERR_INTERNAL_PANIC,
            GM2VRT_BASIS_OURS,
            0,
            "internal panic caught at gm2vrt FFI boundary",
        ),
    }
}

/* Opaque handle wrapper structs. */
pub struct Gm2vrtInstance(Instance);
pub struct Gm2vrtDevice(Device);
pub struct Gm2vrtBlock(Block);
pub struct Gm2vrtBuffer(Buffer);
pub struct Gm2vrtEvent(Event);
pub struct Gm2vrtSharedEvent(SharedEvent);
#[allow(dead_code)]
pub struct Gm2vrtFence(Fence);
pub struct Gm2vrtLibrary(Library);
pub struct Gm2vrtQueue(CommandQueue);
pub struct Gm2vrtCommandBuffer(CommandBuffer);
pub struct Gm2vrtAccelStruct(AccelerationStructure);
pub struct Gm2vrtIft(IntersectionFunctionTable);
pub struct Gm2vrtMtl4Queue(Mtl4CommandQueue);
pub struct Gm2vrtMtl4Allocator(Mtl4CommandAllocator);
pub struct Gm2vrtMtl4Compiler(Mtl4Compiler);
pub struct Gm2vrtGrbaArchive(GrbaArchive);
pub struct Gm2vrtMtl4Serializer(Mtl4PipelineDataSetSerializer);
pub struct Gm2vrtTensor(Tensor);
pub struct Gm2vrtExtSemaphore(ExternalTimelineSemaphore);
pub struct Gm2vrtDrmImage(ImportedDrmImage);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Gm2vrtDeviceOptions {
    pub struct_size: u32,
    pub physical_device_index: u32,
    pub pipeline_cache_dir: *const c_char,
    pub pipeline_cache_cap: u64,
    pub stage_memory_ceiling: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Gm2vrtDeviceCaps {
    pub struct_size: u32,
    pub abi_version: u32,
    pub has_unified_memory: u8,
    pub supports_function_pointers: u8,
    pub supports_raytracing: u8,
    pub supports_rt_pipeline: u8,
    pub supports_rt_maintenance1: u8,
    pub supports_multi_level_rt: u8,
    pub supports_mesh_shaders: u8,
    pub supports_object_shaders: u8,
    pub supports_gpl: u8,
    pub supports_gpl_fast_linking: u8,
    pub supports_cooperative_matrix: u8,
    pub supports_wave32_wmma: u8,
    pub supports_wmma_fp16: u8,
    pub supports_wmma_bf16: u8,
    pub supports_wmma_fp8: u8,
    pub supports_wmma_int8: u8,
    pub supports_sparse_binding: u8,
    pub supports_sparse_buffer: u8,
    pub supports_sparse_image_2d: u8,
    pub supports_sparse_image_3d: u8,
    pub supports_external_semaphore_fd: u8,
    pub supports_opaque_fd_timeline: u8,
    pub supports_attachment_feedback_loop: u8,
    pub supports_gl_render_parity: u8,
    pub max_threadgroup_memory_length: u32,
    pub min_rt_scratch_alignment: u32,
    pub rt_shader_group_handle_size: u32,
    pub rt_shader_group_handle_alignment: u32,
    pub rt_shader_group_base_alignment: u32,
    pub max_ray_recursion_depth: u32,
    pub max_rt_geometry_count: u64,
    pub max_rt_instance_count: u64,
    pub max_rt_primitive_count: u64,
    pub max_task_workgroup_count: [u32; 3],
    pub max_task_workgroup_total_count: u32,
    pub max_mesh_workgroup_count: [u32; 3],
    pub max_mesh_workgroup_total_count: u32,
    pub max_mesh_output_vertices: u32,
    pub max_mesh_output_primitives: u32,
    pub max_task_payload_size: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Gm2vrtSbtRegion {
    pub offset: u64,
    pub stride: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Gm2vrtSbtLayout {
    pub raygen: Gm2vrtSbtRegion,
    pub miss: Gm2vrtSbtRegion,
    pub hit: Gm2vrtSbtRegion,
    pub callable: Gm2vrtSbtRegion,
    pub total_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Gm2vrtMeshDispatchPlan {
    pub group_count: [u32; 3],
    pub clamped: u8,
    pub reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Gm2vrtTensorDesc {
    pub data_type: u32,
    pub rank: u32,
    pub has_explicit_strides: u8,
    pub reserved: [u8; 7],
    pub extents: [u64; MAX_TENSOR_RANK],
    pub strides: [u64; MAX_TENSOR_RANK],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Gm2vrtTensorLayout {
    pub data_type: u32,
    pub rank: u32,
    pub is_contiguous: u8,
    pub is_sub_byte: u8,
    pub reserved: [u8; 6],
    pub element_span: u64,
    pub byte_size: u64,
    pub extents: [u64; MAX_TENSOR_RANK],
    pub strides: [u64; MAX_TENSOR_RANK],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Gm2vrtTensorCopySpan {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Gm2vrtDrmPlane {
    pub offset: u64,
    pub row_pitch: u64,
    pub array_pitch: u64,
    pub depth_pitch: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Gm2vrtDrmImageSpec {
    pub vk_format: u32,
    pub width: u32,
    pub height: u32,
    pub vk_usage: u32,
    pub drm_format_modifier: u64,
    pub allocation_size: u64,
    pub vk_handle_type: u32,
    pub plane_count: u32,
    pub planes: [Gm2vrtDrmPlane; GM2VRT_MAX_DRM_PLANES],
}

pub(crate) fn alloc_boxed_bytes(data: Vec<u8>, out_ptr: *mut *mut u8, out_len: *mut usize) {
    let boxed: Box<[u8]> = data.into_boxed_slice();
    let len = boxed.len();
    let raw = Box::into_raw(boxed) as *mut u8;
    unsafe {
        *out_ptr = raw;
        *out_len = len;
    }
}

fn alloc_out_bytes(bytes: Vec<u8>, out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    if out_ptr.is_null() || out_len.is_null() {
        return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "null out buffer pointer");
    }
    alloc_boxed_bytes(bytes, out_ptr, out_len);
    GM2VRT_OK
}

fn parse_grba_kind(kind: u32) -> Option<GrbaEntryKind> {
    match kind {
        1 => Some(GrbaEntryKind::ComputePipeline),
        2 => Some(GrbaEntryKind::RenderPipeline),
        3 => Some(GrbaEntryKind::MeshPipeline),
        4 => Some(GrbaEntryKind::BinaryFunction),
        5 => Some(GrbaEntryKind::GplPart),
        6 => Some(GrbaEntryKind::PipelineCacheBlob),
        _ => None,
    }
}

fn parse_tensor_desc(desc: &Gm2vrtTensorDesc) -> Result<TensorDescriptor, i32> {
    let Some(data_type) = TensorDataType::from_raw(desc.data_type) else {
        return Err(write_error(
            GM2VRT_ERR_INVALID_ARG,
            GM2VRT_BASIS_OURS,
            0,
            "unknown MTLTensorDataType",
        ));
    };
    let rank = desc.rank as usize;
    if rank == 0 || rank > MAX_TENSOR_RANK {
        return Err(write_error(
            GM2VRT_ERR_REFUSED,
            GM2VRT_BASIS_OURS,
            0,
            "tensor rank must be in 1..=16",
        ));
    }
    let extents = desc.extents[..rank].to_vec();
    let strides = if desc.has_explicit_strides != 0 {
        Some(desc.strides[..rank].to_vec())
    } else {
        None
    };
    Ok(TensorDescriptor {
        data_type,
        extents,
        strides,
    })
}

// ============================================================================
// ABI & Error Propagation
// ============================================================================

#[no_mangle]
pub extern "C" fn gm2vrt_abi_version() -> u32 {
    GM2VRT_ABI_VERSION
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_last_error(out_info: *mut Gm2vrtErrorInfo) {
    if out_info.is_null() {
        return;
    }
    LAST_ERROR.with(|slot| unsafe { *out_info = *slot.borrow() });
}

#[no_mangle]
pub extern "C" fn gm2vrt_clear_last_error() {
    LAST_ERROR.with(|slot| *slot.borrow_mut() = Gm2vrtErrorInfo::default());
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_bytes_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        let slice_ptr = ptr::slice_from_raw_parts_mut(ptr, len);
        drop(Box::from_raw(slice_ptr));
    }));
}

// ============================================================================
// Instance & Device Lifecycle
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_instance_create(
    extensions: *const *const c_char,
    extension_count: usize,
    out_instance: *mut *mut Gm2vrtInstance,
) -> i32 {
    ffi_guard(|| {
        if out_instance.is_null() {
            return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "null out_instance");
        }
        let mut ext_cstrs: Vec<&CStr> = Vec::with_capacity(extension_count);
        if extension_count > 0 {
            if extensions.is_null() {
                return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "null extensions");
            }
            for i in 0..extension_count {
                let p = unsafe { *extensions.add(i) };
                if p.is_null() {
                    return write_error(
                        GM2VRT_ERR_INVALID_ARG,
                        GM2VRT_BASIS_OURS,
                        0,
                        "null extension name",
                    );
                }
                ext_cstrs.push(unsafe { CStr::from_ptr(p) });
            }
        }
        match Instance::new(&ext_cstrs) {
            Ok(inst) => {
                unsafe { *out_instance = Box::into_raw(Box::new(Gm2vrtInstance(inst))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_instance_destroy(instance: *mut Gm2vrtInstance) {
    if instance.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { Box::from_raw(instance) });
    }));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_device_create(
    instance: *mut Gm2vrtInstance,
    options: *const Gm2vrtDeviceOptions,
    out_device: *mut *mut Gm2vrtDevice,
) -> i32 {
    ffi_guard(|| {
        if instance.is_null() || out_device.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        let inst = unsafe { &(*instance).0 };
        let mut dev_opts = DeviceOptions::default();
        let mut phys_index = 0usize;
        if !options.is_null() {
            let opt = unsafe { &*options };
            if opt.struct_size as usize != std::mem::size_of::<Gm2vrtDeviceOptions>() {
                return write_error(
                    GM2VRT_ERR_INVALID_ARG,
                    GM2VRT_BASIS_OURS,
                    0,
                    "gm2vrt_device_options struct_size mismatch",
                );
            }
            phys_index = opt.physical_device_index as usize;
            if !opt.pipeline_cache_dir.is_null() {
                if let Ok(s) = unsafe { CStr::from_ptr(opt.pipeline_cache_dir) }.to_str() {
                    dev_opts.pipeline_cache_dir = Some(PathBuf::from(s));
                }
            }
            if opt.pipeline_cache_cap > 0 {
                dev_opts.pipeline_cache_cap = Some(opt.pipeline_cache_cap);
            }
            dev_opts.stage_memory_ceiling = opt.stage_memory_ceiling;
        }
        let physicals = match inst.physical_devices() {
            Ok(p) => p,
            Err(e) => return record_runtime_error(e),
        };
        let Some(phys) = physicals.get(phys_index) else {
            return write_error(
                GM2VRT_ERR_INVALID_ARG,
                GM2VRT_BASIS_DEVICE,
                0,
                "physical device index out of range",
            );
        };
        match Device::new(phys, dev_opts) {
            Ok(dev) => {
                unsafe { *out_device = Box::into_raw(Box::new(Gm2vrtDevice(dev))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_device_query_caps(
    device: *const Gm2vrtDevice,
    out_caps: *mut Gm2vrtDeviceCaps,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_caps.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        let dev = unsafe { &(*device).0 };
        let rt = dev.rt_capabilities();
        let mesh = dev.mesh_capabilities();
        let gpl = dev.gpl_capabilities();
        let wmma = dev.wmma_capabilities();
        let sparse = dev.sparse_capabilities();
        let ext_sync = dev.external_sync_capabilities();
        let gl = dev.gl_render_state_parity();
        let caps = Gm2vrtDeviceCaps {
            struct_size: std::mem::size_of::<Gm2vrtDeviceCaps>() as u32,
            abi_version: GM2VRT_ABI_VERSION,
            has_unified_memory: u8::from(dev.has_unified_memory()),
            supports_function_pointers: u8::from(dev.supports_function_pointers()),
            supports_raytracing: u8::from(rt.supports_raytracing()),
            supports_rt_pipeline: u8::from(rt.ray_tracing_pipeline),
            supports_rt_maintenance1: u8::from(rt.ray_tracing_maintenance1),
            supports_multi_level_rt: u8::from(rt.multi_level_instancing),
            supports_mesh_shaders: u8::from(mesh.supports_mesh_shaders()),
            supports_object_shaders: u8::from(mesh.supports_object_shaders()),
            supports_gpl: u8::from(gpl.graphics_pipeline_library),
            supports_gpl_fast_linking: u8::from(gpl.fast_linking),
            supports_cooperative_matrix: u8::from(wmma.cooperative_matrix),
            supports_wave32_wmma: u8::from(wmma.wave32_native && wmma.cooperative_matrix),
            supports_wmma_fp16: u8::from(wmma.fp16_16x16x16),
            supports_wmma_bf16: u8::from(wmma.bf16_16x16x16),
            supports_wmma_fp8: u8::from(wmma.fp8_16x16x16),
            supports_wmma_int8: u8::from(wmma.int8_16x16x16),
            supports_sparse_binding: u8::from(sparse.sparse_binding),
            supports_sparse_buffer: u8::from(sparse.sparse_residency_buffer),
            supports_sparse_image_2d: u8::from(sparse.sparse_residency_image_2d),
            supports_sparse_image_3d: u8::from(sparse.sparse_residency_image_3d),
            supports_external_semaphore_fd: u8::from(ext_sync.external_semaphore_fd),
            supports_opaque_fd_timeline: u8::from(ext_sync.opaque_fd_timeline),
            supports_attachment_feedback_loop: u8::from(gl.attachment_feedback_loop),
            supports_gl_render_parity: u8::from(
                gl.bresenham_lines && gl.logic_op && gl.dual_src_blend && gl.depth_clamp,
            ),
            max_threadgroup_memory_length: dev.max_threadgroup_memory_length(),
            min_rt_scratch_alignment: rt.min_scratch_offset_alignment,
            rt_shader_group_handle_size: rt.shader_group_handle_size,
            rt_shader_group_handle_alignment: rt.shader_group_handle_alignment,
            rt_shader_group_base_alignment: rt.shader_group_base_alignment,
            max_ray_recursion_depth: rt.max_ray_recursion_depth,
            max_rt_geometry_count: rt.max_geometry_count,
            max_rt_instance_count: rt.max_instance_count,
            max_rt_primitive_count: rt.max_primitive_count,
            max_task_workgroup_count: mesh.max_task_work_group_count,
            max_task_workgroup_total_count: mesh.max_task_work_group_total_count,
            max_mesh_workgroup_count: mesh.max_mesh_work_group_count,
            max_mesh_workgroup_total_count: mesh.max_mesh_work_group_total_count,
            max_mesh_output_vertices: mesh.max_mesh_output_vertices,
            max_mesh_output_primitives: mesh.max_mesh_output_primitives,
            max_task_payload_size: mesh.max_task_payload_size,
            reserved: 0,
        };
        unsafe { *out_caps = caps };
        GM2VRT_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_device_quiesce(
    device: *const Gm2vrtDevice,
    timeout_ms: u64,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null device");
        }
        let dev = unsafe { &(*device).0 };
        if dev.quiesce(Duration::from_millis(timeout_ms)) {
            GM2VRT_OK
        } else {
            write_error(
                GM2VRT_ERR_QUIESCED,
                GM2VRT_BASIS_OURS,
                0,
                "device quiesce timed out",
            )
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_device_destroy(device: *mut Gm2vrtDevice) {
    if device.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { Box::from_raw(device) });
    }));
}

// ============================================================================
// Core Resources & Commands
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_block_take(
    device: *const Gm2vrtDevice,
    memory_class: u32,
    length: u64,
    out_block: *mut *mut Gm2vrtBlock,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_block.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        let class = match memory_class {
            0 => MemoryClass::Private,
            1 => MemoryClass::Shared,
            _ => {
                return write_error(
                    GM2VRT_ERR_INVALID_ARG,
                    GM2VRT_BASIS_OURS,
                    0,
                    "invalid memory_class",
                )
            }
        };
        let dev = unsafe { &(*device).0 };
        match dev.take_block(class, length) {
            Ok(b) => {
                unsafe { *out_block = Box::into_raw(Box::new(Gm2vrtBlock(b))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_block_release(block: *mut Gm2vrtBlock) {
    if block.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { Box::from_raw(block) });
    }));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_buffer_create(
    device: *const Gm2vrtDevice,
    block: *const Gm2vrtBlock,
    offset: u64,
    length: u64,
    zeroed: u8,
    out_buffer: *mut *mut Gm2vrtBuffer,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || block.is_null() || out_buffer.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        let dev = unsafe { &(*device).0 };
        let blk = unsafe { &(*block).0 };
        let zero_from = (zeroed != 0).then_some(0);
        match dev.new_buffer(blk.id, offset, length, zero_from) {
            Ok(buf) => {
                unsafe { *out_buffer = Box::into_raw(Box::new(Gm2vrtBuffer(buf))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_buffer_gpu_address(buffer: *const Gm2vrtBuffer) -> u64 {
    if buffer.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*buffer).0.gpu_address() })).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_buffer_length(buffer: *const Gm2vrtBuffer) -> u64 {
    if buffer.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*buffer).0.length() })).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_buffer_contents(buffer: *const Gm2vrtBuffer) -> *mut c_void {
    if buffer.is_null() {
        return ptr::null_mut();
    }
    catch_unwind(AssertUnwindSafe(|| {
        unsafe { (*buffer).0.contents() }
            .map_or(ptr::null_mut(), |nn| nn.as_ptr().cast())
    }))
    .unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_buffer_did_modify_range(
    buffer: *const Gm2vrtBuffer,
    start: u64,
    length: u64,
) -> i32 {
    ffi_guard(|| {
        if buffer.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null buffer");
        }
        match unsafe { (*buffer).0.did_modify_range(start, length) } {
            Ok(()) => GM2VRT_OK,
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_buffer_destroy(buffer: *mut Gm2vrtBuffer) {
    if buffer.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { Box::from_raw(buffer) });
    }));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_event_create(
    device: *const Gm2vrtDevice,
    out_event: *mut *mut Gm2vrtEvent,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_event.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*device).0.new_event() } {
            Ok(ev) => {
                unsafe { *out_event = Box::into_raw(Box::new(Gm2vrtEvent(ev))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_event_destroy(event: *mut Gm2vrtEvent) {
    if event.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(event) })));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_shared_event_create(
    device: *const Gm2vrtDevice,
    out_event: *mut *mut Gm2vrtSharedEvent,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_event.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*device).0.new_shared_event() } {
            Ok(ev) => {
                unsafe { *out_event = Box::into_raw(Box::new(Gm2vrtSharedEvent(ev))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_shared_event_signaled_value(
    event: *const Gm2vrtSharedEvent,
) -> u64 {
    if event.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*event).0.signaled_value() })).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_shared_event_set_signaled_value(
    event: *const Gm2vrtSharedEvent,
    value: u64,
) {
    if event.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        (*event).0.set_signaled_value(value)
    }));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_shared_event_wait(
    event: *const Gm2vrtSharedEvent,
    value: u64,
    timeout_ms: u64,
    out_reached: *mut u8,
) -> i32 {
    ffi_guard(|| {
        if event.is_null() || out_reached.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe {
            (*event)
                .0
                .wait_until_signaled_value(value, Duration::from_millis(timeout_ms))
        } {
            Ok(reached) => {
                unsafe { *out_reached = u8::from(reached) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_shared_event_destroy(event: *mut Gm2vrtSharedEvent) {
    if event.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(event) })));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_fence_create(
    device: *const Gm2vrtDevice,
    out_fence: *mut *mut Gm2vrtFence,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_fence.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        let fence = unsafe { (*device).0.new_fence() };
        unsafe { *out_fence = Box::into_raw(Box::new(Gm2vrtFence(fence))) };
        GM2VRT_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_fence_destroy(fence: *mut Gm2vrtFence) {
    if fence.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(fence) })));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_queue_create(
    device: *const Gm2vrtDevice,
    max_command_buffers: u32,
    out_queue: *mut *mut Gm2vrtQueue,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_queue.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*device).0.new_command_queue(max_command_buffers) } {
            Ok(q) => {
                unsafe { *out_queue = Box::into_raw(Box::new(Gm2vrtQueue(q))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_queue_destroy(queue: *mut Gm2vrtQueue) {
    if queue.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(queue) })));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_cb_create(
    queue: *const Gm2vrtQueue,
    out_cb: *mut *mut Gm2vrtCommandBuffer,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || out_cb.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*queue).0.command_buffer() } {
            Ok(cb) => {
                unsafe { *out_cb = Box::into_raw(Box::new(Gm2vrtCommandBuffer(cb))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_cb_commit(cb: *const Gm2vrtCommandBuffer) -> i32 {
    ffi_guard(|| {
        if cb.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null cb");
        }
        match unsafe { (*cb).0.commit() } {
            Ok(()) => GM2VRT_OK,
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_cb_wait_until_scheduled(cb: *const Gm2vrtCommandBuffer) -> i32 {
    ffi_guard(|| {
        if cb.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null cb");
        }
        match unsafe { (*cb).0.wait_until_scheduled() } {
            Ok(()) => GM2VRT_OK,
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_cb_wait_until_completed(cb: *const Gm2vrtCommandBuffer) -> i32 {
    ffi_guard(|| {
        if cb.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null cb");
        }
        match unsafe { (*cb).0.wait_until_completed() } {
            Ok(()) => GM2VRT_OK,
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_cb_status(cb: *const Gm2vrtCommandBuffer) -> u32 {
    if cb.is_null() {
        return 5;
    }
    catch_unwind(AssertUnwindSafe(|| match unsafe { (*cb).0.status() } {
        CommandBufferStatus::NotEnqueued => 0,
        CommandBufferStatus::Enqueued => 1,
        CommandBufferStatus::Committed => 2,
        CommandBufferStatus::Scheduled => 3,
        CommandBufferStatus::Completed => 4,
        CommandBufferStatus::Error => 5,
    }))
    .unwrap_or(5)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_cb_encode_signal_event(
    cb: *const Gm2vrtCommandBuffer,
    event: *const Gm2vrtEvent,
    value: u64,
) -> i32 {
    ffi_guard(|| {
        if cb.is_null() || event.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*cb).0.encode_signal_event(&(*event).0, value) } {
            Ok(()) => GM2VRT_OK,
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_cb_encode_wait_event(
    cb: *const Gm2vrtCommandBuffer,
    event: *const Gm2vrtEvent,
    value: u64,
) -> i32 {
    ffi_guard(|| {
        if cb.is_null() || event.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*cb).0.encode_wait_for_event(&(*event).0, value) } {
            Ok(()) => GM2VRT_OK,
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_cb_destroy(cb: *mut Gm2vrtCommandBuffer) {
    if cb.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(cb) })));
}

// ============================================================================
// Libraries
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_library_parse(
    bytes: *const u8,
    len: usize,
    out_library: *mut *mut Gm2vrtLibrary,
) -> i32 {
    ffi_guard(|| {
        if bytes.is_null() || len == 0 || out_library.is_null() {
            return write_error(
                GM2VRT_ERR_INVALID_ARG,
                GM2VRT_BASIS_OURS,
                0,
                "invalid library byte slice",
            );
        }
        let slice = unsafe { slice::from_raw_parts(bytes, len) };
        match Library::parse(slice) {
            Ok(lib) => {
                unsafe { *out_library = Box::into_raw(Box::new(Gm2vrtLibrary(lib))) };
                GM2VRT_OK
            }
            Err(e) => write_error(GM2VRT_ERR_TRANSLATION, GM2VRT_BASIS_NONE, 0, &e.to_string()),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_library_function_count(library: *const Gm2vrtLibrary) -> usize {
    if library.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe {
        (*library).0.functions().count()
    }))
    .unwrap_or(0)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Gm2vrtComputeDispatchPlan {
    pub workgroup_size: [u32; 3],
    pub group_count: [u32; 3],
    pub grid_tile: [u32; 3],
    pub is_ragged: u8,
    pub uses_grid_tile: u8,
    pub reserved: [u8; 2],
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_compute_plan_threads(
    threads_per_grid: *const [u32; 3],
    threads_per_group: *const [u32; 3],
    observes_partition: u8,
    out_plan: *mut Gm2vrtComputeDispatchPlan,
) -> i32 {
    ffi_guard(|| {
        if threads_per_grid.is_null() || threads_per_group.is_null() || out_plan.is_null() {
            return write_error(
                GM2VRT_ERR_INVALID_ARG,
                GM2VRT_BASIS_NONE,
                0,
                "null pointer in gm2vrt_compute_plan_threads",
            );
        }
        let grid = unsafe { *threads_per_grid };
        let tg = unsafe { *threads_per_group };
        if tg[0] == 0 || tg[1] == 0 || tg[2] == 0 {
            return write_error(
                GM2VRT_ERR_INVALID_ARG,
                GM2VRT_BASIS_METAL_DOCUMENTED,
                0,
                "threads_per_group dimensions must be non-zero",
            );
        }
        if grid[0] == 0 || grid[1] == 0 || grid[2] == 0 {
            unsafe {
                *out_plan = Gm2vrtComputeDispatchPlan::default();
            }
            return GM2VRT_OK;
        }
        let is_ragged = (grid[0] % tg[0] != 0) || (grid[1] % tg[1] != 0) || (grid[2] % tg[2] != 0);
        let tile = metal2vulkan::pipeline::grid_tile(grid);
        let uses_grid_tile = observes_partition == 0;
        let step = if uses_grid_tile { tile } else { tg };
        let wg = if uses_grid_tile { [256, 1, 1] } else { tg };
        let groups = [
            1 + (grid[0] - 1) / step[0].max(1),
            1 + (grid[1] - 1) / step[1].max(1),
            1 + (grid[2] - 1) / step[2].max(1),
        ];
        unsafe {
            *out_plan = Gm2vrtComputeDispatchPlan {
                workgroup_size: wg,
                group_count: groups,
                grid_tile: tile,
                is_ragged: u8::from(is_ragged),
                uses_grid_tile: u8::from(uses_grid_tile),
                reserved: [0; 2],
            };
        }
        GM2VRT_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_library_destroy(library: *mut Gm2vrtLibrary) {
    if library.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(library) })));
}

// ============================================================================
// Ray Tracing
// ============================================================================

#[no_mangle]
pub extern "C" fn gm2vrt_rt_clamp_indirect_count(
    raw_count: u32,
    declared_max: u32,
    device_max: u64,
) -> u32 {
    clamp_indirect_count(raw_count, declared_max, device_max)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_rt_compute_sbt_layout(
    caps: *const Gm2vrtDeviceCaps,
    miss_count: u32,
    hit_count: u32,
    callable_count: u32,
    record_payload_bytes: u32,
    out_layout: *mut Gm2vrtSbtLayout,
) -> i32 {
    ffi_guard(|| {
        if caps.is_null() || out_layout.is_null() {
            return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "null pointer");
        }
        let c = unsafe { &*caps };
        let rt_caps = RtCapabilities {
            acceleration_structure: c.supports_raytracing != 0,
            ray_query: c.supports_raytracing != 0,
            ray_tracing_maintenance1: c.supports_rt_maintenance1 != 0,
            ray_tracing_pipeline: c.supports_rt_pipeline != 0,
            multi_level_instancing: c.supports_multi_level_rt != 0,
            max_geometry_count: c.max_rt_geometry_count,
            max_instance_count: c.max_rt_instance_count,
            max_primitive_count: c.max_rt_primitive_count,
            min_scratch_offset_alignment: c.min_rt_scratch_alignment,
            shader_group_handle_size: c.rt_shader_group_handle_size,
            shader_group_handle_alignment: c.rt_shader_group_handle_alignment,
            shader_group_base_alignment: c.rt_shader_group_base_alignment,
            max_ray_recursion_depth: c.max_ray_recursion_depth,
        };
        match SbtLayout::compute(
            &rt_caps,
            miss_count,
            hit_count,
            callable_count,
            record_payload_bytes,
        ) {
            Ok(layout) => {
                unsafe {
                    *out_layout = Gm2vrtSbtLayout {
                        raygen: Gm2vrtSbtRegion {
                            offset: layout.raygen.offset,
                            stride: layout.raygen.stride,
                            size: layout.raygen.size,
                        },
                        miss: Gm2vrtSbtRegion {
                            offset: layout.miss.offset,
                            stride: layout.miss.stride,
                            size: layout.miss.size,
                        },
                        hit: Gm2vrtSbtRegion {
                            offset: layout.hit.offset,
                            stride: layout.hit.stride,
                            size: layout.hit.size,
                        },
                        callable: Gm2vrtSbtRegion {
                            offset: layout.callable.offset,
                            stride: layout.callable.stride,
                            size: layout.callable.size,
                        },
                        total_size: layout.total_size,
                    };
                }
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_rt_as_create(
    device: *const Gm2vrtDevice,
    size: u64,
    is_top_level: u8,
    out_as: *mut *mut Gm2vrtAccelStruct,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_as.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*device).0.new_acceleration_structure(size, is_top_level != 0) } {
            Ok(a) => {
                unsafe { *out_as = Box::into_raw(Box::new(Gm2vrtAccelStruct(a))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_rt_as_gpu_address(accel: *const Gm2vrtAccelStruct) -> u64 {
    if accel.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*accel).0.gpu_resource_id() })).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_rt_as_size(accel: *const Gm2vrtAccelStruct) -> u64 {
    if accel.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*accel).0.size() })).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_rt_as_destroy(accel: *mut Gm2vrtAccelStruct) {
    if accel.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(accel) })));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_rt_ift_create(
    device: *const Gm2vrtDevice,
    function_count: u64,
    out_ift: *mut *mut Gm2vrtIft,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_ift.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        let desc = IntersectionFunctionTableDescriptor { function_count };
        match unsafe { (*device).0.new_intersection_function_table(&desc) } {
            Ok(ift) => {
                unsafe { *out_ift = Box::into_raw(Box::new(Gm2vrtIft(ift))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_rt_ift_gpu_resource_id(ift: *const Gm2vrtIft) -> u64 {
    if ift.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*ift).0.gpu_resource_id() })).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_rt_ift_set_opaque_triangle(
    ift: *const Gm2vrtIft,
    index: u32,
) -> i32 {
    ffi_guard(|| {
        if ift.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null ift");
        }
        match unsafe { (*ift).0.set_entry(IntersectionEntry::OpaqueTriangle, index) } {
            Ok(()) => GM2VRT_OK,
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_rt_ift_destroy(ift: *mut Gm2vrtIft) {
    if ift.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(ift) })));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_rt_retire_bda(
    device: *const Gm2vrtDevice,
    device_address: u64,
    size: u64,
    retire_after_progress: u64,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null device");
        }
        unsafe {
            (*device)
                .0
                .rt_deferred_retirement()
                .defer(device_address, size, retire_after_progress);
        }
        GM2VRT_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_rt_reclaim_bda(
    device: *const Gm2vrtDevice,
    completed_progress: u64,
    out_reclaimed_count: *mut u32,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null device");
        }
        let reclaimed = unsafe {
            (*device)
                .0
                .rt_deferred_retirement()
                .reclaim(completed_progress)
        };
        if !out_reclaimed_count.is_null() {
            unsafe { *out_reclaimed_count = reclaimed.len() as u32 };
        }
        GM2VRT_OK
    })
}

// ============================================================================
// Mesh / Object Shaders
// ============================================================================

fn mesh_caps_from_c(c: &Gm2vrtDeviceCaps) -> MeshCapabilities {
    MeshCapabilities {
        mesh_shader: c.supports_mesh_shaders != 0,
        task_shader: c.supports_object_shaders != 0,
        max_task_work_group_total_count: c.max_task_workgroup_total_count,
        max_task_work_group_count: c.max_task_workgroup_count,
        max_task_payload_size: c.max_task_payload_size,
        max_mesh_work_group_total_count: c.max_mesh_workgroup_total_count,
        max_mesh_work_group_count: c.max_mesh_workgroup_count,
        max_mesh_output_vertices: c.max_mesh_output_vertices,
        max_mesh_output_primitives: c.max_mesh_output_primitives,
        ..Default::default()
    }
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mesh_clamp_threadgroups(
    caps: *const Gm2vrtDeviceCaps,
    groups: *const u32,
    has_object_stage: u8,
    out_plan: *mut Gm2vrtMeshDispatchPlan,
) -> i32 {
    ffi_guard(|| {
        if caps.is_null() || groups.is_null() || out_plan.is_null() {
            return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "null pointer");
        }
        let mc = mesh_caps_from_c(unsafe { &*caps });
        let g = unsafe { [*groups, *groups.add(1), *groups.add(2)] };
        let plan = clamp_mesh_threadgroups(&mc, g, has_object_stage != 0);
        unsafe {
            *out_plan = Gm2vrtMeshDispatchPlan {
                group_count: plan.group_count,
                clamped: u8::from(plan.clamped),
                reserved: [0; 3],
            };
        }
        GM2VRT_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mesh_clamp_threads(
    caps: *const Gm2vrtDeviceCaps,
    threads_per_grid: *const u32,
    threads_per_group: *const u32,
    has_object_stage: u8,
    out_plan: *mut Gm2vrtMeshDispatchPlan,
) -> i32 {
    ffi_guard(|| {
        if caps.is_null()
            || threads_per_grid.is_null()
            || threads_per_group.is_null()
            || out_plan.is_null()
        {
            return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "null pointer");
        }
        let mc = mesh_caps_from_c(unsafe { &*caps });
        let grid = unsafe {
            [
                *threads_per_grid,
                *threads_per_grid.add(1),
                *threads_per_grid.add(2),
            ]
        };
        let tg = unsafe {
            [
                *threads_per_group,
                *threads_per_group.add(1),
                *threads_per_group.add(2),
            ]
        };
        match clamp_mesh_threads(&mc, grid, tg, has_object_stage != 0) {
            Ok(plan) => {
                unsafe {
                    *out_plan = Gm2vrtMeshDispatchPlan {
                        group_count: plan.group_count,
                        clamped: u8::from(plan.clamped),
                        reserved: [0; 3],
                    };
                }
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

// ============================================================================
// Metal 4: Pass Chains, Queue/Allocator/Compiler, GRBA v2, MTLTensor
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_lower_pass_chain(
    flags: *const u32,
    count: usize,
    out_vk_rendering_flags: *mut u32,
) -> i32 {
    ffi_guard(|| {
        if count == 0 {
            return GM2VRT_OK;
        }
        if flags.is_null() || out_vk_rendering_flags.is_null() {
            return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "null pointer");
        }
        let raw = unsafe { slice::from_raw_parts(flags, count) };
        let mut parsed = Vec::with_capacity(count);
        for &f in raw {
            let p = match f {
                0 => PassChainFlag::None,
                1 => PassChainFlag::Suspending,
                2 => PassChainFlag::Resuming,
                3 => PassChainFlag::SuspendingAndResuming,
                _ => {
                    return write_error(
                        GM2VRT_ERR_INVALID_ARG,
                        GM2VRT_BASIS_OURS,
                        0,
                        "invalid PassChainFlag value",
                    )
                }
            };
            parsed.push(p);
        }
        match lower_pass_chain(&parsed) {
            Ok(vk_flags) => {
                let out = unsafe { slice::from_raw_parts_mut(out_vk_rendering_flags, count) };
                for (dst, src) in out.iter_mut().zip(vk_flags.iter()) {
                    *dst = src.as_raw();
                }
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_queue_create(
    device: *const Gm2vrtDevice,
    max_command_buffers: u32,
    out_queue: *mut *mut Gm2vrtMtl4Queue,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_queue.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*device).0.new_mtl4_command_queue(max_command_buffers) } {
            Ok(q) => {
                unsafe { *out_queue = Box::into_raw(Box::new(Gm2vrtMtl4Queue(q))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_queue_command_buffer(
    queue: *const Gm2vrtMtl4Queue,
    out_cb: *mut *mut Gm2vrtCommandBuffer,
) -> i32 {
    ffi_guard(|| {
        if queue.is_null() || out_cb.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*queue).0.inner().command_buffer() } {
            Ok(cb) => {
                unsafe { *out_cb = Box::into_raw(Box::new(Gm2vrtCommandBuffer(cb))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_queue_destroy(queue: *mut Gm2vrtMtl4Queue) {
    if queue.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(queue) })));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_allocator_create(
    device: *const Gm2vrtDevice,
    out_allocator: *mut *mut Gm2vrtMtl4Allocator,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_allocator.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*device).0.new_mtl4_command_allocator() } {
            Ok(a) => {
                unsafe { *out_allocator = Box::into_raw(Box::new(Gm2vrtMtl4Allocator(a))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_allocator_allocated_size(
    allocator: *const Gm2vrtMtl4Allocator,
) -> u64 {
    if allocator.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*allocator).0.allocated_size() })).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_allocator_reset(allocator: *const Gm2vrtMtl4Allocator) {
    if allocator.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe { (*allocator).0.reset() }));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_allocator_destroy(allocator: *mut Gm2vrtMtl4Allocator) {
    if allocator.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(allocator) })));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_compiler_create(
    device: *const Gm2vrtDevice,
    label: *const c_char,
    out_compiler: *mut *mut Gm2vrtMtl4Compiler,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_compiler.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        let lbl = if label.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(label) }
                .to_string_lossy()
                .into_owned()
        };
        match unsafe { (*device).0.new_mtl4_compiler(lbl) } {
            Ok(c) => {
                unsafe { *out_compiler = Box::into_raw(Box::new(Gm2vrtMtl4Compiler(c))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_compiler_supports_gpl(
    compiler: *const Gm2vrtMtl4Compiler,
) -> u8 {
    if compiler.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        u8::from(unsafe { (*compiler).0.supports_gpl() })
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_compiler_destroy(compiler: *mut Gm2vrtMtl4Compiler) {
    if compiler.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(compiler) })));
}

// ---- GRBA v2 Archive ----

#[no_mangle]
pub extern "C" fn gm2vrt_grba_create() -> *mut Gm2vrtGrbaArchive {
    Box::into_raw(Box::new(Gm2vrtGrbaArchive(GrbaArchive::new())))
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_grba_insert(
    archive: *mut Gm2vrtGrbaArchive,
    kind: u32,
    key: *const u8,
    payload: *const u8,
    payload_len: usize,
) -> i32 {
    ffi_guard(|| {
        if archive.is_null() || key.is_null() || (payload_len > 0 && payload.is_null()) {
            return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "null pointer");
        }
        let Some(k) = parse_grba_kind(kind) else {
            return write_error(
                GM2VRT_ERR_INVALID_ARG,
                GM2VRT_BASIS_OURS,
                0,
                "invalid GRBA entry kind",
            );
        };
        let mut key_arr = [0u8; 32];
        key_arr.copy_from_slice(unsafe { slice::from_raw_parts(key, 32) });
        let data = if payload_len == 0 {
            Vec::new()
        } else {
            unsafe { slice::from_raw_parts(payload, payload_len) }.to_vec()
        };
        unsafe {
            (*archive).0.insert(GrbaEntry {
                kind: k,
                key: key_arr,
                payload: data,
            });
        }
        GM2VRT_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_grba_get(
    archive: *const Gm2vrtGrbaArchive,
    kind: u32,
    key: *const u8,
    out_payload: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if archive.is_null() || key.is_null() || out_payload.is_null() || out_len.is_null() {
            return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "null pointer");
        }
        let Some(k) = parse_grba_kind(kind) else {
            return write_error(
                GM2VRT_ERR_INVALID_ARG,
                GM2VRT_BASIS_OURS,
                0,
                "invalid GRBA entry kind",
            );
        };
        let mut key_arr = [0u8; 32];
        key_arr.copy_from_slice(unsafe { slice::from_raw_parts(key, 32) });
        match unsafe { (*archive).0.get(k, &key_arr) } {
            Some(bytes) => alloc_out_bytes(bytes.to_vec(), out_payload, out_len),
            None => write_error(
                GM2VRT_ERR_REFUSED,
                GM2VRT_BASIS_OURS,
                0,
                "GRBA archive entry not found",
            ),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_grba_merge(
    dst: *mut Gm2vrtGrbaArchive,
    src: *const Gm2vrtGrbaArchive,
) -> i32 {
    ffi_guard(|| {
        if dst.is_null() || src.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null archive");
        }
        unsafe { (*dst).0.merge(&(*src).0) };
        GM2VRT_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_grba_encode(
    archive: *const Gm2vrtGrbaArchive,
    out_bytes: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if archive.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null archive");
        }
        let encoded = unsafe { (*archive).0.encode() };
        alloc_out_bytes(encoded, out_bytes, out_len)
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_grba_decode(
    bytes: *const u8,
    len: usize,
    out_archive: *mut *mut Gm2vrtGrbaArchive,
) -> i32 {
    ffi_guard(|| {
        if bytes.is_null() || out_archive.is_null() {
            return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "null pointer");
        }
        let slice = unsafe { slice::from_raw_parts(bytes, len) };
        match GrbaArchive::decode(slice) {
            Ok(a) => {
                unsafe { *out_archive = Box::into_raw(Box::new(Gm2vrtGrbaArchive(a))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_grba_entry_count(archive: *const Gm2vrtGrbaArchive) -> usize {
    if archive.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*archive).0.len() })).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_grba_destroy(archive: *mut Gm2vrtGrbaArchive) {
    if archive.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(archive) })));
}

// ---- MTL4PipelineDataSetSerializer ----

#[no_mangle]
pub extern "C" fn gm2vrt_mtl4_serializer_create() -> *mut Gm2vrtMtl4Serializer {
    Box::into_raw(Box::new(Gm2vrtMtl4Serializer(
        Mtl4PipelineDataSetSerializer::new(),
    )))
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_serializer_record(
    serializer: *const Gm2vrtMtl4Serializer,
    kind: u32,
    key: *const u8,
    payload: *const u8,
    payload_len: usize,
) -> i32 {
    ffi_guard(|| {
        if serializer.is_null() || key.is_null() || (payload_len > 0 && payload.is_null()) {
            return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "null pointer");
        }
        let Some(k) = parse_grba_kind(kind) else {
            return write_error(
                GM2VRT_ERR_INVALID_ARG,
                GM2VRT_BASIS_OURS,
                0,
                "invalid GRBA entry kind",
            );
        };
        let mut key_arr = [0u8; 32];
        key_arr.copy_from_slice(unsafe { slice::from_raw_parts(key, 32) });
        let data = if payload_len == 0 {
            Vec::new()
        } else {
            unsafe { slice::from_raw_parts(payload, payload_len) }.to_vec()
        };
        unsafe { (*serializer).0.record_entry(k, key_arr, data) };
        GM2VRT_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_serializer_encode(
    serializer: *const Gm2vrtMtl4Serializer,
    out_bytes: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if serializer.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null serializer");
        }
        let bytes = unsafe { (*serializer).0.serialize_archive() };
        alloc_out_bytes(bytes, out_bytes, out_len)
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_serializer_entry_count(
    serializer: *const Gm2vrtMtl4Serializer,
) -> usize {
    if serializer.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*serializer).0.entry_count() })).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_mtl4_serializer_destroy(serializer: *mut Gm2vrtMtl4Serializer) {
    if serializer.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { Box::from_raw(serializer) })
    }));
}

// ---- MTLTensor ----

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_tensor_validate_layout(
    desc: *const Gm2vrtTensorDesc,
    out_layout: *mut Gm2vrtTensorLayout,
) -> i32 {
    ffi_guard(|| {
        if desc.is_null() || out_layout.is_null() {
            return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "null pointer");
        }
        let parsed = match parse_tensor_desc(unsafe { &*desc }) {
            Ok(p) => p,
            Err(code) => return code,
        };
        match parsed.validate() {
            Ok(layout) => {
                let mut c_out = Gm2vrtTensorLayout {
                    data_type: layout.data_type as u32,
                    rank: layout.extents.len() as u32,
                    is_contiguous: u8::from(layout.is_contiguous),
                    is_sub_byte: u8::from(layout.data_type.is_sub_byte()),
                    reserved: [0; 6],
                    element_span: layout.element_span,
                    byte_size: layout.byte_size,
                    extents: [0; MAX_TENSOR_RANK],
                    strides: [0; MAX_TENSOR_RANK],
                };
                for (i, &e) in layout.extents.iter().enumerate() {
                    c_out.extents[i] = e;
                }
                for (i, &s) in layout.strides.iter().enumerate() {
                    c_out.strides[i] = s;
                }
                unsafe { *out_layout = c_out };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_tensor_plan_copy(
    src_desc: *const Gm2vrtTensorDesc,
    dst_desc: *const Gm2vrtTensorDesc,
    out_spans: *mut Gm2vrtTensorCopySpan,
    spans_cap: usize,
    out_span_count: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if src_desc.is_null() || dst_desc.is_null() || out_span_count.is_null() {
            return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "null pointer");
        }
        let src_p = match parse_tensor_desc(unsafe { &*src_desc }) {
            Ok(p) => p,
            Err(code) => return code,
        };
        let dst_p = match parse_tensor_desc(unsafe { &*dst_desc }) {
            Ok(p) => p,
            Err(code) => return code,
        };
        let src_l = match src_p.validate() {
            Ok(l) => l,
            Err(e) => return record_runtime_error(e),
        };
        let dst_l = match dst_p.validate() {
            Ok(l) => l,
            Err(e) => return record_runtime_error(e),
        };
        let spans = match plan_tensor_copy(&src_l, &dst_l) {
            Ok(s) => s,
            Err(e) => return record_runtime_error(e),
        };
        unsafe { *out_span_count = spans.len() };
        if !out_spans.is_null() {
            if spans.len() > spans_cap {
                return write_error(
                    GM2VRT_ERR_LIMIT,
                    GM2VRT_BASIS_OURS,
                    0,
                    "out_spans buffer capacity too small",
                );
            }
            let dst_slice = unsafe { slice::from_raw_parts_mut(out_spans, spans.len()) };
            for (dst, s) in dst_slice.iter_mut().zip(spans.iter()) {
                *dst = Gm2vrtTensorCopySpan {
                    src_offset: s.src_offset,
                    dst_offset: s.dst_offset,
                    size: s.size,
                };
            }
        }
        GM2VRT_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_tensor_create(
    buffer: *const Gm2vrtBuffer,
    offset: u64,
    desc: *const Gm2vrtTensorDesc,
    out_tensor: *mut *mut Gm2vrtTensor,
) -> i32 {
    ffi_guard(|| {
        if buffer.is_null() || desc.is_null() || out_tensor.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        let parsed = match parse_tensor_desc(unsafe { &*desc }) {
            Ok(p) => p,
            Err(code) => return code,
        };
        let buf = unsafe { (*buffer).0.clone() };
        match Tensor::new(buf, offset, &parsed) {
            Ok(t) => {
                unsafe { *out_tensor = Box::into_raw(Box::new(Gm2vrtTensor(t))) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_tensor_gpu_address(tensor: *const Gm2vrtTensor) -> u64 {
    if tensor.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*tensor).0.gpu_address() })).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_tensor_byte_size(tensor: *const Gm2vrtTensor) -> u64 {
    if tensor.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*tensor).0.layout().byte_size })).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_tensor_destroy(tensor: *mut Gm2vrtTensor) {
    if tensor.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(tensor) })));
}

// ============================================================================
// External Import & DisplayPipe PUBLISH_WRITE Timeline Sync
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_ext_import_drm_image(
    device: *const Gm2vrtDevice,
    fd: i32,
    spec: *const Gm2vrtDrmImageSpec,
    out_image: *mut *mut Gm2vrtDrmImage,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || spec.is_null() || out_image.is_null() || fd < 0 {
            return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "invalid argument");
        }
        #[cfg(unix)]
        {
            use std::os::fd::{FromRawFd, OwnedFd};
            let s = unsafe { &*spec };
            let count = (s.plane_count as usize).min(GM2VRT_MAX_DRM_PLANES);
            let planes: Vec<DrmModifierPlaneLayout> = s.planes[..count]
                .iter()
                .map(|p| DrmModifierPlaneLayout {
                    offset: p.offset,
                    row_pitch: p.row_pitch,
                    array_pitch: p.array_pitch,
                    depth_pitch: p.depth_pitch,
                })
                .collect();
            let rust_spec = DrmModifierImageSpec {
                format: vk::Format::from_raw(s.vk_format as i32),
                width: s.width,
                height: s.height,
                drm_format_modifier: s.drm_format_modifier,
                usage: vk::ImageUsageFlags::from_raw(s.vk_usage),
                planes,
                allocation_size: s.allocation_size,
                handle_type: vk::ExternalMemoryHandleTypeFlags::from_raw(s.vk_handle_type),
            };
            let owned = unsafe { OwnedFd::from_raw_fd(fd) };
            match unsafe { (*device).0.import_drm_modifier_image(owned, &rust_spec) } {
                Ok(img) => {
                    unsafe { *out_image = Box::into_raw(Box::new(Gm2vrtDrmImage(img))) };
                    GM2VRT_OK
                }
                Err(e) => record_runtime_error(e),
            }
        }
        #[cfg(not(unix))]
        {
            write_error(
                GM2VRT_ERR_FEATURE_MISSING,
                GM2VRT_BASIS_DEVICE,
                0,
                "DRM fd import requires unix",
            )
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_ext_drm_image_vk_image(image: *const Gm2vrtDrmImage) -> u64 {
    if image.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*image).0.raw_image().as_raw() })).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_ext_drm_image_destroy(image: *mut Gm2vrtDrmImage) {
    if image.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(image) })));
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_ext_import_timeline_semaphore(
    device: *const Gm2vrtDevice,
    fd: i32,
    initial_value: u64,
    out_sem: *mut *mut Gm2vrtExtSemaphore,
) -> i32 {
    ffi_guard(|| {
        if device.is_null() || out_sem.is_null() || fd < 0 {
            return write_error(GM2VRT_ERR_INVALID_ARG, GM2VRT_BASIS_OURS, 0, "invalid argument");
        }
        #[cfg(unix)]
        {
            use std::os::fd::{FromRawFd, OwnedFd};
            let owned = unsafe { OwnedFd::from_raw_fd(fd) };
            match unsafe {
                (*device)
                    .0
                    .import_external_timeline_semaphore(owned, initial_value)
            } {
                Ok(sem) => {
                    unsafe { *out_sem = Box::into_raw(Box::new(Gm2vrtExtSemaphore(sem))) };
                    GM2VRT_OK
                }
                Err(e) => record_runtime_error(e),
            }
        }
        #[cfg(not(unix))]
        {
            let _ = initial_value;
            write_error(
                GM2VRT_ERR_FEATURE_MISSING,
                GM2VRT_BASIS_DEVICE,
                0,
                "external timeline semaphore fd import requires unix",
            )
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_ext_semaphore_counter_value(
    sem: *const Gm2vrtExtSemaphore,
    out_value: *mut u64,
) -> i32 {
    ffi_guard(|| {
        if sem.is_null() || out_value.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*sem).0.counter_value() } {
            Ok(v) => {
                unsafe { *out_value = v };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_ext_semaphore_signal_host(
    sem: *const Gm2vrtExtSemaphore,
    value: u64,
) -> i32 {
    ffi_guard(|| {
        if sem.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*sem).0.signal_host(value) } {
            Ok(()) => GM2VRT_OK,
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_ext_semaphore_wait_host(
    sem: *const Gm2vrtExtSemaphore,
    value: u64,
    timeout_ns: u64,
    out_reached: *mut u8,
) -> i32 {
    ffi_guard(|| {
        if sem.is_null() || out_reached.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*sem).0.wait_host(value, timeout_ns) } {
            Ok(r) => {
                unsafe { *out_reached = u8::from(r) };
                GM2VRT_OK
            }
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_ext_semaphore_publish_write(
    sem: *const Gm2vrtExtSemaphore,
    value: u64,
) -> i32 {
    ffi_guard(|| {
        if sem.is_null() {
            return write_error(GM2VRT_ERR_NULL_HANDLE, GM2VRT_BASIS_OURS, 0, "null handle");
        }
        match unsafe { (*sem).0.submit_publish_write(value) } {
            Ok(()) => GM2VRT_OK,
            Err(e) => record_runtime_error(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn gm2vrt_ext_semaphore_destroy(sem: *mut Gm2vrtExtSemaphore) {
    if sem.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(sem) })));
}
