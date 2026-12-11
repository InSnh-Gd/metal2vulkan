// SPDX-License-Identifier: LGPL-3.0-or-later
//! C ABI v4 dynamic translator facade over `metal2vulkan` v0.2.0.
// C ABI FFI entry points validate raw pointers (nullness/bounds) at runtime.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod abi_v5;
mod air_inspect;
pub mod device_profile;
mod metadata;
pub mod rt_pipeline;

use std::ffi::{c_char, c_int};
use std::mem::size_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use metal2vulkan::bind::SamplerDescriptor;
use metal2vulkan::device::Device;
use metal2vulkan::library::{
    DynamicLibrary, Function, FunctionConstantValues, FunctionStage, Library,
};
use metal2vulkan::metal::format::{
    bicubic_texels_word, integer_channels_word, BICUBIC_TEXELS_UNBOUND,
};
use metal2vulkan::metal::resource_word::TextureWord;
use metal2vulkan::metal::sampler::SamplerWord;
use metal2vulkan::metal::{
    AttributeFormat, CompareFunction, IndexType, PixelFormat, SamplerAddressMode,
    SamplerBorderColor, SamplerMinMagFilter, SamplerMipFilter, SamplerReductionMode, StepFunction,
    TextureSwizzle, TextureSwizzleChannels, VertexFormat, VertexStepFunction,
};
use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, ComputePipelineDescriptor, DynamicLibraries, EntryDescriptor,
    EntryRef, FunctionDescriptor, LinkedFunction, LinkedFunctions, LinkedSource, LoweringInputs,
    RenderPipelineDescriptor, StageInputAttributeDescriptor, StageInputDescriptor,
    StageInputLayoutDescriptor, StageSource, VertexAttributeDescriptor,
    VertexBufferLayoutDescriptor, VertexDescriptor,
};
use metal2vulkan::{vk, Budget};

pub use abi_v5::*;
pub use device_profile::{
    GarnetxV4DeviceProfile, GarnetxV5DeviceProfile, GARNETX_ABI_VERSION, GARNETX_V5_ABI_VERSION,
};

pub const GARNETX_RC_OK: i32 = 0;
pub const GARNETX_RC_REFUSED: i32 = 1;
pub const GARNETX_RC_PANIC: i32 = 2;
pub const GARNETX_RC_BAD_ARGS: i32 = 3;

pub const GARNETX_V4_OPT_OPENCL_MODE: u32 = 1 << 0;
pub const GARNETX_V4_OPT_STANDALONE_STAGE: u32 = 1 << 1;
pub const GARNETX_V4_OPT_WIDE_BUFFERS: u32 = 1 << 2;
pub const GARNETX_V4_OPT_RT_CURVES: u32 = 1 << 3;
pub const GARNETX_V4_OPT_RT_MOTION: u32 = 1 << 4;
pub const GARNETX_V4_OPT_RT_IFT: u32 = 1 << 5;
pub const GARNETX_V4_OPT_NO_FOLD_MATMUL2D: u32 = 1 << 6;
/// Reserved host option bit; ignored by translator.
pub const GARNETX_V4_OPT_NATIVE_FASTPATH: u32 = 1 << 7;
/// Disables rasterization on render pipelines (`MTLRenderPipelineDescriptor.rasterizationEnabled = NO`).
pub const GARNETX_V4_OPT_RASTERIZATION_DISABLED: u32 = 1 << 8;
/// Lowers compute kernels for partial threadgroups (`LoweringInputs::partial_threadgroups`).
pub const GARNETX_V4_OPT_PARTIAL_THREADGROUPS: u32 = 1 << 9;

pub const GARNETX_V4_MAX_VERTEX_LAYOUTS: u32 = 31;
pub const GARNETX_V4_MAX_VERTEX_ATTRIBUTES: u32 = 31;
pub const GARNETX_V4_STRIDE_DYNAMIC: u32 = u32::MAX;

pub const GARNETX_V4_STAGE_IN_INDEX_BUF_MASK: u32 = 0x1F;
pub const GARNETX_V4_STAGE_IN_INDEX_TYPE_SHIFT: u32 = 8;
pub const GARNETX_V4_STAGE_IN_INDEX_TYPE_MASK: u32 = 0x1;
pub const GARNETX_V4_STAGE_IN_RESERVED_VALID_MASK: u32 = 0x11F;

pub(crate) const MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_LINKED_MODULES: usize = 128;
/// Default wall-clock budget per translation when `GarnetxV4CompileOptions::timeout_ms == 0`.
/// Gives large shaders headroom under background QoS throttling while keeping hang protection
/// fail-closed alongside deterministic work and memory caps.
pub(crate) const DEFAULT_TIMEOUT_MS: u32 = 45_000;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV4VertexBufferLayout {
    pub buffer_index: u32,
    pub stride: u32,
    pub step_function: u32,
    pub step_rate: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV4VertexAttribute {
    pub attribute_index: u32,
    pub format: u32,
    pub offset: u32,
    pub buffer_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV4VertexDescriptor {
    pub struct_size: u32,
    pub layout_count: u32,
    pub attribute_count: u32,
    pub reserved: u32,
    pub layouts: *const GarnetxV4VertexBufferLayout,
    pub attributes: *const GarnetxV4VertexAttribute,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV4LinkedModule {
    pub symbol: *const u8,
    pub symbol_len: usize,
    pub air: *const u8,
    pub air_len: usize,
}

/// Opaque, immutable, thread-safe handle to a parsed/decoded AIR or `.metallib` module.
pub struct GarnetxV4Module {
    pub(crate) inner: Arc<CachedModule>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV4LinkedHandle {
    pub symbol: *const u8,
    pub symbol_len: usize,
    pub module: *const GarnetxV4Module,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GarnetxV4CompileOptions {
    pub struct_size: u32,
    pub version: u32,
    pub flags: u32,
    pub raster_samples: u32,
    pub timeout_ms: u32,
    pub color_format_count: u32,
    pub color_formats: [u32; 8],
    pub depth_format: u32,
    pub stencil_format: u32,
    pub vertex_descriptor: *const GarnetxV4VertexDescriptor,
}

impl Default for GarnetxV4CompileOptions {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            version: GARNETX_ABI_VERSION,
            flags: 0,
            raster_samples: 0,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            color_format_count: 0,
            color_formats: [0; 8],
            depth_format: 0,
            stencil_format: 0,
            vertex_descriptor: ptr::null(),
        }
    }
}

impl GarnetxV4CompileOptions {
    fn validate(&self) -> Result<(), String> {
        if self.struct_size as usize != size_of::<Self>() {
            return Err(format!(
                "GarnetxV4CompileOptions struct_size {} != expected {}",
                self.struct_size,
                size_of::<Self>()
            ));
        }
        if self.version != GARNETX_ABI_VERSION {
            return Err(format!(
                "GarnetxV4CompileOptions version {} != expected {}",
                self.version, GARNETX_ABI_VERSION
            ));
        }
        if self.color_format_count > 8 {
            return Err(format!(
                "color_format_count {} exceeds 8",
                self.color_format_count
            ));
        }
        if self.raster_samples != 0
            && (self.raster_samples > 64 || !self.raster_samples.is_power_of_two())
        {
            return Err(format!(
                "invalid raster_samples {} (expected 0 or power-of-two 1..=64)",
                self.raster_samples
            ));
        }
        Ok(())
    }

    fn budget(&self) -> Budget {
        let ms = if self.timeout_ms == 0 {
            DEFAULT_TIMEOUT_MS
        } else {
            self.timeout_ms
        };
        Budget::with_deadline(Instant::now().checked_add(Duration::from_millis(u64::from(ms))))
    }
}

fn write_err(err: *mut c_char, err_len: usize, msg: &str) {
    if err.is_null() || err_len == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let copy_len = bytes.len().min(err_len - 1);
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), err as *mut u8, copy_len);
        *err.add(copy_len) = 0;
    }
}

fn clear_err(err: *mut c_char, err_len: usize) {
    if !err.is_null() && err_len > 0 {
        unsafe {
            *err = 0;
        }
    }
}

pub(crate) fn alloc_out_buffer(data: Vec<u8>, out_ptr: *mut *mut u8, out_len: *mut usize) {
    let boxed: Box<[u8]> = data.into_boxed_slice();
    let len = boxed.len();
    let raw = Box::into_raw(boxed) as *mut u8;
    unsafe {
        *out_ptr = raw;
        *out_len = len;
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("translator panic: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("translator panic: {s}")
    } else {
        "translator panic".to_owned()
    }
}

pub(crate) fn ffi_guard(
    err: *mut c_char,
    err_len: usize,
    f: impl FnOnce() -> Result<(), (i32, String)>,
) -> i32 {
    clear_err(err, err_len);
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => GARNETX_RC_OK,
        Ok(Err((rc, msg))) => {
            write_err(err, err_len, &msg);
            rc
        }
        Err(payload) => {
            write_err(err, err_len, &panic_message(payload));
            GARNETX_RC_PANIC
        }
    }
}

pub(crate) fn read_bytes<'a>(
    ptr: *const u8,
    len: usize,
    label: &str,
) -> Result<&'a [u8], (i32, String)> {
    if ptr.is_null() || len == 0 || len > MAX_INPUT_BYTES {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!("{label}: invalid buffer pointer or length {len}"),
        ));
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

pub(crate) fn read_opt_utf8<'a>(
    ptr: *const u8,
    len: usize,
    label: &str,
) -> Result<Option<&'a str>, (i32, String)> {
    if ptr.is_null() || len == 0 {
        return Ok(None);
    }
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    let text = std::str::from_utf8(bytes)
        .map_err(|_| (GARNETX_RC_BAD_ARGS, format!("{label}: invalid UTF-8")))?;
    Ok(Some(text))
}

fn read_profile(
    profile: *const GarnetxV4DeviceProfile,
) -> Result<
    (
        Device,
        device_profile::GarnetProfileExtras,
        GarnetxV4DeviceProfile,
    ),
    (i32, String),
> {
    let p = if profile.is_null() {
        GarnetxV4DeviceProfile::default_radv()
    } else {
        unsafe { *profile }
    };
    let (device, extras) =
        device_profile::build_device(&p).map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
    Ok((device, extras, p))
}

pub(crate) fn read_vertex_descriptor(
    ptr: *const GarnetxV4VertexDescriptor,
) -> Result<Option<VertexDescriptor>, (i32, String)> {
    if ptr.is_null() {
        return Ok(None);
    }
    let vd = unsafe { *ptr };
    if vd.struct_size as usize != size_of::<GarnetxV4VertexDescriptor>() {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!(
                "GarnetxV4VertexDescriptor struct_size {} != expected {}",
                vd.struct_size,
                size_of::<GarnetxV4VertexDescriptor>()
            ),
        ));
    }
    if vd.reserved != 0 {
        return Err((
            GARNETX_RC_BAD_ARGS,
            "GarnetxV4VertexDescriptor reserved must be 0".to_owned(),
        ));
    }
    if vd.layout_count > GARNETX_V4_MAX_VERTEX_LAYOUTS
        || vd.attribute_count > GARNETX_V4_MAX_VERTEX_ATTRIBUTES
    {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!(
                "vertex descriptor counts ({}, {}) exceed 31",
                vd.layout_count, vd.attribute_count
            ),
        ));
    }
    if (vd.layout_count > 0 && vd.layouts.is_null())
        || (vd.attribute_count > 0 && vd.attributes.is_null())
    {
        return Err((
            GARNETX_RC_BAD_ARGS,
            "vertex descriptor has non-zero count with null pointer".to_owned(),
        ));
    }
    let mut out = VertexDescriptor::new();
    if vd.layout_count > 0 {
        let layouts = unsafe { slice::from_raw_parts(vd.layouts, vd.layout_count as usize) };
        for l in layouts {
            let step = VertexStepFunction::ALL
                .iter()
                .copied()
                .find(|s| s.as_raw() == l.step_function)
                .ok_or_else(|| {
                    (
                        GARNETX_RC_BAD_ARGS,
                        format!(
                            "unknown MTLVertexStepFunction raw value {}",
                            l.step_function
                        ),
                    )
                })?;
            let stride = (l.stride != GARNETX_V4_STRIDE_DYNAMIC).then_some(l.stride);
            let mut desc = VertexBufferLayoutDescriptor::new(stride);
            desc.step_function = step;
            desc.step_rate = l.step_rate;
            out.layouts.insert(l.buffer_index, desc);
        }
    }
    if vd.attribute_count > 0 {
        let attrs = unsafe { slice::from_raw_parts(vd.attributes, vd.attribute_count as usize) };
        for a in attrs {
            let fmt = VertexFormat::ALL
                .iter()
                .copied()
                .find(|f| f.as_raw() == a.format)
                .ok_or_else(|| {
                    (
                        GARNETX_RC_BAD_ARGS,
                        format!("unknown MTLVertexFormat raw value {}", a.format),
                    )
                })?;
            out.attributes.insert(
                a.attribute_index,
                VertexAttributeDescriptor::new(fmt, a.offset, a.buffer_index),
            );
        }
    }
    Ok(Some(out))
}

pub(crate) fn read_stage_input_descriptor(
    ptr: *const GarnetxV4VertexDescriptor,
) -> Result<Option<StageInputDescriptor>, (i32, String)> {
    if ptr.is_null() {
        return Ok(None);
    }
    let vd = unsafe { *ptr };
    if vd.struct_size as usize != size_of::<GarnetxV4VertexDescriptor>() {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!(
                "GarnetxV4VertexDescriptor struct_size {} != expected {}",
                vd.struct_size,
                size_of::<GarnetxV4VertexDescriptor>()
            ),
        ));
    }
    if (vd.reserved & !GARNETX_V4_STAGE_IN_RESERVED_VALID_MASK) != 0 {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!(
                "compute stageInputDescriptor reserved {:#x} contains invalid bits",
                vd.reserved
            ),
        ));
    }
    let index_buffer_index = vd.reserved & GARNETX_V4_STAGE_IN_INDEX_BUF_MASK;
    if index_buffer_index >= GARNETX_V4_MAX_VERTEX_LAYOUTS {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!("compute stageInputDescriptor indexBufferIndex {index_buffer_index} >= 31"),
        ));
    }
    let index_type_raw =
        (vd.reserved >> GARNETX_V4_STAGE_IN_INDEX_TYPE_SHIFT) & GARNETX_V4_STAGE_IN_INDEX_TYPE_MASK;
    let index_type = IndexType::ALL
        .iter()
        .copied()
        .find(|t| t.as_raw() == index_type_raw)
        .ok_or_else(|| {
            (
                GARNETX_RC_BAD_ARGS,
                format!("unknown MTLIndexType raw value {index_type_raw}"),
            )
        })?;
    if vd.layout_count > GARNETX_V4_MAX_VERTEX_LAYOUTS
        || vd.attribute_count > GARNETX_V4_MAX_VERTEX_ATTRIBUTES
    {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!(
                "compute stageInputDescriptor counts ({}, {}) exceed 31",
                vd.layout_count, vd.attribute_count
            ),
        ));
    }
    if (vd.layout_count > 0 && vd.layouts.is_null())
        || (vd.attribute_count > 0 && vd.attributes.is_null())
    {
        return Err((
            GARNETX_RC_BAD_ARGS,
            "compute stageInputDescriptor has non-zero count with null pointer".to_owned(),
        ));
    }
    let mut out = StageInputDescriptor::new();
    out.index_type = index_type;
    out.index_buffer_index = index_buffer_index;
    if vd.layout_count > 0 {
        let layouts = unsafe { slice::from_raw_parts(vd.layouts, vd.layout_count as usize) };
        for l in layouts {
            if l.buffer_index >= GARNETX_V4_MAX_VERTEX_LAYOUTS {
                return Err((
                    GARNETX_RC_BAD_ARGS,
                    format!(
                        "compute stageInputDescriptor layout buffer_index {} >= 31",
                        l.buffer_index
                    ),
                ));
            }
            let step = StepFunction::ALL
                .iter()
                .copied()
                .find(|s| s.as_raw() == l.step_function)
                .ok_or_else(|| {
                    (
                        GARNETX_RC_BAD_ARGS,
                        format!("unknown MTLStepFunction raw value {}", l.step_function),
                    )
                })?;
            let stride = (l.stride != GARNETX_V4_STRIDE_DYNAMIC).then_some(l.stride);
            let mut desc = StageInputLayoutDescriptor::new(stride);
            desc.step_function = step;
            desc.step_rate = l.step_rate;
            out.layouts.insert(l.buffer_index, desc);
        }
    }
    if vd.attribute_count > 0 {
        let attrs = unsafe { slice::from_raw_parts(vd.attributes, vd.attribute_count as usize) };
        for a in attrs {
            if a.attribute_index >= GARNETX_V4_MAX_VERTEX_ATTRIBUTES
                || a.buffer_index >= GARNETX_V4_MAX_VERTEX_LAYOUTS
            {
                return Err((
                    GARNETX_RC_BAD_ARGS,
                    format!(
                        "compute stageInputDescriptor attribute ({}, buf={}) >= 31",
                        a.attribute_index, a.buffer_index
                    ),
                ));
            }
            let fmt = AttributeFormat::ALL
                .iter()
                .copied()
                .find(|f| f.as_raw() == a.format)
                .ok_or_else(|| {
                    (
                        GARNETX_RC_BAD_ARGS,
                        format!("unknown MTLAttributeFormat raw value {}", a.format),
                    )
                })?;
            out.attributes.insert(
                a.attribute_index,
                StageInputAttributeDescriptor::new(fmt, a.offset, a.buffer_index),
            );
        }
    }
    Ok(Some(out))
}

fn read_options(
    opts: *const GarnetxV4CompileOptions,
) -> Result<GarnetxV4CompileOptions, (i32, String)> {
    let o = if opts.is_null() {
        GarnetxV4CompileOptions::default()
    } else {
        let o = unsafe { *opts };
        o.validate().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        o
    };
    Ok(o)
}

pub(crate) fn pixel_format_from_raw(raw: u32) -> Result<PixelFormat, (i32, String)> {
    PixelFormat::ALL
        .iter()
        .copied()
        .find(|pf| pf.as_raw() == raw)
        .ok_or_else(|| {
            (
                GARNETX_RC_BAD_ARGS,
                format!("unknown Metal pixel format raw value {raw}"),
            )
        })
}

fn select_function(library: &Library, name: Option<&str>) -> Result<Function, (i32, String)> {
    if let Some(n) = name {
        return library
            .function(n)
            .map_err(|e| (GARNETX_RC_REFUSED, format!("function '{n}': {e}")));
    }
    let mut count = 0u32;
    let mut first_idx = None;
    for (idx, info) in library.functions().enumerate() {
        if matches!(
            info.stage,
            FunctionStage::Kernel
                | FunctionStage::Vertex
                | FunctionStage::Fragment
                | FunctionStage::Object
                | FunctionStage::Mesh
        ) {
            if first_idx.is_none() {
                first_idx = Some(idx as u32);
            }
            count += 1;
        }
    }
    match (count, first_idx) {
        (1, Some(idx)) => library
            .function_at(idx)
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string())),
        (0, _) => Err((
            GARNETX_RC_REFUSED,
            "AIR module contains no entry function".to_owned(),
        )),
        (n, _) => Err((
            GARNETX_RC_BAD_ARGS,
            format!("AIR module contains {n} entry functions; specify entry_name"),
        )),
    }
}

pub(crate) fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

#[no_mangle]
pub extern "C" fn garnetx_abi_version() -> u32 {
    GARNETX_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn garnetx_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        let slice_ptr = ptr::slice_from_raw_parts_mut(ptr, len);
        drop(Box::from_raw(slice_ptr));
    }));
}

#[no_mangle]
pub extern "C" fn garnetx_v4_profile_fingerprint(
    profile: *const GarnetxV4DeviceProfile,
    out_sha256: *mut u8,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(err, err_len, || {
        if out_sha256.is_null() {
            return Err((GARNETX_RC_BAD_ARGS, "out_sha256 is null".to_owned()));
        }
        let (device, extras, _) = read_profile(profile)?;
        let fp = device_profile::profile_fingerprint_bytes(&device, extras);
        unsafe {
            ptr::copy_nonoverlapping(fp.as_ptr(), out_sha256, 32);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn garnetx_v4_inspect_air(
    air: *const u8,
    air_len: usize,
    out_json: *mut *mut u8,
    out_json_len: *mut usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(err, err_len, || {
        if out_json.is_null() || out_json_len.is_null() {
            return Err((GARNETX_RC_BAD_ARGS, "null output pointer".to_owned()));
        }
        unsafe {
            *out_json = ptr::null_mut();
            *out_json_len = 0;
        }
        let bytes = read_bytes(air, air_len, "air")?;
        let inspection =
            air_inspect::inspect_air_bytes(bytes).map_err(|e| (GARNETX_RC_REFUSED, e))?;
        let json =
            serde_json::to_vec(&inspection).map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
        alloc_out_buffer(json, out_json, out_json_len);
        Ok(())
    })
}

#[derive(Clone)]
pub(crate) struct CachedDecoded {
    pub(crate) decoded: Arc<metal2vulkan_air::Decoded>,
    pub(crate) caps: air_inspect::AirCapabilitySummary,
    pub(crate) has_matmul2d_decl: bool,
    pub(crate) has_conv2d_decl: bool,
}

pub(crate) struct CachedModule {
    pub(crate) library: Library,
    /// Bare AIR module (bitcode wrapper or raw bitcode): decoded once at creation.
    pub(crate) whole: Option<CachedDecoded>,
    /// Multi-function `.metallib`: lazily decoded per function index (lock-free on hit).
    pub(crate) slots: Box<[OnceLock<CachedDecoded>]>,
}

// Compile-time assertion that GarnetxV4Module is safe to share across concurrent worker threads.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<GarnetxV4Module>();
};

impl CachedModule {
    pub(crate) fn parse(bytes: &[u8], budget: &Budget) -> Result<Self, (i32, String)> {
        let parsed = metal2vulkan_air::container::parse(bytes)
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
        match parsed {
            metal2vulkan_air::container::Library::Metallib(_) => {
                let library = Library::from_metallib(bytes)
                    .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
                let slots = (0..library.len() as usize)
                    .map(|_| OnceLock::new())
                    .collect::<Vec<_>>()
                    .into_boxed_slice();
                Ok(Self {
                    library,
                    whole: None,
                    slots,
                })
            }
            metal2vulkan_air::container::Library::Module(module) => {
                let mut meter = metal2vulkan_air::budget::Meter::new(budget);
                let decoded = Arc::new(
                    metal2vulkan_air::decode(bytes, &mut meter)
                        .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?,
                );
                let library = Library::from_decoded(bytes, module.hash, Arc::clone(&decoded))
                    .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
                let caps = air_inspect::summarize_decoded(&decoded);
                let has_matmul2d_decl =
                    garnet_wmma_spv::air_match::has_matmul2d_decl(decoded.module.parts());
                let has_conv2d_decl =
                    garnet_wmma_spv::conv2d::air_match::has_conv2d_decl(decoded.module.parts());
                Ok(Self {
                    library,
                    whole: Some(CachedDecoded {
                        decoded,
                        caps,
                        has_matmul2d_decl,
                        has_conv2d_decl,
                    }),
                    slots: Box::new([]),
                })
            }
        }
    }

    fn decoded_for_function(
        &self,
        func: &Function,
        budget: &Budget,
    ) -> Result<CachedDecoded, (i32, String)> {
        if let Some(cd) = &self.whole {
            return Ok(cd.clone());
        }
        let idx = func.index() as usize;
        let slot = self.slots.get(idx).ok_or_else(|| {
            (
                GARNETX_RC_REFUSED,
                format!("function index {idx} out of range"),
            )
        })?;
        if let Some(cd) = slot.get() {
            return Ok(cd.clone());
        }
        let bc = func
            .bitcode_bytes()
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
        let mut meter = metal2vulkan_air::budget::Meter::new(budget);
        let decoded = Arc::new(
            metal2vulkan_air::decode(bc, &mut meter)
                .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?,
        );
        let caps = air_inspect::summarize_decoded(&decoded);
        let has_matmul2d_decl =
            garnet_wmma_spv::air_match::has_matmul2d_decl(decoded.module.parts());
        let has_conv2d_decl =
            garnet_wmma_spv::conv2d::air_match::has_conv2d_decl(decoded.module.parts());
        let cd = CachedDecoded {
            decoded,
            caps,
            has_matmul2d_decl,
            has_conv2d_decl,
        };
        let _ = slot.set(cd.clone());
        Ok(cd)
    }

    pub(crate) fn select_and_decode(
        &self,
        name: Option<&str>,
        budget: &Budget,
    ) -> Result<(Function, CachedDecoded), (i32, String)> {
        let func = select_function(&self.library, name)?;
        let cd = self.decoded_for_function(&func, budget)?;
        let func = if self.whole.is_some() {
            func
        } else {
            func.with_predecoded(Arc::clone(&cd.decoded))
        };
        Ok((func, cd))
    }
}

pub(crate) enum CowCached<'a> {
    Borrowed(&'a CachedModule),
    Owned(CachedModule),
}

impl<'a> CowCached<'a> {
    fn as_ref(&self) -> &CachedModule {
        match self {
            CowCached::Borrowed(m) => m,
            CowCached::Owned(m) => m,
        }
    }
}

pub(crate) enum LinkedEntry<'a> {
    Parsed(&'a str, CowCached<'a>),
    RawFallback(&'a str, &'a [u8]),
}

fn resolve_raw_linked<'a>(
    linked_slice: &'a [GarnetxV4LinkedModule],
    budget: &Budget,
) -> Result<Vec<LinkedEntry<'a>>, (i32, String)> {
    let mut out = Vec::with_capacity(linked_slice.len());
    for (i, lm) in linked_slice.iter().enumerate() {
        let sym = read_opt_utf8(lm.symbol, lm.symbol_len, "linked.symbol")?
            .ok_or_else(|| (GARNETX_RC_BAD_ARGS, format!("linked[{i}] missing symbol")))?;
        let lbytes = read_bytes(lm.air, lm.air_len, "linked.air")?;
        match CachedModule::parse(lbytes, budget) {
            Ok(cm) => out.push(LinkedEntry::Parsed(sym, CowCached::Owned(cm))),
            Err(_) => out.push(LinkedEntry::RawFallback(sym, lbytes)),
        }
    }
    Ok(out)
}

pub(crate) fn resolve_handle_linked<'a>(
    linked_slice: &'a [GarnetxV4LinkedHandle],
) -> Result<Vec<LinkedEntry<'a>>, (i32, String)> {
    let mut out = Vec::with_capacity(linked_slice.len());
    for (i, lm) in linked_slice.iter().enumerate() {
        let sym = read_opt_utf8(lm.symbol, lm.symbol_len, "linked.symbol")?
            .ok_or_else(|| (GARNETX_RC_BAD_ARGS, format!("linked[{i}] missing symbol")))?;
        if lm.module.is_null() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!("linked[{i}] has null module handle"),
            ));
        }
        let m = unsafe { &*lm.module };
        out.push(LinkedEntry::Parsed(sym, CowCached::Borrowed(&m.inner)));
    }
    Ok(out)
}

fn attach_predecoded_if_needed(
    cm: &CachedModule,
    lfn: Function,
    budget: &Budget,
) -> Result<Function, (i32, String)> {
    if cm.whole.is_some() {
        Ok(lfn)
    } else {
        let cd = cm.decoded_for_function(&lfn, budget)?;
        Ok(lfn.with_predecoded(cd.decoded))
    }
}

pub(crate) fn populate_linked_library_resolved(
    linked_entries: &[LinkedEntry<'_>],
    budget: &Budget,
) -> Result<Option<(LinkedFunctions, DynamicLibraries)>, (i32, String)> {
    let mut lf = LinkedFunctions::new();
    let mut dlibs = DynamicLibraries::new();
    let mut seen_fns = std::collections::BTreeSet::new();
    for entry in linked_entries {
        let LinkedEntry::Parsed(sym, cow) = entry else {
            return Ok(None);
        };
        let cm = cow.as_ref();
        if let Ok(lfn) = cm.library.function(sym) {
            if seen_fns.insert((*sym).to_owned()) {
                lf.functions
                    .push(LinkedFunction::new(attach_predecoded_if_needed(
                        cm, lfn, budget,
                    )?));
            }
            continue;
        }
        if let Some(stripped) = sym.strip_prefix("binfn:") {
            if let Ok(lfn) = cm.library.function(stripped) {
                if seen_fns.insert(stripped.to_owned()) {
                    lf.functions
                        .push(LinkedFunction::new(attach_predecoded_if_needed(
                            cm, lfn, budget,
                        )?));
                }
                continue;
            }
        }
        let mut matched = false;
        if let Ok(d) = DynamicLibrary::loaded(cm.library.clone()) {
            dlibs.preloaded.push(d);
            matched = true;
        }
        for (idx, info) in cm.library.functions().enumerate() {
            if matches!(
                info.stage,
                FunctionStage::Visible | FunctionStage::Exported | FunctionStage::Intersection
            ) {
                if seen_fns.insert(info.name.to_owned()) {
                    if let Ok(lfn) = cm.library.function_at(idx as u32) {
                        lf.functions
                            .push(LinkedFunction::new(attach_predecoded_if_needed(
                                cm, lfn, budget,
                            )?));
                    }
                }
                matched = true;
            }
        }
        if !matched {
            return Ok(None);
        }
    }
    Ok(Some((lf, dlibs)))
}

struct ExpandedLinked<'a> {
    name: String,
    bitcode: &'a [u8],
    air_hash: Option<metal2vulkan::cache::Hash256>,
    decoded: Option<Arc<metal2vulkan_air::Decoded>>,
}

fn expand_linked_sources_resolved<'a>(
    linked_entries: &'a [LinkedEntry<'a>],
    budget: &Budget,
) -> Result<Vec<ExpandedLinked<'a>>, (i32, String)> {
    let mut out = Vec::with_capacity(linked_entries.len());
    let mut seen = std::collections::BTreeSet::new();

    for entry in linked_entries {
        match entry {
            LinkedEntry::RawFallback(sym, lbytes) => {
                if seen.insert((*sym).to_owned()) {
                    out.push(ExpandedLinked {
                        name: (*sym).to_owned(),
                        bitcode: lbytes,
                        air_hash: None,
                        decoded: None,
                    });
                }
            }
            LinkedEntry::Parsed(sym, cow) => {
                let cm = cow.as_ref();
                let mut added = false;
                let mut push_fn = |name: String, lfn: Function| -> Result<(), (i32, String)> {
                    if seen.insert(name.clone()) {
                        let air_hash = lfn.info().air_hash;
                        let bitcode = cm
                            .library
                            .bytes()
                            .get(0..cm.library.bytes().len())
                            .unwrap_or(&[]);
                        let bc = match lfn.bitcode_bytes() {
                            Ok(slice) => {
                                let start = (slice.as_ptr() as usize)
                                    .wrapping_sub(bitcode.as_ptr() as usize);
                                bitcode.get(start..start + slice.len()).unwrap_or(bitcode)
                            }
                            Err(_) => bitcode,
                        };
                        let cd = cm.decoded_for_function(&lfn, budget)?;
                        out.push(ExpandedLinked {
                            name,
                            bitcode: bc,
                            air_hash: Some(air_hash),
                            decoded: Some(cd.decoded),
                        });
                    }
                    Ok(())
                };

                if let Ok(lfn) = cm.library.function(sym) {
                    push_fn((*sym).to_owned(), lfn)?;
                    added = true;
                } else if let Some(stripped) = sym.strip_prefix("binfn:") {
                    if let Ok(lfn) = cm.library.function(stripped) {
                        push_fn(stripped.to_owned(), lfn)?;
                        added = true;
                    }
                } else {
                    for (idx, info) in cm.library.functions().enumerate() {
                        if matches!(
                            info.stage,
                            FunctionStage::Visible
                                | FunctionStage::Exported
                                | FunctionStage::Intersection
                        ) {
                            let fname = info.name.to_owned();
                            if let Ok(lfn) = cm.library.function_at(idx as u32) {
                                push_fn(fname, lfn)?;
                                added = true;
                            }
                        }
                    }
                }
                if !added && seen.insert((*sym).to_owned()) {
                    out.push(ExpandedLinked {
                        name: (*sym).to_owned(),
                        bitcode: cm.library.bytes(),
                        air_hash: Some(*cm.library.content_hash()),
                        decoded: cm.whole.as_ref().map(|w| Arc::clone(&w.decoded)),
                    });
                }
            }
        }
    }
    Ok(out)
}

fn push_expanded_linked<'a>(
    entry_desc: &mut EntryDescriptor<'a>,
    expanded: &'a [ExpandedLinked<'a>],
    constants: &'a FunctionConstantValues,
) {
    for item in expanded {
        let src = match (&item.decoded, item.air_hash) {
            (Some(d), Some(hash)) => {
                LinkedSource::new_predecoded(item.name.as_str(), item.bitcode, hash, d, constants)
            }
            (Some(d), None) => {
                LinkedSource::new(item.name.as_str(), item.bitcode, constants).with_predecoded(d)
            }
            (None, _) => LinkedSource::new(item.name.as_str(), item.bitcode, constants),
        };
        entry_desc.linked.push(src);
    }
}

pub(crate) fn try_emit_matmul2d_from_decoded(
    decoded: &metal2vulkan_air::Decoded,
    entry: Option<&str>,
    prof: &GarnetxV4DeviceProfile,
) -> Result<(Vec<u8>, Vec<u8>), (i32, String)> {
    check_matmul2d_profile(prof, None)?;
    let mut matched = garnet_wmma_spv::air_match::match_module(decoded.module.parts(), entry)
        .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
    emit_matched_matmul2d(&mut matched, prof)
}

fn emit_matched_matmul2d(
    matched: &mut garnet_wmma_spv::air_match::MatchedKernel,
    prof: &GarnetxV4DeviceProfile,
) -> Result<(Vec<u8>, Vec<u8>), (i32, String)> {
    check_matmul2d_profile(prof, Some(matched.spec.ty))?;
    matched.spec.use_split_barrier =
        (prof.feature_flags & device_profile::FEAT_SHADER_SPLIT_BARRIER) != 0;

    let local_x = matched.spec.tile.local_size()[0];
    if prof.max_compute_workgroup_invocations > 0
        && local_x > prof.max_compute_workgroup_invocations
    {
        return Err((
            GARNETX_RC_REFUSED,
            format!(
                "local_size.x {local_x} exceeds max_compute_workgroup_invocations {}",
                prof.max_compute_workgroup_invocations
            ),
        ));
    }
    if prof.max_compute_workgroup_size_x > 0 && local_x > prof.max_compute_workgroup_size_x {
        return Err((
            GARNETX_RC_REFUSED,
            format!(
                "local_size.x {local_x} exceeds max_compute_workgroup_size_x {}",
                prof.max_compute_workgroup_size_x
            ),
        ));
    }
    let lds_alloc = (matched.spec.tile.lds_a_uvec2() + matched.spec.tile.lds_b_uvec2()) * 8;
    if prof.max_compute_shared_memory_size > 0 && lds_alloc > prof.max_compute_shared_memory_size {
        return Err((
            GARNETX_RC_REFUSED,
            format!(
                "shared memory {lds_alloc} B exceeds max_compute_shared_memory_size {} B",
                prof.max_compute_shared_memory_size
            ),
        ));
    }

    let emitted =
        garnet_wmma_spv::emit(&matched.spec).map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
    let spv = emitted.to_bytes();
    let meta = metadata::serialize_wmma_meta(&matched.spec, &emitted, prof)
        .map_err(|e| (GARNETX_RC_REFUSED, e))?;
    Ok((spv, meta))
}

pub(crate) fn try_emit_conv2d_from_decoded(
    decoded: &metal2vulkan_air::Decoded,
    entry: Option<&str>,
    prof: &GarnetxV4DeviceProfile,
) -> Result<(Vec<u8>, Vec<u8>), (i32, String)> {
    check_matmul2d_profile(prof, None)?;
    let matched =
        garnet_wmma_spv::conv2d::air_match::match_conv2d_module(decoded.module.parts(), entry)
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
    emit_matched_conv2d(&matched, prof)
}

fn emit_matched_conv2d(
    matched: &garnet_wmma_spv::conv2d::air_match::MatchedConv2d,
    prof: &GarnetxV4DeviceProfile,
) -> Result<(Vec<u8>, Vec<u8>), (i32, String)> {
    check_matmul2d_profile(prof, Some(matched.spec.ty))?;

    let local_x = matched.spec.local_size()[0];
    if prof.max_compute_workgroup_invocations > 0
        && local_x > prof.max_compute_workgroup_invocations
    {
        return Err((
            GARNETX_RC_REFUSED,
            format!(
                "local_size.x {local_x} exceeds max_compute_workgroup_invocations {}",
                prof.max_compute_workgroup_invocations
            ),
        ));
    }
    if prof.max_compute_workgroup_size_x > 0 && local_x > prof.max_compute_workgroup_size_x {
        return Err((
            GARNETX_RC_REFUSED,
            format!(
                "local_size.x {local_x} exceeds max_compute_workgroup_size_x {}",
                prof.max_compute_workgroup_size_x
            ),
        ));
    }
    let lds_alloc = matched.spec.lds_bytes();
    if prof.max_compute_shared_memory_size > 0 && lds_alloc > prof.max_compute_shared_memory_size {
        return Err((
            GARNETX_RC_REFUSED,
            format!(
                "shared memory {lds_alloc} B exceeds max_compute_shared_memory_size {} B",
                prof.max_compute_shared_memory_size
            ),
        ));
    }

    let emitted = garnet_wmma_spv::conv2d::emit_conv2d(&matched.spec)
        .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
    let spv = emitted.to_bytes();
    let meta = metadata::serialize_conv2d_wmma_meta(&matched.spec, &emitted, prof)
        .map_err(|e| (GARNETX_RC_REFUSED, e))?;
    Ok((spv, meta))
}

pub(crate) fn try_emit_marker_from_decoded(
    decoded: &metal2vulkan_air::Decoded,
    entry: &str,
    prof: &GarnetxV4DeviceProfile,
) -> Option<(Vec<u8>, Vec<u8>)> {
    if !garnet_wmma_spv::swmmac::is_marker_entry_name(entry) {
        return None;
    }
    let sg_min = if prof.min_subgroup_size > 0 {
        prof.min_subgroup_size
    } else {
        32
    };
    let sg_max = if prof.max_subgroup_size > 0 {
        prof.max_subgroup_size
    } else {
        64
    };
    if sg_min > 32 || sg_max < 32 {
        return None;
    }
    let req_common = device_profile::FEAT_SUBGROUP_SIZE_CONTROL
        | device_profile::FEAT_COMPUTE_FULL_SUBGROUPS
        | device_profile::FEAT_VULKAN_MEMORY_MODEL
        | device_profile::FEAT_SHADER_INT64;
    if (prof.feature_flags & req_common) != req_common {
        return None;
    }
    let check_limits = |local_x: u32, lds_bytes: u32| -> bool {
        if prof.max_compute_workgroup_invocations > 0
            && local_x > prof.max_compute_workgroup_invocations
        {
            return false;
        }
        if prof.max_compute_workgroup_size_x > 0 && local_x > prof.max_compute_workgroup_size_x {
            return false;
        }
        if prof.max_compute_shared_memory_size > 0
            && lds_bytes > prof.max_compute_shared_memory_size
        {
            return false;
        }
        true
    };

    match garnet_wmma_spv::swmmac::match_marker_module(decoded.module.parts(), Some(entry))? {
        garnet_wmma_spv::swmmac::MarkerKind::Fp8Dense(mut spec) => {
            let need = device_profile::FEAT_COOPERATIVE_MATRIX
                | device_profile::FEAT_SHADER_FLOAT8
                | device_profile::FEAT_STORAGE_8BIT
                | device_profile::FEAT_SHADER_INT8;
            if (prof.feature_flags & need) != need {
                return None;
            }
            if !check_limits(spec.local_size()[0], spec.lds_bytes()) {
                return None;
            }
            spec.use_split_barrier =
                (prof.feature_flags & device_profile::FEAT_SHADER_SPLIT_BARRIER) != 0;
            let emitted = garnet_wmma_spv::swmmac::emit_fp8_dense(&spec).ok()?;
            let spv = emitted.to_bytes();
            let meta =
                metadata::serialize_marker_wmma_meta(&spec.entry, &[0, 1, 2, 3], &emitted, prof)
                    .ok()?;
            Some((spv, meta))
        }
        garnet_wmma_spv::swmmac::MarkerKind::Sparse24(spec) => {
            let mut need = device_profile::FEAT_GARNET_SWMMAC;
            if spec.op.in_elem_bytes() == 2 || spec.op.out_elem_bytes() == 2 {
                need |= device_profile::FEAT_STORAGE_16BIT | device_profile::FEAT_SHADER_INT16;
            }
            if spec.op.in_elem_bytes() == 1 {
                need |= device_profile::FEAT_STORAGE_8BIT | device_profile::FEAT_SHADER_INT8;
            }
            if (prof.feature_flags & need) != need {
                return None;
            }
            if !check_limits(spec.local_size()[0], spec.lds_bytes()) {
                return None;
            }
            let emitted = garnet_wmma_spv::swmmac::emit_swmmac(&spec).ok()?;
            let spv = emitted.to_bytes();
            let meta =
                metadata::serialize_marker_wmma_meta(&spec.entry, &[0, 1, 2, 3, 4], &emitted, prof)
                    .ok()?;
            Some((spv, meta))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn translate_stage_core(
    entry_mod: &CachedModule,
    name: Option<&str>,
    linked_entries: &[LinkedEntry<'_>],
    device: &Device,
    device_ml_rt: device_profile::GarnetProfileExtras,
    raw_profile: &GarnetxV4DeviceProfile,
    options: &GarnetxV4CompileOptions,
    budget: &Budget,
    out_spv: *mut *mut u8,
    out_spv_len: *mut usize,
    out_meta: *mut *mut u8,
    out_meta_len: *mut usize,
) -> Result<(), (i32, String)> {
    let (func, entry_cd) = entry_mod.select_and_decode(name, budget)?;
    let func_name = func.info().name.to_owned();
    let func_hash = func.info().air_hash;
    let stage = func.info().stage;

    let standalone_forced = (options.flags & GARNETX_V4_OPT_STANDALONE_STAGE) != 0;
    let wide_buffers = (options.flags & GARNETX_V4_OPT_WIDE_BUFFERS) != 0;
    let open_cl = (options.flags & GARNETX_V4_OPT_OPENCL_MODE) != 0;
    let no_fold_matmul2d = (options.flags & GARNETX_V4_OPT_NO_FOLD_MATMUL2D) != 0;
    let rt_curves = (options.flags & GARNETX_V4_OPT_RT_CURVES) != 0 && entry_cd.caps.uses_ray_query;
    let rt_motion = (options.flags & GARNETX_V4_OPT_RT_MOTION) != 0 && entry_cd.caps.uses_ray_query;
    let rt_ift = (options.flags & GARNETX_V4_OPT_RT_IFT) != 0 && entry_cd.caps.uses_ray_query;
    let partial_threadgroups = (options.flags & GARNETX_V4_OPT_PARTIAL_THREADGROUPS) != 0
        && stage == FunctionStage::Kernel;
    let custom_inputs = wide_buffers || rt_curves || rt_motion || rt_ift || partial_threadgroups;
    let stage_input = if stage == FunctionStage::Kernel {
        read_stage_input_descriptor(options.vertex_descriptor)?
    } else {
        None
    };

    // Whole-kernel WMMA fast-path arbitration (strict priority order):
    //   1. Dense Metal 4 `mpp::tensor_ops::matmul2d` (`garnet_wmma_spv::air_match`) when
    //      `entry_cd.has_matmul2d_decl` and the profile passes cooperative-matrix + type checks
    //      (`FEAT_SHADER_SPLIT_BARRIER` bit 37 enables split-barrier pipelining and degrades
    //      cleanly to legacy `OpControlBarrier` when unset).
    //   2. Portable marker fast paths (`garnet_wmma_spv::swmmac::is_marker_entry_name`):
    //      - 2:4 structured-sparse SWMMAC (`garnet_sparse_gemm_2_4_*`), gated on
    //        `FEAT_GARNET_SWMMAC` (bit 38); missing bit 38 degrades cleanly to generic lowering
    //        of the portable kernel body rather than rejecting the kernel.
    //      - FP8 dense GEMM (`garnet_fp8_gemm_*`), gated on `FEAT_COOPERATIVE_MATRIX |
    //        FEAT_SHADER_FLOAT8` (bit 33); missing bit 33 degrades cleanly to generic lowering,
    //        and missing bit 37 degrades cleanly to legacy barriers.
    //   3. Metal 4 `mpp::tensor_ops::convolution2d` (`garnet_wmma_spv::conv2d`) when
    //      `entry_cd.has_conv2d_decl` and the profile passes cooperative-matrix + type checks.
    //   4. When any fast path refuses (`GARNETX_RC_REFUSED`), required feature bits are absent,
    //      or `GARNETX_V4_OPT_NO_FOLD_MATMUL2D` is set, execution falls through to generic
    //      lowering (`canon/conv2d.rs` for `mpp::tensor_ops::convolution2d` and
    //      `wmma_coalesce.rs` for Metal 3 `simdgroup_matrix_8x8`).
    let allow_wmma_fastpath = stage == FunctionStage::Kernel
        && !standalone_forced
        && !wide_buffers
        && !open_cl
        && !no_fold_matmul2d
        && !partial_threadgroups
        && stage_input.is_none()
        && options.raster_samples == 0
        && linked_entries.is_empty();

    if allow_wmma_fastpath
        && entry_cd.has_matmul2d_decl
        && check_matmul2d_profile(raw_profile, None).is_ok()
    {
        if let Ok((spv, meta)) =
            try_emit_matmul2d_from_decoded(&entry_cd.decoded, Some(&func_name), raw_profile)
        {
            alloc_out_buffer(spv, out_spv, out_spv_len);
            alloc_out_buffer(meta, out_meta, out_meta_len);
            return Ok(());
        }
    }

    if allow_wmma_fastpath {
        if let Some((spv, meta)) =
            try_emit_marker_from_decoded(&entry_cd.decoded, &func_name, raw_profile)
        {
            alloc_out_buffer(spv, out_spv, out_spv_len);
            alloc_out_buffer(meta, out_meta, out_meta_len);
            return Ok(());
        }
    }

    if allow_wmma_fastpath
        && entry_cd.has_conv2d_decl
        && check_matmul2d_profile(raw_profile, None).is_ok()
    {
        if let Ok((spv, meta)) =
            try_emit_conv2d_from_decoded(&entry_cd.decoded, Some(&func_name), raw_profile)
        {
            alloc_out_buffer(spv, out_spv, out_spv_len);
            alloc_out_buffer(meta, out_meta, out_meta_len);
            return Ok(());
        }
    }

    if stage == FunctionStage::Kernel && !standalone_forced {
        let mut desc = if !linked_entries.is_empty() {
            if !custom_inputs {
                if let Some((lf, dlibs)) = populate_linked_library_resolved(linked_entries, budget)?
                {
                    let mut fdesc = FunctionDescriptor::new(func);
                    fdesc.linked = lf;
                    fdesc.libraries = dlibs;
                    ComputePipelineDescriptor::new(StageSource::Function(fdesc))
                } else {
                    let constants = FunctionConstantValues::defaults();
                    let func_bc = func
                        .bitcode_bytes()
                        .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
                    let mut entry_desc = EntryDescriptor::new(func_bc, EntryRef::Name(&func_name))
                        .with_predecoded(&entry_cd.decoded)
                        .with_air_hash(func_hash);
                    let expanded = expand_linked_sources_resolved(linked_entries, budget)?;
                    push_expanded_linked(&mut entry_desc, &expanded, &constants);
                    let mut inputs = LoweringInputs::new();
                    inputs.open_cl_mode = open_cl;
                    inputs.partial_threadgroups = partial_threadgroups;
                    inputs.stage_input = stage_input.clone();
                    let (compiled_res, _) =
                        device.profile().compile_entry(&entry_desc, &inputs, budget);
                    let compiled = compiled_res.map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
                    ComputePipelineDescriptor::new(StageSource::Compiled(compiled))
                }
            } else {
                let constants = FunctionConstantValues::defaults();
                let func_bc = func
                    .bitcode_bytes()
                    .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
                let mut entry_desc = EntryDescriptor::new(func_bc, EntryRef::Name(&func_name))
                    .with_predecoded(&entry_cd.decoded)
                    .with_air_hash(func_hash);
                let expanded = expand_linked_sources_resolved(linked_entries, budget)?;
                push_expanded_linked(&mut entry_desc, &expanded, &constants);
                let mut inputs = LoweringInputs::new();
                inputs.open_cl_mode = open_cl;
                inputs.rt_curves = rt_curves;
                inputs.rt_motion = rt_motion;
                inputs.rt_ift = rt_ift;
                inputs.partial_threadgroups = partial_threadgroups;
                inputs.stage_input = stage_input.clone();
                if wide_buffers {
                    for idx in 0..31u32 {
                        inputs.psb_slots.insert(metal2vulkan::pipeline::SlotRef {
                            stage: metal2vulkan::pipeline::Stage::Kernel,
                            class: metal2vulkan::pipeline::SlotClass::Buffer,
                            index: idx,
                        });
                    }
                }
                let (compiled_res, _) =
                    device.profile().compile_entry(&entry_desc, &inputs, budget);
                let compiled = compiled_res.map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
                ComputePipelineDescriptor::new(StageSource::Compiled(compiled))
            }
        } else if custom_inputs {
            let func_bc = func
                .bitcode_bytes()
                .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
            let entry_desc = EntryDescriptor::new(func_bc, EntryRef::Name(&func_name))
                .with_predecoded(&entry_cd.decoded)
                .with_air_hash(func_hash);
            let mut inputs = LoweringInputs::new();
            inputs.open_cl_mode = open_cl;
            inputs.rt_curves = rt_curves;
            inputs.rt_motion = rt_motion;
            inputs.rt_ift = rt_ift;
            inputs.partial_threadgroups = partial_threadgroups;
            inputs.stage_input = stage_input.clone();
            if wide_buffers {
                for idx in 0..31u32 {
                    inputs.psb_slots.insert(metal2vulkan::pipeline::SlotRef {
                        stage: metal2vulkan::pipeline::Stage::Kernel,
                        class: metal2vulkan::pipeline::SlotClass::Buffer,
                        index: idx,
                    });
                }
            }
            let (compiled_res, _) = device.profile().compile_entry(&entry_desc, &inputs, budget);
            let compiled = compiled_res.map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
            ComputePipelineDescriptor::new(StageSource::Compiled(compiled))
        } else {
            ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(func)))
        };
        if open_cl {
            desc.open_cl_mode_enabled = true;
        }
        if let Some(si) = stage_input {
            desc.stage_input = Some(si);
        }
        let pipeline = device
            .compile_compute_pipeline(&desc, budget)
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
        let spv = pipeline.stage.spirv_bytes();
        let meta = metadata::serialize_compute_meta(
            device,
            raw_profile,
            &pipeline,
            &entry_cd.caps,
            device_ml_rt,
        )
        .map_err(|e| (GARNETX_RC_REFUSED, e))?;
        alloc_out_buffer(spv, out_spv, out_spv_len);
        alloc_out_buffer(meta, out_meta, out_meta_len);
        return Ok(());
    }

    // Standalone single-stage compilation (vertex / fragment / forced-standalone kernel).
    let constants = FunctionConstantValues::defaults();
    let func_bc = func
        .bitcode_bytes()
        .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
    let mut entry_desc = EntryDescriptor::new(func_bc, EntryRef::Name(&func_name))
        .with_predecoded(&entry_cd.decoded)
        .with_air_hash(func_hash);
    let expanded = expand_linked_sources_resolved(linked_entries, budget)?;
    push_expanded_linked(&mut entry_desc, &expanded, &constants);
    let mut inputs = LoweringInputs::new();
    inputs.open_cl_mode = open_cl;
    inputs.rt_curves = rt_curves;
    inputs.rt_motion = rt_motion;
    inputs.rt_ift = rt_ift;
    inputs.partial_threadgroups = partial_threadgroups;
    inputs.stage_input = stage_input;
    if wide_buffers {
        let pstage = match stage {
            FunctionStage::Vertex => Some(metal2vulkan::pipeline::Stage::Vertex),
            FunctionStage::Fragment => Some(metal2vulkan::pipeline::Stage::Fragment),
            FunctionStage::Kernel => Some(metal2vulkan::pipeline::Stage::Kernel),
            FunctionStage::Object => Some(metal2vulkan::pipeline::Stage::Object),
            FunctionStage::Mesh => Some(metal2vulkan::pipeline::Stage::Mesh),
            _ => None,
        };
        if let Some(st) = pstage {
            for idx in 0..31u32 {
                inputs.psb_slots.insert(metal2vulkan::pipeline::SlotRef {
                    stage: st,
                    class: metal2vulkan::pipeline::SlotClass::Buffer,
                    index: idx,
                });
            }
        }
    }
    let dev_profile = device.profile();
    let (compiled_res, _report) = dev_profile.compile_entry(&entry_desc, &inputs, budget);
    let compiled = compiled_res.map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
    let standalone = dev_profile
        .link_standalone(&compiled)
        .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
    let spv = words_to_bytes(&standalone.words);
    let meta = metadata::serialize_standalone_meta(
        device,
        &compiled,
        &standalone.layout,
        &func_name,
        spv.len(),
        &entry_cd.caps,
        device_ml_rt,
    )
    .map_err(|e| (GARNETX_RC_REFUSED, e))?;
    alloc_out_buffer(spv, out_spv, out_spv_len);
    alloc_out_buffer(meta, out_meta, out_meta_len);
    Ok(())
}

#[no_mangle]
pub extern "C" fn garnetx_v4_module_create(
    air: *const u8,
    air_len: usize,
    out_module: *mut *mut GarnetxV4Module,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(err, err_len, || {
        if out_module.is_null() {
            return Err((GARNETX_RC_BAD_ARGS, "out_module is null".to_owned()));
        }
        unsafe {
            *out_module = ptr::null_mut();
        }
        let air_bytes = read_bytes(air, air_len, "air")?;
        let budget = Budget::with_deadline(
            Instant::now().checked_add(Duration::from_millis(u64::from(DEFAULT_TIMEOUT_MS))),
        );
        let parsed = CachedModule::parse(air_bytes, &budget)?;
        let boxed = Box::new(GarnetxV4Module {
            inner: Arc::new(parsed),
        });
        unsafe {
            *out_module = Box::into_raw(boxed);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn garnetx_v4_module_destroy(module: *mut GarnetxV4Module) {
    if module.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(module));
    }));
}

#[no_mangle]
pub extern "C" fn garnetx_v4_translate_stage(
    air: *const u8,
    air_len: usize,
    entry_name: *const u8,
    entry_name_len: usize,
    linked: *const GarnetxV4LinkedModule,
    nlinked: usize,
    profile: *const GarnetxV4DeviceProfile,
    opts: *const GarnetxV4CompileOptions,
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
        if nlinked > MAX_LINKED_MODULES || (nlinked > 0 && linked.is_null()) {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!("invalid linked module list (count={nlinked})"),
            ));
        }
        let air_bytes = read_bytes(air, air_len, "air")?;
        let name = read_opt_utf8(entry_name, entry_name_len, "entry_name")?;
        let (device, device_ml_rt, raw_profile) = read_profile(profile)?;
        let options = read_options(opts)?;
        let budget = options.budget();

        let entry_mod = CachedModule::parse(air_bytes, &budget)?;
        let linked_slice = if nlinked > 0 {
            unsafe { slice::from_raw_parts(linked, nlinked) }
        } else {
            &[]
        };
        let linked_entries = resolve_raw_linked(linked_slice, &budget)?;

        translate_stage_core(
            &entry_mod,
            name,
            &linked_entries,
            &device,
            device_ml_rt,
            &raw_profile,
            &options,
            &budget,
            out_spv,
            out_spv_len,
            out_meta,
            out_meta_len,
        )
    })
}

#[no_mangle]
pub extern "C" fn garnetx_v4_translate_stage_modules(
    module: *const GarnetxV4Module,
    entry_name: *const u8,
    entry_name_len: usize,
    linked: *const GarnetxV4LinkedHandle,
    nlinked: usize,
    profile: *const GarnetxV4DeviceProfile,
    opts: *const GarnetxV4CompileOptions,
    out_spv: *mut *mut u8,
    out_spv_len: *mut usize,
    out_meta: *mut *mut u8,
    out_meta_len: *mut usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(err, err_len, || {
        if module.is_null() {
            return Err((GARNETX_RC_BAD_ARGS, "module handle is null".to_owned()));
        }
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
        if nlinked > MAX_LINKED_MODULES || (nlinked > 0 && linked.is_null()) {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!("invalid linked module handle list (count={nlinked})"),
            ));
        }
        let name = read_opt_utf8(entry_name, entry_name_len, "entry_name")?;
        let (device, device_ml_rt, raw_profile) = read_profile(profile)?;
        let options = read_options(opts)?;
        let budget = options.budget();

        let entry_mod = unsafe { &(*module).inner };
        let linked_slice = if nlinked > 0 {
            unsafe { slice::from_raw_parts(linked, nlinked) }
        } else {
            &[]
        };
        let linked_entries = resolve_handle_linked(linked_slice)?;

        translate_stage_core(
            entry_mod,
            name,
            &linked_entries,
            &device,
            device_ml_rt,
            &raw_profile,
            &options,
            &budget,
            out_spv,
            out_spv_len,
            out_meta,
            out_meta_len,
        )
    })
}

fn check_matmul2d_profile(
    prof: &GarnetxV4DeviceProfile,
    ty: Option<garnet_wmma_spv::MmaType>,
) -> Result<(), (i32, String)> {
    if prof.api_version != 0 {
        let major = (prof.api_version >> 22) & 0x7f;
        let minor = (prof.api_version >> 12) & 0x3ff;
        if (major, minor) < (1, 3) {
            return Err((
                GARNETX_RC_REFUSED,
                format!("cooperative-matrix emitter requires Vulkan 1.3+, got {major}.{minor}"),
            ));
        }
    }

    let req_base = device_profile::FEAT_COOPERATIVE_MATRIX
        | device_profile::FEAT_SUBGROUP_SIZE_CONTROL
        | device_profile::FEAT_COMPUTE_FULL_SUBGROUPS
        | device_profile::FEAT_BUFFER_DEVICE_ADDRESS
        | device_profile::FEAT_SHADER_INT64
        | device_profile::FEAT_VULKAN_MEMORY_MODEL;
    if (prof.feature_flags & req_base) != req_base {
        return Err((
            GARNETX_RC_REFUSED,
            format!(
                "device profile missing cooperative-matrix prerequisites (missing={:#x})",
                req_base & !prof.feature_flags
            ),
        ));
    }

    let sg_min = if prof.min_subgroup_size > 0 {
        prof.min_subgroup_size
    } else {
        32
    };
    let sg_max = if prof.max_subgroup_size > 0 {
        prof.max_subgroup_size
    } else {
        64
    };
    if sg_min > 32 || sg_max < 32 {
        return Err((
            GARNETX_RC_REFUSED,
            format!("device subgroup size range {sg_min}..={sg_max} excludes 32"),
        ));
    }

    if let Some(ty) = ty {
        let mut req_ty = 0u64;
        if ty.needs_16bit_storage() {
            req_ty |= device_profile::FEAT_STORAGE_16BIT | device_profile::FEAT_SHADER_INT16;
        }
        if ty.needs_8bit_storage() {
            req_ty |= device_profile::FEAT_STORAGE_8BIT | device_profile::FEAT_SHADER_INT8;
        }
        if ty.needs_f16() {
            req_ty |= device_profile::FEAT_SHADER_FLOAT16;
        }
        if ty.needs_bf16() {
            req_ty |= device_profile::FEAT_SHADER_BFLOAT16;
        }
        if ty.needs_fp8() {
            req_ty |= device_profile::FEAT_SHADER_FLOAT8;
        }
        if (prof.feature_flags & req_ty) != req_ty {
            return Err((
                GARNETX_RC_REFUSED,
                format!(
                    "device profile missing required feature flags for {} (missing={:#x})",
                    ty.tensor_matrix_tag().unwrap_or("custom"),
                    req_ty & !prof.feature_flags
                ),
            ));
        }
    }
    Ok(())
}

/// Translates a Metal 4 `matmul2d` AIR kernel directly to a cooperative-matrix SPIR-V module.
///
/// # Safety
/// Every non-null input pointer (`air`, `entry_name`, `profile`) must be valid to read for its
/// stated length/size, and every output pointer (`out_spv`, `out_spv_len`, `out_meta`,
/// `out_meta_len`, `err`) must be valid to write.
#[no_mangle]
pub unsafe extern "C" fn garnetx_v4_translate_matmul2d(
    air: *const u8,
    air_len: usize,
    entry_name: *const u8,
    entry_name_len: usize,
    profile: *const GarnetxV4DeviceProfile,
    out_spv: *mut *mut u8,
    out_spv_len: *mut usize,
    out_meta: *mut *mut u8,
    out_meta_len: *mut usize,
    err: *mut c_char,
    err_len: usize,
) -> c_int {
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
        let air_bytes = read_bytes(air, air_len, "air")?;
        let name = read_opt_utf8(entry_name, entry_name_len, "entry_name")?;
        let prof = if profile.is_null() {
            GarnetxV4DeviceProfile::default_radv()
        } else {
            let p = unsafe { *profile };
            p.validate().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
            p
        };

        check_matmul2d_profile(&prof, None)?;

        match garnet_wmma_spv::air_match::match_air_bytes(air_bytes, name) {
            Ok(mut matched) => {
                let (spv, meta) = emit_matched_matmul2d(&mut matched, &prof)?;
                alloc_out_buffer(spv, out_spv, out_spv_len);
                alloc_out_buffer(meta, out_meta, out_meta_len);
                Ok(())
            }
            Err(mm_err) => {
                let Ok(matched) =
                    garnet_wmma_spv::conv2d::air_match::match_conv2d_air_bytes(air_bytes, name)
                else {
                    return Err((GARNETX_RC_REFUSED, mm_err.to_string()));
                };
                let (spv, meta) = emit_matched_conv2d(&matched, &prof)?;
                alloc_out_buffer(spv, out_spv, out_spv_len);
                alloc_out_buffer(meta, out_meta, out_meta_len);
                Ok(())
            }
        }
    })
}

fn build_render_stage_source(
    func: Function,
    entry_cd: &CachedDecoded,
    linked_entries: &[LinkedEntry<'_>],
    device: &Device,
    budget: &Budget,
) -> Result<StageSource, (i32, String)> {
    if linked_entries.is_empty() {
        return Ok(StageSource::Function(FunctionDescriptor::new(func)));
    }
    if let Some((lf, dlibs)) = populate_linked_library_resolved(linked_entries, budget)? {
        let mut fdesc = FunctionDescriptor::new(func);
        fdesc.linked = lf;
        fdesc.libraries = dlibs;
        return Ok(StageSource::Function(fdesc));
    }
    let func_name = func.info().name.to_owned();
    let func_hash = func.info().air_hash;
    let func_bc = func
        .bitcode_bytes()
        .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
    let constants = FunctionConstantValues::defaults();
    let mut entry_desc = EntryDescriptor::new(func_bc, EntryRef::Name(&func_name))
        .with_predecoded(&entry_cd.decoded)
        .with_air_hash(func_hash);
    let expanded = expand_linked_sources_resolved(linked_entries, budget)?;
    push_expanded_linked(&mut entry_desc, &expanded, &constants);
    let inputs = LoweringInputs::new();
    let (compiled_res, _) = device.profile().compile_entry(&entry_desc, &inputs, budget);
    let compiled = compiled_res.map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
    Ok(StageSource::Compiled(compiled))
}

#[allow(clippy::too_many_arguments)]
fn translate_render_core(
    vert_mod: &CachedModule,
    vname: Option<&str>,
    vlinked_entries: &[LinkedEntry<'_>],
    frag_mod: Option<&CachedModule>,
    fname: Option<&str>,
    flinked_entries: &[LinkedEntry<'_>],
    device: &Device,
    device_ml_rt: device_profile::GarnetProfileExtras,
    raw_profile: &GarnetxV4DeviceProfile,
    options: &GarnetxV4CompileOptions,
    vertex_desc: Option<VertexDescriptor>,
    budget: &Budget,
    out_vert_spv: *mut *mut u8,
    out_vert_spv_len: *mut usize,
    out_frag_spv: *mut *mut u8,
    out_frag_spv_len: *mut usize,
    out_meta: *mut *mut u8,
    out_meta_len: *mut usize,
) -> Result<(), (i32, String)> {
    let (vfn, vcd) = vert_mod.select_and_decode(vname, budget)?;
    let mut caps = vcd.caps.clone();
    let mut is_opengl = air_inspect::is_opengl_glsl_module(&vcd.decoded.module);
    let vsrc = build_render_stage_source(vfn, &vcd, vlinked_entries, device, budget)?;
    let mut desc = RenderPipelineDescriptor::new(vsrc);
    if let Some(vd) = vertex_desc {
        desc.vertex_descriptor = Some(vd);
    }

    let rasterization_enabled = (options.flags & GARNETX_V4_OPT_RASTERIZATION_DISABLED) == 0;
    desc.rasterization_enabled = rasterization_enabled;
    if rasterization_enabled {
        if let Some(fmod) = frag_mod {
            let (ffn, fcd) = fmod.select_and_decode(fname, budget)?;
            caps.merge(&fcd.caps);
            is_opengl |= air_inspect::is_opengl_glsl_module(&fcd.decoded.module);
            let fsrc = build_render_stage_source(ffn, &fcd, flinked_entries, device, budget)?;
            desc.fragment = Some(fsrc);
        }
    }
    if is_opengl {
        desc.private.open_gl_mode_enabled = true;
    }

    for idx in 0..options.color_format_count as usize {
        let raw = options.color_formats[idx];
        if raw != 0 {
            let pf = pixel_format_from_raw(raw)?;
            desc.color_attachments[idx] = Some(ColorAttachmentDescriptor::new(pf));
        }
    }
    if options.depth_format != 0 {
        desc.depth_format = Some(pixel_format_from_raw(options.depth_format)?);
    }
    if options.stencil_format != 0 {
        desc.stencil_format = Some(pixel_format_from_raw(options.stencil_format)?);
    }
    if options.raster_samples != 0 {
        desc.raster_sample_count = options.raster_samples;
    }

    let pipeline = device
        .compile_render_pipeline(&desc, budget)
        .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;

    let vert_stage = pipeline
        .stages
        .iter()
        .find(|s| s.stage == vk::ShaderStage::VERTEX)
        .ok_or_else(|| {
            (
                GARNETX_RC_REFUSED,
                "render pipeline produced no vertex stage".to_owned(),
            )
        })?;
    let frag_stage = pipeline
        .stages
        .iter()
        .find(|s| s.stage == vk::ShaderStage::FRAGMENT);

    let meta = metadata::serialize_render_meta(device, raw_profile, &pipeline, &caps, device_ml_rt)
        .map_err(|e| (GARNETX_RC_REFUSED, e))?;

    alloc_out_buffer(vert_stage.spirv_bytes(), out_vert_spv, out_vert_spv_len);
    if let Some(fs) = frag_stage {
        if !out_frag_spv.is_null() && !out_frag_spv_len.is_null() {
            alloc_out_buffer(fs.spirv_bytes(), out_frag_spv, out_frag_spv_len);
        }
    }
    alloc_out_buffer(meta, out_meta, out_meta_len);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn translate_render_impl(
    vert_air: *const u8,
    vert_air_len: usize,
    vert_name: *const u8,
    vert_name_len: usize,
    vert_linked: *const GarnetxV4LinkedModule,
    nvert_linked: usize,
    frag_air: *const u8,
    frag_air_len: usize,
    frag_name: *const u8,
    frag_name_len: usize,
    frag_linked: *const GarnetxV4LinkedModule,
    nfrag_linked: usize,
    profile: *const GarnetxV4DeviceProfile,
    opts: *const GarnetxV4CompileOptions,
    out_vert_spv: *mut *mut u8,
    out_vert_spv_len: *mut usize,
    out_frag_spv: *mut *mut u8,
    out_frag_spv_len: *mut usize,
    out_meta: *mut *mut u8,
    out_meta_len: *mut usize,
) -> Result<(), (i32, String)> {
    if out_vert_spv.is_null()
        || out_vert_spv_len.is_null()
        || out_meta.is_null()
        || out_meta_len.is_null()
    {
        return Err((GARNETX_RC_BAD_ARGS, "null output pointer".to_owned()));
    }
    if nvert_linked > MAX_LINKED_MODULES || (nvert_linked > 0 && vert_linked.is_null()) {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!("invalid vertex linked module list (count={nvert_linked})"),
        ));
    }
    if nfrag_linked > MAX_LINKED_MODULES || (nfrag_linked > 0 && frag_linked.is_null()) {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!("invalid fragment linked module list (count={nfrag_linked})"),
        ));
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
    let vbytes = read_bytes(vert_air, vert_air_len, "vert_air")?;
    let vname = read_opt_utf8(vert_name, vert_name_len, "vert_name")?;
    let vlinked_slice = if nvert_linked > 0 {
        unsafe { slice::from_raw_parts(vert_linked, nvert_linked) }
    } else {
        &[]
    };
    let (device, device_ml_rt, raw_profile) = read_profile(profile)?;
    let options = read_options(opts)?;
    let vertex_desc = read_vertex_descriptor(options.vertex_descriptor)?;
    let budget = options.budget();

    let vert_mod = CachedModule::parse(vbytes, &budget)?;
    let vlinked_entries = resolve_raw_linked(vlinked_slice, &budget)?;

    let has_frag = !frag_air.is_null() && frag_air_len > 0;
    let mut owned_frag_mod: Option<CachedModule> = None;
    let mut fname: Option<&str> = None;
    let mut flinked_entries: Vec<LinkedEntry<'_>> = Vec::new();
    let mut shared_vert_frag = false;

    if has_frag {
        if out_frag_spv.is_null() || out_frag_spv_len.is_null() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "frag_air provided without out_frag_spv outputs".to_owned(),
            ));
        }
        let fbytes = read_bytes(frag_air, frag_air_len, "frag_air")?;
        fname = read_opt_utf8(frag_name, frag_name_len, "frag_name")?;
        let flinked_slice = if nfrag_linked > 0 {
            unsafe { slice::from_raw_parts(frag_linked, nfrag_linked) }
        } else {
            &[]
        };
        if fbytes.len() == vbytes.len() && (fbytes.as_ptr() == vbytes.as_ptr() || fbytes == vbytes)
        {
            shared_vert_frag = true;
        } else {
            owned_frag_mod = Some(CachedModule::parse(fbytes, &budget)?);
        }
        flinked_entries = resolve_raw_linked(flinked_slice, &budget)?;
    }

    let frag_mod_ref = if shared_vert_frag {
        Some(&vert_mod)
    } else {
        owned_frag_mod.as_ref()
    };

    translate_render_core(
        &vert_mod,
        vname,
        &vlinked_entries,
        frag_mod_ref,
        fname,
        &flinked_entries,
        &device,
        device_ml_rt,
        &raw_profile,
        &options,
        vertex_desc,
        &budget,
        out_vert_spv,
        out_vert_spv_len,
        out_frag_spv,
        out_frag_spv_len,
        out_meta,
        out_meta_len,
    )
}

#[no_mangle]
pub extern "C" fn garnetx_v4_translate_render(
    vert_air: *const u8,
    vert_air_len: usize,
    vert_name: *const u8,
    vert_name_len: usize,
    frag_air: *const u8,
    frag_air_len: usize,
    frag_name: *const u8,
    frag_name_len: usize,
    profile: *const GarnetxV4DeviceProfile,
    opts: *const GarnetxV4CompileOptions,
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
        translate_render_impl(
            vert_air,
            vert_air_len,
            vert_name,
            vert_name_len,
            ptr::null(),
            0,
            frag_air,
            frag_air_len,
            frag_name,
            frag_name_len,
            ptr::null(),
            0,
            profile,
            opts,
            out_vert_spv,
            out_vert_spv_len,
            out_frag_spv,
            out_frag_spv_len,
            out_meta,
            out_meta_len,
        )
    })
}

#[no_mangle]
pub extern "C" fn garnetx_v4_translate_render_linked(
    vert_air: *const u8,
    vert_air_len: usize,
    vert_name: *const u8,
    vert_name_len: usize,
    vert_linked: *const GarnetxV4LinkedModule,
    nvert_linked: usize,
    frag_air: *const u8,
    frag_air_len: usize,
    frag_name: *const u8,
    frag_name_len: usize,
    frag_linked: *const GarnetxV4LinkedModule,
    nfrag_linked: usize,
    profile: *const GarnetxV4DeviceProfile,
    opts: *const GarnetxV4CompileOptions,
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
        translate_render_impl(
            vert_air,
            vert_air_len,
            vert_name,
            vert_name_len,
            vert_linked,
            nvert_linked,
            frag_air,
            frag_air_len,
            frag_name,
            frag_name_len,
            frag_linked,
            nfrag_linked,
            profile,
            opts,
            out_vert_spv,
            out_vert_spv_len,
            out_frag_spv,
            out_frag_spv_len,
            out_meta,
            out_meta_len,
        )
    })
}

#[no_mangle]
pub extern "C" fn garnetx_v4_translate_render_modules(
    vert_module: *const GarnetxV4Module,
    vert_name: *const u8,
    vert_name_len: usize,
    vert_linked: *const GarnetxV4LinkedHandle,
    nvert_linked: usize,
    frag_module: *const GarnetxV4Module,
    frag_name: *const u8,
    frag_name_len: usize,
    frag_linked: *const GarnetxV4LinkedHandle,
    nfrag_linked: usize,
    profile: *const GarnetxV4DeviceProfile,
    opts: *const GarnetxV4CompileOptions,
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
        if vert_module.is_null() {
            return Err((GARNETX_RC_BAD_ARGS, "vert_module handle is null".to_owned()));
        }
        if out_vert_spv.is_null()
            || out_vert_spv_len.is_null()
            || out_meta.is_null()
            || out_meta_len.is_null()
        {
            return Err((GARNETX_RC_BAD_ARGS, "null output pointer".to_owned()));
        }
        if nvert_linked > MAX_LINKED_MODULES || (nvert_linked > 0 && vert_linked.is_null()) {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!("invalid vertex linked module handle list (count={nvert_linked})"),
            ));
        }
        if nfrag_linked > MAX_LINKED_MODULES || (nfrag_linked > 0 && frag_linked.is_null()) {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!("invalid fragment linked module handle list (count={nfrag_linked})"),
            ));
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
        let vname = read_opt_utf8(vert_name, vert_name_len, "vert_name")?;
        let vlinked_slice = if nvert_linked > 0 {
            unsafe { slice::from_raw_parts(vert_linked, nvert_linked) }
        } else {
            &[]
        };
        let (device, device_ml_rt, raw_profile) = read_profile(profile)?;
        let options = read_options(opts)?;
        let vertex_desc = read_vertex_descriptor(options.vertex_descriptor)?;
        let budget = options.budget();

        let vert_mod = unsafe { &(*vert_module).inner };
        let vlinked_entries = resolve_handle_linked(vlinked_slice)?;

        let (frag_mod, fname, flinked_entries) = if !frag_module.is_null() {
            if out_frag_spv.is_null() || out_frag_spv_len.is_null() {
                return Err((
                    GARNETX_RC_BAD_ARGS,
                    "frag_module provided without out_frag_spv outputs".to_owned(),
                ));
            }
            let fname = read_opt_utf8(frag_name, frag_name_len, "frag_name")?;
            let flinked_slice = if nfrag_linked > 0 {
                unsafe { slice::from_raw_parts(frag_linked, nfrag_linked) }
            } else {
                &[]
            };
            let flinked_entries = resolve_handle_linked(flinked_slice)?;
            (
                Some(unsafe { &*(*frag_module).inner }),
                fname,
                flinked_entries,
            )
        } else {
            (None, None, Vec::new())
        };

        translate_render_core(
            vert_mod,
            vname,
            &vlinked_entries,
            frag_mod,
            fname,
            &flinked_entries,
            &device,
            device_ml_rt,
            &raw_profile,
            &options,
            vertex_desc,
            &budget,
            out_vert_spv,
            out_vert_spv_len,
            out_frag_spv,
            out_frag_spv_len,
            out_meta,
            out_meta_len,
        )
    })
}

#[no_mangle]
pub extern "C" fn garnetx_v4_specialize_spirv(
    spv: *const u8,
    spv_len: usize,
    spec_ids: *const u32,
    spec_vals: *const u32,
    count: usize,
    out_spv: *mut *mut u8,
    out_spv_len: *mut usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(err, err_len, || {
        if out_spv.is_null() || out_spv_len.is_null() {
            return Err((GARNETX_RC_BAD_ARGS, "null output pointer".to_owned()));
        }
        unsafe {
            *out_spv = ptr::null_mut();
            *out_spv_len = 0;
        }
        if count > 4096 || (count > 0 && (spec_ids.is_null() || spec_vals.is_null())) {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "invalid specialization array".to_owned(),
            ));
        }
        let bytes = read_bytes(spv, spv_len, "spv")?;
        if bytes.len() < 20 || (bytes.len() & 3) != 0 {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!("SPIR-V byte length {} is invalid", bytes.len()),
            ));
        }
        let mut words = Vec::with_capacity(bytes.len() / 4);
        for &chunk in bytes.as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(chunk));
        }
        let mut pairs: Vec<(u32, u64)> = Vec::with_capacity(count);
        if count > 0 {
            let ids = unsafe { slice::from_raw_parts(spec_ids, count) };
            let vals = unsafe { slice::from_raw_parts(spec_vals, count) };
            for (&id, &val) in ids.iter().zip(vals.iter()) {
                pairs.push((id, u64::from(val)));
            }
        }
        let specialized = metal2vulkan::pipeline::specialize(&words, &pairs)
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
        alloc_out_buffer(words_to_bytes(&specialized), out_spv, out_spv_len);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn garnetx_v4_texture_word(
    pixel_format: u32,
    swz_r: u32,
    swz_g: u32,
    swz_b: u32,
    swz_a: u32,
    out_word: *mut u32,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        if out_word.is_null() {
            return GARNETX_RC_BAD_ARGS;
        }
        let Some(&pf) = PixelFormat::ALL.iter().find(|p| p.as_raw() == pixel_format) else {
            return GARNETX_RC_REFUSED;
        };
        let lookup_swz = |raw: u32| -> Option<TextureSwizzle> {
            TextureSwizzle::ALL
                .iter()
                .copied()
                .find(|s| s.as_raw() == raw)
        };
        let (Some(r), Some(g), Some(b), Some(a)) = (
            lookup_swz(swz_r),
            lookup_swz(swz_g),
            lookup_swz(swz_b),
            lookup_swz(swz_a),
        ) else {
            return GARNETX_RC_BAD_ARGS;
        };
        let Some(TextureWord(word)) = TextureWord::of(pf, TextureSwizzleChannels::new(r, g, b, a))
        else {
            return GARNETX_RC_REFUSED;
        };
        unsafe {
            *out_word = word;
        }
        GARNETX_RC_OK
    })) {
        Ok(rc) => rc,
        Err(_) => GARNETX_RC_PANIC,
    }
}

#[no_mangle]
pub extern "C" fn garnetx_v4_bicubic_texels(mtl_pixel_format: u32, swizzle_packed: u32) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if mtl_pixel_format == 0 {
            return BICUBIC_TEXELS_UNBOUND;
        }
        let Some(&pf) = PixelFormat::ALL
            .iter()
            .find(|p| p.as_raw() == mtl_pixel_format)
        else {
            return 0;
        };
        let lookup_swz = |raw: u32| -> Option<TextureSwizzle> {
            TextureSwizzle::ALL
                .iter()
                .copied()
                .find(|s| s.as_raw() == raw)
        };
        let (Some(r), Some(g), Some(b), Some(a)) = (
            lookup_swz(swizzle_packed & 0xFF),
            lookup_swz((swizzle_packed >> 8) & 0xFF),
            lookup_swz((swizzle_packed >> 16) & 0xFF),
            lookup_swz((swizzle_packed >> 24) & 0xFF),
        ) else {
            return 0;
        };
        bicubic_texels_word(pf, TextureSwizzleChannels::new(r, g, b, a)).unwrap_or(0)
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn garnetx_v4_int_channels(mtl_pixel_format: u32) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if mtl_pixel_format == 0 {
            return 0;
        }
        let Some(&pf) = PixelFormat::ALL
            .iter()
            .find(|p| p.as_raw() == mtl_pixel_format)
        else {
            return 0;
        };
        integer_channels_word(pf)
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn garnetx_v4_sampler_word(
    min_filter: u32,
    mag_filter: u32,
    mip_filter: u32,
    s_addr: u32,
    t_addr: u32,
    r_addr: u32,
    border_color: u32,
    normalized_coords: u32,
    lod_min_clamp: f32,
    lod_max_clamp: f32,
    max_anisotropy: u32,
    compare_func: u32,
    reduction_mode: u32,
    out_word: *mut u32,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        if out_word.is_null() {
            return GARNETX_RC_BAD_ARGS;
        }
        let find_filter = |raw: u32| {
            SamplerMinMagFilter::ALL
                .iter()
                .copied()
                .find(|v| v.as_raw() == raw)
        };
        let find_addr = |raw: u32| {
            SamplerAddressMode::ALL
                .iter()
                .copied()
                .find(|v| v.as_raw() == raw)
        };
        let (
            Some(min_f),
            Some(mag_f),
            Some(mip_f),
            Some(sa),
            Some(ta),
            Some(ra),
            Some(bc),
            Some(cf),
            Some(rm),
        ) = (
            find_filter(min_filter),
            find_filter(mag_filter),
            SamplerMipFilter::ALL
                .iter()
                .copied()
                .find(|v| v.as_raw() == mip_filter),
            find_addr(s_addr),
            find_addr(t_addr),
            find_addr(r_addr),
            SamplerBorderColor::ALL
                .iter()
                .copied()
                .find(|v| v.as_raw() == border_color),
            CompareFunction::ALL
                .iter()
                .copied()
                .find(|v| v.as_raw() == compare_func),
            SamplerReductionMode::ALL
                .iter()
                .copied()
                .find(|v| v.as_raw() == reduction_mode),
        )
        else {
            return GARNETX_RC_BAD_ARGS;
        };
        let mut d = SamplerDescriptor::new();
        d.min_filter = min_f;
        d.mag_filter = mag_f;
        d.mip_filter = mip_f;
        d.s_address_mode = sa;
        d.t_address_mode = ta;
        d.r_address_mode = ra;
        d.border_color = bc;
        d.normalized_coordinates = normalized_coords != 0;
        d.lod_min_clamp = lod_min_clamp;
        d.lod_max_clamp = lod_max_clamp;
        d.max_anisotropy = max_anisotropy.max(1);
        d.compare_function = cf;
        d.reduction_mode = rm;
        let SamplerWord(word) = SamplerWord::of(&d);
        unsafe {
            *out_word = word;
        }
        GARNETX_RC_OK
    })) {
        Ok(rc) => rc,
        Err(_) => GARNETX_RC_PANIC,
    }
}

#[no_mangle]
pub extern "C" fn garnetx_v4_rt_pipeline_profile(air: *const u8, air_len: usize) -> u32 {
    if air.is_null() || air_len == 0 || air_len > MAX_INPUT_BYTES {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let bytes = unsafe { slice::from_raw_parts(air, air_len) };
        rt_pipeline::rt_pipeline_profile(bytes)
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn garnetx_v4_lower_rt_raygen(
    spv: *const u8,
    spv_len: usize,
    flags: u32,
    out_spv: *mut *mut u8,
    out_spv_len: *mut usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(err, err_len, || {
        if out_spv.is_null() || out_spv_len.is_null() {
            return Err((GARNETX_RC_BAD_ARGS, "null output pointer".to_owned()));
        }
        unsafe {
            *out_spv = ptr::null_mut();
            *out_spv_len = 0;
        }
        let bytes = read_bytes(spv, spv_len, "spv")?;
        let raygen = rt_pipeline::lower_rt_pipeline_raygen(bytes, flags)
            .map_err(|e| (GARNETX_RC_REFUSED, e))?;
        alloc_out_buffer(raygen, out_spv, out_spv_len);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn garnetx_v4_lower_rt_stage(
    air: *const u8,
    air_len: usize,
    symbol: *const u8,
    symbol_len: usize,
    stage_kind: u32,
    profile: *const GarnetxV4DeviceProfile,
    out_spv: *mut *mut u8,
    out_spv_len: *mut usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    ffi_guard(err, err_len, || {
        if out_spv.is_null() || out_spv_len.is_null() {
            return Err((GARNETX_RC_BAD_ARGS, "null output pointer".to_owned()));
        }
        unsafe {
            *out_spv = ptr::null_mut();
            *out_spv_len = 0;
        }
        let air_bytes = read_bytes(air, air_len, "air")?;
        let sym = read_opt_utf8(symbol, symbol_len, "symbol")?
            .ok_or_else(|| (GARNETX_RC_BAD_ARGS, "symbol is required".to_owned()))?;
        let (device, _, prof) = read_profile(profile)?;
        let budget = Budget::with_deadline(
            Instant::now().checked_add(Duration::from_millis(u64::from(DEFAULT_TIMEOUT_MS))),
        );
        let out = rt_pipeline::lower_rt_stage(
            air_bytes,
            sym,
            stage_kind,
            &device,
            (prof.feature_flags & device_profile::FEAT_MULTI_LEVEL_RT) != 0,
            &budget,
        )
        .map_err(|e| (GARNETX_RC_REFUSED, e))?;
        alloc_out_buffer(out, out_spv, out_spv_len);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_version_is_4_and_default_radv_profile_is_valid() {
        assert_eq!(garnetx_abi_version(), 4);
        let p = GarnetxV4DeviceProfile::default_radv();
        let mut fp = [0u8; 32];
        let mut err = [0i8; 256];
        let rc = garnetx_v4_profile_fingerprint(&p, fp.as_mut_ptr(), err.as_mut_ptr(), err.len());
        assert_eq!(rc, GARNETX_RC_OK);
        assert_ne!(fp, [0u8; 32]);
    }

    #[test]
    fn bad_args_never_panic_and_report_error() {
        let mut spv: *mut u8 = ptr::null_mut();
        let mut spv_len = 0usize;
        let mut meta: *mut u8 = ptr::null_mut();
        let mut meta_len = 0usize;
        let mut err = [0i8; 256];
        let rc = garnetx_v4_translate_stage(
            ptr::null(),
            0,
            ptr::null(),
            0,
            ptr::null(),
            0,
            ptr::null(),
            ptr::null(),
            &mut spv,
            &mut spv_len,
            &mut meta,
            &mut meta_len,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, GARNETX_RC_BAD_ARGS);
        assert_ne!(err[0], 0);
    }

    #[test]
    fn unknown_profile_version_is_rejected() {
        let mut p = GarnetxV4DeviceProfile::default_radv();
        p.version = 3;
        let mut fp = [0u8; 32];
        let mut err = [0i8; 256];
        let rc = garnetx_v4_profile_fingerprint(&p, fp.as_mut_ptr(), err.as_mut_ptr(), err.len());
        assert_eq!(rc, GARNETX_RC_BAD_ARGS);
    }

    fn assemble_ir_to_bitcode(ll: &str) -> Vec<u8> {
        use std::io::Write;
        use std::process::{Command, Stdio};

        if let Ok(mut child) = Command::new("llvm-as")
            .args(["-o", "-", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(ll.as_bytes())
                .unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "llvm-as failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            return out.stdout;
        }

        let mut child = Command::new("clang")
            .args([
                "-x",
                "ir",
                "-emit-llvm",
                "-c",
                "-O0",
                "-Xclang",
                "-disable-llvm-passes",
                "-Wno-override-module",
                "-Wno-unused-command-line-argument",
                "-o",
                "-",
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("either llvm-as or clang must be on PATH");
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(ll.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "clang IR bitcode emit failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    }

    fn check_spv_header_and_val_env(spv: &[u8], target_env: &str) {
        assert!(spv.len() >= 20 && (spv.len() & 3) == 0);
        let magic = u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]);
        let version = u32::from_le_bytes([spv[4], spv[5], spv[6], spv[7]]);
        assert_eq!(magic, garnet_wmma_spv::spirv::SPIRV_MAGIC);
        assert_eq!(version, garnet_wmma_spv::spirv::SPIRV_VERSION_1_5);

        use std::io::Write;
        use std::process::{Command, Stdio};
        if let Ok(mut child) = Command::new("spirv-val")
            .args(["--target-env", target_env, "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            child.stdin.as_mut().unwrap().write_all(spv).unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "spirv-val ({target_env}) failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    fn check_spv_header_and_val(spv: &[u8]) {
        check_spv_header_and_val_env(spv, "vulkan1.3");
    }

    fn f1_matmul2d_ll(
        entry: &str,
        m: u32,
        n: u32,
        k: u32,
        simdgroups: u32,
        run_fn: &str,
        elem_names: [&str; 3],
    ) -> String {
        format!(
            r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.mpp::tensor_ops::matmul2d_descriptor" = type {{ i32, i32, i32, i8, i8, i8, i32 }}
%view = type {{ [2 x i32], ptr addrspace(1) }}

@desc = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {m}, i32 {n}, i32 {k}, i8 0, i8 0, i8 0, i32 0 }}, align 4

declare i32 @air.get_simdgroup_size.i32()
declare void @{run_fn}(ptr, ptr, i8, ptr, i8, ptr, i8, i32) section "air.externally_defined"

define void @{entry}(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c, <2 x i32> %tgid) {{
entry:
  %sg = call i32 @air.get_simdgroup_size.i32()
  %threads = mul i32 %sg, {simdgroups}
  %tx = extractelement <2 x i32> %tgid, i32 0
  %ty = extractelement <2 x i32> %tgid, i32 1
  %gx = mul i32 %tx, {n}
  %gy = mul i32 %ty, {m}

  %va = alloca %view, align 8
  %va_b = getelementptr inbounds %view, ptr %va, i64 0, i32 1
  store ptr addrspace(1) %a, ptr %va_b, align 8
  %va_0 = getelementptr inbounds %view, ptr %va, i64 0, i32 0, i64 0
  store i32 0, ptr %va_0, align 4
  %va_1 = getelementptr inbounds %view, ptr %va, i64 0, i32 0, i64 1
  store i32 %gy, ptr %va_1, align 4

  %vb = alloca %view, align 8
  %vb_b = getelementptr inbounds %view, ptr %vb, i64 0, i32 1
  store ptr addrspace(1) %b, ptr %vb_b, align 8
  %vb_0 = getelementptr inbounds %view, ptr %vb, i64 0, i32 0, i64 0
  store i32 %gx, ptr %vb_0, align 4
  %vb_1 = getelementptr inbounds %view, ptr %vb, i64 0, i32 0, i64 1
  store i32 0, ptr %vb_1, align 4

  %vc = alloca %view, align 8
  %vc_b = getelementptr inbounds %view, ptr %vc, i64 0, i32 1
  store ptr addrspace(1) %c, ptr %vc_b, align 8
  %vc_0 = getelementptr inbounds %view, ptr %vc, i64 0, i32 0, i64 0
  store i32 %gx, ptr %vc_0, align 4
  %vc_1 = getelementptr inbounds %view, ptr %vc, i64 0, i32 0, i64 1
  store i32 %gy, ptr %vc_1, align 4

  call void @{run_fn}(ptr @desc, ptr %va, i8 1, ptr %vb, i8 1, ptr %vc, i8 1, i32 %threads)
  ret void
}}

!air.kernel = !{{!0}}
!0 = !{{ptr @{entry}, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5, !6}}
!3 = !{{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<{a_ty}, dextents<int, 2>>"}}
!4 = !{{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<{b_ty}, dextents<int, 2>>"}}
!5 = !{{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<{c_ty}, dextents<int, 2>>"}}
!6 = !{{i32 3, !"air.threadgroup_position_in_grid"}}
!air.version = !{{!90}}
!air.language_version = !{{!91}}
!90 = !{{i32 2, i32 8, i32 0}}
!91 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#,
            a_ty = elem_names[0],
            b_ty = elem_names[1],
            c_ty = elem_names[2],
        )
    }

    fn f2_e4m3_kloop_ll() -> &'static str {
        r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"struct.mpp::tensor_ops::matmul2d_descriptor" = type { i32, i32, i32, i8, i8, i8, i32 }
%view = type { [2 x i32], ptr addrspace(1) }

@desc = internal unnamed_addr constant %"struct.mpp::tensor_ops::matmul2d_descriptor" { i32 32, i32 32, i32 64, i8 0, i8 0, i8 0, i32 1 }, align 4

declare i32 @air.get_simdgroup_size.i32()
declare i32 @air.get_extent_global_tensor.i32.p1(ptr addrspace(1), i32)
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i8, i32, i32, i32, i8, i8, i8, i32, ptr, i32) section "air.externally_defined"
declare ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i8, i32, i32, i32, i8, i8, i8, i32, ptr, i16, i32) section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_fp8e4m3_dv_fp8e4m3_f32(ptr, ptr, i8, ptr, i8, ptr, i32) section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i8, i32, i32, i32, i8, i8, i8, i32, ptr, ptr, i8, i8, i32, i32, i32) section "air.externally_defined"

define void @f2_e4m3_gemm(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c, <2 x i32> %tgid) {
entry:
  %sg = call i32 @air.get_simdgroup_size.i32()
  %threads = mul i32 %sg, 2
  %tx = extractelement <2 x i32> %tgid, i32 0
  %ty = extractelement <2 x i32> %tgid, i32 1
  %gx = mul i32 %tx, 32
  %gy = mul i32 %ty, 32
  %k_ext = call i32 @air.get_extent_global_tensor.i32.p1(ptr addrspace(1) %a, i32 0)
  %coop_buf = alloca [128 x i8], align 16
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i8 2, i32 32, i32 32, i32 64, i8 0, i8 0, i8 0, i32 1, ptr %coop_buf, i32 %threads)
  %coop_ptr = call ptr @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i8 2, i32 32, i32 32, i32 64, i8 0, i8 0, i8 0, i32 1, ptr %coop_buf, i16 -1, i32 %threads)
  br label %hdr

hdr:
  %k = phi i32 [ 0, %entry ], [ %k_next, %body ]
  %cmp = icmp ult i32 %k, %k_ext
  br i1 %cmp, label %body, label %exit

body:
  %va = alloca %view, align 8
  %va_b = getelementptr inbounds %view, ptr %va, i64 0, i32 1
  store ptr addrspace(1) %a, ptr %va_b, align 8
  %va_0 = getelementptr inbounds %view, ptr %va, i64 0, i32 0, i64 0
  store i32 %k, ptr %va_0, align 4
  %va_1 = getelementptr inbounds %view, ptr %va, i64 0, i32 0, i64 1
  store i32 %gy, ptr %va_1, align 4

  %vb = alloca %view, align 8
  %vb_b = getelementptr inbounds %view, ptr %vb, i64 0, i32 1
  store ptr addrspace(1) %b, ptr %vb_b, align 8
  %vb_0 = getelementptr inbounds %view, ptr %vb, i64 0, i32 0, i64 0
  store i32 %gx, ptr %vb_0, align 4
  %vb_1 = getelementptr inbounds %view, ptr %vb, i64 0, i32 0, i64 1
  store i32 %k, ptr %vb_1, align 4

  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_fp8e4m3_dv_fp8e4m3_f32(ptr @desc, ptr %va, i8 1, ptr %vb, i8 1, ptr %coop_ptr, i32 %threads)
  %k_next = add i32 %k, 64
  br label %hdr

exit:
  %vc = alloca %view, align 8
  %vc_b = getelementptr inbounds %view, ptr %vc, i64 0, i32 1
  store ptr addrspace(1) %c, ptr %vc_b, align 8
  %vc_0 = getelementptr inbounds %view, ptr %vc, i64 0, i32 0, i64 0
  store i32 %gx, ptr %vc_0, align 4
  %vc_1 = getelementptr inbounds %view, ptr %vc, i64 0, i32 0, i64 1
  store i32 %gy, ptr %vc_1, align 4

  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32(i8 2, i32 32, i32 32, i32 64, i8 0, i8 0, i8 0, i32 1, ptr %coop_buf, ptr %vc, i8 1, i8 2, i32 268435464, i32 268435464, i32 %threads)
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @f2_e4m3_gemm, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<fp8_e4m3, dextents<int, 2>>"}
!4 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<fp8_e4m3, dextents<int, 2>>"}
!5 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 2>>"}
!6 = !{i32 3, !"air.threadgroup_position_in_grid"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 4, i32 0, i32 0}
"#
    }

    #[test]
    fn profile_fingerprint_ffi_tracks_matrix_feature_bits() {
        let base = GarnetxV4DeviceProfile::default_radv();
        let mut fp_base = [0u8; 32];
        let mut err = [0i8; 256];
        assert_eq!(
            garnetx_v4_profile_fingerprint(
                &base,
                fp_base.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len()
            ),
            GARNETX_RC_OK
        );

        let mut seen = vec![fp_base];
        for bit in [
            device_profile::FEAT_COOPERATIVE_MATRIX,
            device_profile::FEAT_SHADER_BFLOAT16,
            device_profile::FEAT_SHADER_FLOAT8,
        ] {
            let mut p = base;
            p.feature_flags |= bit;
            let mut fp = [0u8; 32];
            assert_eq!(
                garnetx_v4_profile_fingerprint(&p, fp.as_mut_ptr(), err.as_mut_ptr(), err.len()),
                GARNETX_RC_OK
            );
            assert!(!seen.contains(&fp));
            seen.push(fp);
        }
    }

    #[test]
    fn translate_matmul2d_enforces_bad_args_and_feature_gates() {
        let mut spv: *mut u8 = ptr::null_mut();
        let mut spv_len = 0usize;
        let mut meta: *mut u8 = ptr::null_mut();
        let mut meta_len = 0usize;
        let mut err = [0i8; 256];

        // Null output pointers -> BAD_ARGS
        let rc = unsafe {
            garnetx_v4_translate_matmul2d(
                b"dummy".as_ptr(),
                5,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null_mut(),
                &mut spv_len,
                &mut meta,
                &mut meta_len,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, GARNETX_RC_BAD_ARGS);

        // Missing FEAT_COOPERATIVE_MATRIX (default_radv and NULL profile) -> REFUSED
        let base = GarnetxV4DeviceProfile::default_radv();
        for prof_ptr in [ptr::null(), &base as *const _] {
            let rc = unsafe {
                garnetx_v4_translate_matmul2d(
                    b"dummy".as_ptr(),
                    5,
                    ptr::null(),
                    0,
                    prof_ptr,
                    &mut spv,
                    &mut spv_len,
                    &mut meta,
                    &mut meta_len,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_eq!(rc, GARNETX_RC_REFUSED);
            assert!(spv.is_null() && meta.is_null());
        }

        // Missing subgroup control / full subgroups -> REFUSED
        for drop_bit in [
            device_profile::FEAT_SUBGROUP_SIZE_CONTROL,
            device_profile::FEAT_COMPUTE_FULL_SUBGROUPS,
            device_profile::FEAT_BUFFER_DEVICE_ADDRESS,
        ] {
            let mut p = base;
            p.feature_flags |= device_profile::FEAT_COOPERATIVE_MATRIX;
            p.feature_flags &= !drop_bit;
            let rc = unsafe {
                garnetx_v4_translate_matmul2d(
                    b"dummy".as_ptr(),
                    5,
                    ptr::null(),
                    0,
                    &p,
                    &mut spv,
                    &mut spv_len,
                    &mut meta,
                    &mut meta_len,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_eq!(rc, GARNETX_RC_REFUSED);
        }

        // Non-matmul2d AIR bytes with full matrix flags -> REFUSED
        let mut full = base;
        full.feature_flags |= device_profile::FEAT_COOPERATIVE_MATRIX
            | device_profile::FEAT_SHADER_BFLOAT16
            | device_profile::FEAT_SHADER_FLOAT8;
        let rc = unsafe {
            garnetx_v4_translate_matmul2d(
                b"NOT_AN_AIR_MODULE".as_ptr(),
                17,
                ptr::null(),
                0,
                &full,
                &mut spv,
                &mut spv_len,
                &mut meta,
                &mut meta_len,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc, GARNETX_RC_REFUSED);
    }

    #[test]
    fn translate_matmul2d_f1_and_f2_emit_valid_spirv_and_meta() {
        let mut prof = GarnetxV4DeviceProfile::default_radv();
        prof.feature_flags |= device_profile::FEAT_COOPERATIVE_MATRIX;

        // 1. F1 f16 -> f32 (64x64, 4 simdgroups, dynamic K)
        let f1_ll = f1_matmul2d_ll(
            "f1_f16_gemm",
            64,
            64,
            0,
            4,
            "__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32",
            ["half", "half", "float"],
        );
        let f1_bc = assemble_ir_to_bitcode(&f1_ll);
        let entry = b"f1_f16_gemm";

        let mut spv: *mut u8 = ptr::null_mut();
        let mut spv_len = 0usize;
        let mut meta: *mut u8 = ptr::null_mut();
        let mut meta_len = 0usize;
        let mut err = [0i8; 512];

        let rc = unsafe {
            garnetx_v4_translate_matmul2d(
                f1_bc.as_ptr(),
                f1_bc.len(),
                entry.as_ptr(),
                entry.len(),
                &prof,
                &mut spv,
                &mut spv_len,
                &mut meta,
                &mut meta_len,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(
            rc,
            GARNETX_RC_OK,
            "F1 f16 failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        let spv_slice = unsafe { slice::from_raw_parts(spv, spv_len) };
        let meta_slice = unsafe { slice::from_raw_parts(meta, meta_len) };
        check_spv_header_and_val(spv_slice);
        let mj: serde_json::Value = serde_json::from_slice(meta_slice).expect("valid meta_v3 JSON");
        assert_eq!(mj["tensor_matrix"], "f16");
        assert_eq!(mj["kernel_dispatch"], "Workgroups");
        assert_eq!(mj["local_size"], serde_json::json!([128, 1, 1]));
        assert_eq!(mj["wmma"]["version"], garnet_wmma_spv::WMMA_VERSION);
        assert_eq!(mj["wmma"]["tier"], "B-direct");
        assert_eq!(mj["wmma"]["tile"], serde_json::json!([64, 64, 64]));
        assert_eq!(mj["bindings"].as_array().unwrap().len(), 3);
        garnetx_free(spv, spv_len);
        garnetx_free(meta, meta_len);

        // Insufficient shared memory refuses cleanly
        let mut tiny_lds = prof;
        tiny_lds.max_compute_shared_memory_size = 4096;
        let rc_lds = unsafe {
            garnetx_v4_translate_matmul2d(
                f1_bc.as_ptr(),
                f1_bc.len(),
                entry.as_ptr(),
                entry.len(),
                &tiny_lds,
                &mut spv,
                &mut spv_len,
                &mut meta,
                &mut meta_len,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc_lds, GARNETX_RC_REFUSED);

        // 2. F1 bf16 -> f32 requires FEAT_SHADER_BFLOAT16
        let bf16_ll = f1_matmul2d_ll(
            "f1_bf16_gemm",
            16,
            16,
            0,
            1,
            "__tensorops_impl_matmul2d_op_run_dv_b16_dv_b16_dv_f32",
            ["bfloat", "bfloat", "float"],
        );
        let bf16_bc = assemble_ir_to_bitcode(&bf16_ll);
        let rc_no_bf16 = unsafe {
            garnetx_v4_translate_matmul2d(
                bf16_bc.as_ptr(),
                bf16_bc.len(),
                ptr::null(),
                0,
                &prof,
                &mut spv,
                &mut spv_len,
                &mut meta,
                &mut meta_len,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc_no_bf16, GARNETX_RC_REFUSED);

        let mut prof_bf16 = prof;
        prof_bf16.feature_flags |= device_profile::FEAT_SHADER_BFLOAT16;
        let rc_bf16 = unsafe {
            garnetx_v4_translate_matmul2d(
                bf16_bc.as_ptr(),
                bf16_bc.len(),
                ptr::null(),
                0,
                &prof_bf16,
                &mut spv,
                &mut spv_len,
                &mut meta,
                &mut meta_len,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc_bf16, GARNETX_RC_OK);
        check_spv_header_and_val(unsafe { slice::from_raw_parts(spv, spv_len) });
        let mj_bf16: serde_json::Value =
            serde_json::from_slice(unsafe { slice::from_raw_parts(meta, meta_len) }).unwrap();
        assert_eq!(mj_bf16["tensor_matrix"], "bf16");
        assert_eq!(mj_bf16["wmma"]["tier"], "A");
        garnetx_free(spv, spv_len);
        garnetx_free(meta, meta_len);

        // 3. F2 cooperative-tensor K-loop e4m3 -> f32 requires FEAT_SHADER_FLOAT8
        let f2_bc = assemble_ir_to_bitcode(f2_e4m3_kloop_ll());
        let rc_no_fp8 = unsafe {
            garnetx_v4_translate_matmul2d(
                f2_bc.as_ptr(),
                f2_bc.len(),
                ptr::null(),
                0,
                &prof,
                &mut spv,
                &mut spv_len,
                &mut meta,
                &mut meta_len,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(rc_no_fp8, GARNETX_RC_REFUSED);

        let mut prof_fp8 = prof;
        prof_fp8.feature_flags |= device_profile::FEAT_SHADER_FLOAT8;
        let rc_fp8 = unsafe {
            garnetx_v4_translate_matmul2d(
                f2_bc.as_ptr(),
                f2_bc.len(),
                ptr::null(),
                0,
                &prof_fp8,
                &mut spv,
                &mut spv_len,
                &mut meta,
                &mut meta_len,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(
            rc_fp8,
            GARNETX_RC_OK,
            "F2 e4m3 failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        check_spv_header_and_val(unsafe { slice::from_raw_parts(spv, spv_len) });
        let mj_fp8: serde_json::Value =
            serde_json::from_slice(unsafe { slice::from_raw_parts(meta, meta_len) }).unwrap();
        assert_eq!(mj_fp8["tensor_matrix"], "e4m3");
        assert_eq!(mj_fp8["wmma"]["tier"], "B-direct");
        assert_eq!(mj_fp8["wmma"]["tile"], serde_json::json!([32, 32, 64]));
        garnetx_free(spv, spv_len);
        garnetx_free(meta, meta_len);
    }

    #[test]
    fn format_word_ffi_exports_match_metal2vulkan_format_helpers() {
        let pack_swz =
            |r: TextureSwizzle, g: TextureSwizzle, b: TextureSwizzle, a: TextureSwizzle| -> u32 {
                r.as_raw() | (g.as_raw() << 8) | (b.as_raw() << 16) | (a.as_raw() << 24)
            };
        let identity = pack_swz(
            TextureSwizzle::Red,
            TextureSwizzle::Green,
            TextureSwizzle::Blue,
            TextureSwizzle::Alpha,
        );
        assert_eq!(identity, 0x0504_0302);

        // Unbound (0): neutral bicubic word, zero integer channels.
        assert_eq!(
            garnetx_v4_bicubic_texels(0, identity),
            BICUBIC_TEXELS_UNBOUND
        );
        assert_ne!(BICUBIC_TEXELS_UNBOUND, 0);
        assert_eq!(garnetx_v4_bicubic_texels(0, 0), BICUBIC_TEXELS_UNBOUND);
        assert_eq!(garnetx_v4_int_channels(0), 0);

        // Unknown pixel format and invalid swizzle byte fail closed to 0.
        assert_eq!(garnetx_v4_bicubic_texels(0xFFFF_FFFF, identity), 0);
        assert_eq!(garnetx_v4_int_channels(0xFFFF_FFFF), 0);
        assert_eq!(
            garnetx_v4_bicubic_texels(PixelFormat::RGBA8Unorm.as_raw(), 0x0604_0302),
            0
        );

        // Valid float/unorm formats: bicubic_texels != 0, int_channels == 0.
        for pf in [
            PixelFormat::RGBA8Unorm,
            PixelFormat::BGRA8Unorm,
            PixelFormat::RGBA16Float,
            PixelFormat::RGBA32Float,
        ] {
            let expected = bicubic_texels_word(pf, TextureSwizzleChannels::DEFAULT).unwrap();
            let got = garnetx_v4_bicubic_texels(pf.as_raw(), identity);
            assert_eq!(got, expected, "{pf:?} identity");
            assert_ne!(got, 0, "{pf:?} bicubic must be non-zero");
            assert_eq!(
                garnetx_v4_int_channels(pf.as_raw()),
                0,
                "{pf:?} int_channels"
            );
        }

        // Non-identity swizzles alter border bits exactly as bicubic_texels_word does.
        let swz_bgra_one = TextureSwizzleChannels::new(
            TextureSwizzle::Blue,
            TextureSwizzle::Green,
            TextureSwizzle::Red,
            TextureSwizzle::One,
        );
        let packed_bgra_one = pack_swz(
            TextureSwizzle::Blue,
            TextureSwizzle::Green,
            TextureSwizzle::Red,
            TextureSwizzle::One,
        );
        let swz_zero_all = TextureSwizzleChannels::new(
            TextureSwizzle::Zero,
            TextureSwizzle::Zero,
            TextureSwizzle::Zero,
            TextureSwizzle::Zero,
        );
        for (pf, swz, packed) in [
            (PixelFormat::RGBA8Unorm, swz_bgra_one, packed_bgra_one),
            (PixelFormat::BGRA8Unorm, swz_bgra_one, packed_bgra_one),
            (PixelFormat::RGBA16Float, swz_zero_all, 0u32),
            (PixelFormat::RGBA32Float, swz_bgra_one, packed_bgra_one),
        ] {
            let expected = bicubic_texels_word(pf, swz).unwrap();
            let got = garnetx_v4_bicubic_texels(pf.as_raw(), packed);
            assert_eq!(got, expected, "{pf:?} swz={packed:#010x}");
            assert_ne!(got, 0);
        }
        assert_ne!(
            garnetx_v4_bicubic_texels(PixelFormat::RGBA8Unorm.as_raw(), identity),
            garnetx_v4_bicubic_texels(PixelFormat::RGBA8Unorm.as_raw(), packed_bgra_one)
        );
        assert_ne!(
            garnetx_v4_bicubic_texels(PixelFormat::RGBA16Float.as_raw(), identity),
            garnetx_v4_bicubic_texels(PixelFormat::RGBA16Float.as_raw(), 0u32)
        );

        // Integer formats: <32-bit have non-zero int_channels, 32-bit has 0; bicubic unsupported -> 0.
        for pf in [
            PixelFormat::R16Uint,
            PixelFormat::RGBA16Uint,
            PixelFormat::RGBA16Sint,
            PixelFormat::RGBA8Uint,
            PixelFormat::RGB10A2Uint,
        ] {
            let expected = integer_channels_word(pf);
            let got = garnetx_v4_int_channels(pf.as_raw());
            assert_eq!(got, expected, "{pf:?}");
            assert_ne!(got, 0, "{pf:?} <32-bit int must be non-zero");
            assert_eq!(
                garnetx_v4_bicubic_texels(pf.as_raw(), identity),
                0,
                "{pf:?} bicubic"
            );
        }
        assert_eq!(garnetx_v4_int_channels(PixelFormat::RGBA32Uint.as_raw()), 0);
        assert_eq!(garnetx_v4_int_channels(PixelFormat::RGBA32Sint.as_raw()), 0);
        // sRGB formats have bicubic_texels_word == None -> 0.
        assert_eq!(
            garnetx_v4_bicubic_texels(PixelFormat::RGBA8UnormSRGB.as_raw(), identity),
            0
        );
    }

    #[test]
    fn translate_f32_cmpxchg_weak_and_visible_dynlib_emit_valid_spirv() {
        let cas_ll = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @k_f32_cas(ptr addrspace(1) %out, i32 %gid) {
entry:
  %exp = alloca float, align 4
  store float 1.0, ptr %exp, align 4
  %old = call float @air.atomic.global.cmpxchg.weak.f32(ptr addrspace(1) %out, ptr %exp, float 2.0, i32 0, i32 0, i32 2, i1 true)
  %ev = load float, ptr %exp, align 4
  %sum = fadd float %old, %ev
  %p1 = getelementptr inbounds float, ptr addrspace(1) %out, i64 1
  store float %sum, ptr addrspace(1) %p1, align 4
  ret void
}

declare float @air.atomic.global.cmpxchg.weak.f32(ptr addrspace(1), ptr, float, i32, i32, i32, i1)

!air.kernel = !{!0}
!0 = !{ptr @k_f32_cas, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 3, i32 1, i32 0}
"#;
        let cas_bc = assemble_ir_to_bitcode(cas_ll);
        let prof = GarnetxV4DeviceProfile::default_radv();
        let mut spv_ptr: *mut u8 = ptr::null_mut();
        let mut spv_len: usize = 0;
        let mut meta_ptr: *mut u8 = ptr::null_mut();
        let mut meta_len: usize = 0;
        let mut err = [0 as c_char; 512];
        let rc = garnetx_v4_translate_stage(
            cas_bc.as_ptr(),
            cas_bc.len(),
            b"k_f32_cas".as_ptr(),
            9,
            ptr::null(),
            0,
            &prof,
            ptr::null(),
            &mut spv_ptr,
            &mut spv_len,
            &mut meta_ptr,
            &mut meta_len,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, GARNETX_RC_OK, "f32 cmpxchg.weak failed: {}", unsafe {
            std::ffi::CStr::from_ptr(err.as_ptr()).to_string_lossy()
        });
        let spv = unsafe { slice::from_raw_parts(spv_ptr, spv_len) };
        check_spv_header_and_val(spv);
        garnetx_free(spv_ptr, spv_len);
        garnetx_free(meta_ptr, meta_len);

        // Dynamic library bare AIR with installName symbol must register its [[visible]] exports.
        let dyn_ll = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define i32 @dyn_helper(i32 %x) {
entry:
  %r = add i32 %x, 11
  ret i32 %r
}

!air.visible = !{!0}
!0 = !{ptr @dyn_helper, !1, !3}
!1 = !{!2}
!2 = !{!"air.visible_output", !"air.arg_type_name", !"uint"}
!3 = !{!4}
!4 = !{i32 0, !"air.visible_input", !"air.arg_type_name", !"uint", !"air.arg_name", !"x"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 3, i32 1, i32 0}
"#;
        let caller_ll = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

declare i32 @dyn_helper(i32)

define void @k_caller(ptr addrspace(1) %out, i32 %gid) {
entry:
  %r = call i32 @dyn_helper(i32 %gid)
  %p = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %gid
  store i32 %r, ptr addrspace(1) %p, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @k_caller, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!air.visible_function_references = !{!10}
!10 = !{!"air.visible_function_reference", ptr @dyn_helper, !"dyn_helper"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 3, i32 1, i32 0}
"#;
        let dyn_bc = assemble_ir_to_bitcode(dyn_ll);
        let caller_bc = assemble_ir_to_bitcode(caller_ll);
        let install_name = b"@executable_path/libdyn_test.metallib";
        let linked = [GarnetxV4LinkedModule {
            symbol: install_name.as_ptr(),
            symbol_len: install_name.len(),
            air: dyn_bc.as_ptr(),
            air_len: dyn_bc.len(),
        }];
        let mut spv2: *mut u8 = ptr::null_mut();
        let mut spv2_len: usize = 0;
        let mut meta2: *mut u8 = ptr::null_mut();
        let mut meta2_len: usize = 0;
        let rc2 = garnetx_v4_translate_stage(
            caller_bc.as_ptr(),
            caller_bc.len(),
            b"k_caller".as_ptr(),
            8,
            linked.as_ptr(),
            linked.len(),
            &prof,
            ptr::null(),
            &mut spv2,
            &mut spv2_len,
            &mut meta2,
            &mut meta2_len,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc2,
            GARNETX_RC_OK,
            "dynlib visible linking failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()).to_string_lossy() }
        );
        let spv2_slice = unsafe { slice::from_raw_parts(spv2, spv2_len) };
        check_spv_header_and_val(spv2_slice);
        garnetx_free(spv2, spv2_len);
        garnetx_free(meta2, meta2_len);
    }

    #[test]
    fn translate_exported_dynamic_library_resolves_visible_and_extern_exports() {
        use metal2vulkan_devtools::metallib::{metallib_linked, wrap, MtlbFunction, MtlbLinkage};

        let header = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
"#;
        let versions = r#"!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 3, i32 1, i32 0}
"#;
        let install_name = "@executable_path/libgarnet_exported_test.metallib";

        // Dynamic library (MTLLibraryTypeDynamic, TYPE 3 = FunctionStage::Exported) with
        // [[visible]] compute/vertex/fragment exports.
        let dyn_vis_ll = format!(
            r#"{header}
define i32 @dyn_compute_xform(i32 %x) {{
entry:
  %r = add i32 %x, 17
  ret i32 %r
}}

define <4 x float> @dyn_vertex_pos(i32 %vid) {{
entry:
  ret <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>
}}

define <4 x float> @dyn_fragment_shade(<4 x float> %c) {{
entry:
  ret <4 x float> %c
}}

!air.visible = !{{!0, !10, !20}}
!0 = !{{ptr @dyn_compute_xform, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.visible_output", !"air.arg_type_name", !"uint"}}
!3 = !{{!4}}
!4 = !{{i32 0, !"air.visible_input", !"air.arg_type_name", !"uint", !"air.arg_name", !"x"}}
!10 = !{{ptr @dyn_vertex_pos, !11, !13}}
!11 = !{{!12}}
!12 = !{{!"air.visible_output", !"air.arg_type_name", !"float4"}}
!13 = !{{!14}}
!14 = !{{i32 0, !"air.visible_input", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}}
!20 = !{{ptr @dyn_fragment_shade, !21, !23}}
!21 = !{{!22}}
!22 = !{{!"air.visible_output", !"air.arg_type_name", !"float4"}}
!23 = !{{!24}}
!24 = !{{i32 0, !"air.visible_input", !"air.arg_type_name", !"float4", !"air.arg_name", !"c"}}
{versions}"#
        );
        let dyn_vis_bc = assemble_ir_to_bitcode(&dyn_vis_ll);
        let dyn_vis_wrapped = wrap(&dyn_vis_bc);
        let mk_export = |name: &'static str, bc: Vec<u8>| MtlbFunction {
            name,
            type_code: 3, // FunctionStage::Exported
            bitcode: bc,
            constants: Vec::new(),
            public: Vec::new(),
            tags: Vec::new(),
        };
        let dyn_vis_mtlb = metallib_linked(
            &[
                mk_export("dyn_compute_xform", dyn_vis_wrapped.clone()),
                mk_export("dyn_vertex_pos", dyn_vis_wrapped.clone()),
                mk_export("dyn_fragment_shade", dyn_vis_wrapped),
            ],
            &MtlbLinkage {
                dynamic: true,
                install_name: Some(install_name),
                ..MtlbLinkage::default()
            },
        );
        // Confirm container exposes TYPE 3 (Exported) functions.
        let parsed_dyn = Library::parse(&dyn_vis_mtlb).expect("parse dynamic metallib");
        assert!(parsed_dyn
            .functions()
            .all(|f| f.stage == FunctionStage::Exported));

        let comp_caller_ll = format!(
            r#"{header}
declare i32 @dyn_compute_xform(i32)

define void @dl_compute_main(ptr addrspace(1) %out, i32 %gid) {{
entry:
  %r = call i32 @dyn_compute_xform(i32 %gid)
  %p = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %gid
  store i32 %r, ptr addrspace(1) %p, align 4
  ret void
}}

!air.kernel = !{{!0}}
!0 = !{{ptr @dl_compute_main, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!4 = !{{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}}
!air.visible_function_references = !{{!10}}
!10 = !{{!"air.visible_function_reference", ptr @dyn_compute_xform, !"dyn_compute_xform"}}
{versions}"#
        );
        let comp_caller_bc = assemble_ir_to_bitcode(&comp_caller_ll);

        let prof = GarnetxV4DeviceProfile::default_radv();
        let linked = [GarnetxV4LinkedModule {
            symbol: install_name.as_ptr(),
            symbol_len: install_name.len(),
            air: dyn_vis_mtlb.as_ptr(),
            air_len: dyn_vis_mtlb.len(),
        }];

        // 1. Compute via populate_linked_library.
        let mut spv: *mut u8 = ptr::null_mut();
        let mut spv_len = 0usize;
        let mut meta: *mut u8 = ptr::null_mut();
        let mut meta_len = 0usize;
        let mut err = [0 as c_char; 512];
        let rc = garnetx_v4_translate_stage(
            comp_caller_bc.as_ptr(),
            comp_caller_bc.len(),
            b"dl_compute_main".as_ptr(),
            b"dl_compute_main".len(),
            linked.as_ptr(),
            linked.len(),
            &prof,
            ptr::null(),
            &mut spv,
            &mut spv_len,
            &mut meta,
            &mut meta_len,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc,
            GARNETX_RC_OK,
            "compute exported dynlib failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        check_spv_header_and_val(unsafe { slice::from_raw_parts(spv, spv_len) });
        garnetx_free(spv, spv_len);
        garnetx_free(meta, meta_len);

        // 2. Compute via expand_linked_sources (GARNETX_V4_OPT_WIDE_BUFFERS forces custom_inputs).
        let wide_opts = GarnetxV4CompileOptions {
            struct_size: std::mem::size_of::<GarnetxV4CompileOptions>() as u32,
            version: GARNETX_ABI_VERSION,
            flags: GARNETX_V4_OPT_WIDE_BUFFERS,
            timeout_ms: 20_000,
            color_formats: [0; 8],
            color_format_count: 0,
            depth_format: 0,
            stencil_format: 0,
            raster_samples: 0,
            vertex_descriptor: ptr::null(),
        };
        let rc_wide = garnetx_v4_translate_stage(
            comp_caller_bc.as_ptr(),
            comp_caller_bc.len(),
            b"dl_compute_main".as_ptr(),
            b"dl_compute_main".len(),
            linked.as_ptr(),
            linked.len(),
            &prof,
            &wide_opts,
            &mut spv,
            &mut spv_len,
            &mut meta,
            &mut meta_len,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc_wide,
            GARNETX_RC_OK,
            "compute exported dynlib (expand_linked_sources) failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        check_spv_header_and_val(unsafe { slice::from_raw_parts(spv, spv_len) });
        garnetx_free(spv, spv_len);
        garnetx_free(meta, meta_len);

        // 3. Render pipeline (vertex + fragment) via garnetx_v4_translate_render_linked.
        let vert_ll = format!(
            r#"{header}
declare <4 x float> @dyn_vertex_pos(i32)

define <4 x float> @dl_vs_main(i32 %vid) {{
entry:
  %p = call <4 x float> @dyn_vertex_pos(i32 %vid)
  ret <4 x float> %p
}}

!air.vertex = !{{!0}}
!0 = !{{ptr @dl_vs_main, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.position", !"air.arg_type_name", !"float4"}}
!3 = !{{!4}}
!4 = !{{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint"}}
!air.visible_function_references = !{{!10}}
!10 = !{{!"air.visible_function_reference", ptr @dyn_vertex_pos, !"dyn_vertex_pos"}}
{versions}"#
        );
        let frag_ll = format!(
            r#"{header}
declare <4 x float> @dyn_fragment_shade(<4 x float>)

define <4 x float> @dl_fs_main() {{
entry:
  %c = call <4 x float> @dyn_fragment_shade(<4 x float> <float 0.5, float 0.5, float 0.75, float 1.0>)
  ret <4 x float> %c
}}

!air.fragment = !{{!0}}
!0 = !{{ptr @dl_fs_main, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}}
!3 = !{{}}
!air.visible_function_references = !{{!10}}
!10 = !{{!"air.visible_function_reference", ptr @dyn_fragment_shade, !"dyn_fragment_shade"}}
{versions}"#
        );
        let vert_bc = assemble_ir_to_bitcode(&vert_ll);
        let frag_bc = assemble_ir_to_bitcode(&frag_ll);
        let render_opts = GarnetxV4CompileOptions {
            struct_size: std::mem::size_of::<GarnetxV4CompileOptions>() as u32,
            version: GARNETX_ABI_VERSION,
            flags: 0,
            timeout_ms: 20_000,
            color_formats: [PixelFormat::RGBA8Unorm.as_raw(), 0, 0, 0, 0, 0, 0, 0],
            color_format_count: 1,
            depth_format: 0,
            stencil_format: 0,
            raster_samples: 1,
            vertex_descriptor: ptr::null(),
        };
        let mut vspv: *mut u8 = ptr::null_mut();
        let mut vspv_len = 0usize;
        let mut fspv: *mut u8 = ptr::null_mut();
        let mut fspv_len = 0usize;
        let rc_render = garnetx_v4_translate_render_linked(
            vert_bc.as_ptr(),
            vert_bc.len(),
            b"dl_vs_main".as_ptr(),
            b"dl_vs_main".len(),
            linked.as_ptr(),
            linked.len(),
            frag_bc.as_ptr(),
            frag_bc.len(),
            b"dl_fs_main".as_ptr(),
            b"dl_fs_main".len(),
            linked.as_ptr(),
            linked.len(),
            &prof,
            &render_opts,
            &mut vspv,
            &mut vspv_len,
            &mut fspv,
            &mut fspv_len,
            &mut meta,
            &mut meta_len,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc_render,
            GARNETX_RC_OK,
            "render exported dynlib failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        check_spv_header_and_val(unsafe { slice::from_raw_parts(vspv, vspv_len) });
        check_spv_header_and_val(unsafe { slice::from_raw_parts(fspv, fspv_len) });
        garnetx_free(vspv, vspv_len);
        garnetx_free(fspv, fspv_len);
        garnetx_free(meta, meta_len);

        // 4. Native extern dynamic library import (air.dyld_flat_table, no !air.visible) still resolves
        // via DynamicLibraries::preloaded even though Exported functions are also queued in LinkedFunctions.
        let ext_sym = "_Z9dyl_scalej";
        let ext_dyn_ll = format!(
            r#"{header}
define i32 @{ext_sym}(i32 %x) {{
entry:
  %r = mul i32 %x, 5
  ret i32 %r
}}
{versions}"#
        );
        let ext_dyn_bc = assemble_ir_to_bitcode(&ext_dyn_ll);
        let ext_dyn_mtlb = metallib_linked(
            &[mk_export(ext_sym, wrap(&ext_dyn_bc))],
            &MtlbLinkage {
                dynamic: true,
                install_name: Some(install_name),
                ..MtlbLinkage::default()
            },
        );
        let ext_caller_ll = format!(
            r#"{header}
declare i32 @{ext_sym}(i32)
@air.dyld_flat_table = hidden global [1 x ptr] [ptr @{ext_sym}], section "air.dyld_flat_table"
@llvm.used = appending global [1 x ptr] [ptr @air.dyld_flat_table], section "llvm.metadata"

define void @dl_ext_main(ptr addrspace(1) %out, i32 %gid) {{
entry:
  %r = call i32 @{ext_sym}(i32 %gid)
  %p = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %gid
  store i32 %r, ptr addrspace(1) %p, align 4
  ret void
}}

!air.kernel = !{{!0}}
!0 = !{{ptr @dl_ext_main, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!4 = !{{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}}
{versions}"#
        );
        let ext_caller_bc = assemble_ir_to_bitcode(&ext_caller_ll);
        let ext_linked = [GarnetxV4LinkedModule {
            symbol: install_name.as_ptr(),
            symbol_len: install_name.len(),
            air: ext_dyn_mtlb.as_ptr(),
            air_len: ext_dyn_mtlb.len(),
        }];
        let rc_ext = garnetx_v4_translate_stage(
            ext_caller_bc.as_ptr(),
            ext_caller_bc.len(),
            b"dl_ext_main".as_ptr(),
            b"dl_ext_main".len(),
            ext_linked.as_ptr(),
            ext_linked.len(),
            &prof,
            ptr::null(),
            &mut spv,
            &mut spv_len,
            &mut meta,
            &mut meta_len,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc_ext,
            GARNETX_RC_OK,
            "extern exported dynlib failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        check_spv_header_and_val(unsafe { slice::from_raw_parts(spv, spv_len) });
        garnetx_free(spv, spv_len);
        garnetx_free(meta, meta_len);

        // 5. Missing symbol fails closed.
        let rc_miss = garnetx_v4_translate_stage(
            comp_caller_bc.as_ptr(),
            comp_caller_bc.len(),
            b"dl_compute_main".as_ptr(),
            b"dl_compute_main".len(),
            ext_linked.as_ptr(),
            ext_linked.len(),
            &prof,
            ptr::null(),
            &mut spv,
            &mut spv_len,
            &mut meta,
            &mut meta_len,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_miss, GARNETX_RC_REFUSED);
    }

    #[test]
    fn translate_matmul2d_emits_abi_v4_bind_plan_and_storage_bindings_for_all_dtypes() {
        let mut prof = GarnetxV4DeviceProfile::default_radv();
        prof.feature_flags |=
            device_profile::FEAT_COOPERATIVE_MATRIX | device_profile::FEAT_SHADER_BFLOAT16;

        let cases = [
            (
                "gemm_f16",
                64,
                64,
                4,
                "__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32",
                ["half", "half", "float"],
                "f16",
                [128u32, 1, 1],
            ),
            (
                "gemm_bf16",
                32,
                32,
                1,
                "__tensorops_impl_matmul2d_op_run_dv_b16_dv_b16_dv_f32",
                ["bfloat", "bfloat", "float"],
                "bf16",
                [32u32, 1, 1],
            ),
            (
                "gemm_i8",
                16,
                16,
                1,
                "__tensorops_impl_matmul2d_op_run_dv_i8_dv_i8_dv_i32",
                ["int8_t", "int8_t", "int32_t"],
                "i8",
                [32u32, 1, 1],
            ),
            (
                "gemm_u8",
                16,
                16,
                1,
                "__tensorops_impl_matmul2d_op_run_dv_ui8_dv_ui8_dv_i32",
                ["uint8_t", "uint8_t", "int32_t"],
                "u8_i32",
                [32u32, 1, 1],
            ),
        ];

        for (entry, m, n, sg, run_fn, elems, exp_tag, exp_local) in cases {
            let ll = f1_matmul2d_ll(entry, m, n, 0, sg, run_fn, elems);
            let bc = assemble_ir_to_bitcode(&ll);
            let mut spv: *mut u8 = ptr::null_mut();
            let mut spv_len = 0usize;
            let mut meta: *mut u8 = ptr::null_mut();
            let mut meta_len = 0usize;
            let mut err = [0i8; 512];

            let rc = unsafe {
                garnetx_v4_translate_matmul2d(
                    bc.as_ptr(),
                    bc.len(),
                    entry.as_ptr(),
                    entry.len(),
                    &prof,
                    &mut spv,
                    &mut spv_len,
                    &mut meta,
                    &mut meta_len,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_eq!(
                rc,
                GARNETX_RC_OK,
                "{entry} ({exp_tag}) failed: {}",
                unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
            );
            check_spv_header_and_val(unsafe { slice::from_raw_parts(spv, spv_len) });
            let mj: serde_json::Value =
                serde_json::from_slice(unsafe { slice::from_raw_parts(meta, meta_len) })
                    .expect("valid ABI v4 WMMA meta JSON");

            assert_eq!(mj["abi_version"], 4, "{entry}");
            assert_eq!(mj["kind"], "compute", "{entry}");
            assert_eq!(mj["stage"], "Kernel", "{entry}");
            assert_eq!(mj["entry_point"], entry, "{entry}");
            assert_eq!(mj["kernel_dispatch"], "Workgroups", "{entry}");
            assert_eq!(mj["tensor_matrix"], exp_tag, "{entry}");
            assert_eq!(mj["local_size"], serde_json::json!(exp_local), "{entry}");
            assert_eq!(
                mj["wmma"]["version"],
                garnet_wmma_spv::WMMA_VERSION,
                "{entry}"
            );

            let bp = &mj["bind_plan"];
            let pw = bp["push_window"].as_u64().expect("push_window");
            assert!((128..=256).contains(&pw), "{entry}: push_window={pw}");
            assert_eq!(bp["push_range_offset"], 0, "{entry}");
            assert_eq!(bp["push_range_size"], 0, "{entry}");
            assert_eq!(bp["binds_kernel_buffers"], 1, "{entry}");
            assert_eq!(bp["uses_bindless_heap"], 0, "{entry}");

            let set0 = bp["set0"].as_array().expect("bind_plan.set0");
            assert_eq!(set0.len(), 3, "{entry}");
            for (i, s0) in set0.iter().enumerate() {
                assert_eq!(s0["binding"], i as u64, "{entry} set0[{i}]");
                assert_eq!(s0["vk_type"], 7, "{entry} set0[{i}] STORAGE_BUFFER");
                assert_eq!(s0["count"], 1, "{entry} set0[{i}]");
                assert_eq!(s0["stage_mask"], 32, "{entry} set0[{i}] COMPUTE_BIT");
                assert_eq!(s0["source_kind"], 1, "{entry} set0[{i}] SRC_BUFFER");
                assert_eq!(s0["slot_stage"], 2, "{entry} set0[{i}] STAGE_KERNEL");
                assert_eq!(s0["slot_index"], i as u64, "{entry} set0[{i}]");
            }

            let stages = bp["stages"].as_array().expect("bind_plan.stages");
            assert_eq!(stages.len(), 1, "{entry}");
            assert_eq!(stages[0]["stage"], 2, "{entry}");
            assert_eq!(stages[0]["vk_stage"], 32, "{entry}");
            assert_eq!(stages[0]["entry"], entry, "{entry}");
            assert_eq!(stages[0]["required_subgroup_size"], 32, "{entry}");
            assert_eq!(stages[0]["require_full_subgroups"], 1, "{entry}");

            let bindings = mj["bindings"].as_array().expect("bindings");
            assert_eq!(bindings.len(), 3, "{entry}");
            for (i, b) in bindings.iter().enumerate() {
                assert_eq!(b["kind"], "StorageBuffer", "{entry} bindings[{i}]");
                assert_eq!(b["binding"], i as u64, "{entry} bindings[{i}]");
                assert_eq!(b["metal_index"], i as u64, "{entry} bindings[{i}]");
                assert_eq!(b["descriptor"]["set"], 0, "{entry} bindings[{i}]");
                assert_eq!(
                    b["descriptor"]["binding"], i as u64,
                    "{entry} bindings[{i}]"
                );
                assert_eq!(b["descriptor"]["count"], 1, "{entry} bindings[{i}]");
                assert_eq!(
                    b["access"],
                    if i == 2 { "ReadWrite" } else { "ReadOnly" },
                    "{entry} bindings[{i}]"
                );
            }

            garnetx_free(spv, spv_len);
            garnetx_free(meta, meta_len);
        }
    }

    #[test]
    fn translate_divergent_pull_model_render_validates_with_spirv_val() {
        let ll = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%vout = type { <4 x float>, <2 x float>, <2 x float>, <2 x half> }

declare <2 x float> @air.interpolate_center_no_perspective.v2f32(ptr addrspace(1) readonly captures(none))
declare <2 x float> @air.interpolate_centroid_no_perspective.v2f32(ptr addrspace(1) readonly captures(none))
declare <2 x float> @air.interpolate_sample_no_perspective.v2f32(ptr addrspace(1) readonly captures(none), i32)
declare <2 x float> @air.interpolate_offset_no_perspective.v2f32(ptr addrspace(1) readonly captures(none), <2 x float>)
declare <2 x float> @air.interpolate_center_perspective.v2f32(ptr addrspace(1) readonly captures(none))
declare <2 x float> @air.interpolate_sample_perspective.v2f32(ptr addrspace(1) readonly captures(none), i32)
declare <2 x float> @air.interpolate_offset_perspective.v2f32(ptr addrspace(1) readonly captures(none), <2 x float>)
declare <2 x half> @air.interpolate_offset_no_perspective.v2f16(ptr addrspace(1) readonly captures(none), <2 x float>)
declare i32 @air.convert.u.i32.f.f32(float)

define %vout @vs_pull(i32 %vid) {
entry:
  %vf = uitofp i32 %vid to float
  %p = insertelement <4 x float> <float 0.0, float 0.0, float 0.5, float 1.0>, float %vf, i32 0
  %uv = insertelement <2 x float> <float 0.0, float 0.5>, float %vf, i32 0
  %uh = fptrunc <2 x float> %uv to <2 x half>
  %o0 = insertvalue %vout undef, <4 x float> %p, 0
  %o1 = insertvalue %vout %o0, <2 x float> %uv, 1
  %o2 = insertvalue %vout %o1, <2 x float> %uv, 2
  %o3 = insertvalue %vout %o2, <2 x half> %uh, 3
  ret %vout %o3
}

define <4 x float> @fs_pull(
    ptr addrspace(1) %in0,
    ptr addrspace(1) %in1,
    ptr addrspace(1) %in2,
    <4 x float> %pos,
    i32 %sid,
    ptr addrspace(1) %out) {
entry:
  %pxf = extractelement <4 x float> %pos, i32 0
  %px = call i32 @air.convert.u.i32.f.f32(float %pxf)
  %ok_x = icmp ult i32 %px, 16
  %ok_s = icmp ult i32 %sid, 4
  %cond = and i1 %ok_x, %ok_s
  br i1 %cond, label %if.then, label %if.end

if.then:
  %c_np = call <2 x float> @air.interpolate_center_no_perspective.v2f32(ptr addrspace(1) %in1)
  %ct_np = call <2 x float> @air.interpolate_centroid_no_perspective.v2f32(ptr addrspace(1) %in1)
  %s_np = call <2 x float> @air.interpolate_sample_no_perspective.v2f32(ptr addrspace(1) %in1, i32 %sid)
  %o_np = call <2 x float> @air.interpolate_offset_no_perspective.v2f32(ptr addrspace(1) %in1, <2 x float> <float 2.500000e-01, float 7.500000e-01>)
  %c_p = call <2 x float> @air.interpolate_center_perspective.v2f32(ptr addrspace(1) %in0)
  %s_p = call <2 x float> @air.interpolate_sample_perspective.v2f32(ptr addrspace(1) %in0, i32 %sid)
  %o_p = call <2 x float> @air.interpolate_offset_perspective.v2f32(ptr addrspace(1) %in0, <2 x float> <float 2.500000e-01, float 7.500000e-01>)
  %dyn_off = shufflevector <4 x float> %pos, <4 x float> poison, <2 x i32> <i32 0, i32 1>
  %o_dyn = call <2 x float> @air.interpolate_offset_no_perspective.v2f32(ptr addrspace(1) %in1, <2 x float> %dyn_off)
  %o_h = call <2 x half> @air.interpolate_offset_no_perspective.v2f16(ptr addrspace(1) %in2, <2 x float> <float 2.500000e-01, float 7.500000e-01>)
  %o_hf = fpext <2 x half> %o_h to <2 x float>
  %a0 = fadd <2 x float> %c_np, %ct_np
  %a1 = fadd <2 x float> %a0, %s_np
  %a2 = fadd <2 x float> %a1, %o_np
  %a3 = fadd <2 x float> %a2, %c_p
  %a4 = fadd <2 x float> %a3, %s_p
  %a5 = fadd <2 x float> %a4, %o_p
  %a6 = fadd <2 x float> %a5, %o_dyn
  %a7 = fadd <2 x float> %a6, %o_hf
  store <2 x float> %a7, ptr addrspace(1) %out, align 8
  br label %if.end

if.end:
  ret <4 x float> <float 0.0, float 1.0, float 0.0, float 1.0>
}

!air.version = !{!0}
!air.language_version = !{!1}
!air.vertex = !{!2}
!air.fragment = !{!10}
!0 = !{i32 2, i32 8, i32 0}
!1 = !{!"Metal", i32 4, i32 0, i32 0}
!2 = !{ptr @vs_pull, !3, !8}
!3 = !{!4, !5, !6, !7}
!4 = !{!"air.position", !"air.arg_type_name", !"float4"}
!5 = !{!"air.vertex_output", !"user(uv_p)", !"air.arg_type_name", !"float2"}
!6 = !{!"air.vertex_output", !"user(uv_np)", !"air.arg_type_name", !"float2"}
!7 = !{!"air.vertex_output", !"user(uv_h)", !"air.arg_type_name", !"half2"}
!8 = !{!9}
!9 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint"}
!10 = !{ptr @fs_pull, !11, !13}
!11 = !{!12}
!12 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!13 = !{!14, !15, !16, !17, !18, !19}
!14 = !{i32 0, !"air.fragment_input", !"user(uv_p)", !"air.interpolation_function", !"air.perspective", !"air.arg_type_name", !"float2"}
!15 = !{i32 1, !"air.fragment_input", !"user(uv_np)", !"air.interpolation_function", !"air.no_perspective", !"air.arg_type_name", !"float2"}
!16 = !{i32 2, !"air.fragment_input", !"user(uv_h)", !"air.interpolation_function", !"air.no_perspective", !"air.arg_type_name", !"half2"}
!17 = !{i32 3, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4"}
!18 = !{i32 4, !"air.sample_id", !"air.arg_type_name", !"uint"}
!19 = !{i32 5, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2"}
"#;
        let bc = assemble_ir_to_bitcode(ll);
        let prof = GarnetxV4DeviceProfile::default_radv();
        let mut opts = GarnetxV4CompileOptions {
            raster_samples: 4,
            color_format_count: 1,
            ..GarnetxV4CompileOptions::default()
        };
        opts.color_formats[0] = 70; // RGBA8Unorm

        let mut vspv = ptr::null_mut();
        let mut vlen = 0usize;
        let mut fspv = ptr::null_mut();
        let mut flen = 0usize;
        let mut meta = ptr::null_mut();
        let mut mlen = 0usize;
        let mut err = [0i8; 512];

        let rc = garnetx_v4_translate_render(
            bc.as_ptr(),
            bc.len(),
            b"vs_pull".as_ptr(),
            7,
            bc.as_ptr(),
            bc.len(),
            b"fs_pull".as_ptr(),
            7,
            &prof,
            &opts,
            &mut vspv,
            &mut vlen,
            &mut fspv,
            &mut flen,
            &mut meta,
            &mut mlen,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc,
            GARNETX_RC_OK,
            "divergent pull-model render failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        let fbytes = unsafe { slice::from_raw_parts(fspv, flen) };
        check_spv_header_and_val(unsafe { slice::from_raw_parts(vspv, vlen) });
        check_spv_header_and_val(fbytes);

        // At MSAA4 with `[[sample_id]]` + `interpolate_at_centroid()`, the fragment shader must
        // run via the pixel-rate coverage loop (`BuiltIn SampleMask` = 20, no `SampleRateShading`
        // capability = 35 and no `BuiltIn SampleId` = 18) so RADV evaluates `InterpolateAtCentroid`
        // at true pixel centroid rather than rewriting it to per-sample interpolation.
        let words: Vec<u32> = fbytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let mut has_sample_rate_cap = false;
        let mut has_interp_cap = false;
        let mut has_sample_id_builtin = false;
        let mut has_sample_mask_builtin = false;
        let mut idx = 5usize;
        while idx < words.len() {
            let hdr = words[idx];
            let wc = (hdr >> 16) as usize;
            let op = (hdr & 0xFFFF) as u16;
            assert!(
                wc >= 1 && idx + wc <= words.len(),
                "malformed SPIR-V word stream"
            );
            if op == 17 && wc >= 2 {
                // OpCapability (SampleRateShading = 35, InterpolationFunction = 52)
                if words[idx + 1] == 35 {
                    has_sample_rate_cap = true;
                } else if words[idx + 1] == 52 {
                    has_interp_cap = true;
                }
            } else if op == 71 && wc >= 4 && words[idx + 2] == 11 {
                // OpDecorate <id> BuiltIn <builtin>
                if words[idx + 3] == 18 {
                    has_sample_id_builtin = true;
                } else if words[idx + 3] == 20 {
                    has_sample_mask_builtin = true;
                }
            }
            idx += wc;
        }
        assert!(
            has_interp_cap,
            "expected OpCapability InterpolationFunction"
        );
        assert!(
            has_sample_mask_builtin,
            "expected BuiltIn SampleMask for pixel-rate coverage loop"
        );
        assert!(
            !has_sample_rate_cap && !has_sample_id_builtin,
            "MSAA4 per-sample interpolate_at_centroid must avoid SampleRateShading/SampleId"
        );

        let mj: serde_json::Value =
            serde_json::from_slice(unsafe { slice::from_raw_parts(meta, mlen) })
                .expect("valid render meta JSON");
        let fspecs = mj["bind_plan"]["stages"][1]["spec"]
            .as_array()
            .expect("fragment spec array");
        assert!(
            fspecs.iter().any(|s| s["kind"] == 10),
            "expected SpecKey::SampleCount (kind=10) in fragment bind_plan: {fspecs:?}"
        );

        garnetx_free(vspv, vlen);
        garnetx_free(fspv, flen);
        garnetx_free(meta, mlen);

        // At 1x MSAA, the same shader must NOT emit a coverage loop (`BuiltIn SampleMask` = 20).
        opts.raster_samples = 1;
        let (mut vspv1, mut vlen1) = (std::ptr::null_mut(), 0usize);
        let (mut fspv1, mut flen1) = (std::ptr::null_mut(), 0usize);
        let (mut meta1, mut mlen1) = (std::ptr::null_mut(), 0usize);
        let rc1 = garnetx_v4_translate_render(
            bc.as_ptr(),
            bc.len(),
            b"vs_pull".as_ptr(),
            7,
            bc.as_ptr(),
            bc.len(),
            b"fs_pull".as_ptr(),
            7,
            &prof,
            &opts,
            &mut vspv1,
            &mut vlen1,
            &mut fspv1,
            &mut flen1,
            &mut meta1,
            &mut mlen1,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc1,
            GARNETX_RC_OK,
            "1x pull-model render failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        let fbytes1 = unsafe { slice::from_raw_parts(fspv1, flen1) };
        check_spv_header_and_val(unsafe { slice::from_raw_parts(vspv1, vlen1) });
        check_spv_header_and_val(fbytes1);
        let words1: Vec<u32> = fbytes1
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let mut idx1 = 5usize;
        let mut has_sample_mask_1x = false;
        while idx1 < words1.len() {
            let hdr = words1[idx1];
            let wc = (hdr >> 16) as usize;
            let op = (hdr & 0xFFFF) as u16;
            assert!(wc >= 1 && idx1 + wc <= words1.len());
            if op == 71 && wc >= 4 && words1[idx1 + 2] == 11 && words1[idx1 + 3] == 20 {
                has_sample_mask_1x = true;
            }
            idx1 += wc;
        }
        assert!(
            !has_sample_mask_1x,
            "1x MSAA pull-model fragment must not emit BuiltIn SampleMask coverage loop"
        );
        garnetx_free(vspv1, vlen1);
        garnetx_free(fspv1, flen1);
        garnetx_free(meta1, mlen1);
    }

    fn simple_compute_ll(entry: &str, addend: u32) -> String {
        format!(
            r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @{entry}(ptr addrspace(1) %out, i32 %tid) {{
entry:
  %idx = zext i32 %tid to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %idx
  %v = add i32 %tid, {addend}
  store i32 %v, ptr addrspace(1) %p, align 4
  ret void
}}

!air.kernel = !{{!0}}
!0 = !{{ptr @{entry}, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!4 = !{{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
!air.version = !{{!90}}
!air.language_version = !{{!91}}
!90 = !{{i32 2, i32 8, i32 0}}
!91 = !{{!"Metal", i32 3, i32 1, i32 0}}
"#
        )
    }

    fn linked_compute_pair_ll() -> (String, String) {
        let helper = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define i32 @helper_scale(i32 %x) {
entry:
  %y = mul i32 %x, 3
  %z = add i32 %y, 7
  ret i32 %z
}

!air.visible = !{!0}
!0 = !{ptr @helper_scale, !1, !3}
!1 = !{!2}
!2 = !{!"air.visible_output", !"air.arg_type_name", !"uint"}
!3 = !{!4}
!4 = !{i32 0, !"air.visible_input", !"air.arg_type_name", !"uint", !"air.arg_name", !"x"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 3, i32 1, i32 0}
"#
        .to_owned();

        let caller = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

declare i32 @helper_scale(i32)

define void @caller_kernel(ptr addrspace(1) %out, i32 %tid) {
entry:
  %idx = zext i32 %tid to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %idx
  %v = call i32 @helper_scale(i32 %tid)
  store i32 %v, ptr addrspace(1) %p, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @caller_kernel, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!air.visible_function_references = !{!10}
!10 = !{!"air.visible_function_reference", ptr @helper_scale, !"helper_scale"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 3, i32 1, i32 0}
"#
        .to_owned();
        (caller, helper)
    }

    #[test]
    fn folded_matmul2d_in_translate_stage_matches_direct_emitter_and_honors_opt_out() {
        let mut prof = GarnetxV4DeviceProfile::default_radv();
        prof.feature_flags |=
            device_profile::FEAT_COOPERATIVE_MATRIX | device_profile::FEAT_SHADER_FLOAT8;
        let opts = GarnetxV4CompileOptions::default();

        // Both F1 (FP16) and F2 (FP8 K-loop) fold identically through translate_stage.
        let cases: Vec<(&str, Vec<u8>)> = vec![
            (
                "gemm_f1",
                assemble_ir_to_bitcode(&f1_matmul2d_ll(
                    "gemm_f1",
                    32,
                    32,
                    0,
                    2,
                    "__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32",
                    ["half", "half", "float"],
                )),
            ),
            ("f2_e4m3_gemm", assemble_ir_to_bitcode(f2_e4m3_kloop_ll())),
        ];

        for (name, bc) in &cases {
            let mut d_spv: *mut u8 = ptr::null_mut();
            let mut d_spv_len = 0usize;
            let mut d_meta: *mut u8 = ptr::null_mut();
            let mut d_meta_len = 0usize;
            let mut err = [0i8; 256];
            let rc_direct = unsafe {
                garnetx_v4_translate_matmul2d(
                    bc.as_ptr(),
                    bc.len(),
                    name.as_ptr(),
                    name.len(),
                    &prof,
                    &mut d_spv,
                    &mut d_spv_len,
                    &mut d_meta,
                    &mut d_meta_len,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_eq!(rc_direct, GARNETX_RC_OK);

            let mut f_spv: *mut u8 = ptr::null_mut();
            let mut f_spv_len = 0usize;
            let mut f_meta: *mut u8 = ptr::null_mut();
            let mut f_meta_len = 0usize;
            let rc_folded = garnetx_v4_translate_stage(
                bc.as_ptr(),
                bc.len(),
                name.as_ptr(),
                name.len(),
                ptr::null(),
                0,
                &prof,
                &opts,
                &mut f_spv,
                &mut f_spv_len,
                &mut f_meta,
                &mut f_meta_len,
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(
                rc_folded,
                GARNETX_RC_OK,
                "folded translate_stage failed for {name}: {}",
                unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
            );

            let d_spv_bytes = unsafe { slice::from_raw_parts(d_spv, d_spv_len) };
            let f_spv_bytes = unsafe { slice::from_raw_parts(f_spv, f_spv_len) };
            let d_meta_bytes = unsafe { slice::from_raw_parts(d_meta, d_meta_len) };
            let f_meta_bytes = unsafe { slice::from_raw_parts(f_meta, f_meta_len) };
            assert_eq!(
                f_spv_bytes, d_spv_bytes,
                "folded SPIR-V diverged for {name}"
            );
            assert_eq!(
                f_meta_bytes, d_meta_bytes,
                "folded meta diverged for {name}"
            );
            check_spv_header_and_val(f_spv_bytes);

            // Also verify cached module handle produces identical folded output.
            let mut mhandle: *mut GarnetxV4Module = ptr::null_mut();
            assert_eq!(
                garnetx_v4_module_create(
                    bc.as_ptr(),
                    bc.len(),
                    &mut mhandle,
                    err.as_mut_ptr(),
                    err.len()
                ),
                GARNETX_RC_OK
            );
            let mut h_spv: *mut u8 = ptr::null_mut();
            let mut h_spv_len = 0usize;
            let mut h_meta: *mut u8 = ptr::null_mut();
            let mut h_meta_len = 0usize;
            let rc_handle = garnetx_v4_translate_stage_modules(
                mhandle,
                name.as_ptr(),
                name.len(),
                ptr::null(),
                0,
                &prof,
                &opts,
                &mut h_spv,
                &mut h_spv_len,
                &mut h_meta,
                &mut h_meta_len,
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(rc_handle, GARNETX_RC_OK);
            assert_eq!(
                unsafe { slice::from_raw_parts(h_spv, h_spv_len) },
                d_spv_bytes
            );
            assert_eq!(
                unsafe { slice::from_raw_parts(h_meta, h_meta_len) },
                d_meta_bytes
            );
            garnetx_free(h_spv, h_spv_len);
            garnetx_free(h_meta, h_meta_len);
            garnetx_v4_module_destroy(mhandle);

            garnetx_free(d_spv, d_spv_len);
            garnetx_free(d_meta, d_meta_len);
            garnetx_free(f_spv, f_spv_len);
            garnetx_free(f_meta, f_meta_len);
        }

        // GARNETX_V4_OPT_NO_FOLD_MATMUL2D bypasses folded WMMA emitter cleanly.
        let no_fold_opts = GarnetxV4CompileOptions {
            flags: GARNETX_V4_OPT_NO_FOLD_MATMUL2D,
            ..GarnetxV4CompileOptions::default()
        };
        let (name, bc) = &cases[0];
        let mut spv: *mut u8 = ptr::null_mut();
        let mut spv_len = 0usize;
        let mut meta: *mut u8 = ptr::null_mut();
        let mut meta_len = 0usize;
        let mut err = [0i8; 256];
        let rc_no_fold = garnetx_v4_translate_stage(
            bc.as_ptr(),
            bc.len(),
            name.as_ptr(),
            name.len(),
            ptr::null(),
            0,
            &prof,
            &no_fold_opts,
            &mut spv,
            &mut spv_len,
            &mut meta,
            &mut meta_len,
            err.as_mut_ptr(),
            err.len(),
        );
        // Normal lowering refuses opaque tensor_ops, proving the folded fast path was skipped.
        assert_eq!(rc_no_fold, GARNETX_RC_REFUSED);
        assert!(spv.is_null() && meta.is_null());
    }

    #[test]
    fn multifunction_metallib_decodes_only_requested_function_and_scales_linearly() {
        use metal2vulkan_devtools::metallib::{metallib_linked, wrap, MtlbFunction, MtlbLinkage};

        let mut bcs: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..16u32 {
            let name = format!("kern_{i}");
            let bc = assemble_ir_to_bitcode(&simple_compute_ll(&name, i + 1));
            bcs.push((name, bc));
        }
        // Append a valid-magic but corrupt-body bitcode entry at index 16: single-function
        // decode must never touch unrelated functions when translating kern_0..kern_15.
        let bogus_bc = vec![0x42u8, 0x43, 0xC0, 0xDE, 0xFF, 0xFF, 0xFF, 0xFF];
        let mut funcs: Vec<MtlbFunction<'_>> = bcs
            .iter()
            .map(|(n, bc)| MtlbFunction {
                name: n.as_str(),
                type_code: 2,
                bitcode: wrap(bc),
                constants: Vec::new(),
                public: Vec::new(),
                tags: Vec::new(),
            })
            .collect();
        funcs.push(MtlbFunction {
            name: "broken_unused_kern",
            type_code: 2,
            bitcode: wrap(&bogus_bc),
            constants: Vec::new(),
            public: Vec::new(),
            tags: Vec::new(),
        });
        let mtlb = metallib_linked(&funcs, &MtlbLinkage::default());

        let prof = GarnetxV4DeviceProfile::default_radv();
        let opts = GarnetxV4CompileOptions::default();
        let mut err = [0i8; 256];

        // 1. Raw translate_stage on kern_0 succeeds despite broken_unused_kern in the container.
        let (mut raw_spv, mut raw_spv_len) = (ptr::null_mut(), 0usize);
        let (mut raw_meta, mut raw_meta_len) = (ptr::null_mut(), 0usize);
        let rc_raw = garnetx_v4_translate_stage(
            mtlb.as_ptr(),
            mtlb.len(),
            b"kern_0".as_ptr(),
            6,
            ptr::null(),
            0,
            &prof,
            &opts,
            &mut raw_spv,
            &mut raw_spv_len,
            &mut raw_meta,
            &mut raw_meta_len,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc_raw,
            GARNETX_RC_OK,
            "metallib raw translate failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        let raw_spv_vec = unsafe { slice::from_raw_parts(raw_spv, raw_spv_len) }.to_vec();
        let raw_meta_vec = unsafe { slice::from_raw_parts(raw_meta, raw_meta_len) }.to_vec();
        check_spv_header_and_val(&raw_spv_vec);
        garnetx_free(raw_spv, raw_spv_len);
        garnetx_free(raw_meta, raw_meta_len);

        // 2. Module handle parses metallib header with 0 slots decoded; translating kern_0 decodes
        //    only slot 0, and translating all 16 functions decodes exactly 16 slots.
        let mut handle: *mut GarnetxV4Module = ptr::null_mut();
        assert_eq!(
            garnetx_v4_module_create(
                mtlb.as_ptr(),
                mtlb.len(),
                &mut handle,
                err.as_mut_ptr(),
                err.len()
            ),
            GARNETX_RC_OK
        );
        let cached = unsafe { &(*handle).inner };
        assert!(
            cached.whole.is_none(),
            "metallib must use lazy per-function slots"
        );
        assert_eq!(cached.slots.len(), 17);
        assert_eq!(
            cached.slots.iter().filter(|s| s.get().is_some()).count(),
            0,
            "module_create must not eagerly decode metallib functions"
        );

        let (mut h_spv, mut h_spv_len) = (ptr::null_mut(), 0usize);
        let (mut h_meta, mut h_meta_len) = (ptr::null_mut(), 0usize);
        assert_eq!(
            garnetx_v4_translate_stage_modules(
                handle,
                b"kern_0".as_ptr(),
                6,
                ptr::null(),
                0,
                &prof,
                &opts,
                &mut h_spv,
                &mut h_spv_len,
                &mut h_meta,
                &mut h_meta_len,
                err.as_mut_ptr(),
                err.len(),
            ),
            GARNETX_RC_OK
        );
        assert_eq!(
            unsafe { slice::from_raw_parts(h_spv, h_spv_len) },
            raw_spv_vec.as_slice()
        );
        assert_eq!(
            unsafe { slice::from_raw_parts(h_meta, h_meta_len) },
            raw_meta_vec.as_slice()
        );
        garnetx_free(h_spv, h_spv_len);
        garnetx_free(h_meta, h_meta_len);
        assert_eq!(
            cached.slots.iter().filter(|s| s.get().is_some()).count(),
            1,
            "translating one function must decode exactly one metallib slot"
        );

        for (name, _) in &bcs[1..] {
            let (mut s, mut sl) = (ptr::null_mut(), 0usize);
            let (mut m, mut ml) = (ptr::null_mut(), 0usize);
            assert_eq!(
                garnetx_v4_translate_stage_modules(
                    handle,
                    name.as_ptr(),
                    name.len(),
                    ptr::null(),
                    0,
                    &prof,
                    &opts,
                    &mut s,
                    &mut sl,
                    &mut m,
                    &mut ml,
                    err.as_mut_ptr(),
                    err.len(),
                ),
                GARNETX_RC_OK
            );
            garnetx_free(s, sl);
            garnetx_free(m, ml);
        }
        assert_eq!(
            cached.slots.iter().filter(|s| s.get().is_some()).count(),
            16
        );
        assert!(cached.slots[16].get().is_none());
        garnetx_v4_module_destroy(handle);
    }

    #[test]
    fn module_handle_stage_and_render_match_raw_and_fresh_decode_bit_for_bit() {
        let prof = GarnetxV4DeviceProfile::default_radv();
        let opts = GarnetxV4CompileOptions::default();
        let mut err = [0i8; 256];

        // 1. Linked compute: raw bytes vs cached module handles vs fresh Library::parse.
        let (caller_ll, helper_ll) = linked_compute_pair_ll();
        let caller_bc = assemble_ir_to_bitcode(&caller_ll);
        let helper_bc = assemble_ir_to_bitcode(&helper_ll);

        let raw_linked = GarnetxV4LinkedModule {
            symbol: b"helper_scale".as_ptr(),
            symbol_len: 12,
            air: helper_bc.as_ptr(),
            air_len: helper_bc.len(),
        };
        let (mut r_spv, mut r_spv_len) = (ptr::null_mut(), 0usize);
        let (mut r_meta, mut r_meta_len) = (ptr::null_mut(), 0usize);
        assert_eq!(
            garnetx_v4_translate_stage(
                caller_bc.as_ptr(),
                caller_bc.len(),
                b"caller_kernel".as_ptr(),
                13,
                &raw_linked,
                1,
                &prof,
                &opts,
                &mut r_spv,
                &mut r_spv_len,
                &mut r_meta,
                &mut r_meta_len,
                err.as_mut_ptr(),
                err.len(),
            ),
            GARNETX_RC_OK
        );
        let r_spv_bytes = unsafe { slice::from_raw_parts(r_spv, r_spv_len) }.to_vec();
        let r_meta_bytes = unsafe { slice::from_raw_parts(r_meta, r_meta_len) }.to_vec();
        check_spv_header_and_val(&r_spv_bytes);
        garnetx_free(r_spv, r_spv_len);
        garnetx_free(r_meta, r_meta_len);

        // Fresh Shared::Nothing compile via Library::parse must be bit-identical.
        let (dev, _, _) = read_profile(&prof).unwrap();
        let fresh_caller = Library::parse(&caller_bc)
            .unwrap()
            .function("caller_kernel")
            .unwrap();
        let fresh_helper = Library::parse(&helper_bc)
            .unwrap()
            .function("helper_scale")
            .unwrap();
        let mut fdesc = FunctionDescriptor::new(fresh_caller);
        fdesc
            .linked
            .functions
            .push(LinkedFunction::new(fresh_helper));
        let fresh_pipe = dev
            .compile_compute_pipeline(
                &ComputePipelineDescriptor::new(StageSource::Function(fdesc)),
                &Budget::standard(),
            )
            .unwrap();
        assert_eq!(r_spv_bytes, fresh_pipe.stage.spirv_bytes());

        // Cached handles path must be bit-identical for both SPIR-V and meta JSON.
        let mut caller_h: *mut GarnetxV4Module = ptr::null_mut();
        let mut helper_h: *mut GarnetxV4Module = ptr::null_mut();
        assert_eq!(
            garnetx_v4_module_create(
                caller_bc.as_ptr(),
                caller_bc.len(),
                &mut caller_h,
                err.as_mut_ptr(),
                err.len()
            ),
            GARNETX_RC_OK
        );
        assert_eq!(
            garnetx_v4_module_create(
                helper_bc.as_ptr(),
                helper_bc.len(),
                &mut helper_h,
                err.as_mut_ptr(),
                err.len()
            ),
            GARNETX_RC_OK
        );
        let h_linked = GarnetxV4LinkedHandle {
            symbol: b"helper_scale".as_ptr(),
            symbol_len: 12,
            module: helper_h,
        };
        let (mut m_spv, mut m_spv_len) = (ptr::null_mut(), 0usize);
        let (mut m_meta, mut m_meta_len) = (ptr::null_mut(), 0usize);
        assert_eq!(
            garnetx_v4_translate_stage_modules(
                caller_h,
                b"caller_kernel".as_ptr(),
                13,
                &h_linked,
                1,
                &prof,
                &opts,
                &mut m_spv,
                &mut m_spv_len,
                &mut m_meta,
                &mut m_meta_len,
                err.as_mut_ptr(),
                err.len(),
            ),
            GARNETX_RC_OK
        );
        assert_eq!(
            unsafe { slice::from_raw_parts(m_spv, m_spv_len) },
            r_spv_bytes.as_slice()
        );
        assert_eq!(
            unsafe { slice::from_raw_parts(m_meta, m_meta_len) },
            r_meta_bytes.as_slice()
        );
        garnetx_free(m_spv, m_spv_len);
        garnetx_free(m_meta, m_meta_len);

        // Wide-buffers custom_inputs path with handles vs raw bytes must also be bit-identical.
        let wb_opts = GarnetxV4CompileOptions {
            flags: GARNETX_V4_OPT_WIDE_BUFFERS,
            ..GarnetxV4CompileOptions::default()
        };
        let (mut wb_r_spv, mut wb_r_spv_len) = (ptr::null_mut(), 0usize);
        let (mut wb_r_meta, mut wb_r_meta_len) = (ptr::null_mut(), 0usize);
        assert_eq!(
            garnetx_v4_translate_stage(
                caller_bc.as_ptr(),
                caller_bc.len(),
                b"caller_kernel".as_ptr(),
                13,
                &raw_linked,
                1,
                &prof,
                &wb_opts,
                &mut wb_r_spv,
                &mut wb_r_spv_len,
                &mut wb_r_meta,
                &mut wb_r_meta_len,
                err.as_mut_ptr(),
                err.len(),
            ),
            GARNETX_RC_OK
        );
        let (mut wb_h_spv, mut wb_h_spv_len) = (ptr::null_mut(), 0usize);
        let (mut wb_h_meta, mut wb_h_meta_len) = (ptr::null_mut(), 0usize);
        assert_eq!(
            garnetx_v4_translate_stage_modules(
                caller_h,
                b"caller_kernel".as_ptr(),
                13,
                &h_linked,
                1,
                &prof,
                &wb_opts,
                &mut wb_h_spv,
                &mut wb_h_spv_len,
                &mut wb_h_meta,
                &mut wb_h_meta_len,
                err.as_mut_ptr(),
                err.len(),
            ),
            GARNETX_RC_OK
        );
        assert_eq!(
            unsafe { slice::from_raw_parts(wb_h_spv, wb_h_spv_len) },
            unsafe { slice::from_raw_parts(wb_r_spv, wb_r_spv_len) }
        );
        assert_eq!(
            unsafe { slice::from_raw_parts(wb_h_meta, wb_h_meta_len) },
            unsafe { slice::from_raw_parts(wb_r_meta, wb_r_meta_len) }
        );
        garnetx_free(wb_r_spv, wb_r_spv_len);
        garnetx_free(wb_r_meta, wb_r_meta_len);
        garnetx_free(wb_h_spv, wb_h_spv_len);
        garnetx_free(wb_h_meta, wb_h_meta_len);
        garnetx_v4_module_destroy(caller_h);
        garnetx_v4_module_destroy(helper_h);

        // 2. Render pipeline (shared vert+frag module & vertex-only frag_module==NULL).
        let render_ll = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%vout = type { <4 x float> }

define %vout @vs_main(i32 %vid) {
entry:
  ret %vout { <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0> }
}

define <4 x float> @fs_main() {
entry:
  ret <4 x float> <float 1.0, float 0.5, float 0.25, float 1.0>
}

!air.vertex = !{!0}
!air.fragment = !{!10}
!0 = !{ptr @vs_main, !1, !2}
!1 = !{!3}
!2 = !{!4}
!3 = !{!"air.position", !"air.arg_type_name", !"float4"}
!4 = !{i32 0, !"air.vertex_id"}
!10 = !{ptr @fs_main, !11, !12}
!11 = !{!13}
!12 = !{}
!13 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
        let render_bc = assemble_ir_to_bitcode(render_ll);
        let mut ropts = GarnetxV4CompileOptions {
            color_format_count: 1,
            ..GarnetxV4CompileOptions::default()
        };
        ropts.color_formats[0] = 80; // BGRA8Unorm

        let (mut rv, mut rvl, mut rf, mut rfl, mut rm, mut rml) =
            (ptr::null_mut(), 0, ptr::null_mut(), 0, ptr::null_mut(), 0);
        assert_eq!(
            garnetx_v4_translate_render(
                render_bc.as_ptr(),
                render_bc.len(),
                b"vs_main".as_ptr(),
                7,
                render_bc.as_ptr(),
                render_bc.len(),
                b"fs_main".as_ptr(),
                7,
                &prof,
                &ropts,
                &mut rv,
                &mut rvl,
                &mut rf,
                &mut rfl,
                &mut rm,
                &mut rml,
                err.as_mut_ptr(),
                err.len(),
            ),
            GARNETX_RC_OK
        );

        let mut render_h: *mut GarnetxV4Module = ptr::null_mut();
        assert_eq!(
            garnetx_v4_module_create(
                render_bc.as_ptr(),
                render_bc.len(),
                &mut render_h,
                err.as_mut_ptr(),
                err.len()
            ),
            GARNETX_RC_OK
        );
        let (mut hv, mut hvl, mut hf, mut hfl, mut hm, mut hml) =
            (ptr::null_mut(), 0, ptr::null_mut(), 0, ptr::null_mut(), 0);
        assert_eq!(
            garnetx_v4_translate_render_modules(
                render_h,
                b"vs_main".as_ptr(),
                7,
                ptr::null(),
                0,
                render_h,
                b"fs_main".as_ptr(),
                7,
                ptr::null(),
                0,
                &prof,
                &ropts,
                &mut hv,
                &mut hvl,
                &mut hf,
                &mut hfl,
                &mut hm,
                &mut hml,
                err.as_mut_ptr(),
                err.len(),
            ),
            GARNETX_RC_OK
        );
        assert_eq!(unsafe { slice::from_raw_parts(hv, hvl) }, unsafe {
            slice::from_raw_parts(rv, rvl)
        });
        assert_eq!(unsafe { slice::from_raw_parts(hf, hfl) }, unsafe {
            slice::from_raw_parts(rf, rfl)
        });
        assert_eq!(unsafe { slice::from_raw_parts(hm, hml) }, unsafe {
            slice::from_raw_parts(rm, rml)
        });
        garnetx_free(rv, rvl);
        garnetx_free(rf, rfl);
        garnetx_free(rm, rml);
        garnetx_free(hv, hvl);
        garnetx_free(hf, hfl);
        garnetx_free(hm, hml);

        // Vertex-only render pipeline (frag_module == NULL).
        let (mut vo_v, mut vo_vl, mut vo_m, mut vo_ml) = (ptr::null_mut(), 0, ptr::null_mut(), 0);
        assert_eq!(
            garnetx_v4_translate_render_modules(
                render_h,
                b"vs_main".as_ptr(),
                7,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                0,
                &prof,
                &opts,
                &mut vo_v,
                &mut vo_vl,
                ptr::null_mut(),
                ptr::null_mut(),
                &mut vo_m,
                &mut vo_ml,
                err.as_mut_ptr(),
                err.len(),
            ),
            GARNETX_RC_OK
        );
        check_spv_header_and_val(unsafe { slice::from_raw_parts(vo_v, vo_vl) });
        garnetx_free(vo_v, vo_vl);
        garnetx_free(vo_m, vo_ml);
        garnetx_v4_module_destroy(render_h);
    }

    #[test]
    fn module_handle_lifecycle_bad_args_and_concurrent_sharing() {
        let mut err = [0i8; 256];
        // Destroying NULL must be a safe no-op.
        garnetx_v4_module_destroy(ptr::null_mut());

        // Bad args on module_create / translate_*_modules.
        assert_eq!(
            garnetx_v4_module_create(ptr::null(), 0, ptr::null_mut(), err.as_mut_ptr(), err.len()),
            GARNETX_RC_BAD_ARGS
        );
        let mut out_h: *mut GarnetxV4Module = ptr::null_mut();
        assert_eq!(
            garnetx_v4_module_create(
                b"not-air".as_ptr(),
                7,
                &mut out_h,
                err.as_mut_ptr(),
                err.len()
            ),
            GARNETX_RC_REFUSED
        );
        assert!(out_h.is_null());

        let (mut s, mut sl, mut m, mut ml) = (ptr::null_mut(), 0, ptr::null_mut(), 0);
        assert_eq!(
            garnetx_v4_translate_stage_modules(
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut s,
                &mut sl,
                &mut m,
                &mut ml,
                err.as_mut_ptr(),
                err.len(),
            ),
            GARNETX_RC_BAD_ARGS
        );
        assert_eq!(
            garnetx_v4_translate_render_modules(
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut s,
                &mut sl,
                ptr::null_mut(),
                ptr::null_mut(),
                &mut m,
                &mut ml,
                err.as_mut_ptr(),
                err.len(),
            ),
            GARNETX_RC_BAD_ARGS
        );

        // Share cached entry + linked handles across 8 concurrent threads.
        let (caller_ll, helper_ll) = linked_compute_pair_ll();
        let caller_bc = assemble_ir_to_bitcode(&caller_ll);
        let helper_bc = assemble_ir_to_bitcode(&helper_ll);
        let mut caller_h: *mut GarnetxV4Module = ptr::null_mut();
        let mut helper_h: *mut GarnetxV4Module = ptr::null_mut();
        assert_eq!(
            garnetx_v4_module_create(
                caller_bc.as_ptr(),
                caller_bc.len(),
                &mut caller_h,
                err.as_mut_ptr(),
                err.len()
            ),
            GARNETX_RC_OK
        );
        assert_eq!(
            garnetx_v4_module_create(
                helper_bc.as_ptr(),
                helper_bc.len(),
                &mut helper_h,
                err.as_mut_ptr(),
                err.len()
            ),
            GARNETX_RC_OK
        );

        // Null linked.module rejected cleanly.
        let bad_linked = GarnetxV4LinkedHandle {
            symbol: b"helper_scale".as_ptr(),
            symbol_len: 12,
            module: ptr::null(),
        };
        assert_eq!(
            garnetx_v4_translate_stage_modules(
                caller_h,
                b"caller_kernel".as_ptr(),
                13,
                &bad_linked,
                1,
                ptr::null(),
                ptr::null(),
                &mut s,
                &mut sl,
                &mut m,
                &mut ml,
                err.as_mut_ptr(),
                err.len(),
            ),
            GARNETX_RC_BAD_ARGS
        );

        let caller_addr = caller_h as usize;
        let helper_addr = helper_h as usize;
        let handles: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(move || {
                    let ch = caller_addr as *const GarnetxV4Module;
                    let hh = helper_addr as *const GarnetxV4Module;
                    let prof = GarnetxV4DeviceProfile::default_radv();
                    let opts = GarnetxV4CompileOptions::default();
                    let linked = GarnetxV4LinkedHandle {
                        symbol: b"helper_scale".as_ptr(),
                        symbol_len: 12,
                        module: hh,
                    };
                    let mut first: Option<(Vec<u8>, Vec<u8>)> = None;
                    for _ in 0..4 {
                        let (mut spv, mut spv_len) = (ptr::null_mut(), 0usize);
                        let (mut meta, mut meta_len) = (ptr::null_mut(), 0usize);
                        let mut e = [0i8; 256];
                        let rc = garnetx_v4_translate_stage_modules(
                            ch,
                            b"caller_kernel".as_ptr(),
                            13,
                            &linked,
                            1,
                            &prof,
                            &opts,
                            &mut spv,
                            &mut spv_len,
                            &mut meta,
                            &mut meta_len,
                            e.as_mut_ptr(),
                            e.len(),
                        );
                        assert_eq!(rc, GARNETX_RC_OK);
                        let pair = (
                            unsafe { slice::from_raw_parts(spv, spv_len) }.to_vec(),
                            unsafe { slice::from_raw_parts(meta, meta_len) }.to_vec(),
                        );
                        garnetx_free(spv, spv_len);
                        garnetx_free(meta, meta_len);
                        if let Some(ref expected) = first {
                            assert_eq!(&pair, expected);
                        } else {
                            first = Some(pair);
                        }
                    }
                    first.unwrap()
                })
            })
            .collect();

        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for pair in &results[1..] {
            assert_eq!(pair, &results[0]);
        }
        garnetx_v4_module_destroy(caller_h);
        garnetx_v4_module_destroy(helper_h);
    }

    #[test]
    fn compile_options_default_timeout_and_explicit_override() {
        let def = GarnetxV4CompileOptions::default();
        assert_eq!(def.timeout_ms, DEFAULT_TIMEOUT_MS);
        const { assert!(DEFAULT_TIMEOUT_MS >= 45_000) };

        let mut zero_opts = def;
        zero_opts.timeout_ms = 0;
        let now = Instant::now();
        let b_zero = zero_opts.budget();
        let rem_zero = b_zero
            .deadline
            .expect("deadline")
            .saturating_duration_since(now);
        assert!(rem_zero >= Duration::from_secs(40));

        let mut custom = def;
        custom.timeout_ms = 1_500;
        let b_custom = custom.budget();
        let rem_custom = b_custom
            .deadline
            .expect("deadline")
            .saturating_duration_since(now);
        assert!(rem_custom <= Duration::from_secs(3));
    }

    fn spv_has_opcode(bytes: &[u8], target_op: u16) -> bool {
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let mut idx = 5usize;
        while idx < words.len() {
            let head = words[idx];
            let count = (head >> 16) as usize;
            let op = (head & 0xFFFF) as u16;
            if op == target_op {
                return true;
            }
            idx += count;
        }
        false
    }

    fn translate_stage_ok(
        bc: &[u8],
        entry: &str,
        prof: &GarnetxV4DeviceProfile,
        opts: &GarnetxV4CompileOptions,
    ) -> (Vec<u8>, Vec<u8>, serde_json::Value) {
        let (mut s, mut sl, mut m, mut ml) = (ptr::null_mut(), 0usize, ptr::null_mut(), 0usize);
        let mut err = [0 as c_char; 512];
        let rc = garnetx_v4_translate_stage(
            bc.as_ptr(),
            bc.len(),
            entry.as_ptr(),
            entry.len(),
            ptr::null(),
            0,
            prof,
            opts,
            &mut s,
            &mut sl,
            &mut m,
            &mut ml,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc,
            GARNETX_RC_OK,
            "translate_stage({entry}) failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        let spv_vec = unsafe { slice::from_raw_parts(s, sl) }.to_vec();
        let meta_bytes = unsafe { slice::from_raw_parts(m, ml) }.to_vec();
        let meta_val: serde_json::Value =
            serde_json::from_slice(&meta_bytes).expect("valid meta JSON");
        garnetx_free(s, sl);
        garnetx_free(m, ml);
        (spv_vec, meta_bytes, meta_val)
    }

    #[test]
    fn translate_conv2d_dual_tier_wmma_and_fallback_validate_with_spirv_val() {
        const LL: &str = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%"desc" = type <{ <4 x i32>, <4 x i32>, <2 x i32>, i32, i32, <2 x i32>, <2 x i32>, i32, i8, [3 x i8], i32, [4 x i8] }>
%"th" = type { ptr addrspace(1) }

@d_f16 = internal constant { <4 x i32>, <4 x i32>, <2 x i32>, i32, i32, <2 x i32>, <2 x i32>, i32, i8, i32 } {
  <4 x i32> <i32 16, i32 8, i32 8, i32 1>,
  <4 x i32> <i32 16, i32 10, i32 10, i32 1>,
  <2 x i32> <i32 3, i32 3>, i32 0, i32 0,
  <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 1, i32 1>,
  i32 1, i8 0, i32 0
}

@d_f32 = internal constant { <4 x i32>, <4 x i32>, <2 x i32>, i32, i32, <2 x i32>, <2 x i32>, i32, i8, i32 } {
  <4 x i32> <i32 16, i32 8, i32 8, i32 1>,
  <4 x i32> <i32 16, i32 10, i32 10, i32 1>,
  <2 x i32> <i32 3, i32 3>, i32 0, i32 0,
  <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 1, i32 1>,
  i32 1, i8 0, i32 0
}

declare void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f32(ptr, ptr, i32, ptr, i32, ptr, i32, i32, ptr) section "air.externally_defined"
declare void @__tensorops_impl_convolution2d_op_run_dv_f32_dv_f32_dv_f32(ptr, ptr, i32, ptr, i32, ptr, i32, i32, ptr) section "air.externally_defined"

define void @conv_f16_wmma(ptr addrspace(1) %s, ptr addrspace(1) %w, ptr addrspace(1) %d) {
entry:
  %off = alloca <2 x i32>, align 8
  %ts = alloca %"th", align 8
  %tw = alloca %"th", align 8
  %td = alloca %"th", align 8
  store ptr addrspace(1) %s, ptr %ts, align 8
  store ptr addrspace(1) %w, ptr %tw, align 8
  store ptr addrspace(1) %d, ptr %td, align 8
  store <2 x i32> zeroinitializer, ptr %off, align 8
  call void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f32(ptr @d_f16, ptr %ts, i32 0, ptr %tw, i32 0, ptr %td, i32 0, i32 128, ptr %off)
  ret void
}

define void @conv_f32_fallback(ptr addrspace(1) %s, ptr addrspace(1) %w, ptr addrspace(1) %d) {
entry:
  %off = alloca <2 x i32>, align 8
  %ts = alloca %"th", align 8
  %tw = alloca %"th", align 8
  %td = alloca %"th", align 8
  store ptr addrspace(1) %s, ptr %ts, align 8
  store ptr addrspace(1) %w, ptr %tw, align 8
  store ptr addrspace(1) %d, ptr %td, align 8
  store <2 x i32> zeroinitializer, ptr %off, align 8
  call void @__tensorops_impl_convolution2d_op_run_dv_f32_dv_f32_dv_f32(ptr @d_f32, ptr %ts, i32 0, ptr %tw, i32 0, ptr %td, i32 0, i32 128, ptr %off)
  ret void
}

!air.kernel = !{!0, !10}
!0 = !{ptr @conv_f16_wmma, !1, !2}
!10 = !{ptr @conv_f32_fallback, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 4>>"}
!4 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<half, dextents<int, 4>>"}
!5 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"tensor<float, dextents<int, 4>>"}
"#;
        let bc = assemble_ir_to_bitcode(LL);
        let mut prof = GarnetxV4DeviceProfile::default_radv();
        prof.feature_flags |= device_profile::FEAT_COOPERATIVE_MATRIX
            | device_profile::FEAT_SHADER_BFLOAT16
            | device_profile::FEAT_SUBGROUP_SIZE_CONTROL
            | device_profile::FEAT_COMPUTE_FULL_SUBGROUPS;
        prof.min_subgroup_size = 32;
        prof.max_subgroup_size = 32;
        prof.max_compute_workgroup_invocations = 1024;
        prof.max_compute_workgroup_size_x = 1024;
        prof.max_compute_shared_memory_size = 65536;

        let mut err = [0 as c_char; 512];
        // 1. FP16 conv2d -> direct WMMA entry point succeeds and validates with spirv-val.
        let (mut spv, mut slen, mut meta, mut mlen) =
            (ptr::null_mut(), 0usize, ptr::null_mut(), 0usize);
        let rc = unsafe {
            garnetx_v4_translate_matmul2d(
                bc.as_ptr(),
                bc.len(),
                b"conv_f16_wmma".as_ptr(),
                b"conv_f16_wmma".len(),
                &prof,
                &mut spv,
                &mut slen,
                &mut meta,
                &mut mlen,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(
            rc,
            GARNETX_RC_OK,
            "conv_f16_wmma failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        let direct_spv = unsafe { slice::from_raw_parts(spv, slen) }.to_vec();
        let direct_meta = unsafe { slice::from_raw_parts(meta, mlen) }.to_vec();
        check_spv_header_and_val(&direct_spv);
        let mj: serde_json::Value = serde_json::from_slice(&direct_meta).expect("meta");
        assert_eq!(mj["wmma"]["op"], "convolution2d");
        garnetx_free(spv, slen);
        garnetx_free(meta, mlen);

        // 2. FP16 conv2d through translate_stage folds identically to WMMA, while
        //    GARNETX_V4_OPT_NO_FOLD_MATMUL2D and missing FEAT_COOPERATIVE_MATRIX fall back
        //    cleanly to generic canon/conv2d lowering.
        let default_opts = GarnetxV4CompileOptions::default();
        let (folded_spv, folded_meta, folded_mj) =
            translate_stage_ok(&bc, "conv_f16_wmma", &prof, &default_opts);
        assert_eq!(folded_spv, direct_spv);
        assert_eq!(folded_meta, direct_meta);
        assert_eq!(folded_mj["wmma"]["op"], "convolution2d");

        let no_fold_opts = GarnetxV4CompileOptions {
            flags: GARNETX_V4_OPT_NO_FOLD_MATMUL2D,
            ..GarnetxV4CompileOptions::default()
        };
        let (generic_spv, _, generic_mj) =
            translate_stage_ok(&bc, "conv_f16_wmma", &prof, &no_fold_opts);
        check_spv_header_and_val(&generic_spv);
        assert!(generic_mj.get("wmma").is_none());

        let mut no_cm_prof = prof;
        no_cm_prof.feature_flags &= !device_profile::FEAT_COOPERATIVE_MATRIX;
        let (degraded_spv, _, degraded_mj) =
            translate_stage_ok(&bc, "conv_f16_wmma", &no_cm_prof, &default_opts);
        check_spv_header_and_val(&degraded_spv);
        assert!(degraded_mj.get("wmma").is_none());

        // 3. FP32 conv2d -> cleanly refused by WMMA fast path, succeeds via generic canon/conv2d.
        let (mut spv2, mut slen2, mut meta2, mut mlen2) =
            (ptr::null_mut(), 0usize, ptr::null_mut(), 0usize);
        let rc_wmma = unsafe {
            garnetx_v4_translate_matmul2d(
                bc.as_ptr(),
                bc.len(),
                b"conv_f32_fallback".as_ptr(),
                b"conv_f32_fallback".len(),
                &prof,
                &mut spv2,
                &mut slen2,
                &mut meta2,
                &mut mlen2,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(
            rc_wmma, GARNETX_RC_REFUSED,
            "FP32 conv2d must cleanly refuse WMMA"
        );
        let (spv_f32, _, mj_f32) =
            translate_stage_ok(&bc, "conv_f32_fallback", &prof, &default_opts);
        check_spv_header_and_val(&spv_f32);
        assert!(mj_f32.get("wmma").is_none());

        // 4. Optional external corpus validation when GARNET_CONV2D_PROBE_DIR is set.
        if let Ok(dir) = std::env::var("GARNET_CONV2D_PROBE_DIR") {
            let mut count = 0usize;
            let mut wmma_hits = 0usize;
            for entry in std::fs::read_dir(&dir).expect("read probe dir") {
                let path = entry.expect("entry").path();
                if path.extension().and_then(|e| e.to_str()) != Some("air") {
                    continue;
                }
                let air = std::fs::read(&path).expect("read air");
                let (mut s, mut sl, mut m, mut ml) =
                    (ptr::null_mut(), 0usize, ptr::null_mut(), 0usize);
                let rc_w = unsafe {
                    garnetx_v4_translate_matmul2d(
                        air.as_ptr(),
                        air.len(),
                        ptr::null(),
                        0,
                        &prof,
                        &mut s,
                        &mut sl,
                        &mut m,
                        &mut ml,
                        err.as_mut_ptr(),
                        err.len(),
                    )
                };
                if rc_w == GARNETX_RC_OK {
                    wmma_hits += 1;
                    check_spv_header_and_val(unsafe { slice::from_raw_parts(s, sl) });
                    if path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n == "conv2d_f16_coop_dst.air")
                    {
                        let matched =
                            garnet_wmma_spv::conv2d::air_match::match_conv2d_air_bytes(&air, None)
                                .expect("coop_dst probe should match WMMA");
                        assert_eq!(
                            matched.spec.epilogue.len(),
                            2,
                            "coop_dst probe should fuse Bias1D + ReLU: {:?}",
                            matched.spec.epilogue
                        );
                    }
                    garnetx_free(s, sl);
                    garnetx_free(m, ml);
                }
                let (mut s1, mut sl1, mut m1, mut ml1) =
                    (ptr::null_mut(), 0usize, ptr::null_mut(), 0usize);
                let rc_c = garnetx_v4_translate_stage(
                    air.as_ptr(),
                    air.len(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    0,
                    &prof,
                    &no_fold_opts,
                    &mut s1,
                    &mut sl1,
                    &mut m1,
                    &mut ml1,
                    err.as_mut_ptr(),
                    err.len(),
                );
                assert_eq!(
                    rc_c,
                    GARNETX_RC_OK,
                    "generic conv2d lowering failed on {}: {}",
                    path.display(),
                    unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
                );
                check_spv_header_and_val(unsafe { slice::from_raw_parts(s1, sl1) });
                garnetx_free(s1, sl1);
                garnetx_free(m1, ml1);
                count += 1;
            }
            assert!(count >= 8, "expected at least 8 conv2d probes, got {count}");
            assert!(
                wmma_hits >= 7,
                "expected >=7 WMMA conv2d hits, got {wmma_hits}/{count}"
            );
        }
    }

    #[test]
    fn garnetx_v4_translate_matmul2d_split_barrier_gating_and_validation() {
        let f1_ll = f1_matmul2d_ll(
            "f1_sb_gemm",
            64,
            64,
            0,
            4,
            "__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32",
            ["half", "half", "float"],
        );
        let f1_bc = assemble_ir_to_bitcode(&f1_ll);
        let entry = b"f1_sb_gemm";

        let mut base_prof = GarnetxV4DeviceProfile::default_radv();
        base_prof.feature_flags |= device_profile::FEAT_COOPERATIVE_MATRIX;

        let translate = |prof: &GarnetxV4DeviceProfile| -> (Vec<u8>, serde_json::Value) {
            let mut spv: *mut u8 = ptr::null_mut();
            let mut spv_len = 0usize;
            let mut meta: *mut u8 = ptr::null_mut();
            let mut meta_len = 0usize;
            let mut err = [0i8; 512];
            let rc = unsafe {
                garnetx_v4_translate_matmul2d(
                    f1_bc.as_ptr(),
                    f1_bc.len(),
                    entry.as_ptr(),
                    entry.len(),
                    prof,
                    &mut spv,
                    &mut spv_len,
                    &mut meta,
                    &mut meta_len,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            assert_eq!(
                rc,
                GARNETX_RC_OK,
                "translate_matmul2d failed: {}",
                unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
            );
            let spv_vec = unsafe { slice::from_raw_parts(spv, spv_len) }.to_vec();
            let meta_val: serde_json::Value =
                serde_json::from_slice(unsafe { slice::from_raw_parts(meta, meta_len) })
                    .expect("valid meta JSON");
            garnetx_free(spv, spv_len);
            garnetx_free(meta, meta_len);
            (spv_vec, meta_val)
        };

        // Without FEAT_SHADER_SPLIT_BARRIER: legacy OpControlBarrier only (Vulkan 1.3 valid).
        let (spv_off, meta_off) = translate(&base_prof);
        check_spv_header_and_val(&spv_off);
        assert_eq!(meta_off["wmma"]["split_barrier"], false);
        assert!(!spv_has_opcode(&spv_off, 6142));
        assert!(!spv_has_opcode(&spv_off, 6143));

        // With FEAT_SHADER_SPLIT_BARRIER: OpControlBarrierArriveEXT/WaitEXT (Vulkan 1.4 valid).
        let mut sb_prof = base_prof;
        sb_prof.feature_flags |= device_profile::FEAT_SHADER_SPLIT_BARRIER;
        let (spv_on, meta_on) = translate(&sb_prof);
        check_spv_header_and_val_env(&spv_on, "vulkan1.4");
        assert_eq!(meta_on["wmma"]["split_barrier"], true);
        assert!(spv_has_opcode(&spv_on, 6142));
        assert!(spv_has_opcode(&spv_on, 6143));
    }

    #[test]
    fn garnetx_v4_fp8_dense_and_sparse_swmmac_markers_route_and_fail_closed() {
        // 1. Verify FEAT_GARNET_SWMMAC validates and shifts the cache profile fingerprint.
        let base_prof = GarnetxV4DeviceProfile::default_radv();
        let mut sw_prof = base_prof;
        sw_prof.feature_flags |= device_profile::FEAT_GARNET_SWMMAC;
        sw_prof
            .validate()
            .expect("FEAT_GARNET_SWMMAC must validate");
        let fp_base = device_profile::profile_fingerprint_bytes(
            &device_profile::build_device(&base_prof).unwrap().0,
            device_profile::build_device(&base_prof).unwrap().1,
        );
        let fp_sw = device_profile::profile_fingerprint_bytes(
            &device_profile::build_device(&sw_prof).unwrap().0,
            device_profile::build_device(&sw_prof).unwrap().1,
        );
        assert_ne!(
            fp_base, fp_sw,
            "FEAT_GARNET_SWMMAC must alter profile fingerprint"
        );

        let opts = GarnetxV4CompileOptions::default();
        let no_fold_opts = GarnetxV4CompileOptions {
            flags: GARNETX_V4_OPT_NO_FOLD_MATMUL2D,
            ..GarnetxV4CompileOptions::default()
        };

        // 2. FP8 dense marker with 4 StorageBuffers (0..3) and portable fallback body.
        let fp8_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @garnet_fp8_gemm_e4m3_nt(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c, ptr addrspace(2) %p) {
entry:
  %v0 = load i8, ptr addrspace(1) %a, align 1
  %v1 = load i8, ptr addrspace(1) %b, align 1
  %v2 = load i32, ptr addrspace(2) %p, align 4
  %z0 = zext i8 %v0 to i32
  %z1 = zext i8 %v1 to i32
  %s0 = add i32 %z0, %z1
  %s1 = add i32 %s0, %v2
  %f = sitofp i32 %s1 to float
  store float %f, ptr addrspace(1) %c, align 4
  ret void
}

!air.kernel = !{!0}
!air.version = !{!10}
!air.language_version = !{!11}
!0 = !{ptr @garnet_fp8_gemm_e4m3_nt, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"a"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"b"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 28, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"p"}
!10 = !{i32 2, i32 8, i32 0}
!11 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
        let fp8_bc = assemble_ir_to_bitcode(fp8_ll);
        let mut fp8_prof = GarnetxV4DeviceProfile::default_radv();
        fp8_prof.feature_flags |=
            device_profile::FEAT_COOPERATIVE_MATRIX | device_profile::FEAT_SHADER_FLOAT8;
        let (spv_fp8, _, meta_fp8) =
            translate_stage_ok(&fp8_bc, "garnet_fp8_gemm_e4m3_nt", &fp8_prof, &opts);
        check_spv_header_and_val_env(&spv_fp8, "vulkan1.3");
        assert_eq!(meta_fp8["wmma"]["tier"], "fp8-dense");
        assert_eq!(meta_fp8["wmma"]["split_barrier"], false);
        assert_eq!(meta_fp8["bind_plan"]["set0"].as_array().unwrap().len(), 4);
        assert!(
            spv_has_opcode(&spv_fp8, 4459),
            "expected CoopMatMulAddKHR for FP8 dense"
        );

        // FP8 dense + FEAT_SHADER_SPLIT_BARRIER enables split-barrier pipelining (Vulkan 1.4).
        let mut fp8_sb_prof = fp8_prof;
        fp8_sb_prof.feature_flags |= device_profile::FEAT_SHADER_SPLIT_BARRIER;
        let (spv_fp8_sb, _, meta_fp8_sb) =
            translate_stage_ok(&fp8_bc, "garnet_fp8_gemm_e4m3_nt", &fp8_sb_prof, &opts);
        check_spv_header_and_val_env(&spv_fp8_sb, "vulkan1.4");
        assert_eq!(meta_fp8_sb["wmma"]["split_barrier"], true);
        assert!(spv_has_opcode(&spv_fp8_sb, 6142));
        assert!(spv_has_opcode(&spv_fp8_sb, 6143));

        // Without FEAT_SHADER_FLOAT8 (bit 33) -> clean fallback to portable body.
        let mut no_fp8_prof = GarnetxV4DeviceProfile::default_radv();
        no_fp8_prof.feature_flags |= device_profile::FEAT_COOPERATIVE_MATRIX;
        let (spv_fp8_fb, _, meta_fp8_fb) =
            translate_stage_ok(&fp8_bc, "garnet_fp8_gemm_e4m3_nt", &no_fp8_prof, &opts);
        check_spv_header_and_val(&spv_fp8_fb);
        assert!(meta_fp8_fb.get("wmma").is_none());
        assert!(!spv_has_opcode(&spv_fp8_fb, 4459));

        // With GARNETX_V4_OPT_NO_FOLD_MATMUL2D -> bypasses FP8 marker fast path cleanly.
        let (spv_fp8_nf, _, meta_fp8_nf) =
            translate_stage_ok(&fp8_bc, "garnet_fp8_gemm_e4m3_nt", &fp8_prof, &no_fold_opts);
        check_spv_header_and_val(&spv_fp8_nf);
        assert!(meta_fp8_nf.get("wmma").is_none());
        assert!(!spv_has_opcode(&spv_fp8_nf, 4459));

        // 3. 2:4 sparse marker with 5 StorageBuffers (0..4) and portable fallback body.
        let sp_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @garnet_sparse_gemm_2_4_f16_f32(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c, ptr addrspace(1) %idx, ptr addrspace(2) %p) {
entry:
  %v0 = load half, ptr addrspace(1) %a, align 2
  %v1 = load half, ptr addrspace(1) %b, align 2
  %v2 = load i32, ptr addrspace(1) %idx, align 4
  %v3 = load i32, ptr addrspace(2) %p, align 4
  %f0 = fpext half %v0 to float
  %f1 = fpext half %v1 to float
  %s0 = fadd float %f0, %f1
  %s1 = add i32 %v2, %v3
  %f2 = sitofp i32 %s1 to float
  %out = fadd float %s0, %f2
  store float %out, ptr addrspace(1) %c, align 4
  ret void
}

!air.kernel = !{!0}
!air.version = !{!10}
!air.language_version = !{!11}
!0 = !{ptr @garnet_sparse_gemm_2_4_f16_f32, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"a"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"b"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"idx"}
!7 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 32, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"p"}
!10 = !{i32 2, i32 8, i32 0}
!11 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
        let sp_bc = assemble_ir_to_bitcode(sp_ll);
        let (spv_sp, _, meta_sp) =
            translate_stage_ok(&sp_bc, "garnet_sparse_gemm_2_4_f16_f32", &sw_prof, &opts);
        assert_eq!(meta_sp["wmma"]["tier"], "swmmac-2-4");
        assert_eq!(meta_sp["wmma"]["swmmac_op"], 0);
        assert_eq!(meta_sp["bind_plan"]["set0"].as_array().unwrap().len(), 5);
        assert_eq!(
            meta_sp["bind_plan"]["stages"][0]["required_subgroup_size"].as_u64(),
            Some(32)
        );
        assert!(
            spv_sp
                .windows(b"SPV_GARNET_rdna4_swmmac".len())
                .any(|w| w == b"SPV_GARNET_rdna4_swmmac"),
            "expected SPV_GARNET_rdna4_swmmac ExtInstImport in sparse SPIR-V"
        );

        // Without FEAT_GARNET_SWMMAC (bit 38) -> clean fallback to portable body (even with coopmat set).
        let (spv_sp_fb, _, meta_sp_fb) = translate_stage_ok(
            &sp_bc,
            "garnet_sparse_gemm_2_4_f16_f32",
            &no_fp8_prof,
            &opts,
        );
        check_spv_header_and_val(&spv_sp_fb);
        assert!(meta_sp_fb.get("wmma").is_none());
        assert!(!spv_sp_fb
            .windows(b"SPV_GARNET_rdna4_swmmac".len())
            .any(|w| w == b"SPV_GARNET_rdna4_swmmac"));

        // With GARNETX_V4_OPT_NO_FOLD_MATMUL2D -> bypasses SWMMAC marker even with bit 38 set.
        let (spv_sp_nf, _, meta_sp_nf) = translate_stage_ok(
            &sp_bc,
            "garnet_sparse_gemm_2_4_f16_f32",
            &sw_prof,
            &no_fold_opts,
        );
        check_spv_header_and_val(&spv_sp_nf);
        assert!(meta_sp_nf.get("wmma").is_none());
        assert!(!spv_sp_nf
            .windows(b"SPV_GARNET_rdna4_swmmac".len())
            .any(|w| w == b"SPV_GARNET_rdna4_swmmac"));

        // 4. Malformed marker (only 3 buffers instead of 5) -> fail-closed fallback even with bit 38 set.
        let bad_sp_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @garnet_sparse_gemm_2_4_f16_f32(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %c) {
entry:
  %v0 = load float, ptr addrspace(1) %a, align 4
  %v1 = load float, ptr addrspace(1) %b, align 4
  %out = fadd float %v0, %v1
  store float %out, ptr addrspace(1) %c, align 4
  ret void
}

!air.kernel = !{!0}
!air.version = !{!10}
!air.language_version = !{!11}
!0 = !{ptr @garnet_sparse_gemm_2_4_f16_f32, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"b"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}
!10 = !{i32 2, i32 8, i32 0}
!11 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
        let bad_sp_bc = assemble_ir_to_bitcode(bad_sp_ll);
        let (spv_bad, _, meta_bad) = translate_stage_ok(
            &bad_sp_bc,
            "garnet_sparse_gemm_2_4_f16_f32",
            &sw_prof,
            &opts,
        );
        check_spv_header_and_val(&spv_bad);
        assert!(
            meta_bad.get("wmma").is_none(),
            "malformed marker must fail closed"
        );
    }

    #[test]
    fn garnetx_v4_simdgroup_matrix_generic_lowering_and_native_fastpath_noop() {
        assert_eq!(GARNETX_V4_OPT_NATIVE_FASTPATH, 1u32 << 7);

        const SIMD_WMMA_LL: &str = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@tg_a = internal addrspace(3) global [256 x half] undef, align 16
@tg_b = internal addrspace(3) global [256 x half] undef, align 16
@tg_c = internal addrspace(3) global [256 x float] undef, align 16

define void @wmma_lds(ptr addrspace(1) noundef readonly %in_a, ptr addrspace(1) noundef readonly %in_b, ptr addrspace(1) noundef writeonly %out_c, i32 noundef %tid) {
  %tid64 = zext i32 %tid to i64
  %pa_in = getelementptr inbounds half, ptr addrspace(1) %in_a, i64 %tid64
  %va = load half, ptr addrspace(1) %pa_in, align 2
  %pa_tg = getelementptr inbounds [256 x half], ptr addrspace(3) @tg_a, i64 0, i64 %tid64
  store half %va, ptr addrspace(3) %pa_tg, align 2
  %pb_in = getelementptr inbounds half, ptr addrspace(1) %in_b, i64 %tid64
  %vb = load half, ptr addrspace(1) %pb_in, align 2
  %pb_tg = getelementptr inbounds [256 x half], ptr addrspace(3) @tg_b, i64 0, i64 %tid64
  store half %vb, ptr addrspace(3) %pb_tg, align 2
  tail call void @air.wg.barrier(i32 2, i32 1)

  %a00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>)
  %a01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>)
  %a10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>)
  %a11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>)

  %b00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>)
  %b01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>)
  %b10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>)
  %b11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>)

  %m00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b00, <64 x float> zeroinitializer)
  %m00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b10, <64 x float> %m00_0)
  %m01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b01, <64 x float> zeroinitializer)
  %m01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b11, <64 x float> %m01_0)
  %m10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b00, <64 x float> zeroinitializer)
  %m10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b10, <64 x float> %m10_0)
  %m11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b01, <64 x float> zeroinitializer)
  %m11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b11, <64 x float> %m11_0)

  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m00_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>)
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m01_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>)
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m10_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>)
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m11_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>)
  tail call void @air.wg.barrier(i32 2, i32 1)
  %pc_tg = getelementptr inbounds [256 x float], ptr addrspace(3) @tg_c, i64 0, i64 %tid64
  %vc = load float, ptr addrspace(3) %pc_tg, align 4
  %pc_out = getelementptr inbounds float, ptr addrspace(1) %out_c, i64 %tid64
  store float %vc, ptr addrspace(1) %pc_out, align 4
  ret void
}

declare void @air.wg.barrier(i32, i32)
declare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>)
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half>, <64 x half>, <64 x float>)
declare void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float>, ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>)

!air.kernel = !{!10}
!air.version = !{!20}
!air.language_version = !{!21}
!10 = !{ptr @wmma_lds, !11, !12}
!11 = !{}
!12 = !{!13, !14, !15, !16}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"a"}
!14 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"b"}
!15 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}
!16 = !{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 3, i32 2, i32 0}
"#;
        let simd_bc = assemble_ir_to_bitcode(SIMD_WMMA_LL);
        let mut prof = GarnetxV4DeviceProfile::default_radv();
        prof.feature_flags |= device_profile::FEAT_COOPERATIVE_MATRIX;

        let default_opts = GarnetxV4CompileOptions::default();
        let fastpath_opts = GarnetxV4CompileOptions {
            flags: GARNETX_V4_OPT_NATIVE_FASTPATH,
            ..GarnetxV4CompileOptions::default()
        };
        let no_fold_opts = GarnetxV4CompileOptions {
            flags: GARNETX_V4_OPT_NO_FOLD_MATMUL2D,
            ..GarnetxV4CompileOptions::default()
        };

        // Translate helper that retries briefly if a parallel `device_profile::tests` test
        // transiently toggles process-wide `GARNET_NO_SIMD_WMMA=1`.
        let translate_with_wmma_coalesce = |opts: &GarnetxV4CompileOptions| {
            let mut last = translate_stage_ok(&simd_bc, "wmma_lds", &prof, opts);
            for _ in 0..40 {
                if spv_has_opcode(&last.0, 4459) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
                last = translate_stage_ok(&simd_bc, "wmma_lds", &prof, opts);
            }
            last
        };

        // Metal 3 simdgroup_matrix_8x8 goes through generic lowering -> wmma_coalesce.rs.
        let (spv_simd, meta_simd, mj_simd) = translate_with_wmma_coalesce(&default_opts);
        check_spv_header_and_val(&spv_simd);
        assert!(mj_simd.get("wmma").is_none());
        assert!(
            spv_has_opcode(&spv_simd, 4459),
            "expected OpCooperativeMatrixMulAddKHR from wmma_coalesce.rs"
        );

        // NO_FOLD_MATMUL2D only bypasses whole-kernel garnet-wmma-spv, preserving wmma_coalesce.rs.
        let (spv_simd_nf, meta_simd_nf, _) = translate_with_wmma_coalesce(&no_fold_opts);
        assert_eq!(spv_simd_nf, spv_simd);
        assert_eq!(meta_simd_nf, meta_simd);

        // Reserved host option bit GARNETX_V4_OPT_NATIVE_FASTPATH (bit 7) must be a pure no-op
        // on generic lowering, wmma_coalesce, and whole-kernel WMMA fast paths alike.
        let (spv_simd_fp, meta_simd_fp, _) = translate_with_wmma_coalesce(&fastpath_opts);
        assert_eq!(
            spv_simd_fp, spv_simd,
            "bit 7 must not alter simdgroup_matrix SPIR-V bytes"
        );
        assert_eq!(meta_simd_fp, meta_simd);

        let simple_bc = assemble_ir_to_bitcode(&simple_compute_ll("bit7_compute", 7));
        let (spv_c0, meta_c0, _) =
            translate_stage_ok(&simple_bc, "bit7_compute", &prof, &default_opts);
        let (spv_c1, meta_c1, _) =
            translate_stage_ok(&simple_bc, "bit7_compute", &prof, &fastpath_opts);
        check_spv_header_and_val(&spv_c0);
        assert_eq!(
            spv_c1, spv_c0,
            "bit 7 must not alter generic compute SPIR-V bytes"
        );
        assert_eq!(meta_c1, meta_c0);

        let f1_ll = f1_matmul2d_ll(
            "bit7_f1_gemm",
            64,
            64,
            0,
            4,
            "__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32",
            ["half", "half", "float"],
        );
        let f1_bc = assemble_ir_to_bitcode(&f1_ll);
        let (spv_mm0, meta_mm0, _) =
            translate_stage_ok(&f1_bc, "bit7_f1_gemm", &prof, &default_opts);
        let (spv_mm1, meta_mm1, _) =
            translate_stage_ok(&f1_bc, "bit7_f1_gemm", &prof, &fastpath_opts);
        check_spv_header_and_val(&spv_mm0);
        assert_eq!(
            spv_mm1, spv_mm0,
            "bit 7 must not alter WMMA matmul2d SPIR-V bytes"
        );
        assert_eq!(meta_mm1, meta_mm0);
    }

    #[test]
    fn depth_only_and_rasterization_disabled_render_passes() {
        const DEPTH_ONLY_LL: &str = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx14.0.0"

define <4 x float> @vs_depth_only(i32 %vid) local_unnamed_addr {
entry:
  %f = sitofp i32 %vid to float
  %v0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.5, float 1.0>, float %f, i32 0
  ret <4 x float> %v0
}

define void @vs_void_discard(ptr addrspace(1) %out, i32 %vid) local_unnamed_addr {
entry:
  %idx = zext i32 %vid to i64
  %p = getelementptr inbounds float, ptr addrspace(1) %out, i64 %idx
  store float 1.0, ptr addrspace(1) %p, align 4
  ret void
}

define <4 x float> @fs_dummy() local_unnamed_addr {
entry:
  ret <4 x float> <float 1.0, float 0.0, float 0.0, float 1.0>
}

!air.vertex = !{!1, !2}
!air.fragment = !{!3}
!air.version = !{!20}
!air.language_version = !{!21}
!1 = !{ptr @vs_depth_only, !10, !11}
!10 = !{!12}
!12 = !{!"air.position", !"air.arg_type_name", !"float4"}
!11 = !{!13}
!13 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint"}
!2 = !{ptr @vs_void_discard, !14, !15}
!14 = !{}
!15 = !{!16, !17}
!16 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float"}
!17 = !{i32 1, !"air.vertex_id", !"air.arg_type_name", !"uint"}
!3 = !{ptr @fs_dummy, !18, !14}
!18 = !{!19}
!19 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!20 = !{i32 2, i32 6, i32 0}
!21 = !{!"Metal", i32 3, i32 1, i32 0}
"#;
        let bc = assemble_ir_to_bitcode(DEPTH_ONLY_LL);
        let prof = GarnetxV4DeviceProfile::default_radv();

        // 1. Depth-only pass: fragmentFunction == nil with rasterizationEnabled == YES (flags == 0).
        let depth_opts = GarnetxV4CompileOptions {
            depth_format: 252, // MTLPixelFormatDepth32Float
            ..GarnetxV4CompileOptions::default()
        };
        let (mut vspv, mut vlen) = (ptr::null_mut(), 0usize);
        let (mut meta, mut mlen) = (ptr::null_mut(), 0usize);
        let mut err = [0i8; 512];
        let rc = garnetx_v4_translate_render(
            bc.as_ptr(),
            bc.len(),
            b"vs_depth_only".as_ptr(),
            13,
            ptr::null(),
            0,
            ptr::null(),
            0,
            &prof,
            &depth_opts,
            &mut vspv,
            &mut vlen,
            ptr::null_mut(),
            ptr::null_mut(),
            &mut meta,
            &mut mlen,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc,
            GARNETX_RC_OK,
            "depth-only render pass failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        let vbytes = unsafe { slice::from_raw_parts(vspv, vlen) };
        check_spv_header_and_val(vbytes);
        let words: Vec<u32> = vbytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let mut has_position_builtin = false;
        let mut idx = 5usize;
        while idx < words.len() {
            let hdr = words[idx];
            let wc = (hdr >> 16) as usize;
            let op = (hdr & 0xFFFF) as u16;
            assert!(wc >= 1 && idx + wc <= words.len());
            if (op == 71 && wc >= 4 && words[idx + 2] == 11 && words[idx + 3] == 0)
                || (op == 72 && wc >= 5 && words[idx + 3] == 11 && words[idx + 4] == 0)
            {
                has_position_builtin = true;
            }
            idx += wc;
        }
        assert!(
            has_position_builtin,
            "depth-only vertex SPIR-V must emit BuiltIn Position"
        );
        let mj: serde_json::Value =
            serde_json::from_slice(unsafe { slice::from_raw_parts(meta, mlen) })
                .expect("valid render meta JSON");
        assert_eq!(
            mj["graphics"]["rasterizer_discard"],
            serde_json::Value::Bool(false),
            "depth-only pass without OPT_RASTERIZATION_DISABLED must keep rasterization enabled"
        );
        garnetx_free(vspv, vlen);
        garnetx_free(meta, mlen);

        // 2. Positioned vertex with OPT_RASTERIZATION_DISABLED sets rasterizer_discard = true.
        let discard_opts = GarnetxV4CompileOptions {
            flags: GARNETX_V4_OPT_RASTERIZATION_DISABLED,
            ..GarnetxV4CompileOptions::default()
        };
        let (mut vspv2, mut vlen2) = (ptr::null_mut(), 0usize);
        let (mut meta2, mut mlen2) = (ptr::null_mut(), 0usize);
        let rc2 = garnetx_v4_translate_render(
            bc.as_ptr(),
            bc.len(),
            b"vs_depth_only".as_ptr(),
            13,
            ptr::null(),
            0,
            ptr::null(),
            0,
            &prof,
            &discard_opts,
            &mut vspv2,
            &mut vlen2,
            ptr::null_mut(),
            ptr::null_mut(),
            &mut meta2,
            &mut mlen2,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc2, GARNETX_RC_OK);
        check_spv_header_and_val(unsafe { slice::from_raw_parts(vspv2, vlen2) });
        let mj2: serde_json::Value =
            serde_json::from_slice(unsafe { slice::from_raw_parts(meta2, mlen2) })
                .expect("valid render meta JSON");
        assert_eq!(
            mj2["graphics"]["rasterizer_discard"],
            serde_json::Value::Bool(true),
            "OPT_RASTERIZATION_DISABLED must set rasterizer_discard = true"
        );
        garnetx_free(vspv2, vlen2);
        garnetx_free(meta2, mlen2);

        // 3. Void-returning vertex is refused when rasterization is enabled, accepted when disabled.
        let (mut vspv3, mut vlen3) = (ptr::null_mut(), 0usize);
        let (mut meta3, mut mlen3) = (ptr::null_mut(), 0usize);
        let rc_void_rast = garnetx_v4_translate_render(
            bc.as_ptr(),
            bc.len(),
            b"vs_void_discard".as_ptr(),
            15,
            ptr::null(),
            0,
            ptr::null(),
            0,
            &prof,
            &GarnetxV4CompileOptions::default(),
            &mut vspv3,
            &mut vlen3,
            ptr::null_mut(),
            ptr::null_mut(),
            &mut meta3,
            &mut mlen3,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc_void_rast, GARNETX_RC_REFUSED,
            "void vertex shader must be refused when rasterization is enabled"
        );

        let rc_void_off = garnetx_v4_translate_render(
            bc.as_ptr(),
            bc.len(),
            b"vs_void_discard".as_ptr(),
            15,
            ptr::null(),
            0,
            ptr::null(),
            0,
            &prof,
            &discard_opts,
            &mut vspv3,
            &mut vlen3,
            ptr::null_mut(),
            ptr::null_mut(),
            &mut meta3,
            &mut mlen3,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc_void_off,
            GARNETX_RC_OK,
            "void vertex with OPT_RASTERIZATION_DISABLED failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        check_spv_header_and_val(unsafe { slice::from_raw_parts(vspv3, vlen3) });
        let mj3: serde_json::Value =
            serde_json::from_slice(unsafe { slice::from_raw_parts(meta3, mlen3) })
                .expect("valid render meta JSON");
        assert_eq!(
            mj3["graphics"]["rasterizer_discard"],
            serde_json::Value::Bool(true)
        );
        garnetx_free(vspv3, vlen3);
        garnetx_free(meta3, mlen3);

        // 4. Fragment stage passed alongside OPT_RASTERIZATION_DISABLED is discarded cleanly.
        let (mut vspv4, mut vlen4) = (ptr::null_mut(), 0usize);
        let (mut fspv4, mut flen4) = (ptr::null_mut(), 0usize);
        let (mut meta4, mut mlen4) = (ptr::null_mut(), 0usize);
        let rc4 = garnetx_v4_translate_render(
            bc.as_ptr(),
            bc.len(),
            b"vs_depth_only".as_ptr(),
            13,
            bc.as_ptr(),
            bc.len(),
            b"fs_dummy".as_ptr(),
            8,
            &prof,
            &discard_opts,
            &mut vspv4,
            &mut vlen4,
            &mut fspv4,
            &mut flen4,
            &mut meta4,
            &mut mlen4,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc4, GARNETX_RC_OK);
        assert!(fspv4.is_null() && flen4 == 0);
        check_spv_header_and_val(unsafe { slice::from_raw_parts(vspv4, vlen4) });
        let mj4: serde_json::Value =
            serde_json::from_slice(unsafe { slice::from_raw_parts(meta4, mlen4) })
                .expect("valid render meta JSON");
        assert_eq!(
            mj4["graphics"]["rasterizer_discard"],
            serde_json::Value::Bool(true)
        );
        garnetx_free(vspv4, vlen4);
        garnetx_free(meta4, mlen4);
    }

    #[test]
    fn opt_partial_threadgroups_lowers_oblivious_and_observing_kernels() {
        const PARTIAL_LL: &str = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@tg = internal addrspace(3) global [64 x i32] undef, align 4

define void @k_oblivious(ptr addrspace(1) %out, i32 %pos) local_unnamed_addr {
entry:
  %idx = zext i32 %pos to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %idx
  store i32 %pos, ptr addrspace(1) %p, align 4
  ret void
}

define void @k_observing(ptr addrspace(1) %out, i32 %pos, i32 %t, i32 %n) local_unnamed_addr {
entry:
  %tz = zext i32 %t to i64
  %pa = getelementptr inbounds [64 x i32], ptr addrspace(3) @tg, i64 0, i64 %tz
  store i32 %t, ptr addrspace(3) %pa, align 4
  tail call void @air.wg.barrier(i32 2, i32 1) #0
  %t1 = add i32 %t, 1
  %u = urem i32 %t1, %n
  %uz = zext i32 %u to i64
  %pu = getelementptr inbounds [64 x i32], ptr addrspace(3) @tg, i64 0, i64 %uz
  %got = load i32, ptr addrspace(3) %pu, align 4
  %pz = zext i32 %pos to i64
  %po = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %pz
  store i32 %got, ptr addrspace(1) %po, align 4
  ret void
}

declare void @air.wg.barrier(i32, i32) #0
attributes #0 = { convergent mustprogress nounwind willreturn }

!air.kernel = !{!0, !1}
!air.version = !{!20}
!air.language_version = !{!21}
!0 = !{ptr @k_oblivious, !10, !11}
!1 = !{ptr @k_observing, !10, !12}
!10 = !{}
!11 = !{!100, !101}
!12 = !{!100, !101, !102, !103}
!100 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!101 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"pos"}
!102 = !{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!103 = !{i32 3, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"n"}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
        let bc = assemble_ir_to_bitcode(PARTIAL_LL);
        let prof = GarnetxV4DeviceProfile::default_radv();
        let plain_opts = GarnetxV4CompileOptions::default();
        let partial_opts = GarnetxV4CompileOptions {
            flags: GARNETX_V4_OPT_PARTIAL_THREADGROUPS,
            ..GarnetxV4CompileOptions::default()
        };

        let translate =
            |entry: &[u8], opts: &GarnetxV4CompileOptions| -> (Vec<u8>, serde_json::Value) {
                let (mut spv, mut slen) = (ptr::null_mut(), 0usize);
                let (mut meta, mut mlen) = (ptr::null_mut(), 0usize);
                let mut err = [0i8; 512];
                let rc = garnetx_v4_translate_stage(
                    bc.as_ptr(),
                    bc.len(),
                    entry.as_ptr(),
                    entry.len(),
                    ptr::null(),
                    0,
                    &prof,
                    opts,
                    &mut spv,
                    &mut slen,
                    &mut meta,
                    &mut mlen,
                    err.as_mut_ptr(),
                    err.len(),
                );
                assert_eq!(
                    rc,
                    GARNETX_RC_OK,
                    "translate_stage({}) failed: {}",
                    String::from_utf8_lossy(entry),
                    unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
                );
                let spv_bytes = unsafe { slice::from_raw_parts(spv, slen) }.to_vec();
                let meta_bytes = unsafe { slice::from_raw_parts(meta, mlen) }.to_vec();
                garnetx_free(spv, slen);
                garnetx_free(meta, mlen);
                check_spv_header_and_val(&spv_bytes);
                let mj: serde_json::Value =
                    serde_json::from_slice(&meta_bytes).expect("valid meta JSON");
                (spv_bytes, mj)
            };

        // 1. Plain (flag OFF) must leave partial_threadgroups and grid_tiles disabled.
        let (obl_plain_spv, obl_plain_meta) = translate(b"k_oblivious", &plain_opts);
        assert_eq!(obl_plain_meta["bind_plan"]["uses_partial_threadgroups"], 0);
        assert_eq!(obl_plain_meta["bind_plan"]["uses_grid_tiles"], 0);

        let (obs_plain_spv, obs_plain_meta) = translate(b"k_observing", &plain_opts);
        assert_eq!(obs_plain_meta["bind_plan"]["uses_partial_threadgroups"], 0);
        assert_eq!(obs_plain_meta["bind_plan"]["uses_grid_tiles"], 0);

        // 2. Flag ON on partition-oblivious kernel -> PartialThreadgroups + GridTiles + DispatchRegion push field.
        let (obl_ptg_spv, obl_ptg_meta) = translate(b"k_oblivious", &partial_opts);
        assert_ne!(obl_plain_spv, obl_ptg_spv);
        assert_eq!(obl_ptg_meta["bind_plan"]["uses_partial_threadgroups"], 1);
        assert_eq!(obl_ptg_meta["bind_plan"]["uses_grid_tiles"], 1);
        assert!(obl_ptg_meta["bind_plan"]["stages"][0]["push"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["kind"] == 7)); // RDNA4X_V4_PF_DISPATCH_REGION

        // 3. Flag ON on partition-observing kernel -> PartialThreadgroups (no GridTiles) + DispatchRegion push field.
        let (obs_ptg_spv, obs_ptg_meta) = translate(b"k_observing", &partial_opts);
        assert_ne!(obs_plain_spv, obs_ptg_spv);
        assert_eq!(obs_ptg_meta["bind_plan"]["uses_partial_threadgroups"], 1);
        assert_eq!(obs_ptg_meta["bind_plan"]["uses_grid_tiles"], 0);
        assert!(obs_ptg_meta["bind_plan"]["stages"][0]["push"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["kind"] == 7));
    }

    #[test]
    fn translate_atomic_float32_add_enables_radv_features_and_validates_spirv() {
        let ll = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @k_f32_add(ptr addrspace(1) %out, i32 %gid) {
entry:
  %p = getelementptr inbounds float, ptr addrspace(1) %out, i32 %gid
  %old = call float @air.atomic.global.add.f32(ptr addrspace(1) %p, float 1.0, i32 0, i32 0, i32 2, i1 true)
  %p1 = getelementptr inbounds float, ptr addrspace(1) %out, i64 1
  store float %old, ptr addrspace(1) %p1, align 4
  ret void
}

declare float @air.atomic.global.add.f32(ptr addrspace(1), float, i32, i32, i32, i1)

!air.kernel = !{!0}
!0 = !{ptr @k_f32_add, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 3, i32 1, i32 0}
"#;
        let bc = assemble_ir_to_bitcode(ll);

        let translate_with = |prof: &GarnetxV4DeviceProfile| -> Vec<u8> {
            let mut spv: *mut u8 = ptr::null_mut();
            let mut slen = 0usize;
            let mut meta: *mut u8 = ptr::null_mut();
            let mut mlen = 0usize;
            let mut err = [0 as c_char; 512];
            let rc = garnetx_v4_translate_stage(
                bc.as_ptr(),
                bc.len(),
                b"k_f32_add".as_ptr(),
                9,
                ptr::null(),
                0,
                prof,
                ptr::null(),
                &mut spv,
                &mut slen,
                &mut meta,
                &mut mlen,
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(
                rc,
                GARNETX_RC_OK,
                "{}",
                unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
            );
            let spv_bytes = unsafe { slice::from_raw_parts(spv, slen) }.to_vec();
            garnetx_free(spv, slen);
            garnetx_free(meta, mlen);
            check_spv_header_and_val(&spv_bytes);
            spv_bytes
        };

        let base_prof = GarnetxV4DeviceProfile::default_radv();
        let mut float32_prof = base_prof;
        float32_prof.feature_flags |= device_profile::FEAT_ATOMIC_FLOAT32;

        let (dev, ex) = device_profile::build_device(&float32_prof).expect("atomic float32 device");
        assert!(dev
            .profile()
            .enabled()
            .features
            .contains(&metal2vulkan::device::VkFeature::ShaderBufferFloat32AtomicAdd));
        let (base_dev, base_ex) = device_profile::build_device(&base_prof).expect("base device");
        assert_ne!(
            device_profile::profile_fingerprint_bytes(&dev, ex),
            device_profile::profile_fingerprint_bytes(&base_dev, base_ex)
        );
        let _spv = translate_with(&float32_prof);
    }
}
