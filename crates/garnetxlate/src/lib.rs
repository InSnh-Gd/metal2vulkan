// SPDX-License-Identifier: LGPL-3.0-or-later
//! C ABI v4 dynamic translator facade over `metal2vulkan` v0.2.0.

mod air_inspect;
pub mod device_profile;
mod metadata;
pub mod rt_pipeline;

use std::ffi::{c_char, c_int};
use std::mem::size_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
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
    CompareFunction, PixelFormat, SamplerAddressMode, SamplerBorderColor, SamplerMinMagFilter,
    SamplerMipFilter, SamplerReductionMode, TextureSwizzle, TextureSwizzleChannels, VertexFormat,
    VertexStepFunction,
};
use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, ComputePipelineDescriptor, DynamicLibraries, EntryDescriptor,
    EntryRef, FunctionDescriptor, LinkedFunction, LinkedFunctions, LinkedSource, LoweringInputs,
    RenderPipelineDescriptor, StageSource, VertexAttributeDescriptor,
    VertexBufferLayoutDescriptor, VertexDescriptor,
};
use metal2vulkan::{vk, Budget};

pub use device_profile::{GarnetxV4DeviceProfile, GARNETX_ABI_VERSION};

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

pub const GARNETX_V4_MAX_VERTEX_LAYOUTS: u32 = 31;
pub const GARNETX_V4_MAX_VERTEX_ATTRIBUTES: u32 = 31;
pub const GARNETX_V4_STRIDE_DYNAMIC: u32 = u32::MAX;

const MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_LINKED_MODULES: usize = 128;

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
            timeout_ms: 20_000,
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
            20_000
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

fn alloc_out_buffer(data: Vec<u8>, out_ptr: *mut *mut u8, out_len: *mut usize) {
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

fn ffi_guard(err: *mut c_char, err_len: usize, f: impl FnOnce() -> Result<(), (i32, String)>) -> i32 {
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

fn read_bytes<'a>(ptr: *const u8, len: usize, label: &str) -> Result<&'a [u8], (i32, String)> {
    if ptr.is_null() || len == 0 || len > MAX_INPUT_BYTES {
        return Err((
            GARNETX_RC_BAD_ARGS,
            format!("{label}: invalid buffer pointer or length {len}"),
        ));
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

fn read_opt_utf8<'a>(ptr: *const u8, len: usize, label: &str) -> Result<Option<&'a str>, (i32, String)> {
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
) -> Result<(Device, device_profile::GarnetProfileExtras, GarnetxV4DeviceProfile), (i32, String)> {
    let p = if profile.is_null() {
        GarnetxV4DeviceProfile::default_radv()
    } else {
        unsafe { *profile }
    };
    let (device, extras) = device_profile::build_device(&p).map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
    Ok((device, extras, p))
}

fn read_vertex_descriptor(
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
                        format!("unknown MTLVertexStepFunction raw value {}", l.step_function),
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

fn read_options(opts: *const GarnetxV4CompileOptions) -> Result<GarnetxV4CompileOptions, (i32, String)> {
    let o = if opts.is_null() {
        GarnetxV4CompileOptions::default()
    } else {
        let o = unsafe { *opts };
        o.validate().map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
        o
    };
    Ok(o)
}

fn pixel_format_from_raw(raw: u32) -> Result<PixelFormat, (i32, String)> {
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

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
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
        let json = serde_json::to_vec(&inspection).map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
        alloc_out_buffer(json, out_json, out_json_len);
        Ok(())
    })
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

        let inspection =
            air_inspect::inspect_air_bytes(air_bytes).map_err(|e| (GARNETX_RC_REFUSED, e))?;
        let library =
            Library::parse(air_bytes).map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
        let func = select_function(&library, name)?;
        let func_name = func.info().name.to_owned();
        let stage = func.info().stage;

        let linked_slice = if nlinked > 0 {
            unsafe { slice::from_raw_parts(linked, nlinked) }
        } else {
            &[]
        };

        let standalone_forced = (options.flags & GARNETX_V4_OPT_STANDALONE_STAGE) != 0;
        let wide_buffers = (options.flags & GARNETX_V4_OPT_WIDE_BUFFERS) != 0;
        let rt_curves = (options.flags & GARNETX_V4_OPT_RT_CURVES) != 0
            && inspection.capabilities.uses_ray_query;
        let rt_motion = (options.flags & GARNETX_V4_OPT_RT_MOTION) != 0
            && inspection.capabilities.uses_ray_query;
        let rt_ift = (options.flags & GARNETX_V4_OPT_RT_IFT) != 0
            && inspection.capabilities.uses_ray_query;
        let custom_inputs = wide_buffers || rt_curves || rt_motion || rt_ift;
        if stage == FunctionStage::Kernel && !standalone_forced {
            let mut desc = if !linked_slice.is_empty() {
                if !custom_inputs {
                    if let Some((lf, dlibs)) = populate_linked_library(linked_slice)? {
                        let mut fdesc = FunctionDescriptor::new(func);
                        fdesc.linked = lf;
                        fdesc.libraries = dlibs;
                        ComputePipelineDescriptor::new(StageSource::Function(fdesc))
                    } else {
                        let constants = FunctionConstantValues::defaults();
                        let mut entry_desc =
                            EntryDescriptor::new(air_bytes, EntryRef::Name(&func_name));
                        let linked_bufs = expand_linked_sources(linked_slice)?;
                        for (sym, lbytes) in &linked_bufs {
                            entry_desc
                                .linked
                                .push(LinkedSource::new(sym.as_str(), lbytes, &constants));
                        }
                        let mut inputs = LoweringInputs::new();
                        if (options.flags & GARNETX_V4_OPT_OPENCL_MODE) != 0 {
                            inputs.open_cl_mode = true;
                        }
                        let (compiled_res, _) =
                            device.profile().compile_entry(&entry_desc, &inputs, &budget);
                        let compiled =
                            compiled_res.map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
                        ComputePipelineDescriptor::new(StageSource::Compiled(compiled))
                    }
                } else {
                    let constants = FunctionConstantValues::defaults();
                    let mut entry_desc =
                        EntryDescriptor::new(air_bytes, EntryRef::Name(&func_name));
                    let linked_bufs = expand_linked_sources(linked_slice)?;
                    for (sym, lbytes) in &linked_bufs {
                        entry_desc
                            .linked
                            .push(LinkedSource::new(sym.as_str(), lbytes, &constants));
                    }
                    let mut inputs = LoweringInputs::new();
                    if (options.flags & GARNETX_V4_OPT_OPENCL_MODE) != 0 {
                        inputs.open_cl_mode = true;
                    }
                    inputs.rt_curves = rt_curves;
                    inputs.rt_motion = rt_motion;
                    inputs.rt_ift = rt_ift;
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
                        device.profile().compile_entry(&entry_desc, &inputs, &budget);
                    let compiled =
                        compiled_res.map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
                    ComputePipelineDescriptor::new(StageSource::Compiled(compiled))
                }
            } else if custom_inputs {
                let entry_desc = EntryDescriptor::new(air_bytes, EntryRef::Name(&func_name));
                let mut inputs = LoweringInputs::new();
                if (options.flags & GARNETX_V4_OPT_OPENCL_MODE) != 0 {
                    inputs.open_cl_mode = true;
                }
                inputs.rt_curves = rt_curves;
                inputs.rt_motion = rt_motion;
                inputs.rt_ift = rt_ift;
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
                    device.profile().compile_entry(&entry_desc, &inputs, &budget);
                let compiled = compiled_res.map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
                ComputePipelineDescriptor::new(StageSource::Compiled(compiled))
            } else {
                ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(func)))
            };
            if (options.flags & GARNETX_V4_OPT_OPENCL_MODE) != 0 {
                desc.open_cl_mode_enabled = true;
            }
            let pipeline = device
                .compile_compute_pipeline(&desc, &budget)
                .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
            let spv = pipeline.stage.spirv_bytes();
            let meta = metadata::serialize_compute_meta(
                &device,
                &raw_profile,
                &pipeline,
                &inspection.capabilities,
                device_ml_rt,
            )
            .map_err(|e| (GARNETX_RC_REFUSED, e))?;
            alloc_out_buffer(spv, out_spv, out_spv_len);
            alloc_out_buffer(meta, out_meta, out_meta_len);
            return Ok(());
        }

        // Standalone single-stage compilation (vertex / fragment / forced-standalone kernel).
        let constants = FunctionConstantValues::defaults();
        let mut entry_desc = EntryDescriptor::new(air_bytes, EntryRef::Name(&func_name));
        let linked_bufs = expand_linked_sources(linked_slice)?;
        for (sym, lbytes) in &linked_bufs {
            entry_desc
                .linked
                .push(LinkedSource::new(sym.as_str(), lbytes, &constants));
        }
        let mut inputs = LoweringInputs::new();
        if (options.flags & GARNETX_V4_OPT_OPENCL_MODE) != 0 {
            inputs.open_cl_mode = true;
        }
        inputs.rt_curves = rt_curves;
        inputs.rt_motion = rt_motion;
        inputs.rt_ift = rt_ift;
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
        let (compiled_res, _report) = dev_profile.compile_entry(&entry_desc, &inputs, &budget);
        let compiled = compiled_res.map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
        let standalone = dev_profile
            .link_standalone(&compiled)
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
        let spv = words_to_bytes(&standalone.words);
        let meta = metadata::serialize_standalone_meta(
            &device,
            &compiled,
            &standalone.layout,
            &func_name,
            spv.len(),
            &inspection.capabilities,
            device_ml_rt,
        )
        .map_err(|e| (GARNETX_RC_REFUSED, e))?;
        alloc_out_buffer(spv, out_spv, out_spv_len);
        alloc_out_buffer(meta, out_meta, out_meta_len);
        Ok(())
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

        let matched = garnet_wmma_spv::air_match::match_air_bytes(air_bytes, name)
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;

        check_matmul2d_profile(&prof, Some(matched.spec.ty))?;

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
        if prof.max_compute_shared_memory_size > 0
            && lds_alloc > prof.max_compute_shared_memory_size
        {
            return Err((
                GARNETX_RC_REFUSED,
                format!(
                    "shared memory {lds_alloc} B exceeds max_compute_shared_memory_size {} B",
                    prof.max_compute_shared_memory_size
                ),
            ));
        }

        let emitted = garnet_wmma_spv::emit(&matched.spec)
            .map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
        let spv = emitted.to_bytes();
        let meta = metadata::serialize_wmma_meta(&matched.spec, &emitted, &prof)
            .map_err(|e| (GARNETX_RC_REFUSED, e))?;

        alloc_out_buffer(spv, out_spv, out_spv_len);
        alloc_out_buffer(meta, out_meta, out_meta_len);
        Ok(())
    })
}

fn populate_linked_library(
    linked_slice: &[GarnetxV4LinkedModule],
) -> Result<Option<(LinkedFunctions, DynamicLibraries)>, (i32, String)> {
    let mut lf = LinkedFunctions::new();
    let mut dlibs = DynamicLibraries::new();
    let mut seen_fns = std::collections::BTreeSet::new();
    for (i, lm) in linked_slice.iter().enumerate() {
        let sym = read_opt_utf8(lm.symbol, lm.symbol_len, "linked.symbol")?
            .ok_or_else(|| (GARNETX_RC_BAD_ARGS, format!("linked[{i}] missing symbol")))?;
        let lbytes = read_bytes(lm.air, lm.air_len, "linked.air")?;
        let Ok(llib) = Library::parse(lbytes) else {
            return Ok(None);
        };
        if let Ok(lfn) = llib.function(sym) {
            if seen_fns.insert(sym.to_owned()) {
                lf.functions.push(LinkedFunction::new(lfn));
            }
            continue;
        }
        if let Some(stripped) = sym.strip_prefix("binfn:") {
            if let Ok(lfn) = llib.function(stripped) {
                if seen_fns.insert(stripped.to_owned()) {
                    lf.functions.push(LinkedFunction::new(lfn));
                }
                continue;
            }
        }
        let mut matched = false;
        if let Ok(d) = DynamicLibrary::loaded(llib.clone()) {
            dlibs.preloaded.push(d);
            matched = true;
        }
        for (idx, info) in llib.functions().enumerate() {
            if matches!(
                info.stage,
                FunctionStage::Visible | FunctionStage::Exported
            ) {
                if seen_fns.insert(info.name.to_owned()) {
                    if let Ok(lfn) = llib.function_at(idx as u32) {
                        lf.functions.push(LinkedFunction::new(lfn));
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

fn expand_linked_sources<'a>(
    linked_slice: &'a [GarnetxV4LinkedModule],
) -> Result<Vec<(String, &'a [u8])>, (i32, String)> {
    use metal2vulkan_air::container::{self, FunctionStage as AirStage};

    let mut out = Vec::with_capacity(linked_slice.len());
    let mut seen = std::collections::BTreeSet::new();
    for (i, lm) in linked_slice.iter().enumerate() {
        let sym = read_opt_utf8(lm.symbol, lm.symbol_len, "linked.symbol")?
            .ok_or_else(|| (GARNETX_RC_BAD_ARGS, format!("linked[{i}] missing symbol")))?;
        let lbytes = read_bytes(lm.air, lm.air_len, "linked.air")?;
        let mut added = false;
        match container::parse(lbytes) {
            Ok(container::Library::Metallib(mtlb)) => {
                if let Some(f) = mtlb.functions.iter().find(|f| f.name == sym) {
                    if seen.insert(sym.to_owned()) {
                        out.push((sym.to_owned(), f.bitcode));
                    }
                    added = true;
                } else if let Some(stripped) = sym.strip_prefix("binfn:") {
                    if let Some(f) = mtlb.functions.iter().find(|f| f.name == stripped) {
                        if seen.insert(stripped.to_owned()) {
                            out.push((stripped.to_owned(), f.bitcode));
                        }
                        added = true;
                    }
                } else {
                    for f in &mtlb.functions {
                        if matches!(f.stage, AirStage::Visible | AirStage::Exported) {
                            if seen.insert(f.name.to_owned()) {
                                out.push((f.name.to_owned(), f.bitcode));
                            }
                            added = true;
                        }
                    }
                }
            }
            Ok(container::Library::Module(_)) => {
                if let Ok(llib) = Library::parse(lbytes) {
                    if llib.function(sym).is_ok() {
                        if seen.insert(sym.to_owned()) {
                            out.push((sym.to_owned(), lbytes));
                        }
                        added = true;
                    } else if let Some(stripped) = sym.strip_prefix("binfn:") {
                        if llib.function(stripped).is_ok() {
                            if seen.insert(stripped.to_owned()) {
                                out.push((stripped.to_owned(), lbytes));
                            }
                            added = true;
                        }
                    } else {
                        for info in llib.functions() {
                            if matches!(
                                info.stage,
                                FunctionStage::Visible | FunctionStage::Exported
                            ) {
                                if seen.insert(info.name.to_owned()) {
                                    out.push((info.name.to_owned(), lbytes));
                                }
                                added = true;
                            }
                        }
                    }
                }
            }
            Err(_) => {}
        }
        if !added && seen.insert(sym.to_owned()) {
            out.push((sym.to_owned(), lbytes));
        }
    }
    Ok(out)
}

fn build_render_stage_source(
    air_bytes: &[u8],
    func: Function,
    linked_slice: &[GarnetxV4LinkedModule],
    device: &Device,
    budget: &Budget,
) -> Result<StageSource, (i32, String)> {
    if linked_slice.is_empty() {
        return Ok(StageSource::Function(FunctionDescriptor::new(func)));
    }
    if let Some((lf, dlibs)) = populate_linked_library(linked_slice)? {
        let mut fdesc = FunctionDescriptor::new(func);
        fdesc.linked = lf;
        fdesc.libraries = dlibs;
        return Ok(StageSource::Function(fdesc));
    }
    let func_name = func.info().name.to_owned();
    let constants = FunctionConstantValues::defaults();
    let mut entry_desc = EntryDescriptor::new(air_bytes, EntryRef::Name(&func_name));
    let linked_bufs = expand_linked_sources(linked_slice)?;
    for (sym, lbytes) in &linked_bufs {
        entry_desc
            .linked
            .push(LinkedSource::new(sym.as_str(), lbytes, &constants));
    }
    let inputs = LoweringInputs::new();
    let (compiled_res, _) = device.profile().compile_entry(&entry_desc, &inputs, budget);
    let compiled = compiled_res.map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
    Ok(StageSource::Compiled(compiled))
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

    let mut caps = air_inspect::inspect_air_bytes(vbytes)
        .map_err(|e| (GARNETX_RC_REFUSED, e))?
        .capabilities;
    let vlib = Library::parse(vbytes).map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
    let vfn = select_function(&vlib, vname)?;
    let vsrc = build_render_stage_source(vbytes, vfn, vlinked_slice, &device, &budget)?;
    let mut desc = RenderPipelineDescriptor::new(vsrc);
    if let Some(vd) = vertex_desc {
        desc.vertex_descriptor = Some(vd);
    }

    let has_frag = !frag_air.is_null() && frag_air_len > 0;
    if has_frag {
        if out_frag_spv.is_null() || out_frag_spv_len.is_null() {
            return Err((
                GARNETX_RC_BAD_ARGS,
                "frag_air provided without out_frag_spv outputs".to_owned(),
            ));
        }
        let fbytes = read_bytes(frag_air, frag_air_len, "frag_air")?;
        let fname = read_opt_utf8(frag_name, frag_name_len, "frag_name")?;
        let flinked_slice = if nfrag_linked > 0 {
            unsafe { slice::from_raw_parts(frag_linked, nfrag_linked) }
        } else {
            &[]
        };
        let fcaps = air_inspect::inspect_air_bytes(fbytes)
            .map_err(|e| (GARNETX_RC_REFUSED, e))?
            .capabilities;
        caps.uses_ray_query |= fcaps.uses_ray_query;
        caps.uses_multi_level_rt |= fcaps.uses_multi_level_rt;
        caps.max_rt_levels = caps.max_rt_levels.max(fcaps.max_rt_levels);
        caps.uses_curves |= fcaps.uses_curves;
        caps.uses_motion |= fcaps.uses_motion;
        let flib = Library::parse(fbytes).map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
        let ffn = select_function(&flib, fname)?;
        let fsrc = build_render_stage_source(fbytes, ffn, flinked_slice, &device, &budget)?;
        desc.fragment = Some(fsrc);
    } else {
        desc.rasterization_enabled = false;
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
        .compile_render_pipeline(&desc, &budget)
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

    let meta =
        metadata::serialize_render_meta(&device, &raw_profile, &pipeline, &caps, device_ml_rt)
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
            return Err((GARNETX_RC_BAD_ARGS, "invalid specialization array".to_owned()));
        }
        let bytes = read_bytes(spv, spv_len, "spv")?;
        if bytes.len() < 20 || (bytes.len() & 3) != 0 {
            return Err((
                GARNETX_RC_BAD_ARGS,
                format!("SPIR-V byte length {} is invalid", bytes.len()),
            ));
        }
        let mut words = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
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
            TextureSwizzle::ALL.iter().copied().find(|s| s.as_raw() == raw)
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
        let (Some(min_f), Some(mag_f), Some(mip_f), Some(sa), Some(ta), Some(ra), Some(bc), Some(cf), Some(rm)) = (
            find_filter(min_filter),
            find_filter(mag_filter),
            SamplerMipFilter::ALL.iter().copied().find(|v| v.as_raw() == mip_filter),
            find_addr(s_addr),
            find_addr(t_addr),
            find_addr(r_addr),
            SamplerBorderColor::ALL.iter().copied().find(|v| v.as_raw() == border_color),
            CompareFunction::ALL.iter().copied().find(|v| v.as_raw() == compare_func),
            SamplerReductionMode::ALL.iter().copied().find(|v| v.as_raw() == reduction_mode),
        ) else {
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
        let budget = Budget::with_deadline(Instant::now().checked_add(Duration::from_millis(20_000)));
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
            child.stdin.as_mut().unwrap().write_all(ll.as_bytes()).unwrap();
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
        child.stdin.as_mut().unwrap().write_all(ll.as_bytes()).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "clang IR bitcode emit failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    }

    fn check_spv_header_and_val(spv: &[u8]) {
        assert!(spv.len() >= 20 && (spv.len() & 3) == 0);
        let magic = u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]);
        let version = u32::from_le_bytes([spv[4], spv[5], spv[6], spv[7]]);
        assert_eq!(magic, garnet_wmma_spv::spirv::SPIRV_MAGIC);
        assert_eq!(version, garnet_wmma_spv::spirv::SPIRV_VERSION_1_5);

        use std::io::Write;
        use std::process::{Command, Stdio};
        if let Ok(mut child) = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            child.stdin.as_mut().unwrap().write_all(spv).unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "spirv-val failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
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
            garnetx_v4_profile_fingerprint(&base, fp_base.as_mut_ptr(), err.as_mut_ptr(), err.len()),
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
        assert_eq!(mj["wmma"]["tier"], "B");
        assert_eq!(mj["wmma"]["tile"], serde_json::json!([64, 64, 32]));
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
        assert_eq!(mj_fp8["wmma"]["tier"], "B");
        assert_eq!(mj_fp8["wmma"]["tile"], serde_json::json!([32, 32, 64]));
        garnetx_free(spv, spv_len);
        garnetx_free(meta, meta_len);
    }

    #[test]
    fn format_word_ffi_exports_match_metal2vulkan_format_helpers() {
        let pack_swz = |r: TextureSwizzle,
                        g: TextureSwizzle,
                        b: TextureSwizzle,
                        a: TextureSwizzle|
         -> u32 {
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
        assert_eq!(garnetx_v4_bicubic_texels(0, identity), BICUBIC_TEXELS_UNBOUND);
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
            assert_eq!(garnetx_v4_int_channels(pf.as_raw()), 0, "{pf:?} int_channels");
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
            assert_eq!(garnetx_v4_bicubic_texels(pf.as_raw(), identity), 0, "{pf:?} bicubic");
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
        assert_eq!(
            rc,
            GARNETX_RC_OK,
            "f32 cmpxchg.weak failed: {}",
            unsafe { std::ffi::CStr::from_ptr(err.as_ptr()).to_string_lossy() }
        );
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
            assert_eq!(mj["wmma"]["version"], garnet_wmma_spv::WMMA_VERSION, "{entry}");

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
                assert_eq!(b["descriptor"]["binding"], i as u64, "{entry} bindings[{i}]");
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
        let mut opts = GarnetxV4CompileOptions::default();
        opts.raster_samples = 4;
        opts.color_format_count = 1;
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
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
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
            assert!(wc >= 1 && idx + wc <= words.len(), "malformed SPIR-V word stream");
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
        assert!(has_interp_cap, "expected OpCapability InterpolationFunction");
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
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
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
}
