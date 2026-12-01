// SPDX-License-Identifier: LGPL-3.0-or-later
//! C ABI v4 dynamic translator facade over `metal2vulkan` v0.2.0.

mod air_inspect;
pub mod device_profile;
mod metadata;
pub mod rt_pipeline;

use std::ffi::c_char;
use std::mem::size_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::time::{Duration, Instant};

use metal2vulkan::bind::SamplerDescriptor;
use metal2vulkan::device::Device;
use metal2vulkan::library::{Function, FunctionConstantValues, FunctionStage, Library};
use metal2vulkan::metal::resource_word::TextureWord;
use metal2vulkan::metal::sampler::SamplerWord;
use metal2vulkan::metal::{
    CompareFunction, PixelFormat, SamplerAddressMode, SamplerBorderColor, SamplerMinMagFilter,
    SamplerMipFilter, SamplerReductionMode, TextureSwizzle, TextureSwizzleChannels, VertexFormat,
    VertexStepFunction,
};
use metal2vulkan::pipeline::{
    ColorAttachmentDescriptor, ComputePipelineDescriptor, EntryDescriptor, EntryRef,
    FunctionDescriptor, LinkedFunction, LinkedFunctions, LinkedSource, LoweringInputs,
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
) -> Result<(Device, bool, GarnetxV4DeviceProfile), (i32, String)> {
    let p = if profile.is_null() {
        GarnetxV4DeviceProfile::default_radv()
    } else {
        unsafe { *profile }
    };
    let (device, ml_rt) = device_profile::build_device(&p).map_err(|e| (GARNETX_RC_BAD_ARGS, e))?;
    Ok((device, ml_rt, p))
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
        let (device, multi_level_rt, _) = read_profile(profile)?;
        let fp = device_profile::profile_fingerprint_bytes(&device, multi_level_rt);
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
        let rt_curves = (options.flags & GARNETX_V4_OPT_RT_CURVES) != 0;
        let rt_motion = (options.flags & GARNETX_V4_OPT_RT_MOTION) != 0;
        let rt_ift = (options.flags & GARNETX_V4_OPT_RT_IFT) != 0;
        let custom_inputs = wide_buffers || rt_curves || rt_motion || rt_ift;
        if stage == FunctionStage::Kernel && !standalone_forced {
            let mut desc = if !linked_slice.is_empty() {
                let mut lf = LinkedFunctions::new();
                let mut all_in_library = !custom_inputs;
                for (i, lm) in linked_slice.iter().enumerate() {
                    if !all_in_library {
                        break;
                    }
                    let sym = read_opt_utf8(lm.symbol, lm.symbol_len, "linked.symbol")?
                        .ok_or_else(|| {
                            (GARNETX_RC_BAD_ARGS, format!("linked[{i}] missing symbol"))
                        })?;
                    let lbytes = read_bytes(lm.air, lm.air_len, "linked.air")?;
                    match Library::parse(lbytes).and_then(|llib| llib.function(sym)) {
                        Ok(lfn) => lf.functions.push(LinkedFunction::new(lfn)),
                        Err(_) => {
                            all_in_library = false;
                            break;
                        }
                    }
                }
                if all_in_library {
                    let mut fdesc = FunctionDescriptor::new(func);
                    fdesc.linked = lf;
                    ComputePipelineDescriptor::new(StageSource::Function(fdesc))
                } else {
                    // Bare AIR bitcode linked modules or explicit custom lowering inputs.
                    let constants = FunctionConstantValues::defaults();
                    let mut entry_desc = EntryDescriptor::new(air_bytes, EntryRef::Name(&func_name));
                    let mut linked_bufs: Vec<(&str, &[u8])> = Vec::with_capacity(linked_slice.len());
                    for (i, lm) in linked_slice.iter().enumerate() {
                        let sym = read_opt_utf8(lm.symbol, lm.symbol_len, "linked.symbol")?
                            .ok_or_else(|| {
                                (GARNETX_RC_BAD_ARGS, format!("linked[{i}] missing symbol"))
                            })?;
                        let lbytes = read_bytes(lm.air, lm.air_len, "linked.air")?;
                        linked_bufs.push((sym, lbytes));
                    }
                    for &(sym, lbytes) in &linked_bufs {
                        entry_desc
                            .linked
                            .push(LinkedSource::new(sym, lbytes, &constants));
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
                    let compiled = compiled_res.map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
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
        let mut linked_bufs: Vec<(&str, &[u8])> = Vec::with_capacity(linked_slice.len());
        for (i, lm) in linked_slice.iter().enumerate() {
            let sym = read_opt_utf8(lm.symbol, lm.symbol_len, "linked.symbol")?
                .ok_or_else(|| (GARNETX_RC_BAD_ARGS, format!("linked[{i}] missing symbol")))?;
            let lbytes = read_bytes(lm.air, lm.air_len, "linked.air")?;
            linked_bufs.push((sym, lbytes));
        }
        for &(sym, lbytes) in &linked_bufs {
            entry_desc
                .linked
                .push(LinkedSource::new(sym, lbytes, &constants));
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
        let vbytes = read_bytes(vert_air, vert_air_len, "vert_air")?;
        let vname = read_opt_utf8(vert_name, vert_name_len, "vert_name")?;
        let (device, device_ml_rt, raw_profile) = read_profile(profile)?;
        let options = read_options(opts)?;
        let vertex_desc = read_vertex_descriptor(options.vertex_descriptor)?;
        let budget = options.budget();

        let mut caps = air_inspect::inspect_air_bytes(vbytes)
            .map_err(|e| (GARNETX_RC_REFUSED, e))?
            .capabilities;
        let vlib = Library::parse(vbytes).map_err(|e| (GARNETX_RC_REFUSED, e.to_string()))?;
        let vfn = select_function(&vlib, vname)?;
        let mut desc = RenderPipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(vfn),
        ));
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
            desc.fragment = Some(StageSource::Function(FunctionDescriptor::new(ffn)));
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
        let (device, _, _) = read_profile(profile)?;
        let budget = Budget::with_deadline(Instant::now().checked_add(Duration::from_millis(20_000)));
        let out = rt_pipeline::lower_rt_stage(air_bytes, sym, stage_kind, &device, &budget)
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
}
