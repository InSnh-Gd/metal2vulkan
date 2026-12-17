// SPDX-License-Identifier: LGPL-3.0-or-later
//! Integration tests for unified `garnet-m2vrt` shader compiler / AIR / RT / descriptor ABI:
//! - Compute pipeline translation + `spirv-val`
//! - Render pipeline (vertex + fragment) translation + `spirv-val`
//! - Standalone stage translation + `spirv-val`
//! - `gm2vrt_shader_specialize_spirv` dynamic `SpecKey` specialization + `spirv-val`
//! - `gm2vrt_desc_texture_word` / `gm2vrt_desc_sampler_word` bit-exact parity with `resource_words.tsv`
//! - `gm2vrt_shader_inspect_air` detection of `uses_multi_level_rt` + `max_rt_levels`

use std::ffi::CStr;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::ptr;
use std::slice;

use garnet_m2vrt::device_profile::{
    FEAT_ACCEL_STRUCT, FEAT_COOPERATIVE_MATRIX, FEAT_MULTI_LEVEL_RT, FEAT_RAY_QUERY,
    FEAT_SHADER_BFLOAT16, FEAT_SHADER_FLOAT8,
};
use garnet_m2vrt::{
    gm2vrt_abi_version, gm2vrt_bytes_free, gm2vrt_shader_inspect_air, gm2vrt_rt_lower_raygen,
    gm2vrt_rt_lower_stage, gm2vrt_air_module_create, gm2vrt_air_module_destroy,
    gm2vrt_shader_profile_fingerprint, gm2vrt_rt_pipeline_profile, gm2vrt_desc_sampler_word,
    gm2vrt_shader_specialize_spirv, gm2vrt_desc_texture_word, gm2vrt_shader_translate_matmul2d,
    gm2vrt_shader_translate_render, gm2vrt_shader_translate_stage, gm2vrt_shader_translate_stage_modules,
    GarnetxV4CompileOptions, GarnetxV4DeviceProfile, GarnetxV4LinkedModule,
    GarnetxV4VertexAttribute, GarnetxV4VertexBufferLayout, GarnetxV4VertexDescriptor,
    GARNETX_RC_BAD_ARGS, GARNETX_RC_OK, GARNETX_RC_REFUSED, GARNETX_V4_OPT_RT_CURVES,
    GARNETX_V4_OPT_RT_IFT, GARNETX_V4_OPT_RT_MOTION, GARNETX_V4_OPT_STANDALONE_STAGE,
    GARNETX_V4_OPT_WIDE_BUFFERS, GARNETX_V4_STAGE_IN_INDEX_TYPE_SHIFT, GARNETX_V4_STRIDE_DYNAMIC,
};

fn free_bytes(ptr: *mut u8, len: usize) {
    unsafe { gm2vrt_bytes_free(ptr, len) };
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn assemble_fixture(stem: &str) -> Vec<u8> {
    let ll = repo_root()
        .join("crates/metal2vulkan-validation/fixtures/public/engine")
        .join(format!("{stem}.ll"));
    if let Ok(out) = Command::new("llvm-as").args(["-o", "-"]).arg(&ll).output() {
        assert!(
            out.status.success(),
            "llvm-as failed on {}: {}",
            ll.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        return out.stdout;
    }
    let out = Command::new("clang")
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
        ])
        .arg(&ll)
        .output()
        .expect("either llvm-as or clang must be on PATH");
    assert!(
        out.status.success(),
        "clang IR emit failed on {}: {}",
        ll.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn run_spirv_val(spv: &[u8]) {
    let mut child = Command::new("spirv-val")
        .args([
            "--target-env",
            "vulkan1.3",
            "--scalar-block-layout",
            "--uniform-buffer-standard-layout",
            "--allow-localsizeid",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spirv-val must be on PATH");
    child.stdin.as_mut().unwrap().write_all(spv).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "spirv-val failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn err_str(buf: &[i8]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn compute_stage_translates_and_validates_with_spirv_val() {
    assert_eq!(gm2vrt_abi_version(), 2);
    let bitcode = assemble_fixture("sampling");
    let entry = b"sample_level";
    let profile = GarnetxV4DeviceProfile::default_radv();
    let opts = GarnetxV4CompileOptions::default();

    let mut spv_ptr = ptr::null_mut();
    let mut spv_len = 0usize;
    let mut meta_ptr = ptr::null_mut();
    let mut meta_len = 0usize;
    let mut err = [0i8; 512];

    let rc = gm2vrt_shader_translate_stage(
        bitcode.as_ptr(),
        bitcode.len(),
        entry.as_ptr(),
        entry.len(),
        ptr::null(),
        0,
        &profile,
        &opts,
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
        "translate_stage failed: {}",
        err_str(&err)
    );
    assert!(!spv_ptr.is_null() && spv_len >= 20 && (spv_len & 3) == 0);
    assert!(!meta_ptr.is_null() && meta_len > 2);

    let spv = unsafe { slice::from_raw_parts(spv_ptr, spv_len) };
    let meta_bytes = unsafe { slice::from_raw_parts(meta_ptr, meta_len) };
    run_spirv_val(spv);

    let meta: serde_json::Value = serde_json::from_slice(meta_bytes).expect("valid meta JSON");
    assert_eq!(meta["abi_version"], 4);
    assert_eq!(meta["kind"], "compute");
    assert_eq!(meta["uses_multi_level_rt"], false);
    assert_eq!(meta["push_window"], 256);
    assert!(meta["stages"][0]["specialization"]["constants"].is_array());
    assert!(meta["interface"]["push"].is_array());
    assert_eq!(meta["bind_plan"]["uses_bindless_heap"], 1);
    assert!(meta["bind_plan"]["stages"][0]["push"].is_array());
    assert!(meta["bind_plan"]["stages"][0]["spec"].is_array());

    // Verify GARNETX_V4_OPT_WIDE_BUFFERS translates cleanly and emits zero Set-0 buffer bindings.
    let wopts = GarnetxV4CompileOptions {
        flags: garnet_m2vrt::GARNETX_V4_OPT_WIDE_BUFFERS,
        ..GarnetxV4CompileOptions::default()
    };
    let mut wspv_ptr = ptr::null_mut();
    let mut wspv_len = 0usize;
    let mut wmeta_ptr = ptr::null_mut();
    let mut wmeta_len = 0usize;
    let wrc = gm2vrt_shader_translate_stage(
        bitcode.as_ptr(),
        bitcode.len(),
        entry.as_ptr(),
        entry.len(),
        ptr::null(),
        0,
        &profile,
        &wopts,
        &mut wspv_ptr,
        &mut wspv_len,
        &mut wmeta_ptr,
        &mut wmeta_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        wrc,
        GARNETX_RC_OK,
        "wide translate_stage failed: {}",
        err_str(&err)
    );
    run_spirv_val(unsafe { slice::from_raw_parts(wspv_ptr, wspv_len) });
    let wmeta: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(wmeta_ptr, wmeta_len) }).unwrap();
    assert_eq!(wmeta["bind_plan"]["set0"].as_array().unwrap().len(), 0);
    free_bytes(wspv_ptr, wspv_len);
    free_bytes(wmeta_ptr, wmeta_len);

    // Exercise dynamic SpecKey specialization via gm2vrt_shader_specialize_spirv.
    let mut ids = Vec::new();
    let mut vals = Vec::new();
    if let Some(arr) = meta["stages"][0]["specialization"]["constants"].as_array() {
        for c in arr {
            let id = c["id"].as_u64().unwrap() as u32;
            let key = &c["key"];
            let val = if key == "FlatLocalSize"
                || key.get("LocalSize").and_then(|v| v.as_str()) == Some("X")
                || key.get("WorkgroupSize").and_then(|v| v.as_str()) == Some("X")
            {
                64u32
            } else if key.get("LocalSize").is_some() || key.get("WorkgroupSize").is_some() {
                1u32
            } else {
                continue;
            };
            ids.push(id);
            vals.push(val);
        }
    }
    if !ids.is_empty() {
        let mut spec_ptr = ptr::null_mut();
        let mut spec_len = 0usize;
        let rc2 = gm2vrt_shader_specialize_spirv(
            spv.as_ptr(),
            spv.len(),
            ids.as_ptr(),
            vals.as_ptr(),
            ids.len(),
            &mut spec_ptr,
            &mut spec_len,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc2, GARNETX_RC_OK, "specialize failed: {}", err_str(&err));
        let spec_spv = unsafe { slice::from_raw_parts(spec_ptr, spec_len) };
        run_spirv_val(spec_spv);
        free_bytes(spec_ptr, spec_len);
    }

    free_bytes(spv_ptr, spv_len);
    free_bytes(meta_ptr, meta_len);
}

#[test]
fn render_pipeline_translates_and_validates_with_spirv_val() {
    let bitcode = assemble_fixture("stage_io");
    let vname = b"stage_io_vertex";
    let fname = b"stage_io_fragment";
    let profile = GarnetxV4DeviceProfile::default_radv();
    let mut opts = GarnetxV4CompileOptions {
        color_format_count: 3,
        depth_format: 252, // MTLPixelFormatDepth32Float
        ..GarnetxV4CompileOptions::default()
    };
    opts.color_formats[0] = 70; // MTLPixelFormatRGBA8Unorm
    opts.color_formats[2] = 123; // MTLPixelFormatRGBA32Uint

    let mut vspv_ptr = ptr::null_mut();
    let mut vspv_len = 0usize;
    let mut fspv_ptr = ptr::null_mut();
    let mut fspv_len = 0usize;
    let mut meta_ptr = ptr::null_mut();
    let mut meta_len = 0usize;
    let mut err = [0i8; 512];

    // Vertex fixture has attributes -> test standalone stage translation (which doesn't require vertex_descriptor)
    // and also test a simple vertex+fragment pair without stage_in attributes if needed.
    opts.flags = GARNETX_V4_OPT_STANDALONE_STAGE;
    let rc_f = gm2vrt_shader_translate_stage(
        bitcode.as_ptr(),
        bitcode.len(),
        fname.as_ptr(),
        fname.len(),
        ptr::null(),
        0,
        &profile,
        &opts,
        &mut fspv_ptr,
        &mut fspv_len,
        &mut meta_ptr,
        &mut meta_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_f,
        GARNETX_RC_OK,
        "standalone frag failed: {}",
        err_str(&err)
    );
    let fspv = unsafe { slice::from_raw_parts(fspv_ptr, fspv_len) };
    run_spirv_val(fspv);
    free_bytes(fspv_ptr, fspv_len);
    free_bytes(meta_ptr, meta_len);

    // Paired render translate on a vertex+fragment fixture (`a2c_coverage`).
    let render_bc = assemble_fixture("a2c_coverage");
    let mut jptr = ptr::null_mut();
    let mut jlen = 0usize;
    let rc_i = gm2vrt_shader_inspect_air(
        render_bc.as_ptr(),
        render_bc.len(),
        &mut jptr,
        &mut jlen,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(rc_i, GARNETX_RC_OK, "inspect_air failed: {}", err_str(&err));
    let json: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(jptr, jlen) }).unwrap();
    assert_eq!(json["container_kind"], "air_module");
    let entries = json["entries"].as_array().unwrap();
    let vert_entry = entries.iter().find(|e| e["stage"] == "vertex").unwrap()["name"]
        .as_str()
        .unwrap()
        .to_owned();
    let frag_entry = entries.iter().find(|e| e["stage"] == "fragment").unwrap()["name"]
        .as_str()
        .unwrap()
        .to_owned();
    free_bytes(jptr, jlen);
    let _ = vname;

    let mut ropts = GarnetxV4CompileOptions {
        color_format_count: 1,
        ..GarnetxV4CompileOptions::default()
    };
    ropts.color_formats[0] = 70; // RGBA8Unorm
    let rc_r = gm2vrt_shader_translate_render(
        render_bc.as_ptr(),
        render_bc.len(),
        vert_entry.as_ptr(),
        vert_entry.len(),
        render_bc.as_ptr(),
        render_bc.len(),
        frag_entry.as_ptr(),
        frag_entry.len(),
        &profile,
        &ropts,
        &mut vspv_ptr,
        &mut vspv_len,
        &mut fspv_ptr,
        &mut fspv_len,
        &mut meta_ptr,
        &mut meta_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_r,
        GARNETX_RC_OK,
        "translate_render failed: {}",
        err_str(&err)
    );
    let vspv = unsafe { slice::from_raw_parts(vspv_ptr, vspv_len) };
    let fspv2 = unsafe { slice::from_raw_parts(fspv_ptr, fspv_len) };
    run_spirv_val(vspv);
    run_spirv_val(fspv2);
    let rmeta: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(meta_ptr, meta_len) }).unwrap();
    assert_eq!(rmeta["abi_version"], 4);
    assert_eq!(rmeta["kind"], "render");
    assert_eq!(rmeta["stages"].as_array().unwrap().len(), 2);
    assert_eq!(rmeta["bind_plan"]["stages"].as_array().unwrap().len(), 2);
    assert!(rmeta["bind_plan"]["push_range_size"].as_u64().unwrap() > 0);
    free_bytes(vspv_ptr, vspv_len);
    free_bytes(fspv_ptr, fspv_len);
    free_bytes(meta_ptr, meta_len);
}

#[test]
fn resource_words_match_upstream_tsv_bit_for_bit() {
    let tsv_path = repo_root().join("crates/metal2vulkan/tests/resource_words.tsv");
    let text = std::fs::read_to_string(&tsv_path).expect("resource_words.tsv");
    let mut checked = 0usize;
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let cols: Vec<&str> = line.split('\t').collect();
        let expected = u32::from_str_radix(cols.last().unwrap().strip_prefix("0x").unwrap(), 16)
            .expect("hex word");
        let mut got = 0u32;
        match cols[0] {
            "texture" => {
                let pf: u32 = cols[1].parse().unwrap();
                let r: u32 = cols[2].parse().unwrap();
                let g: u32 = cols[3].parse().unwrap();
                let b: u32 = cols[4].parse().unwrap();
                let a: u32 = cols[5].parse().unwrap();
                let rc = gm2vrt_desc_texture_word(pf, r, g, b, a, &mut got);
                assert_eq!(rc, GARNETX_RC_OK, "texture line failed: {line}");
                assert_eq!(got, expected, "texture word mismatch: {line}");
            }
            "sampler" => {
                let min_f: u32 = cols[1].parse().unwrap();
                let mag_f: u32 = cols[2].parse().unwrap();
                let mip_f: u32 = cols[3].parse().unwrap();
                let sa: u32 = cols[4].parse().unwrap();
                let ta: u32 = cols[5].parse().unwrap();
                let ra: u32 = cols[6].parse().unwrap();
                let border: u32 = cols[7].parse().unwrap();
                let norm: u32 = cols[8].parse().unwrap();
                let lo = f32::from_bits(
                    u32::from_str_radix(cols[9].strip_prefix("0x").unwrap(), 16).unwrap(),
                );
                let hi = f32::from_bits(
                    u32::from_str_radix(cols[10].strip_prefix("0x").unwrap(), 16).unwrap(),
                );
                let aniso: u32 = cols[12].parse().unwrap();
                let cmp: u32 = cols[13].parse().unwrap();
                let red: u32 = cols[14].parse().unwrap();
                let rc = gm2vrt_desc_sampler_word(
                    min_f, mag_f, mip_f, sa, ta, ra, border, norm, lo, hi, aniso, cmp, red,
                    &mut got,
                );
                assert_eq!(rc, GARNETX_RC_OK, "sampler line failed: {line}");
                assert_eq!(got, expected, "sampler word mismatch: {line}");
            }
            // Upstream resource_words.tsv also lists texturebuffer, ycbcr, and
            // inplace descriptor word vectors outside the texture/sampler C ABI
            // entry points tested here.
            "texturebuffer" | "ycbcr" | "inplace" => continue,
            other => panic!("unexpected TSV row kind {other}"),
        }
        checked += 1;
    }
    assert!(checked > 300, "expected >300 vectors, checked {checked}");
}

fn assemble_ll_text(text: &str) -> Vec<u8> {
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
            .write_all(text.as_bytes())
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
        .write_all(text.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "clang IR emit failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

#[test]
fn inspect_air_detects_multi_level_rt_capability_and_profile_flag() {
    let mut p = GarnetxV4DeviceProfile::default_radv();
    p.feature_flags |= FEAT_RAY_QUERY | FEAT_ACCEL_STRUCT | FEAT_MULTI_LEVEL_RT;
    let mut fp = [0u8; 32];
    let mut err = [0i8; 256];
    let rc = gm2vrt_shader_profile_fingerprint(&p, fp.as_mut_ptr(), err.as_mut_ptr(), err.len());
    assert_eq!(rc, GARNETX_RC_OK, "RT profile failed: {}", err_str(&err));

    let ml_ll = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

declare ptr addrspace(1) @air.get_null_intersection_function_table()
declare { i32, float, i32, i32, ptr addrspace(1), i8 } @air.intersect.multi_level_instancing(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, i64, i8, ptr, ptr, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)

define void @ml_rt_kernel(ptr addrspace(1) %0, ptr addrspace(1) %1) {
  %ids = alloca [3 x i32], align 4
  %users = alloca [3 x i32], align 4
  %t = call ptr addrspace(1) @air.get_null_intersection_function_table()
  %r = call { i32, float, i32, i32, ptr addrspace(1), i8 } @air.intersect.multi_level_instancing(<3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0, float 1.0, ptr addrspace(1) %1, i32 255, ptr addrspace(1) %t, ptr null, i64 0, i8 3, ptr %ids, ptr %users, i32 0, i32 0, i32 0, i32 0, i32 0, i32 1, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %ty = extractvalue { i32, float, i32, i32, ptr addrspace(1), i8 } %r, 0
  store i32 %ty, ptr addrspace(1) %0, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @ml_rt_kernel, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.instance_acceleration_structure", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<>", !"air.arg_name", !"scene"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
    let bc = assemble_ll_text(ml_ll);
    let mut jptr = ptr::null_mut();
    let mut jlen = 0usize;
    let rc_i = gm2vrt_shader_inspect_air(
        bc.as_ptr(),
        bc.len(),
        &mut jptr,
        &mut jlen,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_i,
        GARNETX_RC_OK,
        "inspect ml_rt_kernel failed: {}",
        err_str(&err)
    );
    let json: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(jptr, jlen) }).unwrap();
    assert_eq!(json["capabilities"]["uses_ray_query"], true);
    assert_eq!(json["capabilities"]["uses_multi_level_rt"], true);
    assert_eq!(json["capabilities"]["max_rt_levels"], 3);
    free_bytes(jptr, jlen);

    // 1. Without FEAT_MULTI_LEVEL_RT: 1-level fallback validates cleanly with upstream spirv-val.
    let mut p_single = p;
    p_single.feature_flags &= !FEAT_MULTI_LEVEL_RT;
    let mut spv_ptr = ptr::null_mut();
    let mut spv_len = 0usize;
    let mut meta_ptr = ptr::null_mut();
    let mut meta_len = 0usize;
    let opts = GarnetxV4CompileOptions::default();
    let rc_s = gm2vrt_shader_translate_stage(
        bc.as_ptr(),
        bc.len(),
        ptr::null(),
        0,
        ptr::null(),
        0,
        &p_single,
        &opts,
        &mut spv_ptr,
        &mut spv_len,
        &mut meta_ptr,
        &mut meta_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_s,
        GARNETX_RC_OK,
        "translate single-level fallback failed: {}",
        err_str(&err)
    );
    let spv_s = unsafe { slice::from_raw_parts(spv_ptr, spv_len) };
    run_spirv_val(spv_s);
    free_bytes(spv_ptr, spv_len);
    free_bytes(meta_ptr, meta_len);

    // 2. With FEAT_MULTI_LEVEL_RT: emits RADV Rev 1 SPV_AMDX_multi_level_acceleration_structure
    // (Capability 5192 + ops 5197/5198/5199) and records multi-level RT in bind_plan.
    spv_ptr = ptr::null_mut();
    spv_len = 0;
    meta_ptr = ptr::null_mut();
    meta_len = 0;
    let rc_t = gm2vrt_shader_translate_stage(
        bc.as_ptr(),
        bc.len(),
        ptr::null(),
        0,
        ptr::null(),
        0,
        &p,
        &opts,
        &mut spv_ptr,
        &mut spv_len,
        &mut meta_ptr,
        &mut meta_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_t,
        GARNETX_RC_OK,
        "translate ml_rt_kernel failed: {}",
        err_str(&err)
    );
    let spv = unsafe { slice::from_raw_parts(spv_ptr, spv_len) };
    assert!(spv.len() >= 20 && spv.len().is_multiple_of(4));
    let words: Vec<u32> = spv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let mut ops = Vec::new();
    let mut has_cap_5192 = false;
    let mut at = 5usize;
    while at < words.len() {
        let wc = (words[at] >> 16) as usize;
        let op = (words[at] & 0xffff) as u16;
        ops.push(op);
        if op == 17 && wc == 2 && words[at + 1] == 5192 {
            has_cap_5192 = true;
        }
        at += wc;
    }
    assert!(
        has_cap_5192,
        "expected RayQueryMultiLevelAccelerationStructureAMDX (5192)"
    );
    assert!(
        ops.contains(&5197),
        "expected OpRayQueryGetIntersectionInstanceLevelAMDX (5197)"
    );
    assert!(
        ops.contains(&5198),
        "expected OpRayQueryGetIntersectionInstanceCustomIndexAtLevelAMDX (5198)"
    );
    assert!(
        ops.contains(&5199),
        "expected OpRayQueryGetIntersectionInstanceIdAtLevelAMDX (5199)"
    );
    let meta: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(meta_ptr, meta_len) }).unwrap();
    assert_eq!(meta["uses_multi_level_rt"], true);
    assert_eq!(meta["max_rt_levels"], 3);
    assert_eq!(meta["device_multi_level_rt_enabled"], true);
    assert_eq!(meta["bind_plan"]["uses_multi_level_rt"], 1);
    assert_eq!(meta["bind_plan"]["max_rt_levels"], 3);
    // Multi-level SPV_AMDX ray-query kernels must fail closed in lower_rt_raygen (stay on ray query).
    let mut rg_ptr = ptr::null_mut();
    let mut rg_len = 0usize;
    let rc_rg = gm2vrt_rt_lower_raygen(
        spv.as_ptr(),
        spv.len(),
        0,
        &mut rg_ptr,
        &mut rg_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(rc_rg, GARNETX_RC_REFUSED);
    assert!(rg_ptr.is_null());
    free_bytes(spv_ptr, spv_len);
    free_bytes(meta_ptr, meta_len);
}

#[test]
fn vertex_descriptor_stage_in_translates_and_validates() {
    assert_eq!(std::mem::size_of::<GarnetxV4CompileOptions>(), 72);
    let vert_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define { <4 x float>, <4 x float> } @vs_main(<4 x float> %pos, <3 x float> %col) {
entry:
  %c0 = extractelement <3 x float> %col, i64 0
  %c1 = extractelement <3 x float> %col, i64 1
  %c2 = extractelement <3 x float> %col, i64 2
  %v0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %c0, i64 0
  %v1 = insertelement <4 x float> %v0, float %c1, i64 1
  %v2 = insertelement <4 x float> %v1, float %c2, i64 2
  %r0 = insertvalue { <4 x float>, <4 x float> } poison, <4 x float> %pos, 0
  %r1 = insertvalue { <4 x float>, <4 x float> } %r0, <4 x float> %v2, 1
  ret { <4 x float>, <4 x float> } %r1
}

!air.vertex = !{!0}
!0 = !{ptr @vs_main, !1, !2}
!1 = !{!3, !4}
!3 = !{!"air.position", !"air.arg_type_name", !"float4"}
!4 = !{!"air.vertex_output", !"user(col)", !"air.arg_type_name", !"float4"}
!2 = !{!5, !6}
!5 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!6 = !{i32 1, !"air.vertex_input", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"float3", !"air.arg_name", !"col"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
    let frag_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <4 x float> @fs_main(<4 x float> %col) {
entry:
  ret <4 x float> %col
}

!air.fragment = !{!0}
!0 = !{ptr @fs_main, !1, !2}
!1 = !{!3}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!2 = !{!4}
!4 = !{i32 0, !"air.fragment_input", !"user(col)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"col"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
    let vbc = assemble_ll_text(vert_ll);
    let fbc = assemble_ll_text(frag_ll);
    let p = GarnetxV4DeviceProfile::default_radv();

    // Attribute 0 = Float4 (raw 31) in buffer 0 stride 32; Attribute 1 = UChar3Normalized (raw 8)
    // in buffer 0 offset 16 (shader-side pulled when non-native, or native vertex fetch).
    let layouts = [GarnetxV4VertexBufferLayout {
        buffer_index: 0,
        stride: 32,
        step_function: 1, // MTLVertexStepFunctionPerVertex
        step_rate: 1,
    }];
    let attrs = [
        GarnetxV4VertexAttribute {
            attribute_index: 0,
            format: 31, // MTLVertexFormatFloat4
            offset: 0,
            buffer_index: 0,
        },
        GarnetxV4VertexAttribute {
            attribute_index: 1,
            format: 8, // MTLVertexFormatUChar3Normalized (3-component -> shader-side pull)
            offset: 16,
            buffer_index: 0,
        },
    ];
    let vd = GarnetxV4VertexDescriptor {
        struct_size: std::mem::size_of::<GarnetxV4VertexDescriptor>() as u32,
        layout_count: layouts.len() as u32,
        attribute_count: attrs.len() as u32,
        reserved: 0,
        layouts: layouts.as_ptr(),
        attributes: attrs.as_ptr(),
    };
    let mut opts = GarnetxV4CompileOptions {
        color_format_count: 1,
        vertex_descriptor: &vd,
        ..GarnetxV4CompileOptions::default()
    };
    opts.color_formats[0] = 80; // MTLPixelFormatBGRA8Unorm

    let mut vspv = ptr::null_mut();
    let mut vlen = 0usize;
    let mut fspv = ptr::null_mut();
    let mut flen = 0usize;
    let mut meta = ptr::null_mut();
    let mut mlen = 0usize;
    let mut err = [0i8; 512];
    let rc = gm2vrt_shader_translate_render(
        vbc.as_ptr(),
        vbc.len(),
        b"vs_main".as_ptr(),
        7,
        fbc.as_ptr(),
        fbc.len(),
        b"fs_main".as_ptr(),
        7,
        &p,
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
        "vertex descriptor render failed: {}",
        err_str(&err)
    );
    run_spirv_val(unsafe { slice::from_raw_parts(vspv, vlen) });
    run_spirv_val(unsafe { slice::from_raw_parts(fspv, flen) });
    let mjson: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(meta, mlen) }).unwrap();
    // Shader-side pulling for UChar3Normalized requests vertex buffer 0 push address or vertex binding.
    let vstage = &mjson["bind_plan"]["stages"][0];
    let has_pull_or_vb = !mjson["bind_plan"]["vertex_bindings"]
        .as_array()
        .unwrap()
        .is_empty()
        || vstage["push"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == 2 && e["slot_index"] == 0);
    assert!(
        has_pull_or_vb,
        "expected vertex binding or shader-pull push field in {mjson}"
    );
    free_bytes(vspv, vlen);
    free_bytes(fspv, flen);
    free_bytes(meta, mlen);
}

#[test]
fn wave32_subgroup_f3_pins_group_non_uniform_kernel() {
    let simd_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

declare float @air.simd_sum.f32(float)

define void @simd_reduce(ptr addrspace(1) %out, i32 %tid) {
entry:
  %f = uitofp i32 %tid to float
  %s = call float @air.simd_sum.f32(float %f)
  %z = zext i32 %tid to i64
  %p = getelementptr float, ptr addrspace(1) %out, i64 %z
  store float %s, ptr addrspace(1) %p, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @simd_reduce, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
    let bc = assemble_ll_text(simd_ll);
    let p = GarnetxV4DeviceProfile::default_radv();
    let opts = GarnetxV4CompileOptions::default();
    let mut spv = ptr::null_mut();
    let mut slen = 0usize;
    let mut meta = ptr::null_mut();
    let mut mlen = 0usize;
    let mut err = [0i8; 512];
    let rc = gm2vrt_shader_translate_stage(
        bc.as_ptr(),
        bc.len(),
        ptr::null(),
        0,
        ptr::null(),
        0,
        &p,
        &opts,
        &mut spv,
        &mut slen,
        &mut meta,
        &mut mlen,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(rc, GARNETX_RC_OK, "simd_reduce failed: {}", err_str(&err));
    run_spirv_val(unsafe { slice::from_raw_parts(spv, slen) });
    let mjson: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(meta, mlen) }).unwrap();
    let st = &mjson["bind_plan"]["stages"][0];
    assert_eq!(
        st["required_subgroup_size"], 32,
        "expected Wave32 pin in {st}"
    );
    assert_eq!(
        st["require_full_subgroups"], 1,
        "expected full subgroups in {st}"
    );
    assert_eq!(
        st["allow_varying_subgroup_size"], 0,
        "VUID-02755: varying must be 0 when pinned"
    );
    free_bytes(spv, slen);
    free_bytes(meta, mlen);
}

#[test]
fn rt_curves_motion_and_ift_translate_via_c_abi_and_validate() {
    let mut p = GarnetxV4DeviceProfile::default_radv();
    p.feature_flags |= FEAT_RAY_QUERY | FEAT_ACCEL_STRUCT;

    let cases: [(&str, u32, bool); 3] = [
        (
            r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
declare ptr addrspace(1) @air.get_null_intersection_function_table()
declare { i32, float, i32, i32, ptr addrspace(1), float } @air.intersect.curve_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1)
define void @k(ptr addrspace(1) %0, ptr addrspace(1) %1) {
  %t = call ptr addrspace(1) @air.get_null_intersection_function_table()
  %r = call { i32, float, i32, i32, ptr addrspace(1), float } @air.intersect.curve_data(<3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0, float 10.0, ptr addrspace(1) %1, ptr addrspace(1) %t, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 4, i32 -1, i32 -1, i32 0, i1 false)
  %ty = extractvalue { i32, float, i32, i32, ptr addrspace(1), float } %r, 0
  store i32 %ty, ptr addrspace(1) %0, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.primitive_acceleration_structure", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<>", !"air.arg_name", !"scene"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 4, i32 0, i32 0}
"#,
            GARNETX_V4_OPT_RT_CURVES,
            true,
        ),
        (
            r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
declare ptr addrspace(1) @air.get_null_intersection_function_table()
declare { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } @air.intersect.triangle_data.primitive_motion(<3 x float>, <3 x float>, float, float, ptr addrspace(1), float, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1)
define void @k(ptr addrspace(1) %0, ptr addrspace(1) %1) {
  %t = call ptr addrspace(1) @air.get_null_intersection_function_table()
  %r = call { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } @air.intersect.triangle_data.primitive_motion(<3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0, float 10.0, ptr addrspace(1) %1, float 0.5, ptr addrspace(1) %t, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 1, i32 -1, i32 -1, i32 0, i1 false)
  %ty = extractvalue { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } %r, 0
  store i32 %ty, ptr addrspace(1) %0, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.primitive_acceleration_structure", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<>", !"air.arg_name", !"scene"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 4, i32 0, i32 0}
"#,
            GARNETX_V4_OPT_RT_MOTION,
            true,
        ),
        (
            r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
declare { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } @air.intersect.intersection_function_buffer.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), ptr addrspace(1), i64, i64, ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i32, i32)
define void @k(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2) {
  %r = call { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } @air.intersect.intersection_function_buffer.triangle_data(<3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0, float 10.0, ptr addrspace(1) %1, ptr addrspace(1) %2, i64 64, i64 8, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 1, i32 -1, i32 -1, i32 0, i1 false, i32 0, i32 1)
  %ty = extractvalue { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } %r, 0
  store i32 %ty, ptr addrspace(1) %0, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.primitive_acceleration_structure", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<>", !"air.arg_name", !"scene"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"ulong", !"air.arg_name", !"fns"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 4, i32 0, i32 0}
"#,
            GARNETX_V4_OPT_RT_IFT,
            false,
        ),
    ];

    for (ll, flag, expect_sidecar) in cases {
        let bc = assemble_ll_text(ll);
        let opts = GarnetxV4CompileOptions {
            flags: flag,
            ..GarnetxV4CompileOptions::default()
        };
        let mut spv = ptr::null_mut();
        let mut slen = 0usize;
        let mut meta = ptr::null_mut();
        let mut mlen = 0usize;
        let mut err = [0i8; 512];
        let rc = gm2vrt_shader_translate_stage(
            bc.as_ptr(),
            bc.len(),
            ptr::null(),
            0,
            ptr::null(),
            0,
            &p,
            &opts,
            &mut spv,
            &mut slen,
            &mut meta,
            &mut mlen,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, GARNETX_RC_OK, "flag={flag} failed: {}", err_str(&err));
        run_spirv_val(unsafe { slice::from_raw_parts(spv, slen) });
        let mjson: serde_json::Value =
            serde_json::from_slice(unsafe { slice::from_raw_parts(meta, mlen) }).unwrap();
        if expect_sidecar {
            let has_sc = mjson["bind_plan"]["stages"][0]["push"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["kind"] == 32);
            assert!(
                has_sc,
                "flag={flag} missing RtSidecarAddress (kind 32) in {mjson}"
            );
        }
        free_bytes(spv, slen);
        free_bytes(meta, mlen);
    }
}

#[test]
fn rt_pipeline_profile_raygen_and_stages_validate_with_spirv_val() {
    let mut p = GarnetxV4DeviceProfile::default_radv();
    p.feature_flags |= FEAT_RAY_QUERY | FEAT_ACCEL_STRUCT;

    // 1. Single-level instanced triangle intersector -> profile TRIANGLE_SINGLE + RayGenerationKHR.
    let tri_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
declare ptr addrspace(1) @air.get_null_intersection_function_table()
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
define void @trace_tri(ptr addrspace(1) %out, ptr addrspace(1) %scene, i32 %tid) {
  %x = uitofp i32 %tid to float
  %o = insertelement <3 x float> <float 0.0, float 0.0, float -1.0>, float %x, i64 0
  %t = call ptr addrspace(1) @air.get_null_intersection_function_table()
  %r = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float> %o, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0, float 100.0, ptr addrspace(1) %scene, i32 255, ptr addrspace(1) %t, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 1, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %ty = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } %r, 0
  %z = zext i32 %tid to i64
  %q = getelementptr i32, ptr addrspace(1) %out, i64 %z
  store i32 %ty, ptr addrspace(1) %q, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @trace_tri, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.instance_acceleration_structure", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<>", !"air.arg_name", !"scene"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
    let tri_bc = assemble_ll_text(tri_ll);
    assert_eq!(
        gm2vrt_rt_pipeline_profile(tri_bc.as_ptr(), tri_bc.len()),
        garnet_m2vrt::rt_pipeline::RT_PROFILE_TRIANGLE_SINGLE
    );
    let mut spv = ptr::null_mut();
    let mut slen = 0usize;
    let mut meta = ptr::null_mut();
    let mut mlen = 0usize;
    let mut err = [0i8; 512];
    let opts = GarnetxV4CompileOptions::default();
    let rc = gm2vrt_shader_translate_stage(
        tri_bc.as_ptr(),
        tri_bc.len(),
        ptr::null(),
        0,
        ptr::null(),
        0,
        &p,
        &opts,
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
        "trace_tri translate failed: {}",
        err_str(&err)
    );
    let mut rg_ptr = ptr::null_mut();
    let mut rg_len = 0usize;
    let rc_rg = gm2vrt_rt_lower_raygen(
        spv,
        slen,
        0,
        &mut rg_ptr,
        &mut rg_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_rg,
        GARNETX_RC_OK,
        "lower_rt_raygen failed: {}",
        err_str(&err)
    );
    run_spirv_val(unsafe { slice::from_raw_parts(rg_ptr, rg_len) });
    free_bytes(rg_ptr, rg_len);
    free_bytes(spv, slen);
    free_bytes(meta, mlen);

    // 2. IntersectionKHR stage (bounding_box callback) -> spirv-val!
    let isect_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
define { i1, float } @bbox_isect(<3 x float> %orig, <3 x float> %dir, float %tmin, float %tmax) {
entry:
  %mid = fmul float %tmax, 5.000000e-01
  %ok = fcmp oge float %mid, %tmin
  %r0 = insertvalue { i1, float } poison, i1 %ok, 0
  %r1 = insertvalue { i1, float } %r0, float %mid, 1
  ret { i1, float } %r1
}
!air.intersection = !{!0}
!0 = !{ptr @bbox_isect, !1, !2}
!1 = !{!3, !4}
!3 = !{!"air.accept_intersection"}
!4 = !{!"air.distance"}
!2 = !{!5, !6, !7, !8}
!5 = !{i32 0, !"air.origin"}
!6 = !{i32 1, !"air.direction"}
!7 = !{i32 2, !"air.min_distance"}
!8 = !{i32 3, !"air.max_distance"}
"#;
    let isect_bc = assemble_ll_text(isect_ll);
    let mut s_ptr = ptr::null_mut();
    let mut s_len = 0usize;
    let rc_is = gm2vrt_rt_lower_stage(
        isect_bc.as_ptr(),
        isect_bc.len(),
        b"bbox_isect".as_ptr(),
        10,
        garnet_m2vrt::rt_pipeline::RT_STAGE_INTERSECTION,
        &p,
        &mut s_ptr,
        &mut s_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_is,
        GARNETX_RC_OK,
        "lower_rt_stage(Intersection) failed: {}",
        err_str(&err)
    );
    run_spirv_val(unsafe { slice::from_raw_parts(s_ptr, s_len) });
    free_bytes(s_ptr, s_len);

    // 3. AnyHitKHR stage (triangle callback with barycentric + front_facing) -> spirv-val!
    let ahit_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
define i1 @tri_anyhit(<2 x float> %bary, i1 %ff, i32 %prim) {
entry:
  %u = extractelement <2 x float> %bary, i64 0
  %ok = fcmp ogt float %u, 2.500000e-01
  %acc = and i1 %ok, %ff
  ret i1 %acc
}
!air.intersection = !{!0}
!0 = !{ptr @tri_anyhit, !1, !2}
!1 = !{!3}
!3 = !{!"air.accept_intersection"}
!2 = !{!4, !5, !6}
!4 = !{i32 0, !"air.barycentric_coord"}
!5 = !{i32 1, !"air.front_facing"}
!6 = !{i32 2, !"air.primitive_id"}
"#;
    let ahit_bc = assemble_ll_text(ahit_ll);
    s_ptr = ptr::null_mut();
    s_len = 0;
    let rc_ah = gm2vrt_rt_lower_stage(
        ahit_bc.as_ptr(),
        ahit_bc.len(),
        b"tri_anyhit".as_ptr(),
        10,
        garnet_m2vrt::rt_pipeline::RT_STAGE_ANY_HIT,
        &p,
        &mut s_ptr,
        &mut s_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_ah,
        GARNETX_RC_OK,
        "lower_rt_stage(AnyHit) failed: {}",
        err_str(&err)
    );
    run_spirv_val(unsafe { slice::from_raw_parts(s_ptr, s_len) });
    free_bytes(s_ptr, s_len);

    // 4. CallableKHR stage (visible unary T -> T) -> spirv-val!
    let call_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
define float @vis_scale(float %x) {
entry:
  %y = fmul float %x, 2.000000e+00
  ret float %y
}
"#;
    let call_bc = assemble_ll_text(call_ll);
    s_ptr = ptr::null_mut();
    s_len = 0;
    let rc_cb = gm2vrt_rt_lower_stage(
        call_bc.as_ptr(),
        call_bc.len(),
        b"vis_scale".as_ptr(),
        9,
        garnet_m2vrt::rt_pipeline::RT_STAGE_CALLABLE,
        &p,
        &mut s_ptr,
        &mut s_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_cb,
        GARNETX_RC_OK,
        "lower_rt_stage(Callable) failed: {}",
        err_str(&err)
    );
    run_spirv_val(unsafe { slice::from_raw_parts(s_ptr, s_len) });
    free_bytes(s_ptr, s_len);
}

#[test]
fn optional_external_raw_air_corpus_ingests_without_libllvm() {
    let Ok(dir) = std::env::var("GARNET_AIR_CORPUS_DIR") else {
        return;
    };
    let mut files = Vec::new();
    fn walk(p: &Path, out: &mut Vec<PathBuf>) {
        if let Ok(rd) = std::fs::read_dir(p) {
            for e in rd.flatten() {
                let ep = e.path();
                if ep.is_dir() {
                    walk(&ep, out);
                } else if ep.extension().and_then(|s| s.to_str()) == Some("air") {
                    out.push(ep);
                }
            }
        }
    }
    walk(Path::new(&dir), &mut files);
    files.sort();
    assert!(!files.is_empty(), "no .air files found under {dir}");

    let profile = GarnetxV4DeviceProfile::default_radv();
    let opts = GarnetxV4CompileOptions::default();
    let mut inspected = 0usize;
    let mut translated = 0usize;
    let mut refused = 0usize;
    for path in &files {
        let bytes = std::fs::read(path).unwrap();
        let mut jptr = ptr::null_mut();
        let mut jlen = 0usize;
        let mut err = [0i8; 512];
        let rc_i = gm2vrt_shader_inspect_air(
            bytes.as_ptr(),
            bytes.len(),
            &mut jptr,
            &mut jlen,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc_i,
            GARNETX_RC_OK,
            "pure-Rust metal2vulkan-air failed on {}: {}",
            path.display(),
            err_str(&err)
        );
        let json: serde_json::Value =
            serde_json::from_slice(unsafe { slice::from_raw_parts(jptr, jlen) }).unwrap();
        free_bytes(jptr, jlen);
        inspected += 1;

        if let Some(entries) = json["entries"].as_array() {
            if let Some(first) = entries.first() {
                let ename = first["name"].as_str().unwrap_or("");
                // If sibling `deps/` holds raw `.air` modules (NN-<symbol>.air), link them!
                let mut dep_storage: Vec<(String, Vec<u8>)> = Vec::new();
                if let Some(parent) = path.parent() {
                    let deps_dir = parent.join("deps");
                    if deps_dir.is_dir() {
                        if let Ok(rd) = std::fs::read_dir(&deps_dir) {
                            let mut dep_paths: Vec<PathBuf> = rd
                                .flatten()
                                .map(|e| e.path())
                                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("air"))
                                .collect();
                            dep_paths.sort();
                            for dp in dep_paths {
                                let stem = dp.file_stem().unwrap().to_string_lossy();
                                let sym = stem
                                    .split_once('-')
                                    .map(|(_, rest)| rest.to_owned())
                                    .unwrap_or_else(|| stem.into_owned());
                                dep_storage.push((sym, std::fs::read(&dp).unwrap()));
                            }
                        }
                    }
                }
                let linked_mods: Vec<GarnetxV4LinkedModule> = dep_storage
                    .iter()
                    .map(|(sym, data)| GarnetxV4LinkedModule {
                        symbol: sym.as_ptr(),
                        symbol_len: sym.len(),
                        air: data.as_ptr(),
                        air_len: data.len(),
                    })
                    .collect();
                let mut spv_ptr = ptr::null_mut();
                let mut spv_len = 0usize;
                let mut meta_ptr = ptr::null_mut();
                let mut meta_len = 0usize;
                let rc_t = gm2vrt_shader_translate_stage(
                    bytes.as_ptr(),
                    bytes.len(),
                    ename.as_ptr(),
                    ename.len(),
                    if linked_mods.is_empty() {
                        ptr::null()
                    } else {
                        linked_mods.as_ptr()
                    },
                    linked_mods.len(),
                    &profile,
                    &opts,
                    &mut spv_ptr,
                    &mut spv_len,
                    &mut meta_ptr,
                    &mut meta_len,
                    err.as_mut_ptr(),
                    err.len(),
                );
                if rc_t == GARNETX_RC_OK {
                    let spv = unsafe { slice::from_raw_parts(spv_ptr, spv_len) };
                    run_spirv_val(spv);
                    eprintln!(
                        "corpus {} ({ename}, linked={}): PASS ({spv_len} B SPIR-V, spirv-val OK)",
                        path.file_name().unwrap().to_string_lossy(),
                        linked_mods.len()
                    );
                    free_bytes(spv_ptr, spv_len);
                    free_bytes(meta_ptr, meta_len);
                    translated += 1;
                } else {
                    eprintln!(
                        "corpus {} ({ename}, linked={}): rc={rc_t} ({})",
                        path.file_name().unwrap().to_string_lossy(),
                        linked_mods.len(),
                        err_str(&err)
                    );
                    refused += 1;
                }
            }
        }
    }
    eprintln!(
        "raw AIR corpus summary: {inspected}/{} parsed cleanly via metal2vulkan-air (translated+spirv-val={translated}, refused={refused})",
        files.len()
    );
}

#[test]
fn matmul2d_refuses_non_pure_fixtures_and_fingerprint_matches_meta() {
    let mut profile = GarnetxV4DeviceProfile::default_radv();
    profile.feature_flags |= FEAT_COOPERATIVE_MATRIX | FEAT_SHADER_BFLOAT16 | FEAT_SHADER_FLOAT8;

    let mut fp = [0u8; 32];
    let mut err = [0i8; 512];
    assert_eq!(
        gm2vrt_shader_profile_fingerprint(&profile, fp.as_mut_ptr(), err.as_mut_ptr(), err.len()),
        GARNETX_RC_OK
    );
    let fp_hex: String = fp.iter().map(|b| format!("{b:02x}")).collect();

    // Non-matmul2d kernel and multi-variant raw-buffer matmul2d must fail closed to canon path.
    for (stem, entry) in [
        ("sampling", "sample_level"),
        ("tns_mm_float", "tns_mm_float"),
    ] {
        let bc = assemble_fixture(stem);
        let mut spv = ptr::null_mut();
        let mut spv_len = 0usize;
        let mut meta = ptr::null_mut();
        let mut meta_len = 0usize;
        let rc = unsafe {
            gm2vrt_shader_translate_matmul2d(
                bc.as_ptr(),
                bc.len(),
                entry.as_ptr(),
                entry.len(),
                &profile,
                &mut spv,
                &mut spv_len,
                &mut meta,
                &mut meta_len,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert_eq!(
            rc, GARNETX_RC_REFUSED,
            "expected {stem} to refuse fast path"
        );
        assert!(spv.is_null() && meta.is_null());
    }

    // Standard compute pipeline metadata carries the exact same fingerprint including matrix bits.
    let bc = assemble_fixture("sampling");
    let entry = b"sample_level";
    let opts = GarnetxV4CompileOptions::default();
    let mut spv = ptr::null_mut();
    let mut spv_len = 0usize;
    let mut meta = ptr::null_mut();
    let mut meta_len = 0usize;
    let rc = gm2vrt_shader_translate_stage(
        bc.as_ptr(),
        bc.len(),
        entry.as_ptr(),
        entry.len(),
        ptr::null(),
        0,
        &profile,
        &opts,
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
        "translate_stage failed: {}",
        err_str(&err)
    );
    let meta_json: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(meta, meta_len) }).unwrap();
    assert_eq!(meta_json["profile_fingerprint"], fp_hex);
    free_bytes(spv, spv_len);
    free_bytes(meta, meta_len);
}

#[test]
fn rt_pipeline_mlas_stages_and_raygen_isolation() {
    let mut p_single = GarnetxV4DeviceProfile::default_radv();
    p_single.feature_flags |= FEAT_RAY_QUERY | FEAT_ACCEL_STRUCT;
    let mut p_mlas = p_single;
    p_mlas.feature_flags |= FEAT_MULTI_LEVEL_RT;

    fn run_spirv_val_v14(spv: &[u8]) {
        for env in ["vulkan1.3", "vulkan1.4"] {
            let mut child = Command::new("spirv-val")
                .args([
                    "--target-env",
                    env,
                    "--scalar-block-layout",
                    "--uniform-buffer-standard-layout",
                    "--allow-localsizeid",
                    "-",
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spirv-val must be on PATH");
            child.stdin.as_mut().unwrap().write_all(spv).unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "spirv-val --target-env {env} failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
    /// Replace private `SPV_AMDX_multi_level_acceleration_structure` cap/ext/opcodes with
    /// same-typed standard SPIR-V instructions so upstream `spirv-val` (vulkan1.3 + vulkan1.4)
    /// validates the entire module's ID bounds, section ordering, SSA types, and EntryPoint!
    fn validate_mlas_module_structure(spv: &[u8]) {
        let words = parse_words(spv);
        let bound = words[3];
        let mut out_insts: Vec<(u16, Vec<u32>)> = Vec::new();
        let mut at = 5usize;
        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            let op = (words[at] & 0xffff) as u16;
            let ops = &words[at + 1..at + wc];
            at += wc;
            if op == 17 && ops == [5191] {
                continue;
            }
            if op == 10 {
                let mut bytes = Vec::new();
                'ext: for &w in ops {
                    for sh in [0, 8, 16, 24] {
                        let b = ((w >> sh) & 0xff) as u8;
                        if b == 0 {
                            break 'ext;
                        }
                        bytes.push(b);
                    }
                }
                if bytes == b"SPV_AMDX_multi_level_acceleration_structure" {
                    continue;
                }
            }
            if op == 71 && ops.len() >= 3 && ops[1] == 11 && ops[2] == 5190 {
                let mut patched = ops.to_vec();
                patched[2] = 6; // InstanceId (u32 Input, same type/stage rules as HitInstanceLevelAMDX)
                out_insts.push((op, patched));
                continue;
            }
            if matches!(op, 5193..=5196) {
                assert_eq!(
                    ops.len(),
                    3,
                    "AMDX op {op} must have 3 operands [ty, id, level]"
                );
                assert!(ops[0] < bound && ops[1] < bound && ops[2] < bound);
                // Project to OpUndef of the exact same ResultType + ResultId so all downstream
                // OpCompositeExtract / OpBitcast / arithmetic instructions are type-checked!
                out_insts.push((1, vec![ops[0], ops[1]])); // OpUndef
                continue;
            }
            out_insts.push((op, ops.to_vec()));
        }
        let mut projected = Vec::with_capacity(words.len());
        projected.extend_from_slice(&words[..5]);
        for (op, ops) in out_insts {
            projected.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
            projected.extend_from_slice(&ops);
        }
        let bytes: Vec<u8> = projected.iter().flat_map(|w| w.to_le_bytes()).collect();
        run_spirv_val_v14(&bytes);
    }
    fn parse_words(spv: &[u8]) -> Vec<u32> {
        assert!(spv.len() >= 20 && spv.len().is_multiple_of(4));
        assert_eq!(
            u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]),
            0x0723_0203
        );
        spv.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    }
    fn scan_spv(words: &[u32]) -> (Vec<u16>, Vec<u32>, Vec<u32>, Vec<String>) {
        let mut ops = Vec::new();
        let mut caps = Vec::new();
        let mut builtins = Vec::new();
        let mut exts = Vec::new();
        let mut at = 5usize;
        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            let op = (words[at] & 0xffff) as u16;
            assert!(
                wc > 0 && at + wc <= words.len(),
                "malformed SPIR-V word count"
            );
            ops.push(op);
            if op == 17 && wc == 2 {
                caps.push(words[at + 1]);
            } else if op == 71 && wc >= 4 && words[at + 2] == 11 {
                builtins.push(words[at + 3]);
            } else if op == 10 && wc >= 2 {
                let mut bytes = Vec::new();
                'outer: for &w in &words[at + 1..at + wc] {
                    for shift in [0, 8, 16, 24] {
                        let b = ((w >> shift) & 0xff) as u8;
                        if b == 0 {
                            break 'outer;
                        }
                        bytes.push(b);
                    }
                }
                exts.push(String::from_utf8_lossy(&bytes).into_owned());
            }
            at += wc;
        }
        (ops, caps, builtins, exts)
    }

    // 1. Single-level IntersectionKHR with composite ObjectToWorldKHR + WorldToObjectKHR:
    //    must succeed WITHOUT FEAT_MULTI_LEVEL_RT, validate via spirv-val, and emit ZERO SPV_AMDX!
    let single_xform_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
define { i1, float } @xform_isect([4 x <3 x float>] %o2w, [4 x <3 x float>] %w2o, i32 %iid, i32 %uid) {
entry:
  %c3 = extractvalue [4 x <3 x float>] %o2w, 3
  %w3 = extractvalue [4 x <3 x float>] %w2o, 3
  %ox = extractelement <3 x float> %c3, i64 0
  %wx = extractelement <3 x float> %w3, i64 0
  %sum = fadd float %ox, %wx
  %ok = icmp eq i32 %iid, %uid
  %r0 = insertvalue { i1, float } poison, i1 %ok, 0
  %r1 = insertvalue { i1, float } %r0, float %sum, 1
  ret { i1, float } %r1
}
!air.intersection = !{!0}
!0 = !{ptr @xform_isect, !1, !2}
!1 = !{!3, !4}
!3 = !{!"air.accept_intersection"}
!4 = !{!"air.distance"}
!2 = !{!5, !6, !7, !8}
!5 = !{i32 0, !"air.object_to_world_transform"}
!6 = !{i32 1, !"air.world_to_object_transform"}
!7 = !{i32 2, !"air.instance_id"}
!8 = !{i32 3, !"air.user_instance_id"}
"#;
    let single_xform_bc = assemble_ll_text(single_xform_ll);
    let mut spv_ptr = ptr::null_mut();
    let mut spv_len = 0usize;
    let mut err = [0i8; 512];
    let rc_s = gm2vrt_rt_lower_stage(
        single_xform_bc.as_ptr(),
        single_xform_bc.len(),
        b"xform_isect".as_ptr(),
        11,
        garnet_m2vrt::rt_pipeline::RT_STAGE_INTERSECTION,
        &p_single,
        &mut spv_ptr,
        &mut spv_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_s,
        GARNETX_RC_OK,
        "single-level xform_isect failed: {}",
        err_str(&err)
    );
    let single_spv = unsafe { slice::from_raw_parts(spv_ptr, spv_len) };
    run_spirv_val_v14(single_spv);
    let (s_ops, s_caps, s_bis, s_exts) = scan_spv(&parse_words(single_spv));
    assert!(
        s_bis.contains(&5330),
        "expected BuiltIn ObjectToWorldKHR (5330)"
    );
    assert!(
        s_bis.contains(&5331),
        "expected BuiltIn WorldToObjectKHR (5331)"
    );
    assert!(
        !s_caps.contains(&5191) && !s_caps.contains(&5192),
        "single-level must emit zero SPV_AMDX caps"
    );
    assert!(
        !s_exts.iter().any(|e| e.contains("AMDX")),
        "single-level must emit zero SPV_AMDX extensions"
    );
    assert!(
        !s_ops.iter().any(|&op| (5193..=5201).contains(&op)),
        "single-level must emit zero AMDX ops"
    );
    free_bytes(spv_ptr, spv_len);

    // 2. Multi-level IntersectionKHR using ALL 5 RT-MLAS features (5190, 5193, 5194, 5195, 5196):
    //    must fail closed without FEAT_MULTI_LEVEL_RT and emit cap 5191 + 5190/5193..5196 with it!
    let mlas_isect_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
define { i1, float } @mlas_isect(i32 %lvl_cnt, [2 x i32] %iids, [2 x i32] %uids, [2 x [4 x <3 x float>]] %o2ws, [2 x [4 x <3 x float>]] %w2os) {
entry:
  %id1 = extractvalue [2 x i32] %iids, 1
  %uid0 = extractvalue [2 x i32] %uids, 0
  %o1 = extractvalue [2 x [4 x <3 x float>]] %o2ws, 1, 3
  %w0 = extractvalue [2 x [4 x <3 x float>]] %w2os, 0, 3
  %ox = extractelement <3 x float> %o1, i64 0
  %wx = extractelement <3 x float> %w0, i64 0
  %dist = fadd float %ox, %wx
  %c_ok = icmp ugt i32 %lvl_cnt, 1
  %id_ok = icmp ne i32 %id1, %uid0
  %acc = and i1 %c_ok, %id_ok
  %r0 = insertvalue { i1, float } poison, i1 %acc, 0
  %r1 = insertvalue { i1, float } %r0, float %dist, 1
  ret { i1, float } %r1
}
!air.intersection = !{!0}
!0 = !{ptr @mlas_isect, !1, !2}
!1 = !{!3, !4}
!3 = !{!"air.accept_intersection"}
!4 = !{!"air.distance"}
!2 = !{!5, !6, !7, !8, !9}
!5 = !{i32 0, !"air.instance_count"}
!6 = !{i32 1, !"air.instance_id"}
!7 = !{i32 2, !"air.user_instance_id"}
!8 = !{i32 3, !"air.object_to_world_transform"}
!9 = !{i32 4, !"air.world_to_object_transform"}
"#;
    let mlas_isect_bc = assemble_ll_text(mlas_isect_ll);
    spv_ptr = ptr::null_mut();
    spv_len = 0;
    let rc_ref = gm2vrt_rt_lower_stage(
        mlas_isect_bc.as_ptr(),
        mlas_isect_bc.len(),
        b"mlas_isect".as_ptr(),
        10,
        garnet_m2vrt::rt_pipeline::RT_STAGE_INTERSECTION,
        &p_single,
        &mut spv_ptr,
        &mut spv_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_ref, GARNETX_RC_REFUSED,
        "MLAS stage must fail closed without FEAT_MULTI_LEVEL_RT"
    );
    assert!(spv_ptr.is_null());

    let rc_m = gm2vrt_rt_lower_stage(
        mlas_isect_bc.as_ptr(),
        mlas_isect_bc.len(),
        b"mlas_isect".as_ptr(),
        10,
        garnet_m2vrt::rt_pipeline::RT_STAGE_INTERSECTION,
        &p_mlas,
        &mut spv_ptr,
        &mut spv_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_m,
        GARNETX_RC_OK,
        "MLAS mlas_isect failed: {}",
        err_str(&err)
    );
    let mlas_spv = unsafe { slice::from_raw_parts(spv_ptr, spv_len) };
    let (m_ops, m_caps, m_bis, m_exts) = scan_spv(&parse_words(mlas_spv));
    assert!(
        m_caps.contains(&5191),
        "expected RayTracingMultiLevelAccelerationStructureAMDX (5191)"
    );
    assert!(
        !m_caps.contains(&5192),
        "hit stage must not emit RayQuery AMDX cap (5192)"
    );
    assert!(m_exts
        .iter()
        .any(|e| e == "SPV_AMDX_multi_level_acceleration_structure"));
    assert!(
        m_bis.contains(&5190),
        "expected BuiltIn HitInstanceLevelAMDX (5190)"
    );
    assert!(
        m_ops.contains(&5193),
        "expected OpGetInstanceCustomIndexAtLevelAMDX (5193)"
    );
    assert!(
        m_ops.contains(&5194),
        "expected OpGetInstanceIdAtLevelAMDX (5194)"
    );
    assert!(
        m_ops.contains(&5195),
        "expected OpGetObjectToWorldAtLevelAMDX (5195)"
    );
    assert!(
        m_ops.contains(&5196),
        "expected OpGetWorldToObjectAtLevelAMDX (5196)"
    );
    assert!(
        !m_ops.iter().any(|&op| (5197..=5201).contains(&op)),
        "hit stage must not emit RayQuery AMDX ops"
    );
    validate_mlas_module_structure(mlas_spv);
    free_bytes(spv_ptr, spv_len);

    // 2b. Multi-level AnyHitKHR with pointer-backed instance_ids + narrow i8 instance_count:
    let mlas_ahit_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
define i1 @mlas_anyhit(i8 %lvl_cnt, ptr %iids, ptr %uids) {
entry:
  %p1 = getelementptr inbounds i32, ptr %iids, i64 2
  %id2 = load i32, ptr %p1, align 4
  %u0 = load i32, ptr %uids, align 4
  %c = icmp ugt i8 %lvl_cnt, 1
  %m = icmp eq i32 %id2, %u0
  %ok = and i1 %c, %m
  ret i1 %ok
}
!air.intersection = !{!0}
!0 = !{ptr @mlas_anyhit, !1, !2}
!1 = !{!3}
!3 = !{!"air.accept_intersection"}
!2 = !{!4, !5, !6}
!4 = !{i32 0, !"air.instance_count"}
!5 = !{i32 1, !"air.instance_id"}
!6 = !{i32 2, !"air.user_instance_id"}
"#;
    let mlas_ahit_bc = assemble_ll_text(mlas_ahit_ll);
    spv_ptr = ptr::null_mut();
    spv_len = 0;
    let rc_ma = gm2vrt_rt_lower_stage(
        mlas_ahit_bc.as_ptr(),
        mlas_ahit_bc.len(),
        b"mlas_anyhit".as_ptr(),
        11,
        garnet_m2vrt::rt_pipeline::RT_STAGE_ANY_HIT,
        &p_mlas,
        &mut spv_ptr,
        &mut spv_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_ma,
        GARNETX_RC_OK,
        "MLAS mlas_anyhit failed: {}",
        err_str(&err)
    );
    let mlas_ahit_spv = unsafe { slice::from_raw_parts(spv_ptr, spv_len) };
    let (ma_ops, ma_caps, ma_bis, ma_exts) = scan_spv(&parse_words(mlas_ahit_spv));
    assert!(ma_caps.contains(&5191) && !ma_caps.contains(&5192));
    assert!(ma_exts
        .iter()
        .any(|e| e == "SPV_AMDX_multi_level_acceleration_structure"));
    assert!(ma_bis.contains(&5190));
    assert!(ma_ops.contains(&5193) && ma_ops.contains(&5194));
    validate_mlas_module_structure(mlas_ahit_spv);
    free_bytes(spv_ptr, spv_len);

    // 3. RayGen retargeting: single-level stays 100% free of SPV_AMDX (passes spirv-val);
    //    multi-level RayQuery declaring cap 5192 + SPV_AMDX without committed 5197..5201
    //    promotes 5192 -> 5191 and preserves SPV_AMDX_multi_level_acceleration_structure!
    let tri_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
declare ptr addrspace(1) @air.get_null_intersection_function_table()
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
define void @trace_tri(ptr addrspace(1) %out, ptr addrspace(1) %scene, i32 %tid) {
  %t = call ptr addrspace(1) @air.get_null_intersection_function_table()
  %r = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0, float 100.0, ptr addrspace(1) %scene, i32 255, ptr addrspace(1) %t, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 1, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  %ty = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } %r, 0
  %z = zext i32 %tid to i64
  %q = getelementptr i32, ptr addrspace(1) %out, i64 %z
  store i32 %ty, ptr addrspace(1) %q, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @trace_tri, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.instance_acceleration_structure", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<>", !"air.arg_name", !"scene"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!air.version = !{!90}
!air.language_version = !{!91}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!"Metal", i32 4, i32 0, i32 0}
"#;
    let tri_bc = assemble_ll_text(tri_ll);
    let mut base_spv = ptr::null_mut();
    let mut base_len = 0usize;
    let mut meta_ptr = ptr::null_mut();
    let mut meta_len = 0usize;
    let opts = GarnetxV4CompileOptions::default();
    let rc_t = gm2vrt_shader_translate_stage(
        tri_bc.as_ptr(),
        tri_bc.len(),
        ptr::null(),
        0,
        ptr::null(),
        0,
        &p_mlas,
        &opts,
        &mut base_spv,
        &mut base_len,
        &mut meta_ptr,
        &mut meta_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_t,
        GARNETX_RC_OK,
        "trace_tri translate failed: {}",
        err_str(&err)
    );
    let base_bytes = unsafe { slice::from_raw_parts(base_spv, base_len) };

    // 3a. Single-level raygen must have ZERO SPV_AMDX caps/extensions and pass spirv-val.
    let mut rg_ptr = ptr::null_mut();
    let mut rg_len = 0usize;
    let rc_rg_s = gm2vrt_rt_lower_raygen(
        base_bytes.as_ptr(),
        base_bytes.len(),
        0,
        &mut rg_ptr,
        &mut rg_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_rg_s,
        GARNETX_RC_OK,
        "single-level raygen failed: {}",
        err_str(&err)
    );
    let rg_single = unsafe { slice::from_raw_parts(rg_ptr, rg_len) };
    run_spirv_val_v14(rg_single);
    let (_, rgs_caps, _, rgs_exts) = scan_spv(&parse_words(rg_single));
    assert!(!rgs_caps.contains(&5191) && !rgs_caps.contains(&5192));
    assert!(!rgs_exts.iter().any(|e| e.contains("AMDX")));
    free_bytes(rg_ptr, rg_len);

    // 3b. Inject OpCapability 5192 + OpExtension "SPV_AMDX_multi_level_acceleration_structure"
    //     into the RayQuery SPIR-V and verify lower_rt_raygen promotes 5192 -> 5191 cleanly.
    let words = parse_words(base_bytes);
    let mut cap_end = 5usize;
    while cap_end < words.len() && (words[cap_end] & 0xffff) == 17 {
        cap_end += (words[cap_end] >> 16) as usize;
    }
    let ext_str = b"SPV_AMDX_multi_level_acceleration_structure\0";
    let ext_nwords = ext_str.len().div_ceil(4);
    let mut ext_inst = vec![(((ext_nwords + 1) as u32) << 16) | 10];
    for chunk in ext_str.chunks(4) {
        let mut w = 0u32;
        for (i, &b) in chunk.iter().enumerate() {
            w |= u32::from(b) << (i * 8);
        }
        ext_inst.push(w);
    }
    let mut patched = Vec::with_capacity(words.len() + 2 + ext_inst.len());
    patched.extend_from_slice(&words[..cap_end]);
    patched.push((2u32 << 16) | 17);
    patched.push(5192);
    patched.extend_from_slice(&ext_inst);
    patched.extend_from_slice(&words[cap_end..]);
    let patched_bytes: Vec<u8> = patched.iter().flat_map(|w| w.to_le_bytes()).collect();

    rg_ptr = ptr::null_mut();
    rg_len = 0;
    let rc_rg_m = gm2vrt_rt_lower_raygen(
        patched_bytes.as_ptr(),
        patched_bytes.len(),
        0,
        &mut rg_ptr,
        &mut rg_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_rg_m,
        GARNETX_RC_OK,
        "MLAS raygen failed: {}",
        err_str(&err)
    );
    let rg_mlas = unsafe { slice::from_raw_parts(rg_ptr, rg_len) };
    let (rgm_ops, rgm_caps, _, rgm_exts) = scan_spv(&parse_words(rg_mlas));
    assert!(
        rgm_caps.contains(&5191),
        "expected promoted cap 5191 in RayGenerationKHR"
    );
    assert!(!rgm_caps.contains(&5192), "must remove RayQuery cap 5192");
    assert!(rgm_exts
        .iter()
        .any(|e| e == "SPV_AMDX_multi_level_acceleration_structure"));
    assert!(!rgm_ops.iter().any(|&op| (5193..=5201).contains(&op)));
    validate_mlas_module_structure(rg_mlas);
    free_bytes(rg_ptr, rg_len);
    free_bytes(base_spv, base_len);
    free_bytes(meta_ptr, meta_len);
}

fn assemble_inline_ll(ll_src: &str) -> Vec<u8> {
    let mut child = Command::new("llvm-as")
        .args(["-o", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("llvm-as must be on PATH");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(ll_src.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "llvm-as failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

#[test]
fn opengl_glir_wider_varying_flat_center_multi_tu_and_inspect_reflection() {
    let vs_ll = r##"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx"

define { <4 x float>, <4 x float>, <4 x float> } @__main(i32 %vid, ptr addrspace(2) %ubo, ptr addrspace(1) %tbo) {
entry:
  %u = load <4 x float>, ptr addrspace(2) %ubo, align 16
  %r0 = insertvalue { <4 x float>, <4 x float>, <4 x float> } undef, <4 x float> %u, 0
  %r1 = insertvalue { <4 x float>, <4 x float>, <4 x float> } %r0, <4 x float> %u, 1
  %r2 = insertvalue { <4 x float>, <4 x float>, <4 x float> } %r1, <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, 2
  ret { <4 x float>, <4 x float>, <4 x float> } %r2
}

!air.vertex = !{!0}
!air.version = !{!10}
!air.language_version = !{!11}
!air.compile_options = !{!12, !13, !14, !15}
!gld.plugin_info = !{}

!0 = !{ptr @__main, !1, !5}
!1 = !{!2, !3, !4}
!2 = !{!"air.vertex_output", !"user(slot8)", !"air.arg_type_name", !"float4", !"air.arg_name", !"user(slot8)"}
!3 = !{!"air.vertex_output", !"user(slot9)", !"air.arg_type_name", !"float4", !"air.arg_name", !"user(slot9)"}
!4 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"#air_position"}
!5 = !{!6, !7, !8}
!6 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint"}
!7 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 80, !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"uchar", !"air.arg_name", !"vs_ubo_0"}
!8 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture_buffer<int, read>", !"air.arg_name", !"vs_tex_0"}
!10 = !{i32 2, i32 3, i32 0}
!11 = !{!"OpenGL GLSL", i32 1, i32 0, i32 0}
!12 = !{!"air.compile.fast_math_enable"}
!13 = !{!"air.compile.denorms_disable"}
!14 = !{!"air.compile.native_double_disable"}
!15 = !{!"air.compile.framebuffer_fetch_disable"}
"##;

    let fs_ll = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-macosx"

define { <4 x float> } @__main(<2 x float> %uv, <4 x float> %col, ptr addrspace(1) %tex, ptr addrspace(2) %smp, ptr addrspace(2) %ub) {
entry:
  %u0 = extractelement <2 x float> %uv, i32 0
  %c0 = insertelement <4 x float> %col, float %u0, i32 0
  %r = insertvalue { <4 x float> } undef, <4 x float> %c0, 0
  ret { <4 x float> } %r
}

!air.fragment = !{!0}
!air.version = !{!9, !10}
!air.language_version = !{!11, !12}
!air.compile_options = !{!13, !14, !15, !16, !17}
!gld.plugin_info = !{}

!0 = !{ptr @__main, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4, !5, !6, !7, !8}
!4 = !{i32 0, !"air.fragment_input", !"user(slot8)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"user(slot8)"}
!5 = !{i32 1, !"air.fragment_input", !"user(slot9)", !"air.center", !"air.flat", !"air.arg_type_name", !"float4", !"air.arg_name", !"user(slot9)"}
!6 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"depth2d<float, sample>", !"air.arg_name", !"fs_tex_0"}
!7 = !{i32 3, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"fs_smp_0"}
!8 = !{i32 4, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"fs_uniform_buffer"}
!9 = !{i32 2, i32 3, i32 0}
!10 = !{i32 2, i32 8, i32 0}
!11 = !{!"OpenGL GLSL", i32 1, i32 0, i32 0}
!12 = !{!"Metal", i32 4, i32 0, i32 0}
!13 = !{!"air.compile.fast_math_enable"}
!14 = !{!"air.compile.denorms_disable"}
!15 = !{!"air.compile.native_double_disable"}
!16 = !{!"air.compile.framebuffer_fetch_disable"}
!17 = !{!"air.compile.framebuffer_fetch_enable"}
"#;

    let vs_bc = assemble_inline_ll(vs_ll);
    let fs_bc = assemble_inline_ll(fs_ll);

    let prof = GarnetxV4DeviceProfile::default_radv();
    let mut opts = GarnetxV4CompileOptions {
        raster_samples: 1,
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

    let rc = gm2vrt_shader_translate_render(
        vs_bc.as_ptr(),
        vs_bc.len(),
        b"__main".as_ptr(),
        6,
        fs_bc.as_ptr(),
        fs_bc.len(),
        b"__main".as_ptr(),
        6,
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
        "OpenGL __main/__main render translate failed: {}",
        err_str(&err)
    );
    let vbytes = unsafe { slice::from_raw_parts(vspv, vlen) };
    let fbytes = unsafe { slice::from_raw_parts(fspv, flen) };
    run_spirv_val(vbytes);
    run_spirv_val(fbytes);
    free_bytes(vspv, vlen);
    free_bytes(fspv, flen);
    free_bytes(meta, mlen);

    // Inspect both stages and verify reflection argument metadata for AppleMetalOpenGLRenderer.
    for (bc, want_names) in [
        (&vs_bc, vec!["vs_ubo_0", "vs_tex_0"]),
        (&fs_bc, vec!["fs_tex_0", "fs_smp_0", "fs_uniform_buffer"]),
    ] {
        let mut jp = ptr::null_mut();
        let mut jl = 0usize;
        err.fill(0);
        let irc = gm2vrt_shader_inspect_air(
            bc.as_ptr(),
            bc.len(),
            &mut jp,
            &mut jl,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(irc, GARNETX_RC_OK, "inspect_air failed: {}", err_str(&err));
        let jbytes = unsafe { slice::from_raw_parts(jp, jl) };
        let val: serde_json::Value = serde_json::from_slice(jbytes).expect("valid inspect JSON");
        let args = val["entries"][0]["arguments"]
            .as_array()
            .expect("arguments array");
        let names: Vec<&str> = args.iter().map(|a| a["name"].as_str().unwrap()).collect();
        assert_eq!(names, want_names);
        if want_names.contains(&"vs_tex_0") {
            assert_eq!(args[1]["texture_type"], "texture_buffer");
            assert_eq!(args[1]["texture_data_type"], "int");
            assert_eq!(args[1]["is_depth_texture"], false);
        }
        if want_names.contains(&"fs_tex_0") {
            assert_eq!(args[0]["texture_type"], "2d");
            assert_eq!(args[0]["texture_data_type"], "float");
            assert_eq!(args[0]["is_depth_texture"], true);
        }
        free_bytes(jp, jl);
    }
}

#[test]
fn compute_stage_input_descriptor_translates_validates_and_fails_closed() {
    let bitcode = assemble_fixture("kernel_stage_in");
    let entry = b"stage_in_fetch";
    let profile = GarnetxV4DeviceProfile::default_radv();

    let mut spv_ptr = ptr::null_mut();
    let mut spv_len = 0usize;
    let mut meta_ptr = ptr::null_mut();
    let mut meta_len = 0usize;
    let mut err = [0i8; 512];

    // 1. Without stageInputDescriptor, compute [[stage_in]] must be refused.
    let opts_missing = GarnetxV4CompileOptions::default();
    let rc_missing = gm2vrt_shader_translate_stage(
        bitcode.as_ptr(),
        bitcode.len(),
        entry.as_ptr(),
        entry.len(),
        ptr::null(),
        0,
        &profile,
        &opts_missing,
        &mut spv_ptr,
        &mut spv_len,
        &mut meta_ptr,
        &mut meta_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_missing,
        GARNETX_RC_REFUSED,
        "missing compute stageInputDescriptor must fail closed: {}",
        err_str(&err)
    );

    // 2. Valid compute stageInputDescriptor exercising ThreadPositionInGridX,
    //    ThreadPositionInGridY (step_rate=2), Constant (step_rate=0), and
    //    ThreadPositionInGridXIndexed with dynamic stride + UInt32 index buffer 5.
    let layouts = [
        GarnetxV4VertexBufferLayout {
            buffer_index: 1,
            stride: 16,
            step_function: 5, // MTLStepFunctionThreadPositionInGridX
            step_rate: 1,
        },
        GarnetxV4VertexBufferLayout {
            buffer_index: 2,
            stride: 16,
            step_function: 6, // MTLStepFunctionThreadPositionInGridY
            step_rate: 2,
        },
        GarnetxV4VertexBufferLayout {
            buffer_index: 3,
            stride: 4,
            step_function: 0, // MTLStepFunctionConstant
            step_rate: 0,
        },
        GarnetxV4VertexBufferLayout {
            buffer_index: 4,
            stride: GARNETX_V4_STRIDE_DYNAMIC,
            step_function: 7, // MTLStepFunctionThreadPositionInGridXIndexed
            step_rate: 1,
        },
    ];
    let attrs = [
        GarnetxV4VertexAttribute {
            attribute_index: 0,
            format: 31, // MTLAttributeFormatFloat4
            offset: 0,
            buffer_index: 1,
        },
        GarnetxV4VertexAttribute {
            attribute_index: 1,
            format: 39, // MTLAttributeFormatUInt4
            offset: 0,
            buffer_index: 2,
        },
        GarnetxV4VertexAttribute {
            attribute_index: 2,
            format: 32, // MTLAttributeFormatInt
            offset: 0,
            buffer_index: 3,
        },
        GarnetxV4VertexAttribute {
            attribute_index: 3,
            format: 25, // MTLAttributeFormatHalf2
            offset: 0,
            buffer_index: 4,
        },
    ];
    let vdesc = GarnetxV4VertexDescriptor {
        struct_size: std::mem::size_of::<GarnetxV4VertexDescriptor>() as u32,
        layout_count: layouts.len() as u32,
        attribute_count: attrs.len() as u32,
        reserved: (1u32 << GARNETX_V4_STAGE_IN_INDEX_TYPE_SHIFT) | 5u32, // UInt32 + buf 5
        layouts: layouts.as_ptr(),
        attributes: attrs.as_ptr(),
    };

    // 2a. Full compute pipeline path (direct + wide_buffers custom_inputs + standalone).
    for flags in [
        0u32,
        GARNETX_V4_OPT_WIDE_BUFFERS,
        GARNETX_V4_OPT_STANDALONE_STAGE,
    ] {
        let opts = GarnetxV4CompileOptions {
            flags,
            vertex_descriptor: &vdesc,
            ..GarnetxV4CompileOptions::default()
        };
        err.fill(0);
        let rc = gm2vrt_shader_translate_stage(
            bitcode.as_ptr(),
            bitcode.len(),
            entry.as_ptr(),
            entry.len(),
            ptr::null(),
            0,
            &profile,
            &opts,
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
            "compute stage_in translate failed (flags={flags:#x}): {}",
            err_str(&err)
        );
        let spv = unsafe { slice::from_raw_parts(spv_ptr, spv_len) };
        run_spirv_val(spv);
        if flags == 0 {
            let meta_bytes = unsafe { slice::from_raw_parts(meta_ptr, meta_len) };
            let meta: serde_json::Value = serde_json::from_slice(meta_bytes).expect("meta JSON");
            let push = meta["bind_plan"]["stages"][0]["push"]
                .as_array()
                .expect("stage push fields");
            assert!(
                push.iter().any(|p| p["kind"] == 21 && p["slot_index"] == 4),
                "expected StageInStride push field for dynamic-stride buffer 4: {push:?}"
            );
        }
        free_bytes(spv_ptr, spv_len);
        free_bytes(meta_ptr, meta_len);
    }

    // 2b. Cached module handle path (`gm2vrt_shader_translate_stage_modules`).
    let mut mod_ptr = ptr::null_mut();
    err.fill(0);
    let mrc = gm2vrt_air_module_create(
        bitcode.as_ptr(),
        bitcode.len(),
        &mut mod_ptr,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        mrc,
        GARNETX_RC_OK,
        "module_create failed: {}",
        err_str(&err)
    );
    let opts_mod = GarnetxV4CompileOptions {
        vertex_descriptor: &vdesc,
        ..GarnetxV4CompileOptions::default()
    };
    err.fill(0);
    let rc_mod = gm2vrt_shader_translate_stage_modules(
        mod_ptr,
        entry.as_ptr(),
        entry.len(),
        ptr::null(),
        0,
        &profile,
        &opts_mod,
        &mut spv_ptr,
        &mut spv_len,
        &mut meta_ptr,
        &mut meta_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc_mod,
        GARNETX_RC_OK,
        "translate_stage_modules stage_in failed: {}",
        err_str(&err)
    );
    let spv_mod = unsafe { slice::from_raw_parts(spv_ptr, spv_len) };
    run_spirv_val(spv_mod);
    free_bytes(spv_ptr, spv_len);
    free_bytes(meta_ptr, meta_len);
    gm2vrt_air_module_destroy(mod_ptr);

    // 3. Fail-closed validation for malformed compute stageInputDescriptor fields.
    let bad_reserved = GarnetxV4VertexDescriptor {
        reserved: 1u32 << 9, // invalid reserved bit
        ..vdesc
    };
    let bad_index_buf = GarnetxV4VertexDescriptor {
        reserved: 31u32, // indexBufferIndex == 31 out of range
        ..vdesc
    };
    for bad in [&bad_reserved, &bad_index_buf] {
        let opts_bad = GarnetxV4CompileOptions {
            vertex_descriptor: bad,
            ..GarnetxV4CompileOptions::default()
        };
        err.fill(0);
        let rc_bad = gm2vrt_shader_translate_stage(
            bitcode.as_ptr(),
            bitcode.len(),
            entry.as_ptr(),
            entry.len(),
            ptr::null(),
            0,
            &profile,
            &opts_bad,
            &mut spv_ptr,
            &mut spv_len,
            &mut meta_ptr,
            &mut meta_len,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(
            rc_bad, GARNETX_RC_BAD_ARGS,
            "malformed stageInputDescriptor reserved={:#x} must fail with BAD_ARGS",
            bad.reserved
        );
    }
}

#[test]
fn cycles_metalrt_five_kernels_link_fourteen_intersection_mtlbs_and_validate() {
    let Ok(dir_str) = std::env::var("GARNET_CYCLES_AIR_DIR") else {
        return;
    };
    let dir = Path::new(&dir_str);
    if !dir.is_dir() {
        return;
    }
    let kernels = [
        "cycles_metal_integrator_intersect_closest",
        "cycles_metal_integrator_intersect_dedicated_light",
        "cycles_metal_integrator_intersect_shadow",
        "cycles_metal_integrator_intersect_subsurface",
        "cycles_metal_integrator_intersect_volume_stack",
    ];
    let mut isect_files: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("air")
                && p.file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.starts_with("__intersection__"))
        })
        .map(|p| {
            let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
            (stem, std::fs::read(&p).unwrap())
        })
        .collect();
    isect_files.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        isect_files.len(),
        14,
        "expected all 14 Cycles __intersection__*.air files"
    );

    let linked_mods: Vec<GarnetxV4LinkedModule> = isect_files
        .iter()
        .map(|(sym, data)| GarnetxV4LinkedModule {
            symbol: sym.as_ptr(),
            symbol_len: sym.len(),
            air: data.as_ptr(),
            air_len: data.len(),
        })
        .collect();

    let mut profile = GarnetxV4DeviceProfile::default_radv();
    profile.feature_flags = (1u64 << 62) - 1;
    let opts = GarnetxV4CompileOptions {
        flags: GARNETX_V4_OPT_RT_CURVES | GARNETX_V4_OPT_RT_MOTION | GARNETX_V4_OPT_RT_IFT,
        ..GarnetxV4CompileOptions::default()
    };

    for k in kernels {
        let path = dir.join(format!("{k}.air"));
        let bytes = std::fs::read(&path).unwrap();
        let mut spv_ptr = ptr::null_mut();
        let mut spv_len = 0usize;
        let mut meta_ptr = ptr::null_mut();
        let mut meta_len = 0usize;
        let mut err = [0i8; 1024];
        let rc = gm2vrt_shader_translate_stage(
            bytes.as_ptr(),
            bytes.len(),
            k.as_ptr(),
            k.len(),
            linked_mods.as_ptr(),
            linked_mods.len(),
            &profile,
            &opts,
            &mut spv_ptr,
            &mut spv_len,
            &mut meta_ptr,
            &mut meta_len,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, GARNETX_RC_OK, "{k} failed: {}", err_str(&err));
        let spv = unsafe { slice::from_raw_parts(spv_ptr, spv_len) };
        run_spirv_val(spv);
        free_bytes(spv_ptr, spv_len);
        free_bytes(meta_ptr, meta_len);
    }
}
