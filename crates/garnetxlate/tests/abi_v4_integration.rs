// SPDX-License-Identifier: LGPL-3.0-or-later
//! Integration tests for `garnetxlate` ABI v4:
//! - Compute pipeline translation + `spirv-val`
//! - Render pipeline (vertex + fragment) translation + `spirv-val`
//! - Standalone stage translation + `spirv-val`
//! - `garnetx_v4_specialize_spirv` dynamic `SpecKey` specialization + `spirv-val`
//! - `garnetx_v4_texture_word` / `garnetx_v4_sampler_word` bit-exact parity with `resource_words.tsv`
//! - `garnetx_v4_inspect_air` detection of `uses_multi_level_rt` + `max_rt_levels`

use std::ffi::CStr;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::ptr;
use std::slice;

use garnetxlate::device_profile::{
    FEAT_ACCEL_STRUCT, FEAT_COOPERATIVE_MATRIX, FEAT_MULTI_LEVEL_RT, FEAT_RAY_QUERY,
    FEAT_SHADER_BFLOAT16, FEAT_SHADER_FLOAT8,
};
use garnetxlate::{
    garnetx_abi_version, garnetx_free, garnetx_v4_inspect_air, garnetx_v4_lower_rt_raygen,
    garnetx_v4_lower_rt_stage, garnetx_v4_profile_fingerprint, garnetx_v4_rt_pipeline_profile,
    garnetx_v4_sampler_word, garnetx_v4_specialize_spirv, garnetx_v4_texture_word,
    garnetx_v4_translate_matmul2d, garnetx_v4_translate_render, garnetx_v4_translate_stage,
    GarnetxV4CompileOptions, GarnetxV4DeviceProfile, GarnetxV4LinkedModule,
    GarnetxV4VertexAttribute, GarnetxV4VertexBufferLayout, GarnetxV4VertexDescriptor, GARNETX_RC_OK,
    GARNETX_RC_REFUSED, GARNETX_V4_OPT_RT_CURVES, GARNETX_V4_OPT_RT_IFT, GARNETX_V4_OPT_RT_MOTION,
    GARNETX_V4_OPT_STANDALONE_STAGE,
};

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
    assert_eq!(garnetx_abi_version(), 4);
    let bitcode = assemble_fixture("sampling");
    let entry = b"sample_level";
    let profile = GarnetxV4DeviceProfile::default_radv();
    let opts = GarnetxV4CompileOptions::default();

    let mut spv_ptr = ptr::null_mut();
    let mut spv_len = 0usize;
    let mut meta_ptr = ptr::null_mut();
    let mut meta_len = 0usize;
    let mut err = [0i8; 512];

    let rc = garnetx_v4_translate_stage(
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
    assert_eq!(rc, GARNETX_RC_OK, "translate_stage failed: {}", err_str(&err));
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
    let mut wopts = GarnetxV4CompileOptions::default();
    wopts.flags = garnetxlate::GARNETX_V4_OPT_WIDE_BUFFERS;
    let mut wspv_ptr = ptr::null_mut();
    let mut wspv_len = 0usize;
    let mut wmeta_ptr = ptr::null_mut();
    let mut wmeta_len = 0usize;
    let wrc = garnetx_v4_translate_stage(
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
    assert_eq!(wrc, GARNETX_RC_OK, "wide translate_stage failed: {}", err_str(&err));
    run_spirv_val(unsafe { slice::from_raw_parts(wspv_ptr, wspv_len) });
    let wmeta: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(wmeta_ptr, wmeta_len) }).unwrap();
    assert_eq!(wmeta["bind_plan"]["set0"].as_array().unwrap().len(), 0);
    garnetx_free(wspv_ptr, wspv_len);
    garnetx_free(wmeta_ptr, wmeta_len);

    // Exercise dynamic SpecKey specialization via garnetx_v4_specialize_spirv.
    let mut ids = Vec::new();
    let mut vals = Vec::new();
    if let Some(arr) = meta["stages"][0]["specialization"]["constants"].as_array() {
        for c in arr {
            let id = c["id"].as_u64().unwrap() as u32;
            let key = &c["key"];
            let val = if key == "FlatLocalSize" {
                64u32
            } else if key.get("LocalSize").and_then(|v| v.as_str()) == Some("X")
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
        let rc2 = garnetx_v4_specialize_spirv(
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
        garnetx_free(spec_ptr, spec_len);
    }

    garnetx_free(spv_ptr, spv_len);
    garnetx_free(meta_ptr, meta_len);
}

#[test]
fn render_pipeline_translates_and_validates_with_spirv_val() {
    let bitcode = assemble_fixture("stage_io");
    let vname = b"stage_io_vertex";
    let fname = b"stage_io_fragment";
    let profile = GarnetxV4DeviceProfile::default_radv();
    let mut opts = GarnetxV4CompileOptions::default();
    opts.color_format_count = 3;
    opts.color_formats[0] = 70; // MTLPixelFormatRGBA8Unorm
    opts.color_formats[2] = 123; // MTLPixelFormatRGBA32Uint
    opts.depth_format = 252; // MTLPixelFormatDepth32Float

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
    let rc_f = garnetx_v4_translate_stage(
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
    assert_eq!(rc_f, GARNETX_RC_OK, "standalone frag failed: {}", err_str(&err));
    let fspv = unsafe { slice::from_raw_parts(fspv_ptr, fspv_len) };
    run_spirv_val(fspv);
    garnetx_free(fspv_ptr, fspv_len);
    garnetx_free(meta_ptr, meta_len);

    // Paired render translate on a vertex+fragment fixture (`a2c_coverage`).
    let render_bc = assemble_fixture("a2c_coverage");
    let mut jptr = ptr::null_mut();
    let mut jlen = 0usize;
    let rc_i = garnetx_v4_inspect_air(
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
    let vert_entry = entries
        .iter()
        .find(|e| e["stage"] == "vertex")
        .unwrap()["name"]
        .as_str()
        .unwrap()
        .to_owned();
    let frag_entry = entries
        .iter()
        .find(|e| e["stage"] == "fragment")
        .unwrap()["name"]
        .as_str()
        .unwrap()
        .to_owned();
    garnetx_free(jptr, jlen);
    let _ = vname;

    let mut ropts = GarnetxV4CompileOptions::default();
    ropts.color_format_count = 1;
    ropts.color_formats[0] = 70; // RGBA8Unorm
    let rc_r = garnetx_v4_translate_render(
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
    assert_eq!(rc_r, GARNETX_RC_OK, "translate_render failed: {}", err_str(&err));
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
    garnetx_free(vspv_ptr, vspv_len);
    garnetx_free(fspv_ptr, fspv_len);
    garnetx_free(meta_ptr, meta_len);
}

#[test]
fn resource_words_match_upstream_tsv_bit_for_bit() {
    let tsv_path = repo_root().join("crates/metal2vulkan/tests/resource_words.tsv");
    let text = std::fs::read_to_string(&tsv_path).expect("resource_words.tsv");
    let mut checked = 0usize;
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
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
                let rc = garnetx_v4_texture_word(pf, r, g, b, a, &mut got);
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
                let rc = garnetx_v4_sampler_word(
                    min_f, mag_f, mip_f, sa, ta, ra, border, norm, lo, hi, aniso, cmp, red,
                    &mut got,
                );
                assert_eq!(rc, GARNETX_RC_OK, "sampler line failed: {line}");
                assert_eq!(got, expected, "sampler word mismatch: {line}");
            }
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
        child.stdin.as_mut().unwrap().write_all(text.as_bytes()).unwrap();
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
    child.stdin.as_mut().unwrap().write_all(text.as_bytes()).unwrap();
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
    let rc = garnetx_v4_profile_fingerprint(&p, fp.as_mut_ptr(), err.as_mut_ptr(), err.len());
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
    let rc_i = garnetx_v4_inspect_air(
        bc.as_ptr(),
        bc.len(),
        &mut jptr,
        &mut jlen,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(rc_i, GARNETX_RC_OK, "inspect ml_rt_kernel failed: {}", err_str(&err));
    let json: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(jptr, jlen) }).unwrap();
    assert_eq!(json["capabilities"]["uses_ray_query"], true);
    assert_eq!(json["capabilities"]["uses_multi_level_rt"], true);
    assert_eq!(json["capabilities"]["max_rt_levels"], 3);
    garnetx_free(jptr, jlen);

    // 1. Without FEAT_MULTI_LEVEL_RT: 1-level fallback validates cleanly with upstream spirv-val.
    let mut p_single = p;
    p_single.feature_flags &= !FEAT_MULTI_LEVEL_RT;
    let mut spv_ptr = ptr::null_mut();
    let mut spv_len = 0usize;
    let mut meta_ptr = ptr::null_mut();
    let mut meta_len = 0usize;
    let opts = GarnetxV4CompileOptions::default();
    let rc_s = garnetx_v4_translate_stage(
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
    assert_eq!(rc_s, GARNETX_RC_OK, "translate single-level fallback failed: {}", err_str(&err));
    let spv_s = unsafe { slice::from_raw_parts(spv_ptr, spv_len) };
    run_spirv_val(spv_s);
    garnetx_free(spv_ptr, spv_len);
    garnetx_free(meta_ptr, meta_len);

    // 2. With FEAT_MULTI_LEVEL_RT: emits RADV Rev 1 SPV_AMDX_multi_level_acceleration_structure
    // (Capability 5192 + ops 5197/5198/5199) and records multi-level RT in bind_plan.
    spv_ptr = ptr::null_mut();
    spv_len = 0;
    meta_ptr = ptr::null_mut();
    meta_len = 0;
    let rc_t = garnetx_v4_translate_stage(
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
    assert_eq!(rc_t, GARNETX_RC_OK, "translate ml_rt_kernel failed: {}", err_str(&err));
    let spv = unsafe { slice::from_raw_parts(spv_ptr, spv_len) };
    assert!(spv.len() >= 20 && spv.len() % 4 == 0);
    let words: Vec<u32> = spv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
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
    assert!(has_cap_5192, "expected RayQueryMultiLevelAccelerationStructureAMDX (5192)");
    assert!(ops.contains(&5197), "expected OpRayQueryGetIntersectionInstanceLevelAMDX (5197)");
    assert!(ops.contains(&5198), "expected OpRayQueryGetIntersectionInstanceCustomIndexAtLevelAMDX (5198)");
    assert!(ops.contains(&5199), "expected OpRayQueryGetIntersectionInstanceIdAtLevelAMDX (5199)");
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
    let rc_rg = garnetx_v4_lower_rt_raygen(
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
    garnetx_free(spv_ptr, spv_len);
    garnetx_free(meta_ptr, meta_len);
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
    let mut opts = GarnetxV4CompileOptions::default();
    opts.color_format_count = 1;
    opts.color_formats[0] = 80; // MTLPixelFormatBGRA8Unorm
    opts.vertex_descriptor = &vd;

    let mut vspv = ptr::null_mut();
    let mut vlen = 0usize;
    let mut fspv = ptr::null_mut();
    let mut flen = 0usize;
    let mut meta = ptr::null_mut();
    let mut mlen = 0usize;
    let mut err = [0i8; 512];
    let rc = garnetx_v4_translate_render(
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
    assert_eq!(rc, GARNETX_RC_OK, "vertex descriptor render failed: {}", err_str(&err));
    run_spirv_val(unsafe { slice::from_raw_parts(vspv, vlen) });
    run_spirv_val(unsafe { slice::from_raw_parts(fspv, flen) });
    let mjson: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(meta, mlen) }).unwrap();
    // Shader-side pulling for UChar3Normalized requests vertex buffer 0 push address or vertex binding.
    let vstage = &mjson["bind_plan"]["stages"][0];
    let has_pull_or_vb = !mjson["bind_plan"]["vertex_bindings"].as_array().unwrap().is_empty()
        || vstage["push"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["kind"] == 2 && e["slot_index"] == 0);
    assert!(has_pull_or_vb, "expected vertex binding or shader-pull push field in {mjson}");
    garnetx_free(vspv, vlen);
    garnetx_free(fspv, flen);
    garnetx_free(meta, mlen);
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
    let rc = garnetx_v4_translate_stage(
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
    assert_eq!(st["required_subgroup_size"], 32, "expected Wave32 pin in {st}");
    assert_eq!(st["require_full_subgroups"], 1, "expected full subgroups in {st}");
    assert_eq!(st["allow_varying_subgroup_size"], 0, "VUID-02755: varying must be 0 when pinned");
    garnetx_free(spv, slen);
    garnetx_free(meta, mlen);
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
        let mut opts = GarnetxV4CompileOptions::default();
        opts.flags = flag;
        let mut spv = ptr::null_mut();
        let mut slen = 0usize;
        let mut meta = ptr::null_mut();
        let mut mlen = 0usize;
        let mut err = [0i8; 512];
        let rc = garnetx_v4_translate_stage(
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
            assert!(has_sc, "flag={flag} missing RtSidecarAddress (kind 32) in {mjson}");
        }
        garnetx_free(spv, slen);
        garnetx_free(meta, mlen);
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
        garnetx_v4_rt_pipeline_profile(tri_bc.as_ptr(), tri_bc.len()),
        garnetxlate::rt_pipeline::RT_PROFILE_TRIANGLE_SINGLE
    );
    let mut spv = ptr::null_mut();
    let mut slen = 0usize;
    let mut meta = ptr::null_mut();
    let mut mlen = 0usize;
    let mut err = [0i8; 512];
    let opts = GarnetxV4CompileOptions::default();
    let rc = garnetx_v4_translate_stage(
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
    assert_eq!(rc, GARNETX_RC_OK, "trace_tri translate failed: {}", err_str(&err));
    let mut rg_ptr = ptr::null_mut();
    let mut rg_len = 0usize;
    let rc_rg = garnetx_v4_lower_rt_raygen(
        spv,
        slen,
        0,
        &mut rg_ptr,
        &mut rg_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(rc_rg, GARNETX_RC_OK, "lower_rt_raygen failed: {}", err_str(&err));
    run_spirv_val(unsafe { slice::from_raw_parts(rg_ptr, rg_len) });
    garnetx_free(rg_ptr, rg_len);
    garnetx_free(spv, slen);
    garnetx_free(meta, mlen);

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
    let rc_is = garnetx_v4_lower_rt_stage(
        isect_bc.as_ptr(),
        isect_bc.len(),
        b"bbox_isect".as_ptr(),
        10,
        garnetxlate::rt_pipeline::RT_STAGE_INTERSECTION,
        &p,
        &mut s_ptr,
        &mut s_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(rc_is, GARNETX_RC_OK, "lower_rt_stage(Intersection) failed: {}", err_str(&err));
    run_spirv_val(unsafe { slice::from_raw_parts(s_ptr, s_len) });
    garnetx_free(s_ptr, s_len);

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
    let rc_ah = garnetx_v4_lower_rt_stage(
        ahit_bc.as_ptr(),
        ahit_bc.len(),
        b"tri_anyhit".as_ptr(),
        10,
        garnetxlate::rt_pipeline::RT_STAGE_ANY_HIT,
        &p,
        &mut s_ptr,
        &mut s_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(rc_ah, GARNETX_RC_OK, "lower_rt_stage(AnyHit) failed: {}", err_str(&err));
    run_spirv_val(unsafe { slice::from_raw_parts(s_ptr, s_len) });
    garnetx_free(s_ptr, s_len);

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
    let rc_cb = garnetx_v4_lower_rt_stage(
        call_bc.as_ptr(),
        call_bc.len(),
        b"vis_scale".as_ptr(),
        9,
        garnetxlate::rt_pipeline::RT_STAGE_CALLABLE,
        &p,
        &mut s_ptr,
        &mut s_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(rc_cb, GARNETX_RC_OK, "lower_rt_stage(Callable) failed: {}", err_str(&err));
    run_spirv_val(unsafe { slice::from_raw_parts(s_ptr, s_len) });
    garnetx_free(s_ptr, s_len);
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
        let rc_i = garnetx_v4_inspect_air(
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
        garnetx_free(jptr, jlen);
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
                let rc_t = garnetx_v4_translate_stage(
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
                    garnetx_free(spv_ptr, spv_len);
                    garnetx_free(meta_ptr, meta_len);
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
        garnetx_v4_profile_fingerprint(&profile, fp.as_mut_ptr(), err.as_mut_ptr(), err.len()),
        GARNETX_RC_OK
    );
    let fp_hex: String = fp.iter().map(|b| format!("{b:02x}")).collect();

    // Non-matmul2d kernel and multi-variant raw-buffer matmul2d must fail closed to canon path.
    for (stem, entry) in [("sampling", "sample_level"), ("tns_mm_float", "tns_mm_float")] {
        let bc = assemble_fixture(stem);
        let mut spv = ptr::null_mut();
        let mut spv_len = 0usize;
        let mut meta = ptr::null_mut();
        let mut meta_len = 0usize;
        let rc = unsafe {
            garnetx_v4_translate_matmul2d(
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
        assert_eq!(rc, GARNETX_RC_REFUSED, "expected {stem} to refuse fast path");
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
    let rc = garnetx_v4_translate_stage(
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
    assert_eq!(rc, GARNETX_RC_OK, "translate_stage failed: {}", err_str(&err));
    let meta_json: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(meta, meta_len) }).unwrap();
    assert_eq!(meta_json["profile_fingerprint"], fp_hex);
    garnetx_free(spv, spv_len);
    garnetx_free(meta, meta_len);
}
