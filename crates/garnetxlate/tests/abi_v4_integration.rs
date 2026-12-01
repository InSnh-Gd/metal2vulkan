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

use garnetxlate::device_profile::{FEAT_ACCEL_STRUCT, FEAT_MULTI_LEVEL_RT, FEAT_RAY_QUERY};
use garnetxlate::{
    garnetx_abi_version, garnetx_free, garnetx_v4_inspect_air, garnetx_v4_profile_fingerprint,
    garnetx_v4_sampler_word, garnetx_v4_specialize_spirv, garnetx_v4_texture_word,
    garnetx_v4_translate_render, garnetx_v4_translate_stage, GarnetxV4CompileOptions,
    GarnetxV4DeviceProfile, GarnetxV4LinkedModule, GARNETX_RC_OK,
    GARNETX_V4_OPT_STANDALONE_STAGE,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn assemble_fixture(stem: &str) -> Vec<u8> {
    let ll = repo_root()
        .join("crates/metal2vulkan-validation/fixtures/public/engine")
        .join(format!("{stem}.ll"));
    let out = Command::new("llvm-as")
        .args(["-o", "-"])
        .arg(&ll)
        .output()
        .expect("llvm-as must be on PATH");
    assert!(
        out.status.success(),
        "llvm-as failed on {}: {}",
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
    let mut child = Command::new("llvm-as")
        .args(["-o", "-", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("llvm-as must be on PATH");
    child.stdin.as_mut().unwrap().write_all(text.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "llvm-as failed:\n{}",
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

    // With RayQuery unlocked under IdentityDomains, multi-level RT AIR translates to valid SPIR-V.
    let mut spv_ptr = ptr::null_mut();
    let mut spv_len = 0usize;
    let mut meta_ptr = ptr::null_mut();
    let mut meta_len = 0usize;
    let opts = GarnetxV4CompileOptions::default();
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
    run_spirv_val(spv);
    let meta: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(meta_ptr, meta_len) }).unwrap();
    assert_eq!(meta["uses_multi_level_rt"], true);
    assert_eq!(meta["max_rt_levels"], 3);
    assert_eq!(meta["device_multi_level_rt_enabled"], true);
    garnetx_free(spv_ptr, spv_len);
    garnetx_free(meta_ptr, meta_len);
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
