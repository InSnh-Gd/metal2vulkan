// SPDX-License-Identifier: LGPL-3.0-or-later
//! Integration tests for unified `garnet-m2vrt` pipeline compilation (full `metal2vulkan` descriptor parity +
//! canonical `VariantKey` JSON specialization + `v5_runtime_facts` metadata + `spirv-val`).

use std::ffi::CStr;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::ptr;
use std::slice;

use garnet_m2vrt::device_profile::{
    FEAT_ATTACHMENT_FEEDBACK_LOOP, FEAT_DYNAMIC_RENDERING_LOCAL_READ,
    FEAT_FRAGMENT_SHADER_BARYCENTRIC, FEAT_FRAGMENT_SHADER_PIXEL_INTERLOCK, FEAT_MESH_SHADER,
    FEAT_SHADER_RESOURCE_RESIDENCY, FEAT_TESSELLATION,
};
use garnet_m2vrt::{
    gm2vrt_abi_version, gm2vrt_bytes_free, gm2vrt_air_module_create, gm2vrt_air_module_destroy,
    gm2vrt_pipeline_compile_compute, gm2vrt_pipeline_compile_mesh,
    gm2vrt_pipeline_compile_render, gm2vrt_pipeline_compile_tile, gm2vrt_pipeline_profile_fingerprint,
    gm2vrt_pipeline_variant_digest, GarnetxV5ColorAttachment, GarnetxV5ComputePipelineDesc,
    GarnetxV5DeviceProfile, GarnetxV5MeshPipelineDesc, GarnetxV5PrivateRenderState,
    GarnetxV5RenderPipelineDesc, GarnetxV5StageSpec, GarnetxV5TilePipelineDesc,
    GARNETX_RC_BAD_ARGS, GARNETX_RC_OK, GARNETX_RC_REFUSED, GARNETX_V4_OPT_PARTIAL_THREADGROUPS,
    GARNETX_V5_ABI_VERSION,
};

const FACT_SRGB_TEXTURE: u64 = 1 << 0;
const FACT_SRGB_STORAGE: u64 = 1 << 1;
const FACT_SIMDGROUP_EMULATION: u64 = 1 << 10;
const FACT_DEPTH_CLAMP_RANGE: u64 = 1 << 12;
const FACT_ROTATED_WEIGHTS: u64 = 1 << 13;
const FACT_AMPLIFICATION_DRAWS: u64 = 1 << 14;
const FACT_PARTIAL_THREADGROUPS: u64 = 1 << 15;
const FACT_TILE_FUNCTION: u64 = 1 << 22;
const FACT_IMAGEBLOCK_EXPLICIT: u64 = 1 << 23;
const FACT_ZEROED_DROPPED_COLORS: u64 = 1 << 24;
const FACT_QUAD_PRIMITIVE_IDS: u64 = 1 << 25;
const FACT_REGION_VIEWPORTS: u64 = 1 << 27;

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

fn stage_raw(air: &[u8], entry: &[u8]) -> GarnetxV5StageSpec {
    GarnetxV5StageSpec {
        module: ptr::null(),
        air: air.as_ptr(),
        air_len: air.len(),
        entry_name: entry.as_ptr(),
        entry_name_len: entry.len(),
        linked: ptr::null(),
        nlinked: 0,
    }
}

fn compile_compute_helper(
    desc: &GarnetxV5ComputePipelineDesc,
    profile: &GarnetxV5DeviceProfile,
    variant_json: Option<&str>,
) -> (Vec<u8>, serde_json::Value) {
    let (vptr, vlen) = match variant_json {
        Some(s) => (s.as_ptr(), s.len()),
        None => (ptr::null(), 0),
    };
    let mut spv_ptr = ptr::null_mut();
    let mut spv_len = 0usize;
    let mut meta_ptr = ptr::null_mut();
    let mut meta_len = 0usize;
    let mut err = [0i8; 1024];

    let rc = gm2vrt_pipeline_compile_compute(
        desc,
        profile,
        vptr,
        vlen,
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
        "compile_compute failed: {}",
        err_str(&err)
    );
    let spv = unsafe { slice::from_raw_parts(spv_ptr, spv_len) }.to_vec();
    let meta: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(meta_ptr, meta_len) })
            .expect("valid compute meta JSON");
    free_bytes(spv_ptr, spv_len);
    free_bytes(meta_ptr, meta_len);
    (spv, meta)
}

fn compile_render_helper(
    desc: &GarnetxV5RenderPipelineDesc,
    profile: &GarnetxV5DeviceProfile,
    variant_json: Option<&str>,
) -> (Vec<u8>, Option<Vec<u8>>, serde_json::Value) {
    let (vptr, vlen) = match variant_json {
        Some(s) => (s.as_ptr(), s.len()),
        None => (ptr::null(), 0),
    };
    let mut vs_ptr = ptr::null_mut();
    let mut vs_len = 0usize;
    let mut fs_ptr = ptr::null_mut();
    let mut fs_len = 0usize;
    let mut meta_ptr = ptr::null_mut();
    let mut meta_len = 0usize;
    let mut err = [0i8; 1024];

    let rc = gm2vrt_pipeline_compile_render(
        desc,
        profile,
        vptr,
        vlen,
        &mut vs_ptr,
        &mut vs_len,
        &mut fs_ptr,
        &mut fs_len,
        &mut meta_ptr,
        &mut meta_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(
        rc,
        GARNETX_RC_OK,
        "compile_render failed: {}",
        err_str(&err)
    );
    let vs = unsafe { slice::from_raw_parts(vs_ptr, vs_len) }.to_vec();
    let fs = if !fs_ptr.is_null() && fs_len > 0 {
        Some(unsafe { slice::from_raw_parts(fs_ptr, fs_len) }.to_vec())
    } else {
        None
    };
    let meta: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(meta_ptr, meta_len) })
            .expect("valid render meta JSON");
    free_bytes(vs_ptr, vs_len);
    if !fs_ptr.is_null() {
        free_bytes(fs_ptr, fs_len);
    }
    free_bytes(meta_ptr, meta_len);
    (vs, fs, meta)
}

fn full_radv_v5_profile() -> GarnetxV5DeviceProfile {
    let mut p = GarnetxV5DeviceProfile::default_radv();
    p.feature_flags_lo |= FEAT_MESH_SHADER
        | FEAT_TESSELLATION
        | FEAT_FRAGMENT_SHADER_BARYCENTRIC
        | FEAT_SHADER_RESOURCE_RESIDENCY
        | FEAT_DYNAMIC_RENDERING_LOCAL_READ
        | FEAT_ATTACHMENT_FEEDBACK_LOOP
        | FEAT_FRAGMENT_SHADER_PIXEL_INTERLOCK;
    p
}

#[test]
fn v5_coexists_with_v4_and_fingerprints_and_variant_digest_are_deterministic() {
    assert_eq!(gm2vrt_abi_version(), 2);
    assert_eq!(GARNETX_V5_ABI_VERSION, 5);

    let p0 = GarnetxV5DeviceProfile::default_radv();
    let p1 = full_radv_v5_profile();
    let mut fp0 = [0u8; 32];
    let mut fp1 = [0u8; 32];
    let mut err = [0i8; 256];

    assert_eq!(
        gm2vrt_pipeline_profile_fingerprint(&p0, fp0.as_mut_ptr(), err.as_mut_ptr(), err.len()),
        GARNETX_RC_OK
    );
    assert_eq!(
        gm2vrt_pipeline_profile_fingerprint(&p1, fp1.as_mut_ptr(), err.as_mut_ptr(), err.len()),
        GARNETX_RC_OK
    );
    assert_ne!(
        fp0, fp1,
        "mesh/barycentric features must alter v5 profile fingerprint"
    );

    // Bad profile version/hi bits rejected fail-closed.
    let mut bad = p0;
    bad.feature_flags_hi = 1;
    assert_eq!(
        gm2vrt_pipeline_profile_fingerprint(&bad, fp0.as_mut_ptr(), err.as_mut_ptr(), err.len()),
        GARNETX_RC_BAD_ARGS
    );

    // Variant digest determinism across empty/null and native vs compact encodings.
    let mut d_null = [0u8; 32];
    let mut d_empty = [0u8; 32];
    assert_eq!(
        gm2vrt_pipeline_variant_digest(
            ptr::null(),
            0,
            d_null.as_mut_ptr(),
            err.as_mut_ptr(),
            err.len()
        ),
        GARNETX_RC_OK
    );
    let empty_obj = b"{}";
    assert_eq!(
        gm2vrt_pipeline_variant_digest(
            empty_obj.as_ptr(),
            empty_obj.len(),
            d_empty.as_mut_ptr(),
            err.as_mut_ptr(),
            err.len()
        ),
        GARNETX_RC_OK
    );
    assert_eq!(d_null, d_empty);

    let vj_a = br#"{"psb_slots":[{"stage":"Kernel","class":"Buffer","index":0}]}"#;
    let vj_b = br#"{"psb_slots":[[2,0,0]]}"#;
    let mut da = [0u8; 32];
    let mut db = [0u8; 32];
    assert_eq!(
        gm2vrt_pipeline_variant_digest(
            vj_a.as_ptr(),
            vj_a.len(),
            da.as_mut_ptr(),
            err.as_mut_ptr(),
            err.len()
        ),
        GARNETX_RC_OK
    );
    assert_eq!(
        gm2vrt_pipeline_variant_digest(
            vj_b.as_ptr(),
            vj_b.len(),
            db.as_mut_ptr(),
            err.as_mut_ptr(),
            err.len()
        ),
        GARNETX_RC_OK
    );
    assert_eq!(da, db);
    assert_ne!(da, d_null);

    let invalid = br#"{"not_a_real_variant_field":true}"#;
    assert_eq!(
        gm2vrt_pipeline_variant_digest(
            invalid.as_ptr(),
            invalid.len(),
            da.as_mut_ptr(),
            err.as_mut_ptr(),
            err.len()
        ),
        GARNETX_RC_BAD_ARGS
    );
}

#[test]
fn v5_compute_module_handle_and_descriptor_options_validate() {
    let bc = assemble_fixture("sampling");
    let mut err = [0i8; 512];
    let mut module_handle = ptr::null_mut();
    assert_eq!(
        gm2vrt_air_module_create(
            bc.as_ptr(),
            bc.len(),
            &mut module_handle,
            err.as_mut_ptr(),
            err.len()
        ),
        GARNETX_RC_OK
    );

    let entry = b"sample_level";
    let mut desc = GarnetxV5ComputePipelineDesc::default();
    desc.kernel = GarnetxV5StageSpec {
        module: module_handle,
        air: ptr::null(),
        air_len: 0,
        entry_name: entry.as_ptr(),
        entry_name_len: entry.len(),
        linked: ptr::null(),
        nlinked: 0,
    };
    desc.max_total_threads_per_threadgroup = 256;
    desc.tg_size_is_multiple_of_exec_width = 1;
    desc.support_icb = 1;
    desc.flags = GARNETX_V4_OPT_PARTIAL_THREADGROUPS;

    let profile = GarnetxV5DeviceProfile::default_radv();
    let (spv, meta) = compile_compute_helper(&desc, &profile, None);
    run_spirv_val(&spv);
    assert_eq!(meta["abi_version"], 4);
    assert_eq!(meta["kind"], "compute");
    let facts = &meta["v5_runtime_facts"];
    let mask = facts["mask"].as_u64().expect("v5_runtime_facts.mask");
    assert_ne!(mask & FACT_PARTIAL_THREADGROUPS, 0);
    assert_ne!(mask & FACT_SRGB_TEXTURE, 0);

    gm2vrt_air_module_destroy(module_handle);
}

/// A kernel that observes `sparse_color::resident()` states spec key kind 12 for each such texture,
/// which the driver specializes from `MTLTexture.isSparse`; a device without
/// `shaderResourceResidency`, and a kernel that observes none, state no such key.
#[test]
fn v5_sparse_residency_kernels_state_the_sparse_texture_key() {
    let sparse_keys = |stem: &str, entry: &[u8], features: u64| -> Vec<(u64, u64)> {
        let bc = assemble_fixture(stem);
        let mut desc = GarnetxV5ComputePipelineDesc::default();
        desc.kernel = stage_raw(&bc, entry);
        let mut profile = GarnetxV5DeviceProfile::default_radv();
        profile.feature_flags_lo &= !FEAT_SHADER_RESOURCE_RESIDENCY;
        profile.feature_flags_lo |= features;
        let (spv, meta) = compile_compute_helper(&desc, &profile, None);
        run_spirv_val(&spv);
        let spec = meta["bind_plan"]["stages"][0]["spec"].as_array().unwrap();
        spec.iter()
            .filter(|s| s["kind"] == 12)
            .map(|s| {
                (
                    s["index"].as_u64().unwrap(),
                    s["default_val"].as_u64().unwrap(),
                )
            })
            .collect()
    };
    let residency = FEAT_SHADER_RESOURCE_RESIDENCY;
    let sparse = ("a2_sparse_status", b"a2_sparse_status".as_slice());
    assert_eq!(sparse_keys(sparse.0, sparse.1, residency), [(0, 0), (1, 0)]);
    assert_eq!(sparse_keys(sparse.0, sparse.1, 0), []);
    assert_eq!(sparse_keys("sampling", b"sample_level", residency), []);
}

#[test]
fn v5_tile_pipeline_and_kept_imageblock_variant_validate() {
    let bc = assemble_fixture("rdw_tile_kept");
    let profile = GarnetxV5DeviceProfile::default_radv();

    let mut desc = GarnetxV5TilePipelineDesc::default();
    desc.tile = stage_raw(&bc, b"rdw_tile_kept_fill_dump");
    desc.color_formats[0] = 53; // R32Uint
    desc.threadgroup_size_matches_tile_size = 1;

    let compile_tile = |variant: Option<&str>| -> (Vec<u8>, serde_json::Value) {
        let (vptr, vlen) = match variant {
            Some(s) => (s.as_ptr(), s.len()),
            None => (ptr::null(), 0),
        };
        let mut spv_ptr = ptr::null_mut();
        let mut spv_len = 0usize;
        let mut meta_ptr = ptr::null_mut();
        let mut meta_len = 0usize;
        let mut err = [0i8; 1024];
        let rc = gm2vrt_pipeline_compile_tile(
            &desc,
            &profile,
            vptr,
            vlen,
            &mut spv_ptr,
            &mut spv_len,
            &mut meta_ptr,
            &mut meta_len,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, GARNETX_RC_OK, "compile_tile failed: {}", err_str(&err));
        let spv = unsafe { slice::from_raw_parts(spv_ptr, spv_len) }.to_vec();
        let meta: serde_json::Value =
            serde_json::from_slice(unsafe { slice::from_raw_parts(meta_ptr, meta_len) })
                .expect("valid tile meta JSON");
        free_bytes(spv_ptr, spv_len);
        free_bytes(meta_ptr, meta_len);
        (spv, meta)
    };

    let (base_spv, base_meta) = compile_tile(None);
    run_spirv_val(&base_spv);
    assert_eq!(base_meta["kind"], "tile");
    let base_facts = &base_meta["v5_runtime_facts"];
    let mask = base_facts["mask"].as_u64().unwrap();
    assert_ne!(mask & FACT_TILE_FUNCTION, 0);
    assert_ne!(mask & FACT_IMAGEBLOCK_EXPLICIT, 0);
    assert!(base_facts["tile_imageblock_bytes"].as_u64().unwrap() >= 16);

    let (kept_spv, _kept_meta) = compile_tile(Some(r#"{"kept_imageblock_bytes": 8}"#));
    run_spirv_val(&kept_spv);
    assert_ne!(
        base_spv, kept_spv,
        "kept_imageblock_bytes variant must emit distinct specialized SPIR-V"
    );
}

#[test]
fn v5_mesh_pipeline_object_mesh_fragment_validates_all_three_stages() {
    let bc = assemble_fixture("mesh_order");
    let profile = full_radv_v5_profile();

    let mut desc = GarnetxV5MeshPipelineDesc::default();
    desc.object = stage_raw(&bc, b"mesh_order_object");
    desc.mesh = stage_raw(&bc, b"mesh_order_mesh");
    desc.fragment = stage_raw(&bc, b"mesh_order_fragment");
    desc.color_attachments[0] = GarnetxV5ColorAttachment::with_format(123); // RGBA32Uint
    desc.color_attachments[1] = GarnetxV5ColorAttachment::with_format(123); // RGBA32Uint
    desc.color_attachments[2] = GarnetxV5ColorAttachment::with_format(80); // BGRA8Unorm
    desc.max_total_threads_per_object_tg = 64;
    desc.max_total_threads_per_mesh_tg = 32;
    desc.max_total_threadgroups_per_mesh_grid = 16;
    desc.payload_memory_length = 64;

    let mut obj_ptr = ptr::null_mut();
    let mut obj_len = 0usize;
    let mut mesh_ptr = ptr::null_mut();
    let mut mesh_len = 0usize;
    let mut frag_ptr = ptr::null_mut();
    let mut frag_len = 0usize;
    let mut meta_ptr = ptr::null_mut();
    let mut meta_len = 0usize;
    let mut err = [0i8; 1024];

    let rc = gm2vrt_pipeline_compile_mesh(
        &desc,
        &profile,
        ptr::null(),
        0,
        &mut obj_ptr,
        &mut obj_len,
        &mut mesh_ptr,
        &mut mesh_len,
        &mut frag_ptr,
        &mut frag_len,
        &mut meta_ptr,
        &mut meta_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(rc, GARNETX_RC_OK, "compile_mesh failed: {}", err_str(&err));

    let obj_spv = unsafe { slice::from_raw_parts(obj_ptr, obj_len) }.to_vec();
    let mesh_spv = unsafe { slice::from_raw_parts(mesh_ptr, mesh_len) }.to_vec();
    let frag_spv = unsafe { slice::from_raw_parts(frag_ptr, frag_len) }.to_vec();
    let meta: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(meta_ptr, meta_len) })
            .expect("valid mesh meta JSON");

    free_bytes(obj_ptr, obj_len);
    free_bytes(mesh_ptr, mesh_len);
    free_bytes(frag_ptr, frag_len);
    free_bytes(meta_ptr, meta_len);

    run_spirv_val(&obj_spv);
    run_spirv_val(&mesh_spv);
    run_spirv_val(&frag_spv);

    assert_eq!(meta["kind"], "mesh");
    assert_eq!(meta["v5_runtime_facts"]["payload_bytes"], 64);
    assert_eq!(meta["v5_runtime_facts"]["color_write_mask"], 0b111);
    let stages = meta["bind_plan"]["stages"].as_array().unwrap();
    assert_eq!(stages.len(), 3);
    assert_eq!(stages[0]["stage"], 3); // Object
    assert_eq!(stages[1]["stage"], 4); // Mesh
    assert_eq!(stages[2]["stage"], 1); // Fragment
}

#[test]
fn v5_render_full_descriptor_and_private_render_state_validate() {
    // 1) Per-attachment blend + write_mask + PrivateRenderState (sample_mask + alpha_test)
    let bc = assemble_fixture("psc_sample_coverage");
    let profile = full_radv_v5_profile();

    let mut desc = GarnetxV5RenderPipelineDesc::default();
    desc.vertex = stage_raw(&bc, b"psc_vertex");
    desc.fragment = stage_raw(&bc, b"psc_early");
    let mut ca = GarnetxV5ColorAttachment::with_format(80); // BGRA8Unorm
    ca.blending_enabled = 1;
    ca.src_rgb = 4; // SourceAlpha
    ca.dst_rgb = 5; // OneMinusSourceAlpha
    ca.rgb_op = 0; // Add
    ca.write_mask = 0xE; // RGB only (no alpha)
    desc.color_attachments[0] = ca;
    desc.raster_sample_count = 4;
    desc.alpha_to_coverage = 1;
    desc.input_primitive_topology = 3; // Triangle
    desc.texture_write_rounding_mode = 2; // NearestEven

    let mut priv_state = GarnetxV5PrivateRenderState::default();
    priv_state.sample_mask = 0x5;
    priv_state.alpha_test_enabled = 1;
    priv_state.alpha_test_function = 4; // Greater
    priv_state.open_gl_mode_enabled = 1;
    desc.private_state = &priv_state;

    let (vs, fs, meta) = compile_render_helper(&desc, &profile, None);
    run_spirv_val(&vs);
    run_spirv_val(fs.as_ref().expect("fragment SPIR-V"));
    assert_eq!(meta["kind"], "render");
    assert_eq!(meta["v5_runtime_facts"]["color_write_mask"], 1);

    // 2) Fragment depth compare clamp mask (PrivateRenderState::fragment_depth_compare_clamp_mask)
    let pdc_bc = assemble_fixture("pdc_compare_clamp");
    let mut pdc_desc = GarnetxV5RenderPipelineDesc::default();
    pdc_desc.vertex = stage_raw(&pdc_bc, b"pdc_vertex");
    pdc_desc.fragment = stage_raw(&pdc_bc, b"pdc_slot");
    pdc_desc.color_attachments[0] = GarnetxV5ColorAttachment::with_format(80);
    let mut pdc_priv = GarnetxV5PrivateRenderState::default();
    pdc_priv.fragment_depth_compare_clamp_mask = 1 << 0;
    pdc_desc.private_state = &pdc_priv;
    let (pdc_vs, pdc_fs, _) = compile_render_helper(&pdc_desc, &profile, None);
    run_spirv_val(&pdc_vs);
    run_spirv_val(pdc_fs.as_ref().expect("pdc fragment SPIR-V"));
}

#[test]
fn v5_extended_range_bgra10_xr_srgb_storage_and_swizzled_storage_variants() {
    let profile = GarnetxV5DeviceProfile::default_radv();

    // 1) BGRA10_XR / BGR10_XR / RGB10A8_2P_XR10 extended_range on rrp_swizzled_storage
    let sw_bc = assemble_fixture("rrp_swizzled_storage");
    let mut read_desc = GarnetxV5ComputePipelineDesc::default();
    read_desc.kernel = stage_raw(&sw_bc, b"rrp_sw_read_f");

    let (base_spv, base_meta) = compile_compute_helper(&read_desc, &profile, None);
    run_spirv_val(&base_spv);
    assert_ne!(
        base_meta["v5_runtime_facts"]["mask"].as_u64().unwrap() & FACT_SRGB_TEXTURE,
        0,
        "sampled float texture must surface FACT_SRGB_TEXTURE slot for BGRA10_XR detection"
    );

    let (xr_spv, _) = compile_compute_helper(
        &read_desc,
        &profile,
        Some(
            r#"{"extended_range":[[{"stage":"Kernel","class":"Texture","index":0},{"Bgra10":{"srgb":false}}]]}"#,
        ),
    );
    run_spirv_val(&xr_spv);
    assert_ne!(
        base_spv, xr_spv,
        "BGRA10_XR extended_range must specialize SPIR-V"
    );

    // Compact raw MTLPixelFormat 552 (BGRA10_XR) must produce byte-identical SPIR-V.
    let (xr_raw_spv, _) = compile_compute_helper(
        &read_desc,
        &profile,
        Some(r#"{"extended_range":[[[2,1,0],552]]}"#),
    );
    assert_eq!(xr_spv, xr_raw_spv);

    // BGR10_XR (554) and two-plane XR10 sRGB also specialize cleanly and validate.
    let (bgr10_spv, _) = compile_compute_helper(
        &read_desc,
        &profile,
        Some(r#"{"extended_range":[[[2,1,0],554]]}"#),
    );
    run_spirv_val(&bgr10_spv);
    assert_ne!(base_spv, bgr10_spv);

    let (planes_spv, _) = compile_compute_helper(
        &read_desc,
        &profile,
        Some(
            r#"{"extended_range":[[{"stage":"Kernel","class":"Texture","index":0},{"Planes":{"srgb":true}}]]}"#,
        ),
    );
    run_spirv_val(&planes_spv);
    assert_ne!(base_spv, planes_spv);

    // 2) srgb_storage on rrp_sw_rwread_f (hardware VkImageView handles swizzle under identity domains)
    let mut rw_desc = GarnetxV5ComputePipelineDesc::default();
    rw_desc.kernel = stage_raw(&sw_bc, b"rrp_sw_rwread_f");
    let (rw_base, rw_meta) = compile_compute_helper(&rw_desc, &profile, None);
    run_spirv_val(&rw_base);
    let rw_mask = rw_meta["v5_runtime_facts"]["mask"].as_u64().unwrap();
    assert_ne!(rw_mask & FACT_SRGB_STORAGE, 0);

    // 3) srgb_storage on fpv_srgb_storage
    let st_bc = assemble_fixture("fpv_srgb_storage");
    let mut st_desc = GarnetxV5ComputePipelineDesc::default();
    st_desc.kernel = stage_raw(&st_bc, b"fpv_srgb_read_write");
    let (st_base, st_meta) = compile_compute_helper(&st_desc, &profile, None);
    run_spirv_val(&st_base);
    let st_mask = st_meta["v5_runtime_facts"]["mask"].as_u64().unwrap();
    assert_ne!(st_mask & FACT_SRGB_STORAGE, 0);

    let (st_srgb, _) = compile_compute_helper(
        &st_desc,
        &profile,
        Some(r#"{"srgb_storage":[{"stage":"Kernel","class":"Texture","index":0}]}"#),
    );
    run_spirv_val(&st_srgb);
    assert_ne!(st_base, st_srgb, "srgb_storage must specialize SPIR-V");
}

#[test]
fn v5_dispatch_and_render_variant_keys_and_runtime_facts_validate() {
    let profile = full_radv_v5_profile();

    // 1) Compute dispatch variants: emulated_simdgroups & partial_threadgroups
    let simd_bc = assemble_fixture("a3_simd_fill_modulo");
    let mut cdesc = GarnetxV5ComputePipelineDesc::default();
    cdesc.kernel = stage_raw(&simd_bc, b"a3_simd_fill_modulo");

    let (base_c, _) = compile_compute_helper(&cdesc, &profile, None);
    run_spirv_val(&base_c);

    let (emu_c, emu_meta) =
        compile_compute_helper(&cdesc, &profile, Some(r#"{"emulated_simdgroups":true}"#));
    run_spirv_val(&emu_c);
    assert_ne!(
        emu_meta["v5_runtime_facts"]["mask"].as_u64().unwrap() & FACT_SIMDGROUP_EMULATION,
        0
    );

    let (ptg_c, ptg_meta) =
        compile_compute_helper(&cdesc, &profile, Some(r#"{"partial_threadgroups":true}"#));
    run_spirv_val(&ptg_c);
    assert_ne!(
        ptg_meta["v5_runtime_facts"]["mask"].as_u64().unwrap() & FACT_PARTIAL_THREADGROUPS,
        0
    );

    // 1c) folded_groups: the region comes from the record at push field kind 34 (8 bytes), and the
    // DispatchRegion field (kind 1) is gone.
    let (folded_c, folded_meta) =
        compile_compute_helper(&cdesc, &profile, Some(r#"{"folded_groups":true}"#));
    run_spirv_val(&folded_c);
    let folded_push = folded_meta["bind_plan"]["stages"][0]["push"].as_array().unwrap();
    let kinds: Vec<_> = (folded_push.iter())
        .map(|f| (f["kind"].as_u64().unwrap(), f["size"].as_u64().unwrap()))
        .collect();
    assert!(kinds.contains(&(34, 8)), "{kinds:?}");
    assert!(kinds.iter().all(|k| k.0 != 1), "{kinds:?}");

    // Fail-closed check: RESIDENT_TABLES-only flat_grid on simd kernel returns GARNETX_RC_REFUSED cleanly.
    let mut spv_ptr = ptr::null_mut();
    let mut spv_len = 0usize;
    let mut meta_ptr = ptr::null_mut();
    let mut meta_len = 0usize;
    let mut err = [0i8; 512];
    let flat_json = br#"{"flat_grid":true}"#;
    let rc_flat = gm2vrt_pipeline_compile_compute(
        &cdesc,
        &profile,
        flat_json.as_ptr(),
        flat_json.len(),
        &mut spv_ptr,
        &mut spv_len,
        &mut meta_ptr,
        &mut meta_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(rc_flat, GARNETX_RC_REFUSED);
    assert!(spv_ptr.is_null() && meta_ptr.is_null());

    // 2) Render depth_clamp_range on depth_fill
    let depth_bc = assemble_fixture("depth_fill");
    let mut ddesc = GarnetxV5RenderPipelineDesc::default();
    ddesc.vertex = stage_raw(&depth_bc, b"depth_fill_vertex");
    ddesc.fragment = stage_raw(&depth_bc, b"depth_fill_fragment");
    ddesc.depth_format = 252; // Depth32Float
    let (d_vs, d_fs, d_meta) = compile_render_helper(&ddesc, &profile, None);
    run_spirv_val(&d_vs);
    run_spirv_val(d_fs.as_ref().unwrap());
    assert_eq!(d_meta["v5_runtime_facts"]["writes_depth"], 1);
    assert_ne!(
        d_meta["v5_runtime_facts"]["mask"].as_u64().unwrap() & FACT_DEPTH_CLAMP_RANGE,
        0
    );
    let (_, d_fs_clamp, _) =
        compile_render_helper(&ddesc, &profile, Some(r#"{"depth_clamp_range":true}"#));
    run_spirv_val(d_fs_clamp.as_ref().unwrap());
    assert_ne!(
        d_fs, d_fs_clamp,
        "depth_clamp_range must specialize fragment SPIR-V"
    );

    // 3) Render barycentric rotated_weights + quad_primitive_ids + region_viewports
    //    + zeroed_colors + dropped_colors
    let bary_bc = assemble_fixture("bary_weights");
    let mut rdesc = GarnetxV5RenderPipelineDesc::default();
    rdesc.vertex = stage_raw(&bary_bc, b"bv_vertex");
    rdesc.fragment = stage_raw(&bary_bc, b"bv_weights");
    rdesc.color_attachments[0] = GarnetxV5ColorAttachment::with_format(80); // BGRA8Unorm
    rdesc.color_attachments[1] = GarnetxV5ColorAttachment::with_format(80);
    rdesc.color_attachments[2] = GarnetxV5ColorAttachment::with_format(123); // RGBA32Uint

    let (b_vs, b_fs, b_meta) = compile_render_helper(&rdesc, &profile, None);
    run_spirv_val(&b_vs);
    run_spirv_val(b_fs.as_ref().unwrap());
    assert_eq!(b_meta["v5_runtime_facts"]["reads_barycentric"], 1);
    assert_eq!(b_meta["v5_runtime_facts"]["color_write_mask"], 0b111);
    assert_ne!(
        b_meta["v5_runtime_facts"]["mask"].as_u64().unwrap() & FACT_ROTATED_WEIGHTS,
        0
    );
    assert_ne!(
        b_meta["v5_runtime_facts"]["mask"].as_u64().unwrap() & FACT_QUAD_PRIMITIVE_IDS,
        0
    );

    let (v_vs, v_fs, v_meta) = compile_render_helper(
        &rdesc,
        &profile,
        Some(
            r#"{
                "rotated_weights": true,
                "quad_primitive_ids": true,
                "region_viewports": true,
                "dropped_colors": [1],
                "zeroed_colors": {"3": "BGRA8Unorm"}
            }"#,
        ),
    );
    run_spirv_val(&v_vs);
    run_spirv_val(v_fs.as_ref().unwrap());
    assert_ne!(b_vs, v_vs);
    assert_ne!(b_fs, v_fs);
    let v_mask = v_meta["v5_runtime_facts"]["mask"].as_u64().unwrap();
    assert_ne!(v_mask & FACT_ROTATED_WEIGHTS, 0);
    assert_ne!(v_mask & FACT_QUAD_PRIMITIVE_IDS, 0);
    assert_ne!(v_mask & FACT_REGION_VIEWPORTS, 0);
    assert_ne!(v_mask & FACT_ZEROED_DROPPED_COLORS, 0);

    // Fail-closed check: IdentityDomains refuses replay_bindings cleanly (GARNETX_RC_REFUSED).
    let replay_json = br#"{"replay_bindings":true}"#;
    let mut vs_ptr = ptr::null_mut();
    let mut vs_len = 0usize;
    let mut fs_ptr = ptr::null_mut();
    let mut fs_len = 0usize;
    let rc_replay = gm2vrt_pipeline_compile_render(
        &rdesc,
        &profile,
        replay_json.as_ptr(),
        replay_json.len(),
        &mut vs_ptr,
        &mut vs_len,
        &mut fs_ptr,
        &mut fs_len,
        &mut meta_ptr,
        &mut meta_len,
        err.as_mut_ptr(),
        err.len(),
    );
    assert_eq!(rc_replay, GARNETX_RC_REFUSED);
    assert!(vs_ptr.is_null() && fs_ptr.is_null() && meta_ptr.is_null());

    // 4) Render amplification_draws on rt6_amplified
    let amp_bc = assemble_fixture("rt6_amplified");
    let mut adesc = GarnetxV5RenderPipelineDesc::default();
    adesc.vertex = stage_raw(&amp_bc, b"rt6_amplified_layered_vertex");
    adesc.fragment = stage_raw(&amp_bc, b"rt6_amplified_layered_fragment");
    adesc.color_attachments[0] = GarnetxV5ColorAttachment::with_format(53); // R32Uint
    adesc.max_vertex_amplification_count = 2;

    let (a_vs, a_fs, a_meta) = compile_render_helper(
        &adesc,
        &profile,
        Some(r#"{"amplification_draws":{"layered":true,"viewports":true}}"#),
    );
    run_spirv_val(&a_vs);
    run_spirv_val(a_fs.as_ref().unwrap());
    assert_ne!(
        a_meta["v5_runtime_facts"]["mask"].as_u64().unwrap() & FACT_AMPLIFICATION_DRAWS,
        0
    );
}

#[test]
fn v5_render_accepts_private_logic_op_and_alpha_to_one_on_default_radv() {
    let profile = GarnetxV5DeviceProfile::default_radv();
    let bc = assemble_fixture("psc_sample_coverage");
    let mut ps = GarnetxV5PrivateRenderState::default();
    ps.logic_operation_enabled = 1;
    ps.logic_operation = 6; // VkLogicOp::XOR / MTLLogicOperationXor

    let mut desc = GarnetxV5RenderPipelineDesc::default();
    desc.vertex = stage_raw(&bc, b"psc_vertex");
    desc.fragment = stage_raw(&bc, b"psc_early");
    desc.color_attachments[0] = GarnetxV5ColorAttachment::with_format(80); // BGRA8Unorm
    desc.raster_sample_count = 4;
    desc.alpha_to_one = 1;
    desc.private_state = &ps;

    let (vs, fs, _meta) = compile_render_helper(&desc, &profile, None);
    assert!(!vs.is_empty());
    assert!(fs.is_some());
    run_spirv_val(&vs);
    run_spirv_val(fs.as_ref().unwrap());
}
