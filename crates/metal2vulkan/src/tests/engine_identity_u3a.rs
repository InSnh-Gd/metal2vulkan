//! Tests for >2 GiB single-buffer 64-bit addressing and unlocked Metal 3 `IdentityDomains`
//! gates (Object/Mesh stages, Cube-as-Array, Extended-Range, Two-Plane, Swizzle, Sparse).

use std::collections::BTreeMap;

use super::engine_pointer_memory::{assemble, kernel};
use super::engine_word_phases::{identity_profiles, slot_word};
use crate::budget::SPIRV_WORDS;
use crate::device::requirements::VkFeature;
use crate::device::{DevicePolicy, DeviceProfile};
use crate::library::FunctionConstantValues;
use crate::lower::dispatch::region_bytes;
use crate::metal::format::ExtendedRange;
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::interface::PushLoc;
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::sym::{PushField, SlotClass, SlotRef, SpecKey, Stage};
use crate::pipeline::testing::{
    compile_kept, engine_dir, link_and_validate, llvm_assemble, meter, AssembleError,
};
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::testing::check_words_valid;

fn fixture_bc(stem: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(format!("{stem}.ll"))) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(e) => panic!("{stem}: {e:?}"),
    }
}

fn compile_identity(
    bc: &[u8],
    entry: &str,
    p: &DeviceProfile,
    inputs: &LoweringInputs,
) -> Result<std::sync::Arc<crate::library::FunctionArtifact>, crate::error::Error> {
    compile_bitcode(
        bc,
        EntryRef::Name(entry),
        &FunctionConstantValues::defaults(),
        p,
        inputs,
        &mut meter(),
        SPIRV_WORDS,
    )
}

#[test]
fn dynamic_i64_offsets_past_2_gib_and_4_gib_execute_exact_64bit_bda() {
    // Buffer 0 holds two 64-bit byte offsets: [6 GiB, 3 GiB].
    // Kernel reads u32 from buffer 1 at 6 GiB and writes (val ^ 0x5A5A5A5A) to buffer 1 at 3 GiB.
    let body = "  %off0 = load i64, ptr addrspace(1) %b0, align 8
  %p_off1 = getelementptr inbounds i64, ptr addrspace(1) %b0, i64 1
  %off1 = load i64, ptr addrspace(1) %p_off1, align 8
  %p_src = getelementptr inbounds i8, ptr addrspace(1) %b1, i64 %off0
  %v = load i32, ptr addrspace(1) %p_src, align 4
  %out = xor i32 %v, 1515870810
  %p_dst = getelementptr inbounds i8, ptr addrspace(1) %b1, i64 %off1
  store i32 %out, ptr addrspace(1) %p_dst, align 4
";
    let name = "wide_i64_6gib";
    let Some(bc) = assemble(name, &kernel(name, 2, body, "")) else {
        return;
    };
    const OFF_6G: u64 = 6u64 << 30;
    const OFF_3G: u64 = 3u64 << 30;
    const OFF_BUF: u64 = 0x1_0000_0000;
    const BIG_BUF: u64 = 0x10_0000_0000;
    const MAGIC: u32 = 0xCAFE_BABE;

    for (stem, p) in identity_profiles()
        .iter()
        .filter(|(s, _)| s == "lavapipe" || s == "amd-780m-radv")
    {
        let (a, plan, module) =
            compile_kept(&bc, name, p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
        let region = region_bytes([0; 3], [1, 1, 1], [1, 1, 1]).expect("packs");
        for f in &plan.push.fields {
            let PushLoc::Push { offset } = f.loc else {
                panic!("{stem}: {f:?} spilled");
            };
            let o = offset as usize;
            match f.field {
                PushField::SlotGuestBase(s) => {
                    let addr = if s.index == 0 { OFF_BUF } else { BIG_BUF };
                    push[o..o + 8].copy_from_slice(&slot_word(addr).to_le_bytes());
                }
                PushField::DispatchRegion => push[o..o + 32].copy_from_slice(&region),
                _ => panic!("{stem}: unexpected push field {f:?}"),
            }
        }
        let mut off_bytes = Vec::with_capacity(16);
        off_bytes.extend_from_slice(&OFF_6G.to_le_bytes());
        off_bytes.extend_from_slice(&OFF_3G.to_le_bytes());
        let res = Resources {
            buffers: vec![
                Buffer {
                    slot: None,
                    address: Some(OFF_BUF),
                    bytes: off_bytes,
                },
                Buffer {
                    slot: None,
                    address: Some(BIG_BUF + OFF_6G),
                    bytes: MAGIC.to_le_bytes().to_vec(),
                },
                Buffer {
                    slot: None,
                    address: Some(BIG_BUF + OFF_3G),
                    bytes: vec![0u8; 4],
                },
            ],
            push,
            spec: BTreeMap::from(crate::pipeline::threadgroup_constants([1, 1, 1])),
        };
        let got = run(&module, &Config::default(), res)
            .unwrap_or_else(|e| panic!("{stem}: interp: {e}"));
        let written = u32::from_le_bytes(got.buffers[2][0..4].try_into().unwrap());
        assert_eq!(written, MAGIC ^ 0x5A5A_5A5A, "{stem}: 6 GiB -> 3 GiB copy");
    }
}

#[test]
fn constant_offsets_past_2_gib_and_4_gib_execute_exact_64bit_bda() {
    // Constant byte offsets 3 GiB (3221225472) and 6 GiB (6442450944) on the same buffer slot!
    let body = "  %p_src = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 3221225472
  %v = load i32, ptr addrspace(1) %p_src, align 4
  %out = add i32 %v, 7
  %p_dst = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 6442450944
  store i32 %out, ptr addrspace(1) %p_dst, align 4
";
    let name = "wide_const_6gib";
    let Some(bc) = assemble(name, &kernel(name, 1, body, "")) else {
        return;
    };
    const OFF_3G: u64 = 3u64 << 30;
    const OFF_6G: u64 = 6u64 << 30;
    const BIG_BUF: u64 = 0x20_0000_0000;

    for (stem, p) in identity_profiles()
        .iter()
        .filter(|(s, _)| s == "lavapipe" || s == "amd-780m-radv")
    {
        let (a, plan, module) =
            compile_kept(&bc, name, p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
        for f in &plan.push.fields {
            let PushLoc::Push { offset } = f.loc else {
                panic!("{stem}: {f:?} spilled");
            };
            let o = offset as usize;
            match f.field {
                PushField::SlotGuestBase(_) => {
                    push[o..o + 8].copy_from_slice(&slot_word(BIG_BUF).to_le_bytes());
                }
                _ => panic!("{stem}: unexpected push field {f:?}"),
            }
        }
        let res = Resources {
            buffers: vec![
                Buffer {
                    slot: None,
                    address: Some(BIG_BUF + OFF_3G),
                    bytes: 42u32.to_le_bytes().to_vec(),
                },
                Buffer {
                    slot: None,
                    address: Some(BIG_BUF + OFF_6G),
                    bytes: vec![0u8; 4],
                },
            ],
            push,
            spec: BTreeMap::from(crate::pipeline::threadgroup_constants([1, 1, 1])),
        };
        let got = run(&module, &Config::default(), res)
            .unwrap_or_else(|e| panic!("{stem}: interp: {e}"));
        let written = u32::from_le_bytes(got.buffers[1][0..4].try_into().unwrap());
        assert_eq!(written, 49, "{stem}: constant 3 GiB -> 6 GiB");
    }
}

#[test]
fn psb_slots_widens_u32_indexed_buffer_past_4_gib() {
    // uint32 index 0x5000_0000 into u32* => byte offset 0x1_4000_0000 (5 GiB, wraps u32!).
    let body = "  %idx32 = load i32, ptr addrspace(1) %b0, align 4
  %idx64 = zext i32 %idx32 to i64
  %p_src = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %idx64
  %v = load i32, ptr addrspace(1) %p_src, align 4
  store i32 %v, ptr addrspace(1) %b2, align 4
";
    let name = "wide_u32_5gib";
    let Some(bc) = assemble(name, &kernel(name, 3, body, "")) else {
        return;
    };
    const WORD_AT_5G: u32 = 0x5000_0000;
    const OFF_5G: u64 = (WORD_AT_5G as u64) * 4;
    const IDX_BUF: u64 = 0x1_0000_0000;
    const BIG_BUF: u64 = 0x30_0000_0000;
    const OUT_BUF: u64 = 0x2_0000_0000;

    let mut inputs = LoweringInputs::new();
    inputs.psb_slots.insert(SlotRef {
        stage: Stage::Kernel,
        class: SlotClass::Buffer,
        index: 1,
    });

    for (stem, p) in identity_profiles()
        .iter()
        .filter(|(s, _)| s == "lavapipe" || s == "amd-780m-radv")
    {
        let (a, plan, module) =
            crate::pipeline::testing::compile_kept_with(&bc, name, p, &inputs)
                .unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
        for f in &plan.push.fields {
            let PushLoc::Push { offset } = f.loc else {
                panic!("{stem}: {f:?} spilled");
            };
            let o = offset as usize;
            match f.field {
                PushField::SlotGuestBase(s) => {
                    let addr = match s.index {
                        0 => IDX_BUF,
                        1 => BIG_BUF,
                        _ => OUT_BUF,
                    };
                    push[o..o + 8].copy_from_slice(&slot_word(addr).to_le_bytes());
                }
                _ => panic!("{stem}: unexpected push field {f:?}"),
            }
        }
        let res = Resources {
            buffers: vec![
                Buffer {
                    slot: None,
                    address: Some(IDX_BUF),
                    bytes: WORD_AT_5G.to_le_bytes().to_vec(),
                },
                Buffer {
                    slot: None,
                    address: Some(BIG_BUF + OFF_5G),
                    bytes: 0x1357_9BDFu32.to_le_bytes().to_vec(),
                },
                Buffer {
                    slot: None,
                    address: Some(OUT_BUF),
                    bytes: vec![0u8; 4],
                },
            ],
            push,
            spec: BTreeMap::from(crate::pipeline::threadgroup_constants([1, 1, 1])),
        };
        let got = run(&module, &Config::default(), res)
            .unwrap_or_else(|e| panic!("{stem}: interp: {e}"));
        let written = u32::from_le_bytes(got.buffers[2][0..4].try_into().unwrap());
        assert_eq!(written, 0x1357_9BDF, "{stem}: psb_slots u32 index at 5 GiB");
    }
}

#[test]
fn object_and_mesh_stages_compile_under_identity_domains_and_pass_spirv_val() {
    let Some(bc) = fixture_bc("mesh_order") else {
        return;
    };
    let mut checked = 0usize;
    for (stem, p) in identity_profiles() {
        let enabled = p.enabled();
        if !enabled.features.contains(&VkFeature::MeshShader)
            || !enabled.features.contains(&VkFeature::TaskShader)
        {
            continue;
        }
        let inputs = LoweringInputs::new();
        for entry in ["mesh_order_object", "mesh_order_mesh", "mesh_order_solo"] {
            let art = compile_identity(&bc, entry, &p, &inputs)
                .unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            check_words_valid(&art.module.words, &art.module.requirements, &p)
                .unwrap_or_else(|e| panic!("{stem} {entry} spirv-val: {e}"));
        }
        checked += 1;
    }
    assert!(checked > 0, "expected at least one mesh-capable identity profile");
}

#[test]
fn texture_identity_gates_unlocked_cube_extended_two_plane_swizzle_sparse() {
    let profiles: Vec<(String, DeviceProfile)> = identity_profiles()
        .into_iter()
        .filter(|(s, _)| s == "amd-780m-radv" || s == "lavapipe")
        .collect();
    assert!(!profiles.is_empty());

    // 1. Sampled Cube-as-Array (`unk_read_depth_cube`).
    if let Some(bc) = fixture_bc("unk_read_depth_cube") {
        let inputs = LoweringInputs::new();
        for (stem, p) in &profiles {
            let art = compile_identity(&bc, "unk_read_depth_cube", p, &inputs)
                .unwrap_or_else(|e| panic!("{stem} cube-as-array: {e}"));
            link_and_validate(&art, p)
                .unwrap_or_else(|e| panic!("{stem} cube-as-array L3: {e}"));
        }
    }

    // 2. Extended-Range (BGR10_XR, BGRA10_XR) + Two-Plane (`ExtendedRange::Planes`) + Swizzle.
    if let Some(bc) = fixture_bc("rrp_swizzled_storage") {
        let slot0 = SlotRef {
            stage: Stage::Kernel,
            class: SlotClass::Texture,
            index: 0,
        };
        for (stem, p) in &profiles {
            for ext in [
                ExtendedRange::Bgr10 { srgb: false },
                ExtendedRange::Bgra10 { srgb: true },
                ExtendedRange::Planes { srgb: false },
                ExtendedRange::Planes { srgb: true },
            ] {
                let mut inputs = LoweringInputs::new();
                inputs.extended_range.insert(slot0, ext);
                let art = compile_identity(&bc, "rrp_sw_read_f", p, &inputs)
                    .unwrap_or_else(|e| panic!("{stem} extended {ext:?}: {e}"));
                link_and_validate(&art, p)
                    .unwrap_or_else(|e| panic!("{stem} extended {ext:?} L3: {e}"));
            }
            // Swizzled storage + sampled swizzle (`SpecKey::TextureSwizzle`).
            let mut swz = LoweringInputs::new();
            swz.swizzled_storage.insert(slot0);
            for entry in ["rrp_sw_rwread_f", "rrp_sw_write_f"] {
                let art = compile_identity(&bc, entry, p, &swz)
                    .unwrap_or_else(|e| panic!("{stem} swizzle {entry}: {e}"));
                assert!(
                    art.interface
                        .spec
                        .iter()
                        .any(|s| s.key == SpecKey::TextureSwizzle(slot0)),
                    "{stem} {entry}: expected SpecKey::TextureSwizzle"
                );
                link_and_validate(&art, p)
                    .unwrap_or_else(|e| panic!("{stem} swizzle {entry} L3: {e}"));
            }
        }
    }

    // 3. Sparse texture (`a2_sparse_status`) uses native OpImageSparse* + SpecKey::SparseTexture
    //    with zero TileMap storage-buffer descriptors.
    if let Some(bc) = fixture_bc("a2_sparse_status") {
        let mut sparse_checked = 0usize;
        for (stem, p) in &profiles {
            if !p
                .enabled()
                .features
                .contains(&VkFeature::ShaderResourceResidency)
            {
                continue;
            }
            let inputs = LoweringInputs::new();
            let art = compile_identity(&bc, "a2_sparse_status", p, &inputs)
                .unwrap_or_else(|e| panic!("{stem} sparse: {e}"));
            assert!(
                !art.interface.descriptors.iter().any(|d| matches!(
                    d.slot.kind,
                    crate::pipeline::sym::ResourceKind::TileMap
                )),
                "{stem} sparse: expected zero TileMap descriptors under IdentityDomains"
            );
            assert!(
                art.interface
                    .spec
                    .iter()
                    .any(|s| matches!(s.key, SpecKey::SparseTexture(_))),
                "{stem} sparse: expected SpecKey::SparseTexture"
            );
            link_and_validate(&art, p).unwrap_or_else(|e| panic!("{stem} sparse L3: {e}"));
            sparse_checked += 1;
        }
        assert!(
            sparse_checked > 0,
            "expected at least one residency-capable identity profile"
        );
    }

    // Sanity: default DevicePolicy is IdentityDomains.
    assert_eq!(
        DevicePolicy::default().pointer_domain,
        crate::device::PointerDomain::Identity
    );
}

#[test]
fn identity_indirect_argument_buffer_textures_samplers_and_fail_closed_mixed_group() {
    let profiles = identity_profiles();
    assert!(!profiles.is_empty(), "need at least one identity profile");
    let (_, p) = &profiles[0];

    // 1. Untyped multi-indexed argbuf texture + sampler graph, runtime sampler store, cube-array
    //    face read, and query-only untyped argbuf texture all lower cleanly to Set-1 heap lookups.
    const GRAPH_LL: &str = r#"target triple = "air64-apple-macosx"
%Root = type { [2 x %Rec] }
%Rec = type { ptr addrspace(1), ptr addrspace(2) }
define void @ab_graph(ptr addrspace(2) %args, ptr addrspace(1) %out, i32 %i) {
entry:
  %idx = and i32 %i, 1
  %idx64 = zext i32 %idx to i64
  %tp = getelementptr %Root, ptr addrspace(2) %args, i64 0, i32 0, i64 %idx64, i32 0
  %sp = getelementptr %Root, ptr addrspace(2) %args, i64 0, i32 0, i64 %idx64, i32 1
  %t_tok = load i64, ptr addrspace(2) %tp, align 8
  %s_tok = load i64, ptr addrspace(2) %sp, align 8
  %tex = inttoptr i64 %t_tok to ptr addrspace(1)
  %smp = inttoptr i64 %s_tok to ptr addrspace(2)
  %v = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %smp, <2 x float> zeroinitializer, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %rgba = extractvalue { <4 x float>, i8 } %v, 0
  %w = call i32 @air.get_width_texture_2d(ptr addrspace(1) %tex, i32 0)
  %wf = uitofp i32 %w to float
  %r0 = extractelement <4 x float> %rgba, i64 0
  %sum = fadd float %r0, %wf
  store float %sum, ptr addrspace(1) %out, align 4
  ret void
}
define void @ab_sampler_store(ptr addrspace(2) %smp, ptr addrspace(1) %out) {
entry:
  store ptr addrspace(2) %smp, ptr addrspace(1) %out, align 8
  ret void
}
define void @ab_cube_array_read(ptr addrspace(2) %args, ptr addrspace(1) %out) {
entry:
  %tok = load i64, ptr addrspace(2) %args, align 8
  %tex = inttoptr i64 %tok to ptr addrspace(1)
  %rs = call ptr addrspace(2) @air.get_read_sampler()
  %v = call { <4 x float>, i8 } @air.read_texture_cube_array.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %rs, <2 x i32> zeroinitializer, i32 0, i32 0, i32 0, i32 0)
  %rgba = extractvalue { <4 x float>, i8 } %v, 0
  store <4 x float> %rgba, ptr addrspace(1) %out, align 16
  ret void
}
define void @ab_mixed_sample_write(ptr addrspace(2) %args, ptr addrspace(2) %smp) {
entry:
  %tok = load i64, ptr addrspace(2) %args, align 8
  %tex = inttoptr i64 %tok to ptr addrspace(1)
  %v = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %smp, <2 x float> zeroinitializer, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %rgba = extractvalue { <4 x float>, i8 } %v, 0
  call void @air.write_texture_2d.v4f32(ptr addrspace(1) %tex, <2 x i32> zeroinitializer, <4 x float> %rgba, i32 0, i32 0)
  ret void
}
declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
declare i32 @air.get_width_texture_2d(ptr addrspace(1), i32)
declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_cube_array.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, i32, i32, i32, i32)
declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)
!air.kernel = !{!0, !10, !20, !30}
!0 = !{ptr @ab_graph, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.indirect_buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"Root"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint"}
!10 = !{ptr @ab_sampler_store, !1, !11}
!11 = !{!12, !13}
!12 = !{i32 0, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler"}
!13 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"ulong"}
!20 = !{ptr @ab_cube_array_read, !1, !21}
!21 = !{!3, !22}
!22 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float4"}
!30 = !{ptr @ab_mixed_sample_write, !1, !31}
!31 = !{!3, !32}
!32 = !{i32 1, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler"}
"#;
    let Some(bc) = assemble("ab_identity_graph", GRAPH_LL) else {
        return;
    };
    let inputs = LoweringInputs::new();
    for entry in ["ab_graph", "ab_sampler_store", "ab_cube_array_read"] {
        let art = compile_identity(&bc, entry, p, &inputs)
            .unwrap_or_else(|e| panic!("{entry} failed: {e}"));
        link_and_validate(&art, p).unwrap_or_else(|e| panic!("{entry} L3 failed: {e}"));
    }
    // Fail-closed: an untyped heap texture group mixing sample and write must be refused.
    assert!(
        compile_identity(&bc, "ab_mixed_sample_write", p, &inputs).is_err(),
        "mixed sample+write on the same untyped heap texture group must fail closed"
    );
}
