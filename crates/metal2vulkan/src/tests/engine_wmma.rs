//! End-to-end tests for Plan B2: Metal 3 `air.simdgroup_matrix_8x8_*` -> RDNA 4 `16×16×16`
//! Wave32 WMMA (`SPV_KHR_cooperative_matrix` + `SPV_KHR_bfloat16`), per-simdgroup LDS re-staging,
//! 64 KiB LDS budget guard, `GARNET_NO_SIMD_WMMA=1` kill-switch, and strict scalar conformance
//! fallback.

use std::sync::RwLock;

use crate::device::requirements::{VkExtension, VkFeature};
use crate::device::{Device, DevicePolicy, DeviceProfile};
use crate::lower::select::LowerInputs;
use crate::pipeline::testing::{
    compile_kept, compile_kept_with, description, link_and_validate, llvm_assemble_text,
    AssembleError,
};
use crate::spirv::testing::spirv_dis;

/// Serializes the `GARNET_NO_SIMD_WMMA=1` env kill-switch test (write lock) against all
/// default-ON WMMA tests in this module (read locks).
static WMMA_ENV_LOCK: RwLock<()> = RwLock::new(());

/// RDNA 4-like compute profile derived from committed `amd-780m-radv` with
/// `VK_KHR_cooperative_matrix` + `VK_KHR_shader_bfloat16` and 64 KiB LDS.
fn rdna4_wmma_profile(policy: DevicePolicy) -> DeviceProfile {
    let mut desc = description("amd-780m-radv").expect("amd-780m-radv description");
    desc.extensions.insert(VkExtension::KhrCooperativeMatrix);
    desc.extensions.insert(VkExtension::KhrShaderBfloat16);
    desc.features.insert(VkFeature::CooperativeMatrix);
    desc.features.insert(VkFeature::ShaderBFloat16Type);
    desc.features
        .insert(VkFeature::ShaderBFloat16CooperativeMatrix);
    desc.features.insert(VkFeature::VulkanMemoryModel);
    desc.features
        .insert(VkFeature::VulkanMemoryModelDeviceScope);
    desc.limits.max_compute_shared_memory_size = 65536;
    Device::from_queries(desc, policy)
        .expect("rdna4 wmma device")
        .profile()
        .clone()
}

fn assemble_ir(ir: &str) -> Option<Vec<u8>> {
    match llvm_assemble_text(ir) {
        Ok(bc) => Some(bc),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => {
            panic!("llvm-as rejected IR:\n{why}\n--- IR ---\n{ir}")
        }
    }
}

/// Explicitly invoke `spirv-val --target-env vulkan1.3` on linked SPIR-V words in addition to
/// `link_and_validate` so Vulkan 1.3 cooperative-matrix + bfloat16 rules are always enforced.
fn assert_spirv_val_vk13(words: &[u32], label: &str) {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let dir = crate::pipeline::testing::Scratch::new("wmma-val");
    let path = dir.path().join(format!("{label}.spv"));
    std::fs::write(&path, &bytes).expect("write spv");
    let out = std::process::Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&path)
        .output()
        .expect("run spirv-val --target-env vulkan1.3");
    if !out.status.success() {
        let dis = spirv_dis(words);
        panic!(
            "spirv-val --target-env vulkan1.3 failed for {label}:\n{}\n--- SPIR-V ---\n{dis}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

const AIR_HEADER: &str = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
"#;

const AIR_FOOTER_COMMON: &str = r#"
attributes #0 = { convergent mustprogress nounwind willreturn }
attributes #1 = { convergent mustprogress nounwind willreturn memory(write) }
attributes #2 = { convergent mustprogress nofree nounwind willreturn memory(read) }

!llvm.module.flags = !{!0, !1, !2, !3, !4}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{i32 7, !"air.max_device_buffers", i32 31}
!1 = !{i32 7, !"air.max_constant_buffers", i32 31}
!2 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!3 = !{i32 7, !"air.max_textures", i32 128}
!4 = !{i32 7, !"air.max_samplers", i32 16}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 3, i32 2, i32 0}
"#;

/// Build a single-block 2×2 8×8 matmul reading A and B from threadgroup LDS and storing D to
/// threadgroup LDS (and writing one element out to device buffer 0 so the LDS store is live).
fn make_lds_2x2_ir(
    ab_ty: &str,
    ab_suf: &str,
    cd_ty: &str,
    cd_suf: &str,
    a_trans: bool,
    b_trans: bool,
    use_splat: bool,
) -> String {
    let a_stride = if a_trans {
        "<i64 16, i64 1>"
    } else {
        "<i64 1, i64 16>"
    };
    let b_stride = if b_trans {
        "<i64 16, i64 1>"
    } else {
        "<i64 1, i64 16>"
    };
    let (init_decl, init_stmt, c_val) = if use_splat {
        (
            format!(
                "declare <64 x {cd_ty}> @air.simdgroup_matrix_8x8_init_filled.v64{cd_suf}.{cd_suf}({cd_ty}) #0"
            ),
            format!(
                "  %c0 = tail call fast <64 x {cd_ty}> @air.simdgroup_matrix_8x8_init_filled.v64{cd_suf}.{cd_suf}({cd_ty} 1.0) #0"
            ),
            "%c0",
        )
    } else {
        (String::new(), String::new(), "zeroinitializer")
    };
    format!(
        r#"{AIR_HEADER}
@tg_a = internal addrspace(3) global [256 x {ab_ty}] undef, align 16
@tg_b = internal addrspace(3) global [256 x {ab_ty}] undef, align 16
@tg_c = internal addrspace(3) global [256 x {cd_ty}] undef, align 16

define void @wmma_lds(ptr addrspace(1) noundef readonly %in_a, ptr addrspace(1) noundef readonly %in_b, ptr addrspace(1) noundef writeonly %out_c, i32 noundef %tid) local_unnamed_addr #0 {{
  %tid64 = zext i32 %tid to i64
  %pa_in = getelementptr inbounds {ab_ty}, ptr addrspace(1) %in_a, i64 %tid64
  %va = load {ab_ty}, ptr addrspace(1) %pa_in, align 2
  %pa_tg = getelementptr inbounds [256 x {ab_ty}], ptr addrspace(3) @tg_a, i64 0, i64 %tid64
  store {ab_ty} %va, ptr addrspace(3) %pa_tg, align 2
  %pb_in = getelementptr inbounds {ab_ty}, ptr addrspace(1) %in_b, i64 %tid64
  %vb = load {ab_ty}, ptr addrspace(1) %pb_in, align 2
  %pb_tg = getelementptr inbounds [256 x {ab_ty}], ptr addrspace(3) @tg_b, i64 0, i64 %tid64
  store {ab_ty} %vb, ptr addrspace(3) %pb_tg, align 2
  tail call void @air.wg.barrier(i32 2, i32 1) #0

  %a00 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> {a_stride}, <2 x i64> <i64 0, i64 0>) #2
  %a01 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> {a_stride}, <2 x i64> <i64 8, i64 0>) #2
  %a10 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> {a_stride}, <2 x i64> <i64 0, i64 8>) #2
  %a11 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> {a_stride}, <2 x i64> <i64 8, i64 8>) #2

  %b00 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> {b_stride}, <2 x i64> <i64 0, i64 0>) #2
  %b01 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> {b_stride}, <2 x i64> <i64 8, i64 0>) #2
  %b10 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> {b_stride}, <2 x i64> <i64 0, i64 8>) #2
  %b11 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> {b_stride}, <2 x i64> <i64 8, i64 8>) #2

{init_stmt}
  %m00_0 = tail call fast <64 x {cd_ty}> @air.simdgroup_matrix_8x8_multiply_accumulate.v64{cd_suf}.v64{ab_suf}.v64{ab_suf}.v64{cd_suf}(<64 x {ab_ty}> %a00, <64 x {ab_ty}> %b00, <64 x {cd_ty}> {c_val}) #0
  %m00_1 = tail call fast <64 x {cd_ty}> @air.simdgroup_matrix_8x8_multiply_accumulate.v64{cd_suf}.v64{ab_suf}.v64{ab_suf}.v64{cd_suf}(<64 x {ab_ty}> %a01, <64 x {ab_ty}> %b10, <64 x {cd_ty}> %m00_0) #0
  %m01_0 = tail call fast <64 x {cd_ty}> @air.simdgroup_matrix_8x8_multiply_accumulate.v64{cd_suf}.v64{ab_suf}.v64{ab_suf}.v64{cd_suf}(<64 x {ab_ty}> %a00, <64 x {ab_ty}> %b01, <64 x {cd_ty}> {c_val}) #0
  %m01_1 = tail call fast <64 x {cd_ty}> @air.simdgroup_matrix_8x8_multiply_accumulate.v64{cd_suf}.v64{ab_suf}.v64{ab_suf}.v64{cd_suf}(<64 x {ab_ty}> %a01, <64 x {ab_ty}> %b11, <64 x {cd_ty}> %m01_0) #0
  %m10_0 = tail call fast <64 x {cd_ty}> @air.simdgroup_matrix_8x8_multiply_accumulate.v64{cd_suf}.v64{ab_suf}.v64{ab_suf}.v64{cd_suf}(<64 x {ab_ty}> %a10, <64 x {ab_ty}> %b00, <64 x {cd_ty}> {c_val}) #0
  %m10_1 = tail call fast <64 x {cd_ty}> @air.simdgroup_matrix_8x8_multiply_accumulate.v64{cd_suf}.v64{ab_suf}.v64{ab_suf}.v64{cd_suf}(<64 x {ab_ty}> %a11, <64 x {ab_ty}> %b10, <64 x {cd_ty}> %m10_0) #0
  %m11_0 = tail call fast <64 x {cd_ty}> @air.simdgroup_matrix_8x8_multiply_accumulate.v64{cd_suf}.v64{ab_suf}.v64{ab_suf}.v64{cd_suf}(<64 x {ab_ty}> %a10, <64 x {ab_ty}> %b01, <64 x {cd_ty}> {c_val}) #0
  %m11_1 = tail call fast <64 x {cd_ty}> @air.simdgroup_matrix_8x8_multiply_accumulate.v64{cd_suf}.v64{ab_suf}.v64{ab_suf}.v64{cd_suf}(<64 x {ab_ty}> %a11, <64 x {ab_ty}> %b11, <64 x {cd_ty}> %m11_0) #0

  tail call void @air.simdgroup_matrix_8x8_store.v64{cd_suf}.p3{cd_suf}(<64 x {cd_ty}> %m00_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64{cd_suf}.p3{cd_suf}(<64 x {cd_ty}> %m01_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64{cd_suf}.p3{cd_suf}(<64 x {cd_ty}> %m10_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64{cd_suf}.p3{cd_suf}(<64 x {cd_ty}> %m11_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #1
  tail call void @air.wg.barrier(i32 2, i32 1) #0
  %pc_tg = getelementptr inbounds [256 x {cd_ty}], ptr addrspace(3) @tg_c, i64 0, i64 %tid64
  %vc = load {cd_ty}, ptr addrspace(3) %pc_tg, align 2
  %pc_out = getelementptr inbounds {cd_ty}, ptr addrspace(1) %out_c, i64 %tid64
  store {cd_ty} %vc, ptr addrspace(1) %pc_out, align 2
  ret void
}}

declare void @air.wg.barrier(i32, i32) #0
{init_decl}
declare <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>) #2
declare <64 x {cd_ty}> @air.simdgroup_matrix_8x8_multiply_accumulate.v64{cd_suf}.v64{ab_suf}.v64{ab_suf}.v64{cd_suf}(<64 x {ab_ty}>, <64 x {ab_ty}>, <64 x {cd_ty}>) #0
declare void @air.simdgroup_matrix_8x8_store.v64{cd_suf}.p3{cd_suf}(<64 x {cd_ty}>, ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>) #1

!air.kernel = !{{!10}}
!10 = !{{ptr @wmma_lds, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15, !16}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"{ab_ty}", !"air.arg_name", !"a"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"{ab_ty}", !"air.arg_name", !"b"}}
!15 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"{cd_ty}", !"air.arg_name", !"c"}}
!16 = !{{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
{AIR_FOOTER_COMMON}
"#
    )
}

#[test]
fn wmma_2x2_f16_and_bf16_normal_and_transposed_validate() {
    let _guard = WMMA_ENV_LOCK.read().unwrap();
    let cases = [
        (
            "f16_f32_nt",
            "half",
            "f16",
            "float",
            "f32",
            false,
            true,
            false,
        ),
        (
            "f16_f16_tn_splat",
            "half",
            "f16",
            "half",
            "f16",
            true,
            false,
            true,
        ),
        (
            "bf16_f32_nn",
            "bfloat",
            "bf16",
            "float",
            "f32",
            false,
            false,
            false,
        ),
        (
            "bf16_bf16_tt_splat",
            "bfloat",
            "bf16",
            "bfloat",
            "bf16",
            true,
            true,
            true,
        ),
    ];

    for policy in [DevicePolicy::default(), DevicePolicy::RESIDENT_TABLES] {
        let prof = rdna4_wmma_profile(policy);
        for &(name, ab_ty, ab_suf, cd_ty, cd_suf, a_trans, b_trans, splat) in &cases {
            let ir = make_lds_2x2_ir(ab_ty, ab_suf, cd_ty, cd_suf, a_trans, b_trans, splat);
            let Some(bc) = assemble_ir(&ir) else { return };
            let (art, plan, _) = compile_kept(&bc, "wmma_lds", &prof)
                .unwrap_or_else(|e| panic!("{name} compile failed: {e}"));
            assert_eq!(
                plan.families.simd.wmma.quads.len(),
                1,
                "{name}: expected 1 WMMA quad"
            );
            assert_eq!(
                plan.families.simd.wmma.scratch_words_per_sg, 0,
                "{name}: direct LDS path must allocate 0 extra scratch; plan={:#?}",
                plan.families.simd.wmma
            );
            let (_, words) = link_and_validate(&art, &prof)
                .unwrap_or_else(|e| panic!("{name} link_and_validate failed: {e}"));
            assert_spirv_val_vk13(&words, name);
            let dis = spirv_dis(&words);
            assert!(
                dis.contains("OpCooperativeMatrixMulAddKHR"),
                "{name}: missing OpCooperativeMatrixMulAddKHR:\n{dis}"
            );
            assert!(
                dis.contains("OpCooperativeMatrixLoadKHR"),
                "{name}: missing OpCooperativeMatrixLoadKHR"
            );
            assert!(
                dis.contains("OpCooperativeMatrixStoreKHR"),
                "{name}: missing OpCooperativeMatrixStoreKHR"
            );
            assert!(
                dis.contains("SPV_KHR_cooperative_matrix"),
                "{name}: missing SPV_KHR_cooperative_matrix"
            );
            if ab_suf == "bf16" {
                assert!(
                    dis.contains("SPV_KHR_bfloat16")
                        && dis.contains("BFloat16CooperativeMatrixKHR"),
                    "{name}: missing BF16 extension/capability:\n{dis}"
                );
            }
        }
    }
}

#[test]
fn wmma_mlx_steel_kloop_persistent_accumulator_validates() {
    let _guard = WMMA_ENV_LOCK.read().unwrap();
    let prof = rdna4_wmma_profile(DevicePolicy::default());

    // MLX `steel_gemm_fused`-style K-loop: preheader zero-fill -> loop phi accumulators ->
    // direct LDS loads + 8 MACs -> exit direct LDS store (zero scratch!) AND epilogue unpack.
    for epilogue_unpack in [false, true] {
        let epilogue = if epilogue_unpack {
            r#"
  %e0 = extractelement <64 x float> %m00_1, i64 0
  %e1 = extractelement <64 x float> %m01_1, i64 0
  %e2 = extractelement <64 x float> %m10_1, i64 0
  %e3 = extractelement <64 x float> %m11_1, i64 0
  %s01 = fadd fast float %e0, %e1
  %s23 = fadd fast float %e2, %e3
  %sum = fadd fast float %s01, %s23
  %pout = getelementptr inbounds float, ptr addrspace(1) %out_c, i64 %tid64
  store float %sum, ptr addrspace(1) %pout, align 4
"#
        } else {
            r#"
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m00_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m01_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m10_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m11_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #1
  tail call void @air.wg.barrier(i32 2, i32 1) #0
  %pc_tg = getelementptr inbounds [256 x float], ptr addrspace(3) @tg_c, i64 0, i64 %tid64
  %vc = load float, ptr addrspace(3) %pc_tg, align 4
  %pout = getelementptr inbounds float, ptr addrspace(1) %out_c, i64 %tid64
  store float %vc, ptr addrspace(1) %pout, align 4
"#
        };
        let ir = format!(
            r#"{AIR_HEADER}
@tg_a = internal addrspace(3) global [256 x half] undef, align 16
@tg_b = internal addrspace(3) global [256 x half] undef, align 16
@tg_c = internal addrspace(3) global [256 x float] undef, align 16

define void @steel_kloop(ptr addrspace(1) noundef readonly %in_a, ptr addrspace(1) noundef readonly %in_b, ptr addrspace(1) noundef writeonly %out_c, i32 noundef %tid) local_unnamed_addr #0 {{
entry:
  %tid64 = zext i32 %tid to i64
  %zero = tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.0) #0
  br label %k_loop

k_loop:
  %k = phi i32 [ 0, %entry ], [ %k_next, %k_loop ]
  %c00 = phi <64 x float> [ %zero, %entry ], [ %m00_1, %k_loop ]
  %c01 = phi <64 x float> [ %zero, %entry ], [ %m01_1, %k_loop ]
  %c10 = phi <64 x float> [ %zero, %entry ], [ %m10_1, %k_loop ]
  %c11 = phi <64 x float> [ %zero, %entry ], [ %m11_1, %k_loop ]

  %pa_in = getelementptr inbounds half, ptr addrspace(1) %in_a, i64 %tid64
  %va = load half, ptr addrspace(1) %pa_in, align 2
  %pa_tg = getelementptr inbounds [256 x half], ptr addrspace(3) @tg_a, i64 0, i64 %tid64
  store half %va, ptr addrspace(3) %pa_tg, align 2
  %pb_in = getelementptr inbounds half, ptr addrspace(1) %in_b, i64 %tid64
  %vb = load half, ptr addrspace(1) %pb_in, align 2
  %pb_tg = getelementptr inbounds [256 x half], ptr addrspace(3) @tg_b, i64 0, i64 %tid64
  store half %vb, ptr addrspace(3) %pb_tg, align 2
  tail call void @air.wg.barrier(i32 2, i32 1) #0

  %a00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #2
  %a01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #2
  %a10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #2
  %a11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #2

  %b00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #2
  %b01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #2
  %b10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #2
  %b11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #2

  %m00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b00, <64 x float> %c00) #0
  %m00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b10, <64 x float> %m00_0) #0
  %m01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b01, <64 x float> %c01) #0
  %m01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b11, <64 x float> %m01_0) #0
  %m10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b00, <64 x float> %c10) #0
  %m10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b10, <64 x float> %m10_0) #0
  %m11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b01, <64 x float> %c11) #0
  %m11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b11, <64 x float> %m11_0) #0

  %k_next = add nuw nsw i32 %k, 1
  %cont = icmp ult i32 %k_next, 4
  br i1 %cont, label %k_loop, label %exit

exit:
{epilogue}
  ret void
}}

declare void @air.wg.barrier(i32, i32) #0
declare <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float) #0
declare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>) #2
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half>, <64 x half>, <64 x float>) #0
declare void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float>, ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>) #1

!air.kernel = !{{!10}}
!10 = !{{ptr @steel_kloop, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15, !16}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"a"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"b"}}
!15 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}}
!16 = !{{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
{AIR_FOOTER_COMMON}
"#
        );
        let Some(bc) = assemble_ir(&ir) else { return };
        let (art, plan, _) = compile_kept(&bc, "steel_kloop", &prof).expect("compile steel_kloop");
        assert_eq!(
            plan.families.simd.wmma.loop_accs.len(),
            1,
            "epilogue_unpack={epilogue_unpack}: plan={:#?}",
            plan.families.simd.wmma
        );
        assert_eq!(plan.families.simd.wmma.quads.len(), 1);
        if epilogue_unpack {
            assert_eq!(plan.families.simd.wmma.scratch_words_per_sg, 256);
        } else {
            assert_eq!(plan.families.simd.wmma.scratch_words_per_sg, 0);
        }
        let (_, words) = link_and_validate(&art, &prof).expect("link steel_kloop");
        assert_spirv_val_vk13(
            &words,
            if epilogue_unpack {
                "steel_kloop_unpack"
            } else {
                "steel_kloop_direct"
            },
        );
        let dis = spirv_dis(&words);
        assert!(dis.contains("OpCooperativeMatrixMulAddKHR"));
        assert!(dis.contains("OpVariable") && dis.contains("Function"));
    }
}

/// Build a register-dequantized (`qmm`-like) 2×2 8×8 matmul where operands A and B are constructed
/// via `insertelement` in per-lane registers rather than loaded directly from memory, with optional
/// static LDS padding to test the 64 KiB RDNA 4 LDS budget guard.
fn make_qmm_register_ir(ab_ty: &str, ab_suf: &str, extra_static_lds_floats: usize) -> String {
    let lds_decl = if extra_static_lds_floats > 0 {
        format!(
            "@big_lds = internal addrspace(3) global [{extra_static_lds_floats} x float] undef, align 16\n"
        )
    } else {
        String::new()
    };
    let lds_touch = if extra_static_lds_floats > 0 {
        format!(
            r#"
  %pbig = getelementptr inbounds [{extra_static_lds_floats} x float], ptr addrspace(3) @big_lds, i64 0, i64 %tid64
  store float %s0, ptr addrspace(3) %pbig, align 4
  tail call void @air.wg.barrier(i32 2, i32 1) #0
  %bigv = load float, ptr addrspace(3) %pbig, align 4
"#
        )
    } else {
        "  %bigv = fadd fast float %s0, 0.0\n".to_owned()
    };
    format!(
        r#"{AIR_HEADER}
{lds_decl}
define void @qmm_dequant(ptr addrspace(1) noundef readonly %src, ptr addrspace(1) noundef writeonly %dst, i32 noundef %tid) local_unnamed_addr #0 {{
  %tid64 = zext i32 %tid to i64
  %ps = getelementptr inbounds float, ptr addrspace(1) %src, i64 %tid64
  %s0 = load float, ptr addrspace(1) %ps, align 4
{lds_touch}
  %h0 = fptrunc float %bigv to {ab_ty}
  %h1 = fadd fast {ab_ty} %h0, %h0

  %a00_t = insertelement <64 x {ab_ty}> undef, {ab_ty} %h0, i64 0
  %a00 = insertelement <64 x {ab_ty}> %a00_t, {ab_ty} %h1, i64 1
  %a01_t = insertelement <64 x {ab_ty}> undef, {ab_ty} %h1, i64 0
  %a01 = insertelement <64 x {ab_ty}> %a01_t, {ab_ty} %h0, i64 1
  %a10_t = insertelement <64 x {ab_ty}> undef, {ab_ty} %h0, i64 0
  %a10 = insertelement <64 x {ab_ty}> %a10_t, {ab_ty} %h0, i64 1
  %a11_t = insertelement <64 x {ab_ty}> undef, {ab_ty} %h1, i64 0
  %a11 = insertelement <64 x {ab_ty}> %a11_t, {ab_ty} %h1, i64 1

  %b00_t = insertelement <64 x {ab_ty}> undef, {ab_ty} %h0, i64 0
  %b00 = insertelement <64 x {ab_ty}> %b00_t, {ab_ty} %h1, i64 1
  %b01_t = insertelement <64 x {ab_ty}> undef, {ab_ty} %h1, i64 0
  %b01 = insertelement <64 x {ab_ty}> %b01_t, {ab_ty} %h0, i64 1
  %b10_t = insertelement <64 x {ab_ty}> undef, {ab_ty} %h0, i64 0
  %b10 = insertelement <64 x {ab_ty}> %b10_t, {ab_ty} %h0, i64 1
  %b11_t = insertelement <64 x {ab_ty}> undef, {ab_ty} %h1, i64 0
  %b11 = insertelement <64 x {ab_ty}> %b11_t, {ab_ty} %h1, i64 1

  %m00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64{ab_suf}.v64{ab_suf}.v64f32(<64 x {ab_ty}> %a00, <64 x {ab_ty}> %b00, <64 x float> zeroinitializer) #0
  %m00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64{ab_suf}.v64{ab_suf}.v64f32(<64 x {ab_ty}> %a01, <64 x {ab_ty}> %b10, <64 x float> %m00_0) #0
  %m01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64{ab_suf}.v64{ab_suf}.v64f32(<64 x {ab_ty}> %a00, <64 x {ab_ty}> %b01, <64 x float> zeroinitializer) #0
  %m01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64{ab_suf}.v64{ab_suf}.v64f32(<64 x {ab_ty}> %a01, <64 x {ab_ty}> %b11, <64 x float> %m01_0) #0
  %m10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64{ab_suf}.v64{ab_suf}.v64f32(<64 x {ab_ty}> %a10, <64 x {ab_ty}> %b00, <64 x float> zeroinitializer) #0
  %m10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64{ab_suf}.v64{ab_suf}.v64f32(<64 x {ab_ty}> %a11, <64 x {ab_ty}> %b10, <64 x float> %m10_0) #0
  %m11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64{ab_suf}.v64{ab_suf}.v64f32(<64 x {ab_ty}> %a10, <64 x {ab_ty}> %b01, <64 x float> zeroinitializer) #0
  %m11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64{ab_suf}.v64{ab_suf}.v64f32(<64 x {ab_ty}> %a11, <64 x {ab_ty}> %b11, <64 x float> %m11_0) #0

  %e0 = extractelement <64 x float> %m00_1, i64 0
  %e1 = extractelement <64 x float> %m01_1, i64 0
  %e2 = extractelement <64 x float> %m10_1, i64 0
  %e3 = extractelement <64 x float> %m11_1, i64 0
  %s01 = fadd fast float %e0, %e1
  %s23 = fadd fast float %e2, %e3
  %out = fadd fast float %s01, %s23
  %pd = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %tid64
  store float %out, ptr addrspace(1) %pd, align 4
  ret void
}}

declare void @air.wg.barrier(i32, i32) #0
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64{ab_suf}.v64{ab_suf}.v64f32(<64 x {ab_ty}>, <64 x {ab_ty}>, <64 x float>) #0

!air.kernel = !{{!10}}
!10 = !{{ptr @qmm_dequant, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"src"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"dst"}}
!15 = !{{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
{AIR_FOOTER_COMMON}
"#
    )
}

#[test]
fn wmma_qmm_register_dequant_lds_restaging_and_64kib_budget_guard() {
    let _guard = WMMA_ENV_LOCK.read().unwrap();
    let prof = rdna4_wmma_profile(DevicePolicy::default());

    // 1. Both FP16 and BF16 register-dequantized fragments re-stage via LDS scratch -> WMMA!
    for &(label, ab_ty, ab_suf) in &[("qmm_f16", "half", "f16"), ("qmm_bf16", "bfloat", "bf16")] {
        let ir = make_qmm_register_ir(ab_ty, ab_suf, 0);
        let Some(bc) = assemble_ir(&ir) else { return };
        let (art, plan, _) = compile_kept(&bc, "qmm_dequant", &prof)
            .unwrap_or_else(|e| panic!("{label} compile failed: {e}"));
        assert_eq!(
            plan.families.simd.wmma.quads.len(),
            1,
            "{label}: expected 1 quad"
        );
        assert_eq!(
            plan.families.simd.wmma.scratch_words_per_sg, 256,
            "{label}: expected 256-word per-simdgroup LDS scratch"
        );
        let (_, words) = link_and_validate(&art, &prof).expect("link qmm");
        assert_spirv_val_vk13(&words, label);
        let dis = spirv_dis(&words);
        assert!(
            dis.contains("OpCooperativeMatrixMulAddKHR"),
            "{label}:\n{dis}"
        );
        assert!(
            dis.contains("OpCooperativeMatrixLoadKHR"),
            "{label}:\n{dis}"
        );
        assert!(
            dis.contains("OpCooperativeMatrixStoreKHR"),
            "{label}:\n{dis}"
        );
        assert!(dis.contains("BuiltIn SubgroupId"), "{label}:\n{dis}");
    }

    // 2. 64 KiB LDS budget overflow guard: 60 KiB static threadgroup array + up to 32 simdgroups
    //    × 1 KiB scratch = 92 KiB > 64 KiB -> MUST automatically fall back to scalar!
    let ir_overflow = make_qmm_register_ir("half", "f16", 15360); // 61,440 bytes static LDS
    let Some(bc_overflow) = assemble_ir(&ir_overflow) else {
        return;
    };
    let (art_ov, plan_ov, _) =
        compile_kept(&bc_overflow, "qmm_dequant", &prof).expect("compile overflow fallback");
    assert!(
        plan_ov.families.simd.wmma.is_empty(),
        "60 KiB static LDS + scratch must overflow 64 KiB budget and fall back to scalar"
    );
    let (_, words_ov) = link_and_validate(&art_ov, &prof).expect("link overflow fallback");
    assert_spirv_val_vk13(&words_ov, "qmm_lds_overflow_fallback");
    let dis_ov = spirv_dis(&words_ov);
    assert!(
        !dis_ov.contains("OpCooperativeMatrixMulAddKHR"),
        "LDS overflow must emit scalar fallback without WMMA"
    );
}

#[test]
fn wmma_kill_switch_env_forces_scalar_fallback() {
    let _write = WMMA_ENV_LOCK.write().unwrap();
    let prof = rdna4_wmma_profile(DevicePolicy::default());
    let ir = make_lds_2x2_ir("half", "f16", "float", "f32", false, false, false);
    let Some(bc) = assemble_ir(&ir) else { return };

    struct EnvReset(Option<std::ffi::OsString>);
    impl Drop for EnvReset {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => std::env::set_var("GARNET_NO_SIMD_WMMA", v),
                None => std::env::remove_var("GARNET_NO_SIMD_WMMA"),
            }
        }
    }
    let _reset = EnvReset(std::env::var_os("GARNET_NO_SIMD_WMMA"));

    // Kill-switch ON -> clean scalar fallback!
    std::env::set_var("GARNET_NO_SIMD_WMMA", "1");
    let (art_off, plan_off, _) = compile_kept(&bc, "wmma_lds", &prof).expect("compile kill-switch");
    assert!(
        plan_off.families.simd.wmma.is_empty(),
        "GARNET_NO_SIMD_WMMA=1 must suppress WMMA lowering"
    );
    let (_, words_off) = link_and_validate(&art_off, &prof).expect("link kill-switch");
    assert_spirv_val_vk13(&words_off, "wmma_kill_switch_off");
    let dis_off = spirv_dis(&words_off);
    assert!(!dis_off.contains("OpCooperativeMatrixMulAddKHR"));

    // Kill-switch cleared -> default-ON WMMA active!
    std::env::remove_var("GARNET_NO_SIMD_WMMA");
    let (art_on, plan_on, _) = compile_kept(&bc, "wmma_lds", &prof).expect("compile default-on");
    assert_eq!(plan_on.families.simd.wmma.quads.len(), 1);
    let (_, words_on) = link_and_validate(&art_on, &prof).expect("link default-on");
    assert_spirv_val_vk13(&words_on, "wmma_kill_switch_on");
    let dis_on = spirv_dis(&words_on);
    assert!(dis_on.contains("OpCooperativeMatrixMulAddKHR"));
}

#[test]
fn wmma_unsupported_f32_and_direct_psb_validate() {
    let _guard = WMMA_ENV_LOCK.read().unwrap();
    let prof = rdna4_wmma_profile(DevicePolicy::default());

    // 1. Unsupported `f32 × f32 -> f32` 2×2 grid must cleanly fall back to scalar.
    let ir_f32 = make_lds_2x2_ir("float", "f32", "float", "f32", false, false, false);
    let Some(bc_f32) = assemble_ir(&ir_f32) else {
        return;
    };
    let (art_f32, plan_f32, _) = compile_kept(&bc_f32, "wmma_lds", &prof).expect("compile f32");
    assert!(
        plan_f32.families.simd.wmma.is_empty(),
        "f32×f32 is not a Wave32 WMMA format and must fall back to scalar"
    );
    let (_, words_f32) = link_and_validate(&art_f32, &prof).expect("link f32");
    assert_spirv_val_vk13(&words_f32, "wmma_f32_fallback");
    assert!(!spirv_dis(&words_f32).contains("OpCooperativeMatrixMulAddKHR"));

    // 2. Direct device buffer loads/stores:
    //    (a) Under `DevicePolicy::default()` (`PipelineRobustness` + `StorageBuffer16BitAccess`),
    //        `f16` A/B use `StorageBuffer { u16[] }` narrow views and `f32` C uses `u32[]` view
    //        with 0 bytes of scratch LDS.
    //    (b) Under a profile without `PipelineRobustness` (`SlotLowering::Psb`), `f16` A/B and
    //        `f32` C use direct `PhysicalStorageBuffer` `OpCooperativeMatrix{Load,Store}KHR`
    //        with 0 bytes of scratch LDS.
    let ir_dev = format!(
        r#"{AIR_HEADER}
define void @wmma_dev(ptr addrspace(1) noundef readonly %a, ptr addrspace(1) noundef readonly %b, ptr addrspace(1) noundef writeonly %c) local_unnamed_addr #0 {{
  %a00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #2
  %a01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #2
  %a10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #2
  %a11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #2

  %b00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 0, i64 0>) #2
  %b01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 8, i64 0>) #2
  %b10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 0, i64 8>) #2
  %b11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 8, i64 8>) #2

  %m00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b00, <64 x float> zeroinitializer) #0
  %m00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b10, <64 x float> %m00_0) #0
  %m01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b01, <64 x float> zeroinitializer) #0
  %m01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b11, <64 x float> %m01_0) #0
  %m10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b00, <64 x float> zeroinitializer) #0
  %m10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b10, <64 x float> %m10_0) #0
  %m11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b01, <64 x float> zeroinitializer) #0
  %m11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b11, <64 x float> %m11_0) #0

  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %m00_1, ptr addrspace(1) %c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %m01_1, ptr addrspace(1) %c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %m10_1, ptr addrspace(1) %c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %m11_1, ptr addrspace(1) %c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #1
  ret void
}}

declare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>) #2
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half>, <64 x half>, <64 x float>) #0
declare void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float>, ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>) #1

!air.kernel = !{{!10}}
!10 = !{{ptr @wmma_dev, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"a"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"b"}}
!15 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}}
{AIR_FOOTER_COMMON}
"#
    );
    let Some(bc_dev) = assemble_ir(&ir_dev) else {
        return;
    };

    // (a) Direct StorageBuffer View (`u16` narrow view for A/B + `u32` view for C):
    let (art_view, plan_view, _) =
        compile_kept_with(&bc_dev, "wmma_dev", &prof, &LowerInputs::new()).expect("compile view");
    assert_eq!(plan_view.families.simd.wmma.quads.len(), 1);
    assert_eq!(
        plan_view.families.simd.wmma.scratch_words_per_sg, 0,
        "view plan={:#?}",
        plan_view.families.simd.wmma
    );
    let (_, words_view) = link_and_validate(&art_view, &prof).expect("link view");
    assert_spirv_val_vk13(&words_view, "wmma_direct_view");
    let dis_view = spirv_dis(&words_view);
    assert!(dis_view.contains("OpCooperativeMatrixMulAddKHR"));
    assert!(dis_view.contains("OpCooperativeMatrixLoadKHR"));
    assert!(dis_view.contains("OpCooperativeMatrixStoreKHR"));

    // (b) Direct PhysicalStorageBuffer (`Psb`) path (disable PipelineRobustness -> slots use PSB):
    let mut psb_desc = description("amd-780m-radv").expect("desc");
    psb_desc
        .extensions
        .insert(VkExtension::KhrCooperativeMatrix);
    psb_desc.extensions.insert(VkExtension::KhrShaderBfloat16);
    psb_desc.features.insert(VkFeature::CooperativeMatrix);
    psb_desc.features.insert(VkFeature::ShaderBFloat16Type);
    psb_desc
        .features
        .insert(VkFeature::ShaderBFloat16CooperativeMatrix);
    psb_desc.features.insert(VkFeature::VulkanMemoryModel);
    psb_desc
        .features
        .insert(VkFeature::VulkanMemoryModelDeviceScope);
    psb_desc.features.remove(&VkFeature::PipelineRobustness);
    psb_desc.limits.max_compute_shared_memory_size = 65536;
    let psb_prof = Device::from_queries(psb_desc, DevicePolicy::default())
        .expect("psb device")
        .profile()
        .clone();
    let (art_psb, plan_psb, _) =
        compile_kept_with(&bc_dev, "wmma_dev", &psb_prof, &LowerInputs::new())
            .expect("compile psb");
    assert_eq!(plan_psb.families.simd.wmma.quads.len(), 1);
    assert_eq!(
        plan_psb.families.simd.wmma.scratch_words_per_sg, 0,
        "psb plan={:#?}",
        plan_psb.families.simd.wmma
    );
    let (_, words_psb) = link_and_validate(&art_psb, &psb_prof).expect("link psb");
    assert_spirv_val_vk13(&words_psb, "wmma_direct_psb");
    let dis_psb = spirv_dis(&words_psb);
    assert!(dis_psb.contains("OpCooperativeMatrixMulAddKHR"));
    assert!(dis_psb.contains("PhysicalStorageBuffer"));
}

#[test]
fn wmma_gep_displaced_for_loop_runtime_stride_and_tk4_chain_validate() {
    let _guard = WMMA_ENV_LOCK.read().unwrap();
    let prof = rdna4_wmma_profile(DevicePolicy::default());

    // Exercises real MLX `steel_gemm_fused` idioms:
    // - `for`-loop (`entry -> header -> body -> header`, exit reading header phis),
    // - `TK = 4` (2 chained 16×16×16 WMMA quads per loop iteration in registers),
    // - GEP-displaced `origin = (0, 0)` pointers into LDS for A and B,
    // - Runtime leading dimension `ldc` (`insertelement <2 x i64>`) + GEP `C + 8*ldc` store!
    let ir = format!(
        r#"{AIR_HEADER}
@tg_a = internal addrspace(3) global [512 x half] undef, align 16
@tg_b = internal addrspace(3) global [512 x half] undef, align 16

define void @mlx_for_tk4(ptr addrspace(1) noundef readonly %in_a, ptr addrspace(1) noundef readonly %in_b, ptr addrspace(1) noundef writeonly %out_c, ptr addrspace(2) noundef readonly %params, i32 noundef %tid) local_unnamed_addr #0 {{
entry:
  %tid64 = zext i32 %tid to i64
  %ldc32 = load i32, ptr addrspace(2) %params, align 4
  %ldc64 = zext i32 %ldc32 to i64
  %p_k = getelementptr inbounds i32, ptr addrspace(2) %params, i64 1
  %k_iters = load i32, ptr addrspace(2) %p_k, align 4
  %zero = tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.0) #0
  br label %header

header:
  %k = phi i32 [ 0, %entry ], [ %k_next, %body ]
  %c00 = phi <64 x float> [ %zero, %entry ], [ %n00_1, %body ]
  %c01 = phi <64 x float> [ %zero, %entry ], [ %n01_1, %body ]
  %c10 = phi <64 x float> [ %zero, %entry ], [ %n10_1, %body ]
  %c11 = phi <64 x float> [ %zero, %entry ], [ %n11_1, %body ]
  %cond = icmp ult i32 %k, %k_iters
  br i1 %cond, label %body, label %exit

body:
  %pa_in = getelementptr inbounds half, ptr addrspace(1) %in_a, i64 %tid64
  %va = load half, ptr addrspace(1) %pa_in, align 2
  %pa_tg = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 %tid64
  store half %va, ptr addrspace(3) %pa_tg, align 2
  %pb_in = getelementptr inbounds half, ptr addrspace(1) %in_b, i64 %tid64
  %vb = load half, ptr addrspace(1) %pb_in, align 2
  %pb_tg = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_b, i64 0, i64 %tid64
  store half %vb, ptr addrspace(3) %pb_tg, align 2
  tail call void @air.wg.barrier(i32 2, i32 1) #0

  ; K-step 0 (cols 0..15 of A, rows 0..15 of B), GEP-displaced with origin=(0,0) and stride=32:
  %pa00 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 0
  %pa01 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 8
  %pa10 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 256
  %pa11 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 264
  %a00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pa00, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 32>, <2 x i64> zeroinitializer) #2
  %a01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pa01, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 32>, <2 x i64> zeroinitializer) #2
  %a10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pa10, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 32>, <2 x i64> zeroinitializer) #2
  %a11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pa11, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 32>, <2 x i64> zeroinitializer) #2

  %pb00 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_b, i64 0, i64 0
  %pb01 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_b, i64 0, i64 8
  %pb10 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_b, i64 0, i64 128
  %pb11 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_b, i64 0, i64 136
  %b00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pb00, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) #2
  %b01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pb01, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) #2
  %b10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pb10, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) #2
  %b11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pb11, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) #2

  %m00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b00, <64 x float> %c00) #0
  %m00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b10, <64 x float> %m00_0) #0
  %m01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b01, <64 x float> %c01) #0
  %m01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b11, <64 x float> %m01_0) #0
  %m10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b00, <64 x float> %c10) #0
  %m10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b10, <64 x float> %m10_0) #0
  %m11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b01, <64 x float> %c11) #0
  %m11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b11, <64 x float> %m11_0) #0

  ; K-step 1 (cols 16..31 of A, rows 16..31 of B), chained directly onto %m*_1:
  %qa00 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 16
  %qa01 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 24
  %qa10 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 272
  %qa11 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 280
  %aa00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %qa00, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 32>, <2 x i64> zeroinitializer) #2
  %aa01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %qa01, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 32>, <2 x i64> zeroinitializer) #2
  %aa10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %qa10, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 32>, <2 x i64> zeroinitializer) #2
  %aa11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %qa11, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 32>, <2 x i64> zeroinitializer) #2

  %qb00 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_b, i64 0, i64 256
  %qb01 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_b, i64 0, i64 264
  %qb10 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_b, i64 0, i64 384
  %qb11 = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_b, i64 0, i64 392
  %bb00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %qb00, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) #2
  %bb01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %qb01, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) #2
  %bb10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %qb10, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) #2
  %bb11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %qb11, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) #2

  %n00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %aa00, <64 x half> %bb00, <64 x float> %m00_1) #0
  %n00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %aa01, <64 x half> %bb10, <64 x float> %n00_0) #0
  %n01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %aa00, <64 x half> %bb01, <64 x float> %m01_1) #0
  %n01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %aa01, <64 x half> %bb11, <64 x float> %n01_0) #0
  %n10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %aa10, <64 x half> %bb00, <64 x float> %m10_1) #0
  %n10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %aa11, <64 x half> %bb10, <64 x float> %n10_0) #0
  %n11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %aa10, <64 x half> %bb01, <64 x float> %m11_1) #0
  %n11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %aa11, <64 x half> %bb11, <64 x float> %n11_0) #0

  %k_next = add nuw nsw i32 %k, 1
  br label %header

exit:
  %st0 = insertelement <2 x i64> <i64 1, i64 undef>, i64 %ldc64, i64 1
  %r8 = shl i64 %ldc64, 3
  %pc01 = getelementptr inbounds float, ptr addrspace(1) %out_c, i64 8
  %pc10 = getelementptr inbounds float, ptr addrspace(1) %out_c, i64 %r8
  %pc11 = getelementptr inbounds float, ptr addrspace(1) %pc10, i64 8
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %c00, ptr addrspace(1) %out_c, <2 x i64> <i64 8, i64 8>, <2 x i64> %st0, <2 x i64> zeroinitializer) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %c01, ptr addrspace(1) %pc01, <2 x i64> <i64 8, i64 8>, <2 x i64> %st0, <2 x i64> zeroinitializer) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %c10, ptr addrspace(1) %pc10, <2 x i64> <i64 8, i64 8>, <2 x i64> %st0, <2 x i64> zeroinitializer) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %c11, ptr addrspace(1) %pc11, <2 x i64> <i64 8, i64 8>, <2 x i64> %st0, <2 x i64> zeroinitializer) #1
  ret void
}}

declare void @air.wg.barrier(i32, i32) #0
declare <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float) #0
declare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>) #2
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half>, <64 x half>, <64 x float>) #0
declare void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float>, ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>) #1

!air.kernel = !{{!10}}
!10 = !{{ptr @mlx_for_tk4, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15, !16, !17}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"a"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"b"}}
!15 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}}
!16 = !{{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"params"}}
!17 = !{{i32 4, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
{AIR_FOOTER_COMMON}
"#
    );
    let Some(bc) = assemble_ir(&ir) else { return };
    let (art, plan, _) = compile_kept(&bc, "mlx_for_tk4", &prof).expect("compile mlx_for_tk4");
    assert_eq!(plan.families.simd.wmma.loop_accs.len(), 1);
    assert_eq!(plan.families.simd.wmma.quads.len(), 2);
    assert_eq!(
        plan.families.simd.wmma.scratch_words_per_sg, 0,
        "mlx_for_tk4 direct LDS + runtime-stride store must allocate 0 extra scratch; plan={:#?}",
        plan.families.simd.wmma
    );
    let (_, words) = link_and_validate(&art, &prof).expect("link mlx_for_tk4");
    assert_spirv_val_vk13(&words, "mlx_for_tk4");
    let dis = spirv_dis(&words);
    assert_eq!(
        dis.matches("OpCooperativeMatrixMulAddKHR").count(),
        2,
        "expected 2 chained OpCooperativeMatrixMulAddKHR in TK=4 loop:\n{dis}"
    );
    assert!(dis.contains("OpCooperativeMatrixStoreKHR"));
}

/// Build an MLX `steel/gemm/mma.h`-style 2×2 matmul where 16-bit (`half` or `bfloat`) LDS loads
/// are widened via vector `fpext <64 x T> to <64 x float>` before `simdgroup_multiply_accumulate`
/// in `<64 x float>`.
fn make_mlx_fpext_direct_ir(ab_ty: &str, ab_suf: &str) -> String {
    format!(
        r#"{AIR_HEADER}
@tg_a = internal addrspace(3) global [256 x {ab_ty}] undef, align 16
@tg_b = internal addrspace(3) global [256 x {ab_ty}] undef, align 16
@tg_c = internal addrspace(3) global [256 x float] undef, align 16

define void @mlx_fpext_direct(ptr addrspace(1) noundef readonly %in_a, ptr addrspace(1) noundef readonly %in_b, ptr addrspace(1) noundef writeonly %out_c, i32 noundef %tid) local_unnamed_addr #0 {{
  %tid64 = zext i32 %tid to i64
  %pa_in = getelementptr inbounds {ab_ty}, ptr addrspace(1) %in_a, i64 %tid64
  %va = load {ab_ty}, ptr addrspace(1) %pa_in, align 2
  %pa_tg = getelementptr inbounds [256 x {ab_ty}], ptr addrspace(3) @tg_a, i64 0, i64 %tid64
  store {ab_ty} %va, ptr addrspace(3) %pa_tg, align 2
  %pb_in = getelementptr inbounds {ab_ty}, ptr addrspace(1) %in_b, i64 %tid64
  %vb = load {ab_ty}, ptr addrspace(1) %pb_in, align 2
  %pb_tg = getelementptr inbounds [256 x {ab_ty}], ptr addrspace(3) @tg_b, i64 0, i64 %tid64
  store {ab_ty} %vb, ptr addrspace(3) %pb_tg, align 2
  tail call void @air.wg.barrier(i32 2, i32 1) #0

  %a00_16 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #2
  %a01_16 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #2
  %a10_16 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #2
  %a11_16 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #2

  %b00_16 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 0, i64 0>) #2
  %b01_16 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 8, i64 0>) #2
  %b10_16 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 0, i64 8>) #2
  %b11_16 = tail call fast <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 8, i64 8>) #2

  %a00 = fpext <64 x {ab_ty}> %a00_16 to <64 x float>
  %a01 = fpext <64 x {ab_ty}> %a01_16 to <64 x float>
  %a10 = fpext <64 x {ab_ty}> %a10_16 to <64 x float>
  %a11 = fpext <64 x {ab_ty}> %a11_16 to <64 x float>

  %b00 = fpext <64 x {ab_ty}> %b00_16 to <64 x float>
  %b01 = fpext <64 x {ab_ty}> %b01_16 to <64 x float>
  %b10 = fpext <64 x {ab_ty}> %b10_16 to <64 x float>
  %b11 = fpext <64 x {ab_ty}> %b11_16 to <64 x float>

  %m00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a00, <64 x float> %b00, <64 x float> zeroinitializer) #0
  %m00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a01, <64 x float> %b10, <64 x float> %m00_0) #0
  %m01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a00, <64 x float> %b01, <64 x float> zeroinitializer) #0
  %m01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a01, <64 x float> %b11, <64 x float> %m01_0) #0
  %m10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a10, <64 x float> %b00, <64 x float> zeroinitializer) #0
  %m10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a11, <64 x float> %b10, <64 x float> %m10_0) #0
  %m11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a10, <64 x float> %b01, <64 x float> zeroinitializer) #0
  %m11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a11, <64 x float> %b11, <64 x float> %m11_0) #0

  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m00_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m01_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m10_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m11_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #1
  tail call void @air.wg.barrier(i32 2, i32 1) #0
  %pc_tg = getelementptr inbounds [256 x float], ptr addrspace(3) @tg_c, i64 0, i64 %tid64
  %vc = load float, ptr addrspace(3) %pc_tg, align 4
  %pc_out = getelementptr inbounds float, ptr addrspace(1) %out_c, i64 %tid64
  store float %vc, ptr addrspace(1) %pc_out, align 4
  ret void
}}

declare void @air.wg.barrier(i32, i32) #0
declare <64 x {ab_ty}> @air.simdgroup_matrix_8x8_load.v64{ab_suf}.p3{ab_suf}(ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>) #2
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float>, <64 x float>, <64 x float>) #0
declare void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float>, ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>) #1

!air.kernel = !{{!10}}
!10 = !{{ptr @mlx_fpext_direct, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15, !16}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"{ab_ty}", !"air.arg_name", !"a"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"{ab_ty}", !"air.arg_name", !"b"}}
!15 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}}
!16 = !{{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
{AIR_FOOTER_COMMON}
"#
    )
}

/// Build an MLX `quantized.h`-style 2×2 matmul where register-dequantized `half`/`bfloat` values
/// are widened to `float` (`fpext` scalar or `<2 x T>` -> `extractelement`) and inserted into
/// `simdgroup_matrix<float, 8, 8>` via `insertelement`.
fn make_mlx_fpext_register_qmm_ir(a_ty: &str, b_ty: &str, vector_fpext: bool) -> String {
    let widen_a = if vector_fpext {
        format!(
            r#"
  %va2_0 = insertelement <2 x {a_ty}> undef, {a_ty} %ha0, i64 0
  %va2 = insertelement <2 x {a_ty}> %va2_0, {a_ty} %ha1, i64 1
  %fa2 = fpext <2 x {a_ty}> %va2 to <2 x float>
  %fa0 = extractelement <2 x float> %fa2, i64 0
  %fa1 = extractelement <2 x float> %fa2, i64 1
"#
        )
    } else {
        format!(
            r#"
  %fa0 = fpext {a_ty} %ha0 to float
  %fa1 = fpext {a_ty} %ha1 to float
"#
        )
    };
    let widen_b = format!(
        r#"
  %fb0 = fpext {b_ty} %hb0 to float
  %fb1 = fpext {b_ty} %hb1 to float
"#
    );
    format!(
        r#"{AIR_HEADER}
define void @mlx_qmm_fpext(ptr addrspace(1) noundef readonly %src, ptr addrspace(1) noundef writeonly %dst, i32 noundef %tid) local_unnamed_addr #0 {{
  %tid64 = zext i32 %tid to i64
  %ps = getelementptr inbounds float, ptr addrspace(1) %src, i64 %tid64
  %s0 = load float, ptr addrspace(1) %ps, align 4
  %ha0 = fptrunc float %s0 to {a_ty}
  %ha1 = fadd fast {a_ty} %ha0, %ha0
  %hb0 = fptrunc float %s0 to {b_ty}
  %hb1 = fadd fast {b_ty} %hb0, %hb0
{widen_a}
{widen_b}
  %a00_t = insertelement <64 x float> undef, float %fa0, i64 0
  %a00 = insertelement <64 x float> %a00_t, float %fa1, i64 1
  %a01_t = insertelement <64 x float> undef, float %fa1, i64 0
  %a01 = insertelement <64 x float> %a01_t, float %fa0, i64 1
  %a10_t = insertelement <64 x float> undef, float %fa0, i64 0
  %a10 = insertelement <64 x float> %a10_t, float 0.0, i64 1
  %a11_t = insertelement <64 x float> undef, float %fa1, i64 0
  %a11 = insertelement <64 x float> %a11_t, float %fa1, i64 1

  %b00_t = insertelement <64 x float> undef, float %fb0, i64 0
  %b00 = insertelement <64 x float> %b00_t, float %fb1, i64 1
  %b01_t = insertelement <64 x float> undef, float %fb1, i64 0
  %b01 = insertelement <64 x float> %b01_t, float %fb0, i64 1
  %b10_t = insertelement <64 x float> undef, float %fb0, i64 0
  %b10 = insertelement <64 x float> %b10_t, float %fb0, i64 1
  %b11_t = insertelement <64 x float> undef, float %fb1, i64 0
  %b11 = insertelement <64 x float> %b11_t, float %fb1, i64 1

  %m00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a00, <64 x float> %b00, <64 x float> zeroinitializer) #0
  %m00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a01, <64 x float> %b10, <64 x float> %m00_0) #0
  %m01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a00, <64 x float> %b01, <64 x float> zeroinitializer) #0
  %m01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a01, <64 x float> %b11, <64 x float> %m01_0) #0
  %m10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a10, <64 x float> %b00, <64 x float> zeroinitializer) #0
  %m10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a11, <64 x float> %b10, <64 x float> %m10_0) #0
  %m11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a10, <64 x float> %b01, <64 x float> zeroinitializer) #0
  %m11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a11, <64 x float> %b11, <64 x float> %m11_0) #0

  %e0 = extractelement <64 x float> %m00_1, i64 0
  %e1 = extractelement <64 x float> %m01_1, i64 0
  %e2 = extractelement <64 x float> %m10_1, i64 0
  %e3 = extractelement <64 x float> %m11_1, i64 0
  %s01 = fadd fast float %e0, %e1
  %s23 = fadd fast float %e2, %e3
  %out = fadd fast float %s01, %s23
  %pd = getelementptr inbounds float, ptr addrspace(1) %dst, i64 %tid64
  store float %out, ptr addrspace(1) %pd, align 4
  ret void
}}

declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float>, <64 x float>, <64 x float>) #0

!air.kernel = !{{!10}}
!10 = !{{ptr @mlx_qmm_fpext, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"src"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"dst"}}
!15 = !{{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
{AIR_FOOTER_COMMON}
"#
    )
}

#[test]
fn wmma_mlx_fpext_widened_half_and_bfloat_direct_and_qmm_validate() {
    let _guard = WMMA_ENV_LOCK.read().unwrap();
    let prof = rdna4_wmma_profile(DevicePolicy::default());

    // 1. Direct LDS `Load8x8<half|bfloat>` -> vector `fpext` -> `<64 x float>` MACs:
    //    must unwrap `fpext` into zero-scratch direct `OpCooperativeMatrixLoadKHR` + WMMA!
    for &(label, ab_ty, ab_suf) in &[
        ("mlx_fpext_direct_f16", "half", "f16"),
        ("mlx_fpext_direct_bf16", "bfloat", "bf16"),
    ] {
        let ir = make_mlx_fpext_direct_ir(ab_ty, ab_suf);
        let Some(bc) = assemble_ir(&ir) else { return };
        let (art, plan, _) = compile_kept(&bc, "mlx_fpext_direct", &prof)
            .unwrap_or_else(|e| panic!("{label} compile failed: {e}"));
        assert_eq!(
            plan.families.simd.wmma.quads.len(),
            1,
            "{label}: expected 1 WMMA quad; plan={:#?}",
            plan.families.simd.wmma
        );
        assert_eq!(
            plan.families.simd.wmma.scratch_words_per_sg, 0,
            "{label}: unwrapped direct fpext load must use 0 scratch LDS; plan={:#?}",
            plan.families.simd.wmma
        );
        let (_, words) = link_and_validate(&art, &prof)
            .unwrap_or_else(|e| panic!("{label} link_and_validate failed: {e}"));
        assert_spirv_val_vk13(&words, label);
        let dis = spirv_dis(&words);
        assert!(
            dis.contains("OpCooperativeMatrixMulAddKHR"),
            "{label}:\n{dis}"
        );
        assert!(
            dis.contains("OpCooperativeMatrixLoadKHR"),
            "{label}:\n{dis}"
        );
        assert!(
            dis.contains("OpCooperativeMatrixStoreKHR"),
            "{label}:\n{dis}"
        );
        if ab_suf == "bf16" {
            assert!(
                dis.contains("BFloat16CooperativeMatrixKHR"),
                "{label}: missing BFloat16CooperativeMatrixKHR:\n{dis}"
            );
        }
    }

    // 2. Register-dequantized (`qmm`-like) scalar & vectorized `fpext half|bfloat -> float`
    //    inserted into `<64 x float>` fragments -> per-simdgroup LDS re-staging -> WMMA!
    for &(label, a_ty, b_ty, vec_fpext) in &[
        ("mlx_qmm_fpext_f16_scalar", "half", "half", false),
        ("mlx_qmm_fpext_f16_vec", "half", "half", true),
        ("mlx_qmm_fpext_bf16_scalar", "bfloat", "bfloat", false),
        ("mlx_qmm_fpext_bf16_vec", "bfloat", "bfloat", true),
    ] {
        let ir = make_mlx_fpext_register_qmm_ir(a_ty, b_ty, vec_fpext);
        let Some(bc) = assemble_ir(&ir) else { return };
        let (art, plan, _) = compile_kept(&bc, "mlx_qmm_fpext", &prof)
            .unwrap_or_else(|e| panic!("{label} compile failed: {e}"));
        assert_eq!(
            plan.families.simd.wmma.quads.len(),
            1,
            "{label}: expected 1 WMMA quad; plan={:#?}",
            plan.families.simd.wmma
        );
        assert_eq!(
            plan.families.simd.wmma.scratch_words_per_sg, 256,
            "{label}: expected 256-word per-simdgroup LDS scratch"
        );
        let (_, words) = link_and_validate(&art, &prof)
            .unwrap_or_else(|e| panic!("{label} link_and_validate failed: {e}"));
        assert_spirv_val_vk13(&words, label);
        let dis = spirv_dis(&words);
        assert!(
            dis.contains("OpCooperativeMatrixMulAddKHR"),
            "{label}:\n{dis}"
        );
        assert!(dis.contains("BuiltIn SubgroupId"), "{label}:\n{dis}");
        if a_ty == "bfloat" {
            assert!(
                dis.contains("BFloat16CooperativeMatrixKHR"),
                "{label}: missing BFloat16CooperativeMatrixKHR:\n{dis}"
            );
        }
    }

    // 3. Strict conformance guard: mixed `fpext half` × `fpext bfloat` must NOT coalesce.
    let ir_mixed = make_mlx_fpext_register_qmm_ir("half", "bfloat", false);
    let Some(bc_mixed) = assemble_ir(&ir_mixed) else {
        return;
    };
    let (art_mix, plan_mix, _) =
        compile_kept(&bc_mixed, "mlx_qmm_fpext", &prof).expect("compile mixed fpext");
    assert!(
        plan_mix.families.simd.wmma.is_empty(),
        "mixed half × bfloat fpext must not coalesce into WMMA"
    );
    let (_, words_mix) = link_and_validate(&art_mix, &prof).expect("link mixed fpext");
    assert_spirv_val_vk13(&words_mix, "mlx_qmm_fpext_mixed_fallback");
    assert!(!spirv_dis(&words_mix).contains("OpCooperativeMatrixMulAddKHR"));
}

#[test]
fn wmma_mlx_steel_predicated_epilogue_lcssa_multiblock_loop_validates() {
    let _guard = WMMA_ENV_LOCK.read().unwrap();
    let prof = rdna4_wmma_profile(DevicePolicy::default());

    // Realistic MLX `steel_gemm_fused` kernel combining:
    // - Guarded K-loop (`if (k_iters > 0)` -> `preheader` -> loop vs bypass to `exit`),
    // - Multi-block K-loop body (`k_header` -> internal diamond `k_fast`/`k_safe` -> `k_mac` -> `k_latch`),
    // - LCSSA / guarded-loop merge `Phi`s at `exit` (`[ %zero, %entry ], [ %mXX_1, %k_latch ]`),
    // - Divergent boundary-guarded epilogue (`if (tid < edge_limit)` with `air.wg.barrier`),
    //   which enables `plan.families.simd.predication.is_some()` for the whole kernel,
    // - Multi-block post-loop epilogue (`epilogue_edge` & `epilogue_fast` both consuming `cXX.lcssa`).
    let ir = format!(
        r#"{AIR_HEADER}
@tg_a = internal addrspace(3) global [256 x half] undef, align 16
@tg_b = internal addrspace(3) global [256 x half] undef, align 16
@tg_tmp = internal addrspace(3) global [32 x float] undef, align 16

define void @mlx_steel_predicated(ptr addrspace(1) noundef readonly %in_a, ptr addrspace(1) noundef readonly %in_b, ptr addrspace(1) noundef writeonly %out_c, ptr addrspace(2) noundef readonly %params, i32 noundef %tid) local_unnamed_addr #0 {{
entry:
  %tid64 = zext i32 %tid to i64
  %k_iters = load i32, ptr addrspace(2) %params, align 4
  %p_edge = getelementptr inbounds i32, ptr addrspace(2) %params, i64 1
  %edge_limit = load i32, ptr addrspace(2) %p_edge, align 4
  %zero = tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.0) #0
  %has_k = icmp sgt i32 %k_iters, 0
  br i1 %has_k, label %preheader, label %exit

preheader:
  br label %k_header

k_header:
  %k = phi i32 [ 0, %preheader ], [ %k_next, %k_latch ]
  %c00 = phi <64 x float> [ %zero, %preheader ], [ %m00_1, %k_latch ]
  %c01 = phi <64 x float> [ %zero, %preheader ], [ %m01_1, %k_latch ]
  %c10 = phi <64 x float> [ %zero, %preheader ], [ %m10_1, %k_latch ]
  %c11 = phi <64 x float> [ %zero, %preheader ], [ %m11_1, %k_latch ]
  %k_even = and i32 %k, 1
  %is_even = icmp eq i32 %k_even, 0
  br i1 %is_even, label %k_load_fast, label %k_load_safe

k_load_fast:
  %pa_in = getelementptr inbounds half, ptr addrspace(1) %in_a, i64 %tid64
  %va = load half, ptr addrspace(1) %pa_in, align 2
  %pa_tg = getelementptr inbounds [256 x half], ptr addrspace(3) @tg_a, i64 0, i64 %tid64
  store half %va, ptr addrspace(3) %pa_tg, align 2
  br label %k_mac

k_load_safe:
  %pb_in = getelementptr inbounds half, ptr addrspace(1) %in_b, i64 %tid64
  %vb = load half, ptr addrspace(1) %pb_in, align 2
  %pb_tg = getelementptr inbounds [256 x half], ptr addrspace(3) @tg_b, i64 0, i64 %tid64
  store half %vb, ptr addrspace(3) %pb_tg, align 2
  br label %k_mac

k_mac:
  tail call void @air.wg.barrier(i32 2, i32 1) #0
  %a00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #2
  %a01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #2
  %a10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #2
  %a11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #2

  %b00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #2
  %b01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #2
  %b10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #2
  %b11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) @tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #2

  %m00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b00, <64 x float> %c00) #0
  %m00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b10, <64 x float> %m00_0) #0
  %m01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b01, <64 x float> %c01) #0
  %m01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b11, <64 x float> %m01_0) #0
  %m10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b00, <64 x float> %c10) #0
  %m10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b10, <64 x float> %m10_0) #0
  %m11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b01, <64 x float> %c11) #0
  %m11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b11, <64 x float> %m11_0) #0
  br label %k_latch

k_latch:
  %k_next = add nuw nsw i32 %k, 1
  %cont = icmp slt i32 %k_next, %k_iters
  br i1 %cont, label %k_header, label %exit

exit:
  %c00.lcssa = phi <64 x float> [ %zero, %entry ], [ %m00_1, %k_latch ]
  %c01.lcssa = phi <64 x float> [ %zero, %entry ], [ %m01_1, %k_latch ]
  %c10.lcssa = phi <64 x float> [ %zero, %entry ], [ %m10_1, %k_latch ]
  %c11.lcssa = phi <64 x float> [ %zero, %entry ], [ %m11_1, %k_latch ]
  ; Divergent per-thread branch with a workgroup barrier -> forces `predication.is_some()`!
  %is_edge = icmp ult i32 %tid, %edge_limit
  br i1 %is_edge, label %epilogue_edge, label %epilogue_fast

epilogue_edge:
  %e0 = extractelement <64 x float> %c00.lcssa, i64 0
  %e1 = extractelement <64 x float> %c01.lcssa, i64 0
  %s0 = fadd fast float %e0, %e1
  %tid_m = and i32 %tid, 31
  %tid_m64 = zext i32 %tid_m to i64
  %ptmp = getelementptr inbounds [32 x float], ptr addrspace(3) @tg_tmp, i64 0, i64 %tid_m64
  store float %s0, ptr addrspace(3) %ptmp, align 4
  tail call void @air.wg.barrier(i32 2, i32 1) #0
  %vtmp = load float, ptr addrspace(3) %ptmp, align 4
  %pout0 = getelementptr inbounds float, ptr addrspace(1) %out_c, i64 %tid64
  store float %vtmp, ptr addrspace(1) %pout0, align 4
  br label %done

epilogue_fast:
  %f0 = extractelement <64 x float> %c10.lcssa, i64 0
  %f1 = extractelement <64 x float> %c11.lcssa, i64 0
  %s1 = fadd fast float %f0, %f1
  %pout1 = getelementptr inbounds float, ptr addrspace(1) %out_c, i64 %tid64
  store float %s1, ptr addrspace(1) %pout1, align 4
  br label %done

done:
  ret void
}}

declare void @air.wg.barrier(i32, i32) #0
declare <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float) #0
declare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>) #2
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half>, <64 x half>, <64 x float>) #0

!air.kernel = !{{!10}}
!10 = !{{ptr @mlx_steel_predicated, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15, !16, !17}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"a"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"b"}}
!15 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}}
!16 = !{{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"params"}}
!17 = !{{i32 4, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
{AIR_FOOTER_COMMON}
"#
    );
    let Some(bc) = assemble_ir(&ir) else { return };
    let (art, plan, _) =
        compile_kept(&bc, "mlx_steel_predicated", &prof).expect("compile mlx_steel_predicated");
    assert!(
        plan.families.simd.predication.is_some(),
        "test must exercise predication.is_some() on a divergent epilogue barrier"
    );
    assert_eq!(
        plan.families.simd.wmma.loop_accs.len(),
        1,
        "expected 1 loop_acc across guarded multi-block K-loop + LCSSA phis; plan={:#?}",
        plan.families.simd.wmma
    );
    assert_eq!(plan.families.simd.wmma.quads.len(), 1);
    let (_, words) = link_and_validate(&art, &prof).expect("link mlx_steel_predicated");
    assert_spirv_val_vk13(&words, "mlx_steel_predicated");
    let dis = spirv_dis(&words);
    assert!(
        dis.contains("OpCooperativeMatrixMulAddKHR"),
        "expected WMMA inside uniform K-loop despite predicated epilogue:\n{dis}"
    );
    assert!(dis.contains("OpCooperativeMatrixLoadKHR"));
}

#[test]
fn wmma_mlx_dynamic_threadgroup_zero_scratch_and_capped_lds_validates() {
    let _guard = WMMA_ENV_LOCK.read().unwrap();
    let prof = rdna4_wmma_profile(DevicePolicy::default());

    // 1. Dynamic `[[threadgroup(0)]]` (`!tg.regions.is_empty()`) with zero-scratch direct loads,
    //    guarded LCSSA K-loop, and direct device store -> MUST coalesce with 0 extra scratch!
    let ir_dyn_tg = format!(
        r#"{AIR_HEADER}
define void @mlx_dyn_tg(ptr addrspace(3) noundef %tg_buf, ptr addrspace(1) noundef readonly %in_a, ptr addrspace(1) noundef writeonly %out_c, ptr addrspace(2) noundef readonly %params, i32 noundef %tid) local_unnamed_addr #0 {{
entry:
  %tid64 = zext i32 %tid to i64
  %k_iters = load i32, ptr addrspace(2) %params, align 4
  %zero = tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.0) #0
  %tg_b = getelementptr inbounds half, ptr addrspace(3) %tg_buf, i64 256
  %has_k = icmp sgt i32 %k_iters, 0
  br i1 %has_k, label %k_loop, label %exit

k_loop:
  %k = phi i32 [ 0, %entry ], [ %k_next, %k_loop ]
  %c00 = phi <64 x float> [ %zero, %entry ], [ %m00_1, %k_loop ]
  %c01 = phi <64 x float> [ %zero, %entry ], [ %m01_1, %k_loop ]
  %c10 = phi <64 x float> [ %zero, %entry ], [ %m10_1, %k_loop ]
  %c11 = phi <64 x float> [ %zero, %entry ], [ %m11_1, %k_loop ]

  %pa_in = getelementptr inbounds half, ptr addrspace(1) %in_a, i64 %tid64
  %va = load half, ptr addrspace(1) %pa_in, align 2
  %pa_tg = getelementptr inbounds half, ptr addrspace(3) %tg_buf, i64 %tid64
  store half %va, ptr addrspace(3) %pa_tg, align 2
  %pb_tg = getelementptr inbounds half, ptr addrspace(3) %tg_b, i64 %tid64
  store half %va, ptr addrspace(3) %pb_tg, align 2
  tail call void @air.wg.barrier(i32 2, i32 1) #0

  %a00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %tg_buf, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #2
  %a01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %tg_buf, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #2
  %a10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %tg_buf, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #2
  %a11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %tg_buf, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #2

  %b00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #2
  %b01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #2
  %b10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #2
  %b11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %tg_b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #2

  %m00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b00, <64 x float> %c00) #0
  %m00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b10, <64 x float> %m00_0) #0
  %m01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b01, <64 x float> %c01) #0
  %m01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b11, <64 x float> %m01_0) #0
  %m10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b00, <64 x float> %c10) #0
  %m10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b10, <64 x float> %m10_0) #0
  %m11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b01, <64 x float> %c11) #0
  %m11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b11, <64 x float> %m11_0) #0

  %k_next = add nuw nsw i32 %k, 1
  %cont = icmp slt i32 %k_next, %k_iters
  br i1 %cont, label %k_loop, label %exit

exit:
  %c00.out = phi <64 x float> [ %zero, %entry ], [ %m00_1, %k_loop ]
  %c01.out = phi <64 x float> [ %zero, %entry ], [ %m01_1, %k_loop ]
  %c10.out = phi <64 x float> [ %zero, %entry ], [ %m10_1, %k_loop ]
  %c11.out = phi <64 x float> [ %zero, %entry ], [ %m11_1, %k_loop ]
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %c00.out, ptr addrspace(1) %out_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %c01.out, ptr addrspace(1) %out_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %c10.out, ptr addrspace(1) %out_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %c11.out, ptr addrspace(1) %out_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #1
  ret void
}}

declare void @air.wg.barrier(i32, i32) #0
declare <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float) #0
declare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>) #2
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half>, <64 x half>, <64 x float>) #0
declare void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float>, ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>) #1

!air.kernel = !{{!10}}
!10 = !{{ptr @mlx_dyn_tg, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15, !16, !17}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"tg_buf"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"a"}}
!15 = !{{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}}
!16 = !{{i32 3, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"params"}}
!17 = !{{i32 4, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
{AIR_FOOTER_COMMON}
"#
    );
    let Some(bc_dyn) = assemble_ir(&ir_dyn_tg) else {
        return;
    };
    let (art_dyn, plan_dyn, _) =
        compile_kept(&bc_dyn, "mlx_dyn_tg", &prof).expect("compile dyn_tg");
    assert_eq!(plan_dyn.families.simd.wmma.quads.len(), 1);
    assert_eq!(plan_dyn.families.simd.wmma.loop_accs.len(), 1);
    assert_eq!(
        plan_dyn.families.simd.wmma.scratch_words_per_sg, 0,
        "dynamic [[threadgroup(0)]] direct WMMA must require 0 extra scratch; plan={:#?}",
        plan_dyn.families.simd.wmma
    );
    let (_, words_dyn) = link_and_validate(&art_dyn, &prof).expect("link dyn_tg");
    assert_spirv_val_vk13(&words_dyn, "mlx_dyn_tg_zero_scratch");
    let dis_dyn = spirv_dis(&words_dyn);
    assert!(dis_dyn.contains("OpCooperativeMatrixMulAddKHR"));
    assert!(dis_dyn.contains("OpCooperativeMatrixLoadKHR"));
    assert!(dis_dyn.contains("OpCooperativeMatrixStoreKHR"));

    // 2. Large static LDS (40 KiB `As`+`Bs`, NO `work_group_size` metadata -> `max_sg = 32` would
    //    blow 64 KiB uncapped!) with register-staged `qmm` -> MUST succeed with capped-slot
    //    scratch (`scratch_slot_cap = Some(cap)` where `40 KiB + cap * 1 KiB <= 64 KiB`)!
    let ir_40k = make_qmm_register_ir("half", "f16", 10240); // 40,960 bytes static LDS
    let Some(bc_40k) = assemble_ir(&ir_40k) else {
        return;
    };
    let (art_40k, plan_40k, _) =
        compile_kept(&bc_40k, "qmm_dequant", &prof).expect("compile 40k capped");
    assert_eq!(
        plan_40k.families.simd.wmma.quads.len(),
        1,
        "40 KiB static LDS + capped scratch must coalesce; plan={:#?}",
        plan_40k.families.simd.wmma
    );
    assert_eq!(plan_40k.families.simd.wmma.scratch_words_per_sg, 256);
    assert!(
        plan_40k
            .families
            .simd
            .wmma
            .scratch_slot_cap
            .is_some_and(|cap| (8..=24).contains(&cap)),
        "expected capped scratch slots in 8..=24 for 40 KiB static LDS; got {:?}",
        plan_40k.families.simd.wmma.scratch_slot_cap
    );
    let (_, words_40k) = link_and_validate(&art_40k, &prof).expect("link 40k capped");
    assert_spirv_val_vk13(&words_40k, "qmm_40k_capped_lds");
    let dis_40k = spirv_dis(&words_40k);
    assert!(dis_40k.contains("OpCooperativeMatrixMulAddKHR"));
    assert!(dis_40k.contains("BuiltIn SubgroupId"));
}

#[test]
fn wmma_mlx_phi_select_tg_ptrs_and_cross_block_fpext_and_private_spill_validates() {
    let _guard = WMMA_ENV_LOCK.read().unwrap();
    let prof = rdna4_wmma_profile(DevicePolicy::default());

    // Exercises Blocker 3:
    // - LSR-split parallel loop-carried pointer `Phi`s (`%pa00..%pa11`) advancing by stride each iter,
    // - Double-buffered ping-pong `Select` pointers (`%pb00..%pb11`) on the same condition `%flip`,
    // - Cross-block `Load8x8<half>` + `fpext <64 x half> to <64 x float>` in dominating `k_load`
    //   feeding `<64 x float>` MACs in `k_mac`,
    // - Private stack `alloca` spill interleaved between `a00` and `a11` loads,
    // - Un-CSE'd duplicate `Load8x8` (`%a00_dup`) sharing identical address with `%a00_16`.
    let ir = format!(
        r#"{AIR_HEADER}
@tg_a = internal addrspace(3) global [512 x half] undef, align 16
@tg_b0 = internal addrspace(3) global [256 x half] undef, align 16
@tg_b1 = internal addrspace(3) global [256 x half] undef, align 16
@tg_c = internal addrspace(3) global [256 x float] undef, align 16

define void @mlx_phi_select_fpext(ptr addrspace(1) noundef readonly %in_a, ptr addrspace(1) noundef writeonly %out_c, i32 noundef %tid) local_unnamed_addr #0 {{
entry:
  %spill = alloca float, align 4
  %tid64 = zext i32 %tid to i64
  %pa_in = getelementptr inbounds half, ptr addrspace(1) %in_a, i64 %tid64
  %va = load half, ptr addrspace(1) %pa_in, align 2
  %pa_tg = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 %tid64
  store half %va, ptr addrspace(3) %pa_tg, align 2
  %pb0_tg = getelementptr inbounds [256 x half], ptr addrspace(3) @tg_b0, i64 0, i64 %tid64
  store half %va, ptr addrspace(3) %pb0_tg, align 2
  %pb1_tg = getelementptr inbounds [256 x half], ptr addrspace(3) @tg_b1, i64 0, i64 %tid64
  store half %va, ptr addrspace(3) %pb1_tg, align 2
  tail call void @air.wg.barrier(i32 2, i32 1) #0
  %zero = tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.0) #0
  %pa00.init = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 0
  %pa01.init = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 8
  %pa10.init = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 256
  %pa11.init = getelementptr inbounds [512 x half], ptr addrspace(3) @tg_a, i64 0, i64 264
  br label %k_load

k_load:
  %k = phi i32 [ 0, %entry ], [ %k_next, %k_mac ]
  %c00 = phi <64 x float> [ %zero, %entry ], [ %m00_1, %k_mac ]
  %c01 = phi <64 x float> [ %zero, %entry ], [ %m01_1, %k_mac ]
  %c10 = phi <64 x float> [ %zero, %entry ], [ %m10_1, %k_mac ]
  %c11 = phi <64 x float> [ %zero, %entry ], [ %m11_1, %k_mac ]

  ; 4 LSR-split parallel pointer Phis into `@tg_a` (stride=32 halfs, advancing by +16 halfs/iter):
  %pa00 = phi ptr addrspace(3) [ %pa00.init, %entry ], [ %pa00.next, %k_mac ]
  %pa01 = phi ptr addrspace(3) [ %pa01.init, %entry ], [ %pa01.next, %k_mac ]
  %pa10 = phi ptr addrspace(3) [ %pa10.init, %entry ], [ %pa10.next, %k_mac ]
  %pa11 = phi ptr addrspace(3) [ %pa11.init, %entry ], [ %pa11.next, %k_mac ]

  ; Double-buffered ping-pong `select` pointers for B:
  %k_bit = and i32 %k, 1
  %flip = icmp eq i32 %k_bit, 0
  %pb00 = select i1 %flip, ptr addrspace(3) getelementptr inbounds ([256 x half], ptr addrspace(3) @tg_b0, i64 0, i64 0), ptr addrspace(3) getelementptr inbounds ([256 x half], ptr addrspace(3) @tg_b1, i64 0, i64 0)
  %pb01 = select i1 %flip, ptr addrspace(3) getelementptr inbounds ([256 x half], ptr addrspace(3) @tg_b0, i64 0, i64 8), ptr addrspace(3) getelementptr inbounds ([256 x half], ptr addrspace(3) @tg_b1, i64 0, i64 8)
  %pb10 = select i1 %flip, ptr addrspace(3) getelementptr inbounds ([256 x half], ptr addrspace(3) @tg_b0, i64 0, i64 128), ptr addrspace(3) getelementptr inbounds ([256 x half], ptr addrspace(3) @tg_b1, i64 0, i64 128)
  %pb11 = select i1 %flip, ptr addrspace(3) getelementptr inbounds ([256 x half], ptr addrspace(3) @tg_b0, i64 0, i64 136), ptr addrspace(3) getelementptr inbounds ([256 x half], ptr addrspace(3) @tg_b1, i64 0, i64 136)

  ; Load A + private alloca spill between loads + duplicate Load8x8 + cross-block fpext:
  %a00_16 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pa00, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 32>, <2 x i64> zeroinitializer) #2
  store float 1.0, ptr %spill, align 4
  %a01_16 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pa01, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 32>, <2 x i64> zeroinitializer) #2
  %a10_16 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pa10, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 32>, <2 x i64> zeroinitializer) #2
  %a11_16 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pa11, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 32>, <2 x i64> zeroinitializer) #2

  %a00 = fpext <64 x half> %a00_16 to <64 x float>
  %a01 = fpext <64 x half> %a01_16 to <64 x float>
  %a10 = fpext <64 x half> %a10_16 to <64 x float>
  %a11 = fpext <64 x half> %a11_16 to <64 x float>

  %b00_16 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pb00, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) #2
  %b01_16 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pb01, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) #2
  %b10_16 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pb10, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) #2
  %b11_16 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3) %pb11, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 16>, <2 x i64> zeroinitializer) #2

  %b00 = fpext <64 x half> %b00_16 to <64 x float>
  %b01 = fpext <64 x half> %b01_16 to <64 x float>
  %b10 = fpext <64 x half> %b10_16 to <64 x float>
  %b11 = fpext <64 x half> %b11_16 to <64 x float>
  br label %k_mac

k_mac:
  %m00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a00, <64 x float> %b00, <64 x float> %c00) #0
  %m00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a01, <64 x float> %b10, <64 x float> %m00_0) #0
  %m01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a00, <64 x float> %b01, <64 x float> %c01) #0
  %m01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a01, <64 x float> %b11, <64 x float> %m01_0) #0
  %m10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a10, <64 x float> %b00, <64 x float> %c10) #0
  %m10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a11, <64 x float> %b10, <64 x float> %m10_0) #0
  %m11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a10, <64 x float> %b01, <64 x float> %c11) #0
  %m11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a11, <64 x float> %b11, <64 x float> %m11_0) #0

  %pa00.next = getelementptr inbounds half, ptr addrspace(3) %pa00, i64 16
  %pa01.next = getelementptr inbounds half, ptr addrspace(3) %pa01, i64 16
  %pa10.next = getelementptr inbounds half, ptr addrspace(3) %pa10, i64 16
  %pa11.next = getelementptr inbounds half, ptr addrspace(3) %pa11, i64 16
  %k_next = add nuw nsw i32 %k, 1
  %cont = icmp ult i32 %k_next, 2
  br i1 %cont, label %k_load, label %exit

exit:
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m00_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m01_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m10_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> %m11_1, ptr addrspace(3) @tg_c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #1
  tail call void @air.wg.barrier(i32 2, i32 1) #0
  %spv = load float, ptr %spill, align 4
  %pc_tg = getelementptr inbounds [256 x float], ptr addrspace(3) @tg_c, i64 0, i64 %tid64
  %vc = load float, ptr addrspace(3) %pc_tg, align 4
  %sum = fadd fast float %vc, %spv
  %pout = getelementptr inbounds float, ptr addrspace(1) %out_c, i64 %tid64
  store float %sum, ptr addrspace(1) %pout, align 4
  ret void
}}

declare void @air.wg.barrier(i32, i32) #0
declare <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float) #0
declare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p3f16(ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>) #2
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float>, <64 x float>, <64 x float>) #0
declare void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float>, ptr addrspace(3), <2 x i64>, <2 x i64>, <2 x i64>) #1

!air.kernel = !{{!10}}
!10 = !{{ptr @mlx_phi_select_fpext, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"a"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}}
!15 = !{{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
{AIR_FOOTER_COMMON}
"#
    );
    let Some(bc) = assemble_ir(&ir) else { return };
    let (art, plan, _) =
        compile_kept(&bc, "mlx_phi_select_fpext", &prof).expect("compile mlx_phi_select_fpext");
    assert_eq!(plan.families.simd.wmma.quads.len(), 1);
    assert_eq!(plan.families.simd.wmma.loop_accs.len(), 1);
    assert_eq!(
        plan.families.simd.wmma.direct_loads.len(),
        2,
        "expected both Phi-stepped A and Select-buffered B to unwrap cross-block fpext into DirectLoad; plan={:#?}",
        plan.families.simd.wmma
    );
    assert_eq!(
        plan.families.simd.wmma.scratch_words_per_sg, 0,
        "direct cross-block fpext + Phi/Select pointers must allocate 0 extra scratch; plan={:#?}",
        plan.families.simd.wmma
    );
    let (_, words) = link_and_validate(&art, &prof).expect("link mlx_phi_select_fpext");
    assert_spirv_val_vk13(&words, "mlx_phi_select_fpext");
    let dis = spirv_dis(&words);
    assert!(dis.contains("OpCooperativeMatrixMulAddKHR"));
    assert!(dis.contains("OpCooperativeMatrixLoadKHR"));
    assert!(dis.contains("OpCooperativeMatrixStoreKHR"));
}

/// Build an MLX `qmm4`-style kernel where activations `A` are `fpext`ed 16-bit floats and weights
/// `B` are register-dequantized in `f32` (`uitofp(w & 15) * scale + bias` / `fma`), or a negative
/// true-`f32` variant that MUST NOT coalesce.
fn make_mlx_qmm4_dequant_ir(mode: &str) -> String {
    let (extra_decls, setup_ab) = match mode {
        "qmm4_f16" => (
            "declare float @air.fma.f32(float, float, float) #0",
            r#"
  %pa = getelementptr inbounds half, ptr addrspace(1) %in_a, i64 %tid64
  %ha0 = load half, ptr addrspace(1) %pa, align 2
  %ha1 = fadd fast half %ha0, %ha0
  %fa0 = fpext half %ha0 to float
  %fa1 = fpext half %ha1 to float

  %pw = getelementptr inbounds i32, ptr addrspace(1) %in_w, i64 %tid64
  %packed = load i32, ptr addrspace(1) %pw, align 4
  %w0_i = and i32 %packed, 15
  %w1_s = lshr i32 %packed, 28
  %w0_f = uitofp i32 %w0_i to float
  %w1_f = uitofp i32 %w1_s to float
  %ps = getelementptr inbounds half, ptr addrspace(1) %in_scales, i64 %tid64
  %scale_h = load half, ptr addrspace(1) %ps, align 2
  %scale_f = fpext half %scale_h to float
  %bias_f = fpext half %ha0 to float
  %mul0 = fmul fast float %w0_f, %scale_f
  %fb0 = fadd fast float %mul0, %bias_f
  %fb1 = tail call fast float @air.fma.f32(float %w1_f, float %scale_f, float %bias_f) #0
"#,
        ),
        "qmm4_bf16_emulated" => (
            "",
            r#"
  %pw = getelementptr inbounds i32, ptr addrspace(1) %in_w, i64 %tid64
  %packed = load i32, ptr addrspace(1) %pw, align 4
  ; Emulated bfloat16 activations via `shl 16` and `and 0xFFFF0000`:
  %a_lo_i = shl i32 %packed, 16
  %a_hi_i = and i32 %packed, -65536
  %fa0 = bitcast i32 %a_lo_i to float
  %fa1 = bitcast i32 %a_hi_i to float

  ; 4-bit quantized weights dequantized with emulated bf16 scale + bias:
  %w0_i = and i32 %packed, 15
  %w1_i = lshr i32 %packed, 24
  %w0_f = uitofp i32 %w0_i to float
  %w1_f = uitofp i32 %w1_i to float
  %fb0_m = fmul fast float %w0_f, %fa0
  %fb0 = fadd fast float %fb0_m, %fa1
  %fb1_m = fmul fast float %w1_f, %fa1
  %fb1 = fadd fast float %fb1_m, %fa0
"#,
        ),
        "true_f32_reject" => (
            "",
            r#"
  %pa = getelementptr inbounds half, ptr addrspace(1) %in_a, i64 %tid64
  %ha0 = load half, ptr addrspace(1) %pa, align 2
  %fa0 = fpext half %ha0 to float
  %fa1 = fpext half %ha0 to float

  ; True f32 weight loaded from buffer -> MUST NOT narrow to f16 WMMA!
  %pw_f = getelementptr inbounds float, ptr addrspace(1) %in_w, i64 %tid64
  %wf = load float, ptr addrspace(1) %pw_f, align 4
  %fb0 = fmul fast float %wf, %fa0
  %fb1 = fadd fast float %wf, %fa1
"#,
        ),
        "unbounded_int_reject" => (
            "",
            r#"
  %pa = getelementptr inbounds half, ptr addrspace(1) %in_a, i64 %tid64
  %ha0 = load half, ptr addrspace(1) %pa, align 2
  %fa0 = fpext half %ha0 to float
  %fa1 = fpext half %ha0 to float

  ; Unbounded 32-bit `uitofp i32` (not <=8 bits!) -> MUST NOT narrow to f16 WMMA!
  %pw = getelementptr inbounds i32, ptr addrspace(1) %in_w, i64 %tid64
  %big_i = load i32, ptr addrspace(1) %pw, align 4
  %big_f = uitofp i32 %big_i to float
  %fb0 = fmul fast float %big_f, %fa0
  %fb1 = fadd fast float %big_f, %fa1
"#,
        ),
        _ => unreachable!(),
    };

    format!(
        r#"{AIR_HEADER}
define void @mlx_qmm4(ptr addrspace(1) noundef readonly %in_a, ptr addrspace(1) noundef readonly %in_w, ptr addrspace(1) noundef readonly %in_scales, ptr addrspace(1) noundef writeonly %out_c, i32 noundef %tid) local_unnamed_addr #0 {{
  %tid64 = zext i32 %tid to i64
{setup_ab}
  %a00_t = insertelement <64 x float> undef, float %fa0, i64 0
  %a00 = insertelement <64 x float> %a00_t, float %fa1, i64 1
  %a01_t = insertelement <64 x float> undef, float %fa1, i64 0
  %a01 = insertelement <64 x float> %a01_t, float %fa0, i64 1
  %a10_t = insertelement <64 x float> undef, float %fa0, i64 0
  %a10 = insertelement <64 x float> %a10_t, float 0.0, i64 1
  %a11_t = insertelement <64 x float> undef, float %fa1, i64 0
  %a11 = insertelement <64 x float> %a11_t, float %fa1, i64 1

  %b00_t = insertelement <64 x float> undef, float %fb0, i64 0
  %b00 = insertelement <64 x float> %b00_t, float %fb1, i64 1
  %b01_t = insertelement <64 x float> undef, float %fb1, i64 0
  %b01 = insertelement <64 x float> %b01_t, float %fb0, i64 1
  %b10_t = insertelement <64 x float> undef, float %fb0, i64 0
  %b10 = insertelement <64 x float> %b10_t, float %fb0, i64 1
  %b11_t = insertelement <64 x float> undef, float %fb1, i64 0
  %b11 = insertelement <64 x float> %b11_t, float %fb1, i64 1

  %m00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a00, <64 x float> %b00, <64 x float> zeroinitializer) #0
  %m00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a01, <64 x float> %b10, <64 x float> %m00_0) #0
  %m01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a00, <64 x float> %b01, <64 x float> zeroinitializer) #0
  %m01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a01, <64 x float> %b11, <64 x float> %m01_0) #0
  %m10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a10, <64 x float> %b00, <64 x float> zeroinitializer) #0
  %m10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a11, <64 x float> %b10, <64 x float> %m10_0) #0
  %m11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a10, <64 x float> %b01, <64 x float> zeroinitializer) #0
  %m11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a11, <64 x float> %b11, <64 x float> %m11_0) #0

  %e0 = extractelement <64 x float> %m00_1, i64 0
  %e1 = extractelement <64 x float> %m01_1, i64 0
  %e2 = extractelement <64 x float> %m10_1, i64 0
  %e3 = extractelement <64 x float> %m11_1, i64 0
  %s01 = fadd fast float %e0, %e1
  %s23 = fadd fast float %e2, %e3
  %out = fadd fast float %s01, %s23
  %pd = getelementptr inbounds float, ptr addrspace(1) %out_c, i64 %tid64
  store float %out, ptr addrspace(1) %pd, align 4
  ret void
}}

{extra_decls}
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float>, <64 x float>, <64 x float>) #0

!air.kernel = !{{!10}}
!10 = !{{ptr @mlx_qmm4, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15, !16, !17}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"a"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"w"}}
!15 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"scales"}}
!16 = !{{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}}
!17 = !{{i32 4, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
{AIR_FOOTER_COMMON}
"#
    )
}

#[test]
fn wmma_mlx_qmm4_dequant_f16_bf16_and_strict_f32_reject_validate() {
    let _guard = WMMA_ENV_LOCK.read().unwrap();
    let prof = rdna4_wmma_profile(DevicePolicy::default());

    for &(mode, expect_bf16) in &[("qmm4_f16", false), ("qmm4_bf16_emulated", true)] {
        let ir = make_mlx_qmm4_dequant_ir(mode);
        let Some(bc) = assemble_ir(&ir) else { return };
        let (art, plan, _) =
            compile_kept(&bc, "mlx_qmm4", &prof).unwrap_or_else(|e| panic!("{mode}: {e}"));
        assert_eq!(
            plan.families.simd.wmma.quads.len(),
            1,
            "{mode}: expected 1 WMMA quad; plan={:#?}",
            plan.families.simd.wmma
        );
        let (_, words) = link_and_validate(&art, &prof).expect("link qmm4");
        assert_spirv_val_vk13(&words, mode);
        let dis = spirv_dis(&words);
        assert!(
            dis.contains("OpCooperativeMatrixMulAddKHR"),
            "{mode}: missing OpCooperativeMatrixMulAddKHR:\n{dis}"
        );
        if expect_bf16 {
            assert!(
                dis.contains("BFloat16CooperativeMatrixKHR"),
                "{mode}: missing BFloat16CooperativeMatrixKHR:\n{dis}"
            );
        }
    }

    for &neg_mode in &["true_f32_reject", "unbounded_int_reject"] {
        let ir = make_mlx_qmm4_dequant_ir(neg_mode);
        let Some(bc) = assemble_ir(&ir) else { return };
        let (art, plan, _) =
            compile_kept(&bc, "mlx_qmm4", &prof).unwrap_or_else(|e| panic!("{neg_mode}: {e}"));
        assert!(
            plan.families.simd.wmma.is_empty(),
            "{neg_mode}: MUST NOT coalesce into WMMA; plan={:#?}",
            plan.families.simd.wmma
        );
        let (_, words) = link_and_validate(&art, &prof).expect("link neg");
        assert_spirv_val_vk13(&words, neg_mode);
        assert!(!spirv_dis(&words).contains("OpCooperativeMatrixMulAddKHR"));
    }
}

/// RDNA 4 compute profile with `VK_KHR_cooperative_matrix`, `VK_KHR_shader_bfloat16`, and
/// `VK_EXT_shader_float8` (`shaderFloat8` + `shaderFloat8CooperativeMatrix`).
fn rdna4_wmma_fp8_profile(policy: DevicePolicy) -> DeviceProfile {
    let mut desc = description("amd-780m-radv").expect("amd-780m-radv description");
    desc.extensions.insert(VkExtension::KhrCooperativeMatrix);
    desc.extensions.insert(VkExtension::KhrShaderBfloat16);
    desc.extensions.insert(VkExtension::ExtShaderFloat8);
    desc.features.insert(VkFeature::CooperativeMatrix);
    desc.features.insert(VkFeature::ShaderBFloat16Type);
    desc.features
        .insert(VkFeature::ShaderBFloat16CooperativeMatrix);
    desc.features.insert(VkFeature::ShaderFloat8);
    desc.features
        .insert(VkFeature::ShaderFloat8CooperativeMatrix);
    desc.features.insert(VkFeature::VulkanMemoryModel);
    desc.features
        .insert(VkFeature::VulkanMemoryModelDeviceScope);
    desc.limits.max_compute_shared_memory_size = 65536;
    Device::from_queries(desc, policy)
        .expect("rdna4 wmma fp8 device")
        .profile()
        .clone()
}

#[test]
fn wmma_partial_threadgroups_unblocks_tail_with_unpack_and_blocks_partial_groups() {
    let _guard = WMMA_ENV_LOCK.read().unwrap();
    let prof = rdna4_wmma_profile(DevicePolicy::default());

    let ir_with_barrier = make_lds_2x2_ir("half", "f16", "float", "f32", false, false, false);
    let ir_no_barrier =
        ir_with_barrier.replace("  tail call void @air.wg.barrier(i32 2, i32 1) #0\n", "");
    assert_ne!(ir_with_barrier, ir_no_barrier, "expected barrier stripped");
    let Some(bc_no_barrier) = assemble_ir(&ir_no_barrier) else {
        return;
    };
    let Some(bc_with_barrier) = assemble_ir(&ir_with_barrier) else {
        return;
    };

    // Baseline (`partial_threadgroups = false`): barrier-free 2x2 matmul uses DirectStore.
    let (_, plan_full, _) =
        compile_kept(&bc_no_barrier, "wmma_lds", &prof).expect("full grid barrier-free");
    assert_eq!(plan_full.families.simd.wmma.quads.len(), 1);
    assert_eq!(
        plan_full.families.simd.wmma.direct_stores.len(),
        1,
        "baseline full-grid kernel should use DirectStore"
    );

    // 1. Barrier-free 2x2 matmul under `partial_threadgroups = true`:
    //    `predication.partial_groups` is false, so WMMA coalescing stays active while stores are
    //    forced through `UnpackToFragments` (zero `OpCooperativeMatrixStoreKHR`).
    let partial_inputs = LowerInputs {
        partial_threadgroups: true,
        ..LowerInputs::default()
    };
    let (art, plan, _) = compile_kept_with(&bc_no_barrier, "wmma_lds", &prof, &partial_inputs)
        .expect("partial_threadgroups barrier-free");
    assert!(
        !plan
            .families
            .simd
            .predication
            .as_ref()
            .is_some_and(|p| p.partial_groups),
        "barrier-free kernel must not set predication.partial_groups"
    );
    assert_eq!(
        plan.families.simd.wmma.quads.len(),
        1,
        "barrier-free partial_threadgroups kernel must coalesce WMMA; plan={:#?}",
        plan.families.simd.wmma
    );
    assert!(
        plan.families.simd.wmma.direct_stores.is_empty(),
        "partial_threadgroups must force UnpackToFragments instead of DirectStore"
    );
    assert_eq!(
        plan.families.simd.wmma.quads[0].out,
        crate::lower::simd::wmma_coalesce::QuadAccOut::UnpackToFragments,
        "partial_threadgroups tail quad must unpack to per-lane fragments"
    );
    assert_eq!(
        plan.families.simd.wmma.scratch_words_per_sg, 256,
        "UnpackToFragments must allocate per-simdgroup f32 scratch"
    );
    let (_, words) = link_and_validate(&art, &prof).expect("link partial_threadgroups");
    assert_spirv_val_vk13(&words, "partial_threadgroups_tail_wmma");
    let dis = spirv_dis(&words);
    assert!(
        dis.contains("OpCooperativeMatrixMulAddKHR"),
        "expected OpCooperativeMatrixMulAddKHR:\n{dis}"
    );

    // 2. Kernel with a workgroup barrier under `partial_threadgroups = true`:
    //    `predication.partial_groups` is true -> must stay on safe scalar `matrix.rs` fallback.
    let (art_b, plan_b, _) =
        compile_kept_with(&bc_with_barrier, "wmma_lds", &prof, &partial_inputs)
            .expect("partial_threadgroups with barrier");
    assert!(
        plan_b
            .families
            .simd
            .predication
            .as_ref()
            .is_some_and(|p| p.partial_groups),
        "barrier kernel under partial_threadgroups must set predication.partial_groups"
    );
    assert!(
        plan_b.families.simd.wmma.is_empty(),
        "predication.partial_groups must fall back cleanly to scalar matrix lowering"
    );
    let (_, words_b) = link_and_validate(&art_b, &prof).expect("link partial_groups fallback");
    assert_spirv_val_vk13(&words_b, "partial_groups_safe_fallback");
    assert!(!spirv_dis(&words_b).contains("OpCooperativeMatrixMulAddKHR"));

    // 3. Global device-buffer 2x2 matmul under `partial_threadgroups = true` vs `flat_grid = true`:
    //    - Under `partial_threadgroups = true`: coalesces 1 WMMA quad while forcing BOTH global
    //      loads (`StagedLds`) and global stores (`UnpackToFragments`) off direct 16x16 memory ops.
    //    - Under `flat_grid = true` (`call_threadgroups = true`): falls back cleanly to scalar
    //      `matrix.rs` (or is refused by dispatch for unsupported flat-grid forms).
    let ir_dev = format!(
        r#"{AIR_HEADER}
define void @wmma_dev_tail(ptr addrspace(1) noundef readonly %a, ptr addrspace(1) noundef readonly %b, ptr addrspace(1) noundef writeonly %c) local_unnamed_addr #0 {{
  %a00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #2
  %a01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #2
  %a10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #2
  %a11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %a, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #2

  %b00 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 0, i64 0>) #2
  %b01 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 8, i64 0>) #2
  %b10 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 0, i64 8>) #2
  %b11 = tail call fast <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1) %b, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 16, i64 1>, <2 x i64> <i64 8, i64 8>) #2

  %m00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b00, <64 x float> zeroinitializer) #0
  %m00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b10, <64 x float> %m00_0) #0
  %m01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a00, <64 x half> %b01, <64 x float> zeroinitializer) #0
  %m01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a01, <64 x half> %b11, <64 x float> %m01_0) #0
  %m10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b00, <64 x float> zeroinitializer) #0
  %m10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b10, <64 x float> %m10_0) #0
  %m11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a10, <64 x half> %b01, <64 x float> zeroinitializer) #0
  %m11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half> %a11, <64 x half> %b11, <64 x float> %m11_0) #0

  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %m00_1, ptr addrspace(1) %c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %m01_1, ptr addrspace(1) %c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 0>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %m10_1, ptr addrspace(1) %c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 0, i64 8>) #1
  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float> %m11_1, ptr addrspace(1) %c, <2 x i64> <i64 16, i64 16>, <2 x i64> <i64 1, i64 16>, <2 x i64> <i64 8, i64 8>) #1
  ret void
}}

declare <64 x half> @air.simdgroup_matrix_8x8_load.v64f16.p1f16(ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>) #2
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32(<64 x half>, <64 x half>, <64 x float>) #0
declare void @air.simdgroup_matrix_8x8_store.v64f32.p1f32(<64 x float>, ptr addrspace(1), <2 x i64>, <2 x i64>, <2 x i64>) #1

!air.kernel = !{{!10}}
!10 = !{{ptr @wmma_dev_tail, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"a"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half", !"air.arg_name", !"b"}}
!15 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}}
{AIR_FOOTER_COMMON}
"#
    );
    let Some(bc_dev) = assemble_ir(&ir_dev) else {
        return;
    };
    let (art_dev_pt, plan_dev_pt, _) =
        compile_kept_with(&bc_dev, "wmma_dev_tail", &prof, &partial_inputs)
            .expect("partial_threadgroups device buffer");
    assert_eq!(plan_dev_pt.families.simd.wmma.quads.len(), 1);
    assert!(
        plan_dev_pt.families.simd.wmma.direct_loads.is_empty(),
        "partial_threadgroups must keep global loads on per-lane bounds-checked StagedLds"
    );
    assert!(
        plan_dev_pt.families.simd.wmma.direct_stores.is_empty(),
        "partial_threadgroups must keep global stores on per-lane bounds-checked UnpackToFragments"
    );
    let (_, words_dev_pt) =
        link_and_validate(&art_dev_pt, &prof).expect("link partial_threadgroups dev");
    assert_spirv_val_vk13(&words_dev_pt, "partial_threadgroups_dev_tail_wmma");

    let mut psb_desc = description("amd-780m-radv").expect("desc");
    psb_desc
        .extensions
        .insert(VkExtension::KhrCooperativeMatrix);
    psb_desc.extensions.insert(VkExtension::KhrShaderBfloat16);
    psb_desc.features.insert(VkFeature::CooperativeMatrix);
    psb_desc.features.insert(VkFeature::ShaderBFloat16Type);
    psb_desc
        .features
        .insert(VkFeature::ShaderBFloat16CooperativeMatrix);
    psb_desc.features.insert(VkFeature::VulkanMemoryModel);
    psb_desc
        .features
        .insert(VkFeature::VulkanMemoryModelDeviceScope);
    psb_desc.features.remove(&VkFeature::PipelineRobustness);
    psb_desc.limits.max_compute_shared_memory_size = 65536;
    let psb_prof = Device::from_queries(psb_desc, DevicePolicy::RESIDENT_TABLES)
        .expect("psb device")
        .profile()
        .clone();
    let flat_inputs = LowerInputs {
        flat_grid: true,
        call_threadgroups: true,
        ..LowerInputs::default()
    };
    match compile_kept_with(&bc_dev, "wmma_dev_tail", &psb_prof, &flat_inputs) {
        Ok((art_f, plan_f, _)) => {
            assert!(
                plan_f.families.simd.wmma.is_empty(),
                "flat_grid must remain on safe scalar fallback"
            );
            let (_, words_f) =
                link_and_validate(&art_f, &psb_prof).expect("link flat_grid fallback");
            assert_spirv_val_vk13(&words_f, "flat_grid_safe_fallback");
            assert!(!spirv_dis(&words_f).contains("OpCooperativeMatrixMulAddKHR"));
        }
        Err(err) => {
            assert!(
                format!("{err:?}").contains("GpuEncodedIndirectCommands"),
                "unexpected flat_grid error: {err:?}"
            );
        }
    }
}

/// Build a 2×2 K-paired native FP8 `simdgroup_matrix` matmul (`f8e4m3fn`, `f8e5m2`, or `f8e4m3`).
fn make_native_fp8_2x2_ir(fmt: &str) -> String {
    let op =
        format!("air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64{fmt}.v64{fmt}.v64f32");
    format!(
        r#"{AIR_HEADER}
define void @fp8_native(ptr addrspace(1) readonly %a_buf, ptr addrspace(1) readonly %b_buf, ptr addrspace(1) %out_c, i32 %tid) {{
entry:
  %t64 = zext i32 %tid to i64
  %o = shl i64 %t64, 1
  %o1 = add i64 %o, 1
  %pa0 = getelementptr inbounds i8, ptr addrspace(1) %a_buf, i64 %o
  %pa1 = getelementptr inbounds i8, ptr addrspace(1) %a_buf, i64 %o1
  %a0 = load i8, ptr addrspace(1) %pa0, align 1
  %a1 = load i8, ptr addrspace(1) %pa1, align 1
  %pb0 = getelementptr inbounds i8, ptr addrspace(1) %b_buf, i64 %o
  %pb1 = getelementptr inbounds i8, ptr addrspace(1) %b_buf, i64 %o1
  %b0 = load i8, ptr addrspace(1) %pb0, align 1
  %b1 = load i8, ptr addrspace(1) %pb1, align 1

  %a00_t = insertelement <64 x i8> undef, i8 %a0, i64 0
  %a00 = insertelement <64 x i8> %a00_t, i8 %a1, i64 1
  %a01_t = insertelement <64 x i8> undef, i8 %a1, i64 0
  %a01 = insertelement <64 x i8> %a01_t, i8 %a0, i64 1
  %a10_t = insertelement <64 x i8> undef, i8 %a0, i64 0
  %a10 = insertelement <64 x i8> %a10_t, i8 %a0, i64 1
  %a11_t = insertelement <64 x i8> undef, i8 %a1, i64 0
  %a11 = insertelement <64 x i8> %a11_t, i8 %a1, i64 1

  %b00_t = insertelement <64 x i8> undef, i8 %b0, i64 0
  %b00 = insertelement <64 x i8> %b00_t, i8 %b1, i64 1
  %b01_t = insertelement <64 x i8> undef, i8 %b1, i64 0
  %b01 = insertelement <64 x i8> %b01_t, i8 %b0, i64 1
  %b10_t = insertelement <64 x i8> undef, i8 %b0, i64 0
  %b10 = insertelement <64 x i8> %b10_t, i8 %b0, i64 1
  %b11_t = insertelement <64 x i8> undef, i8 %b1, i64 0
  %b11 = insertelement <64 x i8> %b11_t, i8 %b1, i64 1

  %m00_0 = tail call <64 x float> @{op}(<64 x i8> %a00, <64 x i8> %b00, <64 x float> zeroinitializer) #0
  %m00_1 = tail call <64 x float> @{op}(<64 x i8> %a01, <64 x i8> %b10, <64 x float> %m00_0) #0
  %m01_0 = tail call <64 x float> @{op}(<64 x i8> %a00, <64 x i8> %b01, <64 x float> zeroinitializer) #0
  %m01_1 = tail call <64 x float> @{op}(<64 x i8> %a01, <64 x i8> %b11, <64 x float> %m01_0) #0
  %m10_0 = tail call <64 x float> @{op}(<64 x i8> %a10, <64 x i8> %b00, <64 x float> zeroinitializer) #0
  %m10_1 = tail call <64 x float> @{op}(<64 x i8> %a11, <64 x i8> %b10, <64 x float> %m10_0) #0
  %m11_0 = tail call <64 x float> @{op}(<64 x i8> %a10, <64 x i8> %b01, <64 x float> zeroinitializer) #0
  %m11_1 = tail call <64 x float> @{op}(<64 x i8> %a11, <64 x i8> %b11, <64 x float> %m11_0) #0

  %e0 = extractelement <64 x float> %m00_1, i64 0
  %e1 = extractelement <64 x float> %m01_1, i64 0
  %e2 = extractelement <64 x float> %m10_1, i64 0
  %e3 = extractelement <64 x float> %m11_1, i64 0
  %s01 = fadd fast float %e0, %e1
  %s23 = fadd fast float %e2, %e3
  %out = fadd fast float %s01, %s23
  %pd = getelementptr inbounds float, ptr addrspace(1) %out_c, i64 %t64
  store float %out, ptr addrspace(1) %pd, align 4
  ret void
}}

declare <64 x float> @{op}(<64 x i8>, <64 x i8>, <64 x float>) #0

!air.kernel = !{{!10}}
!10 = !{{ptr @fp8_native, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15, !16}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"a"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"b"}}
!15 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}}
!16 = !{{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
{AIR_FOOTER_COMMON}
"#
    )
}

/// Build a 2×2 K-paired `FromFp8`-widened `<64 x float>` matmul (`air.convert.f.f32.f.{fmt}`).
fn make_from_fp8_widened_2x2_ir(fmt: &str) -> String {
    let conv = format!("air.convert.f.f32.f.{fmt}");
    format!(
        r#"{AIR_HEADER}
define void @fp8_widened(ptr addrspace(1) readonly %a_buf, ptr addrspace(1) readonly %b_buf, ptr addrspace(1) %out_c, i32 %tid) {{
entry:
  %t64 = zext i32 %tid to i64
  %o = shl i64 %t64, 1
  %o1 = add i64 %o, 1
  %pa0 = getelementptr inbounds i8, ptr addrspace(1) %a_buf, i64 %o
  %pa1 = getelementptr inbounds i8, ptr addrspace(1) %a_buf, i64 %o1
  %a0 = load i8, ptr addrspace(1) %pa0, align 1
  %a1 = load i8, ptr addrspace(1) %pa1, align 1
  %pb0 = getelementptr inbounds i8, ptr addrspace(1) %b_buf, i64 %o
  %pb1 = getelementptr inbounds i8, ptr addrspace(1) %b_buf, i64 %o1
  %b0 = load i8, ptr addrspace(1) %pb0, align 1
  %b1 = load i8, ptr addrspace(1) %pb1, align 1

  %fa0 = call float @{conv}(i8 %a0)
  %fa1 = call float @{conv}(i8 %a1)
  %fb0 = call float @{conv}(i8 %b0)
  %fb1 = call float @{conv}(i8 %b1)

  %a00_t = insertelement <64 x float> undef, float %fa0, i64 0
  %a00 = insertelement <64 x float> %a00_t, float %fa1, i64 1
  %a01_t = insertelement <64 x float> undef, float %fa1, i64 0
  %a01 = insertelement <64 x float> %a01_t, float %fa0, i64 1
  %a10_t = insertelement <64 x float> undef, float %fa0, i64 0
  %a10 = insertelement <64 x float> %a10_t, float %fa0, i64 1
  %a11_t = insertelement <64 x float> undef, float %fa1, i64 0
  %a11 = insertelement <64 x float> %a11_t, float %fa1, i64 1

  %b00_t = insertelement <64 x float> undef, float %fb0, i64 0
  %b00 = insertelement <64 x float> %b00_t, float %fb1, i64 1
  %b01_t = insertelement <64 x float> undef, float %fb1, i64 0
  %b01 = insertelement <64 x float> %b01_t, float %fb0, i64 1
  %b10_t = insertelement <64 x float> undef, float %fb0, i64 0
  %b10 = insertelement <64 x float> %b10_t, float %fb0, i64 1
  %b11_t = insertelement <64 x float> undef, float %fb1, i64 0
  %b11 = insertelement <64 x float> %b11_t, float %fb1, i64 1

  %m00_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a00, <64 x float> %b00, <64 x float> zeroinitializer) #0
  %m00_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a01, <64 x float> %b10, <64 x float> %m00_0) #0
  %m01_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a00, <64 x float> %b01, <64 x float> zeroinitializer) #0
  %m01_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a01, <64 x float> %b11, <64 x float> %m01_0) #0
  %m10_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a10, <64 x float> %b00, <64 x float> zeroinitializer) #0
  %m10_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a11, <64 x float> %b10, <64 x float> %m10_0) #0
  %m11_0 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a10, <64 x float> %b01, <64 x float> zeroinitializer) #0
  %m11_1 = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a11, <64 x float> %b11, <64 x float> %m11_0) #0

  %e0 = extractelement <64 x float> %m00_1, i64 0
  %e1 = extractelement <64 x float> %m01_1, i64 0
  %e2 = extractelement <64 x float> %m10_1, i64 0
  %e3 = extractelement <64 x float> %m11_1, i64 0
  %s01 = fadd fast float %e0, %e1
  %s23 = fadd fast float %e2, %e3
  %out = fadd fast float %s01, %s23
  %pd = getelementptr inbounds float, ptr addrspace(1) %out_c, i64 %t64
  store float %out, ptr addrspace(1) %pd, align 4
  ret void
}}

declare float @{conv}(i8)
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float>, <64 x float>, <64 x float>) #0

!air.kernel = !{{!10}}
!10 = !{{ptr @fp8_widened, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15, !16}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"a"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"b"}}
!15 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"c"}}
!16 = !{{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
{AIR_FOOTER_COMMON}
"#
    )
}

#[test]
fn wmma_fp8_native_and_from_fp8_widened_validate_and_fallback() {
    let _guard = WMMA_ENV_LOCK.read().unwrap();
    let prof_fp8 = rdna4_wmma_fp8_profile(DevicePolicy::default());
    let prof_no_fp8 = rdna4_wmma_profile(DevicePolicy::default());

    // 1. Native Cell::Fp8 (`f8e4m3fn` and `f8e5m2`) coalesce to native FP8 WMMA when enabled
    //    and fall back cleanly to `super::matrix` when `ShaderFloat8CooperativeMatrix` is absent.
    for &(fmt, spv_encoding) in &[
        ("f8e4m3fn", "Float8E4M3EXT"),
        ("f8e5m2", "Float8E5M2EXT"),
    ] {
        let ir = make_native_fp8_2x2_ir(fmt);
        let Some(bc) = assemble_ir(&ir) else { return };

        let (art, plan, _) = compile_kept(&bc, "fp8_native", &prof_fp8)
            .unwrap_or_else(|e| panic!("native {fmt} fp8: {e}"));
        assert_eq!(
            plan.families.simd.wmma.quads.len(),
            1,
            "native {fmt}: expected 1 WMMA quad; plan={:#?}",
            plan.families.simd.wmma
        );
        let (_, words) = link_and_validate(&art, &prof_fp8).expect("link native fp8");
        assert_spirv_val_vk13(&words, &format!("fp8_native_{fmt}"));
        let dis = spirv_dis(&words);
        assert!(
            dis.contains("OpCooperativeMatrixMulAddKHR")
                && dis.contains("Float8CooperativeMatrixEXT")
                && dis.contains(spv_encoding)
                && dis.contains("OpGroupNonUniformShuffleXor"),
            "native {fmt}: missing expected FP8 WMMA instructions:\n{dis}"
        );

        let (art_fb, plan_fb, _) = compile_kept(&bc, "fp8_native", &prof_no_fp8)
            .unwrap_or_else(|e| panic!("native {fmt} fallback: {e}"));
        assert!(
            plan_fb.families.simd.wmma.is_empty(),
            "native {fmt}: must fall back when ShaderFloat8CooperativeMatrix is absent"
        );
        let (_, words_fb) = link_and_validate(&art_fb, &prof_no_fp8).expect("link native fp8 fb");
        assert_spirv_val_vk13(&words_fb, &format!("fp8_native_{fmt}_fallback"));
        let dis_fb = spirv_dis(&words_fb);
        assert!(
            !dis_fb.contains("Float8EXT") && !dis_fb.contains("OpCooperativeMatrixMulAddKHR"),
            "native {fmt} fallback must not emit Float8EXT or WMMA:\n{dis_fb}"
        );
    }

    // 2. IEEE-with-Inf `f8e4m3` (`Fp8::E4M3`) must NOT coalesce into OCP `Float8E4M3EXT`.
    let ir_ieee_e4m3 = make_native_fp8_2x2_ir("f8e4m3");
    let Some(bc_ieee_e4m3) = assemble_ir(&ir_ieee_e4m3) else {
        return;
    };
    let (art_ie, plan_ie, _) =
        compile_kept(&bc_ieee_e4m3, "fp8_native", &prof_fp8).expect("ieee f8e4m3");
    assert!(
        plan_ie.families.simd.wmma.is_empty(),
        "IEEE-with-Inf f8e4m3 must not coalesce to OCP Float8E4M3EXT"
    );
    let (_, words_ie) = link_and_validate(&art_ie, &prof_fp8).expect("link ieee f8e4m3");
    assert_spirv_val_vk13(&words_ie, "fp8_native_f8e4m3_reject");
    assert!(!spirv_dis(&words_ie).contains("Float8EXT"));

    // 3. `ConvertKind::FromFp8`-widened `f32` operands coalesce to native FP8 WMMA when enabled,
    //    and fall back cleanly to bit-exact `F16ToF32` WMMA when `ShaderFloat8CooperativeMatrix`
    //    is absent.
    for &(fmt, spv_encoding) in &[
        ("f8e4m3fn", "Float8E4M3EXT"),
        ("f8e5m2", "Float8E5M2EXT"),
    ] {
        let ir = make_from_fp8_widened_2x2_ir(fmt);
        let Some(bc) = assemble_ir(&ir) else { return };

        let (art, plan, _) = compile_kept(&bc, "fp8_widened", &prof_fp8)
            .unwrap_or_else(|e| panic!("widened {fmt} fp8: {e}"));
        assert_eq!(
            plan.families.simd.wmma.quads.len(),
            1,
            "widened {fmt}: expected 1 FP8 WMMA quad; plan={:#?}",
            plan.families.simd.wmma
        );
        let (_, words) = link_and_validate(&art, &prof_fp8).expect("link widened fp8");
        assert_spirv_val_vk13(&words, &format!("fp8_widened_{fmt}"));
        let dis = spirv_dis(&words);
        assert!(
            dis.contains("OpCooperativeMatrixMulAddKHR")
                && dis.contains("Float8CooperativeMatrixEXT")
                && dis.contains(spv_encoding)
                && dis.contains("OpFConvert")
                && dis.contains("OpGroupNonUniformShuffleXor"),
            "widened {fmt}: missing expected FP8 WMMA instructions:\n{dis}"
        );

        let (art_f16, plan_f16, _) = compile_kept(&bc, "fp8_widened", &prof_no_fp8)
            .unwrap_or_else(|e| panic!("widened {fmt} f16 fallback: {e}"));
        assert_eq!(
            plan_f16.families.simd.wmma.quads.len(),
            1,
            "widened {fmt}: expected exact F16ToF32 fallback quad when FP8 coop matrix disabled"
        );
        let (_, words_f16) =
            link_and_validate(&art_f16, &prof_no_fp8).expect("link widened fp8 f16 fallback");
        assert_spirv_val_vk13(&words_f16, &format!("fp8_widened_{fmt}_f16_fallback"));
        let dis_f16 = spirv_dis(&words_f16);
        assert!(
            dis_f16.contains("OpCooperativeMatrixMulAddKHR")
                && !dis_f16.contains("Float8EXT")
                && !dis_f16.contains("Float8CooperativeMatrixEXT"),
            "widened {fmt} f16 fallback must use F16 WMMA without Float8EXT:\n{dis_f16}"
        );
    }
}

/// Explicitly invoke `spirv-val --target-env vulkan1.4` on linked SPIR-V words.
fn assert_spirv_val_vk14(words: &[u32], label: &str) {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let dir = crate::pipeline::testing::Scratch::new("wmma-val-vk14");
    let path = dir.path().join(format!("{label}.spv"));
    std::fs::write(&path, &bytes).expect("write spv");
    let out = std::process::Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.4")
        .arg(&path)
        .output()
        .expect("run spirv-val --target-env vulkan1.4");
    if !out.status.success() {
        let dis = spirv_dis(words);
        panic!(
            "spirv-val --target-env vulkan1.4 failed for {label}:\n{}\n--- SPIR-V ---\n{dis}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Build an AIR kernel matching MLX Metal 3 `steel_gemm_fused_nn_{half,bfloat,float}_bm64_bn64_bk16_wm2_wn2`:
/// - `alloca %"struct.mlx::steel::BlockMMA"` (`{ { [4 x <2 x float>] }, { [4 x <2 x float>] }, { [16 x <2 x float>] }, i16, i16, i16, i16 }`),
/// - un-unrolled `kk = 0..16 step 8` (`!llvm.loop.unroll.full`) containing `air.simdgroup.barrier(0, 1)`,
/// - un-unrolled `Atile.load` (`4×2`) and `Btile.load` (`4×2`) scalar threadgroup loads + `fpext` + dynamic `insertelement <2 x float>`,
/// - un-unrolled `tile_matmad` (`4×4` serpentine) with `<2 x float> -> <64 x float>` chained `shufflevector`s
///   around `air.simdgroup_matrix_8x8_multiply_accumulate.v64f32` and `<64 x float> -> <2 x float>` unpack stores.
fn make_mlx_steel_block_mma_ir(elem_ty: &str, elem_align: u32, is_f32: bool) -> String {
    let (load_a, load_b) = if is_f32 {
        (
            "  %a_f = load float, ptr addrspace(3) %pa_e, align 4".to_string(),
            "  %b_f = load float, ptr addrspace(3) %pb_e, align 4".to_string(),
        )
    } else {
        (
            format!(
                "  %a_raw = load {elem_ty}, ptr addrspace(3) %pa_e, align {elem_align}\n  %a_f = fpext {elem_ty} %a_raw to float"
            ),
            format!(
                "  %b_raw = load {elem_ty}, ptr addrspace(3) %pb_e, align {elem_align}\n  %b_f = fpext {elem_ty} %b_raw to float"
            ),
        )
    };
    let pack_mask = "<i32 0, i32 1, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison, i32 poison>";
    let blend_mask = "<i32 0, i32 1, i32 66, i32 67, i32 68, i32 69, i32 70, i32 71, i32 72, i32 73, i32 74, i32 75, i32 76, i32 77, i32 78, i32 79, i32 80, i32 81, i32 82, i32 83, i32 84, i32 85, i32 86, i32 87, i32 88, i32 89, i32 90, i32 91, i32 92, i32 93, i32 94, i32 95, i32 96, i32 97, i32 98, i32 99, i32 100, i32 101, i32 102, i32 103, i32 104, i32 105, i32 106, i32 107, i32 108, i32 109, i32 110, i32 111, i32 112, i32 113, i32 114, i32 115, i32 116, i32 117, i32 118, i32 119, i32 120, i32 121, i32 122, i32 123, i32 124, i32 125, i32 126, i32 127>";
    format!(
        r#"{AIR_HEADER}
%"struct.mlx::steel::MMATile4" = type {{ [4 x <2 x float>] }}
%"struct.mlx::steel::MMATile16" = type {{ [16 x <2 x float>] }}
%"struct.mlx::steel::BlockMMA" = type {{ %"struct.mlx::steel::MMATile4", %"struct.mlx::steel::MMATile4", %"struct.mlx::steel::MMATile16", i16, i16, i16, i16 }}

@tg_As = internal unnamed_addr addrspace(3) global [1536 x {elem_ty}] undef, align {elem_align}
@tg_Bs = internal unnamed_addr addrspace(3) global [1152 x {elem_ty}] undef, align {elem_align}

define void @mlx_steel_block_mma(ptr addrspace(1) noundef readonly %a_in, ptr addrspace(1) noundef readonly %b_in, ptr addrspace(1) noundef writeonly %d_out, ptr addrspace(2) noundef readonly %iters_ptr, i32 noundef %tid) local_unnamed_addr #0 {{
entry:
  %iters = load i32, ptr addrspace(2) %iters_ptr, align 4
  %mma = alloca %"struct.mlx::steel::BlockMMA", align 8
  %c0_ptr = getelementptr inbounds %"struct.mlx::steel::BlockMMA", ptr %mma, i64 0, i32 2, i32 0, i64 0
  store <2 x float> zeroinitializer, ptr %c0_ptr, align 8
  %c1_ptr = getelementptr inbounds %"struct.mlx::steel::BlockMMA", ptr %mma, i64 0, i32 2, i32 0, i64 1
  %c_end = getelementptr inbounds %"struct.mlx::steel::BlockMMA", ptr %mma, i64 0, i32 2, i32 0, i64 16
  br label %zero_c

zero_c:
  %cp = phi ptr [ %c1_ptr, %entry ], [ %cp_next, %zero_c ]
  store <2 x float> zeroinitializer, ptr %cp, align 8
  %cp_next = getelementptr inbounds <2 x float>, ptr %cp, i64 1
  %z_done = icmp eq ptr %cp_next, %c_end
  br i1 %z_done, label %k_pre, label %zero_c

k_pre:
  %tid64 = zext i32 %tid to i64
  %as_base = getelementptr inbounds [1536 x {elem_ty}], ptr addrspace(3) @tg_As, i64 0, i64 %tid64
  %bs_base = getelementptr inbounds [1152 x {elem_ty}], ptr addrspace(3) @tg_Bs, i64 0, i64 %tid64
  %has_k = icmp sgt i32 %iters, 0
  br i1 %has_k, label %k_loop, label %epilogue

k_loop:
  %k_iv = phi i32 [ 0, %k_pre ], [ %k_next, %k_latch ]
  %a_mat_k = phi <64 x float> [ undef, %k_pre ], [ %a_mat_n, %k_latch ]
  %b_mat_k = phi <64 x float> [ undef, %k_pre ], [ %b_mat_n, %k_latch ]
  %c_mat_k = phi <64 x float> [ undef, %k_pre ], [ %c_mat_n, %k_latch ]
  call void @air.wg.barrier(i32 2, i32 1) #0
  %pa_g = getelementptr inbounds {elem_ty}, ptr addrspace(1) %a_in, i64 %tid64
  %va_g = load {elem_ty}, ptr addrspace(1) %pa_g, align {elem_align}
  store {elem_ty} %va_g, ptr addrspace(3) %as_base, align {elem_align}
  %pb_g = getelementptr inbounds {elem_ty}, ptr addrspace(1) %b_in, i64 %tid64
  %vb_g = load {elem_ty}, ptr addrspace(1) %pb_g, align {elem_align}
  store {elem_ty} %vb_g, ptr addrspace(3) %bs_base, align {elem_align}
  call void @air.wg.barrier(i32 2, i32 1) #0
  br label %kk_hdr

kk_hdr:
  %kk = phi i32 [ 0, %k_loop ], [ %kk_next, %kk_latch ]
  %as_kk = phi ptr addrspace(3) [ %as_base, %k_loop ], [ %as_step, %kk_latch ]
  %bs_kk = phi ptr addrspace(3) [ %bs_base, %k_loop ], [ %bs_step, %kk_latch ]
  %a_mat_kk = phi <64 x float> [ %a_mat_k, %k_loop ], [ %a_mat_n, %kk_latch ]
  %b_mat_kk = phi <64 x float> [ %b_mat_k, %k_loop ], [ %b_mat_n, %kk_latch ]
  %c_mat_kk = phi <64 x float> [ %c_mat_k, %k_loop ], [ %c_mat_n, %kk_latch ]
  call void @air.simdgroup.barrier(i32 0, i32 1) #0
  br label %a_load_i

a_load_i:
  %ai = phi i32 [ 0, %kk_hdr ], [ %ai_next, %a_load_i_latch ]
  %ai_off = mul nuw nsw i32 %ai, 384
  %ai64 = zext i32 %ai to i64
  %a_slot = getelementptr inbounds %"struct.mlx::steel::BlockMMA", ptr %mma, i64 0, i32 0, i32 0, i64 %ai64
  %ai_off64 = zext i32 %ai_off to i64
  %pa_row = getelementptr inbounds {elem_ty}, ptr addrspace(3) %as_kk, i64 %ai_off64
  %a_prev = load <2 x float>, ptr %a_slot, align 8
  br label %a_load_j

a_load_j:
  %aj_c = phi i1 [ true, %a_load_i ], [ false, %a_load_j ]
  %aj = phi i32 [ 0, %a_load_i ], [ 1, %a_load_j ]
  %av = phi <2 x float> [ %a_prev, %a_load_i ], [ %av_next, %a_load_j ]
  %aj64 = zext i32 %aj to i64
  %pa_e = getelementptr inbounds {elem_ty}, ptr addrspace(3) %pa_row, i64 %aj64
{load_a}
  %av_next = insertelement <2 x float> %av, float %a_f, i32 %aj
  br i1 %aj_c, label %a_load_j, label %a_load_i_latch, !llvm.loop !20

a_load_i_latch:
  store <2 x float> %av_next, ptr %a_slot, align 8
  %ai_next = add nuw nsw i32 %ai, 1
  %ai_done = icmp eq i32 %ai_next, 4
  br i1 %ai_done, label %b_bar, label %a_load_i, !llvm.loop !20

b_bar:
  call void @air.simdgroup.barrier(i32 0, i32 1) #0
  br label %b_load_i

b_load_i:
  %bi = phi i32 [ 0, %b_bar ], [ %bi_next, %b_load_i_latch ]
  %bi64 = zext i32 %bi to i64
  %b_slot = getelementptr inbounds %"struct.mlx::steel::BlockMMA", ptr %mma, i64 0, i32 1, i32 0, i64 %bi64
  %bi_off = shl nuw nsw i32 %bi, 4
  %bi_off64 = zext i32 %bi_off to i64
  %pb_row = getelementptr inbounds {elem_ty}, ptr addrspace(3) %bs_kk, i64 %bi_off64
  %b_prev = load <2 x float>, ptr %b_slot, align 8
  br label %b_load_j

b_load_j:
  %bj_c = phi i1 [ true, %b_load_i ], [ false, %b_load_j ]
  %bj = phi i32 [ 0, %b_load_i ], [ 1, %b_load_j ]
  %bv = phi <2 x float> [ %b_prev, %b_load_i ], [ %bv_next, %b_load_j ]
  %bj64 = zext i32 %bj to i64
  %pb_e = getelementptr inbounds {elem_ty}, ptr addrspace(3) %pb_row, i64 %bj64
{load_b}
  %bv_next = insertelement <2 x float> %bv, float %b_f, i32 %bj
  br i1 %bj_c, label %b_load_j, label %b_load_i_latch, !llvm.loop !20

b_load_i_latch:
  store <2 x float> %bv_next, ptr %b_slot, align 8
  %bi_next = add nuw nsw i32 %bi, 1
  %bi_done = icmp eq i32 %bi_next, 4
  br i1 %bi_done, label %mma_bar, label %b_load_i, !llvm.loop !20

mma_bar:
  call void @air.simdgroup.barrier(i32 0, i32 1) #0
  br label %mma_m

mma_m:
  %mi = phi i32 [ 0, %mma_bar ], [ %mi_next, %mma_m_latch ]
  %a_mat_m = phi <64 x float> [ %a_mat_kk, %mma_bar ], [ %a_mat_n, %mma_m_latch ]
  %b_mat_m = phi <64 x float> [ %b_mat_kk, %mma_bar ], [ %b_mat_n, %mma_m_latch ]
  %c_mat_m = phi <64 x float> [ %c_mat_kk, %mma_bar ], [ %c_mat_n, %mma_m_latch ]
  %m_odd = and i32 %mi, 1
  %m_even = icmp eq i32 %m_odd, 0
  %m_row = shl nsw i32 %mi, 2
  %mi64 = zext i32 %mi to i64
  %a_m_ptr = getelementptr inbounds %"struct.mlx::steel::BlockMMA", ptr %mma, i64 0, i32 0, i32 0, i64 %mi64
  br label %mma_n

mma_n:
  %ni = phi i16 [ 0, %mma_m ], [ %ni_next, %mma_n ]
  %a_mat_cur = phi <64 x float> [ %a_mat_m, %mma_m ], [ %a_mat_n, %mma_n ]
  %b_mat_cur = phi <64 x float> [ %b_mat_m, %mma_m ], [ %b_mat_n, %mma_n ]
  %c_mat_cur = phi <64 x float> [ %c_mat_m, %mma_m ], [ %c_mat_n, %mma_n ]
  %n_rev = sub nuw nsw i16 3, %ni
  %n_serp = select i1 %m_even, i16 %ni, i16 %n_rev
  %n_s32 = sext i16 %n_serp to i32
  %c_idx32 = add nsw i32 %m_row, %n_s32
  %c_idx64 = sext i32 %c_idx32 to i64
  %c_ptr = getelementptr inbounds %"struct.mlx::steel::BlockMMA", ptr %mma, i64 0, i32 2, i32 0, i64 %c_idx64
  %n_s64 = sext i16 %n_serp to i64
  %b_n_ptr = getelementptr inbounds %"struct.mlx::steel::BlockMMA", ptr %mma, i64 0, i32 1, i32 0, i64 %n_s64
  %a_v2 = load <2 x float>, ptr %a_m_ptr, align 8
  %a_w = shufflevector <2 x float> %a_v2, <2 x float> poison, <64 x i32> {pack_mask}
  %a_mat_n = shufflevector <64 x float> %a_w, <64 x float> %a_mat_cur, <64 x i32> {blend_mask}
  %b_v2 = load <2 x float>, ptr %b_n_ptr, align 8
  %b_w = shufflevector <2 x float> %b_v2, <2 x float> poison, <64 x i32> {pack_mask}
  %b_mat_n = shufflevector <64 x float> %b_w, <64 x float> %b_mat_cur, <64 x i32> {blend_mask}
  %c_v2 = load <2 x float>, ptr %c_ptr, align 8
  %c_w = shufflevector <2 x float> %c_v2, <2 x float> poison, <64 x i32> {pack_mask}
  %c_mat_n = shufflevector <64 x float> %c_w, <64 x float> %c_mat_cur, <64 x i32> {blend_mask}
  %d_mat = call <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float> %a_mat_n, <64 x float> %b_mat_n, <64 x float> %c_mat_n) #0
  %d_v2 = shufflevector <64 x float> %d_mat, <64 x float> poison, <2 x i32> <i32 0, i32 1>
  store <2 x float> %d_v2, ptr %c_ptr, align 8
  %ni_next = add nuw nsw i16 %ni, 1
  %ni_done = icmp eq i16 %ni_next, 4
  br i1 %ni_done, label %mma_m_latch, label %mma_n, !llvm.loop !20

mma_m_latch:
  %mi_next = add nuw nsw i32 %mi, 1
  %mi_done = icmp eq i32 %mi_next, 4
  br i1 %mi_done, label %kk_latch, label %mma_m, !llvm.loop !20

kk_latch:
  %as_step = getelementptr inbounds {elem_ty}, ptr addrspace(3) %as_kk, i64 8
  %bs_step = getelementptr inbounds {elem_ty}, ptr addrspace(3) %bs_kk, i64 576
  %kk_shl = shl nsw i32 %kk, 16
  %kk_add = add i32 %kk_shl, 524288
  %kk_next = ashr exact i32 %kk_add, 16
  %kk_more = icmp slt i32 %kk_add, 1048576
  br i1 %kk_more, label %kk_hdr, label %k_latch, !llvm.loop !20

k_latch:
  %k_next = add nuw nsw i32 %k_iv, 1
  %k_done = icmp eq i32 %k_next, %iters
  br i1 %k_done, label %epilogue, label %k_loop

epilogue:
  %out_idx = phi i16 [ 0, %k_pre ], [ 0, %k_latch ], [ %out_next, %epilogue ]
  %out64 = zext i16 %out_idx to i64
  %ep_ptr = getelementptr inbounds %"struct.mlx::steel::BlockMMA", ptr %mma, i64 0, i32 2, i32 0, i64 0, i64 %out64
  %ep_val = load float, ptr %ep_ptr, align 4
  %d_ptr = getelementptr inbounds float, ptr addrspace(1) %d_out, i64 %out64
  store float %ep_val, ptr addrspace(1) %d_ptr, align 4
  %out_next = add nuw nsw i16 %out_idx, 1
  %ep_done = icmp eq i16 %out_next, 32
  br i1 %ep_done, label %exit, label %epilogue

exit:
  ret void
}}

declare void @air.wg.barrier(i32, i32) #0
declare void @air.simdgroup.barrier(i32, i32) #0
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32(<64 x float>, <64 x float>, <64 x float>) #0

!air.kernel = !{{!10}}
!10 = !{{ptr @mlx_steel_block_mma, !11, !12}}
!11 = !{{}}
!12 = !{{!13, !14, !15, !16, !17}}
!13 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 {elem_align}, !"air.arg_type_align_size", i32 {elem_align}, !"air.arg_type_name", !"{elem_ty}", !"air.arg_name", !"a_in"}}
!14 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 {elem_align}, !"air.arg_type_align_size", i32 {elem_align}, !"air.arg_type_name", !"{elem_ty}", !"air.arg_name", !"b_in"}}
!15 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"d_out"}}
!16 = !{{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"iters"}}
!17 = !{{i32 4, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
!20 = distinct !{{!20, !21}}
!21 = !{{!"llvm.loop.unroll.full"}}
{AIR_FOOTER_COMMON}
"#
    )
}

#[test]
fn wmma_mlx_steel_gemm_fused_block_mma_unroll_and_shuffle_bridge_validate() {
    let _guard = WMMA_ENV_LOCK.read().unwrap();
    let prof = rdna4_wmma_profile(DevicePolicy::default());

    for &(elem_ty, elem_align, label) in &[
        ("half", 2u32, "mlx_steel_f16"),
        ("bfloat", 2u32, "mlx_steel_bf16"),
    ] {
        let ir = make_mlx_steel_block_mma_ir(elem_ty, elem_align, false);
        let Some(bc) = assemble_ir(&ir) else { return };
        let (art, plan, _) = compile_kept(&bc, "mlx_steel_block_mma", &prof)
            .unwrap_or_else(|e| panic!("{label}: compile failed: {e}"));
        assert_eq!(
            plan.families.simd.wmma.quads.len(),
            4,
            "{label}: expected 4 coalesced 16×16×16 WMMA quads (4×4 8×8 tile); plan={:#?}",
            plan.families.simd.wmma
        );
        let (_, words) = link_and_validate(&art, &prof).expect("link mlx steel");
        assert_spirv_val_vk14(&words, label);
        let dis = spirv_dis(&words);
        let wmma_count = dis.matches("OpCooperativeMatrixMulAddKHR").count();
        assert_eq!(
            wmma_count, 4,
            "{label}: expected 4 OpCooperativeMatrixMulAddKHR instructions, got {wmma_count}:\n{dis}"
        );
    }

    // Pure FP32 must stay on exact scalar `super::matrix` (0 OpCooperativeMatrixMulAddKHR).
    let ir_f32 = make_mlx_steel_block_mma_ir("float", 4, true);
    let Some(bc_f32) = assemble_ir(&ir_f32) else {
        return;
    };
    let (art_f32, plan_f32, _) =
        compile_kept(&bc_f32, "mlx_steel_block_mma", &prof).expect("mlx steel f32");
    assert!(
        plan_f32.families.simd.wmma.is_empty(),
        "pure f32 steel_gemm_fused must remain on exact scalar matrix lowering"
    );
    let (_, words_f32) = link_and_validate(&art_f32, &prof).expect("link mlx steel f32");
    assert_spirv_val_vk14(&words_f32, "mlx_steel_f32_exact");
    assert!(!spirv_dis(&words_f32).contains("OpCooperativeMatrixMulAddKHR"));
}
