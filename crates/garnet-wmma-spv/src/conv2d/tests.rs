// SPDX-License-Identifier: LGPL-3.0-or-later
use super::*;
use crate::spirv::Op;
use std::io::Write;
use std::process::{Command, Stdio};

fn spirv_val(words: &[u32], label: &str) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spirv-val must be in PATH");
    child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "spirv-val failed for {label}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn conv2d_wmma_kernels_validate_with_spirv_val() {
    let cases: Vec<(&str, Conv2dSpec)> = vec![
        (
            "f16_f32_static_sliced",
            Conv2dSpec {
                entry: "conv2d_f16_static".into(),
                slots: [0, 1, 2],
                ty: MmaType::F16_F32,
                dst_dims: [16, 8, 8, 1],
                src_dims: [16, 10, 10, 1],
                kernel: [3, 3],
                strides: [1, 1],
                dilations: [1, 1],
                offset: [0, 0],
                mode: Mode::Multiply,
                tile_slice: Some([8, 8, 1]),
                epilogue: vec![],
            },
        ),
        (
            "f16_f16_stride2_dil2_mac",
            Conv2dSpec {
                entry: "conv2d_f16_mac".into(),
                slots: [0, 1, 2],
                ty: MmaType::F16_F16,
                dst_dims: [32, 4, 4, 1],
                src_dims: [16, 12, 12, 1],
                kernel: [3, 3],
                strides: [2, 2],
                dilations: [2, 2],
                offset: [-1, -1],
                mode: Mode::MultiplyAccumulate,
                tile_slice: None,
                epilogue: vec![EpilogueOp::ReLU],
            },
        ),
        (
            "bf16_f32_direct_silu",
            Conv2dSpec {
                entry: "conv2d_bf16".into(),
                slots: [0, 1, 2],
                ty: MmaType::BF16_F32,
                dst_dims: [16, 8, 8, 1],
                src_dims: [16, 10, 10, 1],
                kernel: [3, 3],
                strides: [1, 1],
                dilations: [1, 1],
                offset: [0, 0],
                mode: Mode::Multiply,
                tile_slice: None,
                epilogue: vec![EpilogueOp::SiLU],
            },
        ),
        (
            "bf16_bf16_bias_relu",
            Conv2dSpec {
                entry: "conv2d_bf16_bias".into(),
                slots: [0, 1, 2],
                ty: MmaType::BF16_BF16,
                dst_dims: [16, 8, 8, 1],
                src_dims: [16, 10, 10, 1],
                kernel: [3, 3],
                strides: [1, 1],
                dilations: [1, 1],
                offset: [0, 0],
                mode: Mode::Multiply,
                tile_slice: None,
                epilogue: vec![
                    EpilogueOp::Bias1D(BiasBinding {
                        slot: 3,
                        is_tensor: false,
                    }),
                    EpilogueOp::ReLU,
                ],
            },
        ),
        (
            "i8_i32_direct",
            Conv2dSpec {
                entry: "conv2d_i8".into(),
                slots: [0, 1, 2],
                ty: MmaType::I8_I32,
                dst_dims: [16, 8, 8, 1],
                src_dims: [16, 10, 10, 1],
                kernel: [3, 3],
                strides: [1, 1],
                dilations: [1, 1],
                offset: [0, 0],
                mode: Mode::Multiply,
                tile_slice: None,
                epilogue: vec![EpilogueOp::ReLU],
            },
        ),
        (
            "u8_i32_direct",
            Conv2dSpec {
                entry: "conv2d_u8".into(),
                slots: [0, 1, 2],
                ty: MmaType::U8_I32,
                dst_dims: [16, 8, 8, 1],
                src_dims: [16, 10, 10, 1],
                kernel: [3, 3],
                strides: [1, 1],
                dilations: [1, 1],
                offset: [0, 0],
                mode: Mode::Multiply,
                tile_slice: None,
                epilogue: vec![],
            },
        ),
        (
            "f16_f32_dynamic_bias_relu",
            Conv2dSpec {
                entry: "conv2d_dyn".into(),
                slots: [0, 1, 2],
                ty: MmaType::F16_F32,
                dst_dims: [16, -1, -1, 1],
                src_dims: [-1, -1, -1, 1],
                kernel: [3, 3],
                strides: [1, 1],
                dilations: [1, 1],
                offset: [0, 0],
                mode: Mode::Multiply,
                tile_slice: None,
                epilogue: vec![
                    EpilogueOp::Bias1D(BiasBinding {
                        slot: 3,
                        is_tensor: true,
                    }),
                    EpilogueOp::GeLUTanh,
                ],
            },
        ),
    ];
    for (label, spec) in cases {
        let emitted = emit_conv2d(&spec).unwrap_or_else(|e| panic!("{label}: {e}"));
        spirv_val(&emitted.words, label);
    }
}

#[test]
fn conv2d_wmma_bias1d_non_multiple_of_32_bounds_checks_and_validates() {
    let spec = Conv2dSpec {
        entry: "conv2d_o16_bias1d".into(),
        slots: [0, 1, 2],
        ty: MmaType::F16_F32,
        dst_dims: [16, 8, 8, 1],
        src_dims: [16, 10, 10, 1],
        kernel: [3, 3],
        strides: [1, 1],
        dilations: [1, 1],
        offset: [0, 0],
        mode: Mode::Multiply,
        tile_slice: None,
        epilogue: vec![
            EpilogueOp::Bias1D(BiasBinding {
                slot: 3,
                is_tensor: false,
            }),
            EpilogueOp::ReLU,
        ],
    };
    let emitted = emit_conv2d(&spec).expect("emit O=16 Buffer1D bias");
    spirv_val(&emitted.words, "o16_buffer1d_bias");
    // Verify Buffer1D bias load is guarded by a conditional branch + Phi (no unguarded OOB read).
    let mut idx = 5usize;
    let mut saw_selection_merge = 0usize;
    let mut saw_phi = 0usize;
    while idx < emitted.words.len() {
        let w = emitted.words[idx];
        let op = (w & 0xFFFF) as u16;
        let len = (w >> 16) as usize;
        assert!(len >= 1);
        if op == Op::SelectionMerge as u16 {
            saw_selection_merge += 1;
        } else if op == Op::Phi as u16 {
            saw_phi += 1;
        }
        idx += len;
    }
    assert!(
        saw_selection_merge >= 4 && saw_phi >= 2,
        "expected guarded Buffer1D bias loads (selection_merges={saw_selection_merge}, phis={saw_phi})"
    );
}

#[cfg(feature = "air")]
#[test]
fn conv2d_air_match_fail_closed_guards() {
    fn assemble_bc(ll: &str) -> Option<Vec<u8>> {
        let mut child = match Command::new("llvm-as")
            .args(["-o", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(_) => return None,
        };
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(ll.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "llvm-as failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Some(out.stdout)
    }

    const LL: &str = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-n8:16:32"
target triple = "air64_v28-apple-macosx26.7.0"

%"desc" = type <{ <4 x i32>, <4 x i32>, <2 x i32>, i32, i32, <2 x i32>, <2 x i32>, i32, i8, [3 x i8], i32, [4 x i8] }>
%"th" = type { ptr addrspace(1) }
%"toff" = type { [4 x i32], ptr addrspace(1) }

@d_mul = internal constant { <4 x i32>, <4 x i32>, <2 x i32>, i32, i32, <2 x i32>, <2 x i32>, i32, i8, i32 } {
  <4 x i32> <i32 16, i32 8, i32 8, i32 1>, <4 x i32> <i32 16, i32 10, i32 10, i32 1>,
  <2 x i32> <i32 3, i32 3>, i32 0, i32 0, <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 1, i32 1>,
  i32 1, i8 0, i32 0
}
@d_mac = internal constant { <4 x i32>, <4 x i32>, <2 x i32>, i32, i32, <2 x i32>, <2 x i32>, i32, i8, i32 } {
  <4 x i32> <i32 16, i32 8, i32 8, i32 1>, <4 x i32> <i32 16, i32 10, i32 10, i32 1>,
  <2 x i32> <i32 3, i32 3>, i32 0, i32 0, <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 1, i32 1>,
  i32 1, i8 0, i32 1
}
@d_dyn = internal constant { <4 x i32>, <4 x i32>, <2 x i32>, i32, i32, <2 x i32>, <2 x i32>, i32, i8, i32 } {
  <4 x i32> <i32 16, i32 -1, i32 8, i32 1>, <4 x i32> <i32 16, i32 -1, i32 10, i32 1>,
  <2 x i32> <i32 3, i32 3>, i32 0, i32 0, <2 x i32> <i32 1, i32 1>, <2 x i32> <i32 1, i32 1>,
  i32 1, i8 0, i32 0
}
@.fmt = private unnamed_addr addrspace(2) constant [4 x i8] c"hi\00\00", align 1

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @air.os_log(ptr addrspace(2), ptr addrspace(2), i32, ptr addrspace(2), ptr, i64)
declare void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f32(ptr, ptr, i32, ptr, i32, ptr, i32, i32, ptr) section "air.externally_defined"
declare void @__tensorops_impl_convolution2d_op_run_cooperative_dv_f16_dv_f16_f32(ptr, ptr, i32, ptr, i32, ptr, i32, ptr) section "air.externally_defined"
declare void @__tensorops_impl_convolution2d_op_cooperative_destination_tensor_store_dv_f32(ptr, ptr, ptr, i32, i32, i32, i32, i32) section "air.externally_defined"
declare ptr @__tensorops_impl_conv2d_cooperative_destination_tensor_elements(ptr, i16, i32, i32) section "air.externally_defined"

; Positive control: clean direct conv2d must match.
define void @conv_ok(ptr addrspace(1) %s, ptr addrspace(1) %w, ptr addrspace(1) %d) {
entry:
  %desc = alloca %"desc", align 16
  %off = alloca <2 x i32>, align 8
  %ts = alloca %"th", align 8
  %tw = alloca %"th", align 8
  %td = alloca %"th", align 8
  store ptr addrspace(1) %s, ptr %ts, align 8
  store ptr addrspace(1) %w, ptr %tw, align 8
  store ptr addrspace(1) %d, ptr %td, align 8
  store <2 x i32> zeroinitializer, ptr %off, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %desc, ptr @d_mul, i64 80, i1 false)
  call void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f32(ptr %desc, ptr %ts, i32 0, ptr %tw, i32 0, ptr %td, i32 0, i32 128, ptr %off)
  ret void
}

; Case 1: conv2d + air.os_log side effect must refuse WMMA and fall back to Tier 1.
define void @conv_with_oslog(ptr addrspace(1) %s, ptr addrspace(1) %w, ptr addrspace(1) %d) {
entry:
  %desc = alloca %"desc", align 16
  %off = alloca <2 x i32>, align 8
  %va = alloca ptr, align 8
  %ts = alloca %"th", align 8
  %tw = alloca %"th", align 8
  %td = alloca %"th", align 8
  store ptr addrspace(1) %s, ptr %ts, align 8
  store ptr addrspace(1) %w, ptr %tw, align 8
  store ptr addrspace(1) %d, ptr %td, align 8
  store <2 x i32> zeroinitializer, ptr %off, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %desc, ptr @d_mul, i64 80, i1 false)
  call void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f32(ptr %desc, ptr %ts, i32 0, ptr %tw, i32 0, ptr %td, i32 0, i32 128, ptr %off)
  call void @air.os_log(ptr addrspace(2) null, ptr addrspace(2) null, i32 0, ptr addrspace(2) @.fmt, ptr %va, i64 0)
  ret void
}

; Case 2: conv2d + extra device buffer store must refuse WMMA.
define void @conv_with_extra_store(ptr addrspace(1) %s, ptr addrspace(1) %w, ptr addrspace(1) %d, ptr addrspace(1) %extra) {
entry:
  %desc = alloca %"desc", align 16
  %off = alloca <2 x i32>, align 8
  %ts = alloca %"th", align 8
  %tw = alloca %"th", align 8
  %td = alloca %"th", align 8
  store ptr addrspace(1) %s, ptr %ts, align 8
  store ptr addrspace(1) %w, ptr %tw, align 8
  store ptr addrspace(1) %d, ptr %td, align 8
  store <2 x i32> zeroinitializer, ptr %off, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %desc, ptr @d_mul, i64 80, i1 false)
  call void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f32(ptr %desc, ptr %ts, i32 0, ptr %tw, i32 0, ptr %td, i32 0, i32 128, ptr %off)
  store float 1.000000e+00, ptr addrspace(1) %extra, align 4
  ret void
}

; Case 3: cooperative destination + Mode::MultiplyAccumulate must refuse WMMA.
define void @conv_coop_mac(ptr addrspace(1) %s, ptr addrspace(1) %w, ptr addrspace(1) %d) {
entry:
  %desc = alloca %"desc", align 16
  %off = alloca <2 x i32>, align 8
  %ct = alloca [64 x i8], align 4
  %ts = alloca %"th", align 8
  %tw = alloca %"th", align 8
  %td = alloca %"th", align 8
  store ptr addrspace(1) %s, ptr %ts, align 8
  store ptr addrspace(1) %w, ptr %tw, align 8
  store ptr addrspace(1) %d, ptr %td, align 8
  store <2 x i32> zeroinitializer, ptr %off, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %desc, ptr @d_mac, i64 80, i1 false)
  %ep = call ptr @__tensorops_impl_conv2d_cooperative_destination_tensor_elements(ptr %ct, i16 -1, i32 0, i32 128)
  call void @__tensorops_impl_convolution2d_op_run_cooperative_dv_f16_dv_f16_f32(ptr %desc, ptr %ts, i32 0, ptr %tw, i32 0, ptr %ep, i32 128, ptr %off)
  call void @__tensorops_impl_convolution2d_op_cooperative_destination_tensor_store_dv_f32(ptr %desc, ptr %ct, ptr %td, i32 0, i32 0, i32 0, i32 0, i32 128)
  ret void
}

; Case 4: sliced tgid + dynamic dst_dims must refuse WMMA.
define void @conv_sliced_dyn(ptr addrspace(1) %s, ptr addrspace(1) %w, ptr addrspace(1) %d, <3 x i32> %tgid) {
entry:
  %desc = alloca %"desc", align 16
  %off = alloca <2 x i32>, align 8
  %ts = alloca %"toff", align 8
  %tw = alloca %"toff", align 8
  %td = alloca %"toff", align 8
  %gx = extractelement <3 x i32> %tgid, i64 0
  %sx = shl i32 %gx, 3
  %s0 = getelementptr inbounds %"toff", ptr %ts, i64 0, i32 0, i64 0
  %s1 = getelementptr inbounds %"toff", ptr %ts, i64 0, i32 0, i64 1
  %s2 = getelementptr inbounds %"toff", ptr %ts, i64 0, i32 0, i64 2
  %s3 = getelementptr inbounds %"toff", ptr %ts, i64 0, i32 0, i64 3
  %sp = getelementptr inbounds %"toff", ptr %ts, i64 0, i32 1
  store i32 0, ptr %s0, align 4
  store i32 %sx, ptr %s1, align 4
  store i32 0, ptr %s2, align 4
  store i32 0, ptr %s3, align 4
  store ptr addrspace(1) %s, ptr %sp, align 8
  %w0 = getelementptr inbounds %"toff", ptr %tw, i64 0, i32 0, i64 0
  %wp = getelementptr inbounds %"toff", ptr %tw, i64 0, i32 1
  store i32 0, ptr %w0, align 4
  store ptr addrspace(1) %w, ptr %wp, align 8
  %d0 = getelementptr inbounds %"toff", ptr %td, i64 0, i32 0, i64 0
  %d1 = getelementptr inbounds %"toff", ptr %td, i64 0, i32 0, i64 1
  %d2 = getelementptr inbounds %"toff", ptr %td, i64 0, i32 0, i64 2
  %d3 = getelementptr inbounds %"toff", ptr %td, i64 0, i32 0, i64 3
  %dp = getelementptr inbounds %"toff", ptr %td, i64 0, i32 1
  store i32 0, ptr %d0, align 4
  store i32 %sx, ptr %d1, align 4
  store i32 0, ptr %d2, align 4
  store i32 0, ptr %d3, align 4
  store ptr addrspace(1) %d, ptr %dp, align 8
  store <2 x i32> zeroinitializer, ptr %off, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %desc, ptr @d_dyn, i64 80, i1 false)
  call void @__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f32(ptr %desc, ptr %ts, i32 1, ptr %tw, i32 1, ptr %td, i32 1, i32 128, ptr %off)
  ret void
}

!air.kernel = !{!10, !11, !12, !13, !14}
!1 = !{}
!2 = !{!20, !21, !22}
!3 = !{!20, !21, !22, !23}
!4 = !{!20, !21, !22, !24}
!10 = !{ptr @conv_ok, !1, !2}
!11 = !{ptr @conv_with_oslog, !1, !2}
!12 = !{ptr @conv_with_extra_store, !1, !3}
!13 = !{ptr @conv_coop_mac, !1, !2}
!14 = !{ptr @conv_sliced_dyn, !1, !4}
!20 = !{i32 0, !"air.tensor", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1}
!21 = !{i32 1, !"air.tensor", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1}
!22 = !{i32 2, !"air.tensor", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1}
!23 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1}
!24 = !{i32 3, !"air.threadgroup_position_in_grid"}
"#;

    let Some(bc) = assemble_bc(LL) else {
        return;
    };
    assert!(
        air_match::match_conv2d_air_bytes(&bc, Some("conv_ok")).is_ok(),
        "clean direct conv2d must match WMMA"
    );
    assert!(
        air_match::match_conv2d_air_bytes(&bc, Some("conv_with_oslog")).is_err(),
        "conv2d + air.os_log must be refused by WMMA"
    );
    assert!(
        air_match::match_conv2d_air_bytes(&bc, Some("conv_with_extra_store")).is_err(),
        "conv2d + extra device buffer store must be refused by WMMA"
    );
    assert!(
        air_match::match_conv2d_air_bytes(&bc, Some("conv_coop_mac")).is_err(),
        "conv2d cooperative MultiplyAccumulate must be refused by WMMA"
    );
    assert!(
        air_match::match_conv2d_air_bytes(&bc, Some("conv_sliced_dyn")).is_err(),
        "conv2d sliced dynamic dst_dims must be refused by WMMA"
    );
}

#[test]
fn conv2d_64x64_double_buffered_padded_lds_and_edge_shapes() {
    for (label, ty, expect_tile) in [
        ("f16_64x64", MmaType::F16_F32, [64u32, 64, 32]),
        ("i8_64x64", MmaType::I8_I32, [64u32, 64, 64]),
    ] {
        let spec = Conv2dSpec {
            entry: format!("conv2d_{label}"),
            slots: [0, 1, 2],
            ty,
            dst_dims: [19, 7, 5, 2],
            src_dims: [13, 15, 11, 2],
            kernel: [3, 3],
            strides: [2, 2],
            dilations: [2, 2],
            offset: [-1, -1],
            mode: Mode::MultiplyAccumulate,
            tile_slice: None,
            epilogue: vec![
                EpilogueOp::Bias1D(BiasBinding {
                    slot: 3,
                    is_tensor: false,
                }),
                EpilogueOp::ReLU,
            ],
        };
        let emitted = emit_conv2d(&spec).unwrap_or_else(|e| panic!("{label}: {e}"));
        spirv_val(&emitted.words, label);
        assert_eq!(
            emitted.meta_v3["wmma"]["tile"],
            serde_json::json!(expect_tile),
            "{label}: expected 64x64 multi-accumulator tile"
        );
        assert!(
            emitted.lds_bytes >= 20 * 1024 && emitted.lds_bytes <= 32 * 1024,
            "{label}: expected double-buffered padded LDS in [20 KiB, 32 KiB], got {}",
            emitted.lds_bytes
        );

        let mut mul_adds = 0usize;
        let mut idx = 5usize;
        while idx < emitted.words.len() {
            let head = emitted.words[idx];
            let op = (head & 0xFFFF) as u16;
            let len = (head >> 16) as usize;
            if op == Op::CooperativeMatrixMulAddKHR as u16 {
                mul_adds += 1;
            }
            idx += len;
        }
        // Double-buffered K-loop (hot + epilogue) with 2x2 accs/wave x bk_steps (>= 2) emits >= 16 WMMAs.
        let min_wmmas = if ty.elem_bytes() == 2 { 16 } else { 32 };
        assert!(
            mul_adds >= min_wmmas,
            "{label}: expected >= {min_wmmas} WMMA ops (2x2 acc/wave x double-buffered), got {mul_adds}"
        );
    }
}
