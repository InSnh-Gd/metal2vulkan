// SPDX-License-Identifier: LGPL-3.0-or-later
//! SPIR-V emitter for GFX12 implicit-GEMM `convolution2d` WMMA kernels.

use serde_json::json;

use crate::emit::{declare_acc_type, declare_elem_type, register_capabilities};
use crate::iface::{declare_iface, DeclaredBias, DeclaredIface, Interface, LoadedBias};
use crate::spirv::{
    BuiltIn, Decoration, Op, SpvBuilder, StorageClass, COOP_LAYOUT_ROW_MAJOR, COOP_USE_A,
    COOP_USE_ACC, COOP_USE_B, GLSL_EXP, GLSL_FCLAMP, GLSL_FMAX, GLSL_SCLAMP, GLSL_SMAX, GLSL_TANH,
    GLSL_UCLAMP, MEM_ACCESS_ALIGNED, MEM_SEM_WG_ACQ_REL, SCOPE_SUBGROUP, SCOPE_WORKGROUP,
};
use crate::tile::{SUBGROUP_SIZE, WAVE_SCRATCH_UVEC2, WMMA_DIM};
use crate::types::{AccType, ElemType};
use crate::{Emitted, EpilogueOp, Mode, Refuse, WMMA_VERSION};

use super::{
    conv_b_row_uvec2, conv_bk, Conv2dSpec, CONV_A_ROW_UVEC2, CONV_BM, CONV_BN, CONV_LOCAL_X,
    CONV_SG, CONV_WM_SUB, CONV_WN_SUB,
};

#[derive(Clone, Copy)]
struct LoadedTensor4D {
    addr: u32,        // u64
    ext: [u32; 4],    // u32
    stride: [u32; 4], // u64 bytes
    valid: u32,       // bool
}

fn load_tensor_4d(spv: &mut SpvBuilder, buf_var: u32, p_u64: u32, p_u32: u32) -> LoadedTensor4D {
    let u32t = spv.u32_ty;
    let u64t = spv.u64_ty;
    let boolt = spv.bool_ty;
    let c0 = spv.const_u32(0);
    let c1 = spv.const_u32(1);
    let c4 = spv.const_u32(4);
    let c0_64 = spv.const_u64(0);

    let addr = {
        let ci = spv.const_u32(0);
        let p = spv.result(Op::AccessChain, p_u64, &[buf_var, c0, ci]);
        spv.result(Op::Load, u64t, &[p])
    };
    let mut ext = [0u32; 4];
    let mut stride = [0u32; 4];
    for d in 0..4u32 {
        let ce = spv.const_u32(1 + d);
        let pe = spv.result(Op::AccessChain, p_u64, &[buf_var, c0, ce]);
        let e64 = spv.result(Op::Load, u64t, &[pe]);
        ext[d as usize] = spv.result(Op::UConvert, u32t, &[e64]);
        let cs = spv.const_u32(17 + d);
        let ps = spv.result(Op::AccessChain, p_u64, &[buf_var, c0, cs]);
        stride[d as usize] = spv.result(Op::Load, u64t, &[ps]);
    }
    let rank_p = spv.result(Op::AccessChain, p_u32, &[buf_var, c1]);
    let rank = spv.result(Op::Load, u32t, &[rank_p]);
    let addr_ok = spv.result(Op::INotEqual, boolt, &[addr, c0_64]);
    let rank_ok = spv.result(Op::IEqual, boolt, &[rank, c4]);
    let valid = spv.result(Op::LogicalAnd, boolt, &[addr_ok, rank_ok]);
    LoadedTensor4D {
        addr,
        ext,
        stride,
        valid,
    }
}

fn load_bias_decl(
    spv: &mut SpvBuilder,
    decl: Option<DeclaredBias>,
    p_u64: u32,
    p_u32: u32,
    acc_bytes: u32,
) -> Option<LoadedBias> {
    let u32t = spv.u32_ty;
    let u64t = spv.u64_ty;
    let boolt = spv.bool_ty;
    let c0 = spv.const_u32(0);
    let c1 = spv.const_u32(1);
    let c0_64 = spv.const_u64(0);
    match decl? {
        DeclaredBias::Buffer1D { buf_var, p_acc_sb } => {
            Some(LoadedBias::Buffer1D { buf_var, p_acc_sb })
        }
        DeclaredBias::Tensor1D { buf_var } => {
            let p0 = spv.result(Op::AccessChain, p_u64, &[buf_var, c0, c0]);
            let addr = spv.result(Op::Load, u64t, &[p0]);
            let p1 = spv.result(Op::AccessChain, p_u64, &[buf_var, c0, c1]);
            let len64 = spv.result(Op::Load, u64t, &[p1]);
            let len = spv.result(Op::UConvert, u32t, &[len64]);
            let c17 = spv.const_u32(17);
            let p17 = spv.result(Op::AccessChain, p_u64, &[buf_var, c0, c17]);
            let s0_bytes = spv.result(Op::Load, u64t, &[p17]);
            let rank_p = spv.result(Op::AccessChain, p_u32, &[buf_var, c1]);
            let rank = spv.result(Op::Load, u32t, &[rank_p]);
            let addr_ok = spv.result(Op::INotEqual, boolt, &[addr, c0_64]);
            let rank_ok = spv.result(Op::IEqual, boolt, &[rank, c1]);
            let valid = spv.result(Op::LogicalAnd, boolt, &[addr_ok, rank_ok]);
            let c_ab64 = spv.const_u64(acc_bytes as u64);
            let c15_64 = spv.const_u64(15);
            let s0_unit = spv.result(Op::IEqual, boolt, &[s0_bytes, c_ab64]);
            let lo = spv.result(Op::BitwiseAnd, u64t, &[addr, c15_64]);
            let a16 = spv.result(Op::IEqual, boolt, &[lo, c0_64]);
            let ok0 = spv.result(Op::LogicalAnd, boolt, &[valid, s0_unit]);
            let aligned16 = spv.result(Op::LogicalAnd, boolt, &[ok0, a16]);
            Some(LoadedBias::Tensor1D {
                addr,
                len,
                s0_bytes,
                valid,
                aligned16,
            })
        }
    }
}

struct ConvEmit {
    spv: SpvBuilder,
    spec: Conv2dSpec,
    cur_block: u32,
    u8_ty: Option<u32>,
    u16_ty: Option<u32>,
    acc_ty: u32,
    p_u8_g: Option<u32>,
    p_u16_g: Option<u32>,
    p_u32_g: u32,
    p_uvec2_g: u32,
    p_acc_g: u32,
    p_uvec2_wg: u32,
    mat_a: u32,
    mat_b: u32,
    mat_c: u32,
    mat_c_zero: u32,
    lds_a: u32,
    lds_b: u32,
    lds_c: u32,
    p_acc_fn: Option<u32>,
    tmp_mat_var: Option<u32>,
    bias: Option<LoadedBias>,
}

impl ConvEmit {
    fn set_block(&mut self, lbl: u32) {
        self.spv.label(lbl);
        self.cur_block = lbl;
    }

    fn wg_barrier(&mut self) {
        let c_wg = self.spv.const_u32(SCOPE_WORKGROUP);
        let c_sem = self.spv.const_u32(MEM_SEM_WG_ACQ_REL);
        self.spv.emit(Op::ControlBarrier, &[c_wg, c_wg, c_sem]);
    }

    fn addr_4d(&mut self, t: LoadedTensor4D, c: [u32; 4]) -> u32 {
        let u64t = self.spv.u64_ty;
        let mut off = self.spv.const_u64(0);
        for (&coord, &stride) in c.iter().zip(t.stride.iter()) {
            let cd = self.spv.result(Op::UConvert, u64t, &[coord]);
            let term = self.spv.result(Op::IMul, u64t, &[cd, stride]);
            off = self.spv.result(Op::IAdd, u64t, &[off, term]);
        }
        self.spv.result(Op::IAdd, u64t, &[t.addr, off])
    }

    fn in_bounds_4d(&mut self, t: LoadedTensor4D, c: [u32; 4], extra_ok: u32) -> u32 {
        let boolt = self.spv.bool_ty;
        let mut ok = self.spv.result(Op::LogicalAnd, boolt, &[t.valid, extra_ok]);
        for (&coord, &ext) in c.iter().zip(t.ext.iter()) {
            let lt = self.spv.result(Op::ULessThan, boolt, &[coord, ext]);
            ok = self.spv.result(Op::LogicalAnd, boolt, &[ok, lt]);
        }
        ok
    }

    fn load_elem_4d_u32(&mut self, t: LoadedTensor4D, c: [u32; 4], extra_ok: u32) -> u32 {
        let u32t = self.spv.u32_ty;
        let c0 = self.spv.const_u32(0);
        let cond = self.in_bounds_4d(t, c, extra_ok);

        let load_blk = self.spv.id();
        let merge_blk = self.spv.id();
        let pred_false = self.cur_block;
        self.spv.selection_merge(merge_blk);
        self.spv.branch_cond(cond, load_blk, merge_blk);

        self.set_block(load_blk);
        let addr = self.addr_4d(t, c);
        let val_u32 = if self.spec.ty.elem_bytes() == 2 {
            let pty = self.p_u16_g.expect("u16 global ptr");
            let uty = self.u16_ty.expect("u16 ty");
            let ptr = self.spv.result(Op::ConvertUToPtr, pty, &[addr]);
            let v16 = self
                .spv
                .result(Op::Load, uty, &[ptr, MEM_ACCESS_ALIGNED, 2]);
            self.spv.result(Op::UConvert, u32t, &[v16])
        } else {
            let pty = self.p_u8_g.expect("u8 global ptr");
            let uty = self.u8_ty.expect("u8 ty");
            let ptr = self.spv.result(Op::ConvertUToPtr, pty, &[addr]);
            let v8 = self
                .spv
                .result(Op::Load, uty, &[ptr, MEM_ACCESS_ALIGNED, 1]);
            self.spv.result(Op::UConvert, u32t, &[v8])
        };
        let pred_true = self.cur_block;
        self.spv.branch(merge_blk);

        self.set_block(merge_blk);
        self.spv
            .result(Op::Phi, u32t, &[val_u32, pred_true, c0, pred_false])
    }

    fn load_acc_4d_u32(&mut self, t: LoadedTensor4D, c: [u32; 4], extra_ok: u32) -> u32 {
        let u32t = self.spv.u32_ty;
        let c0 = self.spv.const_u32(0);
        let cond = self.in_bounds_4d(t, c, extra_ok);

        let load_blk = self.spv.id();
        let merge_blk = self.spv.id();
        let pred_false = self.cur_block;
        self.spv.selection_merge(merge_blk);
        self.spv.branch_cond(cond, load_blk, merge_blk);

        self.set_block(load_blk);
        let addr = self.addr_4d(t, c);
        let val_u32 = if self.spec.ty.acc_bytes() == 4 {
            let ptr = self.spv.result(Op::ConvertUToPtr, self.p_u32_g, &[addr]);
            self.spv
                .result(Op::Load, u32t, &[ptr, MEM_ACCESS_ALIGNED, 4])
        } else {
            let pty = self.p_u16_g.expect("u16 global ptr");
            let uty = self.u16_ty.expect("u16 ty");
            let ptr = self.spv.result(Op::ConvertUToPtr, pty, &[addr]);
            let v16 = self
                .spv
                .result(Op::Load, uty, &[ptr, MEM_ACCESS_ALIGNED, 2]);
            self.spv.result(Op::UConvert, u32t, &[v16])
        };
        let pred_true = self.cur_block;
        self.spv.branch(merge_blk);

        self.set_block(merge_blk);
        self.spv
            .result(Op::Phi, u32t, &[val_u32, pred_true, c0, pred_false])
    }

    fn store_acc_4d(&mut self, t: LoadedTensor4D, c: [u32; 4], val_u32: u32, extra_ok: u32) {
        let cond = self.in_bounds_4d(t, c, extra_ok);
        let st_blk = self.spv.id();
        let merge_blk = self.spv.id();
        self.spv.selection_merge(merge_blk);
        self.spv.branch_cond(cond, st_blk, merge_blk);

        self.set_block(st_blk);
        let addr = self.addr_4d(t, c);
        if self.spec.ty.acc_bytes() == 4 {
            let ptr = self.spv.result(Op::ConvertUToPtr, self.p_u32_g, &[addr]);
            self.spv
                .emit(Op::Store, &[ptr, val_u32, MEM_ACCESS_ALIGNED, 4]);
        } else {
            let pty = self.p_u16_g.expect("u16 global ptr");
            let uty = self.u16_ty.expect("u16 ty");
            let ptr = self.spv.result(Op::ConvertUToPtr, pty, &[addr]);
            let v16 = self.spv.result(Op::UConvert, uty, &[val_u32]);
            self.spv.emit(Op::Store, &[ptr, v16, MEM_ACCESS_ALIGNED, 2]);
        }
        self.spv.branch(merge_blk);
        self.set_block(merge_blk);
    }

    fn emit_mul_add(&mut self, a: u32, b: u32, c: u32) -> u32 {
        match self.spec.ty.mul_add_flags() {
            Some(flags) => self.spv.result(
                Op::CooperativeMatrixMulAddKHR,
                self.mat_c,
                &[a, b, c, flags],
            ),
            None => self
                .spv
                .result(Op::CooperativeMatrixMulAddKHR, self.mat_c, &[a, b, c]),
        }
    }

    fn load_bias_elem(&mut self, o: u32, n_work: u32) -> u32 {
        let acc_ty = self.acc_ty;
        let zero = self.spv.decl_result(Op::ConstantNull, acc_ty, &[]);
        match self.bias {
            None => zero,
            Some(LoadedBias::Buffer1D { buf_var, p_acc_sb }) => {
                let boolt = self.spv.bool_ty;
                let lt = self.spv.result(Op::ULessThan, boolt, &[o, n_work]);
                let ld_blk = self.spv.id();
                let merge_blk = self.spv.id();
                let pred_false = self.cur_block;
                self.spv.selection_merge(merge_blk);
                self.spv.branch_cond(lt, ld_blk, merge_blk);
                self.set_block(ld_blk);
                let c0 = self.spv.const_u32(0);
                let ptr = self
                    .spv
                    .result(Op::AccessChain, p_acc_sb, &[buf_var, c0, o]);
                let v = self.spv.result(Op::Load, acc_ty, &[ptr]);
                let pred_true = self.cur_block;
                self.spv.branch(merge_blk);
                self.set_block(merge_blk);
                self.spv
                    .result(Op::Phi, acc_ty, &[v, pred_true, zero, pred_false])
            }
            Some(LoadedBias::Tensor1D {
                addr,
                len,
                s0_bytes,
                valid,
                ..
            }) => {
                let boolt = self.spv.bool_ty;
                let u64t = self.spv.u64_ty;
                let lt = self.spv.result(Op::ULessThan, boolt, &[o, len]);
                let cond = self.spv.result(Op::LogicalAnd, boolt, &[valid, lt]);
                let ld_blk = self.spv.id();
                let merge_blk = self.spv.id();
                let pred_false = self.cur_block;
                self.spv.selection_merge(merge_blk);
                self.spv.branch_cond(cond, ld_blk, merge_blk);
                self.set_block(ld_blk);
                let o64 = self.spv.result(Op::UConvert, u64t, &[o]);
                let off = self.spv.result(Op::IMul, u64t, &[o64, s0_bytes]);
                let gaddr = self.spv.result(Op::IAdd, u64t, &[addr, off]);
                let gptr = self.spv.result(Op::ConvertUToPtr, self.p_acc_g, &[gaddr]);
                let v = self.spv.result(
                    Op::Load,
                    acc_ty,
                    &[gptr, MEM_ACCESS_ALIGNED, self.spec.ty.acc_bytes()],
                );
                let pred_true = self.cur_block;
                self.spv.branch(merge_blk);
                self.set_block(merge_blk);
                self.spv
                    .result(Op::Phi, acc_ty, &[v, pred_true, zero, pred_false])
            }
        }
    }

    /// Apply fused scalar/elementwise epilogue ops in VGPRs to `val` (at output channel `o`).
    fn apply_scalar_epilogue(&mut self, mut val: u32, o: u32, n_work: u32) -> u32 {
        let spv_acc = self.spec.ty.spv_acc();
        let ops = self.spec.epilogue.clone();
        if spv_acc.is_float() {
            let f32t = self.spv.f32_ty();
            let acc_ty = self.acc_ty;
            let mut x = if spv_acc == AccType::F32 {
                val
            } else {
                self.spv.result(Op::FConvert, f32t, &[val])
            };
            for op in ops {
                match op {
                    EpilogueOp::Bias1D(_) => {
                        let bv = self.load_bias_elem(o, n_work);
                        let bf = if spv_acc == AccType::F32 {
                            bv
                        } else {
                            self.spv.result(Op::FConvert, f32t, &[bv])
                        };
                        x = self.spv.result(Op::FAdd, f32t, &[x, bf]);
                    }
                    EpilogueOp::AddScalarF32(bits) => {
                        let k = self.spv.const_f32_bits(bits);
                        x = self.spv.result(Op::FAdd, f32t, &[x, k]);
                    }
                    EpilogueOp::MulScalarF32(bits) => {
                        let k = self.spv.const_f32_bits(bits);
                        x = self.spv.result(Op::FMul, f32t, &[x, k]);
                    }
                    EpilogueOp::ReLU => {
                        let z = self.spv.const_f32_bits(0.0f32.to_bits());
                        let glsl = self.spv.glsl_ext();
                        x = self.spv.ext_inst(glsl, f32t, GLSL_FMAX, &[x, z]);
                    }
                    EpilogueOp::ClampF32 { lo_bits, hi_bits } => {
                        let lo = self.spv.const_f32_bits(lo_bits);
                        let hi = self.spv.const_f32_bits(hi_bits);
                        let glsl = self.spv.glsl_ext();
                        x = self.spv.ext_inst(glsl, f32t, GLSL_FCLAMP, &[x, lo, hi]);
                    }
                    EpilogueOp::SiLU => {
                        let one = self.spv.const_f32_bits(1.0f32.to_bits());
                        let nx = self.spv.result(Op::FNegate, f32t, &[x]);
                        let glsl = self.spv.glsl_ext();
                        let ex = self.spv.ext_inst(glsl, f32t, GLSL_EXP, &[nx]);
                        let denom = self.spv.result(Op::FAdd, f32t, &[one, ex]);
                        x = self.spv.result(Op::FDiv, f32t, &[x, denom]);
                    }
                    EpilogueOp::GeLUQuick => {
                        let one = self.spv.const_f32_bits(1.0f32.to_bits());
                        let k = self.spv.const_f32_bits((-1.702f32).to_bits());
                        let kx = self.spv.result(Op::FMul, f32t, &[k, x]);
                        let glsl = self.spv.glsl_ext();
                        let ex = self.spv.ext_inst(glsl, f32t, GLSL_EXP, &[kx]);
                        let denom = self.spv.result(Op::FAdd, f32t, &[one, ex]);
                        x = self.spv.result(Op::FDiv, f32t, &[x, denom]);
                    }
                    EpilogueOp::GeLUTanh => {
                        let half = self.spv.const_f32_bits(0.5f32.to_bits());
                        let one = self.spv.const_f32_bits(1.0f32.to_bits());
                        let c_k = self.spv.const_f32_bits(0.797_884_6f32.to_bits());
                        let c_c = self.spv.const_f32_bits(0.044_715f32.to_bits());
                        let x2 = self.spv.result(Op::FMul, f32t, &[x, x]);
                        let x3 = self.spv.result(Op::FMul, f32t, &[x2, x]);
                        let cx3 = self.spv.result(Op::FMul, f32t, &[c_c, x3]);
                        let inner = self.spv.result(Op::FAdd, f32t, &[x, cx3]);
                        let arg = self.spv.result(Op::FMul, f32t, &[c_k, inner]);
                        let glsl = self.spv.glsl_ext();
                        let th = self.spv.ext_inst(glsl, f32t, GLSL_TANH, &[arg]);
                        let one_p = self.spv.result(Op::FAdd, f32t, &[one, th]);
                        let hx = self.spv.result(Op::FMul, f32t, &[half, x]);
                        x = self.spv.result(Op::FMul, f32t, &[hx, one_p]);
                    }
                    _ => {}
                }
            }
            if spv_acc == AccType::F32 {
                x
            } else {
                self.spv.result(Op::FConvert, acc_ty, &[x])
            }
        } else {
            let signed = matches!(self.spec.ty.out, AccType::I32);
            let ty = self.acc_ty;
            for op in ops {
                match op {
                    EpilogueOp::Bias1D(_) => {
                        let bv = self.load_bias_elem(o, n_work);
                        val = self.spv.result(Op::IAdd, ty, &[val, bv]);
                    }
                    EpilogueOp::AddScalarI32(k) => {
                        let kv = if signed {
                            self.spv.const_i32(k)
                        } else {
                            self.spv.const_u32(k as u32)
                        };
                        val = self.spv.result(Op::IAdd, ty, &[val, kv]);
                    }
                    EpilogueOp::MulScalarI32(k) => {
                        let kv = if signed {
                            self.spv.const_i32(k)
                        } else {
                            self.spv.const_u32(k as u32)
                        };
                        val = self.spv.result(Op::IMul, ty, &[val, kv]);
                    }
                    EpilogueOp::ReLU if signed => {
                        let z = self.spv.const_i32(0);
                        let glsl = self.spv.glsl_ext();
                        val = self.spv.ext_inst(glsl, ty, GLSL_SMAX, &[val, z]);
                    }
                    EpilogueOp::ClampI32 { lo, hi } => {
                        let glsl = self.spv.glsl_ext();
                        if signed {
                            let l = self.spv.const_i32(lo);
                            let h = self.spv.const_i32(hi);
                            val = self.spv.ext_inst(glsl, ty, GLSL_SCLAMP, &[val, l, h]);
                        } else {
                            let l = self.spv.const_u32(lo as u32);
                            let h = self.spv.const_u32(hi as u32);
                            val = self.spv.ext_inst(glsl, ty, GLSL_UCLAMP, &[val, l, h]);
                        }
                    }
                    _ => {}
                }
            }
            val
        }
    }

    /// Apply pure-VGPR elementwise epilogue (no Bias1D) directly to `mat_c` in VGPRs.
    fn apply_vgpr_mat_epilogue(&mut self, mat: u32) -> u32 {
        let has_bias = self.spec.bias_binding().is_some();
        if self.spec.epilogue.is_empty() || has_bias {
            return mat;
        }
        let tmp_var = self.tmp_mat_var.expect("tmp_mat_var");
        let p_acc_fn = self.p_acc_fn.expect("p_acc_fn");
        let u32t = self.spv.u32_ty;
        let boolt = self.spv.bool_ty;
        let c0 = self.spv.const_u32(0);
        let c1 = self.spv.const_u32(1);

        self.spv.emit(Op::Store, &[tmp_var, mat]);
        let len = self
            .spv
            .result(Op::CooperativeMatrixLengthKHR, u32t, &[self.mat_c]);
        let hdr = self.spv.id();
        let body = self.spv.id();
        let cont = self.spv.id();
        let merge = self.spv.id();
        let pre = self.cur_block;
        self.spv.branch(hdr);

        self.set_block(hdr);
        let i_phi = self.spv.id();
        let i_next = self.spv.id();
        self.spv
            .emit(Op::Phi, &[u32t, i_phi, c0, pre, i_next, cont]);
        let cond = self.spv.result(Op::ULessThan, boolt, &[i_phi, len]);
        self.spv.loop_merge(merge, cont);
        self.spv.branch_cond(cond, body, merge);

        self.set_block(body);
        let ep = self
            .spv
            .result(Op::AccessChain, p_acc_fn, &[tmp_var, i_phi]);
        let v = self.spv.result(Op::Load, self.acc_ty, &[ep]);
        let nv = self.apply_scalar_epilogue(v, c0, c0);
        self.spv.emit(Op::Store, &[ep, nv]);
        self.spv.branch(cont);

        self.set_block(cont);
        self.spv.emit(Op::IAdd, &[u32t, i_next, i_phi, c1]);
        self.spv.branch(hdr);

        self.set_block(merge);
        self.spv.result(Op::Load, self.mat_c, &[tmp_var])
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_a_block(
        &mut self,
        stage: u32,
        k_block: u32,
        row_meta: &[(u32, u32, u32, u32); 4],
        a_row_base: u32,
        a_col_u2: u32,
        src_t: LoadedTensor4D,
        src_unit_stride: u32,
        k_total: u32,
        kw_c: u32,
        eff_c: u32,
        c_dx: u32,
        c_dy: u32,
        c_mask_elem: u32,
    ) {
        let u32t = self.spv.u32_ty;
        let u64t = self.spv.u64_ty;
        let boolt = self.spv.bool_ty;
        let uvec2t = self.spv.uvec2_ty;
        let eb = self.spec.ty.elem_bytes();
        let elems_per_u2 = 8 / eb;
        let half_epu = elems_per_u2 / 2;
        let c0 = self.spv.const_u32(0);
        let c0_64 = self.spv.const_u64(0);
        let c7_64 = self.spv.const_u64(7);
        let c_epu = self.spv.const_u32(elems_per_u2);
        let c_a_row_u2 = self.spv.const_u32(CONV_A_ROW_UVEC2);
        let c_stage_stride = self.spv.const_u32(CONV_BM * CONV_A_ROW_UVEC2);
        let stage_base = self.spv.result(Op::IMul, u32t, &[stage, c_stage_stride]);
        let k_base_l = self.spv.result(Op::IMul, u32t, &[a_col_u2, c_epu]);
        let kg0 = self.spv.result(Op::IAdd, u32t, &[k_block, k_base_l]);
        let kg0_ok = self.spv.result(Op::ULessThan, boolt, &[kg0, k_total]);
        let kh0 = self.spv.result(Op::UDiv, u32t, &[kg0, kw_c]);
        let rem0 = self.spv.result(Op::UMod, u32t, &[kg0, kw_c]);
        let kw0 = self.spv.result(Op::UDiv, u32t, &[rem0, eff_c]);
        let ic0 = self.spv.result(Op::UMod, u32t, &[rem0, eff_c]);
        let ic_end = self.spv.result(Op::IAdd, u32t, &[ic0, c_epu]);
        let ic_fit_c = self.spv.result(Op::ULessThanEqual, boolt, &[ic_end, eff_c]);
        let ic_fit_ext = self
            .spv
            .result(Op::ULessThanEqual, boolt, &[ic_end, src_t.ext[0]]);
        let k_vec_ok0 = self
            .spv
            .result(Op::LogicalAnd, boolt, &[src_unit_stride, kg0_ok]);
        let k_vec_ok1 = self
            .spv
            .result(Op::LogicalAnd, boolt, &[k_vec_ok0, ic_fit_c]);
        let k_vec_ok = self
            .spv
            .result(Op::LogicalAnd, boolt, &[k_vec_ok1, ic_fit_ext]);
        let kw0_d = self.spv.result(Op::IMul, u32t, &[kw0, c_dx]);
        let kh0_d = self.spv.result(Op::IMul, u32t, &[kh0, c_dy]);

        for (it, &(m_ok, sn, w_orig_g, h_orig_g)) in row_meta.iter().enumerate() {
            let row_l = if it == 0 {
                a_row_base
            } else {
                let c_off = self.spv.const_u32(it as u32 * 16);
                self.spv.result(Op::IAdd, u32t, &[a_row_base, c_off])
            };
            let sx0 = self.spv.result(Op::IAdd, u32t, &[w_orig_g, kw0_d]);
            let sy0 = self.spv.result(Op::IAdd, u32t, &[h_orig_g, kh0_d]);
            let addr0 = self.addr_4d(src_t, [ic0, sx0, sy0, sn]);
            let sx_ok = self.spv.result(Op::ULessThan, boolt, &[sx0, src_t.ext[1]]);
            let sy_ok = self.spv.result(Op::ULessThan, boolt, &[sy0, src_t.ext[2]]);
            let sn_ok = self.spv.result(Op::ULessThan, boolt, &[sn, src_t.ext[3]]);
            let lo8 = self.spv.result(Op::BitwiseAnd, u64t, &[addr0, c7_64]);
            let align8 = self.spv.result(Op::IEqual, boolt, &[lo8, c0_64]);
            let ok0 = self.spv.result(Op::LogicalAnd, boolt, &[k_vec_ok, m_ok]);
            let ok1 = self.spv.result(Op::LogicalAnd, boolt, &[ok0, sx_ok]);
            let ok2 = self.spv.result(Op::LogicalAnd, boolt, &[ok1, sy_ok]);
            let ok3 = self.spv.result(Op::LogicalAnd, boolt, &[ok2, sn_ok]);
            let can_vec = self.spv.result(Op::LogicalAnd, boolt, &[ok3, align8]);

            let vec_blk = self.spv.id();
            let scalar_blk = self.spv.id();
            let merge_blk = self.spv.id();
            self.spv.selection_merge(merge_blk);
            self.spv.branch_cond(can_vec, vec_blk, scalar_blk);

            self.set_block(vec_blk);
            let ptr_v = self.spv.result(Op::ConvertUToPtr, self.p_uvec2_g, &[addr0]);
            let vec_val = self
                .spv
                .result(Op::Load, uvec2t, &[ptr_v, MEM_ACCESS_ALIGNED, 8]);
            let vec_end = self.cur_block;
            self.spv.branch(merge_blk);

            self.set_block(scalar_blk);
            let mut words = [c0; 2];
            for wi in 0..2u32 {
                let mut w = c0;
                for j in 0..half_epu {
                    let cj = self.spv.const_u32(wi * half_epu + j);
                    let kg = self.spv.result(Op::IAdd, u32t, &[kg0, cj]);
                    let k_ok = self.spv.result(Op::ULessThan, boolt, &[kg, k_total]);
                    let ok = self.spv.result(Op::LogicalAnd, boolt, &[m_ok, k_ok]);
                    let kh = self.spv.result(Op::UDiv, u32t, &[kg, kw_c]);
                    let rem_kc = self.spv.result(Op::UMod, u32t, &[kg, kw_c]);
                    let kw = self.spv.result(Op::UDiv, u32t, &[rem_kc, eff_c]);
                    let ic = self.spv.result(Op::UMod, u32t, &[rem_kc, eff_c]);
                    let kw_d = self.spv.result(Op::IMul, u32t, &[kw, c_dx]);
                    let kh_d = self.spv.result(Op::IMul, u32t, &[kh, c_dy]);
                    let sx = self.spv.result(Op::IAdd, u32t, &[w_orig_g, kw_d]);
                    let sy = self.spv.result(Op::IAdd, u32t, &[h_orig_g, kh_d]);
                    let v = self.load_elem_4d_u32(src_t, [ic, sx, sy, sn], ok);
                    let vm = self.spv.result(Op::BitwiseAnd, u32t, &[v, c_mask_elem]);
                    if j == 0 {
                        w = vm;
                    } else {
                        let sh_k = self.spv.const_u32(j * (eb * 8));
                        let vs = self.spv.result(Op::ShiftLeftLogical, u32t, &[vm, sh_k]);
                        w = self.spv.result(Op::BitwiseOr, u32t, &[w, vs]);
                    }
                }
                words[wi as usize] = w;
            }
            let scalar_val = self
                .spv
                .result(Op::CompositeConstruct, uvec2t, &[words[0], words[1]]);
            let scalar_end = self.cur_block;
            self.spv.branch(merge_blk);

            self.set_block(merge_blk);
            let packed =
                self.spv
                    .result(Op::Phi, uvec2t, &[vec_val, vec_end, scalar_val, scalar_end]);
            let row_off = self.spv.result(Op::IMul, u32t, &[row_l, c_a_row_u2]);
            let dst0 = self.spv.result(Op::IAdd, u32t, &[stage_base, row_off]);
            let dst = self.spv.result(Op::IAdd, u32t, &[dst0, a_col_u2]);
            let ap = self
                .spv
                .result(Op::AccessChain, self.p_uvec2_wg, &[self.lds_a, dst]);
            self.spv.emit(Op::Store, &[ap, packed]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_b_block(
        &mut self,
        stage: u32,
        k_block: u32,
        b_k_base: u32,
        b_col_u2: u32,
        og0: u32,
        wts_t: LoadedTensor4D,
        wts_unit_stride: u32,
        k_total: u32,
        n_work: u32,
        kw_c: u32,
        eff_c: u32,
        c_mask_elem: u32,
        bk: u32,
        b_row_u2: u32,
        b_k_stride: u32,
    ) {
        let u32t = self.spv.u32_ty;
        let u64t = self.spv.u64_ty;
        let boolt = self.spv.bool_ty;
        let uvec2t = self.spv.uvec2_ty;
        let eb = self.spec.ty.elem_bytes();
        let elems_per_u2 = 8 / eb;
        let half_epu = elems_per_u2 / 2;
        let c0 = self.spv.const_u32(0);
        let c0_64 = self.spv.const_u64(0);
        let c7_64 = self.spv.const_u64(7);
        let c_epu = self.spv.const_u32(elems_per_u2);
        let c_b_row_u2 = self.spv.const_u32(b_row_u2);
        let c_stage_stride = self.spv.const_u32(bk * b_row_u2);
        let stage_base = self.spv.result(Op::IMul, u32t, &[stage, c_stage_stride]);
        let og_end = self.spv.result(Op::IAdd, u32t, &[og0, c_epu]);
        let og_fit_n = self
            .spv
            .result(Op::ULessThanEqual, boolt, &[og_end, n_work]);
        let og_fit_ext = self
            .spv
            .result(Op::ULessThanEqual, boolt, &[og_end, wts_t.ext[0]]);
        let o_vec0 = self
            .spv
            .result(Op::LogicalAnd, boolt, &[wts_unit_stride, og_fit_n]);
        let o_vec_ok = self
            .spv
            .result(Op::LogicalAnd, boolt, &[o_vec0, og_fit_ext]);

        for it in 0..4u32 {
            let k_l = if it == 0 {
                b_k_base
            } else {
                let c_off = self.spv.const_u32(it * b_k_stride);
                self.spv.result(Op::IAdd, u32t, &[b_k_base, c_off])
            };
            let kg = self.spv.result(Op::IAdd, u32t, &[k_block, k_l]);
            let k_ok = self.spv.result(Op::ULessThan, boolt, &[kg, k_total]);
            let kh = self.spv.result(Op::UDiv, u32t, &[kg, kw_c]);
            let rem_kc = self.spv.result(Op::UMod, u32t, &[kg, kw_c]);
            let kw = self.spv.result(Op::UDiv, u32t, &[rem_kc, eff_c]);
            let ic = self.spv.result(Op::UMod, u32t, &[rem_kc, eff_c]);

            let addr0 = self.addr_4d(wts_t, [og0, ic, kw, kh]);
            let ic_ok = self.spv.result(Op::ULessThan, boolt, &[ic, wts_t.ext[1]]);
            let kw_ok = self.spv.result(Op::ULessThan, boolt, &[kw, wts_t.ext[2]]);
            let kh_ok = self.spv.result(Op::ULessThan, boolt, &[kh, wts_t.ext[3]]);
            let lo8 = self.spv.result(Op::BitwiseAnd, u64t, &[addr0, c7_64]);
            let align8 = self.spv.result(Op::IEqual, boolt, &[lo8, c0_64]);
            let ok0 = self.spv.result(Op::LogicalAnd, boolt, &[o_vec_ok, k_ok]);
            let ok1 = self.spv.result(Op::LogicalAnd, boolt, &[ok0, ic_ok]);
            let ok2 = self.spv.result(Op::LogicalAnd, boolt, &[ok1, kw_ok]);
            let ok3 = self.spv.result(Op::LogicalAnd, boolt, &[ok2, kh_ok]);
            let can_vec = self.spv.result(Op::LogicalAnd, boolt, &[ok3, align8]);

            let vec_blk = self.spv.id();
            let scalar_blk = self.spv.id();
            let merge_blk = self.spv.id();
            self.spv.selection_merge(merge_blk);
            self.spv.branch_cond(can_vec, vec_blk, scalar_blk);

            self.set_block(vec_blk);
            let ptr_v = self.spv.result(Op::ConvertUToPtr, self.p_uvec2_g, &[addr0]);
            let vec_val = self
                .spv
                .result(Op::Load, uvec2t, &[ptr_v, MEM_ACCESS_ALIGNED, 8]);
            let vec_end = self.cur_block;
            self.spv.branch(merge_blk);

            self.set_block(scalar_blk);
            let mut words = [c0; 2];
            for wi in 0..2u32 {
                let mut w = c0;
                for j in 0..half_epu {
                    let cj = self.spv.const_u32(wi * half_epu + j);
                    let og = self.spv.result(Op::IAdd, u32t, &[og0, cj]);
                    let n_ok = self.spv.result(Op::ULessThan, boolt, &[og, n_work]);
                    let ok = self.spv.result(Op::LogicalAnd, boolt, &[k_ok, n_ok]);
                    let v = self.load_elem_4d_u32(wts_t, [og, ic, kw, kh], ok);
                    let vm = self.spv.result(Op::BitwiseAnd, u32t, &[v, c_mask_elem]);
                    if j == 0 {
                        w = vm;
                    } else {
                        let sh_k = self.spv.const_u32(j * (eb * 8));
                        let vs = self.spv.result(Op::ShiftLeftLogical, u32t, &[vm, sh_k]);
                        w = self.spv.result(Op::BitwiseOr, u32t, &[w, vs]);
                    }
                }
                words[wi as usize] = w;
            }
            let scalar_val = self
                .spv
                .result(Op::CompositeConstruct, uvec2t, &[words[0], words[1]]);
            let scalar_end = self.cur_block;
            self.spv.branch(merge_blk);

            self.set_block(merge_blk);
            let packed =
                self.spv
                    .result(Op::Phi, uvec2t, &[vec_val, vec_end, scalar_val, scalar_end]);
            let row_off = self.spv.result(Op::IMul, u32t, &[k_l, c_b_row_u2]);
            let dst0 = self.spv.result(Op::IAdd, u32t, &[stage_base, row_off]);
            let dst = self.spv.result(Op::IAdd, u32t, &[dst0, b_col_u2]);
            let bp = self
                .spv
                .result(Op::AccessChain, self.p_uvec2_wg, &[self.lds_b, dst]);
            self.spv.emit(Op::Store, &[bp, packed]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_stage(
        &mut self,
        stage: u32,
        accs: [u32; 4],
        wave_m_off: u32,
        wave_n_off: u32,
        bk: u32,
        b_row_u2: u32,
    ) -> [u32; 4] {
        let u32t = self.spv.u32_ty;
        let eb = self.spec.ty.elem_bytes();
        let elems_per_u2 = 8 / eb;
        let bk_steps = bk / WMMA_DIM;
        let c_row_major = self.spv.const_u32(COOP_LAYOUT_ROW_MAJOR);
        let c_a_stride = self.spv.const_u32(CONV_A_ROW_UVEC2);
        let c_b_stride = self.spv.const_u32(b_row_u2);
        let c_a_stage = self.spv.const_u32(CONV_BM * CONV_A_ROW_UVEC2);
        let c_b_stage = self.spv.const_u32(bk * b_row_u2);
        let a_stage_base = self.spv.result(Op::IMul, u32t, &[stage, c_a_stage]);
        let b_stage_base = self.spv.result(Op::IMul, u32t, &[stage, c_b_stage]);
        let c_epu = self.spv.const_u32(elems_per_u2);
        let b_wave_u2 = self.spv.result(Op::UDiv, u32t, &[wave_n_off, c_epu]);
        let step_a_u2 = (WMMA_DIM * eb) / 8;
        let step_b_n_u2 = (WMMA_DIM * eb) / 8;

        let mut cur = accs;
        for kk in 0..bk_steps {
            let mut ma = [0u32; CONV_WM_SUB as usize];
            for mi in 0..CONV_WM_SUB {
                let row = if mi == 0 {
                    wave_m_off
                } else {
                    let c_m = self.spv.const_u32(mi * WMMA_DIM);
                    self.spv.result(Op::IAdd, u32t, &[wave_m_off, c_m])
                };
                let r_off = self.spv.result(Op::IMul, u32t, &[row, c_a_stride]);
                let base0 = self.spv.result(Op::IAdd, u32t, &[a_stage_base, r_off]);
                let a_off = if kk == 0 {
                    base0
                } else {
                    let c_ku2 = self.spv.const_u32(kk * step_a_u2);
                    self.spv.result(Op::IAdd, u32t, &[base0, c_ku2])
                };
                let a_ptr = self
                    .spv
                    .result(Op::AccessChain, self.p_uvec2_wg, &[self.lds_a, a_off]);
                ma[mi as usize] = self.spv.result(
                    Op::CooperativeMatrixLoadKHR,
                    self.mat_a,
                    &[a_ptr, c_row_major, c_a_stride],
                );
            }

            let mut mb = [0u32; CONV_WN_SUB as usize];
            let bk_row_off = self.spv.const_u32(kk * WMMA_DIM * b_row_u2);
            let b_k_base = self.spv.result(Op::IAdd, u32t, &[b_stage_base, bk_row_off]);
            for ni in 0..CONV_WN_SUB {
                let n_u2 = if ni == 0 {
                    b_wave_u2
                } else {
                    let c_nu2 = self.spv.const_u32(ni * step_b_n_u2);
                    self.spv.result(Op::IAdd, u32t, &[b_wave_u2, c_nu2])
                };
                let b_off = self.spv.result(Op::IAdd, u32t, &[b_k_base, n_u2]);
                let b_ptr = self
                    .spv
                    .result(Op::AccessChain, self.p_uvec2_wg, &[self.lds_b, b_off]);
                mb[ni as usize] = self.spv.result(
                    Op::CooperativeMatrixLoadKHR,
                    self.mat_b,
                    &[b_ptr, c_row_major, c_b_stride],
                );
            }

            for (mi, &a_mat) in ma.iter().enumerate() {
                for (ni, &b_mat) in mb.iter().enumerate() {
                    let idx = mi * (CONV_WN_SUB as usize) + ni;
                    cur[idx] = self.emit_mul_add(a_mat, b_mat, cur[idx]);
                }
            }
        }
        cur
    }
}

/// Emit a validated GFX12 `16x16x16` implicit-GEMM WMMA SPIR-V kernel for `spec`.
pub fn emit_conv2d(spec: &Conv2dSpec) -> Result<Emitted, Refuse> {
    spec.validate()?;

    let mut spv = SpvBuilder::new();
    register_capabilities(&mut spv, spec.ty);

    let (wg_id_var, _) = spv.global_var(StorageClass::Input, spv.uvec3_ty);
    spv.decorate(
        wg_id_var,
        Decoration::BuiltIn,
        &[BuiltIn::WorkgroupId as u32],
    );
    let (local_idx_var, _) = spv.global_var(StorageClass::Input, spv.u32_ty);
    spv.decorate(
        local_idx_var,
        Decoration::BuiltIn,
        &[BuiltIn::LocalInvocationIndex as u32],
    );
    let (sg_id_var, _) = spv.global_var(StorageClass::Input, spv.u32_ty);
    spv.decorate(
        sg_id_var,
        Decoration::BuiltIn,
        &[BuiltIn::SubgroupId as u32],
    );

    let u8_ty = if spec.ty.needs_8bit_storage() {
        Some(spv.declare(Op::TypeInt, &[8, 0]))
    } else {
        None
    };
    let u16_ty = if spec.ty.needs_16bit_storage() || spec.ty.acc_bytes() == 2 {
        Some(spv.declare(Op::TypeInt, &[16, 0]))
    } else {
        None
    };
    let a_ty = if matches!(spec.ty.a, ElemType::U8) {
        u8_ty.unwrap()
    } else {
        declare_elem_type(&mut spv, spec.ty.a)
    };
    let b_ty = if spec.ty.b == spec.ty.a {
        a_ty
    } else if matches!(spec.ty.b, ElemType::U8) {
        u8_ty.unwrap()
    } else {
        declare_elem_type(&mut spv, spec.ty.b)
    };
    let spv_acc = spec.ty.spv_acc();
    let u32_ty_id = spv.u32_ty;
    let acc_ty = match (spv_acc, spec.ty.a) {
        (AccType::F16, ElemType::F16) | (AccType::BF16, ElemType::BF16) => a_ty,
        _ => declare_acc_type(&mut spv, spv_acc, u32_ty_id),
    };
    if spv_acc == AccType::F32 {
        spv.set_f32_ty(acc_ty);
    } else if spv_acc == AccType::I32 {
        spv.set_i32_ty(acc_ty);
    }

    let iface = Interface::GarnetTensorV1 {
        entry: spec.entry.clone(),
        slots: spec.slots,
    };
    let decl_iface = declare_iface(
        &mut spv,
        &iface,
        spec.bias_binding(),
        acc_ty,
        spec.ty.acc_bytes(),
    );

    let p_u8_g = u8_ty.map(|t| spv.ptr_type(StorageClass::PhysicalStorageBuffer, t));
    let p_u16_g = u16_ty.map(|t| spv.ptr_type(StorageClass::PhysicalStorageBuffer, t));
    let p_u32_g = spv.ptr_type(StorageClass::PhysicalStorageBuffer, spv.u32_ty);
    let p_uvec2_g = spv.ptr_type(StorageClass::PhysicalStorageBuffer, spv.uvec2_ty);
    let p_acc_g = if acc_ty == spv.u32_ty {
        p_u32_g
    } else {
        spv.ptr_type(StorageClass::PhysicalStorageBuffer, acc_ty)
    };

    let c_sg = spv.const_u32(SCOPE_SUBGROUP);
    let c_16 = spv.const_u32(WMMA_DIM);
    let c_use_a = spv.const_u32(COOP_USE_A);
    let c_use_b = spv.const_u32(COOP_USE_B);
    let c_use_acc = spv.const_u32(COOP_USE_ACC);
    let mat_a = spv.declare(
        Op::TypeCooperativeMatrixKHR,
        &[a_ty, c_sg, c_16, c_16, c_use_a],
    );
    let mat_b = spv.declare(
        Op::TypeCooperativeMatrixKHR,
        &[b_ty, c_sg, c_16, c_16, c_use_b],
    );
    let mat_c = spv.declare(
        Op::TypeCooperativeMatrixKHR,
        &[acc_ty, c_sg, c_16, c_16, c_use_acc],
    );
    let mat_c_zero = spv.decl_result(Op::ConstantNull, mat_c, &[]);

    let eb = spec.ty.elem_bytes();
    let ab = spec.ty.acc_bytes();
    let bk = conv_bk(eb);
    let b_row_u2 = conv_b_row_uvec2(eb);
    let b_payload_u2 = (CONV_BN * eb) / 8; // 16 for 16-bit, 8 for 8-bit
    let b_k_stride = CONV_LOCAL_X / b_payload_u2; // 8 for 16-bit, 16 for 8-bit
    let elems_per_u2 = 8 / eb; // 4 for 16-bit, 8 for 8-bit
    let lds_a_u2 = 2 * CONV_BM * CONV_A_ROW_UVEC2;
    let lds_b_u2 = 2 * bk * b_row_u2;
    let lds_c_u2 = CONV_SG * WAVE_SCRATCH_UVEC2;

    let p_uvec2_wg = spv.ptr_type(StorageClass::Workgroup, spv.uvec2_ty);
    let c_la = spv.const_u32(lds_a_u2);
    let arr_a = spv.declare(Op::TypeArray, &[spv.uvec2_ty, c_la]);
    let (lds_a, _) = spv.global_var(StorageClass::Workgroup, arr_a);
    let c_lb = spv.const_u32(lds_b_u2);
    let arr_b = spv.declare(Op::TypeArray, &[spv.uvec2_ty, c_lb]);
    let (lds_b, _) = spv.global_var(StorageClass::Workgroup, arr_b);
    let c_lc = spv.const_u32(lds_c_u2);
    let arr_c = spv.declare(Op::TypeArray, &[spv.uvec2_ty, c_lc]);
    let (lds_c, _) = spv.global_var(StorageClass::Workgroup, arr_c);

    let need_vgpr_ep = !spec.epilogue.is_empty() && spec.bias_binding().is_none();
    let (p_mat_c_fn, p_acc_fn) = if need_vgpr_ep {
        (
            Some(spv.ptr_type(StorageClass::Function, mat_c)),
            Some(spv.ptr_type(StorageClass::Function, acc_ty)),
        )
    } else {
        (None, None)
    };

    let entry_fn = spv.entry_fn;
    let void_ty = spv.void_ty;
    let fn_ty = spv.fn_void_ty;
    spv.emit(Op::Function, &[void_ty, entry_fn, 0, fn_ty]);
    let entry_blk = spv.id();
    spv.label(entry_blk);
    let tmp_mat_var =
        p_mat_c_fn.map(|pty| spv.result(Op::Variable, pty, &[StorageClass::Function as u32]));

    let (buffers, p_u64, p_u32, decl_bias) = match decl_iface {
        DeclaredIface::GarnetTensorV1 {
            buffers,
            p_u64,
            p_u32,
            bias,
        } => (buffers, p_u64, p_u32, bias),
        DeclaredIface::VulkanPush48 { .. } => unreachable!(),
    };
    let src_t = load_tensor_4d(&mut spv, buffers[0], p_u64, p_u32);
    let wts_t = load_tensor_4d(&mut spv, buffers[1], p_u64, p_u32);
    let dst_t = load_tensor_4d(&mut spv, buffers[2], p_u64, p_u32);
    let bias = load_bias_decl(&mut spv, decl_bias, p_u64, p_u32, ab);

    let mut ctx = ConvEmit {
        spv,
        spec: spec.clone(),
        cur_block: entry_blk,
        u8_ty,
        u16_ty,
        acc_ty,
        p_u8_g,
        p_u16_g,
        p_u32_g,
        p_uvec2_g,
        p_acc_g,
        p_uvec2_wg,
        mat_a,
        mat_b,
        mat_c,
        mat_c_zero,
        lds_a,
        lds_b,
        lds_c,
        p_acc_fn,
        tmp_mat_var,
        bias,
    };

    let u32t = ctx.spv.u32_ty;
    let u64t = ctx.spv.u64_ty;
    let boolt = ctx.spv.bool_ty;
    let uvec2t = ctx.spv.uvec2_ty;
    let uvec3t = ctx.spv.uvec3_ty;
    let c0 = ctx.spv.const_u32(0);
    let c1 = ctx.spv.const_u32(1);
    let c3 = ctx.spv.const_u32(3);
    let c7 = ctx.spv.const_u32(7);
    let c16 = ctx.spv.const_u32(16);
    let c31 = ctx.spv.const_u32(31);
    let c32 = ctx.spv.const_u32(32);
    let c64 = ctx.spv.const_u32(CONV_BM);
    let c_bk = ctx.spv.const_u32(bk);
    let c_eb64 = ctx.spv.const_u64(eb as u64);

    let wg_id = ctx.spv.result(Op::Load, uvec3t, &[wg_id_var]);
    let wg_x = ctx.spv.result(Op::CompositeExtract, u32t, &[wg_id, 0]);
    let wg_y = ctx.spv.result(Op::CompositeExtract, u32t, &[wg_id, 1]);
    let wg_z = ctx.spv.result(Op::CompositeExtract, u32t, &[wg_id, 2]);
    let tid = ctx.spv.result(Op::Load, u32t, &[local_idx_var]);
    let sg_id = ctx.spv.result(Op::Load, u32t, &[sg_id_var]);
    let lane = ctx.spv.result(Op::BitwiseAnd, u32t, &[tid, c31]);
    let sg_row = ctx.spv.result(Op::ShiftRightLogical, u32t, &[sg_id, c1]);
    let sg_col = ctx.spv.result(Op::BitwiseAnd, u32t, &[sg_id, c1]);
    let wave_m_off = ctx.spv.result(Op::IMul, u32t, &[sg_row, c32]);
    let wave_n_off = ctx.spv.result(Op::IMul, u32t, &[sg_col, c32]);

    // Precompute thread-invariant A/B staging coordinates.
    let a_col_u2 = ctx.spv.result(Op::BitwiseAnd, u32t, &[tid, c7]);
    let a_row_base = ctx.spv.result(Op::ShiftRightLogical, u32t, &[tid, c3]);
    let c_b_mask = ctx.spv.const_u32(b_payload_u2 - 1);
    let c_b_shift = ctx.spv.const_u32(b_payload_u2.trailing_zeros());
    let b_col_u2 = ctx.spv.result(Op::BitwiseAnd, u32t, &[tid, c_b_mask]);
    let b_k_base = ctx
        .spv
        .result(Op::ShiftRightLogical, u32t, &[tid, c_b_shift]);
    let c_epu = ctx.spv.const_u32(elems_per_u2);
    let b_n_local = ctx.spv.result(Op::IMul, u32t, &[b_col_u2, c_epu]);

    // Check unit-stride dim0 once for vectorized 64-bit uvec2 global loads.
    let src_s0_eq = ctx
        .spv
        .result(Op::IEqual, boolt, &[src_t.stride[0], c_eb64]);
    let src_unit_stride = ctx
        .spv
        .result(Op::LogicalAnd, boolt, &[src_t.valid, src_s0_eq]);
    let wts_s0_eq = ctx
        .spv
        .result(Op::IEqual, boolt, &[wts_t.stride[0], c_eb64]);
    let wts_unit_stride = ctx
        .spv
        .result(Op::LogicalAnd, boolt, &[wts_t.valid, wts_s0_eq]);
    let _ = u64t;

    let (w_base, h_base, n_base) = match spec.tile_slice {
        Some([tw, th, tn]) => {
            let ctw = ctx.spv.const_u32(tw);
            let cth = ctx.spv.const_u32(th);
            let ctn = ctx.spv.const_u32(tn);
            (
                ctx.spv.result(Op::IMul, u32t, &[wg_x, ctw]),
                ctx.spv.result(Op::IMul, u32t, &[wg_y, cth]),
                ctx.spv.result(Op::IMul, u32t, &[wg_z, ctn]),
            )
        }
        None => (c0, c0, c0),
    };

    let eff_o = if spec.dst_dims[0] > 0 {
        ctx.spv.const_u32(spec.dst_dims[0] as u32)
    } else {
        dst_t.ext[0]
    };
    let eff_w = if spec.dst_dims[1] > 0 {
        ctx.spv.const_u32(spec.dst_dims[1] as u32)
    } else {
        dst_t.ext[1]
    };
    let eff_h = if spec.dst_dims[2] > 0 {
        ctx.spv.const_u32(spec.dst_dims[2] as u32)
    } else {
        dst_t.ext[2]
    };
    let eff_n = if spec.dst_dims[3] > 0 {
        ctx.spv.const_u32(spec.dst_dims[3] as u32)
    } else {
        dst_t.ext[3]
    };
    let eff_c = if spec.src_dims[0] > 0 {
        ctx.spv.const_u32(spec.src_dims[0] as u32)
    } else {
        src_t.ext[0]
    };

    let c_kw = ctx.spv.const_u32(spec.kernel[0]);
    let c_kh = ctx.spv.const_u32(spec.kernel[1]);
    let c_sx = ctx.spv.const_u32(spec.strides[0]);
    let c_sy = ctx.spv.const_u32(spec.strides[1]);
    let c_dx = ctx.spv.const_u32(spec.dilations[0]);
    let c_dy = ctx.spv.const_u32(spec.dilations[1]);
    let c_ox = ctx.spv.const_u32(spec.offset[0] as u32);
    let c_oy = ctx.spv.const_u32(spec.offset[1] as u32);

    let hw = ctx.spv.result(Op::IMul, u32t, &[eff_h, eff_w]);
    let m_work = ctx.spv.result(Op::IMul, u32t, &[eff_n, hw]);
    let n_work = eff_o;
    let kw_c = ctx.spv.result(Op::IMul, u32t, &[c_kw, eff_c]);
    let k_total = ctx.spv.result(Op::IMul, u32t, &[c_kh, kw_c]);

    let c_row_major = ctx.spv.const_u32(COOP_LAYOUT_ROW_MAJOR);
    let c_scratch_stride = ctx.spv.const_u32(if ab == 4 { 8 } else { 4 });
    let c_wave_stride = ctx.spv.const_u32(WAVE_SCRATCH_UVEC2);
    let scratch_base = ctx.spv.result(Op::IMul, u32t, &[sg_id, c_wave_stride]);
    let c_mask_elem = ctx.spv.const_u32(if eb == 2 { 0xFFFF } else { 0xFF });

    // Outer loop over M tiles (step 64)
    let m_hdr = ctx.spv.id();
    let m_body = ctx.spv.id();
    let m_cont = ctx.spv.id();
    let m_merge = ctx.spv.id();
    let m_pre = ctx.cur_block;
    ctx.spv.branch(m_hdr);

    ctx.set_block(m_hdr);
    let m_tile = ctx.spv.id();
    let m_next = ctx.spv.id();
    ctx.spv
        .emit(Op::Phi, &[u32t, m_tile, c0, m_pre, m_next, m_cont]);
    let m_cond = ctx.spv.result(Op::ULessThan, boolt, &[m_tile, m_work]);
    ctx.spv.loop_merge(m_merge, m_cont);
    ctx.spv.branch_cond(m_cond, m_body, m_merge);

    ctx.set_block(m_body);

    // Hoist im2col spatial coordinate decoding for this thread's 4 M-rows above both N and K loops.
    let mut row_meta = [(c0, c0, c0, c0); 4];
    for (it, slot) in row_meta.iter_mut().enumerate() {
        let row_l = if it == 0 {
            a_row_base
        } else {
            let c_off = ctx.spv.const_u32(it as u32 * 16);
            ctx.spv.result(Op::IAdd, u32t, &[a_row_base, c_off])
        };
        let m_g = ctx.spv.result(Op::IAdd, u32t, &[m_tile, row_l]);
        let m_ok = ctx.spv.result(Op::ULessThan, boolt, &[m_g, m_work]);
        let n_i = ctx.spv.result(Op::UDiv, u32t, &[m_g, hw]);
        let rem_hw = ctx.spv.result(Op::UMod, u32t, &[m_g, hw]);
        let oh = ctx.spv.result(Op::UDiv, u32t, &[rem_hw, eff_w]);
        let ow = ctx.spv.result(Op::UMod, u32t, &[rem_hw, eff_w]);
        let sn = ctx.spv.result(Op::IAdd, u32t, &[n_base, n_i]);
        let w_str = ctx.spv.result(Op::IMul, u32t, &[ow, c_sx]);
        let h_str = ctx.spv.result(Op::IMul, u32t, &[oh, c_sy]);
        let w_orig = ctx.spv.result(Op::IAdd, u32t, &[w_str, c_ox]);
        let h_orig = ctx.spv.result(Op::IAdd, u32t, &[h_str, c_oy]);
        let w_orig_g = ctx.spv.result(Op::IAdd, u32t, &[w_orig, w_base]);
        let h_orig_g = ctx.spv.result(Op::IAdd, u32t, &[h_orig, h_base]);
        *slot = (m_ok, sn, w_orig_g, h_orig_g);
    }

    // Inner loop over N tiles (step 64)
    let n_hdr = ctx.spv.id();
    let n_body = ctx.spv.id();
    let n_cont = ctx.spv.id();
    let n_merge = ctx.spv.id();
    let n_pre = ctx.cur_block;
    ctx.spv.branch(n_hdr);

    ctx.set_block(n_hdr);
    let n_tile = ctx.spv.id();
    let n_next = ctx.spv.id();
    ctx.spv
        .emit(Op::Phi, &[u32t, n_tile, c0, n_pre, n_next, n_cont]);
    let n_cond = ctx.spv.result(Op::ULessThan, boolt, &[n_tile, n_work]);
    ctx.spv.loop_merge(n_merge, n_cont);
    ctx.spv.branch_cond(n_cond, n_body, n_merge);

    ctx.set_block(n_body);
    let og0_b = ctx.spv.result(Op::IAdd, u32t, &[n_tile, b_n_local]);

    // Initialize 2x2 accumulators per wave (zero for Multiply, load dst via per-wave scratch for MAC).
    let mut acc_init = [ctx.mat_c_zero; 4];
    if spec.mode == Mode::MultiplyAccumulate {
        let u2_per_row = if ab == 4 { 8u32 } else { 4u32 };
        let c_u2_per_row = ctx.spv.const_u32(u2_per_row);
        let c_32_step = ctx.spv.const_u32(SUBGROUP_SIZE);
        let total_u2 = 16 * u2_per_row;
        let c_total_u2 = ctx.spv.const_u32(total_u2);
        let c_sg_s = ctx.spv.const_u32(SCOPE_SUBGROUP);
        let c_sem = ctx.spv.const_u32(MEM_SEM_WG_ACQ_REL);
        for mi in 0..CONV_WM_SUB {
            let sub_m = if mi == 0 {
                wave_m_off
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[wave_m_off, c16])
            };
            let r0 = ctx.spv.result(Op::IAdd, u32t, &[m_tile, sub_m]);
            for ni in 0..CONV_WN_SUB {
                let sub_n = if ni == 0 {
                    wave_n_off
                } else {
                    ctx.spv.result(Op::IAdd, u32t, &[wave_n_off, c16])
                };
                let c0_wave = ctx.spv.result(Op::IAdd, u32t, &[n_tile, sub_n]);

                let l_hdr = ctx.spv.id();
                let l_body = ctx.spv.id();
                let l_cont = ctx.spv.id();
                let l_merge = ctx.spv.id();
                let l_pre = ctx.cur_block;
                ctx.spv.branch(l_hdr);
                ctx.set_block(l_hdr);
                let idx = ctx.spv.id();
                let idx_next = ctx.spv.id();
                ctx.spv
                    .emit(Op::Phi, &[u32t, idx, lane, l_pre, idx_next, l_cont]);
                let l_cond = ctx.spv.result(Op::ULessThan, boolt, &[idx, c_total_u2]);
                ctx.spv.loop_merge(l_merge, l_cont);
                ctx.spv.branch_cond(l_cond, l_body, l_merge);
                ctx.set_block(l_body);
                let row_l = ctx.spv.result(Op::UDiv, u32t, &[idx, c_u2_per_row]);
                let col_u2 = ctx.spv.result(Op::UMod, u32t, &[idx, c_u2_per_row]);
                let m_g = ctx.spv.result(Op::IAdd, u32t, &[r0, row_l]);
                let m_ok = ctx.spv.result(Op::ULessThan, boolt, &[m_g, m_work]);
                let n_i = ctx.spv.result(Op::UDiv, u32t, &[m_g, hw]);
                let rem_hw = ctx.spv.result(Op::UMod, u32t, &[m_g, hw]);
                let oh = ctx.spv.result(Op::UDiv, u32t, &[rem_hw, eff_w]);
                let ow = ctx.spv.result(Op::UMod, u32t, &[rem_hw, eff_w]);
                let dn = ctx.spv.result(Op::IAdd, u32t, &[n_base, n_i]);
                let dh = ctx.spv.result(Op::IAdd, u32t, &[h_base, oh]);
                let dw = ctx.spv.result(Op::IAdd, u32t, &[w_base, ow]);
                let packed = if ab == 4 {
                    let c2 = ctx.spv.const_u32(2);
                    let col0 = ctx.spv.result(Op::IMul, u32t, &[col_u2, c2]);
                    let o0 = ctx.spv.result(Op::IAdd, u32t, &[c0_wave, col0]);
                    let o1 = ctx.spv.result(Op::IAdd, u32t, &[o0, c1]);
                    let ok0 = ctx.spv.result(Op::ULessThan, boolt, &[o0, n_work]);
                    let ok1 = ctx.spv.result(Op::ULessThan, boolt, &[o1, n_work]);
                    let e0 = ctx.spv.result(Op::LogicalAnd, boolt, &[m_ok, ok0]);
                    let e1 = ctx.spv.result(Op::LogicalAnd, boolt, &[m_ok, ok1]);
                    let w0 = ctx.load_acc_4d_u32(dst_t, [o0, dw, dh, dn], e0);
                    let w1 = ctx.load_acc_4d_u32(dst_t, [o1, dw, dh, dn], e1);
                    ctx.spv.result(Op::CompositeConstruct, uvec2t, &[w0, w1])
                } else {
                    let c4 = ctx.spv.const_u32(4);
                    let col0 = ctx.spv.result(Op::IMul, u32t, &[col_u2, c4]);
                    let mut vals = [0u32; 4];
                    for j in 0..4u32 {
                        let cj = ctx.spv.const_u32(j);
                        let oj = ctx.spv.result(Op::IAdd, u32t, &[col0, cj]);
                        let og = ctx.spv.result(Op::IAdd, u32t, &[c0_wave, oj]);
                        let ok = ctx.spv.result(Op::ULessThan, boolt, &[og, n_work]);
                        let ej = ctx.spv.result(Op::LogicalAnd, boolt, &[m_ok, ok]);
                        vals[j as usize] = ctx.load_acc_4d_u32(dst_t, [og, dw, dh, dn], ej);
                    }
                    let hi0 = ctx.spv.result(Op::ShiftLeftLogical, u32t, &[vals[1], c16]);
                    let w0 = ctx.spv.result(Op::BitwiseOr, u32t, &[vals[0], hi0]);
                    let hi1 = ctx.spv.result(Op::ShiftLeftLogical, u32t, &[vals[3], c16]);
                    let w1 = ctx.spv.result(Op::BitwiseOr, u32t, &[vals[2], hi1]);
                    ctx.spv.result(Op::CompositeConstruct, uvec2t, &[w0, w1])
                };
                let s_idx = ctx.spv.result(Op::IAdd, u32t, &[scratch_base, idx]);
                let s_ptr = ctx
                    .spv
                    .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_c, s_idx]);
                ctx.spv.emit(Op::Store, &[s_ptr, packed]);
                ctx.spv.branch(l_cont);
                ctx.set_block(l_cont);
                ctx.spv.emit(Op::IAdd, &[u32t, idx_next, idx, c_32_step]);
                ctx.spv.branch(l_hdr);
                ctx.set_block(l_merge);
                ctx.spv.emit(Op::ControlBarrier, &[c_sg_s, c_sg_s, c_sem]);
                let base_ptr =
                    ctx.spv
                        .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_c, scratch_base]);
                acc_init[(mi * CONV_WN_SUB + ni) as usize] = ctx.spv.result(
                    Op::CooperativeMatrixLoadKHR,
                    ctx.mat_c,
                    &[base_ptr, c_row_major, c_scratch_stride],
                );
                ctx.spv.emit(Op::ControlBarrier, &[c_sg_s, c_sg_s, c_sem]);
            }
        }
    }

    // Double-buffered K-reduction loop (step BK=32 for 16-bit, BK=64 for 8-bit; 1 barrier per K-block).
    let has_k = ctx.spv.result(Op::ULessThan, boolt, &[c0, k_total]);
    let k_enter = ctx.spv.id();
    let k_done = ctx.spv.id();
    let before_k = ctx.cur_block;
    ctx.spv.selection_merge(k_done);
    ctx.spv.branch_cond(has_k, k_enter, k_done);

    ctx.set_block(k_enter);
    // Prologue: stage K-block 0 into stage 0.
    ctx.stage_a_block(
        c0,
        c0,
        &row_meta,
        a_row_base,
        a_col_u2,
        src_t,
        src_unit_stride,
        k_total,
        kw_c,
        eff_c,
        c_dx,
        c_dy,
        c_mask_elem,
    );
    ctx.stage_b_block(
        c0,
        c0,
        b_k_base,
        b_col_u2,
        og0_b,
        wts_t,
        wts_unit_stride,
        k_total,
        n_work,
        kw_c,
        eff_c,
        c_mask_elem,
        bk,
        b_row_u2,
        b_k_stride,
    );
    ctx.wg_barrier();

    let k_hdr = ctx.spv.id();
    let k_body = ctx.spv.id();
    let k_cont = ctx.spv.id();
    let k_epilogue = ctx.spv.id();
    let k_pre = ctx.cur_block;
    ctx.spv.branch(k_hdr);

    ctx.set_block(k_hdr);
    let k0 = ctx.spv.id();
    let k_next_phi = ctx.spv.id();
    let stage_phi = ctx.spv.id();
    let stage_next_phi = ctx.spv.id();
    let acc_phis = [ctx.spv.id(), ctx.spv.id(), ctx.spv.id(), ctx.spv.id()];
    let acc_nexts = [ctx.spv.id(), ctx.spv.id(), ctx.spv.id(), ctx.spv.id()];
    ctx.spv
        .emit(Op::Phi, &[u32t, k0, c0, k_pre, k_next_phi, k_cont]);
    ctx.spv.emit(
        Op::Phi,
        &[u32t, stage_phi, c0, k_pre, stage_next_phi, k_cont],
    );
    for i in 0..4 {
        ctx.spv.emit(
            Op::Phi,
            &[
                ctx.mat_c,
                acc_phis[i],
                acc_init[i],
                k_pre,
                acc_nexts[i],
                k_cont,
            ],
        );
    }
    let k_after = ctx.spv.result(Op::IAdd, u32t, &[k0, c_bk]);
    let k_has_next = ctx.spv.result(Op::ULessThan, boolt, &[k_after, k_total]);
    ctx.spv.loop_merge(k_epilogue, k_cont);
    ctx.spv.branch_cond(k_has_next, k_body, k_epilogue);

    ctx.set_block(k_body);
    let stage_next = ctx.spv.result(Op::BitwiseXor, u32t, &[stage_phi, c1]);
    // Stage next K-block into inactive LDS buffer while active buffer holds current K-block.
    ctx.stage_a_block(
        stage_next,
        k_after,
        &row_meta,
        a_row_base,
        a_col_u2,
        src_t,
        src_unit_stride,
        k_total,
        kw_c,
        eff_c,
        c_dx,
        c_dy,
        c_mask_elem,
    );
    ctx.stage_b_block(
        stage_next,
        k_after,
        b_k_base,
        b_col_u2,
        og0_b,
        wts_t,
        wts_unit_stride,
        k_total,
        n_work,
        kw_c,
        eff_c,
        c_mask_elem,
        bk,
        b_row_u2,
        b_k_stride,
    );
    let accs_step = ctx.compute_stage(stage_phi, acc_phis, wave_m_off, wave_n_off, bk, b_row_u2);
    ctx.wg_barrier();
    ctx.spv.branch(k_cont);

    ctx.set_block(k_cont);
    ctx.spv.emit(Op::CopyObject, &[u32t, k_next_phi, k_after]);
    ctx.spv
        .emit(Op::CopyObject, &[u32t, stage_next_phi, stage_next]);
    for i in 0..4 {
        ctx.spv
            .emit(Op::CopyObject, &[ctx.mat_c, acc_nexts[i], accs_step[i]]);
    }
    ctx.spv.branch(k_hdr);

    // Epilogue: compute final staged K-block and synchronize before next N-tile reuses LDS.
    ctx.set_block(k_epilogue);
    let accs_ep = ctx.compute_stage(stage_phi, acc_phis, wave_m_off, wave_n_off, bk, b_row_u2);
    ctx.wg_barrier();
    let k_ep_end = ctx.cur_block;
    ctx.spv.branch(k_done);

    ctx.set_block(k_done);
    let mut acc_done = [0u32; 4];
    for i in 0..4 {
        acc_done[i] = ctx.spv.result(
            Op::Phi,
            ctx.mat_c,
            &[acc_init[i], before_k, accs_ep[i], k_ep_end],
        );
    }

    // Apply pure-VGPR epilogue when no Bias1D; if Bias1D is present, apply per-channel during
    // per-wave scratch unpack (avoids extra LDS while staying exact per output channel `o`).
    let apply_ep_on_store = ctx.spec.bias_binding().is_some();
    let u2_per_row = if ab == 4 { 8u32 } else { 4u32 };
    let c_u2_per_row = ctx.spv.const_u32(u2_per_row);
    let total_u2 = 16 * u2_per_row;
    let c_total_u2 = ctx.spv.const_u32(total_u2);
    let c_sg_s = ctx.spv.const_u32(SCOPE_SUBGROUP);
    let c_sem = ctx.spv.const_u32(MEM_SEM_WG_ACQ_REL);

    // Store all 4 accumulators through per-wave LDS scratch to 4D dst.
    for mi in 0..CONV_WM_SUB {
        let sub_m = if mi == 0 {
            wave_m_off
        } else {
            ctx.spv.result(Op::IAdd, u32t, &[wave_m_off, c16])
        };
        let r0 = ctx.spv.result(Op::IAdd, u32t, &[m_tile, sub_m]);
        for ni in 0..CONV_WN_SUB {
            let sub_n = if ni == 0 {
                wave_n_off
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[wave_n_off, c16])
            };
            let c0_wave = ctx.spv.result(Op::IAdd, u32t, &[n_tile, sub_n]);
            let final_acc = ctx.apply_vgpr_mat_epilogue(acc_done[(mi * CONV_WN_SUB + ni) as usize]);

            let base_ptr =
                ctx.spv
                    .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_c, scratch_base]);
            ctx.spv.emit(
                Op::CooperativeMatrixStoreKHR,
                &[base_ptr, final_acc, c_row_major, c_scratch_stride],
            );
            ctx.spv.emit(Op::ControlBarrier, &[c_sg_s, c_sg_s, c_sem]);

            let s_hdr = ctx.spv.id();
            let s_body = ctx.spv.id();
            let s_cont = ctx.spv.id();
            let s_merge = ctx.spv.id();
            let s_pre = ctx.cur_block;
            ctx.spv.branch(s_hdr);
            ctx.set_block(s_hdr);
            let s_idx = ctx.spv.id();
            let s_idx_n = ctx.spv.id();
            ctx.spv
                .emit(Op::Phi, &[u32t, s_idx, lane, s_pre, s_idx_n, s_cont]);
            let s_cond = ctx.spv.result(Op::ULessThan, boolt, &[s_idx, c_total_u2]);
            ctx.spv.loop_merge(s_merge, s_cont);
            ctx.spv.branch_cond(s_cond, s_body, s_merge);

            ctx.set_block(s_body);
            let row_l = ctx.spv.result(Op::UDiv, u32t, &[s_idx, c_u2_per_row]);
            let col_u2 = ctx.spv.result(Op::UMod, u32t, &[s_idx, c_u2_per_row]);
            let m_g = ctx.spv.result(Op::IAdd, u32t, &[r0, row_l]);
            let m_ok = ctx.spv.result(Op::ULessThan, boolt, &[m_g, m_work]);
            let n_i = ctx.spv.result(Op::UDiv, u32t, &[m_g, hw]);
            let rem_hw = ctx.spv.result(Op::UMod, u32t, &[m_g, hw]);
            let oh = ctx.spv.result(Op::UDiv, u32t, &[rem_hw, eff_w]);
            let ow = ctx.spv.result(Op::UMod, u32t, &[rem_hw, eff_w]);
            let dn = ctx.spv.result(Op::IAdd, u32t, &[n_base, n_i]);
            let dh = ctx.spv.result(Op::IAdd, u32t, &[h_base, oh]);
            let dw = ctx.spv.result(Op::IAdd, u32t, &[w_base, ow]);

            let l_idx = ctx.spv.result(Op::IAdd, u32t, &[scratch_base, s_idx]);
            let l_ptr = ctx
                .spv
                .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_c, l_idx]);
            let packed = ctx.spv.result(Op::Load, uvec2t, &[l_ptr]);
            let w0 = ctx.spv.result(Op::CompositeExtract, u32t, &[packed, 0]);
            let w1 = ctx.spv.result(Op::CompositeExtract, u32t, &[packed, 1]);

            if ab == 4 {
                let c2 = ctx.spv.const_u32(2);
                let col0 = ctx.spv.result(Op::IMul, u32t, &[col_u2, c2]);
                for (j, raw_w) in [w0, w1].into_iter().enumerate() {
                    let cj = ctx.spv.const_u32(j as u32);
                    let cl = ctx.spv.result(Op::IAdd, u32t, &[col0, cj]);
                    let og = ctx.spv.result(Op::IAdd, u32t, &[c0_wave, cl]);
                    let o_ok = ctx.spv.result(Op::ULessThan, boolt, &[og, n_work]);
                    let ok = ctx.spv.result(Op::LogicalAnd, boolt, &[m_ok, o_ok]);
                    let out_w = if apply_ep_on_store {
                        let typed = if ctx.acc_ty == u32t {
                            raw_w
                        } else {
                            ctx.spv.result(Op::Bitcast, ctx.acc_ty, &[raw_w])
                        };
                        let epv = ctx.apply_scalar_epilogue(typed, og, n_work);
                        if ctx.acc_ty == u32t {
                            epv
                        } else {
                            ctx.spv.result(Op::Bitcast, u32t, &[epv])
                        }
                    } else {
                        raw_w
                    };
                    ctx.store_acc_4d(dst_t, [og, dw, dh, dn], out_w, ok);
                }
            } else {
                let c4 = ctx.spv.const_u32(4);
                let c_mask16 = ctx.spv.const_u32(0xFFFF);
                let col0 = ctx.spv.result(Op::IMul, u32t, &[col_u2, c4]);
                let v0 = ctx.spv.result(Op::BitwiseAnd, u32t, &[w0, c_mask16]);
                let v1 = ctx.spv.result(Op::ShiftRightLogical, u32t, &[w0, c16]);
                let v2 = ctx.spv.result(Op::BitwiseAnd, u32t, &[w1, c_mask16]);
                let v3 = ctx.spv.result(Op::ShiftRightLogical, u32t, &[w1, c16]);
                for (j, raw_u32) in [v0, v1, v2, v3].into_iter().enumerate() {
                    let cj = ctx.spv.const_u32(j as u32);
                    let cl = ctx.spv.result(Op::IAdd, u32t, &[col0, cj]);
                    let og = ctx.spv.result(Op::IAdd, u32t, &[c0_wave, cl]);
                    let o_ok = ctx.spv.result(Op::ULessThan, boolt, &[og, n_work]);
                    let ok = ctx.spv.result(Op::LogicalAnd, boolt, &[m_ok, o_ok]);
                    let out_u32 = if apply_ep_on_store {
                        let uty = ctx.u16_ty.expect("u16");
                        let r16 = ctx.spv.result(Op::UConvert, uty, &[raw_u32]);
                        let typed = ctx.spv.result(Op::Bitcast, ctx.acc_ty, &[r16]);
                        let epv = ctx.apply_scalar_epilogue(typed, og, n_work);
                        let b16 = ctx.spv.result(Op::Bitcast, uty, &[epv]);
                        ctx.spv.result(Op::UConvert, u32t, &[b16])
                    } else {
                        raw_u32
                    };
                    ctx.store_acc_4d(dst_t, [og, dw, dh, dn], out_u32, ok);
                }
            }

            ctx.spv.branch(s_cont);
            ctx.set_block(s_cont);
            ctx.spv.emit(Op::IAdd, &[u32t, s_idx_n, s_idx, c32]);
            ctx.spv.branch(s_hdr);
            ctx.set_block(s_merge);
            ctx.spv.emit(Op::ControlBarrier, &[c_sg_s, c_sg_s, c_sem]);
        }
    }

    // Next N tile (step 64)
    ctx.spv.branch(n_cont);
    ctx.set_block(n_cont);
    ctx.spv.emit(Op::IAdd, &[u32t, n_next, n_tile, c64]);
    ctx.spv.branch(n_hdr);
    ctx.set_block(n_merge);

    // Next M tile (step 64)
    ctx.spv.branch(m_cont);
    ctx.set_block(m_cont);
    ctx.spv.emit(Op::IAdd, &[u32t, m_next, m_tile, c64]);
    ctx.spv.branch(m_hdr);
    ctx.set_block(m_merge);

    ctx.spv.emit(Op::Return, &[]);
    ctx.spv.emit(Op::FunctionEnd, &[]);

    let words = ctx.spv.finish(&spec.entry, [CONV_LOCAL_X, 1, 1]);
    let mut bindings = vec![
        json!({"set": 0, "binding": 0, "type": "storage_buffer", "role": "src_tensor_desc", "metal_buffer": spec.slots[0]}),
        json!({"set": 0, "binding": 1, "type": "storage_buffer", "role": "weights_tensor_desc", "metal_buffer": spec.slots[1]}),
        json!({"set": 0, "binding": 2, "type": "storage_buffer", "role": "dst_tensor_desc", "metal_buffer": spec.slots[2]}),
    ];
    if let Some(bias) = spec.bias_binding() {
        bindings.push(json!({
            "set": 0,
            "binding": 3,
            "type": "storage_buffer",
            "role": if bias.is_tensor { "bias_tensor_desc" } else { "bias_buffer" },
            "metal_buffer": bias.slot,
        }));
    }
    let lds_bytes = spec.lds_bytes();
    let meta_v3 = json!({
        "entry": spec.entry,
        "local_size": [CONV_LOCAL_X, 1, 1],
        "required_subgroup_size": SUBGROUP_SIZE,
        "lds_bytes": lds_bytes,
        "wmma": {
            "version": WMMA_VERSION,
            "op": "convolution2d",
            "type": format!("{}_{}", spec.ty.a.name(), spec.ty.out.name()),
            "tile": [CONV_BM, CONV_BN, bk],
            "mode": spec.mode.as_str(),
            "kernel": spec.kernel,
            "strides": spec.strides,
            "dilations": spec.dilations,
            "offset": spec.offset,
        },
        "bindings": bindings,
    });

    Ok(Emitted {
        words,
        local_size: [CONV_LOCAL_X, 1, 1],
        required_subgroup_size: SUBGROUP_SIZE,
        lds_bytes,
        meta_v3,
    })
}
