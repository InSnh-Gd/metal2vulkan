// SPDX-License-Identifier: LGPL-3.0-or-later
//! Epilogue C store and `MultiplyAccumulate` initial C load (full aligned `CoopStore`/`CoopLoad`
//! vs partial/unaligned per-wave LDS scratch + masked lane store/load).

use crate::emit::EmitCtx;
use crate::iface::LoadedBias;
use crate::spirv::{
    Op, COOP_LAYOUT_ROW_MAJOR, GLSL_EXP, GLSL_FCLAMP, GLSL_FMAX, GLSL_SCLAMP, GLSL_SMAX, GLSL_TANH,
    GLSL_UCLAMP, MEM_ACCESS_ALIGNED,
};
use crate::tile::WAVE_SCRATCH_UVEC2;
use crate::types::AccType;
use crate::EpilogueOp;

/// Load initial C tiles for `Mode::MultiplyAccumulate`.
pub(crate) fn emit_load_initial_c(ctx: &mut EmitCtx) -> Vec<u32> {
    let wm_sub = ctx.spec.tile.wm_sub();
    let wn_sub = ctx.spec.tile.wn_sub();
    let ab = ctx.spec.ty.acc_bytes();
    let u32t = ctx.spv.u32_ty;
    let boolt = ctx.spv.bool_ty;
    let c16 = ctx.spv.const_u32(16);
    let c_row_major = ctx.spv.const_u32(COOP_LAYOUT_ROW_MAJOR);
    let c_scratch_stride = ctx.spv.const_u32(if ab == 4 { 8 } else { 4 });
    let c_wave_stride = ctx.spv.const_u32(WAVE_SCRATCH_UVEC2);
    let scratch_base = ctx.spv.result(Op::IMul, u32t, &[ctx.sg_id, c_wave_stride]);

    let mut out = Vec::with_capacity((wm_sub * wn_sub) as usize);

    for mi in 0..wm_sub {
        let mi_off = ctx.spv.const_u32(mi * 16);
        let r_rel = ctx.spv.result(Op::IAdd, u32t, &[ctx.wave_m_off, mi_off]);
        let r0 = ctx.spv.result(Op::IAdd, u32t, &[ctx.m0, r_rel]);

        for ni in 0..wn_sub {
            let ni_off = ctx.spv.const_u32(ni * 16);
            let c_rel = ctx.spv.result(Op::IAdd, u32t, &[ctx.wave_n_off, ni_off]);
            let c0 = ctx.spv.result(Op::IAdd, u32t, &[ctx.n0, c_rel]);

            // Subgroup-uniform full-subtile check: r0+16 <= m_c && c0+16 <= n_c && c_aligned16.
            let r_le = ctx
                .spv
                .result(Op::ULessThanEqual, boolt, &[r0, ctx.args.m_c]);
            let r_rem = ctx.spv.result(Op::ISub, u32t, &[ctx.args.m_c, r0]);
            let r_full = ctx.spv.result(Op::UGreaterThanEqual, boolt, &[r_rem, c16]);
            let r_ok = ctx.spv.result(Op::LogicalAnd, boolt, &[r_le, r_full]);

            let c_le = ctx
                .spv
                .result(Op::ULessThanEqual, boolt, &[c0, ctx.args.n_c]);
            let c_rem = ctx.spv.result(Op::ISub, u32t, &[ctx.args.n_c, c0]);
            let c_full = ctx.spv.result(Op::UGreaterThanEqual, boolt, &[c_rem, c16]);
            let c_ok = ctx.spv.result(Op::LogicalAnd, boolt, &[c_le, c_full]);

            let rc_full = ctx.spv.result(Op::LogicalAnd, boolt, &[r_ok, c_ok]);
            let full_c = ctx
                .spv
                .result(Op::LogicalAnd, boolt, &[rc_full, ctx.args.c_aligned16]);

            let full_blk = ctx.spv.id();
            let part_blk = ctx.spv.id();
            let merge_blk = ctx.spv.id();
            ctx.spv.selection_merge(merge_blk);
            ctx.spv.branch_cond(full_c, full_blk, part_blk);

            // Full aligned subtile: direct global CoopLoad
            ctx.set_block(full_blk);
            let g_addr = ctx.byte_addr(
                ctx.args.c_addr,
                r0,
                ctx.args.c_s1_bytes,
                c0,
                ctx.args.c_s0_bytes,
            );
            let g_ptr = ctx.spv.result(Op::ConvertUToPtr, ctx.p_acc_g, &[g_addr]);
            let full_mat = ctx.spv.result(
                Op::CooperativeMatrixLoadKHR,
                ctx.mat_c,
                &[
                    g_ptr,
                    c_row_major,
                    ctx.args.ldc_elems,
                    MEM_ACCESS_ALIGNED,
                    16,
                ],
            );
            let pred_full = ctx.cur_block;
            ctx.spv.branch(merge_blk);

            // Partial / unaligned subtile: masked lane loads -> per-wave LDS scratch -> CoopLoad
            ctx.set_block(part_blk);
            stage_c_to_lds_safe(ctx, scratch_base, r0, c0);
            ctx.spv.sg_barrier();
            let lds_ptr = ctx.spv.result(
                Op::AccessChain,
                ctx.p_uvec2_wg,
                &[ctx.lds_scratch(), scratch_base],
            );
            let part_mat = ctx.spv.result(
                Op::CooperativeMatrixLoadKHR,
                ctx.mat_c,
                &[lds_ptr, c_row_major, c_scratch_stride],
            );
            ctx.spv.sg_barrier();
            let pred_part = ctx.cur_block;
            ctx.spv.branch(merge_blk);

            ctx.set_block(merge_blk);
            let mat = ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[full_mat, pred_full, part_mat, pred_part],
            );
            out.push(mat);
        }
    }

    out
}

/// Load a 16x16 C subtile from global into `lds_a[scratch_base..]` with zero-fill OOB.
fn stage_c_to_lds_safe(ctx: &mut EmitCtx, scratch_base: u32, r0: u32, c0: u32) {
    let ab = ctx.spec.ty.acc_bytes();
    let u32t = ctx.spv.u32_ty;
    let boolt = ctx.spv.bool_ty;
    let uvec2t = ctx.spv.uvec2_ty;
    let c0_u = ctx.spv.const_u32(0);

    let load_c_scalar = |ctx: &mut EmitCtx, gr: u32, gc: u32| -> u32 {
        let r_ok = ctx.spv.result(Op::ULessThan, boolt, &[gr, ctx.args.m_c]);
        let c_ok = ctx.spv.result(Op::ULessThan, boolt, &[gc, ctx.args.n_c]);
        let rc_ok = ctx.spv.result(Op::LogicalAnd, boolt, &[r_ok, c_ok]);
        let cond = ctx
            .spv
            .result(Op::LogicalAnd, boolt, &[rc_ok, ctx.args.c_valid]);

        let ld_blk = ctx.spv.id();
        let mg_blk = ctx.spv.id();
        let pf = ctx.cur_block;
        ctx.spv.selection_merge(mg_blk);
        ctx.spv.branch_cond(cond, ld_blk, mg_blk);

        ctx.set_block(ld_blk);
        let addr = ctx.byte_addr(
            ctx.args.c_addr,
            gr,
            ctx.args.c_s1_bytes,
            gc,
            ctx.args.c_s0_bytes,
        );
        let val = if ab == 4 {
            let ptr = ctx.spv.result(Op::ConvertUToPtr, ctx.p_u32_g, &[addr]);
            ctx.spv
                .result(Op::Load, u32t, &[ptr, MEM_ACCESS_ALIGNED, 4])
        } else {
            let p16 = ctx.p_u16_g.expect("u16 global ptr");
            let t16 = ctx.u16_ty.expect("u16 ty");
            let ptr = ctx.spv.result(Op::ConvertUToPtr, p16, &[addr]);
            let v16 = ctx.spv.result(Op::Load, t16, &[ptr, MEM_ACCESS_ALIGNED, 2]);
            ctx.spv.result(Op::UConvert, u32t, &[v16])
        };
        let pt = ctx.cur_block;
        ctx.spv.branch(mg_blk);

        ctx.set_block(mg_blk);
        ctx.spv.result(Op::Phi, u32t, &[val, pt, c0_u, pf])
    };

    if ab == 4 {
        // 128 uvec2 / 32 lanes = 4 uvec2 per lane.
        let c3 = ctx.spv.const_u32(3);
        let c7 = ctx.spv.const_u32(7);
        let c1 = ctx.spv.const_u32(1);
        for s in 0..4u32 {
            let cs = ctx.spv.const_u32(s * 32);
            let idx = if s == 0 {
                ctx.lane
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[ctx.lane, cs])
            };
            let r = ctx.spv.result(Op::ShiftRightLogical, u32t, &[idx, c3]);
            let col_pair = ctx.spv.result(Op::BitwiseAnd, u32t, &[idx, c7]);
            let c_even = ctx.spv.result(Op::ShiftLeftLogical, u32t, &[col_pair, c1]);
            let gr = ctx.spv.result(Op::IAdd, u32t, &[r0, r]);
            let gc0 = ctx.spv.result(Op::IAdd, u32t, &[c0, c_even]);
            let gc1 = ctx.spv.result(Op::IAdd, u32t, &[gc0, c1]);
            let v0 = load_c_scalar(ctx, gr, gc0);
            let v1 = load_c_scalar(ctx, gr, gc1);
            let u2 = ctx.spv.result(Op::CompositeConstruct, uvec2t, &[v0, v1]);
            let dst_idx = ctx.spv.result(Op::IAdd, u32t, &[scratch_base, idx]);
            let ptr = ctx.spv.result(
                Op::AccessChain,
                ctx.p_uvec2_wg,
                &[ctx.lds_scratch(), dst_idx],
            );
            ctx.spv.emit(Op::Store, &[ptr, u2]);
        }
    } else {
        // 64 uvec2 / 32 lanes = 2 uvec2 per lane (4x u16 each).
        let c2 = ctx.spv.const_u32(2);
        let c3 = ctx.spv.const_u32(3);
        let c16 = ctx.spv.const_u32(16);
        for s in 0..2u32 {
            let cs = ctx.spv.const_u32(s * 32);
            let idx = if s == 0 {
                ctx.lane
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[ctx.lane, cs])
            };
            let r = ctx.spv.result(Op::ShiftRightLogical, u32t, &[idx, c2]);
            let col_quad = ctx.spv.result(Op::BitwiseAnd, u32t, &[idx, c3]);
            let c_base = ctx.spv.result(Op::ShiftLeftLogical, u32t, &[col_quad, c2]);
            let gr = ctx.spv.result(Op::IAdd, u32t, &[r0, r]);
            let gc_base = ctx.spv.result(Op::IAdd, u32t, &[c0, c_base]);
            let mut v = [0u32; 4];
            for e in 0..4u32 {
                let ce = ctx.spv.const_u32(e);
                let gc = if e == 0 {
                    gc_base
                } else {
                    ctx.spv.result(Op::IAdd, u32t, &[gc_base, ce])
                };
                v[e as usize] = load_c_scalar(ctx, gr, gc);
            }
            let s1 = ctx.spv.result(Op::ShiftLeftLogical, u32t, &[v[1], c16]);
            let lo = ctx.spv.result(Op::BitwiseOr, u32t, &[v[0], s1]);
            let s3 = ctx.spv.result(Op::ShiftLeftLogical, u32t, &[v[3], c16]);
            let hi = ctx.spv.result(Op::BitwiseOr, u32t, &[v[2], s3]);
            let u2 = ctx.spv.result(Op::CompositeConstruct, uvec2t, &[lo, hi]);
            let dst_idx = ctx.spv.result(Op::IAdd, u32t, &[scratch_base, idx]);
            let ptr = ctx.spv.result(
                Op::AccessChain,
                ctx.p_uvec2_wg,
                &[ctx.lds_scratch(), dst_idx],
            );
            ctx.spv.emit(Op::Store, &[ptr, u2]);
        }
    }
}

/// Apply any fused VGPR elementwise post-ops in `ctx.spec.epilogue` to each accumulator subtile.
/// Returns `accs` unchanged with zero extra instructions when `epilogue` is empty.
pub(crate) fn emit_apply_epilogue(ctx: &mut EmitCtx, accs: &[u32]) -> Vec<u32> {
    if ctx.spec.epilogue.is_empty() {
        return accs.to_vec();
    }

    let ops = ctx.spec.epilogue.clone();
    let wm_sub = ctx.spec.tile.wm_sub();
    let wn_sub = ctx.spec.tile.wn_sub();
    let u32t = ctx.spv.u32_ty;
    let c_wave_stride = ctx.spv.const_u32(WAVE_SCRATCH_UVEC2);
    let scratch_base = ctx.spv.result(Op::IMul, u32t, &[ctx.sg_id, c_wave_stride]);

    let has_bias = ops.iter().any(|op| matches!(op, EpilogueOp::Bias1D(_)));
    let mut bias_mats = Vec::with_capacity(if has_bias { wn_sub as usize } else { 0 });
    if has_bias {
        for ni in 0..wn_sub {
            let ni_off = ctx.spv.const_u32(ni * 16);
            let c_rel = ctx.spv.result(Op::IAdd, u32t, &[ctx.wave_n_off, ni_off]);
            let c0 = ctx.spv.result(Op::IAdd, u32t, &[ctx.n0, c_rel]);
            bias_mats.push(load_bias_1d_mat(ctx, scratch_base, c0));
        }
    }

    let mut out = accs.to_vec();
    let mut i = 0usize;
    while i < ops.len() {
        if matches!(ops[i], EpilogueOp::Bias1D(_)) {
            let spv_acc = ctx.spec.ty.spv_acc();
            for mi in 0..wm_sub {
                for ni in 0..wn_sub {
                    let idx = (mi * wn_sub + ni) as usize;
                    let b_mat = bias_mats[ni as usize];
                    out[idx] = if spv_acc == AccType::BF16 {
                        add_bf16_mats_vgpr(ctx, out[idx], b_mat)
                    } else {
                        let add_op = if spv_acc.is_float() {
                            Op::FAdd
                        } else {
                            Op::IAdd
                        };
                        ctx.spv.result(add_op, ctx.mat_c, &[out[idx], b_mat])
                    };
                }
            }
            i += 1;
        } else {
            let start = i;
            while i < ops.len() && !matches!(ops[i], EpilogueOp::Bias1D(_)) {
                i += 1;
            }
            let slice = &ops[start..i];
            for acc in &mut out {
                *acc = apply_elem_ops_vgpr(ctx, *acc, slice);
            }
        }
    }
    out
}

/// Load a 16-column 1D bias vector at column origin `c0` broadcast across all 16 rows of `mat_c`.
fn load_bias_1d_mat(ctx: &mut EmitCtx, scratch_base: u32, c0: u32) -> u32 {
    let bias = ctx.args.bias.expect("Bias1D epilogue requires loaded bias");
    let ab = ctx.spec.ty.acc_bytes();
    let u32t = ctx.spv.u32_ty;
    let u64t = ctx.spv.u64_ty;
    let boolt = ctx.spv.bool_ty;
    let uvec2t = ctx.spv.uvec2_ty;
    let c0_u = ctx.spv.const_u32(0);
    let c16 = ctx.spv.const_u32(16);
    let c_row_major = ctx.spv.const_u32(COOP_LAYOUT_ROW_MAJOR);

    match bias {
        LoadedBias::Tensor1D {
            addr,
            len,
            s0_bytes,
            valid,
            aligned16,
        } => {
            let c_le = ctx.spv.result(Op::ULessThanEqual, boolt, &[c0, len]);
            let c_rem = ctx.spv.result(Op::ISub, u32t, &[len, c0]);
            let c_full = ctx.spv.result(Op::UGreaterThanEqual, boolt, &[c_rem, c16]);
            let c_ok = ctx.spv.result(Op::LogicalAnd, boolt, &[c_le, c_full]);
            let full_b = ctx.spv.result(Op::LogicalAnd, boolt, &[c_ok, aligned16]);

            let full_blk = ctx.spv.id();
            let part_blk = ctx.spv.id();
            let merge_blk = ctx.spv.id();
            ctx.spv.selection_merge(merge_blk);
            ctx.spv.branch_cond(full_b, full_blk, part_blk);

            ctx.set_block(full_blk);
            let c0_64 = ctx.spv.result(Op::UConvert, u64t, &[c0]);
            let off = ctx.spv.result(Op::IMul, u64t, &[c0_64, s0_bytes]);
            let g_addr = ctx.spv.result(Op::IAdd, u64t, &[addr, off]);
            let g_ptr = ctx.spv.result(Op::ConvertUToPtr, ctx.p_acc_g, &[g_addr]);
            let full_mat = ctx.spv.result(
                Op::CooperativeMatrixLoadKHR,
                ctx.mat_c,
                &[g_ptr, c_row_major, c0_u, MEM_ACCESS_ALIGNED, 16],
            );
            let pred_full = ctx.cur_block;
            ctx.spv.branch(merge_blk);

            ctx.set_block(part_blk);
            let load_scalar = |ctx: &mut EmitCtx, gc: u32| -> u32 {
                let in_b = ctx.spv.result(Op::ULessThan, boolt, &[gc, len]);
                let cond = ctx.spv.result(Op::LogicalAnd, boolt, &[in_b, valid]);
                let ld_blk = ctx.spv.id();
                let mg_blk = ctx.spv.id();
                let pf = ctx.cur_block;
                ctx.spv.selection_merge(mg_blk);
                ctx.spv.branch_cond(cond, ld_blk, mg_blk);
                ctx.set_block(ld_blk);
                let gc64 = ctx.spv.result(Op::UConvert, u64t, &[gc]);
                let byte_off = ctx.spv.result(Op::IMul, u64t, &[gc64, s0_bytes]);
                let elem_addr = ctx.spv.result(Op::IAdd, u64t, &[addr, byte_off]);
                let val = if ab == 4 {
                    let ptr = ctx.spv.result(Op::ConvertUToPtr, ctx.p_u32_g, &[elem_addr]);
                    ctx.spv
                        .result(Op::Load, u32t, &[ptr, MEM_ACCESS_ALIGNED, 4])
                } else {
                    let p16 = ctx.p_u16_g.expect("u16 global ptr");
                    let t16 = ctx.u16_ty.expect("u16 ty");
                    let ptr = ctx.spv.result(Op::ConvertUToPtr, p16, &[elem_addr]);
                    let v16 = ctx.spv.result(Op::Load, t16, &[ptr, MEM_ACCESS_ALIGNED, 2]);
                    ctx.spv.result(Op::UConvert, u32t, &[v16])
                };
                let pt = ctx.cur_block;
                ctx.spv.branch(mg_blk);
                ctx.set_block(mg_blk);
                ctx.spv.result(Op::Phi, u32t, &[val, pt, c0_u, pf])
            };
            stage_bias_row_to_lds(ctx, scratch_base, c0, ab, u32t, boolt, uvec2t, load_scalar);
            ctx.spv.sg_barrier();
            let lds_ptr = ctx.spv.result(
                Op::AccessChain,
                ctx.p_uvec2_wg,
                &[ctx.lds_scratch(), scratch_base],
            );
            let part_mat = ctx.spv.result(
                Op::CooperativeMatrixLoadKHR,
                ctx.mat_c,
                &[lds_ptr, c_row_major, c0_u],
            );
            ctx.spv.sg_barrier();
            let pred_part = ctx.cur_block;
            ctx.spv.branch(merge_blk);

            ctx.set_block(merge_blk);
            ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[full_mat, pred_full, part_mat, pred_part],
            )
        }
        LoadedBias::Buffer1D { buf_var, p_acc_sb } => {
            let c_le = ctx
                .spv
                .result(Op::ULessThanEqual, boolt, &[c0, ctx.args.n_c]);
            let c_rem = ctx.spv.result(Op::ISub, u32t, &[ctx.args.n_c, c0]);
            let c_full = ctx.spv.result(Op::UGreaterThanEqual, boolt, &[c_rem, c16]);
            let full_b = ctx.spv.result(Op::LogicalAnd, boolt, &[c_le, c_full]);

            let full_blk = ctx.spv.id();
            let part_blk = ctx.spv.id();
            let merge_blk = ctx.spv.id();
            ctx.spv.selection_merge(merge_blk);
            ctx.spv.branch_cond(full_b, full_blk, part_blk);

            ctx.set_block(full_blk);
            let sb_ptr = ctx
                .spv
                .result(Op::AccessChain, p_acc_sb, &[buf_var, c0_u, c0]);
            let full_mat = ctx.spv.result(
                Op::CooperativeMatrixLoadKHR,
                ctx.mat_c,
                &[sb_ptr, c_row_major, c0_u],
            );
            let pred_full = ctx.cur_block;
            ctx.spv.branch(merge_blk);

            ctx.set_block(part_blk);
            let load_scalar = |ctx: &mut EmitCtx, gc: u32| -> u32 {
                let in_b = ctx.spv.result(Op::ULessThan, boolt, &[gc, ctx.args.n_c]);
                let ld_blk = ctx.spv.id();
                let mg_blk = ctx.spv.id();
                let pf = ctx.cur_block;
                ctx.spv.selection_merge(mg_blk);
                ctx.spv.branch_cond(in_b, ld_blk, mg_blk);
                ctx.set_block(ld_blk);
                let ptr = ctx
                    .spv
                    .result(Op::AccessChain, p_acc_sb, &[buf_var, c0_u, gc]);
                let raw = ctx.spv.result(Op::Load, ctx.acc_ty, &[ptr]);
                let val = if ab == 4 {
                    if ctx.acc_ty == u32t {
                        raw
                    } else {
                        ctx.spv.result(Op::Bitcast, u32t, &[raw])
                    }
                } else {
                    let t16 = ctx.u16_ty.expect("u16 ty");
                    let v16 = ctx.spv.result(Op::Bitcast, t16, &[raw]);
                    ctx.spv.result(Op::UConvert, u32t, &[v16])
                };
                let pt = ctx.cur_block;
                ctx.spv.branch(mg_blk);
                ctx.set_block(mg_blk);
                ctx.spv.result(Op::Phi, u32t, &[val, pt, c0_u, pf])
            };
            stage_bias_row_to_lds(ctx, scratch_base, c0, ab, u32t, boolt, uvec2t, load_scalar);
            ctx.spv.sg_barrier();
            let lds_ptr = ctx.spv.result(
                Op::AccessChain,
                ctx.p_uvec2_wg,
                &[ctx.lds_scratch(), scratch_base],
            );
            let part_mat = ctx.spv.result(
                Op::CooperativeMatrixLoadKHR,
                ctx.mat_c,
                &[lds_ptr, c_row_major, c0_u],
            );
            ctx.spv.sg_barrier();
            let pred_part = ctx.cur_block;
            ctx.spv.branch(merge_blk);

            ctx.set_block(merge_blk);
            ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[full_mat, pred_full, part_mat, pred_part],
            )
        }
    }
}

/// Stage 16 bias elements at `[c0..c0+16)` into a single 16-element row of per-wave LDS scratch.
#[allow(clippy::too_many_arguments)]
fn stage_bias_row_to_lds<F>(
    ctx: &mut EmitCtx,
    scratch_base: u32,
    c0: u32,
    ab: u32,
    u32t: u32,
    boolt: u32,
    uvec2t: u32,
    mut load_scalar: F,
) where
    F: FnMut(&mut EmitCtx, u32) -> u32,
{
    let n_uvec2 = if ab == 4 { 8u32 } else { 4u32 };
    let lim = ctx.spv.const_u32(n_uvec2);
    let active = ctx.spv.result(Op::ULessThan, boolt, &[ctx.lane, lim]);
    let st_blk = ctx.spv.id();
    let done_blk = ctx.spv.id();
    ctx.spv.selection_merge(done_blk);
    ctx.spv.branch_cond(active, st_blk, done_blk);

    ctx.set_block(st_blk);
    let u2 = if ab == 4 {
        let c1 = ctx.spv.const_u32(1);
        let col0 = ctx.spv.result(Op::ShiftLeftLogical, u32t, &[ctx.lane, c1]);
        let gc0 = ctx.spv.result(Op::IAdd, u32t, &[c0, col0]);
        let gc1 = ctx.spv.result(Op::IAdd, u32t, &[gc0, c1]);
        let v0 = load_scalar(ctx, gc0);
        let v1 = load_scalar(ctx, gc1);
        ctx.spv.result(Op::CompositeConstruct, uvec2t, &[v0, v1])
    } else {
        let c2 = ctx.spv.const_u32(2);
        let c16 = ctx.spv.const_u32(16);
        let col_base = ctx.spv.result(Op::ShiftLeftLogical, u32t, &[ctx.lane, c2]);
        let gc_base = ctx.spv.result(Op::IAdd, u32t, &[c0, col_base]);
        let mut v = [0u32; 4];
        for e in 0..4u32 {
            let ce = ctx.spv.const_u32(e);
            let gc = if e == 0 {
                gc_base
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[gc_base, ce])
            };
            v[e as usize] = load_scalar(ctx, gc);
        }
        let s1 = ctx.spv.result(Op::ShiftLeftLogical, u32t, &[v[1], c16]);
        let lo = ctx.spv.result(Op::BitwiseOr, u32t, &[v[0], s1]);
        let s3 = ctx.spv.result(Op::ShiftLeftLogical, u32t, &[v[3], c16]);
        let hi = ctx.spv.result(Op::BitwiseOr, u32t, &[v[2], s3]);
        ctx.spv.result(Op::CompositeConstruct, uvec2t, &[lo, hi])
    };
    let dst_idx = ctx.spv.result(Op::IAdd, u32t, &[scratch_base, ctx.lane]);
    let ptr = ctx.spv.result(
        Op::AccessChain,
        ctx.p_uvec2_wg,
        &[ctx.lds_scratch(), dst_idx],
    );
    ctx.spv.emit(Op::Store, &[ptr, u2]);
    ctx.spv.branch(done_blk);
    ctx.set_block(done_blk);
}

/// Add two `BFloat16` cooperative matrices elementwise in VGPRs via F32 `OpFConvert`,
/// because `SPV_KHR_bfloat16` forbids direct `OpFAdd` on `BFloat16`.
fn add_bf16_mats_vgpr(ctx: &mut EmitCtx, a: u32, b: u32) -> u32 {
    let tmp_a = ctx.tmp_mat_var.expect("tmp_mat_var for bf16 bias add");
    let tmp_b = ctx
        .tmp_bias_mat_var
        .expect("tmp_bias_mat_var for bf16 bias add");
    let p_acc_fn = ctx.p_acc_fn.expect("p_acc_fn for bf16 bias add");
    let u32t = ctx.spv.u32_ty;
    let boolt = ctx.spv.bool_ty;
    let f32t = ctx.spv.f32_ty();
    let c0 = ctx.spv.const_u32(0);
    let c1 = ctx.spv.const_u32(1);

    ctx.spv.emit(Op::Store, &[tmp_a, a]);
    ctx.spv.emit(Op::Store, &[tmp_b, b]);
    let len = ctx
        .spv
        .result(Op::CooperativeMatrixLengthKHR, u32t, &[ctx.mat_c]);

    let pre_blk = ctx.cur_block;
    let hdr_blk = ctx.spv.id();
    let body_blk = ctx.spv.id();
    let cont_blk = ctx.spv.id();
    let exit_blk = ctx.spv.id();
    let i_phi = ctx.spv.id();
    let i_next = ctx.spv.id();

    ctx.spv.branch(hdr_blk);
    ctx.set_block(hdr_blk);
    ctx.spv
        .result_with_id(Op::Phi, u32t, i_phi, &[c0, pre_blk, i_next, cont_blk]);
    let cond = ctx.spv.result(Op::ULessThan, boolt, &[i_phi, len]);
    ctx.spv.loop_merge(exit_blk, cont_blk);
    ctx.spv.branch_cond(cond, body_blk, exit_blk);

    ctx.set_block(body_blk);
    let pa = ctx.spv.result(Op::AccessChain, p_acc_fn, &[tmp_a, i_phi]);
    let pb = ctx.spv.result(Op::AccessChain, p_acc_fn, &[tmp_b, i_phi]);
    let va_bf = ctx.spv.result(Op::Load, ctx.acc_ty, &[pa]);
    let vb_bf = ctx.spv.result(Op::Load, ctx.acc_ty, &[pb]);
    let va_f32 = ctx.spv.result(Op::FConvert, f32t, &[va_bf]);
    let vb_f32 = ctx.spv.result(Op::FConvert, f32t, &[vb_bf]);
    let sum_f32 = ctx.spv.result(Op::FAdd, f32t, &[va_f32, vb_f32]);
    let sum_bf = ctx.spv.result(Op::FConvert, ctx.acc_ty, &[sum_f32]);
    ctx.spv.emit(Op::Store, &[pa, sum_bf]);
    ctx.spv.branch(cont_blk);

    ctx.set_block(cont_blk);
    ctx.spv.result_with_id(Op::IAdd, u32t, i_next, &[i_phi, c1]);
    ctx.spv.branch(hdr_blk);

    ctx.set_block(exit_blk);
    ctx.spv.result(Op::Load, ctx.mat_c, &[tmp_a])
}

/// Apply pure elementwise `ops` directly in VGPRs over `acc` via `OpCooperativeMatrixLengthKHR`
/// and `Function`-storage `OpAccessChain` (lowered by RADV to `nir_cmat_extract`/`nir_cmat_insert`
/// with zero LDS spill).
fn apply_elem_ops_vgpr(ctx: &mut EmitCtx, acc: u32, ops: &[EpilogueOp]) -> u32 {
    let tmp = ctx
        .tmp_mat_var
        .expect("tmp_mat_var for elementwise epilogue");
    let p_acc_fn = ctx.p_acc_fn.expect("p_acc_fn for elementwise epilogue");
    let u32t = ctx.spv.u32_ty;
    let boolt = ctx.spv.bool_ty;
    let c0 = ctx.spv.const_u32(0);
    let c1 = ctx.spv.const_u32(1);

    ctx.spv.emit(Op::Store, &[tmp, acc]);
    let len = ctx
        .spv
        .result(Op::CooperativeMatrixLengthKHR, u32t, &[ctx.mat_c]);

    let pre_blk = ctx.cur_block;
    let hdr_blk = ctx.spv.id();
    let body_blk = ctx.spv.id();
    let cont_blk = ctx.spv.id();
    let exit_blk = ctx.spv.id();
    let i_phi = ctx.spv.id();
    let i_next = ctx.spv.id();

    ctx.spv.branch(hdr_blk);
    ctx.set_block(hdr_blk);
    ctx.spv
        .result_with_id(Op::Phi, u32t, i_phi, &[c0, pre_blk, i_next, cont_blk]);
    let cond = ctx.spv.result(Op::ULessThan, boolt, &[i_phi, len]);
    ctx.spv.loop_merge(exit_blk, cont_blk);
    ctx.spv.branch_cond(cond, body_blk, exit_blk);

    ctx.set_block(body_blk);
    let elem_ptr = ctx.spv.result(Op::AccessChain, p_acc_fn, &[tmp, i_phi]);
    let raw = ctx.spv.result(Op::Load, ctx.acc_ty, &[elem_ptr]);
    let spv_acc = ctx.spec.ty.spv_acc();
    let out_ty = ctx.spec.ty.out;

    let res = if out_ty.is_float() {
        let f32t = ctx.spv.f32_ty();
        let mut x = if spv_acc == AccType::F32 {
            raw
        } else {
            ctx.spv.result(Op::FConvert, f32t, &[raw])
        };
        for &op in ops {
            x = emit_float_epilogue_op(ctx, f32t, x, op);
        }
        if spv_acc == AccType::F32 {
            x
        } else {
            ctx.spv.result(Op::FConvert, ctx.acc_ty, &[x])
        }
    } else if out_ty == AccType::I32 {
        let i32t = ctx.spv.i32_ty();
        let mut x = if spv_acc == AccType::I32 {
            raw
        } else {
            ctx.spv.result(Op::Bitcast, i32t, &[raw])
        };
        for &op in ops {
            x = emit_signed_int_epilogue_op(ctx, i32t, x, op);
        }
        if spv_acc == AccType::I32 {
            x
        } else {
            ctx.spv.result(Op::Bitcast, ctx.acc_ty, &[x])
        }
    } else {
        // AccType::U32
        let mut x = raw;
        for &op in ops {
            x = emit_unsigned_int_epilogue_op(ctx, u32t, x, op);
        }
        x
    };

    ctx.spv.emit(Op::Store, &[elem_ptr, res]);
    ctx.spv.branch(cont_blk);

    ctx.set_block(cont_blk);
    ctx.spv.result_with_id(Op::IAdd, u32t, i_next, &[i_phi, c1]);
    ctx.spv.branch(hdr_blk);

    ctx.set_block(exit_blk);
    ctx.spv.result(Op::Load, ctx.mat_c, &[tmp])
}

fn emit_float_epilogue_op(ctx: &mut EmitCtx, f32t: u32, x: u32, op: EpilogueOp) -> u32 {
    match op {
        EpilogueOp::AddScalarF32(bits) => {
            let c = ctx.spv.const_f32_bits(bits);
            ctx.spv.result(Op::FAdd, f32t, &[x, c])
        }
        EpilogueOp::MulScalarF32(bits) => {
            let c = ctx.spv.const_f32_bits(bits);
            ctx.spv.result(Op::FMul, f32t, &[x, c])
        }
        EpilogueOp::ReLU => {
            let glsl = ctx.spv.glsl_ext();
            let zero = ctx.spv.const_f32(0.0);
            ctx.spv.ext_inst(glsl, f32t, GLSL_FMAX, &[x, zero])
        }
        EpilogueOp::ClampF32 { lo_bits, hi_bits } => {
            let glsl = ctx.spv.glsl_ext();
            let lo = ctx.spv.const_f32_bits(lo_bits);
            let hi = ctx.spv.const_f32_bits(hi_bits);
            ctx.spv.ext_inst(glsl, f32t, GLSL_FCLAMP, &[x, lo, hi])
        }
        EpilogueOp::SiLU => {
            let glsl = ctx.spv.glsl_ext();
            let one = ctx.spv.const_f32(1.0);
            let neg = ctx.spv.result(Op::FNegate, f32t, &[x]);
            let exp_neg = ctx.spv.ext_inst(glsl, f32t, GLSL_EXP, &[neg]);
            let denom = ctx.spv.result(Op::FAdd, f32t, &[one, exp_neg]);
            ctx.spv.result(Op::FDiv, f32t, &[x, denom])
        }
        EpilogueOp::GeLUTanh => {
            let glsl = ctx.spv.glsl_ext();
            let half = ctx.spv.const_f32(0.5);
            let one = ctx.spv.const_f32(1.0);
            let c_k = ctx.spv.const_f32(0.044_715);
            let c_s = ctx.spv.const_f32(0.797_884_6); // sqrt(2 / pi)
            let x2 = ctx.spv.result(Op::FMul, f32t, &[x, x]);
            let x3 = ctx.spv.result(Op::FMul, f32t, &[x2, x]);
            let kx3 = ctx.spv.result(Op::FMul, f32t, &[c_k, x3]);
            let inner = ctx.spv.result(Op::FAdd, f32t, &[x, kx3]);
            let scaled = ctx.spv.result(Op::FMul, f32t, &[c_s, inner]);
            let th = ctx.spv.ext_inst(glsl, f32t, GLSL_TANH, &[scaled]);
            let one_p = ctx.spv.result(Op::FAdd, f32t, &[one, th]);
            let hx = ctx.spv.result(Op::FMul, f32t, &[half, x]);
            ctx.spv.result(Op::FMul, f32t, &[hx, one_p])
        }
        EpilogueOp::GeLUQuick => {
            let glsl = ctx.spv.glsl_ext();
            let one = ctx.spv.const_f32(1.0);
            let c_neg = ctx.spv.const_f32(-1.702);
            let arg = ctx.spv.result(Op::FMul, f32t, &[c_neg, x]);
            let e = ctx.spv.ext_inst(glsl, f32t, GLSL_EXP, &[arg]);
            let denom = ctx.spv.result(Op::FAdd, f32t, &[one, e]);
            ctx.spv.result(Op::FDiv, f32t, &[x, denom])
        }
        _ => unreachable!("non-float epilogue op passed to float emitter"),
    }
}

fn emit_signed_int_epilogue_op(ctx: &mut EmitCtx, i32t: u32, x: u32, op: EpilogueOp) -> u32 {
    match op {
        EpilogueOp::AddScalarI32(k) => {
            let c = ctx.spv.const_i32(k);
            ctx.spv.result(Op::IAdd, i32t, &[x, c])
        }
        EpilogueOp::MulScalarI32(k) => {
            let c = ctx.spv.const_i32(k);
            ctx.spv.result(Op::IMul, i32t, &[x, c])
        }
        EpilogueOp::ReLU => {
            let glsl = ctx.spv.glsl_ext();
            let zero = ctx.spv.const_i32(0);
            ctx.spv.ext_inst(glsl, i32t, GLSL_SMAX, &[x, zero])
        }
        EpilogueOp::ClampI32 { lo, hi } => {
            let glsl = ctx.spv.glsl_ext();
            let clo = ctx.spv.const_i32(lo);
            let chi = ctx.spv.const_i32(hi);
            ctx.spv.ext_inst(glsl, i32t, GLSL_SCLAMP, &[x, clo, chi])
        }
        _ => unreachable!("non-integer epilogue op passed to signed int emitter"),
    }
}

fn emit_unsigned_int_epilogue_op(ctx: &mut EmitCtx, u32t: u32, x: u32, op: EpilogueOp) -> u32 {
    match op {
        EpilogueOp::AddScalarI32(k) => {
            let c = ctx.spv.const_u32(k as u32);
            ctx.spv.result(Op::IAdd, u32t, &[x, c])
        }
        EpilogueOp::MulScalarI32(k) => {
            let c = ctx.spv.const_u32(k as u32);
            ctx.spv.result(Op::IMul, u32t, &[x, c])
        }
        EpilogueOp::ReLU => x,
        EpilogueOp::ClampI32 { lo, hi } => {
            let glsl = ctx.spv.glsl_ext();
            let clo = ctx.spv.const_u32(lo.max(0) as u32);
            let chi = ctx.spv.const_u32(hi.max(0) as u32);
            ctx.spv.ext_inst(glsl, u32t, GLSL_UCLAMP, &[x, clo, chi])
        }
        _ => unreachable!("non-integer epilogue op passed to unsigned int emitter"),
    }
}

/// Store all wave accumulator subtiles to C.
/// Full aligned 16x16 subtiles use direct `OpCooperativeMatrixStoreKHR RowMajor`;
/// partial or unaligned subtiles stage through per-wave LDS scratch and write in-bounds lanes only.
pub(crate) fn emit_store_c(ctx: &mut EmitCtx, accs: &[u32]) {
    let wm_sub = ctx.spec.tile.wm_sub();
    let wn_sub = ctx.spec.tile.wn_sub();
    let ab = ctx.spec.ty.acc_bytes();
    let u32t = ctx.spv.u32_ty;
    let boolt = ctx.spv.bool_ty;
    let uvec2t = ctx.spv.uvec2_ty;
    let c0_u = ctx.spv.const_u32(0);
    let c1 = ctx.spv.const_u32(1);
    let c2 = ctx.spv.const_u32(2);
    let c4 = ctx.spv.const_u32(4);
    let c15 = ctx.spv.const_u32(15);
    let c16 = ctx.spv.const_u32(16);
    let c_row_major = ctx.spv.const_u32(COOP_LAYOUT_ROW_MAJOR);
    let c_scratch_stride = ctx.spv.const_u32(if ab == 4 { 8 } else { 4 });
    let c_wave_stride = ctx.spv.const_u32(WAVE_SCRATCH_UVEC2);
    let scratch_base = ctx.spv.result(Op::IMul, u32t, &[ctx.sg_id, c_wave_stride]);

    // Precompute lane's row base (0 or 1) and col (0..15) for partial masked stores.
    let lane_r0 = ctx.spv.result(Op::ShiftRightLogical, u32t, &[ctx.lane, c4]);
    let lane_c = ctx.spv.result(Op::BitwiseAnd, u32t, &[ctx.lane, c15]);
    let lane_c_bit0 = ctx.spv.result(Op::BitwiseAnd, u32t, &[lane_c, c1]);
    let lane_c_even = ctx.spv.result(Op::IEqual, boolt, &[lane_c_bit0, c0_u]);
    let lane_c_half = ctx.spv.result(Op::ShiftRightLogical, u32t, &[lane_c, c1]);
    let lane_c_quad = ctx.spv.result(Op::ShiftRightLogical, u32t, &[lane_c, c2]);
    let lane_c_bit1 = ctx.spv.result(Op::BitwiseAnd, u32t, &[lane_c, c2]);
    let lane_c_lo_word = ctx.spv.result(Op::IEqual, boolt, &[lane_c_bit1, c0_u]);
    let shift16 = ctx
        .spv
        .result(Op::ShiftLeftLogical, u32t, &[lane_c_bit0, c4]);

    for mi in 0..wm_sub {
        let mi_off = ctx.spv.const_u32(mi * 16);
        let r_rel = ctx.spv.result(Op::IAdd, u32t, &[ctx.wave_m_off, mi_off]);
        let r0 = ctx.spv.result(Op::IAdd, u32t, &[ctx.m0, r_rel]);

        for ni in 0..wn_sub {
            let acc = accs[(mi * wn_sub + ni) as usize];
            let ni_off = ctx.spv.const_u32(ni * 16);
            let c_rel = ctx.spv.result(Op::IAdd, u32t, &[ctx.wave_n_off, ni_off]);
            let c0 = ctx.spv.result(Op::IAdd, u32t, &[ctx.n0, c_rel]);

            // Skip completely out-of-bounds subtiles.
            let any_r = ctx.spv.result(Op::ULessThan, boolt, &[r0, ctx.args.m_c]);
            let any_c = ctx.spv.result(Op::ULessThan, boolt, &[c0, ctx.args.n_c]);
            let any_rc = ctx.spv.result(Op::LogicalAnd, boolt, &[any_r, any_c]);
            let any_valid = ctx
                .spv
                .result(Op::LogicalAnd, boolt, &[any_rc, ctx.args.c_valid]);

            let active_blk = ctx.spv.id();
            let sub_done = ctx.spv.id();
            ctx.spv.selection_merge(sub_done);
            ctx.spv.branch_cond(any_valid, active_blk, sub_done);

            ctx.set_block(active_blk);
            let r_rem = ctx.spv.result(Op::ISub, u32t, &[ctx.args.m_c, r0]);
            let c_rem = ctx.spv.result(Op::ISub, u32t, &[ctx.args.n_c, c0]);
            let r_full = ctx.spv.result(Op::UGreaterThanEqual, boolt, &[r_rem, c16]);
            let c_full = ctx.spv.result(Op::UGreaterThanEqual, boolt, &[c_rem, c16]);
            let rc_full = ctx.spv.result(Op::LogicalAnd, boolt, &[r_full, c_full]);
            let full_c = ctx
                .spv
                .result(Op::LogicalAnd, boolt, &[rc_full, ctx.args.c_aligned16]);

            let full_blk = ctx.spv.id();
            let part_blk = ctx.spv.id();
            let ep_merge = ctx.spv.id();
            ctx.spv.selection_merge(ep_merge);
            ctx.spv.branch_cond(full_c, full_blk, part_blk);

            // Fast path: full aligned 16x16 subtile -> direct CoopStore RowMajor
            ctx.set_block(full_blk);
            let g_addr = ctx.byte_addr(
                ctx.args.c_addr,
                r0,
                ctx.args.c_s1_bytes,
                c0,
                ctx.args.c_s0_bytes,
            );
            let g_ptr = ctx.spv.result(Op::ConvertUToPtr, ctx.p_acc_g, &[g_addr]);
            ctx.spv.emit(
                Op::CooperativeMatrixStoreKHR,
                &[
                    g_ptr,
                    acc,
                    c_row_major,
                    ctx.args.ldc_elems,
                    MEM_ACCESS_ALIGNED,
                    16,
                ],
            );
            ctx.spv.branch(ep_merge);

            // Partial / unaligned subtile: CoopStore to per-wave LDS scratch + subgroup barrier + masked store
            ctx.set_block(part_blk);
            let lds_ptr = ctx.spv.result(
                Op::AccessChain,
                ctx.p_uvec2_wg,
                &[ctx.lds_scratch(), scratch_base],
            );
            ctx.spv.emit(
                Op::CooperativeMatrixStoreKHR,
                &[lds_ptr, acc, c_row_major, c_scratch_stride],
            );
            ctx.spv.sg_barrier();

            let gc = ctx.spv.result(Op::IAdd, u32t, &[c0, lane_c]);
            let gc_ok = ctx.spv.result(Op::ULessThan, boolt, &[gc, ctx.args.n_c]);
            let c_in_blk = ctx.spv.id();
            let c_out_blk = ctx.spv.id();
            ctx.spv.selection_merge(c_out_blk);
            ctx.spv.branch_cond(gc_ok, c_in_blk, c_out_blk);

            ctx.set_block(c_in_blk);
            for step in 0..8u32 {
                let c_step = ctx.spv.const_u32(step * 2);
                let r = if step == 0 {
                    lane_r0
                } else {
                    ctx.spv.result(Op::IAdd, u32t, &[lane_r0, c_step])
                };
                let gr = ctx.spv.result(Op::IAdd, u32t, &[r0, r]);
                let gr_ok = ctx.spv.result(Op::ULessThan, boolt, &[gr, ctx.args.m_c]);

                let st_blk = ctx.spv.id();
                let st_merge = ctx.spv.id();
                ctx.spv.selection_merge(st_merge);
                ctx.spv.branch_cond(gr_ok, st_blk, st_merge);

                ctx.set_block(st_blk);
                let addr = ctx.byte_addr(
                    ctx.args.c_addr,
                    gr,
                    ctx.args.c_s1_bytes,
                    gc,
                    ctx.args.c_s0_bytes,
                );
                if ab == 4 {
                    let row_off = ctx.spv.result(Op::IMul, u32t, &[r, c_scratch_stride]);
                    let elem_off = ctx.spv.result(Op::IAdd, u32t, &[row_off, lane_c_half]);
                    let lds_idx = ctx.spv.result(Op::IAdd, u32t, &[scratch_base, elem_off]);
                    let lp = ctx.spv.result(
                        Op::AccessChain,
                        ctx.p_uvec2_wg,
                        &[ctx.lds_scratch(), lds_idx],
                    );
                    let u2 = ctx.spv.result(Op::Load, uvec2t, &[lp]);
                    let w0 = ctx.spv.result(Op::CompositeExtract, u32t, &[u2, 0]);
                    let w1 = ctx.spv.result(Op::CompositeExtract, u32t, &[u2, 1]);
                    let val = ctx.spv.result(Op::Select, u32t, &[lane_c_even, w0, w1]);
                    let gp = ctx.spv.result(Op::ConvertUToPtr, ctx.p_u32_g, &[addr]);
                    ctx.spv.emit(Op::Store, &[gp, val, MEM_ACCESS_ALIGNED, 4]);
                } else {
                    let row_off = ctx.spv.result(Op::IMul, u32t, &[r, c_scratch_stride]);
                    let elem_off = ctx.spv.result(Op::IAdd, u32t, &[row_off, lane_c_quad]);
                    let lds_idx = ctx.spv.result(Op::IAdd, u32t, &[scratch_base, elem_off]);
                    let lp = ctx.spv.result(
                        Op::AccessChain,
                        ctx.p_uvec2_wg,
                        &[ctx.lds_scratch(), lds_idx],
                    );
                    let u2 = ctx.spv.result(Op::Load, uvec2t, &[lp]);
                    let w0 = ctx.spv.result(Op::CompositeExtract, u32t, &[u2, 0]);
                    let w1 = ctx.spv.result(Op::CompositeExtract, u32t, &[u2, 1]);
                    let word = ctx.spv.result(Op::Select, u32t, &[lane_c_lo_word, w0, w1]);
                    let shifted = ctx
                        .spv
                        .result(Op::ShiftRightLogical, u32t, &[word, shift16]);
                    let t16 = ctx.u16_ty.expect("u16 ty");
                    let p16 = ctx.p_u16_g.expect("u16 global ptr");
                    let v16 = ctx.spv.result(Op::UConvert, t16, &[shifted]);
                    let gp = ctx.spv.result(Op::ConvertUToPtr, p16, &[addr]);
                    ctx.spv.emit(Op::Store, &[gp, v16, MEM_ACCESS_ALIGNED, 2]);
                }
                ctx.spv.branch(st_merge);
                ctx.set_block(st_merge);
            }
            ctx.spv.branch(c_out_blk);
            ctx.set_block(c_out_blk);
            ctx.spv.sg_barrier();
            ctx.spv.branch(ep_merge);

            ctx.set_block(ep_merge);
            ctx.spv.branch(sub_done);
            ctx.set_block(sub_done);
        }
    }
}
