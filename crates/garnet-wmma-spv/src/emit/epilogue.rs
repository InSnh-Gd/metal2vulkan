// SPDX-License-Identifier: LGPL-3.0-or-later
//! Epilogue C store and `MultiplyAccumulate` initial C load (full aligned `CoopStore`/`CoopLoad`
//! vs partial/unaligned per-wave LDS scratch + masked lane store/load).

use crate::emit::EmitCtx;
use crate::spirv::{Op, COOP_LAYOUT_ROW_MAJOR, MEM_ACCESS_ALIGNED};
use crate::tile::WAVE_SCRATCH_UVEC2;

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
            let lds_ptr =
                ctx.spv
                    .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_a, scratch_base]);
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
            let ptr = ctx
                .spv
                .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_a, dst_idx]);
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
            let ptr = ctx
                .spv
                .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_a, dst_idx]);
            ctx.spv.emit(Op::Store, &[ptr, u2]);
        }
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
            let lds_ptr =
                ctx.spv
                    .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_a, scratch_base]);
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
                    let lp = ctx
                        .spv
                        .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_a, lds_idx]);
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
                    let lp = ctx
                        .spv
                        .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_a, lds_idx]);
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
