// SPDX-License-Identifier: LGPL-3.0-or-later
//! Tier A (1-wave direct global `CoopLoad`, zero LDS and zero barriers on interior tiles)
//! with zero-filled LDS fallback for K-tails and edge/unaligned tiles.

use crate::emit::EmitCtx;
use crate::spirv::{Op, COOP_LAYOUT_COL_MAJOR, COOP_LAYOUT_ROW_MAJOR, MEM_ACCESS_ALIGNED};
use crate::tile::WMMA_DIM;

/// Emit Tier A main K-loop + K-tail + edge fallback, returning final accumulator IDs.
pub(crate) fn emit_tier_a(ctx: &mut EmitCtx, interior: u32, init_accs: &[u32]) -> Vec<u32> {
    let acc_n = init_accs.len();
    let u32t = ctx.spv.u32_ty;
    let boolt = ctx.spv.bool_ty;
    let eb = ctx.spec.ty.elem_bytes();
    let bk = ctx.spec.tile.bk(eb);
    let bk_steps = ctx.spec.tile.bk_steps(eb);
    let wm_sub = ctx.spec.tile.wm_sub();
    let wn_sub = ctx.spec.tile.wn_sub();

    let c0 = ctx.spv.const_u32(0);
    let c_bk = ctx.spv.const_u32(bk);
    let c_16 = ctx.spv.const_u32(WMMA_DIM);
    let c_row_major = ctx.spv.const_u32(COOP_LAYOUT_ROW_MAJOR);
    let c_col_major = ctx.spv.const_u32(COOP_LAYOUT_COL_MAJOR);
    let a_layout = if ctx.spec.transpose.0 {
        c_col_major
    } else {
        c_row_major
    };
    let b_layout = if ctx.spec.transpose.1 {
        c_col_major
    } else {
        c_row_major
    };

    let int_blk = ctx.spv.id();
    let edge_blk = ctx.spv.id();
    let tier_merge = ctx.spv.id();
    ctx.spv.selection_merge(tier_merge);
    ctx.spv.branch_cond(interior, int_blk, edge_blk);

    // ---- Interior fast path: direct global CoopLoad, static unroll x(BK/16), 0 LDS, 0 barriers ----
    ctx.set_block(int_blk);
    let n_full = ctx.spv.result(Op::UDiv, u32t, &[ctx.args.k_eff, c_bk]);
    let k_full = ctx.spv.result(Op::IMul, u32t, &[n_full, c_bk]);

    let pre_hdr = ctx.cur_block;
    let loop_hdr = ctx.spv.id();
    let loop_body = ctx.spv.id();
    let loop_cont = ctx.spv.id();
    let loop_end = ctx.spv.id();
    ctx.spv.branch(loop_hdr);

    ctx.set_block(loop_hdr);
    let kt_next_id = ctx.spv.id();
    let kt = ctx
        .spv
        .result(Op::Phi, u32t, &[c0, pre_hdr, kt_next_id, loop_cont]);
    let acc_next_ids: Vec<u32> = (0..acc_n).map(|_| ctx.spv.id()).collect();
    let acc_phis: Vec<u32> = (0..acc_n)
        .map(|i| {
            ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[init_accs[i], pre_hdr, acc_next_ids[i], loop_cont],
            )
        })
        .collect();
    let has_full = ctx.spv.result(Op::ULessThan, boolt, &[kt, k_full]);
    ctx.spv.loop_merge(loop_end, loop_cont);
    ctx.spv.branch_cond(has_full, loop_body, loop_end);

    ctx.set_block(loop_body);
    let mut cur_accs = acc_phis.clone();
    for kk in 0..bk_steps {
        let c_kk = ctx.spv.const_u32(kk * 16);
        let ak = if kk == 0 {
            kt
        } else {
            ctx.spv.result(Op::IAdd, u32t, &[kt, c_kk])
        };

        let mut a_frags = Vec::with_capacity(wm_sub as usize);
        for mi in 0..wm_sub {
            let c_mi = ctx.spv.const_u32(mi * 16);
            let am = if mi == 0 {
                ctx.m0
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[ctx.m0, c_mi])
            };
            let (row, col) = if ctx.spec.transpose.0 {
                (ak, am)
            } else {
                (am, ak)
            };
            let addr = ctx.byte_addr(
                ctx.args.a_addr,
                row,
                ctx.args.a_s1_bytes,
                col,
                ctx.args.a_s0_bytes,
            );
            let ptr = ctx.spv.result(Op::ConvertUToPtr, ctx.p_a_g, &[addr]);
            let frag = ctx.spv.result(
                Op::CooperativeMatrixLoadKHR,
                ctx.mat_a,
                &[ptr, a_layout, ctx.args.lda_elems, MEM_ACCESS_ALIGNED, 16],
            );
            a_frags.push(frag);
        }

        let mut b_frags = Vec::with_capacity(wn_sub as usize);
        for ni in 0..wn_sub {
            let c_ni = ctx.spv.const_u32(ni * 16);
            let bn = if ni == 0 {
                ctx.n0
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[ctx.n0, c_ni])
            };
            let (row, col) = if ctx.spec.transpose.1 {
                (bn, ak)
            } else {
                (ak, bn)
            };
            let addr = ctx.byte_addr(
                ctx.args.b_addr,
                row,
                ctx.args.b_s1_bytes,
                col,
                ctx.args.b_s0_bytes,
            );
            let ptr = ctx.spv.result(Op::ConvertUToPtr, ctx.p_b_g, &[addr]);
            let frag = ctx.spv.result(
                Op::CooperativeMatrixLoadKHR,
                ctx.mat_b,
                &[ptr, b_layout, ctx.args.ldb_elems, MEM_ACCESS_ALIGNED, 16],
            );
            b_frags.push(frag);
        }

        let is_last_kk = kk + 1 == bk_steps;
        for mi in 0..wm_sub {
            for ni in 0..wn_sub {
                let idx = (mi * wn_sub + ni) as usize;
                let res_id = if is_last_kk {
                    acc_next_ids[idx]
                } else {
                    ctx.spv.id()
                };
                match ctx.spec.ty.mul_add_flags() {
                    Some(flags) => ctx.spv.result_with_id(
                        Op::CooperativeMatrixMulAddKHR,
                        ctx.mat_c,
                        res_id,
                        &[
                            a_frags[mi as usize],
                            b_frags[ni as usize],
                            cur_accs[idx],
                            flags,
                        ],
                    ),
                    None => ctx.spv.result_with_id(
                        Op::CooperativeMatrixMulAddKHR,
                        ctx.mat_c,
                        res_id,
                        &[a_frags[mi as usize], b_frags[ni as usize], cur_accs[idx]],
                    ),
                }
                cur_accs[idx] = res_id;
            }
        }
    }
    ctx.spv.branch(loop_cont);

    ctx.set_block(loop_cont);
    ctx.spv
        .result_with_id(Op::IAdd, u32t, kt_next_id, &[kt, c_bk]);
    ctx.spv.branch(loop_hdr);

    // K-tail after interior full loop (only executes if k_full < k_eff).
    ctx.set_block(loop_end);
    let has_tail = ctx
        .spv
        .result(Op::ULessThan, boolt, &[k_full, ctx.args.k_eff]);
    let tail_blk = ctx.spv.id();
    let tail_merge = ctx.spv.id();
    let pred_no_tail = ctx.cur_block;
    ctx.spv.selection_merge(tail_merge);
    ctx.spv.branch_cond(has_tail, tail_blk, tail_merge);

    ctx.set_block(tail_blk);
    let tail_accs = emit_tier_a_safe_loop(ctx, k_full, &acc_phis, c_16);
    let pred_tail = ctx.cur_block;
    ctx.spv.branch(tail_merge);

    ctx.set_block(tail_merge);
    let int_out: Vec<u32> = (0..acc_n)
        .map(|i| {
            ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[tail_accs[i], pred_tail, acc_phis[i], pred_no_tail],
            )
        })
        .collect();
    let pred_int = ctx.cur_block;
    ctx.spv.branch(tier_merge);

    // ---- Edge / unaligned path: zero-filled 1 KiB LDS staging per 16x16 subtile ----
    ctx.set_block(edge_blk);
    let edge_out = emit_tier_a_safe_loop(ctx, c0, init_accs, c_16);
    let pred_edge = ctx.cur_block;
    ctx.spv.branch(tier_merge);

    ctx.set_block(tier_merge);
    (0..acc_n)
        .map(|i| {
            ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[int_out[i], pred_int, edge_out[i], pred_edge],
            )
        })
        .collect()
}

/// Bounds-checked, zero-filled 16-wide K-loop for Tier A edge tiles and K-tails.
/// Uses `lds_a[0..64]` for A (RowMajor) and `lds_a[64..128]` for B (ColumnMajor).
fn emit_tier_a_safe_loop(
    ctx: &mut EmitCtx,
    k_start: u32,
    init_accs: &[u32],
    c_16: u32,
) -> Vec<u32> {
    let acc_n = init_accs.len();
    let u32t = ctx.spv.u32_ty;
    let boolt = ctx.spv.bool_ty;
    let eb = ctx.spec.ty.elem_bytes();
    let wm_sub = ctx.spec.tile.wm_sub();
    let wn_sub = ctx.spec.tile.wn_sub();

    // Each 16-element row is 4 uvec2 (16-bit) or 2 uvec2 (8-bit).
    let row_u2 = (WMMA_DIM * eb) / 8;
    let total_u2 = WMMA_DIM * row_u2; // 64 (16-bit) or 32 (8-bit)
    let u2_per_lane = total_u2 / 32; // 2 (16-bit) or 1 (8-bit)
    let c_row_u2 = ctx.spv.const_u32(row_u2);
    let c_b_base = ctx.spv.const_u32(64);
    let c0 = ctx.spv.const_u32(0);
    let c_row_major = ctx.spv.const_u32(COOP_LAYOUT_ROW_MAJOR);
    let c_col_major = ctx.spv.const_u32(COOP_LAYOUT_COL_MAJOR);
    let c_elems_per_u2 = ctx.spv.const_u32(8 / eb);

    let pre = ctx.cur_block;
    let hdr = ctx.spv.id();
    let body = ctx.spv.id();
    let cont = ctx.spv.id();
    let end = ctx.spv.id();
    ctx.spv.branch(hdr);

    ctx.set_block(hdr);
    let kt_next = ctx.spv.id();
    let kt = ctx
        .spv
        .result(Op::Phi, u32t, &[k_start, pre, kt_next, cont]);
    let acc_next: Vec<u32> = (0..acc_n).map(|_| ctx.spv.id()).collect();
    let acc_phis: Vec<u32> = (0..acc_n)
        .map(|i| {
            ctx.spv
                .result(Op::Phi, ctx.mat_c, &[init_accs[i], pre, acc_next[i], cont])
        })
        .collect();
    let cond = ctx.spv.result(Op::ULessThan, boolt, &[kt, ctx.args.k_eff]);
    ctx.spv.loop_merge(end, cont);
    ctx.spv.branch_cond(cond, body, end);

    ctx.set_block(body);
    let lds_a = ctx.lds_scratch();
    let a_lds_ptr = ctx
        .spv
        .result(Op::AccessChain, ctx.p_uvec2_wg, &[lds_a, c0]);
    let b_lds_ptr = ctx
        .spv
        .result(Op::AccessChain, ctx.p_uvec2_wg, &[lds_a, c_b_base]);

    let row_shift = ctx.spv.const_u32(row_u2.trailing_zeros());
    let col_mask = ctx.spv.const_u32(row_u2 - 1);

    for mi in 0..wm_sub {
        let c_mi = ctx.spv.const_u32(mi * 16);
        let m_sub = if mi == 0 {
            ctx.m0
        } else {
            ctx.spv.result(Op::IAdd, u32t, &[ctx.m0, c_mi])
        };
        // Load 16x16 A into lds_a[0..total_u2] (RowMajor: k contiguous).
        for s in 0..u2_per_lane {
            let cs = ctx.spv.const_u32(s * 32);
            let u2i = if s == 0 {
                ctx.lane
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[ctx.lane, cs])
            };
            let o = ctx
                .spv
                .result(Op::ShiftRightLogical, u32t, &[u2i, row_shift]);
            let ku = ctx.spv.result(Op::BitwiseAnd, u32t, &[u2i, col_mask]);
            let og = ctx.spv.result(Op::IAdd, u32t, &[m_sub, o]);
            let k_off = ctx.spv.result(Op::IMul, u32t, &[ku, c_elems_per_u2]);
            let kg = ctx.spv.result(Op::IAdd, u32t, &[kt, k_off]);
            ctx.stage_one_uvec2_safe(
                lds_a,
                u2i,
                ctx.args.a_addr,
                og,
                kg,
                ctx.args.m_a,
                ctx.args.k_eff,
                ctx.args.a_s0_bytes,
                ctx.args.a_s1_bytes,
                ctx.args.a_valid,
                !ctx.spec.transpose.0,
            );
        }
        ctx.spv.sg_barrier();
        let a_frag = ctx.spv.result(
            Op::CooperativeMatrixLoadKHR,
            ctx.mat_a,
            &[a_lds_ptr, c_row_major, c_row_u2],
        );

        for ni in 0..wn_sub {
            let c_ni = ctx.spv.const_u32(ni * 16);
            let n_sub = if ni == 0 {
                ctx.n0
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[ctx.n0, c_ni])
            };
            // Load 16x16 B into lds_a[64..64+total_u2] (ColumnMajor: k contiguous per n row).
            for s in 0..u2_per_lane {
                let cs = ctx.spv.const_u32(s * 32);
                let u2i = if s == 0 {
                    ctx.lane
                } else {
                    ctx.spv.result(Op::IAdd, u32t, &[ctx.lane, cs])
                };
                let o = ctx
                    .spv
                    .result(Op::ShiftRightLogical, u32t, &[u2i, row_shift]);
                let ku = ctx.spv.result(Op::BitwiseAnd, u32t, &[u2i, col_mask]);
                let og = ctx.spv.result(Op::IAdd, u32t, &[n_sub, o]);
                let k_off = ctx.spv.result(Op::IMul, u32t, &[ku, c_elems_per_u2]);
                let kg = ctx.spv.result(Op::IAdd, u32t, &[kt, k_off]);
                let dst = ctx.spv.result(Op::IAdd, u32t, &[c_b_base, u2i]);
                ctx.stage_one_uvec2_safe(
                    lds_a,
                    dst,
                    ctx.args.b_addr,
                    og,
                    kg,
                    ctx.args.n_b,
                    ctx.args.k_eff,
                    ctx.args.b_s0_bytes,
                    ctx.args.b_s1_bytes,
                    ctx.args.b_valid,
                    ctx.spec.transpose.1,
                );
            }
            ctx.spv.sg_barrier();
            let b_frag = ctx.spv.result(
                Op::CooperativeMatrixLoadKHR,
                ctx.mat_b,
                &[b_lds_ptr, c_col_major, c_row_u2],
            );
            let idx = (mi * wn_sub + ni) as usize;
            match ctx.spec.ty.mul_add_flags() {
                Some(flags) => ctx.spv.result_with_id(
                    Op::CooperativeMatrixMulAddKHR,
                    ctx.mat_c,
                    acc_next[idx],
                    &[a_frag, b_frag, acc_phis[idx], flags],
                ),
                None => ctx.spv.result_with_id(
                    Op::CooperativeMatrixMulAddKHR,
                    ctx.mat_c,
                    acc_next[idx],
                    &[a_frag, b_frag, acc_phis[idx]],
                ),
            }
            ctx.spv.sg_barrier();
        }
    }
    ctx.spv.branch(cont);

    ctx.set_block(cont);
    ctx.spv.result_with_id(Op::IAdd, u32t, kt_next, &[kt, c_16]);
    ctx.spv.branch(hdr);

    ctx.set_block(end);
    acc_phis
}
