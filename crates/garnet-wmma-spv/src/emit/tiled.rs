// SPDX-License-Identifier: LGPL-3.0-or-later
//! Tier B (2-stage double-buffered LDS with register-transposed B / 1 barrier per BK)
//! and Tier B-direct (double-buffered LDS for A + direct global `CoopLoad` for B).

use crate::emit::EmitCtx;
use crate::plan::{DirectStagePlan, TransposeStagePlan};
use crate::spirv::{
    Op, SpvBuilder, COOP_LAYOUT_COL_MAJOR, COOP_LAYOUT_ROW_MAJOR, MEM_ACCESS_ALIGNED,
};
use crate::tile::{LDS_ROW_UVEC2, WMMA_DIM};

/// Register-resident prefetched global data awaiting LDS store into the next double-buffer stage.
enum PrefetchRegs {
    /// Direct k-contiguous staging: `iters` `uvec4` values (each becomes 2x `ds_store_b64`).
    Direct { outer: u32, vals: Vec<u32> },
    /// Transposed staging: `iters` blocks of `blk_outer` pre-transposed `uvec2` values
    /// (each becomes `blk_outer` x `ds_store_b64`).
    Transposed {
        plan: TransposeStagePlan,
        blocks: Vec<Vec<u32>>,
    },
}

/// Emit SPIR-V 4x4 16-bit register transpose (`4 x uvec2` -> `4 x uvec2`).
fn emit_transpose_4x4_u16(spv: &mut SpvBuilder, rows: [u32; 4]) -> Vec<u32> {
    let u32t = spv.u32_ty;
    let uvec2t = spv.uvec2_ty;
    let c16 = spv.const_u32(16);
    let m_lo = spv.const_u32(0x0000_FFFF);
    let m_hi = spv.const_u32(0xFFFF_0000);

    let lo: [u32; 4] = rows.map(|r| spv.result(Op::CompositeExtract, u32t, &[r, 0]));
    let hi: [u32; 4] = rows.map(|r| spv.result(Op::CompositeExtract, u32t, &[r, 1]));

    let pack_even = |spv: &mut SpvBuilder, a: u32, b: u32| {
        let a_lo = spv.result(Op::BitwiseAnd, u32t, &[a, m_lo]);
        let b_sh = spv.result(Op::ShiftLeftLogical, u32t, &[b, c16]);
        spv.result(Op::BitwiseOr, u32t, &[a_lo, b_sh])
    };
    let pack_odd = |spv: &mut SpvBuilder, a: u32, b: u32| {
        let a_sh = spv.result(Op::ShiftRightLogical, u32t, &[a, c16]);
        let b_hi = spv.result(Op::BitwiseAnd, u32t, &[b, m_hi]);
        spv.result(Op::BitwiseOr, u32t, &[a_sh, b_hi])
    };

    let c0x = pack_even(spv, lo[0], lo[1]);
    let c0y = pack_even(spv, lo[2], lo[3]);
    let c1x = pack_odd(spv, lo[0], lo[1]);
    let c1y = pack_odd(spv, lo[2], lo[3]);
    let c2x = pack_even(spv, hi[0], hi[1]);
    let c2y = pack_even(spv, hi[2], hi[3]);
    let c3x = pack_odd(spv, hi[0], hi[1]);
    let c3y = pack_odd(spv, hi[2], hi[3]);

    vec![
        spv.result(Op::CompositeConstruct, uvec2t, &[c0x, c0y]),
        spv.result(Op::CompositeConstruct, uvec2t, &[c1x, c1y]),
        spv.result(Op::CompositeConstruct, uvec2t, &[c2x, c2y]),
        spv.result(Op::CompositeConstruct, uvec2t, &[c3x, c3y]),
    ]
}

/// Emit SPIR-V 4x4 8-bit register transpose (`4 x u32` -> `4 x u32`).
fn emit_transpose_4x4_u8(spv: &mut SpvBuilder, r: [u32; 4]) -> [u32; 4] {
    let u32t = spv.u32_ty;
    let c8 = spv.const_u32(8);
    let c16 = spv.const_u32(16);
    let m00ff = spv.const_u32(0x00FF_00FF);
    let mff00 = spv.const_u32(0xFF00_FF00);
    let mlo = spv.const_u32(0x0000_FFFF);
    let mhi = spv.const_u32(0xFFFF_0000);

    let stage1_even = |spv: &mut SpvBuilder, a: u32, b: u32| {
        let a_m = spv.result(Op::BitwiseAnd, u32t, &[a, m00ff]);
        let b_m = spv.result(Op::BitwiseAnd, u32t, &[b, m00ff]);
        let b_sh = spv.result(Op::ShiftLeftLogical, u32t, &[b_m, c8]);
        spv.result(Op::BitwiseOr, u32t, &[a_m, b_sh])
    };
    let stage1_odd = |spv: &mut SpvBuilder, a: u32, b: u32| {
        let a_sh = spv.result(Op::ShiftRightLogical, u32t, &[a, c8]);
        let a_m = spv.result(Op::BitwiseAnd, u32t, &[a_sh, m00ff]);
        let b_m = spv.result(Op::BitwiseAnd, u32t, &[b, mff00]);
        spv.result(Op::BitwiseOr, u32t, &[a_m, b_m])
    };

    let t0 = stage1_even(spv, r[0], r[1]);
    let t1 = stage1_odd(spv, r[0], r[1]);
    let t2 = stage1_even(spv, r[2], r[3]);
    let t3 = stage1_odd(spv, r[2], r[3]);

    let s2_lo = |spv: &mut SpvBuilder, a: u32, b: u32| {
        let a_lo = spv.result(Op::BitwiseAnd, u32t, &[a, mlo]);
        let b_sh = spv.result(Op::ShiftLeftLogical, u32t, &[b, c16]);
        spv.result(Op::BitwiseOr, u32t, &[a_lo, b_sh])
    };
    let s2_hi = |spv: &mut SpvBuilder, a: u32, b: u32| {
        let a_sh = spv.result(Op::ShiftRightLogical, u32t, &[a, c16]);
        let b_hi = spv.result(Op::BitwiseAnd, u32t, &[b, mhi]);
        spv.result(Op::BitwiseOr, u32t, &[a_sh, b_hi])
    };

    [
        s2_lo(spv, t0, t2),
        s2_lo(spv, t1, t3),
        s2_hi(spv, t0, t2),
        s2_hi(spv, t1, t3),
    ]
}

fn emit_transpose_8x4_u8(spv: &mut SpvBuilder, rows: [u32; 8]) -> Vec<u32> {
    let uvec2t = spv.uvec2_ty;
    let lo = emit_transpose_4x4_u8(spv, [rows[0], rows[1], rows[2], rows[3]]);
    let hi = emit_transpose_4x4_u8(spv, [rows[4], rows[5], rows[6], rows[7]]);
    (0..4)
        .map(|c| spv.result(Op::CompositeConstruct, uvec2t, &[lo[c], hi[c]]))
        .collect()
}

fn emit_transpose_8x8_u8(spv: &mut SpvBuilder, rows: [u32; 8]) -> Vec<u32> {
    let u32t = spv.u32_ty;
    let left_in: [u32; 8] = rows.map(|r| spv.result(Op::CompositeExtract, u32t, &[r, 0]));
    let right_in: [u32; 8] = rows.map(|r| spv.result(Op::CompositeExtract, u32t, &[r, 1]));
    let mut out = emit_transpose_8x4_u8(spv, left_in);
    out.extend(emit_transpose_8x4_u8(spv, right_in));
    out
}

/// Issue coalesced global loads into registers (and register-transpose when outer-contiguous)
/// for one full aligned `outer x BK` block at `kt`.
#[allow(clippy::too_many_arguments)]
fn prefetch_tile_global(
    ctx: &mut EmitCtx,
    base_addr: u32,
    s1_bytes: u32,
    outer_dim: u32,
    outer0: u32,
    kt: u32,
    k_contiguous: bool,
) -> PrefetchRegs {
    let eb = ctx.spec.ty.elem_bytes();
    let threads = ctx.spec.tile.threads();
    let u32t = ctx.spv.u32_ty;
    let u64t = ctx.spv.u64_ty;
    let boolt = ctx.spv.bool_ty;
    let uvec2t = ctx.spv.uvec2_ty;
    let uvec4t = ctx.spv.uvec4_ty;
    let eb_64 = ctx.spv.const_u64(u64::from(eb));

    if k_contiguous {
        let dp = DirectStagePlan::new(outer_dim, threads);
        let c_threads = ctx.spv.const_u32(threads);
        let c2 = ctx.spv.const_u32(2);
        let c3 = ctx.spv.const_u32(3);
        let c16_64 = ctx.spv.const_u64(16);
        let kt_64 = ctx.spv.result(Op::UConvert, u64t, &[kt]);
        let kt_bytes = ctx.spv.result(Op::IMul, u64t, &[kt_64, eb_64]);
        let base_kt = ctx.spv.result(Op::IAdd, u64t, &[base_addr, kt_bytes]);

        let mut vals = Vec::with_capacity(dp.iters as usize);
        for it in 0..dp.iters {
            let chunk = if it == 0 {
                ctx.tid
            } else {
                let c_it = ctx.spv.const_u32(it);
                let step = ctx.spv.result(Op::IMul, u32t, &[c_it, c_threads]);
                ctx.spv.result(Op::IAdd, u32t, &[ctx.tid, step])
            };
            let o_loc = ctx.spv.result(Op::ShiftRightLogical, u32t, &[chunk, c2]);
            let kc = ctx.spv.result(Op::BitwiseAnd, u32t, &[chunk, c3]);
            let og = ctx.spv.result(Op::IAdd, u32t, &[outer0, o_loc]);
            let og64 = ctx.spv.result(Op::UConvert, u64t, &[og]);
            let kc64 = ctx.spv.result(Op::UConvert, u64t, &[kc]);
            let row_off = ctx.spv.result(Op::IMul, u64t, &[og64, s1_bytes]);
            let col_off = ctx.spv.result(Op::IMul, u64t, &[kc64, c16_64]);
            let off = ctx.spv.result(Op::IAdd, u64t, &[row_off, col_off]);
            let addr = ctx.spv.result(Op::IAdd, u64t, &[base_kt, off]);
            let ptr = ctx.spv.result(Op::ConvertUToPtr, ctx.p_uvec4_g, &[addr]);
            let v = ctx
                .spv
                .result(Op::Load, uvec4t, &[ptr, MEM_ACCESS_ALIGNED, 16]);
            vals.push(v);
        }
        PrefetchRegs::Direct {
            outer: outer_dim,
            vals,
        }
    } else {
        let tp = TransposeStagePlan::new(outer_dim, eb, threads);
        let need_guard = tp.active_waves < ctx.spec.tile.simdgroups;
        let zero_u2 = ctx.spv.decl_result(Op::ConstantNull, uvec2t, &[]);

        let mut guard_info = None;
        if need_guard {
            let c_aw = ctx.spv.const_u32(tp.active_waves);
            let active = ctx.spv.result(Op::ULessThan, boolt, &[ctx.sg_id, c_aw]);
            let act_blk = ctx.spv.id();
            let mg_blk = ctx.spv.id();
            let pred_skip = ctx.cur_block;
            ctx.spv.selection_merge(mg_blk);
            ctx.spv.branch_cond(active, act_blk, mg_blk);
            ctx.set_block(act_blk);
            guard_info = Some((mg_blk, pred_skip));
        }

        let c_ob = ctx.spv.const_u32(tp.outer_blocks);
        let c_bo = ctx.spv.const_u32(tp.blk_outer);
        let c_bk_s = ctx.spv.const_u32(tp.blk_k);
        let mut raw_blocks: Vec<Vec<u32>> = Vec::with_capacity(tp.iters as usize);

        for it in 0..tp.iters {
            let blk = if it == 0 {
                ctx.tid
            } else {
                let c_off = ctx.spv.const_u32(it * threads);
                ctx.spv.result(Op::IAdd, u32t, &[ctx.tid, c_off])
            };
            let ob = ctx.spv.result(Op::UMod, u32t, &[blk, c_ob]);
            let kb = ctx.spv.result(Op::UDiv, u32t, &[blk, c_ob]);
            let o_loc = ctx.spv.result(Op::IMul, u32t, &[ob, c_bo]);
            let k_loc = ctx.spv.result(Op::IMul, u32t, &[kb, c_bk_s]);
            let og = ctx.spv.result(Op::IAdd, u32t, &[outer0, o_loc]);
            let kg = ctx.spv.result(Op::IAdd, u32t, &[kt, k_loc]);

            let tr_u2s = if eb == 2 {
                let mut rows = [0u32; 4];
                for r in 0..4u32 {
                    let cr = ctx.spv.const_u32(r);
                    let kr = if r == 0 {
                        kg
                    } else {
                        ctx.spv.result(Op::IAdd, u32t, &[kg, cr])
                    };
                    let addr = ctx.byte_addr(base_addr, kr, s1_bytes, og, eb_64);
                    let ptr = ctx.spv.result(Op::ConvertUToPtr, ctx.p_uvec2_g, &[addr]);
                    rows[r as usize] =
                        ctx.spv
                            .result(Op::Load, uvec2t, &[ptr, MEM_ACCESS_ALIGNED, 8]);
                }
                emit_transpose_4x4_u16(&mut ctx.spv, rows)
            } else if tp.blk_outer == 8 {
                let mut rows = [0u32; 8];
                for r in 0..8u32 {
                    let cr = ctx.spv.const_u32(r);
                    let kr = if r == 0 {
                        kg
                    } else {
                        ctx.spv.result(Op::IAdd, u32t, &[kg, cr])
                    };
                    let addr = ctx.byte_addr(base_addr, kr, s1_bytes, og, eb_64);
                    let ptr = ctx.spv.result(Op::ConvertUToPtr, ctx.p_uvec2_g, &[addr]);
                    rows[r as usize] =
                        ctx.spv
                            .result(Op::Load, uvec2t, &[ptr, MEM_ACCESS_ALIGNED, 8]);
                }
                emit_transpose_8x8_u8(&mut ctx.spv, rows)
            } else {
                let mut rows = [0u32; 8];
                for r in 0..8u32 {
                    let cr = ctx.spv.const_u32(r);
                    let kr = if r == 0 {
                        kg
                    } else {
                        ctx.spv.result(Op::IAdd, u32t, &[kg, cr])
                    };
                    let addr = ctx.byte_addr(base_addr, kr, s1_bytes, og, eb_64);
                    let ptr = ctx.spv.result(Op::ConvertUToPtr, ctx.p_u32_g, &[addr]);
                    rows[r as usize] =
                        ctx.spv
                            .result(Op::Load, u32t, &[ptr, MEM_ACCESS_ALIGNED, 4]);
                }
                emit_transpose_8x4_u8(&mut ctx.spv, rows)
            };
            raw_blocks.push(tr_u2s);
        }

        let blocks = if let Some((mg_blk, pred_skip)) = guard_info {
            let pred_act = ctx.cur_block;
            ctx.spv.branch(mg_blk);
            ctx.set_block(mg_blk);
            raw_blocks
                .into_iter()
                .map(|blk| {
                    blk.into_iter()
                        .map(|v| {
                            ctx.spv
                                .result(Op::Phi, uvec2t, &[v, pred_act, zero_u2, pred_skip])
                        })
                        .collect()
                })
                .collect()
        } else {
            raw_blocks
        };

        PrefetchRegs::Transposed { plan: tp, blocks }
    }
}

/// Write prefetched register data into `lds_var` at double-buffer `stage` (`0` or `1`)
/// using 64-bit `uvec2` stores (`ds_store_b64`).
fn store_prefetch_to_lds(ctx: &mut EmitCtx, lds_var: u32, stage: u32, regs: &PrefetchRegs) {
    let threads = ctx.spec.tile.threads();
    let u32t = ctx.spv.u32_ty;
    let boolt = ctx.spv.bool_ty;
    let uvec2t = ctx.spv.uvec2_ty;
    let c_stride = ctx.spv.const_u32(LDS_ROW_UVEC2);
    let c1 = ctx.spv.const_u32(1);
    let c2 = ctx.spv.const_u32(2);
    let c3 = ctx.spv.const_u32(3);

    match regs {
        PrefetchRegs::Direct { outer, vals } => {
            let c_stage_u2 = ctx.spv.const_u32(*outer * LDS_ROW_UVEC2);
            let stage_base = ctx.spv.result(Op::IMul, u32t, &[stage, c_stage_u2]);
            for (it, &v4) in vals.iter().enumerate() {
                let chunk = if it == 0 {
                    ctx.tid
                } else {
                    let c_off = ctx.spv.const_u32(it as u32 * threads);
                    ctx.spv.result(Op::IAdd, u32t, &[ctx.tid, c_off])
                };
                let o_loc = ctx.spv.result(Op::ShiftRightLogical, u32t, &[chunk, c2]);
                let kc = ctx.spv.result(Op::BitwiseAnd, u32t, &[chunk, c3]);
                let row_off = ctx.spv.result(Op::IMul, u32t, &[o_loc, c_stride]);
                let col_u2 = ctx.spv.result(Op::ShiftLeftLogical, u32t, &[kc, c1]);
                let r_plus_c = ctx.spv.result(Op::IAdd, u32t, &[row_off, col_u2]);
                let idx0 = ctx.spv.result(Op::IAdd, u32t, &[stage_base, r_plus_c]);
                let idx1 = ctx.spv.result(Op::IAdd, u32t, &[idx0, c1]);

                let w0 = ctx.spv.result(Op::CompositeExtract, u32t, &[v4, 0]);
                let w1 = ctx.spv.result(Op::CompositeExtract, u32t, &[v4, 1]);
                let w2 = ctx.spv.result(Op::CompositeExtract, u32t, &[v4, 2]);
                let w3 = ctx.spv.result(Op::CompositeExtract, u32t, &[v4, 3]);
                let lo = ctx.spv.result(Op::CompositeConstruct, uvec2t, &[w0, w1]);
                let hi = ctx.spv.result(Op::CompositeConstruct, uvec2t, &[w2, w3]);

                let p0 = ctx
                    .spv
                    .result(Op::AccessChain, ctx.p_uvec2_wg, &[lds_var, idx0]);
                let p1 = ctx
                    .spv
                    .result(Op::AccessChain, ctx.p_uvec2_wg, &[lds_var, idx1]);
                ctx.spv.emit(Op::Store, &[p0, lo]);
                ctx.spv.emit(Op::Store, &[p1, hi]);
            }
        }
        PrefetchRegs::Transposed { plan, blocks } => {
            let need_guard = plan.active_waves < ctx.spec.tile.simdgroups;
            let mut merge_after = None;
            if need_guard {
                let c_aw = ctx.spv.const_u32(plan.active_waves);
                let active = ctx.spv.result(Op::ULessThan, boolt, &[ctx.sg_id, c_aw]);
                let act_blk = ctx.spv.id();
                let mg_blk = ctx.spv.id();
                ctx.spv.selection_merge(mg_blk);
                ctx.spv.branch_cond(active, act_blk, mg_blk);
                ctx.set_block(act_blk);
                merge_after = Some(mg_blk);
            }

            let c_stage_u2 = ctx.spv.const_u32(plan.outer * LDS_ROW_UVEC2);
            let stage_base = ctx.spv.result(Op::IMul, u32t, &[stage, c_stage_u2]);
            let c_ob = ctx.spv.const_u32(plan.outer_blocks);
            let c_bo = ctx.spv.const_u32(plan.blk_outer);

            for (it, blk_u2s) in blocks.iter().enumerate() {
                let blk = if it == 0 {
                    ctx.tid
                } else {
                    let c_off = ctx.spv.const_u32(it as u32 * threads);
                    ctx.spv.result(Op::IAdd, u32t, &[ctx.tid, c_off])
                };
                let ob = ctx.spv.result(Op::UMod, u32t, &[blk, c_ob]);
                let kb = ctx.spv.result(Op::UDiv, u32t, &[blk, c_ob]);
                let o_loc = ctx.spv.result(Op::IMul, u32t, &[ob, c_bo]);
                // Each kb spans 1 uvec2 (4x u16 or 8x u8 = 8 bytes).
                let row0_off = ctx.spv.result(Op::IMul, u32t, &[o_loc, c_stride]);
                let base0 = ctx.spv.result(Op::IAdd, u32t, &[stage_base, row0_off]);
                let base_k = ctx.spv.result(Op::IAdd, u32t, &[base0, kb]);

                for (c, &u2_val) in blk_u2s.iter().enumerate() {
                    let idx = if c == 0 {
                        base_k
                    } else {
                        let c_off = ctx.spv.const_u32(c as u32 * LDS_ROW_UVEC2);
                        ctx.spv.result(Op::IAdd, u32t, &[base_k, c_off])
                    };
                    let ptr = ctx
                        .spv
                        .result(Op::AccessChain, ctx.p_uvec2_wg, &[lds_var, idx]);
                    ctx.spv.emit(Op::Store, &[ptr, u2_val]);
                }
            }

            if let Some(mg_blk) = merge_after {
                ctx.spv.branch(mg_blk);
                ctx.set_block(mg_blk);
            }
        }
    }
}

/// Bounds-checked scalar staging of one `outer x k_width` tile into `lds_var` at `base_u2`,
/// with row stride `row_stride_u2` (zero-filling any OOB element).
#[allow(clippy::too_many_arguments)]
fn stage_tile_safe_wg(
    ctx: &mut EmitCtx,
    lds_var: u32,
    base_u2: u32,
    row_stride_u2: u32,
    outer_dim: u32,
    k_width: u32,
    base_addr: u32,
    outer0: u32,
    kt: u32,
    outer_lim: u32,
    k_lim: u32,
    s0: u32,
    s1: u32,
    valid: u32,
    k_contiguous: bool,
) {
    let eb = ctx.spec.ty.elem_bytes();
    let threads = ctx.spec.tile.threads();
    let u32t = ctx.spv.u32_ty;
    let boolt = ctx.spv.bool_ty;

    let row_u2s = (k_width * eb) / 8; // 8 for BK, or 4/2 for 16-wide
    let total_u2s = outer_dim * row_u2s;
    let iters = total_u2s.div_ceil(threads);
    let c_row_u2s = ctx.spv.const_u32(row_u2s);
    let c_stride = ctx.spv.const_u32(row_stride_u2);
    let c_total = ctx.spv.const_u32(total_u2s);
    let c_epu2 = ctx.spv.const_u32(8 / eb);

    for it in 0..iters {
        let u2_idx = if it == 0 {
            ctx.tid
        } else {
            let c_off = ctx.spv.const_u32(it * threads);
            ctx.spv.result(Op::IAdd, u32t, &[ctx.tid, c_off])
        };
        let need_bound = (it + 1) * threads > total_u2s;
        let mut merge_after = None;
        if need_bound {
            let ok = ctx.spv.result(Op::ULessThan, boolt, &[u2_idx, c_total]);
            let act = ctx.spv.id();
            let mg = ctx.spv.id();
            ctx.spv.selection_merge(mg);
            ctx.spv.branch_cond(ok, act, mg);
            ctx.set_block(act);
            merge_after = Some(mg);
        }

        let o = ctx.spv.result(Op::UDiv, u32t, &[u2_idx, c_row_u2s]);
        let ku = ctx.spv.result(Op::UMod, u32t, &[u2_idx, c_row_u2s]);
        let og = ctx.spv.result(Op::IAdd, u32t, &[outer0, o]);
        let k_off = ctx.spv.result(Op::IMul, u32t, &[ku, c_epu2]);
        let kg = ctx.spv.result(Op::IAdd, u32t, &[kt, k_off]);

        let lds_row = ctx.spv.result(Op::IMul, u32t, &[o, c_stride]);
        let lds_rc = ctx.spv.result(Op::IAdd, u32t, &[lds_row, ku]);
        let dst = ctx.spv.result(Op::IAdd, u32t, &[base_u2, lds_rc]);

        ctx.stage_one_uvec2_safe(
            lds_var,
            dst,
            base_addr,
            og,
            kg,
            outer_lim,
            k_lim,
            s0,
            s1,
            valid,
            k_contiguous,
        );

        if let Some(mg) = merge_after {
            ctx.spv.branch(mg);
            ctx.set_block(mg);
        }
    }
}

/// Emit `BK/16` WMMA K-steps reading `lds_a[stage]` (RowMajor, stride 9 uvec2) and
/// `lds_b[stage]` (ColumnMajor, stride 9 uvec2) -> `ds_load_b64` only.
fn emit_compute_lds_ab(
    ctx: &mut EmitCtx,
    stage: u32,
    accs: &[u32],
    out_ids: Option<&[u32]>,
) -> Vec<u32> {
    let eb = ctx.spec.ty.elem_bytes();
    let bk_steps = ctx.spec.tile.bk_steps(eb);
    let wm_sub = ctx.spec.tile.wm_sub();
    let wn_sub = ctx.spec.tile.wn_sub();
    let lds_b = ctx.lds_b.expect("Tier B requires lds_b");

    let u32t = ctx.spv.u32_ty;
    let c_stride = ctx.spv.const_u32(LDS_ROW_UVEC2);
    let c_row_major = ctx.spv.const_u32(COOP_LAYOUT_ROW_MAJOR);
    let c_col_major = ctx.spv.const_u32(COOP_LAYOUT_COL_MAJOR);
    let c_a_stage = ctx.spv.const_u32(ctx.spec.tile.bm * LDS_ROW_UVEC2);
    let c_b_stage = ctx.spv.const_u32(ctx.spec.tile.bn * LDS_ROW_UVEC2);

    let a_stage_base = ctx.spv.result(Op::IMul, u32t, &[stage, c_a_stage]);
    let b_stage_base = ctx.spv.result(Op::IMul, u32t, &[stage, c_b_stage]);
    let a_wave_row = ctx.spv.result(Op::IMul, u32t, &[ctx.wave_m_off, c_stride]);
    let b_wave_row = ctx.spv.result(Op::IMul, u32t, &[ctx.wave_n_off, c_stride]);
    let a_wave_base = ctx.spv.result(Op::IAdd, u32t, &[a_stage_base, a_wave_row]);
    let b_wave_base = ctx.spv.result(Op::IAdd, u32t, &[b_stage_base, b_wave_row]);

    let mut cur = accs.to_vec();
    let k_step_u2 = (WMMA_DIM * eb) / 8; // 4 for 16-bit, 2 for 8-bit

    for kk in 0..bk_steps {
        let k_u2 = ctx.spv.const_u32(kk * k_step_u2);
        let mut a_frags = Vec::with_capacity(wm_sub as usize);
        for mi in 0..wm_sub {
            let off = ctx.spv.const_u32(mi * WMMA_DIM * LDS_ROW_UVEC2);
            let row_base = if mi == 0 {
                a_wave_base
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[a_wave_base, off])
            };
            let idx = if kk == 0 {
                row_base
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[row_base, k_u2])
            };
            let ptr = ctx
                .spv
                .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_a, idx]);
            let frag = ctx.spv.result(
                Op::CooperativeMatrixLoadKHR,
                ctx.mat_a,
                &[ptr, c_row_major, c_stride],
            );
            a_frags.push(frag);
        }

        let mut b_frags = Vec::with_capacity(wn_sub as usize);
        for ni in 0..wn_sub {
            let off = ctx.spv.const_u32(ni * WMMA_DIM * LDS_ROW_UVEC2);
            let row_base = if ni == 0 {
                b_wave_base
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[b_wave_base, off])
            };
            let idx = if kk == 0 {
                row_base
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[row_base, k_u2])
            };
            let ptr = ctx
                .spv
                .result(Op::AccessChain, ctx.p_uvec2_wg, &[lds_b, idx]);
            let frag = ctx.spv.result(
                Op::CooperativeMatrixLoadKHR,
                ctx.mat_b,
                &[ptr, c_col_major, c_stride],
            );
            b_frags.push(frag);
        }

        let last_kk = kk + 1 == bk_steps;
        for mi in 0..wm_sub {
            for ni in 0..wn_sub {
                let idx = (mi * wn_sub + ni) as usize;
                let next_val = if last_kk {
                    if let Some(ids) = out_ids {
                        let id = ids[idx];
                        match ctx.spec.ty.mul_add_flags() {
                            Some(flags) => ctx.spv.result_with_id(
                                Op::CooperativeMatrixMulAddKHR,
                                ctx.mat_c,
                                id,
                                &[a_frags[mi as usize], b_frags[ni as usize], cur[idx], flags],
                            ),
                            None => ctx.spv.result_with_id(
                                Op::CooperativeMatrixMulAddKHR,
                                ctx.mat_c,
                                id,
                                &[a_frags[mi as usize], b_frags[ni as usize], cur[idx]],
                            ),
                        }
                        id
                    } else {
                        ctx.emit_mul_add(a_frags[mi as usize], b_frags[ni as usize], cur[idx])
                    }
                } else {
                    ctx.emit_mul_add(a_frags[mi as usize], b_frags[ni as usize], cur[idx])
                };
                cur[idx] = next_val;
            }
        }
    }
    cur
}

/// Emit `BK/16` WMMA K-steps for Tier B-direct: A from `lds_a[stage]` (`ds_load_b64`),
/// B straight from global BDA via `CoopLoad` (`global_load_tr_b128` / `_b64`).
fn emit_compute_lds_a_global_b(
    ctx: &mut EmitCtx,
    stage: u32,
    kt: u32,
    accs: &[u32],
    out_ids: Option<&[u32]>,
) -> Vec<u32> {
    let eb = ctx.spec.ty.elem_bytes();
    let bk_steps = ctx.spec.tile.bk_steps(eb);
    let wm_sub = ctx.spec.tile.wm_sub();
    let wn_sub = ctx.spec.tile.wn_sub();

    let u32t = ctx.spv.u32_ty;
    let c_stride = ctx.spv.const_u32(LDS_ROW_UVEC2);
    let c_row_major = ctx.spv.const_u32(COOP_LAYOUT_ROW_MAJOR);
    let c_col_major = ctx.spv.const_u32(COOP_LAYOUT_COL_MAJOR);
    let b_layout = if ctx.spec.transpose.1 {
        c_col_major
    } else {
        c_row_major
    };
    let c_a_stage = ctx.spv.const_u32(ctx.spec.tile.bm * LDS_ROW_UVEC2);
    let a_stage_base = ctx.spv.result(Op::IMul, u32t, &[stage, c_a_stage]);
    let a_wave_row = ctx.spv.result(Op::IMul, u32t, &[ctx.wave_m_off, c_stride]);
    let a_wave_base = ctx.spv.result(Op::IAdd, u32t, &[a_stage_base, a_wave_row]);
    let b_wave_n0 = ctx.spv.result(Op::IAdd, u32t, &[ctx.n0, ctx.wave_n_off]);

    let mut cur = accs.to_vec();
    let k_step_u2 = (WMMA_DIM * eb) / 8;

    for kk in 0..bk_steps {
        let k_u2 = ctx.spv.const_u32(kk * k_step_u2);
        let c_kk = ctx.spv.const_u32(kk * 16);
        let bk_cur = if kk == 0 {
            kt
        } else {
            ctx.spv.result(Op::IAdd, u32t, &[kt, c_kk])
        };

        let mut a_frags = Vec::with_capacity(wm_sub as usize);
        for mi in 0..wm_sub {
            let off = ctx.spv.const_u32(mi * WMMA_DIM * LDS_ROW_UVEC2);
            let row_base = if mi == 0 {
                a_wave_base
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[a_wave_base, off])
            };
            let idx = if kk == 0 {
                row_base
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[row_base, k_u2])
            };
            let ptr = ctx
                .spv
                .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_a, idx]);
            let frag = ctx.spv.result(
                Op::CooperativeMatrixLoadKHR,
                ctx.mat_a,
                &[ptr, c_row_major, c_stride],
            );
            a_frags.push(frag);
        }

        let mut b_frags = Vec::with_capacity(wn_sub as usize);
        for ni in 0..wn_sub {
            let c_ni = ctx.spv.const_u32(ni * 16);
            let bn = if ni == 0 {
                b_wave_n0
            } else {
                ctx.spv.result(Op::IAdd, u32t, &[b_wave_n0, c_ni])
            };
            let (row, col) = if ctx.spec.transpose.1 {
                (bn, bk_cur)
            } else {
                (bk_cur, bn)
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

        let last_kk = kk + 1 == bk_steps;
        for mi in 0..wm_sub {
            for ni in 0..wn_sub {
                let idx = (mi * wn_sub + ni) as usize;
                let next_val = if last_kk {
                    if let Some(ids) = out_ids {
                        let id = ids[idx];
                        match ctx.spec.ty.mul_add_flags() {
                            Some(flags) => ctx.spv.result_with_id(
                                Op::CooperativeMatrixMulAddKHR,
                                ctx.mat_c,
                                id,
                                &[a_frags[mi as usize], b_frags[ni as usize], cur[idx], flags],
                            ),
                            None => ctx.spv.result_with_id(
                                Op::CooperativeMatrixMulAddKHR,
                                ctx.mat_c,
                                id,
                                &[a_frags[mi as usize], b_frags[ni as usize], cur[idx]],
                            ),
                        }
                        id
                    } else {
                        ctx.emit_mul_add(a_frags[mi as usize], b_frags[ni as usize], cur[idx])
                    }
                } else {
                    ctx.emit_mul_add(a_frags[mi as usize], b_frags[ni as usize], cur[idx])
                };
                cur[idx] = next_val;
            }
        }
    }
    cur
}

/// Emit Tier B: 2-stage double-buffered LDS with 1 barrier per BK in the hot loop,
/// plus K-tail and edge/unaligned scalar-safe fallback.
pub(crate) fn emit_tier_b(ctx: &mut EmitCtx, interior: u32, init_accs: &[u32]) -> Vec<u32> {
    let acc_n = init_accs.len();
    let u32t = ctx.spv.u32_ty;
    let boolt = ctx.spv.bool_ty;
    let eb = ctx.spec.ty.elem_bytes();
    let bk = ctx.spec.tile.bk(eb);
    let lds_b = ctx.lds_b.expect("Tier B requires lds_b");

    let c0 = ctx.spv.const_u32(0);
    let c1 = ctx.spv.const_u32(1);
    let c_bk = ctx.spv.const_u32(bk);

    let int_blk = ctx.spv.id();
    let edge_blk = ctx.spv.id();
    let tier_merge = ctx.spv.id();
    ctx.spv.selection_merge(tier_merge);
    ctx.spv.branch_cond(interior, int_blk, edge_blk);

    // ---- Interior fast path ----
    ctx.set_block(int_blk);
    let n_full = ctx.spv.result(Op::UDiv, u32t, &[ctx.args.k_eff, c_bk]);
    let k_full = ctx.spv.result(Op::IMul, u32t, &[n_full, c_bk]);
    let has_full = ctx.spv.result(Op::ULessThan, boolt, &[c0, n_full]);

    let full_blk = ctx.spv.id();
    let after_full = ctx.spv.id();
    let pred_no_full = ctx.cur_block;
    ctx.spv.selection_merge(after_full);
    ctx.spv.branch_cond(has_full, full_blk, after_full);

    ctx.set_block(full_blk);
    // Prologue: stage block 0 into lds[0], then 1 workgroup barrier.
    let pro_a = prefetch_tile_global(
        ctx,
        ctx.args.a_addr,
        ctx.args.a_s1_bytes,
        ctx.spec.tile.bm,
        ctx.m0,
        c0,
        !ctx.spec.transpose.0,
    );
    let pro_b = prefetch_tile_global(
        ctx,
        ctx.args.b_addr,
        ctx.args.b_s1_bytes,
        ctx.spec.tile.bn,
        ctx.n0,
        c0,
        ctx.spec.transpose.1,
    );
    store_prefetch_to_lds(ctx, ctx.lds_a, c0, &pro_a);
    store_prefetch_to_lds(ctx, lds_b, c0, &pro_b);
    ctx.spv.wg_barrier();

    // Hot loop: iter in 0 .. (n_full - 1). Zero branches inside; strictly 1 barrier per BK.
    let n_pipe = ctx.spv.result(Op::ISub, u32t, &[n_full, c1]);
    let pre_hdr = ctx.cur_block;
    let loop_hdr = ctx.spv.id();
    let loop_body = ctx.spv.id();
    let loop_cont = ctx.spv.id();
    let loop_end = ctx.spv.id();
    ctx.spv.branch(loop_hdr);

    ctx.set_block(loop_hdr);
    let iter_next = ctx.spv.id();
    let stage_next = ctx.spv.id();
    let iter = ctx
        .spv
        .result(Op::Phi, u32t, &[c0, pre_hdr, iter_next, loop_cont]);
    let stage_cur = ctx
        .spv
        .result(Op::Phi, u32t, &[c0, pre_hdr, stage_next, loop_cont]);
    let acc_next: Vec<u32> = (0..acc_n).map(|_| ctx.spv.id()).collect();
    let acc_phis: Vec<u32> = (0..acc_n)
        .map(|i| {
            ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[init_accs[i], pre_hdr, acc_next[i], loop_cont],
            )
        })
        .collect();
    let more = ctx.spv.result(Op::ULessThan, boolt, &[iter, n_pipe]);
    ctx.spv.loop_merge(loop_end, loop_cont);
    ctx.spv.branch_cond(more, loop_body, loop_end);

    ctx.set_block(loop_body);
    let next_iter_val = ctx.spv.result(Op::IAdd, u32t, &[iter, c1]);
    let kt_next = ctx.spv.result(Op::IMul, u32t, &[next_iter_val, c_bk]);
    // 1) Prefetch iter+1 from global into VGPRs while lds[cur] is ready.
    let reg_a = prefetch_tile_global(
        ctx,
        ctx.args.a_addr,
        ctx.args.a_s1_bytes,
        ctx.spec.tile.bm,
        ctx.m0,
        kt_next,
        !ctx.spec.transpose.0,
    );
    let reg_b = prefetch_tile_global(
        ctx,
        ctx.args.b_addr,
        ctx.args.b_s1_bytes,
        ctx.spec.tile.bn,
        ctx.n0,
        kt_next,
        ctx.spec.transpose.1,
    );
    // 2) Compute WMMA on lds[cur] overlapping global load latency.
    let _ = emit_compute_lds_ab(ctx, stage_cur, &acc_phis, Some(&acc_next));
    // 3) Store prefetched regs into lds[nxt], then single barrier.
    ctx.spv
        .result_with_id(Op::BitwiseXor, u32t, stage_next, &[stage_cur, c1]);
    store_prefetch_to_lds(ctx, ctx.lds_a, stage_next, &reg_a);
    store_prefetch_to_lds(ctx, lds_b, stage_next, &reg_b);
    ctx.spv.wg_barrier();
    ctx.spv.branch(loop_cont);

    ctx.set_block(loop_cont);
    ctx.spv
        .result_with_id(Op::IAdd, u32t, iter_next, &[iter, c1]);
    ctx.spv.branch(loop_hdr);

    // Final full block (already resident in lds[stage_cur]).
    ctx.set_block(loop_end);
    let full_done_accs = emit_compute_lds_ab(ctx, stage_cur, &acc_phis, None);
    let pred_full_done = ctx.cur_block;
    ctx.spv.branch(after_full);

    ctx.set_block(after_full);
    let after_full_accs: Vec<u32> = (0..acc_n)
        .map(|i| {
            ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[
                    full_done_accs[i],
                    pred_full_done,
                    init_accs[i],
                    pred_no_full,
                ],
            )
        })
        .collect();

    // K-tail after full blocks (k_full < k_eff).
    let has_tail = ctx
        .spv
        .result(Op::ULessThan, boolt, &[k_full, ctx.args.k_eff]);
    let tail_blk = ctx.spv.id();
    let tail_merge = ctx.spv.id();
    let pred_no_tail = ctx.cur_block;
    ctx.spv.selection_merge(tail_merge);
    ctx.spv.branch_cond(has_tail, tail_blk, tail_merge);

    ctx.set_block(tail_blk);
    ctx.spv.wg_barrier(); // finish any reads of lds[stage_cur] before overwriting stage 0
    stage_tile_safe_wg(
        ctx,
        ctx.lds_a,
        c0,
        LDS_ROW_UVEC2,
        ctx.spec.tile.bm,
        bk,
        ctx.args.a_addr,
        ctx.m0,
        k_full,
        ctx.args.m_a,
        ctx.args.k_eff,
        ctx.args.a_s0_bytes,
        ctx.args.a_s1_bytes,
        ctx.args.a_valid,
        !ctx.spec.transpose.0,
    );
    stage_tile_safe_wg(
        ctx,
        lds_b,
        c0,
        LDS_ROW_UVEC2,
        ctx.spec.tile.bn,
        bk,
        ctx.args.b_addr,
        ctx.n0,
        k_full,
        ctx.args.n_b,
        ctx.args.k_eff,
        ctx.args.b_s0_bytes,
        ctx.args.b_s1_bytes,
        ctx.args.b_valid,
        ctx.spec.transpose.1,
    );
    ctx.spv.wg_barrier();
    let tail_accs = emit_compute_lds_ab(ctx, c0, &after_full_accs, None);
    let pred_tail = ctx.cur_block;
    ctx.spv.branch(tail_merge);

    ctx.set_block(tail_merge);
    let int_out: Vec<u32> = (0..acc_n)
        .map(|i| {
            ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[tail_accs[i], pred_tail, after_full_accs[i], pred_no_tail],
            )
        })
        .collect();
    let pred_int = ctx.cur_block;
    ctx.spv.branch(tier_merge);

    // ---- Edge / unaligned path: bounds-checked scalar staging into stage 0 per BK ----
    ctx.set_block(edge_blk);
    let pre_edge = ctx.cur_block;
    let ehdr = ctx.spv.id();
    let ebody = ctx.spv.id();
    let econt = ctx.spv.id();
    let eend = ctx.spv.id();
    ctx.spv.branch(ehdr);

    ctx.set_block(ehdr);
    let ekt_next = ctx.spv.id();
    let ekt = ctx
        .spv
        .result(Op::Phi, u32t, &[c0, pre_edge, ekt_next, econt]);
    let eacc_next: Vec<u32> = (0..acc_n).map(|_| ctx.spv.id()).collect();
    let eacc_phis: Vec<u32> = (0..acc_n)
        .map(|i| {
            ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[init_accs[i], pre_edge, eacc_next[i], econt],
            )
        })
        .collect();
    let econd = ctx.spv.result(Op::ULessThan, boolt, &[ekt, ctx.args.k_eff]);
    ctx.spv.loop_merge(eend, econt);
    ctx.spv.branch_cond(econd, ebody, eend);

    ctx.set_block(ebody);
    stage_tile_safe_wg(
        ctx,
        ctx.lds_a,
        c0,
        LDS_ROW_UVEC2,
        ctx.spec.tile.bm,
        bk,
        ctx.args.a_addr,
        ctx.m0,
        ekt,
        ctx.args.m_a,
        ctx.args.k_eff,
        ctx.args.a_s0_bytes,
        ctx.args.a_s1_bytes,
        ctx.args.a_valid,
        !ctx.spec.transpose.0,
    );
    stage_tile_safe_wg(
        ctx,
        lds_b,
        c0,
        LDS_ROW_UVEC2,
        ctx.spec.tile.bn,
        bk,
        ctx.args.b_addr,
        ctx.n0,
        ekt,
        ctx.args.n_b,
        ctx.args.k_eff,
        ctx.args.b_s0_bytes,
        ctx.args.b_s1_bytes,
        ctx.args.b_valid,
        ctx.spec.transpose.1,
    );
    ctx.spv.wg_barrier();
    let _ = emit_compute_lds_ab(ctx, c0, &eacc_phis, Some(&eacc_next));
    ctx.spv.wg_barrier();
    ctx.spv.branch(econt);

    ctx.set_block(econt);
    ctx.spv
        .result_with_id(Op::IAdd, u32t, ekt_next, &[ekt, c_bk]);
    ctx.spv.branch(ehdr);

    ctx.set_block(eend);
    let pred_edge = ctx.cur_block;
    ctx.spv.branch(tier_merge);

    ctx.set_block(tier_merge);
    (0..acc_n)
        .map(|i| {
            ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[int_out[i], pred_int, eacc_phis[i], pred_edge],
            )
        })
        .collect()
}

/// Emit Tier B-direct: double-buffered LDS for A only, direct global `CoopLoad` for B on interior
/// tiles, and single-buffered 16-wide A+B inside `lds_a` for K-tail and edge/unaligned tiles.
pub(crate) fn emit_tier_b_direct(ctx: &mut EmitCtx, interior: u32, init_accs: &[u32]) -> Vec<u32> {
    let acc_n = init_accs.len();
    let u32t = ctx.spv.u32_ty;
    let boolt = ctx.spv.bool_ty;
    let eb = ctx.spec.ty.elem_bytes();
    let bk = ctx.spec.tile.bk(eb);

    let c0 = ctx.spv.const_u32(0);
    let c1 = ctx.spv.const_u32(1);
    let c_bk = ctx.spv.const_u32(bk);

    let int_blk = ctx.spv.id();
    let edge_blk = ctx.spv.id();
    let tier_merge = ctx.spv.id();
    ctx.spv.selection_merge(tier_merge);
    ctx.spv.branch_cond(interior, int_blk, edge_blk);

    // ---- Interior fast path: double-buffered A in LDS + direct global B ----
    ctx.set_block(int_blk);
    let n_full = ctx.spv.result(Op::UDiv, u32t, &[ctx.args.k_eff, c_bk]);
    let k_full = ctx.spv.result(Op::IMul, u32t, &[n_full, c_bk]);
    let has_full = ctx.spv.result(Op::ULessThan, boolt, &[c0, n_full]);

    let full_blk = ctx.spv.id();
    let after_full = ctx.spv.id();
    let pred_no_full = ctx.cur_block;
    ctx.spv.selection_merge(after_full);
    ctx.spv.branch_cond(has_full, full_blk, after_full);

    ctx.set_block(full_blk);
    let pro_a = prefetch_tile_global(
        ctx,
        ctx.args.a_addr,
        ctx.args.a_s1_bytes,
        ctx.spec.tile.bm,
        ctx.m0,
        c0,
        !ctx.spec.transpose.0,
    );
    store_prefetch_to_lds(ctx, ctx.lds_a, c0, &pro_a);
    ctx.spv.wg_barrier();

    let n_pipe = ctx.spv.result(Op::ISub, u32t, &[n_full, c1]);
    let pre_hdr = ctx.cur_block;
    let loop_hdr = ctx.spv.id();
    let loop_body = ctx.spv.id();
    let loop_cont = ctx.spv.id();
    let loop_end = ctx.spv.id();
    ctx.spv.branch(loop_hdr);

    ctx.set_block(loop_hdr);
    let iter_next = ctx.spv.id();
    let stage_next = ctx.spv.id();
    let iter = ctx
        .spv
        .result(Op::Phi, u32t, &[c0, pre_hdr, iter_next, loop_cont]);
    let stage_cur = ctx
        .spv
        .result(Op::Phi, u32t, &[c0, pre_hdr, stage_next, loop_cont]);
    let acc_next: Vec<u32> = (0..acc_n).map(|_| ctx.spv.id()).collect();
    let acc_phis: Vec<u32> = (0..acc_n)
        .map(|i| {
            ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[init_accs[i], pre_hdr, acc_next[i], loop_cont],
            )
        })
        .collect();
    let more = ctx.spv.result(Op::ULessThan, boolt, &[iter, n_pipe]);
    ctx.spv.loop_merge(loop_end, loop_cont);
    ctx.spv.branch_cond(more, loop_body, loop_end);

    ctx.set_block(loop_body);
    let kt_cur = ctx.spv.result(Op::IMul, u32t, &[iter, c_bk]);
    let next_iter_val = ctx.spv.result(Op::IAdd, u32t, &[iter, c1]);
    let kt_next = ctx.spv.result(Op::IMul, u32t, &[next_iter_val, c_bk]);

    let reg_a = prefetch_tile_global(
        ctx,
        ctx.args.a_addr,
        ctx.args.a_s1_bytes,
        ctx.spec.tile.bm,
        ctx.m0,
        kt_next,
        !ctx.spec.transpose.0,
    );
    let _ = emit_compute_lds_a_global_b(ctx, stage_cur, kt_cur, &acc_phis, Some(&acc_next));
    ctx.spv
        .result_with_id(Op::BitwiseXor, u32t, stage_next, &[stage_cur, c1]);
    store_prefetch_to_lds(ctx, ctx.lds_a, stage_next, &reg_a);
    ctx.spv.wg_barrier();
    ctx.spv.branch(loop_cont);

    ctx.set_block(loop_cont);
    ctx.spv
        .result_with_id(Op::IAdd, u32t, iter_next, &[iter, c1]);
    ctx.spv.branch(loop_hdr);

    // Final full block at kt = n_pipe * BK
    ctx.set_block(loop_end);
    let kt_last = ctx.spv.result(Op::IMul, u32t, &[n_pipe, c_bk]);
    let full_done_accs = emit_compute_lds_a_global_b(ctx, stage_cur, kt_last, &acc_phis, None);
    let pred_full_done = ctx.cur_block;
    ctx.spv.branch(after_full);

    ctx.set_block(after_full);
    let after_full_accs: Vec<u32> = (0..acc_n)
        .map(|i| {
            ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[
                    full_done_accs[i],
                    pred_full_done,
                    init_accs[i],
                    pred_no_full,
                ],
            )
        })
        .collect();

    // K-tail via single-buffered 16-wide A+B inside lds_a.
    let has_tail = ctx
        .spv
        .result(Op::ULessThan, boolt, &[k_full, ctx.args.k_eff]);
    let tail_blk = ctx.spv.id();
    let tail_merge = ctx.spv.id();
    let pred_no_tail = ctx.cur_block;
    ctx.spv.selection_merge(tail_merge);
    ctx.spv.branch_cond(has_tail, tail_blk, tail_merge);

    ctx.set_block(tail_blk);
    ctx.spv.wg_barrier();
    let tail_accs = emit_b_direct_safe_loop(ctx, k_full, &after_full_accs);
    let pred_tail = ctx.cur_block;
    ctx.spv.branch(tail_merge);

    ctx.set_block(tail_merge);
    let int_out: Vec<u32> = (0..acc_n)
        .map(|i| {
            ctx.spv.result(
                Op::Phi,
                ctx.mat_c,
                &[tail_accs[i], pred_tail, after_full_accs[i], pred_no_tail],
            )
        })
        .collect();
    let pred_int = ctx.cur_block;
    ctx.spv.branch(tier_merge);

    // ---- Edge / unaligned path ----
    ctx.set_block(edge_blk);
    let edge_out = emit_b_direct_safe_loop(ctx, c0, init_accs);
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

/// Safe single-buffered 16-wide K-loop staging both A and B inside `lds_a` (zero extra LDS).
fn emit_b_direct_safe_loop(ctx: &mut EmitCtx, k_start: u32, init_accs: &[u32]) -> Vec<u32> {
    let acc_n = init_accs.len();
    let eb = ctx.spec.ty.elem_bytes();
    let wm_sub = ctx.spec.tile.wm_sub();
    let wn_sub = ctx.spec.tile.wn_sub();
    let u32t = ctx.spv.u32_ty;
    let boolt = ctx.spv.bool_ty;

    let row_u2 = (WMMA_DIM * eb) / 8;
    let b_base_u2 = ctx.spec.tile.bm * row_u2;
    let c0 = ctx.spv.const_u32(0);
    let c_16 = ctx.spv.const_u32(WMMA_DIM);
    let c_row_u2 = ctx.spv.const_u32(row_u2);
    let c_b_base = ctx.spv.const_u32(b_base_u2);
    let c_row_major = ctx.spv.const_u32(COOP_LAYOUT_ROW_MAJOR);
    let c_col_major = ctx.spv.const_u32(COOP_LAYOUT_COL_MAJOR);

    let a_wave_base = ctx.spv.result(Op::IMul, u32t, &[ctx.wave_m_off, c_row_u2]);
    let b_wave_off = ctx.spv.result(Op::IMul, u32t, &[ctx.wave_n_off, c_row_u2]);
    let b_wave_base = ctx.spv.result(Op::IAdd, u32t, &[c_b_base, b_wave_off]);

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
    stage_tile_safe_wg(
        ctx,
        ctx.lds_a,
        c0,
        row_u2,
        ctx.spec.tile.bm,
        WMMA_DIM,
        ctx.args.a_addr,
        ctx.m0,
        kt,
        ctx.args.m_a,
        ctx.args.k_eff,
        ctx.args.a_s0_bytes,
        ctx.args.a_s1_bytes,
        ctx.args.a_valid,
        !ctx.spec.transpose.0,
    );
    stage_tile_safe_wg(
        ctx,
        ctx.lds_a,
        c_b_base,
        row_u2,
        ctx.spec.tile.bn,
        WMMA_DIM,
        ctx.args.b_addr,
        ctx.n0,
        kt,
        ctx.args.n_b,
        ctx.args.k_eff,
        ctx.args.b_s0_bytes,
        ctx.args.b_s1_bytes,
        ctx.args.b_valid,
        ctx.spec.transpose.1,
    );
    ctx.spv.wg_barrier();

    let mut a_frags = Vec::with_capacity(wm_sub as usize);
    for mi in 0..wm_sub {
        let off = ctx.spv.const_u32(mi * WMMA_DIM * row_u2);
        let idx = if mi == 0 {
            a_wave_base
        } else {
            ctx.spv.result(Op::IAdd, u32t, &[a_wave_base, off])
        };
        let ptr = ctx
            .spv
            .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_a, idx]);
        a_frags.push(ctx.spv.result(
            Op::CooperativeMatrixLoadKHR,
            ctx.mat_a,
            &[ptr, c_row_major, c_row_u2],
        ));
    }
    let mut b_frags = Vec::with_capacity(wn_sub as usize);
    for ni in 0..wn_sub {
        let off = ctx.spv.const_u32(ni * WMMA_DIM * row_u2);
        let idx = if ni == 0 {
            b_wave_base
        } else {
            ctx.spv.result(Op::IAdd, u32t, &[b_wave_base, off])
        };
        let ptr = ctx
            .spv
            .result(Op::AccessChain, ctx.p_uvec2_wg, &[ctx.lds_a, idx]);
        b_frags.push(ctx.spv.result(
            Op::CooperativeMatrixLoadKHR,
            ctx.mat_b,
            &[ptr, c_col_major, c_row_u2],
        ));
    }
    for mi in 0..wm_sub {
        for ni in 0..wn_sub {
            let idx = (mi * wn_sub + ni) as usize;
            match ctx.spec.ty.mul_add_flags() {
                Some(flags) => ctx.spv.result_with_id(
                    Op::CooperativeMatrixMulAddKHR,
                    ctx.mat_c,
                    acc_next[idx],
                    &[
                        a_frags[mi as usize],
                        b_frags[ni as usize],
                        acc_phis[idx],
                        flags,
                    ],
                ),
                None => ctx.spv.result_with_id(
                    Op::CooperativeMatrixMulAddKHR,
                    ctx.mat_c,
                    acc_next[idx],
                    &[a_frags[mi as usize], b_frags[ni as usize], acc_phis[idx]],
                ),
            }
        }
    }
    ctx.spv.wg_barrier();
    ctx.spv.branch(cont);

    ctx.set_block(cont);
    ctx.spv.result_with_id(Op::IAdd, u32t, kt_next, &[kt, c_16]);
    ctx.spv.branch(hdr);

    ctx.set_block(end);
    acc_phis
}
