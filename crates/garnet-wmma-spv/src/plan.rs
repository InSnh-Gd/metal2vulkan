// SPDX-License-Identifier: LGPL-3.0-or-later
//! Pure index arithmetic shared by the SPIR-V emitter and the CPU verification oracle.

use crate::tile::{TileCfg, BK_PAYLOAD_BYTES, LDS_ROW_UVEC2, SUBGROUP_SIZE};

/// Workgroup dispatch dimensions: `x = ceil(N / tile_n)`, `y = ceil(M / tile_m)`, `z = 1`.
pub const fn dispatch_dims(m: u32, n: u32, tile: TileCfg) -> [u32; 3] {
    let npn = if n == 0 { 0 } else { n.div_ceil(tile.bn) };
    let npm = if m == 0 { 0 } else { m.div_ceil(tile.bm) };
    [npn, npm, 1]
}

/// Map workgroup ID `(wg_x, wg_y)` to tile indices `(pm, pn)`.
///
/// Without swizzle (`group_m <= 1`): `pm = wg_y`, `pn = wg_x`.
/// With swizzle (`group_m >= 2`): Triton-style M-fastest within groups of `group_m` rows.
/// Caller must guarantee `wg_x < npn && wg_y < npm`.
pub const fn swizzle_tile(wg_x: u32, wg_y: u32, npm: u32, npn: u32, group_m: u32) -> (u32, u32) {
    if group_m <= 1 {
        return (wg_y, wg_x);
    }
    let pid = wg_x + wg_y * npn;
    let group_elems = group_m * npn;
    let g = pid / group_elems;
    let fm = g * group_m;
    let rem = npm - fm;
    let gs = if rem < group_m { rem } else { group_m };
    let pid_in_g = pid % group_elems;
    let pm = fm + (pid_in_g % gs);
    let pn = pid_in_g / gs;
    (pm, pn)
}

/// Subgroup tile origin `(wave_m_off, wave_n_off)` in elements within the workgroup tile.
pub const fn wave_origin(sg_id: u32, tile: TileCfg) -> (u32, u32) {
    let wm_idx = sg_id / tile.wave_n;
    let wn_idx = sg_id % tile.wave_n;
    (wm_idx * tile.wave_tile_m(), wn_idx * tile.wave_tile_n())
}

/// LDS `uvec2` offset for `(stage, row, col_uvec2)` inside a double-buffered staged matrix.
pub const fn lds_uvec2_offset(stage: u32, row: u32, col_uvec2: u32, rows_per_stage: u32) -> u32 {
    lds_uvec2_offset_stride(stage, row, col_uvec2, rows_per_stage, LDS_ROW_UVEC2)
}

/// LDS `uvec2` offset for `(stage, row, col_uvec2)` with explicit padded row stride in `uvec2`.
pub const fn lds_uvec2_offset_stride(
    stage: u32,
    row: u32,
    col_uvec2: u32,
    rows_per_stage: u32,
    row_stride_uvec2: u32,
) -> u32 {
    (stage * rows_per_stage + row) * row_stride_uvec2 + col_uvec2
}

/// Workgroup-uniform interior fast-path predicate.
#[allow(clippy::too_many_arguments)]
pub const fn is_interior(
    m0: u32,
    n0: u32,
    m_a: u32,
    m_c: u32,
    n_b: u32,
    n_c: u32,
    tile: TileCfg,
    aligned16: bool,
) -> bool {
    aligned16
        && m0 + tile.bm <= m_a
        && m0 + tile.bm <= m_c
        && n0 + tile.bn <= n_b
        && n0 + tile.bn <= n_c
}

/// Direct (k-contiguous) global -> LDS 16-byte chunk staging plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectStagePlan {
    pub outer: u32,
    pub threads: u32,
    pub chunks_per_row: u32, // 4 (64 B / 16 B)
    pub total_chunks: u32,
    pub iters: u32,
}

impl DirectStagePlan {
    pub const fn new(outer: u32, threads: u32) -> Self {
        Self::new_with_bk(outer, threads, BK_PAYLOAD_BYTES)
    }

    pub const fn new_with_bk(outer: u32, threads: u32, bk_payload_bytes: u32) -> Self {
        let chunks_per_row = bk_payload_bytes / 16; // 4 for 64 B, 8 for 128 B
        let total_chunks = outer * chunks_per_row;
        let iters = total_chunks / threads;
        Self {
            outer,
            threads,
            chunks_per_row,
            total_chunks,
            iters,
        }
    }

    /// `(outer_idx, k_chunk)` for thread `tid` at iteration `iter` (`k_chunk` in `0..4`,
    /// representing byte offset `k_chunk * 16` = `uvec2` offset `k_chunk * 2`).
    pub const fn coords(self, tid: u32, iter: u32) -> (u32, u32) {
        let chunk = tid + iter * self.threads;
        (chunk / self.chunks_per_row, chunk % self.chunks_per_row)
    }
}

/// Transposed (outer-contiguous) global -> register transpose -> LDS staging plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransposeStagePlan {
    pub outer: u32,
    pub bk: u32,
    pub elem_bytes: u32,
    pub threads: u32,
    /// Block width along the contiguous outer axis (`4` for 16-bit, `4` or `8` for 8-bit).
    pub blk_outer: u32,
    /// Block height along K (`4` for 16-bit, `8` for 8-bit; always 8 bytes = 1 `uvec2` transposed).
    pub blk_k: u32,
    pub outer_blocks: u32,
    pub k_blocks: u32,
    pub total_blocks: u32,
    /// Subgroup-uniform active subgroup count (`<= threads / 32`).
    pub active_waves: u32,
    pub iters: u32,
}

impl TransposeStagePlan {
    pub const fn new(outer: u32, elem_bytes: u32, threads: u32) -> Self {
        Self::new_with_bk(outer, elem_bytes, threads, BK_PAYLOAD_BYTES)
    }

    pub const fn new_with_bk(
        outer: u32,
        elem_bytes: u32,
        threads: u32,
        bk_payload_bytes: u32,
    ) -> Self {
        let bk = bk_payload_bytes / elem_bytes;
        let (blk_outer, blk_k) = if elem_bytes == 2 {
            (4, 4)
        } else if outer >= threads {
            (8, 8)
        } else {
            (4, 8)
        };
        let outer_blocks = outer / blk_outer;
        let k_blocks = bk / blk_k;
        let total_blocks = outer_blocks * k_blocks;
        let (active_waves, iters) = if total_blocks >= threads {
            (threads / SUBGROUP_SIZE, total_blocks / threads)
        } else {
            (total_blocks / SUBGROUP_SIZE, 1)
        };
        Self {
            outer,
            bk,
            elem_bytes,
            threads,
            blk_outer,
            blk_k,
            outer_blocks,
            k_blocks,
            total_blocks,
            active_waves,
            iters,
        }
    }

    /// `(outer_base, k_base)` for an active thread `tid < active_waves * 32` at `iter`.
    /// Consecutive threads march along `outer_blocks` first for coalesced global loads.
    pub const fn coords(self, tid: u32, iter: u32) -> (u32, u32) {
        let blk = tid + iter * self.threads;
        let ob = blk % self.outer_blocks;
        let kb = blk / self.outer_blocks;
        (ob * self.blk_outer, kb * self.blk_k)
    }

    /// LDS `uvec2` column index corresponding to `k_base` (`0..8`).
    pub const fn lds_k_uvec2(self, k_base: u32) -> u32 {
        (k_base * self.elem_bytes) / 8
    }
}

/// Bit-level 4x4 16-bit register transpose: 4 rows of `uvec2` (4x u16 each) -> 4 transposed `uvec2`.
pub const fn transpose_4x4_u16(rows: [[u32; 2]; 4]) -> [[u32; 2]; 4] {
    let lo0 = rows[0][0];
    let hi0 = rows[0][1];
    let lo1 = rows[1][0];
    let hi1 = rows[1][1];
    let lo2 = rows[2][0];
    let hi2 = rows[2][1];
    let lo3 = rows[3][0];
    let hi3 = rows[3][1];
    [
        [(lo0 & 0xFFFF) | (lo1 << 16), (lo2 & 0xFFFF) | (lo3 << 16)],
        [
            (lo0 >> 16) | (lo1 & 0xFFFF_0000),
            (lo2 >> 16) | (lo3 & 0xFFFF_0000),
        ],
        [(hi0 & 0xFFFF) | (hi1 << 16), (hi2 & 0xFFFF) | (hi3 << 16)],
        [
            (hi0 >> 16) | (hi1 & 0xFFFF_0000),
            (hi2 >> 16) | (hi3 & 0xFFFF_0000),
        ],
    ]
}

/// Bit-level 4x4 8-bit register transpose: 4 packed `u32` rows -> 4 packed `u32` columns.
pub const fn transpose_4x4_u8(rows: [u32; 4]) -> [u32; 4] {
    let [r0, r1, r2, r3] = rows;
    let t0 = (r0 & 0x00FF_00FF) | ((r1 & 0x00FF_00FF) << 8);
    let t1 = ((r0 >> 8) & 0x00FF_00FF) | (r1 & 0xFF00_FF00);
    let t2 = (r2 & 0x00FF_00FF) | ((r3 & 0x00FF_00FF) << 8);
    let t3 = ((r2 >> 8) & 0x00FF_00FF) | (r3 & 0xFF00_FF00);
    [
        (t0 & 0x0000_FFFF) | (t2 << 16),
        (t1 & 0x0000_FFFF) | (t3 << 16),
        (t0 >> 16) | (t2 & 0xFFFF_0000),
        (t1 >> 16) | (t3 & 0xFFFF_0000),
    ]
}

/// Bit-level 8x4 8-bit register transpose: 8 rows of `u32` (4 bytes each) -> 4 `uvec2` (8 bytes each).
pub const fn transpose_8x4_u8(rows: [u32; 8]) -> [[u32; 2]; 4] {
    let lo = transpose_4x4_u8([rows[0], rows[1], rows[2], rows[3]]);
    let hi = transpose_4x4_u8([rows[4], rows[5], rows[6], rows[7]]);
    [
        [lo[0], hi[0]],
        [lo[1], hi[1]],
        [lo[2], hi[2]],
        [lo[3], hi[3]],
    ]
}

/// Bit-level 8x8 8-bit register transpose: 8 rows of `uvec2` (8 bytes each) -> 8 `uvec2` (8 bytes each).
pub const fn transpose_8x8_u8(rows: [[u32; 2]; 8]) -> [[u32; 2]; 8] {
    let left = transpose_8x4_u8([
        rows[0][0], rows[1][0], rows[2][0], rows[3][0], rows[4][0], rows[5][0], rows[6][0],
        rows[7][0],
    ]);
    let right = transpose_8x4_u8([
        rows[0][1], rows[1][1], rows[2][1], rows[3][1], rows[4][1], rows[5][1], rows[6][1],
        rows[7][1],
    ]);
    [
        left[0], left[1], left[2], left[3], right[0], right[1], right[2], right[3],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile::{Tier, ALL_TILES};
    use std::collections::BTreeSet;

    #[test]
    fn swizzle_is_bijection_for_all_grids_and_groups() {
        for npm in [1, 2, 3, 4, 5, 7, 8, 9, 13, 32] {
            for npn in [1, 2, 3, 5, 7, 16] {
                for g in [0, 1, 2, 4, 8] {
                    let mut seen = BTreeSet::new();
                    for wy in 0..npm {
                        for wx in 0..npn {
                            let (pm, pn) = swizzle_tile(wx, wy, npm, npn, g);
                            assert!(
                                pm < npm && pn < npn,
                                "oob ({pm},{pn}) for ({npm},{npn}) g={g}"
                            );
                            assert!(
                                seen.insert((pm, pn)),
                                "duplicate ({pm},{pn}) for ({npm},{npn}) g={g}"
                            );
                        }
                    }
                    assert_eq!(seen.len(), (npm * npn) as usize);
                }
            }
        }
    }

    #[test]
    fn stage_plans_cover_every_element_exactly_once() {
        for tile in ALL_TILES {
            if tile.tier == Tier::A {
                continue;
            }
            for outer in [tile.bm, tile.bn] {
                // Direct staging
                let dp = DirectStagePlan::new_with_bk(outer, tile.threads(), tile.bk_payload_bytes);
                let mut seen = BTreeSet::new();
                for tid in 0..tile.threads() {
                    for it in 0..dp.iters {
                        let (r, c) = dp.coords(tid, it);
                        assert!(r < outer && c < dp.chunks_per_row);
                        assert!(seen.insert((r, c)));
                    }
                }
                assert_eq!(seen.len(), (outer * dp.chunks_per_row) as usize);

                // Transposed staging for both 16-bit and 8-bit
                for elem_bytes in [1u32, 2u32] {
                    let tp = TransposeStagePlan::new_with_bk(
                        outer,
                        elem_bytes,
                        tile.threads(),
                        tile.bk_payload_bytes,
                    );
                    assert!(tp.active_waves >= 1 && tp.active_waves <= tile.simdgroups);
                    assert_eq!(tp.total_blocks, tp.active_waves * 32 * tp.iters);
                    let mut seen = BTreeSet::new();
                    for tid in 0..(tp.active_waves * 32) {
                        for it in 0..tp.iters {
                            let (ob, kb) = tp.coords(tid, it);
                            for do_ in 0..tp.blk_outer {
                                for dk in 0..tp.blk_k {
                                    assert!(ob + do_ < outer && kb + dk < tp.bk);
                                    assert!(seen.insert((ob + do_, kb + dk)));
                                }
                            }
                        }
                    }
                    assert_eq!(seen.len(), (outer * tp.bk) as usize);
                }
            }
        }
    }

    #[test]
    fn bit_transposes_match_element_transpose() {
        // 4x4 u16
        let mat16: [[u16; 4]; 4] = std::array::from_fn(|r| {
            std::array::from_fn(|c| (0x1000 + r * 0x100 + c * 0x11) as u16)
        });
        let rows16 = std::array::from_fn(|r| {
            [
                u32::from(mat16[r][0]) | (u32::from(mat16[r][1]) << 16),
                u32::from(mat16[r][2]) | (u32::from(mat16[r][3]) << 16),
            ]
        });
        let tr16 = transpose_4x4_u16(rows16);
        for c in 0..4 {
            let got = [
                (tr16[c][0] & 0xFFFF) as u16,
                (tr16[c][0] >> 16) as u16,
                (tr16[c][1] & 0xFFFF) as u16,
                (tr16[c][1] >> 16) as u16,
            ];
            for r in 0..4 {
                assert_eq!(got[r], mat16[r][c]);
            }
        }

        // 8x8 u8
        let mat8: [[u8; 8]; 8] =
            std::array::from_fn(|r| std::array::from_fn(|c| ((r * 13 + c * 7 + 1) & 0xFF) as u8));
        let rows8 = std::array::from_fn(|r| {
            [
                u32::from_le_bytes([mat8[r][0], mat8[r][1], mat8[r][2], mat8[r][3]]),
                u32::from_le_bytes([mat8[r][4], mat8[r][5], mat8[r][6], mat8[r][7]]),
            ]
        });
        let tr8 = transpose_8x8_u8(rows8);
        for c in 0..8 {
            let lo = tr8[c][0].to_le_bytes();
            let hi = tr8[c][1].to_le_bytes();
            let got = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
            for r in 0..8 {
                assert_eq!(got[r], mat8[r][c]);
            }
        }
    }
}
