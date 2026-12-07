// SPDX-License-Identifier: LGPL-3.0-or-later
//! Cooperative-matrix tile table, LDS/VGPR budgets, and compile-time bank-conflict proof.

use crate::Refuse;

/// GFX12 32-lane subgroup size.
pub const SUBGROUP_SIZE: u32 = 32;

/// Native RDNA 4 WMMA tile size along M, N, and K.
pub const WMMA_DIM: u32 = 16;

/// GFX12 LDS bank count (32 banks x 4 bytes).
pub const LDS_BANKS: u32 = 32;

/// Bytes of K payload per staged tile row (BK = 32 for 16-bit, BK = 64 for 8-bit).
pub const BK_PAYLOAD_BYTES: u32 = 64;

/// Bank-conflict avoidance padding per staged row (+8 bytes -> 72 B = 18 dwords = 9 uvec2).
pub const LDS_PAD_BYTES: u32 = 8;

/// Padded LDS row stride in bytes (72 B).
pub const LDS_ROW_BYTES: u32 = BK_PAYLOAD_BYTES + LDS_PAD_BYTES;

/// Padded LDS row stride in 32-bit dwords (18).
pub const LDS_ROW_DWORDS: u32 = LDS_ROW_BYTES / 4;

/// Padded LDS row stride in 64-bit `uvec2` elements (9).
pub const LDS_ROW_UVEC2: u32 = LDS_ROW_BYTES / 8;

/// Per-wave 16x16 C-tile scratch in bytes (16 x 16 x 4 B = 1024 B = 128 uvec2).
pub const WAVE_SCRATCH_BYTES: u32 = 16 * 16 * 4;
pub const WAVE_SCRATCH_UVEC2: u32 = WAVE_SCRATCH_BYTES / 8;

/// Hardware LDS limit per workgroup on RDNA 4 (64 KiB).
pub const MAX_LDS_BYTES: u32 = 64 * 1024;

/// Greatest common divisor, used in the compile-time LDS bank-conflict proof.
pub const fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Proves that 16 consecutive rows at stride `row_dwords` start on 16 distinct even banks
/// (0, 2, ..., 30), so every 64-bit `ds_load_b64` across a 16-row fragment half-wave is
/// bank-conflict-free.
pub const fn bank_conflict_free_16_rows(row_dwords: u32) -> bool {
    let mut seen: u32 = 0;
    let mut r = 0u32;
    while r < WMMA_DIM {
        let start_bank = (r * row_dwords) % LDS_BANKS;
        if (start_bank & 1) != 0 {
            return false;
        }
        let pair = start_bank / 2;
        let bit = 1u32 << pair;
        if (seen & bit) != 0 {
            return false;
        }
        seen |= bit;
        r += 1;
    }
    seen == 0xFFFF
}

const _: () = assert!(LDS_ROW_BYTES == 72);
const _: () = assert!(LDS_ROW_DWORDS == 18);
const _: () = assert!(LDS_ROW_UVEC2 == 9);
const _: () = assert!(gcd(LDS_ROW_DWORDS, LDS_BANKS) == 2);
const _: () = assert!(bank_conflict_free_16_rows(LDS_ROW_DWORDS));

/// Execution tier for a tile configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tier {
    /// Single-wave direct global `CoopLoad` on interior tiles (zero main-loop LDS/barriers).
    A,
    /// Multi-wave double-buffered LDS for both A (RowMajor) and B (transposed ColumnMajor).
    B,
    /// Multi-wave double-buffered LDS for A only; B loads directly from global via `CoopLoad`.
    BDirect,
}

impl Tier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Tier::A => "A",
            Tier::B => "B",
            Tier::BDirect => "B-direct",
        }
    }

    pub const fn short_tag(self) -> &'static str {
        match self {
            Tier::A => "A",
            Tier::B => "B",
            Tier::BDirect => "Bd",
        }
    }
}

/// One validated workgroup tile configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileCfg {
    pub bm: u32,
    pub bn: u32,
    pub simdgroups: u32,
    pub tier: Tier,
    pub wave_m: u32,
    pub wave_n: u32,
}

impl TileCfg {
    pub const fn new(
        bm: u32,
        bn: u32,
        simdgroups: u32,
        tier: Tier,
        wave_m: u32,
        wave_n: u32,
    ) -> Self {
        Self {
            bm,
            bn,
            simdgroups,
            tier,
            wave_m,
            wave_n,
        }
    }

    /// K-tile width in elements for an input element byte width (1 -> 64, 2 -> 32).
    pub const fn bk(self, elem_bytes: u32) -> u32 {
        BK_PAYLOAD_BYTES / elem_bytes
    }

    /// Number of 16-wide WMMA K-steps per BK iteration (2 for 16-bit, 4 for 8-bit).
    pub const fn bk_steps(self, elem_bytes: u32) -> u32 {
        self.bk(elem_bytes) / WMMA_DIM
    }

    /// Total threads in the workgroup (`32 * simdgroups`).
    pub const fn threads(self) -> u32 {
        SUBGROUP_SIZE * self.simdgroups
    }

    /// SPIR-V `LocalSize` execution mode.
    pub const fn local_size(self) -> [u32; 3] {
        [self.threads(), 1, 1]
    }

    /// Rows owned by one wave.
    pub const fn wave_tile_m(self) -> u32 {
        self.bm / self.wave_m
    }

    /// Columns owned by one wave.
    pub const fn wave_tile_n(self) -> u32 {
        self.bn / self.wave_n
    }

    /// 16x16 accumulator subtiles along M per wave.
    pub const fn wm_sub(self) -> u32 {
        self.wave_tile_m() / WMMA_DIM
    }

    /// 16x16 accumulator subtiles along N per wave.
    pub const fn wn_sub(self) -> u32 {
        self.wave_tile_n() / WMMA_DIM
    }

    /// Total 16x16 accumulator matrices held live per wave.
    pub const fn acc_count(self) -> u32 {
        self.wm_sub() * self.wn_sub()
    }

    /// Double-buffered `lds_A` size in `uvec2` (8-byte) units.
    /// Tier A allocates a single 1024 B (`128 uvec2`) scratch buffer for edge/tail/epilogue.
    pub const fn lds_a_uvec2(self) -> u32 {
        match self.tier {
            Tier::A => WAVE_SCRATCH_UVEC2,
            Tier::B | Tier::BDirect => 2 * self.bm * LDS_ROW_UVEC2,
        }
    }

    /// Double-buffered `lds_B` size in `uvec2` units (0 for Tier A and Tier B-direct).
    pub const fn lds_b_uvec2(self) -> u32 {
        match self.tier {
            Tier::B => 2 * self.bn * LDS_ROW_UVEC2,
            Tier::A | Tier::BDirect => 0,
        }
    }

    /// Total declared Workgroup LDS size in bytes.
    ///
    /// Note: Tier A uses 0 LDS in its interior fast path; the 1024 B workgroup array is only
    /// touched on partial edge tiles and K-tails.
    pub const fn lds_bytes(self) -> u32 {
        match self.tier {
            Tier::A => 0,
            Tier::B | Tier::BDirect => (self.lds_a_uvec2() + self.lds_b_uvec2()) * 8,
        }
    }

    /// Physical Workgroup array allocation in bytes (includes Tier A's 1 KiB edge/tail scratch).
    pub const fn allocated_lds_bytes(self) -> u32 {
        (self.lds_a_uvec2() + self.lds_b_uvec2()) * 8
    }

    /// Expected per-wave VGPR budget for offline ISA checks (accumulators + fragments + staging).
    pub const fn vgpr_budget(self) -> u32 {
        let acc_vgprs = self.acc_count() * 8;
        let frag_vgprs = (self.wm_sub() + self.wn_sub()) * 4;
        let stage_vgprs = match self.tier {
            Tier::A => 24,
            Tier::B => 48,
            Tier::BDirect => 32,
        };
        acc_vgprs + frag_vgprs + stage_vgprs
    }

    /// Validate that `self` matches one of the supported tiles in `ALL_TILES`.
    pub fn validate(self) -> Result<(), Refuse> {
        if ALL_TILES.contains(&self) {
            Ok(())
        } else {
            Err(Refuse::UnsupportedTile {
                m: self.bm,
                n: self.bn,
                simdgroups: self.simdgroups,
            })
        }
    }

    /// Look up a supported tile by `(bm, bn, simdgroups, tier)`.
    pub const fn lookup(bm: u32, bn: u32, simdgroups: u32, tier: Tier) -> Option<TileCfg> {
        let mut i = 0;
        while i < ALL_TILES.len() {
            let t = ALL_TILES[i];
            if t.bm == bm && t.bn == bn && t.simdgroups == simdgroups && matches_tier(t.tier, tier)
            {
                return Some(t);
            }
            i += 1;
        }
        None
    }
}

const fn matches_tier(a: Tier, b: Tier) -> bool {
    matches!(
        (a, b),
        (Tier::A, Tier::A) | (Tier::B, Tier::B) | (Tier::BDirect, Tier::BDirect)
    )
}

/// Primary tile table (one default tier per `(M, N, simdgroups)` descriptor).
pub const TILE_TABLE: [TileCfg; 8] = [
    TileCfg::new(16, 16, 1, Tier::A, 1, 1),
    TileCfg::new(32, 32, 1, Tier::A, 1, 1),
    TileCfg::new(32, 32, 2, Tier::B, 2, 1),
    TileCfg::new(64, 64, 4, Tier::B, 2, 2),
    TileCfg::new(128, 64, 4, Tier::B, 2, 2),
    TileCfg::new(128, 64, 8, Tier::B, 4, 2),
    TileCfg::new(128, 128, 4, Tier::B, 2, 2),
    TileCfg::new(128, 128, 8, Tier::B, 4, 2),
];

/// Multi-wave B-direct variants (LDS for A only, global `CoopLoad` for B).
pub const B_DIRECT_TABLE: [TileCfg; 6] = [
    TileCfg::new(32, 32, 2, Tier::BDirect, 2, 1),
    TileCfg::new(64, 64, 4, Tier::BDirect, 2, 2),
    TileCfg::new(128, 64, 4, Tier::BDirect, 2, 2),
    TileCfg::new(128, 64, 8, Tier::BDirect, 4, 2),
    TileCfg::new(128, 128, 4, Tier::BDirect, 2, 2),
    TileCfg::new(128, 128, 8, Tier::BDirect, 4, 2),
];

/// All 14 supported tile configurations (Tier A, Tier B, and Tier B-direct).
pub const ALL_TILES: [TileCfg; 14] = [
    TILE_TABLE[0],
    TILE_TABLE[1],
    TILE_TABLE[2],
    TILE_TABLE[3],
    TILE_TABLE[4],
    TILE_TABLE[5],
    TILE_TABLE[6],
    TILE_TABLE[7],
    B_DIRECT_TABLE[0],
    B_DIRECT_TABLE[1],
    B_DIRECT_TABLE[2],
    B_DIRECT_TABLE[3],
    B_DIRECT_TABLE[4],
    B_DIRECT_TABLE[5],
];

/// Select the default tile configuration for a `(m, n, simdgroups)` descriptor.
pub fn select_tile(m: u32, n: u32, simdgroups: u32) -> Result<TileCfg, Refuse> {
    TILE_TABLE
        .iter()
        .copied()
        .find(|t| t.bm == m && t.bn == n && t.simdgroups == simdgroups)
        .ok_or(Refuse::UnsupportedTile { m, n, simdgroups })
}

// Compile-time structural proofs over every tile in ALL_TILES.
const _: () = {
    let mut i = 0;
    while i < ALL_TILES.len() {
        let t = ALL_TILES[i];
        assert!(t.wave_m * t.wave_n == t.simdgroups);
        assert!(t.bm.is_multiple_of(t.wave_m * WMMA_DIM));
        assert!(t.bn.is_multiple_of(t.wave_n * WMMA_DIM));
        assert!(t.allocated_lds_bytes() <= MAX_LDS_BYTES);
        // Per-wave 1024 B C-epilogue/init scratch fits inside lds_A for every tile.
        assert!(t.simdgroups * WAVE_SCRATCH_BYTES <= t.lds_a_uvec2() * 8);
        if matches!(t.tier, Tier::B | Tier::BDirect) {
            // Direct 16-byte global->LDS staging divides workgroup threads evenly.
            assert!((t.bm * (BK_PAYLOAD_BYTES / 16)).is_multiple_of(t.threads()));
            assert!((t.bn * (BK_PAYLOAD_BYTES / 16)).is_multiple_of(t.threads()));
        }
        if matches!(t.tier, Tier::BDirect) {
            // Single-buffered 16-wide edge/tail staging for both A and B fits inside lds_A.
            assert!((t.bm + t.bn) * (WMMA_DIM * 2) <= t.lds_a_uvec2() * 8);
        }
        i += 1;
    }
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_table_lds_budgets_match_spec() {
        assert_eq!(select_tile(16, 16, 1).unwrap().lds_bytes(), 0);
        assert_eq!(select_tile(32, 32, 1).unwrap().lds_bytes(), 0);
        assert_eq!(select_tile(32, 32, 2).unwrap().lds_bytes(), 9 * 1024);
        assert_eq!(select_tile(64, 64, 4).unwrap().lds_bytes(), 18 * 1024);
        assert_eq!(select_tile(128, 64, 4).unwrap().lds_bytes(), 27 * 1024);
        assert_eq!(select_tile(128, 64, 8).unwrap().lds_bytes(), 27 * 1024);
        assert_eq!(select_tile(128, 128, 4).unwrap().lds_bytes(), 36 * 1024);
        assert_eq!(select_tile(128, 128, 8).unwrap().lds_bytes(), 36 * 1024);

        // B-direct halves LDS on square tiles.
        assert_eq!(
            TileCfg::lookup(64, 64, 4, Tier::BDirect)
                .unwrap()
                .lds_bytes(),
            9 * 1024
        );
        assert_eq!(
            TileCfg::lookup(128, 128, 8, Tier::BDirect)
                .unwrap()
                .lds_bytes(),
            18 * 1024
        );

        assert!(select_tile(8, 16, 1).is_err());
        assert!(select_tile(64, 64, 2).is_err());
    }
}
