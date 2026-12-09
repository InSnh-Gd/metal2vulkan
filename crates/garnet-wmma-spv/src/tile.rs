// SPDX-License-Identifier: LGPL-3.0-or-later
//! Cooperative-matrix tile table, LDS/VGPR budgets, and compile-time bank-conflict proof.

use crate::Refuse;

/// GFX12 32-lane subgroup size.
pub const SUBGROUP_SIZE: u32 = 32;

/// Native RDNA 4 WMMA tile size along M, N, and K.
pub const WMMA_DIM: u32 = 16;

/// GFX12 LDS bank count (32 banks x 4 bytes).
pub const LDS_BANKS: u32 = 32;

/// Default bytes of K payload per staged tile row (BK = 32 for 16-bit, BK = 64 for 8-bit).
pub const BK_PAYLOAD_BYTES: u32 = 64;

/// Wide bytes of K payload per staged tile row (BK = 64 for 16-bit on direct-operand tiers).
pub const BK_PAYLOAD_BYTES_WIDE: u32 = 128;

/// Bank-conflict avoidance padding per staged row (+8 bytes -> 72 B = 18 dwords or 136 B = 34 dwords).
pub const LDS_PAD_BYTES: u32 = 8;

/// Default padded LDS row stride in bytes (72 B).
pub const LDS_ROW_BYTES: u32 = BK_PAYLOAD_BYTES + LDS_PAD_BYTES;

/// Default padded LDS row stride in 32-bit dwords (18).
pub const LDS_ROW_DWORDS: u32 = LDS_ROW_BYTES / 4;

/// Default padded LDS row stride in 64-bit `uvec2` elements (9).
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

const LDS_ROW_DWORDS_WIDE: u32 = (BK_PAYLOAD_BYTES_WIDE + LDS_PAD_BYTES) / 4;
const _: () = assert!(LDS_ROW_DWORDS_WIDE == 34);
const _: () = assert!(gcd(LDS_ROW_DWORDS_WIDE, LDS_BANKS) == 2);
const _: () = assert!(bank_conflict_free_16_rows(LDS_ROW_DWORDS_WIDE));

/// Execution tier for a tile configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tier {
    /// Single-wave direct global `CoopLoad` on interior tiles (zero main-loop LDS/barriers).
    A,
    /// Multi-wave double-buffered LDS for both A (RowMajor) and B (transposed ColumnMajor).
    B,
    /// Multi-wave double-buffered LDS for A only; B loads directly from global via `CoopLoad`.
    BDirect,
    /// Multi-wave double-buffered LDS for B only; A loads directly from global via `CoopLoad`
    /// (preferred for TN/TT where transposed A triggers hardware `global_load_tr`).
    ADirect,
}

impl Tier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Tier::A => "A",
            Tier::B => "B",
            Tier::BDirect => "B-direct",
            Tier::ADirect => "A-direct",
        }
    }

    pub const fn short_tag(self) -> &'static str {
        match self {
            Tier::A => "A",
            Tier::B => "B",
            Tier::BDirect => "Bd",
            Tier::ADirect => "Ad",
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
    /// Bytes of K payload staged per row (`64` default, or `128` for 16-bit BK=64 direct tiers).
    pub bk_payload_bytes: u32,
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
            bk_payload_bytes: BK_PAYLOAD_BYTES,
        }
    }

    pub const fn with_bk_payload(
        bm: u32,
        bn: u32,
        simdgroups: u32,
        tier: Tier,
        wave_m: u32,
        wave_n: u32,
        bk_payload_bytes: u32,
    ) -> Self {
        Self {
            bm,
            bn,
            simdgroups,
            tier,
            wave_m,
            wave_n,
            bk_payload_bytes,
        }
    }

    /// Padded LDS row stride in bytes (`72` for 64B payload, `136` for 128B payload).
    pub const fn lds_row_bytes(self) -> u32 {
        self.bk_payload_bytes + LDS_PAD_BYTES
    }

    /// Padded LDS row stride in 32-bit dwords (`18` or `34`).
    pub const fn lds_row_dwords(self) -> u32 {
        self.lds_row_bytes() / 4
    }

    /// Padded LDS row stride in 64-bit `uvec2` units (`9` or `17`).
    pub const fn lds_row_uvec2(self) -> u32 {
        self.lds_row_bytes() / 8
    }

    /// K-tile width in elements for an input element byte width.
    pub const fn bk(self, elem_bytes: u32) -> u32 {
        self.bk_payload_bytes / elem_bytes
    }

    /// Number of 16-wide WMMA K-steps per BK iteration.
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
            Tier::B | Tier::BDirect => 2 * self.bm * self.lds_row_uvec2(),
            Tier::ADirect => 0,
        }
    }

    /// Double-buffered `lds_B` size in `uvec2` units (0 for Tier A and Tier B-direct).
    pub const fn lds_b_uvec2(self) -> u32 {
        match self.tier {
            Tier::B | Tier::ADirect => 2 * self.bn * self.lds_row_uvec2(),
            Tier::A | Tier::BDirect => 0,
        }
    }

    /// Active scratch LDS size in `uvec2` units (used by epilogue/safe loops).
    pub const fn scratch_lds_uvec2(self) -> u32 {
        match self.tier {
            Tier::ADirect => self.lds_b_uvec2(),
            Tier::A | Tier::B | Tier::BDirect => self.lds_a_uvec2(),
        }
    }

    /// Total declared Workgroup LDS size in bytes.
    ///
    /// Note: Tier A uses 0 LDS in its interior fast path; the 1024 B workgroup array is only
    /// touched on partial edge tiles and K-tails.
    pub const fn lds_bytes(self) -> u32 {
        match self.tier {
            Tier::A => 0,
            Tier::B | Tier::BDirect | Tier::ADirect => {
                (self.lds_a_uvec2() + self.lds_b_uvec2()) * 8
            }
        }
    }

    /// Physical Workgroup array allocation in bytes (includes Tier A's 1 KiB edge/tail scratch).
    pub const fn allocated_lds_bytes(self) -> u32 {
        (self.lds_a_uvec2() + self.lds_b_uvec2()) * 8
    }

    /// Expected per-wave VGPR budget for offline ISA checks (accumulators + fragments + staging).
    pub const fn vgpr_budget(self) -> u32 {
        let acc_vgprs = self.acc_count() * 8;
        let frag_vgprs = match self.tier {
            Tier::BDirect => (self.wm_sub() + 2 * self.wn_sub()) * 4,
            Tier::ADirect => (2 * self.wm_sub() + self.wn_sub()) * 4,
            Tier::A | Tier::B => (self.wm_sub() + self.wn_sub()) * 4,
        };
        let stage_scale = self.bk_payload_bytes / BK_PAYLOAD_BYTES;
        let stage_vgprs = match self.tier {
            Tier::A => 24,
            Tier::B => 48 * stage_scale,
            Tier::BDirect | Tier::ADirect => 32 * stage_scale,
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

    /// Look up a supported 64B-payload tile by `(bm, bn, simdgroups, tier)`.
    pub const fn lookup(bm: u32, bn: u32, simdgroups: u32, tier: Tier) -> Option<TileCfg> {
        Self::lookup_bk(bm, bn, simdgroups, tier, BK_PAYLOAD_BYTES)
    }

    /// Look up a supported tile by `(bm, bn, simdgroups, tier, bk_payload_bytes)`.
    pub const fn lookup_bk(
        bm: u32,
        bn: u32,
        simdgroups: u32,
        tier: Tier,
        bk_payload_bytes: u32,
    ) -> Option<TileCfg> {
        let mut i = 0;
        while i < ALL_TILES.len() {
            let t = ALL_TILES[i];
            if t.bm == bm
                && t.bn == bn
                && t.simdgroups == simdgroups
                && matches_tier(t.tier, tier)
                && t.bk_payload_bytes == bk_payload_bytes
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
        (Tier::A, Tier::A)
            | (Tier::B, Tier::B)
            | (Tier::BDirect, Tier::BDirect)
            | (Tier::ADirect, Tier::ADirect)
    )
}

/// Primary Tier A / Tier B tile table (one legacy baseline per `(M, N, simdgroups)` descriptor).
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

/// Multi-wave B-direct variants (64B payload: BK=32 for 16-bit, BK=64 for 8-bit).
pub const B_DIRECT_TABLE: [TileCfg; 6] = [
    TileCfg::new(32, 32, 2, Tier::BDirect, 2, 1),
    TileCfg::new(64, 64, 4, Tier::BDirect, 2, 2),
    TileCfg::new(128, 64, 4, Tier::BDirect, 2, 2),
    TileCfg::new(128, 64, 8, Tier::BDirect, 4, 2),
    TileCfg::new(128, 128, 4, Tier::BDirect, 2, 2),
    TileCfg::new(128, 128, 8, Tier::BDirect, 4, 2),
];

/// Multi-wave A-direct variants (64B payload: LDS for B only, global `CoopLoad` for A).
pub const A_DIRECT_TABLE: [TileCfg; 6] = [
    TileCfg::new(32, 32, 2, Tier::ADirect, 2, 1),
    TileCfg::new(64, 64, 4, Tier::ADirect, 2, 2),
    TileCfg::new(128, 64, 4, Tier::ADirect, 2, 2),
    TileCfg::new(128, 64, 8, Tier::ADirect, 4, 2),
    TileCfg::new(128, 128, 4, Tier::ADirect, 2, 2),
    TileCfg::new(128, 128, 8, Tier::ADirect, 4, 2),
];

/// Wide-BK (128B payload -> BK=64 for 16-bit) B-direct variants (halves barriers on 4-wave tiles).
pub const B_DIRECT_BK64_TABLE: [TileCfg; 3] = [
    TileCfg::with_bk_payload(64, 64, 4, Tier::BDirect, 2, 2, BK_PAYLOAD_BYTES_WIDE),
    TileCfg::with_bk_payload(128, 64, 4, Tier::BDirect, 2, 2, BK_PAYLOAD_BYTES_WIDE),
    TileCfg::with_bk_payload(128, 128, 4, Tier::BDirect, 2, 2, BK_PAYLOAD_BYTES_WIDE),
];

/// Wide-BK (128B payload -> BK=64 for 16-bit) A-direct variants for TN/TT on 4-wave tiles.
pub const A_DIRECT_BK64_TABLE: [TileCfg; 3] = [
    TileCfg::with_bk_payload(64, 64, 4, Tier::ADirect, 2, 2, BK_PAYLOAD_BYTES_WIDE),
    TileCfg::with_bk_payload(128, 64, 4, Tier::ADirect, 2, 2, BK_PAYLOAD_BYTES_WIDE),
    TileCfg::with_bk_payload(128, 128, 4, Tier::ADirect, 2, 2, BK_PAYLOAD_BYTES_WIDE),
];

/// All 26 supported tile configurations (Tier A, Tier B, B-direct, A-direct, and BK=64 wide direct).
pub const ALL_TILES: [TileCfg; 26] = [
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
    A_DIRECT_TABLE[0],
    A_DIRECT_TABLE[1],
    A_DIRECT_TABLE[2],
    A_DIRECT_TABLE[3],
    A_DIRECT_TABLE[4],
    A_DIRECT_TABLE[5],
    B_DIRECT_BK64_TABLE[0],
    B_DIRECT_BK64_TABLE[1],
    B_DIRECT_BK64_TABLE[2],
    A_DIRECT_BK64_TABLE[0],
    A_DIRECT_BK64_TABLE[1],
    A_DIRECT_BK64_TABLE[2],
];

/// Select the legacy baseline tile configuration for a `(m, n, simdgroups)` descriptor.
pub fn select_tile(m: u32, n: u32, simdgroups: u32) -> Result<TileCfg, Refuse> {
    TILE_TABLE
        .iter()
        .copied()
        .find(|t| t.bm == m && t.bn == n && t.simdgroups == simdgroups)
        .ok_or(Refuse::UnsupportedTile { m, n, simdgroups })
}

/// Select the high-throughput GFX12 tile configuration for Metal 4 `matmul2d`:
/// - 1-wave (`16x16_1`, `32x32_1`) -> `Tier::A`
/// - Multi-wave NN/NT (`!transpose.0`) -> `Tier::BDirect` (`BK=64` 128B payload for 16-bit on `64x64_4`/`128x64_4`/`128x128_4`)
/// - Multi-wave TN/TT (`transpose.0`) -> `Tier::ADirect` (`BK=64` 128B payload for 16-bit on `64x64_4`/`128x64_4`/`128x128_4`)
pub fn select_tile_for_matmul(
    m: u32,
    n: u32,
    simdgroups: u32,
    elem_bytes: u32,
    transpose: (bool, bool),
) -> Result<TileCfg, Refuse> {
    if simdgroups == 1 {
        return select_tile(m, n, simdgroups);
    }
    let tier = if transpose.0 {
        Tier::ADirect
    } else {
        Tier::BDirect
    };
    let want_wide = elem_bytes == 2
        && matches!(
            (m, n, simdgroups),
            (64, 64, 4) | (128, 64, 4) | (128, 128, 4)
        );
    let bk_payload = if want_wide {
        BK_PAYLOAD_BYTES_WIDE
    } else {
        BK_PAYLOAD_BYTES
    };
    TileCfg::lookup_bk(m, n, simdgroups, tier, bk_payload).ok_or(Refuse::UnsupportedTile {
        m,
        n,
        simdgroups,
    })
}

// Compile-time structural proofs over every tile in ALL_TILES.
const _: () = {
    let mut i = 0;
    while i < ALL_TILES.len() {
        let t = ALL_TILES[i];
        assert!(t.wave_m * t.wave_n == t.simdgroups);
        assert!(t.bm.is_multiple_of(t.wave_m * WMMA_DIM));
        assert!(t.bn.is_multiple_of(t.wave_n * WMMA_DIM));
        assert!(
            t.bk_payload_bytes == BK_PAYLOAD_BYTES || t.bk_payload_bytes == BK_PAYLOAD_BYTES_WIDE
        );
        assert!(bank_conflict_free_16_rows(t.lds_row_dwords()));
        assert!(t.allocated_lds_bytes() <= MAX_LDS_BYTES);
        // Per-wave 1024 B C-epilogue/init scratch fits inside the active scratch LDS buffer.
        assert!(t.simdgroups * WAVE_SCRATCH_BYTES <= t.scratch_lds_uvec2() * 8);
        if matches!(t.tier, Tier::B | Tier::BDirect | Tier::ADirect) {
            // Direct 16-byte global->LDS staging divides workgroup threads evenly.
            assert!((t.bm * (t.bk_payload_bytes / 16)).is_multiple_of(t.threads()));
            assert!((t.bn * (t.bk_payload_bytes / 16)).is_multiple_of(t.threads()));
        }
        if matches!(t.tier, Tier::BDirect | Tier::ADirect) {
            // Single-buffered 16-wide edge/tail staging for both A and B fits inside the active LDS buffer.
            assert!((t.bm + t.bn) * (WMMA_DIM * 2) <= t.scratch_lds_uvec2() * 8);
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

        // B-direct and A-direct halve LDS on square tiles.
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
        assert_eq!(
            TileCfg::lookup(128, 64, 4, Tier::ADirect)
                .unwrap()
                .lds_bytes(),
            9 * 1024
        );

        // Wide BK=64 (128B payload, 136B padded row stride) fits comfortably inside 64 KiB LDS.
        let t64_w = select_tile_for_matmul(64, 64, 4, 2, (false, false)).unwrap();
        assert_eq!(t64_w.tier, Tier::BDirect);
        assert_eq!(t64_w.bk(2), 64);
        assert_eq!(t64_w.lds_bytes(), 2 * 64 * 136);

        let t128_tn = select_tile_for_matmul(128, 128, 4, 2, (true, false)).unwrap();
        assert_eq!(t128_tn.tier, Tier::ADirect);
        assert_eq!(t128_tn.bk(2), 64);
        assert_eq!(t128_tn.lds_bytes(), 2 * 128 * 136);

        // 8-bit already achieves BK=64 at 64B payload.
        let t128_i8 = select_tile_for_matmul(128, 128, 4, 1, (false, false)).unwrap();
        assert_eq!(t128_i8.tier, Tier::BDirect);
        assert_eq!(t128_i8.bk(1), 64);
        assert_eq!(t128_i8.lds_bytes(), 18 * 1024);

        assert!(select_tile(8, 16, 1).is_err());
        assert!(select_tile(64, 64, 2).is_err());
    }
}
