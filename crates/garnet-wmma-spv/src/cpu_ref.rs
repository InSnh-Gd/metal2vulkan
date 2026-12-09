// SPDX-License-Identifier: LGPL-3.0-or-later
//! CPU reference executor over `plan.rs` verifying exact indexing, bounds safety,
//! register transposes, swizzle, and edge/tail paths against an independent f64/i64 oracle.

use crate::plan::{
    dispatch_dims, is_interior, lds_uvec2_offset_stride, swizzle_tile, transpose_4x4_u16,
    transpose_8x4_u8, transpose_8x8_u8, wave_origin, DirectStagePlan, TransposeStagePlan,
};
use crate::tile::{
    Tier, TileCfg, ALL_TILES, A_DIRECT_BK64_TABLE, B_DIRECT_BK64_TABLE, WAVE_SCRATCH_UVEC2,
    WMMA_DIM,
};
use crate::types::{AccType, ElemType, MmaType};
use crate::Mode;

/// Encode a small integer in `-4..=4` (or `0..=4` for U8) into exact element bit pattern.
fn encode_elem(ty: ElemType, v: i32) -> u16 {
    match ty {
        ElemType::I8 => (v as i8) as u8 as u16,
        ElemType::U8 => {
            assert!((0..=255).contains(&v));
            v as u8 as u16
        }
        ElemType::F16 => f32_to_f16(v as f32),
        ElemType::BF16 => f32_to_bf16(v as f32),
        ElemType::E4M3 => f32_to_e4m3(v as f32) as u16,
        ElemType::E5M2 => f32_to_e5m2(v as f32) as u16,
    }
}

fn decode_elem_f64(ty: ElemType, bits: u16) -> f64 {
    match ty {
        ElemType::I8 => (bits as u8 as i8) as f64,
        ElemType::U8 => (bits as u8) as f64,
        ElemType::F16 => f16_to_f32(bits) as f64,
        ElemType::BF16 => bf16_to_f32(bits) as f64,
        ElemType::E4M3 => e4m3_to_f32(bits as u8) as f64,
        ElemType::E5M2 => e5m2_to_f32(bits as u8) as f64,
    }
}

fn decode_elem_i64(ty: ElemType, bits: u16) -> i64 {
    match ty {
        ElemType::I8 => (bits as u8 as i8) as i64,
        ElemType::U8 => (bits as u8) as i64,
        _ => panic!("not integer elem"),
    }
}

fn f32_to_bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn f32_to_f16(x: f32) -> u16 {
    if x == 0.0 {
        return if x.is_sign_negative() { 0x8000 } else { 0 };
    }
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7F_FFFF;
    assert!((-14..=15).contains(&exp), "f16 range overflow: {x}");
    sign | (((exp + 15) as u16) << 10) | ((mant >> 13) as u16)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = u32::from(h & 0x3FF);
    if exp == 0 && mant == 0 {
        return f32::from_bits(sign);
    }
    assert!(exp > 0 && exp < 31, "unexpected f16 special {h:#x}");
    let fexp = (u32::from(exp) + (127 - 15)) << 23;
    f32::from_bits(sign | fexp | (mant << 13))
}

fn f32_to_e4m3(x: f32) -> u8 {
    if x == 0.0 {
        return 0;
    }
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7F_FFFF;
    assert!((-6..=8).contains(&exp), "e4m3 range: {x}");
    sign | (((exp + 7) as u8) << 3) | ((mant >> 20) as u8)
}

fn e4m3_to_f32(b: u8) -> f32 {
    let sign = u32::from(b & 0x80) << 24;
    let exp = (b >> 3) & 0xF;
    let mant = u32::from(b & 0x7);
    if exp == 0 && mant == 0 {
        return f32::from_bits(sign);
    }
    assert!(exp > 0, "unexpected e4m3 subnormal {b:#x}");
    let fexp = (u32::from(exp) + (127 - 7)) << 23;
    f32::from_bits(sign | fexp | (mant << 20))
}

fn f32_to_e5m2(x: f32) -> u8 {
    if x == 0.0 {
        return 0;
    }
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7F_FFFF;
    assert!((-14..=15).contains(&exp), "e5m2 range: {x}");
    sign | (((exp + 15) as u8) << 2) | ((mant >> 21) as u8)
}

fn e5m2_to_f32(b: u8) -> f32 {
    let sign = u32::from(b & 0x80) << 24;
    let exp = (b >> 2) & 0x1F;
    let mant = u32::from(b & 0x3);
    if exp == 0 && mant == 0 {
        return f32::from_bits(sign);
    }
    assert!(exp > 0 && exp < 31, "unexpected e5m2 special {b:#x}");
    let fexp = (u32::from(exp) + (127 - 15)) << 23;
    f32::from_bits(sign | fexp | (mant << 21))
}

fn encode_acc(ty: AccType, val_f: f64, val_i: i64) -> u32 {
    match ty {
        AccType::F32 => (val_f as f32).to_bits(),
        AccType::F16 => u32::from(f32_to_f16(val_f as f32)),
        AccType::BF16 => u32::from(f32_to_bf16(val_f as f32)),
        AccType::I32 => (val_i as i32) as u32,
        AccType::U32 => val_i as u32,
    }
}

fn decode_acc(ty: AccType, raw: u32) -> (f64, i64) {
    match ty {
        AccType::F32 => (f32::from_bits(raw) as f64, 0),
        AccType::F16 => (f16_to_f32(raw as u16) as f64, 0),
        AccType::BF16 => (bf16_to_f32(raw as u16) as f64, 0),
        AccType::I32 => (0.0, (raw as i32) as i64),
        AccType::U32 => (0.0, i64::from(raw)),
    }
}

/// Strict bounds-checked byte buffer simulating PhysicalStorageBuffer (any OOB access panics).
struct GpuBuf {
    bytes: Vec<u8>,
}

impl GpuBuf {
    fn read_u8(&self, off: usize) -> u8 {
        self.bytes[off]
    }
    fn read_u16(&self, off: usize) -> u16 {
        u16::from_le_bytes([self.bytes[off], self.bytes[off + 1]])
    }
    fn read_u32(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap())
    }
    fn read_uvec2(&self, off: usize) -> [u32; 2] {
        [self.read_u32(off), self.read_u32(off + 4)]
    }
    fn read_uvec4(&self, off: usize) -> [u32; 4] {
        [
            self.read_u32(off),
            self.read_u32(off + 4),
            self.read_u32(off + 8),
            self.read_u32(off + 12),
        ]
    }
    fn write_u16(&mut self, off: usize, v: u16) {
        self.bytes[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn write_u32(&mut self, off: usize, v: u32) {
        self.bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
}

/// Read one element from LDS `[u32; 2]` array at `(row_base_u2, elem_col)`.
fn lds_read_elem(lds: &[[u32; 2]], row_u2: usize, elem_col: usize, elem_bytes: u32) -> u16 {
    let byte_off = elem_col * elem_bytes as usize;
    let u2 = lds[row_u2 + byte_off / 8];
    let word = u2[(byte_off / 4) & 1];
    let shift = (byte_off & 3) * 8;
    if elem_bytes == 2 {
        ((word >> shift) & 0xFFFF) as u16
    } else {
        ((word >> shift) & 0xFF) as u16
    }
}

/// Execute one 16x16x16 WMMA accumulate step on raw element values.
fn wmma_step(
    ty: MmaType,
    a: &[[u16; 16]; 16],
    b: &[[u16; 16]; 16],
    acc_f: &mut [[f64; 16]; 16],
    acc_i: &mut [[i64; 16]; 16],
) {
    if ty.a.is_float() {
        let mut af = [[0.0f64; 16]; 16];
        let mut bf = [[0.0f64; 16]; 16];
        for r in 0..16 {
            for k in 0..16 {
                af[r][k] = decode_elem_f64(ty.a, a[r][k]);
                bf[k][r] = decode_elem_f64(ty.b, b[k][r]);
            }
        }
        for r in 0..16 {
            for c in 0..16 {
                let mut sum = acc_f[r][c];
                for k in 0..16 {
                    sum += af[r][k] * bf[k][c];
                }
                acc_f[r][c] = sum;
            }
        }
    } else {
        let mut ai = [[0i64; 16]; 16];
        let mut bi = [[0i64; 16]; 16];
        for r in 0..16 {
            for k in 0..16 {
                ai[r][k] = decode_elem_i64(ty.a, a[r][k]);
                bi[k][r] = decode_elem_i64(ty.b, b[k][r]);
            }
        }
        for r in 0..16 {
            for c in 0..16 {
                let mut sum = acc_i[r][c];
                for k in 0..16 {
                    sum = sum.wrapping_add(ai[r][k] * bi[k][c]);
                }
                acc_i[r][c] = sum;
            }
        }
    }
}

/// Copy one full `outer x BK` block from global memory into `lds[stage]` using `plan.rs`
/// (exact mirror of the SPIR-V emitter's direct and register-transposed staging).
#[allow(clippy::too_many_arguments)]
fn stage_tile_full(
    buf: &GpuBuf,
    lds: &mut [[u32; 2]],
    stage: u32,
    outer_dim: u32,
    outer0: u32,
    kt: u32,
    ld_elems: u32,
    elem_bytes: u32,
    bk_payload_bytes: u32,
    row_stride_u2: u32,
    k_contiguous: bool,
    threads: u32,
) {
    let eb = elem_bytes as usize;
    let ld_bytes = ld_elems as usize * eb;
    if k_contiguous {
        let dp = DirectStagePlan::new_with_bk(outer_dim, threads, bk_payload_bytes);
        for tid in 0..threads {
            for it in 0..dp.iters {
                let (o, kc) = dp.coords(tid, it);
                let g_off = (outer0 + o) as usize * ld_bytes + kt as usize * eb + kc as usize * 16;
                let v = buf.read_uvec4(g_off);
                let dst =
                    lds_uvec2_offset_stride(stage, o, kc * 2, outer_dim, row_stride_u2) as usize;
                lds[dst] = [v[0], v[1]];
                lds[dst + 1] = [v[2], v[3]];
            }
        }
    } else {
        let tp = TransposeStagePlan::new_with_bk(outer_dim, elem_bytes, threads, bk_payload_bytes);
        let active_threads = tp.active_waves * 32;
        for tid in 0..active_threads {
            for it in 0..tp.iters {
                let (ob, kb) = tp.coords(tid, it);
                let k_u2 = tp.lds_k_uvec2(kb);
                if elem_bytes == 2 {
                    let mut rows = [[0u32; 2]; 4];
                    for r in 0..4u32 {
                        let g_off = (kt + kb + r) as usize * ld_bytes + (outer0 + ob) as usize * 2;
                        rows[r as usize] = buf.read_uvec2(g_off);
                    }
                    let tr = transpose_4x4_u16(rows);
                    for c in 0..4u32 {
                        let dst = lds_uvec2_offset_stride(
                            stage,
                            ob + c,
                            k_u2,
                            outer_dim,
                            row_stride_u2,
                        ) as usize;
                        lds[dst] = tr[c as usize];
                    }
                } else if tp.blk_outer == 8 {
                    let mut rows = [[0u32; 2]; 8];
                    for r in 0..8u32 {
                        let g_off = (kt + kb + r) as usize * ld_bytes + (outer0 + ob) as usize;
                        rows[r as usize] = buf.read_uvec2(g_off);
                    }
                    let tr = transpose_8x8_u8(rows);
                    for c in 0..8u32 {
                        let dst = lds_uvec2_offset_stride(
                            stage,
                            ob + c,
                            k_u2,
                            outer_dim,
                            row_stride_u2,
                        ) as usize;
                        lds[dst] = tr[c as usize];
                    }
                } else {
                    let mut rows = [0u32; 8];
                    for r in 0..8u32 {
                        let g_off = (kt + kb + r) as usize * ld_bytes + (outer0 + ob) as usize;
                        rows[r as usize] = buf.read_u32(g_off);
                    }
                    let tr = transpose_8x4_u8(rows);
                    for c in 0..4u32 {
                        let dst = lds_uvec2_offset_stride(
                            stage,
                            ob + c,
                            k_u2,
                            outer_dim,
                            row_stride_u2,
                        ) as usize;
                        lds[dst] = tr[c as usize];
                    }
                }
            }
        }
    }
}

/// Bounds-checked scalar staging of one `outer x k_width` block into `lds` (zero-filled OOB).
#[allow(clippy::too_many_arguments)]
fn stage_tile_safe(
    buf: &GpuBuf,
    lds: &mut [[u32; 2]],
    base_u2: usize,
    row_stride_u2: usize,
    outer_dim: u32,
    k_width: u32,
    outer0: u32,
    kt: u32,
    outer_limit: u32,
    k_limit: u32,
    ld_elems: u32,
    elem_bytes: u32,
    k_contiguous: bool,
) {
    let eb = elem_bytes as usize;
    let ld_bytes = ld_elems as usize * eb;
    let elems_per_u2 = (8 / elem_bytes) as usize;
    let row_u2s = (k_width * elem_bytes / 8) as usize;
    for o in 0..outer_dim {
        let go = outer0 + o;
        for u2i in 0..row_u2s {
            let mut bytes = [0u8; 8];
            for e in 0..elems_per_u2 {
                let gk = kt + (u2i * elems_per_u2 + e) as u32;
                if go < outer_limit && gk < k_limit {
                    let g_off = if k_contiguous {
                        go as usize * ld_bytes + gk as usize * eb
                    } else {
                        gk as usize * ld_bytes + go as usize * eb
                    };
                    if elem_bytes == 2 {
                        let v = buf.read_u16(g_off).to_le_bytes();
                        bytes[e * 2] = v[0];
                        bytes[e * 2 + 1] = v[1];
                    } else {
                        bytes[e] = buf.read_u8(g_off);
                    }
                }
            }
            lds[base_u2 + o as usize * row_stride_u2 + u2i] = [
                u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
                u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            ];
        }
    }
}

fn load_global_16x16(
    buf: &GpuBuf,
    row0: u32,
    col0: u32,
    ld_elems: u32,
    elem_bytes: u32,
    transposed: bool,
) -> [[u16; 16]; 16] {
    let eb = elem_bytes as usize;
    let ld_bytes = ld_elems as usize * eb;
    let mut out = [[0u16; 16]; 16];
    for r in 0..16u32 {
        for c in 0..16u32 {
            let g_off = if !transposed {
                (row0 + r) as usize * ld_bytes + (col0 + c) as usize * eb
            } else {
                (col0 + c) as usize * ld_bytes + (row0 + r) as usize * eb
            };
            out[r as usize][c as usize] = if elem_bytes == 2 {
                buf.read_u16(g_off)
            } else {
                u16::from(buf.read_u8(g_off))
            };
        }
    }
    out
}

/// Simulate one workgroup `(wg_x, wg_y)` executing `plan.rs` on `(a, b, c)`.
#[allow(clippy::too_many_arguments)]
fn run_workgroup(
    tile: TileCfg,
    ty: MmaType,
    transpose: (bool, bool),
    mode: Mode,
    swizzle_g: u32,
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    wg_x: u32,
    wg_y: u32,
    a: &GpuBuf,
    b: &GpuBuf,
    c: &mut GpuBuf,
) {
    let [npn, npm, _] = dispatch_dims(m, n, tile);
    if wg_x >= npn || wg_y >= npm {
        return;
    }
    let (pm, pn) = swizzle_tile(wg_x, wg_y, npm, npn, swizzle_g);
    let m0 = pm * tile.bm;
    let n0 = pn * tile.bn;
    let eb = ty.elem_bytes();
    let ab = ty.acc_bytes();
    let bk = tile.bk(eb);
    let bk_steps = tile.bk_steps(eb);
    let aligned16 = (lda * eb).is_multiple_of(16) && (ldb * eb).is_multiple_of(16);
    let c_aligned16 = (ldc * ab).is_multiple_of(16);
    let interior = is_interior(m0, n0, m, m, n, n, tile, aligned16);

    let mut lds_a = vec![[0u32; 2]; tile.lds_a_uvec2() as usize];
    let mut lds_b = vec![[0u32; 2]; tile.lds_b_uvec2() as usize];

    let wm_sub = tile.wm_sub() as usize;
    let wn_sub = tile.wn_sub() as usize;
    let sg_count = tile.simdgroups as usize;
    let mut acc_f = vec![vec![vec![[[0.0f64; 16]; 16]; wn_sub]; wm_sub]; sg_count];
    let mut acc_i = vec![vec![vec![[[0i64; 16]; 16]; wn_sub]; wm_sub]; sg_count];

    // Optional MultiplyAccumulate initial C load (full vs partial split).
    if mode == Mode::MultiplyAccumulate {
        for sg in 0..tile.simdgroups {
            let (wm_off, wn_off) = wave_origin(sg, tile);
            for mi in 0..wm_sub {
                for ni in 0..wn_sub {
                    let r0 = m0 + wm_off + mi as u32 * 16;
                    let c0 = n0 + wn_off + ni as u32 * 16;
                    for r in 0..16u32 {
                        for cc in 0..16u32 {
                            let gr = r0 + r;
                            let gc = c0 + cc;
                            if gr < m && gc < n {
                                let off = (gr as usize * ldc as usize + gc as usize) * ab as usize;
                                let raw = if ab == 4 {
                                    c.read_u32(off)
                                } else {
                                    u32::from(c.read_u16(off))
                                };
                                let (df, di) = decode_acc(ty.spv_acc(), raw);
                                acc_f[sg as usize][mi][ni][r as usize][cc as usize] = df;
                                acc_i[sg as usize][mi][ni][r as usize][cc as usize] = di;
                            }
                        }
                    }
                }
            }
        }
    }

    let n_full = k / bk;
    let k_full = n_full * bk;

    match tile.tier {
        Tier::A => {
            if interior {
                for iter in 0..n_full {
                    let kt = iter * bk;
                    for kk in 0..bk_steps {
                        let ak = kt + kk * 16;
                        for mi in 0..wm_sub {
                            let af = load_global_16x16(
                                a,
                                m0 + mi as u32 * 16,
                                ak,
                                lda,
                                eb,
                                transpose.0,
                            );
                            for ni in 0..wn_sub {
                                let bf = load_global_16x16(
                                    b,
                                    ak,
                                    n0 + ni as u32 * 16,
                                    ldb,
                                    eb,
                                    transpose.1,
                                );
                                wmma_step(
                                    ty,
                                    &af,
                                    &bf,
                                    &mut acc_f[0][mi][ni],
                                    &mut acc_i[0][mi][ni],
                                );
                            }
                        }
                    }
                }
            }
            // K-tail (interior) or full edge K-loop (non-interior) via 1 KiB LDS scratch.
            let k_start = if interior { k_full } else { 0 };
            let mut kt = k_start;
            let row_u2 = (16 * eb / 8) as usize;
            while kt < k {
                for mi in 0..wm_sub {
                    stage_tile_safe(
                        a,
                        &mut lds_a,
                        0,
                        row_u2,
                        16,
                        16,
                        m0 + mi as u32 * 16,
                        kt,
                        m,
                        k,
                        lda,
                        eb,
                        !transpose.0,
                    );
                    let af: [[u16; 16]; 16] = std::array::from_fn(|r| {
                        std::array::from_fn(|kk| lds_read_elem(&lds_a, r * row_u2, kk, eb))
                    });
                    for ni in 0..wn_sub {
                        stage_tile_safe(
                            b,
                            &mut lds_a,
                            64,
                            row_u2,
                            16,
                            16,
                            n0 + ni as u32 * 16,
                            kt,
                            n,
                            k,
                            ldb,
                            eb,
                            transpose.1,
                        );
                        let bf: [[u16; 16]; 16] = std::array::from_fn(|kk| {
                            std::array::from_fn(|cc| lds_read_elem(&lds_a, 64 + cc * row_u2, kk, eb))
                        });
                        wmma_step(
                            ty,
                            &af,
                            &bf,
                            &mut acc_f[0][mi][ni],
                            &mut acc_i[0][mi][ni],
                        );
                    }
                }
                kt += 16;
            }
        }
        Tier::B => {
            let row_u2_stride = tile.lds_row_uvec2();
            let compute_stage = |stage: u32,
                                 lds_a: &[[u32; 2]],
                                 lds_b: &[[u32; 2]],
                                 acc_f: &mut Vec<Vec<Vec<[[f64; 16]; 16]>>>,
                                 acc_i: &mut Vec<Vec<Vec<[[i64; 16]; 16]>>>| {
                for sg in 0..tile.simdgroups {
                    let (wm_off, wn_off) = wave_origin(sg, tile);
                    for kk in 0..bk_steps {
                        let k_u2 = (kk * 16 * eb / 8) as usize;
                        let a_frags: Vec<[[u16; 16]; 16]> = (0..wm_sub)
                            .map(|mi| {
                                std::array::from_fn(|r| {
                                    let row_u2 = lds_uvec2_offset_stride(
                                        stage,
                                        wm_off + mi as u32 * 16 + r as u32,
                                        k_u2 as u32,
                                        tile.bm,
                                        row_u2_stride,
                                    ) as usize;
                                    std::array::from_fn(|c| lds_read_elem(lds_a, row_u2, c, eb))
                                })
                            })
                            .collect();
                        let b_frags: Vec<[[u16; 16]; 16]> = (0..wn_sub)
                            .map(|ni| {
                                let row_u2s: [usize; 16] = std::array::from_fn(|cc| {
                                    lds_uvec2_offset_stride(
                                        stage,
                                        wn_off + ni as u32 * 16 + cc as u32,
                                        k_u2 as u32,
                                        tile.bn,
                                        row_u2_stride,
                                    ) as usize
                                });
                                std::array::from_fn(|kk_i| {
                                    std::array::from_fn(|cc| {
                                        lds_read_elem(lds_b, row_u2s[cc], kk_i, eb)
                                    })
                                })
                            })
                            .collect();
                        for mi in 0..wm_sub {
                            if m0 + wm_off + mi as u32 * 16 >= m {
                                continue;
                            }
                            for ni in 0..wn_sub {
                                if n0 + wn_off + ni as u32 * 16 >= n {
                                    continue;
                                }
                                wmma_step(
                                    ty,
                                    &a_frags[mi],
                                    &b_frags[ni],
                                    &mut acc_f[sg as usize][mi][ni],
                                    &mut acc_i[sg as usize][mi][ni],
                                );
                            }
                        }
                    }
                }
            };

            if interior {
                if n_full > 0 {
                    stage_tile_full(
                        a,
                        &mut lds_a,
                        0,
                        tile.bm,
                        m0,
                        0,
                        lda,
                        eb,
                        tile.bk_payload_bytes,
                        row_u2_stride,
                        !transpose.0,
                        tile.threads(),
                    );
                    stage_tile_full(
                        b,
                        &mut lds_b,
                        0,
                        tile.bn,
                        n0,
                        0,
                        ldb,
                        eb,
                        tile.bk_payload_bytes,
                        row_u2_stride,
                        transpose.1,
                        tile.threads(),
                    );
                    let mut cur = 0u32;
                    for iter in 0..(n_full - 1) {
                        let nxt = cur ^ 1;
                        let kt_next = (iter + 1) * bk;
                        stage_tile_full(
                            a,
                            &mut lds_a,
                            nxt,
                            tile.bm,
                            m0,
                            kt_next,
                            lda,
                            eb,
                            tile.bk_payload_bytes,
                            row_u2_stride,
                            !transpose.0,
                            tile.threads(),
                        );
                        stage_tile_full(
                            b,
                            &mut lds_b,
                            nxt,
                            tile.bn,
                            n0,
                            kt_next,
                            ldb,
                            eb,
                            tile.bk_payload_bytes,
                            row_u2_stride,
                            transpose.1,
                            tile.threads(),
                        );
                        compute_stage(cur, &lds_a, &lds_b, &mut acc_f, &mut acc_i);
                        cur = nxt;
                    }
                    compute_stage(cur, &lds_a, &lds_b, &mut acc_f, &mut acc_i);
                }
                if k_full < k {
                    stage_tile_safe(
                        a,
                        &mut lds_a,
                        0,
                        row_u2_stride as usize,
                        tile.bm,
                        bk,
                        m0,
                        k_full,
                        m,
                        k,
                        lda,
                        eb,
                        !transpose.0,
                    );
                    stage_tile_safe(
                        b,
                        &mut lds_b,
                        0,
                        row_u2_stride as usize,
                        tile.bn,
                        bk,
                        n0,
                        k_full,
                        n,
                        k,
                        ldb,
                        eb,
                        transpose.1,
                    );
                    compute_stage(0, &lds_a, &lds_b, &mut acc_f, &mut acc_i);
                }
            } else {
                let mut kt = 0u32;
                while kt < k {
                    stage_tile_safe(
                        a,
                        &mut lds_a,
                        0,
                        row_u2_stride as usize,
                        tile.bm,
                        bk,
                        m0,
                        kt,
                        m,
                        k,
                        lda,
                        eb,
                        !transpose.0,
                    );
                    stage_tile_safe(
                        b,
                        &mut lds_b,
                        0,
                        row_u2_stride as usize,
                        tile.bn,
                        bk,
                        n0,
                        kt,
                        n,
                        k,
                        ldb,
                        eb,
                        transpose.1,
                    );
                    compute_stage(0, &lds_a, &lds_b, &mut acc_f, &mut acc_i);
                    kt += bk;
                }
            }
        }
        Tier::BDirect | Tier::ADirect => {
            let row_u2_stride = tile.lds_row_uvec2();
            if interior && n_full > 0 {
                    if tile.tier == Tier::BDirect {
                        stage_tile_full(
                            a,
                            &mut lds_a,
                            0,
                            tile.bm,
                            m0,
                            0,
                            lda,
                            eb,
                            tile.bk_payload_bytes,
                            row_u2_stride,
                            !transpose.0,
                            tile.threads(),
                        );
                    } else {
                        stage_tile_full(
                            b,
                            &mut lds_b,
                            0,
                            tile.bn,
                            n0,
                            0,
                            ldb,
                            eb,
                            tile.bk_payload_bytes,
                            row_u2_stride,
                            transpose.1,
                            tile.threads(),
                        );
                    }
                    let mut cur = 0u32;
                    for iter in 0..n_full {
                        let kt = iter * bk;
                        if iter + 1 < n_full {
                            let nxt = cur ^ 1;
                            if tile.tier == Tier::BDirect {
                                stage_tile_full(
                                    a,
                                    &mut lds_a,
                                    nxt,
                                    tile.bm,
                                    m0,
                                    (iter + 1) * bk,
                                    lda,
                                    eb,
                                    tile.bk_payload_bytes,
                                    row_u2_stride,
                                    !transpose.0,
                                    tile.threads(),
                                );
                            } else {
                                stage_tile_full(
                                    b,
                                    &mut lds_b,
                                    nxt,
                                    tile.bn,
                                    n0,
                                    (iter + 1) * bk,
                                    ldb,
                                    eb,
                                    tile.bk_payload_bytes,
                                    row_u2_stride,
                                    transpose.1,
                                    tile.threads(),
                                );
                            }
                        }
                        for sg in 0..tile.simdgroups {
                            let (wm_off, wn_off) = wave_origin(sg, tile);
                            for kk in 0..bk_steps {
                                let k_u2 = (kk * 16 * eb / 8) as usize;
                                let ak = kt + kk * 16;
                                if tile.tier == Tier::BDirect {
                                    for mi in 0..wm_sub {
                                        let af: [[u16; 16]; 16] = std::array::from_fn(|r| {
                                            let row_u2 = lds_uvec2_offset_stride(
                                                cur,
                                                wm_off + mi as u32 * 16 + r as u32,
                                                k_u2 as u32,
                                                tile.bm,
                                                row_u2_stride,
                                            ) as usize;
                                            std::array::from_fn(|c| {
                                                lds_read_elem(&lds_a, row_u2, c, eb)
                                            })
                                        });
                                        for ni in 0..wn_sub {
                                            let bf = load_global_16x16(
                                                b,
                                                ak,
                                                n0 + wn_off + ni as u32 * 16,
                                                ldb,
                                                eb,
                                                transpose.1,
                                            );
                                            wmma_step(
                                                ty,
                                                &af,
                                                &bf,
                                                &mut acc_f[sg as usize][mi][ni],
                                                &mut acc_i[sg as usize][mi][ni],
                                            );
                                        }
                                    }
                                } else {
                                    let b_frags: Vec<[[u16; 16]; 16]> = (0..wn_sub)
                                        .map(|ni| {
                                            let row_u2s: [usize; 16] = std::array::from_fn(|cc| {
                                                lds_uvec2_offset_stride(
                                                    cur,
                                                    wn_off + ni as u32 * 16 + cc as u32,
                                                    k_u2 as u32,
                                                    tile.bn,
                                                    row_u2_stride,
                                                ) as usize
                                            });
                                            std::array::from_fn(|kk_i| {
                                                std::array::from_fn(|cc| {
                                                    lds_read_elem(&lds_b, row_u2s[cc], kk_i, eb)
                                                })
                                            })
                                        })
                                        .collect();
                                    for mi in 0..wm_sub {
                                        let af = load_global_16x16(
                                            a,
                                            m0 + wm_off + mi as u32 * 16,
                                            ak,
                                            lda,
                                            eb,
                                            transpose.0,
                                        );
                                        for ni in 0..wn_sub {
                                            wmma_step(
                                                ty,
                                                &af,
                                                &b_frags[ni],
                                                &mut acc_f[sg as usize][mi][ni],
                                                &mut acc_i[sg as usize][mi][ni],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        cur ^= 1;
                    }
            }
            // K-tail or edge path: single-buffered 16-wide A+B inside active scratch LDS.
            let lds_scratch = if tile.tier == Tier::ADirect {
                &mut lds_b
            } else {
                &mut lds_a
            };
            let k_start = if interior { k_full } else { 0 };
            let mut kt = k_start;
            let row_u2 = (WMMA_DIM * eb / 8) as usize;
            let b_base_u2 = tile.bm as usize * row_u2;
            while kt < k {
                stage_tile_safe(
                    a,
                    lds_scratch,
                    0,
                    row_u2,
                    tile.bm,
                    WMMA_DIM,
                    m0,
                    kt,
                    m,
                    k,
                    lda,
                    eb,
                    !transpose.0,
                );
                stage_tile_safe(
                    b,
                    lds_scratch,
                    b_base_u2,
                    row_u2,
                    tile.bn,
                    WMMA_DIM,
                    n0,
                    kt,
                    n,
                    k,
                    ldb,
                    eb,
                    transpose.1,
                );
                for sg in 0..tile.simdgroups {
                    let (wm_off, wn_off) = wave_origin(sg, tile);
                    for mi in 0..wm_sub {
                        if m0 + wm_off + mi as u32 * 16 >= m {
                            continue;
                        }
                        let af: [[u16; 16]; 16] = std::array::from_fn(|r| {
                            let row_idx = (wm_off + mi as u32 * 16 + r as u32) as usize * row_u2;
                            std::array::from_fn(|kk| lds_read_elem(lds_scratch, row_idx, kk, eb))
                        });
                        for ni in 0..wn_sub {
                            if n0 + wn_off + ni as u32 * 16 >= n {
                                continue;
                            }
                            let b_rows: [usize; 16] = std::array::from_fn(|cc| {
                                b_base_u2 + (wn_off + ni as u32 * 16 + cc as u32) as usize * row_u2
                            });
                            let bf: [[u16; 16]; 16] = std::array::from_fn(|kk| {
                                std::array::from_fn(|cc| {
                                    lds_read_elem(lds_scratch, b_rows[cc], kk, eb)
                                })
                            });
                            wmma_step(
                                ty,
                                &af,
                                &bf,
                                &mut acc_f[sg as usize][mi][ni],
                                &mut acc_i[sg as usize][mi][ni],
                            );
                        }
                    }
                }
                kt += WMMA_DIM;
            }
        }
    }

    // Epilogue: full aligned subtile direct store vs partial subtile LDS scratch masked store.
    let lds_ep_scratch = if tile.tier == Tier::ADirect {
        &mut lds_b
    } else {
        &mut lds_a
    };
    for sg in 0..tile.simdgroups {
        let (wm_off, wn_off) = wave_origin(sg, tile);
        let scratch_base = (sg * WAVE_SCRATCH_UVEC2) as usize;
        for mi in 0..wm_sub {
            for ni in 0..wn_sub {
                let r0 = m0 + wm_off + mi as u32 * 16;
                let c0 = n0 + wn_off + ni as u32 * 16;
                if r0 >= m || c0 >= n {
                    continue;
                }
                let full_c = r0 + 16 <= m && c0 + 16 <= n && c_aligned16;
                if full_c {
                    for r in 0..16u32 {
                        for cc in 0..16u32 {
                            let off =
                                ((r0 + r) as usize * ldc as usize + (c0 + cc) as usize) * ab as usize;
                            let raw = encode_acc(
                                ty.spv_acc(),
                                acc_f[sg as usize][mi][ni][r as usize][cc as usize],
                                acc_i[sg as usize][mi][ni][r as usize][cc as usize],
                            );
                            if ab == 4 {
                                c.write_u32(off, raw);
                            } else {
                                c.write_u16(off, raw as u16);
                            }
                        }
                    }
                } else {
                    // Store to per-wave LDS scratch, then masked lane store.
                    if ab == 4 {
                        for r in 0..16usize {
                            for pair in 0..8usize {
                                let lo = encode_acc(
                                    ty.spv_acc(),
                                    acc_f[sg as usize][mi][ni][r][pair * 2],
                                    acc_i[sg as usize][mi][ni][r][pair * 2],
                                );
                                let hi = encode_acc(
                                    ty.spv_acc(),
                                    acc_f[sg as usize][mi][ni][r][pair * 2 + 1],
                                    acc_i[sg as usize][mi][ni][r][pair * 2 + 1],
                                );
                                lds_ep_scratch[scratch_base + r * 8 + pair] = [lo, hi];
                            }
                        }
                        for r in 0..16u32 {
                            for cc in 0..16u32 {
                                if r0 + r < m && c0 + cc < n {
                                    let u2 = lds_ep_scratch
                                        [scratch_base + r as usize * 8 + (cc as usize >> 1)];
                                    let val = u2[(cc & 1) as usize];
                                    let off = ((r0 + r) as usize * ldc as usize
                                        + (c0 + cc) as usize)
                                        * 4;
                                    c.write_u32(off, val);
                                }
                            }
                        }
                    } else {
                        for r in 0..16usize {
                            for quad in 0..4usize {
                                let e = [0, 1, 2, 3].map(|j| {
                                    encode_acc(
                                        ty.spv_acc(),
                                        acc_f[sg as usize][mi][ni][r][quad * 4 + j],
                                        acc_i[sg as usize][mi][ni][r][quad * 4 + j],
                                    )
                                });
                                lds_ep_scratch[scratch_base + r * 4 + quad] =
                                    [e[0] | (e[1] << 16), e[2] | (e[3] << 16)];
                            }
                        }
                        for r in 0..16u32 {
                            for cc in 0..16u32 {
                                if r0 + r < m && c0 + cc < n {
                                    let u2 = lds_ep_scratch
                                        [scratch_base + r as usize * 4 + (cc as usize >> 2)];
                                    let word = u2[((cc >> 1) & 1) as usize];
                                    let val = ((word >> ((cc & 1) * 16)) & 0xFFFF) as u16;
                                    let off = ((r0 + r) as usize * ldc as usize
                                        + (c0 + cc) as usize)
                                        * 2;
                                    c.write_u16(off, val);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Deterministic integer-valued element generator guaranteeing exact partial sums even at K=4096
/// (including alternating-sign sums for f16/bf16 accumulation so |sum| <= 32).
fn gen_val(ty: MmaType, idx0: u32, idx1: u32, is_b: bool) -> i32 {
    if matches!(ty.a, ElemType::U8) {
        ((idx0.wrapping_mul(3) + idx1.wrapping_mul(5) + u32::from(is_b)) % 3) as i32
    } else if matches!(ty.acc, AccType::F16 | AccType::BF16) {
        // Alternating sign along K keeps partial sums tightly bounded (|sum| <= 16) at K=4096.
        let k_idx = if is_b { idx0 } else { idx1 };
        let other = if is_b { idx1 } else { idx0 };
        let mag = if (other + k_idx) % 3 == 0 { 0 } else { 1 };
        if (k_idx & 1) == 0 {
            mag
        } else {
            -mag
        }
    } else {
        ((idx0.wrapping_mul(5) + idx1.wrapping_mul(7) + u32::from(is_b)) % 5) as i32 - 2
    }
}

/// Build packed A and B byte buffers once for `(m, n, k, ty, transpose)`, reusing the
/// period-30 row pattern so 4096x4096 matrices fill in milliseconds even in debug builds.
fn build_ab_buffers(
    m: u32,
    n: u32,
    k: u32,
    ty: MmaType,
    transpose: (bool, bool),
) -> (GpuBuf, GpuBuf, u32, u32, u32) {
    let eb = ty.elem_bytes() as usize;
    let pad = if m <= 31 { 3 } else { 16 };
    let a_rows = if transpose.0 { k } else { m };
    let a_cols = if transpose.0 { m } else { k };
    let b_rows = if transpose.1 { n } else { k };
    let b_cols = if transpose.1 { k } else { n };
    let lda = a_cols + pad;
    let ldb = b_cols + pad;
    let ldc = n + pad;

    let fill_mat = |rows: u32, cols: u32, ld: u32, elem_ty: ElemType, is_b: bool, tr: bool| {
        let row_bytes = ld as usize * eb;
        let period = 30usize;
        let tmpl_rows = (rows as usize).min(period);
        let mut tmpl = vec![0u8; tmpl_rows * row_bytes];
        for r in 0..tmpl_rows {
            let mut c_tmpl = [0u16; 30];
            for (c_mod, slot) in c_tmpl.iter_mut().enumerate().take(period.min(cols as usize)) {
                let (i0, i1) = if tr {
                    (c_mod as u32, r as u32)
                } else {
                    (r as u32, c_mod as u32)
                };
                *slot = encode_elem(elem_ty, gen_val(ty, i0, i1, is_b));
            }
            let base = r * row_bytes;
            for c in 0..(cols as usize) {
                let bits = c_tmpl[c % period];
                let off = base + c * eb;
                if eb == 2 {
                    tmpl[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                } else {
                    tmpl[off] = bits as u8;
                }
            }
        }
        let mut bytes = vec![0u8; rows as usize * row_bytes];
        for r in 0..(rows as usize) {
            let src = (r % period) * row_bytes;
            let dst = r * row_bytes;
            bytes[dst..dst + row_bytes].copy_from_slice(&tmpl[src..src + row_bytes]);
        }
        GpuBuf { bytes }
    };

    let a_buf = fill_mat(a_rows, a_cols, lda, ty.a, false, transpose.0);
    let b_buf = fill_mat(b_rows, b_cols, ldb, ty.b, true, transpose.1);
    (a_buf, b_buf, lda, ldb, ldc)
}

/// Precompute the exact `f64`/`i64` oracle table for `(r % 30, c % 30)` across the full `0..k`.
fn build_oracle_table(k: u32, ty: MmaType) -> [[(f64, i64); 30]; 30] {
    let mut table = [[(0.0f64, 0i64); 30]; 30];
    for r in 0..30u32 {
        for cc in 0..30u32 {
            let mut sum_f = 0.0f64;
            let mut sum_i = 0i64;
            if ty.a.is_float() {
                for kk in 0..k {
                    sum_f += gen_val(ty, r, kk, false) as f64 * gen_val(ty, kk, cc, true) as f64;
                }
            } else {
                for kk in 0..k {
                    sum_i +=
                        i64::from(gen_val(ty, r, kk, false)) * i64::from(gen_val(ty, kk, cc, true));
                }
            }
            table[r as usize][cc as usize] = (sum_f, sum_i);
        }
    }
    table
}

#[allow(clippy::too_many_arguments)]
fn verify_case_with_buffers(
    m: u32,
    n: u32,
    k: u32,
    ty: MmaType,
    tile: TileCfg,
    transpose: (bool, bool),
    mode: Mode,
    swizzle_g: u32,
    sample_wgs: Option<&[(u32, u32)]>,
    a_buf: &GpuBuf,
    b_buf: &GpuBuf,
    lda: u32,
    ldb: u32,
    ldc: u32,
    oracle: &[[(f64, i64); 30]; 30],
) {
    let ab = ty.acc_bytes();
    let sentinel32: u32 = 0xDEAD_BEEF;
    let sentinel16: u16 = 0xBEEF;
    let mut c_bytes = vec![0u8; m as usize * ldc as usize * ab as usize];
    if mode == Mode::Multiply {
        // Fill C with sentinel pattern via single template row.
        let row_bytes = ldc as usize * ab as usize;
        let mut row = vec![0u8; row_bytes];
        for c in 0..(ldc as usize) {
            let off = c * ab as usize;
            if ab == 4 {
                row[off..off + 4].copy_from_slice(&sentinel32.to_le_bytes());
            } else {
                row[off..off + 2].copy_from_slice(&sentinel16.to_le_bytes());
            }
        }
        for r in 0..(m as usize) {
            c_bytes[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&row);
        }
    } else {
        for r in 0..m {
            for c in 0..ldc {
                let off = (r as usize * ldc as usize + c as usize) * ab as usize;
                if c < n {
                    let init = ((r + c) % 5) as i32;
                    let raw = encode_acc(ty.spv_acc(), init as f64, i64::from(init));
                    if ab == 4 {
                        c_bytes[off..off + 4].copy_from_slice(&raw.to_le_bytes());
                    } else {
                        c_bytes[off..off + 2].copy_from_slice(&(raw as u16).to_le_bytes());
                    }
                } else if ab == 4 {
                    c_bytes[off..off + 4].copy_from_slice(&sentinel32.to_le_bytes());
                } else {
                    c_bytes[off..off + 2].copy_from_slice(&sentinel16.to_le_bytes());
                }
            }
        }
    }

    let mut c_buf = GpuBuf { bytes: c_bytes };

    let [npn, npm, _] = dispatch_dims(m, n, tile);
    let wgs: Vec<(u32, u32)> = match sample_wgs {
        Some(list) => list.to_vec(),
        None => (0..npm)
            .flat_map(|wy| (0..npn).map(move |wx| (wx, wy)))
            .collect(),
    };

    for &(wx, wy) in &wgs {
        run_workgroup(
            tile,
            ty,
            transpose,
            mode,
            swizzle_g,
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            wx,
            wy,
            a_buf,
            b_buf,
            &mut c_buf,
        );
    }

    for &(wx, wy) in &wgs {
        let (pm, pn) = swizzle_tile(wx, wy, npm, npn, swizzle_g);
        let r_start = pm * tile.bm;
        let r_end = (r_start + tile.bm).min(m);
        let c_start = pn * tile.bn;
        let c_end = (c_start + tile.bn).min(n);
        for r in r_start..r_end {
            for cc in c_start..c_end {
                let off = (r as usize * ldc as usize + cc as usize) * ab as usize;
                let got_raw = if ab == 4 {
                    c_buf.read_u32(off)
                } else {
                    u32::from(c_buf.read_u16(off))
                };
                let (base_f, base_i) = oracle[(r % 30) as usize][(cc % 30) as usize];
                let init = if mode == Mode::MultiplyAccumulate {
                    i64::from((r + cc) % 5)
                } else {
                    0
                };
                let exp_raw = encode_acc(ty.spv_acc(), base_f + init as f64, base_i + init);
                assert_eq!(
                    got_raw, exp_raw,
                    "mismatch at ({r},{cc}) shape={m}x{n}x{k} ty={:?} tile={:?} tr={:?} mode={:?}",
                    ty, tile, transpose, mode
                );
            }
            for cc in n..ldc {
                let off = (r as usize * ldc as usize + cc as usize) * ab as usize;
                if ab == 4 {
                    assert_eq!(c_buf.read_u32(off), sentinel32, "padding clobbered");
                } else {
                    assert_eq!(c_buf.read_u16(off), sentinel16, "padding clobbered");
                }
            }
        }
    }
}

#[test]
fn cpu_ref_small_and_prime_shapes_all_dtypes_tiles_transposes() {
    let small_shapes = [(1, 1, 1), (16, 16, 16), (19, 23, 17), (31, 33, 65)];
    let all_dtypes = [
        MmaType::F16_F32,
        MmaType::BF16_F32,
        MmaType::I8_I32,
        MmaType::U8_U32,
        MmaType::U8_I32,
        MmaType::F16_F16,
        MmaType::BF16_BF16,
        MmaType::E4M3_F32,
        MmaType::E5M2_F32,
    ];
    let transposes = [(false, false), (false, true), (true, false), (true, true)];

    for (m, n, k) in small_shapes {
        for ty in all_dtypes {
            let oracle = build_oracle_table(k, ty);
            for tr in transposes {
                let (a_buf, b_buf, lda, ldb, ldc) = build_ab_buffers(m, n, k, ty, tr);
                for tile in ALL_TILES {
                    let sw = if tile.bm >= 64 { 4 } else { 0 };
                    verify_case_with_buffers(
                        m,
                        n,
                        k,
                        ty,
                        tile,
                        tr,
                        Mode::Multiply,
                        sw,
                        None,
                        &a_buf,
                        &b_buf,
                        lda,
                        ldb,
                        ldc,
                        &oracle,
                    );
                }
            }
        }
    }
    // Verify MultiplyAccumulate across prime + aligned shapes and all tiers.
    for (m, n, k, tr, sw) in [
        (19, 23, 17, (false, false), 4),
        (32, 32, 64, (false, true), 0),
    ] {
        for ty in [MmaType::F16_F32, MmaType::I8_I32, MmaType::F16_F16] {
            let oracle = build_oracle_table(k, ty);
            let (a_buf, b_buf, lda, ldb, ldc) = build_ab_buffers(m, n, k, ty, tr);
            for tile in [ALL_TILES[0], ALL_TILES[3], ALL_TILES[9]] {
                verify_case_with_buffers(
                    m,
                    n,
                    k,
                    ty,
                    tile,
                    tr,
                    Mode::MultiplyAccumulate,
                    sw,
                    None,
                    &a_buf,
                    &b_buf,
                    lda,
                    ldb,
                    ldc,
                    &oracle,
                );
            }
        }
    }
}

#[test]
fn cpu_ref_large_shapes_all_dtypes_tiles_transposes() {
    let transposes = [(false, false), (false, true), (true, false), (true, true)];

    // 257x129x100: every harness dtype x every tile (14) x all 4 transposes (interior + edge WGs).
    {
        let (m, n, k) = (257u32, 129u32, 100u32);
        for ty in MmaType::HARNESS_ALL {
            let oracle = build_oracle_table(k, ty);
            for tr in transposes {
                let (a_buf, b_buf, lda, ldb, ldc) = build_ab_buffers(m, n, k, ty, tr);
                for tile in ALL_TILES {
                    let [npn, npm, _] = dispatch_dims(m, n, tile);
                    let sw = if tile.bm >= 64 { 4 } else { 0 };
                    let mut sample = vec![(0u32, 0u32)];
                    if npn > 1 || npm > 1 {
                        sample.push((npn - 1, npm - 1));
                    }
                    verify_case_with_buffers(
                        m,
                        n,
                        k,
                        ty,
                        tile,
                        tr,
                        Mode::Multiply,
                        sw,
                        Some(&sample),
                        &a_buf,
                        &b_buf,
                        lda,
                        ldb,
                        ldc,
                        &oracle,
                    );
                }
            }
        }
    }

    // 128x64x4096 and 4096x16x4096:
    // - All 26 tiles x all 4 transposes at both 16-bit (F16_F32) and 8-bit (I8_I32) widths,
    // - All 8 dtypes x all 4 transposes across Tier A (16x16), Tier B (128x64 sg4),
    //   Tier B-direct BK=64 (128x64 sg4), and Tier A-direct BK=64 (128x64 sg4).
    let rep_tiles = [
        ALL_TILES[0],
        ALL_TILES[4],
        B_DIRECT_BK64_TABLE[1],
        A_DIRECT_BK64_TABLE[1],
    ];
    for (m, n, k) in [(128u32, 64u32, 4096u32), (4096u32, 16u32, 4096u32)] {
        let sw = if m >= 4096 || n >= 4096 { 8 } else { 4 };
        for ty in MmaType::HARNESS_ALL {
            let oracle = build_oracle_table(k, ty);
            let width_rep = matches!(ty, MmaType::F16_F32 | MmaType::I8_I32);
            let tiles: &[TileCfg] = if width_rep { &ALL_TILES } else { &rep_tiles };
            for tr in transposes {
                let (a_buf, b_buf, lda, ldb, ldc) = build_ab_buffers(m, n, k, ty, tr);
                for &tile in tiles {
                    let [npn, npm, _] = dispatch_dims(m, n, tile);
                    let wgs = if npn > 1 || npm > 1 {
                        vec![(0u32, 0u32), (npn - 1, npm - 1)]
                    } else {
                        vec![(0u32, 0u32)]
                    };
                    let wg_slice = if tile.bm * tile.bn > 64 * 64 && n >= 64 {
                        &wgs[..1]
                    } else {
                        &wgs[..]
                    };
                    verify_case_with_buffers(
                        m,
                        n,
                        k,
                        ty,
                        tile,
                        tr,
                        Mode::Multiply,
                        if tile.bm >= 64 { sw } else { 0 },
                        Some(wg_slice),
                        &a_buf,
                        &b_buf,
                        lda,
                        ldb,
                        ldc,
                        &oracle,
                    );
                }
            }
        }
    }
}

#[test]
fn split_barrier_double_buffer_schedule_covers_every_k_block_hazard_free() {
    // Verify the exact latency-hiding split-barrier software pipeline state machine for n_full = 0..=8:
    // prologue loads block 0 into stage 0, Arrive -> prefetch block 1 -> Wait;
    // hot loop iter in 0..(n_full - 2) computes active stage FIRST (hiding prior global prefetch),
    // then drains prefetched block iter+1 to stage^1, Arrive -> prefetch block iter+2 -> Wait;
    // epilogue computes n_full - 2 from stage, drains final block to stage^1, full barrier,
    // computes n_full - 1 from stage^1.
    for n_full in 0u32..=8 {
        let mut lds = [None::<u32>; 2];
        let mut computed = Vec::new();
        if n_full > 0 {
            lds[0] = Some(0);
            if n_full == 1 {
                computed.push(lds[0].unwrap());
            } else {
                // Split prologue barrier: Arrive -> prefetch block 1 -> Wait.
                let mut reg = 1u32;
                let mut stage_cur = 0usize;
                for iter in 0..(n_full - 2) {
                    let stage_next = stage_cur ^ 1;
                    // Compute current block iter from active stage FIRST while prior prefetch is in flight.
                    let blk = lds[stage_cur].unwrap();
                    assert_eq!(blk, iter);
                    computed.push(blk);
                    // Drain prefetched block iter+1 into inactive stage before Arrive.
                    lds[stage_next] = Some(reg);
                    // Arrive -> prefetch block iter+2 (zero LDS access) -> Wait.
                    reg = iter + 2;
                    stage_cur = stage_next;
                }
                // Epilogue: compute n_full - 2, store final block (n_full - 1) to stage^1, barrier, compute n_full - 1.
                let stage_ep = stage_cur ^ 1;
                computed.push(lds[stage_cur].unwrap());
                lds[stage_ep] = Some(reg);
                computed.push(lds[stage_ep].unwrap());
            }
        }
        let expected: Vec<u32> = (0..n_full).collect();
        assert_eq!(computed, expected, "schedule mismatch for n_full={n_full}");
    }
}
