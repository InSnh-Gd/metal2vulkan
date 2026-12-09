// SPDX-License-Identifier: LGPL-3.0-or-later
//! GFX12 `16x16x16` implicit-GEMM WMMA SPIR-V emitter and AIR matcher for Metal 4
//! `mpp::tensor_ops::convolution2d`.
//!
//! Supported shapes (`FP16`/`BF16`/`INT8`/`UINT8`, `groups == 1`, `nhwc`/`hwio`, direct or
//! cooperative destination with fused VGPR elementwise epilogues) lower directly onto hardware
//! `OpCooperativeMatrixMulAddKHR`. Unsupported shapes, `FP32`, `groups > 1`, or unrecognized
//! epilogues return `Err(Refuse::...)` so callers fall back to general plain-AIR lowering.

use crate::tile::{SUBGROUP_SIZE, WAVE_SCRATCH_UVEC2};
use crate::types::MmaType;
use crate::{BiasBinding, EpilogueOp, Mode, Refuse};

pub(super) const CONV_SG: u32 = 4;
pub(super) const CONV_LOCAL_X: u32 = CONV_SG * SUBGROUP_SIZE; // 128 threads (2x2 wave grid)
pub(super) const CONV_BM: u32 = 64; // 2 waves * 2 subtiles * 16 rows
pub(super) const CONV_BN: u32 = 64; // 2 waves * 2 subtiles * 16 cols
pub(super) const CONV_WM_SUB: u32 = 2; // 32 rows per wave (2x16)
pub(super) const CONV_WN_SUB: u32 = 2; // 32 cols per wave (2x16)
pub(super) const CONV_BK_BYTES: u32 = 64; // BK=32 for 16-bit, BK=64 for 8-bit
pub(super) const CONV_A_ROW_UVEC2: u32 = 9; // 72B padded stride (18 dwords, bank-conflict-free)

pub(super) const fn conv_bk(elem_bytes: u32) -> u32 {
    CONV_BK_BYTES / elem_bytes
}

pub(super) const fn conv_b_row_uvec2(elem_bytes: u32) -> u32 {
    (CONV_BN * elem_bytes) / 8 + 1 // 17 uvec2 (136B, 34 dwords) for 16-bit; 9 uvec2 (72B, 18 dwords) for 8-bit
}

/// Specification of a `convolution2d` implicit-GEMM WMMA kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conv2dSpec {
    pub entry: String,
    /// Set-0 Metal buffer slots for `[src, weights, dst]` 4D `GarnetTensorV1` descriptors.
    pub slots: [u32; 3],
    pub ty: MmaType,
    /// `[O, dst_W, dst_H, N]` (`-1` = dynamic, read from `dst` descriptor).
    pub dst_dims: [i32; 4],
    /// `[C, src_W, src_H, N]` (`-1` = dynamic, read from `src` descriptor).
    pub src_dims: [i32; 4],
    /// `[KW, KH]`.
    pub kernel: [u32; 2],
    /// `[stride_x, stride_y]`.
    pub strides: [u32; 2],
    /// `[dilation_x, dilation_y]`.
    pub dilations: [u32; 2],
    /// Signed spatial offset `[off_x, off_y]` (negative = zero padding).
    pub offset: [i32; 2],
    pub mode: Mode,
    /// Optional per-workgroup spatial slice step `[w_step, h_step, n_step]` multiplied by
    /// `WorkgroupId.{x,y,z}` and added to both `src` and `dst` spatial coordinates.
    pub tile_slice: Option<[u32; 3]>,
    /// Optional fused VGPR elementwise epilogue applied to the output channels before store.
    pub epilogue: Vec<EpilogueOp>,
}

impl Conv2dSpec {
    pub fn bias_binding(&self) -> Option<BiasBinding> {
        self.epilogue.iter().find_map(|op| match *op {
            EpilogueOp::Bias1D(b) => Some(b),
            _ => None,
        })
    }

    pub fn validate(&self) -> Result<(), Refuse> {
        self.ty.validate()?;
        if self.entry.is_empty() {
            return Err(Refuse::InvalidBindings("empty conv2d entry name".into()));
        }
        if self.slots.iter().any(|&s| s >= 31)
            || self.slots[0] == self.slots[1]
            || self.slots[0] == self.slots[2]
            || self.slots[1] == self.slots[2]
        {
            return Err(Refuse::InvalidBindings(format!(
                "conv2d tensor slots must be distinct and < 31, got {:?}",
                self.slots
            )));
        }
        if self.kernel[0] == 0
            || self.kernel[1] == 0
            || self.strides[0] == 0
            || self.strides[1] == 0
            || self.dilations[0] == 0
            || self.dilations[1] == 0
        {
            return Err(Refuse::UnsupportedForm(
                "conv2d kernel/stride/dilation must be positive".into(),
            ));
        }
        if self.dst_dims.iter().any(|&d| d == 0 || d < -1)
            || self.src_dims.iter().any(|&d| d == 0 || d < -1)
        {
            return Err(Refuse::UnsupportedForm(
                "conv2d dimensions must be positive or dynamic (-1)".into(),
            ));
        }
        let mut bias: Option<BiasBinding> = None;
        for &op in &self.epilogue {
            match op {
                EpilogueOp::AddScalarF32(b) | EpilogueOp::MulScalarF32(b) => {
                    if !self.ty.out.is_float() || f32::from_bits(b).is_nan() {
                        return Err(Refuse::UnsupportedForm(
                            "invalid float scalar epilogue op".into(),
                        ));
                    }
                }
                EpilogueOp::ClampF32 { lo_bits, hi_bits } => {
                    let lo = f32::from_bits(lo_bits);
                    let hi = f32::from_bits(hi_bits);
                    if !self.ty.out.is_float() || lo.is_nan() || hi.is_nan() || lo > hi {
                        return Err(Refuse::UnsupportedForm(
                            "invalid float clamp epilogue op".into(),
                        ));
                    }
                }
                EpilogueOp::SiLU | EpilogueOp::GeLUTanh | EpilogueOp::GeLUQuick => {
                    if !self.ty.out.is_float() {
                        return Err(Refuse::UnsupportedForm(
                            "float activation epilogue on integer accumulator".into(),
                        ));
                    }
                }
                EpilogueOp::AddScalarI32(_)
                | EpilogueOp::MulScalarI32(_)
                | EpilogueOp::ClampI32 { .. } => {
                    if self.ty.out.is_float() {
                        return Err(Refuse::UnsupportedForm(
                            "integer epilogue on float accumulator".into(),
                        ));
                    }
                }
                EpilogueOp::ReLU => {}
                EpilogueOp::Bias1D(b) => {
                    if b.slot >= 31 || self.slots.contains(&b.slot) {
                        return Err(Refuse::InvalidBindings(format!(
                            "conv2d bias slot {} collides with tensor slots {:?}",
                            b.slot, self.slots
                        )));
                    }
                    if let Some(prev) = bias {
                        if prev != b {
                            return Err(Refuse::UnsupportedForm(
                                "multiple distinct bias bindings in conv2d epilogue".into(),
                            ));
                        }
                    }
                    bias = Some(b);
                }
            }
        }
        Ok(())
    }

    /// Declared double-buffered LDS + per-wave epilogue scratch usage in bytes.
    pub fn lds_bytes(&self) -> u32 {
        let eb = self.ty.elem_bytes();
        let bk = conv_bk(eb);
        let a_u2 = 2 * CONV_BM * CONV_A_ROW_UVEC2;
        let b_u2 = 2 * bk * conv_b_row_uvec2(eb);
        let scratch_u2 = CONV_SG * WAVE_SCRATCH_UVEC2;
        (a_u2 + b_u2 + scratch_u2) * 8
    }

    pub fn local_size(&self) -> [u32; 3] {
        [CONV_LOCAL_X, 1, 1]
    }
}


#[cfg(feature = "air")]
pub mod air_match;
mod emit;
#[cfg(test)]
mod tests;

pub use emit::emit_conv2d;
