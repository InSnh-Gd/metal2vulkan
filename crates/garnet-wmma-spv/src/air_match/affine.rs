// SPDX-License-Identifier: LGPL-3.0-or-later
//! Affine integer expression evaluation for Metal 4 `matmul2d` slice origins and bias indices.

use metal2vulkan_air::intrinsics::AirIntrinsic;
use metal2vulkan_air::ir::{
    ArgIdx, BinOp, Body, Callee, CastOp, Const, InstId, InstKind, ModuleParts, Value,
};

use crate::Refuse;

/// Affine integer expression: `cx * tgid.x + cy * tgid.y + ck * loop_k + bias`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Affine {
    cx: i64,
    cy: i64,
    ck: i64,
    bias: i64,
}

impl Affine {
    pub(super) const fn konst(v: i64) -> Self {
        Self {
            cx: 0,
            cy: 0,
            ck: 0,
            bias: v,
        }
    }
    pub(super) const fn tgid_x() -> Self {
        Self {
            cx: 1,
            cy: 0,
            ck: 0,
            bias: 0,
        }
    }
    pub(super) const fn tgid_y() -> Self {
        Self {
            cx: 0,
            cy: 1,
            ck: 0,
            bias: 0,
        }
    }
    pub(super) const fn loop_k() -> Self {
        Self {
            cx: 0,
            cy: 0,
            ck: 1,
            bias: 0,
        }
    }
    pub(super) fn as_const(self) -> Option<i64> {
        (self.cx == 0 && self.cy == 0 && self.ck == 0).then_some(self.bias)
    }
    pub(super) fn add(self, o: Self) -> Option<Self> {
        Some(Self {
            cx: self.cx.checked_add(o.cx)?,
            cy: self.cy.checked_add(o.cy)?,
            ck: self.ck.checked_add(o.ck)?,
            bias: self.bias.checked_add(o.bias)?,
        })
    }
    pub(super) fn sub(self, o: Self) -> Option<Self> {
        Some(Self {
            cx: self.cx.checked_sub(o.cx)?,
            cy: self.cy.checked_sub(o.cy)?,
            ck: self.ck.checked_sub(o.ck)?,
            bias: self.bias.checked_sub(o.bias)?,
        })
    }
    pub(super) fn scale(self, s: i64) -> Option<Self> {
        Some(Self {
            cx: self.cx.checked_mul(s)?,
            cy: self.cy.checked_mul(s)?,
            ck: self.ck.checked_mul(s)?,
            bias: self.bias.checked_mul(s)?,
        })
    }
}

/// Raw parsed `matmul2d_descriptor` (allows `k == 0` as macOS 26 dynamic K).
pub(super) fn eval_const_int(
    parts: &ModuleParts,
    body: &Body,
    v: Value,
    depth: u32,
) -> Option<u64> {
    if depth == 0 {
        return None;
    }
    match v {
        Value::Const(c) => match parts.consts.get(c)?.value {
            Const::Int(x) => Some(x),
            _ => None,
        },
        Value::Arg(_) => None,
        Value::Inst(id) => {
            let inst = body.insts.get(id)?;
            match &inst.kind {
                InstKind::Call(c) => match c.callee {
                    Callee::Air {
                        op: AirIntrinsic::SimdgroupSize(_),
                        ..
                    } => Some(32),
                    _ => None,
                },
                InstKind::Cast {
                    op: CastOp::ZExt | CastOp::SExt | CastOp::Trunc,
                    v,
                } => eval_const_int(parts, body, *v, depth - 1),
                InstKind::BinOp { op, a, b, .. } => {
                    let av = eval_const_int(parts, body, *a, depth - 1)?;
                    let bv = eval_const_int(parts, body, *b, depth - 1)?;
                    match op {
                        BinOp::Add => Some(av.wrapping_add(bv)),
                        BinOp::Sub => Some(av.wrapping_sub(bv)),
                        BinOp::Mul => Some(av.wrapping_mul(bv)),
                        BinOp::Shl if bv < 64 => Some(av << bv),
                        BinOp::LShr if bv < 64 => Some(av >> bv),
                        _ => None,
                    }
                }
                _ => None,
            }
        }
    }
}

pub(super) fn eval_affine(
    parts: &ModuleParts,
    body: &Body,
    v: Value,
    tgid_arg: ArgIdx,
    loop_k_phi: Option<InstId>,
    depth: u32,
) -> Option<Affine> {
    if depth == 0 {
        return None;
    }
    match v {
        Value::Const(c) => match parts.consts.get(c)?.value {
            Const::Int(x) => Some(Affine::konst(x as i32 as i64)),
            _ => None,
        },
        Value::Arg(_) => None,
        Value::Inst(id) => {
            if Some(id) == loop_k_phi {
                return Some(Affine::loop_k());
            }
            let inst = body.insts.get(id)?;
            match &inst.kind {
                InstKind::ExtractElement { vec, idx } => {
                    if *vec != Value::Arg(tgid_arg) {
                        return None;
                    }
                    match eval_const_int(parts, body, *idx, depth - 1)? {
                        0 => Some(Affine::tgid_x()),
                        1 => Some(Affine::tgid_y()),
                        _ => None,
                    }
                }
                InstKind::Cast {
                    op: CastOp::ZExt | CastOp::SExt | CastOp::Trunc,
                    v,
                } => eval_affine(parts, body, *v, tgid_arg, loop_k_phi, depth - 1),
                InstKind::BinOp { op, a, b, .. } => {
                    let ea = eval_affine(parts, body, *a, tgid_arg, loop_k_phi, depth - 1)?;
                    let eb = eval_affine(parts, body, *b, tgid_arg, loop_k_phi, depth - 1)?;
                    match op {
                        BinOp::Add => ea.add(eb),
                        BinOp::Sub => ea.sub(eb),
                        BinOp::Mul => {
                            if let Some(s) = eb.as_const() {
                                ea.scale(s)
                            } else if let Some(s) = ea.as_const() {
                                eb.scale(s)
                            } else {
                                None
                            }
                        }
                        BinOp::Shl => {
                            let sh = eb.as_const()?;
                            if !(0..=30).contains(&sh) {
                                return None;
                            }
                            ea.scale(1i64 << sh)
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        }
    }
}

/// Verify that `bidx` evaluates to `tgid.x * bn + coord_col` (the global output column `n`).
pub(super) fn verify_bias_col_index(
    parts: &ModuleParts,
    body: &Body,
    bidx: Value,
    tgid_arg: ArgIdx,
    bn: i64,
    coord_col: InstId,
) -> Result<(), Refuse> {
    // Evaluate `bidx` treating `coord_col` as the loop_k slot (`ck == 1`, `cx == bn`, `cy == 0`, `bias == 0`).
    let aff = eval_affine(parts, body, bidx, tgid_arg, Some(coord_col), 16).ok_or_else(|| {
        Refuse::UnsupportedForm("1D bias index is not affine in (tgid.x, coord.x)".into())
    })?;
    if aff.cx == bn && aff.cy == 0 && aff.ck == 1 && aff.bias == 0 {
        Ok(())
    } else {
        Err(Refuse::UnsupportedForm(format!(
            "1D bias index ({aff:?}) must equal tgid.x * {bn} + coord.x"
        )))
    }
}
