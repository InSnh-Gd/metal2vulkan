// SPDX-License-Identifier: LGPL-3.0-or-later
//! Fused VGPR elementwise epilogue pattern matcher for Metal 4 cooperative-tensor `matmul2d`.

use metal2vulkan_air::intrinsics::{
    AirIntrinsic, LlvmFloatOp, LlvmIntOp, LlvmIntrinsic, Math, MathFn, Sign,
};
use metal2vulkan_air::ir::{
    BinOp, Body, Callee, CastOp, Const, FloatPredicate, InstId, InstKind, IntPredicate,
    ModuleParts, Type, Value,
};

use super::affine::eval_const_int;
use crate::types::AccType;
use crate::{BiasBinding, EpilogueOp, Refuse};

fn eval_const_f32(parts: &ModuleParts, body: &Body, v: Value, depth: u32) -> Option<f32> {
    if depth == 0 {
        return None;
    }
    match v {
        Value::Const(c) => {
            let k = parts.consts.get(c)?;
            match (parts.types.get(k.ty)?, &k.value) {
                (Type::Float, Const::Float(bits)) => Some(f32::from_bits(*bits as u32)),
                (Type::Double, Const::Float(bits)) => Some(f64::from_bits(*bits) as f32),
                (Type::Half, Const::Float(bits)) => Some(f16_bits_to_f32(*bits as u16)),
                (Type::BFloat, Const::Float(bits)) => Some(f32::from_bits((*bits as u32) << 16)),
                _ => None,
            }
        }
        Value::Inst(id) => {
            let inst = body.insts.get(id)?;
            match inst.kind {
                InstKind::Cast {
                    op: CastOp::FPExt | CastOp::FPTrunc,
                    v: inner,
                } => eval_const_f32(parts, body, inner, depth - 1),
                InstKind::FNeg { v: inner, .. } => {
                    eval_const_f32(parts, body, inner, depth - 1).map(|x| -x)
                }
                _ => None,
            }
        }
        Value::Arg(_) => None,
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = u32::from(h & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * 2.0f32.powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let fexp = (u32::from(exp) + (127 - 15)) << 23;
    f32::from_bits(sign | fexp | (mant << 13))
}

fn strip_fp_casts(body: &Body, mut v: Value) -> Value {
    for _ in 0..4 {
        let Value::Inst(id) = v else {
            break;
        };
        match body.insts.get(id).map(|i| &i.kind) {
            Some(InstKind::Cast {
                op: CastOp::FPExt | CastOp::FPTrunc,
                v: inner,
            }) => v = *inner,
            _ => break,
        }
    }
    v
}

fn approx_eq(v: f32, target: f32, tol: f32) -> bool {
    (v - target).abs() <= tol
}

fn match_exp_call(body: &Body, v: Value) -> Option<Value> {
    let Value::Inst(id) = v else {
        return None;
    };
    let InstKind::Call(call) = &body.insts.get(id)?.kind else {
        return None;
    };
    let is_exp = matches!(
        call.callee,
        Callee::Air {
            op: AirIntrinsic::Math(Math { f: MathFn::Exp, .. }),
            ..
        }
    );
    if is_exp && call.args.len() == 1 {
        Some(call.args[0])
    } else {
        None
    }
}

fn match_tanh_call(body: &Body, v: Value) -> Option<Value> {
    let Value::Inst(id) = v else {
        return None;
    };
    let InstKind::Call(call) = &body.insts.get(id)?.kind else {
        return None;
    };
    let is_tanh = matches!(
        call.callee,
        Callee::Air {
            op: AirIntrinsic::Math(Math {
                f: MathFn::Tanh,
                ..
            }),
            ..
        }
    );
    if is_tanh && call.args.len() == 1 {
        Some(call.args[0])
    } else {
        None
    }
}

/// Match `1.0 + exp(k * x)` (or `exp(k * x) + 1.0`) returning `(x, k)` where `k = -1.0` (SiLU) or `-1.702` (GeLUQuick).
fn match_sigmoid_denom(parts: &ModuleParts, body: &Body, denom: Value) -> Option<(Value, f32)> {
    let Value::Inst(did) = denom else {
        return None;
    };
    let InstKind::BinOp {
        op: BinOp::FAdd,
        a,
        b,
        ..
    } = body.insts.get(did)?.kind
    else {
        return None;
    };
    let exp_v = if eval_const_f32(parts, body, a, 4).is_some_and(|c| approx_eq(c, 1.0, 1e-6)) {
        b
    } else if eval_const_f32(parts, body, b, 4).is_some_and(|c| approx_eq(c, 1.0, 1e-6)) {
        a
    } else {
        return None;
    };
    let arg = match_exp_call(body, exp_v)?;
    let Value::Inst(aid) = arg else {
        return None;
    };
    match body.insts.get(aid)?.kind {
        InstKind::FNeg { v, .. } => Some((v, -1.0)),
        InstKind::BinOp {
            op: BinOp::FSub,
            a: sa,
            b: sb,
            ..
        } if eval_const_f32(parts, body, sa, 4) == Some(0.0) => Some((sb, -1.0)),
        InstKind::BinOp {
            op: BinOp::FMul,
            a: ma,
            b: mb,
            ..
        } => {
            if let Some(c) = eval_const_f32(parts, body, ma, 4) {
                Some((mb, c))
            } else {
                eval_const_f32(parts, body, mb, 4).map(|c| (ma, c))
            }
        }
        _ => None,
    }
}

/// Match `1.0 + tanh(0.79788456 * (x + 0.044715 * x^3))` and return `x`.
fn match_gelu_one_plus_tanh(parts: &ModuleParts, body: &Body, v: Value) -> Option<Value> {
    let Value::Inst(id) = v else {
        return None;
    };
    let InstKind::BinOp {
        op: BinOp::FAdd,
        a,
        b,
        ..
    } = body.insts.get(id)?.kind
    else {
        return None;
    };
    let tanh_v = if eval_const_f32(parts, body, a, 4).is_some_and(|c| approx_eq(c, 1.0, 1e-6)) {
        b
    } else if eval_const_f32(parts, body, b, 4).is_some_and(|c| approx_eq(c, 1.0, 1e-6)) {
        a
    } else {
        return None;
    };
    let scaled = match_tanh_call(body, tanh_v)?;
    let Value::Inst(sid) = scaled else {
        return None;
    };
    let InstKind::BinOp {
        op: BinOp::FMul,
        a: sa,
        b: sb,
        ..
    } = body.insts.get(sid)?.kind
    else {
        return None;
    };
    let inner = if eval_const_f32(parts, body, sa, 4)
        .is_some_and(|c| approx_eq(c, 0.797_884_6, 1e-3))
    {
        sb
    } else if eval_const_f32(parts, body, sb, 4).is_some_and(|c| approx_eq(c, 0.797_884_6, 1e-3)) {
        sa
    } else {
        return None;
    };
    let Value::Inst(iid) = inner else {
        return None;
    };
    let InstKind::BinOp {
        op: BinOp::FAdd,
        a: ia,
        b: ib,
        ..
    } = body.insts.get(iid)?.kind
    else {
        return None;
    };
    let is_k_x3 = |term: Value, x: Value| -> bool {
        let Value::Inst(tid) = term else {
            return false;
        };
        let Some(InstKind::BinOp {
            op: BinOp::FMul,
            a: ta,
            b: tb,
            ..
        }) = body.insts.get(tid).map(|i| &i.kind)
        else {
            return false;
        };
        // Accept `(0.044715 * x^3)` or `(0.044715 * x) * x^2` or `(0.044715 * x^2) * x`.
        let is_x2 = |u: Value| -> bool {
            let Value::Inst(uid) = u else {
                return false;
            };
            matches!(
                body.insts.get(uid).map(|i| &i.kind),
                Some(InstKind::BinOp { op: BinOp::FMul, a, b, .. }) if *a == x && *b == x
            )
        };
        let is_x3 = |u: Value| -> bool {
            let Value::Inst(uid) = u else {
                return false;
            };
            matches!(
                body.insts.get(uid).map(|i| &i.kind),
                Some(InstKind::BinOp { op: BinOp::FMul, a, b, .. })
                    if (*a == x && is_x2(*b)) || (*b == x && is_x2(*a))
            )
        };
        let is_kx = |u: Value| -> bool {
            let Value::Inst(uid) = u else {
                return false;
            };
            matches!(
                body.insts.get(uid).map(|i| &i.kind),
                Some(InstKind::BinOp { op: BinOp::FMul, a, b, .. })
                    if (*a == x && eval_const_f32(parts, body, *b, 4).is_some_and(|c| approx_eq(c, 0.044_715, 1e-4)))
                    || (*b == x && eval_const_f32(parts, body, *a, 4).is_some_and(|c| approx_eq(c, 0.044_715, 1e-4)))
            )
        };
        let is_kx2 = |u: Value| -> bool {
            let Value::Inst(uid) = u else {
                return false;
            };
            matches!(
                body.insts.get(uid).map(|i| &i.kind),
                Some(InstKind::BinOp { op: BinOp::FMul, a, b, .. })
                    if (is_x2(*a) && eval_const_f32(parts, body, *b, 4).is_some_and(|c| approx_eq(c, 0.044_715, 1e-4)))
                    || (is_x2(*b) && eval_const_f32(parts, body, *a, 4).is_some_and(|c| approx_eq(c, 0.044_715, 1e-4)))
                    || (*a == x && is_kx(*b))
                    || (*b == x && is_kx(*a))
            )
        };
        (eval_const_f32(parts, body, *ta, 4).is_some_and(|c| approx_eq(c, 0.044_715, 1e-4))
            && is_x3(*tb))
            || (eval_const_f32(parts, body, *tb, 4).is_some_and(|c| approx_eq(c, 0.044_715, 1e-4))
                && is_x3(*ta))
            || (is_kx(*ta) && is_x2(*tb))
            || (is_kx(*tb) && is_x2(*ta))
            || (is_kx2(*ta) && *tb == x)
            || (is_kx2(*tb) && *ta == x)
    };
    if is_k_x3(ib, ia) {
        Some(ia)
    } else if is_k_x3(ia, ib) {
        Some(ib)
    } else {
        None
    }
}

/// Recursively recognize a pure elementwise epilogue expression rooted at `val` taking `load_id`
/// (and optional 1D `bias_ctx`) into an ordered `Vec<EpilogueOp>`. Fails closed on anything else.
pub(super) fn match_epilogue_expr(
    parts: &ModuleParts,
    body: &Body,
    val: Value,
    load_id: InstId,
    bias_ctx: Option<(InstId, BiasBinding)>,
    out_ty: AccType,
) -> Result<Vec<EpilogueOp>, Refuse> {
    match_epilogue_at(parts, body, val, load_id, bias_ctx, out_ty, 32)
}

fn match_epilogue_at(
    parts: &ModuleParts,
    body: &Body,
    val: Value,
    load_id: InstId,
    bias_ctx: Option<(InstId, BiasBinding)>,
    out_ty: AccType,
    depth: u32,
) -> Result<Vec<EpilogueOp>, Refuse> {
    if depth == 0 {
        return Err(Refuse::UnsupportedForm(
            "epilogue expression too deep".into(),
        ));
    }
    let v = if out_ty.is_float() {
        strip_fp_casts(body, val)
    } else {
        val
    };
    if v == Value::Inst(load_id) {
        return Ok(Vec::new());
    }
    let Value::Inst(id) = v else {
        return Err(Refuse::UnsupportedForm(
            "epilogue expression does not depend on cooperative accumulator".into(),
        ));
    };
    let inst = body
        .insts
        .get(id)
        .ok_or_else(|| Refuse::InvalidAir("epilogue inst out of range".into()))?;
    let rec =
        |sub: Value| match_epilogue_at(parts, body, sub, load_id, bias_ctx, out_ty, depth - 1);
    let is_bias =
        |u: Value| bias_ctx.is_some_and(|(bid, _)| strip_fp_casts(body, u) == Value::Inst(bid));

    match &inst.kind {
        InstKind::FNeg { v: sub, .. } => {
            let mut ops = rec(*sub)?;
            ops.push(EpilogueOp::MulScalarF32((-1.0f32).to_bits()));
            Ok(ops)
        }
        InstKind::BinOp { op, a, b, .. } => match op {
            BinOp::FAdd => {
                if let Some((_, bb)) = bias_ctx {
                    if is_bias(*a) {
                        let mut ops = rec(*b)?;
                        ops.push(EpilogueOp::Bias1D(bb));
                        return Ok(ops);
                    }
                    if is_bias(*b) {
                        let mut ops = rec(*a)?;
                        ops.push(EpilogueOp::Bias1D(bb));
                        return Ok(ops);
                    }
                }
                if let Some(c) = eval_const_f32(parts, body, *b, 4) {
                    let mut ops = rec(*a)?;
                    ops.push(EpilogueOp::AddScalarF32(c.to_bits()));
                    Ok(ops)
                } else if let Some(c) = eval_const_f32(parts, body, *a, 4) {
                    let mut ops = rec(*b)?;
                    ops.push(EpilogueOp::AddScalarF32(c.to_bits()));
                    Ok(ops)
                } else {
                    Err(Refuse::UnsupportedForm(
                        "non-constant binary fadd in epilogue".into(),
                    ))
                }
            }
            BinOp::FSub => {
                if let Some(c) = eval_const_f32(parts, body, *b, 4) {
                    let mut ops = rec(*a)?;
                    ops.push(EpilogueOp::AddScalarF32((-c).to_bits()));
                    Ok(ops)
                } else {
                    Err(Refuse::UnsupportedForm(
                        "non-constant fsub in epilogue".into(),
                    ))
                }
            }
            BinOp::FMul => {
                // Check GeLUTanh: `(0.5 * x) * (1 + tanh(...))` or `0.5 * (x * (1 + tanh(...)))`
                let try_gelu_pair = |lhs: Value, rhs: Value| -> Option<Value> {
                    let x = match_gelu_one_plus_tanh(parts, body, rhs)?;
                    let Value::Inst(lid) = lhs else {
                        return None;
                    };
                    if let Some(InstKind::BinOp {
                        op: BinOp::FMul,
                        a: ma,
                        b: mb,
                        ..
                    }) = body.insts.get(lid).map(|i| &i.kind)
                    {
                        if (*ma == x
                            && eval_const_f32(parts, body, *mb, 4)
                                .is_some_and(|c| approx_eq(c, 0.5, 1e-6)))
                            || (*mb == x
                                && eval_const_f32(parts, body, *ma, 4)
                                    .is_some_and(|c| approx_eq(c, 0.5, 1e-6)))
                        {
                            return Some(x);
                        }
                    }
                    None
                };
                if let Some(x) = try_gelu_pair(*a, *b).or_else(|| try_gelu_pair(*b, *a)) {
                    let mut ops = rec(x)?;
                    ops.push(EpilogueOp::GeLUTanh);
                    return Ok(ops);
                }
                // Check `0.5 * (x * (1 + tanh(...)))`
                let try_half_outer = |c_val: Value, prod: Value| -> Option<Value> {
                    if !eval_const_f32(parts, body, c_val, 4)
                        .is_some_and(|c| approx_eq(c, 0.5, 1e-6))
                    {
                        return None;
                    }
                    let Value::Inst(pid) = prod else {
                        return None;
                    };
                    let InstKind::BinOp {
                        op: BinOp::FMul,
                        a: pa,
                        b: pb,
                        ..
                    } = body.insts.get(pid)?.kind
                    else {
                        return None;
                    };
                    if match_gelu_one_plus_tanh(parts, body, pb) == Some(pa) {
                        Some(pa)
                    } else if match_gelu_one_plus_tanh(parts, body, pa) == Some(pb) {
                        Some(pb)
                    } else {
                        None
                    }
                };
                if let Some(x) = try_half_outer(*a, *b).or_else(|| try_half_outer(*b, *a)) {
                    let mut ops = rec(x)?;
                    ops.push(EpilogueOp::GeLUTanh);
                    return Ok(ops);
                }
                // Check SiLU / GeLUQuick written as `x * (1.0 / (1.0 + exp(k * x)))`.
                let try_mul_recip = |xv: Value, sig: Value| -> Option<(Value, EpilogueOp)> {
                    let Value::Inst(sid) = sig else {
                        return None;
                    };
                    let InstKind::BinOp {
                        op: BinOp::FDiv,
                        a: da,
                        b: db,
                        ..
                    } = body.insts.get(sid)?.kind
                    else {
                        return None;
                    };
                    if !eval_const_f32(parts, body, da, 4).is_some_and(|c| approx_eq(c, 1.0, 1e-6))
                    {
                        return None;
                    }
                    let (dx, k) = match_sigmoid_denom(parts, body, db)?;
                    if dx != xv {
                        return None;
                    }
                    if approx_eq(k, -1.0, 1e-6) {
                        Some((xv, EpilogueOp::SiLU))
                    } else if approx_eq(k, -1.702, 1e-3) {
                        Some((xv, EpilogueOp::GeLUQuick))
                    } else {
                        None
                    }
                };
                if let Some((x, act)) = try_mul_recip(*a, *b).or_else(|| try_mul_recip(*b, *a)) {
                    let mut ops = rec(x)?;
                    ops.push(act);
                    return Ok(ops);
                }
                if let Some(c) = eval_const_f32(parts, body, *b, 4) {
                    let mut ops = rec(*a)?;
                    ops.push(EpilogueOp::MulScalarF32(c.to_bits()));
                    Ok(ops)
                } else if let Some(c) = eval_const_f32(parts, body, *a, 4) {
                    let mut ops = rec(*b)?;
                    ops.push(EpilogueOp::MulScalarF32(c.to_bits()));
                    Ok(ops)
                } else {
                    Err(Refuse::UnsupportedForm(
                        "non-constant binary fmul in epilogue".into(),
                    ))
                }
            }
            BinOp::FDiv => {
                // SiLU: `x / (1 + exp(-x))` or GeLUQuick: `x / (1 + exp(-1.702 * x))`
                if let Some((dx, k)) = match_sigmoid_denom(parts, body, *b) {
                    if dx == *a {
                        if approx_eq(k, -1.0, 1e-6) {
                            let mut ops = rec(*a)?;
                            ops.push(EpilogueOp::SiLU);
                            return Ok(ops);
                        }
                        if approx_eq(k, -1.702, 1e-3) {
                            let mut ops = rec(*a)?;
                            ops.push(EpilogueOp::GeLUQuick);
                            return Ok(ops);
                        }
                    }
                }
                if let Some(c) = eval_const_f32(parts, body, *b, 4) {
                    if c != 0.0 && c.is_finite() {
                        let mut ops = rec(*a)?;
                        ops.push(EpilogueOp::MulScalarF32((1.0f32 / c).to_bits()));
                        return Ok(ops);
                    }
                }
                Err(Refuse::UnsupportedForm(
                    "unsupported fdiv in epilogue".into(),
                ))
            }
            BinOp::Add => {
                if let Some((_, bb)) = bias_ctx {
                    if is_bias(*a) {
                        let mut ops = rec(*b)?;
                        ops.push(EpilogueOp::Bias1D(bb));
                        return Ok(ops);
                    }
                    if is_bias(*b) {
                        let mut ops = rec(*a)?;
                        ops.push(EpilogueOp::Bias1D(bb));
                        return Ok(ops);
                    }
                }
                if let Some(c) = eval_const_int(parts, body, *b, 4) {
                    let mut ops = rec(*a)?;
                    ops.push(EpilogueOp::AddScalarI32(c as i32));
                    Ok(ops)
                } else if let Some(c) = eval_const_int(parts, body, *a, 4) {
                    let mut ops = rec(*b)?;
                    ops.push(EpilogueOp::AddScalarI32(c as i32));
                    Ok(ops)
                } else {
                    Err(Refuse::UnsupportedForm(
                        "non-constant int add in epilogue".into(),
                    ))
                }
            }
            BinOp::Sub => {
                if let Some(c) = eval_const_int(parts, body, *b, 4) {
                    let mut ops = rec(*a)?;
                    ops.push(EpilogueOp::AddScalarI32((c as i32).wrapping_neg()));
                    Ok(ops)
                } else {
                    Err(Refuse::UnsupportedForm(
                        "non-constant int sub in epilogue".into(),
                    ))
                }
            }
            BinOp::Mul => {
                if let Some(c) = eval_const_int(parts, body, *b, 4) {
                    let mut ops = rec(*a)?;
                    ops.push(EpilogueOp::MulScalarI32(c as i32));
                    Ok(ops)
                } else if let Some(c) = eval_const_int(parts, body, *a, 4) {
                    let mut ops = rec(*b)?;
                    ops.push(EpilogueOp::MulScalarI32(c as i32));
                    Ok(ops)
                } else {
                    Err(Refuse::UnsupportedForm(
                        "non-constant int mul in epilogue".into(),
                    ))
                }
            }
            _ => Err(Refuse::UnsupportedForm(format!(
                "unsupported epilogue binop {op:?}"
            ))),
        },
        InstKind::Select { c, t, f, .. } => {
            let Value::Inst(cid) = *c else {
                return Err(Refuse::UnsupportedForm("select with non-inst cond".into()));
            };
            let cinst = body
                .insts
                .get(cid)
                .ok_or_else(|| Refuse::InvalidAir("select cond out of range".into()))?;
            match cinst.kind {
                InstKind::FCmp { pred, a, b, .. } => {
                    let is_relu = match pred {
                        FloatPredicate::Ogt
                        | FloatPredicate::Oge
                        | FloatPredicate::Ugt
                        | FloatPredicate::Uge => {
                            eval_const_f32(parts, body, b, 4) == Some(0.0)
                                && *t == a
                                && eval_const_f32(parts, body, *f, 4) == Some(0.0)
                        }
                        FloatPredicate::Olt
                        | FloatPredicate::Ole
                        | FloatPredicate::Ult
                        | FloatPredicate::Ule => {
                            eval_const_f32(parts, body, b, 4) == Some(0.0)
                                && eval_const_f32(parts, body, *t, 4) == Some(0.0)
                                && *f == a
                        }
                        _ => false,
                    };
                    if is_relu {
                        let mut ops = rec(a)?;
                        ops.push(EpilogueOp::ReLU);
                        return Ok(ops);
                    }
                    Err(Refuse::UnsupportedForm(
                        "unrecognized fcmp+select in epilogue".into(),
                    ))
                }
                InstKind::ICmp { pred, a, b } => {
                    let is_relu = match pred {
                        IntPredicate::Sgt | IntPredicate::Sge => {
                            eval_const_int(parts, body, b, 4) == Some(0)
                                && *t == a
                                && eval_const_int(parts, body, *f, 4) == Some(0)
                        }
                        IntPredicate::Slt | IntPredicate::Sle => {
                            eval_const_int(parts, body, b, 4) == Some(0)
                                && eval_const_int(parts, body, *t, 4) == Some(0)
                                && *f == a
                        }
                        _ => false,
                    };
                    if is_relu {
                        let mut ops = rec(a)?;
                        ops.push(EpilogueOp::ReLU);
                        return Ok(ops);
                    }
                    Err(Refuse::UnsupportedForm(
                        "unrecognized icmp+select in epilogue".into(),
                    ))
                }
                _ => Err(Refuse::UnsupportedForm(
                    "unsupported select in epilogue".into(),
                )),
            }
        }
        InstKind::Call(call) => match call.callee {
            Callee::Air {
                op: AirIntrinsic::Math(Math { f: func, .. }),
                ..
            } => match func {
                MathFn::FMax | MathFn::Max if call.args.len() == 2 => match_fmax_epilogue(
                    parts,
                    body,
                    call.args[0],
                    call.args[1],
                    load_id,
                    bias_ctx,
                    out_ty,
                    depth,
                ),
                MathFn::FMin | MathFn::Min if call.args.len() == 2 => match_fmin_epilogue(
                    parts,
                    body,
                    call.args[0],
                    call.args[1],
                    load_id,
                    bias_ctx,
                    out_ty,
                    depth,
                ),
                MathFn::Clamp if call.args.len() == 3 => {
                    let lo = eval_const_f32(parts, body, call.args[1], 4).ok_or_else(|| {
                        Refuse::UnsupportedForm("non-constant clamp lo in epilogue".into())
                    })?;
                    let hi = eval_const_f32(parts, body, call.args[2], 4).ok_or_else(|| {
                        Refuse::UnsupportedForm("non-constant clamp hi in epilogue".into())
                    })?;
                    let mut ops = rec(call.args[0])?;
                    ops.push(EpilogueOp::ClampF32 {
                        lo_bits: lo.to_bits(),
                        hi_bits: hi.to_bits(),
                    });
                    Ok(ops)
                }
                MathFn::Saturate if call.args.len() == 1 => {
                    let mut ops = rec(call.args[0])?;
                    ops.push(EpilogueOp::ClampF32 {
                        lo_bits: 0.0f32.to_bits(),
                        hi_bits: 1.0f32.to_bits(),
                    });
                    Ok(ops)
                }
                MathFn::Fma if call.args.len() == 3 => {
                    let (x, scale) = if let Some(s) = eval_const_f32(parts, body, call.args[1], 4) {
                        (call.args[0], s)
                    } else if let Some(s) = eval_const_f32(parts, body, call.args[0], 4) {
                        (call.args[1], s)
                    } else {
                        return Err(Refuse::UnsupportedForm(
                            "non-constant fma scale in epilogue".into(),
                        ));
                    };
                    let mut ops = rec(x)?;
                    ops.push(EpilogueOp::MulScalarF32(scale.to_bits()));
                    if let Some((_, bb)) = bias_ctx {
                        if is_bias(call.args[2]) {
                            ops.push(EpilogueOp::Bias1D(bb));
                            return Ok(ops);
                        }
                    }
                    let add_c = eval_const_f32(parts, body, call.args[2], 4).ok_or_else(|| {
                        Refuse::UnsupportedForm("non-constant fma addend in epilogue".into())
                    })?;
                    ops.push(EpilogueOp::AddScalarF32(add_c.to_bits()));
                    Ok(ops)
                }
                MathFn::IMax(Sign::Signed) if call.args.len() == 2 => {
                    if eval_const_int(parts, body, call.args[1], 4) == Some(0) {
                        let mut ops = rec(call.args[0])?;
                        ops.push(EpilogueOp::ReLU);
                        Ok(ops)
                    } else if eval_const_int(parts, body, call.args[0], 4) == Some(0) {
                        let mut ops = rec(call.args[1])?;
                        ops.push(EpilogueOp::ReLU);
                        Ok(ops)
                    } else {
                        Err(Refuse::UnsupportedForm("non-zero imax in epilogue".into()))
                    }
                }
                MathFn::IClamp(_) if call.args.len() == 3 => {
                    let lo = eval_const_int(parts, body, call.args[1], 4).ok_or_else(|| {
                        Refuse::UnsupportedForm("non-constant iclamp lo in epilogue".into())
                    })? as i32;
                    let hi = eval_const_int(parts, body, call.args[2], 4).ok_or_else(|| {
                        Refuse::UnsupportedForm("non-constant iclamp hi in epilogue".into())
                    })? as i32;
                    let mut ops = rec(call.args[0])?;
                    ops.push(EpilogueOp::ClampI32 { lo, hi });
                    Ok(ops)
                }
                other => Err(Refuse::UnsupportedForm(format!(
                    "unsupported math intrinsic {other:?} in epilogue"
                ))),
            },
            Callee::Llvm {
                op:
                    LlvmIntrinsic::Float {
                        op: LlvmFloatOp::MaxNum,
                        ..
                    },
                ..
            } if call.args.len() == 2 => match_fmax_epilogue(
                parts,
                body,
                call.args[0],
                call.args[1],
                load_id,
                bias_ctx,
                out_ty,
                depth,
            ),
            Callee::Llvm {
                op:
                    LlvmIntrinsic::Float {
                        op: LlvmFloatOp::MinNum,
                        ..
                    },
                ..
            } if call.args.len() == 2 => match_fmin_epilogue(
                parts,
                body,
                call.args[0],
                call.args[1],
                load_id,
                bias_ctx,
                out_ty,
                depth,
            ),
            Callee::Llvm {
                op:
                    LlvmIntrinsic::Int {
                        op: LlvmIntOp::SMax,
                        ..
                    },
                ..
            } if call.args.len() == 2 => {
                if eval_const_int(parts, body, call.args[1], 4) == Some(0) {
                    let mut ops = rec(call.args[0])?;
                    ops.push(EpilogueOp::ReLU);
                    Ok(ops)
                } else if eval_const_int(parts, body, call.args[0], 4) == Some(0) {
                    let mut ops = rec(call.args[1])?;
                    ops.push(EpilogueOp::ReLU);
                    Ok(ops)
                } else {
                    Err(Refuse::UnsupportedForm("non-zero smax in epilogue".into()))
                }
            }
            _ => Err(Refuse::UnsupportedForm(
                "unsupported call in epilogue".into(),
            )),
        },
        other => Err(Refuse::UnsupportedForm(format!(
            "unsupported epilogue expression {other:?}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn match_fmax_epilogue(
    parts: &ModuleParts,
    body: &Body,
    a: Value,
    b: Value,
    load_id: InstId,
    bias_ctx: Option<(InstId, BiasBinding)>,
    out_ty: AccType,
    depth: u32,
) -> Result<Vec<EpilogueOp>, Refuse> {
    let (sub, lo) = if let Some(c) = eval_const_f32(parts, body, b, 4) {
        (a, c)
    } else if let Some(c) = eval_const_f32(parts, body, a, 4) {
        (b, c)
    } else {
        return Err(Refuse::UnsupportedForm(
            "non-constant fmax in epilogue".into(),
        ));
    };
    // Check `fmax(fmin(x, hi), lo)` -> ClampF32 { lo, hi }.
    if let Some((inner, hi)) = unwrap_const_fmin(parts, body, sub) {
        let mut ops = match_epilogue_at(parts, body, inner, load_id, bias_ctx, out_ty, depth - 1)?;
        ops.push(EpilogueOp::ClampF32 {
            lo_bits: lo.to_bits(),
            hi_bits: hi.to_bits(),
        });
        return Ok(ops);
    }
    if lo == 0.0 {
        let mut ops = match_epilogue_at(parts, body, sub, load_id, bias_ctx, out_ty, depth - 1)?;
        ops.push(EpilogueOp::ReLU);
        return Ok(ops);
    }
    Err(Refuse::UnsupportedForm(
        "fmax with non-zero bound without matching fmin clamp".into(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn match_fmin_epilogue(
    parts: &ModuleParts,
    body: &Body,
    a: Value,
    b: Value,
    load_id: InstId,
    bias_ctx: Option<(InstId, BiasBinding)>,
    out_ty: AccType,
    depth: u32,
) -> Result<Vec<EpilogueOp>, Refuse> {
    let (sub, hi) = if let Some(c) = eval_const_f32(parts, body, b, 4) {
        (a, c)
    } else if let Some(c) = eval_const_f32(parts, body, a, 4) {
        (b, c)
    } else {
        return Err(Refuse::UnsupportedForm(
            "non-constant fmin in epilogue".into(),
        ));
    };
    // Check `fmin(fmax(x, lo), hi)` -> ClampF32 { lo, hi }.
    if let Some((inner, lo)) = unwrap_const_fmax(parts, body, sub) {
        let mut ops = match_epilogue_at(parts, body, inner, load_id, bias_ctx, out_ty, depth - 1)?;
        ops.push(EpilogueOp::ClampF32 {
            lo_bits: lo.to_bits(),
            hi_bits: hi.to_bits(),
        });
        return Ok(ops);
    }
    Err(Refuse::UnsupportedForm(
        "fmin without matching fmax clamp in epilogue".into(),
    ))
}

fn unwrap_const_fmax(parts: &ModuleParts, body: &Body, v: Value) -> Option<(Value, f32)> {
    let Value::Inst(id) = v else {
        return None;
    };
    let InstKind::Call(call) = &body.insts.get(id)?.kind else {
        return None;
    };
    let is_max = matches!(
        call.callee,
        Callee::Air {
            op: AirIntrinsic::Math(Math {
                f: MathFn::FMax | MathFn::Max,
                ..
            }),
            ..
        } | Callee::Llvm {
            op: LlvmIntrinsic::Float {
                op: LlvmFloatOp::MaxNum,
                ..
            },
            ..
        }
    );
    if !is_max || call.args.len() != 2 {
        return None;
    }
    if let Some(c) = eval_const_f32(parts, body, call.args[1], 4) {
        Some((call.args[0], c))
    } else {
        eval_const_f32(parts, body, call.args[0], 4).map(|c| (call.args[1], c))
    }
}

fn unwrap_const_fmin(parts: &ModuleParts, body: &Body, v: Value) -> Option<(Value, f32)> {
    let Value::Inst(id) = v else {
        return None;
    };
    let InstKind::Call(call) = &body.insts.get(id)?.kind else {
        return None;
    };
    let is_min = matches!(
        call.callee,
        Callee::Air {
            op: AirIntrinsic::Math(Math {
                f: MathFn::FMin | MathFn::Min,
                ..
            }),
            ..
        } | Callee::Llvm {
            op: LlvmIntrinsic::Float {
                op: LlvmFloatOp::MinNum,
                ..
            },
            ..
        }
    );
    if !is_min || call.args.len() != 2 {
        return None;
    }
    if let Some(c) = eval_const_f32(parts, body, call.args[1], 4) {
        Some((call.args[0], c))
    } else {
        eval_const_f32(parts, body, call.args[0], 4).map(|c| (call.args[1], c))
    }
}
