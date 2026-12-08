//! Metal 4 global strided tensors (`air.tensor`) lowered to plain AIR over Garnet's 272-byte
//! GPU descriptor (`rdna4_tensor_gpu_descriptor`):
//!
//! | Offset | Field | Type |
//! |---|---|---|
//! | `0` | `address` | `u64` (0 = null/invalid) |
//! | `8 + 8*d` | `extents[d]` (`d = 0..16`) | `u64` |
//! | `136 + 8*d` | `byte_strides[d]` (`d = 0..16`) | `u64` |
//! | `264` | `rank` | `u32` |
//! | `268` | `element_bytes` | `u32` |
//!
//! Expands:
//! - `air.get_data_pointer_typed_global_tensor.{s,u}.{i32,i64}.{global,constant}` paired with
//!   plain `load`/`store` element accesses (supports `f32`/`f16`/`bf16`/`i32`/`i16`/`i8`/`i64`,
//!   ranks `1..=16`, out-of-bounds read=0 / write=no-op)
//! - `air.get_extent_global_tensor.{i32,i64}` & `air.get_tensor_extent[.i32|.i64]`
//! - `air.get_stride_global_tensor.{i32,i64}` & `air.get_tensor_stride[.i32|.i64]`
//! - `air.read_tensor.<elem>` & `air.write_tensor.<elem>` (`f32`/`f16`/`bf16`/`i32`/`u32`/
//!   `i16`/`u16`/`i8`/`u8`, plus packed nibble `i4`/`u4`)
//!
//! Fails closed (`Unsupported(Tensors)`) on non-tensor descriptor parameters, dynamic/out-of-range
//! ranks, unsupported element types, or escaping element pointers.

use std::collections::{BTreeMap, BTreeSet};

use crate::abi::EntryPoint;
use crate::budget::Meter;
use crate::error::{DiagName, Error, Feature, Location, Unsupported};
use crate::intrinsics::{AirIntrinsic, Tensor, TensorElem};
use crate::ir::{
    AddrSpace, ArgIdx, BinOp, Body, Call, CallConv, Callee, CastOp, Const, FastMath, FnAttrs,
    FuncId, Function, Inst, InstId, InstKind, IntFlags, IntPredicate, Linkage, Md, MdId,
    ModuleParts, Param, ParamAttrs, TailKind, Type, TypeId, UnnamedAddr, Value, Visibility,
};

use super::inline;
use super::out::Out;
use super::rewrite::invariant;

const MAX_RANK: u64 = 16;
const OFF_ADDRESS: u64 = 0;
const OFF_EXTENTS: u64 = 8;
const OFF_STRIDES: u64 = 136;
const OFF_RANK: u64 = 264;
const OFF_ELEM_BYTES: u64 = 268;

fn refuse(entry: &EntryPoint, why: &str) -> Error {
    Unsupported::not_implemented(Feature::Tensors)
        .at(Location::function(entry.name.clone(), None, None))
        .naming(DiagName::new(why))
        .into()
}

fn is_global_tensor(t: Tensor) -> bool {
    matches!(
        t,
        Tensor::GlobalDataPtr { .. }
            | Tensor::GlobalExtent { .. }
            | Tensor::GlobalStride { .. }
            | Tensor::GlobalRead { .. }
            | Tensor::GlobalWrite { .. }
    )
}

fn declares_global_tensor(parts: &ModuleParts, m: &mut Meter) -> Result<bool, Error> {
    for f in parts.funcs.values() {
        m.tick(1)?;
        if f.body.is_some() {
            continue;
        }
        let air = parts
            .symbols
            .get(f.name)
            .and_then(|n| std::str::from_utf8(n).ok())
            .and_then(AirIntrinsic::parse);
        if matches!(air, Some(AirIntrinsic::Tensor(t)) if is_global_tensor(t)) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn md_str(parts: &ModuleParts, id: MdId) -> Option<&[u8]> {
    match parts.metadata.get(id)? {
        Md::String(s) => parts.symbols.get(*s),
        _ => None,
    }
}

fn md_u32(parts: &ModuleParts, id: MdId) -> Option<u32> {
    match parts.metadata.get(id)? {
        Md::Value(c) => match parts.consts.get(*c)?.value {
            Const::Int(v) => u32::try_from(v).ok(),
            _ => None,
        },
        _ => None,
    }
}

fn md_func(parts: &ModuleParts, id: MdId) -> Option<FuncId> {
    match parts.metadata.get(id)? {
        Md::Value(c) => match parts.consts.get(*c)?.value {
            Const::FuncAddr(f) => Some(f),
            _ => None,
        },
        _ => None,
    }
}

/// Parameter indices of `ep.func` whose AIR metadata role key is `"air.tensor"`.
fn entry_tensor_params(parts: &ModuleParts, ep: &EntryPoint) -> BTreeSet<u32> {
    let mut out = BTreeSet::new();
    const STAGE_LISTS: &[&[u8]] = &[
        b"air.kernel",
        b"air.vertex",
        b"air.fragment",
        b"air.object",
        b"air.mesh",
    ];
    for named in &parts.named_md {
        let Some(name) = parts.symbols.get(named.name) else {
            continue;
        };
        if !STAGE_LISTS.contains(&name) {
            continue;
        }
        for &entry_md in &named.ops {
            let Some(Md::Node { ops, .. }) = parts.metadata.get(entry_md) else {
                continue;
            };
            if ops
                .first()
                .and_then(|o| o.and_then(|id| md_func(parts, id)))
                != Some(ep.func)
            {
                continue;
            }
            let Some(Some(inputs_id)) = ops.get(2) else {
                continue;
            };
            let Some(Md::Node { ops: inputs, .. }) = parts.metadata.get(*inputs_id) else {
                continue;
            };
            for item in inputs.iter().flatten() {
                let Some(Md::Node { ops: p_ops, .. }) = parts.metadata.get(*item) else {
                    continue;
                };
                let Some(pidx) = p_ops
                    .first()
                    .and_then(|o| o.and_then(|id| md_u32(parts, id)))
                else {
                    continue;
                };
                let role_at = |i: usize| {
                    p_ops
                        .get(i)
                        .and_then(|o| o.and_then(|id| md_str(parts, id)))
                };
                let role = if role_at(1) == Some(b"air.function_constant") {
                    role_at(3)
                } else {
                    role_at(1)
                };
                if role == Some(b"air.tensor") {
                    out.insert(pidx);
                }
            }
        }
    }
    out
}

fn const_u64(parts: &ModuleParts, v: Value) -> Option<u64> {
    let Value::Const(c) = v else { return None };
    match parts.consts.get(c)?.value {
        Const::Int(x) => Some(x),
        _ => None,
    }
}

/// Fail closed if `desc` traces through pointer casts to a non-tensor entry parameter (e.g. an
/// ordinary `air.buffer`).
fn check_descriptor(
    body: &Body,
    ep: &EntryPoint,
    tensor_params: &BTreeSet<u32>,
    mut desc: Value,
) -> Result<(), Error> {
    for _ in 0..16 {
        match desc {
            Value::Arg(a) => {
                if tensor_params.contains(&a.raw()) {
                    return Ok(());
                }
                return Err(refuse(
                    ep,
                    "global tensor descriptor is not an air.tensor parameter",
                ));
            }
            Value::Inst(id) => match body.insts.get(id).map(|i| &i.kind) {
                Some(InstKind::Cast {
                    op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                    v,
                }) => desc = *v,
                _ => return Ok(()),
            },
            Value::Const(_) => {
                return Err(refuse(ep, "global tensor descriptor is a constant"));
            }
        }
    }
    Ok(())
}

/// Byte width and typed zero constant of a scalar tensor element type.
fn elem_info(parts: &ModuleParts, ty: TypeId) -> Option<(u32, Const)> {
    match parts.types.get(ty)? {
        Type::Float => Some((4, Const::Float(0))),
        Type::Half | Type::BFloat => Some((2, Const::Float(0))),
        Type::Int(32) => Some((4, Const::Int(0))),
        Type::Int(16) => Some((2, Const::Int(0))),
        Type::Int(8) => Some((1, Const::Int(0))),
        Type::Int(64) => Some((8, Const::Int(0))),
        _ => None,
    }
}

fn value_ty(body: &Body, parts: &ModuleParts, ep: &EntryPoint, v: Value) -> Option<TypeId> {
    match v {
        Value::Inst(id) => body.insts.get(id).map(|i| i.ty),
        Value::Const(c) => parts.consts.get(c).map(|k| k.ty),
        Value::Arg(a) => {
            let f = parts.funcs.get(ep.func)?;
            let Type::Function { params, .. } = parts.types.get(f.ty)? else {
                return None;
            };
            params.get(a.raw() as usize).copied()
        }
    }
}

fn push_helper(
    parts: &mut ModuleParts,
    name_prefix: &str,
    ret: TypeId,
    params: &[TypeId],
    body: Body,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let fn_ty = parts.types.intern(
        Type::Function {
            ret,
            params: params.into(),
            vararg: false,
        },
        m,
    )?;
    let name = format!("__m2v.{name_prefix}.{}", parts.funcs.len());
    let name = parts.symbols.intern(name.as_bytes(), m)?;
    let mut ps = Vec::new();
    m.reserve(&mut ps, params.len())?;
    ps.resize(params.len(), Param::default());
    let f = Function {
        name,
        ty: fn_ty,
        linkage: Linkage::Internal,
        visibility: Visibility::Default,
        unnamed_addr: UnnamedAddr::Significant,
        cconv: CallConv::C,
        attrs: FnAttrs::default(),
        ret_attrs: ParamAttrs::default(),
        params: ps.into_boxed_slice(),
        body: Some(body),
        section: None,
        align: None,
    };
    parts.funcs.push(f, m)
}

/// Emit `if (c) { then(); }` leaving a merge block open.
fn cond_void(
    out: &mut Out<'_>,
    c: Value,
    m: &mut Meter,
    then: &mut dyn FnMut(&mut Out<'_>, &mut Meter) -> Result<(), Error>,
) -> Result<(), Error> {
    let i1t = out.int_ty(1, m)?;
    let dummy = out.int(1, 0, m)?;
    let _ = out.cond_value(c, i1t, dummy, m, &mut |out, m| {
        then(out, m)?;
        Ok(dummy)
    })?;
    Ok(())
}

/// Emit rank/base/coordinate bounds checks & byte address calculation into `out`.
/// Returns `(addr_i64, valid_i1)`.
fn emit_strided_addr(
    out: &mut Out<'_>,
    desc: Value,
    desc_space: AddrSpace,
    coords: Value,
    rank: u64,
    signed: bool,
    wide_index: bool,
    m: &mut Meter,
) -> Result<(Value, Value), Error> {
    let i1t = out.int_ty(1, m)?;
    let i32t = out.int_ty(32, m)?;
    let i64t = out.int_ty(64, m)?;
    let zero64 = out.k64(0, m)?;

    let base_ptr = out.byte_gep_k(desc_space, desc, OFF_ADDRESS, m)?;
    let base = out.load(i64t, base_ptr, 8, m)?;
    let base_ok = out.icmp(IntPredicate::Ne, base, zero64, m)?;

    let rank_ptr = out.byte_gep_k(desc_space, desc, OFF_RANK, m)?;
    let desc_rank = out.load(i32t, rank_ptr, 4, m)?;
    let expected_rank = out.k32(rank as u32, m)?;
    let rank_ok = out.icmp(IntPredicate::Eq, desc_rank, expected_rank, m)?;

    let mut valid = out.bin(i1t, BinOp::And, base_ok, rank_ok, m)?;
    let mut addr = base;
    let idx_bytes: u64 = if wide_index { 8 } else { 4 };
    let idx_ty = if wide_index { i64t } else { i32t };

    for d in 0..rank {
        let cp = out.byte_gep_k(AddrSpace::Thread, coords, d * idx_bytes, m)?;
        let c_raw = out.load(idx_ty, cp, idx_bytes, m)?;
        let c64 = if wide_index {
            c_raw
        } else {
            let op = if signed { CastOp::SExt } else { CastOp::ZExt };
            out.cast(op, c_raw, i64t, m)?
        };
        let ep = out.byte_gep_k(desc_space, desc, OFF_EXTENTS + d * 8, m)?;
        let ext = out.load(i64t, ep, 8, m)?;
        let sp = out.byte_gep_k(desc_space, desc, OFF_STRIDES + d * 8, m)?;
        let stride = out.load(i64t, sp, 8, m)?;
        let in_b = out.icmp(IntPredicate::Ult, c64, ext, m)?;
        valid = out.bin(i1t, BinOp::And, valid, in_b, m)?;
        let off = out.bin(i64t, BinOp::Mul, c64, stride, m)?;
        addr = out.bin(i64t, BinOp::Add, addr, off, m)?;
    }
    Ok((addr, valid))
}

fn synth_addr_fn(
    parts: &mut ModuleParts,
    space: AddrSpace,
    rank: u64,
    signed: bool,
    wide_index: bool,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let desc_ty = parts.types.intern(Type::Ptr { space }, m)?;
    let coords_ty = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Thread,
        },
        m,
    )?;
    let i64t = parts.types.intern(Type::Int(64), m)?;
    let mut out = Out::new(parts);
    out.open(None)?;
    let desc = Value::Arg(ArgIdx::new(0));
    let coords = Value::Arg(ArgIdx::new(1));
    let (addr, valid) =
        emit_strided_addr(&mut out, desc, space, coords, rank, signed, wide_index, m)?;
    let zero64 = out.k64(0, m)?;
    let guarded = out.select(i64t, valid, addr, zero64, m)?;
    out.ret(Some(guarded), m)?;
    let Out { body, parts, .. } = out;
    push_helper(parts, "gt.addr", i64t, &[desc_ty, coords_ty], body, m)
}

fn synth_load_fn(
    parts: &mut ModuleParts,
    space: AddrSpace,
    elem_ty: TypeId,
    elem_bytes: u32,
    zero_const: Const,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let desc_ty = parts.types.intern(Type::Ptr { space }, m)?;
    let i64t = parts.types.intern(Type::Int(64), m)?;
    let mut out = Out::new(parts);
    out.open(None)?;
    let desc = Value::Arg(ArgIdx::new(0));
    let addr = Value::Arg(ArgIdx::new(1));
    let i1t = out.int_ty(1, m)?;
    let i32t = out.int_ty(32, m)?;
    let zero64 = out.k64(0, m)?;
    let nz = out.icmp(IntPredicate::Ne, addr, zero64, m)?;
    let eb_ptr = out.byte_gep_k(space, desc, OFF_ELEM_BYTES, m)?;
    let eb = out.load(i32t, eb_ptr, 4, m)?;
    let want_eb = out.k32(elem_bytes, m)?;
    let eb_ok = out.icmp(IntPredicate::Eq, eb, want_eb, m)?;
    let safe = out.bin(i1t, BinOp::And, nz, eb_ok, m)?;
    let zero = out.constant(elem_ty, zero_const, m)?;
    let ptr_ty = out.ptr_ty(space, m)?;
    let val = out.cond_value(safe, elem_ty, zero, m, &mut |out, m| {
        let ptr = out.cast(CastOp::IntToPtr, addr, ptr_ty, m)?;
        out.load(elem_ty, ptr, u64::from(elem_bytes), m)
    })?;
    out.ret(Some(val), m)?;
    let Out { body, parts, .. } = out;
    push_helper(parts, "gt.load", elem_ty, &[desc_ty, i64t], body, m)
}

fn synth_store_fn(
    parts: &mut ModuleParts,
    space: AddrSpace,
    elem_ty: TypeId,
    elem_bytes: u32,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let desc_ty = parts.types.intern(Type::Ptr { space }, m)?;
    let i64t = parts.types.intern(Type::Int(64), m)?;
    let void_ty = parts.types.intern(Type::Void, m)?;
    let mut out = Out::new(parts);
    out.open(None)?;
    let desc = Value::Arg(ArgIdx::new(0));
    let addr = Value::Arg(ArgIdx::new(1));
    let val = Value::Arg(ArgIdx::new(2));
    let i1t = out.int_ty(1, m)?;
    let i32t = out.int_ty(32, m)?;
    let zero64 = out.k64(0, m)?;
    let nz = out.icmp(IntPredicate::Ne, addr, zero64, m)?;
    let eb_ptr = out.byte_gep_k(space, desc, OFF_ELEM_BYTES, m)?;
    let eb = out.load(i32t, eb_ptr, 4, m)?;
    let want_eb = out.k32(elem_bytes, m)?;
    let eb_ok = out.icmp(IntPredicate::Eq, eb, want_eb, m)?;
    let safe = out.bin(i1t, BinOp::And, nz, eb_ok, m)?;
    let ptr_ty = out.ptr_ty(space, m)?;
    cond_void(&mut out, safe, m, &mut |out, m| {
        let ptr = out.cast(CastOp::IntToPtr, addr, ptr_ty, m)?;
        out.store(val, ptr, u64::from(elem_bytes), m)
    })?;
    out.ret(None, m)?;
    let Out { body, parts, .. } = out;
    push_helper(
        parts,
        "gt.store",
        void_ty,
        &[desc_ty, i64t, elem_ty],
        body,
        m,
    )
}

fn synth_extent_or_stride_fn(
    parts: &mut ModuleParts,
    is_stride: bool,
    wide_index: bool,
    two_arg: bool,
    check_rank: Option<u64>,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let desc_ty = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Device,
        },
        m,
    )?;
    let dim_ty = parts
        .types
        .intern(Type::Int(if two_arg { 32 } else { 16 }), m)?;
    let ret_ty = parts
        .types
        .intern(Type::Int(if wide_index { 64 } else { 32 }), m)?;
    let mut out = Out::new(parts);
    out.open(None)?;
    let desc = Value::Arg(ArgIdx::new(0));
    let dim = Value::Arg(ArgIdx::new(1));
    let i1t = out.int_ty(1, m)?;
    let i32t = out.int_ty(32, m)?;
    let i64t = out.int_ty(64, m)?;
    let dim64 = out.cast(CastOp::ZExt, dim, i64t, m)?;
    let rank_ptr = out.byte_gep_k(AddrSpace::Device, desc, OFF_RANK, m)?;
    let desc_rank = out.load(i32t, rank_ptr, 4, m)?;
    let desc_rank64 = out.cast(CastOp::ZExt, desc_rank, i64t, m)?;
    let max64 = out.k64(MAX_RANK, m)?;
    let lt_rank = out.icmp(IntPredicate::Ult, dim64, desc_rank64, m)?;
    let lt_max = out.icmp(IntPredicate::Ult, dim64, max64, m)?;
    let mut ok = out.bin(i1t, BinOp::And, lt_rank, lt_max, m)?;
    if let Some(r) = check_rank {
        let want = out.k32(r as u32, m)?;
        let eq = out.icmp(IntPredicate::Eq, desc_rank, want, m)?;
        ok = out.bin(i1t, BinOp::And, ok, eq, m)?;
    }
    let zero64 = out.k64(0, m)?;
    let val64 = if is_stride {
        let eb_ptr = out.byte_gep_k(AddrSpace::Device, desc, OFF_ELEM_BYTES, m)?;
        let eb = out.load(i32t, eb_ptr, 4, m)?;
        let zero32 = out.k32(0, m)?;
        let eb_nz = out.icmp(IntPredicate::Ne, eb, zero32, m)?;
        let eb64 = out.cast(CastOp::ZExt, eb, i64t, m)?;
        out.cond_value(ok, i64t, zero64, m, &mut |out, m| {
            let eight = out.k64(8, m)?;
            let scaled = out.bin(i64t, BinOp::Mul, dim64, eight, m)?;
            let base_off = out.k64(OFF_STRIDES, m)?;
            let off = out.bin(i64t, BinOp::Add, base_off, scaled, m)?;
            let p = out.byte_gep(AddrSpace::Device, desc, off, m)?;
            let byte_stride = out.load(i64t, p, 8, m)?;
            // Packed 4-bit nibbles encode element_bytes == 0 (dim 0 stride = 1 element,
            // dim >= 1 stores byte stride = element_stride / 2 -> element_stride = byte_stride * 2).
            let one64 = out.k64(1, m)?;
            let is_dim0 = out.icmp(IntPredicate::Eq, dim64, zero64, m)?;
            let nib_hi = out.bin(i64t, BinOp::Shl, byte_stride, one64, m)?;
            let nib_stride = out.select(i64t, is_dim0, one64, nib_hi, m)?;
            out.cond_value(eb_nz, i64t, nib_stride, m, &mut |out, m| {
                out.bin(i64t, BinOp::UDiv, byte_stride, eb64, m)
            })
        })?
    } else {
        out.cond_value(ok, i64t, zero64, m, &mut |out, m| {
            let eight = out.k64(8, m)?;
            let scaled = out.bin(i64t, BinOp::Mul, dim64, eight, m)?;
            let base_off = out.k64(OFF_EXTENTS, m)?;
            let off = out.bin(i64t, BinOp::Add, base_off, scaled, m)?;
            let p = out.byte_gep(AddrSpace::Device, desc, off, m)?;
            out.load(i64t, p, 8, m)
        })?
    };
    let result = if wide_index {
        val64
    } else {
        out.cast(CastOp::Trunc, val64, i32t, m)?
    };
    out.ret(Some(result), m)?;
    let Out { body, parts, .. } = out;
    let tag = if is_stride { "gt.stride" } else { "gt.extent" };
    push_helper(parts, tag, ret_ty, &[desc_ty, dim_ty], body, m)
}

fn tensor_elem_ty(
    parts: &mut ModuleParts,
    elem: TensorElem,
    m: &mut Meter,
) -> Result<(TypeId, u32, Const), Error> {
    Ok(match elem {
        TensorElem::F32 => (parts.types.intern(Type::Float, m)?, 4, Const::Float(0)),
        TensorElem::F16 => (parts.types.intern(Type::Half, m)?, 2, Const::Float(0)),
        TensorElem::BF16 => (parts.types.intern(Type::BFloat, m)?, 2, Const::Float(0)),
        TensorElem::I32 | TensorElem::U32 => {
            (parts.types.intern(Type::Int(32), m)?, 4, Const::Int(0))
        }
        TensorElem::I16 | TensorElem::U16 => {
            (parts.types.intern(Type::Int(16), m)?, 2, Const::Int(0))
        }
        TensorElem::I8 | TensorElem::U8 => (parts.types.intern(Type::Int(8), m)?, 1, Const::Int(0)),
        TensorElem::I4 | TensorElem::U4 => (parts.types.intern(Type::Int(8), m)?, 0, Const::Int(0)),
    })
}

/// Emit packed 4-bit nibble addressing: `byte_addr = base + (c0 >> 1) + sum_{d=1..rank}(cd * sd)`,
/// `shift_i8 = (c0 & 1) * 4`, and `valid_i1`.
fn emit_nibble_addr(
    out: &mut Out<'_>,
    desc: Value,
    coords: Value,
    rank: u64,
    m: &mut Meter,
) -> Result<(Value, Value, Value), Error> {
    let i1t = out.int_ty(1, m)?;
    let i8t = out.int_ty(8, m)?;
    let i32t = out.int_ty(32, m)?;
    let i64t = out.int_ty(64, m)?;
    let zero64 = out.k64(0, m)?;
    let zero32 = out.k32(0, m)?;
    let one32 = out.k32(1, m)?;

    let base_ptr = out.byte_gep_k(AddrSpace::Device, desc, OFF_ADDRESS, m)?;
    let base = out.load(i64t, base_ptr, 8, m)?;
    let base_ok = out.icmp(IntPredicate::Ne, base, zero64, m)?;

    let rank_ptr = out.byte_gep_k(AddrSpace::Device, desc, OFF_RANK, m)?;
    let desc_rank = out.load(i32t, rank_ptr, 4, m)?;
    let want_rank = out.k32(rank as u32, m)?;
    let rank_ok = out.icmp(IntPredicate::Eq, desc_rank, want_rank, m)?;

    let eb_ptr = out.byte_gep_k(AddrSpace::Device, desc, OFF_ELEM_BYTES, m)?;
    let eb = out.load(i32t, eb_ptr, 4, m)?;
    let eb0 = out.icmp(IntPredicate::Eq, eb, zero32, m)?;
    let eb1 = out.icmp(IntPredicate::Eq, eb, one32, m)?;
    let eb_ok = out.bin(i1t, BinOp::Or, eb0, eb1, m)?;

    let mut valid = out.bin(i1t, BinOp::And, base_ok, rank_ok, m)?;
    valid = out.bin(i1t, BinOp::And, valid, eb_ok, m)?;

    // Dimension 0 is packed two nibbles per byte.
    let c0_raw = out.load(i32t, coords, 4, m)?;
    let c0 = out.cast(CastOp::SExt, c0_raw, i64t, m)?;
    let e0_ptr = out.byte_gep_k(AddrSpace::Device, desc, OFF_EXTENTS, m)?;
    let e0 = out.load(i64t, e0_ptr, 8, m)?;
    let in0 = out.icmp(IntPredicate::Ult, c0, e0, m)?;
    valid = out.bin(i1t, BinOp::And, valid, in0, m)?;

    let one64 = out.k64(1, m)?;
    let byte0 = out.bin(i64t, BinOp::LShr, c0, one64, m)?;
    let mut addr = out.bin(i64t, BinOp::Add, base, byte0, m)?;

    let c0_lo = out.cast(CastOp::Trunc, c0, i8t, m)?;
    let one8 = out.int(8, 1, m)?;
    let two8 = out.int(8, 2, m)?;
    let odd = out.bin(i8t, BinOp::And, c0_lo, one8, m)?;
    let shift = out.bin(i8t, BinOp::Shl, odd, two8, m)?;

    for d in 1..rank {
        let cp = out.byte_gep_k(AddrSpace::Thread, coords, d * 4, m)?;
        let c_raw = out.load(i32t, cp, 4, m)?;
        let cd = out.cast(CastOp::SExt, c_raw, i64t, m)?;
        let ep = out.byte_gep_k(AddrSpace::Device, desc, OFF_EXTENTS + d * 8, m)?;
        let ext = out.load(i64t, ep, 8, m)?;
        let sp = out.byte_gep_k(AddrSpace::Device, desc, OFF_STRIDES + d * 8, m)?;
        let stride = out.load(i64t, sp, 8, m)?;
        let in_b = out.icmp(IntPredicate::Ult, cd, ext, m)?;
        valid = out.bin(i1t, BinOp::And, valid, in_b, m)?;
        let off = out.bin(i64t, BinOp::Mul, cd, stride, m)?;
        addr = out.bin(i64t, BinOp::Add, addr, off, m)?;
    }
    Ok((addr, shift, valid))
}

fn synth_direct_read_fn(
    parts: &mut ModuleParts,
    elem: TensorElem,
    rank: u64,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let desc_ty = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Device,
        },
        m,
    )?;
    let coords_ty = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Thread,
        },
        m,
    )?;
    let (val_ty, elem_bytes, zero_const) = tensor_elem_ty(parts, elem, m)?;
    let mut out = Out::new(parts);
    out.open(None)?;
    let desc = Value::Arg(ArgIdx::new(0));
    let coords = Value::Arg(ArgIdx::new(1));
    let ptr_ty = out.ptr_ty(AddrSpace::Device, m)?;
    let zero = out.constant(val_ty, zero_const, m)?;

    let res = if matches!(elem, TensorElem::I4 | TensorElem::U4) {
        let i8t = out.int_ty(8, m)?;
        let (addr, shift, valid) = emit_nibble_addr(&mut out, desc, coords, rank, m)?;
        out.cond_value(valid, i8t, zero, m, &mut |out, m| {
            let ptr = out.cast(CastOp::IntToPtr, addr, ptr_ty, m)?;
            let raw = out.load(i8t, ptr, 1, m)?;
            let shifted = out.bin(i8t, BinOp::LShr, raw, shift, m)?;
            let mask = out.int(8, 0x0F, m)?;
            let nib = out.bin(i8t, BinOp::And, shifted, mask, m)?;
            if elem == TensorElem::I4 {
                let four = out.int(8, 4, m)?;
                let up = out.bin(i8t, BinOp::Shl, nib, four, m)?;
                out.bin(i8t, BinOp::AShr, up, four, m)
            } else {
                Ok(nib)
            }
        })?
    } else {
        let i1t = out.int_ty(1, m)?;
        let i32t = out.int_ty(32, m)?;
        let (addr, valid) = emit_strided_addr(
            &mut out,
            desc,
            AddrSpace::Device,
            coords,
            rank,
            true,
            false,
            m,
        )?;
        let eb_ptr = out.byte_gep_k(AddrSpace::Device, desc, OFF_ELEM_BYTES, m)?;
        let eb = out.load(i32t, eb_ptr, 4, m)?;
        let want_eb = out.k32(elem_bytes, m)?;
        let eb_ok = out.icmp(IntPredicate::Eq, eb, want_eb, m)?;
        let safe = out.bin(i1t, BinOp::And, valid, eb_ok, m)?;
        out.cond_value(safe, val_ty, zero, m, &mut |out, m| {
            let ptr = out.cast(CastOp::IntToPtr, addr, ptr_ty, m)?;
            out.load(val_ty, ptr, u64::from(elem_bytes), m)
        })?
    };
    out.ret(Some(res), m)?;
    let Out { body, parts, .. } = out;
    push_helper(parts, "gt.read", val_ty, &[desc_ty, coords_ty], body, m)
}

fn synth_direct_write_fn(
    parts: &mut ModuleParts,
    elem: TensorElem,
    rank: u64,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let desc_ty = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Device,
        },
        m,
    )?;
    let coords_ty = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Thread,
        },
        m,
    )?;
    let void_ty = parts.types.intern(Type::Void, m)?;
    let (val_ty, elem_bytes, _) = tensor_elem_ty(parts, elem, m)?;
    let mut out = Out::new(parts);
    out.open(None)?;
    let desc = Value::Arg(ArgIdx::new(0));
    let coords = Value::Arg(ArgIdx::new(1));
    let val = Value::Arg(ArgIdx::new(2));
    let ptr_ty = out.ptr_ty(AddrSpace::Device, m)?;

    if matches!(elem, TensorElem::I4 | TensorElem::U4) {
        let i8t = out.int_ty(8, m)?;
        let (addr, shift, valid) = emit_nibble_addr(&mut out, desc, coords, rank, m)?;
        cond_void(&mut out, valid, m, &mut |out, m| {
            let ptr = out.cast(CastOp::IntToPtr, addr, ptr_ty, m)?;
            let old = out.load(i8t, ptr, 1, m)?;
            let nib_mask = out.int(8, 0x0F, m)?;
            let ff = out.int(8, 0xFF, m)?;
            let shifted_mask = out.bin(i8t, BinOp::Shl, nib_mask, shift, m)?;
            let keep_mask = out.bin(i8t, BinOp::Xor, shifted_mask, ff, m)?;
            let kept = out.bin(i8t, BinOp::And, old, keep_mask, m)?;
            let low_nib = out.bin(i8t, BinOp::And, val, nib_mask, m)?;
            let placed = out.bin(i8t, BinOp::Shl, low_nib, shift, m)?;
            let merged = out.bin(i8t, BinOp::Or, kept, placed, m)?;
            out.store(merged, ptr, 1, m)
        })?;
    } else {
        let i1t = out.int_ty(1, m)?;
        let i32t = out.int_ty(32, m)?;
        let (addr, valid) = emit_strided_addr(
            &mut out,
            desc,
            AddrSpace::Device,
            coords,
            rank,
            true,
            false,
            m,
        )?;
        let eb_ptr = out.byte_gep_k(AddrSpace::Device, desc, OFF_ELEM_BYTES, m)?;
        let eb = out.load(i32t, eb_ptr, 4, m)?;
        let want_eb = out.k32(elem_bytes, m)?;
        let eb_ok = out.icmp(IntPredicate::Eq, eb, want_eb, m)?;
        let safe = out.bin(i1t, BinOp::And, valid, eb_ok, m)?;
        cond_void(&mut out, safe, m, &mut |out, m| {
            let ptr = out.cast(CastOp::IntToPtr, addr, ptr_ty, m)?;
            out.store(val, ptr, u64::from(elem_bytes), m)
        })?;
    }
    out.ret(None, m)?;
    let Out { body, parts, .. } = out;
    push_helper(
        parts,
        "gt.write",
        void_ty,
        &[desc_ty, coords_ty, val_ty],
        body,
        m,
    )
}

struct PlannedCall {
    inst_id: InstId,
    new_ty: TypeId,
    callee: FuncId,
    args: Box<[Value]>,
}

/// Expand global `air.tensor` intrinsics in `body` into plain AIR helpers and inline them.
pub(super) fn expand(
    mut body: Body,
    parts: &mut ModuleParts,
    ep: &EntryPoint,
    m: &mut Meter,
) -> Result<Body, Error> {
    if !declares_global_tensor(parts, m)? {
        return Ok(body);
    }

    let tensor_params = entry_tensor_params(parts, ep);
    let mut planned: Vec<PlannedCall> = Vec::new();
    let mut alias_rewrites: Vec<(InstId, InstId)> = Vec::new();

    // Helper caches to share synthesized internal functions across call sites.
    let mut addr_fns: BTreeMap<(AddrSpace, u64, bool, bool), FuncId> = BTreeMap::new();
    let mut load_fns: BTreeMap<(AddrSpace, TypeId), FuncId> = BTreeMap::new();
    let mut store_fns: BTreeMap<(AddrSpace, TypeId), FuncId> = BTreeMap::new();
    let mut query_fns: BTreeMap<(bool, bool, bool, Option<u64>), FuncId> = BTreeMap::new();
    let mut read_fns: BTreeMap<(TensorElem, u64), FuncId> = BTreeMap::new();
    let mut write_fns: BTreeMap<(TensorElem, u64), FuncId> = BTreeMap::new();

    // Collect every global-tensor call site first so borrows of `body` stay clean.
    let mut sites: Vec<(InstId, Tensor, Box<[Value]>)> = Vec::new();
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        let InstKind::Call(call) = &inst.kind else {
            continue;
        };
        let Callee::Air {
            op: AirIntrinsic::Tensor(t),
            ..
        } = call.callee
        else {
            continue;
        };
        if is_global_tensor(t) {
            sites.push((id, t, call.args.clone()));
        }
    }
    if sites.is_empty() {
        return Ok(body);
    }

    let i64_ty = parts.types.intern(Type::Int(64), m)?;
    let void_ty = parts.types.intern(Type::Void, m)?;

    for (call_id, op, args) in sites {
        m.tick(1)?;
        match op {
            Tensor::GlobalDataPtr {
                signed,
                wide_index,
                space,
            } => {
                let [desc, rank_v, coords, slice_v] = args.as_ref() else {
                    return Err(refuse(ep, "global tensor data pointer arity"));
                };
                check_descriptor(&body, ep, &tensor_params, *desc)?;
                let rank = const_u64(parts, *rank_v)
                    .filter(|&r| (1..=MAX_RANK).contains(&r))
                    .ok_or_else(|| refuse(ep, "unsupported global tensor rank"))?;
                let slice = const_u64(parts, *slice_v)
                    .filter(|&s| s <= 1)
                    .ok_or_else(|| refuse(ep, "unsupported global tensor slice mode"))?;
                let _ = slice;

                // Collect transitive BitCast / AddrSpaceCast aliases of `call_id`.
                let mut aliases: BTreeSet<InstId> = BTreeSet::new();
                aliases.insert(call_id);
                loop {
                    let mut grew = false;
                    for (uid, uinst) in body.insts.iter() {
                        m.tick(1)?;
                        if aliases.contains(&uid) {
                            continue;
                        }
                        if let InstKind::Cast {
                            op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                            v: Value::Inst(src),
                        } = uinst.kind
                        {
                            if aliases.contains(&src) {
                                aliases.insert(uid);
                                alias_rewrites.push((uid, call_id));
                                grew = true;
                            }
                        }
                    }
                    if !grew {
                        break;
                    }
                }

                // Every use of `call_id` or its cast aliases must be a plain Load or Store pointer.
                let mut uses: Vec<(InstId, bool, TypeId, Option<Value>)> = Vec::new();
                for (uid, uinst) in body.insts.iter() {
                    m.tick(1)?;
                    let mut refs_alias = false;
                    uinst.kind.for_each_value(|v| {
                        if let Value::Inst(vid) = v {
                            if aliases.contains(&vid) {
                                refs_alias = true;
                            }
                        }
                    });
                    if !refs_alias {
                        continue;
                    }
                    if aliases.contains(&uid) {
                        continue;
                    }
                    match uinst.kind {
                        InstKind::Load {
                            ptr: Value::Inst(p),
                            volatile: false,
                            atomic: None,
                            ..
                        } if aliases.contains(&p) => {
                            if elem_info(parts, uinst.ty).is_none() {
                                return Err(refuse(
                                    ep,
                                    "unsupported global tensor load element type",
                                ));
                            }
                            uses.push((uid, false, uinst.ty, None));
                        }
                        InstKind::Store {
                            val,
                            ptr: Value::Inst(p),
                            volatile: false,
                            atomic: None,
                            ..
                        } if aliases.contains(&p)
                            && !matches!(val, Value::Inst(vi) if aliases.contains(&vi)) =>
                        {
                            let vty = value_ty(&body, parts, ep, val)
                                .filter(|&t| elem_info(parts, t).is_some())
                                .ok_or_else(|| {
                                    refuse(ep, "unsupported global tensor store element type")
                                })?;
                            uses.push((uid, true, vty, Some(val)));
                        }
                        _ => {
                            return Err(refuse(
                                ep,
                                "global tensor element pointer escapes load/store access",
                            ));
                        }
                    }
                }

                let key = (space, rank, signed, wide_index);
                let addr_fn = if let Some(&f) = addr_fns.get(&key) {
                    f
                } else {
                    let f = synth_addr_fn(parts, space, rank, signed, wide_index, m)?;
                    addr_fns.insert(key, f);
                    f
                };
                planned.push(PlannedCall {
                    inst_id: call_id,
                    new_ty: i64_ty,
                    callee: addr_fn,
                    args: Box::new([*desc, *coords]),
                });

                for (uid, is_store, ety, store_val) in uses {
                    let (eb, zero_const) =
                        elem_info(parts, ety).ok_or_else(|| invariant("checked elem_info"))?;
                    if is_store {
                        let sfn = if let Some(&f) = store_fns.get(&(space, ety)) {
                            f
                        } else {
                            let f = synth_store_fn(parts, space, ety, eb, m)?;
                            store_fns.insert((space, ety), f);
                            f
                        };
                        let sv = store_val.ok_or_else(|| invariant("store value"))?;
                        planned.push(PlannedCall {
                            inst_id: uid,
                            new_ty: void_ty,
                            callee: sfn,
                            args: Box::new([*desc, Value::Inst(call_id), sv]),
                        });
                    } else {
                        let lfn = if let Some(&f) = load_fns.get(&(space, ety)) {
                            f
                        } else {
                            let f = synth_load_fn(parts, space, ety, eb, zero_const, m)?;
                            load_fns.insert((space, ety), f);
                            f
                        };
                        planned.push(PlannedCall {
                            inst_id: uid,
                            new_ty: ety,
                            callee: lfn,
                            args: Box::new([*desc, Value::Inst(call_id)]),
                        });
                    }
                }
            }
            Tensor::GlobalExtent {
                wide_index,
                trailing,
                two_arg,
            }
            | Tensor::GlobalStride {
                wide_index,
                trailing,
                two_arg,
            } => {
                let is_stride = matches!(op, Tensor::GlobalStride { .. });
                let (desc, dim, check_rank) = if two_arg {
                    let [desc, dim] = args.as_ref() else {
                        return Err(refuse(ep, "global tensor extent/stride arity"));
                    };
                    (*desc, *dim, None)
                } else if trailing {
                    let [desc, rank_v, dim, z] = args.as_ref() else {
                        return Err(refuse(ep, "global tensor extent/stride arity"));
                    };
                    if const_u64(parts, *z) != Some(0) {
                        return Err(refuse(ep, "unsupported AIR 2.9 tensor query operand"));
                    }
                    let rank = const_u64(parts, *rank_v)
                        .filter(|&r| (1..=MAX_RANK).contains(&r))
                        .ok_or_else(|| refuse(ep, "unsupported global tensor rank"))?;
                    (*desc, *dim, Some(rank))
                } else {
                    let [desc, rank_v, dim] = args.as_ref() else {
                        return Err(refuse(ep, "global tensor extent/stride arity"));
                    };
                    let rank = const_u64(parts, *rank_v)
                        .filter(|&r| (1..=MAX_RANK).contains(&r))
                        .ok_or_else(|| refuse(ep, "unsupported global tensor rank"))?;
                    (*desc, *dim, Some(rank))
                };
                check_descriptor(&body, ep, &tensor_params, desc)?;
                let qkey = (is_stride, wide_index, two_arg, check_rank);
                let qfn = if let Some(&f) = query_fns.get(&qkey) {
                    f
                } else {
                    let f = synth_extent_or_stride_fn(
                        parts, is_stride, wide_index, two_arg, check_rank, m,
                    )?;
                    query_fns.insert(qkey, f);
                    f
                };
                let ret_ty = parts
                    .types
                    .intern(Type::Int(if wide_index { 64 } else { 32 }), m)?;
                planned.push(PlannedCall {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee: qfn,
                    args: Box::new([desc, dim]),
                });
            }
            Tensor::GlobalRead { elem } => {
                let [desc, rank_v, coords] = args.as_ref() else {
                    return Err(refuse(ep, "air.read_tensor arity"));
                };
                check_descriptor(&body, ep, &tensor_params, *desc)?;
                let rank = const_u64(parts, *rank_v)
                    .filter(|&r| (1..=MAX_RANK).contains(&r))
                    .ok_or_else(|| refuse(ep, "unsupported global tensor rank"))?;
                let rfn = if let Some(&f) = read_fns.get(&(elem, rank)) {
                    f
                } else {
                    let f = synth_direct_read_fn(parts, elem, rank, m)?;
                    read_fns.insert((elem, rank), f);
                    f
                };
                let (ret_ty, _, _) = tensor_elem_ty(parts, elem, m)?;
                planned.push(PlannedCall {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee: rfn,
                    args: Box::new([*desc, *coords]),
                });
            }
            Tensor::GlobalWrite { elem } => {
                let [desc, rank_v, coords, val] = args.as_ref() else {
                    return Err(refuse(ep, "air.write_tensor arity"));
                };
                check_descriptor(&body, ep, &tensor_params, *desc)?;
                let rank = const_u64(parts, *rank_v)
                    .filter(|&r| (1..=MAX_RANK).contains(&r))
                    .ok_or_else(|| refuse(ep, "unsupported global tensor rank"))?;
                let wfn = if let Some(&f) = write_fns.get(&(elem, rank)) {
                    f
                } else {
                    let f = synth_direct_write_fn(parts, elem, rank, m)?;
                    write_fns.insert((elem, rank), f);
                    f
                };
                planned.push(PlannedCall {
                    inst_id: call_id,
                    new_ty: void_ty,
                    callee: wfn,
                    args: Box::new([*desc, *coords, *val]),
                });
            }
            _ => {}
        }
    }

    if planned.is_empty() {
        return Ok(body);
    }

    // Rewrite dead cast aliases of rewritten GlobalDataPtr values into well-typed i64 no-ops so
    // the body remains type-valid before inlining + DCE.
    let zero64 = Value::Const(parts.consts.intern(
        crate::ir::Constant {
            ty: i64_ty,
            value: Const::Int(0),
        },
        m,
    )?);
    for (alias_id, src_id) in alias_rewrites {
        let inst = body
            .insts
            .get_mut(alias_id)
            .ok_or_else(|| invariant("alias out of range"))?;
        let old_bytes = inst.kind.heap_bytes();
        *inst = Inst {
            ty: i64_ty,
            kind: InstKind::BinOp {
                op: BinOp::Add,
                flags: IntFlags::NONE,
                fmf: FastMath::NONE,
                a: Value::Inst(src_id),
                b: zero64,
            },
        };
        m.release(old_bytes);
    }

    for p in planned {
        let inst = body
            .insts
            .get_mut(p.inst_id)
            .ok_or_else(|| invariant("planned tensor call out of range"))?;
        let old_bytes = inst.kind.heap_bytes();
        let new_call = Call {
            callee: Callee::Direct(p.callee),
            args: p.args,
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        };
        m.charge(new_call.heap_bytes())?;
        m.release(old_bytes);
        *inst = Inst {
            ty: p.new_ty,
            kind: InstKind::Call(Box::new(new_call)),
        };
    }

    if let Some(replaced) = parts
        .funcs
        .get_mut(ep.func)
        .ok_or_else(|| invariant("entry out of range"))?
        .body
        .replace(body)
    {
        replaced.release(m);
    }
    inline::inline(
        &parts.funcs,
        (&parts.types, &parts.symbols),
        &mut parts.consts,
        ep.func,
        m,
    )?
    .ok_or_else(|| invariant("an expanded global tensor op was not inlined"))
}
