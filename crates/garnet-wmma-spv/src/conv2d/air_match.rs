// SPDX-License-Identifier: LGPL-3.0-or-later
//! AIR matcher for Metal 4 `convolution2d`.

use std::collections::{HashMap, HashSet};

use metal2vulkan_air::bitcode::{decode_module, DecodeOptions};
use metal2vulkan_air::budget::{Budget, Meter};
use metal2vulkan_air::container::{
    bitcode_stream, parse as parse_container, FunctionStage, Library,
};
use metal2vulkan_air::intrinsics::{AirIntrinsic, LlvmFloatOp, LlvmIntrinsic, Math, MathFn};
use metal2vulkan_air::ir::{
    BinOp, Body, Call, Callee, Const, ConstId, FuncId, InstId, InstKind, Md, MdId, ModuleParts,
    Section, Type, Value,
};

use super::Conv2dSpec;
use crate::types::{AccType, ElemType, MmaType};
use crate::{BiasBinding, EpilogueOp, Mode, Refuse};

const CONV_OP_PREFIX: &str = "__tensorops_impl_convolution2d_op_";
const CONV_COOP_PREFIX: &str = "__tensorops_impl_conv2d_cooperative_destination_";

#[derive(Clone, Debug)]
pub struct MatchedConv2d {
    pub spec: Conv2dSpec,
}

fn parse_elem(tok: &str) -> Option<ElemType> {
    match tok {
        "f16" => Some(ElemType::F16),
        "bf" | "b16" | "bf16" => Some(ElemType::BF16),
        "i8" => Some(ElemType::I8),
        "ui8" | "u8" => Some(ElemType::U8),
        _ => None,
    }
}

fn parse_acc(tok: &str) -> Option<AccType> {
    match tok {
        "f32" => Some(AccType::F32),
        "f16" => Some(AccType::F16),
        "bf" | "b16" | "bf16" => Some(AccType::BF16),
        "i32" => Some(AccType::I32),
        "ui32" | "u32" => Some(AccType::U32),
        _ => None,
    }
}

fn sym_str(parts: &ModuleParts, s: metal2vulkan_air::ir::Sym) -> Option<&str> {
    std::str::from_utf8(parts.symbols.get(s)?).ok()
}

fn md_str(parts: &ModuleParts, id: MdId) -> Option<&str> {
    match parts.metadata.get(id)? {
        Md::String(s) => sym_str(parts, *s),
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

fn eval_int(body: &Body, parts: &ModuleParts, v: Value, depth: u32) -> Option<i64> {
    if depth == 0 {
        return None;
    }
    match v {
        Value::Const(c) => match parts.consts.get(c)?.value {
            Const::Int(x) => Some(x as i64),
            Const::Null => Some(0),
            _ => None,
        },
        Value::Inst(id) => match &body.insts.get(id)?.kind {
            InstKind::BinOp { op, a, b, .. } => {
                let av = eval_int(body, parts, *a, depth - 1)?;
                let bv = eval_int(body, parts, *b, depth - 1)?;
                match op {
                    BinOp::Add => Some(av.wrapping_add(bv)),
                    BinOp::Sub => Some(av.wrapping_sub(bv)),
                    BinOp::Mul => Some(av.wrapping_mul(bv)),
                    BinOp::Shl => Some(av.wrapping_shl(bv as u32)),
                    _ => None,
                }
            }
            InstKind::Cast { v, .. } => eval_int(body, parts, *v, depth - 1),
            InstKind::Call(call)
                if matches!(
                    call.callee,
                    Callee::Air {
                        op: AirIntrinsic::SimdgroupSize(_),
                        ..
                    }
                ) =>
            {
                Some(32)
            }
            _ => None,
        },
        Value::Arg(_) => None,
    }
}

fn eval_f32_const(parts: &ModuleParts, v: Value) -> Option<f32> {
    let Value::Const(c) = v else {
        return None;
    };
    let kc = parts.consts.get(c)?;
    match kc.value {
        Const::Float(bits) => {
            if matches!(parts.types.get(kc.ty), Some(Type::Float)) {
                Some(f32::from_bits(bits as u32))
            } else {
                Some(f64::from_bits(bits) as f32)
            }
        }
        Const::Null => Some(0.0),
        _ => None,
    }
}

fn read_int_c(parts: &ModuleParts, c: ConstId) -> Option<i32> {
    match parts.consts.get(c)?.value {
        Const::Int(x) => Some(x as i32),
        Const::Null => Some(0),
        _ => None,
    }
}

fn read_vec_c<const N: usize>(parts: &ModuleParts, c: ConstId) -> Option<[i32; N]> {
    match &parts.consts.get(c)?.value {
        Const::Null => Some([0; N]),
        Const::Aggregate(es) if es.len() == N => {
            let mut out = [0i32; N];
            for (s, &e) in out.iter_mut().zip(es.iter()) {
                *s = read_int_c(parts, e)?;
            }
            Some(out)
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct RawDesc {
    dst_dims: [i32; 4],
    src_dims: [i32; 4],
    kernel: [u32; 2],
    strides: [u32; 2],
    dilations: [u32; 2],
    groups: u32,
    mode: Mode,
}

fn strip_casts(body: &Body, mut v: Value) -> Value {
    for _ in 0..8 {
        if let Value::Inst(id) = v {
            if let Some(InstKind::Cast { v: inner, .. }) = body.insts.get(id).map(|i| &i.kind) {
                v = *inner;
                continue;
            }
        }
        break;
    }
    v
}

fn unwrap_const_global(
    parts: &ModuleParts,
    mut c: ConstId,
) -> Option<metal2vulkan_air::ir::GlobalId> {
    for _ in 0..8 {
        match &parts.consts.get(c)?.value {
            Const::GlobalAddr(g) => return Some(*g),
            Const::Expr(metal2vulkan_air::ir::ConstExpr::Cast { ops, .. }) => c = ops[0],
            Const::Expr(metal2vulkan_air::ir::ConstExpr::Gep { ops, .. })
                if !ops.is_empty()
                    && ops[1..]
                        .iter()
                        .all(|&idx| read_int_c(parts, idx) == Some(0)) =>
            {
                c = ops[0];
            }
            _ => return None,
        }
    }
    None
}

fn read_desc(body: &Body, parts: &ModuleParts, v: Value) -> Option<RawDesc> {
    let mut cur = strip_casts(body, v);
    if let Value::Inst(dst_id) = cur {
        for inst in body.insts.values() {
            if let InstKind::Call(call) = &inst.kind {
                if matches!(
                    call.callee,
                    Callee::Llvm {
                        op: LlvmIntrinsic::Memcpy {
                            volatile: false,
                            ..
                        },
                        ..
                    }
                ) {
                    if let Some(&dst_arg) = call.args.first() {
                        if strip_casts(body, dst_arg) == Value::Inst(dst_id) {
                            cur = strip_casts(body, *call.args.get(1)?);
                            break;
                        }
                    }
                }
            }
        }
    }
    let Value::Const(c) = cur else {
        return None;
    };
    let g = unwrap_const_global(parts, c)?;
    let gl = parts.globals.get(g).filter(|g| g.constant)?;
    let Const::Aggregate(fields) = &parts.consts.get(gl.init?)?.value else {
        return None;
    };
    let idx_mode = match fields.len() {
        10 => 9,
        12 => 10,
        _ => return None,
    };
    let dst_dims = read_vec_c::<4>(parts, fields[0])?;
    let src_dims = read_vec_c::<4>(parts, fields[1])?;
    let k = read_vec_c::<2>(parts, fields[2])?;
    let act_l = read_int_c(parts, fields[3])?;
    let wts_l = read_int_c(parts, fields[4])?;
    let st = read_vec_c::<2>(parts, fields[5])?;
    let dl = read_vec_c::<2>(parts, fields[6])?;
    let gr = read_int_c(parts, fields[7])?;
    let mr = read_int_c(parts, fields[idx_mode])?;
    if act_l != 0
        || wts_l != 0
        || k[0] <= 0
        || k[1] <= 0
        || st[0] <= 0
        || st[1] <= 0
        || dl[0] <= 0
        || dl[1] <= 0
        || gr <= 0
    {
        return None;
    }
    let mode = match mr {
        0 => Mode::Multiply,
        1 => Mode::MultiplyAccumulate,
        _ => return None,
    };
    Some(RawDesc {
        dst_dims,
        src_dims,
        kernel: [k[0] as u32, k[1] as u32],
        strides: [st[0] as u32, st[1] as u32],
        dilations: [dl[0] as u32, dl[1] as u32],
        groups: gr as u32,
        mode,
    })
}

fn read_offset(body: &Body, parts: &ModuleParts, off_ptr: Value) -> Option<[i32; 2]> {
    let base = strip_casts(body, off_ptr);
    for inst in body.insts.values() {
        if let InstKind::Store { val, ptr, .. } = &inst.kind {
            if strip_casts(body, *ptr) == base {
                if let Value::Const(c) = *val {
                    return read_vec_c::<2>(parts, c);
                }
            }
        }
    }
    None
}

fn match_tgid_mul(body: &Body, parts: &ModuleParts, v: Value, tgid_arg: u32) -> Option<(u32, u32)> {
    let Value::Inst(id) = v else {
        return None;
    };
    match &body.insts.get(id)?.kind {
        InstKind::ExtractElement { vec, idx } => {
            if *vec == Value::Arg(metal2vulkan_air::ir::ArgIdx::new(tgid_arg)) {
                let c = eval_int(body, parts, *idx, 4)? as u32;
                return Some((c, 1));
            }
            None
        }
        InstKind::BinOp {
            op: BinOp::Shl,
            a,
            b,
            ..
        } => {
            let (c, m) = match_tgid_mul(body, parts, *a, tgid_arg)?;
            let sh = eval_int(body, parts, *b, 4)? as u32;
            Some((c, m.checked_shl(sh)?))
        }
        InstKind::BinOp {
            op: BinOp::Mul,
            a,
            b,
            ..
        } => {
            if let (Some((c, m)), Some(k)) = (
                match_tgid_mul(body, parts, *a, tgid_arg),
                eval_int(body, parts, *b, 4),
            ) {
                return Some((c, m.checked_mul(k as u32)?));
            }
            if let (Some((c, m)), Some(k)) = (
                match_tgid_mul(body, parts, *b, tgid_arg),
                eval_int(body, parts, *a, 4),
            ) {
                return Some((c, m.checked_mul(k as u32)?));
            }
            None
        }
        _ => None,
    }
}

fn trace_tensor_arg(
    body: &Body,
    parts: &ModuleParts,
    obj: Value,
    tgid_arg: Option<u32>,
) -> Option<(u32, Option<[u32; 3]>)> {
    let base = strip_casts(body, obj);
    let Value::Inst(alloca_id) = base else {
        return None;
    };
    let mut param_idx: Option<u32> = None;
    let mut slice_steps: [Option<u32>; 4] = [None; 4];
    let mut has_slice_stores = false;
    for inst in body.insts.values() {
        if let InstKind::Store { val, ptr, .. } = &inst.kind {
            let p = strip_casts(body, *ptr);
            let mut last_idx: Option<u64> = None;
            let mut is_handle_field = false;
            let mut is_root = false;
            if p == Value::Inst(alloca_id) {
                is_root = true;
            } else if let Value::Inst(gid) = p {
                if let Some(InstKind::Gep {
                    base: gb, indices, ..
                }) = body.insts.get(gid).map(|i| &i.kind)
                {
                    if strip_casts(body, *gb) == Value::Inst(alloca_id) {
                        is_root = true;
                        if indices.len() == 2 {
                            is_handle_field = eval_int(body, parts, indices[1], 4) == Some(1);
                        } else if let Some(&last) = indices.last() {
                            last_idx = eval_int(body, parts, last, 4).map(|x| x as u64);
                        }
                    }
                }
            }
            if !is_root {
                continue;
            }
            if let Value::Arg(a) = *val {
                if is_handle_field || last_idx.is_none() || last_idx == Some(0) {
                    param_idx = Some(a.raw());
                }
            } else if let Some(axis) = last_idx {
                if axis < 4 {
                    has_slice_stores = true;
                    if eval_int(body, parts, *val, 4) == Some(0) {
                        slice_steps[axis as usize] = Some(0);
                    } else {
                        let tg = tgid_arg?;
                        let (comp, mul) = match_tgid_mul(body, parts, *val, tg)?;
                        if axis == comp as u64 + 1 {
                            slice_steps[axis as usize] = Some(mul);
                        } else {
                            return None;
                        }
                    }
                }
            }
        }
    }
    let pidx = param_idx?;
    if has_slice_stores {
        if slice_steps[0].unwrap_or(0) != 0 {
            return None;
        }
        let w = slice_steps[1].unwrap_or(0);
        let h = slice_steps[2].unwrap_or(0);
        let n = slice_steps[3].unwrap_or(0);
        if w == 0 && h == 0 && n == 0 {
            Some((pidx, None))
        } else {
            Some((pidx, Some([w, h, n])))
        }
    } else {
        Some((pidx, None))
    }
}

fn decl_name<'a>(parts: &'a ModuleParts, callee: &Callee) -> Option<&'a str> {
    let Callee::Direct(f) = *callee else {
        return None;
    };
    let func = parts.funcs.get(f)?;
    if func.body.is_some() {
        return None;
    }
    let sec = match func.section {
        Some(Section::Other(s)) => parts.symbols.get(s),
        _ => None,
    };
    if sec != Some(b"air.externally_defined") {
        return None;
    }
    sym_str(parts, func.name)
}

fn is_coords0_load(
    body: &Body,
    parts: &ModuleParts,
    v: Value,
    coord_bases: &HashSet<InstId>,
) -> bool {
    let mut cur = v;
    for _ in 0..4 {
        let Value::Inst(id) = cur else {
            return false;
        };
        match &body.insts.get(id).map(|i| &i.kind) {
            Some(InstKind::Cast { v: inner, .. }) => cur = *inner,
            Some(InstKind::Load { ptr, .. }) => {
                let p = strip_casts(body, *ptr);
                if let Value::Inst(pid) = p {
                    if coord_bases.contains(&pid) {
                        return true;
                    }
                    if let Some(InstKind::Gep { base, indices, .. }) =
                        body.insts.get(pid).map(|i| &i.kind)
                    {
                        if let Value::Inst(bid) = strip_casts(body, *base) {
                            if coord_bases.contains(&bid)
                                && indices
                                    .iter()
                                    .all(|&ix| eval_int(body, parts, ix, 4) == Some(0))
                            {
                                return true;
                            }
                        }
                    }
                }
                return false;
            }
            _ => return false,
        }
    }
    false
}

fn is_bias_load_from_param(
    body: &Body,
    parts: &ModuleParts,
    v: Value,
    bias_param: u32,
    coord_bases: &HashSet<InstId>,
) -> bool {
    let Value::Inst(id) = v else {
        return false;
    };
    let Some(InstKind::Load { ptr, .. }) = body.insts.get(id).map(|i| &i.kind) else {
        return false;
    };
    let mut cur = *ptr;
    let mut saw_coord0_idx = false;
    for _ in 0..4 {
        match cur {
            Value::Arg(a) if a.raw() == bias_param => return saw_coord0_idx,
            Value::Inst(pid) => match body.insts.get(pid).map(|i| &i.kind) {
                Some(InstKind::Gep { base, indices, .. }) => {
                    if let Some(&last) = indices.last() {
                        if is_coords0_load(body, parts, last, coord_bases) {
                            saw_coord0_idx = true;
                        }
                    }
                    cur = *base;
                }
                Some(InstKind::Cast { v: inner, .. }) => cur = *inner,
                _ => return false,
            },
            _ => return false,
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn match_coop_epilogue(
    body: &Body,
    parts: &ModuleParts,
    val: Value,
    acc_load: InstId,
    bias_buf_param: Option<(u32, u32)>,
    coord_bases: &HashSet<InstId>,
    out: &mut Vec<EpilogueOp>,
    depth: u32,
) -> Result<(), Refuse> {
    if depth == 0 {
        return Err(Refuse::UnsupportedForm("conv2d epilogue too deep".into()));
    }
    if val == Value::Inst(acc_load) {
        return Ok(());
    }
    let Value::Inst(id) = val else {
        return Err(Refuse::UnsupportedForm(
            "conv2d epilogue does not depend on accumulator".into(),
        ));
    };
    match &body
        .insts
        .get(id)
        .ok_or_else(|| Refuse::UnsupportedForm("conv2d epilogue missing instruction".into()))?
        .kind
    {
        InstKind::BinOp {
            op: BinOp::FAdd,
            a,
            b,
            ..
        } => {
            for &(x, y) in &[(*a, *b), (*b, *a)] {
                if let Some(k) = eval_f32_const(parts, y) {
                    match_coop_epilogue(
                        body,
                        parts,
                        x,
                        acc_load,
                        bias_buf_param,
                        coord_bases,
                        out,
                        depth - 1,
                    )?;
                    out.push(EpilogueOp::AddScalarF32(k.to_bits()));
                    return Ok(());
                }
                if let Some((bp, slot)) = bias_buf_param {
                    if is_bias_load_from_param(body, parts, y, bp, coord_bases) {
                        match_coop_epilogue(
                            body,
                            parts,
                            x,
                            acc_load,
                            bias_buf_param,
                            coord_bases,
                            out,
                            depth - 1,
                        )?;
                        out.push(EpilogueOp::Bias1D(BiasBinding {
                            slot,
                            is_tensor: false,
                        }));
                        return Ok(());
                    }
                }
            }
            Err(Refuse::UnsupportedForm(
                "conv2d epilogue unrecognized fadd".into(),
            ))
        }
        InstKind::BinOp {
            op: BinOp::FMul,
            a,
            b,
            ..
        } => {
            for &(x, y) in &[(*a, *b), (*b, *a)] {
                if let Some(k) = eval_f32_const(parts, y) {
                    match_coop_epilogue(
                        body,
                        parts,
                        x,
                        acc_load,
                        bias_buf_param,
                        coord_bases,
                        out,
                        depth - 1,
                    )?;
                    out.push(EpilogueOp::MulScalarF32(k.to_bits()));
                    return Ok(());
                }
            }
            Err(Refuse::UnsupportedForm(
                "conv2d epilogue unrecognized fmul".into(),
            ))
        }
        InstKind::Call(call) => match call.callee {
            Callee::Air {
                op:
                    AirIntrinsic::Math(Math {
                        f: MathFn::FMax, ..
                    }),
                ..
            }
            | Callee::Llvm {
                op:
                    LlvmIntrinsic::Float {
                        op: LlvmFloatOp::MaxNum,
                        ..
                    },
                ..
            } if call.args.len() == 2 => {
                for &(x, y) in &[(call.args[0], call.args[1]), (call.args[1], call.args[0])] {
                    if eval_f32_const(parts, y) == Some(0.0) {
                        match_coop_epilogue(
                            body,
                            parts,
                            x,
                            acc_load,
                            bias_buf_param,
                            coord_bases,
                            out,
                            depth - 1,
                        )?;
                        out.push(EpilogueOp::ReLU);
                        return Ok(());
                    }
                }
                Err(Refuse::UnsupportedForm(
                    "conv2d epilogue fmax with non-zero bound".into(),
                ))
            }
            _ => Err(Refuse::UnsupportedForm(
                "conv2d epilogue unrecognized call".into(),
            )),
        },
        _ => Err(Refuse::UnsupportedForm(
            "conv2d epilogue unrecognized instruction".into(),
        )),
    }
}

struct ConvKernelMeta {
    func: FuncId,
    name: String,
    param_slot: HashMap<u32, u32>,
    tensor_params: HashSet<u32>,
    tgid_arg: Option<u32>,
    extra_buf_param: Option<(u32, u32)>,
}

fn is_pure_size_helper(parts: &ModuleParts, fid: FuncId, depth: u32) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(f) = parts.funcs.get(fid) else {
        return false;
    };
    let Some(name) = sym_str(parts, f.name) else {
        return false;
    };
    if !(name.ends_with(".MTL_SIZEAS") || name.contains("thread_storage_size")) {
        return false;
    }
    let Some(body) = f.body.as_ref() else {
        return false;
    };
    for inst in body.insts.values() {
        match &inst.kind {
            InstKind::Store { .. }
            | InstKind::AtomicRmw { .. }
            | InstKind::CmpXchg { .. }
            | InstKind::Fence(_) => return false,
            InstKind::Call(call) => match &call.callee {
                Callee::Air {
                    op: AirIntrinsic::SimdgroupSize(_),
                    ..
                } => {}
                Callee::Direct(sub) => {
                    if let Some(dn) = decl_name(parts, &call.callee) {
                        if dn == format!("{CONV_COOP_PREFIX}data_size") {
                            continue;
                        }
                        return false;
                    }
                    if !is_pure_size_helper(parts, *sub, depth - 1) {
                        return false;
                    }
                }
                _ => return false,
            },
            _ => {}
        }
    }
    true
}

fn ptr_root_is_alloca(body: &Body, mut v: Value) -> bool {
    for _ in 0..8 {
        let Value::Inst(id) = v else {
            return false;
        };
        match body.insts.get(id).map(|i| &i.kind) {
            Some(InstKind::Alloca { .. }) => return true,
            Some(InstKind::Cast { v: inner, .. }) => v = *inner,
            Some(InstKind::Gep { base, .. }) => v = *base,
            _ => return false,
        }
    }
    false
}

fn find_kernel_meta(parts: &ModuleParts, entry: Option<&str>) -> Result<ConvKernelMeta, Refuse> {
    let mut found: Vec<ConvKernelMeta> = Vec::new();
    for named in &parts.named_md {
        if sym_str(parts, named.name) != Some("air.kernel") {
            continue;
        }
        for &entry_md in &named.ops {
            let Some(Md::Node { ops, .. }) = parts.metadata.get(entry_md) else {
                continue;
            };
            let Some(fid) = ops
                .first()
                .and_then(|o| o.and_then(|id| md_func(parts, id)))
            else {
                continue;
            };
            let Some(func) = parts.funcs.get(fid) else {
                continue;
            };
            let fname = sym_str(parts, func.name).unwrap_or("").to_owned();
            if let Some(want) = entry {
                if fname != want {
                    continue;
                }
            }
            let expected_params = match parts.types.get(func.ty) {
                Some(metal2vulkan_air::ir::Type::Function { params, .. }) => params.len(),
                _ => {
                    return Err(Refuse::InvalidAir(
                        "conv2d kernel does not have a function type".into(),
                    ));
                }
            };
            let mut seen_params: HashSet<u32> = HashSet::new();
            let mut used_slots: HashSet<u32> = HashSet::new();
            let mut param_slot = HashMap::new();
            let mut tensor_params = HashSet::new();
            let mut tgid_arg = None;
            let mut extra_buf_param = None;
            let Some(Some(inputs_id)) = ops.get(2) else {
                return Err(Refuse::InvalidBindings(
                    "conv2d kernel missing parameter metadata".into(),
                ));
            };
            let Some(Md::Node { ops: inputs, .. }) = parts.metadata.get(*inputs_id) else {
                return Err(Refuse::InvalidBindings(
                    "conv2d kernel parameter metadata malformed".into(),
                ));
            };
            for item in inputs.iter().flatten() {
                let Some(Md::Node { ops: p_ops, .. }) = parts.metadata.get(*item) else {
                    return Err(Refuse::InvalidBindings(
                        "conv2d parameter metadata item malformed".into(),
                    ));
                };
                let Some(pidx) = p_ops
                    .first()
                    .and_then(|o| o.and_then(|id| md_u32(parts, id)))
                else {
                    return Err(Refuse::InvalidBindings(
                        "conv2d parameter metadata missing index".into(),
                    ));
                };
                if (pidx as usize) >= expected_params || !seen_params.insert(pidx) {
                    return Err(Refuse::InvalidBindings(
                        "conv2d duplicate or out-of-range parameter metadata".into(),
                    ));
                }
                let role = p_ops
                    .get(1)
                    .and_then(|o| o.and_then(|id| md_str(parts, id)));
                let mut loc_idx: Option<u32> = None;
                let mut addr_space: Option<u32> = None;
                let mut i = 2usize;
                while i < p_ops.len() {
                    match p_ops[i].and_then(|id| md_str(parts, id)) {
                        Some("air.location_index") => {
                            loc_idx = p_ops
                                .get(i + 1)
                                .and_then(|o| o.and_then(|id| md_u32(parts, id)));
                            i += 2;
                        }
                        Some("air.address_space") => {
                            addr_space = p_ops
                                .get(i + 1)
                                .and_then(|o| o.and_then(|id| md_u32(parts, id)));
                            i += 2;
                        }
                        _ => i += 1,
                    }
                }
                match role {
                    Some("air.tensor") => {
                        let slot = loc_idx.filter(|&s| s < 31).ok_or_else(|| {
                            Refuse::InvalidBindings("conv2d tensor slot invalid".into())
                        })?;
                        if addr_space.is_some_and(|a| a != 1) {
                            return Err(Refuse::UnsupportedForm(
                                "conv2d tensor must be in device address space 1".into(),
                            ));
                        }
                        if !used_slots.insert(slot) {
                            return Err(Refuse::InvalidBindings(
                                "conv2d duplicate binding slot".into(),
                            ));
                        }
                        param_slot.insert(pidx, slot);
                        tensor_params.insert(pidx);
                    }
                    Some("air.buffer") => {
                        if extra_buf_param.is_some() {
                            return Err(Refuse::UnsupportedForm(
                                "conv2d multiple buffer parameters fall back to plain AIR".into(),
                            ));
                        }
                        let slot = loc_idx.filter(|&s| s < 31).ok_or_else(|| {
                            Refuse::InvalidBindings("conv2d buffer slot invalid".into())
                        })?;
                        if addr_space != Some(1) {
                            return Err(Refuse::UnsupportedForm(
                                "conv2d bias buffer must be in device address space 1".into(),
                            ));
                        }
                        if !used_slots.insert(slot) {
                            return Err(Refuse::InvalidBindings(
                                "conv2d bias buffer slot collides with tensor slot".into(),
                            ));
                        }
                        param_slot.insert(pidx, slot);
                        extra_buf_param = Some((pidx, slot));
                    }
                    Some("air.threadgroup_position_in_grid") => {
                        if tgid_arg.replace(pidx).is_some() {
                            return Err(Refuse::UnsupportedForm(
                                "conv2d duplicate threadgroup_position_in_grid".into(),
                            ));
                        }
                    }
                    _ => {
                        return Err(Refuse::UnsupportedForm(format!(
                            "conv2d unsupported parameter role {:?}",
                            role
                        )));
                    }
                }
            }
            if seen_params.len() != expected_params {
                return Err(Refuse::UnsupportedForm(
                    "conv2d parameter metadata count mismatch".into(),
                ));
            }
            if tensor_params.len() != 3 {
                return Err(Refuse::InvalidBindings(format!(
                    "conv2d expected exactly 3 tensor parameters, found {}",
                    tensor_params.len()
                )));
            }
            found.push(ConvKernelMeta {
                func: fid,
                name: fname,
                param_slot,
                tensor_params,
                tgid_arg,
                extra_buf_param,
            });
        }
    }
    if found.len() != 1 {
        return Err(Refuse::UnsupportedForm(
            "kernel entry not uniquely found for conv2d".into(),
        ));
    }
    Ok(found.pop().unwrap())
}

/// Fast O(functions) check whether decoded AIR declares any `convolution2d` implementation symbol.
pub fn has_conv2d_decl(parts: &ModuleParts) -> bool {
    parts.funcs.iter().any(|(_, f)| {
        parts
            .symbols
            .get(f.name)
            .is_some_and(|s| s.starts_with(CONV_OP_PREFIX.as_bytes()))
    })
}

/// Match a Metal 4 `convolution2d` kernel in raw AIR or metallib bytes for the GFX12 WMMA fast path.
pub fn match_conv2d_air_bytes(air: &[u8], entry: Option<&str>) -> Result<MatchedConv2d, Refuse> {
    let stream = match parse_container(air)
        .map_err(|e| Refuse::InvalidAir(format!("container parse: {e}")))?
    {
        Library::Module(m) => m.stream,
        Library::Metallib(ml) => {
            let func = match entry {
                Some(name) => ml
                    .functions
                    .iter()
                    .find(|f| f.name == name && f.stage == FunctionStage::Kernel)
                    .ok_or_else(|| Refuse::InvalidAir(format!("kernel '{name}' not found")))?,
                None => ml
                    .functions
                    .iter()
                    .find(|f| f.stage == FunctionStage::Kernel)
                    .ok_or_else(|| Refuse::InvalidAir("no kernel in metallib".into()))?,
            };
            bitcode_stream(func.bitcode)
                .map_err(|e| Refuse::InvalidAir(format!("bitcode wrapper: {e}")))?
                .1
        }
    };
    let budget = Budget::default();
    let mut meter = Meter::new(&budget);
    let tables = decode_module(stream, DecodeOptions::default(), &mut meter)
        .map_err(|e| Refuse::InvalidAir(format!("bitcode decode: {e}")))?;
    match_conv2d_module(&tables.parts, entry)
}

pub fn match_conv2d_module(
    parts: &ModuleParts,
    entry: Option<&str>,
) -> Result<MatchedConv2d, Refuse> {
    let km = find_kernel_meta(parts, entry)?;
    let func = parts
        .funcs
        .get(km.func)
        .ok_or_else(|| Refuse::InvalidAir("entry out of range".into()))?;
    let body = func
        .body
        .as_ref()
        .ok_or_else(|| Refuse::InvalidAir("entry has no body".into()))?;

    let mut run_call: Option<(&str, &Call)> = None;
    let mut store_call: Option<&Call> = None;
    let mut coop_load_elems: Vec<InstId> = Vec::new();
    let mut coop_store_vals: Vec<Value> = Vec::new();
    let mut coord_bases: HashSet<InstId> = HashSet::new();
    let mut saw_fmax_call = false;

    for (inst_id, inst) in body.insts.iter() {
        match &inst.kind {
            InstKind::AtomicRmw { .. } | InstKind::CmpXchg { .. } | InstKind::Fence(_) => {
                return Err(Refuse::UnsupportedForm(
                    "conv2d atomic/fence side effect falls back to plain AIR".into(),
                ));
            }
            InstKind::Call(call) => match &call.callee {
                Callee::Direct(fid) => {
                    if let Some(name) = decl_name(parts, &call.callee) {
                        if let Some(rest) = name.strip_prefix(CONV_OP_PREFIX) {
                            if rest.starts_with("run_") {
                                if run_call.is_some() {
                                    return Err(Refuse::UnsupportedForm(
                                        "multiple convolution2d runs in one kernel".into(),
                                    ));
                                }
                                run_call = Some((rest, call.as_ref()));
                            } else if rest.starts_with("cooperative_destination_tensor_store_") {
                                if store_call.is_some() {
                                    return Err(Refuse::UnsupportedForm(
                                        "multiple convolution2d cooperative stores".into(),
                                    ));
                                }
                                store_call = Some(call.as_ref());
                            } else {
                                return Err(Refuse::UnsupportedForm(format!(
                                    "conv2d op {rest} falls back to plain AIR"
                                )));
                            }
                        } else if let Some(rest) = name.strip_prefix(CONV_COOP_PREFIX) {
                            match rest {
                                "data_size"
                                | "tensor_init"
                                | "tensor_num_elements"
                                | "tensor_is_valid_element"
                                | "tensor_destory"
                                | "tensor_destroy" => {}
                                "tensor_elements" => {
                                    coop_load_elems.push(inst_id);
                                }
                                "tensor_get_coordinate" => {
                                    if let Some(&out_ptr) = call.args.get(4) {
                                        if let Value::Inst(cid) = strip_casts(body, out_ptr) {
                                            coord_bases.insert(cid);
                                        }
                                    }
                                }
                                _ => {
                                    return Err(Refuse::UnsupportedForm(format!(
                                        "conv2d coop op {rest} falls back to plain AIR"
                                    )));
                                }
                            }
                        } else {
                            return Err(Refuse::UnsupportedForm(format!(
                                "conv2d unrecognized external call {name}"
                            )));
                        }
                    } else if !is_pure_size_helper(parts, *fid, 4) {
                        return Err(Refuse::UnsupportedForm(
                            "conv2d kernel calls helper function; falling back to plain AIR".into(),
                        ));
                    }
                }
                Callee::Air { op, .. } => match op {
                    AirIntrinsic::SimdgroupSize(_) => {}
                    AirIntrinsic::Math(Math {
                        f: MathFn::FMax, ..
                    }) => {
                        saw_fmax_call = true;
                    }
                    _ => {
                        return Err(Refuse::UnsupportedForm(
                            "conv2d kernel uses extra air intrinsic; falling back to plain AIR"
                                .into(),
                        ));
                    }
                },
                Callee::Llvm { op, .. } => match op {
                    LlvmIntrinsic::Memcpy {
                        volatile: false, ..
                    } => {
                        let Some(&dst_arg) = call.args.first() else {
                            return Err(Refuse::UnsupportedForm("conv2d malformed memcpy".into()));
                        };
                        if !ptr_root_is_alloca(body, dst_arg) {
                            return Err(Refuse::UnsupportedForm(
                                "conv2d non-alloca memcpy falls back to plain AIR".into(),
                            ));
                        }
                    }
                    LlvmIntrinsic::Float {
                        op: LlvmFloatOp::MaxNum,
                        ..
                    } => {
                        saw_fmax_call = true;
                    }
                    _ => {
                        return Err(Refuse::UnsupportedForm(
                            "conv2d kernel uses extra llvm intrinsic; falling back to plain AIR"
                                .into(),
                        ));
                    }
                },
                _ => {
                    return Err(Refuse::UnsupportedForm(
                        "conv2d kernel has indirect or unknown call; falling back to plain AIR"
                            .into(),
                    ));
                }
            },
            _ => {}
        }
    }

    let Some((run_rest, call)) = run_call else {
        return Err(Refuse::UnsupportedForm(
            "no convolution2d run in kernel".into(),
        ));
    };

    let is_coop = run_rest.starts_with("run_cooperative_");
    if !is_coop && (saw_fmax_call || store_call.is_some() || !coop_load_elems.is_empty()) {
        return Err(Refuse::UnsupportedForm(
            "conv2d direct kernel has unexpected extra ops".into(),
        ));
    }
    let (a_ty, w_ty, d_ty, act_obj, wts_obj, dst_obj, off_ptr) =
        if is_coop {
            let toks: Vec<&str> = run_rest
                .strip_prefix("run_cooperative_")
                .unwrap()
                .split('_')
                .collect();
            if toks.len() != 5 || toks[0] != "dv" || toks[2] != "dv" {
                return Err(Refuse::UnsupportedForm(format!(
                    "conv2d cooperative run form {run_rest}"
                )));
            }
            let at = parse_elem(toks[1])
                .ok_or_else(|| Refuse::UnsupportedType(format!("conv2d act {}", toks[1])))?;
            let wt = parse_elem(toks[3])
                .ok_or_else(|| Refuse::UnsupportedType(format!("conv2d wts {}", toks[3])))?;
            let dt = parse_acc(toks[4])
                .ok_or_else(|| Refuse::UnsupportedType(format!("conv2d dst {}", toks[4])))?;
            let sc = store_call.ok_or_else(|| {
                Refuse::UnsupportedForm("conv2d cooperative run without store".into())
            })?;
            for &pos in &[2usize, 4] {
                if !matches!(
                    call.args
                        .get(pos)
                        .and_then(|&v| eval_int(body, parts, v, 4)),
                    Some(0 | 1)
                ) {
                    return Err(Refuse::UnsupportedForm("conv2d non-global tensor".into()));
                }
            }
            let act_arg = *call.args.get(1).ok_or_else(|| {
                Refuse::InvalidAir("conv2d cooperative run missing act arg".into())
            })?;
            let wts_arg = *call.args.get(3).ok_or_else(|| {
                Refuse::InvalidAir("conv2d cooperative run missing wts arg".into())
            })?;
            let dst_arg = *sc.args.get(2).ok_or_else(|| {
                Refuse::InvalidAir("conv2d cooperative store missing dst arg".into())
            })?;
            let off_arg = *call.args.get(7).ok_or_else(|| {
                Refuse::InvalidAir("conv2d cooperative run missing offset arg".into())
            })?;
            (at, wt, dt, act_arg, wts_arg, dst_arg, off_arg)
        } else {
            let toks: Vec<&str> = run_rest.strip_prefix("run_").unwrap().split('_').collect();
            if toks.len() != 6 || toks[0] != "dv" || toks[2] != "dv" || toks[4] != "dv" {
                return Err(Refuse::UnsupportedForm(format!(
                    "conv2d direct run form {run_rest}"
                )));
            }
            let at = parse_elem(toks[1])
                .ok_or_else(|| Refuse::UnsupportedType(format!("conv2d act {}", toks[1])))?;
            let wt = parse_elem(toks[3])
                .ok_or_else(|| Refuse::UnsupportedType(format!("conv2d wts {}", toks[3])))?;
            let dt = parse_acc(toks[5])
                .ok_or_else(|| Refuse::UnsupportedType(format!("conv2d dst {}", toks[5])))?;
            for &pos in &[2usize, 4, 6] {
                if !matches!(
                    call.args
                        .get(pos)
                        .and_then(|&v| eval_int(body, parts, v, 4)),
                    Some(0 | 1)
                ) {
                    return Err(Refuse::UnsupportedForm("conv2d non-global tensor".into()));
                }
            }
            let act_arg = *call
                .args
                .get(1)
                .ok_or_else(|| Refuse::InvalidAir("conv2d direct run missing act arg".into()))?;
            let wts_arg = *call
                .args
                .get(3)
                .ok_or_else(|| Refuse::InvalidAir("conv2d direct run missing wts arg".into()))?;
            let dst_arg = *call
                .args
                .get(5)
                .ok_or_else(|| Refuse::InvalidAir("conv2d direct run missing dst arg".into()))?;
            let off_arg = *call
                .args
                .get(8)
                .ok_or_else(|| Refuse::InvalidAir("conv2d direct run missing offset arg".into()))?;
            (at, wt, dt, act_arg, wts_arg, dst_arg, off_arg)
        };

    let mma_ty = MmaType {
        a: a_ty,
        b: w_ty,
        acc: d_ty,
        out: d_ty,
    };
    mma_ty.validate()?;

    let desc_arg = *call
        .args
        .first()
        .ok_or_else(|| Refuse::InvalidAir("conv2d run missing descriptor arg".into()))?;
    let desc = read_desc(body, parts, desc_arg)
        .ok_or_else(|| Refuse::UnsupportedForm("conv2d descriptor not constant".into()))?;
    if desc.groups != 1 {
        return Err(Refuse::UnsupportedForm(
            "conv2d groups > 1 falls back to plain AIR".into(),
        ));
    }
    if is_coop && desc.mode == Mode::MultiplyAccumulate {
        return Err(Refuse::UnsupportedForm(
            "conv2d cooperative MultiplyAccumulate falls back to plain AIR".into(),
        ));
    }
    let offset = read_offset(body, parts, off_ptr)
        .ok_or_else(|| Refuse::UnsupportedForm("conv2d offset not constant".into()))?;

    let (src_p, src_slice) = trace_tensor_arg(body, parts, act_obj, km.tgid_arg)
        .ok_or_else(|| Refuse::UnsupportedForm("conv2d src tensor not traceable".into()))?;
    let (wts_p, wts_slice) = trace_tensor_arg(body, parts, wts_obj, km.tgid_arg)
        .ok_or_else(|| Refuse::UnsupportedForm("conv2d wts tensor not traceable".into()))?;
    let (dst_p, dst_slice) = trace_tensor_arg(body, parts, dst_obj, km.tgid_arg)
        .ok_or_else(|| Refuse::UnsupportedForm("conv2d dst tensor not traceable".into()))?;

    if wts_slice.is_some()
        || src_slice != dst_slice
        || (src_slice.is_some() && desc.strides != [1, 1])
    {
        return Err(Refuse::UnsupportedForm(
            "conv2d mismatched tensor slices fall back to plain AIR".into(),
        ));
    }
    if let Some([tw, th, tn]) = dst_slice {
        if (tw > 0 && desc.dst_dims[1] < 0)
            || (th > 0 && desc.dst_dims[2] < 0)
            || (tn > 0 && desc.dst_dims[3] < 0)
        {
            return Err(Refuse::UnsupportedForm(
                "conv2d sliced dynamic dst_dims falls back to plain AIR".into(),
            ));
        }
    }
    if !km.tensor_params.contains(&src_p)
        || !km.tensor_params.contains(&wts_p)
        || !km.tensor_params.contains(&dst_p)
    {
        return Err(Refuse::InvalidBindings(
            "conv2d operands must be air.tensor parameters".into(),
        ));
    }
    let slots = [
        *km.param_slot
            .get(&src_p)
            .ok_or_else(|| Refuse::InvalidBindings("missing src slot".into()))?,
        *km.param_slot
            .get(&wts_p)
            .ok_or_else(|| Refuse::InvalidBindings("missing wts slot".into()))?,
        *km.param_slot
            .get(&dst_p)
            .ok_or_else(|| Refuse::InvalidBindings("missing dst slot".into()))?,
    ];

    let elem_set: HashSet<InstId> = coop_load_elems.into_iter().collect();
    let mut acc_load_id: Option<InstId> = None;
    for (id, inst) in body.insts.iter() {
        match &inst.kind {
            InstKind::Load { ptr, .. } if is_coop => {
                if let Value::Inst(p) = strip_casts(body, *ptr) {
                    if elem_set.contains(&p) {
                        acc_load_id = Some(id);
                    }
                }
            }
            InstKind::Store { val, ptr, .. } => {
                let p_stripped = strip_casts(body, *ptr);
                if is_coop {
                    if let Value::Inst(p) = p_stripped {
                        if elem_set.contains(&p) {
                            coop_store_vals.push(*val);
                            continue;
                        }
                    }
                }
                if !ptr_root_is_alloca(body, *ptr) {
                    return Err(Refuse::UnsupportedForm(
                        "conv2d kernel writes non-local memory; falling back to plain AIR".into(),
                    ));
                }
            }
            _ => {}
        }
    }

    let mut epilogue = Vec::new();
    if is_coop && !coop_store_vals.is_empty() {
        let ld = acc_load_id
            .ok_or_else(|| Refuse::UnsupportedForm("conv2d coop store without load".into()))?;
        if coop_store_vals.len() != 1 {
            return Err(Refuse::UnsupportedForm(
                "conv2d multiple coop stores".into(),
            ));
        }
        match_coop_epilogue(
            body,
            parts,
            coop_store_vals[0],
            ld,
            km.extra_buf_param,
            &coord_bases,
            &mut epilogue,
            16,
        )?;
    }

    if let Some((_, bslot)) = km.extra_buf_param {
        let used_as_bias = epilogue.iter().any(|op| {
            matches!(
                op,
                EpilogueOp::Bias1D(BiasBinding {
                    slot,
                    is_tensor: false
                }) if *slot == bslot
            )
        });
        if !used_as_bias {
            return Err(Refuse::UnsupportedForm(
                "conv2d extra buffer parameter not consumed by Bias1D epilogue".into(),
            ));
        }
    }

    let spec = Conv2dSpec {
        entry: km.name,
        slots,
        ty: mma_ty,
        dst_dims: desc.dst_dims,
        src_dims: desc.src_dims,
        kernel: desc.kernel,
        strides: desc.strides,
        dilations: desc.dilations,
        offset,
        mode: desc.mode,
        tile_slice: dst_slice,
        epilogue,
    };
    spec.validate()?;
    Ok(MatchedConv2d { spec })
}
