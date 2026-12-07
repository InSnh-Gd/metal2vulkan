// SPDX-License-Identifier: LGPL-3.0-or-later
//! Fail-closed Metal 4 AIR matcher for pure `mpp::tensor_ops::matmul2d` kernels.
//!
//! Accepts strictly two forms:
//! - **F1**: tensor destination (`op.run(a.slice(...), b.slice(...), c.slice(...))`),
//!   dynamic or static K.
//! - **F2**: cooperative-tensor destination with single-step or K-loop accumulation
//!   (`init` -> optional `load` -> loop/step `op.run(sa, sb, cT)` -> `store(sc)`).
//!
//! Anything outside the tile table, element type table, affine `threadgroup_position_in_grid`
//! origins, or side-effect-free body fails closed with `Err(Refuse)`.

use std::collections::HashMap;

use metal2vulkan_air::bitcode::{decode_module, DecodeOptions};
use metal2vulkan_air::budget::{Budget, Meter};
use metal2vulkan_air::container::{
    bitcode_stream, parse as parse_container, FunctionStage, Library,
};
use metal2vulkan_air::intrinsics::{AirIntrinsic, LlvmIntrinsic, Tensor};
use metal2vulkan_air::ir::{
    AddrSpace, ArgIdx, BinOp, BlockId, Body, Call, Callee, CastOp, Const, ConstExpr, FuncId,
    InstId, InstKind, IntPredicate, Md, MdId, ModuleParts, Section, Type, Value,
};
use metal2vulkan_air::tensor_ops::{
    DataType as AirDataType, DescriptorType, MatMul2dFn, OperandForm, OperandIndex, RunForm,
    TensorSpace, DESCRIPTOR_BYTES, PREFIX, RESERVED_INDEX,
};

use crate::iface::Interface;
use crate::tile::select_tile;
use crate::types::{AccType, ElemType, MmaType};
use crate::{KDim, KernelSpec, Mode, Refuse};

/// Which canonical Metal 4 `matmul2d` body shape matched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchedForm {
    /// Tensor destination (`run_dv_*_dv_*_dv_*`).
    F1TensorDest,
    /// Cooperative-tensor destination (`init` + K-loop/step `run_cooperative_dv_*` + `store`).
    F2CoopLoop,
}

/// Matched `matmul2d` kernel ready to feed directly into `crate::emit()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchedKernel {
    pub form: MatchedForm,
    pub spec: KernelSpec,
}

/// Parse a metallib, bitcode wrapper, or raw LLVM bitcode module and match a pure `matmul2d`
/// kernel (`entry = None` selects the sole kernel entry point).
pub fn match_air_bytes(bytes: &[u8], entry: Option<&str>) -> Result<MatchedKernel, Refuse> {
    let lib = parse_container(bytes).map_err(|e| Refuse::InvalidAir(format!("container: {e}")))?;
    let stream = match lib {
        Library::Module(m) => m.stream,
        Library::Metallib(mtlb) => {
            let func = match entry {
                Some(name) => mtlb
                    .functions
                    .iter()
                    .find(|f| f.name == name)
                    .ok_or_else(|| Refuse::InvalidAir(format!("entry '{name}' not in metallib")))?,
                None => {
                    let mut kernels = mtlb
                        .functions
                        .iter()
                        .filter(|f| f.stage == FunctionStage::Kernel);
                    let first = kernels
                        .next()
                        .ok_or_else(|| Refuse::InvalidAir("no kernel in metallib".into()))?;
                    if kernels.next().is_some() {
                        return Err(Refuse::InvalidAir(
                            "multiple kernels in metallib; specify entry".into(),
                        ));
                    }
                    first
                }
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
    match_module(&tables.parts, entry)
}

/// Fast O(functions) check whether decoded AIR declares any `matmul2d` implementation symbol.
/// Lets callers skip full `match_module` analysis in nanoseconds on non-matmul2d shaders.
pub fn has_matmul2d_decl(parts: &ModuleParts) -> bool {
    parts.funcs.iter().any(|(_, f)| {
        parts
            .symbols
            .get(f.name)
            .is_some_and(|s| s.starts_with(PREFIX))
    })
}

/// Match a pure F1/F2 `matmul2d` kernel in decoded `ModuleParts`.
pub fn match_module(parts: &ModuleParts, entry: Option<&str>) -> Result<MatchedKernel, Refuse> {
    let kernel_meta = find_kernel_meta(parts, entry)?;
    let func = parts
        .funcs
        .get(kernel_meta.func)
        .ok_or_else(|| Refuse::InvalidAir("entry function out of range".into()))?;
    let body = func
        .body
        .as_ref()
        .ok_or_else(|| Refuse::InvalidAir("entry function has no body".into()))?;

    // Only pure helper size functions (`*.MTL_SIZEAS` / `thread_storage_size`) may be defined
    // alongside the kernel entry point.
    for (fid, f) in parts.funcs.iter() {
        if fid == kernel_meta.func || f.body.is_none() {
            continue;
        }
        let name = sym_str(parts, f.name).unwrap_or("");
        if !name.ends_with(".MTL_SIZEAS") && !name.contains("thread_storage_size") {
            return Err(Refuse::UnsupportedForm(format!(
                "extra defined function '{name}'"
            )));
        }
    }

    // Verify parameter types match metadata: 3 device tensor pointers + tgid vector.
    let fn_params = match parts.types.get(func.ty) {
        Some(Type::Function { params, .. }) => params,
        _ => return Err(Refuse::InvalidAir("entry type is not a function".into())),
    };
    if fn_params.len() != 4 {
        return Err(Refuse::UnsupportedForm(format!(
            "expected 4 parameters (3 tensors + tgid), got {}",
            fn_params.len()
        )));
    }
    for t in &kernel_meta.tensors {
        let pty = fn_params
            .get(t.param_idx as usize)
            .and_then(|&tid| parts.types.get(tid));
        if !matches!(
            pty,
            Some(Type::Ptr {
                space: AddrSpace::Device
            })
        ) {
            return Err(Refuse::InvalidBindings(
                "tensor parameter is not device pointer".into(),
            ));
        }
    }
    let tgid_ty = fn_params
        .get(kernel_meta.tgid_param as usize)
        .and_then(|&tid| parts.types.get(tid));
    if !matches!(tgid_ty, Some(Type::Vector { len: 2 | 3, .. })) {
        return Err(Refuse::InvalidBindings(
            "threadgroup_position_in_grid parameter must be <2|3 x i32>".into(),
        ));
    }

    // Analyze body for F1 vs F2.
    analyze_body(parts, body, &kernel_meta)
}

#[derive(Clone, Debug)]
struct TensorParam {
    param_idx: u32,
    slot: u32,
    elem_name: String,
}

struct KernelMeta {
    func: FuncId,
    entry_name: String,
    tensors: [TensorParam; 3],
    tgid_param: u32,
}

fn sym_str(parts: &ModuleParts, sym: metal2vulkan_air::ir::Sym) -> Option<&str> {
    parts
        .symbols
        .get(sym)
        .and_then(|b| std::str::from_utf8(b).ok())
}

fn md_str(parts: &ModuleParts, id: MdId) -> Option<&str> {
    match parts.metadata.get(id)? {
        Md::String(s) => sym_str(parts, *s),
        _ => None,
    }
}

fn md_int(parts: &ModuleParts, id: MdId) -> Option<u64> {
    let Md::Value(c) = parts.metadata.get(id)? else {
        return None;
    };
    match parts.consts.get(*c)?.value {
        Const::Int(v) => Some(v),
        _ => None,
    }
}

fn md_func(parts: &ModuleParts, id: MdId) -> Option<FuncId> {
    let Md::Value(c) = parts.metadata.get(id)? else {
        return None;
    };
    match parts.consts.get(*c)?.value {
        Const::FuncAddr(f) => Some(f),
        _ => None,
    }
}

fn md_node(parts: &ModuleParts, id: MdId) -> Option<&[Option<MdId>]> {
    match parts.metadata.get(id)? {
        Md::Node { ops, .. } => Some(ops),
        _ => None,
    }
}

/// Extract the element scalar name from `"tensor<half, dextents<int, 2>>"` (or `const`/`device` qualified).
fn parse_tensor_type_name(s: &str) -> Option<&str> {
    let inner = s.strip_prefix("tensor<")?;
    let (head, rest) = inner.split_once(',')?;
    let rest = rest.trim();
    if !(rest.starts_with("dextents<int, 2>>") || rest.starts_with("dextents<int32_t, 2>>")) {
        return None;
    }
    let elem = head
        .trim()
        .strip_prefix("device ")
        .unwrap_or(head.trim())
        .trim();
    let elem = elem.strip_prefix("const ").unwrap_or(elem).trim();
    Some(elem)
}

fn find_kernel_meta(parts: &ModuleParts, entry: Option<&str>) -> Result<KernelMeta, Refuse> {
    let kernels = parts
        .named_md
        .iter()
        .find(|n| sym_str(parts, n.name) == Some("air.kernel"))
        .ok_or_else(|| Refuse::InvalidAir("missing !air.kernel metadata".into()))?;

    let mut matched = None;
    for &k_id in kernels.ops.iter() {
        let Some(ops) = md_node(parts, k_id) else {
            continue;
        };
        let Some(func_id) = ops
            .first()
            .and_then(|o| *o)
            .and_then(|id| md_func(parts, id))
        else {
            continue;
        };
        let func = parts
            .funcs
            .get(func_id)
            .ok_or_else(|| Refuse::InvalidAir("kernel func id out of range".into()))?;
        let fname = sym_str(parts, func.name)
            .ok_or_else(|| Refuse::InvalidAir("non-utf8 kernel name".into()))?;
        if let Some(want) = entry {
            if fname != want {
                continue;
            }
        } else if matched.is_some() {
            return Err(Refuse::InvalidAir(
                "multiple kernels in module; specify entry".into(),
            ));
        }
        let inputs_id = ops
            .get(2)
            .and_then(|o| *o)
            .ok_or_else(|| Refuse::InvalidAir("kernel metadata missing inputs list".into()))?;
        matched = Some((func_id, fname.to_owned(), inputs_id));
    }

    let (func, entry_name, inputs_id) = matched.ok_or_else(|| {
        Refuse::InvalidAir("requested kernel entry not found in !air.kernel".into())
    })?;
    let input_nodes = md_node(parts, inputs_id)
        .ok_or_else(|| Refuse::InvalidAir("kernel inputs metadata is not a node".into()))?;

    let mut tensors: Vec<TensorParam> = Vec::new();
    let mut tgid_param: Option<u32> = None;

    for opt_id in input_nodes {
        let Some(node_id) = *opt_id else {
            return Err(Refuse::InvalidAir("null kernel input metadata".into()));
        };
        let fields = md_node(parts, node_id)
            .ok_or_else(|| Refuse::InvalidAir("input metadata entry is not a node".into()))?;
        let param_idx = fields
            .first()
            .and_then(|o| *o)
            .and_then(|id| md_int(parts, id))
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| Refuse::InvalidAir("input metadata missing param index".into()))?;

        let mut is_tensor = false;
        let mut is_tgid = false;
        let mut slot: Option<u32> = None;
        let mut addr_space: Option<u64> = None;
        let mut type_name: Option<String> = None;

        let mut i = 1usize;
        while i < fields.len() {
            let key = fields[i].and_then(|id| md_str(parts, id));
            match key {
                Some("air.tensor") => is_tensor = true,
                Some("air.threadgroup_position_in_grid") => is_tgid = true,
                Some("air.location_index") => {
                    slot = fields
                        .get(i + 1)
                        .and_then(|o| *o)
                        .and_then(|id| md_int(parts, id))
                        .and_then(|v| u32::try_from(v).ok());
                    i += 1;
                }
                Some("air.address_space") => {
                    addr_space = fields
                        .get(i + 1)
                        .and_then(|o| *o)
                        .and_then(|id| md_int(parts, id));
                    i += 1;
                }
                Some("air.arg_type_name") => {
                    if let Some(s) = fields
                        .get(i + 1)
                        .and_then(|o| *o)
                        .and_then(|id| md_str(parts, id))
                    {
                        type_name = Some(s.to_owned());
                    }
                    i += 1;
                }
                Some("air.read")
                | Some("air.write")
                | Some("air.read_write")
                | Some("air.arg_name")
                | Some("air.arg_type_size")
                | Some("air.arg_type_align_size") => {
                    if matches!(
                        key,
                        Some("air.arg_name" | "air.arg_type_size" | "air.arg_type_align_size")
                    ) {
                        i += 1;
                    }
                }
                Some(other) => {
                    return Err(Refuse::UnsupportedForm(format!(
                        "unsupported parameter metadata key '{other}'"
                    )));
                }
                None => {}
            }
            i += 1;
        }

        if is_tgid && !is_tensor {
            if tgid_param.replace(param_idx).is_some() {
                return Err(Refuse::InvalidBindings(
                    "duplicate threadgroup_position_in_grid".into(),
                ));
            }
        } else if is_tensor && !is_tgid {
            if addr_space != Some(1) {
                return Err(Refuse::InvalidBindings(
                    "tensor parameter must be in device address space 1".into(),
                ));
            }
            let slot = slot
                .filter(|&s| s < 31)
                .ok_or_else(|| Refuse::InvalidBindings("missing or invalid tensor slot".into()))?;
            let elem_name = type_name
                .as_deref()
                .and_then(parse_tensor_type_name)
                .ok_or_else(|| {
                    Refuse::UnsupportedForm(format!(
                        "unsupported tensor arg_type_name {:?}",
                        type_name
                    ))
                })?
                .to_owned();
            tensors.push(TensorParam {
                param_idx,
                slot,
                elem_name,
            });
        } else {
            return Err(Refuse::UnsupportedForm(
                "unexpected kernel parameter role".into(),
            ));
        }
    }

    let tgid_param = tgid_param
        .ok_or_else(|| Refuse::InvalidBindings("missing threadgroup_position_in_grid".into()))?;
    if tensors.len() != 3 {
        return Err(Refuse::InvalidBindings(format!(
            "expected exactly 3 tensor parameters, found {}",
            tensors.len()
        )));
    }
    let slots = [tensors[0].slot, tensors[1].slot, tensors[2].slot];
    if slots[0] == slots[1] || slots[0] == slots[2] || slots[1] == slots[2] {
        return Err(Refuse::InvalidBindings(format!(
            "duplicate tensor binding slots {slots:?}"
        )));
    }
    Ok(KernelMeta {
        func,
        entry_name,
        tensors: [tensors[0].clone(), tensors[1].clone(), tensors[2].clone()],
        tgid_param,
    })
}

/// Affine integer expression: `cx * tgid.x + cy * tgid.y + ck * loop_k + bias`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Affine {
    cx: i64,
    cy: i64,
    ck: i64,
    bias: i64,
}

impl Affine {
    const fn konst(v: i64) -> Self {
        Self {
            cx: 0,
            cy: 0,
            ck: 0,
            bias: v,
        }
    }
    const fn tgid_x() -> Self {
        Self {
            cx: 1,
            cy: 0,
            ck: 0,
            bias: 0,
        }
    }
    const fn tgid_y() -> Self {
        Self {
            cx: 0,
            cy: 1,
            ck: 0,
            bias: 0,
        }
    }
    const fn loop_k() -> Self {
        Self {
            cx: 0,
            cy: 0,
            ck: 1,
            bias: 0,
        }
    }
    fn as_const(self) -> Option<i64> {
        (self.cx == 0 && self.cy == 0 && self.ck == 0).then_some(self.bias)
    }
    fn add(self, o: Self) -> Option<Self> {
        Some(Self {
            cx: self.cx.checked_add(o.cx)?,
            cy: self.cy.checked_add(o.cy)?,
            ck: self.ck.checked_add(o.ck)?,
            bias: self.bias.checked_add(o.bias)?,
        })
    }
    fn sub(self, o: Self) -> Option<Self> {
        Some(Self {
            cx: self.cx.checked_sub(o.cx)?,
            cy: self.cy.checked_sub(o.cy)?,
            ck: self.ck.checked_sub(o.ck)?,
            bias: self.bias.checked_sub(o.bias)?,
        })
    }
    fn scale(self, s: i64) -> Option<Self> {
        Some(Self {
            cx: self.cx.checked_mul(s)?,
            cy: self.cy.checked_mul(s)?,
            ck: self.ck.checked_mul(s)?,
            bias: self.bias.checked_mul(s)?,
        })
    }
}

/// Raw parsed `matmul2d_descriptor` (allows `k == 0` as macOS 26 dynamic K).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RawDesc {
    m: u32,
    n: u32,
    k: KDim,
    transpose_left: bool,
    transpose_right: bool,
    mode: Mode,
}

impl RawDesc {
    fn from_fields(fields: [u64; 7]) -> Option<Self> {
        let [m, n, k, tl, tr, _relaxed, mode] = fields;
        let pos = |v: u64| {
            u32::try_from(v)
                .ok()
                .filter(|&x| x > 0 && x <= i32::MAX as u32)
        };
        let flag = |v: u64| match v {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        };
        let k = match k {
            0 | 0xFFFF_FFFF | 0x7FFF_FFFF => KDim::Dynamic,
            v => KDim::Static(pos(v)?),
        };
        let mode = match mode {
            0 => Mode::Multiply,
            1 => Mode::MultiplyAccumulate,
            _ => return None,
        };
        Some(Self {
            m: pos(m)?,
            n: pos(n)?,
            k,
            transpose_left: flag(tl)?,
            transpose_right: flag(tr)?,
            mode,
        })
    }
}

/// Classification of a `matmul2d` call encountered in the body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MmCall {
    Run(RunForm),
    CoopInit,
    CoopGetElemPtr,
    CoopLoadDv(AirDataType),
    CoopStoreDv(AirDataType),
    SizeAs,
    SimdgroupSize,
    MemcpyDesc,
    TensorExtent,
}

fn classify_call(parts: &ModuleParts, call: &Call) -> Result<MmCall, Refuse> {
    match call.callee {
        Callee::Air {
            op: AirIntrinsic::SimdgroupSize(_),
            ..
        } => Ok(MmCall::SimdgroupSize),
        Callee::Air {
            op: AirIntrinsic::Tensor(Tensor::Extent { .. } | Tensor::GlobalExtent { .. }),
            ..
        } => Ok(MmCall::TensorExtent),
        Callee::Llvm {
            op: LlvmIntrinsic::Memcpy {
                volatile: false, ..
            },
            ..
        } => Ok(MmCall::MemcpyDesc),
        Callee::UnknownIntrinsic(fid) => {
            let name = parts
                .funcs
                .get(fid)
                .and_then(|f| sym_str(parts, f.name))
                .unwrap_or("");
            if name.starts_with("air.get_extent_global_tensor") {
                Ok(MmCall::TensorExtent)
            } else {
                Err(Refuse::SideEffect(format!(
                    "disallowed intrinsic call '{name}'"
                )))
            }
        }
        Callee::Direct(fid) => {
            let func = parts
                .funcs
                .get(fid)
                .ok_or_else(|| Refuse::InvalidAir("callee func id out of range".into()))?;
            let name = parts.symbols.get(func.name).unwrap_or(&[]);
            let name_str = std::str::from_utf8(name).unwrap_or("");
            if name_str.ends_with(".MTL_SIZEAS") || name_str.contains("thread_storage_size") {
                return Ok(MmCall::SizeAs);
            }
            let section = match func.section {
                Some(Section::Other(s)) => parts.symbols.get(s),
                _ => None,
            };
            if let Some(mm) = MatMul2dFn::of_declaration(name, section) {
                match mm {
                    MatMul2dFn::Run(rf) => return Ok(MmCall::Run(rf)),
                    MatMul2dFn::TensorInit => return Ok(MmCall::CoopInit),
                    MatMul2dFn::TensorGetElementPointer => return Ok(MmCall::CoopGetElemPtr),
                    MatMul2dFn::Unmodeled => {
                        if let Some(rest) = name.strip_prefix(PREFIX) {
                            if let Ok(rest_s) = std::str::from_utf8(rest) {
                                if let Some(tok) =
                                    rest_s.strip_prefix("cooperative_tensor_load_dv_")
                                {
                                    if let Some(dt) = AirDataType::from_token(tok) {
                                        return Ok(MmCall::CoopLoadDv(dt));
                                    }
                                }
                                if let Some(tok) =
                                    rest_s.strip_prefix("cooperative_tensor_store_dv_")
                                {
                                    if let Some(dt) = AirDataType::from_token(tok) {
                                        return Ok(MmCall::CoopStoreDv(dt));
                                    }
                                }
                            }
                        }
                        return Err(Refuse::UnsupportedForm(format!(
                            "unmodeled matmul2d op '{name_str}'"
                        )));
                    }
                    other => {
                        return Err(Refuse::UnsupportedForm(format!(
                            "unsupported matmul2d helper {other:?}"
                        )));
                    }
                }
            }
            Err(Refuse::SideEffect(format!(
                "disallowed call to '{name_str}'"
            )))
        }
        _ => Err(Refuse::SideEffect(
            "disallowed indirect or unbound call".into(),
        )),
    }
}

fn eval_const_int(parts: &ModuleParts, body: &Body, v: Value, depth: u32) -> Option<u64> {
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

fn eval_affine(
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

fn read_desc_global(parts: &ModuleParts, v: Value) -> Option<RawDesc> {
    let Value::Const(mut c) = v else {
        return None;
    };
    let g = loop {
        match &parts.consts.get(c)?.value {
            Const::GlobalAddr(g) => break *g,
            Const::Expr(ConstExpr::Cast {
                op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                ops,
            }) => {
                c = *ops.first()?;
            }
            _ => return None,
        }
    };
    let global = parts.globals.get(g).filter(|g| g.constant)?;
    let init = parts.consts.get(global.init?)?;
    let Const::Aggregate(fields) = &init.value else {
        return None;
    };
    if fields.len() != 7 {
        return None;
    }
    let mut vals = [0u64; 7];
    for (slot, &f) in vals.iter_mut().zip(fields.iter()) {
        *slot = match parts.consts.get(f)?.value {
            Const::Int(x) => x,
            _ => return None,
        };
    }
    RawDesc::from_fields(vals)
}

fn map_elem(dt: AirDataType) -> Option<ElemType> {
    Some(match dt {
        AirDataType::Float16 => ElemType::F16,
        AirDataType::BFloat16 => ElemType::BF16,
        AirDataType::Int8 => ElemType::I8,
        AirDataType::UInt8 => ElemType::U8,
        AirDataType::Fp8E4M3 => ElemType::E4M3,
        AirDataType::Fp8E5M2 => ElemType::E5M2,
        _ => return None,
    })
}

fn map_acc(dt: AirDataType) -> Option<AccType> {
    Some(match dt {
        AirDataType::Float32 => AccType::F32,
        AirDataType::Float16 => AccType::F16,
        AirDataType::BFloat16 => AccType::BF16,
        AirDataType::Int32 => AccType::I32,
        AirDataType::UInt32 => AccType::U32,
        _ => return None,
    })
}

fn elem_name_matches_input(name: &str, dt: ElemType) -> bool {
    match dt {
        ElemType::F16 => name == "half",
        ElemType::BF16 => name == "bfloat",
        ElemType::I8 => matches!(name, "char" | "int8_t"),
        ElemType::U8 => matches!(name, "uchar" | "uint8_t"),
        ElemType::E4M3 => matches!(name, "fp8_e4m3" | "e4m3"),
        ElemType::E5M2 => matches!(name, "fp8_e5m2" | "e5m2"),
    }
}

fn elem_name_matches_out(name: &str, dt: AccType) -> bool {
    match dt {
        AccType::F32 => name == "float",
        AccType::F16 => name == "half",
        AccType::BF16 => name == "bfloat",
        AccType::I32 => matches!(name, "int" | "int32_t"),
        AccType::U32 => matches!(name, "uint" | "uint32_t"),
    }
}

/// Tensor-offset view reconstructed from stack `alloca` + `gep` + `store` instructions.
#[derive(Clone, Debug, Default)]
struct TensorView {
    backing: Option<ArgIdx>,
    origin: [Option<Affine>; 2],
}

/// Optional F2 K-loop induction metadata.
#[derive(Clone, Copy, Debug)]
struct LoopInfo {
    body: BlockId,
    exit: BlockId,
    k_phi: InstId,
    k_step: u32,
    k_bound: KDim,
}

/// Detect a canonical single K-loop in F2:
/// `entry -> header(phi k = 0 / k + step, icmp ult/slt k, bound) -> body -> header | exit`.
fn detect_f2_loop(
    parts: &ModuleParts,
    body: &Body,
    tensor_args: [ArgIdx; 3],
) -> Result<Option<LoopInfo>, Refuse> {
    if body.blocks.len() == 1 {
        return Ok(None);
    }
    if body.blocks.len() != 4 {
        return Err(Refuse::UnsupportedForm(format!(
            "unexpected CFG with {} basic blocks (only 1-block F1/F2 or 4-block F2 K-loop supported)",
            body.blocks.len()
        )));
    }
    // Find the single conditional branch header block.
    let mut loop_info = None;
    for (bid, blk) in body.blocks.iter() {
        let Some(term_id) = blk.last() else {
            continue;
        };
        let Some(term) = body.insts.get(term_id) else {
            continue;
        };
        if let InstKind::CondBr {
            c: cond,
            t: then_dest,
            f: else_dest,
            ..
        } = &term.kind
        {
            // Check `then_dest` branches unconditionally back to `bid`.
            let then_blk = body
                .blocks
                .get(*then_dest)
                .ok_or_else(|| Refuse::InvalidAir("loop body block out of range".into()))?;
            let back_ok = then_blk
                .last()
                .and_then(|id| body.insts.get(id))
                .is_some_and(|i| matches!(i.kind, InstKind::Br { dest, .. } if dest == bid));
            if !back_ok {
                return Err(Refuse::UnsupportedForm(
                    "conditional branch is not a canonical K-loop".into(),
                ));
            }
            // Locate the sole induction PHI in `bid`.
            let mut phi_id = None;
            let mut k_step = None;
            for iid in blk.inst_ids() {
                if let Some(inst) = body.insts.get(iid) {
                    if let InstKind::Phi { incoming, .. } = &inst.kind {
                        if incoming.len() != 2 || phi_id.is_some() {
                            return Err(Refuse::UnsupportedForm(
                                "F2 loop header must have a single 2-way K induction PHI".into(),
                            ));
                        }
                        let mut init_zero = false;
                        let mut step_val = None;
                        for &(val, pred) in incoming.iter() {
                            if pred == *then_dest {
                                // Expect `k_next = add k_phi, const_step`
                                if let Value::Inst(nid) = val {
                                    if let Some(ninst) = body.insts.get(nid) {
                                        if let InstKind::BinOp {
                                            op: BinOp::Add,
                                            a,
                                            b,
                                            ..
                                        } = ninst.kind
                                        {
                                            let s = if a == Value::Inst(iid) {
                                                eval_const_int(parts, body, b, 16)
                                            } else if b == Value::Inst(iid) {
                                                eval_const_int(parts, body, a, 16)
                                            } else {
                                                None
                                            };
                                            step_val = s.and_then(|x| u32::try_from(x).ok());
                                        }
                                    }
                                }
                            } else if eval_const_int(parts, body, val, 16) == Some(0) {
                                init_zero = true;
                            }
                        }
                        if !init_zero {
                            return Err(Refuse::UnsupportedForm(
                                "F2 loop induction variable must start at 0".into(),
                            ));
                        }
                        phi_id = Some(iid);
                        k_step = step_val.filter(|&s| s > 0);
                    }
                }
            }
            let k_phi =
                phi_id.ok_or_else(|| Refuse::UnsupportedForm("missing K induction PHI".into()))?;
            let k_step =
                k_step.ok_or_else(|| Refuse::UnsupportedForm("non-constant K loop step".into()))?;

            // Validate loop exit condition: `icmp ult/slt k_phi, bound`.
            let Value::Inst(cid) = *cond else {
                return Err(Refuse::UnsupportedForm(
                    "loop condition must be an icmp instruction".into(),
                ));
            };
            let Some(cinst) = body.insts.get(cid) else {
                return Err(Refuse::InvalidAir("loop cond inst missing".into()));
            };
            let InstKind::ICmp { pred, a, b } = cinst.kind else {
                return Err(Refuse::UnsupportedForm(
                    "loop condition is not integer comparison".into(),
                ));
            };
            if !matches!(pred, IntPredicate::Ult | IntPredicate::Slt) || a != Value::Inst(k_phi) {
                return Err(Refuse::UnsupportedForm(
                    "loop condition must be k < bound".into(),
                ));
            }
            let k_bound = if let Some(c) = eval_const_int(parts, body, b, 16) {
                let kc = u32::try_from(c)
                    .ok()
                    .filter(|&x| x > 0)
                    .ok_or_else(|| Refuse::UnsupportedForm("invalid static loop K bound".into()))?;
                KDim::Static(kc)
            } else if is_tensor_extent_call(parts, body, b, tensor_args[0], tensor_args[1]) {
                KDim::Dynamic
            } else {
                return Err(Refuse::UnsupportedForm(
                    "F2 loop K bound must be a constant or A/B tensor extent".into(),
                ));
            };

            if loop_info.is_some() {
                return Err(Refuse::UnsupportedForm(
                    "multiple loops in matmul2d kernel".into(),
                ));
            }
            loop_info = Some(LoopInfo {
                body: *then_dest,
                exit: *else_dest,
                k_phi,
                k_step,
                k_bound,
            });
        }
    }
    if loop_info.is_none() {
        return Err(Refuse::UnsupportedForm(
            "multi-block kernel without canonical F2 K-loop".into(),
        ));
    }
    Ok(loop_info)
}

fn is_tensor_extent_call(
    parts: &ModuleParts,
    body: &Body,
    v: Value,
    arg_a: ArgIdx,
    arg_b: ArgIdx,
) -> bool {
    let Value::Inst(id) = v else {
        return false;
    };
    let Some(inst) = body.insts.get(id) else {
        return false;
    };
    let InstKind::Call(call) = &inst.kind else {
        return false;
    };
    if !matches!(classify_call(parts, call), Ok(MmCall::TensorExtent)) {
        return false;
    }
    matches!(call.args.first(), Some(&Value::Arg(a)) if a == arg_a || a == arg_b)
}

fn analyze_body(
    parts: &ModuleParts,
    body: &Body,
    meta: &KernelMeta,
) -> Result<MatchedKernel, Refuse> {
    let tgid_arg = ArgIdx::new(meta.tgid_param);
    let tensor_args = [
        ArgIdx::new(meta.tensors[0].param_idx),
        ArgIdx::new(meta.tensors[1].param_idx),
        ArgIdx::new(meta.tensors[2].param_idx),
    ];
    let loop_info = detect_f2_loop(parts, body, tensor_args)?;
    let loop_k_phi = loop_info.map(|l| l.k_phi);

    // Track stack allocas: tensor views, descriptor copies, cooperative storage.
    let mut aliases: HashMap<InstId, InstId> = HashMap::new();
    let mut views: HashMap<InstId, TensorView> = HashMap::new();
    let mut view_geps: HashMap<InstId, (InstId, Option<usize>)> = HashMap::new();
    let mut desc_allocas: HashMap<InstId, RawDesc> = HashMap::new();
    let mut coop_storage_alloca: Option<InstId> = None;
    let mut coop_elem_ptr: Option<InstId> = None;

    type F1Run = (RunForm, RawDesc, u32, [Value; 3], [DescriptorType; 3]);
    type F2Run = (
        BlockId,
        RunForm,
        RawDesc,
        u32,
        [Value; 2],
        [DescriptorType; 2],
    );
    let mut f1_run: Option<F1Run> = None;
    let mut f2_init = false;
    let mut f2_loaded = false;
    let mut f2_stored: Option<(AirDataType, Value, DescriptorType)> = None;
    let mut f2_run: Option<F2Run> = None;

    let resolve_ptr = |v: Value, aliases: &HashMap<InstId, InstId>| -> Option<InstId> {
        let Value::Inst(mut id) = v else {
            return None;
        };
        for _ in 0..16 {
            if let Some(&next) = aliases.get(&id) {
                id = next;
            } else {
                break;
            }
        }
        Some(id)
    };

    for (bid, blk) in body.blocks.iter() {
        for iid in blk.inst_ids() {
            let inst = body
                .insts
                .get(iid)
                .ok_or_else(|| Refuse::InvalidAir("inst id out of range".into()))?;
            match &inst.kind {
                InstKind::Alloca { .. } => {
                    views.insert(iid, TensorView::default());
                }
                InstKind::Cast {
                    op: CastOp::Bitcast | CastOp::AddrSpaceCast,
                    v,
                } => {
                    if let Some(src) = resolve_ptr(*v, &aliases) {
                        aliases.insert(iid, src);
                    }
                }
                InstKind::Gep { base, indices, .. } => {
                    let Some(root) = resolve_ptr(*base, &aliases) else {
                        return Err(Refuse::SideEffect(
                            "GEP on non-stack pointer in matmul2d kernel".into(),
                        ));
                    };
                    if !views.contains_key(&root) {
                        return Err(Refuse::UnsupportedForm(
                            "GEP on untracked allocation".into(),
                        ));
                    }
                    // Extract constant GEP path to identify backing pointer vs origin[0]/origin[1].
                    let idxs: Vec<Option<u64>> = indices
                        .iter()
                        .map(|&iv| eval_const_int(parts, body, iv, 8))
                        .collect();
                    // Apple `metal::tensor` offset wrapper layout (matching 0.1.0 tensor_matrix.rs):
                    // `[0, 1]` -> backing pointer
                    // `[0, 0, ..., 0]` -> origin[0], `[0, 0, ..., 1]` -> origin[1]
                    let field = match idxs.as_slice() {
                        [Some(0), Some(1)] => None,
                        [Some(0), Some(0), .., Some(0)] => Some(0),
                        [Some(0), Some(0), .., Some(1)] => Some(1),
                        _ => {
                            return Err(Refuse::NonAffineOrigin(format!(
                                "unrecognized tensor view GEP path {idxs:?}"
                            )));
                        }
                    };
                    view_geps.insert(iid, (root, field));
                }
                InstKind::Store {
                    val,
                    ptr,
                    volatile,
                    atomic,
                    ..
                } => {
                    if *volatile || atomic.is_some() {
                        return Err(Refuse::SideEffect(
                            "volatile or atomic store not allowed".into(),
                        ));
                    }
                    let Some(ptr_id) = resolve_ptr(*ptr, &aliases) else {
                        return Err(Refuse::SideEffect(
                            "store to non-stack pointer (device/threadgroup side effect)".into(),
                        ));
                    };
                    let Some(&(root, field)) = view_geps.get(&ptr_id) else {
                        return Err(Refuse::SideEffect(
                            "store to untracked memory location".into(),
                        ));
                    };
                    let view = views
                        .get_mut(&root)
                        .ok_or_else(|| Refuse::InvalidAir("missing view slot".into()))?;
                    match field {
                        None => match *val {
                            Value::Arg(a) if tensor_args.contains(&a) => {
                                view.backing = Some(a);
                            }
                            _ => {
                                return Err(Refuse::InvalidBindings(
                                    "tensor view backing must be a kernel tensor argument".into(),
                                ));
                            }
                        },
                        Some(axis) => {
                            let aff = eval_affine(parts, body, *val, tgid_arg, loop_k_phi, 32)
                                .ok_or_else(|| {
                                    Refuse::NonAffineOrigin(
                                        "slice origin is not affine in tgid/k".into(),
                                    )
                                })?;
                            view.origin[axis] = Some(aff);
                        }
                    }
                }
                InstKind::Load {
                    volatile, atomic, ..
                } => {
                    if *volatile || atomic.is_some() {
                        return Err(Refuse::SideEffect("volatile or atomic load".into()));
                    }
                    return Err(Refuse::SideEffect(
                        "unexpected raw memory load in pure matmul2d kernel".into(),
                    ));
                }
                InstKind::AtomicRmw { .. } | InstKind::CmpXchg { .. } | InstKind::Fence(_) => {
                    return Err(Refuse::SideEffect("atomic/fence side effect".into()));
                }
                InstKind::Call(call) => {
                    let kind = classify_call(parts, call)?;
                    match kind {
                        MmCall::SimdgroupSize | MmCall::SizeAs | MmCall::TensorExtent => {}
                        MmCall::MemcpyDesc => {
                            let dst = call
                                .args
                                .first()
                                .and_then(|&v| resolve_ptr(v, &aliases))
                                .ok_or_else(|| {
                                    Refuse::SideEffect("memcpy destination not stack alloca".into())
                                })?;
                            let len = call
                                .args
                                .get(2)
                                .and_then(|&v| eval_const_int(parts, body, v, 16));
                            if len != Some(DESCRIPTOR_BYTES as u64) {
                                return Err(Refuse::SideEffect(
                                    "memcpy size does not match matmul2d_descriptor".into(),
                                ));
                            }
                            let desc = call
                                .args
                                .get(1)
                                .and_then(|&v| read_desc_global(parts, v))
                                .ok_or_else(|| {
                                Refuse::UnsupportedForm(
                                    "matmul2d_descriptor is not a constant global".into(),
                                )
                            })?;
                            desc_allocas.insert(dst, desc);
                        }
                        MmCall::CoopInit => {
                            let op_idx = call
                                .args
                                .first()
                                .and_then(|&v| eval_const_int(parts, body, v, 16))
                                .and_then(OperandIndex::from_raw);
                            if op_idx != Some(OperandIndex::Destination) {
                                return Err(Refuse::UnsupportedForm(
                                    "only destination cooperative tensor is supported in F2".into(),
                                ));
                            }
                            let storage = call
                                .args
                                .get(8)
                                .and_then(|&v| resolve_ptr(v, &aliases))
                                .ok_or_else(|| {
                                    Refuse::UnsupportedForm("coop_init storage not alloca".into())
                                })?;
                            coop_storage_alloca = Some(storage);
                            f2_init = true;
                        }
                        MmCall::CoopLoadDv(_dt) => {
                            if !f2_init {
                                return Err(Refuse::UnsupportedForm(
                                    "coop load before coop init".into(),
                                ));
                            }
                            let storage = call.args.get(8).and_then(|&v| resolve_ptr(v, &aliases));
                            if storage != coop_storage_alloca {
                                return Err(Refuse::UnsupportedForm(
                                    "coop load storage mismatch".into(),
                                ));
                            }
                            f2_loaded = true;
                        }
                        MmCall::CoopGetElemPtr => {
                            let storage = call.args.get(8).and_then(|&v| resolve_ptr(v, &aliases));
                            let idx = call
                                .args
                                .get(9)
                                .and_then(|&v| eval_const_int(parts, body, v, 16));
                            if storage != coop_storage_alloca
                                || idx != Some(u64::from(RESERVED_INDEX))
                            {
                                return Err(Refuse::UnsupportedForm(
                                    "unsupported cooperative_tensor_get_element_pointer".into(),
                                ));
                            }
                            coop_elem_ptr = Some(iid);
                        }
                        MmCall::CoopStoreDv(dt) => {
                            if let Some(li) = loop_info {
                                if bid != li.exit {
                                    return Err(Refuse::UnsupportedForm(
                                        "F2 cooperative store must occur in loop exit block".into(),
                                    ));
                                }
                            }
                            let storage = call.args.get(8).and_then(|&v| resolve_ptr(v, &aliases));
                            if storage != coop_storage_alloca {
                                return Err(Refuse::UnsupportedForm(
                                    "coop store storage mismatch".into(),
                                ));
                            }
                            let view_val = *call.args.get(9).ok_or_else(|| {
                                Refuse::InvalidAir("coop store missing view arg".into())
                            })?;
                            let dtype = call
                                .args
                                .get(10)
                                .and_then(|&v| eval_const_int(parts, body, v, 16))
                                .and_then(DescriptorType::from_raw)
                                .ok_or_else(|| {
                                    Refuse::UnsupportedForm(
                                        "coop store missing descriptor type".into(),
                                    )
                                })?;
                            if f2_stored.replace((dt, view_val, dtype)).is_some() {
                                return Err(Refuse::UnsupportedForm(
                                    "multiple cooperative stores in F2".into(),
                                ));
                            }
                        }
                        MmCall::Run(rf) => {
                            if rf.single_thread {
                                return Err(Refuse::UnsupportedForm(
                                    "single_thread matmul2d unsupported".into(),
                                ));
                            }
                            if call.args.len() != rf.arity() {
                                return Err(Refuse::InvalidAir(format!(
                                    "run arity mismatch: got {}, expected {}",
                                    call.args.len(),
                                    rf.arity()
                                )));
                            }
                            let desc_arg = call.args[0];
                            let desc = read_desc_global(parts, desc_arg).or_else(|| {
                                resolve_ptr(desc_arg, &aliases)
                                    .and_then(|id| desc_allocas.get(&id).copied())
                            });
                            let desc = desc.ok_or_else(|| {
                                Refuse::UnsupportedForm(
                                    "matmul2d run descriptor is not a constant".into(),
                                )
                            })?;
                            let threads = call
                                .args
                                .last()
                                .and_then(|&v| eval_const_int(parts, body, v, 16))
                                .ok_or_else(|| {
                                    Refuse::UnsupportedForm(
                                        "matmul2d run thread count is not constant".into(),
                                    )
                                })?;
                            if threads == 0 || threads % 32 != 0 {
                                return Err(Refuse::UnsupportedForm(format!(
                                    "invalid thread count {threads}"
                                )));
                            }
                            let simdgroups = (threads / 32) as u32;
                            let [la, ra, da] = rf.operand_args();

                            // Reject _v2 runs with scale factors or static extents.
                            if rf.v2 {
                                for &(op_form, at) in [(rf.left, la), (rf.right, ra)].iter() {
                                    if !op_form.is_cooperative() {
                                        let scale = call
                                            .args
                                            .get(at + 2)
                                            .and_then(|&v| eval_const_int(parts, body, v, 8));
                                        let ext0 = call
                                            .args
                                            .get(at + 5)
                                            .and_then(|&v| eval_const_int(parts, body, v, 8));
                                        let ext1 = call
                                            .args
                                            .get(at + 6)
                                            .and_then(|&v| eval_const_int(parts, body, v, 8));
                                        if scale != Some(0)
                                            || ext0 != Some(0xFFFF_FFFF)
                                            || ext1 != Some(0xFFFF_FFFF)
                                        {
                                            return Err(Refuse::UnsupportedForm(
                                                "v2 scaled or static-extent tensor unsupported"
                                                    .into(),
                                            ));
                                        }
                                    }
                                }
                            }

                            let parse_dtype = |at: usize| {
                                call.args
                                    .get(at + 1)
                                    .and_then(|&v| eval_const_int(parts, body, v, 16))
                                    .and_then(DescriptorType::from_raw)
                                    .filter(|d| {
                                        matches!(d, DescriptorType::Handle | DescriptorType::Offset)
                                    })
                                    .ok_or_else(|| {
                                        Refuse::UnsupportedForm(
                                            "tensor operand must be Handle or Offset".into(),
                                        )
                                    })
                            };

                            if !rf.destination.is_cooperative() {
                                // Form F1: device tensor destination
                                if loop_info.is_some() || f1_run.is_some() || f2_run.is_some() {
                                    return Err(Refuse::UnsupportedForm(
                                        "F1 must have a single top-level matmul2d run".into(),
                                    ));
                                }
                                for op in [rf.left, rf.right, rf.destination] {
                                    if !matches!(
                                        op,
                                        OperandForm::Tensor {
                                            space: TensorSpace::Device,
                                            ..
                                        }
                                    ) {
                                        return Err(Refuse::UnsupportedForm(
                                            "F1 operands must all be device tensors".into(),
                                        ));
                                    }
                                }
                                let dtypes = [parse_dtype(la)?, parse_dtype(ra)?, parse_dtype(da)?];
                                f1_run = Some((
                                    rf,
                                    desc,
                                    simdgroups,
                                    [call.args[la], call.args[ra], call.args[da]],
                                    dtypes,
                                ));
                            } else {
                                // Form F2: cooperative tensor destination
                                if f1_run.is_some() || f2_run.is_some() {
                                    return Err(Refuse::UnsupportedForm(
                                        "multiple matmul2d run calls".into(),
                                    ));
                                }
                                for op in [rf.left, rf.right] {
                                    if !matches!(
                                        op,
                                        OperandForm::Tensor {
                                            space: TensorSpace::Device,
                                            ..
                                        }
                                    ) {
                                        return Err(Refuse::UnsupportedForm(
                                            "F2 inputs must be device tensors".into(),
                                        ));
                                    }
                                }
                                if resolve_ptr(call.args[da], &aliases) != coop_elem_ptr {
                                    return Err(Refuse::UnsupportedForm(
                                        "F2 destination does not match cooperative storage pointer"
                                            .into(),
                                    ));
                                }
                                let dtypes = [parse_dtype(la)?, parse_dtype(ra)?];
                                f2_run = Some((
                                    bid,
                                    rf,
                                    desc,
                                    simdgroups,
                                    [call.args[la], call.args[ra]],
                                    dtypes,
                                ));
                            }
                        }
                    }
                }
                // Pure arithmetic, CFG, and PHI ops are permitted.
                InstKind::BinOp { .. }
                | InstKind::Cast { .. }
                | InstKind::ICmp { .. }
                | InstKind::Select { .. }
                | InstKind::ExtractElement { .. }
                | InstKind::Phi { .. }
                | InstKind::Br { .. }
                | InstKind::CondBr { .. }
                | InstKind::Ret(None) => {}
                other => {
                    return Err(Refuse::UnsupportedForm(format!(
                        "unsupported instruction in matmul2d kernel: {other:?}"
                    )));
                }
            }
        }
    }

    // Helper to resolve a tensor operand (Handle = direct Arg, Offset = tracked TensorView)
    // and check its affine slice origin against expected `(dim0, dim1)`.
    let check_operand = |val: Value,
                         dtype: DescriptorType,
                         exp_arg: ArgIdx,
                         exp_o0: Affine,
                         exp_o1: Affine|
     -> Result<(), Refuse> {
        match dtype {
            DescriptorType::Handle => {
                if val != Value::Arg(exp_arg) {
                    return Err(Refuse::InvalidBindings(
                        "tensor Handle operand mismatch".into(),
                    ));
                }
                if exp_o0 != Affine::konst(0) || exp_o1 != Affine::konst(0) {
                    return Err(Refuse::NonAffineOrigin(
                        "unsliced Handle operand cannot have non-zero tile origin".into(),
                    ));
                }
                Ok(())
            }
            DescriptorType::Offset => {
                let id = resolve_ptr(val, &aliases).ok_or_else(|| {
                    Refuse::NonAffineOrigin("Offset operand is not a tracked view".into())
                })?;
                let view = views.get(&id).ok_or_else(|| {
                    Refuse::NonAffineOrigin("Offset operand view not found".into())
                })?;
                if view.backing != Some(exp_arg) {
                    return Err(Refuse::InvalidBindings(
                        "tensor view backing mismatch".into(),
                    ));
                }
                let o0 = view.origin[0]
                    .ok_or_else(|| Refuse::NonAffineOrigin("missing slice origin dim 0".into()))?;
                let o1 = view.origin[1]
                    .ok_or_else(|| Refuse::NonAffineOrigin("missing slice origin dim 1".into()))?;
                if o0 != exp_o0 || o1 != exp_o1 {
                    return Err(Refuse::NonAffineOrigin(format!(
                        "slice origin ({o0:?}, {o1:?}) != expected ({exp_o0:?}, {exp_o1:?})"
                    )));
                }
                Ok(())
            }
            _ => Err(Refuse::UnsupportedForm(
                "unsupported descriptor type".into(),
            )),
        }
    };

    if let Some((rf, desc, simdgroups, op_vals, op_dtypes)) = f1_run {
        if f2_init || f2_stored.is_some() {
            return Err(Refuse::UnsupportedForm(
                "mixed F1 and cooperative tensor calls".into(),
            ));
        }
        let tile = select_tile(desc.m, desc.n, simdgroups)?;
        let ty = build_and_check_type(
            rf.left.elem(),
            rf.right.elem(),
            rf.destination.elem(),
            &meta.tensors,
        )?;
        let bm = i64::from(desc.m);
        let bn = i64::from(desc.n);
        let tgid_x_bn = Affine::tgid_x().scale(bn).unwrap();
        let tgid_y_bm = Affine::tgid_y().scale(bm).unwrap();
        let zero = Affine::konst(0);
        let (a_o0, a_o1) = if desc.transpose_left {
            (tgid_y_bm, zero)
        } else {
            (zero, tgid_y_bm)
        };
        let (b_o0, b_o1) = if desc.transpose_right {
            (zero, tgid_x_bn)
        } else {
            (tgid_x_bn, zero)
        };
        check_operand(op_vals[0], op_dtypes[0], tensor_args[0], a_o0, a_o1)?;
        check_operand(op_vals[1], op_dtypes[1], tensor_args[1], b_o0, b_o1)?;
        check_operand(
            op_vals[2],
            op_dtypes[2],
            tensor_args[2],
            tgid_x_bn,
            tgid_y_bm,
        )?;

        let swizzle_group_m = if tile.bm >= 64 { 4 } else { 0 };
        return Ok(MatchedKernel {
            form: MatchedForm::F1TensorDest,
            spec: KernelSpec {
                ty,
                tile,
                k: desc.k,
                transpose: (desc.transpose_left, desc.transpose_right),
                mode: desc.mode,
                iface: Interface::GarnetTensorV1 {
                    entry: meta.entry_name.clone(),
                    slots: [
                        meta.tensors[0].slot,
                        meta.tensors[1].slot,
                        meta.tensors[2].slot,
                    ],
                },
                swizzle_group_m,
            },
        });
    }

    if let Some((run_bid, rf, desc, simdgroups, op_vals, op_dtypes)) = f2_run {
        let Some((store_dt, store_view, store_dtype)) = f2_stored else {
            return Err(Refuse::UnsupportedForm(
                "F2 cooperative matmul2d missing store".into(),
            ));
        };
        if !f2_init || store_dt != rf.destination.elem() {
            return Err(Refuse::UnsupportedForm(
                "F2 missing init or store type mismatch".into(),
            ));
        }
        let tile = select_tile(desc.m, desc.n, simdgroups)?;
        let ty = build_and_check_type(
            rf.left.elem(),
            rf.right.elem(),
            rf.destination.elem(),
            &meta.tensors,
        )?;
        let bm = i64::from(desc.m);
        let bn = i64::from(desc.n);
        let tgid_x_bn = Affine::tgid_x().scale(bn).unwrap();
        let tgid_y_bm = Affine::tgid_y().scale(bm).unwrap();

        let (k_origin, final_k, final_mode) = if let Some(li) = loop_info {
            if run_bid != li.body {
                return Err(Refuse::UnsupportedForm(
                    "F2 run must execute inside the K-loop body".into(),
                ));
            }
            if desc.k != KDim::Static(li.k_step) || desc.mode != Mode::MultiplyAccumulate {
                return Err(Refuse::UnsupportedForm(
                    "F2 loop run descriptor K must equal loop step and use multiply_accumulate"
                        .into(),
                ));
            }
            let mode = if f2_loaded {
                Mode::MultiplyAccumulate
            } else {
                Mode::Multiply
            };
            (Affine::loop_k(), li.k_bound, mode)
        } else {
            let mode = if f2_loaded {
                Mode::MultiplyAccumulate
            } else {
                Mode::Multiply
            };
            (Affine::konst(0), desc.k, mode)
        };

        let (a_o0, a_o1) = if desc.transpose_left {
            (tgid_y_bm, k_origin)
        } else {
            (k_origin, tgid_y_bm)
        };
        let (b_o0, b_o1) = if desc.transpose_right {
            (k_origin, tgid_x_bn)
        } else {
            (tgid_x_bn, k_origin)
        };
        check_operand(op_vals[0], op_dtypes[0], tensor_args[0], a_o0, a_o1)?;
        check_operand(op_vals[1], op_dtypes[1], tensor_args[1], b_o0, b_o1)?;
        check_operand(
            store_view,
            store_dtype,
            tensor_args[2],
            tgid_x_bn,
            tgid_y_bm,
        )?;

        let swizzle_group_m = if tile.bm >= 64 { 4 } else { 0 };
        return Ok(MatchedKernel {
            form: MatchedForm::F2CoopLoop,
            spec: KernelSpec {
                ty,
                tile,
                k: final_k,
                transpose: (desc.transpose_left, desc.transpose_right),
                mode: final_mode,
                iface: Interface::GarnetTensorV1 {
                    entry: meta.entry_name.clone(),
                    slots: [
                        meta.tensors[0].slot,
                        meta.tensors[1].slot,
                        meta.tensors[2].slot,
                    ],
                },
                swizzle_group_m,
            },
        });
    }

    Err(Refuse::UnsupportedForm(
        "kernel contains no recognized matmul2d run call".into(),
    ))
}

fn build_and_check_type(
    left: AirDataType,
    right: AirDataType,
    dest: AirDataType,
    tensors: &[TensorParam; 3],
) -> Result<MmaType, Refuse> {
    let a =
        map_elem(left).ok_or_else(|| Refuse::UnsupportedType(format!("left operand {left:?}")))?;
    let b = map_elem(right)
        .ok_or_else(|| Refuse::UnsupportedType(format!("right operand {right:?}")))?;
    let out =
        map_acc(dest).ok_or_else(|| Refuse::UnsupportedType(format!("dest operand {dest:?}")))?;
    let acc = if matches!((a, b, out), (ElemType::U8, ElemType::U8, AccType::I32)) {
        AccType::U32
    } else {
        out
    };
    if !elem_name_matches_input(&tensors[0].elem_name, a)
        || !elem_name_matches_input(&tensors[1].elem_name, b)
        || !elem_name_matches_out(&tensors[2].elem_name, out)
    {
        return Err(Refuse::UnsupportedType(format!(
            "tensor metadata types ({}, {}, {}) disagree with matmul2d ({a}, {b} -> {out})",
            tensors[0].elem_name, tensors[1].elem_name, tensors[2].elem_name
        )));
    }
    let ty = MmaType { a, b, acc, out };
    ty.validate()?;
    Ok(ty)
}

#[cfg(test)]
mod tests {
    use super::*;
    use metal2vulkan_air::intrinsics::{Elem, SimdgroupSize};
    use metal2vulkan_air::ir::build::{FunctionBuilder, ModuleBuilder};
    use metal2vulkan_air::ir::{CallAttrs, FastMath, Global, IntFlags, Linkage, TailKind};

    /// Build a synthetic AIR module representing an F1 tensor-destination `matmul2d` kernel.
    #[allow(clippy::too_many_arguments)]
    fn build_f1_module(
        entry: &str,
        desc_fields: [u64; 7],
        sg: u32,
        run_symbol: &str,
        arg_types: [&str; 3],
        origin_scale_m: u64,
        origin_scale_n: u64,
        extra_side_effect: bool,
    ) -> ModuleParts {
        let mut mb = ModuleBuilder::new();
        let void = mb.void();
        let i8t = mb.int(8);
        let i32t = mb.int(32);
        let i64t = mb.int(64);
        let v2i32 = mb.vector(i32t, 2);
        let p_dev = mb.ptr(AddrSpace::Device);
        let p_th = mb.ptr(AddrSpace::Thread);
        let p_const = mb.ptr(AddrSpace::Constant);

        // Descriptor struct type & constant global.
        let desc_ty = mb.struct_ty(&[i32t, i32t, i32t, i8t, i8t, i8t, i32t]);
        let f_consts = [
            mb.constant(i32t, Const::Int(desc_fields[0])),
            mb.constant(i32t, Const::Int(desc_fields[1])),
            mb.constant(i32t, Const::Int(desc_fields[2])),
            mb.constant(i8t, Const::Int(desc_fields[3])),
            mb.constant(i8t, Const::Int(desc_fields[4])),
            mb.constant(i8t, Const::Int(desc_fields[5])),
            mb.constant(i32t, Const::Int(desc_fields[6])),
        ];
        let desc_init = mb.constant(desc_ty, Const::Aggregate(f_consts.into()));
        let g_name = mb.sym("desc_const");
        let desc_global = mb.global(Global {
            name: g_name,
            value_ty: desc_ty,
            space: AddrSpace::Constant,
            constant: true,
            init: Some(desc_init),
            externally_initialized: false,
            linkage: Linkage::Internal,
            visibility: Default::default(),
            unnamed_addr: Default::default(),
            align: None,
            section: None,
        });
        let desc_addr = mb.global_addr(desc_global);

        // Tensor view wrapper struct: { [2 x i32], ptr addrspace(1) }
        let arr2 = mb.array(i32t, 2);
        let view_ty = mb.struct_ty(&[arr2, p_dev]);

        // Declarations: air.get_simdgroup_size.i32 and matmul2d run.
        let sg_fn_ty = mb.fn_ty(i32t, &[]);
        let sg_decl = mb.declare("air.get_simdgroup_size.i32", sg_fn_ty);

        let run_fn_ty = mb.fn_ty(void, &[p_const, p_th, i32t, p_th, i32t, p_th, i32t, i32t]);
        let run_decl = mb.declare(run_symbol, run_fn_ty);
        let sec_sym = mb.sym("air.externally_defined");
        mb.func_mut(run_decl).unwrap().section = Some(Section::Other(sec_sym));

        let extra_decl = if extra_side_effect {
            let et = mb.fn_ty(void, &[]);
            Some(mb.declare("unknown_side_effect", et))
        } else {
            None
        };

        // Define entry function.
        let k_fn_ty = mb.fn_ty(void, &[p_dev, p_dev, p_dev, v2i32]);
        let c0 = mb.const_int(i32t, 0);
        let c1 = mb.const_int(i32t, 1);
        let c0_64 = mb.const_int(i64t, 0);
        let c1_64 = mb.const_int(i64t, 1);
        let c_sm = mb.const_int(i32t, origin_scale_m);
        let c_sn = mb.const_int(i32t, origin_scale_n);
        let c_sg = mb.const_int(i32t, u64::from(sg));
        let c_off = mb.const_int(i32t, 1); // DescriptorType::Offset

        let mut fb = mb.define(entry, k_fn_ty);
        let k_id = fb.id();
        let a_arg = fb.arg(0);
        let b_arg = fb.arg(1);
        let c_arg = fb.arg(2);
        let tgid = fb.arg(3);

        let tgid_x = fb.push(i32t, InstKind::ExtractElement { vec: tgid, idx: c0 });
        let tgid_y = fb.push(i32t, InstKind::ExtractElement { vec: tgid, idx: c1 });
        let gx = fb.push(
            i32t,
            InstKind::BinOp {
                op: BinOp::Mul,
                flags: IntFlags::default(),
                fmf: FastMath::NONE,
                a: tgid_x,
                b: c_sn,
            },
        );
        let gy = fb.push(
            i32t,
            InstKind::BinOp {
                op: BinOp::Mul,
                flags: IntFlags::default(),
                fmf: FastMath::NONE,
                a: tgid_y,
                b: c_sm,
            },
        );

        let tl = desc_fields[3] != 0;
        let tr = desc_fields[4] != 0;
        let make_view = |fb: &mut FunctionBuilder<'_>, backing: Value, o0: Value, o1: Value| {
            let v = fb.push(
                p_th,
                InstKind::Alloca {
                    ty: view_ty,
                    count: c1,
                    align: None,
                },
            );
            let p_back = fb.push(
                p_th,
                InstKind::Gep {
                    src_ty: view_ty,
                    base: v,
                    indices: [c0_64, c1].into(),
                    inbounds: true,
                },
            );
            fb.push(
                void,
                InstKind::Store {
                    val: backing,
                    ptr: p_back,
                    align: None,
                    volatile: false,
                    atomic: None,
                },
            );
            let p_o0 = fb.push(
                p_th,
                InstKind::Gep {
                    src_ty: view_ty,
                    base: v,
                    indices: [c0_64, c0, c0_64].into(),
                    inbounds: true,
                },
            );
            fb.push(
                void,
                InstKind::Store {
                    val: o0,
                    ptr: p_o0,
                    align: None,
                    volatile: false,
                    atomic: None,
                },
            );
            let p_o1 = fb.push(
                p_th,
                InstKind::Gep {
                    src_ty: view_ty,
                    base: v,
                    indices: [c0_64, c0, c1_64].into(),
                    inbounds: true,
                },
            );
            fb.push(
                void,
                InstKind::Store {
                    val: o1,
                    ptr: p_o1,
                    align: None,
                    volatile: false,
                    atomic: None,
                },
            );
            v
        };

        let va = make_view(
            &mut fb,
            a_arg,
            if tl { gy } else { c0 },
            if tl { c0 } else { gy },
        );
        let vb = make_view(
            &mut fb,
            b_arg,
            if tr { c0 } else { gx },
            if tr { gx } else { c0 },
        );
        let vc = make_view(&mut fb, c_arg, gx, gy);

        let sg_sz = fb.push(
            i32t,
            InstKind::Call(Box::new(Call {
                callee: Callee::Air {
                    decl: sg_decl,
                    op: AirIntrinsic::SimdgroupSize(SimdgroupSize { ty: Elem::I32 }),
                },
                args: [].into(),
                fmf: FastMath::NONE,
                tail: TailKind::None,
                attrs: None,
                range: None,
            })),
        );
        let threads = fb.push(
            i32t,
            InstKind::BinOp {
                op: BinOp::Mul,
                flags: IntFlags::default(),
                fmf: FastMath::NONE,
                a: sg_sz,
                b: c_sg,
            },
        );
        if let Some(ed) = extra_decl {
            fb.push(
                void,
                InstKind::Call(Box::new(Call {
                    callee: Callee::Direct(ed),
                    args: [].into(),
                    fmf: FastMath::NONE,
                    tail: TailKind::None,
                    attrs: Some(Box::new(CallAttrs::default())),
                    range: None,
                })),
            );
        }
        fb.push(
            void,
            InstKind::Call(Box::new(Call {
                callee: Callee::Direct(run_decl),
                args: [desc_addr, va, c_off, vb, c_off, vc, c_off, threads].into(),
                fmf: FastMath::NONE,
                tail: TailKind::None,
                attrs: None,
                range: None,
            })),
        );
        fb.push(void, InstKind::Ret(None));
        fb.finish();

        // Build !air.kernel metadata.
        let mut input_mds = Vec::new();
        for (idx, ty_name) in arg_types.iter().enumerate() {
            let p_idx = mb.constant(i32t, Const::Int(idx as u64));
            let m_idx = mb.md(Md::Value(p_idx));
            let m_tensor = mb.md_string("air.tensor");
            let m_loc = mb.md_string("air.location_index");
            let slot_c = mb.constant(i32t, Const::Int(idx as u64));
            let m_slot = mb.md(Md::Value(slot_c));
            let one_c = mb.constant(i32t, Const::Int(1));
            let m_one = mb.md(Md::Value(one_c));
            let m_acc = mb.md_string(if idx == 2 {
                "air.read_write"
            } else {
                "air.read"
            });
            let m_as = mb.md_string("air.address_space");
            let m_tn_k = mb.md_string("air.arg_type_name");
            let m_tn_v = mb.md_string(&format!("tensor<{ty_name}, dextents<int, 2>>"));
            let node = mb.md_node(&[
                Some(m_idx),
                Some(m_tensor),
                Some(m_loc),
                Some(m_slot),
                Some(m_one),
                Some(m_acc),
                Some(m_as),
                Some(m_one),
                Some(m_tn_k),
                Some(m_tn_v),
            ]);
            input_mds.push(Some(node));
        }
        let p3 = mb.constant(i32t, Const::Int(3));
        let m_p3 = mb.md(Md::Value(p3));
        let m_tgid = mb.md_string("air.threadgroup_position_in_grid");
        input_mds.push(Some(mb.md_node(&[Some(m_p3), Some(m_tgid)])));

        let inputs_list = mb.md_node(&input_mds);
        let empty_out = mb.md_node(&[]);
        let fn_ptr = mb.ptr(AddrSpace::Generic);
        let fn_c = mb.constant(fn_ptr, Const::FuncAddr(k_id));
        let m_fn = mb.md(Md::Value(fn_c));
        let k_node = mb.md_node(&[Some(m_fn), Some(empty_out), Some(inputs_list)]);
        mb.named_md("air.kernel", &[k_node]);

        mb.finish_parts().unwrap()
    }

    #[test]
    fn f1_matches_dynamic_and_static_k_and_transposes() {
        // Dynamic K (encoded as 0 like macOS 26), 128x64 sg=4 FP16->F32
        let p = build_f1_module(
            "gemm_f16",
            [128, 64, 0, 0, 0, 0, 0],
            4,
            "__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32",
            ["half", "half", "float"],
            128,
            64,
            false,
        );
        let m = match_module(&p, Some("gemm_f16")).expect("F1 f16 dynamic K");
        assert_eq!(m.form, MatchedForm::F1TensorDest);
        assert_eq!(m.spec.ty, MmaType::F16_F32);
        assert_eq!(m.spec.tile.bm, 128);
        assert_eq!(m.spec.tile.bn, 64);
        assert_eq!(m.spec.tile.simdgroups, 4);
        assert_eq!(m.spec.k, KDim::Dynamic);
        assert_eq!(m.spec.swizzle_group_m, 4);

        // Static K, NT transpose, uchar -> int (u8_i32)
        let p_u8 = build_f1_module(
            "gemm_u8_nt",
            [64, 64, 256, 0, 1, 0, 1],
            4,
            "__tensorops_impl_matmul2d_op_run_dv_ui8_dv_ui8_dv_i32",
            ["uchar", "uchar", "int"],
            64,
            64,
            false,
        );
        let m_u8 = match_module(&p_u8, None).expect("F1 u8->i32 static K NT");
        assert_eq!(m_u8.spec.ty, MmaType::U8_I32);
        assert_eq!(m_u8.spec.k, KDim::Static(256));
        assert_eq!(m_u8.spec.transpose, (false, true));
        assert_eq!(m_u8.spec.mode, Mode::MultiplyAccumulate);
        crate::emit(&m_u8.spec).expect("emitted matched F1 kernel");
    }

    #[test]
    fn f2_matches_cooperative_tensor_k_loop() {
        let mut mb = ModuleBuilder::new();
        let void = mb.void();
        let i8t = mb.int(8);
        let i16t = mb.int(16);
        let i32t = mb.int(32);
        let i64t = mb.int(64);
        let i1t = mb.int(1);
        let v2i32 = mb.vector(i32t, 2);
        let p_dev = mb.ptr(AddrSpace::Device);
        let p_th = mb.ptr(AddrSpace::Thread);
        let p_const = mb.ptr(AddrSpace::Constant);

        let desc_ty = mb.struct_ty(&[i32t, i32t, i32t, i8t, i8t, i8t, i32t]);
        // 64x64x32 multiply_accumulate
        let f_consts = [
            mb.constant(i32t, Const::Int(64)),
            mb.constant(i32t, Const::Int(64)),
            mb.constant(i32t, Const::Int(32)),
            mb.constant(i8t, Const::Int(0)),
            mb.constant(i8t, Const::Int(0)),
            mb.constant(i8t, Const::Int(0)),
            mb.constant(i32t, Const::Int(1)),
        ];
        let desc_init = mb.constant(desc_ty, Const::Aggregate(f_consts.into()));
        let gn = mb.sym("d64");
        let dg = mb.global(Global {
            name: gn,
            value_ty: desc_ty,
            space: AddrSpace::Constant,
            constant: true,
            init: Some(desc_init),
            externally_initialized: false,
            linkage: Linkage::Internal,
            visibility: Default::default(),
            unnamed_addr: Default::default(),
            align: None,
            section: None,
        });
        let desc_addr = mb.global_addr(dg);

        let arr2 = mb.array(i32t, 2);
        let view_ty = mb.struct_ty(&[arr2, p_dev]);

        let sec = mb.sym("air.externally_defined");
        let sg_ty = mb.fn_ty(i32t, &[]);
        let sg_decl = mb.declare("air.get_simdgroup_size.i32", sg_ty);
        let ext_ty = mb.fn_ty(i32t, &[p_dev, i16t, i16t]);
        let ext_decl = mb.declare("air.get_extent_global_tensor.i32", ext_ty);

        let init_ty = mb.fn_ty(
            void,
            &[
                i32t, i32t, i32t, i32t, i8t, i8t, i8t, i32t, p_th, i32t, i32t, i32t, i32t,
            ],
        );
        let init_decl = mb.declare(
            "__tensorops_impl_matmul2d_op_cooperative_tensor_init",
            init_ty,
        );
        mb.func_mut(init_decl).unwrap().section = Some(Section::Other(sec));

        let gep_ty = mb.fn_ty(
            p_th,
            &[
                i32t, i32t, i32t, i32t, i8t, i8t, i8t, i32t, p_th, i16t, i32t, i32t, i32t,
            ],
        );
        let gep_decl = mb.declare(
            "__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer",
            gep_ty,
        );
        mb.func_mut(gep_decl).unwrap().section = Some(Section::Other(sec));

        let run_ty = mb.fn_ty(void, &[p_const, p_th, i32t, p_th, i32t, p_th, i32t]);
        let run_decl = mb.declare(
            "__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32",
            run_ty,
        );
        mb.func_mut(run_decl).unwrap().section = Some(Section::Other(sec));

        let st_ty = mb.fn_ty(
            void,
            &[
                i32t, i32t, i32t, i32t, i8t, i8t, i8t, i32t, p_th, p_th, i32t, i32t, i32t, i32t,
                i32t,
            ],
        );
        let st_decl = mb.declare(
            "__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32",
            st_ty,
        );
        mb.func_mut(st_decl).unwrap().section = Some(Section::Other(sec));

        let k_fn_ty = mb.fn_ty(void, &[p_dev, p_dev, p_dev, v2i32]);
        let c0 = mb.const_int(i32t, 0);
        let c1 = mb.const_int(i32t, 1);
        let c2 = mb.const_int(i32t, 2);
        let c4 = mb.const_int(i32t, 4);
        let c32 = mb.const_int(i32t, 32);
        let c64 = mb.const_int(i32t, 64);
        let c0_8 = mb.const_int(i8t, 0);
        let c0_16 = mb.const_int(i16t, 0);
        let c2_16 = mb.const_int(i16t, 2);
        let c_res = mb.const_int(i16t, u64::from(RESERVED_INDEX));
        let c0_64 = mb.const_int(i64t, 0);
        let c1_64 = mb.const_int(i64t, 1);
        let c_b16 = mb.const_int(i32t, u64::from(AirDataType::BFloat16.bits()));
        let c_f32 = mb.const_int(i32t, u64::from(AirDataType::Float32.bits()));

        let mut fb = mb.define("f2_bf16", k_fn_ty);
        let k_id = fb.id();
        let b_entry = BlockId::new(0);
        let b_hdr = fb.block();
        let b_body = fb.block();
        let b_exit = fb.block();

        let a_arg = fb.arg(0);
        let b_arg = fb.arg(1);
        let c_arg = fb.arg(2);
        let tgid = fb.arg(3);

        let tx = fb.push(i32t, InstKind::ExtractElement { vec: tgid, idx: c0 });
        let ty = fb.push(i32t, InstKind::ExtractElement { vec: tgid, idx: c1 });
        let gx = fb.push(
            i32t,
            InstKind::BinOp {
                op: BinOp::Mul,
                flags: IntFlags::default(),
                fmf: FastMath::NONE,
                a: tx,
                b: c64,
            },
        );
        let gy = fb.push(
            i32t,
            InstKind::BinOp {
                op: BinOp::Mul,
                flags: IntFlags::default(),
                fmf: FastMath::NONE,
                a: ty,
                b: c64,
            },
        );
        let sg_sz = fb.push(
            i32t,
            InstKind::Call(Box::new(Call {
                callee: Callee::Air {
                    decl: sg_decl,
                    op: AirIntrinsic::SimdgroupSize(SimdgroupSize { ty: Elem::I32 }),
                },
                args: [].into(),
                fmf: FastMath::NONE,
                tail: TailKind::None,
                attrs: None,
                range: None,
            })),
        );
        let threads = fb.push(
            i32t,
            InstKind::BinOp {
                op: BinOp::Mul,
                flags: IntFlags::default(),
                fmf: FastMath::NONE,
                a: sg_sz,
                b: c4,
            },
        );
        let k_ext = fb.push(
            i32t,
            InstKind::Call(Box::new(Call {
                callee: Callee::UnknownIntrinsic(ext_decl),
                args: [a_arg, c2_16, c0_16].into(),
                fmf: FastMath::NONE,
                tail: TailKind::None,
                attrs: None,
                range: None,
            })),
        );
        let coop_buf = fb.push(
            p_th,
            InstKind::Alloca {
                ty: i8t,
                count: c64,
                align: None,
            },
        );
        fb.push(
            void,
            InstKind::Call(Box::new(Call {
                callee: Callee::Direct(init_decl),
                args: [
                    c2, c64, c64, c32, c0_8, c0_8, c0_8, c1, coop_buf, c_b16, c_b16, c_f32, threads,
                ]
                .into(),
                fmf: FastMath::NONE,
                tail: TailKind::None,
                attrs: None,
                range: None,
            })),
        );
        let coop_ptr = fb.push(
            p_th,
            InstKind::Call(Box::new(Call {
                callee: Callee::Direct(gep_decl),
                args: [
                    c2, c64, c64, c32, c0_8, c0_8, c0_8, c1, coop_buf, c_res, c_b16, c_b16, c_f32,
                ]
                .into(),
                fmf: FastMath::NONE,
                tail: TailKind::None,
                attrs: None,
                range: None,
            })),
        );
        fb.push(
            void,
            InstKind::Br {
                dest: b_hdr,
                hints: None,
            },
        );

        // Header
        fb.switch_to(b_hdr);
        // Reserve PHI placeholder after building body or use provisional ID via known next index.
        // Push k_next in body first so we can wire PHI cleanly.
        fb.switch_to(b_body);
        // Create k_phi in header first? FunctionBuilder appends per-block; compute k_phi ID by
        // pushing PHI in header referencing k_next once we know it—actually FunctionBuilder does
        // not allow patching, so let's test the clean loop with known provisional id:
        // Actually in FunctionBuilder, provisional IDs are sequential `tmp.len()`!
        // Let's switch back to header and compute exact provisional IDs:
        fb.switch_to(b_hdr);
        let k_phi_prov = InstId::new(11); // Wait: let's avoid brittle index math!
                                          // Push a placeholder-free loop by switching to body only AFTER we know k_next's id?
                                          // No: k_next depends on k_phi, k_phi depends on k_next. We can push k_next first? No,
                                          // k_next needs k_phi's Value. Let's inspect `fb.push` return value!
                                          // Wait: `k_phi` is the very next push, so `k_phi`'s Value is `Value::Inst(k_phi_id)`,
                                          // and we can compute `k_next_id` deterministically as `k_phi_id + 3` (phi, icmp, condbr, then k_next is the first inst of b_body)!
        let _ = k_phi_prov;
        let phi_id_est = match fb.push(
            i32t,
            InstKind::BinOp {
                op: BinOp::Add,
                flags: IntFlags::default(),
                fmf: FastMath::NONE,
                a: c0,
                b: c0,
            },
        ) {
            Value::Inst(id) => id.raw(),
            _ => unreachable!(),
        };
        let k_phi_id = InstId::new(phi_id_est + 1);
        let k_next_id = InstId::new(phi_id_est + 4);
        let k_phi = fb.push(
            i32t,
            InstKind::Phi {
                incoming: [(c0, b_entry), (Value::Inst(k_next_id), b_body)].into(),
                fmf: FastMath::NONE,
            },
        );
        assert_eq!(k_phi, Value::Inst(k_phi_id));
        let cond = fb.push(
            i1t,
            InstKind::ICmp {
                pred: IntPredicate::Ult,
                a: k_phi,
                b: k_ext,
            },
        );
        fb.push(
            void,
            InstKind::CondBr {
                c: cond,
                t: b_body,
                f: b_exit,
                hints: None,
            },
        );

        // Body
        fb.switch_to(b_body);
        let k_next = fb.push(
            i32t,
            InstKind::BinOp {
                op: BinOp::Add,
                flags: IntFlags::default(),
                fmf: FastMath::NONE,
                a: k_phi,
                b: c32,
            },
        );
        assert_eq!(k_next, Value::Inst(k_next_id));

        let push_view = |fb: &mut FunctionBuilder<'_>, backing: Value, o0: Value, o1: Value| {
            let v = fb.push(
                p_th,
                InstKind::Alloca {
                    ty: view_ty,
                    count: c1,
                    align: None,
                },
            );
            let pb = fb.push(
                p_th,
                InstKind::Gep {
                    src_ty: view_ty,
                    base: v,
                    indices: [c0_64, c1].into(),
                    inbounds: true,
                },
            );
            fb.push(
                void,
                InstKind::Store {
                    val: backing,
                    ptr: pb,
                    align: None,
                    volatile: false,
                    atomic: None,
                },
            );
            let p0 = fb.push(
                p_th,
                InstKind::Gep {
                    src_ty: view_ty,
                    base: v,
                    indices: [c0_64, c0, c0_64].into(),
                    inbounds: true,
                },
            );
            fb.push(
                void,
                InstKind::Store {
                    val: o0,
                    ptr: p0,
                    align: None,
                    volatile: false,
                    atomic: None,
                },
            );
            let p1 = fb.push(
                p_th,
                InstKind::Gep {
                    src_ty: view_ty,
                    base: v,
                    indices: [c0_64, c0, c1_64].into(),
                    inbounds: true,
                },
            );
            fb.push(
                void,
                InstKind::Store {
                    val: o1,
                    ptr: p1,
                    align: None,
                    volatile: false,
                    atomic: None,
                },
            );
            v
        };
        let va = push_view(&mut fb, a_arg, k_phi, gy);
        let vb = push_view(&mut fb, b_arg, gx, k_phi);
        fb.push(
            void,
            InstKind::Call(Box::new(Call {
                callee: Callee::Direct(run_decl),
                args: [desc_addr, va, c1, vb, c1, coop_ptr, threads].into(),
                fmf: FastMath::NONE,
                tail: TailKind::None,
                attrs: None,
                range: None,
            })),
        );
        fb.push(
            void,
            InstKind::Br {
                dest: b_hdr,
                hints: None,
            },
        );

        // Exit
        fb.switch_to(b_exit);
        let vc = push_view(&mut fb, c_arg, gx, gy);
        fb.push(
            void,
            InstKind::Call(Box::new(Call {
                callee: Callee::Direct(st_decl),
                args: [
                    c2, c64, c64, c32, c0_8, c0_8, c0_8, c1, coop_buf, vc, c1, c2, c_b16, c_b16,
                    threads,
                ]
                .into(),
                fmf: FastMath::NONE,
                tail: TailKind::None,
                attrs: None,
                range: None,
            })),
        );
        fb.push(void, InstKind::Ret(None));
        fb.finish();

        // Metadata
        let mut input_mds = Vec::new();
        for (idx, ty_name) in ["bfloat", "bfloat", "float"].iter().enumerate() {
            let p_idx = mb.constant(i32t, Const::Int(idx as u64));
            let m_idx = mb.md(Md::Value(p_idx));
            let m_tensor = mb.md_string("air.tensor");
            let m_loc = mb.md_string("air.location_index");
            let slot_c = mb.constant(i32t, Const::Int(idx as u64));
            let m_slot = mb.md(Md::Value(slot_c));
            let one_c = mb.constant(i32t, Const::Int(1));
            let m_one = mb.md(Md::Value(one_c));
            let m_acc = mb.md_string(if idx == 2 {
                "air.read_write"
            } else {
                "air.read"
            });
            let m_as = mb.md_string("air.address_space");
            let m_tn_k = mb.md_string("air.arg_type_name");
            let m_tn_v = mb.md_string(&format!("tensor<{ty_name}, dextents<int, 2>>"));
            input_mds.push(Some(mb.md_node(&[
                Some(m_idx),
                Some(m_tensor),
                Some(m_loc),
                Some(m_slot),
                Some(m_one),
                Some(m_acc),
                Some(m_as),
                Some(m_one),
                Some(m_tn_k),
                Some(m_tn_v),
            ])));
        }
        let p3 = mb.constant(i32t, Const::Int(3));
        let m_p3 = mb.md(Md::Value(p3));
        let m_tgid = mb.md_string("air.threadgroup_position_in_grid");
        input_mds.push(Some(mb.md_node(&[Some(m_p3), Some(m_tgid)])));

        let inputs_list = mb.md_node(&input_mds);
        let empty_out = mb.md_node(&[]);
        let fn_ptr = mb.ptr(AddrSpace::Generic);
        let fn_c = mb.constant(fn_ptr, Const::FuncAddr(k_id));
        let m_fn = mb.md(Md::Value(fn_c));
        let k_node = mb.md_node(&[Some(m_fn), Some(empty_out), Some(inputs_list)]);
        mb.named_md("air.kernel", &[k_node]);

        let parts = mb.finish_parts().unwrap();
        let matched = match_module(&parts, Some("f2_bf16")).expect("F2 bf16 K-loop");
        assert_eq!(matched.form, MatchedForm::F2CoopLoop);
        assert_eq!(matched.spec.ty, MmaType::BF16_F32);
        assert_eq!(matched.spec.k, KDim::Dynamic);
        assert_eq!(matched.spec.mode, Mode::Multiply);
        assert_eq!(matched.spec.tile.bm, 64);
        assert_eq!(matched.spec.tile.bn, 64);
        assert_eq!(matched.spec.tile.simdgroups, 4);
        crate::emit(&matched.spec).expect("emit matched F2 kernel");
    }

    #[test]
    fn air_match_fails_closed_on_negative_cases() {
        // 1. Tile not in table (24x24)
        let bad_tile = build_f1_module(
            "bad_tile",
            [24, 24, 0, 0, 0, 0, 0],
            1,
            "__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32",
            ["half", "half", "float"],
            24,
            24,
            false,
        );
        assert!(matches!(
            match_module(&bad_tile, None),
            Err(Refuse::UnsupportedTile { .. })
        ));

        // 2. Unsupported element type (float x float -> float)
        let bad_ty = build_f1_module(
            "bad_ty",
            [16, 16, 0, 0, 0, 0, 0],
            1,
            "__tensorops_impl_matmul2d_op_run_dv_f32_dv_f32_dv_f32",
            ["float", "float", "float"],
            16,
            16,
            false,
        );
        assert!(matches!(
            match_module(&bad_ty, None),
            Err(Refuse::UnsupportedType(_))
        ));

        // 3. Non-affine / mismatched slice origin scale (32 instead of 16)
        let bad_origin = build_f1_module(
            "bad_origin",
            [16, 16, 0, 0, 0, 0, 0],
            1,
            "__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32",
            ["half", "half", "float"],
            32,
            16,
            false,
        );
        assert!(matches!(
            match_module(&bad_origin, None),
            Err(Refuse::NonAffineOrigin(_))
        ));

        // 4. Extra side effect call
        let side_fx = build_f1_module(
            "side_fx",
            [16, 16, 0, 0, 0, 0, 0],
            1,
            "__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32",
            ["half", "half", "float"],
            16,
            16,
            true,
        );
        assert!(matches!(
            match_module(&side_fx, None),
            Err(Refuse::SideEffect(_))
        ));

        // 5. Malformed binary container bytes
        assert!(matches!(
            match_air_bytes(b"NOT_A_METALLIB", None),
            Err(Refuse::InvalidAir(_))
        ));
    }
}
