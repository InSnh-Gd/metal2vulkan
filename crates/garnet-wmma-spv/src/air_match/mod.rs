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

use std::collections::{HashMap, HashSet};

use metal2vulkan_air::bitcode::{decode_module, DecodeOptions};
use metal2vulkan_air::budget::{Budget, Meter};
use metal2vulkan_air::container::{
    bitcode_stream, parse as parse_container, FunctionStage, Library,
};
use metal2vulkan_air::intrinsics::{
    AirIntrinsic, LlvmFloatOp, LlvmIntOp, LlvmIntrinsic, Math, MathFn, Sign, Tensor,
};
use metal2vulkan_air::ir::{
    AddrSpace, ArgIdx, BinOp, BlockId, Body, Call, Callee, CastOp, Const, ConstExpr, FuncId,
    InstId, InstKind, IntPredicate, Md, MdId, ModuleParts, Section, Type, Value,
};
use metal2vulkan_air::tensor_ops::{
    DataType as AirDataType, DescriptorType, MatMul2dFn, OperandForm, OperandIndex, RunForm,
    TensorSpace, DESCRIPTOR_BYTES, PREFIX, RESERVED_INDEX,
};

use crate::iface::Interface;
use crate::tile::select_tile_for_matmul;
use crate::types::{AccType, ElemType, MmaType};
use crate::{BiasBinding, EpilogueOp, KDim, KernelSpec, Mode, Refuse};

mod affine;
mod epilogue;
#[cfg(test)]
mod tests;

use affine::{eval_affine, eval_const_int, verify_bias_col_index, Affine};
use epilogue::match_epilogue_expr;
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

    // Verify parameter types match metadata: 3 device tensor pointers + optional 1D bias + tgid vector.
    let fn_params = match parts.types.get(func.ty) {
        Some(Type::Function { params, .. }) => params,
        _ => return Err(Refuse::InvalidAir("entry type is not a function".into())),
    };
    let expected_params = if kernel_meta.bias.is_some() { 5 } else { 4 };
    if fn_params.len() != expected_params {
        return Err(Refuse::UnsupportedForm(format!(
            "expected {expected_params} parameters, got {}",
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
    if let Some(b) = &kernel_meta.bias {
        let pty = fn_params
            .get(b.param_idx as usize)
            .and_then(|&tid| parts.types.get(tid));
        if !matches!(
            pty,
            Some(Type::Ptr {
                space: AddrSpace::Device
            })
        ) {
            return Err(Refuse::InvalidBindings(
                "bias parameter is not device pointer".into(),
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

    // Analyze body for F1 vs F2 (with optional fused VGPR epilogue).
    analyze_body(parts, body, &kernel_meta)
}

#[derive(Clone, Debug)]
struct TensorParam {
    param_idx: u32,
    slot: u32,
    elem_name: String,
}

#[derive(Clone, Debug)]
struct BiasParam {
    param_idx: u32,
    slot: u32,
    is_tensor: bool,
    elem_name: String,
}

struct KernelMeta {
    func: FuncId,
    entry_name: String,
    tensors: [TensorParam; 3],
    bias: Option<BiasParam>,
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

/// Extract `(rank, elem_name)` from `"tensor<half, dextents<int, 2>>"` or `"tensor<float, dextents<int, 1>>"`.
fn parse_tensor_type_rank_and_elem(s: &str) -> Option<(u32, &str)> {
    let inner = s.strip_prefix("tensor<")?;
    let (head, rest) = inner.split_once(',')?;
    let rest = rest.trim();
    let rank = if rest.starts_with("dextents<int, 2>>") || rest.starts_with("dextents<int32_t, 2>>")
    {
        2
    } else if rest.starts_with("dextents<int, 1>>") || rest.starts_with("dextents<int32_t, 1>>") {
        1
    } else {
        return None;
    };
    let elem = head
        .trim()
        .strip_prefix("device ")
        .unwrap_or(head.trim())
        .trim();
    let elem = elem.strip_prefix("const ").unwrap_or(elem).trim();
    Some((rank, elem))
}

fn clean_scalar_type_name(s: &str) -> &str {
    let s = s.trim();
    let s = s.strip_prefix("device ").unwrap_or(s).trim();
    let s = s.strip_prefix("const ").unwrap_or(s).trim();
    s.trim_end_matches('*').trim()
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
    let mut bias: Option<BiasParam> = None;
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
        let mut is_buffer = false;
        let mut is_tgid = false;
        let mut slot: Option<u32> = None;
        let mut addr_space: Option<u64> = None;
        let mut type_name: Option<String> = None;

        let mut i = 1usize;
        while i < fields.len() {
            let key = fields[i].and_then(|id| md_str(parts, id));
            match key {
                Some("air.tensor") => is_tensor = true,
                Some("air.buffer") => is_buffer = true,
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

        if is_tgid && !is_tensor && !is_buffer {
            if tgid_param.replace(param_idx).is_some() {
                return Err(Refuse::InvalidBindings(
                    "duplicate threadgroup_position_in_grid".into(),
                ));
            }
        } else if is_tensor && !is_tgid && !is_buffer {
            if addr_space != Some(1) {
                return Err(Refuse::InvalidBindings(
                    "tensor parameter must be in device address space 1".into(),
                ));
            }
            let slot = slot
                .filter(|&s| s < 31)
                .ok_or_else(|| Refuse::InvalidBindings("missing or invalid tensor slot".into()))?;
            let (rank, elem_name) = type_name
                .as_deref()
                .and_then(parse_tensor_type_rank_and_elem)
                .ok_or_else(|| {
                    Refuse::UnsupportedForm(format!(
                        "unsupported tensor arg_type_name {:?}",
                        type_name
                    ))
                })?;
            if rank == 2 {
                tensors.push(TensorParam {
                    param_idx,
                    slot,
                    elem_name: elem_name.to_owned(),
                });
            } else if rank == 1
                && bias
                    .replace(BiasParam {
                        param_idx,
                        slot,
                        is_tensor: true,
                        elem_name: elem_name.to_owned(),
                    })
                    .is_some()
            {
                return Err(Refuse::UnsupportedForm(
                    "multiple 1D bias parameters unsupported".into(),
                ));
            }
        } else if is_buffer && !is_tgid && !is_tensor {
            if addr_space != Some(1) {
                return Err(Refuse::InvalidBindings(
                    "bias buffer parameter must be in device address space 1".into(),
                ));
            }
            let slot = slot
                .filter(|&s| s < 31)
                .ok_or_else(|| Refuse::InvalidBindings("missing or invalid buffer slot".into()))?;
            let elem_name = type_name
                .as_deref()
                .map(clean_scalar_type_name)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    Refuse::UnsupportedForm(format!(
                        "unsupported buffer arg_type_name {:?}",
                        type_name
                    ))
                })?
                .to_owned();
            if bias
                .replace(BiasParam {
                    param_idx,
                    slot,
                    is_tensor: false,
                    elem_name,
                })
                .is_some()
            {
                return Err(Refuse::UnsupportedForm(
                    "multiple device buffer parameters unsupported".into(),
                ));
            }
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
            "expected exactly 3 2D tensor parameters, found {}",
            tensors.len()
        )));
    }
    let slots = [tensors[0].slot, tensors[1].slot, tensors[2].slot];
    if slots[0] == slots[1] || slots[0] == slots[2] || slots[1] == slots[2] {
        return Err(Refuse::InvalidBindings(format!(
            "duplicate tensor binding slots {slots:?}"
        )));
    }
    if let Some(b) = &bias {
        if slots.contains(&b.slot) {
            return Err(Refuse::InvalidBindings(format!(
                "bias slot {} collides with tensor slots {slots:?}",
                b.slot
            )));
        }
    }
    Ok(KernelMeta {
        func,
        entry_name,
        tensors: [tensors[0].clone(), tensors[1].clone(), tensors[2].clone()],
        bias,
        tgid_param,
    })
}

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
    CoopNumElements,
    CoopIsValidElement,
    CoopGetCoordinate,
    CoopGetElemPtr,
    CoopLoadDv(AirDataType),
    CoopStoreDv(AirDataType),
    SizeAs,
    SimdgroupSize,
    MemcpyDesc,
    TensorExtent,
    TensorDataPtr,
    TensorDirectRead,
    PureMath,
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
        Callee::Air {
            op: AirIntrinsic::Tensor(Tensor::GlobalDataPtr { .. }),
            ..
        } => Ok(MmCall::TensorDataPtr),
        Callee::Air {
            op: AirIntrinsic::Tensor(Tensor::GlobalRead { .. }),
            ..
        } => Ok(MmCall::TensorDirectRead),
        Callee::Air {
            op:
                AirIntrinsic::Math(Math {
                    f:
                        MathFn::FMax
                        | MathFn::Max
                        | MathFn::FMin
                        | MathFn::Min
                        | MathFn::Clamp
                        | MathFn::Saturate
                        | MathFn::Exp
                        | MathFn::Tanh
                        | MathFn::Fma
                        | MathFn::IMax(Sign::Signed)
                        | MathFn::IMin(Sign::Signed)
                        | MathFn::IClamp(_),
                    ..
                }),
            ..
        } => Ok(MmCall::PureMath),
        Callee::Llvm {
            op:
                LlvmIntrinsic::Float {
                    op: LlvmFloatOp::MaxNum | LlvmFloatOp::MinNum | LlvmFloatOp::Fma,
                    ..
                }
                | LlvmIntrinsic::Int {
                    op: LlvmIntOp::SMax | LlvmIntOp::SMin | LlvmIntOp::UMax | LlvmIntOp::UMin,
                    ..
                },
            ..
        } => Ok(MmCall::PureMath),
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
                    MatMul2dFn::TensorNumElements => return Ok(MmCall::CoopNumElements),
                    MatMul2dFn::TensorIsValidElement => return Ok(MmCall::CoopIsValidElement),
                    MatMul2dFn::TensorGetCoordinate => return Ok(MmCall::CoopGetCoordinate),
                    MatMul2dFn::TensorGetElementPointer => return Ok(MmCall::CoopGetElemPtr),
                    MatMul2dFn::Unmodeled => {
                        if let Some(rest) = name
                            .strip_prefix(PREFIX)
                            .and_then(|r| std::str::from_utf8(r).ok())
                        {
                            if let Some(elem) = rest
                                .strip_prefix("cooperative_tensor_load_dv_")
                                .and_then(parse_coop_tensor_elem)
                            {
                                return Ok(MmCall::CoopLoadDv(elem));
                            }
                            if let Some(elem) = rest
                                .strip_prefix("cooperative_tensor_store_dv_")
                                .and_then(parse_coop_tensor_elem)
                            {
                                return Ok(MmCall::CoopStoreDv(elem));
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

fn parse_coop_tensor_elem(tok: &str) -> Option<AirDataType> {
    match tok {
        "bf" => Some(AirDataType::BFloat16),
        other => AirDataType::from_token(other),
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
    header: BlockId,
    body: BlockId,
    exit: BlockId,
    k_phi: InstId,
    k_step: u32,
    k_bound: KDim,
}

/// Optional F2 post-loop cooperative-tensor epilogue loop metadata.
#[derive(Clone, Copy, Debug)]
struct EpilogueLoopInfo {
    header: BlockId,
    body: BlockId,
    work_block: BlockId,
    latch: BlockId,
    exit: BlockId,
    i_phi: InstId,
}

fn block_term(body: &Body, bid: BlockId) -> Option<&InstKind> {
    body.blocks
        .get(bid)
        .and_then(|b| b.last())
        .and_then(|id| body.insts.get(id))
        .map(|i| &i.kind)
}

fn is_coop_num_elements(parts: &ModuleParts, body: &Body, mut v: Value) -> bool {
    for _ in 0..4 {
        let Value::Inst(id) = v else {
            return false;
        };
        let Some(inst) = body.insts.get(id) else {
            return false;
        };
        match &inst.kind {
            InstKind::Cast {
                op: CastOp::ZExt | CastOp::SExt | CastOp::Trunc,
                v: inner,
            } => v = *inner,
            InstKind::Call(call) => {
                return matches!(classify_call(parts, call), Ok(MmCall::CoopNumElements));
            }
            _ => return false,
        }
    }
    false
}

fn is_coop_valid_elem(parts: &ModuleParts, body: &Body, v: Value, i_phi: InstId) -> bool {
    let Value::Inst(id) = v else {
        return false;
    };
    let Some(inst) = body.insts.get(id) else {
        return false;
    };
    let InstKind::Call(call) = &inst.kind else {
        return false;
    };
    if !matches!(classify_call(parts, call), Ok(MmCall::CoopIsValidElement)) {
        return false;
    }
    call.args
        .get(9)
        .is_some_and(|&arg| is_loop_index_expr(body, arg, i_phi))
}

fn is_loop_index_expr(body: &Body, mut v: Value, i_phi: InstId) -> bool {
    for _ in 0..4 {
        let Value::Inst(id) = v else {
            return false;
        };
        if id == i_phi {
            return true;
        }
        let Some(inst) = body.insts.get(id) else {
            return false;
        };
        match inst.kind {
            InstKind::Cast {
                op: CastOp::Trunc | CastOp::ZExt | CastOp::SExt,
                v: inner,
            } => v = inner,
            _ => return false,
        }
    }
    false
}

/// Detect canonical F2 K-loop and/or cooperative-tensor epilogue loop in `body`.
fn detect_f2_loops(
    parts: &ModuleParts,
    body: &Body,
    tensor_args: [ArgIdx; 3],
) -> Result<(Option<LoopInfo>, Option<EpilogueLoopInfo>), Refuse> {
    if body.blocks.len() == 1 {
        return Ok((None, None));
    }

    let mut k_loop: Option<LoopInfo> = None;
    let mut ep_loop: Option<EpilogueLoopInfo> = None;
    let mut guard_blocks: HashSet<BlockId> = HashSet::new();

    for (bid, blk) in body.blocks.iter() {
        let Some(InstKind::CondBr {
            c: cond,
            t: then_dest,
            f: else_dest,
            ..
        }) = block_term(body, bid)
        else {
            continue;
        };
        // Skip conditional branches that belong to an epilogue `if (is_valid_element(i))` guard;
        // we verify them when analyzing loop headers below.
        let has_phi = blk.inst_ids().any(|iid| {
            body.insts
                .get(iid)
                .is_some_and(|i| matches!(i.kind, InstKind::Phi { .. }))
        });
        if !has_phi {
            guard_blocks.insert(bid);
            continue;
        }

        // Determine loop latch (direct back-edge from `then_dest`, or guarded `then_dest -> if_then -> latch -> bid`).
        let (work_block, latch) = match block_term(body, *then_dest) {
            Some(InstKind::Br { dest, .. }) if *dest == bid => (*then_dest, *then_dest),
            Some(InstKind::CondBr {
                t: guard_t,
                f: guard_f,
                ..
            }) => {
                // Expect `guard_t` -> `guard_f` (latch) -> `bid`.
                let t_to_latch = matches!(block_term(body, *guard_t), Some(InstKind::Br { dest, .. }) if *dest == *guard_f);
                let latch_to_hdr = matches!(block_term(body, *guard_f), Some(InstKind::Br { dest, .. }) if *dest == bid);
                if !(t_to_latch && latch_to_hdr) {
                    return Err(Refuse::UnsupportedForm(
                        "conditional branch inside loop is not a canonical is_valid_element guard"
                            .into(),
                    ));
                }
                (*guard_t, *guard_f)
            }
            _ => {
                return Err(Refuse::UnsupportedForm(
                    "conditional branch is not a canonical F2 loop".into(),
                ));
            }
        };

        // Locate the sole 2-way induction PHI in `bid`.
        let mut phi_id = None;
        let mut step_val = None;
        for iid in blk.inst_ids() {
            if let Some(inst) = body.insts.get(iid) {
                if let InstKind::Phi { incoming, .. } = &inst.kind {
                    if incoming.len() != 2 || phi_id.is_some() {
                        return Err(Refuse::UnsupportedForm(
                            "F2 loop header must have a single 2-way induction PHI".into(),
                        ));
                    }
                    let mut init_zero = false;
                    let mut sv = None;
                    for &(val, pred) in incoming.iter() {
                        if pred == latch {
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
                                        sv = s.and_then(|x| u32::try_from(x).ok());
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
                    step_val = sv.filter(|&s| s > 0);
                }
            }
        }
        let phi_id =
            phi_id.ok_or_else(|| Refuse::UnsupportedForm("missing loop induction PHI".into()))?;
        let step =
            step_val.ok_or_else(|| Refuse::UnsupportedForm("non-constant loop step".into()))?;

        // Validate loop condition: `icmp ult/slt phi, bound`.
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
        if !matches!(pred, IntPredicate::Ult | IntPredicate::Slt) || a != Value::Inst(phi_id) {
            return Err(Refuse::UnsupportedForm(
                "loop condition must be idx < bound".into(),
            ));
        }

        if is_coop_num_elements(parts, body, b) {
            if step != 1 {
                return Err(Refuse::UnsupportedForm(
                    "epilogue loop step must be 1".into(),
                ));
            }
            if work_block != *then_dest {
                if let Some(InstKind::CondBr { c: gcond, .. }) = block_term(body, *then_dest) {
                    if !is_coop_valid_elem(parts, body, *gcond, phi_id) {
                        return Err(Refuse::UnsupportedForm(
                            "epilogue loop guard must be cooperative_tensor_is_valid_element"
                                .into(),
                        ));
                    }
                }
            }
            if ep_loop.is_some() {
                return Err(Refuse::UnsupportedForm(
                    "multiple epilogue loops in matmul2d kernel".into(),
                ));
            }
            ep_loop = Some(EpilogueLoopInfo {
                header: bid,
                body: *then_dest,
                work_block,
                latch,
                exit: *else_dest,
                i_phi: phi_id,
            });
        } else {
            if work_block != *then_dest {
                return Err(Refuse::UnsupportedForm(
                    "K-loop cannot contain inner conditional branches".into(),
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
                    "F2 loop bound must be constant, A/B tensor extent, or coop num_elements"
                        .into(),
                ));
            };
            if k_loop.is_some() {
                return Err(Refuse::UnsupportedForm(
                    "multiple K-loops in matmul2d kernel".into(),
                ));
            }
            k_loop = Some(LoopInfo {
                header: bid,
                body: *then_dest,
                exit: *else_dest,
                k_phi: phi_id,
                k_step: step,
                k_bound,
            });
        }
    }

    // Verify no stray guard blocks exist outside the recognized epilogue loop.
    for gb in guard_blocks {
        if ep_loop.is_none_or(|e| e.body != gb || e.work_block == e.body) {
            return Err(Refuse::UnsupportedForm(
                "unrecognized conditional branch in matmul2d kernel".into(),
            ));
        }
    }

    // Verify exact expected block count and sequential chaining if both loops exist.
    let mut allowed: HashSet<BlockId> = HashSet::new();
    allowed.insert(BlockId::new(0));
    if let Some(kl) = k_loop {
        allowed.insert(kl.header);
        allowed.insert(kl.body);
        allowed.insert(kl.exit);
    }
    if let Some(el) = ep_loop {
        allowed.insert(el.header);
        allowed.insert(el.body);
        allowed.insert(el.work_block);
        allowed.insert(el.latch);
        allowed.insert(el.exit);
    }
    if let (Some(kl), Some(el)) = (k_loop, ep_loop) {
        // K-loop exit must feed directly into epilogue header.
        if kl.exit != el.header
            && !matches!(block_term(body, kl.exit), Some(InstKind::Br { dest, .. }) if *dest == el.header)
        {
            return Err(Refuse::UnsupportedForm(
                "K-loop exit does not feed directly into epilogue loop".into(),
            ));
        }
    }
    if body.blocks.len() != allowed.len() {
        return Err(Refuse::UnsupportedForm(format!(
            "unexpected CFG with {} blocks (expected {})",
            body.blocks.len(),
            allowed.len()
        )));
    }
    if k_loop.is_none() && ep_loop.is_none() {
        return Err(Refuse::UnsupportedForm(
            "multi-block kernel without canonical F2 loop".into(),
        ));
    }
    Ok((k_loop, ep_loop))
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
    let bias_arg = meta.bias.as_ref().map(|b| ArgIdx::new(b.param_idx));
    let (loop_info, ep_loop) = detect_f2_loops(parts, body, tensor_args)?;
    let loop_k_phi = loop_info.map(|l| l.k_phi);
    if ep_loop.is_none() && meta.bias.is_some() {
        return Err(Refuse::UnsupportedForm(
            "4th bias parameter without cooperative-tensor epilogue loop".into(),
        ));
    }

    // Track stack allocas: tensor views, descriptor copies, cooperative storage, epilogue coords.
    let mut aliases: HashMap<InstId, InstId> = HashMap::new();
    let mut views: HashMap<InstId, TensorView> = HashMap::new();
    let mut view_geps: HashMap<InstId, (InstId, Option<usize>)> = HashMap::new();
    let mut desc_allocas: HashMap<InstId, RawDesc> = HashMap::new();
    let mut coop_storage_alloca: Option<InstId> = None;
    let mut coop_elem_ptr: Option<InstId> = None;

    // Epilogue loop tracking state (strictly scoped to `ep_loop`).
    let mut ep_elem_ptrs: HashSet<InstId> = HashSet::new();
    let mut ep_coord_alloca: Option<InstId> = None;
    let mut ep_coord_gep0: HashSet<InstId> = HashSet::new();
    let mut ep_coord_col_load: Option<InstId> = None;
    let mut ep_bias_ptr: Option<(InstId, Value)> = None; // (gep/data_ptr inst, index value)
    let mut ep_bias_tensor_coord_alloca: Option<InstId> = None;
    let mut ep_bias_tensor_coord_val: Option<Value> = None;
    let mut ep_bias_load: Option<(InstId, Value)> = None; // (load/read inst, bias index value)
    let mut ep_elem_load: Option<InstId> = None;
    let mut ep_elem_store: Option<Value> = None;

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

    let in_ep_work = |bid: BlockId| ep_loop.is_some_and(|e| bid == e.work_block);
    let in_ep_region = |bid: BlockId| {
        ep_loop.is_some_and(|e| {
            bid == e.header || bid == e.body || bid == e.work_block || bid == e.latch
        })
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
                    // Case 1: 1D device bias buffer indexing `gep bias, idx` inside epilogue work block.
                    if in_ep_work(bid)
                        && bias_arg.is_some_and(|ba| *base == Value::Arg(ba))
                        && meta.bias.as_ref().is_some_and(|b| !b.is_tensor)
                        && indices.len() == 1
                    {
                        ep_bias_ptr = Some((iid, indices[0]));
                        continue;
                    }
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
                    // Extract constant GEP path to identify backing pointer vs origin[0]/origin[1]
                    // or epilogue coordinate/bias-index stack alloca element 0.
                    let idxs: Vec<Option<u64>> = indices
                        .iter()
                        .map(|&iv| eval_const_int(parts, body, iv, 8))
                        .collect();
                    if idxs.iter().all(|x| *x == Some(0)) && !idxs.is_empty() {
                        ep_coord_gep0.insert(iid);
                    }
                    let field = match idxs.as_slice() {
                        [Some(0), Some(1)] => None,
                        [Some(0), Some(0), .., Some(0)] => Some(0),
                        [Some(0), Some(0), .., Some(1)] => Some(1),
                        [Some(0), Some(0)] | [Some(0)] => Some(0),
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
                    // Epilogue store back to cooperative destination element pointer.
                    if in_ep_work(bid) && ep_elem_ptrs.contains(&ptr_id) {
                        if ep_elem_store.replace(*val).is_some() {
                            return Err(Refuse::UnsupportedForm(
                                "multiple element stores in epilogue loop".into(),
                            ));
                        }
                        continue;
                    }
                    // Epilogue 1D bias tensor coordinate stack store (e.g. `coords[0] = bias_idx`).
                    if in_ep_work(bid)
                        && meta.bias.as_ref().is_some_and(|b| b.is_tensor)
                        && (views.contains_key(&ptr_id) || ep_coord_gep0.contains(&ptr_id))
                    {
                        let root = view_geps.get(&ptr_id).map_or(ptr_id, |&(r, _)| r);
                        if Some(root) != ep_coord_alloca && Some(root) != coop_storage_alloca {
                            ep_bias_tensor_coord_alloca = Some(root);
                            ep_bias_tensor_coord_val = Some(*val);
                            continue;
                        }
                    }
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
                    ptr,
                    volatile,
                    atomic,
                    ..
                } => {
                    if *volatile || atomic.is_some() {
                        return Err(Refuse::SideEffect("volatile or atomic load".into()));
                    }
                    if in_ep_work(bid) {
                        if let Some(pid) = resolve_ptr(*ptr, &aliases) {
                            if ep_elem_ptrs.contains(&pid) {
                                if ep_elem_load.replace(iid).is_some() {
                                    return Err(Refuse::UnsupportedForm(
                                        "multiple cooperative element loads in epilogue loop"
                                            .into(),
                                    ));
                                }
                                continue;
                            }
                            if ep_coord_alloca.is_some_and(|ca| {
                                pid == ca
                                    || (ep_coord_gep0.contains(&pid)
                                        && view_geps.get(&pid).is_some_and(|&(r, _)| r == ca))
                            }) {
                                if ep_coord_col_load.replace(iid).is_some() {
                                    return Err(Refuse::UnsupportedForm(
                                        "multiple coordinate loads in epilogue loop".into(),
                                    ));
                                }
                                continue;
                            }
                            if let Some((bptr, bidx)) = ep_bias_ptr {
                                if pid == bptr {
                                    if ep_bias_load.replace((iid, bidx)).is_some() {
                                        return Err(Refuse::UnsupportedForm(
                                            "multiple bias loads in epilogue loop".into(),
                                        ));
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                    return Err(Refuse::SideEffect(
                        "unexpected raw memory load in matmul2d kernel".into(),
                    ));
                }
                InstKind::AtomicRmw { .. } | InstKind::CmpXchg { .. } | InstKind::Fence(_) => {
                    return Err(Refuse::SideEffect("atomic/fence side effect".into()));
                }
                InstKind::Call(call) => {
                    let kind = classify_call(parts, call)?;
                    match kind {
                        MmCall::SimdgroupSize | MmCall::SizeAs | MmCall::TensorExtent => {}
                        MmCall::CoopNumElements | MmCall::CoopIsValidElement => {
                            if !in_ep_region(bid) {
                                return Err(Refuse::UnsupportedForm(
                                    "cooperative num_elements/is_valid outside epilogue loop"
                                        .into(),
                                ));
                            }
                        }
                        MmCall::PureMath => {
                            if !in_ep_work(bid) {
                                return Err(Refuse::UnsupportedForm(
                                    "math intrinsic outside epilogue loop".into(),
                                ));
                            }
                        }
                        MmCall::CoopGetCoordinate => {
                            if !in_ep_work(bid) {
                                return Err(Refuse::UnsupportedForm(
                                    "get_coordinate outside epilogue loop".into(),
                                ));
                            }
                            let el = ep_loop.unwrap();
                            let op_idx = call
                                .args
                                .first()
                                .and_then(|&v| eval_const_int(parts, body, v, 16))
                                .and_then(OperandIndex::from_raw);
                            let storage = call.args.get(8).and_then(|&v| resolve_ptr(v, &aliases));
                            let idx_ok = call
                                .args
                                .get(9)
                                .is_some_and(|&v| is_loop_index_expr(body, v, el.i_phi));
                            let coords = call
                                .args
                                .get(10)
                                .and_then(|&v| resolve_ptr(v, &aliases))
                                .map(|id| view_geps.get(&id).map_or(id, |&(r, _)| r));
                            if op_idx != Some(OperandIndex::Destination)
                                || storage != coop_storage_alloca
                                || !idx_ok
                            {
                                return Err(Refuse::UnsupportedForm(
                                    "unsupported cooperative_tensor_get_coordinate in epilogue"
                                        .into(),
                                ));
                            }
                            ep_coord_alloca = coords;
                        }
                        MmCall::TensorDataPtr => {
                            if !in_ep_work(bid) || !meta.bias.as_ref().is_some_and(|b| b.is_tensor)
                            {
                                return Err(Refuse::UnsupportedForm(
                                    "global tensor data pointer outside 1D bias epilogue".into(),
                                ));
                            }
                            let Some(ba) = bias_arg else {
                                return Err(Refuse::UnsupportedForm("missing bias arg".into()));
                            };
                            let rank = call
                                .args
                                .get(1)
                                .and_then(|&v| eval_const_int(parts, body, v, 8));
                            let coords_root = call
                                .args
                                .get(2)
                                .and_then(|&v| resolve_ptr(v, &aliases))
                                .map(|id| view_geps.get(&id).map_or(id, |&(r, _)| r));
                            if call.args.first() != Some(&Value::Arg(ba))
                                || rank != Some(1)
                                || coords_root != ep_bias_tensor_coord_alloca
                            {
                                return Err(Refuse::UnsupportedForm(
                                    "unsupported 1D bias tensor data pointer access".into(),
                                ));
                            }
                            let bidx = ep_bias_tensor_coord_val.ok_or_else(|| {
                                Refuse::UnsupportedForm("missing 1D bias tensor index".into())
                            })?;
                            ep_bias_ptr = Some((iid, bidx));
                        }
                        MmCall::TensorDirectRead => {
                            if !in_ep_work(bid) || !meta.bias.as_ref().is_some_and(|b| b.is_tensor)
                            {
                                return Err(Refuse::UnsupportedForm(
                                    "air.read_tensor outside 1D bias epilogue".into(),
                                ));
                            }
                            let Some(ba) = bias_arg else {
                                return Err(Refuse::UnsupportedForm("missing bias arg".into()));
                            };
                            let rank = call
                                .args
                                .get(1)
                                .and_then(|&v| eval_const_int(parts, body, v, 8));
                            let coords_root = call
                                .args
                                .get(2)
                                .and_then(|&v| resolve_ptr(v, &aliases))
                                .map(|id| view_geps.get(&id).map_or(id, |&(r, _)| r));
                            if call.args.first() != Some(&Value::Arg(ba))
                                || rank != Some(1)
                                || coords_root != ep_bias_tensor_coord_alloca
                            {
                                return Err(Refuse::UnsupportedForm(
                                    "unsupported 1D bias air.read_tensor access".into(),
                                ));
                            }
                            let bidx = ep_bias_tensor_coord_val.ok_or_else(|| {
                                Refuse::UnsupportedForm("missing 1D bias tensor index".into())
                            })?;
                            if ep_bias_load.replace((iid, bidx)).is_some() {
                                return Err(Refuse::UnsupportedForm(
                                    "multiple bias loads in epilogue loop".into(),
                                ));
                            }
                        }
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
                            let op_idx = call
                                .args
                                .first()
                                .and_then(|&v| eval_const_int(parts, body, v, 16))
                                .and_then(OperandIndex::from_raw);
                            let storage = call.args.get(8).and_then(|&v| resolve_ptr(v, &aliases));
                            let idx = call
                                .args
                                .get(9)
                                .and_then(|&v| eval_const_int(parts, body, v, 16));
                            if op_idx == Some(OperandIndex::Destination)
                                && storage == coop_storage_alloca
                                && idx == Some(u64::from(RESERVED_INDEX))
                            {
                                coop_elem_ptr = Some(iid);
                            } else if in_ep_work(bid)
                                && op_idx == Some(OperandIndex::Destination)
                                && storage == coop_storage_alloca
                                && call.args.get(9).is_some_and(|&v| {
                                    is_loop_index_expr(body, v, ep_loop.unwrap().i_phi)
                                })
                            {
                                ep_elem_ptrs.insert(iid);
                            } else {
                                return Err(Refuse::UnsupportedForm(
                                    "unsupported cooperative_tensor_get_element_pointer".into(),
                                ));
                            }
                        }
                        MmCall::CoopStoreDv(dt) => {
                            let expected_exit = ep_loop
                                .map(|e| e.exit)
                                .or_else(|| loop_info.map(|l| l.exit));
                            if let Some(exit_bid) = expected_exit {
                                if bid != exit_bid {
                                    return Err(Refuse::UnsupportedForm(
                                        "F2 cooperative store must occur in final exit block"
                                            .into(),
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
                                if loop_info.is_some()
                                    || ep_loop.is_some()
                                    || f1_run.is_some()
                                    || f2_run.is_some()
                                {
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
                InstKind::FNeg { .. } | InstKind::FCmp { .. } if in_ep_work(bid) => {}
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
        let ty = build_and_check_type(
            rf.left.elem(),
            rf.right.elem(),
            rf.destination.elem(),
            &meta.tensors,
        )?;
        let tile = select_tile_for_matmul(
            desc.m,
            desc.n,
            simdgroups,
            ty.elem_bytes(),
            (desc.transpose_left, desc.transpose_right),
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

        let swizzle_group_m = if tile.bm >= 64 { 8 } else { 0 };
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
                epilogue: Vec::new(),
                use_split_barrier: false,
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
        let ty = build_and_check_type(
            rf.left.elem(),
            rf.right.elem(),
            rf.destination.elem(),
            &meta.tensors,
        )?;
        let tile = select_tile_for_matmul(
            desc.m,
            desc.n,
            simdgroups,
            ty.elem_bytes(),
            (desc.transpose_left, desc.transpose_right),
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

        // Decode optional fused VGPR elementwise epilogue loop.
        let mut epilogue = Vec::new();
        if ep_loop.is_some() {
            let load_id = ep_elem_load.ok_or_else(|| {
                Refuse::UnsupportedForm("epilogue loop missing cooperative element load".into())
            })?;
            let store_val = ep_elem_store.ok_or_else(|| {
                Refuse::UnsupportedForm("epilogue loop missing cooperative element store".into())
            })?;
            let bias_ctx = match (&meta.bias, ep_bias_load) {
                (Some(bp), Some((bload, bidx))) => {
                    if !elem_name_matches_out(&bp.elem_name, ty.out) {
                        return Err(Refuse::UnsupportedType(format!(
                            "bias element type '{}' does not match output {}",
                            bp.elem_name, ty.out
                        )));
                    }
                    let coord_col = ep_coord_col_load.ok_or_else(|| {
                        Refuse::UnsupportedForm(
                            "1D bias load in epilogue missing get_coordinate column read".into(),
                        )
                    })?;
                    verify_bias_col_index(parts, body, bidx, tgid_arg, bn, coord_col)?;
                    Some((
                        bload,
                        BiasBinding {
                            slot: bp.slot,
                            is_tensor: bp.is_tensor,
                        },
                    ))
                }
                (None, None) => None,
                (Some(_), None) => {
                    return Err(Refuse::UnsupportedForm(
                        "unused 4th bias parameter in epilogue kernel".into(),
                    ));
                }
                (None, Some(_)) => {
                    return Err(Refuse::UnsupportedForm(
                        "unexpected bias load without 4th bias parameter".into(),
                    ));
                }
            };
            epilogue = match_epilogue_expr(parts, body, store_val, load_id, bias_ctx, ty.out)?;
            if epilogue.is_empty() {
                return Err(Refuse::UnsupportedForm(
                    "epilogue loop performs no recognized post-op".into(),
                ));
            }
            if meta.bias.is_some()
                && !epilogue
                    .iter()
                    .any(|op| matches!(op, EpilogueOp::Bias1D(_)))
            {
                return Err(Refuse::UnsupportedForm(
                    "bias load was not consumed as a fused Bias1D add".into(),
                ));
            }
        }

        let swizzle_group_m = if tile.bm >= 64 { 8 } else { 0 };
        let spec = KernelSpec {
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
            epilogue,
            use_split_barrier: false,
        };
        spec.validate_epilogue()?;
        return Ok(MatchedKernel {
            form: MatchedForm::F2CoopLoop,
            spec,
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
