//! Metal 4 `mpp::tensor_ops::convolution2d` canonicalization into plain AIR.
//!
//! Lowers Apple's `MPPTensorOpsConvolution2dImpl.h` declarations (`section "air.externally_defined"`,
//! `__tensorops_impl_convolution2d_op_*` and `__tensorops_impl_conv2d_*`) over Garnet's 272-byte
//! `rdna4_tensor_gpu_descriptor` into plain AIR loops (direct NHWC × HWIO -> NHWO 2D convolution
//! and cooperative destination tensor lifecycle with bias/activation epilogues), failing closed
//! (`Unsupported(Feature::Tensors)`) on any unmodeled layout, group count, or address space.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};

use crate::abi::{ArgTypeInfo, Builtin, EntryPoint, ParamBinding, ParamRole, Stage};
use crate::budget::Meter;
use crate::error::{DiagName, Error, Feature, Location, Unsupported};
use crate::intrinsics::{AirIntrinsic, LlvmIntrinsic};
use crate::ir::{
    AddrSpace, ArgIdx, BinOp, Body, Call, CallConv, Callee, CastOp, Const, ConstId, FastMath,
    FnAttrs, FuncId, Function, Inst, InstId, InstKind, IntPredicate, Linkage, ModuleParts, Param,
    ParamAttrs, Section, TailKind, Type, TypeId, UnnamedAddr, Value, Visibility,
};
use crate::tensor_ops::{DataType, DescriptorType, TensorSpace, RESERVED_INDEX, SECTION};

use super::inline;
use super::out::Out;
use super::rewrite::{append_params, invariant};

const PREFIX_OP: &[u8] = b"__tensorops_impl_convolution2d_op_";
const PREFIX_HELPER: &[u8] = b"__tensorops_impl_conv2d_";

const OFF_ADDRESS: u64 = 0;
const OFF_EXTENTS: u64 = 8;
const OFF_STRIDES: u64 = 136;
const OFF_RANK: u64 = 264;
const OFF_ELEM_BYTES: u64 = 268;

/// Maximum per-thread cooperative destination capacity allowed for static stack allocas.
const MAX_COOP_CAP: u32 = 256;

/// Entry-point parameter added when `conv2d::expand` distributes work across threadgroup lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ConvTid {
    param: u32,
}

impl ConvTid {
    pub fn binding(self) -> ParamBinding {
        ParamBinding {
            param: self.param,
            role: ParamRole::Builtin(Builtin::ThreadIndexInThreadgroup),
            unused: false,
            predicate: None,
            ty: ArgTypeInfo::default(),
            name: Some(DiagName::new("conv2d thread_index_in_threadgroup")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Conv2dFn {
    RunDirect {
        act_space: TensorSpace,
        act: DataType,
        w_space: TensorSpace,
        w: DataType,
        dst_space: TensorSpace,
        dst: DataType,
    },
    RunCoop {
        act_space: TensorSpace,
        act: DataType,
        w_space: TensorSpace,
        w: DataType,
        dst: DataType,
    },
    CoopDataSize,
    CoopNumElements,
    CoopElements,
    CoopGetCoordinate,
    CoopInit,
    CoopCopy,
    CoopMove,
    CoopDestroy,
    CoopIsValidElement,
    CoopLoad {
        space: TensorSpace,
        dst: DataType,
    },
    CoopStore {
        space: TensorSpace,
        dst: DataType,
    },
    Unmodeled,
}

fn parse_space(tok: &str) -> Option<TensorSpace> {
    match tok {
        "dv" => Some(TensorSpace::Device),
        "tg" => Some(TensorSpace::Threadgroup),
        "th" => Some(TensorSpace::Thread),
        _ => None,
    }
}

fn parse_conv_dt(tok: &str) -> Option<DataType> {
    match tok {
        "bf" | "b16" => Some(DataType::BFloat16),
        other => DataType::from_token(other),
    }
}

impl Conv2dFn {
    fn of_declaration(name: &[u8], section: Option<&[u8]>) -> Option<Self> {
        if section != Some(SECTION) {
            return None;
        }
        if let Some(rest) = name.strip_prefix(PREFIX_OP) {
            let Ok(rest) = std::str::from_utf8(rest) else {
                return Some(Self::Unmodeled);
            };
            if let Some(tail) = rest.strip_prefix("run_cooperative_") {
                let parts: Vec<&str> = tail.split('_').collect();
                if let [p0, p1, p2, p3, p4] = parts.as_slice() {
                    if let (Some(act_space), Some(act), Some(w_space), Some(w), Some(dst)) = (
                        parse_space(p0),
                        parse_conv_dt(p1),
                        parse_space(p2),
                        parse_conv_dt(p3),
                        parse_conv_dt(p4),
                    ) {
                        return Some(Self::RunCoop {
                            act_space,
                            act,
                            w_space,
                            w,
                            dst,
                        });
                    }
                }
                return Some(Self::Unmodeled);
            }
            if let Some(tail) = rest.strip_prefix("run_") {
                let parts: Vec<&str> = tail.split('_').collect();
                if let [p0, p1, p2, p3, p4, p5] = parts.as_slice() {
                    if let (
                        Some(act_space),
                        Some(act),
                        Some(w_space),
                        Some(w),
                        Some(dst_space),
                        Some(dst),
                    ) = (
                        parse_space(p0),
                        parse_conv_dt(p1),
                        parse_space(p2),
                        parse_conv_dt(p3),
                        parse_space(p4),
                        parse_conv_dt(p5),
                    ) {
                        return Some(Self::RunDirect {
                            act_space,
                            act,
                            w_space,
                            w,
                            dst_space,
                            dst,
                        });
                    }
                }
                return Some(Self::Unmodeled);
            }
            if let Some(tail) = rest.strip_prefix("cooperative_destination_tensor_load_") {
                let parts: Vec<&str> = tail.split('_').collect();
                if let [p0, p1] = parts.as_slice() {
                    if let (Some(space), Some(dst)) = (parse_space(p0), parse_conv_dt(p1)) {
                        return Some(Self::CoopLoad { space, dst });
                    }
                }
                return Some(Self::Unmodeled);
            }
            if let Some(tail) = rest.strip_prefix("cooperative_destination_tensor_store_") {
                let parts: Vec<&str> = tail.split('_').collect();
                if let [p0, p1] = parts.as_slice() {
                    if let (Some(space), Some(dst)) = (parse_space(p0), parse_conv_dt(p1)) {
                        return Some(Self::CoopStore { space, dst });
                    }
                }
                return Some(Self::Unmodeled);
            }
            return Some(Self::Unmodeled);
        }
        if let Some(rest) = name.strip_prefix(PREFIX_HELPER) {
            let Ok(rest) = std::str::from_utf8(rest) else {
                return Some(Self::Unmodeled);
            };
            return Some(match rest {
                "cooperative_destination_data_size" => Self::CoopDataSize,
                "cooperative_destination_tensor_num_elements" => Self::CoopNumElements,
                "cooperative_destination_tensor_elements" => Self::CoopElements,
                "cooperative_destination_tensor_get_coordinate" => Self::CoopGetCoordinate,
                "cooperative_destination_tensor_init" => Self::CoopInit,
                "cooperative_destination_tensor_copy" => Self::CoopCopy,
                "cooperative_destination_tensor_move" => Self::CoopMove,
                "cooperative_destination_tensor_destory"
                | "cooperative_destination_tensor_destroy" => Self::CoopDestroy,
                "cooperative_destination_tensor_is_valid_element" => Self::CoopIsValidElement,
                _ => Self::Unmodeled,
            });
        }
        None
    }
}

/// Decoded `mpp::tensor_ops::convolution2d_descriptor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Conv2dDesc {
    /// `[O, W_out, H_out, N]`; `-1` denotes `dynamic_extent`.
    dst_dims: [i32; 4],
    /// `[C, W_in, H_in, N]`; `-1` denotes `dynamic_extent`.
    src_dims: [i32; 4],
    /// `[KW, KH]`.
    kernel_dims: [i32; 2],
    /// `[stride_w, stride_h]`.
    strides: [i32; 2],
    /// `[dil_w, dil_h]`.
    dilations: [i32; 2],
    /// `false` = `mode::multiply`, `true` = `mode::multiply_accumulate`.
    accumulate: bool,
}

impl Conv2dDesc {
    fn static_dst_dims(&self) -> Option<[u32; 4]> {
        let mut out = [0u32; 4];
        for (slot, &d) in out.iter_mut().zip(self.dst_dims.iter()) {
            if d <= 0 {
                return None;
            }
            *slot = d as u32;
        }
        Some(out)
    }

    fn static_total_out(&self) -> Option<u32> {
        let [o, w, h, n] = self.static_dst_dims()?;
        o.checked_mul(w)?.checked_mul(h)?.checked_mul(n)
    }
}

fn declares_conv2d(parts: &ModuleParts, m: &mut Meter) -> Result<bool, Error> {
    for f in parts.funcs.values() {
        m.tick(1)?;
        if f.body.is_some() {
            continue;
        }
        let Some(name) = parts.symbols.get(f.name) else {
            continue;
        };
        let section = match f.section {
            Some(Section::Other(s)) => parts.symbols.get(s),
            _ => None,
        };
        if Conv2dFn::of_declaration(name, section).is_some() {
            return Ok(true);
        }
    }
    Ok(false)
}

fn site<'b>(parts: &ModuleParts, kind: &'b InstKind) -> Option<(Conv2dFn, &'b Call)> {
    let InstKind::Call(call) = kind else {
        return None;
    };
    let Callee::Direct(f) = call.callee else {
        return None;
    };
    let func = parts.funcs.get(f).filter(|f| f.body.is_none())?;
    let section = match func.section {
        Some(Section::Other(s)) => parts.symbols.get(s),
        _ => None,
    };
    let name = parts.symbols.get(func.name)?;
    Conv2dFn::of_declaration(name, section).map(|cf| (cf, call.as_ref()))
}

fn desc_arg_index(cf: Conv2dFn) -> Option<usize> {
    match cf {
        Conv2dFn::RunDirect { .. }
        | Conv2dFn::RunCoop { .. }
        | Conv2dFn::CoopDataSize
        | Conv2dFn::CoopNumElements
        | Conv2dFn::CoopGetCoordinate
        | Conv2dFn::CoopIsValidElement
        | Conv2dFn::CoopLoad { .. }
        | Conv2dFn::CoopStore { .. } => Some(0),
        Conv2dFn::CoopInit | Conv2dFn::CoopDestroy => Some(1),
        Conv2dFn::CoopCopy | Conv2dFn::CoopMove => Some(2),
        Conv2dFn::CoopElements | Conv2dFn::Unmodeled => None,
    }
}

fn strip_bitcasts(body: &Body, mut v: Value) -> Value {
    for _ in 0..8 {
        let Value::Inst(id) = v else { break };
        match body.insts.get(id).map(|i| &i.kind) {
            Some(InstKind::Cast {
                op: CastOp::Bitcast,
                v: inner,
            }) => v = *inner,
            _ => break,
        }
    }
    v
}

fn eval_int(body: &Body, parts: &ModuleParts, v: Value) -> Option<u64> {
    eval_at(body, parts, v, 64, &Cell::new(512))
}

fn eval_at(
    body: &Body,
    parts: &ModuleParts,
    v: Value,
    depth: u32,
    steps: &Cell<u32>,
) -> Option<u64> {
    let id = match v {
        Value::Const(c) => {
            return match parts.consts.get(c)?.value {
                Const::Int(x) => Some(x),
                Const::Null => Some(0),
                _ => None,
            };
        }
        Value::Inst(id) => id,
        Value::Arg(_) => return None,
    };
    let depth = depth.checked_sub(1)?;
    steps.set(steps.get().checked_sub(1)?);
    let inst = body.insts.get(id)?;
    let bits = match parts.types.get(inst.ty)? {
        Type::Int(b) => u32::from(*b),
        _ => return None,
    };
    let mask = |x: u64| {
        if bits >= 64 {
            x
        } else {
            x & ((1u64 << bits) - 1)
        }
    };
    let at = |x: Value| eval_at(body, parts, x, depth, steps);
    let value = match &inst.kind {
        InstKind::Call(call) => match call.callee {
            Callee::Air {
                op: AirIntrinsic::SimdgroupSize(_),
                ..
            } => 32,
            _ => return None,
        },
        InstKind::Cast { op, v } => {
            let x = at(*v)?;
            match op {
                CastOp::ZExt | CastOp::Trunc => x,
                _ => return None,
            }
        }
        InstKind::BinOp { op, a, b, .. } => {
            let (a, b) = (at(*a)?, at(*b)?);
            match op {
                BinOp::Add => a.wrapping_add(b),
                BinOp::Sub => a.wrapping_sub(b),
                BinOp::Mul => a.wrapping_mul(b),
                BinOp::Shl if b < u64::from(bits) => a << b,
                BinOp::LShr if b < u64::from(bits) => a >> b,
                BinOp::And => a & b,
                BinOp::Or => a | b,
                BinOp::Xor => a ^ b,
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(mask(value))
}

fn const_i32(parts: &ModuleParts, cid: ConstId) -> Option<i32> {
    match parts.consts.get(cid)?.value {
        Const::Int(x) => Some(x as u32 as i32),
        Const::Null => Some(0),
        _ => None,
    }
}

fn const_vec_i32<const N: usize>(parts: &ModuleParts, cid: ConstId) -> Option<[i32; N]> {
    match &parts.consts.get(cid)?.value {
        Const::Null => Some([0; N]),
        Const::Aggregate(elems) if elems.len() == N => {
            let mut out = [0i32; N];
            for (slot, &e) in out.iter_mut().zip(elems.iter()) {
                *slot = const_i32(parts, e)?;
            }
            Some(out)
        }
        _ => None,
    }
}

fn decode_descriptor_global(parts: &ModuleParts, v: Value) -> Option<Conv2dDesc> {
    let Value::Const(c) = v else {
        return None;
    };
    let Const::GlobalAddr(g) = parts.consts.get(c)?.value else {
        return None;
    };
    let global = parts.globals.get(g).filter(|g| g.constant)?;
    let init = parts.consts.get(global.init?)?;
    let Const::Aggregate(fields) = &init.value else {
        return None;
    };
    // Clang 21 emits either 10 unpadded fields or 12 packed fields (with [3 x i8] / [4 x i8]).
    let (dst_f, src_f, kern_f, act_lay_f, w_lay_f, stride_f, dil_f, groups_f, _relaxed_f, mode_f) =
        match fields.as_ref() {
            [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9] => (f0, f1, f2, f3, f4, f5, f6, f7, f8, f9),
            [f0, f1, f2, f3, f4, f5, f6, f7, f8, _, f10, _] => {
                (f0, f1, f2, f3, f4, f5, f6, f7, f8, f10)
            }
            _ => return None,
        };
    let dst_dims = const_vec_i32::<4>(parts, *dst_f)?;
    let src_dims = const_vec_i32::<4>(parts, *src_f)?;
    let kernel_dims = const_vec_i32::<2>(parts, *kern_f)?;
    let act_layout = const_i32(parts, *act_lay_f)?;
    let w_layout = const_i32(parts, *w_lay_f)?;
    let strides = const_vec_i32::<2>(parts, *stride_f)?;
    let dilations = const_vec_i32::<2>(parts, *dil_f)?;
    let groups = const_i32(parts, *groups_f)?;
    let mode = const_i32(parts, *mode_f)?;

    // Only NHWC activation (0), HWIO weights (0), groups == 1, positive kernel/stride/dilation,
    // and mode in {0=multiply, 1=multiply_accumulate} are modeled.
    if act_layout != 0
        || w_layout != 0
        || groups != 1
        || kernel_dims[0] <= 0
        || kernel_dims[1] <= 0
        || strides[0] <= 0
        || strides[1] <= 0
        || dilations[0] <= 0
        || dilations[1] <= 0
        || (mode != 0 && mode != 1)
    {
        return None;
    }
    Some(Conv2dDesc {
        dst_dims,
        src_dims,
        kernel_dims,
        strides,
        dilations,
        accumulate: mode == 1,
    })
}

#[derive(Default)]
struct CopyObj {
    copies: u32,
    other: bool,
    copy: Option<(Value, InstId)>,
}

type Copies = BTreeMap<InstId, Option<(Value, InstId)>>;

fn descriptor_copies(body: &Body, parts: &ModuleParts, m: &mut Meter) -> Result<Copies, Error> {
    let mut objects: HashMap<InstId, CopyObj> = HashMap::new();
    for inst in body.insts.values() {
        m.tick(1)?;
        if let Some((cf, call)) = site(parts, &inst.kind) {
            if let Some(didx) = desc_arg_index(cf) {
                if let Some(&arg) = call.args.get(didx) {
                    if let Value::Inst(root) = strip_bitcasts(body, arg) {
                        objects.entry(root).or_default();
                    }
                }
            }
        }
    }
    if objects.is_empty() {
        return Ok(Copies::new());
    }

    let mark_other = |objects: &mut HashMap<InstId, CopyObj>, v: Value| {
        if let Value::Inst(root) = strip_bitcasts(body, v) {
            if let Some(o) = objects.get_mut(&root) {
                o.other = true;
            }
        }
    };

    for (at, inst) in body.insts.iter() {
        m.tick(1)?;
        if matches!(
            inst.kind,
            InstKind::Cast {
                op: CastOp::Bitcast,
                ..
            }
        ) {
            continue;
        }
        let InstKind::Call(call) = &inst.kind else {
            inst.kind.for_each_value(|v| mark_other(&mut objects, v));
            continue;
        };
        let conv_didx = site(parts, &inst.kind).and_then(|(cf, _)| desc_arg_index(cf));
        let is_desc_copy = matches!(
            call.callee,
            Callee::Llvm {
                op: LlvmIntrinsic::Memcpy {
                    volatile: false,
                    ..
                },
                ..
            }
        ) && matches!(
            call.args.get(2).and_then(|&len| eval_int(body, parts, len)),
            Some(76 | 80)
        );
        if let Callee::Indirect { callee, .. } = call.callee {
            mark_other(&mut objects, callee);
        }
        for (pos, &v) in call.args.iter().enumerate() {
            if Some(pos) == conv_didx {
                continue;
            }
            if pos == 0 && is_desc_copy {
                if let Value::Inst(root) = strip_bitcasts(body, v) {
                    if let (Some(o), Some(&src)) = (objects.get_mut(&root), call.args.get(1)) {
                        o.copies += 1;
                        o.copy = Some((strip_bitcasts(body, src), at));
                        continue;
                    }
                }
            }
            mark_other(&mut objects, v);
        }
    }

    let mut out = Copies::new();
    for (id, o) in objects {
        out.insert(id, o.copy.filter(|_| o.copies == 1 && !o.other));
    }
    Ok(out)
}

fn descriptor_at(
    body: &Body,
    parts: &ModuleParts,
    v: Value,
    copies: &Copies,
) -> Option<Conv2dDesc> {
    let base = strip_bitcasts(body, v);
    let src = match base {
        Value::Inst(i) => copies.get(&i).copied().flatten()?.0,
        other => other,
    };
    decode_descriptor_global(parts, src)
}

fn dt_elem_info(dt: DataType) -> Option<(Type, u32, bool)> {
    // Returns `(air_type, byte_width, is_signed_int)`.
    Some(match dt {
        DataType::Float32 => (Type::Float, 4, false),
        DataType::Float16 => (Type::Half, 2, false),
        DataType::BFloat16 => (Type::BFloat, 2, false),
        DataType::Int8 => (Type::Int(8), 1, true),
        DataType::UInt8 => (Type::Int(8), 1, false),
        DataType::Int16 => (Type::Int(16), 2, true),
        DataType::UInt16 => (Type::Int(16), 2, false),
        DataType::Int32 => (Type::Int(32), 4, true),
        DataType::UInt32 => (Type::Int(32), 4, false),
        _ => return None,
    })
}

fn is_supported_conv_types(act: DataType, w: DataType, dst: DataType) -> bool {
    matches!(
        (act, w, dst),
        (
            DataType::Float16 | DataType::BFloat16 | DataType::Float32,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32,
        ) | (
            DataType::Int8 | DataType::UInt8,
            DataType::Int8 | DataType::UInt8,
            DataType::Int32,
        )
    )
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
    let name = format!("__m2v.conv2d.{name_prefix}.{}", parts.funcs.len());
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

/// Unpack a `metal::tensor` wrapper (`DescriptorType::Handle` or `DescriptorType::Offset`)
/// into `(desc_ptr: ptr addrspace(1), slice_offsets: [i32; 4])`.
fn unpack_tensor_wrapper(
    out: &mut Out<'_>,
    obj: Value,
    desc_ty: DescriptorType,
    m: &mut Meter,
) -> Result<(Value, [Value; 4]), Error> {
    let dev_ptr_ty = out.ptr_ty(AddrSpace::Device, m)?;
    let i32t = out.int_ty(32, m)?;
    let zero = out.k32(0, m)?;
    match desc_ty {
        DescriptorType::Handle => {
            let desc_ptr = out.load(dev_ptr_ty, obj, 8, m)?;
            Ok((desc_ptr, [zero; 4]))
        }
        DescriptorType::Offset => {
            let mut offs = [zero; 4];
            for (d, slot) in offs.iter_mut().enumerate() {
                let p = out.byte_gep_k(AddrSpace::Thread, obj, (d as u64) * 4, m)?;
                *slot = out.load(i32t, p, 4, m)?;
            }
            let dp = out.byte_gep_k(AddrSpace::Thread, obj, 16, m)?;
            let desc_ptr = out.load(dev_ptr_ty, dp, 8, m)?;
            Ok((desc_ptr, offs))
        }
        _ => Err(invariant("unsupported conv2d tensor descriptor type")),
    }
}

/// Cached 4D global tensor metadata loaded once from `rdna4_tensor_gpu_descriptor`.
struct LoadedTensor4D {
    base: Value,
    extents: [Value; 4],
    strides: [Value; 4],
    offs: [Value; 4],
    header_ok: Value,
}

fn load_tensor_4d(
    out: &mut Out<'_>,
    desc: Value,
    offs: [Value; 4],
    elem_bytes: u32,
    m: &mut Meter,
) -> Result<LoadedTensor4D, Error> {
    let i1t = out.int_ty(1, m)?;
    let i32t = out.int_ty(32, m)?;
    let i64t = out.int_ty(64, m)?;
    let zero64 = out.k64(0, m)?;

    let bp = out.byte_gep_k(AddrSpace::Device, desc, OFF_ADDRESS, m)?;
    let base = out.load(i64t, bp, 8, m)?;
    let base_ok = out.icmp(IntPredicate::Ne, base, zero64, m)?;

    let rp = out.byte_gep_k(AddrSpace::Device, desc, OFF_RANK, m)?;
    let rank = out.load(i32t, rp, 4, m)?;
    let four32 = out.k32(4, m)?;
    let rank_ok = out.icmp(IntPredicate::Eq, rank, four32, m)?;

    let ebp = out.byte_gep_k(AddrSpace::Device, desc, OFF_ELEM_BYTES, m)?;
    let eb = out.load(i32t, ebp, 4, m)?;
    let want_eb = out.k32(elem_bytes, m)?;
    let eb_ok = out.icmp(IntPredicate::Eq, eb, want_eb, m)?;

    let ok1 = out.bin(i1t, BinOp::And, base_ok, rank_ok, m)?;
    let header_ok = out.bin(i1t, BinOp::And, ok1, eb_ok, m)?;

    let mut extents = [zero64; 4];
    let mut strides = [zero64; 4];
    for (d, (ext_slot, str_slot)) in extents.iter_mut().zip(strides.iter_mut()).enumerate() {
        let ep = out.byte_gep_k(AddrSpace::Device, desc, OFF_EXTENTS + (d as u64) * 8, m)?;
        *ext_slot = out.load(i64t, ep, 8, m)?;
        let sp = out.byte_gep_k(AddrSpace::Device, desc, OFF_STRIDES + (d as u64) * 8, m)?;
        *str_slot = out.load(i64t, sp, 8, m)?;
    }

    Ok(LoadedTensor4D {
        base,
        extents,
        strides,
        offs,
        header_ok,
    })
}

/// Resolve `[d0, d1, d2, d3]` where `-1` reads `max(0, tensor.extents[d] - tensor.offs[d])`.
fn resolve_dims_4d(
    out: &mut Out<'_>,
    static_dims: [i32; 4],
    tensor: &LoadedTensor4D,
    m: &mut Meter,
) -> Result<[Value; 4], Error> {
    let i32t = out.int_ty(32, m)?;
    let zero32 = out.k32(0, m)?;
    let mut res = [zero32; 4];
    for ((dst_slot, &sdim), (&ext, &off)) in res
        .iter_mut()
        .zip(static_dims.iter())
        .zip(tensor.extents.iter().zip(tensor.offs.iter()))
    {
        if sdim >= 0 {
            *dst_slot = out.k32(sdim as u32, m)?;
        } else {
            let ext32 = out.cast(CastOp::Trunc, ext, i32t, m)?;
            let rem = out.bin(i32t, BinOp::Sub, ext32, off, m)?;
            let pos = out.icmp(IntPredicate::Sgt, rem, zero32, m)?;
            *dst_slot = out.select(i32t, pos, rem, zero32, m)?;
        }
    }
    Ok(res)
}

/// Compute `(byte_addr: i64, valid: i1)` for 4D logical coordinates `coords` + `tensor.offs`.
fn addr_4d(
    out: &mut Out<'_>,
    tensor: &LoadedTensor4D,
    coords: [Value; 4],
    m: &mut Meter,
) -> Result<(Value, Value), Error> {
    let i1t = out.int_ty(1, m)?;
    let i32t = out.int_ty(32, m)?;
    let i64t = out.int_ty(64, m)?;
    let mut valid = tensor.header_ok;
    let mut addr = tensor.base;
    for ((&coord, &off), (&ext, &stride)) in coords
        .iter()
        .zip(tensor.offs.iter())
        .zip(tensor.extents.iter().zip(tensor.strides.iter()))
    {
        let c_abs = out.bin(i32t, BinOp::Add, coord, off, m)?;
        let c64 = out.cast(CastOp::SExt, c_abs, i64t, m)?;
        let in_b = out.icmp(IntPredicate::Ult, c64, ext, m)?;
        valid = out.bin(i1t, BinOp::And, valid, in_b, m)?;
        let byte_off = out.bin(i64t, BinOp::Mul, c64, stride, m)?;
        addr = out.bin(i64t, BinOp::Add, addr, byte_off, m)?;
    }
    Ok((addr, valid))
}

fn read_elem_as_accum(
    out: &mut Out<'_>,
    tensor: &LoadedTensor4D,
    coords: [Value; 4],
    dt: DataType,
    is_int_accum: bool,
    m: &mut Meter,
) -> Result<Value, Error> {
    let (elem_ir, elem_bytes, is_signed) =
        dt_elem_info(dt).ok_or_else(|| invariant("checked conv2d elem type"))?;
    let elem_ty = out.ty(elem_ir, m)?;
    let accum_ty = if is_int_accum {
        out.int_ty(32, m)?
    } else {
        out.ty(Type::Float, m)?
    };
    let zero_acc = if is_int_accum {
        out.k32(0, m)?
    } else {
        out.f32k(0.0, m)?
    };
    let dev_ptr_ty = out.ptr_ty(AddrSpace::Device, m)?;
    let (addr, valid) = addr_4d(out, tensor, coords, m)?;
    out.cond_value(valid, accum_ty, zero_acc, m, &mut |out, m| {
        let ptr = out.cast(CastOp::IntToPtr, addr, dev_ptr_ty, m)?;
        let raw = out.load(elem_ty, ptr, u64::from(elem_bytes), m)?;
        if is_int_accum {
            if elem_bytes == 4 {
                Ok(raw)
            } else if is_signed {
                out.cast(CastOp::SExt, raw, accum_ty, m)
            } else {
                out.cast(CastOp::ZExt, raw, accum_ty, m)
            }
        } else if dt == DataType::Float32 {
            Ok(raw)
        } else {
            out.cast(CastOp::FPExt, raw, accum_ty, m)
        }
    })
}

fn convert_accum_to_dst(
    out: &mut Out<'_>,
    acc: Value,
    dst_dt: DataType,
    m: &mut Meter,
) -> Result<Value, Error> {
    let (elem_ir, _, _) =
        dt_elem_info(dst_dt).ok_or_else(|| invariant("checked conv2d dst type"))?;
    let dst_ty = out.ty(elem_ir, m)?;
    match dst_dt {
        DataType::Float32 | DataType::Int32 | DataType::UInt32 => Ok(acc),
        DataType::Float16 | DataType::BFloat16 => out.cast(CastOp::FPTrunc, acc, dst_ty, m),
        _ => Err(invariant("unsupported conv2d dst type")),
    }
}

fn convert_dst_to_accum(
    out: &mut Out<'_>,
    val: Value,
    dst_dt: DataType,
    is_int_accum: bool,
    m: &mut Meter,
) -> Result<Value, Error> {
    if is_int_accum || dst_dt == DataType::Float32 {
        Ok(val)
    } else {
        let f32t = out.ty(Type::Float, m)?;
        out.cast(CastOp::FPExt, val, f32t, m)
    }
}

fn write_elem_4d(
    out: &mut Out<'_>,
    tensor: &LoadedTensor4D,
    coords: [Value; 4],
    val: Value,
    dst_dt: DataType,
    m: &mut Meter,
) -> Result<(), Error> {
    let (_, elem_bytes, _) =
        dt_elem_info(dst_dt).ok_or_else(|| invariant("checked conv2d dst type"))?;
    let dev_ptr_ty = out.ptr_ty(AddrSpace::Device, m)?;
    let (addr, valid) = addr_4d(out, tensor, coords, m)?;
    cond_void(out, valid, m, &mut |out, m| {
        let ptr = out.cast(CastOp::IntToPtr, addr, dev_ptr_ty, m)?;
        out.store(val, ptr, u64::from(elem_bytes), m)
    })
}

/// Emit the inner `(kh, kw, c)` convolution dot product for one output coordinate `(o, ow, oh, n)`.
#[allow(clippy::too_many_arguments)]
fn emit_conv_dot(
    out: &mut Out<'_>,
    desc: &Conv2dDesc,
    act_t: &LoadedTensor4D,
    w_t: &LoadedTensor4D,
    src_dims: [Value; 4],
    out_coords: [Value; 4],
    off_w: Value,
    off_h: Value,
    init_acc: Value,
    act_dt: DataType,
    w_dt: DataType,
    is_int_accum: bool,
    m: &mut Meter,
) -> Result<Value, Error> {
    let i1t = out.int_ty(1, m)?;
    let i32t = out.int_ty(32, m)?;
    let accum_ty = if is_int_accum {
        i32t
    } else {
        out.ty(Type::Float, m)?
    };
    let [o, ow, oh, n] = out_coords;
    let [src_c, src_w, src_h, _src_n] = src_dims;
    let kw_lim = out.k32(desc.kernel_dims[0] as u32, m)?;
    let kh_lim = out.k32(desc.kernel_dims[1] as u32, m)?;
    let stride_w = out.k32(desc.strides[0] as u32, m)?;
    let stride_h = out.k32(desc.strides[1] as u32, m)?;
    let dil_w = out.k32(desc.dilations[0] as u32, m)?;
    let dil_h = out.k32(desc.dilations[1] as u32, m)?;
    let zero32 = out.k32(0, m)?;

    let base_iw = out.bin(i32t, BinOp::Mul, ow, stride_w, m)?;
    let base_iw = out.bin(i32t, BinOp::Add, base_iw, off_w, m)?;
    let base_ih = out.bin(i32t, BinOp::Mul, oh, stride_h, m)?;
    let base_ih = out.bin(i32t, BinOp::Add, base_ih, off_h, m)?;

    let res = out.counted_loop(
        kh_lim,
        &[(accum_ty, init_acc)],
        m,
        &mut |out, kh, acc_h, m| {
            let acc_h0 = *acc_h
                .first()
                .ok_or_else(|| invariant("conv2d kh loop carries 1 accumulator"))?;
            let dh = out.bin(i32t, BinOp::Mul, kh, dil_h, m)?;
            let ih = out.bin(i32t, BinOp::Add, base_ih, dh, m)?;
            let ih_ge0 = out.icmp(IntPredicate::Sge, ih, zero32, m)?;
            let ih_lt = out.icmp(IntPredicate::Slt, ih, src_h, m)?;
            let ih_ok = out.bin(i1t, BinOp::And, ih_ge0, ih_lt, m)?;
            let after_kh = out.cond_value(ih_ok, accum_ty, acc_h0, m, &mut |out, m| {
                let res_w = out.counted_loop(
                    kw_lim,
                    &[(accum_ty, acc_h0)],
                    m,
                    &mut |out, kw, acc_w, m| {
                        let acc_w0 = *acc_w
                            .first()
                            .ok_or_else(|| invariant("conv2d kw loop carries 1 accumulator"))?;
                        let dw = out.bin(i32t, BinOp::Mul, kw, dil_w, m)?;
                        let iw = out.bin(i32t, BinOp::Add, base_iw, dw, m)?;
                        let iw_ge0 = out.icmp(IntPredicate::Sge, iw, zero32, m)?;
                        let iw_lt = out.icmp(IntPredicate::Slt, iw, src_w, m)?;
                        let iw_ok = out.bin(i1t, BinOp::And, iw_ge0, iw_lt, m)?;
                        let after_kw =
                            out.cond_value(iw_ok, accum_ty, acc_w0, m, &mut |out, m| {
                                let res_c = out.counted_loop(
                                    src_c,
                                    &[(accum_ty, acc_w0)],
                                    m,
                                    &mut |out, c, acc_c, m| {
                                        let acc_c0 = *acc_c.first().ok_or_else(|| {
                                            invariant("conv2d c loop carries 1 accumulator")
                                        })?;
                                        let av = read_elem_as_accum(
                                            out,
                                            act_t,
                                            [c, iw, ih, n],
                                            act_dt,
                                            is_int_accum,
                                            m,
                                        )?;
                                        let wv = read_elem_as_accum(
                                            out,
                                            w_t,
                                            [o, c, kw, kh],
                                            w_dt,
                                            is_int_accum,
                                            m,
                                        )?;
                                        let next = if is_int_accum {
                                            let prod = out.bin(i32t, BinOp::Mul, av, wv, m)?;
                                            out.bin(i32t, BinOp::Add, acc_c0, prod, m)?
                                        } else {
                                            out.intrinsic(
                                                "llvm.fma.f32",
                                                accum_ty,
                                                &[accum_ty, accum_ty, accum_ty],
                                                &[av, wv, acc_c0],
                                                m,
                                            )?
                                        };
                                        Ok(vec![next])
                                    },
                                )?;
                                res_c
                                    .first()
                                    .copied()
                                    .ok_or_else(|| invariant("conv2d c loop result"))
                            })?;
                        Ok(vec![after_kw])
                    },
                )?;
                res_w
                    .first()
                    .copied()
                    .ok_or_else(|| invariant("conv2d kw loop result"))
            })?;
            Ok(vec![after_kh])
        },
    )?;
    res.first()
        .copied()
        .ok_or_else(|| invariant("conv2d kh loop result"))
}

/// Decode flattened output index `flat` into `[o, ow, oh, n]` given `dims = [O, W, H, N]`.
fn decode_coords_4d(
    out: &mut Out<'_>,
    flat: Value,
    dims: [Value; 4],
    m: &mut Meter,
) -> Result<[Value; 4], Error> {
    let i32t = out.int_ty(32, m)?;
    let [o_dim, w_dim, h_dim, _n_dim] = dims;
    let o = out.bin(i32t, BinOp::URem, flat, o_dim, m)?;
    let t1 = out.bin(i32t, BinOp::UDiv, flat, o_dim, m)?;
    let ow = out.bin(i32t, BinOp::URem, t1, w_dim, m)?;
    let t2 = out.bin(i32t, BinOp::UDiv, t1, w_dim, m)?;
    let oh = out.bin(i32t, BinOp::URem, t2, h_dim, m)?;
    let n = out.bin(i32t, BinOp::UDiv, t2, h_dim, m)?;
    Ok([o, ow, oh, n])
}

#[allow(clippy::too_many_arguments)]
fn synth_run_direct(
    parts: &mut ModuleParts,
    desc: Conv2dDesc,
    act_dt: DataType,
    act_dty: DescriptorType,
    w_dt: DataType,
    w_dty: DescriptorType,
    dst_dt: DataType,
    dst_dty: DescriptorType,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let th_ptr = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Thread,
        },
        m,
    )?;
    let i32t = parts.types.intern(Type::Int(32), m)?;
    let void_ty = parts.types.intern(Type::Void, m)?;
    let (_, act_eb, _) = dt_elem_info(act_dt).ok_or_else(|| invariant("act dt"))?;
    let (_, w_eb, _) = dt_elem_info(w_dt).ok_or_else(|| invariant("w dt"))?;
    let (_, dst_eb, _) = dt_elem_info(dst_dt).ok_or_else(|| invariant("dst dt"))?;
    let is_int_accum = act_dt.is_integer();

    let mut out = Out::new(parts);
    out.open(None)?;
    // Params: (act_obj, w_obj, dst_obj, offset_ptr, threads, tid)
    let act_obj = Value::Arg(ArgIdx::new(0));
    let w_obj = Value::Arg(ArgIdx::new(1));
    let dst_obj = Value::Arg(ArgIdx::new(2));
    let offset_ptr = Value::Arg(ArgIdx::new(3));
    let threads = Value::Arg(ArgIdx::new(4));
    let tid = Value::Arg(ArgIdx::new(5));

    let (act_desc, act_offs) = unpack_tensor_wrapper(&mut out, act_obj, act_dty, m)?;
    let (w_desc, w_offs) = unpack_tensor_wrapper(&mut out, w_obj, w_dty, m)?;
    let (dst_desc, dst_offs) = unpack_tensor_wrapper(&mut out, dst_obj, dst_dty, m)?;

    let act_t = load_tensor_4d(&mut out, act_desc, act_offs, act_eb, m)?;
    let w_t = load_tensor_4d(&mut out, w_desc, w_offs, w_eb, m)?;
    let dst_t = load_tensor_4d(&mut out, dst_desc, dst_offs, dst_eb, m)?;

    let dst_dims = resolve_dims_4d(&mut out, desc.dst_dims, &dst_t, m)?;
    let src_dims = resolve_dims_4d(&mut out, desc.src_dims, &act_t, m)?;

    let off_w = out.load(i32t, offset_ptr, 4, m)?;
    let off_h_ptr = out.byte_gep_k(AddrSpace::Thread, offset_ptr, 4, m)?;
    let off_h = out.load(i32t, off_h_ptr, 4, m)?;

    let ow_prod = out.bin(i32t, BinOp::Mul, dst_dims[0], dst_dims[1], m)?;
    let owh_prod = out.bin(i32t, BinOp::Mul, ow_prod, dst_dims[2], m)?;
    let total_out = out.bin(i32t, BinOp::Mul, owh_prod, dst_dims[3], m)?;

    let zero32 = out.k32(0, m)?;
    let valid_total = out.icmp(IntPredicate::Ugt, total_out, zero32, m)?;
    let valid_threads = out.icmp(IntPredicate::Ugt, threads, zero32, m)?;
    let i1t = out.int_ty(1, m)?;
    let run_ok = out.bin(i1t, BinOp::And, valid_total, valid_threads, m)?;

    cond_void(&mut out, run_ok, m, &mut |out, m| {
        let _ = out.range_loop(
            (i32t, tid, total_out, threads),
            &[],
            m,
            &mut |out, flat, _, m| {
                let coords = decode_coords_4d(out, flat, dst_dims, m)?;
                let init_acc = if desc.accumulate {
                    read_elem_as_accum(out, &dst_t, coords, dst_dt, is_int_accum, m)?
                } else if is_int_accum {
                    out.k32(0, m)?
                } else {
                    out.f32k(0.0, m)?
                };
                let acc = emit_conv_dot(
                    out,
                    &desc,
                    &act_t,
                    &w_t,
                    src_dims,
                    coords,
                    off_w,
                    off_h,
                    init_acc,
                    act_dt,
                    w_dt,
                    is_int_accum,
                    m,
                )?;
                let stored = convert_accum_to_dst(out, acc, dst_dt, m)?;
                write_elem_4d(out, &dst_t, coords, stored, dst_dt, m)?;
                Ok(Vec::new())
            },
        )?;
        Ok(())
    })?;

    out.ret(None, m)?;
    let Out { body, parts, .. } = out;
    push_helper(
        parts,
        "run_direct",
        void_ty,
        &[th_ptr, th_ptr, th_ptr, th_ptr, i32t, i32t],
        body,
        m,
    )
}

#[allow(clippy::too_many_arguments)]
fn synth_run_coop(
    parts: &mut ModuleParts,
    desc: Conv2dDesc,
    cap: u32,
    threads: u32,
    act_dt: DataType,
    act_dty: DescriptorType,
    w_dt: DataType,
    w_dty: DescriptorType,
    dst_dt: DataType,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let th_ptr = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Thread,
        },
        m,
    )?;
    let i32t = parts.types.intern(Type::Int(32), m)?;
    let void_ty = parts.types.intern(Type::Void, m)?;
    let (_, act_eb, _) = dt_elem_info(act_dt).ok_or_else(|| invariant("act dt"))?;
    let (_, w_eb, _) = dt_elem_info(w_dt).ok_or_else(|| invariant("w dt"))?;
    let (dst_ir, dst_eb, _) = dt_elem_info(dst_dt).ok_or_else(|| invariant("dst dt"))?;
    let dst_ty = parts.types.intern(dst_ir, m)?;
    let is_int_accum = act_dt.is_integer();
    let total_out = desc
        .static_total_out()
        .ok_or_else(|| invariant("static coop dst dims"))?;
    let static_dst = desc
        .static_dst_dims()
        .ok_or_else(|| invariant("static coop dst dims"))?;

    let mut out = Out::new(parts);
    out.open(None)?;
    // Params: (act_obj, w_obj, storage, offset_ptr, tid)
    let act_obj = Value::Arg(ArgIdx::new(0));
    let w_obj = Value::Arg(ArgIdx::new(1));
    let storage = Value::Arg(ArgIdx::new(2));
    let offset_ptr = Value::Arg(ArgIdx::new(3));
    let tid = Value::Arg(ArgIdx::new(4));

    let (act_desc, act_offs) = unpack_tensor_wrapper(&mut out, act_obj, act_dty, m)?;
    let (w_desc, w_offs) = unpack_tensor_wrapper(&mut out, w_obj, w_dty, m)?;
    let act_t = load_tensor_4d(&mut out, act_desc, act_offs, act_eb, m)?;
    let w_t = load_tensor_4d(&mut out, w_desc, w_offs, w_eb, m)?;
    let src_dims = resolve_dims_4d(&mut out, desc.src_dims, &act_t, m)?;
    let dst_dims = [
        out.k32(static_dst[0], m)?,
        out.k32(static_dst[1], m)?,
        out.k32(static_dst[2], m)?,
        out.k32(static_dst[3], m)?,
    ];

    let off_w = out.load(i32t, offset_ptr, 4, m)?;
    let off_h_ptr = out.byte_gep_k(AddrSpace::Thread, offset_ptr, 4, m)?;
    let off_h = out.load(i32t, off_h_ptr, 4, m)?;

    let cap_v = out.k32(cap, m)?;
    let threads_v = out.k32(threads, m)?;
    let total_v = out.k32(total_out, m)?;
    let i64t = out.int_ty(64, m)?;
    let dst_eb64 = out.k64(u64::from(dst_eb), m)?;

    let _ = out.counted_loop(cap_v, &[], m, &mut |out, i, _, m| {
        let base_flat = out.bin(i32t, BinOp::Mul, i, threads_v, m)?;
        let flat = out.bin(i32t, BinOp::Add, base_flat, tid, m)?;
        let in_b = out.icmp(IntPredicate::Ult, flat, total_v, m)?;
        cond_void(out, in_b, m, &mut |out, m| {
            let coords = decode_coords_4d(out, flat, dst_dims, m)?;
            let i64_idx = out.cast(CastOp::ZExt, i, i64t, m)?;
            let byte_off = out.bin(i64t, BinOp::Mul, i64_idx, dst_eb64, m)?;
            let elem_ptr = out.byte_gep(AddrSpace::Thread, storage, byte_off, m)?;
            let init_acc = if desc.accumulate {
                let prev = out.load(dst_ty, elem_ptr, u64::from(dst_eb), m)?;
                convert_dst_to_accum(out, prev, dst_dt, is_int_accum, m)?
            } else if is_int_accum {
                out.k32(0, m)?
            } else {
                out.f32k(0.0, m)?
            };
            let acc = emit_conv_dot(
                out,
                &desc,
                &act_t,
                &w_t,
                src_dims,
                coords,
                off_w,
                off_h,
                init_acc,
                act_dt,
                w_dt,
                is_int_accum,
                m,
            )?;
            let stored = convert_accum_to_dst(out, acc, dst_dt, m)?;
            out.store(stored, elem_ptr, u64::from(dst_eb), m)
        })?;
        Ok(Vec::new())
    })?;

    out.ret(None, m)?;
    let Out { body, parts, .. } = out;
    push_helper(
        parts,
        "run_coop",
        void_ty,
        &[th_ptr, th_ptr, th_ptr, th_ptr, i32t],
        body,
        m,
    )
}

fn synth_coop_init(
    parts: &mut ModuleParts,
    cap: u32,
    dst_dt: DataType,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let th_ptr = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Thread,
        },
        m,
    )?;
    let void_ty = parts.types.intern(Type::Void, m)?;
    let (dst_ir, dst_eb, _) = dt_elem_info(dst_dt).ok_or_else(|| invariant("dst dt"))?;
    let dst_ty = parts.types.intern(dst_ir, m)?;
    let mut out = Out::new(parts);
    out.open(None)?;
    let storage = Value::Arg(ArgIdx::new(0));
    let zero = if dst_dt.is_integer() {
        out.constant(dst_ty, Const::Int(0), m)?
    } else {
        out.constant(dst_ty, Const::Float(0), m)?
    };
    let cap_v = out.k32(cap, m)?;
    let i64t = out.int_ty(64, m)?;
    let eb64 = out.k64(u64::from(dst_eb), m)?;
    let _ = out.counted_loop(cap_v, &[], m, &mut |out, i, _, m| {
        let i64_idx = out.cast(CastOp::ZExt, i, i64t, m)?;
        let off = out.bin(i64t, BinOp::Mul, i64_idx, eb64, m)?;
        let p = out.byte_gep(AddrSpace::Thread, storage, off, m)?;
        out.store(zero, p, u64::from(dst_eb), m)?;
        Ok(Vec::new())
    })?;
    out.ret(None, m)?;
    let Out { body, parts, .. } = out;
    push_helper(parts, "coop_init", void_ty, &[th_ptr], body, m)
}

fn synth_coop_const_ret(
    parts: &mut ModuleParts,
    bits: u8,
    val: u64,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let ret_ty = parts.types.intern(Type::Int(bits), m)?;
    let mut out = Out::new(parts);
    out.open(None)?;
    let k = out.int(bits, val, m)?;
    out.ret(Some(k), m)?;
    let Out { body, parts, .. } = out;
    push_helper(parts, "coop_const", ret_ty, &[], body, m)
}

fn synth_coop_nop(parts: &mut ModuleParts, m: &mut Meter) -> Result<FuncId, Error> {
    let void_ty = parts.types.intern(Type::Void, m)?;
    let mut out = Out::new(parts);
    out.open(None)?;
    out.ret(None, m)?;
    let Out { body, parts, .. } = out;
    push_helper(parts, "coop_nop", void_ty, &[], body, m)
}

fn synth_coop_copy(parts: &mut ModuleParts, bytes: u64, m: &mut Meter) -> Result<FuncId, Error> {
    let th_ptr = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Thread,
        },
        m,
    )?;
    let void_ty = parts.types.intern(Type::Void, m)?;
    let mut out = Out::new(parts);
    out.open(None)?;
    let dst = Value::Arg(ArgIdx::new(0));
    let src = Value::Arg(ArgIdx::new(1));
    let i64t = out.int_ty(64, m)?;
    let i1t = out.int_ty(1, m)?;
    let len = out.k64(bytes, m)?;
    let no = out.int(1, 0, m)?;
    out.intrinsic(
        "llvm.memcpy.p0.p0.i64",
        void_ty,
        &[th_ptr, th_ptr, i64t, i1t],
        &[dst, src, len, no],
        m,
    )?;
    out.ret(None, m)?;
    let Out { body, parts, .. } = out;
    push_helper(parts, "coop_copy", void_ty, &[th_ptr, th_ptr], body, m)
}

fn synth_coop_elements(
    parts: &mut ModuleParts,
    elem_bytes: u32,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let th_ptr = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Thread,
        },
        m,
    )?;
    let i16t = parts.types.intern(Type::Int(16), m)?;
    let mut out = Out::new(parts);
    out.open(None)?;
    let storage = Value::Arg(ArgIdx::new(0));
    let idx = Value::Arg(ArgIdx::new(1));
    let i64t = out.int_ty(64, m)?;
    let reserved = out.int(16, u64::from(RESERVED_INDEX), m)?;
    let is_res = out.icmp(IntPredicate::Eq, idx, reserved, m)?;
    let idx64 = out.cast(CastOp::ZExt, idx, i64t, m)?;
    let eb64 = out.k64(u64::from(elem_bytes), m)?;
    let byte_off = out.bin(i64t, BinOp::Mul, idx64, eb64, m)?;
    let zero64 = out.k64(0, m)?;
    let final_off = out.select(i64t, is_res, zero64, byte_off, m)?;
    let ptr = out.byte_gep(AddrSpace::Thread, storage, final_off, m)?;
    out.ret(Some(ptr), m)?;
    let Out { body, parts, .. } = out;
    push_helper(parts, "coop_elem", th_ptr, &[th_ptr, i16t], body, m)
}

fn synth_coop_is_valid(
    parts: &mut ModuleParts,
    total_out: u32,
    threads: u32,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let i1t = parts.types.intern(Type::Int(1), m)?;
    let i16t = parts.types.intern(Type::Int(16), m)?;
    let i32t = parts.types.intern(Type::Int(32), m)?;
    let mut out = Out::new(parts);
    out.open(None)?;
    let idx = Value::Arg(ArgIdx::new(0));
    let tid = Value::Arg(ArgIdx::new(1));
    let idx32 = out.cast(CastOp::ZExt, idx, i32t, m)?;
    let th_v = out.k32(threads, m)?;
    let base = out.bin(i32t, BinOp::Mul, idx32, th_v, m)?;
    let flat = out.bin(i32t, BinOp::Add, base, tid, m)?;
    let lim = out.k32(total_out, m)?;
    let ok = out.icmp(IntPredicate::Ult, flat, lim, m)?;
    out.ret(Some(ok), m)?;
    let Out { body, parts, .. } = out;
    push_helper(parts, "coop_valid", i1t, &[i16t, i32t], body, m)
}

fn synth_coop_get_coord(
    parts: &mut ModuleParts,
    dims: [u32; 4],
    threads: u32,
    coord_bits: u8,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let th_ptr = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Thread,
        },
        m,
    )?;
    let i16t = parts.types.intern(Type::Int(16), m)?;
    let i32t = parts.types.intern(Type::Int(32), m)?;
    let void_ty = parts.types.intern(Type::Void, m)?;
    let coord_ty = parts.types.intern(Type::Int(coord_bits), m)?;
    let coord_bytes = u64::from(coord_bits / 8);

    let mut out = Out::new(parts);
    out.open(None)?;
    let idx = Value::Arg(ArgIdx::new(0));
    let out_ptr = Value::Arg(ArgIdx::new(1));
    let tid = Value::Arg(ArgIdx::new(2));

    let idx32 = out.cast(CastOp::ZExt, idx, i32t, m)?;
    let th_v = out.k32(threads, m)?;
    let base = out.bin(i32t, BinOp::Mul, idx32, th_v, m)?;
    let flat = out.bin(i32t, BinOp::Add, base, tid, m)?;
    let d_vals = [
        out.k32(dims[0], m)?,
        out.k32(dims[1], m)?,
        out.k32(dims[2], m)?,
        out.k32(dims[3], m)?,
    ];
    let coords = decode_coords_4d(&mut out, flat, d_vals, m)?;
    for (d, &cv) in coords.iter().enumerate() {
        let val = if coord_bits == 32 {
            cv
        } else {
            out.cast(CastOp::Trunc, cv, coord_ty, m)?
        };
        let p = out.byte_gep_k(AddrSpace::Thread, out_ptr, (d as u64) * coord_bytes, m)?;
        out.store(val, p, coord_bytes, m)?;
    }
    out.ret(None, m)?;
    let Out { body, parts, .. } = out;
    push_helper(parts, "coop_coord", void_ty, &[i16t, th_ptr, i32t], body, m)
}

#[allow(clippy::too_many_arguments)]
fn synth_coop_transfer(
    parts: &mut ModuleParts,
    is_store: bool,
    dims: [u32; 4],
    total_out: u32,
    cap: u32,
    threads: u32,
    dst_dt: DataType,
    dst_dty: DescriptorType,
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let th_ptr = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Thread,
        },
        m,
    )?;
    let i32t = parts.types.intern(Type::Int(32), m)?;
    let void_ty = parts.types.intern(Type::Void, m)?;
    let (dst_ir, dst_eb, _) = dt_elem_info(dst_dt).ok_or_else(|| invariant("dst dt"))?;
    let dst_ty = parts.types.intern(dst_ir, m)?;
    let dev_ptr_ty = parts.types.intern(
        Type::Ptr {
            space: AddrSpace::Device,
        },
        m,
    )?;
    let zero_val = if dst_dt.is_integer() {
        Const::Int(0)
    } else {
        Const::Float(0)
    };

    let mut out = Out::new(parts);
    out.open(None)?;
    // Params: (storage, tensor_obj, tid)
    let storage = Value::Arg(ArgIdx::new(0));
    let tensor_obj = Value::Arg(ArgIdx::new(1));
    let tid = Value::Arg(ArgIdx::new(2));

    let (t_desc, t_offs) = unpack_tensor_wrapper(&mut out, tensor_obj, dst_dty, m)?;
    let t4 = load_tensor_4d(&mut out, t_desc, t_offs, dst_eb, m)?;
    let d_vals = [
        out.k32(dims[0], m)?,
        out.k32(dims[1], m)?,
        out.k32(dims[2], m)?,
        out.k32(dims[3], m)?,
    ];
    let cap_v = out.k32(cap, m)?;
    let th_v = out.k32(threads, m)?;
    let total_v = out.k32(total_out, m)?;
    let i64t = out.int_ty(64, m)?;
    let eb64 = out.k64(u64::from(dst_eb), m)?;
    let zero = out.constant(dst_ty, zero_val, m)?;

    let _ = out.counted_loop(cap_v, &[], m, &mut |out, i, _, m| {
        let base_flat = out.bin(i32t, BinOp::Mul, i, th_v, m)?;
        let flat = out.bin(i32t, BinOp::Add, base_flat, tid, m)?;
        let in_b = out.icmp(IntPredicate::Ult, flat, total_v, m)?;
        cond_void(out, in_b, m, &mut |out, m| {
            let coords = decode_coords_4d(out, flat, d_vals, m)?;
            let i64_idx = out.cast(CastOp::ZExt, i, i64t, m)?;
            let byte_off = out.bin(i64t, BinOp::Mul, i64_idx, eb64, m)?;
            let elem_ptr = out.byte_gep(AddrSpace::Thread, storage, byte_off, m)?;
            if is_store {
                let v = out.load(dst_ty, elem_ptr, u64::from(dst_eb), m)?;
                write_elem_4d(out, &t4, coords, v, dst_dt, m)
            } else {
                let (addr, valid) = addr_4d(out, &t4, coords, m)?;
                let v = out.cond_value(valid, dst_ty, zero, m, &mut |out, m| {
                    let dp = out.cast(CastOp::IntToPtr, addr, dev_ptr_ty, m)?;
                    out.load(dst_ty, dp, u64::from(dst_eb), m)
                })?;
                out.store(v, elem_ptr, u64::from(dst_eb), m)
            }
        })?;
        Ok(Vec::new())
    })?;

    out.ret(None, m)?;
    let Out { body, parts, .. } = out;
    let tag = if is_store { "coop_store" } else { "coop_load" };
    push_helper(parts, tag, void_ty, &[th_ptr, th_ptr, i32t], body, m)
}

enum PlannedConv {
    Call {
        inst_id: InstId,
        new_ty: TypeId,
        callee: FuncId,
        args: Box<[Value]>,
    },
}

/// Expand modeled `mpp::tensor_ops::convolution2d` calls in `body` into plain AIR and inline them.
pub(super) fn expand(
    mut body: Body,
    parts: &mut ModuleParts,
    ep: &EntryPoint,
    m: &mut Meter,
) -> Result<(Body, Option<ConvTid>), Error> {
    if !matches!(ep.stage, Stage::Kernel { .. }) || !declares_conv2d(parts, m)? {
        return Ok((body, None));
    }

    let copies = descriptor_copies(&body, parts, m)?;
    let mut sites: Vec<(InstId, Conv2dFn, Box<[Value]>, TypeId)> = Vec::new();
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        if let Some((cf, call)) = site(parts, &inst.kind) {
            sites.push((id, cf, call.args.clone(), inst.ty));
        }
    }
    if sites.is_empty() {
        return Ok((body, None));
    }

    // Check if any modeled site needs `thread_index_in_threadgroup`.
    let needs_tid = sites.iter().any(|(_, cf, _, _)| {
        matches!(
            cf,
            Conv2dFn::RunDirect { .. }
                | Conv2dFn::RunCoop { .. }
                | Conv2dFn::CoopGetCoordinate
                | Conv2dFn::CoopIsValidElement
                | Conv2dFn::CoopLoad { .. }
                | Conv2dFn::CoopStore { .. }
        )
    });

    let tid_info = if needs_tid {
        let i32t = parts.types.intern(Type::Int(32), m)?;
        let first = append_params(parts, ep.func, &[i32t], m)?;
        Some((ConvTid { param: first }, Value::Arg(ArgIdx::new(first))))
    } else {
        None
    };

    let mut planned: Vec<PlannedConv> = Vec::new();
    let mut used_copies: Vec<InstId> = Vec::new();

    for (call_id, cf, args, ret_ty) in sites {
        m.tick(1)?;
        let record_copy = |arg: Value, used: &mut Vec<InstId>| {
            if let Value::Inst(root) = strip_bitcasts(&body, arg) {
                if let Some(Some((_, copy_inst))) = copies.get(&root) {
                    if !used.contains(copy_inst) {
                        used.push(*copy_inst);
                    }
                }
            }
        };

        match cf {
            Conv2dFn::RunDirect {
                act_space: TensorSpace::Device,
                act,
                w_space: TensorSpace::Device,
                w,
                dst_space: TensorSpace::Device,
                dst,
            } if is_supported_conv_types(act, w, dst) => {
                let [desc_v, act_v, act_dty_v, w_v, w_dty_v, dst_v, dst_dty_v, threads_v, off_v] =
                    args.as_ref()
                else {
                    continue;
                };
                let Some(desc) = descriptor_at(&body, parts, *desc_v, &copies) else {
                    continue;
                };
                let (Some(act_dty), Some(w_dty), Some(dst_dty)) = (
                    eval_int(&body, parts, *act_dty_v).and_then(DescriptorType::from_raw),
                    eval_int(&body, parts, *w_dty_v).and_then(DescriptorType::from_raw),
                    eval_int(&body, parts, *dst_dty_v).and_then(DescriptorType::from_raw),
                ) else {
                    continue;
                };
                if !matches!(act_dty, DescriptorType::Handle | DescriptorType::Offset)
                    || !matches!(w_dty, DescriptorType::Handle | DescriptorType::Offset)
                    || !matches!(dst_dty, DescriptorType::Handle | DescriptorType::Offset)
                {
                    continue;
                }
                let Some((_, tid_val)) = tid_info else {
                    continue;
                };
                record_copy(*desc_v, &mut used_copies);
                let callee =
                    synth_run_direct(parts, desc, act, act_dty, w, w_dty, dst, dst_dty, m)?;
                planned.push(PlannedConv::Call {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee,
                    args: Box::new([*act_v, *w_v, *dst_v, *off_v, *threads_v, tid_val]),
                });
            }
            Conv2dFn::RunCoop {
                act_space: TensorSpace::Device,
                act,
                w_space: TensorSpace::Device,
                w,
                dst,
            } if is_supported_conv_types(act, w, dst) => {
                let [desc_v, act_v, act_dty_v, w_v, w_dty_v, storage_v, threads_v, off_v] =
                    args.as_ref()
                else {
                    continue;
                };
                let Some(desc) = descriptor_at(&body, parts, *desc_v, &copies) else {
                    continue;
                };
                let Some(total_out) = desc.static_total_out() else {
                    continue;
                };
                let Some(threads) = eval_int(&body, parts, *threads_v)
                    .and_then(|t| u32::try_from(t).ok())
                    .filter(|&t| t > 0)
                else {
                    continue;
                };
                let cap = total_out.div_ceil(threads);
                if cap == 0 || cap > MAX_COOP_CAP {
                    continue;
                }
                let (Some(act_dty), Some(w_dty)) = (
                    eval_int(&body, parts, *act_dty_v).and_then(DescriptorType::from_raw),
                    eval_int(&body, parts, *w_dty_v).and_then(DescriptorType::from_raw),
                ) else {
                    continue;
                };
                if !matches!(act_dty, DescriptorType::Handle | DescriptorType::Offset)
                    || !matches!(w_dty, DescriptorType::Handle | DescriptorType::Offset)
                {
                    continue;
                }
                let Some((_, tid_val)) = tid_info else {
                    continue;
                };
                record_copy(*desc_v, &mut used_copies);
                let callee =
                    synth_run_coop(parts, desc, cap, threads, act, act_dty, w, w_dty, dst, m)?;
                planned.push(PlannedConv::Call {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee,
                    args: Box::new([*act_v, *w_v, *storage_v, *off_v, tid_val]),
                });
            }
            Conv2dFn::CoopDataSize => {
                let [desc_v, dst_dt_v, _act_dt_v, _w_dt_v, threads_v] = args.as_ref() else {
                    continue;
                };
                let Some(desc) = descriptor_at(&body, parts, *desc_v, &copies) else {
                    continue;
                };
                let Some(total_out) = desc.static_total_out() else {
                    continue;
                };
                let Some(dst_dt) = eval_int(&body, parts, *dst_dt_v).and_then(DataType::from_raw)
                else {
                    continue;
                };
                let Some((_, elem_bytes, _)) = dt_elem_info(dst_dt) else {
                    continue;
                };
                let Some(threads) = eval_int(&body, parts, *threads_v)
                    .and_then(|t| u32::try_from(t).ok())
                    .filter(|&t| t > 0)
                else {
                    continue;
                };
                let cap = total_out.div_ceil(threads);
                if cap == 0 || cap > MAX_COOP_CAP {
                    continue;
                }
                record_copy(*desc_v, &mut used_copies);
                let callee =
                    synth_coop_const_ret(parts, 64, u64::from(cap) * u64::from(elem_bytes), m)?;
                planned.push(PlannedConv::Call {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee,
                    args: Box::new([]),
                });
            }
            Conv2dFn::CoopNumElements => {
                let [desc_v, _storage, _dst_dt_v, _act_dt_v, _w_dt_v, threads_v] = args.as_ref()
                else {
                    continue;
                };
                let Some(desc) = descriptor_at(&body, parts, *desc_v, &copies) else {
                    continue;
                };
                let Some(total_out) = desc.static_total_out() else {
                    continue;
                };
                let Some(threads) = eval_int(&body, parts, *threads_v)
                    .and_then(|t| u32::try_from(t).ok())
                    .filter(|&t| t > 0)
                else {
                    continue;
                };
                let cap = total_out.div_ceil(threads);
                if cap == 0 || cap > MAX_COOP_CAP {
                    continue;
                }
                record_copy(*desc_v, &mut used_copies);
                let callee = synth_coop_const_ret(parts, 16, u64::from(cap), m)?;
                planned.push(PlannedConv::Call {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee,
                    args: Box::new([]),
                });
            }
            Conv2dFn::CoopElements => {
                let [storage_v, idx_v, elem_dt_v, _threads_v] = args.as_ref() else {
                    continue;
                };
                let Some(dt) = eval_int(&body, parts, *elem_dt_v).and_then(DataType::from_raw)
                else {
                    continue;
                };
                let Some((_, elem_bytes, _)) = dt_elem_info(dt) else {
                    continue;
                };
                let callee = synth_coop_elements(parts, elem_bytes, m)?;
                planned.push(PlannedConv::Call {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee,
                    args: Box::new([*storage_v, *idx_v]),
                });
            }
            Conv2dFn::CoopInit => {
                let [storage_v, desc_v, dst_dt_v, _act_dt_v, _w_dt_v, threads_v] = args.as_ref()
                else {
                    continue;
                };
                let Some(desc) = descriptor_at(&body, parts, *desc_v, &copies) else {
                    continue;
                };
                let Some(total_out) = desc.static_total_out() else {
                    continue;
                };
                let Some(dst_dt) = eval_int(&body, parts, *dst_dt_v).and_then(DataType::from_raw)
                else {
                    continue;
                };
                let Some(threads) = eval_int(&body, parts, *threads_v)
                    .and_then(|t| u32::try_from(t).ok())
                    .filter(|&t| t > 0)
                else {
                    continue;
                };
                let cap = total_out.div_ceil(threads);
                if cap == 0 || cap > MAX_COOP_CAP {
                    continue;
                }
                record_copy(*desc_v, &mut used_copies);
                let callee = synth_coop_init(parts, cap, dst_dt, m)?;
                planned.push(PlannedConv::Call {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee,
                    args: Box::new([*storage_v]),
                });
            }
            Conv2dFn::CoopCopy | Conv2dFn::CoopMove => {
                let [dst_s, src_s, desc_v, dst_dt_v, _act_dt_v, _w_dt_v, threads_v] = args.as_ref()
                else {
                    continue;
                };
                let Some(desc) = descriptor_at(&body, parts, *desc_v, &copies) else {
                    continue;
                };
                let Some(total_out) = desc.static_total_out() else {
                    continue;
                };
                let Some(dst_dt) = eval_int(&body, parts, *dst_dt_v).and_then(DataType::from_raw)
                else {
                    continue;
                };
                let Some((_, elem_bytes, _)) = dt_elem_info(dst_dt) else {
                    continue;
                };
                let Some(threads) = eval_int(&body, parts, *threads_v)
                    .and_then(|t| u32::try_from(t).ok())
                    .filter(|&t| t > 0)
                else {
                    continue;
                };
                let cap = total_out.div_ceil(threads);
                if cap == 0 || cap > MAX_COOP_CAP {
                    continue;
                }
                record_copy(*desc_v, &mut used_copies);
                let callee = synth_coop_copy(parts, u64::from(cap) * u64::from(elem_bytes), m)?;
                planned.push(PlannedConv::Call {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee,
                    args: Box::new([*dst_s, *src_s]),
                });
            }
            Conv2dFn::CoopDestroy => {
                if let Some(&desc_v) = args.get(1) {
                    record_copy(desc_v, &mut used_copies);
                }
                let callee = synth_coop_nop(parts, m)?;
                planned.push(PlannedConv::Call {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee,
                    args: Box::new([]),
                });
            }
            Conv2dFn::CoopIsValidElement => {
                let [desc_v, _storage, idx_v, _elem_dt, _dst_dt, _act_dt, _w_dt, threads_v] =
                    args.as_ref()
                else {
                    continue;
                };
                let Some(desc) = descriptor_at(&body, parts, *desc_v, &copies) else {
                    continue;
                };
                let Some(total_out) = desc.static_total_out() else {
                    continue;
                };
                let Some(threads) = eval_int(&body, parts, *threads_v)
                    .and_then(|t| u32::try_from(t).ok())
                    .filter(|&t| t > 0)
                else {
                    continue;
                };
                let Some((_, tid_val)) = tid_info else {
                    continue;
                };
                record_copy(*desc_v, &mut used_copies);
                let callee = synth_coop_is_valid(parts, total_out, threads, m)?;
                planned.push(PlannedConv::Call {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee,
                    args: Box::new([*idx_v, tid_val]),
                });
            }
            Conv2dFn::CoopGetCoordinate => {
                let [desc_v, _storage, idx_v, _elem_dt, out_coords, coord_dt_v, _dst_dt, _act_dt, _w_dt, threads_v] =
                    args.as_ref()
                else {
                    continue;
                };
                let Some(desc) = descriptor_at(&body, parts, *desc_v, &copies) else {
                    continue;
                };
                let Some(dims) = desc.static_dst_dims() else {
                    continue;
                };
                let Some(coord_dt) =
                    eval_int(&body, parts, *coord_dt_v).and_then(DataType::from_raw)
                else {
                    continue;
                };
                let coord_bits = match coord_dt {
                    DataType::Int32 | DataType::UInt32 => 32u8,
                    DataType::Int16 | DataType::UInt16 => 16u8,
                    _ => continue,
                };
                let Some(threads) = eval_int(&body, parts, *threads_v)
                    .and_then(|t| u32::try_from(t).ok())
                    .filter(|&t| t > 0)
                else {
                    continue;
                };
                let Some((_, tid_val)) = tid_info else {
                    continue;
                };
                record_copy(*desc_v, &mut used_copies);
                let callee = synth_coop_get_coord(parts, dims, threads, coord_bits, m)?;
                planned.push(PlannedConv::Call {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee,
                    args: Box::new([*idx_v, *out_coords, tid_val]),
                });
            }
            Conv2dFn::CoopStore {
                space: TensorSpace::Device,
                dst,
            } => {
                let [desc_v, storage_v, dst_obj, dst_dty_v, _dst_dt, _act_dt, _w_dt, threads_v] =
                    args.as_ref()
                else {
                    continue;
                };
                let Some(desc) = descriptor_at(&body, parts, *desc_v, &copies) else {
                    continue;
                };
                let (Some(dims), Some(total_out)) =
                    (desc.static_dst_dims(), desc.static_total_out())
                else {
                    continue;
                };
                let Some(dst_dty) =
                    eval_int(&body, parts, *dst_dty_v).and_then(DescriptorType::from_raw)
                else {
                    continue;
                };
                if !matches!(dst_dty, DescriptorType::Handle | DescriptorType::Offset) {
                    continue;
                }
                let Some(threads) = eval_int(&body, parts, *threads_v)
                    .and_then(|t| u32::try_from(t).ok())
                    .filter(|&t| t > 0)
                else {
                    continue;
                };
                let cap = total_out.div_ceil(threads);
                if cap == 0 || cap > MAX_COOP_CAP {
                    continue;
                }
                let Some((_, tid_val)) = tid_info else {
                    continue;
                };
                record_copy(*desc_v, &mut used_copies);
                let callee = synth_coop_transfer(
                    parts, true, dims, total_out, cap, threads, dst, dst_dty, m,
                )?;
                planned.push(PlannedConv::Call {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee,
                    args: Box::new([*storage_v, *dst_obj, tid_val]),
                });
            }
            Conv2dFn::CoopLoad {
                space: TensorSpace::Device,
                dst,
            } => {
                let [desc_v, storage_v, src_obj, src_dty_v, _src_rank, _dst_dt, _act_dt, _w_dt, threads_v] =
                    args.as_ref()
                else {
                    continue;
                };
                let Some(desc) = descriptor_at(&body, parts, *desc_v, &copies) else {
                    continue;
                };
                let (Some(dims), Some(total_out)) =
                    (desc.static_dst_dims(), desc.static_total_out())
                else {
                    continue;
                };
                let Some(src_dty) =
                    eval_int(&body, parts, *src_dty_v).and_then(DescriptorType::from_raw)
                else {
                    continue;
                };
                if !matches!(src_dty, DescriptorType::Handle | DescriptorType::Offset) {
                    continue;
                }
                let Some(threads) = eval_int(&body, parts, *threads_v)
                    .and_then(|t| u32::try_from(t).ok())
                    .filter(|&t| t > 0)
                else {
                    continue;
                };
                let cap = total_out.div_ceil(threads);
                if cap == 0 || cap > MAX_COOP_CAP {
                    continue;
                }
                let Some((_, tid_val)) = tid_info else {
                    continue;
                };
                record_copy(*desc_v, &mut used_copies);
                let callee = synth_coop_transfer(
                    parts, false, dims, total_out, cap, threads, dst, src_dty, m,
                )?;
                planned.push(PlannedConv::Call {
                    inst_id: call_id,
                    new_ty: ret_ty,
                    callee,
                    args: Box::new([*storage_v, *src_obj, tid_val]),
                });
            }
            _ => {}
        }
    }

    if planned.is_empty() {
        return Ok((body, tid_info.map(|(t, _)| t)));
    }

    // Replace dead descriptor copies with no-op calls so allocas become dead for SCCP/forwarding.
    let nop_fn = if !used_copies.is_empty() {
        Some(synth_coop_nop(parts, m)?)
    } else {
        None
    };
    let void_ty = parts.types.intern(Type::Void, m)?;
    if let Some(nop) = nop_fn {
        for cid in used_copies {
            let inst = body
                .insts
                .get_mut(cid)
                .ok_or_else(|| invariant("conv2d copy inst out of range"))?;
            let old = inst.kind.heap_bytes();
            let call = Call {
                callee: Callee::Direct(nop),
                args: Box::new([]),
                fmf: FastMath::NONE,
                tail: TailKind::None,
                attrs: None,
                range: None,
            };
            m.charge(call.heap_bytes())?;
            m.release(old);
            *inst = Inst {
                ty: void_ty,
                kind: InstKind::Call(Box::new(call)),
            };
        }
    }

    for p in planned {
        let PlannedConv::Call {
            inst_id,
            new_ty,
            callee,
            args,
        } = p;
        let inst = body
            .insts
            .get_mut(inst_id)
            .ok_or_else(|| invariant("planned conv2d call out of range"))?;
        let old = inst.kind.heap_bytes();
        let new_call = Call {
            callee: Callee::Direct(callee),
            args,
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        };
        m.charge(new_call.heap_bytes())?;
        m.release(old);
        *inst = Inst {
            ty: new_ty,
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
    let body = inline::inline(
        &parts.funcs,
        (&parts.types, &parts.symbols),
        &mut parts.consts,
        ep.func,
        m,
    )?
    .ok_or_else(|| invariant("an expanded convolution2d op was not inlined"))?;

    Ok((body, tid_info.map(|(t, _)| t)))
}

/// Fail closed on any unmodeled `convolution2d` call that survived SCCP.
pub(super) fn refuse_left(
    body: &Body,
    parts: &ModuleParts,
    stage: &Stage,
    name: &DiagName,
    m: &mut Meter,
) -> Result<(), Error> {
    if !declares_conv2d(parts, m)? {
        return Ok(());
    }
    for (b, block) in body.blocks.iter() {
        for i in block.inst_ids() {
            m.tick(1)?;
            let Some((cf, call)) = body.insts.get(i).and_then(|inst| site(parts, &inst.kind)) else {
                continue;
            };
            let sym = match call.callee {
                Callee::Direct(fid) => parts
                    .funcs
                    .get(fid)
                    .and_then(|f| parts.symbols.get(f.name))
                    .and_then(|bytes| std::str::from_utf8(bytes).ok())
                    .map(ToOwned::to_owned),
                _ => None,
            };
            let detail = if let Some(s) = sym {
                s
            } else if !matches!(stage, Stage::Kernel { .. }) {
                "convolution2d outside a kernel".to_owned()
            } else {
                format!("unmodeled convolution2d operation {cf:?}")
            };
            return Err(Unsupported::not_implemented(Feature::Tensors)
                .at(Location::function(
                    name.clone(),
                    Some(b.raw()),
                    Some(i.raw()),
                ))
                .naming(DiagName::new(detail))
                .into());
        }
    }
    Ok(())
}
