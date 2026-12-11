//! Linking `[[intersection(...)]]` functions into `air.intersect` loops.
//!
//! Each linked `[[intersection]]` function (`!air.intersection`) receives ray payload via
//! `addrspace(5)` (`AddrSpace::RayData`). Before erasure and inlining, [`rewrite_ray_data`]
//! maps `AddrSpace::RayData` to `AddrSpace::Thread` across imported IR so stack-allocated
//! payloads can be forwarded and lowered like any thread pointer.
//!
//! After initial inlining and devirtualization, [`expand`] rewrites each non-null-table
//! `air.intersect` call into a structured traversal helper calling internal
//! [`AirIntrinsic::RayQuery`] (`RqOp`) intrinsics:
//!
//! ```text
//! tok = air.__rq_init(args_with_null_payload)
//! if (tok != 0) {
//!   while (continue && air.__rq_proceed(tok)) {
//!     ctype = air.__rq_candidate_type(tok)
//!     word  = air.__rq_ift_word(tok)
//!     switch word {
//!       case 1:            if ctype == 0 { air.__rq_confirm(tok) }
//!       case cand.word:    if matches_geom(ctype) {
//!                            (accept, cont[, dist]) = cand(builtins, payload, resources)
//!                            if accept { confirm(tok) | generate(tok, dist) }
//!                            continue = cont
//!                          }
//!       default:           /* null / OOB / mismatched word: skip */
//!     }
//!   }
//! }
//! result = air.__rq_finish(tok, ...)
//! ```
//!
//! Candidates at a call site are filtered by caller instancing mode, `callee_payload_size <=
//! caller_payload_size` (so no case touches bytes outside the caller's payload `alloca`), and
//! matching entry resource bindings, preventing out-of-bounds payload accesses before `alloca`
//! planning runs.

use std::collections::BTreeMap;

use crate::abi::{
    EntryPoint, IntersectionFunction, IntersectionGeometry, IntersectionInputAttr,
    IntersectionOutputRole, IntersectionParamKind, ParamBinding, ParamRole,
};
use crate::budget::Meter;
use crate::error::Error;
use crate::intrinsics::{
    AirIntrinsic, FunctionTable, Instancing, Intersect, IntersectRole, RqBuiltin, RqOp,
};
use crate::ir::{
    AddrSpace, ArgIdx, BlockId, Body, Call, CallConv, Callee, CastOp, Const, ConstExpr, ConstId,
    Constant, FastMath, FnAttrs, FuncId, Function, Idx, InstId, InstKind, IntPredicate, Linkage,
    ModuleParts, Param, ParamAttrs, TailKind, Type, TypeId, UnnamedAddr, Value, Visibility,
};

use super::function_table::FIRST_FUNCTION_WORD;
use super::inline;
use super::link::{Candidate, LinkedModule};
use super::out::Out;
use super::rewrite::{apply, invariant, scoped, BodyEdit};

/// Handle word `1`: Metal's built-in opaque triangle intersection function.
const DEFAULT_TRIANGLE_WORD: u32 = 1;

/// Rewrite `AddrSpace::RayData` (`addrspace(5)`) to `AddrSpace::Thread` (`addrspace(0)`) across
/// `parts` so imported `[[intersection]]` functions share thread-space payload pointers cleanly.
pub(super) fn rewrite_ray_data(parts: &mut ModuleParts, m: &mut Meter) -> Result<(), Error> {
    let has_ray_data = parts.types.iter().any(|(_, t)| {
        matches!(
            t,
            Type::Ptr {
                space: AddrSpace::RayData
            }
        )
    });
    if !has_ray_data {
        return Ok(());
    }

    let snapshot: Vec<(TypeId, Type)> = parts
        .types
        .iter()
        .map(|(id, ty)| (id, ty.clone()))
        .collect();
    let mut type_map: BTreeMap<TypeId, TypeId> = BTreeMap::new();
    let map_ty = |map: &BTreeMap<TypeId, TypeId>, id: TypeId| map.get(&id).copied().unwrap_or(id);

    for (id, ty) in snapshot {
        m.tick(1)?;
        let rewritten = match ty {
            Type::Ptr {
                space: AddrSpace::RayData,
            } => Some(Type::Ptr {
                space: AddrSpace::Thread,
            }),
            Type::Vector { elem, len } => {
                let mapped = map_ty(&type_map, elem);
                (mapped != elem).then_some(Type::Vector { elem: mapped, len })
            }
            Type::Array { elem, len } => {
                let mapped = map_ty(&type_map, elem);
                (mapped != elem).then_some(Type::Array { elem: mapped, len })
            }
            Type::Struct {
                fields,
                packed,
                name,
            } => {
                let changed = fields.iter().any(|f| type_map.contains_key(f));
                changed.then(|| Type::Struct {
                    fields: fields.iter().map(|&f| map_ty(&type_map, f)).collect(),
                    packed,
                    name,
                })
            }
            Type::Function {
                ret,
                params,
                vararg,
            } => {
                let changed =
                    type_map.contains_key(&ret) || params.iter().any(|p| type_map.contains_key(p));
                changed.then(|| Type::Function {
                    ret: map_ty(&type_map, ret),
                    params: params.iter().map(|&p| map_ty(&type_map, p)).collect(),
                    vararg,
                })
            }
            _ => None,
        };
        if let Some(new_ty) = rewritten {
            let new_id = parts.types.intern(new_ty, m)?;
            if new_id != id {
                type_map.insert(id, new_id);
            }
        }
    }

    let c_snap: Vec<(ConstId, Constant)> =
        parts.consts.iter().map(|(id, c)| (id, c.clone())).collect();
    let mut const_map: BTreeMap<ConstId, ConstId> = BTreeMap::new();
    let map_c = |map: &BTreeMap<ConstId, ConstId>, id: ConstId| map.get(&id).copied().unwrap_or(id);

    for (id, c) in c_snap {
        m.tick(1)?;
        let new_ty = map_ty(&type_map, c.ty);
        let new_val = match &c.value {
            Const::Aggregate(elems) if elems.iter().any(|e| const_map.contains_key(e)) => Some(
                Const::Aggregate(elems.iter().map(|&e| map_c(&const_map, e)).collect()),
            ),
            Const::Expr(ConstExpr::Cast { op, ops: [v] })
                if const_map.contains_key(v) || new_ty != c.ty =>
            {
                let v_mapped = map_c(&const_map, *v);
                let src_ty = parts.consts.ty(v_mapped);
                let cast_op = if *op == CastOp::AddrSpaceCast && src_ty == Some(new_ty) {
                    CastOp::Bitcast
                } else {
                    *op
                };
                Some(Const::Expr(ConstExpr::Cast {
                    op: cast_op,
                    ops: [v_mapped],
                }))
            }
            Const::Expr(ConstExpr::BinOp {
                op,
                flags,
                ops: [a, b],
            }) if const_map.contains_key(a) || const_map.contains_key(b) => {
                Some(Const::Expr(ConstExpr::BinOp {
                    op: *op,
                    flags: *flags,
                    ops: [map_c(&const_map, *a), map_c(&const_map, *b)],
                }))
            }
            Const::Expr(ConstExpr::Gep {
                src_ty,
                inbounds,
                ops,
            }) if type_map.contains_key(src_ty)
                || ops.iter().any(|o| const_map.contains_key(o)) =>
            {
                Some(Const::Expr(ConstExpr::Gep {
                    src_ty: map_ty(&type_map, *src_ty),
                    inbounds: *inbounds,
                    ops: ops.iter().map(|&o| map_c(&const_map, o)).collect(),
                }))
            }
            _ => None,
        };
        if new_ty != c.ty || new_val.is_some() {
            let rewritten = Constant {
                ty: new_ty,
                value: new_val.unwrap_or(c.value),
            };
            let new_id = parts.consts.intern(rewritten, m)?;
            if new_id != id {
                const_map.insert(id, new_id);
            }
        }
    }

    for g in parts.globals.values_mut() {
        m.tick(1)?;
        g.value_ty = map_ty(&type_map, g.value_ty);
        if let Some(init) = &mut g.init {
            *init = map_c(&const_map, *init);
        }
    }

    for f in parts.funcs.values_mut() {
        m.tick(1)?;
        f.ty = map_ty(&type_map, f.ty);
        let Some(body) = &mut f.body else {
            continue;
        };
        let fn_params: Vec<TypeId> = match parts.types.get(f.ty) {
            Some(Type::Function { params, .. }) => params.to_vec(),
            _ => Vec::new(),
        };
        // Record post-rewrite result type for every instruction to detect flattened casts cleanly.
        let mut new_inst_tys: Vec<TypeId> = Vec::with_capacity(body.insts.len());
        for inst in body.insts.values() {
            new_inst_tys.push(map_ty(&type_map, inst.ty));
        }
        for inst in body.insts.values_mut() {
            m.tick(1)?;
            inst.ty = map_ty(&type_map, inst.ty);
            inst.kind.for_each_value_mut(|v| {
                if let Value::Const(c) = v {
                    *c = map_c(&const_map, *c);
                }
            });
            match &mut inst.kind {
                InstKind::Alloca { ty, .. } => *ty = map_ty(&type_map, *ty),
                InstKind::Gep { src_ty, .. } => *src_ty = map_ty(&type_map, *src_ty),
                InstKind::Call(call) => {
                    if let Callee::Indirect { fn_ty, .. } = &mut call.callee {
                        *fn_ty = map_ty(&type_map, *fn_ty);
                    }
                }
                InstKind::Cast { op, v } if *op == CastOp::AddrSpaceCast => {
                    let src_ty = match *v {
                        Value::Arg(a) => fn_params.get(a.index()).copied(),
                        Value::Inst(d) => new_inst_tys.get(d.index()).copied(),
                        Value::Const(c) => parts.consts.ty(c),
                    };
                    if src_ty == Some(inst.ty) {
                        *op = CastOp::Bitcast;
                    }
                }
                _ => {}
            }
        }
    }

    Ok(())
}

/// One decoded linked `[[intersection]]` function matched to an entry point.
struct IntersectionSpec<'a> {
    word: u32,
    cand: &'a Candidate,
    inf: &'a IntersectionFunction,
    payload_size: u64,
    /// Matched `(entry_param_index, param_type)` for each resource parameter index of `inf`.
    resources: BTreeMap<usize, (u32, TypeId)>,
}

/// Expand every non-null-table `air.intersect` call in `body` when linked `[[intersection]]`
/// candidates exist, inlining each generated helper before SCCP and thread-memory forwarding.
pub(super) fn expand(
    mut body: Body,
    parts: &mut ModuleParts,
    (ep, linked, candidates): (&EntryPoint, &[LinkedModule], &[Candidate]),
    m: &mut Meter,
) -> Result<Body, Error> {
    let specs = collect_specs(ep, linked, candidates, parts)?;
    if specs.is_empty() {
        return Ok(body);
    }

    let mut sites: Vec<(InstId, Intersect, FuncId, Option<u64>, Vec<usize>)> = Vec::new();
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        let InstKind::Call(call) = &inst.kind else {
            continue;
        };
        let Callee::Air {
            op: AirIntrinsic::Intersect(intersect),
            decl,
        } = call.callee
        else {
            continue;
        };
        if intersect.tags.function_buffer {
            continue;
        }
        let Some(table_idx) = intersect.index(IntersectRole::Table) else {
            continue;
        };
        let Some(&table_val) = call.args.get(table_idx) else {
            continue;
        };
        if is_null_table_value(parts, &body, table_val, 0) {
            continue;
        }
        let caller_payload = intersect
            .index(IntersectRole::PayloadSize)
            .and_then(|i| call.args.get(i).copied())
            .and_then(|v| literal_u64(parts, v));

        let mut compat = Vec::new();
        for (si, spec) in specs.iter().enumerate() {
            if spec.inf.tags.instanced() != intersect.tags.instanced() {
                continue;
            }
            if let Some(cap) = caller_payload {
                if spec.payload_size > cap {
                    continue;
                }
            }
            if let Err(unimported) = &spec.cand.def {
                return Err(unimported.error.clone());
            }
            compat.push(si);
        }
        sites.push((id, intersect, decl, caller_payload, compat));
    }

    if sites.is_empty() {
        return Ok(body);
    }

    let mut calls: Vec<(InstId, FuncId)> = Vec::with_capacity(sites.len());
    for (site_idx, (id, intersect, decl, _cap, compat)) in sites.into_iter().enumerate() {
        let mut extra_params: Vec<(u32, TypeId)> = Vec::new();
        for &si in &compat {
            let spec = specs
                .get(si)
                .ok_or_else(|| invariant("candidate spec out of range"))?;
            for &(ep_idx, ep_ty) in spec.resources.values() {
                if !extra_params.iter().any(|&(p, _)| p == ep_idx) {
                    extra_params.push((ep_idx, ep_ty));
                }
            }
        }
        let helper = build_helper(
            parts,
            site_idx,
            intersect,
            decl,
            &extra_params,
            &compat,
            &specs,
            m,
        )?;
        // Append the matched entry resource arguments to the call so `inline_calls` maps them directly.
        if !extra_params.is_empty() {
            let inst = body
                .insts
                .get_mut(id)
                .ok_or_else(|| invariant("planned intersect call out of range"))?;
            let InstKind::Call(call) = &mut inst.kind else {
                return Err(invariant("planned intersect call is not a call"));
            };
            let mut new_args = call.args.to_vec();
            for &(ep_idx, _) in &extra_params {
                new_args.push(Value::Arg(ArgIdx::new(ep_idx)));
            }
            m.charge(std::mem::size_of_val::<[Value]>(&new_args))?;
            m.release(std::mem::size_of_val::<[Value]>(&call.args));
            call.args = new_args.into_boxed_slice();
        }
        calls.push((id, helper));
    }

    let body = inline::inline_calls(
        body,
        parts,
        ep.func,
        calls,
        "an intersect-linked helper was not inlined",
        m,
    )?;
    collapse_finish_phis(body, m)
}

/// Collapse the single-entry continuation `phi` emitted by `inline_calls` on each
/// `RqOp::Finish` return so result `extractvalue`s feed directly from `RqOp::Finish`.
fn collapse_finish_phis(body: Body, m: &mut Meter) -> Result<Body, Error> {
    let mut finish_phis = Vec::new();
    for (id, inst) in body.insts.iter() {
        m.tick(1)?;
        let InstKind::Phi { incoming, .. } = &inst.kind else {
            continue;
        };
        let [(Value::Inst(v), _)] = incoming.as_ref() else {
            continue;
        };
        let is_finish = matches!(
            body.insts.get(*v).map(|i| &i.kind),
            Some(InstKind::Call(c)) if matches!(
                c.callee,
                Callee::Air { op: AirIntrinsic::RayQuery(RqOp::Finish(_)), .. }
            )
        );
        if is_finish {
            finish_phis.push((id, Value::Inst(*v)));
        }
    }
    if finish_phis.is_empty() {
        return Ok(body);
    }
    let out = scoped(m, |m, held| {
        let mut edit = BodyEdit::keep_all(&body, m, held)?;
        for &(id, v) in &finish_phis {
            edit.replace(id, v);
        }
        apply(&body, &edit, &|c| c, m)
    })?;
    body.release(m);
    Ok(out)
}

/// Match `candidates` against decoded `!air.intersection` metadata and `ep` parameter bindings.
fn collect_specs<'a>(
    ep: &EntryPoint,
    linked: &'a [LinkedModule],
    candidates: &'a [Candidate],
    parts: &ModuleParts,
) -> Result<Vec<IntersectionSpec<'a>>, Error> {
    let ep_param_tys: &[TypeId] = match parts.funcs.get(ep.func).and_then(|f| parts.types.get(f.ty))
    {
        Some(Type::Function { params, .. }) => params,
        _ => return Err(invariant("entry function lacks a function type")),
    };

    let mut out = Vec::new();
    for cand in candidates {
        if cand.word < FIRST_FUNCTION_WORD {
            continue;
        }
        let Some((code, inf)) = find_intersection_meta(linked, cand) else {
            continue;
        };
        let _ = code;
        let mut payload_size = 0u64;
        let mut resources = BTreeMap::new();
        let mut missing_required_res = false;
        for (pi, p) in inf.params.iter().enumerate() {
            match &p.kind {
                IntersectionParamKind::Payload { size, .. } => {
                    payload_size = payload_size.max(u64::from(*size));
                }
                IntersectionParamKind::Resource(binding) => {
                    if let Some(ep_param) = find_entry_resource(ep, binding) {
                        if let Some(&ty) = ep_param_tys.get(ep_param as usize) {
                            resources.insert(pi, (ep_param, ty));
                            continue;
                        }
                    }
                    if !binding.unused {
                        missing_required_res = true;
                        break;
                    }
                }
                IntersectionParamKind::Attribute { .. } | IntersectionParamKind::Padding => {}
            }
        }
        if missing_required_res {
            continue;
        }
        out.push(IntersectionSpec {
            word: cand.word,
            cand,
            inf,
            payload_size,
            resources,
        });
    }
    Ok(out)
}

fn find_intersection_meta<'a>(
    linked: &'a [LinkedModule],
    cand: &Candidate,
) -> Option<(&'a super::link::LinkedCode, &'a IntersectionFunction)> {
    for l in linked {
        let Ok(code) = &l.code else {
            continue;
        };
        for ln in &l.functions {
            if ln.handle != Some(cand.word) || *ln.name != *cand.name {
                continue;
            }
            let inf = code.abi.intersection_functions.iter().find(|inf| {
                code.module
                    .func(inf.func)
                    .and_then(|f| code.module.symbols().get(f.name))
                    == Some(&*ln.function)
            });
            if let Some(inf) = inf {
                return Some((code, inf));
            }
        }
    }
    None
}

fn find_entry_resource(ep: &EntryPoint, target: &ParamBinding) -> Option<u32> {
    let matches_role = |a: &ParamRole, b: &ParamRole| match (a, b) {
        (
            ParamRole::Buffer(x) | ParamRole::ArgumentBuffer(x),
            ParamRole::Buffer(y) | ParamRole::ArgumentBuffer(y),
        ) => x.location == y.location && x.space == y.space,
        (ParamRole::Threadgroup(x), ParamRole::Threadgroup(y)) => x.location == y.location,
        (ParamRole::Texture(x), ParamRole::Texture(y)) => x.location == y.location,
        (ParamRole::Sampler { location: x }, ParamRole::Sampler { location: y }) => x == y,
        (ParamRole::FunctionTable(x), ParamRole::FunctionTable(y))
        | (ParamRole::IntersectionTable(x), ParamRole::IntersectionTable(y)) => {
            x.location == y.location
        }
        (
            ParamRole::AccelerationStructure { kind: ka, arg: xa },
            ParamRole::AccelerationStructure { kind: kb, arg: xb },
        ) => ka == kb && xa.location == xb.location,
        _ => false,
    };
    ep.params
        .iter()
        .find(|p| matches_role(&p.role, &target.role))
        .map(|p| p.param)
}

fn literal_u64(parts: &ModuleParts, v: Value) -> Option<u64> {
    let Value::Const(c) = v else {
        return None;
    };
    match parts.consts.get(c)?.value {
        Const::Int(x) => Some(x),
        _ => None,
    }
}

fn is_null_table_value(parts: &ModuleParts, body: &Body, v: Value, depth: u8) -> bool {
    if depth >= 16 {
        return false;
    }
    match v {
        Value::Const(c) => parts
            .consts
            .get(c)
            .is_some_and(|k| matches!(k.value, Const::Null)),
        Value::Inst(d) => match body.insts.get(d).map(|i| &i.kind) {
            Some(InstKind::Call(c)) => matches!(
                c.callee,
                Callee::Air {
                    op: AirIntrinsic::FunctionTable(FunctionTable::NullIntersection),
                    ..
                }
            ),
            Some(InstKind::Cast {
                op: CastOp::Bitcast,
                v: inner,
            })
            | Some(InstKind::Freeze(inner)) => is_null_table_value(parts, body, *inner, depth + 1),
            _ => false,
        },
        Value::Arg(_) => false,
    }
}

/// Symbolic basic-block label mapped to concrete [`BlockId`] once opened.
#[derive(Clone, Copy)]
struct Label(usize);

struct Cfg<'p, 'm> {
    out: Out<'p>,
    bound: Vec<Option<BlockId>>,
    m: &'m mut Meter,
}

impl<'p, 'm> Cfg<'p, 'm> {
    fn new(parts: &'p mut ModuleParts, m: &'m mut Meter) -> Self {
        Cfg {
            out: Out::new(parts),
            bound: Vec::new(),
            m,
        }
    }

    fn label(&mut self) -> Label {
        let id = self.bound.len();
        self.bound.push(None);
        Label(id)
    }

    fn placeholder(l: Label) -> BlockId {
        BlockId::new(l.0 as u32)
    }

    fn open(&mut self, l: Label) -> Result<BlockId, Error> {
        let bid = self.out.open(None)?;
        let slot = self
            .bound
            .get_mut(l.0)
            .ok_or_else(|| invariant("CFG label out of range"))?;
        *slot = Some(bid);
        Ok(bid)
    }

    fn close(&mut self) -> Result<BlockId, Error> {
        self.out.close(self.m)
    }

    fn br(&mut self, dst: Label) -> Result<(), Error> {
        self.out.br(Self::placeholder(dst), self.m)?;
        self.close()?;
        Ok(())
    }

    fn cond_br(&mut self, c: Value, t: Label, f: Label) -> Result<(), Error> {
        self.out.push_void(
            InstKind::CondBr {
                c,
                t: Self::placeholder(t),
                f: Self::placeholder(f),
                hints: None,
            },
            self.m,
        )?;
        self.close()?;
        Ok(())
    }

    fn switch(&mut self, v: Value, default: Label, cases: &[(u64, Label)]) -> Result<(), Error> {
        let mapped: Box<[(u64, BlockId)]> = cases
            .iter()
            .map(|&(w, l)| (w, Self::placeholder(l)))
            .collect();
        self.out.push_void(
            InstKind::Switch {
                v,
                default: Self::placeholder(default),
                cases: mapped,
                hints: None,
            },
            self.m,
        )?;
        self.close()?;
        Ok(())
    }

    fn phi(&mut self, ty: TypeId, incoming: &[(Value, Label)]) -> Result<Value, Error> {
        let mapped: Box<[(Value, BlockId)]> = incoming
            .iter()
            .map(|&(v, l)| (v, Self::placeholder(l)))
            .collect();
        self.out.push(
            ty,
            InstKind::Phi {
                incoming: mapped,
                fmf: FastMath::NONE,
            },
            self.m,
        )
    }

    fn finish_body(mut self) -> Result<Body, Error> {
        let map = |bid: &mut BlockId| -> Result<(), Error> {
            let real = self
                .bound
                .get(bid.index())
                .and_then(|x| *x)
                .ok_or_else(|| invariant("unbound symbolic label in intersect_link"))?;
            *bid = real;
            Ok(())
        };
        for inst in self.out.body.insts.values_mut() {
            match &mut inst.kind {
                InstKind::Br { dest, .. } => map(dest)?,
                InstKind::CondBr { t, f, .. } => {
                    map(t)?;
                    map(f)?;
                }
                InstKind::Switch { default, cases, .. } => {
                    map(default)?;
                    for (_, b) in cases.iter_mut() {
                        map(b)?;
                    }
                }
                InstKind::Phi { incoming, .. } => {
                    for (_, b) in incoming.iter_mut() {
                        map(b)?;
                    }
                }
                _ => {}
            }
        }
        Ok(self.out.body)
    }
}

fn emit_rq_builtin(
    out: &mut Out<'_>,
    tok: Value,
    b: RqBuiltin,
    m: &mut Meter,
) -> Result<Value, Error> {
    let i32t = out.int_ty(32, m)?;
    let f32t = out.ty(Type::Float, m)?;
    let i1t = out.int_ty(1, m)?;
    let ret = match b {
        RqBuiltin::PrimitiveId
        | RqBuiltin::GeometryId
        | RqBuiltin::InstanceId
        | RqBuiltin::UserInstanceId => i32t,
        RqBuiltin::Distance
        | RqBuiltin::MinDistance
        | RqBuiltin::MaxDistance
        | RqBuiltin::CurveParameter
        | RqBuiltin::Time => f32t,
        RqBuiltin::BarycentricCoord => out.ty(Type::Vector { elem: f32t, len: 2 }, m)?,
        RqBuiltin::Origin
        | RqBuiltin::Direction
        | RqBuiltin::WorldSpaceOrigin
        | RqBuiltin::WorldSpaceDirection
        | RqBuiltin::ObjectToWorldCol(_)
        | RqBuiltin::WorldToObjectCol(_) => out.ty(Type::Vector { elem: f32t, len: 3 }, m)?,
        RqBuiltin::FrontFacing => i1t,
    };
    let name = format!("air.__rq_builtin_{}", b.suffix());
    out.air_call(
        &name,
        AirIntrinsic::RayQuery(RqOp::Builtin(b)),
        ret,
        &[i32t],
        &[tok],
        m,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_helper(
    parts: &mut ModuleParts,
    site_idx: usize,
    intersect: Intersect,
    decl: FuncId,
    extra_params: &[(u32, TypeId)],
    compat: &[usize],
    specs: &[IntersectionSpec<'_>],
    m: &mut Meter,
) -> Result<FuncId, Error> {
    let (ret_ty, orig_params): (TypeId, Vec<TypeId>) =
        match parts.funcs.get(decl).and_then(|f| parts.types.get(f.ty)) {
            Some(Type::Function {
                ret,
                params,
                vararg: false,
            }) => (*ret, params.to_vec()),
            _ => return Err(invariant("intersect declaration lacks a function type")),
        };

    let mut helper_params = orig_params.clone();
    helper_params.extend(extra_params.iter().map(|&(_, ty)| ty));
    let helper_ty = parts.types.intern(
        Type::Function {
            ret: ret_ty,
            params: helper_params.clone().into_boxed_slice(),
            vararg: false,
        },
        m,
    )?;

    let extra_slot: BTreeMap<u32, usize> = extra_params
        .iter()
        .enumerate()
        .map(|(i, &(ep_idx, _))| (ep_idx, orig_params.len() + i))
        .collect();

    let payload_idx = intersect
        .index(IntersectRole::Payload)
        .ok_or_else(|| invariant("intersect lacks Payload parameter"))?;

    let mut cfg = Cfg::new(parts, m);
    let i1t = cfg.out.int_ty(1, cfg.m)?;
    let i32t = cfg.out.int_ty(32, cfg.m)?;
    let f32t = cfg.out.ty(Type::Float, cfg.m)?;
    let void_ty = cfg.out.ty(Type::Void, cfg.m)?;
    let t_one = cfg.out.int(1, 1, cfg.m)?;
    let zero_32 = cfg.out.k32(0, cfg.m)?;

    // Labels matching the reducible CFG skeleton:
    let l_entry = cfg.label();
    let l_hdr = cfg.label();
    let l_proceed = cfg.label();
    let l_dispatch = cfg.label();
    let l_def_tri = cfg.label();
    let l_def_confirm = cfg.label();
    let l_latch_true = cfg.label();
    let l_latch = cfg.label();
    let l_finish = cfg.label();

    struct CandLabels {
        check: Label,
        call: Label,
        hit: Label,
        done: Label,
    }
    let cand_labels: Vec<CandLabels> = compat
        .iter()
        .map(|_| CandLabels {
            check: cfg.label(),
            call: cfg.label(),
            hit: cfg.label(),
            done: cfg.label(),
        })
        .collect();

    // ---- entry ----
    cfg.open(l_entry)?;
    let mut init_args: Vec<Value> = (0..orig_params.len())
        .map(|i| Value::Arg(ArgIdx::new(i as u32)))
        .collect();
    // Keep alloca pointers out of RqOp::Init (Payload, InstanceIds, UserInstanceIds).
    for role in [
        IntersectRole::Payload,
        IntersectRole::InstanceIds,
        IntersectRole::UserInstanceIds,
    ] {
        if let Some(idx) = intersect.index(role) {
            if let (Some(slot), Some(&ty)) = (init_args.get_mut(idx), orig_params.get(idx)) {
                *slot = cfg.out.constant(ty, Const::Null, cfg.m)?;
            }
        }
    }
    let init_name = format!("air.__rq_init_{site_idx}");
    let tok = cfg.out.air_call(
        &init_name,
        AirIntrinsic::RayQuery(RqOp::Init(intersect)),
        i32t,
        &orig_params,
        &init_args,
        cfg.m,
    )?;
    let ok = cfg.out.icmp(IntPredicate::Ne, tok, zero_32, cfg.m)?;
    cfg.cond_br(ok, l_hdr, l_finish)?;

    // ---- loop header ----
    cfg.open(l_hdr)?;
    let mut keep_incoming = Vec::with_capacity(2 + cand_labels.len());
    keep_incoming.push((t_one, l_entry));
    keep_incoming.push((cfg.out.constant(i1t, Const::Poison, cfg.m)?, l_latch)); // patched by l_latch phi below
    let latch_phi = cfg.phi(i1t, &[(t_one, l_entry), (t_one, l_latch)])?;
    cfg.cond_br(latch_phi, l_proceed, l_finish)?;

    // ---- proceed ----
    cfg.open(l_proceed)?;
    let more = cfg.out.air_call(
        "air.__rq_proceed",
        AirIntrinsic::RayQuery(RqOp::Proceed),
        i1t,
        &[i32t],
        &[tok],
        cfg.m,
    )?;
    cfg.cond_br(more, l_dispatch, l_finish)?;

    // ---- dispatch ----
    cfg.open(l_dispatch)?;
    let ctype = cfg.out.air_call(
        "air.__rq_candidate_type",
        AirIntrinsic::RayQuery(RqOp::CandidateType),
        i32t,
        &[i32t],
        &[tok],
        cfg.m,
    )?;
    let word = cfg.out.air_call(
        "air.__rq_ift_word",
        AirIntrinsic::RayQuery(RqOp::IftWord),
        i32t,
        &[i32t],
        &[tok],
        cfg.m,
    )?;
    let mut switch_cases: Vec<(u64, Label)> = Vec::with_capacity(1 + compat.len());
    switch_cases.push((u64::from(DEFAULT_TRIANGLE_WORD), l_def_tri));
    for (ci, &si) in compat.iter().enumerate() {
        let spec = specs
            .get(si)
            .ok_or_else(|| invariant("candidate spec out of range"))?;
        let cl = cand_labels
            .get(ci)
            .ok_or_else(|| invariant("candidate label out of range"))?;
        switch_cases.push((u64::from(spec.word), cl.check));
    }
    cfg.switch(word, l_latch_true, &switch_cases)?;

    // ---- default triangle function (word == 1) ----
    cfg.open(l_def_tri)?;
    let def_is_tri = cfg.out.icmp(IntPredicate::Eq, ctype, zero_32, cfg.m)?;
    cfg.cond_br(def_is_tri, l_def_confirm, l_latch_true)?;

    cfg.open(l_def_confirm)?;
    cfg.out.air_call(
        "air.__rq_confirm",
        AirIntrinsic::RayQuery(RqOp::Confirm),
        void_ty,
        &[i32t],
        &[tok],
        cfg.m,
    )?;
    cfg.br(l_latch_true)?;

    // ---- candidates ----
    let mut latch_incoming: Vec<(Value, Label)> = Vec::with_capacity(1 + compat.len());
    latch_incoming.push((t_one, l_latch_true));

    for (ci, &si) in compat.iter().enumerate() {
        let spec = specs
            .get(si)
            .ok_or_else(|| invariant("candidate spec out of range"))?;
        let cl = cand_labels
            .get(ci)
            .ok_or_else(|| invariant("candidate label out of range"))?;
        let Ok(cand_def) = spec.cand.def else {
            return Err(invariant("unimported candidate reached helper emission"));
        };
        let (cand_ret_ty, cand_param_tys): (TypeId, Vec<TypeId>) = match cfg
            .out
            .parts
            .funcs
            .get(cand_def)
            .and_then(|f| cfg.out.parts.types.get(f.ty))
        {
            Some(Type::Function { ret, params, .. }) => (*ret, params.to_vec()),
            _ => return Err(invariant("candidate function lacks a function type")),
        };

        cfg.open(cl.check)?;
        let geom_ok = match spec.inf.geometry {
            IntersectionGeometry::Triangle => {
                cfg.out.icmp(IntPredicate::Eq, ctype, zero_32, cfg.m)?
            }
            IntersectionGeometry::BoundingBox | IntersectionGeometry::Curve => {
                cfg.out.icmp(IntPredicate::Ne, ctype, zero_32, cfg.m)?
            }
        };
        cfg.cond_br(geom_ok, cl.call, l_latch_true)?;

        cfg.open(cl.call)?;
        let mut call_args = Vec::with_capacity(spec.inf.params.len());
        let mut cached_distance: Option<Value> = None;
        for (pi, p) in spec.inf.params.iter().enumerate() {
            let p_ty = cand_param_tys
                .get(pi)
                .copied()
                .ok_or_else(|| invariant("candidate ABI param count mismatch"))?;
            let val = match &p.kind {
                IntersectionParamKind::Payload { .. } => {
                    let arg = Value::Arg(ArgIdx::new(payload_idx as u32));
                    let caller_payload_ty = orig_params
                        .get(payload_idx)
                        .copied()
                        .ok_or_else(|| invariant("intersect payload param out of range"))?;
                    if caller_payload_ty == p_ty {
                        arg
                    } else {
                        cfg.out.cast(CastOp::AddrSpaceCast, arg, p_ty, cfg.m)?
                    }
                }
                IntersectionParamKind::Resource(_) => {
                    if let Some(&(ep_idx, _)) = spec.resources.get(&pi) {
                        let helper_idx = extra_slot
                            .get(&ep_idx)
                            .copied()
                            .ok_or_else(|| invariant("intersect extra resource slot missing"))?;
                        Value::Arg(ArgIdx::new(helper_idx as u32))
                    } else {
                        cfg.out.constant(p_ty, Const::Null, cfg.m)?
                    }
                }
                IntersectionParamKind::Attribute { attr, .. } => match attr {
                    IntersectionInputAttr::ObjectToWorldTransform
                    | IntersectionInputAttr::WorldToObjectTransform => {
                        let is_o2w = matches!(attr, IntersectionInputAttr::ObjectToWorldTransform);
                        let mut agg = cfg.out.constant(p_ty, Const::Undef, cfg.m)?;
                        for col in 0u8..4 {
                            let b = if is_o2w {
                                RqBuiltin::ObjectToWorldCol(col)
                            } else {
                                RqBuiltin::WorldToObjectCol(col)
                            };
                            let elem = emit_rq_builtin(&mut cfg.out, tok, b, cfg.m)?;
                            agg = cfg.out.push(
                                p_ty,
                                InstKind::InsertValue {
                                    agg,
                                    val: elem,
                                    indices: Box::new([u32::from(col)]),
                                },
                                cfg.m,
                            )?;
                        }
                        agg
                    }
                    other => {
                        let b = match other {
                            IntersectionInputAttr::PrimitiveId => RqBuiltin::PrimitiveId,
                            IntersectionInputAttr::GeometryId => RqBuiltin::GeometryId,
                            IntersectionInputAttr::InstanceId => RqBuiltin::InstanceId,
                            IntersectionInputAttr::UserInstanceId => RqBuiltin::UserInstanceId,
                            IntersectionInputAttr::Distance => RqBuiltin::Distance,
                            IntersectionInputAttr::Origin => RqBuiltin::Origin,
                            IntersectionInputAttr::Direction => RqBuiltin::Direction,
                            IntersectionInputAttr::MinDistance => RqBuiltin::MinDistance,
                            IntersectionInputAttr::MaxDistance => RqBuiltin::MaxDistance,
                            IntersectionInputAttr::BarycentricCoord => RqBuiltin::BarycentricCoord,
                            IntersectionInputAttr::FrontFacing => RqBuiltin::FrontFacing,
                            IntersectionInputAttr::CurveParameter => RqBuiltin::CurveParameter,
                            IntersectionInputAttr::Time => RqBuiltin::Time,
                            IntersectionInputAttr::WorldSpaceOrigin => RqBuiltin::WorldSpaceOrigin,
                            IntersectionInputAttr::WorldSpaceDirection => {
                                RqBuiltin::WorldSpaceDirection
                            }
                            IntersectionInputAttr::ObjectToWorldTransform
                            | IntersectionInputAttr::WorldToObjectTransform => unreachable!(),
                        };
                        let v = emit_rq_builtin(&mut cfg.out, tok, b, cfg.m)?;
                        if matches!(b, RqBuiltin::Distance) {
                            cached_distance = Some(v);
                        }
                        v
                    }
                },
                IntersectionParamKind::Padding => cfg.out.constant(p_ty, Const::Undef, cfg.m)?,
            };
            call_args.push(val);
        }

        let res = cfg.out.push(
            cand_ret_ty,
            InstKind::Call(Box::new(Call {
                callee: Callee::Direct(cand_def),
                args: call_args.into_boxed_slice(),
                fmf: FastMath::NONE,
                tail: TailKind::None,
                attrs: None,
                range: None,
            })),
            cfg.m,
        )?;

        let is_scalar_ret = matches!(cfg.out.parts.types.get(cand_ret_ty), Some(Type::Int(1)));
        let out_val = |out: &mut Out<'_>,
                       m: &mut Meter,
                       role: IntersectionOutputRole|
         -> Result<Option<Value>, Error> {
            let Some(idx) = spec.inf.outputs.iter().position(|o| o.role == role) else {
                return Ok(None);
            };
            if is_scalar_ret {
                return Ok((idx == 0).then_some(res));
            }
            let f_ty = match role {
                IntersectionOutputRole::AcceptIntersection
                | IntersectionOutputRole::ContinueSearch => i1t,
                IntersectionOutputRole::Distance => f32t,
            };
            let ex = out.push(
                f_ty,
                InstKind::ExtractValue {
                    agg: res,
                    indices: Box::new([idx as u32]),
                },
                m,
            )?;
            Ok(Some(ex))
        };

        let accept = out_val(
            &mut cfg.out,
            cfg.m,
            IntersectionOutputRole::AcceptIntersection,
        )?
        .unwrap_or(t_one);
        let cont =
            out_val(&mut cfg.out, cfg.m, IntersectionOutputRole::ContinueSearch)?.unwrap_or(t_one);
        let dist = out_val(&mut cfg.out, cfg.m, IntersectionOutputRole::Distance)?;
        cfg.cond_br(accept, cl.hit, cl.done)?;

        cfg.open(cl.hit)?;
        match spec.inf.geometry {
            IntersectionGeometry::Triangle => {
                cfg.out.air_call(
                    "air.__rq_confirm",
                    AirIntrinsic::RayQuery(RqOp::Confirm),
                    void_ty,
                    &[i32t],
                    &[tok],
                    cfg.m,
                )?;
            }
            IntersectionGeometry::BoundingBox | IntersectionGeometry::Curve => {
                let hit_t = match dist.or(cached_distance) {
                    Some(d) => d,
                    None => emit_rq_builtin(&mut cfg.out, tok, RqBuiltin::Distance, cfg.m)?,
                };
                cfg.out.air_call(
                    "air.__rq_generate",
                    AirIntrinsic::RayQuery(RqOp::Generate),
                    void_ty,
                    &[i32t, f32t],
                    &[tok, hit_t],
                    cfg.m,
                )?;
            }
        }
        cfg.br(cl.done)?;

        cfg.open(cl.done)?;
        cfg.br(l_latch)?;
        latch_incoming.push((cont, cl.done));
    }

    // ---- latch blocks ----
    cfg.open(l_latch_true)?;
    cfg.br(l_latch)?;

    cfg.open(l_latch)?;
    let next_keep = cfg.phi(i1t, &latch_incoming)?;
    cfg.br(l_hdr)?;

    // Wire `next_keep` into the loop header PHI's latch edge.
    let Value::Inst(hdr_phi_id) = latch_phi else {
        return Err(invariant("loop header phi is not an instruction"));
    };
    if let InstKind::Phi { incoming, .. } = &mut cfg.out.inst_mut(hdr_phi_id)?.kind {
        let latch_edge = incoming
            .get_mut(1)
            .ok_or_else(|| invariant("loop header phi missing latch edge"))?;
        latch_edge.0 = next_keep;
    }

    // ---- finish ----
    cfg.open(l_finish)?;
    let (finish_param_tys, finish_args) = if matches!(intersect.tags.instancing, Instancing::Multi)
    {
        let th_ptr = cfg.out.ptr_ty(AddrSpace::Thread, cfg.m)?;
        let inst_ids = intersect
            .index(IntersectRole::InstanceIds)
            .map(|i| Value::Arg(ArgIdx::new(i as u32)))
            .ok_or_else(|| invariant("multi-level intersect lacks InstanceIds"))?;
        let user_ids = intersect
            .index(IntersectRole::UserInstanceIds)
            .map(|i| Value::Arg(ArgIdx::new(i as u32)))
            .ok_or_else(|| invariant("multi-level intersect lacks UserInstanceIds"))?;
        (vec![i32t, th_ptr, th_ptr], vec![tok, inst_ids, user_ids])
    } else {
        (vec![i32t], vec![tok])
    };
    let finish_name = format!("air.__rq_finish_{site_idx}");
    let finished = cfg.out.air_call(
        &finish_name,
        AirIntrinsic::RayQuery(RqOp::Finish(intersect)),
        ret_ty,
        &finish_param_tys,
        &finish_args,
        cfg.m,
    )?;
    cfg.out.ret(Some(finished), cfg.m)?;

    let body = cfg.finish_body()?;
    let sym_name = format!("__garnet_intersect_helper_{site_idx}");
    let sym = parts.symbols.intern(sym_name.as_bytes(), m)?;
    let params = vec![
        Param {
            attrs: ParamAttrs::default(),
            name: None,
        };
        helper_params.len()
    ]
    .into_boxed_slice();
    parts.funcs.push(
        Function {
            name: sym,
            ty: helper_ty,
            linkage: Linkage::Internal,
            visibility: Visibility::Default,
            unnamed_addr: UnnamedAddr::Significant,
            cconv: CallConv::C,
            attrs: FnAttrs::default(),
            ret_attrs: ParamAttrs::default(),
            params,
            body: Some(body),
            section: None,
            align: None,
        },
        m,
    )
}
