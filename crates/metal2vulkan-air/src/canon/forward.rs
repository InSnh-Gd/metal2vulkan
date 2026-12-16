//! Thread-memory fields one store writes, read as the value it stored.
//!
//! A C++ lambda that captures by reference, or a struct passed to a function by pointer, leaves
//! pointers in thread memory: a closure is an `alloca` of pointers to the captured locals, each
//! stored once where the closure is made and loaded back in its call operator's body. Once
//! inlining has made the entry one body, each such load reads a field of an `alloca` that one
//! store wrote, earlier on every path. Lowering keeps an object whose address is stored, or that
//! holds pointers, in the private arena, and reaches memory through a pointer loaded back from it
//! at an offset only the run knows, which a driver backs with scratch memory. This pass reads each
//! such load as the value its store stored, as LLVM's single-store promotion does, so an access
//! through it is an access at a constant offset of the object it points into, and removes an
//! object no read is left of, with its stores.
//!
//! An `alloca` is an **object** here when it allocates a constant count of a sized type, at most
//! [`MAX_BYTES`], and every use of its address, and of every address derived from it by
//! `getelementptr`s at constant indices and by bitcasts, is one of those derivations, the address
//! of a plain (non-volatile, non-atomic) load or store, or the destination or source of a plain
//! `llvm.memset`, `llvm.memcpy` or `llvm.memmove`. Its address is never stored, passed to another
//! call, merged by a `phi` or `select`, compared or made an integer, so no other pointer reaches
//! its bytes: they are written by those stores and calls alone. A load of an object at a constant
//! offset is read as the value of a store when:
//!
//! - that store is the one write of the object (a store or a memory call) that covers any of the
//!   load's bytes, and it writes exactly them, a value of the load's type, which is no aggregate
//!   holding a pointer, and not the null pointer of a space other than device or constant; and
//! - the store dominates the load (it is earlier in the load's block, or its block dominates the
//!   load's).
//!
//! Every path to the load runs the store, and no other write reaches those bytes, so the load
//! reads what the store's latest run stored: the value of its operand at that run. The operand
//! dominates the store, and no run of the operand's definition comes between the store's latest
//! run and the load (one would make a path from the definition to the load that avoids the store,
//! and the definition dominates the store), so that value is the one SSA names at the load. A load
//! the rule does not cover (a field two writes reach, a part of a field, a field no store wrote, a
//! load before its store) stays as it is.
//!
//! The null pointer of a thread or threadgroup space has no representation as a value in lowering:
//! its null is an arena offset the memory plan sets aside only for a pointer it holds in memory. So
//! a load that would read such a null stays a load, and its object stays. An aggregate that holds
//! a pointer is never a value in lowering either: each `extractvalue` of one is the pointer or value
//! its insertion chain inserted, or a member loaded from memory, and such a null is among the
//! members an insertion chain can carry. So a load of such an aggregate stays too.
//!
//! A load read as the bits of a pointer (`ptrtoint p` of an integer as wide as `p`) that an
//! `inttoptr` turns back into a pointer of `p`'s own type is the round trip through memory the
//! memory plan reads as the pointer the slot holds; the `inttoptr` is read as `p` itself, so the
//! round trip stays the pointer once its memory goes.
//!
//! An object that no load and no memory call reads after that is read by nothing: its stores, the
//! memory calls that write it, its derived addresses and the `alloca` go. A stored address that
//! was its own object's only use outside its accesses no longer escapes, so that object is an
//! object in the next round: the closure's fields are read as the captured locals' addresses in
//! one round, the closure goes, and the locals are plain objects of their own, which the memory
//! plan holds typed, at the offsets the accesses name. At most [`ROUNDS`] rounds run, each over
//! the body the last rebuilt.

use std::collections::BTreeMap;

use crate::budget::Meter;
use crate::error::{Error, InternalError, InternalKind};
use crate::graph::{Cfg, DomTree};
use crate::intrinsics::LlvmIntrinsic;
use crate::ir::{
    AddrSpace, BinOp, Block, Const, Constant, FastMath, IntFlags, Type, TypeId, TypeLayouts, Value,
};
use crate::ir::{BlockId, Body, Callee, CastOp, Idx, Inst, InstId, InstKind, Layout, ModuleParts};

use super::pieces::{gep_offset, int};
use super::rewrite::{apply, filled, scoped, BodyEdit};

/// The most rounds: a round removes the objects whose stores held the next round's addresses.
pub(super) const ROUNDS: usize = 4;

/// The largest object whose bytes are followed.
pub(super) const MAX_BYTES: u64 = 1 << 16;

/// The largest single-block object tracked by intra-block byte-level forwarding.
const MAX_BYTE_FORWARD_BYTES: u64 = 128;

/// No write covers the byte.
const NONE: u32 = u32::MAX;

/// More than one write covers the byte.
const MANY: u32 = u32::MAX - 1;

/// Where an address points: into which object, and at which byte offset (`None`: an offset only
/// the run knows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Place {
    object: u32,
    at: Option<u64>,
}

/// One write of an object.
#[derive(Clone, Copy, Debug)]
struct Write {
    at: u64,
    len: u64,
    /// The store, with its value; `None` for a memory call.
    store: Option<(InstId, Value)>,
}

/// One `alloca` and what reaches it.
#[derive(Debug)]
struct Object {
    inst: InstId,
    /// Its bytes; `None` when it is no object (module docs).
    bytes: Option<u64>,
    /// Its address escapes, or an access of it is at an offset only the run knows.
    out: bool,
    /// A memory call reads it.
    copied: bool,
    writes: Vec<Write>,
    /// Its loads: the load, its offset and its type.
    loads: Vec<(InstId, u64, TypeId)>,
    /// Its derived addresses, its stores and the memory calls that write it.
    owned: Vec<InstId>,
}

/// `body` with every load of thread memory that one store wrote read as its value, and every
/// object nothing reads removed (module docs); `func`'s parameters type its arguments. Says
/// whether anything changed; returns `body` itself when nothing did.
pub(super) fn forward(
    body: Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<(Body, bool), Error> {
    let mut body = body;
    let mut changed = false;
    for _ in 0..ROUNDS {
        let mut step = false;
        if let Some(next) = round(&body, parts, params, m)? {
            body.release(m);
            body = next;
            step = true;
        }
        if let Some(next) = byte_forward_round(&body, parts, params, m)? {
            body.release(m);
            body = next;
            step = true;
        }
        if let Some(next) = frag_forward_round(&body, parts, params, m)? {
            body.release(m);
            body = next;
            step = true;
        }
        if let Some(next) = fold_undef_high_lanes(&body, parts, m)? {
            body.release(m);
            body = next;
            step = true;
        }
        if let Some(next) = sink_frag_mac_stores(&body, parts, params, m)? {
            body.release(m);
            body = next;
            step = true;
        }
        if !step {
            break;
        }
        changed = true;
    }
    Ok((body, changed))
}

/// What a round reads: the body, the module's tables, the type layouts, and the entry's parameter
/// types.
#[derive(Clone, Copy)]
struct Cx<'a> {
    body: &'a Body,
    parts: &'a ModuleParts,
    layouts: &'a TypeLayouts,
    params: &'a [TypeId],
}

impl Cx<'_> {
    /// The type of `v`.
    fn ty_of(&self, v: Value) -> Option<TypeId> {
        match v {
            Value::Inst(i) => self.body.insts.get(i).map(|n| n.ty),
            Value::Arg(n) => self.params.get(n.index()).copied(),
            Value::Const(k) => self.parts.consts.ty(k),
        }
    }
}

/// One round over `body`: the rebuilt body, or `None` when the round changes nothing.
fn round(
    body: &Body,
    parts: &ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Option<Body>, Error> {
    if !body
        .insts
        .iter()
        .any(|(_, i)| matches!(i.kind, InstKind::Alloca { .. }))
    {
        return Ok(None);
    }
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    let layout_bytes = parts.types.len() * std::mem::size_of::<Option<Layout>>();
    let cx = Cx {
        body,
        parts,
        layouts: &layouts,
        params,
    };
    let r = scoped(m, |m, held| plan(cx, m, held));
    m.release(layout_bytes);
    r
}

/// Push `x` onto `v`, its growth charged to `m` and counted in `held` (`Meter::grow`).
fn push<T>(v: &mut Vec<T>, x: T, m: &mut Meter, held: &mut usize) -> Result<(), Error> {
    let added = if v.len() < v.capacity() {
        0
    } else {
        (v.len() + 1).max(v.capacity() * 2).max(4) - v.capacity()
    };
    m.grow(v, 1)?;
    *held += added * std::mem::size_of::<T>();
    v.push(x);
    Ok(())
}

/// Find the objects of `body`, read its loads, remove what nothing reads, and rebuild it.
fn plan(cx: Cx<'_>, m: &mut Meter, held: &mut usize) -> Result<Option<Body>, Error> {
    let Cx {
        body,
        parts,
        layouts,
        ..
    } = cx;
    let n = body.insts.len();
    // Each instruction's place: an object's `alloca`, or an address derived from one.
    let mut objects: Vec<Object> = Vec::new();
    let mut places: Vec<Option<Place>> = filled(m, held, n, None)?;
    let mut done: Vec<bool> = filled(m, held, n, false)?;
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        if let InstKind::Alloca { ty, count, .. } = inst.kind {
            let bytes = int(parts, count)
                .and_then(|c| layouts.alloc_size(ty)?.checked_mul(c))
                .filter(|&b| b <= MAX_BYTES);
            let object = u32::try_from(objects.len()).map_err(|_| past_index())?;
            let o = Object {
                inst: i,
                bytes,
                out: bytes.is_none(),
                copied: false,
                writes: Vec::new(),
                loads: Vec::new(),
                owned: Vec::new(),
            };
            push(&mut objects, o, m, held)?;
            if let Some(slot) = places.get_mut(i.index()) {
                *slot = Some(Place {
                    object,
                    at: Some(0),
                });
            }
            if let Some(d) = done.get_mut(i.index()) {
                *d = true;
            }
        }
    }
    if objects.is_empty() {
        return Ok(None);
    }
    let mut chain: Vec<InstId> = Vec::new();
    for (i, _) in body.insts.iter() {
        m.tick(1)?;
        place_of(cx, i, (&mut places, &mut done), (&mut chain, held), m)?;
    }

    // Each use of an object's address.
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        uses(cx, (i, inst), &places, &mut objects, m, held)?;
    }

    // The loads read as their store's value, and the objects nothing reads.
    let mut edit = BodyEdit::keep_all(body, m, held)?;
    let mut starts: Vec<InstId> = Vec::new();
    m.reserve(&mut starts, body.blocks.len())?;
    *held += body.blocks.len() * std::mem::size_of::<InstId>();
    starts.extend(body.blocks.iter().map(|(_, b)| b.start));
    let mut dom: Option<DomTree<BlockId>> = None;
    let mut changed = false;
    let r = (|| -> Result<(), Error> {
        for o in &objects {
            m.tick(1)?;
            changed |= decide(cx, o, &starts, &mut dom, &mut edit, m)?;
        }
        Ok(())
    })();
    if let Some(d) = dom {
        m.release(d.ledger_bytes());
    }
    r?;
    if !changed {
        return Ok(None);
    }
    round_trips(cx, &mut edit, m)?;
    apply(body, &edit, &|c| c, m).map(Some)
}

/// Read each `inttoptr` of a load `edit` reads as a pointer's bits, at the pointer's width and to
/// its type, as that pointer (module docs).
fn round_trips(cx: Cx<'_>, edit: &mut BodyEdit, m: &mut Meter) -> Result<(), Error> {
    for (i, inst) in cx.body.insts.iter() {
        m.tick(1)?;
        let InstKind::Cast {
            op: CastOp::IntToPtr,
            v: Value::Inst(load),
        } = inst.kind
        else {
            continue;
        };
        // What the load is read as, through loads read as other loads' values.
        let mut at = load;
        let mut steps = 0usize;
        while let Some(Some(Value::Inst(next))) = edit.replace.get(at.index()).copied() {
            m.tick(1)?;
            at = next;
            steps += 1;
            if steps > cx.body.insts.len() {
                return Err(past_index());
            }
        }
        if at == load {
            continue;
        }
        let Some(InstKind::Cast {
            op: CastOp::PtrToInt,
            v: ptr,
        }) = cx.body.insts.get(at).map(|n| &n.kind)
        else {
            continue;
        };
        let bits = cx.body.insts.get(load).map(|n| n.ty);
        let wide = bits.and_then(|t| cx.layouts.store_size(t));
        if cx.ty_of(*ptr) == Some(inst.ty)
            && wide.is_some()
            && wide == cx.layouts.store_size(inst.ty)
        {
            edit.replace(i, *ptr);
        }
    }
    Ok(())
}

/// Record the uses instruction `inst` (`i`) makes of the objects' addresses (module docs).
fn uses(
    cx: Cx<'_>,
    (i, inst): (InstId, &Inst),
    places: &[Option<Place>],
    objects: &mut [Object],
    m: &mut Meter,
    held: &mut usize,
) -> Result<(), Error> {
    let place = |v: Value| match v {
        Value::Inst(i) => places.get(i.index()).copied().flatten(),
        _ => None,
    };
    let escape = |v: Value, objects: &mut [Object]| {
        if let Some(o) = place(v).and_then(|p| objects.get_mut(p.object as usize)) {
            o.out = true;
        }
    };
    let own = place(Value::Inst(i));
    match &inst.kind {
        // A derivation: its own uses are its object's.
        InstKind::Gep { base, .. } if own.is_some() => {
            if let Some(o) = place(*base).and_then(|p| objects.get_mut(p.object as usize)) {
                push(&mut o.owned, i, m, held)?;
            }
        }
        InstKind::Cast {
            op: CastOp::Bitcast,
            v,
        } if own.is_some() => {
            if let Some(o) = place(*v).and_then(|p| objects.get_mut(p.object as usize)) {
                push(&mut o.owned, i, m, held)?;
            }
        }
        InstKind::Load {
            ptr,
            volatile: false,
            atomic: None,
            ..
        } => {
            if let Some(p) = place(*ptr) {
                if let Some(o) = objects.get_mut(p.object as usize) {
                    match p.at {
                        Some(at) => push(&mut o.loads, (i, at, inst.ty), m, held)?,
                        None => o.out = true,
                    }
                }
            }
        }
        InstKind::Store {
            val,
            ptr,
            volatile: false,
            atomic: None,
            ..
        } => {
            escape(*val, objects);
            if let Some(p) = place(*ptr) {
                let len = cx.ty_of(*val).and_then(|t| cx.layouts.store_size(t));
                if let Some(o) = objects.get_mut(p.object as usize) {
                    match (p.at, len) {
                        (Some(at), Some(len)) => {
                            let w = Write {
                                at,
                                len,
                                store: Some((i, *val)),
                            };
                            push(&mut o.writes, w, m, held)?;
                            push(&mut o.owned, i, m, held)?;
                        }
                        _ => o.out = true,
                    }
                }
            }
        }
        InstKind::Call(c) => match (memory_call(&c.callee), &*c.args) {
            (Some(copies), &[dst, src, len, ..]) => {
                for &v in c.args.iter().skip(2) {
                    escape(v, objects);
                }
                if let Some(p) = place(dst) {
                    if let Some(o) = objects.get_mut(p.object as usize) {
                        match p.at {
                            // A write of a length only the run knows covers every byte from its
                            // start.
                            Some(at) => {
                                let len = int(cx.parts, len)
                                    .unwrap_or_else(|| o.bytes.map_or(0, |b| b.saturating_sub(at)));
                                let w = Write {
                                    at,
                                    len,
                                    store: None,
                                };
                                push(&mut o.writes, w, m, held)?;
                                push(&mut o.owned, i, m, held)?;
                            }
                            None => o.out = true,
                        }
                    }
                }
                if copies {
                    if let Some(o) = place(src).and_then(|p| objects.get_mut(p.object as usize)) {
                        o.copied = true;
                    }
                } else {
                    escape(src, objects);
                }
            }
            _ => inst.kind.for_each_value(|v| escape(v, objects)),
        },
        // Every other use of an address lets it out.
        other => other.for_each_value(|v| escape(v, objects)),
    }
    Ok(())
}

/// Read each load of object `o` that one dominating store wrote as its value, and remove `o`
/// when no read of it is left (module docs). `starts` holds each block's first instruction; the
/// dominator tree is built the first time a store and its load are in different blocks. Says
/// whether `edit` changed.
fn decide(
    cx: Cx<'_>,
    o: &Object,
    starts: &[InstId],
    dom: &mut Option<DomTree<BlockId>>,
    edit: &mut BodyEdit,
    m: &mut Meter,
) -> Result<bool, Error> {
    let (false, Some(bytes)) = (o.out, o.bytes) else {
        return Ok(false);
    };
    let len = usize::try_from(bytes).map_err(|_| past_index())?;
    // The one write covering each byte: `NONE` for none, `MANY` for more than one.
    let mut owner: Vec<u32> = Vec::new();
    m.reserve(&mut owner, len)?;
    owner.resize(len, NONE);
    let r = (|| -> Result<bool, Error> {
        let mut read_left = o.copied;
        for (k, w) in o.writes.iter().enumerate() {
            m.tick(1 + u32::try_from(w.len >> 10).unwrap_or(u32::MAX))?;
            let k = u32::try_from(k).map_err(|_| past_index())?;
            let span =
                w.at.checked_add(w.len)
                    .filter(|&e| e <= bytes)
                    .and_then(|e| owner.get_mut(w.at as usize..e as usize));
            let Some(span) = span else {
                // A write past the object's end: its bytes are not followed.
                return Ok(false);
            };
            for b in span {
                *b = if *b == NONE { k } else { MANY };
            }
        }
        let block_of = |i: InstId| {
            let k = starts.partition_point(|s| s.raw() <= i.raw());
            BlockId::new(u32::try_from(k.saturating_sub(1)).unwrap_or(0))
        };
        let mut changed = false;
        for &(load, at, ty) in &o.loads {
            m.tick(1)?;
            let store = cx.layouts.store_size(ty).and_then(|n| {
                let span = owner.get(at as usize..usize::try_from(at.checked_add(n)?).ok()?)?;
                let &k = span.first()?;
                if k == NONE || k == MANY || span.iter().any(|&x| x != k) {
                    return None;
                }
                let w = o.writes.get(k as usize)?;
                let (store, val) = w.store?;
                let value = (!cx.parts.types.holds_pointer(ty)
                    || matches!(cx.parts.types.get(ty), Some(Type::Ptr { .. })))
                    && !memory_null(cx, val);
                (value && w.at == at && w.len == n && cx.ty_of(val)? == ty).then_some((store, val))
            });
            let Some((store, val)) = store else {
                read_left = true;
                continue;
            };
            let (sb, lb) = (block_of(store), block_of(load));
            let dominates = if sb == lb {
                store.raw() < load.raw()
            } else {
                if dom.is_none() {
                    let cfg = Cfg::build(cx.body, m)?;
                    let built = DomTree::compute(&cfg, m);
                    m.release(cfg.ledger_bytes());
                    *dom = Some(built?);
                }
                dom.as_ref().is_some_and(|d| d.dominates(sb, lb))
            };
            if dominates {
                edit.replace(load, val);
                changed = true;
            } else {
                read_left = true;
            }
        }
        if !read_left {
            for &i in &o.owned {
                edit.delete(i);
            }
            edit.delete(o.inst);
            changed = true;
        }
        Ok(changed)
    })();
    m.release(len * std::mem::size_of::<u32>());
    r
}

/// Whether `v` is the null pointer of a space other than device or constant, which lowering holds
/// only in memory (module docs).
fn memory_null(cx: Cx<'_>, v: Value) -> bool {
    let Value::Const(k) = v else {
        return false;
    };
    let space = match cx.parts.consts.ty(k).and_then(|t| cx.parts.types.get(t)) {
        Some(Type::Ptr { space }) => *space,
        _ => return false,
    };
    !matches!(space, AddrSpace::Device | AddrSpace::Constant)
        && matches!(cx.parts.consts.get(k).map(|c| &c.value), Some(Const::Null))
}

/// Whether `callee` is a plain memory call, and whether it reads its second argument: `memcpy`
/// and `memmove` copy from it, `memset` fills with it. `None` for any other call.
fn memory_call(callee: &Callee) -> Option<bool> {
    match callee {
        Callee::Llvm {
            op:
                LlvmIntrinsic::Memcpy {
                    volatile: false, ..
                }
                | LlvmIntrinsic::Memmove {
                    volatile: false, ..
                },
            ..
        } => Some(true),
        Callee::Llvm {
            op: LlvmIntrinsic::Memset {
                volatile: false, ..
            },
            ..
        } => Some(false),
        _ => None,
    }
}

/// Set the place of instruction `i` and of the derivations it is reached through: a
/// `getelementptr` or bitcast of a placed address is placed in its object, at the base's offset
/// plus its constant indices' (an offset only the run knows when one is not constant).
fn place_of(
    cx: Cx<'_>,
    i: InstId,
    (places, done): (&mut [Option<Place>], &mut [bool]),
    (chain, held): (&mut Vec<InstId>, &mut usize),
    m: &mut Meter,
) -> Result<(), Error> {
    // Walk down to a decided instruction, then decide the chain back up.
    chain.clear();
    let mut at = i;
    loop {
        if done.get(at.index()).copied().unwrap_or(true) {
            break;
        }
        m.tick(1)?;
        push(chain, at, m, held)?;
        let base = match cx.body.insts.get(at).map(|n| &n.kind) {
            Some(InstKind::Gep { base, .. })
            | Some(InstKind::Cast {
                op: CastOp::Bitcast,
                v: base,
            }) => *base,
            _ => break,
        };
        match base {
            Value::Inst(b) => at = b,
            _ => break,
        }
    }
    while let Some(c) = chain.pop() {
        let place = match cx.body.insts.get(c).map(|n| &n.kind) {
            Some(InstKind::Gep {
                src_ty,
                base: Value::Inst(b),
                indices,
                ..
            }) => places.get(b.index()).copied().flatten().map(|p| Place {
                object: p.object,
                at: p.at.and_then(|a| {
                    a.checked_add(gep_offset(cx.parts, cx.layouts, *src_ty, indices)?)
                }),
            }),
            Some(InstKind::Cast {
                op: CastOp::Bitcast,
                v: Value::Inst(b),
            }) => places.get(b.index()).copied().flatten(),
            _ => None,
        };
        if let Some(slot) = places.get_mut(c.index()) {
            *slot = place;
        }
        if let Some(d) = done.get_mut(c.index()) {
            *d = true;
        }
    }
    Ok(())
}

/// An object or byte index past its type: the internal invariant's refusal.
fn past_index() -> Error {
    Error::Internal(InternalError::new(
        InternalKind::Invariant,
        "thread-memory forwarding: an index past its type",
    ))
}

/// Byte width and float-ness of a scalar AIR type supported by intra-block byte forwarding.
fn scalar_info(types: &crate::ir::TypeTable, ty: TypeId) -> Option<(u8, bool)> {
    match types.get(ty)? {
        Type::Int(8) => Some((1, false)),
        Type::Int(16) => Some((2, false)),
        Type::Int(32) => Some((4, false)),
        Type::Int(64) => Some((8, false)),
        Type::Half | Type::BFloat => Some((2, true)),
        Type::Float => Some((4, true)),
        Type::Double => Some((8, true)),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct ByteOrigin {
    store_id: InstId,
    val: Value,
    src_ty: TypeId,
    src_bytes: u8,
    src_float: bool,
    byte_idx: u8,
}

#[derive(Clone, Copy)]
struct ByteRun {
    val: Value,
    src_ty: TypeId,
    src_bytes: u8,
    src_float: bool,
    src_start: u8,
    dst_start: u8,
    len: u8,
}

struct ByteForwardPlan {
    load_ty: TypeId,
    load_bytes: u8,
    load_float: bool,
    runs: Vec<ByteRun>,
}

#[derive(Clone, Copy)]
enum Mapped {
    New(Value),
    OldAlias(InstId),
}

#[derive(Clone, Copy)]
enum SynthOp {
    Old(Value),
    New(Value),
}

/// Intra-block byte-level store-to-load forwarding for non-escaping constant-offset stack
/// allocations (`alloca` <= `MAX_BYTE_FORWARD_BYTES` whose reads and writes all reside in one
/// basic block).
///
/// Eliminates type-punning and multi-store local temporaries (e.g., `store i64 -> load float`,
/// `store i64 + store float -> load i64`, `8x store i8 -> load float`, `2x store float -> load
/// i64`) in exact little-endian bit order, deleting the temporary `alloca` and its stores once
/// all reads are forwarded.
fn byte_forward_round(
    body: &Body,
    parts: &mut ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Option<Body>, Error> {
    if !body
        .insts
        .iter()
        .any(|(_, i)| matches!(i.kind, InstKind::Alloca { .. }))
    {
        return Ok(None);
    }
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    let layout_bytes = parts.types.len() * std::mem::size_of::<Option<Layout>>();

    // Analyze non-escaping allocas and build forwarding plans (immutable borrow of `parts`).
    let analysis = {
        let cx = Cx {
            body,
            parts,
            layouts: &layouts,
            params,
        };
        scoped(m, |m, held| plan_byte_forward(cx, m, held))
    };
    m.release(layout_bytes);
    let Some((plans, dead)) = analysis? else {
        return Ok(None);
    };

    // Rebuild the body, interning any integer types/constants needed for bit extraction/packing.
    rebuild_byte_forward(body, parts, &plans, &dead, m).map(Some)
}

fn plan_byte_forward(
    cx: Cx<'_>,
    m: &mut Meter,
    held: &mut usize,
) -> Result<Option<(BTreeMap<InstId, ByteForwardPlan>, Vec<bool>)>, Error> {
    let Cx {
        body,
        parts,
        layouts,
        ..
    } = cx;
    let n = body.insts.len();
    let mut objects: Vec<Object> = Vec::new();
    let mut places: Vec<Option<Place>> = filled(m, held, n, None)?;
    let mut done: Vec<bool> = filled(m, held, n, false)?;
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        if let InstKind::Alloca { ty, count, .. } = inst.kind {
            let bytes = int(parts, count)
                .and_then(|c| layouts.alloc_size(ty)?.checked_mul(c))
                .filter(|&b| b > 0 && b <= MAX_BYTE_FORWARD_BYTES);
            let object = u32::try_from(objects.len()).map_err(|_| past_index())?;
            push(
                &mut objects,
                Object {
                    inst: i,
                    bytes,
                    out: bytes.is_none(),
                    copied: false,
                    writes: Vec::new(),
                    loads: Vec::new(),
                    owned: Vec::new(),
                },
                m,
                held,
            )?;
            if let Some(slot) = places.get_mut(i.index()) {
                *slot = Some(Place {
                    object,
                    at: Some(0),
                });
            }
            if let Some(d) = done.get_mut(i.index()) {
                *d = true;
            }
        }
    }
    if objects.is_empty() {
        return Ok(None);
    }
    let mut chain: Vec<InstId> = Vec::new();
    for (i, _) in body.insts.iter() {
        m.tick(1)?;
        place_of(cx, i, (&mut places, &mut done), (&mut chain, held), m)?;
    }
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        uses(cx, (i, inst), &places, &mut objects, m, held)?;
    }

    let starts: Vec<InstId> = body.blocks.iter().map(|(_, b)| b.start).collect();
    let block_of = |i: InstId| -> BlockId {
        let k = starts.partition_point(|s| s.raw() <= i.raw());
        BlockId::new(u32::try_from(k.saturating_sub(1)).unwrap_or(0))
    };

    // Select non-escaping objects whose every write and load lives in a single basic block.
    let mut by_block: BTreeMap<BlockId, Vec<usize>> = BTreeMap::new();
    let mut eligible = vec![false; objects.len()];
    for (idx, o) in objects.iter().enumerate() {
        m.tick(1)?;
        if o.out || o.copied || o.bytes.is_none() || o.loads.is_empty() || o.writes.is_empty() {
            continue;
        }
        if o.writes.iter().any(|w| w.store.is_none()) {
            continue;
        }
        let Some(&(first_load, _, _)) = o.loads.first() else {
            continue;
        };
        let first_blk = block_of(first_load);
        let same_loads = o.loads.iter().all(|&(l, _, _)| block_of(l) == first_blk);
        let same_writes = o
            .writes
            .iter()
            .all(|w| w.store.is_some_and(|(s, _)| block_of(s) == first_blk));
        if same_loads && same_writes {
            if let Some(slot) = eligible.get_mut(idx) {
                *slot = true;
            }
            by_block.entry(first_blk).or_default().push(idx);
        }
    }
    if by_block.is_empty() {
        return Ok(None);
    }

    let mut plans: BTreeMap<InstId, ByteForwardPlan> = BTreeMap::new();
    let mut unforwarded = vec![0usize; objects.len()];

    for (blk, objs) in by_block {
        let mut states: BTreeMap<usize, Vec<Option<ByteOrigin>>> = BTreeMap::new();
        for &idx in &objs {
            let sz = objects.get(idx).and_then(|o| o.bytes).unwrap_or(0) as usize;
            states.insert(idx, vec![None; sz]);
        }
        for (i, inst) in body.block_insts(blk) {
            m.tick(1)?;
            match &inst.kind {
                InstKind::Store {
                    val,
                    ptr,
                    volatile: false,
                    atomic: None,
                    ..
                } => {
                    let Value::Inst(p_id) = *ptr else { continue };
                    let Some(Place {
                        object,
                        at: Some(at),
                    }) = places.get(p_id.index()).copied().flatten()
                    else {
                        continue;
                    };
                    let idx = object as usize;
                    let Some(state) = states.get_mut(&idx) else {
                        continue;
                    };
                    let Some(src_ty) = cx.ty_of(*val) else {
                        state.fill(None);
                        continue;
                    };
                    let at_u = at as usize;
                    if let Some((n_bytes, src_float)) = scalar_info(&parts.types, src_ty) {
                        let nb = n_bytes as usize;
                        if let Some(dst) = at_u.checked_add(nb).and_then(|e| state.get_mut(at_u..e))
                        {
                            for (j, cell) in dst.iter_mut().enumerate() {
                                *cell = Some(ByteOrigin {
                                    store_id: i,
                                    val: *val,
                                    src_ty,
                                    src_bytes: n_bytes,
                                    src_float,
                                    byte_idx: j as u8,
                                });
                            }
                            continue;
                        }
                    }
                    // Non-scalar or out-of-range store invalidates covered bytes.
                    let len = layouts
                        .store_size(src_ty)
                        .map_or(state.len(), |s| s as usize);
                    let end = at_u.saturating_add(len).min(state.len());
                    if let Some(dst) = state.get_mut(at_u..end) {
                        dst.fill(None);
                    }
                }
                InstKind::Load {
                    ptr,
                    volatile: false,
                    atomic: None,
                    ..
                } => {
                    let Value::Inst(p_id) = *ptr else { continue };
                    let Some(Place {
                        object,
                        at: Some(at),
                    }) = places.get(p_id.index()).copied().flatten()
                    else {
                        continue;
                    };
                    let idx = object as usize;
                    let Some(state) = states.get(&idx) else {
                        continue;
                    };
                    let at_u = at as usize;
                    let Some((load_bytes, load_float)) = scalar_info(&parts.types, inst.ty) else {
                        if let Some(u) = unforwarded.get_mut(idx) {
                            *u += 1;
                        }
                        continue;
                    };
                    let nb = load_bytes as usize;
                    let Some(slice) = at_u.checked_add(nb).and_then(|end| state.get(at_u..end))
                    else {
                        if let Some(u) = unforwarded.get_mut(idx) {
                            *u += 1;
                        }
                        continue;
                    };
                    if slice.iter().any(Option::is_none) {
                        if let Some(u) = unforwarded.get_mut(idx) {
                            *u += 1;
                        }
                        continue;
                    }
                    // Group contiguous byte runs coming from the same store.
                    let mut runs: Vec<ByteRun> = Vec::with_capacity(nb);
                    let mut prev_store: Option<(InstId, u8)> = None;
                    for (dst_off, b) in slice.iter().flatten().enumerate() {
                        if let Some((ps, pbi)) = prev_store {
                            if ps == b.store_id && b.byte_idx == pbi + 1 {
                                if let Some(last) = runs.last_mut() {
                                    last.len += 1;
                                }
                                prev_store = Some((ps, b.byte_idx));
                                continue;
                            }
                        }
                        runs.push(ByteRun {
                            val: b.val,
                            src_ty: b.src_ty,
                            src_bytes: b.src_bytes,
                            src_float: b.src_float,
                            src_start: b.byte_idx,
                            dst_start: dst_off as u8,
                            len: 1,
                        });
                        prev_store = Some((b.store_id, b.byte_idx));
                    }
                    // Forward byte-level type-puns (`i64 <-> float`, `i8 <-> scalar`, etc.) and
                    // multi-store byte assemblies while leaving plain same-type exact-offset
                    // reloads (already handled for single-store slots by `round`, and intentionally
                    // preserved for multi-store/cell/volatile slots) and single-store integer
                    // sub-slices (`Shape::Part`) untouched.
                    let (same_type_exact, is_type_pun) = match runs.as_slice() {
                        [r] => (
                            r.src_ty == inst.ty && r.src_bytes == load_bytes && r.src_start == 0,
                            r.src_ty != inst.ty && (load_float || r.src_float || r.src_bytes == 1),
                        ),
                        _ => (false, false),
                    };
                    let multi_store = runs.len() > 1;
                    if !same_type_exact && (is_type_pun || multi_store) {
                        plans.insert(
                            i,
                            ByteForwardPlan {
                                load_ty: inst.ty,
                                load_bytes,
                                load_float,
                                runs,
                            },
                        );
                    } else if let Some(u) = unforwarded.get_mut(idx) {
                        *u += 1;
                    }
                }
                _ => {}
            }
        }
    }

    if plans.is_empty() {
        return Ok(None);
    }

    let mut dead = vec![false; n];
    for (idx, o) in objects.iter().enumerate() {
        if eligible.get(idx).copied().unwrap_or(false)
            && unforwarded.get(idx).copied().unwrap_or(1) == 0
        {
            if let Some(slot) = dead.get_mut(o.inst.index()) {
                *slot = true;
            }
            for &owned in &o.owned {
                if let Some(slot) = dead.get_mut(owned.index()) {
                    *slot = true;
                }
            }
        }
    }
    Ok(Some((plans, dead)))
}

fn rebuild_byte_forward(
    body: &Body,
    parts: &mut ModuleParts,
    plans: &BTreeMap<InstId, ByteForwardPlan>,
    dead: &[bool],
    m: &mut Meter,
) -> Result<Body, Error> {
    let i8_ty = parts.types.intern(Type::Int(8), m)?;
    let i16_ty = parts.types.intern(Type::Int(16), m)?;
    let i32_ty = parts.types.intern(Type::Int(32), m)?;
    let i64_ty = parts.types.intern(Type::Int(64), m)?;
    let int_ty_of = |bytes: u8| -> Result<TypeId, Error> {
        match bytes {
            1 => Ok(i8_ty),
            2 => Ok(i16_ty),
            4 => Ok(i32_ty),
            8 => Ok(i64_ty),
            _ => Err(past_index()),
        }
    };

    let mut out = Body::with_capacity(body.insts.len() + plans.len() * 8, body.blocks.len(), m)?;
    let mut map: Vec<Option<Mapped>> = vec![None; body.insts.len()];
    let mut orig_in_out: Vec<InstId> = Vec::with_capacity(body.insts.len());
    // (new_inst_id, is_second_operand, old_inst_id)
    let mut synth_fixups: Vec<(InstId, bool, InstId)> = Vec::new();

    let emit_cast = |out: &mut Body,
                     op: CastOp,
                     src: SynthOp,
                     ty: TypeId,
                     fixups: &mut Vec<(InstId, bool, InstId)>,
                     m: &mut Meter|
     -> Result<SynthOp, Error> {
        let v = match src {
            SynthOp::Old(v) | SynthOp::New(v) => v,
        };
        let id = out.push_inst(
            Inst {
                ty,
                kind: InstKind::Cast { op, v },
            },
            m,
        )?;
        if let SynthOp::Old(Value::Inst(old)) = src {
            fixups.push((id, false, old));
        }
        Ok(SynthOp::New(Value::Inst(id)))
    };

    let emit_bin = |out: &mut Body,
                    op: BinOp,
                    a: SynthOp,
                    b: SynthOp,
                    ty: TypeId,
                    fixups: &mut Vec<(InstId, bool, InstId)>,
                    m: &mut Meter|
     -> Result<SynthOp, Error> {
        let av = match a {
            SynthOp::Old(v) | SynthOp::New(v) => v,
        };
        let bv = match b {
            SynthOp::Old(v) | SynthOp::New(v) => v,
        };
        let id = out.push_inst(
            Inst {
                ty,
                kind: InstKind::BinOp {
                    op,
                    flags: IntFlags::NONE,
                    fmf: FastMath::NONE,
                    a: av,
                    b: bv,
                },
            },
            m,
        )?;
        if let SynthOp::Old(Value::Inst(old)) = a {
            fixups.push((id, false, old));
        }
        if let SynthOp::Old(Value::Inst(old)) = b {
            fixups.push((id, true, old));
        }
        Ok(SynthOp::New(Value::Inst(id)))
    };

    for b in body.blocks.ids() {
        m.tick(1)?;
        let block = *body.blocks.get(b).ok_or_else(past_index)?;
        let start = InstId::new(u32::try_from(out.insts.len()).map_err(|_| past_index())?);
        for (i, inst) in body.block_insts(b) {
            if dead.get(i.index()).copied().unwrap_or(false) {
                continue;
            }
            if let Some(plan) = plans.get(&i) {
                let dst_int_ty = int_ty_of(plan.load_bytes)?;
                let produced: SynthOp = match plan.runs.as_slice() {
                    [r] if r.src_bytes == plan.load_bytes
                        && r.src_start == 0
                        && r.len == plan.load_bytes =>
                    {
                        if r.src_ty == plan.load_ty {
                            SynthOp::Old(r.val)
                        } else {
                            emit_cast(
                                &mut out,
                                CastOp::Bitcast,
                                SynthOp::Old(r.val),
                                plan.load_ty,
                                &mut synth_fixups,
                                m,
                            )?
                        }
                    }
                    _ => {
                        let mut acc: Option<SynthOp> = None;
                        for &r in &plan.runs {
                            let src_int_ty = int_ty_of(r.src_bytes)?;
                            let mut cur = SynthOp::Old(r.val);
                            if r.src_float {
                                cur = emit_cast(
                                    &mut out,
                                    CastOp::Bitcast,
                                    cur,
                                    src_int_ty,
                                    &mut synth_fixups,
                                    m,
                                )?;
                            }
                            if r.src_start > 0 {
                                let shift = Value::Const(parts.consts.intern(
                                    Constant {
                                        ty: src_int_ty,
                                        value: Const::Int(u64::from(r.src_start) * 8),
                                    },
                                    m,
                                )?);
                                cur = emit_bin(
                                    &mut out,
                                    BinOp::LShr,
                                    cur,
                                    SynthOp::New(shift),
                                    src_int_ty,
                                    &mut synth_fixups,
                                    m,
                                )?;
                            }
                            let mask_bits = |len: u8| -> u64 {
                                if len >= 8 {
                                    u64::MAX
                                } else {
                                    (1u64 << (u64::from(len) * 8)) - 1
                                }
                            };
                            if r.src_bytes > plan.load_bytes {
                                cur = emit_cast(
                                    &mut out,
                                    CastOp::Trunc,
                                    cur,
                                    dst_int_ty,
                                    &mut synth_fixups,
                                    m,
                                )?;
                                if r.len < plan.load_bytes {
                                    let mask = Value::Const(parts.consts.intern(
                                        Constant {
                                            ty: dst_int_ty,
                                            value: Const::Int(mask_bits(r.len)),
                                        },
                                        m,
                                    )?);
                                    cur = emit_bin(
                                        &mut out,
                                        BinOp::And,
                                        cur,
                                        SynthOp::New(mask),
                                        dst_int_ty,
                                        &mut synth_fixups,
                                        m,
                                    )?;
                                }
                            } else if r.src_bytes == plan.load_bytes {
                                if r.len < plan.load_bytes {
                                    let mask = Value::Const(parts.consts.intern(
                                        Constant {
                                            ty: dst_int_ty,
                                            value: Const::Int(mask_bits(r.len)),
                                        },
                                        m,
                                    )?);
                                    cur = emit_bin(
                                        &mut out,
                                        BinOp::And,
                                        cur,
                                        SynthOp::New(mask),
                                        dst_int_ty,
                                        &mut synth_fixups,
                                        m,
                                    )?;
                                }
                            } else {
                                // r.src_bytes < plan.load_bytes
                                if r.src_start + r.len < r.src_bytes {
                                    let mask = Value::Const(parts.consts.intern(
                                        Constant {
                                            ty: src_int_ty,
                                            value: Const::Int(mask_bits(r.len)),
                                        },
                                        m,
                                    )?);
                                    cur = emit_bin(
                                        &mut out,
                                        BinOp::And,
                                        cur,
                                        SynthOp::New(mask),
                                        src_int_ty,
                                        &mut synth_fixups,
                                        m,
                                    )?;
                                }
                                cur = emit_cast(
                                    &mut out,
                                    CastOp::ZExt,
                                    cur,
                                    dst_int_ty,
                                    &mut synth_fixups,
                                    m,
                                )?;
                            }
                            if r.dst_start > 0 {
                                let shift = Value::Const(parts.consts.intern(
                                    Constant {
                                        ty: dst_int_ty,
                                        value: Const::Int(u64::from(r.dst_start) * 8),
                                    },
                                    m,
                                )?);
                                cur = emit_bin(
                                    &mut out,
                                    BinOp::Shl,
                                    cur,
                                    SynthOp::New(shift),
                                    dst_int_ty,
                                    &mut synth_fixups,
                                    m,
                                )?;
                            }
                            acc = Some(match acc {
                                None => cur,
                                Some(prev) => emit_bin(
                                    &mut out,
                                    BinOp::Or,
                                    prev,
                                    cur,
                                    dst_int_ty,
                                    &mut synth_fixups,
                                    m,
                                )?,
                            });
                        }
                        let combined = acc.ok_or_else(past_index)?;
                        if plan.load_float {
                            emit_cast(
                                &mut out,
                                CastOp::Bitcast,
                                combined,
                                plan.load_ty,
                                &mut synth_fixups,
                                m,
                            )?
                        } else {
                            combined
                        }
                    }
                };

                *map.get_mut(i.index()).ok_or_else(past_index)? = Some(match produced {
                    SynthOp::New(v) => Mapped::New(v),
                    SynthOp::Old(Value::Inst(old)) => Mapped::OldAlias(old),
                    SynthOp::Old(other) => Mapped::New(other),
                });
                continue;
            }
            let new_id = out.push_inst(inst.clone(), m)?;
            *map.get_mut(i.index()).ok_or_else(past_index)? =
                Some(Mapped::New(Value::Inst(new_id)));
            orig_in_out.push(new_id);
        }
        let end = InstId::new(u32::try_from(out.insts.len()).map_err(|_| past_index())?);
        out.blocks.push(
            Block {
                start,
                end,
                name: block.name,
            },
            m,
        )?;
    }

    let resolve = |mut old: InstId| -> Result<Value, Error> {
        for _ in 0..=body.insts.len() {
            match map.get(old.index()).copied().flatten() {
                Some(Mapped::New(v)) => return Ok(v),
                Some(Mapped::OldAlias(next)) => old = next,
                None => return Err(past_index()),
            }
        }
        Err(past_index())
    };

    for new_id in orig_in_out {
        let inst = out.insts.get_mut(new_id).ok_or_else(past_index)?;
        let mut err = None;
        inst.kind.for_each_value_mut(|v| {
            if err.is_none() {
                if let Value::Inst(old) = *v {
                    match resolve(old) {
                        Ok(mapped) => *v = mapped,
                        Err(e) => err = Some(e),
                    }
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
    }

    for (new_id, is_b, old) in synth_fixups {
        let resolved = resolve(old)?;
        let inst = out.insts.get_mut(new_id).ok_or_else(past_index)?;
        match &mut inst.kind {
            InstKind::Cast { v, .. } => *v = resolved,
            InstKind::BinOp { a, b, .. } => {
                if is_b {
                    *b = resolved;
                } else {
                    *a = resolved;
                }
            }
            _ => return Err(past_index()),
        }
    }

    Ok(out)
}

/// Intra-block exact-offset store-to-load forwarding and intra-block dead-store elimination for
/// non-escaping typed `simdgroup_matrix` fragment-tile `alloca`s (e.g. MLX `BlockMMA` holding
/// `<2 x float|half|bfloat>` arrays).
///
/// Unlike [`round`] (single-store-only across the whole function) and [`byte_forward_round`]
/// (single-block whole-object scalars `<= 128` bytes), this handles multi-block / loop-carried
/// fragment structs cleanly: each basic block forwards same-type exact-offset reads from earlier
/// stores in the same block and deletes stores completely overwritten later in the same block with
/// no intervening unforwarded read.
fn frag_forward_round(
    body: &Body,
    parts: &ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Option<Body>, Error> {
    let has_frag_alloca = body.insts.iter().any(|(_, i)| {
        matches!(
            i.kind,
            InstKind::Alloca { ty, .. } if super::unroll::is_frag_tile_alloca_type(&parts.types, ty, 16).1
        )
    });
    if !has_frag_alloca {
        return Ok(None);
    }
    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    let layout_bytes = parts.types.len() * std::mem::size_of::<Option<Layout>>();
    let cx = Cx {
        body,
        parts,
        layouts: &layouts,
        params,
    };
    let r = scoped(m, |m, held| plan_frag_forward(cx, m, held));
    m.release(layout_bytes);
    r
}

fn plan_frag_forward(cx: Cx<'_>, m: &mut Meter, held: &mut usize) -> Result<Option<Body>, Error> {
    let Cx {
        body,
        parts,
        layouts,
        ..
    } = cx;
    let n = body.insts.len();
    let mut obj_bytes: Vec<u64> = Vec::new();
    let mut escaped: Vec<bool> = Vec::new();
    let mut places: Vec<Option<Place>> = filled(m, held, n, None)?;

    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        if let InstKind::Alloca { ty, count, .. } = inst.kind {
            if !super::unroll::is_frag_tile_alloca_type(&parts.types, ty, 16).1 {
                continue;
            }
            let Some(bytes) = int(parts, count)
                .and_then(|c| layouts.alloc_size(ty)?.checked_mul(c))
                .filter(|&b| b > 0 && b <= MAX_BYTES)
            else {
                continue;
            };
            let object = u32::try_from(obj_bytes.len()).map_err(|_| past_index())?;
            push(&mut obj_bytes, bytes, m, held)?;
            push(&mut escaped, false, m, held)?;
            if let Some(slot) = places.get_mut(i.index()) {
                *slot = Some(Place {
                    object,
                    at: Some(0),
                });
            }
        }
    }
    if obj_bytes.is_empty() {
        return Ok(None);
    }

    // Propagate pointer origins through Gep, Bitcast, Phi, and Select to fixpoint.
    // Pointer Phis / Selects / dynamic Geps stay within the same object with `at: None`; merging
    // different objects or an unknown pointer conservatively marks involved objects escaped.
    let mut prop_changed = true;
    let mut prop_rounds = 0u32;
    while prop_changed && prop_rounds < 16 {
        prop_changed = false;
        prop_rounds += 1;
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            let cur = places.get(i.index()).copied().flatten();
            let place_of_val = |v: Value| match v {
                Value::Inst(j) => places.get(j.index()).copied().flatten(),
                _ => None,
            };
            let next = match &inst.kind {
                InstKind::Gep {
                    src_ty,
                    base,
                    indices,
                    ..
                } => place_of_val(*base).map(|p| Place {
                    object: p.object,
                    at: p.at.and_then(|a| {
                        a.checked_add(gep_offset(parts, layouts, *src_ty, indices)?)
                    }),
                }),
                InstKind::Cast {
                    op: CastOp::Bitcast,
                    v,
                } => place_of_val(*v),
                InstKind::Select { t, f, .. } => match (place_of_val(*t), place_of_val(*f)) {
                    (Some(pt), Some(pf)) if pt.object == pf.object => Some(Place {
                        object: pt.object,
                        at: if pt.at == pf.at { pt.at } else { None },
                    }),
                    (Some(pt), Some(pf)) => {
                        if let Some(e) = escaped.get_mut(pt.object as usize) {
                            *e = true;
                        }
                        if let Some(e) = escaped.get_mut(pf.object as usize) {
                            *e = true;
                        }
                        None
                    }
                    (Some(p), None) | (None, Some(p)) => {
                        if let Some(e) = escaped.get_mut(p.object as usize) {
                            *e = true;
                        }
                        None
                    }
                    (None, None) => None,
                },
                InstKind::Phi { incoming, .. } => {
                    let mut found: Option<u32> = None;
                    let mut conflict = false;
                    let mut has_unknown = false;
                    for &(v, _) in incoming.iter() {
                        if v == Value::Inst(i) {
                            continue;
                        }
                        match place_of_val(v) {
                            Some(p) => match found {
                                None => found = Some(p.object),
                                Some(prev) if prev == p.object => {}
                                Some(_) => conflict = true,
                            },
                            None => has_unknown = true,
                        }
                    }
                    if conflict {
                        for &(v, _) in incoming.iter() {
                            if let Some(p) = place_of_val(v) {
                                if let Some(e) = escaped.get_mut(p.object as usize) {
                                    *e = true;
                                }
                            }
                        }
                        None
                    } else if let Some(obj) = found {
                        if has_unknown {
                            // Only escape on the final round if an incoming stays unknown, or
                            // keep waiting for back-edge propagation on earlier rounds.
                            if prop_rounds >= 8 {
                                if let Some(e) = escaped.get_mut(obj as usize) {
                                    *e = true;
                                }
                            }
                        }
                        Some(Place {
                            object: obj,
                            at: None,
                        })
                    } else {
                        None
                    }
                }
                _ => cur,
            };
            if next != cur {
                if let Some(slot) = places.get_mut(i.index()) {
                    *slot = next;
                }
                prop_changed = true;
            }
        }
    }

    // Check every use of a tracked pointer: allow Gep/Bitcast/Phi/Select/ICmp/Load/Store/mem-call;
    // any other use (storing the pointer as a value, ptrtoint, unknown call) marks the object escaped.
    let place_of_val = |v: Value| match v {
        Value::Inst(j) => places.get(j.index()).copied().flatten(),
        _ => None,
    };
    let mark_escape = |v: Value, escaped: &mut [bool]| {
        if let Some(p) = place_of_val(v) {
            if let Some(e) = escaped.get_mut(p.object as usize) {
                *e = true;
            }
        }
    };
    for (i, inst) in body.insts.iter() {
        m.tick(1)?;
        match &inst.kind {
            InstKind::Alloca { .. }
            | InstKind::Gep { .. }
            | InstKind::Cast {
                op: CastOp::Bitcast,
                ..
            }
            | InstKind::Select { .. }
            | InstKind::ICmp { .. } => {}
            InstKind::Phi { incoming, .. } => {
                if let Some(p) = places.get(i.index()).copied().flatten() {
                    let unknown = incoming
                        .iter()
                        .any(|&(v, _)| v != Value::Inst(i) && place_of_val(v).is_none());
                    if unknown {
                        if let Some(e) = escaped.get_mut(p.object as usize) {
                            *e = true;
                        }
                    }
                }
            }
            InstKind::Load { .. } => {}
            InstKind::Store { val, .. } => mark_escape(*val, &mut escaped),
            InstKind::Call(c) => match (memory_call(&c.callee), &*c.args) {
                (Some(copies), &[_, src, ..]) => {
                    for &v in c.args.iter().skip(2) {
                        mark_escape(v, &mut escaped);
                    }
                    if !copies {
                        mark_escape(src, &mut escaped);
                    }
                }
                _ => inst.kind.for_each_value(|v| mark_escape(v, &mut escaped)),
            },
            other => other.for_each_value(|v| mark_escape(v, &mut escaped)),
        }
    }

    if escaped.iter().all(|&e| e) {
        return Ok(None);
    }

    let overlaps = |a0: u64, l0: u64, a1: u64, l1: u64| -> bool {
        let e0 = a0.saturating_add(l0);
        let e1 = a1.saturating_add(l1);
        a0 < e1 && a1 < e0
    };

    let mut edit = BodyEdit::keep_all(body, m, held)?;
    let mut changed = false;

    for b in body.blocks.ids() {
        m.tick(1)?;
        let mut known: BTreeMap<u32, BTreeMap<(u64, u64), (TypeId, Value)>> = BTreeMap::new();
        let mut last_store: BTreeMap<u32, BTreeMap<(u64, u64), InstId>> = BTreeMap::new();

        for (i, inst) in body.block_insts(b) {
            m.tick(1)?;
            match &inst.kind {
                InstKind::Load {
                    ptr,
                    volatile: false,
                    atomic: None,
                    ..
                } => {
                    let Some(p) = place_of_val(*ptr) else {
                        continue;
                    };
                    if escaped.get(p.object as usize).copied().unwrap_or(true) {
                        continue;
                    }
                    let len = layouts.store_size(inst.ty);
                    if let (Some(at), Some(len)) = (p.at, len) {
                        if let Some(&(val_ty, val)) =
                            known.get(&p.object).and_then(|k| k.get(&(at, len)))
                        {
                            if val_ty == inst.ty {
                                edit.replace(i, val);
                                changed = true;
                                continue;
                            }
                        }
                        if let Some(ls) = last_store.get_mut(&p.object) {
                            ls.retain(|&(sa, sl), _| !overlaps(sa, sl, at, len));
                        }
                    } else {
                        last_store.remove(&p.object);
                    }
                }
                InstKind::Store {
                    val,
                    ptr,
                    volatile: false,
                    atomic: None,
                    ..
                } => {
                    let Some(p) = place_of_val(*ptr) else {
                        continue;
                    };
                    if escaped.get(p.object as usize).copied().unwrap_or(true) {
                        continue;
                    }
                    let val_ty = cx.ty_of(*val);
                    let len = val_ty.and_then(|t| layouts.store_size(t));
                    if let (Some(at), Some(val_ty), Some(len)) = (p.at, val_ty, len) {
                        let ls = last_store.entry(p.object).or_default();
                        if let Some(prev_store) = ls.remove(&(at, len)) {
                            edit.delete(prev_store);
                            changed = true;
                        }
                        ls.retain(|&(sa, sl), _| !overlaps(sa, sl, at, len));
                        ls.insert((at, len), i);

                        let kn = known.entry(p.object).or_default();
                        kn.retain(|&(ka, kl), _| !overlaps(ka, kl, at, len));
                        let ok_val = (!parts.types.holds_pointer(val_ty)
                            || matches!(parts.types.get(val_ty), Some(Type::Ptr { .. })))
                            && !memory_null(cx, *val);
                        if ok_val {
                            kn.insert((at, len), (val_ty, *val));
                        }
                    } else {
                        known.remove(&p.object);
                        last_store.remove(&p.object);
                    }
                }
                InstKind::Load { ptr, .. } | InstKind::Store { ptr, .. } => {
                    if let Some(p) = place_of_val(*ptr) {
                        known.remove(&p.object);
                        last_store.remove(&p.object);
                    }
                }
                InstKind::Call(c) => {
                    for &arg in c.args.iter() {
                        if let Some(p) = place_of_val(arg) {
                            known.remove(&p.object);
                            last_store.remove(&p.object);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if !changed {
        return Ok(None);
    }
    apply(body, &edit, &|c| c, m).map(Some)
}

/// Collapse `<64 x T>` `shufflevector` chains whose high lanes (`2..64`) are provably `undef` or
/// `poison` (e.g. MLX `BaseMMAFrag::mma` packing `<2 x float>` into an uninitialized
/// `simdgroup_matrix` `<64 x float>` via two chained shuffles across loop iterations).
fn fold_undef_high_lanes(
    body: &Body,
    parts: &ModuleParts,
    m: &mut Meter,
) -> Result<Option<Body>, Error> {
    let is_vec64 = |ty: TypeId| {
        matches!(
            parts.types.get(ty),
            Some(Type::Vector { len: 64, .. })
        )
    };
    let has_v64_shuffle = body
        .insts
        .iter()
        .any(|(_, inst)| matches!(inst.kind, InstKind::ShuffleVector { .. }) && is_vec64(inst.ty));
    if !has_v64_shuffle {
        return Ok(None);
    }
    let vec_len_of = |v: Value| -> Option<u32> {
        let ty = match v {
            Value::Inst(id) => body.insts.get(id)?.ty,
            Value::Const(c) => parts.consts.ty(c)?,
            Value::Arg(_) => return None,
        };
        match parts.types.get(ty)? {
            Type::Vector { len, .. } => Some(*len),
            _ => None,
        }
    };

    scoped(m, |m, held| {
        let n = body.insts.len();
        let mut hi_undef = filled(m, held, n, false)?;
        for (i, inst) in body.insts.iter() {
            if is_vec64(inst.ty)
                && matches!(
                    inst.kind,
                    InstKind::Phi { .. } | InstKind::ShuffleVector { .. }
                )
            {
                if let Some(slot) = hi_undef.get_mut(i.index()) {
                    *slot = true;
                }
            }
        }
        let val_hi_undef = |hi: &[bool], v: Value| -> bool {
            match v {
                Value::Const(c) => matches!(
                    parts.consts.get(c).map(|k| &k.value),
                    Some(Const::Undef | Const::Poison)
                ),
                Value::Inst(j) => hi.get(j.index()).copied().unwrap_or(false),
                Value::Arg(_) => false,
            }
        };
        let mut fix_changed = true;
        let mut rounds = 0u32;
        while fix_changed && rounds < 32 {
            fix_changed = false;
            rounds += 1;
            for (i, inst) in body.insts.iter() {
                m.tick(1)?;
                if !hi_undef.get(i.index()).copied().unwrap_or(false) {
                    continue;
                }
                let ok = match &inst.kind {
                    InstKind::Phi { incoming, .. } => {
                        incoming.iter().all(|&(v, _)| val_hi_undef(&hi_undef, v))
                    }
                    InstKind::ShuffleVector { a, b, mask } => {
                        vec_len_of(*a).is_some_and(|a_len| {
                            mask.len() == 64
                                && mask.iter().skip(2).all(|&lane| match lane {
                                    None => true,
                                    Some(src) if src < a_len => {
                                        src >= 2 && val_hi_undef(&hi_undef, *a)
                                    }
                                    Some(src) => (src - a_len) >= 2 && val_hi_undef(&hi_undef, *b),
                                })
                        })
                    }
                    _ => false,
                };
                if !ok {
                    if let Some(slot) = hi_undef.get_mut(i.index()) {
                        *slot = false;
                    }
                    fix_changed = true;
                }
            }
        }
        if fix_changed {
            return Ok(None);
        }

        let mut edit = BodyEdit::keep_all(body, m, held)?;
        let mut changed = false;
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            if !hi_undef.get(i.index()).copied().unwrap_or(false) {
                continue;
            }
            let InstKind::ShuffleVector { a, mask, .. } = &inst.kind else {
                continue;
            };
            if mask.len() == 64
                && mask.first().copied() == Some(Some(0))
                && mask.get(1).copied() == Some(Some(1))
                && vec_len_of(*a) == Some(64)
                && val_hi_undef(&hi_undef, *a)
            {
                // Lanes 0..1 come verbatim from `a[0..1]`, and lanes 2..63 of both `inst` and `a`
                // are provably `undef`/`poison`: collapse the redundant blend to `a`.
                let Value::Inst(aid) = *a else {
                    continue;
                };
                if matches!(
                    body.insts.get(aid).map(|n| &n.kind),
                    Some(InstKind::ShuffleVector { .. })
                ) {
                    edit.replace(i, *a);
                    changed = true;
                }
            }
        }
        if !changed {
            return Ok(None);
        }
        apply(body, &edit, &|c| c, m).map(Some)
    })
}

/// Sink disjoint post-MAC `<64 x T> -> <2 x T>` unpack + fragment-tile `store` pairs past
/// subsequent `simdgroup_matrix_8x8_multiply_accumulate` calls within the same basic block
/// whenever no intervening instruction aliases that `(object, offset, len)` slot or crosses a
/// barrier. This exposes all `2×2` `m1` MAC outputs together before their private-memory spills
/// so `wmma_coalesce` can safely emit `16×16×16` `OpCooperativeMatrixMulAddKHR` quads at the max
/// `m1` position.
fn sink_frag_mac_stores(
    body: &Body,
    parts: &ModuleParts,
    params: &[TypeId],
    m: &mut Meter,
) -> Result<Option<Body>, Error> {
    let is_mac = |inst: &Inst| {
        matches!(
            &inst.kind,
            InstKind::Call(c)
                if matches!(
                    &c.callee,
                    Callee::Air {
                        op: crate::intrinsics::AirIntrinsic::SimdMatrix(
                            crate::intrinsics::SimdMatrix::MultiplyAccumulate8x8 { .. }
                        ),
                        ..
                    }
                )
        )
    };
    let is_barrier = |inst: &Inst| {
        matches!(
            &inst.kind,
            InstKind::Call(c)
                if matches!(
                    &c.callee,
                    Callee::Air {
                        op: crate::intrinsics::AirIntrinsic::Sync(crate::intrinsics::Sync::Barrier { .. }),
                        ..
                    }
                )
        )
    };
    let has_frag_alloca = body.insts.iter().any(|(_, i)| {
        matches!(
            i.kind,
            InstKind::Alloca { ty, .. } if super::unroll::is_frag_tile_alloca_type(&parts.types, ty, 16).1
        )
    });
    if !has_frag_alloca || !body.insts.values().any(is_mac) {
        return Ok(None);
    }

    let layouts = TypeLayouts::new(&parts.data_layout, &parts.types, m)?;
    let layout_bytes = parts.types.len() * std::mem::size_of::<Option<Layout>>();
    let cx = Cx {
        body,
        parts,
        layouts: &layouts,
        params,
    };
    let r = scoped(m, |m, held| {
        let n = body.insts.len();
        let mut obj_bytes: Vec<u64> = Vec::new();
        let mut escaped: Vec<bool> = Vec::new();
        let mut places: Vec<Option<Place>> = filled(m, held, n, None)?;
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            if let InstKind::Alloca { ty, count, .. } = inst.kind {
                if !super::unroll::is_frag_tile_alloca_type(&parts.types, ty, 16).1 {
                    continue;
                }
                let Some(bytes) = int(parts, count)
                    .and_then(|c| layouts.alloc_size(ty)?.checked_mul(c))
                    .filter(|&b| b > 0 && b <= MAX_BYTES)
                else {
                    continue;
                };
                let object = u32::try_from(obj_bytes.len()).map_err(|_| past_index())?;
                push(&mut obj_bytes, bytes, m, held)?;
                push(&mut escaped, false, m, held)?;
                if let Some(slot) = places.get_mut(i.index()) {
                    *slot = Some(Place {
                        object,
                        at: Some(0),
                    });
                }
            }
        }
        if obj_bytes.is_empty() {
            return Ok(None);
        }

        // Propagate pointer places (same rules as `plan_frag_forward`).
        let mut prop_changed = true;
        let mut prop_rounds = 0u32;
        while prop_changed && prop_rounds < 16 {
            prop_changed = false;
            prop_rounds += 1;
            for (i, inst) in body.insts.iter() {
                m.tick(1)?;
                let cur = places.get(i.index()).copied().flatten();
                let place_of_val = |v: Value| match v {
                    Value::Inst(j) => places.get(j.index()).copied().flatten(),
                    _ => None,
                };
                let next = match &inst.kind {
                    InstKind::Gep {
                        src_ty,
                        base,
                        indices,
                        ..
                    } => place_of_val(*base).map(|p| Place {
                        object: p.object,
                        at: p.at.and_then(|a| {
                            a.checked_add(gep_offset(parts, &layouts, *src_ty, indices)?)
                        }),
                    }),
                    InstKind::Cast {
                        op: CastOp::Bitcast,
                        v,
                    } => place_of_val(*v),
                    InstKind::Phi { incoming, .. } => {
                        let mut found: Option<u32> = None;
                        let mut conflict = false;
                        for &(v, _) in incoming.iter() {
                            if v == Value::Inst(i) {
                                continue;
                            }
                            if let Some(p) = place_of_val(v) {
                                match found {
                                    None => found = Some(p.object),
                                    Some(prev) if prev == p.object => {}
                                    Some(_) => conflict = true,
                                }
                            }
                        }
                        if conflict {
                            for &(v, _) in incoming.iter() {
                                if let Some(p) = place_of_val(v) {
                                    if let Some(e) = escaped.get_mut(p.object as usize) {
                                        *e = true;
                                    }
                                }
                            }
                            None
                        } else {
                            found.map(|object| Place { object, at: None })
                        }
                    }
                    _ => cur,
                };
                if next != cur {
                    if let Some(slot) = places.get_mut(i.index()) {
                        *slot = next;
                    }
                    prop_changed = true;
                }
            }
        }

        let place_of_val = |v: Value| match v {
            Value::Inst(j) => places.get(j.index()).copied().flatten(),
            _ => None,
        };
        let mark_escape = |v: Value, escaped: &mut [bool]| {
            if let Some(p) = place_of_val(v) {
                if let Some(e) = escaped.get_mut(p.object as usize) {
                    *e = true;
                }
            }
        };
        let mut use_count = filled(m, held, n, 0u32)?;
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            inst.kind.for_each_value(|v| {
                if let Value::Inst(u) = v {
                    if let Some(c) = use_count.get_mut(u.index()) {
                        *c = c.saturating_add(1);
                    }
                }
            });
            match &inst.kind {
                InstKind::Alloca { .. }
                | InstKind::Gep { .. }
                | InstKind::Cast {
                    op: CastOp::Bitcast,
                    ..
                }
                | InstKind::Select { .. }
                | InstKind::ICmp { .. }
                | InstKind::Load { .. } => {}
                InstKind::Phi { incoming, .. } => {
                    if let Some(p) = places.get(i.index()).copied().flatten() {
                        if incoming
                            .iter()
                            .any(|&(v, _)| v != Value::Inst(i) && place_of_val(v).is_none())
                        {
                            if let Some(e) = escaped.get_mut(p.object as usize) {
                                *e = true;
                            }
                        }
                    }
                }
                InstKind::Store { val, .. } => mark_escape(*val, &mut escaped),
                InstKind::Call(c) => match (memory_call(&c.callee), &*c.args) {
                    (Some(copies), &[_, src, ..]) => {
                        for &v in c.args.iter().skip(2) {
                            mark_escape(v, &mut escaped);
                        }
                        if !copies {
                            mark_escape(src, &mut escaped);
                        }
                    }
                    _ => inst.kind.for_each_value(|v| mark_escape(v, &mut escaped)),
                },
                other => other.for_each_value(|v| mark_escape(v, &mut escaped)),
            }
        }

        let overlaps = |a0: u64, l0: u64, a1: u64, l1: u64| -> bool {
            let e0 = a0.saturating_add(l0);
            let e1 = a1.saturating_add(l1);
            a0 < e1 && a1 < e0
        };

        // Per-block instruction reordering when a MAC's unpack+store can sink past later MACs.
        let mut block_orders: BTreeMap<BlockId, Vec<InstId>> = BTreeMap::new();
        for b in body.blocks.ids() {
            m.tick(1)?;
            let ids: Vec<InstId> = body.block_insts(b).map(|(id, _)| id).collect();
            if ids.len() < 4 {
                continue;
            }
            // Partition block into barrier-free segments (never sink across a barrier).
            let mut seg_end = vec![0usize; ids.len()];
            let mut cur_end = ids.len();
            for pos in (0..ids.len()).rev() {
                if let Some(inst) = ids.get(pos).and_then(|&id| body.insts.get(id)) {
                    if is_barrier(inst) {
                        cur_end = pos;
                    }
                }
                if let Some(slot) = seg_end.get_mut(pos) {
                    *slot = cur_end;
                }
            }
            let mut last_mac_in_seg: BTreeMap<usize, usize> = BTreeMap::new();
            for (pos, &id) in ids.iter().enumerate() {
                if body.insts.get(id).is_some_and(is_mac) {
                    let se = seg_end.get(pos).copied().unwrap_or(ids.len());
                    last_mac_in_seg.insert(se, pos);
                }
            }
            if last_mac_in_seg.is_empty() {
                continue;
            }

            let mut sink_after: BTreeMap<usize, Vec<InstId>> = BTreeMap::new();
            let mut sunk = vec![false; ids.len()];
            for (pos, &id) in ids.iter().enumerate() {
                let Some(inst) = body.insts.get(id) else {
                    continue;
                };
                let InstKind::Store {
                    val: Value::Inst(u_id),
                    ptr,
                    volatile: false,
                    atomic: None,
                    ..
                } = inst.kind
                else {
                    continue;
                };
                let Some(Place {
                    object,
                    at: Some(at),
                }) = place_of_val(ptr)
                else {
                    continue;
                };
                if escaped.get(object as usize).copied().unwrap_or(true) {
                    continue;
                }
                let Some(len) = cx.ty_of(Value::Inst(u_id)).and_then(|t| layouts.store_size(t))
                else {
                    continue;
                };
                // Check `u_id` is a single-use `<64> -> <2>` unpack of a MAC in the same block.
                if use_count.get(u_id.index()).copied().unwrap_or(0) != 1 {
                    continue;
                }
                let Some(u_pos) = ids.iter().position(|&x| x == u_id) else {
                    continue;
                };
                if u_pos >= pos {
                    continue;
                }
                let Some(InstKind::ShuffleVector {
                    a: Value::Inst(mac_id),
                    mask,
                    ..
                }) = body.insts.get(u_id).map(|n| &n.kind)
                else {
                    continue;
                };
                if mask.as_ref() != [Some(0), Some(1)]
                    || !body.insts.get(*mac_id).is_some_and(is_mac)
                {
                    continue;
                }
                let se = seg_end.get(pos).copied().unwrap_or(ids.len());
                let Some(&target_mac_pos) = last_mac_in_seg.get(&se) else {
                    continue;
                };
                if target_mac_pos <= pos {
                    continue;
                }
                // Verify no instruction in `(pos..=target_mac_pos]` reads or writes an aliasing
                // range of `object`.
                let mut safe = true;
                for mid_pos in (pos + 1)..=target_mac_pos {
                    let Some(mid_inst) = ids.get(mid_pos).and_then(|&mid| body.insts.get(mid))
                    else {
                        safe = false;
                        break;
                    };
                    match &mid_inst.kind {
                        InstKind::Load { ptr: mp, .. } => {
                            if let Some(p) = place_of_val(*mp) {
                                if p.object == object {
                                    let ml = layouts.store_size(mid_inst.ty);
                                    if !matches!((p.at, ml), (Some(ma), Some(ml)) if !overlaps(at, len, ma, ml))
                                    {
                                        safe = false;
                                        break;
                                    }
                                }
                            }
                        }
                        InstKind::Store {
                            val: mv, ptr: mp, ..
                        } => {
                            if let Some(p) = place_of_val(*mp) {
                                if p.object == object {
                                    let ml = cx.ty_of(*mv).and_then(|t| layouts.store_size(t));
                                    if !matches!((p.at, ml), (Some(ma), Some(ml)) if !overlaps(at, len, ma, ml))
                                    {
                                        safe = false;
                                        break;
                                    }
                                }
                            }
                        }
                        InstKind::Call(c) => {
                            if c.args
                                .iter()
                                .any(|&a| place_of_val(a).is_some_and(|p| p.object == object))
                            {
                                safe = false;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                if !safe {
                    continue;
                }
                if let Some(s) = sunk.get_mut(u_pos) {
                    *s = true;
                }
                if let Some(s) = sunk.get_mut(pos) {
                    *s = true;
                }
                let entry = sink_after.entry(target_mac_pos).or_default();
                entry.push(u_id);
                entry.push(id);
            }

            if sink_after.is_empty() {
                continue;
            }
            let mut new_order = Vec::with_capacity(ids.len());
            for (pos, &id) in ids.iter().enumerate() {
                if !sunk.get(pos).copied().unwrap_or(false) {
                    new_order.push(id);
                }
                if let Some(extra) = sink_after.get(&pos) {
                    new_order.extend_from_slice(extra);
                }
            }
            block_orders.insert(b, new_order);
        }

        if block_orders.is_empty() {
            return Ok(None);
        }

        // Rebuild the body with the reordered blocks and densely remapped InstIds.
        let mut inst_map = filled(m, held, n, InstId::new(NONE))?;
        let mut next_id = 0u32;
        for b in body.blocks.ids() {
            if let Some(ord) = block_orders.get(&b) {
                for &old_id in ord {
                    if let Some(slot) = inst_map.get_mut(old_id.index()) {
                        *slot = InstId::new(next_id);
                    }
                    next_id += 1;
                }
            } else {
                for (old_id, _) in body.block_insts(b) {
                    if let Some(slot) = inst_map.get_mut(old_id.index()) {
                        *slot = InstId::new(next_id);
                    }
                    next_id += 1;
                }
            }
        }
        let mut out = Body::with_capacity(next_id as usize, body.blocks.len(), m)?;
        for b in body.blocks.ids() {
            m.tick(1)?;
            let block = *body.blocks.get(b).ok_or_else(past_index)?;
            let start = InstId::new(u32::try_from(out.insts.len()).map_err(|_| past_index())?);
            let emit_one = |out: &mut Body, old_id: InstId, m: &mut Meter| -> Result<(), Error> {
                let inst = body.insts.get(old_id).ok_or_else(past_index)?;
                let mut kind = inst.kind.clone();
                kind.for_each_value_mut(|v| {
                    if let Value::Inst(old) = *v {
                        if let Some(&mapped) = inst_map.get(old.index()) {
                            *v = Value::Inst(mapped);
                        }
                    }
                });
                out.push_inst(Inst { ty: inst.ty, kind }, m)?;
                Ok(())
            };
            if let Some(ord) = block_orders.get(&b) {
                for &old_id in ord {
                    emit_one(&mut out, old_id, m)?;
                }
            } else {
                for (old_id, _) in body.block_insts(b) {
                    emit_one(&mut out, old_id, m)?;
                }
            }
            let end = InstId::new(u32::try_from(out.insts.len()).map_err(|_| past_index())?);
            out.blocks.push(
                Block {
                    start,
                    end,
                    name: block.name,
                },
                m,
            )?;
        }
        Ok(Some(out))
    });
    m.release(layout_bytes);
    r
}
