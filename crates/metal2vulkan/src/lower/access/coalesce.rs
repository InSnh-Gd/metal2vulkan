//! Coalescing contiguous scalar `PhysicalStorageBuffer` loads and stores within a basic block.
//!
//! Apple's `metal-clang` frequently scalarizes `float2`/`float3`/`float4`, `uint2`/`uint4`, and
//! `half2`/`half4` buffer accesses into 2-4 consecutive scalar loads or stores at constant byte
//! offsets from a shared pointer (often interleaved with `insertelement`/`extractelement` and
//! pure `getelementptr` instructions). Lowering each scalar independently emits 4x bounds checks,
//! 4x 64-bit address calculations, and 4x scalar `OpLoad`/`OpStore` that NIR/ACO cannot merge
//! into `global_load_b128` / `global_store_b128`.
//!
//! Within a straight-line instruction sequence, this pass coalesces 2-4 contiguous scalar PSB
//! accesses of the same single-target non-volatile non-device-coherent slot into one vectorized
//! PSB access. For checked slots, a single end-of-vector bounds check guards a vectorized fast
//! path (`OpLoad`/`OpStore %vN* Aligned 4`) while an `else` slow path runs the exact per-lane
//! checked scalar accesses so partial out-of-bounds boundaries preserve bit-exact Metal semantics
//! (in-bounds prefix lanes still read real memory / still write; OOB lanes read 0 / drop writes).

use std::collections::BTreeMap;

use crate::air::ir::{InstId, ValueId};
use crate::lower::arith::{narrow, ops as arith_ops, FloatFmt, Form, Held};
use crate::lower::emit::EmitCx;
use crate::lower::select::Plan;
use crate::lower::strategy::Strategy;
use crate::memory::leaf::{self, k32, u32_op, Coherence, Leaf, Path, WordOps};
use crate::pipeline::sym::PushField;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, Type as SType};

use super::emit::{fat_part, load_one, prepare, store_one, Mem};
use super::{pointer, psb, Access, AccessStrategy, PtrOp, SlotLowering, Target};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ElemKind {
    /// 32-bit `float` or `i32`/`u32` scalar (`bytes == 4`, `Path::Aligned`); allows 2, 3, or 4 lanes.
    Native32(Held),
    /// 16-bit `half` scalar (`bytes == 2`, lane 0 `Path::Aligned`); allows 2 or 4 lanes.
    Half,
}

/// A coalesced group of 2-4 contiguous scalar PSB loads emitted at the first load's position.
#[derive(Clone, Debug)]
pub(crate) struct LoadGroup {
    pub(crate) access0: Access,
    /// `ValueId`s of the coalesced load instructions, in ascending offset order (`lanes[0]` is head).
    pub(crate) lanes: Vec<ValueId>,
    elem_bytes: u32,
    is_half: bool,
}

/// A coalesced group of 2-4 contiguous scalar PSB stores emitted at the last store's position.
#[derive(Clone, Debug)]
pub(crate) struct StoreGroup {
    pub(crate) access0: Access,
    /// Stored value `ValueId` for each lane, in ascending offset order.
    pub(crate) vals: Vec<ValueId>,
    elem_bytes: u32,
    is_half: bool,
}

/// Per-instruction action produced by [`plan_seq`].
#[derive(Clone, Debug)]
pub(crate) enum Action {
    /// Emit the coalesced load here, defining `lanes[0]` and stashing `lanes[1..]`.
    LoadHead(LoadGroup),
    /// Define this load from the value already produced by its [`Action::LoadHead`].
    LoadSkip,
    /// Capture operands for a deferred store lane (`lane < last`) without emitting yet.
    StoreDefer {
        group_id: usize,
        lane: usize,
        ptr0: ValueId,
        val: ValueId,
    },
    /// Capture the final lane's value and emit the coalesced store here.
    StoreCommit {
        group_id: usize,
        lane: usize,
        group: StoreGroup,
    },
}

/// Coalescing plan for one straight-line instruction sequence.
#[derive(Default)]
pub(crate) struct SeqPlan {
    actions: BTreeMap<usize, Action>,
}

impl SeqPlan {
    pub(crate) fn action(&self, idx: usize) -> Option<&Action> {
        self.actions.get(&idx)
    }
}

/// Trace a static fat pointer back through pure constant-offset GEPs and Copies.
fn ptr_root_offset(plan: &Plan, mut ptr: ValueId) -> (ValueId, u32) {
    let mut off = 0u32;
    for _ in 0..16 {
        match plan.strategy(ptr) {
            Some(Strategy::Access(AccessStrategy::Pointer(PtrOp::Copy { of }))) => {
                ptr = *of;
            }
            Some(Strategy::Access(AccessStrategy::Pointer(PtrOp::Gep(g))))
                if g.terms.is_empty() =>
            {
                off = off.wrapping_add(g.konst);
                ptr = g.base;
            }
            _ => break,
        }
    }
    (ptr, off)
}

fn has_fragment_hook(plan: &Plan, id: InstId) -> bool {
    plan.families.fragment.guarded.contains(&id) || plan.families.fragment.quad_exits.contains(&id)
}

fn eligible_access(
    plan: &Plan,
    id: InstId,
    a: &Access,
    is_first: bool,
) -> Option<(ElemKind, Target)> {
    if has_fragment_hook(plan, id) {
        return None;
    }
    if a.volatile || a.blob || a.targets.len() != 1 || a.coherence == Some(Coherence::Device) {
        return None;
    }
    let target = *a.targets.first()?;
    if !matches!(
        plan.families
            .access
            .slots
            .get(target.slot)
            .copied()
            .flatten(),
        Some(SlotLowering::Psb { .. })
    ) {
        return None;
    }
    if a.leaf.form.lanes != 1 {
        return None;
    }
    let kind = match (a.leaf.form.held, a.leaf.bytes, a.leaf.path) {
        (
            h @ (Held::Float(FloatFmt::F32)
            | Held::Int {
                bits: 32,
                container: 32,
            }),
            4,
            Path::Aligned,
        ) => ElemKind::Native32(h),
        (Held::Float(FloatFmt::Half), 2, Path::Aligned) => ElemKind::Half,
        (Held::Float(FloatFmt::Half), 2, Path::OneWord) if !is_first => ElemKind::Half,
        _ => return None,
    };
    Some((kind, target))
}

/// Plan contiguous scalar PSB load/store coalescing over a straight-line sequence `seq`.
pub(crate) fn plan_seq(plan: &Plan, seq: &[(InstId, ValueId)]) -> SeqPlan {
    let mut out = SeqPlan::default();
    if seq.len() < 2 {
        return out;
    }
    let mut claimed = vec![false; seq.len()];
    let mut next_store_group = 0usize;

    for (i, &(id0, v0)) in seq.iter().enumerate() {
        if claimed.get(i).copied().unwrap_or(false) {
            continue;
        }
        match plan.strategy(v0) {
            Some(Strategy::Access(AccessStrategy::Load(a0))) => {
                let Some((kind0, target0)) = eligible_access(plan, id0, a0, true) else {
                    continue;
                };
                let (root0, off0) = ptr_root_offset(plan, a0.ptr);
                let stride = a0.leaf.bytes;
                let mut idxs = vec![i];

                for (j, &(idj, vj)) in seq.iter().enumerate().skip(i + 1) {
                    if idxs.len() == 4 {
                        break;
                    }
                    if has_fragment_hook(plan, idj) {
                        break;
                    }
                    match plan.strategy(vj) {
                        Some(Strategy::Access(AccessStrategy::Load(ak))) => {
                            if ak.volatile || ak.coherence == Some(Coherence::Device) {
                                break;
                            }
                            if claimed.get(j).copied().unwrap_or(false) {
                                continue;
                            }
                            if eligible_access(plan, idj, ak, false) == Some((kind0, target0))
                                && ak.coherence == a0.coherence
                                && ak.null == a0.null
                            {
                                let (rootk, offk) = ptr_root_offset(plan, ak.ptr);
                                let want = (idxs.len() as u32) * stride;
                                if rootk == root0 && offk.wrapping_sub(off0) == want {
                                    idxs.push(j);
                                }
                            }
                        }
                        Some(Strategy::Arith(_))
                        | Some(Strategy::Access(AccessStrategy::Pointer(_))) => {}
                        _ => break,
                    }
                }

                if kind0 == ElemKind::Half && idxs.len() == 3 {
                    idxs.truncate(2);
                }
                if let [first, rest @ ..] = idxs.as_slice() {
                    if !rest.is_empty() {
                        let lanes: Vec<ValueId> = idxs
                            .iter()
                            .filter_map(|&k| seq.get(k).map(|s| s.1))
                            .collect();
                        for &k in &idxs {
                            if let Some(slot) = claimed.get_mut(k) {
                                *slot = true;
                            }
                        }
                        out.actions.insert(
                            *first,
                            Action::LoadHead(LoadGroup {
                                access0: a0.clone(),
                                lanes,
                                elem_bytes: stride,
                                is_half: kind0 == ElemKind::Half,
                            }),
                        );
                        for &k in rest {
                            out.actions.insert(k, Action::LoadSkip);
                        }
                    }
                }
            }
            Some(Strategy::Access(AccessStrategy::Store(a0))) => {
                let Some((kind0, target0)) = eligible_access(plan, id0, a0, true) else {
                    continue;
                };
                let Some(val0) = a0.value else {
                    continue;
                };
                let (root0, off0) = ptr_root_offset(plan, a0.ptr);
                let stride = a0.leaf.bytes;
                let mut idxs = vec![i];
                let mut vals = vec![val0];

                for (j, &(idj, vj)) in seq.iter().enumerate().skip(i + 1) {
                    if idxs.len() == 4 {
                        break;
                    }
                    if claimed.get(j).copied().unwrap_or(false) {
                        break;
                    }
                    if has_fragment_hook(plan, idj) {
                        break;
                    }
                    match plan.strategy(vj) {
                        Some(Strategy::Access(AccessStrategy::Store(ak))) => {
                            let Some(valk) = ak.value else {
                                break;
                            };
                            if eligible_access(plan, idj, ak, false) == Some((kind0, target0))
                                && ak.coherence == a0.coherence
                                && ak.null == a0.null
                            {
                                let (rootk, offk) = ptr_root_offset(plan, ak.ptr);
                                let want = (idxs.len() as u32) * stride;
                                if rootk == root0 && offk.wrapping_sub(off0) == want {
                                    idxs.push(j);
                                    vals.push(valk);
                                    continue;
                                }
                            }
                            break;
                        }
                        Some(Strategy::Arith(_))
                        | Some(Strategy::Access(AccessStrategy::Pointer(_))) => {}
                        _ => break,
                    }
                }

                if kind0 == ElemKind::Half && idxs.len() == 3 {
                    idxs.truncate(2);
                    vals.truncate(2);
                }
                if let [prefix @ .., last_idx] = idxs.as_slice() {
                    if !prefix.is_empty() {
                        let group_id = next_store_group;
                        next_store_group += 1;
                        for &k in &idxs {
                            if let Some(slot) = claimed.get_mut(k) {
                                *slot = true;
                            }
                        }
                        for (lane, (&idx, &val)) in prefix.iter().zip(&vals).enumerate() {
                            out.actions.insert(
                                idx,
                                Action::StoreDefer {
                                    group_id,
                                    lane,
                                    ptr0: a0.ptr,
                                    val,
                                },
                            );
                        }
                        out.actions.insert(
                            *last_idx,
                            Action::StoreCommit {
                                group_id,
                                lane: prefix.len(),
                                group: StoreGroup {
                                    access0: a0.clone(),
                                    vals,
                                    elem_bytes: stride,
                                    is_half: kind0 == ElemKind::Half,
                                },
                            },
                        );
                    }
                }
            }
            _ => {}
        }
    }

    out
}

fn access_word_ops(cx: &EmitCx<'_>, a: &Access) -> WordOps {
    WordOps {
        coherence: a
            .coherence
            .unwrap_or_else(|| crate::lower::sync::memory_model::coherence(cx.plan)),
        volatile: a.volatile,
    }
}

/// Prepare an unchecked PSB memory for `target` at offset `m` (`total_bytes` total).
fn prepare_psb_unchecked(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    target: Target,
    m: SValue,
    total_bytes: u32,
    ops: WordOps,
) -> BResult<(psb::PsbMem, SValue)> {
    let Some(choice) = cx.plan.slots.get(target.slot).copied().flatten() else {
        return Err(cx.fail("coalesced access names an unplanned slot"));
    };
    let Some(SlotLowering::Psb { start }) = cx
        .plan
        .families
        .access
        .slots
        .get(target.slot)
        .copied()
        .flatten()
    else {
        return Err(cx.fail("coalesced access target is not PSB"));
    };
    let a = if cx.plan.families.access.identity {
        match cx.plan.families.access.aligned.get(&target.slot).copied() {
            Some(held) => {
                let base = pointer::biased_slot_address(cx, fb, choice.slot)?;
                psb::prepare_direct(base, m, held)
            }
            None => {
                let address = pointer::slot_address(cx, fb, choice.slot)?;
                psb::prepare_at(fb, address, m)?
            }
        }
    } else {
        let table = cx.push_field(fb, PushField::RootTableAddress)?;
        psb::prepare(fb, table, target.root, m, start, total_bytes, false)?
    };
    let units = cx.plan.families.access.psb_units;
    let read_only = cx.plan.families.access.unwritten.contains(&target.slot);
    Ok((
        a.mem.with(ops).with_units(units).read_only(read_only),
        a.off,
    ))
}

fn load_vec_lanes(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    mem: psb::PsbMem,
    off: SValue,
    scalar_leaf: Leaf,
    count: usize,
    is_half: bool,
) -> BResult<Vec<SValue>> {
    let mut mem = Mem::Psb(mem);
    if !is_half {
        let vec_leaf = Leaf {
            form: Form {
                lanes: count as u8,
                ..scalar_leaf.form
            },
            bytes: 4 * count as u32,
            path: Path::Aligned,
        };
        let v = leaf::load(fb, &mut mem, &vec_leaf, off)?;
        let mut out = Vec::with_capacity(count);
        for k in 0..count as u32 {
            out.push(fb.composite_extract(v, &[k])?);
        }
        return Ok(out);
    }
    let word_count = count / 2;
    let word_leaf = Leaf {
        form: Form {
            held: Held::Int {
                bits: 32,
                container: 32,
            },
            lanes: word_count as u8,
        },
        bytes: 4 * word_count as u32,
        path: Path::Aligned,
    };
    let raw = leaf::load(fb, &mut mem, &word_leaf, off)?;
    let words: Vec<SValue> = if word_count == 1 {
        vec![raw]
    } else {
        vec![
            fb.composite_extract(raw, &[0])?,
            fb.composite_extract(raw, &[1])?,
        ]
    };
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let wi = k / 2;
        let Some(tail) = words.get(wi..) else {
            return Err(cx.fail("coalesced half load word index out of range"));
        };
        let Some(&w) = tail.first() else {
            return Err(cx.fail("coalesced half load word missing"));
        };
        let half_in_word = (k % 2) as u32;
        let h = if half_in_word == 0 {
            w
        } else {
            let s = k32(fb, 16)?;
            u32_op(fb, BinOp::ShiftRightLogical, w, s)?
        };
        out.push(narrow::from_word_halves(
            fb,
            scalar_leaf.form,
            tail,
            half_in_word,
            h,
        )?);
    }
    Ok(out)
}

fn store_vec_lanes(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    mem: psb::PsbMem,
    off: SValue,
    scalar_leaf: Leaf,
    vals: &[SValue],
    is_half: bool,
) -> BResult<()> {
    let mut mem = Mem::Psb(mem);
    if !is_half {
        let vec_leaf = Leaf {
            form: Form {
                lanes: vals.len() as u8,
                ..scalar_leaf.form
            },
            bytes: 4 * vals.len() as u32,
            path: Path::Aligned,
        };
        let vec_ty = arith_ops::ty(fb, vec_leaf.form)?;
        let vec_val = fb.composite_construct(vec_ty, vals)?;
        leaf::store(fb, &mut mem, &vec_leaf, off, vec_val)?;
        return Ok(());
    }
    let word_count = vals.len() / 2;
    let mask16 = k32(fb, 0xFFFF)?;
    let sh16 = k32(fb, 16)?;
    let mut packed = Vec::with_capacity(word_count);
    for &[v0, v1] in vals.as_chunks::<2>().0 {
        let lo_words = leaf::words_of(fb, &scalar_leaf, v0)?;
        let Some(&lo) = lo_words.first() else {
            return Err(cx.fail("coalesced half store produced no low word"));
        };
        let lo = u32_op(fb, BinOp::BitwiseAnd, lo, mask16)?;
        let hi_words = leaf::words_of(fb, &scalar_leaf, v1)?;
        let Some(&hi) = hi_words.first() else {
            return Err(cx.fail("coalesced half store produced no high word"));
        };
        let hi = u32_op(fb, BinOp::ShiftLeftLogical, hi, sh16)?;
        packed.push(u32_op(fb, BinOp::BitwiseOr, lo, hi)?);
    }
    let raw = match packed.as_slice() {
        [single] => *single,
        _ => {
            let u32_ = fb.module().ty(SType::Int {
                width: 32,
                signed: false,
            })?;
            let uvec2 = fb.module().ty(SType::Vector { elem: u32_, len: 2 })?;
            fb.composite_construct(uvec2, &packed)?
        }
    };
    let word_leaf = Leaf {
        form: Form {
            held: Held::Int {
                bits: 32,
                container: 32,
            },
            lanes: word_count as u8,
        },
        bytes: 4 * word_count as u32,
        path: Path::Aligned,
    };
    leaf::store(fb, &mut mem, &word_leaf, off, raw)?;
    Ok(())
}

fn lane_offset(fb: &mut FunctionBuilder<'_>, m0: SValue, byte_delta: u32) -> BResult<SValue> {
    if byte_delta == 0 {
        return Ok(m0);
    }
    let d = k32(fb, byte_delta)?;
    u32_op(fb, BinOp::IAdd, m0, d)
}

fn lane_leaf(scalar_leaf: Leaf, is_half: bool, k: usize) -> Leaf {
    if is_half && (k % 2 == 1) {
        Leaf {
            path: Path::OneWord,
            ..scalar_leaf
        }
    } else {
        scalar_leaf
    }
}

/// Pre-hoist invariants used inside fast/slow arms so they dominate the `if_` merge.
fn prehoist_slot_invariants(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    target: Target,
    elem_bytes: u32,
    is_load: bool,
) -> BResult<()> {
    let Some(choice) = cx.plan.slots.get(target.slot).copied().flatten() else {
        return Err(cx.fail("coalesced access names an unplanned slot"));
    };
    if cx.plan.families.access.identity {
        match cx.plan.families.access.aligned.get(&target.slot).copied() {
            Some(_) => {
                pointer::biased_slot_address(cx, fb, choice.slot)?;
            }
            None => {
                pointer::slot_address(cx, fb, choice.slot)?;
            }
        }
        if cx.plan.families.access.variable.contains(&choice.slot) {
            cx.slot_limit(fb, choice.slot, elem_bytes)?;
            if is_load {
                cx.push_field(fb, PushField::ZeroAddress)?;
            }
        }
    } else {
        cx.push_field(fb, PushField::RootTableAddress)?;
    }
    Ok(())
}

/// Emit a coalesced PSB load group, returning one `SValue` per lane.
pub(crate) fn emit_load(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    group: &LoadGroup,
) -> BResult<Vec<SValue>> {
    let Some(&target) = group.access0.targets.first() else {
        return Err(cx.fail("coalesced load has no target"));
    };
    let Some(choice) = cx.plan.slots.get(target.slot).copied().flatten() else {
        return Err(cx.fail("coalesced load names an unplanned slot"));
    };
    let count = group.lanes.len();
    let total_bytes = (count as u32) * group.elem_bytes;
    let ops = access_word_ops(cx, &group.access0);
    let scalar_leaf = group.access0.leaf;
    let p0 = cx.operand(fb, group.access0.ptr)?;
    let m0 = fat_part(fb, p0, 1)?;
    let known = leaf::known(fb, m0)?;

    // Degenerate signed-32 wrap on a constant offset: fall back to scalar loads.
    if let Some(c) = known {
        if (c as i32).checked_add((total_bytes - 1) as i32).is_none() {
            let mut out = Vec::with_capacity(count);
            for k in 0..count {
                let mk = lane_offset(fb, m0, (k as u32) * group.elem_bytes)?;
                let mut prep = prepare(cx, fb, &target, mk, (group.elem_bytes, true))?;
                prep.mem = prep.mem.with(ops);
                let lf = lane_leaf(scalar_leaf, group.is_half, k);
                out.push(load_one(fb, &lf, prep)?);
            }
            return Ok(out);
        }
    }

    let checked = if cx.plan.families.access.identity {
        cx.plan.families.access.variable.contains(&choice.slot) && known.is_none()
    } else {
        cx.plan.families.access.psb_contained
    };

    if !checked {
        let (mem, off) = prepare_psb_unchecked(cx, fb, target, m0, total_bytes, ops)?;
        return load_vec_lanes(cx, fb, mem, off, scalar_leaf, count, group.is_half);
    }

    prehoist_slot_invariants(cx, fb, target, group.elem_bytes, true)?;
    let inb_all = if cx.plan.families.access.identity {
        let limit_all = cx.slot_limit(fb, choice.slot, total_bytes)?;
        psb::in_buffer(fb, m0, limit_all)?
    } else {
        let Some(SlotLowering::Psb { start }) = cx
            .plan
            .families
            .access
            .slots
            .get(target.slot)
            .copied()
            .flatten()
        else {
            return Err(cx.fail("coalesced load target is not PSB"));
        };
        let table = cx.push_field(fb, PushField::RootTableAddress)?;
        let prep_all = psb::prepare(fb, table, target.root, m0, start, total_bytes, true)?;
        let Some(inb) = prep_all.inb else {
            return Err(cx.fail("contained PSB prepare produced no bounds check"));
        };
        inb
    };

    let elem_bytes = group.elem_bytes;
    let is_half = group.is_half;
    let mark = cx.mark();

    let fast: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
        let (mem, off) = prepare_psb_unchecked(cx, fb, target, m0, total_bytes, ops)?;
        let lanes = load_vec_lanes(cx, fb, mem, off, scalar_leaf, count, is_half)?;
        if !is_half {
            return Ok(ArmEnd::FallThrough(lanes));
        }
        let mut carried = Vec::with_capacity(count * 2);
        for v in lanes {
            carried.extend(leaf::carried(fb, &scalar_leaf, Some(v))?);
        }
        Ok(ArmEnd::FallThrough(carried))
    });

    let slow: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
        let mut out = Vec::with_capacity(if is_half { count * 2 } else { count });
        for k in 0..count {
            let mk = lane_offset(fb, m0, (k as u32) * elem_bytes)?;
            let mut prep = prepare(cx, fb, &target, mk, (elem_bytes, true))?;
            prep.mem = prep.mem.with(ops);
            let lf = lane_leaf(scalar_leaf, is_half, k);
            let v = load_one(fb, &lf, prep)?;
            if is_half {
                out.extend(leaf::carried(fb, &lf, Some(v))?);
            } else {
                out.push(v);
            }
        }
        Ok(ArmEnd::FallThrough(out))
    });

    let merged = fb.if_(cx, inb_all, fast, Some(slow))?;
    cx.unwind(mark);
    cx.on_spine(fb);

    if !is_half {
        return Ok(merged.0);
    }
    let mut out = Vec::with_capacity(count);
    for pair in merged.0.as_chunks::<2>().0 {
        out.push(leaf::merged(fb, &scalar_leaf, pair)?);
    }
    Ok(out)
}

/// Emit a coalesced PSB store group at `ptr0_sv` with lane values `vals`.
pub(crate) fn emit_store(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    group: &StoreGroup,
    ptr0_sv: SValue,
    vals: &[SValue],
) -> BResult<()> {
    let Some(&target) = group.access0.targets.first() else {
        return Err(cx.fail("coalesced store has no target"));
    };
    let Some(choice) = cx.plan.slots.get(target.slot).copied().flatten() else {
        return Err(cx.fail("coalesced store names an unplanned slot"));
    };
    let count = vals.len();
    let total_bytes = (count as u32) * group.elem_bytes;
    let ops = access_word_ops(cx, &group.access0);
    let scalar_leaf = group.access0.leaf;
    let m0 = fat_part(fb, ptr0_sv, 1)?;
    let known = leaf::known(fb, m0)?;

    if let Some(c) = known {
        if (c as i32).checked_add((total_bytes - 1) as i32).is_none() {
            for (k, &v) in vals.iter().enumerate() {
                let mk = lane_offset(fb, m0, (k as u32) * group.elem_bytes)?;
                let mut prep = prepare(cx, fb, &target, mk, (group.elem_bytes, false))?;
                prep.mem = prep.mem.with(ops);
                let lf = lane_leaf(scalar_leaf, group.is_half, k);
                if store_one(fb, &lf, prep, v)? {
                    cx.merged.insert(target.slot);
                }
            }
            return Ok(());
        }
    }

    let checked = if cx.plan.families.access.identity {
        cx.plan.families.access.variable.contains(&choice.slot) && known.is_none()
    } else {
        cx.plan.families.access.psb_contained
    };

    if !checked {
        let (mem, off) = prepare_psb_unchecked(cx, fb, target, m0, total_bytes, ops)?;
        return store_vec_lanes(cx, fb, mem, off, scalar_leaf, vals, group.is_half);
    }

    prehoist_slot_invariants(cx, fb, target, group.elem_bytes, false)?;
    let inb_all = if cx.plan.families.access.identity {
        let limit_all = cx.slot_limit(fb, choice.slot, total_bytes)?;
        psb::in_buffer(fb, m0, limit_all)?
    } else {
        let Some(SlotLowering::Psb { start }) = cx
            .plan
            .families
            .access
            .slots
            .get(target.slot)
            .copied()
            .flatten()
        else {
            return Err(cx.fail("coalesced store target is not PSB"));
        };
        let table = cx.push_field(fb, PushField::RootTableAddress)?;
        let prep_all = psb::prepare(fb, table, target.root, m0, start, total_bytes, true)?;
        let Some(inb) = prep_all.inb else {
            return Err(cx.fail("contained PSB prepare produced no bounds check"));
        };
        inb
    };

    let elem_bytes = group.elem_bytes;
    let is_half = group.is_half;
    let vals_fast = vals.to_vec();
    let vals_slow = vals.to_vec();
    let mark = cx.mark();

    let fast: ArmFn<'_, (&mut EmitCx<'_>, bool)> = Box::new(move |fb, (cx, _)| {
        let (mem, off) = prepare_psb_unchecked(cx, fb, target, m0, total_bytes, ops)?;
        store_vec_lanes(cx, fb, mem, off, scalar_leaf, &vals_fast, is_half)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });

    let slow: ArmFn<'_, (&mut EmitCx<'_>, bool)> = Box::new(move |fb, (cx, merged)| {
        for (k, &v) in vals_slow.iter().enumerate() {
            let mk = lane_offset(fb, m0, (k as u32) * elem_bytes)?;
            let mut prep = prepare(cx, fb, &target, mk, (elem_bytes, false))?;
            prep.mem = prep.mem.with(ops);
            let lf = lane_leaf(scalar_leaf, is_half, k);
            if store_one(fb, &lf, prep, v)? {
                *merged = true;
            }
        }
        Ok(ArmEnd::FallThrough(Vec::new()))
    });

    let mut state: (&mut EmitCx<'_>, bool) = (cx, false);
    fb.if_(&mut state, inb_all, fast, Some(slow))?;
    let (cx, merged) = state;
    cx.unwind(mark);
    cx.on_spine(fb);
    if merged {
        cx.merged.insert(target.slot);
    }
    Ok(())
}
