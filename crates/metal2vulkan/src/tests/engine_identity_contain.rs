//! Containment under the identity domains (`lower::access::emit`'s `prepare`).
//!
//! - A kernel (`contain`, generated) that loads `data[t + k]`, stores it to `out[t + k]` and adds 1
//!   to `out[t]` atomically, `k` the word at offset 0 of a `constant` buffer, compiles on every
//!   committed profile `Device::from_queries` derives under the identity domains with
//!   `SlotBounds` for its two device slots, none for the `constant` slot read at a constant
//!   offset, and one `ZeroAddress`. In its module every device-address load at a run-time offset
//!   reads through an address selected in the shader (one select, toward the zero range), the
//!   constant-offset load through an address no select makes, and every device-address store and
//!   atomic sits in the true arm of a conditional branch. Each checked slot's limit for 4-byte
//!   accesses is made once, in its function's first block, and the three checked accesses
//!   compare under the two limits.
//! - On the CPU interpreter, with each slot's pushed bounds (the bytes before its bind offset and
//!   its buffer's length): in bounds it moves the program's words; past `data`'s length its loads
//!   read zero; past `out`'s pushed length (shorter than the buffer the interpreter holds) its
//!   stores land nowhere; a slot pushed shorter than one access and a nil slot (0 and 0) read
//!   zero; before the bind offsets, inside both buffers, it moves the buffers' words there, and
//!   before the buffers' starts it reads zero and stores nothing; the zero range stays zeros. No
//!   access traps.
//!
//! `llvm-as` assembles the kernel; without it the tests skip visibly.

use std::collections::{BTreeMap, BTreeSet};

use super::engine_word_phases::{identity_profiles, slot_word};
use crate::lower::dispatch::region_bytes;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, SlotClass, SlotRef, Stage};
use crate::pipeline::testing::{
    compile_kept, link_and_validate, llvm_assemble, llvm_assemble_text, AssembleError,
};
use crate::spirv::interp::{run, Buffer, Config, Resources};

/// Threads of the dispatch, one threadgroup.
const THREADS: u32 = 4;
/// The slots' addresses: `data`, `out`, `k`, and the zero range.
const DATA: u64 = 0x1_0000_0000;
const OUT: u64 = 0x2_0000_1000;
const K: u64 = 0x3_0000_2000;
const ZERO: u64 = 0x7_0000_0000;
/// Where a nil slot's `data` lies: the runtime's nil buffer.
const NIL: u64 = 0x5_0000_0000;
/// Words of `data` and of the interpreter's `out`.
const DATA_WORDS: usize = 8;
const OUT_WORDS: usize = 16;
/// What `out` holds before the dispatch.
const SENTINEL: u32 = 0xAAAA_0000;

fn contain_kernel() -> String {
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
define void @contain(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %1, ptr addrspace(2) noundef %2, <3 x i32> noundef %3) {\n\
entry:\n\
  %t = extractelement <3 x i32> %3, i64 0\n\
  %k = load i32, ptr addrspace(2) %2, align 4\n\
  %i = add i32 %t, %k\n\
  %ie = zext i32 %i to i64\n\
  %p = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %ie\n\
  %v = load i32, ptr addrspace(1) %p, align 4\n\
  %q = getelementptr inbounds i32, ptr addrspace(1) %1, i64 %ie\n\
  store i32 %v, ptr addrspace(1) %q, align 4\n\
  %te = zext i32 %t to i64\n\
  %r = getelementptr inbounds i32, ptr addrspace(1) %1, i64 %te\n\
  %o = atomicrmw add ptr addrspace(1) %r, i32 1 monotonic, align 4\n\
  ret void\n\
}\n\n\
!air.kernel = !{!9}\n!air.version = !{!17}\n!air.language_version = !{!18}\n\
!9 = !{ptr @contain, !10, !11}\n!10 = !{}\n!11 = !{!12, !13, !14, !15}\n\
!12 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"data\"}\n\
!13 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"out\"}\n\
!14 = !{i32 2, !\"air.buffer\", !\"air.buffer_size\", i32 4, !\"air.location_index\", i32 2, i32 1, !\"air.read\", !\"air.address_space\", i32 2, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"k\"}\n\
!15 = !{i32 3, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint3\", !\"air.arg_name\", !\"tid\"}\n\
!17 = !{i32 2, i32 8, i32 0}\n!18 = !{!\"Metal\", i32 4, i32 0, i32 0}\n"
        .to_owned()
}

/// The kernel assembled in a scratch directory of its own, removed once `llvm-as` is done.
fn assemble() -> Option<Vec<u8>> {
    let dir = std::env::temp_dir().join(format!("m2v-contain-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, contain_kernel()).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(e) => panic!("contain: {e:?}"),
    }
}

fn slot(index: u32) -> SlotRef {
    SlotRef {
        stage: Stage::Kernel,
        class: SlotClass::Buffer,
        index,
    }
}

/// The instructions of serialized module `words`: each opcode with its words.
pub(super) fn insts(words: &[u32]) -> impl Iterator<Item = (u32, &[u32])> {
    let mut at = 5;
    std::iter::from_fn(move || {
        let w = *words.get(at)?;
        let len = ((w >> 16) as usize).max(1);
        let inst = &words[at..(at + len).min(words.len())];
        at += len;
        Some((w & 0xFFFF, inst))
    })
}

/// The device-address accesses of serialized module `words`: the loads through an address an
/// `OpSelect` makes and through one it does not, and the stores and atomics in the true arm of
/// an `OpBranchConditional` and elsewhere.
pub(super) fn accesses(words: &[u32]) -> ([usize; 2], [usize; 2]) {
    const TYPE_POINTER: u32 = 32;
    const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
    const CONVERT_U_TO_PTR: u32 = 120;
    const ACCESS_CHAIN: u32 = 65;
    const SELECT: u32 = 169;
    const LOAD: u32 = 61;
    const STORE: u32 = 62;
    const ATOMIC_IADD: u32 = 234;
    const LABEL: u32 = 248;
    const BRANCH_CONDITIONAL: u32 = 250;
    let insts = || insts(words);
    let pointers: BTreeSet<u32> = insts()
        .filter(|(op, i)| *op == TYPE_POINTER && i.get(2) == Some(&PHYSICAL_STORAGE_BUFFER))
        .map(|(_, i)| i[1])
        .collect();
    let selects: BTreeSet<u32> = insts()
        .filter(|(op, _)| *op == SELECT)
        .map(|(_, i)| i[2])
        .collect();
    let guarded: BTreeSet<u32> = insts()
        .filter(|(op, _)| *op == BRANCH_CONDITIONAL)
        .map(|(_, i)| i[2])
        .collect();
    // Each device place, whether its address is a select's.
    let mut bases = BTreeMap::new();
    let mut places = BTreeMap::new();
    let (mut loads, mut writes) = ([0; 2], [0; 2]);
    let mut block = 0;
    for (op, i) in insts() {
        match op {
            LABEL => block = i[1],
            CONVERT_U_TO_PTR if pointers.contains(&i[1]) => {
                bases.insert(i[2], selects.contains(&i[3]));
            }
            ACCESS_CHAIN => {
                if let Some(&selected) = bases.get(&i[3]) {
                    places.insert(i[2], selected);
                }
            }
            LOAD => {
                if let Some(&selected) = places.get(&i[3]).or(bases.get(&i[3])) {
                    loads[usize::from(!selected)] += 1;
                }
            }
            STORE if places.contains_key(&i[1]) || bases.contains_key(&i[1]) => {
                writes[usize::from(!guarded.contains(&block))] += 1;
            }
            ATOMIC_IADD if places.contains_key(&i[3]) || bases.contains_key(&i[3]) => {
                writes[usize::from(!guarded.contains(&block))] += 1;
            }
            _ => {}
        }
    }
    (loads, writes)
}

/// Every device-address access at a run-time offset carries the check on every committed
/// profile under the identity domains: its slot reads its `SlotBounds`, a load reads through a
/// selected address, a store and an atomic sit in the check's true arm; the constant-offset load
/// takes none of it.
#[test]
fn every_run_time_offset_access_of_a_slot_carries_the_check() {
    let Some(bc) = assemble() else {
        return;
    };
    let profiles = identity_profiles();
    assert!(!profiles.is_empty());
    for (stem, p) in &profiles {
        let (a, plan, _) =
            compile_kept(&bc, "contain", p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let fields: BTreeSet<PushField> = plan.push.fields.iter().map(|f| f.field).collect();
        for s in [0, 1] {
            assert!(
                fields.contains(&PushField::SlotBounds(slot(s))),
                "{stem}: slot {s} reads no length"
            );
        }
        assert!(
            !fields.contains(&PushField::SlotBounds(slot(2))),
            "{stem}: the constant-offset slot reads a length"
        );
        assert!(
            fields.contains(&PushField::ZeroAddress),
            "{stem}: no zero range"
        );
        // The run-time load is selected, the constant-offset one is not; the store and the
        // atomic are guarded.
        assert_eq!(accesses(&a.module.words), ([1, 1], [2, 0]), "{stem}");
    }
}

/// The limits of serialized module `words` made in a function's first block (`psb::limit`: an
/// `OpISub` of a length less its `GLSL.std.450 UMin` with a constant), and the `OpULessThan`
/// compares under them. A limit made in another block counts as none.
fn first_block_limits(words: &[u32]) -> (usize, usize) {
    const EXT_INST: u32 = 12;
    const FUNCTION: u32 = 54;
    const ISUB: u32 = 130;
    const ULESS_THAN: u32 = 176;
    const LABEL: u32 = 248;
    const UMIN: u32 = 38;
    let mut labels = 0;
    let (mut mins, mut limits, mut compares) = (BTreeSet::new(), BTreeSet::new(), 0);
    for (op, i) in insts(words) {
        match op {
            FUNCTION => labels = 0,
            LABEL => labels += 1,
            EXT_INST if labels == 1 && i.get(4) == Some(&UMIN) => {
                mins.insert(i[2]);
            }
            ISUB if labels == 1 && mins.contains(&i[4]) => {
                limits.insert(i[2]);
            }
            ULESS_THAN if limits.contains(&i[4]) => compares += 1,
            _ => {}
        }
    }
    (limits.len(), compares)
}

/// A checked slot's limit is made once per access size, in its function's first block, and each
/// checked access adds one compare under it: the load of `data`, and the store and the atomic of
/// `out`, 4 bytes each, compare under two limits on every committed profile under the identity
/// domains.
#[test]
fn a_checked_slots_limit_is_made_once_per_size_in_the_first_block() {
    let Some(bc) = assemble() else {
        return;
    };
    for (stem, p) in &identity_profiles() {
        let (a, _, _) = compile_kept(&bc, "contain", p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(first_block_limits(&a.module.words), (2, 3), "{stem}");
    }
}

/// A kernel (`carries`) whose even threads copy `src[t]` to `dst[t]` and whose odd ones copy
/// `src[t + 1]` to `dst[t + 1]`, each pair of accesses in a block of its own.
fn carries_kernel() -> String {
    "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
define void @carries(ptr addrspace(1) noundef \"air-buffer-no-alias\" %src, ptr addrspace(1) noundef \"air-buffer-no-alias\" %dst, i32 noundef %t) {\n\
entry:\n\
  %z = zext i32 %t to i64\n\
  %odd = and i32 %t, 1\n\
  %even = icmp eq i32 %odd, 0\n\
  br i1 %even, label %here, label %next\n\
here:\n\
  %p0 = getelementptr inbounds i32, ptr addrspace(1) %src, i64 %z\n\
  %v0 = load i32, ptr addrspace(1) %p0, align 4\n\
  %q0 = getelementptr inbounds i32, ptr addrspace(1) %dst, i64 %z\n\
  store i32 %v0, ptr addrspace(1) %q0, align 4\n\
  br label %done\n\
next:\n\
  %n = add nuw nsw i64 %z, 1\n\
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %src, i64 %n\n\
  %v1 = load i32, ptr addrspace(1) %p1, align 4\n\
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %dst, i64 %n\n\
  store i32 %v1, ptr addrspace(1) %q1, align 4\n\
  br label %done\n\
done:\n\
  ret void\n\
}\n\n\
!air.kernel = !{!0}\n!air.version = !{!6}\n!air.language_version = !{!7}\n\
!0 = !{ptr @carries, !1, !2}\n!1 = !{}\n!2 = !{!3, !4, !5}\n\
!3 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"src\"}\n\
!4 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"dst\"}\n\
!5 = !{i32 2, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"}\n\
!6 = !{i32 2, i32 8, i32 0}\n!7 = !{!\"Metal\", i32 4, i32 0, i32 0}\n"
        .to_owned()
}

/// The carries of serialized module `words` (`psb::add_slot_offset`'s `OpIAddCarry`) made outside
/// a function's first block, and each low word the module's carries add to, with whether a
/// function's first block makes it.
fn carries(words: &[u32]) -> (usize, Vec<(u32, bool)>) {
    const FUNCTION: u32 = 54;
    const COMPOSITE_EXTRACT: u32 = 81;
    const IADD_CARRY: u32 = 149;
    const LABEL: u32 = 248;
    let mut labels = 0;
    let (mut first, mut lows, mut elsewhere) = (BTreeSet::new(), BTreeSet::new(), 0);
    for (op, i) in insts(words) {
        match op {
            FUNCTION => labels = 0,
            LABEL => labels += 1,
            COMPOSITE_EXTRACT if labels == 1 => {
                first.insert(i[2]);
            }
            IADD_CARRY => {
                elsewhere += usize::from(labels > 1);
                lows.insert(i[3]);
            }
            _ => {}
        }
    }
    let lows = (lows.into_iter())
        .map(|low| (low, first.contains(&low)))
        .collect();
    (elsewhere, lows)
}

/// A direct access adds its offset to its slot's base and the carry to the high word, and no more
/// (`lower::access::pointer::direct_base`): on every committed profile under the identity domains,
/// `carries`' four accesses, in two blocks past the first, each add one carry, and every carry adds
/// to one of the two slots' low words, each made once, in its function's first block.
#[test]
fn an_access_adds_its_carry_to_a_slot_base_made_once_in_the_first_block() {
    let bc = match llvm_assemble_text(&carries_kernel()) {
        Ok(bc) => bc,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(e) => panic!("carries: {e:?}"),
    };
    let profiles = identity_profiles();
    assert!(!profiles.is_empty());
    for (stem, p) in &profiles {
        let (a, _, _) = compile_kept(&bc, "carries", p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let (loads, writes) = accesses(&a.module.words);
        let made = loads.iter().chain(&writes).sum::<usize>();
        assert_eq!(
            made, 4,
            "{stem}: the device-address accesses {loads:?} {writes:?}"
        );
        let (elsewhere, lows) = carries(&a.module.words);
        assert_eq!(elsewhere, made, "{stem}: carries past the first block");
        assert!(
            lows.len() <= 2 && lows.iter().all(|&(_, first)| first),
            "{stem}: the low words the carries add to, and whether the first block makes each: \
             {lows:?}"
        );
    }
}

/// One dispatch of the kernel at `k`, with `data`'s and `out`'s pushed bounds `bounds` (the bytes
/// before the bind offset, then the buffer's length), `data` bound at `data_at` and `out` at
/// `out_at`: `out`'s words and the zero range after it.
fn dispatch(k: u32, bounds: [(u32, u32); 2], (data_at, out_at): (u64, u64)) -> (Vec<u32>, Vec<u8>) {
    let Some(bc) = assemble() else {
        return (Vec::new(), Vec::new());
    };
    let (stem, p) = identity_profiles()
        .into_iter()
        .find(|(stem, _)| stem == "lavapipe")
        .expect("lavapipe");
    let (_, plan, module) = compile_kept(&bc, "contain", &p).unwrap_or_else(|e| panic!("{e}"));
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            panic!("{stem}: {f:?} spilled");
        };
        let o = offset as usize;
        match f.field {
            PushField::SlotGuestBase(s) => {
                let at = [data_at, out_at, K][s.index as usize];
                push[o..o + 8].copy_from_slice(&slot_word(at).to_le_bytes());
            }
            PushField::SlotBounds(s) => {
                let (before, length) = bounds[s.index as usize];
                push[o..o + 4].copy_from_slice(&before.to_le_bytes());
                push[o + 4..o + 8].copy_from_slice(&length.to_le_bytes());
            }
            PushField::ZeroAddress => push[o..o + 8].copy_from_slice(&ZERO.to_le_bytes()),
            PushField::DispatchRegion => {
                let region = region_bytes([0; 3], [THREADS, 1, 1], [THREADS, 1, 1]).expect("packs");
                push[o..o + 32].copy_from_slice(&region);
            }
            _ => panic!("{stem}: unexpected push field {f:?}"),
        }
    }
    // `data`'s words; at `DATA + 32` (the cases before the bind offset) the 32 bytes below the
    // slot's address are `data` too.
    let data: Vec<u8> = (0..DATA_WORDS as u32)
        .flat_map(|w| (0x100 + w).to_le_bytes())
        .collect();
    let (data_at, data) = match data_at {
        a if a == DATA + 32 => (DATA, [data.clone(), data].concat()),
        a => (a, data),
    };
    let out: Vec<u8> = (0..OUT_WORDS)
        .flat_map(|_| SENTINEL.to_le_bytes())
        .collect();
    let buffer = |address: u64, bytes: Vec<u8>| Buffer {
        slot: None,
        address: Some(address),
        bytes,
    };
    let res = Resources {
        buffers: vec![
            buffer(data_at, data),
            buffer(OUT, out),
            buffer(K, k.to_le_bytes().to_vec()),
            buffer(ZERO, vec![0; 16]),
        ],
        push,
        spec: BTreeMap::from(crate::pipeline::threadgroup_constants([THREADS, 1, 1])),
    };
    let got = run(&module, &Config::default(), res).unwrap_or_else(|e| panic!("{stem}: {e}"));
    let words = got.buffers[1]
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    (words, got.buffers[3].clone())
}

/// What `out` holds after a dispatch at `k` whose `data` reads as `read(word)` and whose stores
/// land below word `stored`, `out` bound at its buffer's start.
fn expected(k: u32, read: impl Fn(u32) -> u32, stored: u32) -> Vec<u32> {
    let mut out = vec![SENTINEL; OUT_WORDS];
    for t in 0..THREADS {
        let i = t.wrapping_add(k);
        if i < stored {
            out[i as usize] = read(i);
        }
        // The atomic reaches word `t`, inside every pushed length here.
        out[t as usize] = out[t as usize].wrapping_add(1);
    }
    out
}

/// On the CPU interpreter a load outside its slot's buffer reads zero, a store outside it lands
/// nowhere, a slot shorter than one access and a nil slot read zero, and nothing touches the zero
/// range; inside, the kernel moves its words, those before the bind offset in the buffer too.
#[test]
fn an_access_outside_the_pushed_buffer_reads_zero_and_writes_nothing() {
    let data_len = (4 * DATA_WORDS) as u32;
    let word = |i: u32| {
        if (i as usize) < DATA_WORDS {
            0x100 + i
        } else {
            0
        }
    };
    let out_len = 4 * OUT_WORDS as u32;
    let mut before = vec![SENTINEL; OUT_WORDS];
    for t in 0..THREADS as usize {
        before[2 + t] = 0x102 + t as u32;
        before[8 + t] = SENTINEL + 1;
    }
    let cases: [(&str, u32, [(u32, u32); 2], u64, Vec<u32>); 6] = [
        (
            "inside",
            0,
            [(0, data_len), (0, out_len)],
            DATA,
            expected(0, word, OUT_WORDS as u32),
        ),
        // Threads 2 and 3 read past `data` and store past `out`'s pushed 8 words.
        (
            "past",
            6,
            [(0, data_len), (0, 32)],
            DATA,
            expected(6, word, 8),
        ),
        // Two bytes: shorter than one access.
        (
            "short",
            0,
            [(0, 2), (0, out_len)],
            DATA,
            expected(0, |_| 0, 16),
        ),
        // Nil: the runtime pushes its nil buffer's address, and bounds of 0 and 0.
        (
            "nil",
            0,
            [(0, 0), (0, out_len)],
            NIL,
            expected(0, |_| 0, 16),
        ),
        // 24 to 12 bytes before `data`'s and `out`'s bind offsets of 32, inside their buffers:
        // `data`'s words 2 to 5 there move to `out`'s words 2 to 5, and the atomics reach `out`'s
        // words 8 to 11.
        (
            "before",
            u32::MAX - 5,
            [(32, 2 * data_len), (32, out_len)],
            DATA + 32,
            before,
        ),
        // The same bytes with both slots pushed as bound at their buffers' starts: before them,
        // so the loads read zero and the stores land nowhere.
        (
            "before the buffer",
            u32::MAX - 5,
            [(0, data_len), (0, out_len)],
            DATA + 32,
            expected(u32::MAX - 5, |_| 0, 0),
        ),
    ];
    for (case, k, bounds, data_at, want) in cases {
        let out_at = match case {
            "before" => OUT + 32,
            _ => OUT,
        };
        let (got, zero) = dispatch(k, bounds, (data_at, out_at));
        if got.is_empty() {
            return;
        }
        assert_eq!(got, want, "{case}: out");
        assert_eq!(zero, vec![0; 16], "{case}: the zero range");
    }
}

/// Coalesced scalar PSB loads and stores (`float4`, `half4`, and alias-blocked scalar pairs):
/// verifies vectorized `OpLoad`/`OpStore` on the fast path, hoisted `SlotAddress` `OpBitcast`
/// (at most once per slot), `spirv-val` validity, exact partial-OOB boundary reads and writes,
/// `half` NaN payload preservation, and alias-barrier soundness on intervening stores.
#[test]
fn coalesced_psb_vector_loads_and_stores_preserve_partial_oob_and_aliasing() {
    const MODULE: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @vec4_float_copy(ptr addrspace(1) noundef %0, ptr addrspace(1) noundef %1, ptr addrspace(2) noundef %2, <3 x i32> noundef %3) {
entry:
  %t = extractelement <3 x i32> %3, i64 0
  %k = load i32, ptr addrspace(2) %2, align 4
  %i = add i32 %t, %k
  %ie = zext i32 %i to i64
  %p0 = getelementptr inbounds float, ptr addrspace(1) %0, i64 %ie
  %l0 = load float, ptr addrspace(1) %p0, align 4
  %v0 = insertelement <4 x float> undef, float %l0, i64 0
  %p1 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 1
  %l1 = load float, ptr addrspace(1) %p1, align 4
  %v1 = insertelement <4 x float> %v0, float %l1, i64 1
  %p2 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 2
  %l2 = load float, ptr addrspace(1) %p2, align 4
  %v2 = insertelement <4 x float> %v1, float %l2, i64 2
  %p3 = getelementptr inbounds float, ptr addrspace(1) %p0, i64 3
  %l3 = load float, ptr addrspace(1) %p3, align 4
  %v3 = insertelement <4 x float> %v2, float %l3, i64 3
  %q0 = getelementptr inbounds float, ptr addrspace(1) %1, i64 %ie
  %e0 = extractelement <4 x float> %v3, i64 0
  store float %e0, ptr addrspace(1) %q0, align 4
  %q1 = getelementptr inbounds float, ptr addrspace(1) %q0, i64 1
  %e1 = extractelement <4 x float> %v3, i64 1
  store float %e1, ptr addrspace(1) %q1, align 4
  %q2 = getelementptr inbounds float, ptr addrspace(1) %q0, i64 2
  %e2 = extractelement <4 x float> %v3, i64 2
  store float %e2, ptr addrspace(1) %q2, align 4
  %q3 = getelementptr inbounds float, ptr addrspace(1) %q0, i64 3
  %e3 = extractelement <4 x float> %v3, i64 3
  store float %e3, ptr addrspace(1) %q3, align 4
  ret void
}

define void @vec4_half_copy(ptr addrspace(1) noundef %0, ptr addrspace(1) noundef %1, ptr addrspace(2) noundef %2, <3 x i32> noundef %3) {
entry:
  %t = extractelement <3 x i32> %3, i64 0
  %k = load i32, ptr addrspace(2) %2, align 4
  %i = add i32 %t, %k
  %byte = shl i32 %i, 3
  %be = zext i32 %byte to i64
  %p0 = getelementptr inbounds i8, ptr addrspace(1) %0, i64 %be
  %h0 = load half, ptr addrspace(1) %p0, align 8
  %p1 = getelementptr inbounds half, ptr addrspace(1) %p0, i64 1
  %h1 = load half, ptr addrspace(1) %p1, align 2
  %p2 = getelementptr inbounds half, ptr addrspace(1) %p0, i64 2
  %h2 = load half, ptr addrspace(1) %p2, align 4
  %p3 = getelementptr inbounds half, ptr addrspace(1) %p0, i64 3
  %h3 = load half, ptr addrspace(1) %p3, align 2
  %q0 = getelementptr inbounds i8, ptr addrspace(1) %1, i64 %be
  store half %h0, ptr addrspace(1) %q0, align 8
  %q1 = getelementptr inbounds half, ptr addrspace(1) %q0, i64 1
  store half %h1, ptr addrspace(1) %q1, align 2
  %q2 = getelementptr inbounds half, ptr addrspace(1) %q0, i64 2
  store half %h2, ptr addrspace(1) %q2, align 4
  %q3 = getelementptr inbounds half, ptr addrspace(1) %q0, i64 3
  store half %h3, ptr addrspace(1) %q3, align 2
  ret void
}

define void @aliased_barrier(ptr addrspace(1) noundef %0, ptr addrspace(1) noundef %1, ptr addrspace(2) noundef %2, <3 x i32> noundef %3) {
entry:
  %t = extractelement <3 x i32> %3, i64 0
  %k = load i32, ptr addrspace(2) %2, align 4
  %i = add i32 %t, %k
  %ie = zext i32 %i to i64
  %p0 = getelementptr inbounds i32, ptr addrspace(1) %0, i64 %ie
  %a0 = load i32, ptr addrspace(1) %p0, align 4
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %1, i64 1
  store i32 777, ptr addrspace(1) %q1, align 4
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %p0, i64 1
  %a1 = load i32, ptr addrspace(1) %p1, align 4
  %s = add i32 %a0, %a1
  store i32 %s, ptr addrspace(1) %1, align 4
  ret void
}

!air.kernel = !{!9, !19, !29}
!air.version = !{!17}
!air.language_version = !{!18}
!9 = !{ptr @vec4_float_copy, !10, !11}
!19 = !{ptr @vec4_half_copy, !10, !21}
!29 = !{ptr @aliased_barrier, !10, !31}
!10 = !{}
!11 = !{!12, !13, !14, !15}
!12 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"char", !"air.arg_name", !"src"}
!13 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"char", !"air.arg_name", !"dst"}
!14 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"k"}
!15 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"tid"}
!21 = !{!22, !23, !14, !15}
!22 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"half4", !"air.arg_name", !"src"}
!23 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"half4", !"air.arg_name", !"dst"}
!31 = !{!32, !33, !14, !15}
!32 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"src"}
!33 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"dst"}
!17 = !{i32 2, i32 8, i32 0}
!18 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    let dir = std::env::temp_dir().join(format!("m2v-coalesce-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, MODULE).expect("write");
    let bc = match llvm_assemble(&ll) {
        Ok(b) => {
            let _ = std::fs::remove_dir_all(&dir);
            b
        }
        Err(AssembleError::Missing(why)) => {
            let _ = std::fs::remove_dir_all(&dir);
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(e) => {
            let _ = std::fs::remove_dir_all(&dir);
            panic!("coalesce: {e:?}");
        }
    };

    // Count vectorized PSB loads/stores and u64 OpBitcasts.
    let psb_vec_counts = |words: &[u32]| -> (usize, usize, usize) {
        use crate::spv::Op;
        let mut vec_types = BTreeSet::new();
        let mut vec_ptrs = BTreeSet::new();
        let mut u64_ty = None;
        let mut vec_loads = 0usize;
        let mut u64_bitcasts = 0usize;
        for (op, i) in insts(words) {
            if op == Op::TypeInt as u32 && i.get(2) == Some(&64) {
                u64_ty = Some(i[1]);
            } else if op == Op::TypeVector as u32 && i.get(3).is_some_and(|&n| n >= 2) {
                vec_types.insert(i[1]);
            } else if op == Op::TypePointer as u32
                && i.get(2) == Some(&(crate::spv::StorageClass::PhysicalStorageBuffer as u32))
                && i.get(3).is_some_and(|t| vec_types.contains(t))
            {
                vec_ptrs.insert(i[1]);
            } else if op == Op::Load as u32 && i.get(1).is_some_and(|t| vec_types.contains(t)) {
                // PhysicalStorageBuffer loads carry Aligned operand (len >= 5).
                if i.len() >= 5 {
                    vec_loads += 1;
                }
            } else if op == Op::Bitcast as u32 && i.get(1) == u64_ty.as_ref() {
                u64_bitcasts += 1;
            }
        }
        // Narrow vec_stores to stores whose pointer has a vector PhysicalStorageBuffer type.
        let mut ptr_is_vec = BTreeSet::new();
        for (op, i) in insts(words) {
            if (op == Op::AccessChain as u32 || op == Op::ConvertUToPtr as u32)
                && i.get(1).is_some_and(|t| vec_ptrs.contains(t))
            {
                ptr_is_vec.insert(i[2]);
            }
        }
        let vec_stores = insts(words)
            .filter(|(op, i)| *op == Op::Store as u32 && i.get(1).is_some_and(|p| ptr_is_vec.contains(p)))
            .count();
        (vec_loads, vec_stores, u64_bitcasts)
    };

    let profiles = identity_profiles();
    assert!(!profiles.is_empty());

    // 1. Validate SPIR-V and vectorization + hoisted SlotAddress across identity profiles.
    for (stem, p) in &profiles {
        let (a_f, _, _) = compile_kept(&bc, "vec4_float_copy", p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        let (_, w_f) = link_and_validate(&a_f, p).unwrap_or_else(|e| panic!("{stem} float L3: {e}"));
        let (vl, vs, bc64) = psb_vec_counts(&w_f);
        assert_eq!((vl, vs), (1, 1), "{stem}: vec4_float_copy must emit 1 vec load + 1 vec store");
        assert!(bc64 <= 3, "{stem}: expected hoisted SlotAddress bitcasts (<=3), got {bc64}");

        let (a_h, _, _) = compile_kept(&bc, "vec4_half_copy", p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        let (_, w_h) = link_and_validate(&a_h, p).unwrap_or_else(|e| panic!("{stem} half L3: {e}"));
        let (vl_h, vs_h, _) = psb_vec_counts(&w_h);
        assert_eq!((vl_h, vs_h), (1, 1), "{stem}: vec4_half_copy must emit 1 uvec2 load + 1 uvec2 store");

        let (a_a, _, _) = compile_kept(&bc, "aliased_barrier", p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        let (_, w_a) = link_and_validate(&a_a, p).unwrap_or_else(|e| panic!("{stem} alias L3: {e}"));
        let (vl_a, vs_a, _) = psb_vec_counts(&w_a);
        assert_eq!((vl_a, vs_a), (0, 0), "{stem}: intervening store must block coalescing");
    }

    // 2. Execute on the CPU SPIR-V interpreter to verify fast path, partial OOB, NaN payloads, and aliasing.
    let (_, p) = &profiles[0];
    let run_kernel = |entry: &str,
                      k: u32,
                      src_bytes: Vec<u8>,
                      dst_bytes: Vec<u8>,
                      src_bounds: (u32, u32),
                      dst_bounds: (u32, u32),
                      alias_same: bool|
     -> (Vec<u8>, Vec<u8>) {
        let (_, plan, typed) = compile_kept(&bc, entry, p).unwrap();
        let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
        let dst_addr = if alias_same { DATA } else { OUT };
        for f in &plan.push.fields {
            let PushLoc::Push { offset } = f.loc else {
                panic!("unexpected spill");
            };
            let o = offset as usize;
            match f.field {
                PushField::DispatchRegion => {
                    push[o..o + 32].copy_from_slice(&region_bytes([0; 3], [1, 1, 1], [1, 1, 1]).unwrap());
                }
                PushField::SlotGuestBase(s) if s == slot(0) => {
                    push[o..o + 8].copy_from_slice(&slot_word(DATA).to_le_bytes());
                }
                PushField::SlotGuestBase(s) if s == slot(1) => {
                    push[o..o + 8].copy_from_slice(&slot_word(dst_addr).to_le_bytes());
                }
                PushField::SlotGuestBase(s) if s == slot(2) => {
                    push[o..o + 8].copy_from_slice(&slot_word(K).to_le_bytes());
                }
                PushField::SlotBounds(s) if s == slot(0) => {
                    push[o..o + 4].copy_from_slice(&src_bounds.0.to_le_bytes());
                    push[o + 4..o + 8].copy_from_slice(&src_bounds.1.to_le_bytes());
                }
                PushField::SlotBounds(s) if s == slot(1) => {
                    push[o..o + 4].copy_from_slice(&dst_bounds.0.to_le_bytes());
                    push[o + 4..o + 8].copy_from_slice(&dst_bounds.1.to_le_bytes());
                }
                PushField::ZeroAddress => push[o..o + 8].copy_from_slice(&ZERO.to_le_bytes()),
                other => panic!("unexpected push field {other:?}"),
            }
        }
        let mut spec = BTreeMap::new();
        spec.extend(crate::pipeline::threadgroup_constants([1, 1, 1]));
        let mut buffers = vec![
            Buffer {
                slot: None,
                address: Some(DATA),
                bytes: src_bytes,
            },
            Buffer {
                slot: None,
                address: Some(K),
                bytes: k.to_le_bytes().to_vec(),
            },
            Buffer {
                slot: None,
                address: Some(ZERO),
                bytes: vec![0u8; 64],
            },
        ];
        if !alias_same {
            buffers.push(Buffer {
                slot: None,
                address: Some(OUT),
                bytes: dst_bytes,
            });
        }
        let res = Resources {
            buffers,
            push,
            spec,
        };
        let cfg = Config {
            workgroups: [1, 1, 1],
            ..Config::default()
        };
        let out = run(&typed, &cfg, res).expect("interp");
        let dst_out = if alias_same {
            out.buffers[0].clone()
        } else {
            out.buffers[3].clone()
        };
        (dst_out, out.buffers[2].clone())
    };

    let words_to_bytes = |ws: &[u32]| -> Vec<u8> {
        ws.iter().flat_map(|w| w.to_le_bytes()).collect()
    };
    let bytes_to_words = |bs: &[u8]| -> Vec<u32> {
        bs.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };

    let src_f = words_to_bytes(&[0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000, 0x40A0_0000]);
    let init_dst = words_to_bytes(&[SENTINEL; 6]);

    // Fast path: all 4 lanes in bounds.
    let (dst, z) = run_kernel("vec4_float_copy", 0, src_f.clone(), init_dst.clone(), (0, 20), (0, 24), false);
    assert_eq!(bytes_to_words(&dst)[0..5], [0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000, SENTINEL]);
    assert!(z.iter().all(|&b| b == 0));

    // Partial OOB read (src len = 8 bytes -> lanes 0,1 real, lanes 2,3 zero).
    let (dst, _) = run_kernel("vec4_float_copy", 0, src_f.clone(), init_dst.clone(), (0, 8), (0, 24), false);
    assert_eq!(bytes_to_words(&dst)[0..4], [0x3F80_0000, 0x4000_0000, 0, 0]);

    // Partial OOB read at non-zero offset (k=1 -> offset 4, src len=12 -> reads words 1,2 then 0,0).
    let (dst, _) = run_kernel("vec4_float_copy", 1, src_f.clone(), init_dst.clone(), (0, 12), (0, 24), false);
    assert_eq!(bytes_to_words(&dst)[0..5], [SENTINEL, 0x4000_0000, 0x4040_0000, 0, 0]);

    // Partial OOB write (dst len = 8 bytes -> writes lanes 0,1 only; lanes 2,3 remain SENTINEL).
    let (dst, _) = run_kernel("vec4_float_copy", 0, src_f.clone(), init_dst.clone(), (0, 20), (0, 8), false);
    assert_eq!(bytes_to_words(&dst)[0..4], [0x3F80_0000, 0x4000_0000, SENTINEL, SENTINEL]);

    // Full OOB read + write.
    let (dst, _) = run_kernel("vec4_float_copy", 0, src_f.clone(), init_dst.clone(), (0, 0), (0, 0), false);
    assert_eq!(bytes_to_words(&dst)[0..4], [SENTINEL; 4]);

    // Half4 fast path + NaN payload preservation + partial OOB (6 bytes = 3 halves in bounds, 4th zero).
    let h_in: [u16; 4] = [0x7E13, 0x7C55, 0x3C00, 0xBC00];
    let h_bytes: Vec<u8> = h_in.iter().flat_map(|x| x.to_le_bytes()).collect();
    let h_dst = vec![0xEEu8; 16];
    let (dst, _) = run_kernel("vec4_half_copy", 0, h_bytes.clone(), h_dst.clone(), (0, 8), (0, 16), false);
    assert_eq!(&dst[0..8], &h_bytes[..], "half4 fast path must preserve NaN payloads bit-for-bit");
    let (dst, _) = run_kernel("vec4_half_copy", 0, h_bytes.clone(), h_dst.clone(), (0, 6), (0, 16), false);
    assert_eq!(&dst[0..6], &h_bytes[0..6], "half4 partial OOB must keep in-bounds lanes & NaN payloads");
    assert_eq!(&dst[6..8], &[0, 0], "half4 partial OOB lane 3 must read zero");
    // Half4 partial OOB write (dst len = 6 bytes -> writes lanes 0..2, preserves sentinel bytes 6..8).
    let (dst, _) = run_kernel("vec4_half_copy", 0, h_bytes.clone(), h_dst.clone(), (0, 8), (0, 6), false);
    assert_eq!(&dst[0..6], &h_bytes[0..6], "half4 partial OOB write must store lanes 0..2");
    assert_eq!(&dst[6..8], &[0xEE, 0xEE], "half4 partial OOB write must drop lane 3");

    // Alias barrier: when src and dst point to the same buffer, store 777 to dst[1] must be observed by load src[1].
    let alias_buf = words_to_bytes(&[100, 200, 300, 400]);
    let (dst, _) = run_kernel("aliased_barrier", 0, alias_buf, Vec::new(), (0, 16), (0, 16), true);
    assert_eq!(bytes_to_words(&dst)[0..2], [877, 777]);
}
