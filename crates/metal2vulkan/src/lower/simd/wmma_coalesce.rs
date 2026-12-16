//! Plan B2: Metal 3 `air.simdgroup_matrix_8x8_*` -> RDNA 4 `16×16×16` Wave32 WMMA
//! (`SPV_KHR_cooperative_matrix` + `SPV_KHR_bfloat16`).
//!
//! Coalesces `2×2` grids of `8×8` K-paired multiply-accumulates (`m0` + `m1` stepping `K` by 16)
//! into native `16×16×16` `OpCooperativeMatrixMulAddKHR` operations on `Tier::Direct` Wave32
//! compute kernels:
//!
//! - **Direct `16×16` memory ops**: `2×2` `Load8x8` / `Store8x8` quads (Row-Major or
//!   Column-Major/transposed, constant or runtime stride, `origin`- or GEP-displaced) on unchecked
//!   `Workgroup` memory, unchecked `PhysicalStorageBuffer`, or robust `StorageBuffer` views lower
//!   directly to `OpCooperativeMatrixLoadKHR` / `OpCooperativeMatrixStoreKHR`.
//! - **Persistent K-loop accumulators**: loop-carried `2×2` accumulator phis are promoted to a
//!   `Function`-storage `OpTypeCooperativeMatrixKHR` variable initialized at the preheader
//!   (`Zero`, `Splat`, `DirectLoad`, or `StagedLds`) and finalized once at the loop exit
//!   (`DirectStore` or `UnpackToFragments`), eliminating all per-iteration LDS round-trips.
//! - **Per-simdgroup LDS re-staging**: register-dequantized fragments (e.g. MLX quantized `qmm`)
//!   and fused-epilogue outputs stage through a per-simdgroup `Workgroup` scratch tile
//!   (`[[u32; scratch_words]; num_sg]`) using the exact `agx2` `(row(L), col(L))` lane mapping and
//!   a `Subgroup` barrier, strictly guarded by `maxComputeSharedMemorySize` (64 KiB on RDNA 4).
//! - **Strict fallback**: unsupported formats (`f32×f32`, FP8, mixed), non-coalesceable shapes,
//!   divergent control flow, partial threadgroups, LDS budget overflow, or `GARNET_NO_SIMD_WMMA=1`
//!   cleanly fall back to [`super::matrix`].

use std::collections::{BTreeMap, BTreeSet};

use crate::air::intrinsics::MemFlags;
use crate::air::ir::{BlockId, Inst, InstId, InstKind, Value, ValueId};
use crate::device::requirements::VkFeature;
use crate::device::subgroup::{OpBits, Tier};
use crate::lower::access::copy::Endpoint;
use crate::lower::access::local::{self, Home, LocalAccess, LocalPtr, LocalStrategy};
use crate::lower::access::{self, Access, AccessStrategy, IndexForm, PtrOp, PtrSide, SlotLowering};
use crate::lower::arith::legal::{FloatFmt, Held, LoweredConst};
use crate::lower::arith::math::{ConvertKind, FloatFn};
use crate::lower::arith::narrow::{Fp8Layout, Fp8Specials};
use crate::lower::arith::ArithStrategy;
use crate::lower::dispatch;
use crate::lower::emit::EmitCx;
use crate::lower::select::{Plan, SelectCx, SlotChoice};
use crate::lower::strategy::Strategy;
use crate::lower::sync::barrier::{self, BarrierModel, BarrierStrategy, Origin as BarrierOrigin};
use crate::lower::sync::memory_model::MemoryModelStrategy;
use crate::memory::arena::Arena;
use crate::memory::leaf::{k32, Units};
use crate::memory::views;
use crate::budget::Meter;
use crate::pipeline::sym::{PushField, Stage};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, LoopFn, LoopSpec};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{ConstId, GlobalId, TypeId, Value as SValue, VarId};
use crate::spirv::ir::{
    BinOp, ConstBits, Constant, ConvOp, CoopMatrixLayout, CoopMatrixUse, GlslOp, IoDir, MemAccess,
    MemoryOrder, Scope, ShuffleOp, SpecOp, StorageClass, Type,
};

use super::divergent;
use super::group::{bin_k, lane};
use super::matrix::{self, Addressing, Block, Cell, Desc, Fill, Mac, MatrixStrategy};
use super::uniform::Uniformity;
use super::workgroup;
use super::SimdStrategy;

/// Map an AIR FP8 layout to the matching Vulkan `SPV_EXT_float8` cooperative-matrix format.
/// Excludes IEEE-with-Inf `Fp8::E4M3` (`Fp8Specials::Ieee`) whose exponent 15 encodes Inf.
fn fp8_layout_wmma(l: Fp8Layout) -> Option<WmmaFormat> {
    match (l.exp, l.man, l.bias, l.specials) {
        (4, 3, 7, Fp8Specials::FiniteNan | Fp8Specials::Finite) => Some(WmmaFormat::Fp8E4M3ToF32),
        (5, 2, 15, Fp8Specials::Ieee | Fp8Specials::IeeeQuiet) => Some(WmmaFormat::Fp8E5M2ToF32),
        _ => None,
    }
}

/// Element representation written into per-simdgroup LDS scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageCell {
    Float(FloatFmt),
    Fp8E4M3,
    Fp8E5M2,
}

/// Supported RDNA 4 Wave32 `16×16×16` WMMA operand/accumulator format combinations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum WmmaFormat {
    F16ToF32,
    F16ToF16,
    BF16ToF32,
    BF16ToBF16,
    Fp8E4M3ToF32,
    Fp8E5M2ToF32,
}

impl WmmaFormat {
    fn of_mac(m: &Mac) -> Option<Self> {
        match m.cells {
            [Cell::Float(a), Cell::Float(b), Cell::Float(c)] if a == b && c == m.result => {
                match (a, m.result) {
                    (FloatFmt::Half, FloatFmt::F32) => Some(Self::F16ToF32),
                    (FloatFmt::Half, FloatFmt::Half) => Some(Self::F16ToF16),
                    (FloatFmt::BFloat, FloatFmt::F32) => Some(Self::BF16ToF32),
                    (FloatFmt::BFloat, FloatFmt::BFloat) => Some(Self::BF16ToBF16),
                    _ => None,
                }
            }
            [Cell::Fp8(a), Cell::Fp8(b), Cell::Float(FloatFmt::F32)]
                if m.result == FloatFmt::F32 =>
            {
                let fa = fp8_layout_wmma(a)?;
                let fb = fp8_layout_wmma(b)?;
                (fa == fb).then_some(fa)
            }
            _ => None,
        }
    }

    fn supported_by(self, features: &BTreeSet<VkFeature>) -> bool {
        if !features.contains(&VkFeature::CooperativeMatrix) {
            return false;
        }
        match self {
            Self::F16ToF32 | Self::F16ToF16 => features.contains(&VkFeature::ShaderFloat16),
            Self::BF16ToF32 | Self::BF16ToBF16 => {
                features.contains(&VkFeature::ShaderBFloat16Type)
                    && features.contains(&VkFeature::ShaderBFloat16CooperativeMatrix)
            }
            Self::Fp8E4M3ToF32 | Self::Fp8E5M2ToF32 => {
                features.contains(&VkFeature::ShaderFloat8)
                    && features.contains(&VkFeature::ShaderFloat8CooperativeMatrix)
            }
        }
    }

    fn is_fp8(self) -> bool {
        matches!(self, Self::Fp8E4M3ToF32 | Self::Fp8E5M2ToF32)
    }

    fn ab_stage_cell(self) -> StageCell {
        match self {
            Self::F16ToF32 | Self::F16ToF16 => StageCell::Float(FloatFmt::Half),
            Self::BF16ToF32 | Self::BF16ToBF16 => StageCell::Float(FloatFmt::BFloat),
            Self::Fp8E4M3ToF32 => StageCell::Fp8E4M3,
            Self::Fp8E5M2ToF32 => StageCell::Fp8E5M2,
        }
    }

    fn cd_fmt(self) -> FloatFmt {
        match self {
            Self::F16ToF32 | Self::BF16ToF32 | Self::Fp8E4M3ToF32 | Self::Fp8E5M2ToF32 => {
                FloatFmt::F32
            }
            Self::F16ToF16 => FloatFmt::Half,
            Self::BF16ToBF16 => FloatFmt::BFloat,
        }
    }

    fn ab_spv_ty(self, mb: &mut ModuleBuilder) -> BResult<TypeId> {
        match self {
            Self::F16ToF32 | Self::F16ToF16 => mb.ty(Type::Float { width: 16 }),
            Self::BF16ToF32 | Self::BF16ToBF16 => mb.ty(Type::BFloat16),
            Self::Fp8E4M3ToF32 => mb.ty(Type::Float8E4M3),
            Self::Fp8E5M2ToF32 => mb.ty(Type::Float8E5M2),
        }
    }

    fn cd_spv_ty(self, mb: &mut ModuleBuilder) -> BResult<TypeId> {
        match self.cd_fmt() {
            FloatFmt::F32 | FloatFmt::F64 => mb.ty(Type::Float { width: 32 }),
            FloatFmt::Half => mb.ty(Type::Float { width: 16 }),
            FloatFmt::BFloat => mb.ty(Type::BFloat16),
        }
    }

    fn ab_scratch_words(self) -> u32 {
        match self {
            Self::Fp8E4M3ToF32 | Self::Fp8E5M2ToF32 => 64,
            Self::F16ToF32 | Self::F16ToF16 | Self::BF16ToF32 | Self::BF16ToBF16 => 128,
        }
    }

    fn ab_word_stride(self) -> u32 {
        match self {
            Self::Fp8E4M3ToF32 | Self::Fp8E5M2ToF32 => 4,
            Self::F16ToF32 | Self::F16ToF16 | Self::BF16ToF32 | Self::BF16ToBF16 => 8,
        }
    }

    fn cd_scratch_words(self) -> u32 {
        match self.cd_fmt() {
            FloatFmt::F32 | FloatFmt::F64 => 256,
            FloatFmt::Half | FloatFmt::BFloat => 128,
        }
    }
}

/// How the stride of a direct `16×16` load/store is supplied (in element units).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirectStride {
    Const(u32),
    Runtime { desc: Desc, lane: u32 },
}

/// How the base byte offset of `q00` (`origin`) is added on top of `q00`'s pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirectOrigin {
    ConstBytes(u32),
    Runtime {
        stride: Desc,
        origin: Desc,
        elem_bytes: u32,
    },
}

/// Backing storage for a direct `16×16` cooperative matrix load or store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirectMemTarget {
    Workgroup {
        ptr00: LocalPtr,
        floats: bool,
    },
    Psb {
        ptr00: ValueId,
        slot_idx: usize,
        root: u32,
        start: i64,
        /// `true` -> `OpConvertUToPtr` to element type (`f32`/`f16`/`bf16`), stride in elements.
        /// `false` -> `OpConvertUToPtr` to `u32`, stride in `u32` words (`E / 2`).
        use_elem_ptr: bool,
    },
    View {
        ptr00: ValueId,
        slot_idx: usize,
        /// `true` -> `StorageBuffer { u16[] }` narrow view (2-byte `f16`/`bf16`), stride in elements.
        /// `false` -> `StorageBuffer { u32[] }` word view (4-byte `f32`), stride in words.
        use_u16_view: bool,
    },
}

/// Fully analyzed direct `16×16` memory load or store descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirectMem {
    pub target: DirectMemTarget,
    pub layout: CoopMatrixLayout,
    pub stride: DirectStride,
    pub origin: DirectOrigin,
    pub cell: FloatFmt,
}

/// A scheduled direct `16×16` `OpCooperativeMatrixLoadKHR` emitted at `emit_at`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DirectLoadOp {
    pub block: BlockId,
    pub emit_at: InstId,
    pub insts: [InstId; 4],
    pub vals: [ValueId; 4],
    pub fmt: WmmaFormat,
    pub use_kind: CoopMatrixUse,
    pub mem: DirectMem,
    /// When `true`, store into a `Function`-storage `OpVariable` so dominating cross-block or
    /// cross-segment consumers can read it safely.
    pub spill_to_var: bool,
}

/// Where an `A` or `B` `16×16` operand comes from when emitting a WMMA quad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OperandSrc {
    Direct(usize),
    StagedLds([ValueId; 4]),
}

/// How an accumulator (`C`) is obtained before the first WMMA quad of a chain/loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AccInit {
    /// Constant zero (`OpConstantNull %coop_acc_ty`).
    Zero,
    /// Uniform scalar splat (`OpCompositeConstruct %coop_acc_ty %scalar`).
    Splat(ValueId),
    /// Cached direct load (`DirectLoadOp` index).
    DirectLoad(usize),
    /// Re-stage 4 `<64 x T>` fragments via per-simdgroup LDS scratch.
    StagedLds([ValueId; 4]),
}

/// Where a WMMA quad gets its `C` input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QuadAccIn {
    Init(AccInit),
    PrevQuad(usize),
    LoopVar(usize),
}

/// What a WMMA quad does with its `D` output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QuadAccOut {
    /// Kept in transient `EmitCx.wmma.quad_results` for a later quad or direct store in the same block.
    KeepTransient,
    /// Stored back into persistent `LoopAcc` variable `acc_id`.
    StoreLoopVar(usize),
    /// Unpacked via LDS scratch into 4 `<64 x T>` fragments right at `emit_at`.
    UnpackToFragments,
}

/// One coalesced `16×16×16` `OpCooperativeMatrixMulAddKHR` quad in block `block`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WmmaQuad {
    pub block: BlockId,
    pub emit_at: InstId,
    pub fmt: WmmaFormat,
    pub a: OperandSrc,
    pub b: OperandSrc,
    pub c: QuadAccIn,
    pub out: QuadAccOut,
    pub m0_insts: [InstId; 4],
    pub m1_insts: [InstId; 4],
    pub bridge_insts: Vec<InstId>,
    pub d_vals: [ValueId; 4],
}

/// Where a direct `16×16` `OpCooperativeMatrixStoreKHR` reads its cooperative matrix value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StoreSrc {
    Quad(usize),
    LoopVar(usize),
}

/// A scheduled direct `16×16` `OpCooperativeMatrixStoreKHR` emitted at `emit_at`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DirectStoreOp {
    pub block: BlockId,
    pub emit_at: InstId,
    pub insts: [InstId; 4],
    pub fmt: WmmaFormat,
    pub src: StoreSrc,
    pub mem: DirectMem,
}

/// How a persistent loop-carried accumulator is consumed after exiting the loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LoopExit {
    /// Consumed solely by a `DirectStoreOp` in `block` (no LDS unpack needed).
    DirectStore { block: BlockId, vals: [ValueId; 4] },
    /// Unpacked into 4 `<64 x T>` fragments at the top of `block` via LDS scratch.
    UnpackAtEntry { block: BlockId, vals: [ValueId; 4] },
}

/// A persistent loop-carried `Function`-storage `OpTypeCooperativeMatrixKHR` accumulator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LoopAcc {
    pub fmt: WmmaFormat,
    pub pred_init: BlockId,
    pub init: AccInit,
    pub init_vals: [ValueId; 4],
    pub header: BlockId,
    pub loop_blocks: BTreeSet<BlockId>,
    pub phis: [ValueId; 4],
    pub back_vals: [ValueId; 4],
    pub exit_phis: Option<[ValueId; 4]>,
    pub exit: Option<LoopExit>,
}

/// Complete per-function WMMA coalescing plan attached to [`super::SimdPlan`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WmmaPlan {
    pub quads: Vec<WmmaQuad>,
    pub direct_loads: Vec<DirectLoadOp>,
    pub direct_stores: Vec<DirectStoreOp>,
    pub loop_accs: Vec<LoopAcc>,
    /// Per-simdgroup `u32` scratch words: `0`, `128` (512 B/sg), or `256` (1024 B/sg).
    pub scratch_words_per_sg: u32,
    /// Optional cap on concurrent scratch slots (`alloc_slots = min(num_sg, cap)`), keeping total
    /// workgroup memory within `maxComputeSharedMemorySize` while running at full subgroup speed
    /// whenever `num_sg <= cap`.
    pub scratch_slot_cap: Option<u32>,
    pub suppressed_insts: BTreeSet<InstId>,
    pub suppressed_phis: BTreeSet<ValueId>,
    pub skip_imports: BTreeSet<(BlockId, ValueId)>,
    pub load_at: BTreeMap<InstId, Vec<usize>>,
    pub quad_at: BTreeMap<InstId, usize>,
    pub store_at: BTreeMap<InstId, usize>,
    pub init_at_end: BTreeMap<BlockId, Vec<usize>>,
    pub unpack_at_entry: BTreeMap<BlockId, Vec<usize>>,
}

impl WmmaPlan {
    pub(crate) fn is_empty(&self) -> bool {
        self.quads.is_empty()
    }

    pub(crate) fn is_suppressed_phi(&self, v: ValueId) -> bool {
        self.suppressed_phis.contains(&v)
    }

    pub(crate) fn skip_import(&self, b: BlockId, v: ValueId) -> bool {
        self.skip_imports.contains(&(b, v))
    }
}

/// Module-scope declarations owned by WMMA coalescing (per-simdgroup scratch + `SubgroupId`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WmmaDecl {
    pub scratch: Option<GlobalId>,
    pub subgroup_id: Option<GlobalId>,
    pub num_sg: Option<ConstId>,
}

/// Per-function / per-block emission state carried on [`EmitCx`].
#[derive(Clone, Debug, Default)]
pub(crate) struct WmmaEmitState {
    /// Persistent `Function`-storage `OpVariable` per `LoopAcc` index.
    acc_vars: BTreeMap<usize, VarId>,
    /// Persistent `Function`-storage `OpVariable` per cross-block/cross-segment `DirectLoadOp`.
    load_vars: BTreeMap<usize, VarId>,
    /// Transient `DirectLoadOp` results in the open block/segment.
    direct_loads: BTreeMap<usize, SValue>,
    /// Transient `WmmaQuad` results in the open block/segment.
    quad_results: BTreeMap<usize, SValue>,
}

impl WmmaEmitState {
    pub(crate) fn open_block(&mut self) {
        self.direct_loads.clear();
        self.quad_results.clear();
    }
}

/// Result of [`try_emit_inst`] for one AIR instruction in `Emitter::emit_seq`.
pub(crate) enum WmmaEmitResult {
    NotHandled,
    Handled(Vec<(ValueId, SValue)>),
}

// ============================================================================
// Planning (called in `lower::select` right after `access::local::choose_words`)
// ============================================================================

/// One K-paired `8×8` MAC (`m0` for `k=0..7`, `m1` for `k=8..15`).
#[derive(Clone, Copy, Debug)]
struct KPair {
    m0_inst: InstId,
    m1_inst: InstId,
    m1_val: ValueId,
    m1_pos: usize,
    fmt: WmmaFormat,
    /// Effective operand `ValueId`s for grid/direct-load matching (may unwrap cross-block `fpext`).
    a: [ValueId; 2],
    b: [ValueId; 2],
    /// Safe in-block operand `ValueId`s if falling back to `OperandSrc::StagedLds`.
    a_staged: [ValueId; 2],
    b_staged: [ValueId; 2],
    c_in: ValueId,
    /// `fpext <64 x f16|bf16> to <64 x f32>` wrappers stripped from `m0`/`m1` A/B
    /// (`(fpext_val, fpext_inst, same_block)`).
    stripped_fpexts: [Option<(ValueId, InstId, bool)>; 4],
    /// Intermediate `<64> -> <2> -> <64>` pack/unpack instructions bridging `m0 -> m1`
    /// (suppressed together with `m0` when the quad is emitted).
    bridge_insts: [Option<InstId>; 4],
}

/// Canonical pointer decomposition: `(root, dynamic_terms, const_byte_offset)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PtrRoot {
    TgConst,
    TgVal(ValueId),
    BufVal(ValueId),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DecompPtr {
    root: PtrRoot,
    terms: BTreeMap<(ValueId, IndexForm), u32>,
    konst: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PtrDiff {
    terms: BTreeMap<(ValueId, IndexForm), u32>,
    konst: u32,
}

fn is_uniform_block(cx: &SelectCx<'_>, b: BlockId) -> bool {
    cx.families
        .simd
        .predication
        .as_ref()
        .is_none_or(|p| p.is_uniform(b))
}

/// Count how many predicated `sync` instructions precede each instruction in `b` (all 0 when
/// unpredicated).
fn block_sync_segs(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    b: BlockId,
) -> (BTreeMap<InstId, usize>, usize) {
    let mut segs = BTreeMap::new();
    let Some(pred) = cx.families.simd.predication.as_ref() else {
        return (segs, 0);
    };
    let Some(blk) = cx.body.blocks.get(b) else {
        return (segs, 0);
    };
    let mut cur = 0usize;
    for id in blk.inst_ids() {
        segs.insert(id, cur);
        let is_sync = cx
            .values
            .inst(id)
            .and_then(|v| strategy.get(v.index()))
            .and_then(Option::as_ref)
            .is_some_and(|s| pred.is_sync(s));
        if is_sync {
            cur += 1;
        }
    }
    (segs, cur)
}

/// Standard iterative dominator sets (`doms[b]` = set of blocks dominating `b`).
fn compute_doms(
    cx: &SelectCx<'_>,
    preds: &BTreeMap<BlockId, Vec<BlockId>>,
) -> BTreeMap<BlockId, BTreeSet<BlockId>> {
    let mut order: Vec<BlockId> = Vec::new();
    let mut visited: BTreeSet<BlockId> = BTreeSet::new();
    if let Some((entry, _)) = cx.body.blocks.iter().next() {
        let mut stack = vec![entry];
        while let Some(b) = stack.pop() {
            if !visited.insert(b) {
                continue;
            }
            order.push(b);
            for s in cx.body.successors(b) {
                if !visited.contains(&s) {
                    stack.push(s);
                }
            }
        }
    }
    let all: BTreeSet<BlockId> = order.iter().copied().collect();
    let mut doms: BTreeMap<BlockId, BTreeSet<BlockId>> = BTreeMap::new();
    for (i, &b) in order.iter().enumerate() {
        if i == 0 {
            let mut s = BTreeSet::new();
            s.insert(b);
            doms.insert(b, s);
        } else {
            doms.insert(b, all.clone());
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().skip(1) {
            let Some(ps) = preds.get(&b) else {
                continue;
            };
            let mut iter = ps.iter().filter_map(|p| doms.get(p));
            let Some(first) = iter.next() else {
                continue;
            };
            let mut next = first.clone();
            for other in iter {
                next.retain(|x| other.contains(x));
            }
            next.insert(b);
            if doms.get(&b) != Some(&next) {
                doms.insert(b, next);
                changed = true;
            }
        }
    }
    doms
}

fn dominates(doms: &BTreeMap<BlockId, BTreeSet<BlockId>>, a: BlockId, b: BlockId) -> bool {
    doms.get(&b).is_some_and(|s| s.contains(&a))
}

/// Natural loop blocks for backedge `latch -> header`.
fn natural_loop(
    header: BlockId,
    latch: BlockId,
    preds: &BTreeMap<BlockId, Vec<BlockId>>,
) -> BTreeSet<BlockId> {
    let mut loop_blocks = BTreeSet::new();
    loop_blocks.insert(header);
    if latch == header {
        return loop_blocks;
    }
    let mut stack = vec![latch];
    loop_blocks.insert(latch);
    while let Some(b) = stack.pop() {
        if let Some(ps) = preds.get(&b) {
            for &p in ps {
                if loop_blocks.insert(p) {
                    stack.push(p);
                }
            }
        }
    }
    loop_blocks
}

/// Verify `body_blk` cannot loop back to itself inside `loop_blocks \ {header}` (executes at most
/// once per iteration of `header`).
fn body_is_single_exec_per_trip(
    cx: &SelectCx<'_>,
    header: BlockId,
    body_blk: BlockId,
    loop_blocks: &BTreeSet<BlockId>,
) -> bool {
    if body_blk == header {
        return true;
    }
    let mut seen: BTreeSet<BlockId> = BTreeSet::new();
    let mut stack: Vec<BlockId> = Vec::new();
    for s in cx.body.successors(body_blk) {
        if s == body_blk {
            return false;
        }
        if s != header && loop_blocks.contains(&s) && seen.insert(s) {
            stack.push(s);
        }
    }
    while let Some(b) = stack.pop() {
        for s in cx.body.successors(b) {
            if s == body_blk {
                return false;
            }
            if s != header && loop_blocks.contains(&s) && seen.insert(s) {
                stack.push(s);
            }
        }
    }
    true
}

/// Verify `body_blk` cannot exit `loop_blocks` without first passing through `header`.
fn body_cannot_exit_before_header(
    cx: &SelectCx<'_>,
    header: BlockId,
    body_blk: BlockId,
    loop_blocks: &BTreeSet<BlockId>,
) -> bool {
    let mut seen: BTreeSet<BlockId> = BTreeSet::new();
    let mut stack = vec![body_blk];
    seen.insert(body_blk);
    while let Some(b) = stack.pop() {
        for s in cx.body.successors(b) {
            if !loop_blocks.contains(&s) {
                return false;
            }
            if s != header && seen.insert(s) {
                stack.push(s);
            }
        }
    }
    true
}

fn max_simdgroups(cx: &SelectCx<'_>) -> u64 {
    let device_max = u64::from(
        cx.profile
            .fields()
            .limits
            .max_compute_work_group_invocations
            .max(32),
    );
    let kernel_max = match cx.entry.ep.stage {
        crate::air::abi::Stage::Kernel {
            max_total_threads,
            work_group_size,
        } => {
            let mut cap = device_max;
            if let Some(m) = max_total_threads.filter(|&m| m > 0) {
                cap = cap.min(u64::from(m));
            }
            if let Some([x, y, z]) = work_group_size {
                let prod = u64::from(x)
                    .saturating_mul(u64::from(y))
                    .saturating_mul(u64::from(z));
                if prod > 0 {
                    cap = cap.min(prod);
                }
            }
            cap
        }
        _ => device_max,
    };
    kernel_max.div_ceil(32).max(1)
}

fn matrix_strategy(strategy: &[Option<Strategy>], v: ValueId) -> Option<&MatrixStrategy> {
    match strategy.get(v.index()).and_then(Option::as_ref) {
        Some(Strategy::Simd(SimdStrategy::Matrix(m))) => Some(m),
        _ => None,
    }
}

/// Conservative address-space-aware check: could `inst` mutate memory aliasing `target_is_tg`,
/// issue a barrier/atomic, or call an opaque fn?
fn may_interfere_memory(inst: &Inst, strategy: Option<&Strategy>, target_is_tg: bool) -> bool {
    if matches!(
        inst.kind,
        InstKind::AtomicRmw { .. } | InstKind::CmpXchg { .. }
    ) {
        return true;
    }
    match strategy {
        Some(
            Strategy::Arith(_)
            | Strategy::MemoryModel(MemoryModelStrategy::NoFence)
            | Strategy::Simd(
                SimdStrategy::Matrix(
                    MatrixStrategy::Load(_) | MatrixStrategy::Fill(_) | MatrixStrategy::Mac(_),
                )
                | SimdStrategy::Group(_)
                | SimdStrategy::Width(_)
                | SimdStrategy::VectorVote { .. }
                | SimdStrategy::Assumed,
            )
            | Strategy::Access(
                AccessStrategy::Pointer(_)
                | AccessStrategy::Load(_)
                | AccessStrategy::Blob(_)
                | AccessStrategy::Table(_)
                | AccessStrategy::Handle(_)
                | AccessStrategy::Value(_)
                | AccessStrategy::AbsentRead(_)
                | AccessStrategy::Local(
                    LocalStrategy::Alloca { .. }
                    | LocalStrategy::Gep { .. }
                    | LocalStrategy::Copy { .. }
                    | LocalStrategy::Select { .. }
                    | LocalStrategy::Compare { .. }
                    | LocalStrategy::NullCompare { .. }
                    | LocalStrategy::Load(_)
                    | LocalStrategy::TypedLoad(_),
                ),
            ),
        ) => false,
        Some(Strategy::Access(AccessStrategy::Local(LocalStrategy::Store(la)))) => {
            if la.arena == Arena::Private {
                return false;
            }
            !(!target_is_tg && la.arena == Arena::Threadgroup)
        }
        Some(Strategy::Access(AccessStrategy::Local(LocalStrategy::TypedStore(ta)))) => {
            if matches!(ta.home, Home::Alloca(_)) {
                return false;
            }
            !(!target_is_tg && matches!(ta.home, Home::Shared(_)))
        }
        Some(Strategy::Access(AccessStrategy::Store(_))) => !target_is_tg,
        Some(Strategy::Simd(SimdStrategy::Matrix(MatrixStrategy::Store(blk)))) => match blk.end {
            Endpoint::Buffer(_) => !target_is_tg,
            Endpoint::Arena(LocalAccess {
                arena: Arena::Private,
                ..
            }) => false,
            Endpoint::Arena(LocalAccess {
                arena: Arena::Threadgroup,
                ..
            }) => target_is_tg,
            _ => true,
        },
        _ => true,
    }
}

/// Conservative check: could `inst` read OR write memory or synchronize (for reordering stores)?
fn may_touch_memory(inst: &Inst, strategy: Option<&Strategy>) -> bool {
    if matches!(
        inst.kind,
        InstKind::Load { .. }
            | InstKind::Store { .. }
            | InstKind::AtomicRmw { .. }
            | InstKind::CmpXchg { .. }
            | InstKind::Fence(_)
    ) {
        return true;
    }
    !matches!(
        strategy,
        Some(
            Strategy::Arith(_)
                | Strategy::MemoryModel(MemoryModelStrategy::NoFence)
                | Strategy::Simd(
                    SimdStrategy::Matrix(MatrixStrategy::Fill(_) | MatrixStrategy::Mac(_))
                        | SimdStrategy::Group(_)
                        | SimdStrategy::Width(_)
                        | SimdStrategy::VectorVote { .. }
                        | SimdStrategy::Assumed,
                )
                | Strategy::Access(
                    AccessStrategy::Pointer(_)
                        | AccessStrategy::Value(_)
                        | AccessStrategy::Local(
                            LocalStrategy::Alloca { .. }
                                | LocalStrategy::Gep { .. }
                                | LocalStrategy::Copy { .. }
                                | LocalStrategy::Select { .. }
                                | LocalStrategy::Compare { .. }
                                | LocalStrategy::NullCompare { .. },
                        ),
                )
        )
    )
}

/// Decompose a threadgroup `LocalPtr` into `(root, dyn_terms, const_byte_offset)`.
fn decomp_tg_ptr(cx: &SelectCx<'_>, strategy: &[Option<Strategy>], p: LocalPtr) -> DecompPtr {
    let mut terms: BTreeMap<(ValueId, IndexForm), u32> = BTreeMap::new();
    let mut konst = 0u32;
    let mut cur = p;
    let mut depth = 0u32;
    loop {
        if depth > 32 {
            break;
        }
        depth += 1;
        match cur {
            LocalPtr::Offset(o) => {
                konst = konst.wrapping_add(o);
                terms.retain(|_, s| *s != 0);
                return DecompPtr {
                    root: PtrRoot::TgConst,
                    terms,
                    konst,
                };
            }
            LocalPtr::Value(v) => {
                if let Some(val @ Value::Const(_)) = value_of_id(cx, v) {
                    if let Some(off) = local::tg_const_offset(cx, val) {
                        konst = konst.wrapping_add(off);
                        terms.retain(|_, s| *s != 0);
                        return DecompPtr {
                            root: PtrRoot::TgConst,
                            terms,
                            konst,
                        };
                    }
                }
                match strategy.get(v.index()).and_then(Option::as_ref) {
                    Some(Strategy::Access(AccessStrategy::Local(LocalStrategy::Copy {
                        of,
                        ..
                    }))) => {
                        cur = *of;
                    }
                    Some(Strategy::Access(AccessStrategy::Local(LocalStrategy::Gep {
                        base,
                        konst: k,
                        terms: ts,
                        ..
                    }))) => {
                        konst = konst.wrapping_add(*k);
                        for &(idx, stride, form) in ts {
                            let e = terms.entry((idx, form)).or_insert(0);
                            *e = e.wrapping_add(stride);
                        }
                        cur = *base;
                    }
                    Some(Strategy::Access(AccessStrategy::Local(LocalStrategy::Alloca {
                        offset,
                        ..
                    }))) => {
                        konst = konst.wrapping_add(*offset);
                        terms.retain(|_, s| *s != 0);
                        return DecompPtr {
                            root: PtrRoot::TgConst,
                            terms,
                            konst,
                        };
                    }
                    Some(Strategy::Access(AccessStrategy::Local(LocalStrategy::Select {
                        t,
                        f,
                        ..
                    }))) if t == f => {
                        cur = *t;
                    }
                    _ => {
                        terms.retain(|_, s| *s != 0);
                        return DecompPtr {
                            root: PtrRoot::TgVal(v),
                            terms,
                            konst,
                        };
                    }
                }
            }
        }
    }
    terms.retain(|_, s| *s != 0);
    DecompPtr {
        root: match cur {
            LocalPtr::Offset(_) => PtrRoot::TgConst,
            LocalPtr::Value(v) => PtrRoot::TgVal(v),
        },
        terms,
        konst,
    }
}

/// Decompose a static-root buffer `ValueId` pointer into `(root, dyn_terms, const_byte_offset)`.
fn decomp_buf_ptr(strategy: &[Option<Strategy>], v: ValueId) -> DecompPtr {
    let mut terms: BTreeMap<(ValueId, IndexForm), u32> = BTreeMap::new();
    let mut konst = 0u32;
    let mut cur = v;
    let mut depth = 0u32;
    while depth < 32 {
        depth += 1;
        match strategy.get(cur.index()).and_then(Option::as_ref) {
            Some(Strategy::Access(AccessStrategy::Pointer(PtrOp::Copy { of }))) => {
                cur = *of;
            }
            Some(Strategy::Access(AccessStrategy::Pointer(PtrOp::Gep(g)))) => {
                konst = konst.wrapping_add(g.konst);
                for &(idx, stride, form) in &g.terms {
                    let e = terms.entry((idx, form)).or_insert(0);
                    *e = e.wrapping_add(stride);
                }
                cur = g.base;
            }
            Some(Strategy::Access(AccessStrategy::Pointer(PtrOp::Select {
                t: PtrSide::Fat(tv),
                f: PtrSide::Fat(fv),
                ..
            }))) if tv == fv => {
                cur = *tv;
            }
            _ => break,
        }
    }
    terms.retain(|_, s| *s != 0);
    DecompPtr {
        root: PtrRoot::BufVal(cur),
        terms,
        konst,
    }
}

fn sub_terms(
    after: &BTreeMap<(ValueId, IndexForm), u32>,
    before: &BTreeMap<(ValueId, IndexForm), u32>,
) -> BTreeMap<(ValueId, IndexForm), u32> {
    let mut out = after.clone();
    for (&k, &v) in before {
        let e = out.entry(k).or_insert(0);
        *e = e.wrapping_sub(v);
    }
    out.retain(|_, s| *s != 0);
    out
}

fn add_diffs(mut a: PtrDiff, b: &PtrDiff) -> PtrDiff {
    a.konst = a.konst.wrapping_add(b.konst);
    for (&k, &v) in &b.terms {
        let e = a.terms.entry(k).or_insert(0);
        *e = e.wrapping_add(v);
    }
    a.terms.retain(|_, s| *s != 0);
    a
}

fn decomp_value(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    is_tg: bool,
    val: Value,
) -> Option<DecompPtr> {
    if is_tg {
        if let Value::Const(_) = val {
            let off = local::tg_const_offset(cx, val)?;
            return Some(DecompPtr {
                root: PtrRoot::TgConst,
                terms: BTreeMap::new(),
                konst: off,
            });
        }
        let vid = cx.values.id(val)?;
        Some(decomp_tg_ptr(cx, strategy, LocalPtr::Value(vid)))
    } else {
        let vid = cx.values.id(val)?;
        Some(decomp_buf_ptr(strategy, vid))
    }
}

/// Compute `di - d0` when `d0` and `di` share the same root OR derive from parallel `Select`s
/// (same condition) or parallel loop-stepped `Phi`s (same block, same induction stride, constant
/// offset between initializers).
fn decomp_diff(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    is_tg: bool,
    d0: &DecompPtr,
    di: &DecompPtr,
    depth: u32,
    visited_phis: &mut BTreeSet<(ValueId, ValueId)>,
) -> Option<PtrDiff> {
    let local_delta = PtrDiff {
        terms: sub_terms(&di.terms, &d0.terms),
        konst: di.konst.wrapping_sub(d0.konst),
    };
    if d0.root == di.root {
        return Some(local_delta);
    }
    if depth == 0 {
        return None;
    }
    let (v0, vi) = match (&d0.root, &di.root) {
        (PtrRoot::TgVal(a), PtrRoot::TgVal(b)) if is_tg => (*a, *b),
        (PtrRoot::BufVal(a), PtrRoot::BufVal(b)) if !is_tg => (*a, *b),
        _ => return None,
    };

    // Case 1: Parallel `Select`s with the exact same condition.
    if is_tg {
        if let (
            Some(Strategy::Access(AccessStrategy::Local(LocalStrategy::Select {
                c: c0,
                t: t0,
                f: f0,
                ..
            }))),
            Some(Strategy::Access(AccessStrategy::Local(LocalStrategy::Select {
                c: ci,
                t: ti,
                f: fi,
                ..
            }))),
        ) = (
            strategy.get(v0.index()).and_then(Option::as_ref),
            strategy.get(vi.index()).and_then(Option::as_ref),
        ) {
            if c0 == ci {
                let dt0 = decomp_tg_ptr(cx, strategy, *t0);
                let dti = decomp_tg_ptr(cx, strategy, *ti);
                let df0 = decomp_tg_ptr(cx, strategy, *f0);
                let dfi = decomp_tg_ptr(cx, strategy, *fi);
                let dt = decomp_diff(cx, strategy, true, &dt0, &dti, depth - 1, visited_phis)?;
                let df = decomp_diff(cx, strategy, true, &df0, &dfi, depth - 1, visited_phis)?;
                if dt == df {
                    return Some(add_diffs(dt, &local_delta));
                }
            }
        }
    } else if let (
        Some(Strategy::Access(AccessStrategy::Pointer(PtrOp::Select {
            c: c0,
            t: PtrSide::Fat(t0),
            f: PtrSide::Fat(f0),
        }))),
        Some(Strategy::Access(AccessStrategy::Pointer(PtrOp::Select {
            c: ci,
            t: PtrSide::Fat(ti),
            f: PtrSide::Fat(fi),
        }))),
    ) = (
        strategy.get(v0.index()).and_then(Option::as_ref),
        strategy.get(vi.index()).and_then(Option::as_ref),
    ) {
        if c0 == ci {
            let dt0 = decomp_buf_ptr(strategy, *t0);
            let dti = decomp_buf_ptr(strategy, *ti);
            let df0 = decomp_buf_ptr(strategy, *f0);
            let dfi = decomp_buf_ptr(strategy, *fi);
            let dt = decomp_diff(cx, strategy, false, &dt0, &dti, depth - 1, visited_phis)?;
            let df = decomp_diff(cx, strategy, false, &df0, &dfi, depth - 1, visited_phis)?;
            if dt == df {
                return Some(add_diffs(dt, &local_delta));
            }
        }
    }

    // Case 2: Parallel loop-stepped `Phi`s (e.g. LLVM LSR / double-buffered TG pointers).
    let (Some(Value::Inst(id0)), Some(Value::Inst(idi))) =
        (value_of_id(cx, v0), value_of_id(cx, vi))
    else {
        return None;
    };
    let (
        Some(Inst {
            kind: InstKind::Phi { incoming: inc0, .. },
            ..
        }),
        Some(Inst {
            kind: InstKind::Phi { incoming: inci, .. },
            ..
        }),
    ) = (cx.body.insts.get(id0), cx.body.insts.get(idi))
    else {
        return None;
    };
    if inc0.is_empty() || inc0.len() != inci.len() {
        return None;
    }
    if !visited_phis.insert((v0, vi)) {
        return None;
    }
    let root_diff = (|| -> Option<PtrDiff> {
        let mut agreed: Option<PtrDiff> = None;
        for &(val0, from0) in inc0.iter() {
            let &(vali, _) = inci.iter().find(|&&(_, fromi)| fromi == from0)?;
            let e0 = decomp_value(cx, strategy, is_tg, val0)?;
            let ei = decomp_value(cx, strategy, is_tg, vali)?;
            if e0.root == d0.root && ei.root == di.root {
                // Self-induction backedge: both phis must advance by the exact same step.
                if e0.konst != ei.konst || e0.terms != ei.terms {
                    return None;
                }
                continue;
            }
            let ed = decomp_diff(cx, strategy, is_tg, &e0, &ei, depth - 1, visited_phis)?;
            match &agreed {
                None => agreed = Some(ed),
                Some(prev) if prev == &ed => {}
                Some(_) => return None,
            }
        }
        agreed
    })();
    visited_phis.remove(&(v0, vi));
    root_diff.map(|rd| add_diffs(rd, &local_delta))
}

/// Prove that a threadgroup or buffer pointer `v` is a multiple of 4 bytes from its arena/slot base.
fn is_ptr_aligned4(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    root: &PtrRoot,
    terms: &BTreeMap<(ValueId, IndexForm), u32>,
    konst: u32,
    visited: &mut BTreeSet<ValueId>,
) -> bool {
    if !konst.is_multiple_of(4) || terms.values().any(|s| !s.is_multiple_of(4)) {
        return false;
    }
    match *root {
        PtrRoot::TgConst => true,
        PtrRoot::TgVal(v) => is_val_aligned4(cx, strategy, v, true, visited),
        PtrRoot::BufVal(v) => is_val_aligned4(cx, strategy, v, false, visited),
    }
}

fn is_val_aligned4(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    v: ValueId,
    is_tg: bool,
    visited: &mut BTreeSet<ValueId>,
) -> bool {
    if !visited.insert(v) {
        // Loop-carried phi self-cycle: aligned if all non-cyclic edges are aligned.
        return true;
    }
    // Check `LocalStrategy::Select` / `PtrOp::Select` first.
    if is_tg {
        if let Some(Strategy::Access(AccessStrategy::Local(LocalStrategy::Select {
            t, f, ..
        }))) = strategy.get(v.index()).and_then(Option::as_ref)
        {
            let dt = decomp_tg_ptr(cx, strategy, *t);
            let df = decomp_tg_ptr(cx, strategy, *f);
            return is_ptr_aligned4(cx, strategy, &dt.root, &dt.terms, dt.konst, visited)
                && is_ptr_aligned4(cx, strategy, &df.root, &df.terms, df.konst, visited);
        }
    } else if let Some(Strategy::Access(AccessStrategy::Pointer(PtrOp::Select { t, f, .. }))) =
        strategy.get(v.index()).and_then(Option::as_ref)
    {
        let side_ok = |side: PtrSide, vis: &mut BTreeSet<ValueId>| -> bool {
            match side {
                PtrSide::Fat(sv) => {
                    let ds = decomp_buf_ptr(strategy, sv);
                    is_ptr_aligned4(cx, strategy, &ds.root, &ds.terms, ds.konst, vis)
                }
                PtrSide::Null => true,
                PtrSide::Blob(_) => false,
            }
        };
        return side_ok(*t, visited) && side_ok(*f, visited);
    }

    // Check if `v` is a kernel parameter (`[[threadgroup(n)]]` is 16-byte aligned; `[[buffer(n)]]`
    // base Metal offset is 0, which is 4-byte aligned), constant, or Phi.
    if let Some(val) = value_of_id(cx, v) {
        match val {
            Value::Arg(_) => return true,
            Value::Const(_) => {
                if is_tg {
                    return local::tg_const_offset(cx, val).is_some_and(|o| o.is_multiple_of(4));
                }
                return true;
            }
            Value::Inst(id) => {
                if let Some(inst) = cx.body.insts.get(id) {
                    if let InstKind::Phi { incoming, .. } = &inst.kind {
                        return !incoming.is_empty()
                            && incoming.iter().all(|&(inc, _)| {
                                let Some(d) = decomp_value(cx, strategy, is_tg, inc) else {
                                    return false;
                                };
                                is_ptr_aligned4(cx, strategy, &d.root, &d.terms, d.konst, visited)
                            });
                    }
                }
            }
        }
    }
    false
}

/// Map a `ValueId` back to its `Value` (`Arg`, `Inst`, or `Const`).
fn value_of_id(cx: &SelectCx<'_>, v: ValueId) -> Option<Value> {
    cx.values.value(v)
}

/// Inspect a runtime `<2 x i64>` stride descriptor built via `insertelement`:
/// returns `Some((CoopMatrixLayout, stride_lane, runtime_scalar_val))` when one lane is constant
/// `1` and the other lane is a runtime scalar value.
fn inspect_runtime_stride(
    cx: &SelectCx<'_>,
    desc: Desc,
) -> Option<(CoopMatrixLayout, u32, ValueId)> {
    let Desc::Value { id, .. } = desc else {
        return None;
    };
    let mut lanes: [Option<Value>; 2] = [None, None];
    let mut cur = value_of_id(cx, id)?;
    for _ in 0..8 {
        match cur {
            Value::Inst(inst_id) => {
                let inst = cx.body.insts.get(inst_id)?;
                match &inst.kind {
                    InstKind::InsertElement { vec, elt, idx } => {
                        if let Some(LoweredConst::Scalar { bits, .. }) = cx.constant(*idx) {
                            if let Some(slot) =
                                usize::try_from(bits).ok().and_then(|i| lanes.get_mut(i))
                            {
                                if slot.is_none() {
                                    *slot = Some(*elt);
                                }
                            }
                        }
                        cur = *vec;
                    }
                    _ => break,
                }
            }
            Value::Const(_) => {
                if let Some(LoweredConst::Vector { lanes: kl, .. }) = cx.constant(cur) {
                    for (slot, &val) in lanes.iter_mut().zip(kl.iter()) {
                        if slot.is_none() && val == 1 {
                            // Represent constant 1 directly via the original vector const.
                            *slot = Some(cur);
                        }
                    }
                }
                break;
            }
            Value::Arg(_) => break,
        }
    }
    let is_const_one = |lane_idx: usize, v: Option<Value>| -> bool {
        match v {
            Some(val) => match cx.constant(val) {
                Some(LoweredConst::Scalar { bits, .. }) => bits == 1,
                Some(LoweredConst::Vector { lanes: kl, .. }) => {
                    kl.get(lane_idx).copied() == Some(1)
                }
                _ => false,
            },
            None => false,
        }
    };
    if is_const_one(0, lanes[0]) {
        let ldm = lanes[1].and_then(|v| cx.values.id(v))?;
        return Some((CoopMatrixLayout::RowMajor, 1, ldm));
    }
    if is_const_one(1, lanes[1]) {
        let ldm = lanes[0].and_then(|v| cx.values.id(v))?;
        return Some((CoopMatrixLayout::ColumnMajor, 0, ldm));
    }
    None
}

/// Strip `zext`/`sext` from an `i64` scalar value back to its `i32` base (if any) so it matches
/// GEP `terms` normalized by `lower::access::index`.
fn strip_int_ext(cx: &SelectCx<'_>, v: ValueId) -> ValueId {
    if let Some(Value::Inst(id)) = value_of_id(cx, v) {
        if let Some(inst) = cx.body.insts.get(id) {
            if let InstKind::Cast {
                op: crate::air::ir::CastOp::ZExt | crate::air::ir::CastOp::SExt,
                v: val,
            } = &inst.kind
            {
                if let Some(src) = cx.values.id(*val) {
                    return src;
                }
            }
        }
    }
    v
}

/// Analyze whether 4 `matrix::Block`s `[q00, q01, q10, q11]` (in top-left, top-right, bottom-left,
/// bottom-right order) form a single direct `16×16` `OpCooperativeMatrix{Load,Store}KHR`.
fn analyze_direct_mem(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    slots: &[Option<SlotChoice>],
    blocks: [&Block; 4],
) -> Option<DirectMem> {
    let cell = blocks[0].cell;
    if blocks.iter().any(|b| b.cell != cell) {
        return None;
    }
    let eb = u32::from(cell.bits() / 8);
    if eb != 2 && eb != 4 {
        return None;
    }
    let features = &cx.profile.fields().enabled.features;
    let has_storage_16bit = features.contains(&VkFeature::StorageBuffer16BitAccess);

    // 1. Validate uniform backing storage and decompose all 4 pointers.
    let (target, decomps): (DirectMemTarget, [DecompPtr; 4]) = match &blocks[0].end {
        Endpoint::Arena(LocalAccess {
            arena: Arena::Threadgroup,
            contained: false,
            volatile: false,
            ptr: ptr00,
            ..
        }) => {
            let tg = cx.families.access.local.tg.as_ref()?;
            if tg.tile || tg.fragment.is_some() {
                return None;
            }
            let floats = tg.words == crate::memory::arena::TgWords::Floats;
            let mut ptrs = [LocalPtr::Offset(0); 4];
            for (slot, b) in ptrs.iter_mut().zip(blocks.iter()) {
                let Endpoint::Arena(LocalAccess {
                    arena: Arena::Threadgroup,
                    contained: false,
                    volatile: false,
                    ptr,
                    ..
                }) = b.end
                else {
                    return None;
                };
                *slot = ptr;
            }
            let ds = ptrs.map(|p| decomp_tg_ptr(cx, strategy, p));
            (
                DirectMemTarget::Workgroup {
                    ptr00: *ptr00,
                    floats,
                },
                ds,
            )
        }
        Endpoint::Buffer(Access {
            ptr: ptr00,
            targets,
            null: false,
            blob: false,
            volatile: false,
            coherence: None,
            ..
        }) if targets.len() == 1 => {
            let &[t0] = targets.as_slice() else {
                return None;
            };
            let mut ptrs = [*ptr00; 4];
            for (slot, b) in ptrs.iter_mut().zip(blocks.iter()) {
                let Endpoint::Buffer(Access {
                    ptr,
                    targets: ts,
                    null: false,
                    blob: false,
                    volatile: false,
                    coherence: None,
                    ..
                }) = &b.end
                else {
                    return None;
                };
                let &[t] = ts.as_slice() else {
                    return None;
                };
                if t.slot != t0.slot {
                    return None;
                }
                *slot = *ptr;
            }
            let choice = slots.get(t0.slot).copied().flatten()?;
            let lowering = cx.families.access.slots.get(t0.slot).copied().flatten()?;
            let ds = ptrs.map(|p| decomp_buf_ptr(strategy, p));
            match lowering {
                SlotLowering::Psb { start } => {
                    if cx.families.access.psb_contained
                        || cx.families.access.variable.contains(&choice.slot)
                    {
                        return None;
                    }
                    let use_elem_ptr = eb == 4 || has_storage_16bit;
                    (
                        DirectMemTarget::Psb {
                            ptr00: *ptr00,
                            slot_idx: t0.slot,
                            root: t0.root,
                            start,
                            use_elem_ptr,
                        },
                        ds,
                    )
                }
                SlotLowering::View => {
                    if !cx.families.access.robust_views {
                        return None;
                    }
                    let use_u16_view = match eb {
                        4 => false,
                        2 if Units::storage_on(cx.profile).u16 => true,
                        _ => return None,
                    };
                    (
                        DirectMemTarget::View {
                            ptr00: *ptr00,
                            slot_idx: t0.slot,
                            use_u16_view,
                        },
                        ds,
                    )
                }
            }
        }
        _ => return None,
    };

    let is_tg = matches!(target, DirectMemTarget::Workgroup { .. });
    let needs_word_align = match target {
        DirectMemTarget::Workgroup { .. } => true,
        DirectMemTarget::View { use_u16_view, .. } => !use_u16_view,
        DirectMemTarget::Psb { use_elem_ptr, .. } => !use_elem_ptr,
    };

    // 2. Match `Addressing::Const` or `Addressing::Runtime` geometry.
    match blocks[0].addr {
        Addressing::Const { step, origin: o0 } => {
            let mut origins = [o0; 4];
            for (slot, b) in origins.iter_mut().zip(blocks.iter()) {
                let Addressing::Const { step: s, origin } = b.addr else {
                    return None;
                };
                if s != step {
                    return None;
                }
                *slot = origin;
            }
            let [d0, d1, d2, d3] = &decomps;
            let mut vphis = BTreeSet::new();
            let diff1 = decomp_diff(cx, strategy, is_tg, d0, d1, 8, &mut vphis)?;
            let diff2 = decomp_diff(cx, strategy, is_tg, d0, d2, 8, &mut vphis)?;
            let diff3 = decomp_diff(cx, strategy, is_tg, d0, d3, 8, &mut vphis)?;
            if !diff1.terms.is_empty() || !diff2.terms.is_empty() || !diff3.terms.is_empty() {
                return None;
            }
            let [sx, sy] = step;
            let (layout, elem_stride, col_delta, row_delta) =
                if sx == eb && sy >= eb && sy.is_multiple_of(eb) {
                    (
                        CoopMatrixLayout::RowMajor,
                        sy / eb,
                        8u32.checked_mul(eb)?,
                        8u32.checked_mul(sy)?,
                    )
                } else if sy == eb && sx >= eb && sx.is_multiple_of(eb) {
                    (
                        CoopMatrixLayout::ColumnMajor,
                        sx / eb,
                        8u32.checked_mul(sx)?,
                        8u32.checked_mul(eb)?,
                    )
                } else {
                    return None;
                };

            let [orig0, orig1, orig2, orig3] = origins;
            let off0 = d0.konst.wrapping_add(orig0);
            let d1_bytes = diff1.konst.wrapping_add(orig1.wrapping_sub(orig0));
            let d2_bytes = diff2.konst.wrapping_add(orig2.wrapping_sub(orig0));
            let d3_bytes = diff3.konst.wrapping_add(orig3.wrapping_sub(orig0));
            if d1_bytes != col_delta
                || d2_bytes != row_delta
                || d3_bytes != row_delta.wrapping_add(col_delta)
            {
                return None;
            }
            if needs_word_align {
                if eb == 2 && !elem_stride.is_multiple_of(2) {
                    return None;
                }
                let mut vis = BTreeSet::new();
                if !is_ptr_aligned4(cx, strategy, &d0.root, &d0.terms, off0, &mut vis) {
                    return None;
                }
            }
            Some(DirectMem {
                target,
                layout,
                stride: DirectStride::Const(elem_stride),
                origin: DirectOrigin::ConstBytes(orig0),
                cell,
            })
        }
        Addressing::Runtime {
            stride: s0,
            origin: o0,
        } => {
            // Require all 4 to carry the exact same `stride` descriptor.
            let mut orig_consts = [[0u64; 2]; 4];
            for (slot, b) in orig_consts.iter_mut().zip(blocks.iter()) {
                let Addressing::Runtime { stride, origin } = b.addr else {
                    return None;
                };
                if stride != s0 {
                    return None;
                }
                let Desc::Const(xy) = origin else {
                    return None;
                };
                *slot = xy;
            }
            let (layout, stride_kind, ldm_scalar) = match s0 {
                Desc::Const([sx_e, sy_e]) => {
                    if sx_e == 1 && sy_e >= 1 && sy_e <= u64::from(u32::MAX) {
                        (
                            CoopMatrixLayout::RowMajor,
                            DirectStride::Const(sy_e as u32),
                            None,
                        )
                    } else if sy_e == 1 && sx_e >= 1 && sx_e <= u64::from(u32::MAX) {
                        (
                            CoopMatrixLayout::ColumnMajor,
                            DirectStride::Const(sx_e as u32),
                            None,
                        )
                    } else {
                        return None;
                    }
                }
                Desc::Value { .. } => {
                    let (lay, lane, ldm) = inspect_runtime_stride(cx, s0)?;
                    (
                        lay,
                        DirectStride::Runtime { desc: s0, lane },
                        Some(strip_int_ext(cx, ldm)),
                    )
                }
            };

            // On a 4-byte word-addressed target with 2-byte elements, a runtime stride cannot be
            // statically proven even -> decline direct access so LDS re-staging handles it safely.
            if needs_word_align && eb == 2 {
                match stride_kind {
                    DirectStride::Const(e) if e.is_multiple_of(2) => {}
                    _ => return None,
                }
            }

            let [d0, d1, d2, d3] = &decomps;
            let mut vphis = BTreeSet::new();
            let diff1 = decomp_diff(cx, strategy, is_tg, d0, d1, 8, &mut vphis)?;
            let diff2 = decomp_diff(cx, strategy, is_tg, d0, d2, 8, &mut vphis)?;
            let diff3 = decomp_diff(cx, strategy, is_tg, d0, d3, 8, &mut vphis)?;

            // Subcase A: equivalent pointers, origins at (ox, oy), (ox+8, oy), (ox, oy+8), (ox+8, oy+8).
            let same_ptr = [&diff1, &diff2, &diff3]
                .iter()
                .all(|d| d.konst == 0 && d.terms.is_empty());
            let [ox0, oy0] = orig_consts[0];
            let origins_form_grid = orig_consts[1] == [ox0.wrapping_add(8), oy0]
                && orig_consts[2] == [ox0, oy0.wrapping_add(8)]
                && orig_consts[3] == [ox0.wrapping_add(8), oy0.wrapping_add(8)];

            if same_ptr && origins_form_grid {
                if needs_word_align {
                    // Verify base pointer is 4-byte aligned and origin displacement is 4-byte aligned.
                    let mut vis = BTreeSet::new();
                    if !is_ptr_aligned4(cx, strategy, &d0.root, &d0.terms, d0.konst, &mut vis) {
                        return None;
                    }
                    if eb == 2 && (!ox0.is_multiple_of(2) || !oy0.is_multiple_of(2)) {
                        return None;
                    }
                }
                return Some(DirectMem {
                    target,
                    layout,
                    stride: stride_kind,
                    origin: DirectOrigin::Runtime {
                        stride: s0,
                        origin: o0,
                        elem_bytes: eb,
                    },
                    cell,
                });
            }

            // Subcase B: identical origins, GEP/Phi/Select-displaced pointers matching `8*eb` and `8*eb*ldm`.
            let same_origin = orig_consts.iter().all(|&o| o == orig_consts[0]);
            if same_origin {
                let ldm = ldm_scalar?;
                let step8 = 8u32.checked_mul(eb)?;
                let (diff_unit, diff_stride) = match layout {
                    CoopMatrixLayout::RowMajor => (&diff1, &diff2),
                    CoopMatrixLayout::ColumnMajor => (&diff2, &diff1),
                };
                // Unit-stepped neighbor: +8*eb const bytes, identical dyn terms.
                if !diff_unit.terms.is_empty() || diff_unit.konst != step8 {
                    return None;
                }
                // Stride-stepped neighbor: 0 const bytes, +8*eb on a term whose ValueId is `ldm`.
                if diff_stride.konst != 0 {
                    return None;
                }
                let matched_form = find_single_term_in_diff(cx, &diff_stride.terms, ldm, step8)?;
                // Diagonal neighbor: +8*eb const bytes AND +(ldm, matched_form, 8*eb).
                if diff3.konst != step8
                    || find_single_term_in_diff(cx, &diff3.terms, ldm, step8) != Some(matched_form)
                {
                    return None;
                }
                if needs_word_align {
                    let mut vis = BTreeSet::new();
                    if !is_ptr_aligned4(cx, strategy, &d0.root, &d0.terms, d0.konst, &mut vis) {
                        return None;
                    }
                    if eb == 2 && (!ox0.is_multiple_of(2) || !oy0.is_multiple_of(2)) {
                        return None;
                    }
                }
                return Some(DirectMem {
                    target,
                    layout,
                    stride: stride_kind,
                    origin: DirectOrigin::Runtime {
                        stride: s0,
                        origin: o0,
                        elem_bytes: eb,
                    },
                    cell,
                });
            }

            None
        }
    }
}

/// Unfold constant-scale `shl` / `mul` and integer widening (`zext` / `sext`) on a GEP index
/// operand so `(shl ldm, 3)` with byte stride `eb` matches `(ldm, 8 * eb)`.
fn unfold_scaled_term(cx: &SelectCx<'_>, mut idx: ValueId, mut stride: u32) -> (ValueId, u32) {
    use crate::air::ir::{BinOp as AirBinOp, CastOp as AirCastOp};
    for _ in 0..4 {
        let Some(Value::Inst(id)) = cx.values.value(idx) else {
            break;
        };
        let Some(inst) = cx.body.insts.get(id) else {
            break;
        };
        match &inst.kind {
            InstKind::Cast {
                op: AirCastOp::ZExt | AirCastOp::SExt,
                v,
            } => {
                if let Some(src) = cx.values.id(*v) {
                    idx = src;
                    continue;
                }
                break;
            }
            InstKind::BinOp {
                op: AirBinOp::Shl,
                a,
                b,
                ..
            } => {
                if let (Some(l), Some(LoweredConst::Scalar { bits, .. })) =
                    (cx.values.id(*a), cx.constant(*b))
                {
                    if bits < 32 {
                        idx = l;
                        stride = stride.wrapping_shl(bits as u32);
                        continue;
                    }
                }
                break;
            }
            InstKind::BinOp {
                op: AirBinOp::Mul,
                a,
                b,
                ..
            } => {
                if let (Some(l), Some(LoweredConst::Scalar { bits, .. })) =
                    (cx.values.id(*a), cx.constant(*b))
                {
                    idx = l;
                    stride = stride.wrapping_mul(bits as u32);
                    continue;
                }
                if let (Some(r), Some(LoweredConst::Scalar { bits, .. })) =
                    (cx.values.id(*b), cx.constant(*a))
                {
                    idx = r;
                    stride = stride.wrapping_mul(bits as u32);
                    continue;
                }
                break;
            }
            _ => break,
        }
    }
    (idx, stride)
}

/// Verify that `diff_terms` contains exactly one dynamic term equivalent to `(ldm, delta)`
/// (unfolding constant `shl`/`mul` scaling such as `shl ldc, 3`).
fn find_single_term_in_diff(
    cx: &SelectCx<'_>,
    diff_terms: &BTreeMap<(ValueId, IndexForm), u32>,
    ldm: ValueId,
    delta: u32,
) -> Option<IndexForm> {
    if diff_terms.len() != 1 {
        return None;
    }
    let (&(k_val, k_form), &diff) = diff_terms.iter().next()?;
    let (base_v, scaled) = unfold_scaled_term(cx, k_val, diff);
    (base_v == ldm && scaled == delta).then_some(k_form)
}

/// Matched direct `16×16` load candidate (possibly in a dominating uniform block `load_blk`).
type MatchedDirectLoad = (BlockId, [InstId; 4], InstId, DirectMem);

/// Check if 4 `ValueId`s `[q00, q01, q10, q11]` are all `MatrixStrategy::Load` in a single
/// uniform block `load_blk` (either `use_block` or a dominating block) forming a direct `16×16`
/// load with no intervening aliasing memory writes/barriers.
#[allow(clippy::too_many_arguments)]
fn match_direct_load(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    slots: &[Option<SlotChoice>],
    use_block: BlockId,
    def_block: &BTreeMap<ValueId, BlockId>,
    doms: &BTreeMap<BlockId, BTreeSet<BlockId>>,
    vals: [ValueId; 4],
) -> Option<MatchedDirectLoad> {
    let mut ids = [InstId::new(0); 4];
    let mut blocks_ref: [Option<&Block>; 4] = [None; 4];
    let mut load_blk_opt: Option<BlockId> = None;
    for ((id_slot, blk_slot), &v) in ids.iter_mut().zip(blocks_ref.iter_mut()).zip(vals.iter()) {
        let Some(Value::Inst(id)) = value_of_id(cx, v) else {
            return None;
        };
        let b = *def_block.get(&v)?;
        match load_blk_opt {
            None => load_blk_opt = Some(b),
            Some(prev) if prev == b => {}
            _ => return None,
        }
        let MatrixStrategy::Load(blk) = matrix_strategy(strategy, v)? else {
            return None;
        };
        *id_slot = id;
        *blk_slot = Some(blk);
    }
    let load_blk = load_blk_opt?;
    if !is_uniform_block(cx, load_blk) {
        return None;
    }
    if load_blk != use_block && !dominates(doms, load_blk, use_block) {
        return None;
    }
    // Reject duplicate Load8x8 instructions (cannot form 4 distinct 8×8 quadrants).
    let [id0, id1, id2, id3] = ids;
    if id0 == id1 || id0 == id2 || id0 == id3 || id1 == id2 || id1 == id3 || id2 == id3 {
        return None;
    }
    let blk_data = cx.body.blocks.get(load_blk)?;
    let block_insts: Vec<InstId> = blk_data.inst_ids().collect();
    let mut min_p = usize::MAX;
    let mut max_p = 0usize;
    let mut emit_at = InstId::new(0);
    for &id in &ids {
        let pos = block_insts.iter().position(|&x| x == id)?;
        min_p = min_p.min(pos);
        if pos >= max_p {
            max_p = pos;
            emit_at = id;
        }
    }
    let target_is_tg = matches!(
        blocks_ref[0]?.end,
        Endpoint::Arena(LocalAccess {
            arena: Arena::Threadgroup,
            ..
        })
    );
    // Under `partial_threadgroups`, non-Workgroup (global/PSB) loads may hit a non-16x16-aligned
    // edge tile; keep them on per-lane bounds-checked `StagedLds` while still allowing static
    // `Workgroup` direct loads.
    if cx.inputs.partial_threadgroups && !target_is_tg {
        return None;
    }
    // Verify no intervening aliasing memory mutation / barrier between earliest and latest load.
    for &mid_id in block_insts.get(min_p..=max_p)? {
        let mid_inst = cx.body.insts.get(mid_id)?;
        let mid_strat = cx
            .values
            .inst(mid_id)
            .and_then(|v| strategy.get(v.index()))
            .and_then(Option::as_ref);
        if may_interfere_memory(mid_inst, mid_strat, target_is_tg) {
            return None;
        }
    }
    let mem = analyze_direct_mem(
        cx,
        strategy,
        slots,
        [
            blocks_ref[0]?,
            blocks_ref[1]?,
            blocks_ref[2]?,
            blocks_ref[3]?,
        ],
    )?;
    Some((load_blk, ids, emit_at, mem))
}

/// Check if 4 `ValueId`s `[d00, d01, d10, d11]` are consumed solely (excluding any promoted
/// loop-accumulator use in `ignore_uses`) by 4 `MatrixStrategy::Store` instructions in `block`
/// forming a direct `16×16` store with no intervening memory ops.
fn match_direct_store(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    slots: &[Option<SlotChoice>],
    block: BlockId,
    d_vals: [ValueId; 4],
    uses: &BTreeMap<ValueId, Vec<(BlockId, InstId)>>,
    ignore_uses: Option<[(BlockId, InstId); 4]>,
) -> Option<([InstId; 4], InstId, DirectMem)> {
    // Under `partial_threadgroups`, edge tiles may not be 16x16-aligned; force stores through
    // `UnpackToFragments` so per-lane bounds checks and predication remain intact.
    if cx.inputs.partial_threadgroups || !is_uniform_block(cx, block) {
        return None;
    }
    let mut store_ids = [InstId::new(0); 4];
    let mut store_blocks: [Option<&Block>; 4] = [None; 4];
    let igns: [Option<(BlockId, InstId)>; 4] = match ignore_uses {
        Some([a, b, c, d]) => [Some(a), Some(b), Some(c), Some(d)],
        None => [None; 4],
    };
    for (((&dv, ign), sid_slot), sblk_slot) in d_vals
        .iter()
        .zip(igns)
        .zip(store_ids.iter_mut())
        .zip(store_blocks.iter_mut())
    {
        let u = uses.get(&dv)?;
        let mut iter = u.iter().copied().filter(|&item| Some(item) != ign);
        let first = iter.next()?;
        if iter.next().is_some() || first.0 != block {
            return None;
        }
        let sid = first.1;
        let sv = cx.values.inst(sid)?;
        let MatrixStrategy::Store(blk) = matrix_strategy(strategy, sv)? else {
            return None;
        };
        if blk.value != Some(dv) {
            return None;
        }
        *sid_slot = sid;
        *sblk_slot = Some(blk);
    }
    let [s0, s1, s2, s3] = store_ids;
    if s0 == s1 || s0 == s2 || s0 == s3 || s1 == s2 || s1 == s3 || s2 == s3 {
        return None;
    }
    let blk_data = cx.body.blocks.get(block)?;
    let b_insts: Vec<InstId> = blk_data.inst_ids().collect();
    let mut min_p = usize::MAX;
    let mut max_p = 0usize;
    let mut emit_at = InstId::new(0);
    for &sid in &store_ids {
        let pos = b_insts.iter().position(|&x| x == sid)?;
        min_p = min_p.min(pos);
        if pos >= max_p {
            max_p = pos;
            emit_at = sid;
        }
    }
    for &mid_id in b_insts.get(min_p..=max_p)? {
        if store_ids.contains(&mid_id) {
            continue;
        }
        let mid_inst = cx.body.insts.get(mid_id)?;
        let mid_strat = cx
            .values
            .inst(mid_id)
            .and_then(|v| strategy.get(v.index()))
            .and_then(Option::as_ref);
        // `lower::simd::lockstep` conservatively inserts a barrier between disjoint `Store8x8`
        // quadrants whose 1D byte hulls overlap; fusing all 4 quadrants into one
        // `OpCooperativeMatrixStoreKHR` eliminates that intra-quad ordering hazard.
        if matches!(
            mid_strat,
            Some(Strategy::Barrier(BarrierStrategy::Barrier(b)))
                if b.origin == BarrierOrigin::Lockstep
        ) {
            continue;
        }
        if may_touch_memory(mid_inst, mid_strat) {
            return None;
        }
    }
    let mem = analyze_direct_mem(
        cx,
        strategy,
        slots,
        [
            store_blocks[0]?,
            store_blocks[1]?,
            store_blocks[2]?,
            store_blocks[3]?,
        ],
    )?;
    Some((store_ids, emit_at, mem))
}

fn is_lowered_const_zero(k: &LoweredConst) -> bool {
    match k {
        LoweredConst::Scalar { bits, .. } => *bits == 0,
        LoweredConst::Vector { lanes, .. } => lanes.iter().all(|&b| b == 0),
        LoweredConst::Composite { parts, .. } => parts.iter().all(is_lowered_const_zero),
        LoweredConst::Undef(_) => false,
    }
}

/// Check if 4 `ValueId`s are either `<64 x T> zeroinitializer` constants OR uniform
/// `Fill { diag: false, value }` with the same scalar `value`, returning `AccInit::Zero` or
/// `AccInit::Splat(value)` when `value` is available in `init_block`.
fn match_uniform_fill(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    init_block: BlockId,
    vals: [ValueId; 4],
    def_block: &BTreeMap<ValueId, BlockId>,
) -> Option<AccInit> {
    if vals.iter().all(|&v| {
        const_value_of_id(cx, v)
            .and_then(|val| cx.constant(val))
            .is_some_and(|k| is_lowered_const_zero(&k))
    }) {
        return Some(AccInit::Zero);
    }
    let mut scalar: Option<ValueId> = None;
    for &v in &vals {
        let MatrixStrategy::Fill(Fill {
            diag: false, value, ..
        }) = *matrix_strategy(strategy, v)?
        else {
            return None;
        };
        match scalar {
            None => scalar = Some(value),
            Some(s) if s == value => {}
            _ => return None,
        }
    }
    let s = scalar?;
    // Check if `s` is constant +0.0 (safe to emit as `OpConstantNull` in any block).
    if let Some(val) = value_of_id(cx, s) {
        if let Some(LoweredConst::Scalar { bits: 0, .. }) = cx.constant(val) {
            return Some(AccInit::Zero);
        }
        if matches!(val, Value::Const(_) | Value::Arg(_)) {
            return Some(AccInit::Splat(s));
        }
    }
    // Check constant table via `cx.values` (constants live past args + insts in `ValueIndex`).
    if let Some(val) = const_value_of_id(cx, s) {
        if let Some(LoweredConst::Scalar { bits: 0, .. }) = cx.constant(val) {
            return Some(AccInit::Zero);
        }
        return Some(AccInit::Splat(s));
    }
    // Non-constant instruction: safe to splat directly only if defined in `init_block`.
    if def_block.get(&s).copied() == Some(init_block) {
        return Some(AccInit::Splat(s));
    }
    None
}

/// Recover `Value::Const(cid)` if `v` refers to a constant in `ValueIndex`.
fn const_value_of_id(cx: &SelectCx<'_>, v: ValueId) -> Option<Value> {
    match cx.values.value(v)? {
        val @ Value::Const(_) => Some(val),
        _ => None,
    }
}

/// Build use lists `ValueId -> Vec<(BlockId, InstId)>` across the whole function body.
fn collect_uses(
    cx: &SelectCx<'_>,
) -> (
    BTreeMap<ValueId, Vec<(BlockId, InstId)>>,
    BTreeMap<ValueId, BlockId>,
) {
    let mut uses: BTreeMap<ValueId, Vec<(BlockId, InstId)>> = BTreeMap::new();
    let mut def_block: BTreeMap<ValueId, BlockId> = BTreeMap::new();
    for (b, block) in cx.body.blocks.iter() {
        for id in block.inst_ids() {
            if let Some(v) = cx.values.inst(id) {
                def_block.insert(v, b);
            }
            let Some(inst) = cx.body.insts.get(id) else {
                continue;
            };
            inst.kind.for_each_value(|op| {
                if let Some(v) = cx.values.id(op) {
                    uses.entry(v).or_default().push((b, id));
                }
            });
        }
    }
    (uses, def_block)
}

/// Build predecessor lists for every block in `cx.body`.
fn collect_preds(cx: &SelectCx<'_>) -> BTreeMap<BlockId, Vec<BlockId>> {
    let mut preds: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for (b, _) in cx.body.blocks.iter() {
        for succ in cx.body.successors(b) {
            let entry = preds.entry(succ).or_default();
            if !entry.contains(&b) {
                entry.push(b);
            }
        }
    }
    preds
}

/// Candidate `2×2` quad extracted before LDS budget filtering and loop-accumulator promotion.
struct RawQuad {
    block: BlockId,
    fmt: WmmaFormat,
    /// Ordered `[q00, q01, q10, q11]`.
    k_pairs: [KPair; 4],
    a_vals: [ValueId; 4],
    b_vals: [ValueId; 4],
    a_staged_vals: [ValueId; 4],
    b_staged_vals: [ValueId; 4],
    c_vals: [ValueId; 4],
    d_vals: [ValueId; 4],
    emit_at: InstId,
    emit_pos: usize,
    a_direct: Option<MatchedDirectLoad>,
    b_direct: Option<MatchedDirectLoad>,
    a_stripped_fpexts: Vec<(ValueId, InstId, bool)>,
    b_stripped_fpexts: Vec<(ValueId, InstId, bool)>,
    dup_load_vals: Vec<ValueId>,
}

/// Bit-exact check: is IEEE-754 binary32 bit pattern `u` representable losslessly in binary16?
fn f32_bits_exact_in_f16(u: u32) -> bool {
    let exp = (u >> 23) & 0xFF;
    let mant = u & 0x7F_FFFF;
    if exp == 0 {
        return mant == 0;
    }
    if exp == 0xFF {
        return mant == 0;
    }
    if (113..=142).contains(&exp) {
        return (mant & 0x1FFF) == 0;
    }
    if (103..=112).contains(&exp) {
        let shift = 113 - exp + 13;
        return (mant & ((1u32 << shift) - 1)) == 0;
    }
    false
}

/// Bit-exact check: is IEEE-754 binary32 bit pattern `u` representable losslessly in bfloat16?
fn f32_bits_exact_in_bf16(u: u32) -> bool {
    let exp = (u >> 23) & 0xFF;
    let mant = u & 0x7F_FFFF;
    if exp == 0xFF && mant != 0 {
        return false;
    }
    (u & 0xFFFF) == 0
}

/// Provenance tag for `fpext`/`FromFp8`-widened `f32` operands feeding a `simdgroup_matrix` MAC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrecisionTag {
    /// Non-constant provenance: exact `half` (e.g., `fpext half -> float`).
    Half,
    /// Non-constant provenance: exact `bfloat` (e.g., `fpext bfloat -> float` or `u16 << 16`).
    BFloat,
    /// Non-constant provenance: exact OCP E4M3FN (`ConvertKind::FromFp8`).
    Fp8E4M3,
    /// Non-constant provenance: exact IEEE E5M2 (`ConvertKind::FromFp8`).
    Fp8E5M2,
    /// Zero (`+/-0.0`) or `undef` — exact in every floating-point format including FP8.
    ConstZero,
    /// Constant or small quantized integer (`u1..u8` / `i1..i8`) exact in both `half` and `bfloat`.
    ConstBoth,
    /// Constant exact in `half` only.
    ConstHalf,
    /// Constant exact in `bfloat` only.
    ConstBFloat,
}

fn classify_f32_const_bits(u: u32) -> Option<PrecisionTag> {
    if (u & 0x7FFF_FFFF) == 0 {
        return Some(PrecisionTag::ConstZero);
    }
    match (f32_bits_exact_in_f16(u), f32_bits_exact_in_bf16(u)) {
        (true, true) => Some(PrecisionTag::ConstBoth),
        (true, false) => Some(PrecisionTag::ConstHalf),
        (false, true) => Some(PrecisionTag::ConstBFloat),
        (false, false) => None,
    }
}

fn merge_precision_tag(a: PrecisionTag, b: PrecisionTag) -> Option<PrecisionTag> {
    use PrecisionTag as P;
    match (a, b) {
        (P::ConstZero, x) | (x, P::ConstZero) => Some(x),
        (P::Fp8E4M3, P::Fp8E4M3) => Some(P::Fp8E4M3),
        (P::Fp8E5M2, P::Fp8E5M2) => Some(P::Fp8E5M2),
        (P::Half, P::Half | P::ConstBoth | P::ConstHalf)
        | (P::ConstBoth | P::ConstHalf, P::Half) => Some(P::Half),
        (P::BFloat, P::BFloat | P::ConstBoth | P::ConstBFloat)
        | (P::ConstBoth | P::ConstBFloat, P::BFloat) => Some(P::BFloat),
        (P::ConstBoth, x) | (x, P::ConstBoth)
            if !matches!(x, P::Fp8E4M3 | P::Fp8E5M2) =>
        {
            Some(x)
        }
        (P::ConstHalf, P::ConstHalf) => Some(P::ConstHalf),
        (P::ConstBFloat, P::ConstBFloat) => Some(P::ConstBFloat),
        _ => None,
    }
}

/// Return `Some(Half | BFloat)` if `src` has scalar or vector type `half` / `bfloat`.
fn fpext_src_16bit_fmt(cx: &SelectCx<'_>, src: Value) -> Option<FloatFmt> {
    use crate::air::ir::Type as AirType;
    let ty = cx.value_ty(src)?;
    let types = cx.entry.module.types();
    let elem = match types.get(ty)? {
        AirType::Vector { elem, .. } => types.get(*elem)?,
        other => other,
    };
    match elem {
        AirType::Half => Some(FloatFmt::Half),
        AirType::BFloat => Some(FloatFmt::BFloat),
        _ => None,
    }
}

/// Return the integer element bitwidth of scalar or vector value `v`, if it is an integer.
fn int_elem_bits(cx: &SelectCx<'_>, v: Value) -> Option<u32> {
    use crate::air::ir::Type as AirType;
    let ty = cx.value_ty(v)?;
    let types = cx.entry.module.types();
    let elem = match types.get(ty)? {
        AirType::Vector { elem, .. } => types.get(*elem)?,
        other => other,
    };
    match elem {
        AirType::Int(bits) => Some(u32::from(*bits)),
        _ => None,
    }
}

/// Check if constant `v` has all scalar/vector lanes matching predicate `pred`.
fn const_int_all(cx: &SelectCx<'_>, v: Value, pred: impl Fn(u64) -> bool) -> bool {
    match cx.constant(v) {
        Some(LoweredConst::Scalar { bits, .. }) => pred(bits),
        Some(LoweredConst::Vector { lanes, .. }) => {
            !lanes.is_empty() && lanes.iter().all(|&b| pred(b))
        }
        _ => false,
    }
}

/// Check if an integer value `src` guarantees zero low 16 bits when bitcast to `float`
/// (emulated `bfloat16 -> float` via `x << 16` or `x & 0xFFFF_0000`, scalar or vector).
fn is_emulated_bf16_bits(cx: &SelectCx<'_>, src: Value, depth: u32) -> bool {
    if depth == 0 {
        return false;
    }
    let Value::Inst(id) = src else {
        return false;
    };
    let Some(inst) = cx.body.insts.get(id) else {
        return false;
    };
    match &inst.kind {
        InstKind::BinOp {
            op: crate::air::ir::BinOp::Shl,
            b,
            ..
        } => const_int_all(cx, *b, |bits| bits == 16),
        InstKind::BinOp {
            op: crate::air::ir::BinOp::And,
            a,
            b,
            ..
        } => {
            const_int_all(cx, *a, |bits| (bits as u32) == 0xFFFF_0000)
                || const_int_all(cx, *b, |bits| (bits as u32) == 0xFFFF_0000)
        }
        InstKind::ExtractElement { vec, .. } => is_emulated_bf16_bits(cx, *vec, depth - 1),
        _ => false,
    }
}

/// Prove whether an integer value `v` (scalar or vector) is bounded to `<= 8`-bit quantized values
/// (`0..=255` unsigned or `-128..=127` signed), which are exact in both `half` and `bfloat`.
fn is_small_quant_int(cx: &SelectCx<'_>, v: Value, signed: bool, depth: u32) -> bool {
    if depth == 0 {
        return false;
    }
    if let Some(bits) = int_elem_bits(cx, v) {
        if bits <= 8 {
            return true;
        }
    }
    match v {
        Value::Const(_) => const_int_all(cx, v, |b| {
            if signed {
                let s = b as i32;
                (-128..=127).contains(&s)
            } else {
                b <= 255
            }
        }),
        Value::Arg(_) => false,
        Value::Inst(id) => {
            let Some(inst) = cx.body.insts.get(id) else {
                return false;
            };
            match &inst.kind {
                InstKind::Cast {
                    op:
                        crate::air::ir::CastOp::ZExt
                        | crate::air::ir::CastOp::SExt
                        | crate::air::ir::CastOp::Trunc,
                    v: src,
                } => is_small_quant_int(cx, *src, signed, depth - 1),
                InstKind::BinOp {
                    op: crate::air::ir::BinOp::And,
                    a,
                    b,
                    ..
                } => {
                    let max_mask = if signed { 127 } else { 255 };
                    const_int_all(cx, *a, |m| m <= max_mask)
                        || const_int_all(cx, *b, |m| m <= max_mask)
                }
                InstKind::BinOp {
                    op: crate::air::ir::BinOp::LShr,
                    a,
                    b,
                    ..
                } => {
                    let Some(w) = int_elem_bits(cx, *a) else {
                        return false;
                    };
                    let max_rem = if signed { 7 } else { 8 };
                    const_int_all(cx, *b, |sh| {
                        u32::try_from(sh)
                            .ok()
                            .is_some_and(|s| s < w && w - s <= max_rem)
                    })
                }
                InstKind::BinOp {
                    op: crate::air::ir::BinOp::AShr,
                    a,
                    b,
                    ..
                } => {
                    let Some(w) = int_elem_bits(cx, *a) else {
                        return false;
                    };
                    const_int_all(cx, *b, |sh| {
                        u32::try_from(sh).ok().is_some_and(|s| s < w && w - s <= 8)
                    })
                }
                InstKind::ExtractElement { vec, .. } => {
                    is_small_quant_int(cx, *vec, signed, depth - 1)
                }
                InstKind::Select { t, f, .. } => {
                    is_small_quant_int(cx, *t, signed, depth - 1)
                        && is_small_quant_int(cx, *f, signed, depth - 1)
                }
                _ => false,
            }
        }
    }
}

/// Extract the scalar `Value` at constant vector lane `target_lane` by walking `insertelement`
/// and `shufflevector` chains (bounded depth).
fn extract_vec_lane(
    cx: &SelectCx<'_>,
    mut v: Value,
    mut target_lane: u32,
    depth: u32,
) -> Option<Value> {
    use crate::air::ir::Type as AirType;
    for _ in 0..depth {
        match v {
            Value::Inst(id) => {
                let inst = cx.body.insts.get(id)?;
                match &inst.kind {
                    InstKind::InsertElement { vec, elt, idx } => {
                        let Some(LoweredConst::Scalar { bits, .. }) = cx.constant(*idx) else {
                            return None;
                        };
                        if u32::try_from(bits).ok() == Some(target_lane) {
                            return Some(*elt);
                        }
                        v = *vec;
                    }
                    InstKind::ShuffleVector { a, b, mask } => {
                        let src_lane = (*mask.get(target_lane as usize)?)?;
                        let a_len = match cx
                            .value_ty(*a)
                            .and_then(|t| cx.entry.module.types().get(t))?
                        {
                            AirType::Vector { len, .. } => *len,
                            _ => return None,
                        };
                        if src_lane < a_len {
                            v = *a;
                            target_lane = src_lane;
                        } else {
                            v = *b;
                            target_lane = src_lane - a_len;
                        }
                    }
                    _ => return None,
                }
            }
            Value::Const(_) => return Some(v),
            Value::Arg(_) => return None,
        }
    }
    None
}

/// Extract an aggregate member at `target_indices` by walking `insertvalue` chains.
fn extract_agg_value(
    cx: &SelectCx<'_>,
    mut agg: Value,
    target_indices: &[u32],
    depth: u32,
) -> Option<Value> {
    for _ in 0..depth {
        let Value::Inst(id) = agg else {
            return None;
        };
        let inst = cx.body.insts.get(id)?;
        match &inst.kind {
            InstKind::InsertValue {
                agg: prev,
                val,
                indices,
            } => {
                if indices.as_ref() == target_indices {
                    return Some(*val);
                }
                agg = *prev;
            }
            _ => return None,
        }
    }
    None
}

/// Prove whether a scalar or vector `float` value `v` (reading `lane_hint` if vector) has exact
/// `half` / `bfloat` provenance OR is a bounded `qmm` dequantization (`UIToFP`/`SIToFP` of a
/// `<= 8`-bit quantized integer combined via `FMul`/`FAdd`/`FSub`/`FMA` with `half`/`bfloat`
/// scale+bias). Strictly returns `None` for arbitrary `f32` loads/args!
fn classify_scalar_f32(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    v: Value,
    lane_hint: Option<u32>,
    depth: u32,
    arith_budget: u8,
    visited: &mut BTreeSet<InstId>,
) -> Option<PrecisionTag> {
    if depth == 0 {
        return None;
    }
    match v {
        Value::Const(_) => match cx.constant(v)? {
            LoweredConst::Scalar { bits, .. } => classify_f32_const_bits(bits as u32),
            LoweredConst::Vector { lanes, .. } => {
                let idx = lane_hint.unwrap_or(0) as usize;
                let &bits = lanes.get(idx)?;
                classify_f32_const_bits(bits as u32)
            }
            LoweredConst::Undef(_) => Some(PrecisionTag::ConstZero),
            LoweredConst::Composite { .. } => None,
        },
        Value::Arg(_) => None,
        Value::Inst(id) => {
            if !visited.insert(id) {
                return Some(PrecisionTag::ConstZero);
            }
            let res = (|| -> Option<PrecisionTag> {
                let inst = cx.body.insts.get(id)?;
                match &inst.kind {
                    InstKind::Cast {
                        op: crate::air::ir::CastOp::FPExt,
                        v: src,
                    } => match fpext_src_16bit_fmt(cx, *src)? {
                        FloatFmt::Half => Some(PrecisionTag::Half),
                        FloatFmt::BFloat => Some(PrecisionTag::BFloat),
                        _ => None,
                    },
                    InstKind::Cast {
                        op: crate::air::ir::CastOp::UIToFP,
                        v: src,
                    } if is_small_quant_int(cx, *src, false, 6) => Some(PrecisionTag::ConstBoth),
                    InstKind::Cast {
                        op: crate::air::ir::CastOp::SIToFP,
                        v: src,
                    } if is_small_quant_int(cx, *src, true, 6) => Some(PrecisionTag::ConstBoth),
                    InstKind::Cast {
                        op: crate::air::ir::CastOp::Bitcast,
                        v: src,
                    } if is_emulated_bf16_bits(cx, *src, 4) => Some(PrecisionTag::BFloat),
                    InstKind::FNeg { v: src, .. } => classify_scalar_f32(
                        cx,
                        strategy,
                        *src,
                        lane_hint,
                        depth - 1,
                        arith_budget,
                        visited,
                    ),
                    InstKind::BinOp {
                        op:
                            crate::air::ir::BinOp::FMul
                            | crate::air::ir::BinOp::FAdd
                            | crate::air::ir::BinOp::FSub,
                        a,
                        b,
                        ..
                    } if arith_budget > 0 => {
                        let ta = classify_scalar_f32(
                            cx,
                            strategy,
                            *a,
                            lane_hint,
                            depth - 1,
                            arith_budget - 1,
                            visited,
                        )?;
                        let tb = classify_scalar_f32(
                            cx,
                            strategy,
                            *b,
                            lane_hint,
                            depth - 1,
                            arith_budget - 1,
                            visited,
                        )?;
                        if matches!(
                            ta,
                            PrecisionTag::Fp8E4M3 | PrecisionTag::Fp8E5M2
                        ) || matches!(
                            tb,
                            PrecisionTag::Fp8E4M3 | PrecisionTag::Fp8E5M2
                        ) {
                            return None;
                        }
                        merge_precision_tag(ta, tb)
                    }
                    InstKind::Call(call) => {
                        let vid = cx.values.inst(id)?;
                        match strategy.get(vid.index()).and_then(Option::as_ref) {
                            Some(Strategy::Arith(
                                ArithStrategy::Fma(_)
                                | ArithStrategy::FloatFn {
                                    f: FloatFn::Fma, ..
                                },
                            )) if arith_budget > 0 => {
                                let [a0, a1, a2] = &*call.args else {
                                    return None;
                                };
                                let t0 = classify_scalar_f32(
                                    cx,
                                    strategy,
                                    *a0,
                                    lane_hint,
                                    depth - 1,
                                    arith_budget - 1,
                                    visited,
                                )?;
                                let t1 = classify_scalar_f32(
                                    cx,
                                    strategy,
                                    *a1,
                                    lane_hint,
                                    depth - 1,
                                    arith_budget - 1,
                                    visited,
                                )?;
                                let t2 = classify_scalar_f32(
                                    cx,
                                    strategy,
                                    *a2,
                                    lane_hint,
                                    depth - 1,
                                    arith_budget - 1,
                                    visited,
                                )?;
                                let t01 = merge_precision_tag(t0, t1)?;
                                let merged = merge_precision_tag(t01, t2)?;
                                if matches!(
                                    merged,
                                    PrecisionTag::Fp8E4M3 | PrecisionTag::Fp8E5M2
                                ) {
                                    return None;
                                }
                                Some(merged)
                            }
                            Some(Strategy::Arith(ArithStrategy::Convert {
                                kind: ConvertKind::Float,
                                from,
                                ..
                            })) => match from.held {
                                Held::Float(FloatFmt::Half) => Some(PrecisionTag::Half),
                                Held::Float(FloatFmt::BFloat) => Some(PrecisionTag::BFloat),
                                _ => None,
                            },
                            Some(Strategy::Arith(ArithStrategy::Convert {
                                kind: ConvertKind::FromFp8(layout),
                                ..
                            })) => match fp8_layout_wmma(*layout) {
                                Some(WmmaFormat::Fp8E4M3ToF32) => Some(PrecisionTag::Fp8E4M3),
                                Some(WmmaFormat::Fp8E5M2ToF32) => Some(PrecisionTag::Fp8E5M2),
                                _ => None,
                            },
                            Some(Strategy::Arith(ArithStrategy::Convert {
                                kind: ConvertKind::ToFloat { signed, .. },
                                ..
                            })) if call
                                .args
                                .first()
                                .is_some_and(|&a0| is_small_quant_int(cx, a0, *signed, 6)) =>
                            {
                                Some(PrecisionTag::ConstBoth)
                            }
                            _ => None,
                        }
                    }
                    InstKind::Select { t, f, .. } => {
                        let a = classify_scalar_f32(
                            cx,
                            strategy,
                            *t,
                            lane_hint,
                            depth - 1,
                            arith_budget,
                            visited,
                        )?;
                        let b = classify_scalar_f32(
                            cx,
                            strategy,
                            *f,
                            lane_hint,
                            depth - 1,
                            arith_budget,
                            visited,
                        )?;
                        merge_precision_tag(a, b)
                    }
                    InstKind::InsertElement { .. } | InstKind::ShuffleVector { .. } => {
                        let lane = lane_hint?;
                        let extracted = extract_vec_lane(cx, v, lane, depth - 1)?;
                        classify_scalar_f32(
                            cx,
                            strategy,
                            extracted,
                            Some(lane),
                            depth - 1,
                            arith_budget,
                            visited,
                        )
                    }
                    InstKind::ExtractElement { vec, idx } => {
                        let lane = match cx.constant(*idx) {
                            Some(LoweredConst::Scalar { bits, .. }) => u32::try_from(bits).ok(),
                            _ => None,
                        };
                        if let Some(l) = lane {
                            if let Some(extracted) = extract_vec_lane(cx, *vec, l, depth - 1) {
                                if let Some(t) = classify_scalar_f32(
                                    cx,
                                    strategy,
                                    extracted,
                                    Some(l),
                                    depth - 1,
                                    arith_budget,
                                    visited,
                                ) {
                                    return Some(t);
                                }
                            }
                        }
                        classify_scalar_f32(
                            cx,
                            strategy,
                            *vec,
                            lane,
                            depth - 1,
                            arith_budget,
                            visited,
                        )
                    }
                    InstKind::ExtractValue { agg, indices } => {
                        let inner = extract_agg_value(cx, *agg, indices, depth - 1)?;
                        classify_scalar_f32(
                            cx,
                            strategy,
                            inner,
                            lane_hint,
                            depth - 1,
                            arith_budget,
                            visited,
                        )
                    }
                    InstKind::Phi { incoming, .. } => {
                        if incoming.is_empty() {
                            return None;
                        }
                        let mut acc = PrecisionTag::ConstZero;
                        for &(inc, _) in incoming.iter() {
                            let t = classify_scalar_f32(
                                cx,
                                strategy,
                                inc,
                                lane_hint,
                                depth - 1,
                                arith_budget,
                                visited,
                            )?;
                            acc = merge_precision_tag(acc, t)?;
                        }
                        Some(acc)
                    }
                    _ => None,
                }
            })();
            visited.remove(&id);
            res
        }
    }
}

/// Classification result for one `<64 x float>` matrix operand.
#[derive(Clone, Copy, Debug)]
struct ClassifiedOperand {
    tag: PrecisionTag,
    /// Value to use when matching direct `16×16` loads (unwraps both same-block & cross-block `fpext`).
    load_val: ValueId,
    /// Value guaranteed available in the MAC's block if falling back to `OperandSrc::StagedLds`.
    staged_val: ValueId,
    /// Optional `fpext` wrapper `(val, inst, same_block)` that may be stripped when `load_val` is used.
    stripped_fpext: Option<(ValueId, InstId, bool)>,
}

/// Classify an `f32` `<64 x float>` matrix operand `v`.
fn classify_f32_mat_operand(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    inst_pos: &BTreeMap<InstId, usize>,
    v: ValueId,
    depth: u32,
    visited: &mut BTreeSet<ValueId>,
) -> Option<ClassifiedOperand> {
    if depth == 0 {
        return None;
    }
    if !visited.insert(v) {
        return Some(ClassifiedOperand {
            tag: PrecisionTag::ConstZero,
            load_val: v,
            staged_val: v,
            stripped_fpext: None,
        });
    }
    let res = (|| -> Option<ClassifiedOperand> {
        if let Some(val) = const_value_of_id(cx, v) {
            if let Some(LoweredConst::Vector { lanes, .. }) = cx.constant(val) {
                let l0 = classify_f32_const_bits(*lanes.first()? as u32)?;
                let l1 = classify_f32_const_bits(*lanes.get(1)? as u32)?;
                return Some(ClassifiedOperand {
                    tag: merge_precision_tag(l0, l1)?,
                    load_val: v,
                    staged_val: v,
                    stripped_fpext: None,
                });
            }
            return None;
        }
        if let Some(MatrixStrategy::Fill(Fill {
            diag: false, value, ..
        })) = matrix_strategy(strategy, v)
        {
            let sv = value_of_id(cx, *value)?;
            let mut svis = BTreeSet::new();
            let tag = classify_scalar_f32(cx, strategy, sv, None, 12, 2, &mut svis)?;
            return Some(ClassifiedOperand {
                tag,
                load_val: v,
                staged_val: v,
                stripped_fpext: None,
            });
        }
        let Value::Inst(id) = value_of_id(cx, v)? else {
            return None;
        };
        let inst = cx.body.insts.get(id)?;
        match &inst.kind {
            // Pattern A: vector `fpext <64 x half|bfloat> %src to <64 x float>` (same-block OR
            // dominating cross-block!).
            InstKind::Cast {
                op: crate::air::ir::CastOp::FPExt,
                v: src,
            } => {
                let tag = match fpext_src_16bit_fmt(cx, *src)? {
                    FloatFmt::Half => PrecisionTag::Half,
                    FloatFmt::BFloat => PrecisionTag::BFloat,
                    _ => return None,
                };
                if let Some(src_id) = cx.values.id(*src) {
                    let same_block = inst_pos.contains_key(&id);
                    return Some(ClassifiedOperand {
                        tag,
                        load_val: src_id,
                        staged_val: if same_block { src_id } else { v },
                        stripped_fpext: Some((v, id, same_block)),
                    });
                }
                Some(ClassifiedOperand {
                    tag,
                    load_val: v,
                    staged_val: v,
                    stripped_fpext: None,
                })
            }
            InstKind::FNeg { v: src, .. } => {
                let src_id = cx.values.id(*src)?;
                let c =
                    classify_f32_mat_operand(cx, strategy, inst_pos, src_id, depth - 1, visited)?;
                Some(ClassifiedOperand {
                    tag: c.tag,
                    load_val: v,
                    staged_val: v,
                    stripped_fpext: None,
                })
            }
            InstKind::Select { t, f, .. } => {
                let tid = cx.values.id(*t)?;
                let fid = cx.values.id(*f)?;
                let ca = classify_f32_mat_operand(cx, strategy, inst_pos, tid, depth - 1, visited)?;
                let cb = classify_f32_mat_operand(cx, strategy, inst_pos, fid, depth - 1, visited)?;
                Some(ClassifiedOperand {
                    tag: merge_precision_tag(ca.tag, cb.tag)?,
                    load_val: v,
                    staged_val: v,
                    stripped_fpext: None,
                })
            }
            InstKind::Phi { incoming, .. } => {
                if incoming.is_empty() {
                    return None;
                }
                let mut acc = PrecisionTag::ConstZero;
                for &(inc, _) in incoming.iter() {
                    let inc_id = cx.values.id(inc)?;
                    let c = classify_f32_mat_operand(
                        cx,
                        strategy,
                        inst_pos,
                        inc_id,
                        depth - 1,
                        visited,
                    )?;
                    acc = merge_precision_tag(acc, c.tag)?;
                }
                Some(ClassifiedOperand {
                    tag: acc,
                    load_val: v,
                    staged_val: v,
                    stripped_fpext: None,
                })
            }
            // Pattern B: lane-built `<64 x float>` (`insertelement` / `shufflevector`) whose
            // active `agx2` cells (lanes 0 and 1) are provably `fpext`ed / `qmm`-dequantized.
            InstKind::InsertElement { .. } | InstKind::ShuffleVector { .. } => {
                let l0 = extract_vec_lane(cx, Value::Inst(id), 0, 12)?;
                let l1 = extract_vec_lane(cx, Value::Inst(id), 1, 12)?;
                let mut svis0 = BTreeSet::new();
                let t0 = classify_scalar_f32(cx, strategy, l0, Some(0), 12, 2, &mut svis0)?;
                let mut svis1 = BTreeSet::new();
                let t1 = classify_scalar_f32(cx, strategy, l1, Some(1), 12, 2, &mut svis1)?;
                Some(ClassifiedOperand {
                    tag: merge_precision_tag(t0, t1)?,
                    load_val: v,
                    staged_val: v,
                    stripped_fpext: None,
                })
            }
            _ => None,
        }
    })();
    visited.remove(&v);
    res
}

/// Effective WMMA classification for one `MatrixStrategy::Mac` (native 16-bit OR `fpext`-widened
/// / `qmm`-dequantized `half`/`bfloat` -> `float` operands, preserving strict scalar fallback for
/// true `f32` MACs).
#[derive(Clone, Copy, Debug)]
struct ResolvedMac {
    fmt: WmmaFormat,
    eff_a: ValueId,
    eff_b: ValueId,
    staged_a: ValueId,
    staged_b: ValueId,
    stripped_fpexts: [Option<(ValueId, InstId, bool)>; 2],
}

fn resolve_wmma_mac(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    inst_pos: &BTreeMap<InstId, usize>,
    m: &Mac,
    features: &BTreeSet<VkFeature>,
) -> Option<ResolvedMac> {
    if let Some(fmt) = WmmaFormat::of_mac(m) {
        return fmt.supported_by(features).then_some(ResolvedMac {
            fmt,
            eff_a: m.operands[0],
            eff_b: m.operands[1],
            staged_a: m.operands[0],
            staged_b: m.operands[1],
            stripped_fpexts: [None, None],
        });
    }
    let [Cell::Float(ac), Cell::Float(bc), Cell::Float(cc)] = m.cells else {
        return None;
    };
    if cc != m.result {
        return None;
    }
    let resolve_side = |cell: FloatFmt, op: ValueId| -> Option<ClassifiedOperand> {
        match cell {
            FloatFmt::Half => Some(ClassifiedOperand {
                tag: PrecisionTag::Half,
                load_val: op,
                staged_val: op,
                stripped_fpext: None,
            }),
            FloatFmt::BFloat => Some(ClassifiedOperand {
                tag: PrecisionTag::BFloat,
                load_val: op,
                staged_val: op,
                stripped_fpext: None,
            }),
            FloatFmt::F32 => {
                let mut vis = BTreeSet::new();
                classify_f32_mat_operand(cx, strategy, inst_pos, op, 8, &mut vis)
            }
            FloatFmt::F64 => None,
        }
    };
    let ca = resolve_side(ac, m.operands[0])?;
    let cb = resolve_side(bc, m.operands[1])?;
    let unified = merge_precision_tag(ca.tag, cb.tag)?;
    let fmt = match (unified, m.result) {
        (PrecisionTag::Half, FloatFmt::F32) => WmmaFormat::F16ToF32,
        (PrecisionTag::Half, FloatFmt::Half) => WmmaFormat::F16ToF16,
        (PrecisionTag::BFloat, FloatFmt::F32) => WmmaFormat::BF16ToF32,
        (PrecisionTag::BFloat, FloatFmt::BFloat) => WmmaFormat::BF16ToBF16,
        (PrecisionTag::Fp8E4M3, FloatFmt::F32) => {
            if WmmaFormat::Fp8E4M3ToF32.supported_by(features) {
                WmmaFormat::Fp8E4M3ToF32
            } else {
                // Every finite/NaN OCP E4M3FN value is bit-exact in IEEE binary16.
                WmmaFormat::F16ToF32
            }
        }
        (PrecisionTag::Fp8E5M2, FloatFmt::F32) => {
            if WmmaFormat::Fp8E5M2ToF32.supported_by(features) {
                WmmaFormat::Fp8E5M2ToF32
            } else {
                // Every IEEE E5M2 value is bit-exact in IEEE binary16.
                WmmaFormat::F16ToF32
            }
        }
        // Require at least one real narrow-float provenance (never guess on pure constants/ints).
        _ => return None,
    };
    fmt.supported_by(features).then_some(ResolvedMac {
        fmt,
        eff_a: ca.load_val,
        eff_b: cb.load_val,
        staged_a: ca.staged_val,
        staged_b: cb.staged_val,
        stripped_fpexts: [ca.stripped_fpext, cb.stripped_fpext],
    })
}

/// Canonicalize duplicate identical `MatrixStrategy::Load` instructions inside the same block
/// (when no aliasing memory write/barrier intervenes between them) and identical pure `<64 x T>`
/// `ShuffleVector` pack instructions (e.g. MLX `thread_elements()` `<2 x float> -> <64 x float>`
/// per-tile packs) so un-CSE'd duplicate tile operands still form clean `2×2` grids.
fn canonicalize_block_loads(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    b_insts: &[InstId],
) -> BTreeMap<ValueId, ValueId> {
    let mut map: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut seen: Vec<(usize, ValueId, &Block)> = Vec::new();
    let mut seen_shuffles: Vec<(ValueId, Value, Value, &[Option<u32>])> = Vec::new();
    for (pos, &id) in b_insts.iter().enumerate() {
        let Some(v) = cx.values.inst(id) else {
            continue;
        };
        if let Some(inst) = cx.body.insts.get(id) {
            if let InstKind::ShuffleVector { a, b, mask } = &inst.kind {
                if mask.len() == 64 {
                    if let Some(&(canon, _, _, _)) = seen_shuffles
                        .iter()
                        .find(|&&(_, sa, sb, sm)| sa == *a && sb == *b && sm == mask.as_ref())
                    {
                        map.insert(v, canon);
                    } else {
                        seen_shuffles.push((v, *a, *b, mask.as_ref()));
                    }
                    continue;
                }
            }
        }
        let Some(MatrixStrategy::Load(blk)) = matrix_strategy(strategy, v) else {
            continue;
        };
        let target_is_tg = matches!(
            blk.end,
            Endpoint::Arena(LocalAccess {
                arena: Arena::Threadgroup,
                ..
            })
        );
        let mut matched_prev = None;
        for &(prev_pos, prev_v, prev_blk) in seen.iter().rev() {
            if prev_blk != blk {
                continue;
            }
            let interfered = b_insts.get((prev_pos + 1)..pos).is_none_or(|slice| {
                slice.iter().any(|&mid_id| {
                    let Some(mid_inst) = cx.body.insts.get(mid_id) else {
                        return true;
                    };
                    let mid_strat = cx
                        .values
                        .inst(mid_id)
                        .and_then(|mv| strategy.get(mv.index()))
                        .and_then(Option::as_ref);
                    may_interfere_memory(mid_inst, mid_strat, target_is_tg)
                })
            });
            if !interfered {
                matched_prev = Some(prev_v);
                break;
            }
        }
        if let Some(canon) = matched_prev {
            map.insert(v, canon);
        } else {
            seen.push((pos, v, blk));
        }
    }
    map
}

/// Trace `m1.operands[2]` back to its preceding MAC `m0` inside `block`, accepting either:
/// - direct SSA chaining (`m1.operands[2] == v0` with `uses[v0] == [(block, id1)]`), or
/// - MLX `thread_elements()` `<64 x T> -> <2 x T> -> <64 x T>` `shufflevector` / `insertelement`
///   pack/unpack round-trips whose intermediate values have single in-block uses (returned as
///   `bridge_insts` to suppress alongside `m0`).
fn trace_acc_bridge(
    cx: &SelectCx<'_>,
    block: BlockId,
    uses: &BTreeMap<ValueId, Vec<(BlockId, InstId)>>,
    mac_map: &BTreeMap<ValueId, (InstId, usize, ResolvedMac, Mac)>,
    c_val: ValueId,
    id1: InstId,
) -> Option<(ValueId, [Option<InstId>; 4])> {
    // Direct SSA chain: `m0 -> m1`.
    if mac_map.contains_key(&c_val) {
        if uses.get(&c_val).is_some_and(|u| u.as_slice() == [(block, id1)]) {
            return Some((c_val, [None; 4]));
        }
        return None;
    }

    // Single-use `<64> -> <2> -> <64>` `shufflevector` round-trip:
    //   %u0 = shufflevector <64 x T> %m0, poison, <0, 1>
    //   %p0 = shufflevector <2 x T> %u0, poison, <0, 1, poison, ...>
    let Value::Inst(pack_id) = value_of_id(cx, c_val)? else {
        return None;
    };
    if uses.get(&c_val)?.as_slice() != [(block, id1)] {
        return None;
    }
    let pack_inst = cx.body.insts.get(pack_id)?;
    match &pack_inst.kind {
        InstKind::ShuffleVector { a, mask, .. } => {
            if mask.len() != 64
                || mask.first().copied() != Some(Some(0))
                || mask.get(1).copied() != Some(Some(1))
                || !mask.iter().skip(2).all(Option::is_none)
            {
                return None;
            }
            let Value::Inst(unpack_id) = *a else {
                return None;
            };
            let unpack_val = cx.values.inst(unpack_id)?;
            if uses.get(&unpack_val)?.as_slice() != [(block, pack_id)] {
                return None;
            }
            let InstKind::ShuffleVector {
                a: m0_raw,
                mask: umask,
                ..
            } = &cx.body.insts.get(unpack_id)?.kind
            else {
                return None;
            };
            if umask.as_ref() != [Some(0), Some(1)] {
                return None;
            }
            let Value::Inst(m0_id) = *m0_raw else {
                return None;
            };
            let v0 = cx.values.inst(m0_id)?;
            if !mac_map.contains_key(&v0) {
                return None;
            }
            if uses.get(&v0)?.as_slice() != [(block, unpack_id)] {
                return None;
            }
            Some((v0, [Some(unpack_id), Some(pack_id), None, None]))
        }
        // `insertelement(insertelement(undef, extract(m0, 0), 0), extract(m0, 1), 1)` round-trip.
        InstKind::InsertElement {
            vec: prev_vec,
            elt: e1,
            idx: idx1,
        } => {
            let Some(LoweredConst::Scalar { bits: b1, .. }) = cx.constant(*idx1) else {
                return None;
            };
            let Value::Inst(ins0_id) = *prev_vec else {
                return None;
            };
            let ins0_val = cx.values.inst(ins0_id)?;
            if uses.get(&ins0_val)?.as_slice() != [(block, pack_id)] {
                return None;
            }
            let InstKind::InsertElement {
                elt: e0,
                idx: idx0,
                ..
            } = &cx.body.insts.get(ins0_id)?.kind
            else {
                return None;
            };
            let Some(LoweredConst::Scalar { bits: b0, .. }) = cx.constant(*idx0) else {
                return None;
            };
            if !((b0 == 0 && b1 == 1) || (b0 == 1 && b1 == 0)) {
                return None;
            }
            let (Value::Inst(ext0_id), Value::Inst(ext1_id)) = (*e0, *e1) else {
                return None;
            };
            let (ext0_val, ext1_val) = (cx.values.inst(ext0_id)?, cx.values.inst(ext1_id)?);
            if uses.get(&ext0_val)?.as_slice() != [(block, ins0_id)]
                || uses.get(&ext1_val)?.as_slice() != [(block, pack_id)]
            {
                return None;
            }
            let (
                InstKind::ExtractElement {
                    vec: m0_a,
                    idx: ei0,
                },
                InstKind::ExtractElement {
                    vec: m0_b,
                    idx: ei1,
                },
            ) = (
                &cx.body.insts.get(ext0_id)?.kind,
                &cx.body.insts.get(ext1_id)?.kind,
            )
            else {
                return None;
            };
            if m0_a != m0_b {
                return None;
            }
            let (
                Some(LoweredConst::Scalar { bits: eb0, .. }),
                Some(LoweredConst::Scalar { bits: eb1, .. }),
            ) = (cx.constant(*ei0), cx.constant(*ei1))
            else {
                return None;
            };
            if eb0 != b0 || eb1 != b1 {
                return None;
            }
            let Value::Inst(m0_id) = *m0_a else {
                return None;
            };
            let v0 = cx.values.inst(m0_id)?;
            if !mac_map.contains_key(&v0) {
                return None;
            }
            let u0 = uses.get(&v0)?;
            if u0.len() != 2
                || !u0.contains(&(block, ext0_id))
                || !u0.contains(&(block, ext1_id))
            {
                return None;
            }
            Some((
                v0,
                [Some(ext0_id), Some(ext1_id), Some(ins0_id), Some(pack_id)],
            ))
        }
        _ => None,
    }
}

/// Match `2×2` grids of `KPair`s inside one uniform basic block `block`, preferring geometrically
/// contiguous direct-load row/column pairs (`TM=2,4,...`, `TN=2,4,...`, `TK=2,4,...`).
#[allow(clippy::too_many_arguments)]
fn extract_block_quads(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    slots: &[Option<SlotChoice>],
    block: BlockId,
    uses: &BTreeMap<ValueId, Vec<(BlockId, InstId)>>,
    def_block: &BTreeMap<ValueId, BlockId>,
    doms: &BTreeMap<BlockId, BTreeSet<BlockId>>,
    partial_uniform: Option<&Uniformity>,
) -> Vec<RawQuad> {
    if !is_uniform_block(cx, block) {
        return Vec::new();
    }
    if cx.inputs.partial_threadgroups
        && !partial_uniform.is_some_and(|u| u.is_uniform(block))
    {
        return Vec::new();
    }
    let features = &cx.profile.fields().enabled.features;
    let Some(blk_data) = cx.body.blocks.get(block) else {
        return Vec::new();
    };
    let b_insts: Vec<InstId> = blk_data.inst_ids().collect();
    let mut inst_pos: BTreeMap<InstId, usize> = BTreeMap::new();
    for (pos, &id) in b_insts.iter().enumerate() {
        inst_pos.insert(id, pos);
    }
    let (sync_segs, _) = block_sync_segs(cx, strategy, block);
    let canon_loads = canonicalize_block_loads(cx, strategy, &b_insts);
    let canon_of = |v: ValueId| -> ValueId { canon_loads.get(&v).copied().unwrap_or(v) };

    // Step 1: Collect all uniform, WMMA-eligible `MatrixStrategy::Mac` instructions in `block`.
    let mut mac_map: BTreeMap<ValueId, (InstId, usize, ResolvedMac, Mac)> = BTreeMap::new();
    let mut mac_order: Vec<ValueId> = Vec::new();
    for (pos, &id) in b_insts.iter().enumerate() {
        let Some(v) = cx.values.inst(id) else {
            continue;
        };
        if !cx.inputs.partial_threadgroups && cx.families.simd.partly_live.contains(&v) {
            continue;
        }
        let Some(MatrixStrategy::Mac(m)) = matrix_strategy(strategy, v) else {
            continue;
        };
        let Some(resolved) = resolve_wmma_mac(cx, strategy, &inst_pos, m, features) else {
            continue;
        };
        mac_map.insert(v, (id, pos, resolved, *m));
        mac_order.push(v);
    }
    if mac_order.len() < 8 {
        return Vec::new();
    }

    // Step 2: Pair consecutive `m0 -> m1` MACs along accumulator chains (`k = 2t, 2t+1`),
    // allowing direct SSA chaining or single-use `<64> -> <2> -> <64>` `shufflevector` /
    // `insertelement` pack/unpack round-trips (MLX `thread_elements()`).
    let mut paired: BTreeSet<ValueId> = BTreeSet::new();
    let mut k_pairs: Vec<KPair> = Vec::new();
    for &v1 in &mac_order {
        if paired.contains(&v1) {
            continue;
        }
        let Some(&(id1, pos1, res1, m1)) = mac_map.get(&v1) else {
            continue;
        };
        let Some((v0, bridge_insts)) =
            trace_acc_bridge(cx, block, uses, &mac_map, m1.operands[2], id1)
        else {
            continue;
        };
        if paired.contains(&v0) {
            continue;
        }
        let Some(&(id0, _pos0, res0, m0)) = mac_map.get(&v0) else {
            continue;
        };
        if res0.fmt != res1.fmt {
            continue;
        }
        // Under predication, keep paired MACs in the same segment (no intervening WorkgroupBarrier).
        if sync_segs.get(&id0) != sync_segs.get(&id1) {
            continue;
        }
        paired.insert(v0);
        paired.insert(v1);
        k_pairs.push(KPair {
            m0_inst: id0,
            m1_inst: id1,
            m1_val: v1,
            m1_pos: pos1,
            fmt: res1.fmt,
            a: [canon_of(res0.eff_a), canon_of(res1.eff_a)],
            b: [canon_of(res0.eff_b), canon_of(res1.eff_b)],
            a_staged: [canon_of(res0.staged_a), canon_of(res1.staged_a)],
            b_staged: [canon_of(res0.staged_b), canon_of(res1.staged_b)],
            c_in: m0.operands[2],
            stripped_fpexts: [
                res0.stripped_fpexts[0],
                res0.stripped_fpexts[1],
                res1.stripped_fpexts[0],
                res1.stripped_fpexts[1],
            ],
            bridge_insts,
        });
    }
    if k_pairs.len() < 4 {
        return Vec::new();
    }

    // Step 3: Partition K-pairs by `(WmmaFormat, chain_depth)` so `TK=4` K-step 0 matches with
    // K-step 0 and K-step 1 matches with K-step 1 cleanly!
    let mut kpair_by_out: BTreeMap<ValueId, usize> = BTreeMap::new();
    for (i, kp) in k_pairs.iter().enumerate() {
        kpair_by_out.insert(kp.m1_val, i);
    }
    let mut chain_depth = vec![0u32; k_pairs.len()];
    for (kp, depth_slot) in k_pairs.iter().zip(chain_depth.iter_mut()) {
        let mut d = 0u32;
        let mut cur = kp.c_in;
        while let Some(&prev) = kpair_by_out.get(&cur) {
            d += 1;
            let Some(prev_kp) = k_pairs.get(prev) else {
                break;
            };
            cur = prev_kp.c_in;
            if d > 64 {
                break;
            }
        }
        *depth_slot = d;
    }

    let mut groups: BTreeMap<(WmmaFormat, u32), Vec<usize>> = BTreeMap::new();
    for (i, (kp, &depth)) in k_pairs.iter().zip(chain_depth.iter()).enumerate() {
        groups.entry((kp.fmt, depth)).or_default().push(i);
    }

    let mut quads: Vec<RawQuad> = Vec::new();
    let mut used_kp = vec![false; k_pairs.len()];

    for ((fmt, _depth), idxs) in groups {
        if idxs.len() < 4 {
            continue;
        }
        // Build unique ordered row strips (`a_pair`) and col strips (`b_pair`) plus grid lookup.
        let mut a_strips: Vec<[ValueId; 2]> = Vec::new();
        let mut b_strips: Vec<[ValueId; 2]> = Vec::new();
        let mut grid: BTreeMap<([ValueId; 2], [ValueId; 2]), usize> = BTreeMap::new();
        for &idx in &idxs {
            let Some(&kp) = k_pairs.get(idx) else {
                continue;
            };
            if !a_strips.contains(&kp.a) {
                a_strips.push(kp.a);
            }
            if !b_strips.contains(&kp.b) {
                b_strips.push(kp.b);
            }
            grid.entry((kp.a, kp.b)).or_insert(idx);
        }

        // Pair A-strips (preferring geometrically contiguous direct 16×16 loads; FP8 A/B always
        // stages via per-simdgroup LDS to avoid 8-bit storage buffer requirements).
        let a_pairs = pair_strips(&a_strips, |s0, s1| {
            if fmt.is_fp8() {
                return None;
            }
            let order01 = [s0[0], s0[1], s1[0], s1[1]];
            if let Some(dl) =
                match_direct_load(cx, strategy, slots, block, def_block, doms, order01)
            {
                return Some((false, dl));
            }
            let order10 = [s1[0], s1[1], s0[0], s0[1]];
            if let Some(dl) =
                match_direct_load(cx, strategy, slots, block, def_block, doms, order10)
            {
                return Some((true, dl));
            }
            None
        });

        // Pair B-strips (`B` quadrants are `[b00, b01, b10, b11] = [col0.0, col1.0, col0.1, col1.1]`).
        let b_pairs = pair_strips(&b_strips, |s0, s1| {
            if fmt.is_fp8() {
                return None;
            }
            let order01 = [s0[0], s1[0], s0[1], s1[1]];
            if let Some(dl) =
                match_direct_load(cx, strategy, slots, block, def_block, doms, order01)
            {
                return Some((false, dl));
            }
            let order10 = [s1[0], s0[0], s1[1], s0[1]];
            if let Some(dl) =
                match_direct_load(cx, strategy, slots, block, def_block, doms, order10)
            {
                return Some((true, dl));
            }
            None
        });

        for &(ar0, ar1, ref a_dl) in &a_pairs {
            for &(bc0, bc1, ref b_dl) in &b_pairs {
                let Some(&i00) = grid.get(&(ar0, bc0)) else {
                    continue;
                };
                let Some(&i01) = grid.get(&(ar0, bc1)) else {
                    continue;
                };
                let Some(&i10) = grid.get(&(ar1, bc0)) else {
                    continue;
                };
                let Some(&i11) = grid.get(&(ar1, bc1)) else {
                    continue;
                };
                let q_idxs = [i00, i01, i10, i11];
                if q_idxs
                    .iter()
                    .any(|&i| used_kp.get(i).copied().unwrap_or(true))
                {
                    continue;
                }
                // All 4 K-pairs must be distinct instructions.
                if i00 == i01 || i00 == i10 || i00 == i11 || i01 == i10 || i01 == i11 || i10 == i11
                {
                    continue;
                }
                let (Some(&kp00), Some(&kp01), Some(&kp10), Some(&kp11)) = (
                    k_pairs.get(i00),
                    k_pairs.get(i01),
                    k_pairs.get(i10),
                    k_pairs.get(i11),
                ) else {
                    continue;
                };
                let q_kps = [kp00, kp01, kp10, kp11];
                let d_vals = q_kps.map(|kp| kp.m1_val);
                let Some((emit_pos, emit_at)) = q_kps
                    .iter()
                    .map(|kp| (kp.m1_pos, kp.m1_inst))
                    .max_by_key(|&(p, _)| p)
                else {
                    continue;
                };
                // Under predication, all 4 K-pairs in one quad must live in the same segment.
                let emit_seg = sync_segs.get(&emit_at).copied();
                if q_kps
                    .iter()
                    .any(|kp| sync_segs.get(&kp.m0_inst).copied() != emit_seg)
                {
                    continue;
                }

                // Scheduling safety: no non-Phi instruction in `block` at or before `emit_pos` may
                // consume any `d_vals[q]` (a `Phi` in `block` reads on the loop backedge at block
                // exit, after `emit_pos`).
                let mut safe = true;
                for &dv in &d_vals {
                    if let Some(u) = uses.get(&dv) {
                        for &(ub, uid) in u {
                            if ub == block {
                                if matches!(
                                    cx.body.insts.get(uid).map(|n| &n.kind),
                                    Some(InstKind::Phi { .. })
                                ) {
                                    continue;
                                }
                                if let Some(&upos) = inst_pos.get(&uid) {
                                    if upos <= emit_pos {
                                        safe = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if !safe {
                        break;
                    }
                }
                if !safe {
                    continue;
                }

                for &i in &q_idxs {
                    if let Some(slot) = used_kp.get_mut(i) {
                        *slot = true;
                    }
                }
                let a_vals = [ar0[0], ar0[1], ar1[0], ar1[1]];
                let b_vals = [bc0[0], bc1[0], bc0[1], bc1[1]];
                let a_staged_vals = [
                    kp00.a_staged[0],
                    kp00.a_staged[1],
                    kp10.a_staged[0],
                    kp10.a_staged[1],
                ];
                let b_staged_vals = [
                    kp00.b_staged[0],
                    kp01.b_staged[0],
                    kp00.b_staged[1],
                    kp01.b_staged[1],
                ];
                let c_vals = q_kps.map(|kp| kp.c_in);
                let mut a_stripped_fpexts = Vec::new();
                let mut b_stripped_fpexts = Vec::new();
                for kp in &q_kps {
                    for item in [kp.stripped_fpexts[0], kp.stripped_fpexts[2]]
                        .into_iter()
                        .flatten()
                    {
                        if !a_stripped_fpexts.contains(&item) {
                            a_stripped_fpexts.push(item);
                        }
                    }
                    for item in [kp.stripped_fpexts[1], kp.stripped_fpexts[3]]
                        .into_iter()
                        .flatten()
                    {
                        if !b_stripped_fpexts.contains(&item) {
                            b_stripped_fpexts.push(item);
                        }
                    }
                }
                let mut dup_load_vals = Vec::new();
                for (&dup, &canon) in &canon_loads {
                    if a_vals.contains(&canon) || b_vals.contains(&canon) {
                        dup_load_vals.push(dup);
                    }
                }
                quads.push(RawQuad {
                    block,
                    fmt,
                    k_pairs: q_kps,
                    a_vals,
                    b_vals,
                    a_staged_vals,
                    b_staged_vals,
                    c_vals,
                    d_vals,
                    emit_at,
                    emit_pos,
                    a_direct: *a_dl,
                    b_direct: *b_dl,
                    a_stripped_fpexts,
                    b_stripped_fpexts,
                    dup_load_vals,
                });
            }
        }
    }

    quads.sort_by_key(|q| q.emit_pos);
    quads
}

/// Pair strips into 2-element groups, prioritizing pairs whose 4 quadrants form a direct `16×16`
/// memory load (returning `(first, second, Option<MatchedDirectLoad>)` in geometric order).
fn pair_strips<F>(
    strips: &[[ValueId; 2]],
    mut check_direct: F,
) -> Vec<([ValueId; 2], [ValueId; 2], Option<MatchedDirectLoad>)>
where
    F: FnMut([ValueId; 2], [ValueId; 2]) -> Option<(bool, MatchedDirectLoad)>,
{
    let n = strips.len();
    let mut matched = vec![false; n];
    let mut out = Vec::new();
    // Pass 1: greedily match geometrically adjacent direct-load pairs.
    for (i, &si) in strips.iter().enumerate() {
        if matched.get(i).copied().unwrap_or(true) {
            continue;
        }
        for (j, &sj) in strips.iter().enumerate().skip(i + 1) {
            if matched.get(j).copied().unwrap_or(true) {
                continue;
            }
            if let Some((swapped, dl)) = check_direct(si, sj) {
                if let Some(slot) = matched.get_mut(i) {
                    *slot = true;
                }
                if let Some(slot) = matched.get_mut(j) {
                    *slot = true;
                }
                let (s0, s1) = if swapped { (sj, si) } else { (si, sj) };
                out.push((s0, s1, Some(dl)));
                break;
            }
        }
    }
    // Pass 2: pair remaining unmatched strips (e.g. register-dequantized `qmm` fragments) in order.
    let mut rem = strips
        .iter()
        .copied()
        .zip(matched.iter().copied())
        .filter_map(|(s, used)| (!used).then_some(s));
    while let (Some(s0), Some(s1)) = (rem.next(), rem.next()) {
        out.push((s0, s1, None));
    }
    out
}

/// Plan `2×2` `8×8` -> `16×16×16` Wave32 WMMA coalescing for the current function.
///
/// Called in `lower::select` right after `access::local::choose_words(&mut cx, tier)`.
pub(crate) fn plan(
    cx: &mut SelectCx<'_>,
    strategy: &[Option<Strategy>],
    slots: &[Option<SlotChoice>],
    tier: Tier,
    m: &mut Meter,
) {
    // 1. Capability, kill-switch, tier, partial-group, and VMM gates.
    //    Note: `predication.is_some()` is scoped per block/chain (uniform K-loops still coalesce
    //    even when a boundary-guarded epilogue or conditional barrier enables predication).
    if crate::env_vars::simd_wmma_disabled() {
        return;
    }
    if cx.stage != Stage::Kernel || tier != Tier::Direct {
        return;
    }
    if cx.inputs.flat_grid {
        return;
    }
    // Keep sub-32 / workgroup-barrier partial-group kernels (`predication.partial_groups == true`)
    // on the safe fallback; allow barrier-free `partial_threadgroups && !partial_groups` kernels
    // to coalesce subgroup-uniform WMMA quads (with non-Workgroup loads/stores forced through
    // per-lane bounds-checked `StagedLds` / `UnpackToFragments`).
    if cx
        .families
        .simd
        .predication
        .as_ref()
        .is_some_and(|p| p.partial_groups)
    {
        return;
    }
    let features = &cx.profile.fields().enabled.features;
    if !cx.profile.fields().vulkan_memory_model
        || !features.contains(&VkFeature::CooperativeMatrix)
        || !features.contains(&VkFeature::VulkanMemoryModel)
        || !features.contains(&VkFeature::VulkanMemoryModelDeviceScope)
    {
        return;
    }
    if cx.families.memory_model.coherent_resources {
        return;
    }
    let storage_images =
        cx.descriptors.storage_images > 0 || cx.families.texture.heap_storage_images();
    if storage_images {
        return;
    }

    // 2. Collect use-def, CFG, and dominator maps, and extract candidate `2×2` quads per uniform
    //    block. Under `partial_threadgroups` (without `predication.partial_groups`), `simd::partly_live`
    //    marks every MAC conservatively; compute workgroup uniformity here so uniform blocks still
    //    coalesce while divergent branches remain excluded.
    let partial_uniform = if cx.inputs.partial_threadgroups {
        divergent::workgroup_uniformity(cx, m).ok()
    } else {
        None
    };
    let (uses, def_block) = collect_uses(cx);
    let preds = collect_preds(cx);
    let doms = compute_doms(cx, &preds);

    let mut raw_quads: Vec<RawQuad> = Vec::new();
    for (b, _) in cx.body.blocks.iter() {
        raw_quads.extend(extract_block_quads(
            cx,
            strategy,
            slots,
            b,
            &uses,
            &def_block,
            &doms,
            partial_uniform.as_ref(),
        ));
    }
    if let Some(u) = &partial_uniform {
        m.release(u.ledger_bytes());
    }
    if raw_quads.is_empty() {
        return;
    }

    // Cache per-block predicated sync segment maps for fast cross-segment checks.
    let is_predicated = cx.families.simd.predication.is_some();
    let mut seg_cache: BTreeMap<BlockId, (BTreeMap<InstId, usize>, usize)> = BTreeMap::new();
    let same_segment = |cache: &mut BTreeMap<BlockId, (BTreeMap<InstId, usize>, usize)>,
                        b: BlockId,
                        i0: InstId,
                        i1: InstId|
     -> bool {
        if !is_predicated {
            return true;
        }
        let (segs, _) = cache
            .entry(b)
            .or_insert_with(|| block_sync_segs(cx, strategy, b));
        segs.get(&i0) == segs.get(&i1)
    };
    let in_last_segment = |cache: &mut BTreeMap<BlockId, (BTreeMap<InstId, usize>, usize)>,
                           b: BlockId,
                           inst: InstId|
     -> bool {
        if !is_predicated {
            return true;
        }
        let (segs, last) = cache
            .entry(b)
            .or_insert_with(|| block_sync_segs(cx, strategy, b));
        segs.get(&inst).copied() == Some(*last)
    };

    // 3. Chain consecutive quads within the same block & predicated segment
    //    (`Q_prev.d_vals == Q_next.c_vals` and `Q_prev.d_vals` have no other uses).
    let nq = raw_quads.len();
    let mut prev_quad: Vec<Option<usize>> = vec![None; nq];
    let mut next_quad: Vec<Option<usize>> = vec![None; nq];
    let mut by_dvals: BTreeMap<(BlockId, [ValueId; 4]), usize> = BTreeMap::new();
    for (i, q) in raw_quads.iter().enumerate() {
        if let Some(&p) = by_dvals.get(&(q.block, q.c_vals)) {
            if let Some(pq) = raw_quads.get(p) {
                if pq.fmt == q.fmt
                    && next_quad.get(p).copied().flatten().is_none()
                    && same_segment(&mut seg_cache, q.block, pq.emit_at, q.emit_at)
                {
                    // Verify every `d_vals[k]` of `p` is used ONLY by `q.k_pairs[k].m0_inst`.
                    let only_q = pq.d_vals.iter().zip(q.k_pairs.iter()).all(|(dv, kp)| {
                        uses.get(dv)
                            .is_some_and(|u| u.as_slice() == [(q.block, kp.m0_inst)])
                    });
                    if only_q {
                        if let Some(slot) = prev_quad.get_mut(i) {
                            *slot = Some(p);
                        }
                        if let Some(slot) = next_quad.get_mut(p) {
                            *slot = Some(i);
                        }
                    }
                }
            }
        }
        by_dvals.insert((q.block, q.d_vals), i);
    }

    // Group into maximal chains `[head, ..., tail]` within each block.
    let mut chains: Vec<Vec<usize>> = Vec::new();
    for (i, prev) in prev_quad.iter().enumerate() {
        if prev.is_some() {
            continue;
        }
        let mut ch = vec![i];
        let mut cur = i;
        while let Some(nx) = next_quad.get(cur).copied().flatten() {
            ch.push(nx);
            cur = nx;
        }
        chains.push(ch);
    }

    // 4. Determine LDS budget limits.
    //    - Zero-scratch direct chains (`DirectLoad` + loop-promoted accumulator + `DirectStore`)
    //      allocate 0 bytes of scratch and are NEVER blocked by dynamic `[[threadgroup(n)]]` or
    //      large static threadgroup arrays.
    //    - Staged chains use full per-simdgroup scratch when `static_tg + max_sg * slot <= limit`,
    //      or capped-slot scratch (`alloc_slots = min(num_sg, cap)` with `cap >= 8`) when large
    //      static LDS (e.g. MLX 32-48 KiB `As`+`Bs`) + worst-case 32 simdgroups would otherwise
    //      exceed 64 KiB.
    let limit = u64::from(cx.profile.fields().limits.max_compute_shared_memory_size);
    let vote_bytes = if cx
        .families
        .simd
        .predication
        .as_ref()
        .is_some_and(|p| p.vote_word)
    {
        u64::from(divergent::VOTE_BYTES)
    } else {
        0
    };
    let static_tg = workgroup::arena_bytes(access::local::static_workgroup_bytes(cx), 0)
        .saturating_add(vote_bytes);
    let has_dynamic_tg = cx
        .families
        .access
        .local
        .tg
        .as_ref()
        .is_some_and(|tg| !tg.regions.is_empty() || tg.imageblock.is_some());
    let max_sg = max_simdgroups(cx);
    const MIN_CAPPED_SLOTS: u64 = 8;
    let scratch_mode_for = |words_per_sg: u32| -> Option<Option<u32>> {
        if words_per_sg == 0 {
            return Some(None);
        }
        if has_dynamic_tg {
            return None;
        }
        let slot_bytes = u64::from(words_per_sg) * 4;
        let full = max_sg.saturating_mul(slot_bytes);
        if static_tg.saturating_add(full) <= limit {
            return Some(None);
        }
        // Capped-slot batching synchronizes with a workgroup barrier, which would deadlock under
        // `partial_threadgroups` where out-of-grid simdgroups return early at entry.
        if cx.inputs.partial_threadgroups {
            return None;
        }
        let free = limit.saturating_sub(static_tg);
        let cap = (free / slot_bytes).min(max_sg);
        if cap >= MIN_CAPPED_SLOTS {
            Some(Some(u32::try_from(cap).unwrap_or(u32::MAX)))
        } else {
            None
        }
    };
    let max_allowed_scratch: u32 = if scratch_mode_for(256).is_some() {
        256
    } else if scratch_mode_for(128).is_some() {
        128
    } else if scratch_mode_for(64).is_some() {
        64
    } else {
        0
    };

    // 5. Analyze each chain (loop accumulator promotion vs straight-line, C init, D finish,
    //    required scratch words) and filter against `max_allowed_scratch`.
    let mut plan = WmmaPlan::default();
    let mut direct_load_dedup: BTreeMap<(BlockId, [InstId; 4], WmmaFormat, CoopMatrixUse), usize> =
        BTreeMap::new();

    // Helper: intern a DirectLoadOp into `plan.direct_loads`, promoting `spill_to_var` if any
    // consumer lives in a different block or predicated segment.
    let intern_direct_load =
        |plan: &mut WmmaPlan,
         dedup: &mut BTreeMap<(BlockId, [InstId; 4], WmmaFormat, CoopMatrixUse), usize>,
         vals: [ValueId; 4],
         fmt: WmmaFormat,
         use_kind: CoopMatrixUse,
         dl: MatchedDirectLoad,
         spill_to_var: bool|
         -> usize {
            let (load_blk, insts, emit_at, mem) = dl;
            let key = (load_blk, insts, fmt, use_kind);
            if let Some(&idx) = dedup.get(&key) {
                if spill_to_var {
                    if let Some(existing) = plan.direct_loads.get_mut(idx) {
                        existing.spill_to_var = true;
                    }
                }
                return idx;
            }
            let idx = plan.direct_loads.len();
            plan.direct_loads.push(DirectLoadOp {
                block: load_blk,
                emit_at,
                insts,
                vals,
                fmt,
                use_kind,
                mem,
                spill_to_var,
            });
            dedup.insert(key, idx);
            idx
        };

    // Keep track of which instructions are used by planned direct loads/fills/fpexts so we only
    // suppress those with zero remaining scalar users.
    let mut planned_direct_load_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut planned_fill_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut planned_stripped_fpexts: BTreeSet<(ValueId, InstId)> = BTreeSet::new();

    for ch in chains {
        let (Some(&head_i), Some(&tail_i)) = (ch.first(), ch.last()) else {
            continue;
        };
        let (Some(head), Some(tail)) = (raw_quads.get(head_i), raw_quads.get(tail_i)) else {
            continue;
        };
        let block = head.block;
        let fmt = head.fmt;

        // Try persistent loop-carried accumulator promotion first.
        let loop_cand = try_match_loop_acc(
            cx, strategy, slots, head, tail, &uses, &def_block, &preds, &doms,
        );

        // Compute minimum scratch words required for this entire chain.
        let mut chain_req_words: u32 = 0;
        let mut chain_pref_words: u32 = 0;
        for &qi in &ch {
            let Some(q) = raw_quads.get(qi) else {
                continue;
            };
            let a_staged = q.a_direct.is_none();
            let b_staged = q.b_direct.is_none();
            if a_staged || b_staged {
                let ab_words = q.fmt.ab_scratch_words();
                chain_req_words = chain_req_words.max(ab_words);
                chain_pref_words = chain_pref_words.max(if a_staged && b_staged {
                    ab_words * 2
                } else {
                    ab_words
                });
            }
        }

        enum ChainMode {
            Loop {
                pred_init: BlockId,
                header: BlockId,
                loop_blocks: BTreeSet<BlockId>,
                phis: [ValueId; 4],
                init_vals: [ValueId; 4],
                exit_phis: Option<[ValueId; 4]>,
                init_kind: LoopInitPlan,
                exit_plan: Option<LoopExitPlan>,
            },
            Straight {
                init_kind: StraightInitPlan,
                store_plan: Option<([InstId; 4], InstId, DirectMem)>,
            },
        }
        enum LoopInitPlan {
            Zero,
            Splat(ValueId),
            DirectLoad([ValueId; 4], MatchedDirectLoad),
            StagedLds([ValueId; 4]),
        }
        enum LoopExitPlan {
            DirectStore {
                block: BlockId,
                vals: [ValueId; 4],
                store: ([InstId; 4], InstId, DirectMem),
            },
            Unpack {
                block: BlockId,
                vals: [ValueId; 4],
            },
        }
        enum StraightInitPlan {
            Zero,
            Splat(ValueId),
            DirectLoad([ValueId; 4], MatchedDirectLoad),
            StagedLds([ValueId; 4]),
        }

        let mode = if let Some(lc) = loop_cand {
            let init_kind = match lc.init_direct {
                Some(dl) => LoopInitPlan::DirectLoad(lc.init_vals, dl),
                None => match lc.init_fill {
                    Some(AccInit::Zero) => LoopInitPlan::Zero,
                    Some(AccInit::Splat(s)) => LoopInitPlan::Splat(s),
                    _ => {
                        chain_req_words = chain_req_words.max(fmt.cd_scratch_words());
                        chain_pref_words = chain_pref_words.max(fmt.cd_scratch_words());
                        LoopInitPlan::StagedLds(lc.init_vals)
                    }
                },
            };
            let exit_plan = match lc.exit {
                None => None,
                Some(LoopExitCand {
                    block: exit_blk,
                    vals: exit_vals,
                    ignore_uses,
                    allow_direct_store,
                }) => {
                    let st = if allow_direct_store {
                        match_direct_store(
                            cx,
                            strategy,
                            slots,
                            exit_blk,
                            exit_vals,
                            &uses,
                            ignore_uses,
                        )
                    } else {
                        None
                    };
                    if let Some(st) = st {
                        Some(LoopExitPlan::DirectStore {
                            block: exit_blk,
                            vals: exit_vals,
                            store: st,
                        })
                    } else {
                        chain_req_words = chain_req_words.max(fmt.cd_scratch_words());
                        chain_pref_words = chain_pref_words.max(fmt.cd_scratch_words());
                        Some(LoopExitPlan::Unpack {
                            block: exit_blk,
                            vals: exit_vals,
                        })
                    }
                }
            };
            ChainMode::Loop {
                pred_init: lc.pred_init,
                header: lc.header,
                loop_blocks: lc.loop_blocks,
                phis: lc.phis,
                init_vals: lc.init_vals,
                exit_phis: lc.exit_phis,
                init_kind,
                exit_plan,
            }
        } else {
            // Straight-line chain in `block`.
            let init_kind = if let Some(fill_init) =
                match_uniform_fill(cx, strategy, block, head.c_vals, &def_block)
            {
                match fill_init {
                    AccInit::Zero => StraightInitPlan::Zero,
                    AccInit::Splat(s) => StraightInitPlan::Splat(s),
                    _ => unreachable!(),
                }
            } else if let Some(dl) =
                match_direct_load(cx, strategy, slots, block, &def_block, &doms, head.c_vals)
            {
                StraightInitPlan::DirectLoad(head.c_vals, dl)
            } else {
                chain_req_words = chain_req_words.max(fmt.cd_scratch_words());
                chain_pref_words = chain_pref_words.max(fmt.cd_scratch_words());
                StraightInitPlan::StagedLds(head.c_vals)
            };
            let store_plan =
                match_direct_store(cx, strategy, slots, block, tail.d_vals, &uses, None)
                    .filter(|st| same_segment(&mut seg_cache, block, tail.emit_at, st.1));
            if store_plan.is_none() {
                chain_req_words = chain_req_words.max(fmt.cd_scratch_words());
                chain_pref_words = chain_pref_words.max(fmt.cd_scratch_words());
            }
            ChainMode::Straight {
                init_kind,
                store_plan,
            }
        };

        // Enforce strict LDS budget (64 KiB on RDNA 4). If this chain exceeds budget, drop it
        // cleanly so it falls back to exact scalar `matrix.rs` lowering!
        if chain_req_words > max_allowed_scratch {
            continue;
        }
        let chosen_words = if chain_pref_words <= max_allowed_scratch
            && (scratch_mode_for(chain_pref_words) == Some(None)
                || scratch_mode_for(chain_req_words) != Some(None))
        {
            chain_pref_words
        } else {
            chain_req_words
        };
        plan.scratch_words_per_sg = plan.scratch_words_per_sg.max(chosen_words);

        // Commit the chain into `plan`!
        let mut pending_store: Option<(BlockId, StoreSrc, ([InstId; 4], InstId, DirectMem))> = None;

        let (head_acc_in, tail_acc_out) = match mode {
            ChainMode::Loop {
                pred_init,
                header,
                loop_blocks,
                phis,
                init_vals,
                exit_phis,
                init_kind,
                exit_plan,
            } => {
                let acc_init = match init_kind {
                    LoopInitPlan::Zero => {
                        for &iv in &init_vals {
                            planned_fill_vals.insert(iv);
                        }
                        AccInit::Zero
                    }
                    LoopInitPlan::Splat(s) => {
                        for &iv in &init_vals {
                            planned_fill_vals.insert(iv);
                        }
                        AccInit::Splat(s)
                    }
                    LoopInitPlan::DirectLoad(ivs, dl) => {
                        for &v in &ivs {
                            planned_direct_load_vals.insert(v);
                        }
                        let spill =
                            dl.0 != pred_init || !in_last_segment(&mut seg_cache, pred_init, dl.2);
                        let dl_idx = intern_direct_load(
                            &mut plan,
                            &mut direct_load_dedup,
                            ivs,
                            fmt,
                            CoopMatrixUse::MatrixAccumulator,
                            dl,
                            spill,
                        );
                        AccInit::DirectLoad(dl_idx)
                    }
                    LoopInitPlan::StagedLds(ivs) => AccInit::StagedLds(ivs),
                };
                let acc_id = plan.loop_accs.len();
                let exit = match exit_plan {
                    None => None,
                    Some(LoopExitPlan::DirectStore {
                        block: eb,
                        vals,
                        store,
                    }) => {
                        pending_store = Some((eb, StoreSrc::LoopVar(acc_id), store));
                        Some(LoopExit::DirectStore { block: eb, vals })
                    }
                    Some(LoopExitPlan::Unpack { block: eb, vals }) => {
                        Some(LoopExit::UnpackAtEntry { block: eb, vals })
                    }
                };
                plan.loop_accs.push(LoopAcc {
                    fmt,
                    pred_init,
                    init: acc_init,
                    init_vals,
                    header,
                    loop_blocks,
                    phis,
                    back_vals: tail.d_vals,
                    exit_phis,
                    exit,
                });
                (QuadAccIn::LoopVar(acc_id), QuadAccOut::StoreLoopVar(acc_id))
            }
            ChainMode::Straight {
                init_kind,
                store_plan,
            } => {
                let acc_init = match init_kind {
                    StraightInitPlan::Zero => {
                        for &v in &head.c_vals {
                            planned_fill_vals.insert(v);
                        }
                        AccInit::Zero
                    }
                    StraightInitPlan::Splat(s) => {
                        for &v in &head.c_vals {
                            planned_fill_vals.insert(v);
                        }
                        AccInit::Splat(s)
                    }
                    StraightInitPlan::DirectLoad(cvs, dl) => {
                        for &v in &cvs {
                            planned_direct_load_vals.insert(v);
                        }
                        let spill = dl.0 != block
                            || !same_segment(&mut seg_cache, block, dl.2, head.emit_at);
                        let dl_idx = intern_direct_load(
                            &mut plan,
                            &mut direct_load_dedup,
                            cvs,
                            fmt,
                            CoopMatrixUse::MatrixAccumulator,
                            dl,
                            spill,
                        );
                        AccInit::DirectLoad(dl_idx)
                    }
                    StraightInitPlan::StagedLds(cvs) => AccInit::StagedLds(cvs),
                };
                let tail_out = if let Some(st) = store_plan {
                    // `StoreSrc::Quad` index will be filled once the tail quad is pushed.
                    pending_store = Some((block, StoreSrc::Quad(usize::MAX), st));
                    QuadAccOut::KeepTransient
                } else {
                    QuadAccOut::UnpackToFragments
                };
                (QuadAccIn::Init(acc_init), tail_out)
            }
        };

        let mut prev_emitted_idx: Option<usize> = None;
        for (pos_in_ch, &qi) in ch.iter().enumerate() {
            let Some(q) = raw_quads.get(qi) else {
                continue;
            };
            planned_direct_load_vals.extend(q.dup_load_vals.iter().copied());
            let a_src = match q.a_direct {
                Some(dl) => {
                    for &(fv, fid, _) in &q.a_stripped_fpexts {
                        planned_stripped_fpexts.insert((fv, fid));
                    }
                    for &v in &q.a_vals {
                        planned_direct_load_vals.insert(v);
                    }
                    let spill =
                        dl.0 != q.block || !same_segment(&mut seg_cache, q.block, dl.2, q.emit_at);
                    let idx = intern_direct_load(
                        &mut plan,
                        &mut direct_load_dedup,
                        q.a_vals,
                        fmt,
                        CoopMatrixUse::MatrixA,
                        dl,
                        spill,
                    );
                    OperandSrc::Direct(idx)
                }
                None => {
                    for &(fv, fid, same_block) in &q.a_stripped_fpexts {
                        if same_block {
                            planned_stripped_fpexts.insert((fv, fid));
                        }
                    }
                    OperandSrc::StagedLds(q.a_staged_vals)
                }
            };
            let b_src = match q.b_direct {
                Some(dl) => {
                    for &(fv, fid, _) in &q.b_stripped_fpexts {
                        planned_stripped_fpexts.insert((fv, fid));
                    }
                    for &v in &q.b_vals {
                        planned_direct_load_vals.insert(v);
                    }
                    let spill =
                        dl.0 != q.block || !same_segment(&mut seg_cache, q.block, dl.2, q.emit_at);
                    let idx = intern_direct_load(
                        &mut plan,
                        &mut direct_load_dedup,
                        q.b_vals,
                        fmt,
                        CoopMatrixUse::MatrixB,
                        dl,
                        spill,
                    );
                    OperandSrc::Direct(idx)
                }
                None => {
                    for &(fv, fid, same_block) in &q.b_stripped_fpexts {
                        if same_block {
                            planned_stripped_fpexts.insert((fv, fid));
                        }
                    }
                    OperandSrc::StagedLds(q.b_staged_vals)
                }
            };
            let c_in = match prev_emitted_idx {
                None => head_acc_in,
                Some(prev) => QuadAccIn::PrevQuad(prev),
            };
            let out = if pos_in_ch + 1 == ch.len() {
                tail_acc_out
            } else {
                QuadAccOut::KeepTransient
            };
            let q_out_idx = plan.quads.len();
            let bridge_insts: Vec<InstId> = q
                .k_pairs
                .iter()
                .flat_map(|kp| kp.bridge_insts.into_iter().flatten())
                .collect();
            plan.quads.push(WmmaQuad {
                block: q.block,
                emit_at: q.emit_at,
                fmt,
                a: a_src,
                b: b_src,
                c: c_in,
                out,
                m0_insts: q.k_pairs.map(|kp| kp.m0_inst),
                m1_insts: q.k_pairs.map(|kp| kp.m1_inst),
                bridge_insts,
                d_vals: q.d_vals,
            });
            prev_emitted_idx = Some(q_out_idx);
        }

        if let Some((sb, src, st)) = pending_store {
            let final_src = match src {
                StoreSrc::Quad(usize::MAX) => {
                    let Some(last_q) = prev_emitted_idx else {
                        continue;
                    };
                    StoreSrc::Quad(last_q)
                }
                other => other,
            };
            plan.direct_stores.push(DirectStoreOp {
                block: sb,
                emit_at: st.1,
                insts: st.0,
                fmt,
                src: final_src,
                mem: st.2,
            });
        }
    }

    if plan.is_empty() {
        return;
    }

    plan.scratch_slot_cap = scratch_mode_for(plan.scratch_words_per_sg).flatten();

    // 6. Request `u16` narrow views on any `DirectMemTarget::View { use_u16_view: true }` slot so
    //    `access::declare` emits the `StorageBuffer { u16[] }` descriptor view we address.
    for mem in plan
        .direct_loads
        .iter()
        .map(|d| &d.mem)
        .chain(plan.direct_stores.iter().map(|s| &s.mem))
    {
        if let DirectMemTarget::View {
            slot_idx,
            use_u16_view: true,
            ..
        } = mem.target
        {
            let entry = cx
                .families
                .access
                .units
                .entry(slot_idx)
                .or_insert(Units::NONE);
            entry.u16 = true;
        }
    }

    // 7. Build lookup indices (`suppressed_insts`, `suppressed_phis`, `skip_imports`, triggers).
    finalize_plan_indices(
        cx,
        &mut plan,
        &uses,
        &def_block,
        &planned_direct_load_vals,
        &planned_fill_vals,
        &planned_stripped_fpexts,
    );

    // 8. Activate Vulkan Memory Model (`CooperativeMatrixKHR` mandates `VulkanMemoryModel`!)
    //    and ensure `OpBits::SHUFFLE` is declared whenever FP8 LDS staging uses XOR lane pairing.
    if plan.quads.iter().any(|q| q.fmt.is_fp8()) {
        cx.families.simd.direct_ops = cx.families.simd.direct_ops.union(OpBits::SHUFFLE);
    }
    cx.families.memory_model.model = BarrierModel::Vulkan;
    cx.families.simd.wmma = plan;
}

/// Candidate loop exit handling.
struct LoopExitCand {
    block: BlockId,
    vals: [ValueId; 4],
    ignore_uses: Option<[(BlockId, InstId); 4]>,
    allow_direct_store: bool,
}

/// Candidate loop-carried accumulator match.
struct LoopAccCand {
    pred_init: BlockId,
    header: BlockId,
    loop_blocks: BTreeSet<BlockId>,
    phis: [ValueId; 4],
    init_vals: [ValueId; 4],
    init_fill: Option<AccInit>,
    init_direct: Option<MatchedDirectLoad>,
    exit_phis: Option<[ValueId; 4]>,
    exit: Option<LoopExitCand>,
}

/// Attempt to match `head`..`tail` in block `body_blk` against a loop-carried 2×2 phi accumulator.
/// Supports `do-while`, `for`-loops, multi-block K-loops (internal prefetch/guard diamonds and
/// separate latches), LCSSA / guarded-loop merge exit phis (`if (k_tiles > 0)`), and multi-block
/// post-loop epilogues (`store_fast` / `store_safe`).
#[allow(clippy::too_many_arguments)]
fn try_match_loop_acc(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    slots: &[Option<SlotChoice>],
    head: &RawQuad,
    tail: &RawQuad,
    uses: &BTreeMap<ValueId, Vec<(BlockId, InstId)>>,
    def_block: &BTreeMap<ValueId, BlockId>,
    preds: &BTreeMap<BlockId, Vec<BlockId>>,
    doms: &BTreeMap<BlockId, BTreeSet<BlockId>>,
) -> Option<LoopAccCand> {
    let body_blk = head.block;
    if !is_uniform_block(cx, body_blk) {
        return None;
    }
    let phis = head.c_vals;
    // All 4 `c_vals` must be distinct Phi instructions in the same header block `H`.
    let [p0, p1, p2, p3] = phis;
    if p0 == p1 || p0 == p2 || p0 == p3 || p1 == p2 || p1 == p3 || p2 == p3 {
        return None;
    }
    let mut header_opt: Option<BlockId> = None;
    let mut pred_init_opt: Option<BlockId> = None;
    let mut latch_opt: Option<BlockId> = None;
    let mut init_vals = [phis[0]; 4];
    let mut phi_inst_ids = [InstId::new(0); 4];
    for (((&pv, &back_v), iv_slot), pid_slot) in phis
        .iter()
        .zip(tail.d_vals.iter())
        .zip(init_vals.iter_mut())
        .zip(phi_inst_ids.iter_mut())
    {
        let h = *def_block.get(&pv)?;
        match header_opt {
            None => header_opt = Some(h),
            Some(prev) if prev == h => {}
            _ => return None,
        }
        let Some(Value::Inst(pid)) = value_of_id(cx, pv) else {
            return None;
        };
        *pid_slot = pid;
        let InstKind::Phi { incoming, .. } = &cx.body.insts.get(pid)?.kind else {
            return None;
        };
        if incoming.len() != 2 {
            return None;
        }
        // One incoming edge must carry `tail.d_vals[i]` from a latch block dominated by `body_blk`.
        let mut found_back: Option<BlockId> = None;
        let mut found_init: Option<(ValueId, BlockId)> = None;
        for &(val, from) in incoming.iter() {
            let vid = cx.values.id(val)?;
            if vid == back_v && dominates(doms, body_blk, from) && found_back.is_none() {
                found_back = Some(from);
            } else {
                found_init = Some((vid, from));
            }
        }
        let l_blk = found_back?;
        match latch_opt {
            None => latch_opt = Some(l_blk),
            Some(prev) if prev == l_blk => {}
            _ => return None,
        }
        let (iv, p_init) = found_init?;
        match pred_init_opt {
            None => pred_init_opt = Some(p_init),
            Some(prev) if prev == p_init => {}
            _ => return None,
        }
        *iv_slot = iv;
    }
    let header = header_opt?;
    let pred_init = pred_init_opt?;
    let latch = latch_opt?;
    if !is_uniform_block(cx, header) {
        return None;
    }
    let loop_blocks = natural_loop(header, latch, preds);
    if !loop_blocks.contains(&body_blk) || loop_blocks.contains(&pred_init) {
        return None;
    }
    if !dominates(doms, header, body_blk) || !dominates(doms, body_blk, latch) {
        return None;
    }
    if !body_is_single_exec_per_trip(cx, header, body_blk, &loop_blocks) {
        return None;
    }

    // Classify all uses of `phis` and `tail.d_vals` inside vs outside `loop_blocks`.
    let mut ext_phi_uses: [Vec<(BlockId, InstId)>; 4] = Default::default();
    for (slot, (&pv, kp)) in ext_phi_uses
        .iter_mut()
        .zip(phis.iter().zip(head.k_pairs.iter()))
    {
        let u = uses.get(&pv)?;
        for &(ub, uid) in u {
            if ub == body_blk && uid == kp.m0_inst {
                continue;
            }
            if loop_blocks.contains(&ub) {
                return None;
            }
            slot.push((ub, uid));
        }
    }

    let mut ext_back_uses: [Vec<(BlockId, InstId)>; 4] = Default::default();
    for (slot, (&dv, &pid)) in ext_back_uses
        .iter_mut()
        .zip(tail.d_vals.iter().zip(phi_inst_ids.iter()))
    {
        let u = uses.get(&dv)?;
        for &(ub, uid) in u {
            if ub == header && uid == pid {
                continue;
            }
            if loop_blocks.contains(&ub) {
                return None;
            }
            slot.push((ub, uid));
        }
    }

    let has_phi_ext = ext_phi_uses.iter().any(|v| !v.is_empty());
    let has_back_ext = ext_back_uses.iter().any(|v| !v.is_empty());
    if has_phi_ext && has_back_ext {
        return None;
    }

    let mut init_blk = pred_init;
    let mut exit_phis_opt: Option<[ValueId; 4]> = None;
    let exit = if !has_phi_ext && !has_back_ext {
        None
    } else {
        if has_phi_ext && !body_cannot_exit_before_header(cx, header, body_blk, &loop_blocks) {
            return None;
        }
        let (src_vals, ext_uses, loop_ign) = if has_phi_ext {
            (
                phis,
                &ext_phi_uses,
                head.k_pairs.map(|kp| (body_blk, kp.m0_inst)),
            )
        } else {
            (
                tail.d_vals,
                &ext_back_uses,
                phi_inst_ids.map(|pid| (header, pid)),
            )
        };

        // Collect all exit blocks reachable from `loop_blocks`.
        let mut loop_exits: BTreeSet<BlockId> = BTreeSet::new();
        for &lb in &loop_blocks {
            for succ in cx.body.successors(lb) {
                if !loop_blocks.contains(&succ) {
                    loop_exits.insert(succ);
                }
            }
        }
        if loop_exits.len() != 1 {
            return None;
        }
        let eb = *loop_exits.iter().next()?;
        if !is_uniform_block(cx, eb) {
            return None;
        }

        // Check if every external use of `src_vals[i]` is a single distinct LCSSA/merge `Phi` in `eb`.
        let maybe_exit_phis: Option<[ValueId; 4]> = (|| {
            let mut eps = [phis[0]; 4];
            for (ep_dst, eu) in eps.iter_mut().zip(ext_uses.iter()) {
                let &[(ub, uid)] = eu.as_slice() else {
                    return None;
                };
                if ub != eb {
                    return None;
                }
                if !matches!(
                    cx.body.insts.get(uid).map(|n| &n.kind),
                    Some(InstKind::Phi { .. })
                ) {
                    return None;
                }
                *ep_dst = cx.values.inst(uid)?;
            }
            if eps[0] == eps[1]
                || eps[0] == eps[2]
                || eps[0] == eps[3]
                || eps[1] == eps[2]
                || eps[1] == eps[3]
                || eps[2] == eps[3]
            {
                return None;
            }
            Some(eps)
        })();

        if let Some(eps) = maybe_exit_phis {
            // Validate every incoming edge of each exit phi `eps[i]`:
            // - From inside `loop_blocks`: MUST carry `src_vals[i]`.
            // - From outside `loop_blocks`: MUST carry `init_vals[i]` (guarded-loop bypass!).
            let mut bypass_preds: BTreeSet<BlockId> = BTreeSet::new();
            for ((&ep, &sv), &iv) in eps.iter().zip(src_vals.iter()).zip(init_vals.iter()) {
                let Some(Value::Inst(epid)) = value_of_id(cx, ep) else {
                    return None;
                };
                let InstKind::Phi { incoming, .. } = &cx.body.insts.get(epid)?.kind else {
                    return None;
                };
                if incoming.is_empty() {
                    return None;
                }
                let mut saw_loop_edge = false;
                for &(val, from) in incoming.iter() {
                    let vid = cx.values.id(val)?;
                    if loop_blocks.contains(&from) {
                        if vid != sv {
                            return None;
                        }
                        saw_loop_edge = true;
                    } else {
                        if vid != iv {
                            return None;
                        }
                        bypass_preds.insert(from);
                    }
                }
                if !saw_loop_edge {
                    return None;
                }
            }

            if !bypass_preds.is_empty() {
                // Find a single uniform dominator block for both `pred_init` and all `bypass_preds`.
                if bypass_preds
                    .iter()
                    .all(|&bp| dominates(doms, pred_init, bp))
                {
                    init_blk = pred_init;
                } else if let Some(&[guard_blk]) = preds.get(&pred_init).map(Vec::as_slice) {
                    if !loop_blocks.contains(&guard_blk)
                        && bypass_preds
                            .iter()
                            .all(|&bp| dominates(doms, guard_blk, bp))
                    {
                        init_blk = guard_blk;
                    } else {
                        return None;
                    }
                } else {
                    return None;
                }
            }
            exit_phis_opt = Some(eps);
            let all_ep_in_eb = eps.iter().all(|ep| {
                uses.get(ep)
                    .is_some_and(|u| u.iter().all(|&(ub, _)| ub == eb))
            });
            Some(LoopExitCand {
                block: eb,
                vals: eps,
                ignore_uses: None,
                allow_direct_store: all_ep_in_eb,
            })
        } else {
            // Direct uses of `src_vals` (no exit phis): `eb` must be entered ONLY from `loop_blocks`
            // and must dominate every external use (supporting multi-block epilogues!).
            let e_preds = preds.get(&eb)?;
            if e_preds.iter().any(|p| !loop_blocks.contains(p)) {
                return None;
            }
            for eu in ext_uses {
                for &(ub, uid) in eu {
                    if !dominates(doms, eb, ub) {
                        return None;
                    }
                    if matches!(
                        cx.body.insts.get(uid).map(|n| &n.kind),
                        Some(InstKind::Phi { .. })
                    ) {
                        return None;
                    }
                }
            }
            let all_in_eb = ext_uses
                .iter()
                .all(|eu| !eu.is_empty() && eu.iter().all(|&(ub, _)| ub == eb));
            Some(LoopExitCand {
                block: eb,
                vals: src_vals,
                ignore_uses: Some(loop_ign),
                allow_direct_store: all_in_eb,
            })
        }
    };

    if !is_uniform_block(cx, init_blk) {
        return None;
    }

    // Analyze `init_vals` in `init_blk`.
    let init_fill = match_uniform_fill(cx, strategy, init_blk, init_vals, def_block);
    let init_direct = if init_fill.is_none() && init_blk == pred_init {
        match_direct_load(cx, strategy, slots, init_blk, def_block, doms, init_vals)
    } else {
        None
    };
    // If `init_blk` was promoted to a guard block (not `pred_init`) and needs `StagedLds`, ensure
    // every `init_vals[i]` is available in `init_blk` (const/arg or defined in a block dominating `init_blk`).
    if init_blk != pred_init && init_fill.is_none() && init_direct.is_none() {
        for &iv in &init_vals {
            if let Some(&db) = def_block.get(&iv) {
                if !dominates(doms, db, init_blk) {
                    return None;
                }
            }
        }
    }

    Some(LoopAccCand {
        pred_init: init_blk,
        header,
        loop_blocks,
        phis,
        init_vals,
        init_fill,
        init_direct,
        exit_phis: exit_phis_opt,
        exit,
    })
}

/// Populate `suppressed_insts`, `suppressed_phis`, `skip_imports`, and instruction trigger maps.
fn finalize_plan_indices(
    cx: &SelectCx<'_>,
    plan: &mut WmmaPlan,
    uses: &BTreeMap<ValueId, Vec<(BlockId, InstId)>>,
    def_block: &BTreeMap<ValueId, BlockId>,
    planned_direct_load_vals: &BTreeSet<ValueId>,
    planned_fill_vals: &BTreeSet<ValueId>,
    planned_stripped_fpexts: &BTreeSet<(ValueId, InstId)>,
) {
    // 1. Triggers and guaranteed-suppressed instructions (`m0`, `m1`, `DirectStore`, `LoopAcc` phis).
    for (qi, q) in plan.quads.iter().enumerate() {
        plan.quad_at.insert(q.emit_at, qi);
        for &id in &q.m0_insts {
            plan.suppressed_insts.insert(id);
        }
        for &id in &q.bridge_insts {
            plan.suppressed_insts.insert(id);
        }
        for &id in &q.m1_insts {
            if id != q.emit_at {
                plan.suppressed_insts.insert(id);
            }
        }
    }
    for (di, dl) in plan.direct_loads.iter().enumerate() {
        plan.load_at.entry(dl.emit_at).or_default().push(di);
    }
    for (si, ds) in plan.direct_stores.iter().enumerate() {
        plan.store_at.insert(ds.emit_at, si);
        for &id in &ds.insts {
            if id != ds.emit_at {
                plan.suppressed_insts.insert(id);
            }
        }
    }
    for (ai, acc) in plan.loop_accs.iter().enumerate() {
        plan.init_at_end.entry(acc.pred_init).or_default().push(ai);
        for &pv in &acc.phis {
            plan.suppressed_phis.insert(pv);
        }
        if let Some(eps) = acc.exit_phis {
            for ep in eps {
                plan.suppressed_phis.insert(ep);
            }
        }
        if let Some(LoopExit::UnpackAtEntry { block, .. }) = acc.exit {
            plan.unpack_at_entry.entry(block).or_default().push(ai);
        }
    }

    // 2. Collect every instruction handled/suppressed by WMMA (`quad_at`, `store_at`,
    //    `suppressed_insts`, and `suppressed_phis` insts).
    let is_wmma_consumed = |uid: InstId| -> bool {
        if plan.suppressed_insts.contains(&uid)
            || plan.quad_at.contains_key(&uid)
            || plan.store_at.contains_key(&uid)
        {
            return true;
        }
        cx.values
            .inst(uid)
            .is_some_and(|v| plan.suppressed_phis.contains(&v))
    };

    // Wait: a `StagedLds` operand in a WMMA quad or LoopAcc init STILL NEEDS its `<64 x T>` value!
    // Collect all values whose `<64 x T>` fragment representation is STILL read by WMMA (`StagedLds`).
    let mut staged_vals: BTreeSet<ValueId> = BTreeSet::new();
    for q in &plan.quads {
        if let OperandSrc::StagedLds(vs) = q.a {
            staged_vals.extend(vs);
        }
        if let OperandSrc::StagedLds(vs) = q.b {
            staged_vals.extend(vs);
        }
        if let QuadAccIn::Init(AccInit::StagedLds(vs)) = q.c {
            staged_vals.extend(vs);
        }
    }
    for acc in &plan.loop_accs {
        if let AccInit::StagedLds(vs) = acc.init {
            staged_vals.extend(vs);
        }
    }

    // 3a. Suppress stripped `fpext <64 x f16|bf16> to <64 x f32>` instructions first when all of
    //     their uses are WMMA-consumed so their underlying `Load8x8` instructions can also be
    //     suppressed cleanly in step 3b.
    let mut suppressed_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut fpexts_to_suppress = Vec::new();
    for &(fv, fid) in planned_stripped_fpexts {
        if staged_vals.contains(&fv) {
            continue;
        }
        let all_consumed = uses
            .get(&fv)
            .is_some_and(|u| u.iter().all(|&(_, uid)| is_wmma_consumed(uid)));
        if all_consumed {
            fpexts_to_suppress.push(fid);
            suppressed_vals.insert(fv);
        }
    }
    plan.suppressed_insts.extend(fpexts_to_suppress);

    // 3b. Suppress `Load8x8` and `Fill` instructions ONLY when all of their uses are WMMA-consumed
    //     and none of them are needed as `<64 x T>` `StagedLds` operands.
    let is_wmma_consumed_after_fpext = |uid: InstId| -> bool {
        if plan.suppressed_insts.contains(&uid)
            || plan.quad_at.contains_key(&uid)
            || plan.store_at.contains_key(&uid)
        {
            return true;
        }
        cx.values
            .inst(uid)
            .is_some_and(|v| plan.suppressed_phis.contains(&v))
    };
    let mut to_suppress = Vec::new();
    for &v in planned_direct_load_vals
        .iter()
        .chain(planned_fill_vals.iter())
    {
        if staged_vals.contains(&v) {
            continue;
        }
        let Some(Value::Inst(id)) = value_of_id(cx, v) else {
            continue;
        };
        let all_consumed = uses
            .get(&v)
            .is_some_and(|u| u.iter().all(|&(_, uid)| is_wmma_consumed_after_fpext(uid)));
        if all_consumed {
            to_suppress.push(id);
            suppressed_vals.insert(v);
        }
    }
    plan.suppressed_insts.extend(to_suppress);

    // 4. Compute `skip_imports`: skip loading a demoted `<64 x T>` variable at top of block `b`
    //    whenever `v` is a suppressed `fpext`/`Fill`/`Load8x8` OR a promoted `LoopAcc` phi/back-val
    //    inside the loop (leaving post-exit child blocks free to import unpacked demoted vars!).
    for &sv in &suppressed_vals {
        let db = def_block.get(&sv).copied();
        if let Some(u) = uses.get(&sv) {
            for &(ub, _) in u {
                if Some(ub) != db {
                    plan.skip_imports.insert((ub, sv));
                }
            }
        }
    }
    for acc in &plan.loop_accs {
        // Loop blocks read `acc_var`, never demoted `phis` or `back_vals`.
        for &lb in &acc.loop_blocks {
            if lb != acc.header {
                for &pv in &acc.phis {
                    plan.skip_imports.insert((lb, pv));
                }
            }
            for &bv in &acc.back_vals {
                if def_block.get(&bv).copied() != Some(lb) {
                    plan.skip_imports.insert((lb, bv));
                }
            }
        }
        // Exit block either unpacks `vals` at entry or directly stores from `acc_var`.
        // Note: post-exit child blocks (`b ∉ loop_blocks && b != block`) are NOT skipped so they
        // read the demoted `<64 x T>` variables populated by `on_block_entry(block)`.
        if let Some(
            LoopExit::DirectStore { block, vals } | LoopExit::UnpackAtEntry { block, vals },
        ) = &acc.exit
        {
            for &v in vals
                .iter()
                .chain(acc.phis.iter())
                .chain(acc.back_vals.iter())
            {
                plan.skip_imports.insert((*block, v));
            }
        }
        // If `init` was a suppressed `Fill` from a dominating block, `pred_init` doesn't need to
        // import its suppressed `<64 x T>` demoted var.
        if matches!(acc.init, AccInit::Zero | AccInit::Splat(_)) {
            for &iv in &acc.init_vals {
                if let Some(Value::Inst(id)) = value_of_id(cx, iv) {
                    if plan.suppressed_insts.contains(&id) {
                        plan.skip_imports.insert((acc.pred_init, iv));
                    }
                }
            }
        }
    }
}

// ============================================================================
// Module Declaration (called in `lower::simd::declare`)
// ============================================================================

fn u32_ty(mb: &mut ModuleBuilder) -> BResult<TypeId> {
    mb.ty(Type::Int {
        width: 32,
        signed: false,
    })
}

fn konst_u32(mb: &mut ModuleBuilder, v: u32) -> BResult<ConstId> {
    let ty = u32_ty(mb)?;
    mb.constant(Constant::Scalar {
        ty,
        bits: ConstBits(u64::from(v)),
    })
}

/// Declare the per-simdgroup `Workgroup` scratch array `[[u32; scratch_words]; alloc_slots]` and
/// `BuiltIn::SubgroupId` when the WMMA plan uses LDS re-staging or fragment unpacking.
pub(crate) fn declare(
    mb: &mut ModuleBuilder,
    plan: &Plan,
    dispatch_decl: &dispatch::Declared,
) -> BResult<WmmaDecl> {
    let wmma = &plan.families.simd.wmma;
    if wmma.is_empty() || wmma.scratch_words_per_sg == 0 {
        return Ok(WmmaDecl::default());
    }
    let Some(kernel) = &dispatch_decl.kernel else {
        return Ok(WmmaDecl::default());
    };
    let u32_ = u32_ty(mb)?;
    let [sx, sy, sz] = kernel.size_consts();
    let xy = mb.spec_op(SpecOp::IMul, u32_, &[sx, sy])?;
    let threads = mb.spec_op(SpecOp::IMul, u32_, &[xy, sz])?;
    let up = konst_u32(mb, 31)?;
    let sum = mb.spec_op(SpecOp::IAdd, u32_, &[threads, up])?;
    let five = konst_u32(mb, 5)?;
    let num_sg = mb.spec_op(SpecOp::ShiftRightLogical, u32_, &[sum, five])?;

    let alloc_slots = if let Some(cap) = wmma.scratch_slot_cap {
        let bool_ = mb.ty(Type::Bool)?;
        let cap_k = konst_u32(mb, cap)?;
        let lt = mb.spec_op(SpecOp::ULessThan, bool_, &[num_sg, cap_k])?;
        mb.spec_op(SpecOp::Select, u32_, &[lt, num_sg, cap_k])?
    } else {
        num_sg
    };

    let tile_len = konst_u32(mb, wmma.scratch_words_per_sg)?;
    let tile_ty = mb.ty(Type::Array {
        elem: u32_,
        len: tile_len,
        stride: None,
    })?;
    let arr_ty = mb.ty(Type::Array {
        elem: tile_ty,
        len: alloc_slots,
        stride: None,
    })?;
    let scratch = mb.plain_global(StorageClass::Workgroup, arr_ty, None)?;
    let subgroup_id = mb.builtin(crate::spv::BuiltIn::SubgroupId, IoDir::Input, u32_)?;
    Ok(WmmaDecl {
        scratch: Some(scratch),
        subgroup_id: Some(subgroup_id),
        num_sg: Some(num_sg),
    })
}

// ============================================================================
// Emission Hooks (called from `lower::emit`)
// ============================================================================

/// Get or lazily allocate the `Function`-storage `OpVariable` for `LoopAcc` `acc_id`.
fn acc_var_ptr(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    acc_id: usize,
) -> BResult<SValue> {
    if let Some(&var) = cx.wmma.acc_vars.get(&acc_id) {
        return fb.var_ptr(var);
    }
    let Some(acc) = cx.plan.families.simd.wmma.loop_accs.get(acc_id) else {
        return Err(cx.fail("WMMA LoopAcc index out of bounds"));
    };
    let fmt = acc.fmt;
    let cd = fmt.cd_spv_ty(fb.module())?;
    let mat_ty = fb
        .module()
        .coop_matrix_ty(cd, 16, 16, CoopMatrixUse::MatrixAccumulator)?;
    let var = fb.local_var(mat_ty, None)?;
    cx.wmma.acc_vars.insert(acc_id, var);
    fb.var_ptr(var)
}

/// Get or lazily allocate the `Function`-storage `OpVariable` for a cross-block/cross-segment
/// `DirectLoadOp`.
fn load_var_ptr(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    dl_idx: usize,
) -> BResult<SValue> {
    if let Some(&var) = cx.wmma.load_vars.get(&dl_idx) {
        return fb.var_ptr(var);
    }
    let Some(dl) = cx.plan.families.simd.wmma.direct_loads.get(dl_idx) else {
        return Err(cx.fail("WMMA DirectLoad index out of bounds"));
    };
    let fmt = dl.fmt;
    let use_kind = dl.use_kind;
    let elem_ty = match use_kind {
        CoopMatrixUse::MatrixA | CoopMatrixUse::MatrixB => fmt.ab_spv_ty(fb.module())?,
        CoopMatrixUse::MatrixAccumulator => fmt.cd_spv_ty(fb.module())?,
    };
    let mat_ty = fb.module().coop_matrix_ty(elem_ty, 16, 16, use_kind)?;
    let var = fb.local_var(mat_ty, None)?;
    cx.wmma.load_vars.insert(dl_idx, var);
    fb.var_ptr(var)
}

fn read_direct_load(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    dl_idx: usize,
    label: &str,
) -> BResult<SValue> {
    let spill = cx
        .plan
        .families
        .simd
        .wmma
        .direct_loads
        .get(dl_idx)
        .is_some_and(|dl| dl.spill_to_var);
    if spill {
        let p = load_var_ptr(cx, fb, dl_idx)?;
        return fb.load(p, MemAccess::default());
    }
    cx.wmma
        .direct_loads
        .get(&dl_idx)
        .copied()
        .ok_or_else(|| cx.fail(label))
}

/// Emit a subgroup-scope workgroup-memory barrier under the Vulkan Memory Model.
fn subgroup_lds_barrier(fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    let sem = barrier::semantics(
        MemFlags {
            threadgroup: true,
            ..MemFlags::default()
        },
        MemoryOrder::AcquireRelease,
        BarrierModel::Vulkan,
    );
    fb.control_barrier(Scope::Subgroup, Scope::Subgroup, sem)
}

/// Emit a workgroup-scope workgroup-memory barrier under the Vulkan Memory Model.
fn workgroup_lds_barrier(fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    let sem = barrier::semantics(
        MemFlags {
            threadgroup: true,
            ..MemFlags::default()
        },
        MemoryOrder::AcquireRelease,
        BarrierModel::Vulkan,
    );
    fb.control_barrier(Scope::Workgroup, Scope::Workgroup, sem)
}

fn load_subgroup_id(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    let Some(g) = cx.decl.families.simd.wmma.subgroup_id else {
        return Err(cx.fail("WMMA scratch used without declared SubgroupId"));
    };
    let p = fb.module().global_value(g)?;
    fb.load(p, MemAccess::default())
}

fn scratch_word_ptr_global(
    fb: &mut FunctionBuilder<'_>,
    scratch: GlobalId,
    slot: SValue,
    word_idx: SValue,
) -> BResult<SValue> {
    let base = fb.module().global_value(scratch)?;
    fb.access_chain(base, &[slot, word_idx])
}

/// Execute `action(fb, slot)` using either direct per-simdgroup slot `sg` (when uncapped OR
/// `num_sg <= cap`, which RADV constant-folds at pipeline compile time!) or workgroup-synchronized
/// batches of `cap` simdgroups when `num_sg > cap`.
fn run_with_scratch_slot<F>(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    sg: SValue,
    action: F,
) -> BResult<()>
where
    F: Fn(&mut FunctionBuilder<'_>, SValue) -> BResult<()> + Clone + 'static,
{
    let Some(cap) = cx.plan.families.simd.wmma.scratch_slot_cap else {
        return action(fb, sg);
    };
    let Some(num_sg_const) = cx.decl.families.simd.wmma.num_sg else {
        return Err(cx.fail("WMMA capped scratch used without declared num_sg"));
    };
    let num_sg = fb.module().const_value(num_sg_const)?;
    let cap_val = k32(fb, cap)?;
    let fits_all = fb.binary(BinOp::ULessThanEqual, num_sg, cap_val)?;
    let action_fast = action.clone();
    let fast_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
        action_fast(fb, sg)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    let slow_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let u32_ = fb.uint_ty(32)?;
        let base_var = fb.local_var(u32_, None)?;
        let base_ptr = fb.var_ptr(base_var)?;
        let zero = k32(fb, 0)?;
        fb.store(base_ptr, zero, MemAccess::default())?;
        let action_loop = action.clone();
        let body: LoopFn<'_, ()> = Box::new(move |fb, ctx, lc| {
            let base = fb.load(base_ptr, MemAccess::default())?;
            let done = fb.binary(BinOp::UGreaterThanEqual, base, num_sg)?;
            let exit: ArmFn<'_, ()> = Box::new(move |fb, _| {
                lc.break_(fb)?;
                Ok(ArmEnd::Exits)
            });
            fb.if_(ctx, done, exit, None)?;
            let end = fb.binary(BinOp::IAdd, base, cap_val)?;
            let ge = fb.binary(BinOp::UGreaterThanEqual, sg, base)?;
            let lt = fb.binary(BinOp::ULessThan, sg, end)?;
            let in_batch = fb.binary(BinOp::LogicalAnd, ge, lt)?;
            let action_batch = action_loop.clone();
            let run_batch: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let slot = fb.binary(BinOp::ISub, sg, base)?;
                action_batch(fb, slot)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            fb.if_(ctx, in_batch, run_batch, None)?;
            workgroup_lds_barrier(fb)?;
            fb.store(base_ptr, end, MemAccess::default())
        });
        fb.loop_(&mut (), LoopSpec::default(), body)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), fits_all, fast_arm, Some(slow_arm))?;
    Ok(())
}

/// Pack two widened `f32` cells `(e0, e1)` of `bf16` into one little-endian `u32` word
/// (`low 16 = bf16(e0)`, `high 16 = bf16(e1)`).
fn pack_bf16_pair(fb: &mut FunctionBuilder<'_>, e0: SValue, e1: SValue) -> BResult<SValue> {
    let u32_ = fb.uint_ty(32)?;
    let b0 = fb.convert(ConvOp::Bitcast, e0, u32_)?;
    let b1 = fb.convert(ConvOp::Bitcast, e1, u32_)?;
    let lo = bin_k(fb, BinOp::ShiftRightLogical, b0, 16)?;
    let hi = bin_k(fb, BinOp::BitwiseAnd, b1, 0xFFFF_0000)?;
    fb.binary(BinOp::BitwiseOr, lo, hi)
}

/// Unpack one little-endian `u32` word containing two `bf16` values into widened `f32` `[e0, e1]`.
fn unpack_bf16_pair(fb: &mut FunctionBuilder<'_>, w: SValue) -> BResult<[SValue; 2]> {
    let f32_ = fb.module().ty(Type::Float { width: 32 })?;
    let lo_bits = bin_k(fb, BinOp::ShiftLeftLogical, w, 16)?;
    let hi_bits = bin_k(fb, BinOp::BitwiseAnd, w, 0xFFFF_0000)?;
    let e0 = fb.convert(ConvOp::Bitcast, lo_bits, f32_)?;
    let e1 = fb.convert(ConvOp::Bitcast, hi_bits, f32_)?;
    Ok([e0, e1])
}

/// Extract the 4 `[e0, e1]` cell pairs from 4 `<64 x T>` fragment operands.
fn extract_frag_cells(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    frags: [ValueId; 4],
) -> BResult<[[SValue; 2]; 4]> {
    let mut out = [[SValue::new(0); 2]; 4];
    for (slot, &fv) in out.iter_mut().zip(frags.iter()) {
        let frag = cx.operand(fb, fv)?;
        *slot = matrix::cells(fb, frag)?;
    }
    Ok(out)
}

/// Write 4 pre-extracted `[e0, e1]` cell pairs into `scratch[slot][base_word..]` using the exact
/// `agx2` `(row(L), col(L))` lane mapping (NO barrier emitted — caller batches it).
#[allow(clippy::too_many_arguments)]
fn write_cells_to_scratch(
    fb: &mut FunctionBuilder<'_>,
    scratch: GlobalId,
    slot: SValue,
    own: SValue,
    r: SValue,
    c: SValue,
    cell: StageCell,
    cells: [[SValue; 2]; 4],
    base_word: u32,
) -> BResult<()> {
    let lds_access = MemAccess {
        non_private: true,
        ..MemAccess::default()
    };
    let f32_ = fb.module().ty(Type::Float { width: 32 })?;
    let u32_ = fb.uint_ty(32)?;
    let v2f32 = fb.vec_of(f32_, 2)?;

    if matches!(cell, StageCell::Fp8E4M3 | StageCell::Fp8E5M2) {
        // `agx2` lane pairing: `row(L ^ 1) == row(L)` and even lane `L` owns `(row, col..col+1)`
        // while odd partner `L ^ 1` owns `(row, col+2..col+3)`. Pack 4 consecutive FP8 bytes into
        // one `u32` word via subgroup XOR shuffle (all 32 lanes active), then store from even
        // lanes only (`16 rows × 4 u32 words = 64 words`, zero write-write races).
        let one = k32(fb, 1)?;
        let fp8_ty = match cell {
            StageCell::Fp8E4M3 => fb.module().ty(Type::Float8E4M3)?,
            StageCell::Fp8E5M2 => fb.module().ty(Type::Float8E5M2)?,
            StageCell::Float(_) => unreachable!(),
        };
        let v4f32 = fb.vec_of(f32_, 4)?;
        let v4fp8 = fb.vec_of(fp8_ty, 4)?;
        let mut words = [SValue::new(0); 4];
        for (dst, [e0, e1]) in words.iter_mut().zip(cells.into_iter()) {
            let is_int = fb.value_ty(e0)? == u32_;
            *dst = if is_int {
                let b0 = bin_k(fb, BinOp::BitwiseAnd, e0, 0xFF)?;
                let b1 = bin_k(fb, BinOp::BitwiseAnd, e1, 0xFF)?;
                let b1s = bin_k(fb, BinOp::ShiftLeftLogical, b1, 8)?;
                let pair16 = fb.binary(BinOp::BitwiseOr, b0, b1s)?;
                let partner16 = fb.group_shuffle(ShuffleOp::Xor, pair16, one)?;
                let hi16 = bin_k(fb, BinOp::ShiftLeftLogical, partner16, 16)?;
                fb.binary(BinOp::BitwiseOr, pair16, hi16)?
            } else {
                let p0 = fb.group_shuffle(ShuffleOp::Xor, e0, one)?;
                let p1 = fb.group_shuffle(ShuffleOp::Xor, e1, one)?;
                let vec4 = fb.composite_construct(v4f32, &[e0, e1, p0, p1])?;
                let packed = fb.convert(ConvOp::FConvert, vec4, v4fp8)?;
                fb.convert(ConvOp::Bitcast, packed, u32_)?
            };
        }
        let even_bit = bin_k(fb, BinOp::BitwiseAnd, own, 1)?;
        let zero = k32(fb, 0)?;
        let is_even = fb.binary(BinOp::IEqual, even_bit, zero)?;
        let c_word = bin_k(fb, BinOp::ShiftRightLogical, c, 2)?;
        let store_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
            for (q, word) in words.into_iter().enumerate() {
                let qi = (q as u32) >> 1;
                let qj = (q as u32) & 1;
                let row16 = if qi == 0 {
                    r
                } else {
                    bin_k(fb, BinOp::IAdd, r, 8)?
                };
                let row_off = bin_k(fb, BinOp::ShiftLeftLogical, row16, 2)?;
                let col_w = if qj == 0 {
                    c_word
                } else {
                    bin_k(fb, BinOp::IAdd, c_word, 2)?
                };
                let mut w_idx = fb.binary(BinOp::IAdd, row_off, col_w)?;
                if base_word != 0 {
                    w_idx = bin_k(fb, BinOp::IAdd, w_idx, base_word)?;
                }
                let ptr = scratch_word_ptr_global(fb, scratch, slot, w_idx)?;
                fb.store(ptr, word, lds_access)?;
            }
            Ok(ArmEnd::FallThrough(Vec::new()))
        });
        fb.if_(&mut (), is_even, store_arm, None)?;
        return Ok(());
    }

    let StageCell::Float(float_cell) = cell else {
        unreachable!()
    };
    let c_half = bin_k(fb, BinOp::ShiftRightLogical, c, 1)?;

    for (q, [e0, e1]) in cells.into_iter().enumerate() {
        let qi = (q as u32) >> 1; // 0 for top 8 rows, 1 for bottom 8 rows
        let qj = (q as u32) & 1; // 0 for left 8 cols, 1 for right 8 cols
        let row16 = if qi == 0 {
            r
        } else {
            bin_k(fb, BinOp::IAdd, r, 8)?
        };
        match float_cell {
            FloatFmt::Half | FloatFmt::BFloat => {
                // 16-bit: 8 u32 words per row (`row16 * 8 + qj * 4 + (c >> 1)`).
                let row_off = bin_k(fb, BinOp::ShiftLeftLogical, row16, 3)?;
                let col_w = if qj == 0 {
                    c_half
                } else {
                    bin_k(fb, BinOp::IAdd, c_half, 4)?
                };
                let mut w_idx = fb.binary(BinOp::IAdd, row_off, col_w)?;
                if base_word != 0 {
                    w_idx = bin_k(fb, BinOp::IAdd, w_idx, base_word)?;
                }
                let word = match float_cell {
                    FloatFmt::Half => {
                        let pair = fb.composite_construct(v2f32, &[e0, e1])?;
                        fb.glsl(GlslOp::PackHalf2x16, &[pair])?
                    }
                    FloatFmt::BFloat => pack_bf16_pair(fb, e0, e1)?,
                    FloatFmt::F32 | FloatFmt::F64 => unreachable!(),
                };
                let ptr = scratch_word_ptr_global(fb, scratch, slot, w_idx)?;
                fb.store(ptr, word, lds_access)?;
            }
            FloatFmt::F32 | FloatFmt::F64 => {
                // 32-bit: 16 u32 words per row (`row16 * 16 + qj * 8 + c`).
                let row_off = bin_k(fb, BinOp::ShiftLeftLogical, row16, 4)?;
                let col_w = if qj == 0 {
                    c
                } else {
                    bin_k(fb, BinOp::IAdd, c, 8)?
                };
                let mut w0_idx = fb.binary(BinOp::IAdd, row_off, col_w)?;
                if base_word != 0 {
                    w0_idx = bin_k(fb, BinOp::IAdd, w0_idx, base_word)?;
                }
                let w1_idx = bin_k(fb, BinOp::IAdd, w0_idx, 1)?;
                let w0 = fb.convert(ConvOp::Bitcast, e0, u32_)?;
                let w1 = fb.convert(ConvOp::Bitcast, e1, u32_)?;
                let p0 = scratch_word_ptr_global(fb, scratch, slot, w0_idx)?;
                let p1 = scratch_word_ptr_global(fb, scratch, slot, w1_idx)?;
                fb.store(p0, w0, lds_access)?;
                fb.store(p1, w1, lds_access)?;
            }
        }
    }
    Ok(())
}

/// Load a `16×16` cooperative matrix from `scratch[slot][base_word..]` (already synchronized).
fn load_coop_from_scratch(
    fb: &mut FunctionBuilder<'_>,
    scratch: GlobalId,
    slot: SValue,
    fmt: WmmaFormat,
    use_kind: CoopMatrixUse,
    base_word: u32,
) -> BResult<SValue> {
    let (elem_ty, word_stride) = match use_kind {
        CoopMatrixUse::MatrixA | CoopMatrixUse::MatrixB => {
            (fmt.ab_spv_ty(fb.module())?, fmt.ab_word_stride())
        }
        CoopMatrixUse::MatrixAccumulator => (
            fmt.cd_spv_ty(fb.module())?,
            match fmt.cd_fmt() {
                FloatFmt::F32 | FloatFmt::F64 => 16u32,
                FloatFmt::Half | FloatFmt::BFloat => 8u32,
            },
        ),
    };
    let mat_ty = fb.module().coop_matrix_ty(elem_ty, 16, 16, use_kind)?;
    let base_idx = k32(fb, base_word)?;
    let ptr = scratch_word_ptr_global(fb, scratch, slot, base_idx)?;
    let stride = k32(fb, word_stride)?;
    fb.coop_matrix_load(
        mat_ty,
        ptr,
        CoopMatrixLayout::RowMajor,
        stride,
        MemAccess {
            non_private: true,
            ..MemAccess::default()
        },
    )
}

/// Stage 4 `<64 x T>` fragments via LDS scratch into a `16×16` cooperative matrix (with barrier).
fn stage_fragments_to_coop(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    fmt: WmmaFormat,
    use_kind: CoopMatrixUse,
    frags: [ValueId; 4],
) -> BResult<SValue> {
    let Some(scratch) = cx.decl.families.simd.wmma.scratch else {
        return Err(cx.fail("WMMA scratch used without declared Workgroup array"));
    };
    let sg = load_subgroup_id(cx, fb)?;
    let ln = lane(cx, fb)?;
    let own = ln.metal(fb)?;
    let r = matrix::row(fb, own)?;
    let c = matrix::col(fb, own)?;
    let cell = match use_kind {
        CoopMatrixUse::MatrixA | CoopMatrixUse::MatrixB => fmt.ab_stage_cell(),
        CoopMatrixUse::MatrixAccumulator => StageCell::Float(fmt.cd_fmt()),
    };
    let cells = extract_frag_cells(cx, fb, frags)?;
    if cx.plan.families.simd.wmma.scratch_slot_cap.is_none() {
        write_cells_to_scratch(fb, scratch, sg, own, r, c, cell, cells, 0)?;
        subgroup_lds_barrier(fb)?;
        let res = load_coop_from_scratch(fb, scratch, sg, fmt, use_kind, 0)?;
        subgroup_lds_barrier(fb)?;
        return Ok(res);
    }
    let elem_ty = match use_kind {
        CoopMatrixUse::MatrixA | CoopMatrixUse::MatrixB => fmt.ab_spv_ty(fb.module())?,
        CoopMatrixUse::MatrixAccumulator => fmt.cd_spv_ty(fb.module())?,
    };
    let mat_ty = fb.module().coop_matrix_ty(elem_ty, 16, 16, use_kind)?;
    let res_var = fb.local_var(mat_ty, None)?;
    let res_ptr = fb.var_ptr(res_var)?;
    run_with_scratch_slot(cx, fb, sg, move |fb, slot| {
        write_cells_to_scratch(fb, scratch, slot, own, r, c, cell, cells, 0)?;
        subgroup_lds_barrier(fb)?;
        let val = load_coop_from_scratch(fb, scratch, slot, fmt, use_kind, 0)?;
        subgroup_lds_barrier(fb)?;
        fb.store(res_ptr, val, MemAccess::default())
    })?;
    fb.load(res_ptr, MemAccess::default())
}

/// Unpack a `16×16` cooperative matrix accumulator into 4 `<64 x T>` fragments via LDS scratch.
fn unpack_coop_to_fragments(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    fmt: WmmaFormat,
    coop_val: SValue,
) -> BResult<[SValue; 4]> {
    let Some(scratch) = cx.decl.families.simd.wmma.scratch else {
        return Err(cx.fail("WMMA scratch used without declared Workgroup array"));
    };
    let sg = load_subgroup_id(cx, fb)?;
    let ln = lane(cx, fb)?;
    let own = ln.metal(fb)?;
    let r = matrix::row(fb, own)?;
    let c = matrix::col(fb, own)?;
    let cell = fmt.cd_fmt();
    let word_stride = match cell {
        FloatFmt::F32 | FloatFmt::F64 => 16u32,
        FloatFmt::Half | FloatFmt::BFloat => 8u32,
    };
    let f32_ = fb.module().ty(Type::Float { width: 32 })?;

    let unpack_slot =
        move |fb: &mut FunctionBuilder<'_>, slot: SValue| -> BResult<[[SValue; 2]; 4]> {
            let lds_access = MemAccess {
                non_private: true,
                ..MemAccess::default()
            };
            let zero = k32(fb, 0)?;
            let base_ptr = scratch_word_ptr_global(fb, scratch, slot, zero)?;
            let stride = k32(fb, word_stride)?;
            fb.coop_matrix_store(
                base_ptr,
                coop_val,
                CoopMatrixLayout::RowMajor,
                stride,
                lds_access,
            )?;
            subgroup_lds_barrier(fb)?;
            let c_half = bin_k(fb, BinOp::ShiftRightLogical, c, 1)?;
            let mut pairs = [[zero; 2]; 4];
            for (q_idx, pair_slot) in pairs.iter_mut().enumerate() {
                let q = q_idx as u32;
                let qi = q >> 1;
                let qj = q & 1;
                let row16 = if qi == 0 {
                    r
                } else {
                    bin_k(fb, BinOp::IAdd, r, 8)?
                };
                *pair_slot = match cell {
                    FloatFmt::Half | FloatFmt::BFloat => {
                        let row_off = bin_k(fb, BinOp::ShiftLeftLogical, row16, 3)?;
                        let col_w = if qj == 0 {
                            c_half
                        } else {
                            bin_k(fb, BinOp::IAdd, c_half, 4)?
                        };
                        let w_idx = fb.binary(BinOp::IAdd, row_off, col_w)?;
                        let ptr = scratch_word_ptr_global(fb, scratch, slot, w_idx)?;
                        let w = fb.load(ptr, lds_access)?;
                        match cell {
                            FloatFmt::Half => {
                                let v2 = fb.glsl(GlslOp::UnpackHalf2x16, &[w])?;
                                [
                                    fb.composite_extract(v2, &[0])?,
                                    fb.composite_extract(v2, &[1])?,
                                ]
                            }
                            FloatFmt::BFloat => unpack_bf16_pair(fb, w)?,
                            FloatFmt::F32 | FloatFmt::F64 => unreachable!(),
                        }
                    }
                    FloatFmt::F32 | FloatFmt::F64 => {
                        let row_off = bin_k(fb, BinOp::ShiftLeftLogical, row16, 4)?;
                        let col_w = if qj == 0 {
                            c
                        } else {
                            bin_k(fb, BinOp::IAdd, c, 8)?
                        };
                        let w0_idx = fb.binary(BinOp::IAdd, row_off, col_w)?;
                        let w1_idx = bin_k(fb, BinOp::IAdd, w0_idx, 1)?;
                        let p0 = scratch_word_ptr_global(fb, scratch, slot, w0_idx)?;
                        let p1 = scratch_word_ptr_global(fb, scratch, slot, w1_idx)?;
                        let w0 = fb.load(p0, lds_access)?;
                        let w1 = fb.load(p1, lds_access)?;
                        [
                            fb.convert(ConvOp::Bitcast, w0, f32_)?,
                            fb.convert(ConvOp::Bitcast, w1, f32_)?,
                        ]
                    }
                };
            }
            subgroup_lds_barrier(fb)?;
            Ok(pairs)
        };

    let pairs = if cx.plan.families.simd.wmma.scratch_slot_cap.is_none() {
        unpack_slot(fb, sg)?
    } else {
        let mut cell_ptrs = [[SValue::new(0); 2]; 4];
        for pair in &mut cell_ptrs {
            for p in pair {
                let v = fb.local_var(f32_, None)?;
                *p = fb.var_ptr(v)?;
            }
        }
        run_with_scratch_slot(cx, fb, sg, move |fb, slot| {
            let unpacked = unpack_slot(fb, slot)?;
            for (ptrs, vals) in cell_ptrs.iter().zip(unpacked.iter()) {
                fb.store(ptrs[0], vals[0], MemAccess::default())?;
                fb.store(ptrs[1], vals[1], MemAccess::default())?;
            }
            Ok(())
        })?;
        let mut loaded = [[SValue::new(0); 2]; 4];
        for (dst, ptrs) in loaded.iter_mut().zip(cell_ptrs.iter()) {
            dst[0] = fb.load(ptrs[0], MemAccess::default())?;
            dst[1] = fb.load(ptrs[1], MemAccess::default())?;
        }
        loaded
    };

    let mut out = [SValue::new(0); 4];
    for (dst, pair) in out.iter_mut().zip(pairs) {
        *dst = matrix::fragment(cx, fb, Held::Float(cell), pair)?;
    }
    Ok(out)
}

/// Compute `(ptr, stride_in_pointee_elems, mem_access)` for a [`DirectMem`].
fn emit_direct_mem_addr(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    mem: &DirectMem,
) -> BResult<(SValue, SValue, MemAccess)> {
    // 1. Compute origin byte displacement (`u32`).
    let orig_bytes = match mem.origin {
        DirectOrigin::ConstBytes(b) => k32(fb, b)?,
        DirectOrigin::Runtime {
            stride,
            origin,
            elem_bytes,
        } => {
            let sx = matrix::component(cx, fb, stride, 0)?;
            let sy = matrix::component(cx, fb, stride, 1)?;
            let ox = matrix::component(cx, fb, origin, 0)?;
            let oy = matrix::component(cx, fb, origin, 1)?;
            let dx = fb.binary(BinOp::IMul, ox, sx)?;
            let dy = fb.binary(BinOp::IMul, oy, sy)?;
            let elems = fb.binary(BinOp::IAdd, dx, dy)?;
            bin_k(fb, BinOp::IMul, elems, elem_bytes)?
        }
    };

    // 2. Compute stride in element units (`u32`).
    let elem_stride = match mem.stride {
        DirectStride::Const(e) => k32(fb, e)?,
        DirectStride::Runtime { desc, lane } => matrix::component(cx, fb, desc, lane)?,
    };

    let eb = u32::from(mem.cell.bits() / 8);
    let div2_if_half = |fb: &mut FunctionBuilder<'_>, s: SValue| -> BResult<SValue> {
        if eb == 2 {
            bin_k(fb, BinOp::ShiftRightLogical, s, 1)
        } else {
            Ok(s)
        }
    };

    match mem.target {
        DirectMemTarget::Workgroup { ptr00, .. } => {
            let Some(tg) = cx.decl.families.access.local.tg.as_ref() else {
                return Err(cx.fail("WMMA Workgroup access without declared threadgroup arena"));
            };
            let Some(global) = tg.decl.global else {
                return Err(cx.fail("WMMA Workgroup access without Workgroup global"));
            };
            let base_off = local::ptr_value(cx, fb, ptr00)?;
            let total_bytes = fb.binary(BinOp::IAdd, base_off, orig_bytes)?;
            let word_idx = bin_k(fb, BinOp::ShiftRightLogical, total_bytes, 2)?;
            let arr = fb.module().global_value(global)?;
            let ptr = fb.access_chain(arr, &[word_idx])?;
            let stride = div2_if_half(fb, elem_stride)?;
            Ok((
                ptr,
                stride,
                MemAccess {
                    non_private: true,
                    ..MemAccess::default()
                },
            ))
        }
        DirectMemTarget::Psb {
            ptr00,
            slot_idx,
            root,
            start,
            use_elem_ptr,
        } => {
            let Some(choice) = cx.plan.slots.get(slot_idx).copied().flatten() else {
                return Err(cx.fail("WMMA PSB access names an unplanned slot"));
            };
            let p = cx.operand(fb, ptr00)?;
            let m0 = access::emit::fat_part(fb, p, 1)?;
            let m = fb.binary(BinOp::IAdd, m0, orig_bytes)?;
            let addr = if cx.plan.families.access.identity {
                let slot_addr = cx.slot_address_u64(fb, choice.slot, false, true)?;
                let u64_ = fb.module().ty(Type::Int {
                    width: 64,
                    signed: false,
                })?;
                let disp = fb.convert(ConvOp::SConvert, m, u64_)?;
                fb.binary(BinOp::IAdd, slot_addr, disp)?
            } else {
                let table = cx.push_field(fb, PushField::RootTableAddress)?;
                access::psb::unchecked_address(fb, table, root, m, start)?
            };
            let (pointee_ty, align, stride) = if use_elem_ptr {
                let ty = match mem.cell {
                    FloatFmt::F32 | FloatFmt::F64 => fb.module().ty(Type::Float { width: 32 })?,
                    FloatFmt::Half => fb.module().ty(Type::Float { width: 16 })?,
                    FloatFmt::BFloat => fb.module().ty(Type::BFloat16)?,
                };
                (ty, eb, elem_stride)
            } else {
                let ty = fb.uint_ty(32)?;
                (ty, 4u32, div2_if_half(fb, elem_stride)?)
            };
            let ptr_ty = fb.module().ty(Type::Pointer {
                class: StorageClass::PhysicalStorageBuffer,
                pointee: pointee_ty,
            })?;
            let ptr = fb.convert(ConvOp::ConvertUToPtr, addr, ptr_ty)?;
            Ok((
                ptr,
                stride,
                MemAccess {
                    aligned: Some(align),
                    non_private: true,
                    ..MemAccess::default()
                },
            ))
        }
        DirectMemTarget::View {
            ptr00,
            slot_idx,
            use_u16_view,
        } => {
            let Some(choice) = cx.plan.slots.get(slot_idx).copied().flatten() else {
                return Err(cx.fail("WMMA View access names an unplanned slot"));
            };
            let p = cx.operand(fb, ptr00)?;
            let m0 = access::emit::fat_part(fb, p, 1)?;
            let m = fb.binary(BinOp::IAdd, m0, orig_bytes)?;
            let residual = cx.push_field(fb, PushField::SlotBindOffset(choice.slot))?;
            let off = fb.binary(BinOp::IAdd, residual, m)?;
            let (ptr, stride) = if use_u16_view {
                let Some(u16_view) = cx
                    .decl
                    .families
                    .access
                    .units
                    .get(slot_idx)
                    .and_then(|u| u.of(2))
                else {
                    return Err(cx.fail("WMMA View u16 access without declared narrow view"));
                };
                let elem_idx = bin_k(fb, BinOp::ShiftRightLogical, off, 1)?;
                (views::unit_ptr(fb, u16_view, elem_idx)?, elem_stride)
            } else {
                let Some(view) = cx
                    .decl
                    .families
                    .access
                    .views
                    .get(slot_idx)
                    .copied()
                    .flatten()
                else {
                    return Err(cx.fail("WMMA View access names an undeclared slot view"));
                };
                let word_idx = bin_k(fb, BinOp::ShiftRightLogical, off, 2)?;
                (
                    views::word_ptr(fb, view, word_idx)?,
                    div2_if_half(fb, elem_stride)?,
                )
            };
            Ok((
                ptr,
                stride,
                MemAccess {
                    non_private: true,
                    ..MemAccess::default()
                },
            ))
        }
    }
}

/// Emit a direct `OpCooperativeMatrixLoadKHR` for `plan.direct_loads[dl_idx]`.
fn emit_direct_load(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    dl_idx: usize,
) -> BResult<()> {
    let Some(dl) = cx.plan.families.simd.wmma.direct_loads.get(dl_idx).cloned() else {
        return Err(cx.fail("WMMA DirectLoad index out of bounds"));
    };
    let elem_ty = match dl.use_kind {
        CoopMatrixUse::MatrixA | CoopMatrixUse::MatrixB => dl.fmt.ab_spv_ty(fb.module())?,
        CoopMatrixUse::MatrixAccumulator => dl.fmt.cd_spv_ty(fb.module())?,
    };
    let mat_ty = fb.module().coop_matrix_ty(elem_ty, 16, 16, dl.use_kind)?;
    let (ptr, stride, access) = emit_direct_mem_addr(cx, fb, &dl.mem)?;
    let val = fb.coop_matrix_load(mat_ty, ptr, dl.mem.layout, stride, access)?;
    if dl.spill_to_var {
        let p = load_var_ptr(cx, fb, dl_idx)?;
        fb.store(p, val, MemAccess::default())?;
    } else {
        cx.wmma.direct_loads.insert(dl_idx, val);
    }
    Ok(())
}

/// Emit a cooperative matrix initializer (`Zero`, `Splat`, `DirectLoad`, or `StagedLds`).
fn emit_acc_init(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    fmt: WmmaFormat,
    init: AccInit,
) -> BResult<SValue> {
    let cd_ty = fmt.cd_spv_ty(fb.module())?;
    let mat_ty = fb
        .module()
        .coop_matrix_ty(cd_ty, 16, 16, CoopMatrixUse::MatrixAccumulator)?;
    match init {
        AccInit::Zero => {
            let z = fb.module().constant(Constant::Null { ty: mat_ty })?;
            fb.module().const_value(z)
        }
        AccInit::Splat(scalar_v) => {
            let s_f32 = cx.operand(fb, scalar_v)?;
            let s = match fmt.cd_fmt() {
                FloatFmt::F32 | FloatFmt::F64 => s_f32,
                FloatFmt::Half | FloatFmt::BFloat => fb.convert(ConvOp::FConvert, s_f32, cd_ty)?,
            };
            fb.composite_construct(mat_ty, &[s])
        }
        AccInit::DirectLoad(dl_idx) => {
            read_direct_load(cx, fb, dl_idx, "WMMA accumulator DirectLoad missing")
        }
        AccInit::StagedLds(frags) => {
            stage_fragments_to_coop(cx, fb, fmt, CoopMatrixUse::MatrixAccumulator, frags)
        }
    }
}

/// Emit one coalesced `16×16×16` WMMA quad (`OpCooperativeMatrixMulAddKHR`).
fn emit_quad(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    q_idx: usize,
) -> BResult<Vec<(ValueId, SValue)>> {
    let Some(q) = cx.plan.families.simd.wmma.quads.get(q_idx).cloned() else {
        return Err(cx.fail("WMMA quad index out of bounds"));
    };
    let scratch_words = cx.plan.families.simd.wmma.scratch_words_per_sg;
    let ab_words = q.fmt.ab_scratch_words();

    // 1. Obtain `A` and `B` cooperative matrices (batching both into 1 barrier when
    //    `scratch >= 2 * ab_words`).
    let (a_val, b_val) = match (q.a, q.b) {
        (OperandSrc::StagedLds(a_frags), OperandSrc::StagedLds(b_frags))
            if scratch_words >= ab_words * 2 =>
        {
            let Some(scratch) = cx.decl.families.simd.wmma.scratch else {
                return Err(cx.fail("WMMA scratch used without declared Workgroup array"));
            };
            let sg = load_subgroup_id(cx, fb)?;
            let ln = lane(cx, fb)?;
            let own = ln.metal(fb)?;
            let r = matrix::row(fb, own)?;
            let c = matrix::col(fb, own)?;
            let cell = q.fmt.ab_stage_cell();
            let a_cells = extract_frag_cells(cx, fb, a_frags)?;
            let b_cells = extract_frag_cells(cx, fb, b_frags)?;
            if cx.plan.families.simd.wmma.scratch_slot_cap.is_none() {
                write_cells_to_scratch(fb, scratch, sg, own, r, c, cell, a_cells, 0)?;
                write_cells_to_scratch(fb, scratch, sg, own, r, c, cell, b_cells, ab_words)?;
                subgroup_lds_barrier(fb)?;
                let a = load_coop_from_scratch(fb, scratch, sg, q.fmt, CoopMatrixUse::MatrixA, 0)?;
                let b = load_coop_from_scratch(
                    fb,
                    scratch,
                    sg,
                    q.fmt,
                    CoopMatrixUse::MatrixB,
                    ab_words,
                )?;
                subgroup_lds_barrier(fb)?;
                (a, b)
            } else {
                let ab_ty = q.fmt.ab_spv_ty(fb.module())?;
                let a_ty = fb
                    .module()
                    .coop_matrix_ty(ab_ty, 16, 16, CoopMatrixUse::MatrixA)?;
                let b_ty = fb
                    .module()
                    .coop_matrix_ty(ab_ty, 16, 16, CoopMatrixUse::MatrixB)?;
                let a_var = fb.local_var(a_ty, None)?;
                let b_var = fb.local_var(b_ty, None)?;
                let a_ptr = fb.var_ptr(a_var)?;
                let b_ptr = fb.var_ptr(b_var)?;
                let fmt = q.fmt;
                run_with_scratch_slot(cx, fb, sg, move |fb, slot| {
                    write_cells_to_scratch(fb, scratch, slot, own, r, c, cell, a_cells, 0)?;
                    write_cells_to_scratch(fb, scratch, slot, own, r, c, cell, b_cells, ab_words)?;
                    subgroup_lds_barrier(fb)?;
                    let a =
                        load_coop_from_scratch(fb, scratch, slot, fmt, CoopMatrixUse::MatrixA, 0)?;
                    let b = load_coop_from_scratch(
                        fb,
                        scratch,
                        slot,
                        fmt,
                        CoopMatrixUse::MatrixB,
                        ab_words,
                    )?;
                    subgroup_lds_barrier(fb)?;
                    fb.store(a_ptr, a, MemAccess::default())?;
                    fb.store(b_ptr, b, MemAccess::default())
                })?;
                (
                    fb.load(a_ptr, MemAccess::default())?,
                    fb.load(b_ptr, MemAccess::default())?,
                )
            }
        }
        (a_src, b_src) => {
            let a = match a_src {
                OperandSrc::Direct(idx) => {
                    read_direct_load(cx, fb, idx, "WMMA A DirectLoad missing")?
                }
                OperandSrc::StagedLds(frags) => {
                    stage_fragments_to_coop(cx, fb, q.fmt, CoopMatrixUse::MatrixA, frags)?
                }
            };
            let b = match b_src {
                OperandSrc::Direct(idx) => {
                    read_direct_load(cx, fb, idx, "WMMA B DirectLoad missing")?
                }
                OperandSrc::StagedLds(frags) => {
                    stage_fragments_to_coop(cx, fb, q.fmt, CoopMatrixUse::MatrixB, frags)?
                }
            };
            (a, b)
        }
    };

    // 2. Obtain `C` accumulator.
    let c_val = match q.c {
        QuadAccIn::Init(init) => emit_acc_init(cx, fb, q.fmt, init)?,
        QuadAccIn::PrevQuad(prev) => cx
            .wmma
            .quad_results
            .get(&prev)
            .copied()
            .ok_or_else(|| cx.fail("WMMA chained PrevQuad result missing"))?,
        QuadAccIn::LoopVar(acc_id) => {
            let p = acc_var_ptr(cx, fb, acc_id)?;
            fb.load(p, MemAccess::default())?
        }
    };

    // 3. Emit native RDNA 4 `16×16×16` `OpCooperativeMatrixMulAddKHR`!
    let d_val = fb.coop_matrix_mul_add(a_val, b_val, c_val)?;

    // 4. Route `D` output.
    match q.out {
        QuadAccOut::KeepTransient => {
            cx.wmma.quad_results.insert(q_idx, d_val);
            Ok(Vec::new())
        }
        QuadAccOut::StoreLoopVar(acc_id) => {
            let p = acc_var_ptr(cx, fb, acc_id)?;
            fb.store(p, d_val, MemAccess::default())?;
            Ok(Vec::new())
        }
        QuadAccOut::UnpackToFragments => {
            let frags = unpack_coop_to_fragments(cx, fb, q.fmt, d_val)?;
            Ok(q.d_vals.into_iter().zip(frags).collect())
        }
    }
}

/// Emit a direct `OpCooperativeMatrixStoreKHR` for `plan.direct_stores[ds_idx]`.
fn emit_direct_store(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    ds_idx: usize,
) -> BResult<()> {
    let Some(ds) = cx
        .plan
        .families
        .simd
        .wmma
        .direct_stores
        .get(ds_idx)
        .cloned()
    else {
        return Err(cx.fail("WMMA DirectStore index out of bounds"));
    };
    let val = match ds.src {
        StoreSrc::Quad(qi) => cx
            .wmma
            .quad_results
            .get(&qi)
            .copied()
            .ok_or_else(|| cx.fail("WMMA DirectStore source quad missing"))?,
        StoreSrc::LoopVar(acc_id) => {
            let p = acc_var_ptr(cx, fb, acc_id)?;
            fb.load(p, MemAccess::default())?
        }
    };
    let (ptr, stride, access) = emit_direct_mem_addr(cx, fb, &ds.mem)?;
    fb.coop_matrix_store(ptr, val, ds.mem.layout, stride, access)
}

fn direct_mem_reads(mem: &DirectMem, f: &mut impl FnMut(ValueId)) {
    match mem.target {
        DirectMemTarget::Workgroup {
            ptr00: LocalPtr::Value(v),
            ..
        } => f(v),
        DirectMemTarget::Workgroup {
            ptr00: LocalPtr::Offset(_),
            ..
        } => {}
        DirectMemTarget::Psb { ptr00, .. } | DirectMemTarget::View { ptr00, .. } => f(ptr00),
    }
    if let DirectStride::Runtime {
        desc: Desc::Value { id, .. },
        ..
    } = mem.stride
    {
        f(id);
    }
    if let DirectOrigin::Runtime { stride, origin, .. } = mem.origin {
        if let Desc::Value { id, .. } = stride {
            f(id);
        }
        if let Desc::Value { id, .. } = origin {
            f(id);
        }
    }
}

/// Enumerate every `ValueId` operand read by WMMA operations anchored at instruction `id`
/// (used by `Emitter::emit_seq` when reloading operands inside a predicated segment).
pub(crate) fn inst_reads(plan: &WmmaPlan, id: InstId, mut f: impl FnMut(ValueId)) {
    if plan.is_empty() {
        return;
    }
    if let Some(dl_idxs) = plan.load_at.get(&id) {
        for &dl_idx in dl_idxs {
            if let Some(dl) = plan.direct_loads.get(dl_idx) {
                direct_mem_reads(&dl.mem, &mut f);
            }
        }
    }
    if let Some(&q_idx) = plan.quad_at.get(&id) {
        if let Some(q) = plan.quads.get(q_idx) {
            if let OperandSrc::StagedLds(frags) = q.a {
                for v in frags {
                    f(v);
                }
            }
            if let OperandSrc::StagedLds(frags) = q.b {
                for v in frags {
                    f(v);
                }
            }
            match q.c {
                QuadAccIn::Init(AccInit::Splat(s)) => f(s),
                QuadAccIn::Init(AccInit::StagedLds(frags)) => {
                    for v in frags {
                        f(v);
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(&ds_idx) = plan.store_at.get(&id) {
        if let Some(ds) = plan.direct_stores.get(ds_idx) {
            direct_mem_reads(&ds.mem, &mut f);
        }
    }
}

/// Enumerate every `ValueId` operand read by `on_block_end(b)` (for predicated segment reloads).
pub(crate) fn block_end_reads(plan: &WmmaPlan, b: BlockId, mut f: impl FnMut(ValueId)) {
    let Some(acc_ids) = plan.init_at_end.get(&b) else {
        return;
    };
    for &acc_id in acc_ids {
        let Some(acc) = plan.loop_accs.get(acc_id) else {
            continue;
        };
        match acc.init {
            AccInit::Splat(s) => f(s),
            AccInit::StagedLds(frags) => {
                for v in frags {
                    f(v);
                }
            }
            AccInit::Zero | AccInit::DirectLoad(_) => {}
        }
    }
}

/// Block-entry hook: unpack any `LoopAcc` whose exit unpacks into `<64 x T>` fragments in `b`.
pub(crate) fn on_block_entry(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    b: BlockId,
) -> BResult<Vec<(ValueId, SValue)>> {
    let Some(acc_ids) = cx.plan.families.simd.wmma.unpack_at_entry.get(&b).cloned() else {
        return Ok(Vec::new());
    };
    let mut defined = Vec::with_capacity(acc_ids.len() * 4);
    for acc_id in acc_ids {
        let Some(acc) = cx.plan.families.simd.wmma.loop_accs.get(acc_id).cloned() else {
            return Err(cx.fail("WMMA LoopAcc index out of bounds"));
        };
        let Some(LoopExit::UnpackAtEntry { vals, .. }) = acc.exit else {
            continue;
        };
        let p = acc_var_ptr(cx, fb, acc_id)?;
        let coop_val = fb.load(p, MemAccess::default())?;
        let frags = unpack_coop_to_fragments(cx, fb, acc.fmt, coop_val)?;
        defined.extend(vals.into_iter().zip(frags));
    }
    Ok(defined)
}

/// Per-instruction hook in `Emitter::emit_seq`.
pub(crate) fn try_emit_inst(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    id: InstId,
) -> BResult<WmmaEmitResult> {
    if cx.plan.families.simd.wmma.is_empty() {
        return Ok(WmmaEmitResult::NotHandled);
    }
    // 1. Emit any scheduled `DirectLoadOp`s anchored at `id`.
    if let Some(dl_idxs) = cx.plan.families.simd.wmma.load_at.get(&id).cloned() {
        for dl_idx in dl_idxs {
            emit_direct_load(cx, fb, dl_idx)?;
        }
    }
    // 2. Emit any `WmmaQuad` anchored at `id`.
    if let Some(&q_idx) = cx.plan.families.simd.wmma.quad_at.get(&id) {
        let defined = emit_quad(cx, fb, q_idx)?;
        return Ok(WmmaEmitResult::Handled(defined));
    }
    // 3. Emit any `DirectStoreOp` anchored at `id`.
    if let Some(&ds_idx) = cx.plan.families.simd.wmma.store_at.get(&id) {
        emit_direct_store(cx, fb, ds_idx)?;
        return Ok(WmmaEmitResult::Handled(Vec::new()));
    }
    // 4. Suppress eliminated `m0`, non-emit `m1`, dead `Load8x8`/`Fill`/`Store8x8`.
    if cx.plan.families.simd.wmma.suppressed_insts.contains(&id) {
        return Ok(WmmaEmitResult::Handled(Vec::new()));
    }
    Ok(WmmaEmitResult::NotHandled)
}

/// Block-end hook (called after `Emitter::copies`): initialize any `LoopAcc` whose `pred_init == b`.
pub(crate) fn on_block_end(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    b: BlockId,
) -> BResult<()> {
    let Some(acc_ids) = cx.plan.families.simd.wmma.init_at_end.get(&b).cloned() else {
        return Ok(());
    };
    for acc_id in acc_ids {
        let Some(acc) = cx.plan.families.simd.wmma.loop_accs.get(acc_id).cloned() else {
            return Err(cx.fail("WMMA LoopAcc index out of bounds"));
        };
        let init_val = emit_acc_init(cx, fb, acc.fmt, acc.init)?;
        let p = acc_var_ptr(cx, fb, acc_id)?;
        fb.store(p, init_val, MemAccess::default())?;
    }
    Ok(())
}
