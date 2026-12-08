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
use crate::device::subgroup::Tier;
use crate::lower::access::copy::Endpoint;
use crate::lower::access::local::{self, LocalAccess, LocalPtr, LocalStrategy};
use crate::lower::access::{self, Access, AccessStrategy, IndexForm, PtrOp, SlotLowering};
use crate::lower::arith::legal::{FloatFmt, Held, LoweredConst};
use crate::lower::dispatch;
use crate::lower::emit::EmitCx;
use crate::lower::select::{Plan, SelectCx, SlotChoice};
use crate::lower::strategy::Strategy;
use crate::lower::sync::barrier::{self, BarrierModel, BarrierStrategy, Origin as BarrierOrigin};
use crate::memory::arena::Arena;
use crate::memory::leaf::{k32, Units};
use crate::memory::views;
use crate::pipeline::sym::{PushField, Stage};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{ConstId, GlobalId, TypeId, Value as SValue, VarId};
use crate::spirv::ir::{
    BinOp, ConstBits, Constant, ConvOp, CoopMatrixLayout, CoopMatrixUse, GlslOp, IoDir, MemAccess,
    MemoryOrder, Scope, SpecOp, StorageClass, Type,
};

use super::group::{bin_k, lane};
use super::matrix::{self, Addressing, Block, Cell, Desc, Fill, Mac, MatrixStrategy};
use super::workgroup;
use super::SimdStrategy;

/// Supported RDNA 4 Wave32 `16×16×16` WMMA operand/accumulator format combinations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum WmmaFormat {
    F16ToF32,
    F16ToF16,
    BF16ToF32,
    BF16ToBF16,
}

impl WmmaFormat {
    fn of_mac(m: &Mac) -> Option<Self> {
        let [Cell::Float(a), Cell::Float(b), Cell::Float(c)] = m.cells else {
            return None;
        };
        if a != b || c != m.result {
            return None;
        }
        match (a, m.result) {
            (FloatFmt::Half, FloatFmt::F32) => Some(Self::F16ToF32),
            (FloatFmt::Half, FloatFmt::Half) => Some(Self::F16ToF16),
            (FloatFmt::BFloat, FloatFmt::F32) => Some(Self::BF16ToF32),
            (FloatFmt::BFloat, FloatFmt::BFloat) => Some(Self::BF16ToBF16),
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
        }
    }

    fn ab_fmt(self) -> FloatFmt {
        match self {
            Self::F16ToF32 | Self::F16ToF16 => FloatFmt::Half,
            Self::BF16ToF32 | Self::BF16ToBF16 => FloatFmt::BFloat,
        }
    }

    fn cd_fmt(self) -> FloatFmt {
        match self {
            Self::F16ToF32 | Self::BF16ToF32 => FloatFmt::F32,
            Self::F16ToF16 => FloatFmt::Half,
            Self::BF16ToBF16 => FloatFmt::BFloat,
        }
    }

    fn ab_spv_ty(self, mb: &mut ModuleBuilder) -> BResult<TypeId> {
        match self.ab_fmt() {
            FloatFmt::Half => mb.ty(Type::Float { width: 16 }),
            FloatFmt::BFloat => mb.ty(Type::BFloat16),
            FloatFmt::F32 | FloatFmt::F64 => mb.ty(Type::Float { width: 32 }),
        }
    }

    fn cd_spv_ty(self, mb: &mut ModuleBuilder) -> BResult<TypeId> {
        match self.cd_fmt() {
            FloatFmt::F32 | FloatFmt::F64 => mb.ty(Type::Float { width: 32 }),
            FloatFmt::Half => mb.ty(Type::Float { width: 16 }),
            FloatFmt::BFloat => mb.ty(Type::BFloat16),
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
    pub header: BlockId,
    pub phis: [ValueId; 4],
    pub back_vals: [ValueId; 4],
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
}

/// Per-function / per-block emission state carried on [`EmitCx`].
#[derive(Clone, Debug, Default)]
pub(crate) struct WmmaEmitState {
    /// Persistent `Function`-storage `OpVariable` per `LoopAcc` index.
    acc_vars: BTreeMap<usize, VarId>,
    /// Transient `DirectLoadOp` results in the open block.
    direct_loads: BTreeMap<usize, SValue>,
    /// Transient `WmmaQuad` results in the open block.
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
    a: [ValueId; 2],
    b: [ValueId; 2],
    c_in: ValueId,
    /// Same-block `fpext <64 x f16|bf16> to <64 x f32>` wrappers stripped from `m0`/`m1` A/B.
    stripped_fpexts: [Option<(ValueId, InstId)>; 4],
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

/// Conservative check: could `inst` mutate memory, issue a barrier/atomic, or call an opaque fn?
fn may_interfere_memory(inst: &Inst, strategy: Option<&Strategy>) -> bool {
    if matches!(
        inst.kind,
        InstKind::Store { .. }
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
                | Strategy::Simd(
                    SimdStrategy::Matrix(
                        MatrixStrategy::Load(_) | MatrixStrategy::Fill(_) | MatrixStrategy::Mac(_),
                    ) | SimdStrategy::Width(_)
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
                )
        )
    )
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
                | Strategy::Simd(
                    SimdStrategy::Matrix(MatrixStrategy::Fill(_) | MatrixStrategy::Mac(_))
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
fn decomp_tg_ptr(strategy: &[Option<Strategy>], p: LocalPtr) -> DecompPtr {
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
                return DecompPtr {
                    root: PtrRoot::TgConst,
                    terms,
                    konst,
                };
            }
            LocalPtr::Value(v) => match strategy.get(v.index()).and_then(Option::as_ref) {
                Some(Strategy::Access(AccessStrategy::Local(LocalStrategy::Copy {
                    of, ..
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
                    return DecompPtr {
                        root: PtrRoot::TgConst,
                        terms,
                        konst,
                    };
                }
                _ => {
                    terms.retain(|_, s| *s != 0);
                    return DecompPtr {
                        root: PtrRoot::TgVal(v),
                        terms,
                        konst,
                    };
                }
            },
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
    // Check if `v` is a kernel parameter (`[[threadgroup(n)]]` is 16-byte aligned; `[[buffer(n)]]`
    // base Metal offset is 0, which is 4-byte aligned).
    if let Some(val) = value_of_id(cx, v) {
        match val {
            Value::Arg(_) => return true,
            Value::Const(_) => return true,
            Value::Inst(id) => {
                if let Some(inst) = cx.body.insts.get(id) {
                    if let InstKind::Phi { incoming, .. } = &inst.kind {
                        return !incoming.is_empty()
                            && incoming.iter().all(|(inc, _)| {
                                let Some(inc_id) = cx.values.id(*inc) else {
                                    return false;
                                };
                                let d = if is_tg {
                                    decomp_tg_ptr(strategy, LocalPtr::Value(inc_id))
                                } else {
                                    decomp_buf_ptr(strategy, inc_id)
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
            let ds = ptrs.map(|p| decomp_tg_ptr(strategy, p));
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
            // All 4 must share identical root & dynamic terms.
            let [d0, d1, d2, d3] = &decomps;
            if decomps
                .iter()
                .any(|d| d.root != d0.root || d.terms != d0.terms)
            {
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
            let off = [
                d0.konst.wrapping_add(orig0),
                d1.konst.wrapping_add(orig1),
                d2.konst.wrapping_add(orig2),
                d3.konst.wrapping_add(orig3),
            ];
            if off[1].wrapping_sub(off[0]) != col_delta
                || off[2].wrapping_sub(off[0]) != row_delta
                || off[3].wrapping_sub(off[0]) != row_delta.wrapping_add(col_delta)
            {
                return None;
            }
            if needs_word_align {
                if eb == 2 && !elem_stride.is_multiple_of(2) {
                    return None;
                }
                let mut vis = BTreeSet::new();
                if !is_ptr_aligned4(cx, strategy, &d0.root, &d0.terms, off[0], &mut vis) {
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
            // Subcase A: identical pointers, origins at (ox, oy), (ox+8, oy), (ox, oy+8), (ox+8, oy+8).
            let same_ptr = decomps.iter().all(|d| d == d0);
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

            // Subcase B: identical origins, GEP-displaced pointers matching `8*eb` and `8*eb*ldm`.
            let same_origin = orig_consts.iter().all(|&o| o == orig_consts[0]);
            let same_root = decomps.iter().all(|d| d.root == d0.root);
            if same_origin && same_root {
                let ldm = ldm_scalar?;
                let step8 = 8u32.checked_mul(eb)?;
                let (d_unit, d_stride) = match layout {
                    CoopMatrixLayout::RowMajor => (d1, d2),
                    CoopMatrixLayout::ColumnMajor => (d2, d1),
                };
                // Unit-stepped neighbor: +8*eb const bytes, identical dyn terms.
                if d_unit.terms != d0.terms || d_unit.konst.wrapping_sub(d0.konst) != step8 {
                    return None;
                }
                // Stride-stepped neighbor: same const bytes, +8*eb on a term whose ValueId is `ldm`.
                if d_stride.konst != d0.konst {
                    return None;
                }
                let matched_form =
                    find_single_term_delta(cx, &d0.terms, &d_stride.terms, ldm, step8)?;
                // Diagonal neighbor: +8*eb const bytes AND +(ldm, matched_form, 8*eb).
                if d3.konst.wrapping_sub(d0.konst) != step8
                    || find_single_term_delta(cx, &d0.terms, &d3.terms, ldm, step8)
                        != Some(matched_form)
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

/// Verify that `after` equals `before` plus `delta` on exactly one dynamic term equivalent to
/// `(ldm, delta)` (unfolding constant `shl`/`mul` scaling such as `shl ldc, 3`).
fn find_single_term_delta(
    cx: &SelectCx<'_>,
    before: &BTreeMap<(ValueId, IndexForm), u32>,
    after: &BTreeMap<(ValueId, IndexForm), u32>,
    ldm: ValueId,
    delta: u32,
) -> Option<IndexForm> {
    let mut keys: BTreeSet<(ValueId, IndexForm)> = BTreeSet::new();
    keys.extend(before.keys().copied());
    keys.extend(after.keys().copied());
    let mut found: Option<IndexForm> = None;
    for k in keys {
        let a = before.get(&k).copied().unwrap_or(0);
        let b = after.get(&k).copied().unwrap_or(0);
        if a == b {
            continue;
        }
        let diff = b.wrapping_sub(a);
        let (base_v, scaled) = unfold_scaled_term(cx, k.0, diff);
        if base_v == ldm && scaled == delta && found.is_none() {
            found = Some(k.1);
        } else {
            return None;
        }
    }
    found
}

/// Check if 4 `ValueId`s `[q00, q01, q10, q11]` are all `MatrixStrategy::Load` in `block`
/// forming a direct `16×16` load with no intervening memory writes/barriers.
fn match_direct_load(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    slots: &[Option<SlotChoice>],
    block: BlockId,
    inst_pos: &BTreeMap<InstId, usize>,
    block_insts: &[InstId],
    vals: [ValueId; 4],
) -> Option<([InstId; 4], InstId, DirectMem)> {
    let mut ids = [InstId::new(0); 4];
    let mut blocks_ref: [Option<&Block>; 4] = [None; 4];
    let mut min_p = usize::MAX;
    let mut max_p = 0usize;
    let mut emit_at = InstId::new(0);
    for ((id_slot, blk_slot), &v) in ids.iter_mut().zip(blocks_ref.iter_mut()).zip(vals.iter()) {
        let Some(Value::Inst(id)) = value_of_id(cx, v) else {
            return None;
        };
        let &pos = inst_pos.get(&id)?;
        let MatrixStrategy::Load(blk) = matrix_strategy(strategy, v)? else {
            return None;
        };
        *id_slot = id;
        *blk_slot = Some(blk);
        min_p = min_p.min(pos);
        if pos >= max_p {
            max_p = pos;
            emit_at = id;
        }
    }
    // Reject duplicate Load8x8 instructions (cannot form 4 distinct 8×8 quadrants).
    let [id0, id1, id2, id3] = ids;
    if id0 == id1 || id0 == id2 || id0 == id3 || id1 == id2 || id1 == id3 || id2 == id3 {
        return None;
    }
    // Verify no intervening memory mutation / barrier between earliest and latest load.
    let _ = block;
    for &mid_id in block_insts.get(min_p..=max_p)? {
        let mid_inst = cx.body.insts.get(mid_id)?;
        let mid_strat = cx
            .values
            .inst(mid_id)
            .and_then(|v| strategy.get(v.index()))
            .and_then(Option::as_ref);
        if may_interfere_memory(mid_inst, mid_strat) {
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
    Some((ids, emit_at, mem))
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
    c_vals: [ValueId; 4],
    d_vals: [ValueId; 4],
    emit_at: InstId,
    emit_pos: usize,
    a_direct: Option<([InstId; 4], InstId, DirectMem)>,
    b_direct: Option<([InstId; 4], InstId, DirectMem)>,
    stripped_fpexts: Vec<(ValueId, InstId)>,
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

/// Provenance tag for `fpext`-widened `f32` operands feeding a `simdgroup_matrix` MAC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrecisionTag {
    /// Non-constant provenance: exact `half` (e.g., `fpext half -> float`).
    Half,
    /// Non-constant provenance: exact `bfloat` (e.g., `fpext bfloat -> float` or `u16 << 16`).
    BFloat,
    /// Constant exact in both `half` and `bfloat` (e.g., `0.0`, `1.0`).
    ConstBoth,
    /// Constant exact in `half` only.
    ConstHalf,
    /// Constant exact in `bfloat` only.
    ConstBFloat,
}

fn classify_f32_const_bits(u: u32) -> Option<PrecisionTag> {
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
        (P::Half, P::Half | P::ConstBoth | P::ConstHalf)
        | (P::ConstBoth | P::ConstHalf, P::Half) => Some(P::Half),
        (P::BFloat, P::BFloat | P::ConstBoth | P::ConstBFloat)
        | (P::ConstBoth | P::ConstBFloat, P::BFloat) => Some(P::BFloat),
        (P::ConstBoth, x) | (x, P::ConstBoth) => Some(x),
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

/// Check if an integer value `src` is a left shift by 16 bits (`x << 16`), which guarantees zero
/// low 16 bits when bitcast to `float` (emulated `bfloat16 -> float` widening).
fn is_emulated_bf16_shl16(cx: &SelectCx<'_>, src: Value) -> bool {
    let Value::Inst(id) = src else {
        return false;
    };
    let Some(inst) = cx.body.insts.get(id) else {
        return false;
    };
    matches!(
        &inst.kind,
        InstKind::BinOp {
            op: crate::air::ir::BinOp::Shl,
            b,
            ..
        } if matches!(cx.constant(*b), Some(LoweredConst::Scalar { bits: 16, .. }))
    )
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

/// Prove whether a scalar `float` value `v` (or a constant vector whose `lane_hint` is read) is
/// losslessly representable in `half` or `bfloat` (e.g. `fpext half|bfloat -> float`, vectorized
/// `extractelement(fpext)`, `fneg`, `select`, `phi`, or emulated `bfloat` `(u16 << 16)` bitcast).
fn classify_scalar_f32(
    cx: &SelectCx<'_>,
    v: Value,
    lane_hint: Option<u32>,
    depth: u32,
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
            LoweredConst::Undef(_) => Some(PrecisionTag::ConstBoth),
            LoweredConst::Composite { .. } => None,
        },
        Value::Arg(_) => None,
        Value::Inst(id) => {
            if !visited.insert(id) {
                return Some(PrecisionTag::ConstBoth);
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
                        op: crate::air::ir::CastOp::Bitcast,
                        v: src,
                    } if is_emulated_bf16_shl16(cx, *src) => Some(PrecisionTag::BFloat),
                    InstKind::FNeg { v: src, .. } => {
                        classify_scalar_f32(cx, *src, lane_hint, depth - 1, visited)
                    }
                    InstKind::Select { t, f, .. } => {
                        let a = classify_scalar_f32(cx, *t, lane_hint, depth - 1, visited)?;
                        let b = classify_scalar_f32(cx, *f, lane_hint, depth - 1, visited)?;
                        merge_precision_tag(a, b)
                    }
                    InstKind::ExtractElement { vec, idx } => {
                        if let Value::Inst(vid) = *vec {
                            if let Some(vinst) = cx.body.insts.get(vid) {
                                match &vinst.kind {
                                    InstKind::Cast {
                                        op: crate::air::ir::CastOp::FPExt,
                                        v: src,
                                    } => {
                                        return match fpext_src_16bit_fmt(cx, *src)? {
                                            FloatFmt::Half => Some(PrecisionTag::Half),
                                            FloatFmt::BFloat => Some(PrecisionTag::BFloat),
                                            _ => None,
                                        };
                                    }
                                    InstKind::FNeg {
                                        v: Value::Inst(iid),
                                        ..
                                    } => {
                                        if let Some(InstKind::Cast {
                                            op: crate::air::ir::CastOp::FPExt,
                                            v: src,
                                        }) = cx.body.insts.get(*iid).map(|i| &i.kind)
                                        {
                                            return match fpext_src_16bit_fmt(cx, *src)? {
                                                FloatFmt::Half => Some(PrecisionTag::Half),
                                                FloatFmt::BFloat => Some(PrecisionTag::BFloat),
                                                _ => None,
                                            };
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        let Some(LoweredConst::Scalar { bits, .. }) = cx.constant(*idx) else {
                            return None;
                        };
                        let lane = u32::try_from(bits).ok()?;
                        let extracted = extract_vec_lane(cx, *vec, lane, depth - 1)?;
                        classify_scalar_f32(cx, extracted, Some(lane), depth - 1, visited)
                    }
                    InstKind::Phi { incoming, .. } => {
                        if incoming.is_empty() {
                            return None;
                        }
                        let mut acc = PrecisionTag::ConstBoth;
                        for &(inc, _) in incoming.iter() {
                            let t = classify_scalar_f32(cx, inc, lane_hint, depth - 1, visited)?;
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

/// Classify an `f32` `<64 x float>` matrix operand `v`, returning `(tag, effective_val,
/// optional_same_block_fpext_to_strip)`.
fn classify_f32_mat_operand(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    inst_pos: &BTreeMap<InstId, usize>,
    v: ValueId,
    depth: u32,
    visited: &mut BTreeSet<ValueId>,
) -> Option<(PrecisionTag, ValueId, Option<(ValueId, InstId)>)> {
    if depth == 0 {
        return None;
    }
    if !visited.insert(v) {
        return Some((PrecisionTag::ConstBoth, v, None));
    }
    let res = (|| -> Option<(PrecisionTag, ValueId, Option<(ValueId, InstId)>)> {
        if let Some(val) = const_value_of_id(cx, v) {
            if let Some(LoweredConst::Vector { lanes, .. }) = cx.constant(val) {
                let l0 = classify_f32_const_bits(*lanes.first()? as u32)?;
                let l1 = classify_f32_const_bits(*lanes.get(1)? as u32)?;
                return Some((merge_precision_tag(l0, l1)?, v, None));
            }
            return None;
        }
        if let Some(MatrixStrategy::Fill(Fill {
            diag: false, value, ..
        })) = matrix_strategy(strategy, v)
        {
            let sv = value_of_id(cx, *value)?;
            let mut svis = BTreeSet::new();
            let tag = classify_scalar_f32(cx, sv, None, 12, &mut svis)?;
            return Some((tag, v, None));
        }
        let Value::Inst(id) = value_of_id(cx, v)? else {
            return None;
        };
        let inst = cx.body.insts.get(id)?;
        match &inst.kind {
            // Pattern A: vector `fpext <64 x half|bfloat> %src to <64 x float>`.
            InstKind::Cast {
                op: crate::air::ir::CastOp::FPExt,
                v: src,
            } => {
                let tag = match fpext_src_16bit_fmt(cx, *src)? {
                    FloatFmt::Half => PrecisionTag::Half,
                    FloatFmt::BFloat => PrecisionTag::BFloat,
                    _ => return None,
                };
                // Only unwrap to `%src` when the `fpext` lives in the same block so we never
                // reference an unimported dominating SSA value across block boundaries.
                if inst_pos.contains_key(&id) {
                    if let Some(src_id) = cx.values.id(*src) {
                        return Some((tag, src_id, Some((v, id))));
                    }
                }
                Some((tag, v, None))
            }
            InstKind::FNeg { v: src, .. } => {
                let src_id = cx.values.id(*src)?;
                let (tag, _, _) =
                    classify_f32_mat_operand(cx, strategy, inst_pos, src_id, depth - 1, visited)?;
                Some((tag, v, None))
            }
            InstKind::Select { t, f, .. } => {
                let tid = cx.values.id(*t)?;
                let fid = cx.values.id(*f)?;
                let (ta, _, _) =
                    classify_f32_mat_operand(cx, strategy, inst_pos, tid, depth - 1, visited)?;
                let (tb, _, _) =
                    classify_f32_mat_operand(cx, strategy, inst_pos, fid, depth - 1, visited)?;
                Some((merge_precision_tag(ta, tb)?, v, None))
            }
            InstKind::Phi { incoming, .. } => {
                if incoming.is_empty() {
                    return None;
                }
                let mut acc = PrecisionTag::ConstBoth;
                for &(inc, _) in incoming.iter() {
                    let inc_id = cx.values.id(inc)?;
                    let (t, _, _) = classify_f32_mat_operand(
                        cx,
                        strategy,
                        inst_pos,
                        inc_id,
                        depth - 1,
                        visited,
                    )?;
                    acc = merge_precision_tag(acc, t)?;
                }
                Some((acc, v, None))
            }
            // Pattern B: lane-built `<64 x float>` (`insertelement` / `shufflevector`) whose
            // active `agx2` cells (lanes 0 and 1) are provably `fpext`ed from `half` or `bfloat`.
            InstKind::InsertElement { .. } | InstKind::ShuffleVector { .. } => {
                let l0 = extract_vec_lane(cx, Value::Inst(id), 0, 12)?;
                let l1 = extract_vec_lane(cx, Value::Inst(id), 1, 12)?;
                let mut svis0 = BTreeSet::new();
                let t0 = classify_scalar_f32(cx, l0, Some(0), 12, &mut svis0)?;
                let mut svis1 = BTreeSet::new();
                let t1 = classify_scalar_f32(cx, l1, Some(1), 12, &mut svis1)?;
                Some((merge_precision_tag(t0, t1)?, v, None))
            }
            _ => None,
        }
    })();
    visited.remove(&v);
    res
}

/// Effective WMMA classification for one `MatrixStrategy::Mac` (native 16-bit OR `fpext`-widened
/// `half`/`bfloat` -> `float` operands, preserving strict scalar fallback for true `f32` MACs).
#[derive(Clone, Copy, Debug)]
struct ResolvedMac {
    fmt: WmmaFormat,
    eff_a: ValueId,
    eff_b: ValueId,
    stripped_fpexts: [Option<(ValueId, InstId)>; 2],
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
            stripped_fpexts: [None, None],
        });
    }
    let [Cell::Float(ac), Cell::Float(bc), Cell::Float(cc)] = m.cells else {
        return None;
    };
    if cc != m.result {
        return None;
    }
    let resolve_side = |cell: FloatFmt,
                        op: ValueId|
     -> Option<(PrecisionTag, ValueId, Option<(ValueId, InstId)>)> {
        match cell {
            FloatFmt::Half => Some((PrecisionTag::Half, op, None)),
            FloatFmt::BFloat => Some((PrecisionTag::BFloat, op, None)),
            FloatFmt::F32 => {
                let mut vis = BTreeSet::new();
                classify_f32_mat_operand(cx, strategy, inst_pos, op, 8, &mut vis)
            }
            FloatFmt::F64 => None,
        }
    };
    let (ta, eff_a, strip_a) = resolve_side(ac, m.operands[0])?;
    let (tb, eff_b, strip_b) = resolve_side(bc, m.operands[1])?;
    let unified = merge_precision_tag(ta, tb)?;
    let ab_fmt = match unified {
        PrecisionTag::Half => FloatFmt::Half,
        PrecisionTag::BFloat => FloatFmt::BFloat,
        // Require at least one real 16-bit / `fpext` provenance (never guess on pure constants).
        PrecisionTag::ConstBoth | PrecisionTag::ConstHalf | PrecisionTag::ConstBFloat => {
            return None;
        }
    };
    let fmt = match (ab_fmt, m.result) {
        (FloatFmt::Half, FloatFmt::F32) => WmmaFormat::F16ToF32,
        (FloatFmt::Half, FloatFmt::Half) => WmmaFormat::F16ToF16,
        (FloatFmt::BFloat, FloatFmt::F32) => WmmaFormat::BF16ToF32,
        (FloatFmt::BFloat, FloatFmt::BFloat) => WmmaFormat::BF16ToBF16,
        _ => return None,
    };
    fmt.supported_by(features).then_some(ResolvedMac {
        fmt,
        eff_a,
        eff_b,
        stripped_fpexts: [strip_a, strip_b],
    })
}

/// Match `2×2` grids of `KPair`s inside one basic block `block`, preferring geometrically
/// contiguous direct-load row/column pairs (`TM=2,4,...`, `TN=2,4,...`, `TK=2,4,...`).
fn extract_block_quads(
    cx: &SelectCx<'_>,
    strategy: &[Option<Strategy>],
    slots: &[Option<SlotChoice>],
    block: BlockId,
    uses: &BTreeMap<ValueId, Vec<(BlockId, InstId)>>,
) -> Vec<RawQuad> {
    let features = &cx.profile.fields().enabled.features;
    let Some(blk_data) = cx.body.blocks.get(block) else {
        return Vec::new();
    };
    let b_insts: Vec<InstId> = blk_data.inst_ids().collect();
    let mut inst_pos: BTreeMap<InstId, usize> = BTreeMap::new();
    for (pos, &id) in b_insts.iter().enumerate() {
        inst_pos.insert(id, pos);
    }

    // Step 1: Collect all uniform, WMMA-eligible `MatrixStrategy::Mac` instructions in `block`.
    let mut mac_map: BTreeMap<ValueId, (InstId, usize, ResolvedMac, Mac)> = BTreeMap::new();
    let mut mac_order: Vec<ValueId> = Vec::new();
    for (pos, &id) in b_insts.iter().enumerate() {
        let Some(v) = cx.values.inst(id) else {
            continue;
        };
        if cx.families.simd.partly_live.contains(&v) {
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

    // Step 2: Pair consecutive `m0 -> m1` MACs along accumulator chains (`k = 2t, 2t+1`).
    let mut paired: BTreeSet<ValueId> = BTreeSet::new();
    let mut k_pairs: Vec<KPair> = Vec::new();
    for &v1 in &mac_order {
        if paired.contains(&v1) {
            continue;
        }
        let Some(&(id1, pos1, res1, m1)) = mac_map.get(&v1) else {
            continue;
        };
        let v0 = m1.operands[2];
        if paired.contains(&v0) {
            continue;
        }
        let Some(&(id0, _pos0, res0, m0)) = mac_map.get(&v0) else {
            continue;
        };
        if res0.fmt != res1.fmt {
            continue;
        }
        // `m0`'s intermediate result must ONLY feed `m1`.
        let Some(u0) = uses.get(&v0) else {
            continue;
        };
        if u0.as_slice() != [(block, id1)] {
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
            a: [res0.eff_a, res1.eff_a],
            b: [res0.eff_b, res1.eff_b],
            c_in: m0.operands[2],
            stripped_fpexts: [
                res0.stripped_fpexts[0],
                res0.stripped_fpexts[1],
                res1.stripped_fpexts[0],
                res1.stripped_fpexts[1],
            ],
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

        // Pair A-strips (preferring geometrically contiguous direct 16×16 loads).
        let a_pairs = pair_strips(&a_strips, |s0, s1| {
            let order01 = [s0[0], s0[1], s1[0], s1[1]];
            if let Some(dl) =
                match_direct_load(cx, strategy, slots, block, &inst_pos, &b_insts, order01)
            {
                return Some((false, dl));
            }
            let order10 = [s1[0], s1[1], s0[0], s0[1]];
            if let Some(dl) =
                match_direct_load(cx, strategy, slots, block, &inst_pos, &b_insts, order10)
            {
                return Some((true, dl));
            }
            None
        });

        // Pair B-strips (`B` quadrants are `[b00, b01, b10, b11] = [col0.0, col1.0, col0.1, col1.1]`).
        let b_pairs = pair_strips(&b_strips, |s0, s1| {
            let order01 = [s0[0], s1[0], s0[1], s1[1]];
            if let Some(dl) =
                match_direct_load(cx, strategy, slots, block, &inst_pos, &b_insts, order01)
            {
                return Some((false, dl));
            }
            let order10 = [s1[0], s0[0], s1[1], s0[1]];
            if let Some(dl) =
                match_direct_load(cx, strategy, slots, block, &inst_pos, &b_insts, order10)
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
                let c_vals = q_kps.map(|kp| kp.c_in);
                let mut stripped_fpexts = Vec::new();
                for kp in &q_kps {
                    for item in kp.stripped_fpexts.into_iter().flatten() {
                        if !stripped_fpexts.contains(&item) {
                            stripped_fpexts.push(item);
                        }
                    }
                }
                quads.push(RawQuad {
                    block,
                    fmt,
                    k_pairs: q_kps,
                    a_vals,
                    b_vals,
                    c_vals,
                    d_vals,
                    emit_at,
                    emit_pos,
                    a_direct: *a_dl,
                    b_direct: *b_dl,
                    stripped_fpexts,
                });
            }
        }
    }

    quads.sort_by_key(|q| q.emit_pos);
    quads
}

/// Pair strips into 2-element groups, prioritizing pairs whose 4 quadrants form a direct `16×16`
/// memory load (returning `(first, second, Option<DirectLoad>)` in geometric order).
fn pair_strips<F>(
    strips: &[[ValueId; 2]],
    mut check_direct: F,
) -> Vec<(
    [ValueId; 2],
    [ValueId; 2],
    Option<([InstId; 4], InstId, DirectMem)>,
)>
where
    F: FnMut([ValueId; 2], [ValueId; 2]) -> Option<(bool, ([InstId; 4], InstId, DirectMem))>,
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
) {
    // 1. Capability, kill-switch, tier, uniformity, and VMM gates.
    if crate::env_vars::simd_wmma_disabled() {
        return;
    }
    if cx.stage != Stage::Kernel || tier != Tier::Direct {
        return;
    }
    if cx.inputs.partial_threadgroups || cx.inputs.flat_grid {
        return;
    }
    if cx.families.simd.predication.is_some() {
        return;
    }
    let features = &cx.profile.fields().enabled.features;
    if !features.contains(&VkFeature::CooperativeMatrix)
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

    // 2. Collect use-def & CFG maps and extract candidate `2×2` quads per block.
    let (uses, def_block) = collect_uses(cx);
    let preds = collect_preds(cx);

    let mut raw_quads: Vec<RawQuad> = Vec::new();
    for (b, _) in cx.body.blocks.iter() {
        raw_quads.extend(extract_block_quads(cx, strategy, slots, b, &uses));
    }
    if raw_quads.is_empty() {
        return;
    }

    // 3. Chain consecutive quads within the same block (`Q_prev.d_vals == Q_next.c_vals` and
    //    `Q_prev.d_vals` have no other uses).
    let nq = raw_quads.len();
    let mut prev_quad: Vec<Option<usize>> = vec![None; nq];
    let mut next_quad: Vec<Option<usize>> = vec![None; nq];
    let mut by_dvals: BTreeMap<(BlockId, [ValueId; 4]), usize> = BTreeMap::new();
    for (i, q) in raw_quads.iter().enumerate() {
        if let Some(&p) = by_dvals.get(&(q.block, q.c_vals)) {
            if let Some(pq) = raw_quads.get(p) {
                if pq.fmt == q.fmt && next_quad.get(p).copied().flatten().is_none() {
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
    let limit = u64::from(cx.profile.fields().limits.max_compute_shared_memory_size);
    let static_tg = workgroup::arena_bytes(access::local::static_workgroup_bytes(cx), 0);
    let has_dynamic_tg = cx
        .families
        .access
        .local
        .tg
        .as_ref()
        .is_some_and(|tg| !tg.regions.is_empty() || tg.imageblock.is_some());
    let max_sg = max_simdgroups(cx);
    let fits_words = |words_per_sg: u32| -> bool {
        if words_per_sg == 0 {
            return true;
        }
        if has_dynamic_tg {
            return false;
        }
        let scratch = max_sg.saturating_mul(u64::from(words_per_sg) * 4);
        static_tg.saturating_add(scratch) <= limit
    };
    let max_allowed_scratch: u32 = if fits_words(256) {
        256
    } else if fits_words(128) {
        128
    } else {
        0
    };

    // 5. Analyze each chain (loop accumulator promotion vs straight-line, C init, D finish,
    //    required scratch words) and filter against `max_allowed_scratch`.
    let mut plan = WmmaPlan::default();
    let mut direct_load_dedup: BTreeMap<(BlockId, [InstId; 4], WmmaFormat, CoopMatrixUse), usize> =
        BTreeMap::new();

    // Helper: intern a DirectLoadOp into `plan.direct_loads`.
    let intern_direct_load =
        |plan: &mut WmmaPlan,
         dedup: &mut BTreeMap<(BlockId, [InstId; 4], WmmaFormat, CoopMatrixUse), usize>,
         block: BlockId,
         vals: [ValueId; 4],
         fmt: WmmaFormat,
         use_kind: CoopMatrixUse,
         dl: ([InstId; 4], InstId, DirectMem)|
         -> usize {
            let key = (block, dl.0, fmt, use_kind);
            if let Some(&idx) = dedup.get(&key) {
                return idx;
            }
            let idx = plan.direct_loads.len();
            plan.direct_loads.push(DirectLoadOp {
                block,
                emit_at: dl.1,
                insts: dl.0,
                vals,
                fmt,
                use_kind,
                mem: dl.2,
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
        let loop_cand =
            try_match_loop_acc(cx, strategy, slots, head, tail, &uses, &def_block, &preds);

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
                chain_req_words = chain_req_words.max(128);
                chain_pref_words =
                    chain_pref_words.max(if a_staged && b_staged { 256 } else { 128 });
            }
        }

        enum ChainMode {
            Loop {
                pred_init: BlockId,
                header: BlockId,
                phis: [ValueId; 4],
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
            DirectLoad([ValueId; 4], ([InstId; 4], InstId, DirectMem)),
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
            DirectLoad([ValueId; 4], ([InstId; 4], InstId, DirectMem)),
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
                Some((exit_blk, exit_vals, ign)) => {
                    if let Some(st) = match_direct_store(
                        cx,
                        strategy,
                        slots,
                        exit_blk,
                        exit_vals,
                        &uses,
                        Some(ign),
                    ) {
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
                phis: lc.phis,
                init_kind,
                exit_plan,
            }
        } else {
            // Straight-line chain in `block`.
            let Some(blk_data) = cx.body.blocks.get(block) else {
                continue;
            };
            let b_insts: Vec<InstId> = blk_data.inst_ids().collect();
            let mut inst_pos = BTreeMap::new();
            for (pos, &id) in b_insts.iter().enumerate() {
                inst_pos.insert(id, pos);
            }
            let init_kind = if let Some(fill_init) =
                match_uniform_fill(cx, strategy, block, head.c_vals, &def_block)
            {
                match fill_init {
                    AccInit::Zero => StraightInitPlan::Zero,
                    AccInit::Splat(s) => StraightInitPlan::Splat(s),
                    _ => unreachable!(),
                }
            } else if let Some(dl) =
                match_direct_load(cx, strategy, slots, block, &inst_pos, &b_insts, head.c_vals)
            {
                StraightInitPlan::DirectLoad(head.c_vals, dl)
            } else {
                chain_req_words = chain_req_words.max(fmt.cd_scratch_words());
                chain_pref_words = chain_pref_words.max(fmt.cd_scratch_words());
                StraightInitPlan::StagedLds(head.c_vals)
            };
            let store_plan =
                match_direct_store(cx, strategy, slots, block, tail.d_vals, &uses, None);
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
        let chosen_words = if chain_pref_words <= max_allowed_scratch {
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
                phis,
                init_kind,
                exit_plan,
            } => {
                let acc_init = match init_kind {
                    LoopInitPlan::Zero => {
                        for &iv in &head_init_vals_for_loop(cx, header, phis, pred_init) {
                            planned_fill_vals.insert(iv);
                        }
                        AccInit::Zero
                    }
                    LoopInitPlan::Splat(s) => {
                        for &iv in &head_init_vals_for_loop(cx, header, phis, pred_init) {
                            planned_fill_vals.insert(iv);
                        }
                        AccInit::Splat(s)
                    }
                    LoopInitPlan::DirectLoad(ivs, dl) => {
                        for &v in &ivs {
                            planned_direct_load_vals.insert(v);
                        }
                        let dl_idx = intern_direct_load(
                            &mut plan,
                            &mut direct_load_dedup,
                            pred_init,
                            ivs,
                            fmt,
                            CoopMatrixUse::MatrixAccumulator,
                            dl,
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
                    header,
                    phis,
                    back_vals: tail.d_vals,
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
                        let dl_idx = intern_direct_load(
                            &mut plan,
                            &mut direct_load_dedup,
                            block,
                            cvs,
                            fmt,
                            CoopMatrixUse::MatrixAccumulator,
                            dl,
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
            planned_stripped_fpexts.extend(q.stripped_fpexts.iter().copied());
            let a_src = match q.a_direct {
                Some(dl) => {
                    for &v in &q.a_vals {
                        planned_direct_load_vals.insert(v);
                    }
                    let idx = intern_direct_load(
                        &mut plan,
                        &mut direct_load_dedup,
                        q.block,
                        q.a_vals,
                        fmt,
                        CoopMatrixUse::MatrixA,
                        dl,
                    );
                    OperandSrc::Direct(idx)
                }
                None => OperandSrc::StagedLds(q.a_vals),
            };
            let b_src = match q.b_direct {
                Some(dl) => {
                    for &v in &q.b_vals {
                        planned_direct_load_vals.insert(v);
                    }
                    let idx = intern_direct_load(
                        &mut plan,
                        &mut direct_load_dedup,
                        q.block,
                        q.b_vals,
                        fmt,
                        CoopMatrixUse::MatrixB,
                        dl,
                    );
                    OperandSrc::Direct(idx)
                }
                None => OperandSrc::StagedLds(q.b_vals),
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
        &planned_direct_load_vals,
        &planned_fill_vals,
        &planned_stripped_fpexts,
    );

    // 8. Activate Vulkan Memory Model (`CooperativeMatrixKHR` mandates `VulkanMemoryModel`!).
    cx.families.memory_model.model = BarrierModel::Vulkan;
    cx.families.simd.wmma = plan;
}

/// Candidate loop-carried accumulator match.
struct LoopAccCand {
    pred_init: BlockId,
    header: BlockId,
    phis: [ValueId; 4],
    init_vals: [ValueId; 4],
    init_fill: Option<AccInit>,
    init_direct: Option<([InstId; 4], InstId, DirectMem)>,
    exit: Option<(BlockId, [ValueId; 4], [(BlockId, InstId); 4])>,
}

fn head_init_vals_for_loop(
    cx: &SelectCx<'_>,
    header: BlockId,
    phis: [ValueId; 4],
    pred_init: BlockId,
) -> [ValueId; 4] {
    let mut out = phis;
    let _ = header;
    for (slot, &pv) in out.iter_mut().zip(phis.iter()) {
        if let Some(Value::Inst(pid)) = value_of_id(cx, pv) {
            if let Some(Inst {
                kind: InstKind::Phi { incoming, .. },
                ..
            }) = cx.body.insts.get(pid)
            {
                if let Some((val, _)) = incoming.iter().find(|(_, from)| *from == pred_init) {
                    if let Some(iv) = cx.values.id(*val) {
                        *slot = iv;
                    }
                }
            }
        }
    }
    out
}

/// Attempt to match `head`..`tail` in block `B` against a loop-carried 2×2 phi accumulator.
/// Supports both `do-while` (`header == B == latch`) and `for`-loop (`header -> B == latch -> header`).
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
) -> Option<LoopAccCand> {
    let body_blk = head.block;
    let phis = head.c_vals;
    // All 4 `c_vals` must be distinct Phi instructions in the same header block `H`.
    let [p0, p1, p2, p3] = phis;
    if p0 == p1 || p0 == p2 || p0 == p3 || p1 == p2 || p1 == p3 || p2 == p3 {
        return None;
    }
    let mut header_opt: Option<BlockId> = None;
    let mut pred_init_opt: Option<BlockId> = None;
    let mut init_vals = [phis[0]; 4];
    for ((&pv, &back_v), iv_slot) in phis
        .iter()
        .zip(tail.d_vals.iter())
        .zip(init_vals.iter_mut())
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
        let InstKind::Phi { incoming, .. } = &cx.body.insts.get(pid)?.kind else {
            return None;
        };
        if incoming.len() != 2 {
            return None;
        }
        // One incoming edge must be `(tail.d_vals[i], body_blk)`.
        let mut found_back = false;
        let mut found_init: Option<(ValueId, BlockId)> = None;
        for &(val, from) in incoming.iter() {
            let vid = cx.values.id(val)?;
            if from == body_blk && vid == back_v {
                found_back = true;
            } else {
                found_init = Some((vid, from));
            }
        }
        if !found_back {
            return None;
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
    if pred_init == body_blk || pred_init == header {
        return None;
    }

    // Verify exact CFG structure:
    // - `do-while`: `header == body_blk`, `body_blk` branches back to `header`.
    // - `for`-loop: `header` branches to `body_blk`, `body_blk` has single predecessor `header`
    //   and single successor `header`.
    if header != body_blk {
        let b_preds = preds.get(&body_blk)?;
        if b_preds.as_slice() != [header] {
            return None;
        }
        let b_succs: Vec<BlockId> = cx.body.successors(body_blk).collect();
        if b_succs.as_slice() != [header] {
            return None;
        }
    }

    // Classify all uses of `phis` and `tail.d_vals` outside the loop update itself.
    let mut exit_from_phi: Option<BlockId> = None;
    for (&pv, kp) in phis.iter().zip(head.k_pairs.iter()) {
        let u = uses.get(&pv)?;
        for &(ub, uid) in u {
            if ub == body_blk && uid == kp.m0_inst {
                continue;
            }
            if ub == body_blk || ub == header {
                return None;
            }
            match exit_from_phi {
                None => exit_from_phi = Some(ub),
                Some(prev) if prev == ub => {}
                _ => return None,
            }
        }
    }

    let mut exit_from_back: Option<BlockId> = None;
    for (&dv, &pv) in tail.d_vals.iter().zip(phis.iter()) {
        let u = uses.get(&dv)?;
        let Some(Value::Inst(pid)) = value_of_id(cx, pv) else {
            return None;
        };
        for &(ub, uid) in u {
            if ub == header && uid == pid {
                continue;
            }
            if ub == body_blk || ub == header {
                return None;
            }
            match exit_from_back {
                None => exit_from_back = Some(ub),
                Some(prev) if prev == ub => {}
                _ => return None,
            }
        }
    }

    let exit = match (exit_from_phi, exit_from_back) {
        (Some(_), Some(_)) => return None,
        (Some(eb), None) => {
            // Exit reads `phis`: verify `eb` is only entered from `header` (so `acc_var` is live).
            let e_preds = preds.get(&eb)?;
            if e_preds.iter().any(|&p| p != header && p != body_blk) {
                return None;
            }
            // Reject if any exit use is itself a Phi (keeps exit handling simple & sound).
            for &pv in &phis {
                if let Some(u) = uses.get(&pv) {
                    for &(ub, uid) in u {
                        if ub == eb
                            && matches!(
                                cx.body.insts.get(uid).map(|n| &n.kind),
                                Some(InstKind::Phi { .. })
                            )
                        {
                            return None;
                        }
                    }
                }
            }
            Some((eb, phis, head.k_pairs.map(|kp| (body_blk, kp.m0_inst))))
        }
        (None, Some(eb)) => {
            let e_preds = preds.get(&eb)?;
            if e_preds.iter().any(|&p| p != body_blk) {
                return None;
            }
            let mut phi_uses = [(header, InstId::new(0)); 4];
            for (slot, &pv) in phi_uses.iter_mut().zip(phis.iter()) {
                let Some(Value::Inst(pid)) = value_of_id(cx, pv) else {
                    return None;
                };
                *slot = (header, pid);
            }
            for &dv in &tail.d_vals {
                if let Some(u) = uses.get(&dv) {
                    for &(ub, uid) in u {
                        if ub == eb
                            && matches!(
                                cx.body.insts.get(uid).map(|n| &n.kind),
                                Some(InstKind::Phi { .. })
                            )
                        {
                            return None;
                        }
                    }
                }
            }
            Some((eb, tail.d_vals, phi_uses))
        }
        (None, None) => None,
    };

    // Analyze `init_vals` in `pred_init`.
    let init_fill = match_uniform_fill(cx, strategy, pred_init, init_vals, def_block);
    let init_direct = if init_fill.is_none() {
        let p_blk = cx.body.blocks.get(pred_init)?;
        let p_insts: Vec<InstId> = p_blk.inst_ids().collect();
        let mut p_pos = BTreeMap::new();
        for (pos, &id) in p_insts.iter().enumerate() {
            p_pos.insert(id, pos);
        }
        match_direct_load(cx, strategy, slots, pred_init, &p_pos, &p_insts, init_vals)
    } else {
        None
    };

    Some(LoopAccCand {
        pred_init,
        header,
        phis,
        init_vals,
        init_fill,
        init_direct,
        exit,
    })
}

/// Populate `suppressed_insts`, `suppressed_phis`, `skip_imports`, and instruction trigger maps.
fn finalize_plan_indices(
    cx: &SelectCx<'_>,
    plan: &mut WmmaPlan,
    uses: &BTreeMap<ValueId, Vec<(BlockId, InstId)>>,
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
        }
    }
    plan.suppressed_insts.extend(to_suppress);

    // 4. Compute `skip_imports`: skip loading a demoted `<64 x T>` variable at top of block `b`
    //    whenever `v` is a promoted `LoopAcc` phi/back-val (never stored into its demoted var!)
    //    OR `v` is a suppressed `Fill`/`Load8x8` whose every use in `b` is suppressed.
    for acc in &plan.loop_accs {
        // Loop body reads `acc_var`, never demoted `phis`.
        for &pv in &acc.phis {
            for (b, _) in cx.body.blocks.iter() {
                if b != acc.header {
                    plan.skip_imports.insert((b, pv));
                }
            }
        }
        // Exit block either unpacks `back_vals`/`phis` at entry or directly stores from `acc_var`.
        if let Some(
            LoopExit::DirectStore { block, vals } | LoopExit::UnpackAtEntry { block, vals },
        ) = &acc.exit
        {
            for &v in vals {
                plan.skip_imports.insert((*block, v));
            }
        }
        // If `init` was a suppressed `Fill` from a dominating block, `pred_init` doesn't need to
        // import its suppressed `<64 x T>` demoted var.
        if matches!(acc.init, AccInit::Zero | AccInit::Splat(_)) {
            for &iv in &head_init_vals_for_loop(cx, acc.header, acc.phis, acc.pred_init) {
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

/// Declare the per-simdgroup `Workgroup` scratch array `[[u32; scratch_words]; num_sg]` and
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

    let tile_len = konst_u32(mb, wmma.scratch_words_per_sg)?;
    let tile_ty = mb.ty(Type::Array {
        elem: u32_,
        len: tile_len,
        stride: None,
    })?;
    let arr_ty = mb.ty(Type::Array {
        elem: tile_ty,
        len: num_sg,
        stride: None,
    })?;
    let scratch = mb.plain_global(StorageClass::Workgroup, arr_ty, None)?;
    let subgroup_id = mb.builtin(crate::spv::BuiltIn::SubgroupId, IoDir::Input, u32_)?;
    Ok(WmmaDecl {
        scratch: Some(scratch),
        subgroup_id: Some(subgroup_id),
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

fn load_subgroup_id(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    let Some(g) = cx.decl.families.simd.wmma.subgroup_id else {
        return Err(cx.fail("WMMA scratch used without declared SubgroupId"));
    };
    let p = fb.module().global_value(g)?;
    fb.load(p, MemAccess::default())
}

fn scratch_word_ptr(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    sg: SValue,
    word_idx: SValue,
) -> BResult<SValue> {
    let Some(g) = cx.decl.families.simd.wmma.scratch else {
        return Err(cx.fail("WMMA scratch used without declared Workgroup array"));
    };
    let base = fb.module().global_value(g)?;
    fb.access_chain(base, &[sg, word_idx])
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

/// Write 4 `<64 x T>` fragments `[q00, q01, q10, q11]` from registers into `scratch[sg][base_word..]`
/// using the exact `agx2` `(row(L), col(L))` lane mapping (NO barrier emitted — caller batches it).
fn write_fragments_to_scratch(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    sg: SValue,
    r: SValue,
    c: SValue,
    cell: FloatFmt,
    frags: [ValueId; 4],
    base_word: u32,
) -> BResult<()> {
    let lds_access = MemAccess {
        non_private: true,
        ..MemAccess::default()
    };
    let f32_ = fb.module().ty(Type::Float { width: 32 })?;
    let u32_ = fb.uint_ty(32)?;
    let v2f32 = fb.vec_of(f32_, 2)?;
    let c_half = bin_k(fb, BinOp::ShiftRightLogical, c, 1)?;

    for (q, &fv) in frags.iter().enumerate() {
        let qi = (q as u32) >> 1; // 0 for top 8 rows, 1 for bottom 8 rows
        let qj = (q as u32) & 1; // 0 for left 8 cols, 1 for right 8 cols
        let frag = cx.operand(fb, fv)?;
        let [e0, e1] = matrix::cells(fb, frag)?;
        let row16 = if qi == 0 {
            r
        } else {
            bin_k(fb, BinOp::IAdd, r, 8)?
        };
        match cell {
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
                let word = match cell {
                    FloatFmt::Half => {
                        let pair = fb.composite_construct(v2f32, &[e0, e1])?;
                        fb.glsl(GlslOp::PackHalf2x16, &[pair])?
                    }
                    FloatFmt::BFloat => pack_bf16_pair(fb, e0, e1)?,
                    FloatFmt::F32 | FloatFmt::F64 => unreachable!(),
                };
                let ptr = scratch_word_ptr(cx, fb, sg, w_idx)?;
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
                let p0 = scratch_word_ptr(cx, fb, sg, w0_idx)?;
                let p1 = scratch_word_ptr(cx, fb, sg, w1_idx)?;
                fb.store(p0, w0, lds_access)?;
                fb.store(p1, w1, lds_access)?;
            }
        }
    }
    Ok(())
}

/// Load a `16×16` cooperative matrix from `scratch[sg][base_word..]` (already synchronized).
fn load_coop_from_scratch(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    sg: SValue,
    fmt: WmmaFormat,
    use_kind: CoopMatrixUse,
    base_word: u32,
) -> BResult<SValue> {
    let (elem_ty, word_stride) = match use_kind {
        CoopMatrixUse::MatrixA | CoopMatrixUse::MatrixB => (fmt.ab_spv_ty(fb.module())?, 8u32),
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
    let ptr = scratch_word_ptr(cx, fb, sg, base_idx)?;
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
    let sg = load_subgroup_id(cx, fb)?;
    let ln = lane(cx, fb)?;
    let own = ln.metal(fb)?;
    let r = matrix::row(fb, own)?;
    let c = matrix::col(fb, own)?;
    let cell = match use_kind {
        CoopMatrixUse::MatrixA | CoopMatrixUse::MatrixB => fmt.ab_fmt(),
        CoopMatrixUse::MatrixAccumulator => fmt.cd_fmt(),
    };
    write_fragments_to_scratch(cx, fb, sg, r, c, cell, frags, 0)?;
    subgroup_lds_barrier(fb)?;
    let res = load_coop_from_scratch(cx, fb, sg, fmt, use_kind, 0)?;
    // Barrier before any subsequent reuse of the same scratch words in this simdgroup.
    subgroup_lds_barrier(fb)?;
    Ok(res)
}

/// Unpack a `16×16` cooperative matrix accumulator into 4 `<64 x T>` fragments via LDS scratch.
fn unpack_coop_to_fragments(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    fmt: WmmaFormat,
    coop_val: SValue,
) -> BResult<[SValue; 4]> {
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
    let lds_access = MemAccess {
        non_private: true,
        ..MemAccess::default()
    };
    let zero = k32(fb, 0)?;
    let base_ptr = scratch_word_ptr(cx, fb, sg, zero)?;
    let stride = k32(fb, word_stride)?;
    fb.coop_matrix_store(
        base_ptr,
        coop_val,
        CoopMatrixLayout::RowMajor,
        stride,
        lds_access,
    )?;
    subgroup_lds_barrier(fb)?;

    let f32_ = fb.module().ty(Type::Float { width: 32 })?;
    let c_half = bin_k(fb, BinOp::ShiftRightLogical, c, 1)?;
    let mut out = [zero; 4];
    for (q_idx, slot) in out.iter_mut().enumerate() {
        let q = q_idx as u32;
        let qi = q >> 1;
        let qj = q & 1;
        let row16 = if qi == 0 {
            r
        } else {
            bin_k(fb, BinOp::IAdd, r, 8)?
        };
        let pair = match cell {
            FloatFmt::Half | FloatFmt::BFloat => {
                let row_off = bin_k(fb, BinOp::ShiftLeftLogical, row16, 3)?;
                let col_w = if qj == 0 {
                    c_half
                } else {
                    bin_k(fb, BinOp::IAdd, c_half, 4)?
                };
                let w_idx = fb.binary(BinOp::IAdd, row_off, col_w)?;
                let ptr = scratch_word_ptr(cx, fb, sg, w_idx)?;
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
                let p0 = scratch_word_ptr(cx, fb, sg, w0_idx)?;
                let p1 = scratch_word_ptr(cx, fb, sg, w1_idx)?;
                let w0 = fb.load(p0, lds_access)?;
                let w1 = fb.load(p1, lds_access)?;
                [
                    fb.convert(ConvOp::Bitcast, w0, f32_)?,
                    fb.convert(ConvOp::Bitcast, w1, f32_)?,
                ]
            }
        };
        *slot = matrix::fragment(cx, fb, Held::Float(cell), pair)?;
    }
    subgroup_lds_barrier(fb)?;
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
    cx.wmma.direct_loads.insert(dl_idx, val);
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
        AccInit::DirectLoad(dl_idx) => cx
            .wmma
            .direct_loads
            .get(&dl_idx)
            .copied()
            .ok_or_else(|| cx.fail("WMMA accumulator DirectLoad missing")),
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

    // 1. Obtain `A` and `B` cooperative matrices (batching both into 1 barrier when `scratch >= 256`).
    let (a_val, b_val) = match (q.a, q.b) {
        (OperandSrc::StagedLds(a_frags), OperandSrc::StagedLds(b_frags))
            if scratch_words >= 256 =>
        {
            let sg = load_subgroup_id(cx, fb)?;
            let ln = lane(cx, fb)?;
            let own = ln.metal(fb)?;
            let r = matrix::row(fb, own)?;
            let c = matrix::col(fb, own)?;
            let cell = q.fmt.ab_fmt();
            write_fragments_to_scratch(cx, fb, sg, r, c, cell, a_frags, 0)?;
            write_fragments_to_scratch(cx, fb, sg, r, c, cell, b_frags, 128)?;
            subgroup_lds_barrier(fb)?;
            let a = load_coop_from_scratch(cx, fb, sg, q.fmt, CoopMatrixUse::MatrixA, 0)?;
            let b = load_coop_from_scratch(cx, fb, sg, q.fmt, CoopMatrixUse::MatrixB, 128)?;
            subgroup_lds_barrier(fb)?;
            (a, b)
        }
        (a_src, b_src) => {
            let a = match a_src {
                OperandSrc::Direct(idx) => cx
                    .wmma
                    .direct_loads
                    .get(&idx)
                    .copied()
                    .ok_or_else(|| cx.fail("WMMA A DirectLoad missing"))?,
                OperandSrc::StagedLds(frags) => {
                    stage_fragments_to_coop(cx, fb, q.fmt, CoopMatrixUse::MatrixA, frags)?
                }
            };
            let b = match b_src {
                OperandSrc::Direct(idx) => cx
                    .wmma
                    .direct_loads
                    .get(&idx)
                    .copied()
                    .ok_or_else(|| cx.fail("WMMA B DirectLoad missing"))?,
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
