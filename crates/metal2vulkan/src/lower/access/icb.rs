//! GPU-encoded indirect command buffers under the identity domains (`VK_KHR_buffer_device_address`).
//!
//! Supports dual-format dispatch keyed by header word 0 (`records + 0`):
//! - **Garnet `'ICB1'` format** (`magic == 0x49434231`, 64-byte header, 640-byte compute/render
//!   slots matching Garnet's `rdna4_icb_header_t`, `rdna4_icb_slot_t`, and
//!   `rdna4_icb_compute_slot_t`):
//!   - Compute: `set_kernel_buffer`, `set_pipeline_state`, `concurrent_dispatch_threadgroups`,
//!     `concurrent_dispatch_threads`, `set_threadgroup_memory_length`, `set_stage_in_region`,
//!     `set_barrier`, `clear_barrier`, `reset`, `copy_command`.
//!   - Render: `set_vertex_buffer`, `set_fragment_buffer`, `set_pipeline_state`, `draw_primitives`,
//!     `draw_indexed_primitives`, `draw_patches`, `draw_indexed_patches`, `set_barrier`,
//!     `clear_barrier`, `reset`.
//! - **Upstream `IndirectDrawLayout`** (`dword0 != 0x49434231`): preserves exact existing stores
//!   for `set_vertex_buffer`, `set_fragment_buffer`, `draw_indexed_primitives` (triangles), and
//!   `reset_render_command`.
//!
//! Operations not represented by either ABI (`set_imageblock_size`, `set_render_state`, mesh ICB
//! commands, or non-`-1` dynamic vertex/kernel attribute strides) remain fail-closed
//! `Unsupported{GpuEncodedIndirectCommands, NotImplemented}`.

use std::borrow::Cow;

use crate::air::intrinsics::{AirIntrinsic, CommandStage, IndirectCommand};
use crate::air::ir::{Callee, Inst, InstKind, Value, ValueId};
use crate::budget::Meter;
use crate::error::{
    AccessCause, Capability, Error, Feature, InternalError, InternalKind, Unsupported,
};
use crate::lower::arith::LoweredConst;
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::memory::leaf::k32;
use crate::memory::provenance::Repr;
use crate::memory::roots::k64;
use crate::pipeline::IndirectDrawLayout as Records;
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, LoopFn, LoopSpec};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, ConvOp, MemAccess, Type as SType, UnOp};

use super::{buffer_roots, dynamic, operand, pointer, refuse, Target, SLOT_ADDRESS_BIAS};

// Garnet 'ICB1' ABI constants (must match src/garnet-metal/garnet_icb_abi.h).
const ICB1_MAGIC: u32 = 0x4943_4231; // 'ICB1'
const ICB1_HEADER_BYTES: u64 = 64;
const ICB1_SLOT_BYTES: u64 = 640;
const ICB1_SLOT_U64S: u32 = 80; // 640 / 8

const ICB1_HDR_MAX_CMD_AT: u32 = 4;
const ICB1_HDR_CMD_TYPES_AT: u32 = 8;
const ICB1_HDR_FLAGS_AT: u32 = 12;
const ICB1_HDR_MAX_VERTEX_OR_KERNEL_AT: u32 = 16;
const ICB1_HDR_MAX_FRAGMENT_AT: u32 = 20;

const ICB1_FLAG_INHERIT_PIPELINE: u32 = 1 << 0;
const ICB1_FLAG_INHERIT_BUFFERS: u32 = 1 << 1;

const ICB1_SLOT_FLAG_PIPELINE_SET: u32 = 1 << 0;
const ICB1_SLOT_FLAG_INVALID: u32 = 1 << 1;
const ICB1_SLOT_FLAG_BARRIER: u32 = 1 << 2;
const ICB1_SLOT_FLAG_STAGE_IN_REGION: u32 = 1 << 3;

const ICB1_KIND_DRAW: u32 = 1;
const ICB1_KIND_DRAW_INDEXED: u32 = 2;
const ICB1_KIND_DRAW_PATCHES: u32 = 3;
const ICB1_KIND_DRAW_INDEXED_PATCHES: u32 = 4;
const ICB1_KIND_CONCURRENT_DISPATCH: u32 = 5;
const ICB1_KIND_CONCURRENT_DISPATCH_THREADS: u32 = 6;

const ICB1_CMD_BIT_DRAW: u32 = 1 << 0;
const ICB1_CMD_BIT_DRAW_INDEXED: u32 = 1 << 1;
const ICB1_CMD_BIT_DRAW_PATCHES: u32 = 1 << 2;
const ICB1_CMD_BIT_DRAW_INDEXED_PATCHES: u32 = 1 << 3;
const ICB1_CMD_BIT_CONCURRENT_DISPATCH: u32 = 1 << 5;
const ICB1_CMD_BIT_CONCURRENT_DISPATCH_THREADS: u32 = 1 << 6;

/// One operation's writes into its command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Command {
    /// The command buffer's word: its records' device address.
    pub records: ValueId,
    /// The command's index (`i32`, read as unsigned).
    pub index: ValueId,
    pub write: Write,
}

/// Which buffer table an indirect command's buffer setter writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferStage {
    Vertex,
    Fragment,
    Kernel,
}

/// What an operation writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Write {
    /// A buffer's address at `slot` (`i32`) of the vertex, fragment, or kernel slots.
    Buffer {
        stage: BufferStage,
        address: Address,
        slot: ValueId,
    },
    /// Compute or render pipeline state token (`Option<ValueId>`, `None` for null).
    Pipeline { token: Option<ValueId> },
    /// Compute dispatch (`concurrent_dispatch_threadgroups` or `concurrent_dispatch_threads`).
    Dispatch {
        exact_threads: bool,
        grid: ValueId,
        threadgroup: ValueId,
    },
    /// Compute threadgroup memory length at `slot` (`0..32`).
    ThreadgroupMemory { length: ValueId, slot: ValueId },
    /// Compute stage-in region (`origin`, `size`, each `<3 x i32>`).
    StageInRegion { origin: ValueId, size: ValueId },
    /// Set or clear barrier flag (shared layout bit 2 in compute & render slots).
    Barrier { enabled: bool, compute: bool },
    /// Non-indexed render draw (`draw_primitives_render_command`).
    DrawPrimitives {
        prim: ValueId,
        vertex_start: ValueId,
        vertex_count: ValueId,
        instances: ValueId,
        base_instance: ValueId,
    },
    /// Indexed render draw (`draw_indexed_primitives_render_command`).
    DrawIndexed {
        prim: ValueId,
        count: ValueId,
        indices: Address,
        wide: bool,
        instances: ValueId,
        base_vertex: ValueId,
        base_instance: ValueId,
    },
    /// Patch / indexed patch draw (`draw[_indexed]_patches_render_command`).
    DrawPatches {
        indexed: bool,
        control_points: ValueId,
        patch_start: ValueId,
        patch_count: ValueId,
        patch_indices: Address,
        cp_indices: Address,
        instances: ValueId,
        base_instance: ValueId,
        tess_factors: Address,
        tess_stride: ValueId,
        tess_scale: ValueId,
    },
    /// Reset a render or compute command slot.
    Reset { compute: bool },
    /// Copy a compute command slot from another command buffer (`copy_compute_command`).
    CopyCompute {
        src_records: ValueId,
        src_index: ValueId,
    },
}

/// A buffer pointer's Metal address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Address {
    /// The null pointer constant: 0.
    Null,
    /// A static-root fat pointer: its slot's address plus its displacement
    /// (`dynamic::static_guest_address`).
    Static { ptr: ValueId, targets: Vec<Target> },
    /// A wide pointer: the address it carries (`dynamic::guest_address`).
    Wide(ValueId),
}

/// SPIR-V words estimate per command op.
const WORDS: u32 = 600;

impl Command {
    /// The census name (`access.commands.<op>`).
    pub fn name(&self) -> Cow<'static, str> {
        match self.write {
            Write::Buffer {
                stage: BufferStage::Vertex,
                ..
            } => "access.commands.vertex_buffer".into(),
            Write::Buffer {
                stage: BufferStage::Fragment,
                ..
            } => "access.commands.fragment_buffer".into(),
            Write::Buffer {
                stage: BufferStage::Kernel,
                ..
            } => "access.commands.kernel_buffer".into(),
            Write::Pipeline { .. } => "access.commands.pipeline".into(),
            Write::Dispatch {
                exact_threads: false,
                ..
            } => "access.commands.dispatch_threadgroups".into(),
            Write::Dispatch {
                exact_threads: true,
                ..
            } => "access.commands.dispatch_threads".into(),
            Write::ThreadgroupMemory { .. } => "access.commands.threadgroup_memory".into(),
            Write::StageInRegion { .. } => "access.commands.stage_in_region".into(),
            Write::Barrier { .. } => "access.commands.barrier".into(),
            Write::DrawPrimitives { .. } => "access.commands.draw_primitives".into(),
            Write::DrawIndexed { .. } => "access.commands.draw_indexed".into(),
            Write::DrawPatches { indexed: false, .. } => "access.commands.draw_patches".into(),
            Write::DrawPatches { indexed: true, .. } => {
                "access.commands.draw_indexed_patches".into()
            }
            Write::Reset { .. } => "access.commands.reset".into(),
            Write::CopyCompute { .. } => "access.commands.copy_compute".into(),
        }
    }

    /// An upper estimate of the SPIR-V words one use emits.
    pub fn words(&self) -> u32 {
        WORDS
    }
}

/// The integer bits of constant `v`, zero-extended from its width; `None` for any other value.
fn constant_bits(cx: &SelectCx<'_>, v: Value) -> Option<u64> {
    match cx.constant(v)? {
        LoweredConst::Scalar { bits, .. } => Some(bits),
        _ => None,
    }
}

/// A non-pointer operand: an instruction or parameter value, or a constant the arith family
/// materializes.
fn value(cx: &SelectCx<'_>, v: Value) -> Result<ValueId, Error> {
    if matches!(v, Value::Const(_)) && cx.constant(v).is_none() {
        return Err(refuse(AccessCause::ConstantOperand));
    }
    cx.values
        .id(v)
        .ok_or_else(|| cx.invariant("an encoder operand out of the value range"))
}

/// The Metal address of buffer pointer `v`, planned.
fn address(cx: &mut SelectCx<'_>, v: Value, m: &mut Meter) -> Result<Address, Error> {
    if pointer::null_constant(cx, v) {
        return Ok(Address::Null);
    }
    match cx.memory.repr(v) {
        Some(Repr::BufPtr { wide: true, .. }) => Ok(Address::Wide(dynamic::plan_entry(cx, v)?)),
        Some(Repr::BufPtr { wide: false, .. }) => {
            let (targets, _, in_blob) = buffer_roots(cx, v, m)?;
            if in_blob {
                return Err(refuse(AccessCause::ConstantAddress));
            }
            dynamic::plan_static_guest(cx, &targets)?;
            Ok(Address::Static {
                ptr: operand(cx, v)?,
                targets,
            })
        }
        _ => Err(refuse(AccessCause::PointerForm)),
    }
}

/// An object-word handle operand (pipeline state or source command buffer).
fn object_operand(cx: &SelectCx<'_>, v: Value, allow_null: bool) -> Result<Option<ValueId>, Error> {
    if allow_null && pointer::null_constant(cx, v) {
        return Ok(None);
    }
    if matches!(v, Value::Inst(i) if cx.families.access.objects.contains(&i)) {
        return Ok(Some(operand(cx, v)?));
    }
    Err(Unsupported::not_implemented(Feature::ArgumentBufferObjects).into())
}

/// The refusal of every operation on a device that cannot write the records.
fn needs(cx: &SelectCx<'_>) -> Result<(), Error> {
    let enabled = &cx.profile.fields().enabled.features;
    if let Some(feature) = dynamic::stage_stores(cx.stage).find(|f| !enabled.contains(f)) {
        return Err(Unsupported::needs(
            Feature::GpuEncodedIndirectCommands,
            Capability::Feature(feature),
        )
        .into());
    }
    Ok(())
}

/// Select the strategy of `inst` under the identity domains.
pub fn select(cx: &mut SelectCx<'_>, inst: &Inst, m: &mut Meter) -> Result<Option<Command>, Error> {
    let InstKind::Call(call) = &inst.kind else {
        return Ok(None);
    };
    let Callee::Air {
        op: AirIntrinsic::IndirectCommand(op),
        ..
    } = call.callee
    else {
        return Ok(None);
    };
    let args = &call.args;
    let arg = |i: usize| -> Result<Value, Error> {
        args.get(i).copied().ok_or_else(|| {
            Error::Internal(InternalError::new(
                InternalKind::Invariant,
                "an encoder operation without its operands",
            ))
        })
    };
    let records = arg(0)?;
    if !matches!(records, Value::Inst(i) if cx.families.access.objects.contains(&i)) {
        return Err(Unsupported::not_implemented(Feature::ArgumentBufferObjects).into());
    }
    let unbuilt =
        || -> Error { Unsupported::not_implemented(Feature::GpuEncodedIndirectCommands).into() };
    let write = match op {
        IndirectCommand::SetBuffer { stage, strided, .. }
            if matches!(
                stage,
                CommandStage::Vertex | CommandStage::Fragment | CommandStage::Kernel
            ) =>
        {
            if strided && constant_bits(cx, arg(3)?) != Some(u64::MAX) {
                return Err(unbuilt());
            }
            needs(cx)?;
            let buf_stage = match stage {
                CommandStage::Vertex => BufferStage::Vertex,
                CommandStage::Fragment => BufferStage::Fragment,
                CommandStage::Kernel => BufferStage::Kernel,
                _ => unreachable!(),
            };
            Write::Buffer {
                stage: buf_stage,
                address: address(cx, arg(2)?, m)?,
                slot: value(cx, arg(if strided { 4 } else { 3 })?)?,
            }
        }
        IndirectCommand::SetComputePipeline | IndirectCommand::SetRenderPipeline => {
            needs(cx)?;
            Write::Pipeline {
                token: object_operand(cx, arg(2)?, true)?,
            }
        }
        IndirectCommand::Dispatch { exact_threads } => {
            needs(cx)?;
            Write::Dispatch {
                exact_threads,
                grid: value(cx, arg(2)?)?,
                threadgroup: value(cx, arg(3)?)?,
            }
        }
        IndirectCommand::SetThreadgroupMemoryLength => {
            needs(cx)?;
            Write::ThreadgroupMemory {
                length: value(cx, arg(2)?)?,
                slot: value(cx, arg(3)?)?,
            }
        }
        IndirectCommand::SetStageInRegion => {
            needs(cx)?;
            Write::StageInRegion {
                origin: value(cx, arg(2)?)?,
                size: value(cx, arg(3)?)?,
            }
        }
        IndirectCommand::ComputeBarrier { enabled } => {
            needs(cx)?;
            Write::Barrier {
                enabled,
                compute: true,
            }
        }
        IndirectCommand::RenderBarrier { enabled } => {
            needs(cx)?;
            Write::Barrier {
                enabled,
                compute: false,
            }
        }
        IndirectCommand::DrawPrimitives => {
            needs(cx)?;
            Write::DrawPrimitives {
                prim: value(cx, arg(2)?)?,
                vertex_start: value(cx, arg(3)?)?,
                vertex_count: value(cx, arg(4)?)?,
                instances: value(cx, arg(5)?)?,
                base_instance: value(cx, arg(6)?)?,
            }
        }
        IndirectCommand::DrawIndexedPrimitives { wide, .. } => {
            needs(cx)?;
            Write::DrawIndexed {
                prim: value(cx, arg(2)?)?,
                count: value(cx, arg(3)?)?,
                indices: address(cx, arg(4)?, m)?,
                wide,
                instances: value(cx, arg(5)?)?,
                base_vertex: value(cx, arg(6)?)?,
                base_instance: value(cx, arg(7)?)?,
            }
        }
        IndirectCommand::DrawPatches { .. } => {
            needs(cx)?;
            Write::DrawPatches {
                indexed: false,
                control_points: value(cx, arg(2)?)?,
                patch_start: value(cx, arg(3)?)?,
                patch_count: value(cx, arg(4)?)?,
                patch_indices: address(cx, arg(5)?, m)?,
                cp_indices: Address::Null,
                instances: value(cx, arg(6)?)?,
                base_instance: value(cx, arg(7)?)?,
                tess_factors: address(cx, arg(8)?, m)?,
                tess_stride: value(cx, arg(9)?)?,
                tess_scale: value(cx, arg(10)?)?,
            }
        }
        IndirectCommand::DrawIndexedPatches { .. } => {
            needs(cx)?;
            Write::DrawPatches {
                indexed: true,
                control_points: value(cx, arg(2)?)?,
                patch_start: value(cx, arg(3)?)?,
                patch_count: value(cx, arg(4)?)?,
                patch_indices: address(cx, arg(5)?, m)?,
                cp_indices: address(cx, arg(6)?, m)?,
                instances: value(cx, arg(7)?)?,
                base_instance: value(cx, arg(8)?)?,
                tess_factors: address(cx, arg(9)?, m)?,
                tess_stride: value(cx, arg(10)?)?,
                tess_scale: value(cx, arg(11)?)?,
            }
        }
        IndirectCommand::ResetRenderCommand => {
            needs(cx)?;
            Write::Reset { compute: false }
        }
        IndirectCommand::ResetComputeCommand => {
            needs(cx)?;
            Write::Reset { compute: true }
        }
        IndirectCommand::CopyComputeCommand => {
            needs(cx)?;
            let src_records = object_operand(cx, arg(2)?, false)?
                .ok_or_else(|| Unsupported::not_implemented(Feature::ArgumentBufferObjects))?;
            Write::CopyCompute {
                src_records,
                src_index: value(cx, arg(3)?)?,
            }
        }
        _ => return Err(unbuilt()),
    };
    Ok(Some(Command {
        records: operand(cx, records)?,
        index: value(cx, arg(1)?)?,
        write,
    }))
}

// ---- Emission helpers ----

fn wide(fb: &mut FunctionBuilder<'_>, x: SValue) -> BResult<SValue> {
    let u64_ = fb.module().ty(SType::Int {
        width: 64,
        signed: false,
    })?;
    fb.convert(ConvOp::UConvert, x, u64_)
}

fn load_u32(fb: &mut FunctionBuilder<'_>, base: SValue, offset: u64, ro: bool) -> BResult<SValue> {
    let addr = if offset == 0 {
        base
    } else {
        let off = k64(fb, offset)?;
        fb.binary(BinOp::IAdd, base, off)?
    };
    let u32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })?;
    let place = if ro {
        fb.device_place_read_only(addr, u32_)?
    } else {
        fb.device_place(addr, u32_)?
    };
    fb.load(
        place,
        MemAccess {
            aligned: Some(4),
            ..MemAccess::default()
        },
    )
}

fn load_u64(fb: &mut FunctionBuilder<'_>, addr: SValue, ro: bool) -> BResult<SValue> {
    let u64_ = fb.module().ty(SType::Int {
        width: 64,
        signed: false,
    })?;
    let place = if ro {
        fb.device_place_read_only(addr, u64_)?
    } else {
        fb.device_place(addr, u64_)?
    };
    fb.load(
        place,
        MemAccess {
            aligned: Some(8),
            ..MemAccess::default()
        },
    )
}

fn store_u32(fb: &mut FunctionBuilder<'_>, base: SValue, offset: u64, val: SValue) -> BResult<()> {
    let addr = if offset == 0 {
        base
    } else {
        let off = k64(fb, offset)?;
        fb.binary(BinOp::IAdd, base, off)?
    };
    let u32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })?;
    let place = fb.device_place(addr, u32_)?;
    fb.store(
        place,
        val,
        MemAccess {
            aligned: Some(4),
            ..MemAccess::default()
        },
    )
}

fn store_u64(fb: &mut FunctionBuilder<'_>, base: SValue, offset: u64, val: SValue) -> BResult<()> {
    let addr = if offset == 0 {
        base
    } else {
        let off = k64(fb, offset)?;
        fb.binary(BinOp::IAdd, base, off)?
    };
    let u64_ = fb.module().ty(SType::Int {
        width: 64,
        signed: false,
    })?;
    let place = fb.device_place(addr, u64_)?;
    fb.store(
        place,
        val,
        MemAccess {
            aligned: Some(8),
            ..MemAccess::default()
        },
    )
}

fn emit_address(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, a: &Address) -> BResult<SValue> {
    match a {
        Address::Null => k64(fb, 0),
        Address::Wide(p) => cx.operand(fb, *p),
        Address::Static { ptr, targets } => {
            let fat = cx.operand(fb, *ptr)?;
            dynamic::static_guest_address(cx, fb, targets, fat)
        }
    }
}

fn icb1_slot_addr(fb: &mut FunctionBuilder<'_>, records: SValue, index: SValue) -> BResult<SValue> {
    let idx64 = wide(fb, index)?;
    let stride = k64(fb, ICB1_SLOT_BYTES)?;
    let scaled = fb.binary(BinOp::IMul, idx64, stride)?;
    let hdr = k64(fb, ICB1_HEADER_BYTES)?;
    let past = fb.binary(BinOp::IAdd, records, hdr)?;
    fb.binary(BinOp::IAdd, past, scaled)
}

fn icb1_mark_invalid(fb: &mut FunctionBuilder<'_>, slot: SValue) -> BResult<()> {
    let flags = load_u32(fb, slot, 12, false)?;
    let inv = k32(fb, ICB1_SLOT_FLAG_INVALID)?;
    let next = fb.binary(BinOp::BitwiseOr, flags, inv)?;
    store_u32(fb, slot, 12, next)?;
    let zero = k32(fb, 0)?;
    store_u32(fb, slot, 0, zero)
}

fn icb1_zero_slot(fb: &mut FunctionBuilder<'_>, slot: SValue) -> BResult<()> {
    let u32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })?;
    let iv = fb.local_var(u32_, None)?;
    let ip = fb.var_ptr(iv)?;
    let zero32 = k32(fb, 0)?;
    fb.store(ip, zero32, MemAccess::default())?;
    let limit = k32(fb, ICB1_SLOT_U64S)?;
    let one32 = k32(fb, 1)?;
    let eight64 = k64(fb, 8)?;
    let zero64 = k64(fb, 0)?;
    let body: LoopFn<'_, ()> = Box::new(move |fb, _, lc| {
        let i = fb.load(ip, MemAccess::default())?;
        let done = fb.binary(BinOp::UGreaterThanEqual, i, limit)?;
        let exit: ArmFn<'_, ()> = Box::new(move |fb, _| {
            lc.break_(fb)?;
            Ok(ArmEnd::Exits)
        });
        fb.if_(&mut (), done, exit, None)?;
        let i64v = wide(fb, i)?;
        let off = fb.binary(BinOp::IMul, i64v, eight64)?;
        let dst = fb.binary(BinOp::IAdd, slot, off)?;
        store_u64(fb, dst, 0, zero64)?;
        let next = fb.binary(BinOp::IAdd, i, one32)?;
        fb.store(ip, next, MemAccess::default())?;
        Ok(())
    });
    fb.loop_(&mut (), LoopSpec::default(), body)
}

fn icb1_copy_slot(fb: &mut FunctionBuilder<'_>, dst_slot: SValue, src_slot: SValue) -> BResult<()> {
    let u32_ = fb.module().ty(SType::Int {
        width: 32,
        signed: false,
    })?;
    let iv = fb.local_var(u32_, None)?;
    let ip = fb.var_ptr(iv)?;
    let zero32 = k32(fb, 0)?;
    fb.store(ip, zero32, MemAccess::default())?;
    let limit = k32(fb, ICB1_SLOT_U64S)?;
    let one32 = k32(fb, 1)?;
    let eight64 = k64(fb, 8)?;
    let body: LoopFn<'_, ()> = Box::new(move |fb, _, lc| {
        let i = fb.load(ip, MemAccess::default())?;
        let done = fb.binary(BinOp::UGreaterThanEqual, i, limit)?;
        let exit: ArmFn<'_, ()> = Box::new(move |fb, _| {
            lc.break_(fb)?;
            Ok(ArmEnd::Exits)
        });
        fb.if_(&mut (), done, exit, None)?;
        let i64v = wide(fb, i)?;
        let off = fb.binary(BinOp::IMul, i64v, eight64)?;
        let sp = fb.binary(BinOp::IAdd, src_slot, off)?;
        let dp = fb.binary(BinOp::IAdd, dst_slot, off)?;
        let word = load_u64(fb, sp, false)?;
        store_u64(fb, dp, 0, word)?;
        let next = fb.binary(BinOp::IAdd, i, one32)?;
        fb.store(ip, next, MemAccess::default())?;
        Ok(())
    });
    fb.loop_(&mut (), LoopSpec::default(), body)
}

/// Emit `pipe_ok && not_invalid` for a draw or dispatch on an `'ICB1'` slot.
fn icb1_cmd_precheck(
    fb: &mut FunctionBuilder<'_>,
    records: SValue,
    slot: SValue,
    cmd_bit: u32,
) -> BResult<SValue> {
    let zero32 = k32(fb, 0)?;
    let cmd_types = load_u32(fb, records, u64::from(ICB1_HDR_CMD_TYPES_AT), true)?;
    let bit = k32(fb, cmd_bit)?;
    let has_type = fb.binary(BinOp::BitwiseAnd, cmd_types, bit)?;
    let type_ok = fb.binary(BinOp::INotEqual, has_type, zero32)?;

    let hdr_flags = load_u32(fb, records, u64::from(ICB1_HDR_FLAGS_AT), true)?;
    let inh_bit = k32(fb, ICB1_FLAG_INHERIT_PIPELINE)?;
    let inh = fb.binary(BinOp::BitwiseAnd, hdr_flags, inh_bit)?;
    let inh_ok = fb.binary(BinOp::INotEqual, inh, zero32)?;

    let slot_flags = load_u32(fb, slot, 12, false)?;
    let pset_bit = k32(fb, ICB1_SLOT_FLAG_PIPELINE_SET)?;
    let pset = fb.binary(BinOp::BitwiseAnd, slot_flags, pset_bit)?;
    let pset_ok = fb.binary(BinOp::INotEqual, pset, zero32)?;
    let pipe_ok = fb.binary(BinOp::LogicalOr, inh_ok, pset_ok)?;

    let inv_bit = k32(fb, ICB1_SLOT_FLAG_INVALID)?;
    let inv = fb.binary(BinOp::BitwiseAnd, slot_flags, inv_bit)?;
    let not_inv = fb.binary(BinOp::IEqual, inv, zero32)?;

    let ok0 = fb.binary(BinOp::LogicalAnd, type_ok, pipe_ok)?;
    fb.binary(BinOp::LogicalAnd, ok0, not_inv)
}

/// The offset of an indexed or patch draw's arguments past the index token's place
/// (`Records::draw` less `Records::index`).
const DRAW_AT: u32 = 28;
/// The offset of a plain draw's arguments past the index token's place (`Records::plain_draw`
/// less `Records::index`).
const PLAIN_AT: u32 = 48;
/// The offset of a patch draw's patch indices' address past the index token's place.
const PATCH_INDICES_AT: u32 = 8;
/// The offset of an indexed patch draw's control-point indices' address past the index token's place.
const CONTROL_POINTS_AT: u32 = 16;

/// `address` where it is not 0, else the nil buffer's address `nil`.
fn or_nil(fb: &mut FunctionBuilder<'_>, address: SValue, nil: SValue) -> BResult<SValue> {
    let zero = k64(fb, 0)?;
    let is_null = fb.binary(BinOp::IEqual, address, zero)?;
    fb.select(is_null, nil, address)
}

/// Emit upstream `IndirectDrawLayout` stores when `dword0 != ICB1_MAGIC`.
fn emit_legacy_indirect_draw(
    fb: &mut FunctionBuilder<'_>,
    records: SValue,
    capacity: SValue,
    index: SValue,
    legacy: LegacyOp,
) -> BResult<()> {
    let vertex_slots = load_u32(fb, records, u64::from(Records::VERTEX_SLOTS_AT), true)?;
    let fragment_slots = load_u32(fb, records, u64::from(Records::FRAGMENT_SLOTS_AT), true)?;
    let stride = load_u32(fb, records, u64::from(Records::STRIDE_AT), true)?;
    let mut valid = fb.binary(BinOp::ULessThan, index, capacity)?;
    let i = wide(fb, index)?;
    let s = wide(fb, stride)?;
    let scaled = fb.binary(BinOp::IMul, i, s)?;
    let first = k64(fb, u64::from(Records::HEADER_BYTES))?;
    let past = fb.binary(BinOp::IAdd, records, first)?;
    let command = fb.binary(BinOp::IAdd, past, scaled)?;
    let eight = k32(fb, Records::SLOT_BYTES)?;
    let slots = fb.binary(BinOp::IAdd, vertex_slots, fragment_slots)?;
    let index_at = fb.binary(BinOp::IMul, slots, eight)?;
    let index_at = wide(fb, index_at)?;
    let token = fb.binary(BinOp::IAdd, command, index_at)?;
    let mut stores: Vec<(SValue, SValue, u8)> = Vec::new();
    match legacy {
        LegacyOp::Buffer {
            fragment,
            address,
            slot,
        } => {
            let nil = {
                let off = k64(fb, u64::from(Records::NIL_AT))?;
                let at = fb.binary(BinOp::IAdd, records, off)?;
                load_u64(fb, at, true)?
            };
            let address = or_nil(fb, address, nil)?;
            let (count, first) = match fragment {
                false => (vertex_slots, None),
                true => (fragment_slots, Some(vertex_slots)),
            };
            let bound = fb.binary(BinOp::ULessThan, slot, count)?;
            valid = fb.binary(BinOp::LogicalAnd, valid, bound)?;
            let at = match first {
                None => slot,
                Some(v) => fb.binary(BinOp::IAdd, v, slot)?,
            };
            let at = fb.binary(BinOp::IMul, at, eight)?;
            let at = wide(fb, at)?;
            let to = fb.binary(BinOp::IAdd, command, at)?;
            let bias = k64(fb, SLOT_ADDRESS_BIAS)?;
            let word = fb.binary(BinOp::ISub, address, bias)?;
            stores.push((to, word, 8));
        }
        LegacyOp::DrawIndexed {
            prim,
            count,
            indices,
            wide: wide_indices,
            instances,
            base_vertex,
            base_instance,
        } => {
            let tri = k32(fb, 3)?;
            let is_tri = fb.binary(BinOp::IEqual, prim, tri)?;
            valid = fb.binary(BinOp::LogicalAnd, valid, is_tri)?;
            let nil = {
                let off = k64(fb, u64::from(Records::NIL_AT))?;
                let at = fb.binary(BinOp::IAdd, records, off)?;
                load_u64(fb, at, true)?
            };
            let indices = or_nil(fb, indices, nil)?;
            stores.push((token, indices, 8));
            let (unit, ty) = match wide_indices {
                true => (4, Records::INDEX_UINT32),
                false => (2, Records::INDEX_UINT16),
            };
            let unit = k32(fb, unit)?;
            let bytes = fb.binary(BinOp::IMul, count, unit)?;
            let ty = k32(fb, ty)?;
            let zero = k32(fb, 0)?;
            let draw = [count, instances, zero, base_vertex, base_instance];
            let words = [(8, bytes), (12, ty)]
                .into_iter()
                .chain(
                    draw.into_iter()
                        .enumerate()
                        .map(|(w, x)| (DRAW_AT + 4 * w as u32, x)),
                )
                .chain([(PLAIN_AT, zero)]);
            for (at, x) in words {
                let at = k64(fb, u64::from(at))?;
                let to = fb.binary(BinOp::IAdd, token, at)?;
                stores.push((to, x, 4));
            }
        }
        LegacyOp::Plain {
            prim,
            start,
            count,
            instances,
            base_instance,
        } => {
            let tri = k32(fb, 3)?;
            let is_tri = fb.binary(BinOp::IEqual, prim, tri)?;
            valid = fb.binary(BinOp::LogicalAnd, valid, is_tri)?;
            let draw = [count, instances, start, base_instance];
            for (w, x) in draw.into_iter().enumerate() {
                let at = k64(fb, u64::from(PLAIN_AT + 4 * w as u32))?;
                let to = fb.binary(BinOp::IAdd, token, at)?;
                stores.push((to, x, 4));
            }
            let reset = {
                let off = k64(fb, u64::from(Records::RESET_INDEX_AT))?;
                let at = fb.binary(BinOp::IAdd, records, off)?;
                load_u64(fb, at, true)?
            };
            stores.push((token, reset, 8));
            let ty = k32(fb, Records::INDEX_UINT32)?;
            let zero = k32(fb, 0)?;
            for (at, x) in [(8, zero), (12, ty), (DRAW_AT, zero)] {
                let at = k64(fb, u64::from(at))?;
                let to = fb.binary(BinOp::IAdd, token, at)?;
                stores.push((to, x, 4));
            }
        }
        LegacyOp::Patches {
            start,
            count,
            patch_indices,
            control_points,
            instances,
            base_instance,
            factors,
        } => {
            let nil = {
                let off = k64(fb, u64::from(Records::NIL_AT))?;
                let at = fb.binary(BinOp::IAdd, records, off)?;
                load_u64(fb, at, true)?
            };
            let factors = or_nil(fb, factors, nil)?;
            stores.push((token, factors, 8));
            let at = k64(fb, u64::from(PATCH_INDICES_AT))?;
            let to = fb.binary(BinOp::IAdd, token, at)?;
            stores.push((to, patch_indices, 8));
            if let Some(cp) = control_points {
                let cp = or_nil(fb, cp, nil)?;
                let at = k64(fb, u64::from(CONTROL_POINTS_AT))?;
                let to = fb.binary(BinOp::IAdd, token, at)?;
                stores.push((to, cp, 8));
            }
            let draw = [count, instances, start, base_instance];
            for (w, x) in draw.into_iter().enumerate() {
                let at = k64(fb, u64::from(DRAW_AT + 4 * w as u32))?;
                let to = fb.binary(BinOp::IAdd, token, at)?;
                stores.push((to, x, 4));
            }
            let zero = k32(fb, 0)?;
            let at = k64(fb, u64::from(PLAIN_AT))?;
            let to = fb.binary(BinOp::IAdd, token, at)?;
            stores.push((to, zero, 4));
        }
        LegacyOp::Reset => {
            let reset = {
                let off = k64(fb, u64::from(Records::RESET_INDEX_AT))?;
                let at = fb.binary(BinOp::IAdd, records, off)?;
                load_u64(fb, at, true)?
            };
            stores.push((token, reset, 8));
            let ty = k32(fb, Records::INDEX_UINT32)?;
            let zero = k32(fb, 0)?;
            let words = [(8, zero), (12, ty)]
                .into_iter()
                .chain((0..5u32).map(|w| (DRAW_AT + 4 * w, zero)))
                .chain((0..4u32).map(|w| (PLAIN_AT + 4 * w, zero)));
            for (at, x) in words {
                let at = k64(fb, u64::from(at))?;
                let to = fb.binary(BinOp::IAdd, token, at)?;
                stores.push((to, x, 4));
            }
        }
    }
    let write: ArmFn<'_, ()> = Box::new(move |fb, _| {
        for (to, x, bytes) in stores {
            if bytes == 8 {
                store_u64(fb, to, 0, x)?;
            } else {
                store_u32(fb, to, 0, x)?;
            }
        }
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), valid, write, None)?;
    Ok(())
}

enum LegacyOp {
    Buffer {
        fragment: bool,
        address: SValue,
        slot: SValue,
    },
    DrawIndexed {
        prim: SValue,
        count: SValue,
        indices: SValue,
        wide: bool,
        instances: SValue,
        base_vertex: SValue,
        base_instance: SValue,
    },
    Plain {
        prim: SValue,
        start: SValue,
        count: SValue,
        instances: SValue,
        base_instance: SValue,
    },
    Patches {
        start: SValue,
        count: SValue,
        patch_indices: SValue,
        control_points: Option<SValue>,
        instances: SValue,
        base_instance: SValue,
        factors: SValue,
    },
    Reset,
}

/// Guard header load on `records != 0` and dispatch between Garnet `'ICB1'` and upstream
/// `IndirectDrawLayout`.
fn emit_guarded(
    fb: &mut FunctionBuilder<'_>,
    records: SValue,
    icb1_arm: ArmFn<'_, ()>,
    legacy_arm: Option<Box<dyn FnOnce(&mut FunctionBuilder<'_>, SValue) -> BResult<()>>>,
) -> BResult<()> {
    let zero64 = k64(fb, 0)?;
    let nonzero = fb.binary(BinOp::INotEqual, records, zero64)?;
    let body: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let dword0 = load_u32(fb, records, 0, true)?;
        let magic = k32(fb, ICB1_MAGIC)?;
        let is_icb1 = fb.binary(BinOp::IEqual, dword0, magic)?;
        let else_arm: Option<ArmFn<'_, ()>> = legacy_arm.map(|f| {
            Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                f(fb, dword0)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            }) as ArmFn<'_, ()>
        });
        fb.if_(&mut (), is_icb1, icb1_arm, else_arm)?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), nonzero, body, None)?;
    Ok(())
}

/// Emit command `c`'s writes, dispatching between Garnet `'ICB1'` and upstream `IndirectDrawLayout`.
pub fn emit(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, c: &Command) -> BResult<()> {
    let records = cx.operand(fb, c.records)?;
    let index = cx.operand(fb, c.index)?;

    // Pre-evaluate all operands in the dominating block so both branches stay SSA-valid.
    match &c.write {
        Write::Buffer {
            stage,
            address,
            slot: slot_id,
        } => {
            let stage = *stage;
            let addr = emit_address(cx, fb, address)?;
            let bind_idx = cx.operand(fb, *slot_id)?;
            let icb1_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let max_cmd = load_u32(fb, records, u64::from(ICB1_HDR_MAX_CMD_AT), true)?;
                let in_cmd = fb.binary(BinOp::ULessThan, index, max_cmd)?;
                let do_cmd: ArmFn<'_, ()> = Box::new(move |fb, _| {
                    let slot = icb1_slot_addr(fb, records, index)?;
                    let hdr_flags = load_u32(fb, records, u64::from(ICB1_HDR_FLAGS_AT), true)?;
                    let max_binds_off = match stage {
                        BufferStage::Vertex | BufferStage::Kernel => {
                            ICB1_HDR_MAX_VERTEX_OR_KERNEL_AT
                        }
                        BufferStage::Fragment => ICB1_HDR_MAX_FRAGMENT_AT,
                    };
                    let max_binds = load_u32(fb, records, u64::from(max_binds_off), true)?;
                    let zero32 = k32(fb, 0)?;
                    let inh_bit = k32(fb, ICB1_FLAG_INHERIT_BUFFERS)?;
                    let inh = fb.binary(BinOp::BitwiseAnd, hdr_flags, inh_bit)?;
                    let no_inh = fb.binary(BinOp::IEqual, inh, zero32)?;
                    let lt_max = fb.binary(BinOp::ULessThan, bind_idx, max_binds)?;
                    let thirty_one = k32(fb, 31)?;
                    let lt_31 = fb.binary(BinOp::ULessThan, bind_idx, thirty_one)?;
                    let ok0 = fb.binary(BinOp::LogicalAnd, no_inh, lt_max)?;
                    let ok = fb.binary(BinOp::LogicalAnd, ok0, lt_31)?;
                    let valid_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        let (bda_base, mask_off) = match stage {
                            BufferStage::Vertex | BufferStage::Kernel => (96u64, 24u64),
                            BufferStage::Fragment => (352u64, 28u64),
                        };
                        let idx64 = wide(fb, bind_idx)?;
                        let eight64 = k64(fb, 8)?;
                        let rel = fb.binary(BinOp::IMul, idx64, eight64)?;
                        let base_off = k64(fb, bda_base)?;
                        let off = fb.binary(BinOp::IAdd, base_off, rel)?;
                        let dst = fb.binary(BinOp::IAdd, slot, off)?;
                        store_u64(fb, dst, 0, addr)?;
                        let old_mask = load_u32(fb, slot, mask_off, false)?;
                        let one32 = k32(fb, 1)?;
                        let bit = fb.binary(BinOp::ShiftLeftLogical, one32, bind_idx)?;
                        let zero64 = k64(fb, 0)?;
                        let nz = fb.binary(BinOp::INotEqual, addr, zero64)?;
                        let set_m = fb.binary(BinOp::BitwiseOr, old_mask, bit)?;
                        let not_bit = fb.unary(UnOp::Not, bit)?;
                        let clr_m = fb.binary(BinOp::BitwiseAnd, old_mask, not_bit)?;
                        let new_mask = fb.select(nz, set_m, clr_m)?;
                        store_u32(fb, slot, mask_off, new_mask)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    let inv_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        icb1_mark_invalid(fb, slot)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    fb.if_(&mut (), ok, valid_arm, Some(inv_arm))?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                });
                fb.if_(&mut (), in_cmd, do_cmd, None)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            let legacy_arm = match stage {
                BufferStage::Vertex | BufferStage::Fragment => {
                    let fragment = stage == BufferStage::Fragment;
                    Some(Box::new(move |fb: &mut FunctionBuilder<'_>, dword0: SValue| {
                        emit_legacy_indirect_draw(
                            fb,
                            records,
                            dword0,
                            index,
                            LegacyOp::Buffer {
                                fragment,
                                address: addr,
                                slot: bind_idx,
                            },
                        )
                    }) as Box<dyn FnOnce(&mut FunctionBuilder<'_>, SValue) -> BResult<()>>)
                }
                BufferStage::Kernel => None,
            };
            emit_guarded(fb, records, icb1_arm, legacy_arm)?;
        }
        Write::Pipeline { token } => {
            let tok_val = match token {
                Some(t) => cx.operand(fb, *t)?,
                None => k64(fb, 0)?,
            };
            let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let max_cmd = load_u32(fb, records, u64::from(ICB1_HDR_MAX_CMD_AT), true)?;
                let in_cmd = fb.binary(BinOp::ULessThan, index, max_cmd)?;
                let do_cmd: ArmFn<'_, ()> = Box::new(move |fb, _| {
                    let slot = icb1_slot_addr(fb, records, index)?;
                    let hdr_flags = load_u32(fb, records, u64::from(ICB1_HDR_FLAGS_AT), true)?;
                    let zero32 = k32(fb, 0)?;
                    let inh_bit = k32(fb, ICB1_FLAG_INHERIT_PIPELINE)?;
                    let inh = fb.binary(BinOp::BitwiseAnd, hdr_flags, inh_bit)?;
                    let no_inh = fb.binary(BinOp::IEqual, inh, zero32)?;
                    let zero64 = k64(fb, 0)?;
                    let nz = fb.binary(BinOp::INotEqual, tok_val, zero64)?;
                    let ok = fb.binary(BinOp::LogicalAnd, no_inh, nz)?;
                    let valid_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        store_u64(fb, slot, 16, tok_val)?;
                        let flags = load_u32(fb, slot, 12, false)?;
                        let pbit = k32(fb, ICB1_SLOT_FLAG_PIPELINE_SET)?;
                        let next = fb.binary(BinOp::BitwiseOr, flags, pbit)?;
                        store_u32(fb, slot, 12, next)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    let inv_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        icb1_mark_invalid(fb, slot)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    fb.if_(&mut (), ok, valid_arm, Some(inv_arm))?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                });
                fb.if_(&mut (), in_cmd, do_cmd, None)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            emit_guarded(fb, records, arm, None)?;
        }
        Write::Dispatch {
            exact_threads,
            grid,
            threadgroup,
        } => {
            let exact_threads = *exact_threads;
            let grid_v = cx.operand(fb, *grid)?;
            let tg_v = cx.operand(fb, *threadgroup)?;
            let gx = fb.composite_extract(grid_v, &[0])?;
            let gy = fb.composite_extract(grid_v, &[1])?;
            let gz = fb.composite_extract(grid_v, &[2])?;
            let tx = fb.composite_extract(tg_v, &[0])?;
            let ty = fb.composite_extract(tg_v, &[1])?;
            let tz = fb.composite_extract(tg_v, &[2])?;
            let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let max_cmd = load_u32(fb, records, u64::from(ICB1_HDR_MAX_CMD_AT), true)?;
                let in_cmd = fb.binary(BinOp::ULessThan, index, max_cmd)?;
                let do_cmd: ArmFn<'_, ()> = Box::new(move |fb, _| {
                    let slot = icb1_slot_addr(fb, records, index)?;
                    let (kind_val, cmd_bit) = if exact_threads {
                        (
                            ICB1_KIND_CONCURRENT_DISPATCH_THREADS,
                            ICB1_CMD_BIT_CONCURRENT_DISPATCH_THREADS,
                        )
                    } else {
                        (
                            ICB1_KIND_CONCURRENT_DISPATCH,
                            ICB1_CMD_BIT_CONCURRENT_DISPATCH,
                        )
                    };
                    let pre = icb1_cmd_precheck(fb, records, slot, cmd_bit)?;
                    let zero32 = k32(fb, 0)?;
                    let tx_ok = fb.binary(BinOp::INotEqual, tx, zero32)?;
                    let ty_ok = fb.binary(BinOp::INotEqual, ty, zero32)?;
                    let tz_ok = fb.binary(BinOp::INotEqual, tz, zero32)?;
                    let tg0 = fb.binary(BinOp::LogicalAnd, tx_ok, ty_ok)?;
                    let tg_ok = fb.binary(BinOp::LogicalAnd, tg0, tz_ok)?;
                    let ok = fb.binary(BinOp::LogicalAnd, pre, tg_ok)?;
                    let valid_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        let k = k32(fb, kind_val)?;
                        let z = k32(fb, 0)?;
                        store_u32(fb, slot, 0, k)?;
                        store_u32(fb, slot, 4, z)?;
                        store_u32(fb, slot, 8, z)?;
                        store_u32(fb, slot, 32, gx)?;
                        store_u32(fb, slot, 36, gy)?;
                        store_u32(fb, slot, 40, gz)?;
                        store_u32(fb, slot, 44, tx)?;
                        store_u32(fb, slot, 48, ty)?;
                        store_u32(fb, slot, 52, tz)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    let inv_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        icb1_mark_invalid(fb, slot)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    fb.if_(&mut (), ok, valid_arm, Some(inv_arm))?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                });
                fb.if_(&mut (), in_cmd, do_cmd, None)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            emit_guarded(fb, records, arm, None)?;
        }
        Write::ThreadgroupMemory {
            length,
            slot: tg_id,
        } => {
            let len_v = cx.operand(fb, *length)?;
            let tg_idx = cx.operand(fb, *tg_id)?;
            let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let max_cmd = load_u32(fb, records, u64::from(ICB1_HDR_MAX_CMD_AT), true)?;
                let in_cmd = fb.binary(BinOp::ULessThan, index, max_cmd)?;
                let do_cmd: ArmFn<'_, ()> = Box::new(move |fb, _| {
                    let slot = icb1_slot_addr(fb, records, index)?;
                    let lim = k32(fb, 32)?;
                    let ok = fb.binary(BinOp::ULessThan, tg_idx, lim)?;
                    let valid_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        let idx64 = wide(fb, tg_idx)?;
                        let four64 = k64(fb, 4)?;
                        let rel = fb.binary(BinOp::IMul, idx64, four64)?;
                        let base_off = k64(fb, 352)?;
                        let off = fb.binary(BinOp::IAdd, base_off, rel)?;
                        let dst = fb.binary(BinOp::IAdd, slot, off)?;
                        store_u32(fb, dst, 0, len_v)?;
                        let mask = load_u32(fb, slot, 28, false)?;
                        let one32 = k32(fb, 1)?;
                        let bit = fb.binary(BinOp::ShiftLeftLogical, one32, tg_idx)?;
                        let next = fb.binary(BinOp::BitwiseOr, mask, bit)?;
                        store_u32(fb, slot, 28, next)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    let inv_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        icb1_mark_invalid(fb, slot)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    fb.if_(&mut (), ok, valid_arm, Some(inv_arm))?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                });
                fb.if_(&mut (), in_cmd, do_cmd, None)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            emit_guarded(fb, records, arm, None)?;
        }
        Write::StageInRegion { origin, size } => {
            let orig_v = cx.operand(fb, *origin)?;
            let size_v = cx.operand(fb, *size)?;
            let ox = fb.composite_extract(orig_v, &[0])?;
            let oy = fb.composite_extract(orig_v, &[1])?;
            let oz = fb.composite_extract(orig_v, &[2])?;
            let sx = fb.composite_extract(size_v, &[0])?;
            let sy = fb.composite_extract(size_v, &[1])?;
            let sz = fb.composite_extract(size_v, &[2])?;
            let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let max_cmd = load_u32(fb, records, u64::from(ICB1_HDR_MAX_CMD_AT), true)?;
                let in_cmd = fb.binary(BinOp::ULessThan, index, max_cmd)?;
                let do_cmd: ArmFn<'_, ()> = Box::new(move |fb, _| {
                    let slot = icb1_slot_addr(fb, records, index)?;
                    store_u32(fb, slot, 56, ox)?;
                    store_u32(fb, slot, 60, oy)?;
                    store_u32(fb, slot, 64, oz)?;
                    store_u32(fb, slot, 68, sx)?;
                    store_u32(fb, slot, 72, sy)?;
                    store_u32(fb, slot, 76, sz)?;
                    let flags = load_u32(fb, slot, 12, false)?;
                    let sbit = k32(fb, ICB1_SLOT_FLAG_STAGE_IN_REGION)?;
                    let next = fb.binary(BinOp::BitwiseOr, flags, sbit)?;
                    store_u32(fb, slot, 12, next)?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                });
                fb.if_(&mut (), in_cmd, do_cmd, None)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            emit_guarded(fb, records, arm, None)?;
        }
        Write::Barrier { enabled, .. } => {
            let enabled = *enabled;
            let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let max_cmd = load_u32(fb, records, u64::from(ICB1_HDR_MAX_CMD_AT), true)?;
                let in_cmd = fb.binary(BinOp::ULessThan, index, max_cmd)?;
                let do_cmd: ArmFn<'_, ()> = Box::new(move |fb, _| {
                    let slot = icb1_slot_addr(fb, records, index)?;
                    let flags = load_u32(fb, slot, 12, false)?;
                    let bbit = k32(fb, ICB1_SLOT_FLAG_BARRIER)?;
                    let next = if enabled {
                        fb.binary(BinOp::BitwiseOr, flags, bbit)?
                    } else {
                        let nb = fb.unary(UnOp::Not, bbit)?;
                        fb.binary(BinOp::BitwiseAnd, flags, nb)?
                    };
                    store_u32(fb, slot, 12, next)?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                });
                fb.if_(&mut (), in_cmd, do_cmd, None)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            emit_guarded(fb, records, arm, None)?;
        }
        Write::DrawPrimitives {
            prim,
            vertex_start,
            vertex_count,
            instances,
            base_instance,
        } => {
            let prim_v = cx.operand(fb, *prim)?;
            let vstart = cx.operand(fb, *vertex_start)?;
            let vcount = cx.operand(fb, *vertex_count)?;
            let insts = cx.operand(fb, *instances)?;
            let binst = cx.operand(fb, *base_instance)?;
            let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let max_cmd = load_u32(fb, records, u64::from(ICB1_HDR_MAX_CMD_AT), true)?;
                let in_cmd = fb.binary(BinOp::ULessThan, index, max_cmd)?;
                let do_cmd: ArmFn<'_, ()> = Box::new(move |fb, _| {
                    let slot = icb1_slot_addr(fb, records, index)?;
                    let pre = icb1_cmd_precheck(fb, records, slot, ICB1_CMD_BIT_DRAW)?;
                    let five = k32(fb, 5)?;
                    let prim_ok = fb.binary(BinOp::ULessThan, prim_v, five)?;
                    let ok = fb.binary(BinOp::LogicalAnd, pre, prim_ok)?;
                    let valid_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        let k = k32(fb, ICB1_KIND_DRAW)?;
                        let z = k32(fb, 0)?;
                        store_u32(fb, slot, 0, k)?;
                        store_u32(fb, slot, 4, prim_v)?;
                        store_u32(fb, slot, 32, vcount)?;
                        store_u32(fb, slot, 36, insts)?;
                        store_u32(fb, slot, 40, vstart)?;
                        store_u32(fb, slot, 44, binst)?;
                        store_u32(fb, slot, 48, z)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    let inv_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        icb1_mark_invalid(fb, slot)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    fb.if_(&mut (), ok, valid_arm, Some(inv_arm))?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                });
                fb.if_(&mut (), in_cmd, do_cmd, None)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            let legacy_arm: Box<dyn FnOnce(&mut FunctionBuilder<'_>, SValue) -> BResult<()>> =
                Box::new(move |fb, dword0| {
                    emit_legacy_indirect_draw(
                        fb,
                        records,
                        dword0,
                        index,
                        LegacyOp::Plain {
                            prim: prim_v,
                            start: vstart,
                            count: vcount,
                            instances: insts,
                            base_instance: binst,
                        },
                    )
                });
            emit_guarded(fb, records, arm, Some(legacy_arm))?;
        }
        Write::DrawIndexed {
            prim,
            count,
            indices,
            wide: wide_indices,
            instances,
            base_vertex,
            base_instance,
        } => {
            let wide_indices = *wide_indices;
            let prim_v = cx.operand(fb, *prim)?;
            let count_v = cx.operand(fb, *count)?;
            let idx_addr = emit_address(cx, fb, indices)?;
            let insts = cx.operand(fb, *instances)?;
            let bvert = cx.operand(fb, *base_vertex)?;
            let binst = cx.operand(fb, *base_instance)?;
            let icb1_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let max_cmd = load_u32(fb, records, u64::from(ICB1_HDR_MAX_CMD_AT), true)?;
                let in_cmd = fb.binary(BinOp::ULessThan, index, max_cmd)?;
                let do_cmd: ArmFn<'_, ()> = Box::new(move |fb, _| {
                    let slot = icb1_slot_addr(fb, records, index)?;
                    let pre = icb1_cmd_precheck(fb, records, slot, ICB1_CMD_BIT_DRAW_INDEXED)?;
                    let five = k32(fb, 5)?;
                    let prim_ok = fb.binary(BinOp::ULessThan, prim_v, five)?;
                    let ok = fb.binary(BinOp::LogicalAnd, pre, prim_ok)?;
                    let valid_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        let k = k32(fb, ICB1_KIND_DRAW_INDEXED)?;
                        let it = k32(fb, u32::from(wide_indices))?;
                        let z = k32(fb, 0)?;
                        store_u32(fb, slot, 0, k)?;
                        store_u32(fb, slot, 4, prim_v)?;
                        store_u32(fb, slot, 8, it)?;
                        store_u32(fb, slot, 32, count_v)?;
                        store_u32(fb, slot, 36, insts)?;
                        store_u32(fb, slot, 40, z)?;
                        store_u32(fb, slot, 44, binst)?;
                        store_u32(fb, slot, 48, bvert)?;
                        store_u64(fb, slot, 64, idx_addr)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    let inv_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        icb1_mark_invalid(fb, slot)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    fb.if_(&mut (), ok, valid_arm, Some(inv_arm))?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                });
                fb.if_(&mut (), in_cmd, do_cmd, None)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            let legacy_arm: Box<dyn FnOnce(&mut FunctionBuilder<'_>, SValue) -> BResult<()>> =
                Box::new(move |fb, dword0| {
                    emit_legacy_indirect_draw(
                        fb,
                        records,
                        dword0,
                        index,
                        LegacyOp::DrawIndexed {
                            prim: prim_v,
                            count: count_v,
                            indices: idx_addr,
                            wide: wide_indices,
                            instances: insts,
                            base_vertex: bvert,
                            base_instance: binst,
                        },
                    )
                });
            emit_guarded(fb, records, icb1_arm, Some(legacy_arm))?;
        }
        Write::DrawPatches {
            indexed,
            control_points,
            patch_start,
            patch_count,
            patch_indices,
            cp_indices,
            instances,
            base_instance,
            tess_factors,
            tess_stride,
            tess_scale,
        } => {
            let indexed = *indexed;
            let cp = cx.operand(fb, *control_points)?;
            let pstart = cx.operand(fb, *patch_start)?;
            let pcount = cx.operand(fb, *patch_count)?;
            let pidx_bda = emit_address(cx, fb, patch_indices)?;
            let cpidx_bda = emit_address(cx, fb, cp_indices)?;
            let insts = cx.operand(fb, *instances)?;
            let binst = cx.operand(fb, *base_instance)?;
            let tess_bda = emit_address(cx, fb, tess_factors)?;
            let tstride = cx.operand(fb, *tess_stride)?;
            let tscale_f = cx.operand(fb, *tess_scale)?;
            let u32_ = fb.module().ty(SType::Int {
                width: 32,
                signed: false,
            })?;
            let tscale_u = fb.convert(ConvOp::Bitcast, tscale_f, u32_)?;
            let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let max_cmd = load_u32(fb, records, u64::from(ICB1_HDR_MAX_CMD_AT), true)?;
                let in_cmd = fb.binary(BinOp::ULessThan, index, max_cmd)?;
                let do_cmd: ArmFn<'_, ()> = Box::new(move |fb, _| {
                    let slot = icb1_slot_addr(fb, records, index)?;
                    let (kind_val, cmd_bit) = if indexed {
                        (
                            ICB1_KIND_DRAW_INDEXED_PATCHES,
                            ICB1_CMD_BIT_DRAW_INDEXED_PATCHES,
                        )
                    } else {
                        (ICB1_KIND_DRAW_PATCHES, ICB1_CMD_BIT_DRAW_PATCHES)
                    };
                    let ok = icb1_cmd_precheck(fb, records, slot, cmd_bit)?;
                    let valid_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        let k = k32(fb, kind_val)?;
                        store_u32(fb, slot, 0, k)?;
                        store_u32(fb, slot, 32, pcount)?;
                        store_u32(fb, slot, 36, insts)?;
                        store_u32(fb, slot, 40, pstart)?;
                        store_u32(fb, slot, 44, binst)?;
                        store_u32(fb, slot, 52, cp)?;
                        store_u32(fb, slot, 56, tstride)?;
                        store_u32(fb, slot, 60, tscale_u)?;
                        store_u64(fb, slot, 64, cpidx_bda)?;
                        store_u64(fb, slot, 72, pidx_bda)?;
                        store_u64(fb, slot, 80, tess_bda)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    let inv_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        icb1_mark_invalid(fb, slot)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    fb.if_(&mut (), ok, valid_arm, Some(inv_arm))?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                });
                fb.if_(&mut (), in_cmd, do_cmd, None)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            let legacy_arm: Box<dyn FnOnce(&mut FunctionBuilder<'_>, SValue) -> BResult<()>> =
                Box::new(move |fb, dword0| {
                    emit_legacy_indirect_draw(
                        fb,
                        records,
                        dword0,
                        index,
                        LegacyOp::Patches {
                            start: pstart,
                            count: pcount,
                            patch_indices: pidx_bda,
                            control_points: indexed.then_some(cpidx_bda),
                            instances: insts,
                            base_instance: binst,
                            factors: tess_bda,
                        },
                    )
                });
            emit_guarded(fb, records, arm, Some(legacy_arm))?;
        }
        Write::Reset { compute } => {
            let compute = *compute;
            let icb1_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let max_cmd = load_u32(fb, records, u64::from(ICB1_HDR_MAX_CMD_AT), true)?;
                let in_cmd = fb.binary(BinOp::ULessThan, index, max_cmd)?;
                let do_cmd: ArmFn<'_, ()> = Box::new(move |fb, _| {
                    let slot = icb1_slot_addr(fb, records, index)?;
                    icb1_zero_slot(fb, slot)?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                });
                fb.if_(&mut (), in_cmd, do_cmd, None)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            let legacy_arm = if !compute {
                Some(Box::new(move |fb: &mut FunctionBuilder<'_>, dword0: SValue| {
                    emit_legacy_indirect_draw(fb, records, dword0, index, LegacyOp::Reset)
                }) as Box<dyn FnOnce(&mut FunctionBuilder<'_>, SValue) -> BResult<()>>)
            } else {
                None
            };
            emit_guarded(fb, records, icb1_arm, legacy_arm)?;
        }
        Write::CopyCompute {
            src_records,
            src_index,
        } => {
            let src_rec = cx.operand(fb, *src_records)?;
            let src_idx = cx.operand(fb, *src_index)?;
            let arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                let max_cmd = load_u32(fb, records, u64::from(ICB1_HDR_MAX_CMD_AT), true)?;
                let in_dst = fb.binary(BinOp::ULessThan, index, max_cmd)?;
                let src_magic = load_u32(fb, src_rec, 0, true)?;
                let m = k32(fb, ICB1_MAGIC)?;
                let src_is_icb1 = fb.binary(BinOp::IEqual, src_magic, m)?;
                let ok0 = fb.binary(BinOp::LogicalAnd, in_dst, src_is_icb1)?;
                let do_copy: ArmFn<'_, ()> = Box::new(move |fb, _| {
                    let src_max = load_u32(fb, src_rec, u64::from(ICB1_HDR_MAX_CMD_AT), true)?;
                    let in_src = fb.binary(BinOp::ULessThan, src_idx, src_max)?;
                    let copy_arm: ArmFn<'_, ()> = Box::new(move |fb, _| {
                        let dst_slot = icb1_slot_addr(fb, records, index)?;
                        let src_slot = icb1_slot_addr(fb, src_rec, src_idx)?;
                        icb1_copy_slot(fb, dst_slot, src_slot)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    });
                    fb.if_(&mut (), in_src, copy_arm, None)?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                });
                fb.if_(&mut (), ok0, do_copy, None)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            });
            emit_guarded(fb, records, arm, None)?;
        }
    }
    Ok(())
}
