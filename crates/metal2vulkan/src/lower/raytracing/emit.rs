//! Emission of the ray tracing strategies.
//!
//! An intersect call becomes:
//!
//! ```text
//! flags, cull_all = flags(settings)
//! if ray_valid(origin, direction, tmin, tmax) && !cull_all {
//!     OpRayQueryInitializeKHR q, as, flags, mask, origin, tmin, direction, tmax
//!     loop { if !OpRayQueryProceedKHR q { break }
//!            if candidate type == triangle { OpRayQueryConfirmIntersectionKHR q } }
//!     record = committed fields; result = committed type != none ? record : 0
//! } else { result = 0 }
//! if hit && multi-level { instance_ids[0] = instance; user_instance_ids[0] = custom index }
//! ```
//!
//! **Flags.** Metal's settings map onto ray flags as follows (Metal enumerations from the
//! `__METAL_RAYTRACING_*` constants):
//!
//! - `triangle_cull_mode` front (1) / back (2) name faces by the intersector's winding, clockwise
//!   (0) by default, which is Vulkan's front face; counterclockwise (1) swaps them. They become
//!   `CullFrontFacingTrianglesKHR` / `CullBackFacingTrianglesKHR`, and the front-facing result is
//!   Vulkan's front face XOR counterclockwise.
//! - `geometry_cull_mode` bits: triangle (1) `SkipTrianglesKHR`, bounding box (2) `SkipAABBsKHR`,
//!   curve (4) nothing (Vulkan structures hold no curves). Both skips cull everything.
//! - `forced_opacity` opaque (1) / non-opaque (2) are `OpaqueKHR` / `NoOpaqueKHR`; with no forced
//!   opacity, `opacity_cull_mode` opaque (1) / non-opaque (2) are `CullOpaqueKHR` /
//!   `CullNoOpaqueKHR`. Vulkan allows one of the four, so a forced opacity decides first and the
//!   cull then either removes everything (it culls the forced opacity) or nothing.
//! - `accept_any_intersection` is `TerminateOnFirstHitKHR`.
//!
//! Everything culled skips the traversal. The assumed geometry type, curve shapes, and identity
//! transforms are promises about the structure, which change no result, so they are not read.
//!
//! **The ray** is valid when its origin and direction are finite, `min_distance >= 0`, and
//! `min_distance <= max_distance` (ordered: a NaN distance fails). Vulkan leaves any other ray
//! undefined (VUID-RuntimeSpirv-OpRayQueryInitializeKHR-06348 to -06351), so an invalid ray skips
//! the traversal and misses.
//!
//! **Candidates.** With a null intersection function table every triangle candidate (a
//! non-opaque triangle) is committed, and a bounding-box candidate, whose hit only an
//! intersection function computes, is left uncommitted. Through a table argument, Apple's
//! `MTLIntersectionFunctionTable.h` decides: "Ray/triangle intersections are always accepted if an
//! intersection function table is not provided", and with a table, an entry never set ignores the
//! intersection "if a call to the function at the given index would be required". A triangle
//! candidate is therefore committed when the table is unbound (its present word is 0: a nil
//! table is no table) or its entry is the opaque triangle function
//! (`FunctionHandle::RESERVED_WORD`, the table layout `pipeline::table`'s); an entry never set
//! (`FunctionHandle::NULL_WORD`), an entry at or past the table's size (undefined in Metal,
//! which does not check the index), and any other word (no intersection function is linked,
//! `Entry::intersection_candidates`) leave it uncommitted, as they leave every bounding box. The entry's index is the candidate instance's
//! shader-binding-table record offset, which holds Metal's table offset.
//!
//! **Result.** On a hit the fields are the committed intersection's: type (Vulkan's committed
//! type, none 0 and triangle 1 as in Metal), `T`, primitive, geometry, instance index, instance
//! custom index (Metal's user instance id), barycentrics, front face, and the world-to-object and
//! object-to-world columns. A multi-level intersector's instance count is 1 on a hit (a Vulkan
//! top-level structure holds one level of instances), and the hit's instance index and custom index
//! are stored into the first element of its id arrays. On a miss every field is zero and the arrays
//! are left as they are.
//!
//! **Recorded.** The hit distance and barycentrics are the device's arithmetic, and the forced
//! opacity order, the zero miss (and a multi-level miss's unwritten id arrays), the invalid-ray
//! skip, the uncommitted bounding boxes, and object-space facing are conventions no Metal
//! reading has settled yet. Selection records `PrecisionNote::DeviceRayIntersection` for every
//! lowered call, so validation compares its observations byte for byte and explains a difference
//! rather than accepting one.

use crate::air::canon::function_table::{FIRST_ENTRY_WORD, PRESENT_WORD, SIZE_WORD};
use crate::air::intrinsics::{
    AirIntrinsic, Instancing, Intersect, IntersectRole, IntersectTags, ResultField, RqBuiltin, RqOp,
};
use crate::air::ir::{InstId, InstKind, Value};
use crate::lower::access::local;
use crate::lower::arith;
use crate::lower::emit::EmitCx;
use crate::lower::raytracing::{
    structure, table, AccelSource, IntersectPlan, LevelIds, RayTracingStrategy, RqFinishPlan,
    RqInitPlan, TableSource,
};
use crate::memory::views::{self, View};
use crate::pipeline::sym::PushField;
use crate::pipeline::table::FunctionHandle;
use crate::spirv::builder::constructs::{ArmEnd, LoopCtx, LoopSpec};
use crate::spirv::builder::ops::ray::RayInit;
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::BResult;
use crate::spirv::ids::{DemoteTy, TypeId, Value as SValue};
use crate::spirv::ir::{
    BinOp, ConstBits, Constant, ConvOp, GlslOp, MemAccess, RayQueryAtLevelValue, RayQueryValue,
    Type as SType, UnOp,
};

/// `CullBackFacingTrianglesKHR`.
const CULL_BACK: u32 = 0x10;
/// `CullFrontFacingTrianglesKHR`.
const CULL_FRONT: u32 = 0x20;
/// `SkipTrianglesKHR`.
const SKIP_TRIANGLES: u32 = 0x100;
/// `SkipAABBsKHR`.
const SKIP_AABBS: u32 = 0x200;
/// `OpaqueKHR`.
const OPAQUE: u32 = 0x1;
/// `NoOpaqueKHR`.
const NO_OPAQUE: u32 = 0x2;
/// `CullOpaqueKHR`.
const CULL_OPAQUE: u32 = 0x40;
/// `CullNoOpaqueKHR`.
const CULL_NO_OPAQUE: u32 = 0x80;
/// `TerminateOnFirstHitKHR`.
const TERMINATE_ON_FIRST_HIT: u32 = 0x4;

/// Per-query runtime state persisted across AIR blocks via `Function` variables.
#[derive(Clone, Copy)]
pub(crate) struct RayQueryState {
    query: SValue,
    go_var: SValue,
    ccw_var: SValue,
    origin_var: SValue,
    direction_var: SValue,
    tmin_var: SValue,
    tmax_var: SValue,
    motion_time_var: Option<SValue>,
    table: Option<StoredTable>,
}

#[derive(Clone, Copy)]
enum StoredTable {
    Slot(View, SValue),
    Address(SValue),
}

/// Emit strategy `s` of instruction `at` into the open block.
pub fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    at: InstId,
    s: &RayTracingStrategy,
) -> BResult<()> {
    match s {
        RayTracingStrategy::NullTable => {
            if cx.plan.families.raytracing.null_table_values.contains(&at) {
                let zero = u64c(fb, 0)?;
                define(cx, at, zero)?;
            }
            Ok(())
        }
        RayTracingStrategy::PrimitiveData | RayTracingStrategy::UnreadStore => Ok(()),
        RayTracingStrategy::Intersect(p) => intersect(cx, fb, at, p),
        // The binder's count of the bound structure.
        RayTracingStrategy::InstanceCount(slot) => {
            let x = cx.push_field(fb, PushField::InstanceCount(*slot))?;
            define(cx, at, x)
        }
        RayTracingStrategy::Field(member) => {
            let agg = match cx.body.insts.get(at).map(|i| &i.kind) {
                Some(InstKind::ExtractValue { agg, .. }) => *agg,
                _ => return Err(cx.fail("a ray tracing field that is no extractvalue")),
            };
            let record = operand(cx, fb, agg)?;
            let x = fb.composite_extract(record, &[*member])?;
            define(cx, at, x)
        }
        RayTracingStrategy::RqInit(p) => emit_rq_init(cx, fb, at, p),
        RayTracingStrategy::RqStep { init, op } => emit_rq_step(cx, fb, at, *init, *op),
        RayTracingStrategy::RqFinish(p) => emit_rq_finish(cx, fb, at, p),
    }
}

fn define(cx: &mut EmitCx<'_>, at: InstId, x: SValue) -> BResult<()> {
    match cx.plan.values.inst(at) {
        Some(v) => {
            cx.define(v, x);
            Ok(())
        }
        None => Err(cx.fail(format!("{at:?} is out of the value range"))),
    }
}

fn operand(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, v: Value) -> BResult<SValue> {
    match cx.plan.values.id(v) {
        Some(id) => cx.operand(fb, id),
        None => Err(cx.fail("a ray tracing operand out of the value range")),
    }
}

fn u32c(fb: &mut FunctionBuilder<'_>, v: u32) -> BResult<SValue> {
    let c = fb.u32_const(v)?;
    fb.module().const_value(c)
}

fn bool_c(fb: &mut FunctionBuilder<'_>, b: bool) -> BResult<SValue> {
    let ty = fb.module().ty(SType::Bool)?;
    let c = fb.module().constant(Constant::Scalar {
        ty,
        bits: ConstBits(u64::from(b)),
    })?;
    fb.module().const_value(c)
}

fn f32c(fb: &mut FunctionBuilder<'_>, bits: u32) -> BResult<SValue> {
    let ty = fb.module().ty(SType::Float { width: 32 })?;
    let c = fb.module().constant(Constant::Scalar {
        ty,
        bits: ConstBits(u64::from(bits)),
    })?;
    fb.module().const_value(c)
}

fn f32v(fb: &mut FunctionBuilder<'_>, v: f32) -> BResult<SValue> {
    f32c(fb, v.to_bits())
}

fn u64c(fb: &mut FunctionBuilder<'_>, v: u64) -> BResult<SValue> {
    let ty = fb.module().ty(SType::Int {
        width: 64,
        signed: false,
    })?;
    let c = fb.module().constant(Constant::Scalar {
        ty,
        bits: ConstBits(v),
    })?;
    fb.module().const_value(c)
}

fn u32_to_u64(fb: &mut FunctionBuilder<'_>, x: SValue) -> BResult<SValue> {
    let ty = fb.module().ty(SType::Int {
        width: 64,
        signed: false,
    })?;
    fb.convert(ConvOp::UConvert, x, ty)
}

fn bda_load(fb: &mut FunctionBuilder<'_>, addr: SValue, ty: TypeId, align: u32) -> BResult<SValue> {
    let p = fb.device_place_read_only(addr, ty)?;
    fb.load(
        p,
        MemAccess {
            aligned: Some(align),
            ..MemAccess::default()
        },
    )
}

fn local_var_init(fb: &mut FunctionBuilder<'_>, ty: TypeId, init: SValue) -> BResult<SValue> {
    let v = fb.local_var(ty, None)?;
    let p = fb.var_ptr(v)?;
    fb.store(p, init, MemAccess::default())?;
    Ok(p)
}

fn splat3(fb: &mut FunctionBuilder<'_>, s: SValue) -> BResult<SValue> {
    let f32_ = fb.module().ty(SType::Float { width: 32 })?;
    let vec3 = fb.module().ty(SType::Vector { elem: f32_, len: 3 })?;
    fb.composite_construct(vec3, &[s, s, s])
}

fn splat4(fb: &mut FunctionBuilder<'_>, s: SValue) -> BResult<SValue> {
    let f32_ = fb.module().ty(SType::Float { width: 32 })?;
    let vec4 = fb.module().ty(SType::Vector { elem: f32_, len: 4 })?;
    fb.composite_construct(vec4, &[s, s, s, s])
}

fn load_vec3_bda(fb: &mut FunctionBuilder<'_>, base: SValue, byte_off: u64) -> BResult<SValue> {
    let f32_ = fb.module().ty(SType::Float { width: 32 })?;
    let vec3 = fb.module().ty(SType::Vector { elem: f32_, len: 3 })?;
    let a0 = if byte_off == 0 {
        base
    } else {
        let d = u64c(fb, byte_off)?;
        fb.binary(BinOp::IAdd, base, d)?
    };
    let a1 = {
        let d = u64c(fb, 4)?;
        fb.binary(BinOp::IAdd, a0, d)?
    };
    let a2 = {
        let d = u64c(fb, 8)?;
        fb.binary(BinOp::IAdd, a0, d)?
    };
    let x = bda_load(fb, a0, f32_, 4)?;
    let y = bda_load(fb, a1, f32_, 4)?;
    let z = bda_load(fb, a2, f32_, 4)?;
    fb.composite_construct(vec3, &[x, y, z])
}

/// Runtime state carried across `OpRayQueryProceedKHR` when Metal 3.1 curves (`'RTCV'`) or
/// motion blur (`'RTMG'`) sidecar lowering is enabled.
#[derive(Clone, Copy)]
struct SidecarState {
    bda: SValue,
    curve_off: SValue,
    motion_off: SValue,
    tmin: SValue,
    best_t: SValue,
    curve_data: bool,
    curve_param: Option<SValue>,
    curve_hit: Option<SValue>,
    motion_time: Option<SValue>,
    motion_bary: Option<SValue>,
    motion_ff: Option<SValue>,
    motion_hit: Option<SValue>,
}

/// `a == k` for a `u32` value `a`.
fn is(fb: &mut FunctionBuilder<'_>, a: SValue, k: u32) -> BResult<SValue> {
    let k = u32c(fb, k)?;
    fb.binary(BinOp::IEqual, a, k)
}

/// `c ? bits : 0`.
fn bit_if(fb: &mut FunctionBuilder<'_>, c: SValue, bits: u32) -> BResult<SValue> {
    let (on, off) = (u32c(fb, bits)?, u32c(fb, 0)?);
    fb.select(c, on, off)
}

/// The intersector's settings, as lowered values: `u32` enumerations and a `bool`.
struct Settings {
    winding: SValue,
    triangle_cull: SValue,
    geometry_cull: SValue,
    opacity_cull: SValue,
    forced_opacity: SValue,
    accept_any: SValue,
}

/// The ray flags the settings select, and whether they cull every primitive (module docs).
fn flags(fb: &mut FunctionBuilder<'_>, s: &Settings) -> BResult<(SValue, SValue, SValue)> {
    let ccw = is(fb, s.winding, 1)?;
    let metal_front = is(fb, s.triangle_cull, 1)?;
    let metal_back = is(fb, s.triangle_cull, 2)?;
    let vk_front = fb.select(ccw, metal_back, metal_front)?;
    let vk_back = fb.select(ccw, metal_front, metal_back)?;
    let one = u32c(fb, 1)?;
    let two = u32c(fb, 2)?;
    let zero = u32c(fb, 0)?;
    let tri_bit = fb.binary(BinOp::BitwiseAnd, s.geometry_cull, one)?;
    let skip_tri = fb.binary(BinOp::INotEqual, tri_bit, zero)?;
    let box_bit = fb.binary(BinOp::BitwiseAnd, s.geometry_cull, two)?;
    let skip_box = fb.binary(BinOp::INotEqual, box_bit, zero)?;
    // Facing culls are meaningless (and invalid, VUID-RuntimeSpirv-OpRayQueryInitializeKHR-06890)
    // with triangles skipped.
    let front = bit_if(fb, vk_front, CULL_FRONT)?;
    let back = bit_if(fb, vk_back, CULL_BACK)?;
    let facing = fb.binary(BinOp::BitwiseOr, front, back)?;
    let facing = fb.select(skip_tri, zero, facing)?;
    let st = bit_if(fb, skip_tri, SKIP_TRIANGLES)?;
    let sb = bit_if(fb, skip_box, SKIP_AABBS)?;
    let skips = fb.binary(BinOp::BitwiseOr, st, sb)?;
    let forced_opaque = is(fb, s.forced_opacity, 1)?;
    let forced_non_opaque = is(fb, s.forced_opacity, 2)?;
    let cull_opaque = is(fb, s.opacity_cull, 1)?;
    let cull_non_opaque = is(fb, s.opacity_cull, 2)?;
    let co = bit_if(fb, cull_opaque, CULL_OPAQUE)?;
    let cn = bit_if(fb, cull_non_opaque, CULL_NO_OPAQUE)?;
    let culled = fb.binary(BinOp::BitwiseOr, co, cn)?;
    let no = u32c(fb, NO_OPAQUE)?;
    let opacity = fb.select(forced_non_opaque, no, culled)?;
    let op = u32c(fb, OPAQUE)?;
    let opacity = fb.select(forced_opaque, op, opacity)?;
    let term = bit_if(fb, s.accept_any, TERMINATE_ON_FIRST_HIT)?;
    let mut word = facing;
    for part in [skips, opacity, term] {
        word = fb.binary(BinOp::BitwiseOr, word, part)?;
    }
    let all_skipped = fb.binary(BinOp::LogicalAnd, skip_tri, skip_box)?;
    let opaque_culled = fb.binary(BinOp::LogicalAnd, forced_opaque, cull_opaque)?;
    let non_opaque_culled = fb.binary(BinOp::LogicalAnd, forced_non_opaque, cull_non_opaque)?;
    let cull_all = fb.binary(BinOp::LogicalOr, all_skipped, opaque_culled)?;
    let cull_all = fb.binary(BinOp::LogicalOr, cull_all, non_opaque_culled)?;
    Ok((word, cull_all, ccw))
}

/// Whether the ray is one Vulkan defines (module docs).
fn ray_valid(
    fb: &mut FunctionBuilder<'_>,
    origin: SValue,
    direction: SValue,
    tmin: SValue,
    tmax: SValue,
) -> BResult<SValue> {
    let f32_ = fb.module().ty(SType::Float { width: 32 })?;
    let vec3 = fb.module().ty(SType::Vector { elem: f32_, len: 3 })?;
    let inf = fb.module().constant(Constant::Scalar {
        ty: f32_,
        bits: ConstBits(u64::from(f32::INFINITY.to_bits())),
    })?;
    let inf3 = fb.module().constant(Constant::Composite {
        ty: vec3,
        parts: vec![inf; 3].into(),
    })?;
    let inf3 = fb.module().const_value(inf3)?;
    let mut valid = None;
    for v in [origin, direction] {
        let a = fb.glsl(GlslOp::FAbs, &[v])?;
        let lanes = fb.binary(BinOp::FOrdLessThan, a, inf3)?;
        let finite = fb.unary(UnOp::All, lanes)?;
        valid = Some(match valid {
            None => finite,
            Some(p) => fb.binary(BinOp::LogicalAnd, p, finite)?,
        });
    }
    let zero = f32c(fb, 0)?;
    let nonnegative = fb.binary(BinOp::FOrdGreaterThanEqual, tmin, zero)?;
    let ordered = fb.binary(BinOp::FOrdLessThanEqual, tmin, tmax)?;
    let interval = fb.binary(BinOp::LogicalAnd, nonnegative, ordered)?;
    match valid {
        Some(p) => fb.binary(BinOp::LogicalAnd, p, interval),
        None => Ok(interval),
    }
}

/// The operands of one intersect call.
struct Call<'a> {
    i: Intersect,
    args: &'a [Value],
}

impl Call<'_> {
    fn arg(&self, role: IntersectRole) -> Option<Value> {
        self.i.index(role).and_then(|k| self.args.get(k)).copied()
    }
}

#[derive(Clone, Copy)]
enum AccelEmit {
    Value(SValue),
    Bda(SValue),
}

#[derive(Clone, Copy)]
enum BoundTable {
    Slot(View, SValue),
    Address(SValue),
}

struct PreparedRay {
    query: SValue,
    origin: SValue,
    direction: SValue,
    tmin: SValue,
    tmax: SValue,
    cull_mask: SValue,
    flags: SValue,
    ccw: SValue,
    go: SValue,
    accel_src: AccelEmit,
    table: Option<BoundTable>,
    motion_time: Option<SValue>,
}

fn ray_call_args(
    body: &crate::air::ir::Body,
    at: InstId,
) -> Result<(Intersect, &[Value]), &'static str> {
    match body.insts.get(at).map(|i| &i.kind) {
        Some(InstKind::Call(c)) => match &c.callee {
            crate::air::ir::Callee::Air {
                op: AirIntrinsic::Intersect(i) | AirIntrinsic::RayQuery(RqOp::Init(i)),
                ..
            } => Ok((*i, c.args.as_ref())),
            _ => Err("an intersect strategy on another call"),
        },
        _ => Err("an intersect strategy on no call"),
    }
}

fn prepare_ray(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    at: InstId,
    tags: IntersectTags,
    accel: AccelSource,
    tbl: Option<TableSource>,
) -> BResult<PreparedRay> {
    let body = cx.body;
    let (i, args) = match ray_call_args(body, at) {
        Ok(x) => x,
        Err(msg) => return Err(cx.fail(msg)),
    };
    let call = Call { i, args };
    let get = |cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, role| match call.arg(role) {
        Some(v) => operand(cx, fb, v),
        None => Err(cx.fail(format!("an intersect call without its {role:?} operand"))),
    };
    let origin = get(cx, fb, IntersectRole::Origin)?;
    let direction = get(cx, fb, IntersectRole::Direction)?;
    let tmin = get(cx, fb, IntersectRole::MinDistance)?;
    let tmax = get(cx, fb, IntersectRole::MaxDistance)?;
    let cull_mask = match tags.instancing {
        Instancing::None => u32c(fb, 0xFF)?,
        _ => get(cx, fb, IntersectRole::Mask)?,
    };
    let settings = Settings {
        winding: get(cx, fb, IntersectRole::Winding)?,
        triangle_cull: get(cx, fb, IntersectRole::TriangleCull)?,
        geometry_cull: get(cx, fb, IntersectRole::GeometryCull)?,
        opacity_cull: get(cx, fb, IntersectRole::OpacityCull)?,
        forced_opacity: get(cx, fb, IntersectRole::ForcedOpacity)?,
        accept_any: get(cx, fb, IntersectRole::AcceptAny)?,
    };
    let (accel_src, accel_bda) = match accel {
        AccelSource::Slot(slot) => (AccelEmit::Value(structure(cx, fb, slot)?), None),
        AccelSource::Address(vid) => {
            let bda = cx.operand(fb, vid)?;
            (AccelEmit::Bda(bda), Some(bda))
        }
    };
    let table = match tbl {
        Some(TableSource::Slot(slot)) => {
            let (view, base) = table(cx, fb, slot)?;
            Some(BoundTable::Slot(view, base))
        }
        Some(TableSource::Address(vid)) => Some(BoundTable::Address(cx.operand(fb, vid)?)),
        None => None,
    };
    let motion_time = if tags.motion() {
        Some(get(cx, fb, IntersectRole::Time)?)
    } else {
        None
    };
    let (flags, cull_all, ccw) = flags(fb, &settings)?;
    let valid = ray_valid(fb, origin, direction, tmin, tmax)?;
    let traced = fb.unary(UnOp::LogicalNot, cull_all)?;
    let mut go = fb.binary(BinOp::LogicalAnd, valid, traced)?;
    if let Some(bda) = accel_bda {
        let z64 = u64c(fb, 0)?;
        let nonzero = fb.binary(BinOp::INotEqual, bda, z64)?;
        go = fb.binary(BinOp::LogicalAnd, go, nonzero)?;
    }
    let query = fb.ray_query()?;
    Ok(PreparedRay {
        query,
        origin,
        direction,
        tmin,
        tmax,
        cull_mask,
        flags,
        ccw,
        go,
        accel_src,
        table,
        motion_time,
    })
}

fn initialize_ray(fb: &mut FunctionBuilder<'_>, r: &PreparedRay) -> BResult<()> {
    let accel = match r.accel_src {
        AccelEmit::Value(v) => v,
        AccelEmit::Bda(bda) => {
            let as_ty = fb.module().ty(SType::AccelerationStructure)?;
            fb.convert(ConvOp::ConvertUToAccelerationStructure, bda, as_ty)?
        }
    };
    fb.ray_query_initialize(
        r.query,
        RayInit {
            accel,
            flags: r.flags,
            cull_mask: r.cull_mask,
            origin: r.origin,
            tmin: r.tmin,
            direction: r.direction,
            tmax: r.tmax,
        },
    )
}

fn record_fields(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    tags: IntersectTags,
    record: &DemoteTy,
) -> BResult<(TypeId, SValue, Vec<(ResultField, TypeId)>)> {
    let Some(record_ty) = arith::spirv_type(fb.module(), record)? else {
        return Err(cx.fail("an intersect record without a lowered type"));
    };
    let zero = fb.module().constant(Constant::Null { ty: record_ty })?;
    let zero = fb.module().const_value(zero)?;
    let fields: Vec<(ResultField, TypeId)> = {
        let parts: &[DemoteTy] = match record {
            DemoteTy::Composite(parts) => parts,
            _ => return Err(cx.fail("an intersect record that is no composite")),
        };
        let mut out = Vec::with_capacity(parts.len());
        let shape = tags.result();
        for (f, part) in shape
            .fields()
            .filter(|f| *f != ResultField::PrimitiveData)
            .zip(parts.iter())
        {
            let Some(ty) = arith::spirv_type(fb.module(), part)? else {
                return Err(cx.fail("an intersect record member without a type"));
            };
            out.push((f, ty));
        }
        out
    };
    Ok((record_ty, zero, fields))
}

fn store_levels_from_merged(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    query: SValue,
    merged: &[SValue],
    levels: Option<&LevelIds>,
) -> BResult<()> {
    let Some(ids) = levels else {
        return Ok(());
    };
    if ids.mlas {
        let [_, hit, lvl_cnt] = merged else {
            return Err(cx.fail("a multi-level AMDX traversal without its level count"));
        };
        let (hit, lvl_cnt) = (*hit, *lvl_cnt);
        let slots = ids.slots.clone();
        fb.if_(
            cx,
            hit,
            Box::new(move |fb: &mut FunctionBuilder<'_>, cx: &mut EmitCx<'_>| {
                for (k, (inst_store, user_store)) in slots.into_iter().enumerate() {
                    let k_val = u32c(fb, k as u32)?;
                    let in_lvl = fb.binary(BinOp::ULessThan, k_val, lvl_cnt)?;
                    fb.if_(
                        cx,
                        in_lvl,
                        Box::new(move |fb: &mut FunctionBuilder<'_>, cx: &mut EmitCx<'_>| {
                            let id_k = fb.ray_query_get_at_level(
                                query,
                                RayQueryAtLevelValue::InstanceId,
                                true,
                                k_val,
                            )?;
                            let user_k = fb.ray_query_get_at_level(
                                query,
                                RayQueryAtLevelValue::InstanceCustomIndex,
                                true,
                                k_val,
                            )?;
                            local::emit_intrinsic_store(cx, fb, &inst_store, id_k)?;
                            local::emit_intrinsic_store(cx, fb, &user_store, user_k)?;
                            Ok(ArmEnd::FallThrough(Vec::new()))
                        }),
                        None,
                    )?;
                }
                Ok(ArmEnd::FallThrough(Vec::new()))
            }),
            None,
        )?;
        return Ok(());
    }
    let [_, hit, id, user] = merged else {
        return Err(cx.fail("a multi-level traversal without its ids"));
    };
    let (hit, id, user) = (*hit, *id, *user);
    let Some((inst_store, user_store)) = ids.slots.first().cloned() else {
        return Err(cx.fail("a multi-level traversal without its first id slot"));
    };
    fb.if_(
        cx,
        hit,
        Box::new(move |fb: &mut FunctionBuilder<'_>, cx: &mut EmitCx<'_>| {
            local::emit_intrinsic_store(cx, fb, &inst_store, id)?;
            local::emit_intrinsic_store(cx, fb, &user_store, user)?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        }),
        None,
    )?;
    Ok(())
}

fn emit_rq_init(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    at: InstId,
    p: &RqInitPlan,
) -> BResult<()> {
    let ray = prepare_ray(cx, fb, at, p.tags, p.accel, p.table)?;
    let query = ray.query;
    let go = ray.go;
    let flags = ray.flags;
    let cull_mask = ray.cull_mask;
    let origin = ray.origin;
    let direction = ray.direction;
    let tmin = ray.tmin;
    let tmax = ray.tmax;
    let accel_src = ray.accel_src;

    let bool_ty = fb.bool_ty(1)?;
    let f32_ty = fb.f32_ty()?;
    let vec3_ty = fb.vec_of(f32_ty, 3)?;
    let u32_ty = fb.uint_ty(32)?;
    let u64_ty = fb.module().ty(SType::Int {
        width: 64,
        signed: false,
    })?;

    let go_var = local_var_init(fb, bool_ty, go)?;
    let ccw_var = local_var_init(fb, bool_ty, ray.ccw)?;
    let origin_var = local_var_init(fb, vec3_ty, origin)?;
    let direction_var = local_var_init(fb, vec3_ty, direction)?;
    let tmin_var = local_var_init(fb, f32_ty, tmin)?;
    let tmax_var = local_var_init(fb, f32_ty, tmax)?;
    let motion_time_var = match ray.motion_time {
        Some(t) => Some(local_var_init(fb, f32_ty, t)?),
        None => None,
    };
    let table = match ray.table {
        Some(BoundTable::Slot(view, base)) => {
            Some(StoredTable::Slot(view, local_var_init(fb, u32_ty, base)?))
        }
        Some(BoundTable::Address(bda)) => {
            Some(StoredTable::Address(local_var_init(fb, u64_ty, bda)?))
        }
        None => None,
    };

    let init_ray = PreparedRay {
        query,
        origin,
        direction,
        tmin,
        tmax,
        cull_mask,
        flags,
        ccw: ray.ccw,
        go,
        accel_src,
        table: None,
        motion_time: None,
    };
    fb.if_(
        &mut (),
        go,
        Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
            initialize_ray(fb, &init_ray)?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        }),
        None,
    )?;

    cx.ray_queries.insert(
        at,
        RayQueryState {
            query,
            go_var,
            ccw_var,
            origin_var,
            direction_var,
            tmin_var,
            tmax_var,
            motion_time_var,
            table,
        },
    );
    let one = u32c(fb, 1)?;
    let zero = u32c(fb, 0)?;
    let tok = fb.select(go, one, zero)?;
    define(cx, at, tok)
}

fn emit_rq_step(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    at: InstId,
    init: InstId,
    op: RqOp,
) -> BResult<()> {
    let Some(st) = cx.ray_queries.get(&init).copied() else {
        return Err(cx.fail("ray query step references an unknown init instruction"));
    };
    let query = st.query;
    let args: &[Value] = match cx.body.insts.get(at).map(|i| &i.kind) {
        Some(InstKind::Call(c)) => c.args.as_ref(),
        _ => &[],
    };
    match op {
        RqOp::Proceed => {
            let v = fb.ray_query_proceed(query)?;
            define(cx, at, v)
        }
        RqOp::CandidateType => {
            let v = fb.ray_query_get(query, RayQueryValue::Type, false)?;
            define(cx, at, v)
        }
        RqOp::IftWord => {
            let w = match st.table {
                None => u32c(fb, FunctionHandle::RESERVED_WORD)?,
                Some(t) => {
                    let index = fb.ray_query_get(
                        query,
                        RayQueryValue::InstanceShaderBindingTableRecordOffset,
                        false,
                    )?;
                    let (entry, unbound) = match t {
                        StoredTable::Slot(view, base_var) => {
                            let base = fb.load(base_var, MemAccess::default())?;
                            ift_word_slot(fb, (view, base), index)?
                        }
                        StoredTable::Address(bda_var) => {
                            let bda = fb.load(bda_var, MemAccess::default())?;
                            ift_word_bda(fb, bda, index)?
                        }
                    };
                    let def_tri = u32c(fb, FunctionHandle::RESERVED_WORD)?;
                    fb.select(unbound, def_tri, entry)?
                }
            };
            define(cx, at, w)
        }
        RqOp::Confirm => fb.ray_query_confirm(query),
        RqOp::Generate => {
            let hit_v = *args
                .get(1)
                .ok_or_else(|| cx.fail("RqOp::Generate without hit distance argument"))?;
            let hit_t = operand(cx, fb, hit_v)?;
            fb.ray_query_generate(query, hit_t)
        }
        RqOp::Builtin(b) => {
            let val = match b {
                RqBuiltin::PrimitiveId => {
                    fb.ray_query_get(query, RayQueryValue::PrimitiveIndex, false)?
                }
                RqBuiltin::GeometryId => {
                    fb.ray_query_get(query, RayQueryValue::GeometryIndex, false)?
                }
                RqBuiltin::InstanceId => {
                    fb.ray_query_get(query, RayQueryValue::InstanceId, false)?
                }
                RqBuiltin::UserInstanceId => {
                    fb.ray_query_get(query, RayQueryValue::InstanceCustomIndex, false)?
                }
                RqBuiltin::Distance => fb.ray_query_get(query, RayQueryValue::T, false)?,
                RqBuiltin::Origin => {
                    fb.ray_query_get(query, RayQueryValue::ObjectRayOrigin, false)?
                }
                RqBuiltin::Direction => {
                    fb.ray_query_get(query, RayQueryValue::ObjectRayDirection, false)?
                }
                RqBuiltin::MinDistance => fb.load(st.tmin_var, MemAccess::default())?,
                RqBuiltin::MaxDistance => {
                    let ct = fb.ray_query_get(query, RayQueryValue::Type, true)?;
                    let zero = u32c(fb, 0)?;
                    let hit = fb.binary(BinOp::INotEqual, ct, zero)?;
                    let com_t = fb.ray_query_get(query, RayQueryValue::T, true)?;
                    let tmax = fb.load(st.tmax_var, MemAccess::default())?;
                    fb.select(hit, com_t, tmax)?
                }
                RqBuiltin::BarycentricCoord => {
                    fb.ray_query_get(query, RayQueryValue::Barycentrics, false)?
                }
                RqBuiltin::FrontFacing => {
                    let hw = fb.ray_query_get(query, RayQueryValue::FrontFace, false)?;
                    let ccw = fb.load(st.ccw_var, MemAccess::default())?;
                    fb.binary(BinOp::LogicalNotEqual, hw, ccw)?
                }
                RqBuiltin::CurveParameter => f32v(fb, 0.0)?,
                RqBuiltin::Time => match st.motion_time_var {
                    Some(v) => fb.load(v, MemAccess::default())?,
                    None => f32v(fb, 0.0)?,
                },
                RqBuiltin::WorldSpaceOrigin => fb.load(st.origin_var, MemAccess::default())?,
                RqBuiltin::WorldSpaceDirection => {
                    fb.load(st.direction_var, MemAccess::default())?
                }
                RqBuiltin::ObjectToWorldCol(col) => {
                    let m = fb.ray_query_get(query, RayQueryValue::ObjectToWorld, false)?;
                    fb.composite_extract(m, &[u32::from(col)])?
                }
                RqBuiltin::WorldToObjectCol(col) => {
                    let m = fb.ray_query_get(query, RayQueryValue::WorldToObject, false)?;
                    fb.composite_extract(m, &[u32::from(col)])?
                }
            };
            define(cx, at, val)
        }
        RqOp::Init(_) | RqOp::Finish(_) => {
            Err(cx.fail("unexpected Init/Finish routed to emit_rq_step"))
        }
    }
}

fn emit_rq_finish(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    at: InstId,
    p: &RqFinishPlan,
) -> BResult<()> {
    let Some(st) = cx.ray_queries.get(&p.init).copied() else {
        return Err(cx.fail("RqOp::Finish references an unknown init instruction"));
    };
    let query = st.query;
    let go = fb.load(st.go_var, MemAccess::default())?;
    let ccw = fb.load(st.ccw_var, MemAccess::default())?;
    let (record_ty, zero, fields) = record_fields(cx, fb, p.tags, &p.record)?;
    let levels = p.levels.is_some();
    let mlas = p.levels.as_deref().is_some_and(|l| l.mlas);
    let (no, nought) = (bool_c(fb, false)?, u32c(fb, 0)?);
    let mut fault = None;
    let merged = fb.if_(
        &mut fault,
        go,
        Box::new(
            move |fb: &mut FunctionBuilder<'_>, fault: &mut Option<ResultField>| {
                let (record, hit) =
                    committed(fb, query, &fields, ccw, record_ty, mlas, None, fault)?;
                let mut out = vec![record];
                if levels {
                    if mlas {
                        let lvl_cnt =
                            fb.ray_query_get(query, RayQueryValue::InstanceLevelAmdx, true)?;
                        out.extend([hit, lvl_cnt]);
                    } else {
                        let id = fb.ray_query_get(query, RayQueryValue::InstanceId, true)?;
                        let user =
                            fb.ray_query_get(query, RayQueryValue::InstanceCustomIndex, true)?;
                        out.extend([hit, id, user]);
                    }
                }
                Ok(ArmEnd::FallThrough(out))
            },
        ),
        Some(Box::new(
            move |_: &mut FunctionBuilder<'_>, _: &mut Option<ResultField>| {
                let mut out = vec![zero];
                if levels {
                    if mlas {
                        out.extend([no, nought]);
                    } else {
                        out.extend([no, nought, nought]);
                    }
                }
                Ok(ArmEnd::FallThrough(out))
            },
        )),
    )?;
    if let Some(f) = fault {
        return Err(cx.fail(format!(
            "an intersect record field {f:?} this family refuses"
        )));
    }
    match merged.0.first() {
        Some(x) => define(cx, at, *x)?,
        None => return Err(cx.fail("an RqOp::Finish without a result")),
    }
    store_levels_from_merged(cx, fb, query, &merged.0, p.levels.as_deref())
}

fn intersect(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    at: InstId,
    p: &IntersectPlan,
) -> BResult<()> {
    let ray = prepare_ray(cx, fb, at, p.tags, p.accel, p.table)?;
    let query = ray.query;
    let sidecar_desc = match p.sidecar {
        Some(slot) => Some(cx.push_field(fb, PushField::RtSidecarAddress(slot))?),
        None => None,
    };
    let sidecar = if let Some(desc) = sidecar_desc {
        let lo = fb.composite_extract(desc, &[0, 0])?;
        let hi = fb.composite_extract(desc, &[0, 1])?;
        let c_off = fb.composite_extract(desc, &[0, 2])?;
        let m_off = fb.composite_extract(desc, &[0, 3])?;
        let lo64 = u32_to_u64(fb, lo)?;
        let hi64 = u32_to_u64(fb, hi)?;
        let sh32 = u64c(fb, 32)?;
        let hi_sh = fb.binary(BinOp::ShiftLeftLogical, hi64, sh32)?;
        let bda = fb.binary(BinOp::BitwiseOr, lo64, hi_sh)?;
        let curve_off = u32_to_u64(fb, c_off)?;
        let motion_off = u32_to_u64(fb, m_off)?;
        let f32_ = fb.module().ty(SType::Float { width: 32 })?;
        let bool_ = fb.module().ty(SType::Bool)?;
        let vec2 = fb.module().ty(SType::Vector { elem: f32_, len: 2 })?;
        let fzero = f32v(fb, 0.0)?;
        let bfalse = bool_c(fb, false)?;
        let btrue = bool_c(fb, true)?;
        let best_t = local_var_init(fb, f32_, ray.tmax)?;
        let (curve_param, curve_hit) = if p.tags.curve_data {
            (
                Some(local_var_init(fb, f32_, fzero)?),
                Some(local_var_init(fb, bool_, bfalse)?),
            )
        } else {
            (None, None)
        };
        let (motion_bary, motion_ff, motion_hit) = if p.tags.motion() {
            let z2 = fb.composite_construct(vec2, &[fzero, fzero])?;
            (
                Some(local_var_init(fb, vec2, z2)?),
                Some(local_var_init(fb, bool_, btrue)?),
                Some(local_var_init(fb, bool_, bfalse)?),
            )
        } else {
            (None, None, None)
        };
        Some(SidecarState {
            bda,
            curve_off,
            motion_off,
            tmin: ray.tmin,
            best_t,
            curve_data: p.tags.curve_data,
            curve_param,
            curve_hit,
            motion_time: ray.motion_time,
            motion_bary,
            motion_ff,
            motion_hit,
        })
    } else {
        None
    };
    let rt_ift = p.rt_ift;
    let (record_ty, zero, fields) = record_fields(cx, fb, p.tags, &p.record)?;
    let levels = p.levels.is_some();
    let mlas = p.levels.as_deref().is_some_and(|l| l.mlas);
    let (no, nought) = (bool_c(fb, false)?, u32c(fb, 0)?);
    let mut fault = None;
    let go = ray.go;
    let ccw = ray.ccw;
    let table = ray.table;
    let merged = fb.if_(
        &mut fault,
        go,
        Box::new(
            move |fb: &mut FunctionBuilder<'_>, fault: &mut Option<ResultField>| {
                initialize_ray(fb, &ray)?;
                traverse(fb, query, table, rt_ift, sidecar)?;
                let (record, hit) =
                    committed(fb, query, &fields, ccw, record_ty, mlas, sidecar, fault)?;
                let mut out = vec![record];
                if levels {
                    if mlas {
                        let lvl_cnt =
                            fb.ray_query_get(query, RayQueryValue::InstanceLevelAmdx, true)?;
                        out.extend([hit, lvl_cnt]);
                    } else {
                        let id = fb.ray_query_get(query, RayQueryValue::InstanceId, true)?;
                        let user =
                            fb.ray_query_get(query, RayQueryValue::InstanceCustomIndex, true)?;
                        out.extend([hit, id, user]);
                    }
                }
                Ok(ArmEnd::FallThrough(out))
            },
        ),
        Some(Box::new(
            move |_: &mut FunctionBuilder<'_>, _: &mut Option<ResultField>| {
                let mut out = vec![zero];
                if levels {
                    if mlas {
                        out.extend([no, nought]);
                    } else {
                        out.extend([no, nought, nought]);
                    }
                }
                Ok(ArmEnd::FallThrough(out))
            },
        )),
    )?;
    if let Some(f) = fault {
        return Err(cx.fail(format!(
            "an intersect record field {f:?} this family refuses"
        )));
    }
    match merged.0.first() {
        Some(x) => define(cx, at, *x)?,
        None => return Err(cx.fail("an intersect traversal without a result")),
    }
    store_levels_from_merged(cx, fb, query, &merged.0, p.levels.as_deref())
}

/// Word `word` of `view`, or 0 at or past its bound range `len` (in words).
fn contained_word(
    fb: &mut FunctionBuilder<'_>,
    view: View,
    len: SValue,
    word: SValue,
) -> BResult<SValue> {
    let inb = fb.binary(BinOp::ULessThan, word, len)?;
    let zero = u32c(fb, 0)?;
    let at = fb.select(inb, word, zero)?;
    let w = views::read_word(fb, view, at)?;
    fb.select(inb, w, zero)
}

/// Whether the intersection function table accepts the query's candidate triangle at its
/// shader-binding-table record offset.
fn table_accepts(
    fb: &mut FunctionBuilder<'_>,
    query: SValue,
    table: BoundTable,
    rt_ift: bool,
) -> BResult<SValue> {
    let index = fb.ray_query_get(
        query,
        RayQueryValue::InstanceShaderBindingTableRecordOffset,
        false,
    )?;
    match table {
        BoundTable::Slot(view, base) => entry_accepts(fb, (view, base), index, rt_ift),
        BoundTable::Address(bda) => bda_entry_accepts(fb, bda, index, rt_ift),
    }
}

/// Read `(entry_word, unbound)` from an intersection function table at 64-bit device address `bda`.
fn ift_word_bda(
    fb: &mut FunctionBuilder<'_>,
    bda: SValue,
    index: SValue,
) -> BResult<(SValue, SValue)> {
    let z64 = u64c(fb, 0)?;
    let non_null = fb.binary(BinOp::INotEqual, bda, z64)?;
    let pair = fb.if_(
        &mut (),
        non_null,
        Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
            let u32_ = fb.uint_ty(32)?;
            let present = bda_load(fb, bda, u32_, 4)?;
            let unbound = is(fb, present, FunctionHandle::NULL_WORD)?;
            let c4 = u64c(fb, 4)?;
            let size_addr = fb.binary(BinOp::IAdd, bda, c4)?;
            let size = bda_load(fb, size_addr, u32_, 4)?;
            let in_table = fb.binary(BinOp::ULessThan, index, size)?;
            let not_unbound = fb.unary(UnOp::LogicalNot, unbound)?;
            let read_entry = fb.binary(BinOp::LogicalAnd, not_unbound, in_table)?;
            let entry = fb.if_(
                &mut (),
                read_entry,
                Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                    let c2 = u64c(fb, 2)?;
                    let c4 = u64c(fb, 4)?;
                    let idx64 = u32_to_u64(fb, index)?;
                    let word_idx = fb.binary(BinOp::IAdd, c2, idx64)?;
                    let byte_off = fb.binary(BinOp::IMul, word_idx, c4)?;
                    let addr = fb.binary(BinOp::IAdd, bda, byte_off)?;
                    Ok(ArmEnd::FallThrough(vec![bda_load(fb, addr, u32_, 4)?]))
                }),
                Some(Box::new(|fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                    Ok(ArmEnd::FallThrough(vec![u32c(
                        fb,
                        FunctionHandle::NULL_WORD,
                    )?]))
                })),
            )?;
            let null = u32c(fb, FunctionHandle::NULL_WORD)?;
            let word = entry.0.first().copied().unwrap_or(null);
            Ok(ArmEnd::FallThrough(vec![word, unbound]))
        }),
        Some(Box::new(|fb: &mut FunctionBuilder<'_>, _: &mut ()| {
            Ok(ArmEnd::FallThrough(vec![
                u32c(fb, FunctionHandle::NULL_WORD)?,
                bool_c(fb, true)?,
            ]))
        })),
    )?;
    let null = u32c(fb, FunctionHandle::NULL_WORD)?;
    let t_true = bool_c(fb, true)?;
    let w = pair.0.first().copied().unwrap_or(null);
    let u = pair.0.get(1).copied().unwrap_or(t_true);
    Ok((w, u))
}

/// Read `(entry_word, unbound)` from an intersection function table buffer view (`view`, starting at `base`).
fn ift_word_slot(
    fb: &mut FunctionBuilder<'_>,
    (view, base): (View, SValue),
    index: SValue,
) -> BResult<(SValue, SValue)> {
    let global = fb.module().global_value(view.global)?;
    let len = fb.array_length(global, 0)?;
    let at_present = word_after(fb, base, PRESENT_WORD)?;
    let present = contained_word(fb, view, len, at_present)?;
    let at_size = word_after(fb, base, SIZE_WORD)?;
    let size = contained_word(fb, view, len, at_size)?;
    let in_table = fb.binary(BinOp::ULessThan, index, size)?;
    // Below the range too, so `first + index` cannot wrap back into it.
    let in_range = fb.binary(BinOp::ULessThan, index, len)?;
    let in_table = fb.binary(BinOp::LogicalAnd, in_table, in_range)?;
    let first = word_after(fb, base, FIRST_ENTRY_WORD)?;
    let at_entry = fb.binary(BinOp::IAdd, first, index)?;
    let entry = contained_word(fb, view, len, at_entry)?;
    let null = u32c(fb, FunctionHandle::NULL_WORD)?;
    let entry = fb.select(in_table, entry, null)?;
    let unbound = is(fb, present, FunctionHandle::NULL_WORD)?;
    Ok((entry, unbound))
}

fn accept_entry_word(
    fb: &mut FunctionBuilder<'_>,
    entry: SValue,
    unbound: SValue,
    rt_ift: bool,
) -> BResult<SValue> {
    let accepted = if rt_ift {
        let null = u32c(fb, FunctionHandle::NULL_WORD)?;
        fb.binary(BinOp::INotEqual, entry, null)?
    } else {
        is(fb, entry, FunctionHandle::RESERVED_WORD)?
    };
    fb.binary(BinOp::LogicalOr, unbound, accepted)
}

/// Whether the table at 64-bit device address `bda` (words `[present, size, entry_0, ...]`) accepts
/// a candidate triangle at entry `index`; a null device address is treated as an unbound table.
fn bda_entry_accepts(
    fb: &mut FunctionBuilder<'_>,
    bda: SValue,
    index: SValue,
    rt_ift: bool,
) -> BResult<SValue> {
    let (entry, unbound) = ift_word_bda(fb, bda, index)?;
    accept_entry_word(fb, entry, unbound, rt_ift)
}

/// Whether the table (`view`, its words starting at word `base`, laid out as `pipeline::table`
/// says) accepts a candidate triangle at entry `index`.
fn entry_accepts(
    fb: &mut FunctionBuilder<'_>,
    slot: (View, SValue),
    index: SValue,
    rt_ift: bool,
) -> BResult<SValue> {
    let (entry, unbound) = ift_word_slot(fb, slot, index)?;
    accept_entry_word(fb, entry, unbound, rt_ift)
}

/// Word `base + word`.
fn word_after(fb: &mut FunctionBuilder<'_>, base: SValue, word: u32) -> BResult<SValue> {
    let word = u32c(fb, word)?;
    fb.binary(BinOp::IAdd, base, word)
}

/// Evaluate an AABB candidate against Garnet's `'RTCV'` cubic-Bezier curve sidecar
/// (`garnet_rt_curves.h`: 48B `rdna4rt_curve_meta_hdr_t` + 80B `rdna4rt_curve_seg_gpu_t`).
fn emit_curve_aabb_candidate(
    fb: &mut FunctionBuilder<'_>,
    query: SValue,
    sc: SidecarState,
) -> BResult<()> {
    let (Some(curve_param), Some(curve_hit)) = (sc.curve_param, sc.curve_hit) else {
        return Ok(());
    };
    let u32_ = fb.uint_ty(32)?;
    let u64_ = fb.module().ty(SType::Int {
        width: 64,
        signed: false,
    })?;
    let f32_ = fb.module().ty(SType::Float { width: 32 })?;
    let vec3 = fb.module().ty(SType::Vector { elem: f32_, len: 3 })?;
    let vec4 = fb.module().ty(SType::Vector { elem: f32_, len: 4 })?;

    let geom_id = fb.ray_query_get(query, RayQueryValue::GeometryIndex, false)?;
    let prim_id = fb.ray_query_get(query, RayQueryValue::PrimitiveIndex, false)?;
    let g64 = u32_to_u64(fb, geom_id)?;
    let hdr_stride = u64c(fb, 48)?;
    let hdr_off = fb.binary(BinOp::IMul, g64, hdr_stride)?;
    let hdr_base = fb.binary(BinOp::IAdd, sc.bda, sc.curve_off)?;
    let hdr_addr = fb.binary(BinOp::IAdd, hdr_base, hdr_off)?;
    let magic = bda_load(fb, hdr_addr, u32_, 4)?;
    let off32 = u64c(fb, 32)?;
    let seg_off_addr = fb.binary(BinOp::IAdd, hdr_addr, off32)?;
    let seg_table_off = bda_load(fb, seg_off_addr, u64_, 8)?;
    let magic_ok = is(fb, magic, 0x5254_4356)?; // 'RTCV'
    let z64 = u64c(fb, 0)?;
    let seg_ok = fb.binary(BinOp::INotEqual, seg_table_off, z64)?;
    let ok = fb.binary(BinOp::LogicalAnd, magic_ok, seg_ok)?;

    fb.if_(
        &mut (),
        ok,
        Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
            let p64 = u32_to_u64(fb, prim_id)?;
            let seg_stride = u64c(fb, 80)?;
            let seg_disp = fb.binary(BinOp::IMul, p64, seg_stride)?;
            let seg_base = fb.binary(BinOp::IAdd, sc.bda, seg_table_off)?;
            let seg_addr = fb.binary(BinOp::IAdd, seg_base, seg_disp)?;

            let c16 = u64c(fb, 16)?;
            let c32 = u64c(fb, 32)?;
            let c48 = u64c(fb, 48)?;
            let c64 = u64c(fb, 64)?;
            let c68 = u64c(fb, 68)?;
            let b0 = bda_load(fb, seg_addr, vec4, 16)?;
            let a1 = fb.binary(BinOp::IAdd, seg_addr, c16)?;
            let b1 = bda_load(fb, a1, vec4, 16)?;
            let a2 = fb.binary(BinOp::IAdd, seg_addr, c32)?;
            let b2 = bda_load(fb, a2, vec4, 16)?;
            let a3 = fb.binary(BinOp::IAdd, seg_addr, c48)?;
            let b3 = bda_load(fb, a3, vec4, 16)?;
            let at0 = fb.binary(BinOp::IAdd, seg_addr, c64)?;
            let t0 = bda_load(fb, at0, f32_, 4)?;
            let at1 = fb.binary(BinOp::IAdd, seg_addr, c68)?;
            let t1 = bda_load(fb, at1, f32_, 4)?;

            let ro = fb.ray_query_get(query, RayQueryValue::ObjectRayOrigin, false)?;
            let rd = fb.ray_query_get(query, RayQueryValue::ObjectRayDirection, false)?;
            let rd_len2 = fb.binary(BinOp::Dot, rd, rd)?;
            let eps = f32v(fb, 1e-12)?;
            let rd_ok = fb.binary(BinOp::FOrdGreaterThan, rd_len2, eps)?;
            fb.if_(
                &mut (),
                rd_ok,
                Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                    let zero_u = u32c(fb, 0)?;
                    let step_var = local_var_init(fb, u32_, zero_u)?;
                    let nsteps = u32c(fb, 8)?;
                    let one_u = u32c(fb, 1)?;
                    let one_f = f32v(fb, 1.0)?;
                    let three_f = f32v(fb, 3.0)?;
                    let half_f = f32v(fb, 0.5)?;
                    let inv_n = f32v(fb, 0.125)?;
                    let zero_f = f32v(fb, 0.0)?;
                    let t_span = fb.binary(BinOp::FSub, t1, t0)?;

                    fb.loop_(
                        &mut (),
                        LoopSpec::default(),
                        Box::new(
                            move |fb: &mut FunctionBuilder<'_>, ctx: &mut (), lc: &LoopCtx| {
                                let i = fb.load(step_var, MemAccess::default())?;
                                let done = fb.binary(BinOp::UGreaterThanEqual, i, nsteps)?;
                                fb.if_(
                                    ctx,
                                    done,
                                    Box::new(|fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                                        lc.break_(fb)?;
                                        Ok(ArmEnd::Exits)
                                    }),
                                    None,
                                )?;
                                let next_i = fb.binary(BinOp::IAdd, i, one_u)?;
                                fb.store(step_var, next_i, MemAccess::default())?;

                                let fi = fb.convert(ConvOp::ConvertUToF, i, f32_)?;
                                let u_num = fb.binary(BinOp::FAdd, fi, half_f)?;
                                let u = fb.binary(BinOp::FMul, u_num, inv_n)?;
                                let om = fb.binary(BinOp::FSub, one_f, u)?;
                                let om2 = fb.binary(BinOp::FMul, om, om)?;
                                let om3 = fb.binary(BinOp::FMul, om2, om)?;
                                let u2 = fb.binary(BinOp::FMul, u, u)?;
                                let u3 = fb.binary(BinOp::FMul, u2, u)?;
                                let w1_t = fb.binary(BinOp::FMul, three_f, om2)?;
                                let w1 = fb.binary(BinOp::FMul, w1_t, u)?;
                                let w2_t = fb.binary(BinOp::FMul, three_f, om)?;
                                let w2 = fb.binary(BinOp::FMul, w2_t, u2)?;

                                let s0 = splat4(fb, om3)?;
                                let s1 = splat4(fb, w1)?;
                                let s2 = splat4(fb, w2)?;
                                let s3 = splat4(fb, u3)?;
                                let p0 = fb.binary(BinOp::FMul, b0, s0)?;
                                let p1 = fb.binary(BinOp::FMul, b1, s1)?;
                                let p2 = fb.binary(BinOp::FMul, b2, s2)?;
                                let p3 = fb.binary(BinOp::FMul, b3, s3)?;
                                let p01 = fb.binary(BinOp::FAdd, p0, p1)?;
                                let p23 = fb.binary(BinOp::FAdd, p2, p3)?;
                                let pt = fb.binary(BinOp::FAdd, p01, p23)?;

                                let px = fb.composite_extract(pt, &[0])?;
                                let py = fb.composite_extract(pt, &[1])?;
                                let pz = fb.composite_extract(pt, &[2])?;
                                let pr = fb.composite_extract(pt, &[3])?;
                                let p3v = fb.composite_construct(vec3, &[px, py, pz])?;

                                let rel = fb.binary(BinOp::FSub, p3v, ro)?;
                                let proj = fb.binary(BinOp::Dot, rel, rd)?;
                                let tau = fb.binary(BinOp::FDiv, proj, rd_len2)?;
                                let tau3 = splat3(fb, tau)?;
                                let step_v = fb.binary(BinOp::FMul, rd, tau3)?;
                                let closest = fb.binary(BinOp::FAdd, ro, step_v)?;
                                let diff = fb.binary(BinOp::FSub, closest, p3v)?;
                                let dist2 = fb.binary(BinOp::Dot, diff, diff)?;
                                let r2 = fb.binary(BinOp::FMul, pr, pr)?;
                                let inside = fb.binary(BinOp::FOrdLessThanEqual, dist2, r2)?;

                                fb.if_(
                                    ctx,
                                    inside,
                                    Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                                        let rem = fb.binary(BinOp::FSub, r2, dist2)?;
                                        let rem = fb.glsl(GlslOp::FMax, &[rem, zero_f])?;
                                        let dt2 = fb.binary(BinOp::FDiv, rem, rd_len2)?;
                                        let dt = fb.glsl(GlslOp::Sqrt, &[dt2])?;
                                        let t_near = fb.binary(BinOp::FSub, tau, dt)?;
                                        let t_far = fb.binary(BinOp::FAdd, tau, dt)?;
                                        let use_far =
                                            fb.binary(BinOp::FOrdLessThan, t_near, sc.tmin)?;
                                        let t_hit = fb.select(use_far, t_far, t_near)?;
                                        let cur_best = fb.load(sc.best_t, MemAccess::default())?;
                                        let ge_min =
                                            fb.binary(BinOp::FOrdGreaterThanEqual, t_hit, sc.tmin)?;
                                        let le_max =
                                            fb.binary(BinOp::FOrdLessThan, t_hit, cur_best)?;
                                        let hit_ok =
                                            fb.binary(BinOp::LogicalAnd, ge_min, le_max)?;
                                        fb.if_(
                                            &mut (),
                                            hit_ok,
                                            Box::new(
                                                move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                                                    fb.store(
                                                        sc.best_t,
                                                        t_hit,
                                                        MemAccess::default(),
                                                    )?;
                                                    let du = fb.binary(BinOp::FMul, t_span, u)?;
                                                    let u_glob = fb.binary(BinOp::FAdd, t0, du)?;
                                                    fb.store(
                                                        curve_param,
                                                        u_glob,
                                                        MemAccess::default(),
                                                    )?;
                                                    let yes = bool_c(fb, true)?;
                                                    fb.store(curve_hit, yes, MemAccess::default())?;
                                                    fb.ray_query_generate(query, t_hit)?;
                                                    Ok(ArmEnd::FallThrough(Vec::new()))
                                                },
                                            ),
                                            None,
                                        )?;
                                        Ok(ArmEnd::FallThrough(Vec::new()))
                                    }),
                                    None,
                                )?;
                                Ok(())
                            },
                        ),
                    )?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                }),
                None,
            )?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        }),
        None,
    )?;
    Ok(())
}

/// Evaluate an AABB candidate against Garnet's `'RTMG'` motion-blur sidecar
/// (`garnet_rt_motion.h`: 48B `rdna4rt_motion_geom_hdr_t` + 36B keyframe triangles).
fn emit_motion_aabb_candidate(
    fb: &mut FunctionBuilder<'_>,
    query: SValue,
    sc: SidecarState,
) -> BResult<()> {
    let (Some(eval_time), Some(motion_bary), Some(motion_ff), Some(motion_hit)) =
        (sc.motion_time, sc.motion_bary, sc.motion_ff, sc.motion_hit)
    else {
        return Ok(());
    };
    let u32_ = fb.uint_ty(32)?;
    let u64_ = fb.module().ty(SType::Int {
        width: 64,
        signed: false,
    })?;
    let f32_ = fb.module().ty(SType::Float { width: 32 })?;
    let vec2 = fb.module().ty(SType::Vector { elem: f32_, len: 2 })?;

    let geom_id = fb.ray_query_get(query, RayQueryValue::GeometryIndex, false)?;
    let prim_id = fb.ray_query_get(query, RayQueryValue::PrimitiveIndex, false)?;
    let g64 = u32_to_u64(fb, geom_id)?;
    let hdr_stride = u64c(fb, 48)?;
    let hdr_off = fb.binary(BinOp::IMul, g64, hdr_stride)?;
    let hdr_base = fb.binary(BinOp::IAdd, sc.bda, sc.motion_off)?;
    let hdr_addr = fb.binary(BinOp::IAdd, hdr_base, hdr_off)?;

    let magic = bda_load(fb, hdr_addr, u32_, 4)?;
    let o4 = u64c(fb, 4)?;
    let o8 = u64c(fb, 8)?;
    let o12 = u64c(fb, 12)?;
    let o16 = u64c(fb, 16)?;
    let o20 = u64c(fb, 20)?;
    let o24 = u64c(fb, 24)?;
    let o28 = u64c(fb, 28)?;
    let o32 = u64c(fb, 32)?;
    let o40 = u64c(fb, 40)?;
    let a4 = fb.binary(BinOp::IAdd, hdr_addr, o4)?;
    let geom_kind = bda_load(fb, a4, u32_, 4)?;
    let a8 = fb.binary(BinOp::IAdd, hdr_addr, o8)?;
    let nkf = bda_load(fb, a8, u32_, 4)?;
    let a12 = fb.binary(BinOp::IAdd, hdr_addr, o12)?;
    let prim_count = bda_load(fb, a12, u32_, 4)?;
    let a16 = fb.binary(BinOp::IAdd, hdr_addr, o16)?;
    let start_border = bda_load(fb, a16, u32_, 4)?;
    let a20 = fb.binary(BinOp::IAdd, hdr_addr, o20)?;
    let end_border = bda_load(fb, a20, u32_, 4)?;
    let a24 = fb.binary(BinOp::IAdd, hdr_addr, o24)?;
    let start_time = bda_load(fb, a24, f32_, 4)?;
    let a28 = fb.binary(BinOp::IAdd, hdr_addr, o28)?;
    let end_time = bda_load(fb, a28, f32_, 4)?;
    let a32 = fb.binary(BinOp::IAdd, hdr_addr, o32)?;
    let data_off = bda_load(fb, a32, u64_, 8)?;
    let a40 = fb.binary(BinOp::IAdd, hdr_addr, o40)?;
    let prim_stride = bda_load(fb, a40, u32_, 4)?;

    let magic_ok = is(fb, magic, 0x5254_4D47)?; // 'RTMG'
    let is_tri = is(fb, geom_kind, 0)?;
    let two_u = u32c(fb, 2)?;
    let zero_u64 = u64c(fb, 0)?;
    let kf_ok = fb.binary(BinOp::UGreaterThanEqual, nkf, two_u)?;
    let pid_ok = fb.binary(BinOp::ULessThan, prim_id, prim_count)?;
    let data_ok = fb.binary(BinOp::INotEqual, data_off, zero_u64)?;
    let o0 = fb.binary(BinOp::LogicalAnd, magic_ok, is_tri)?;
    let o1 = fb.binary(BinOp::LogicalAnd, kf_ok, pid_ok)?;
    let o2 = fb.binary(BinOp::LogicalAnd, o0, o1)?;
    let hdr_ok = fb.binary(BinOp::LogicalAnd, o2, data_ok)?;

    fb.if_(
        &mut (),
        hdr_ok,
        Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
            let lt_start = fb.binary(BinOp::FOrdLessThan, eval_time, start_time)?;
            let gt_end = fb.binary(BinOp::FOrdGreaterThan, eval_time, end_time)?;
            let sb_van = is(fb, start_border, 1)?;
            let eb_van = is(fb, end_border, 1)?;
            let v0 = fb.binary(BinOp::LogicalAnd, lt_start, sb_van)?;
            let v1 = fb.binary(BinOp::LogicalAnd, gt_end, eb_van)?;
            let vanished = fb.binary(BinOp::LogicalOr, v0, v1)?;
            let active = fb.unary(UnOp::LogicalNot, vanished)?;

            fb.if_(
                &mut (),
                active,
                Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                    let c0 = fb.select(lt_start, start_time, eval_time)?;
                    let clamped = fb.select(gt_end, end_time, c0)?;
                    let span = fb.binary(BinOp::FSub, end_time, start_time)?;
                    let fzero = f32v(fb, 0.0)?;
                    let fone = f32v(fb, 1.0)?;
                    let span_pos = fb.binary(BinOp::FOrdGreaterThan, span, fzero)?;
                    let safe_span = fb.select(span_pos, span, fone)?;
                    let num = fb.binary(BinOp::FSub, clamped, start_time)?;
                    let u_raw = fb.binary(BinOp::FDiv, num, safe_span)?;
                    let u_cl = fb.glsl(GlslOp::FMax, &[u_raw, fzero])?;
                    let u_cl = fb.glsl(GlslOp::FMin, &[u_cl, fone])?;
                    let zero_u = u32c(fb, 0)?;
                    let one_u = u32c(fb, 1)?;
                    let last = fb.binary(BinOp::ISub, nkf, one_u)?;
                    let last_f = fb.convert(ConvOp::ConvertUToF, last, f32_)?;
                    let scaled = fb.binary(BinOp::FMul, u_cl, last_f)?;
                    let at_end = fb.binary(BinOp::FOrdGreaterThanEqual, scaled, last_f)?;
                    let k_fl = fb.convert(ConvOp::ConvertFToU, scaled, u32_)?;
                    let k0 = fb.select(at_end, last, k_fl)?;
                    let k0_p1 = fb.binary(BinOp::IAdd, k0, one_u)?;
                    let k1 = fb.select(at_end, last, k0_p1)?;
                    let k0_f = fb.convert(ConvOp::ConvertUToF, k0, f32_)?;
                    let al_raw = fb.binary(BinOp::FSub, scaled, k0_f)?;
                    let alpha = fb.select(at_end, fzero, al_raw)?;
                    let alpha = fb.select(span_pos, alpha, fzero)?;
                    let k0 = fb.select(span_pos, k0, zero_u)?;
                    let k1 = fb.select(span_pos, k1, zero_u)?;

                    let base = fb.binary(BinOp::IAdd, sc.bda, data_off)?;
                    let pc64 = u32_to_u64(fb, prim_count)?;
                    let pid64 = u32_to_u64(fb, prim_id)?;
                    let st64 = u32_to_u64(fb, prim_stride)?;
                    let k0_64 = u32_to_u64(fb, k0)?;
                    let k1_64 = u32_to_u64(fb, k1)?;
                    let k0_idx = {
                        let t = fb.binary(BinOp::IMul, k0_64, pc64)?;
                        fb.binary(BinOp::IAdd, t, pid64)?
                    };
                    let k1_idx = {
                        let t = fb.binary(BinOp::IMul, k1_64, pc64)?;
                        fb.binary(BinOp::IAdd, t, pid64)?
                    };
                    let off0 = fb.binary(BinOp::IMul, k0_idx, st64)?;
                    let off1 = fb.binary(BinOp::IMul, k1_idx, st64)?;
                    let addr0 = fb.binary(BinOp::IAdd, base, off0)?;
                    let addr1 = fb.binary(BinOp::IAdd, base, off1)?;

                    let a_splat = splat3(fb, alpha)?;
                    let lerp3 =
                        |fb: &mut FunctionBuilder<'_>, p0: SValue, p1: SValue| -> BResult<SValue> {
                            let d = fb.binary(BinOp::FSub, p1, p0)?;
                            let m = fb.binary(BinOp::FMul, d, a_splat)?;
                            fb.binary(BinOp::FAdd, p0, m)
                        };
                    let p0a = load_vec3_bda(fb, addr0, 0)?;
                    let p0b = load_vec3_bda(fb, addr1, 0)?;
                    let tv0 = lerp3(fb, p0a, p0b)?;
                    let p1a = load_vec3_bda(fb, addr0, 12)?;
                    let p1b = load_vec3_bda(fb, addr1, 12)?;
                    let tv1 = lerp3(fb, p1a, p1b)?;
                    let p2a = load_vec3_bda(fb, addr0, 24)?;
                    let p2b = load_vec3_bda(fb, addr1, 24)?;
                    let tv2 = lerp3(fb, p2a, p2b)?;

                    let ro = fb.ray_query_get(query, RayQueryValue::ObjectRayOrigin, false)?;
                    let rd = fb.ray_query_get(query, RayQueryValue::ObjectRayDirection, false)?;
                    let e1 = fb.binary(BinOp::FSub, tv1, tv0)?;
                    let e2 = fb.binary(BinOp::FSub, tv2, tv0)?;
                    let h = fb.glsl(GlslOp::Cross, &[rd, e2])?;
                    let det = fb.binary(BinOp::Dot, e1, h)?;
                    let abs_det = fb.glsl(GlslOp::FAbs, &[det])?;
                    let eps = f32v(fb, 1e-10)?;
                    let det_ok = fb.binary(BinOp::FOrdGreaterThan, abs_det, eps)?;

                    fb.if_(
                        &mut (),
                        det_ok,
                        Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                            let inv_det = fb.binary(BinOp::FDiv, fone, det)?;
                            let s = fb.binary(BinOp::FSub, ro, tv0)?;
                            let sh = fb.binary(BinOp::Dot, s, h)?;
                            let bu = fb.binary(BinOp::FMul, sh, inv_det)?;
                            let q = fb.glsl(GlslOp::Cross, &[s, e1])?;
                            let rq = fb.binary(BinOp::Dot, rd, q)?;
                            let bv = fb.binary(BinOp::FMul, rq, inv_det)?;
                            let eq = fb.binary(BinOp::Dot, e2, q)?;
                            let t_hit = fb.binary(BinOp::FMul, eq, inv_det)?;

                            let bu_ok = fb.binary(BinOp::FOrdGreaterThanEqual, bu, fzero)?;
                            let bv_ok = fb.binary(BinOp::FOrdGreaterThanEqual, bv, fzero)?;
                            let bsum = fb.binary(BinOp::FAdd, bu, bv)?;
                            let bsum_ok = fb.binary(BinOp::FOrdLessThanEqual, bsum, fone)?;
                            let cur_best = fb.load(sc.best_t, MemAccess::default())?;
                            let t_lo = fb.binary(BinOp::FOrdGreaterThanEqual, t_hit, sc.tmin)?;
                            let t_hi = fb.binary(BinOp::FOrdLessThan, t_hit, cur_best)?;
                            let c0 = fb.binary(BinOp::LogicalAnd, bu_ok, bv_ok)?;
                            let c1 = fb.binary(BinOp::LogicalAnd, bsum_ok, t_lo)?;
                            let c2 = fb.binary(BinOp::LogicalAnd, c0, c1)?;
                            let hit_ok = fb.binary(BinOp::LogicalAnd, c2, t_hi)?;

                            fb.if_(
                                &mut (),
                                hit_ok,
                                Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                                    fb.store(sc.best_t, t_hit, MemAccess::default())?;
                                    let bary = fb.composite_construct(vec2, &[bu, bv])?;
                                    fb.store(motion_bary, bary, MemAccess::default())?;
                                    let ff = fb.binary(BinOp::FOrdGreaterThan, det, fzero)?;
                                    fb.store(motion_ff, ff, MemAccess::default())?;
                                    let yes = bool_c(fb, true)?;
                                    fb.store(motion_hit, yes, MemAccess::default())?;
                                    fb.ray_query_generate(query, t_hit)?;
                                    Ok(ArmEnd::FallThrough(Vec::new()))
                                }),
                                None,
                            )?;
                            Ok(ArmEnd::FallThrough(Vec::new()))
                        }),
                        None,
                    )?;
                    Ok(ArmEnd::FallThrough(Vec::new()))
                }),
                None,
            )?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        }),
        None,
    )?;
    Ok(())
}

/// Proceed until traversal completes, committing every triangle candidate the table accepts
/// (every one through the null table, `table` `None`), and evaluating curve (`'RTCV'`) or motion
/// (`'RTMG'`) AABB candidates when a sidecar state is active.
fn traverse(
    fb: &mut FunctionBuilder<'_>,
    query: SValue,
    table: Option<BoundTable>,
    rt_ift: bool,
    sidecar: Option<SidecarState>,
) -> BResult<()> {
    fb.loop_(
        &mut (),
        LoopSpec::default(),
        Box::new(
            move |fb: &mut FunctionBuilder<'_>, ctx: &mut (), lc: &LoopCtx| {
                let more = fb.ray_query_proceed(query)?;
                let done = fb.unary(UnOp::LogicalNot, more)?;
                fb.if_(
                    ctx,
                    done,
                    Box::new(|fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                        lc.break_(fb)?;
                        Ok(ArmEnd::Exits)
                    }),
                    None,
                )?;
                // Candidate type 0 is a (non-opaque) triangle; 1 is a bounding box (curve/motion
                // sidecar or procedural AABB).
                let kind = fb.ray_query_get(query, RayQueryValue::Type, false)?;
                let triangle = is(fb, kind, 0)?;
                let commit = match table {
                    Some(t) => {
                        let accepts = table_accepts(fb, query, t, rt_ift)?;
                        fb.binary(BinOp::LogicalAnd, triangle, accepts)?
                    }
                    None => triangle,
                };
                fb.if_(
                    ctx,
                    commit,
                    Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                        fb.ray_query_confirm(query)?;
                        Ok(ArmEnd::FallThrough(Vec::new()))
                    }),
                    None,
                )?;
                if let Some(sc) = sidecar {
                    let is_aabb = is(fb, kind, 1)?;
                    let z64 = u64c(fb, 0)?;
                    let has_sc = fb.binary(BinOp::INotEqual, sc.bda, z64)?;
                    let run_sc = fb.binary(BinOp::LogicalAnd, is_aabb, has_sc)?;
                    fb.if_(
                        ctx,
                        run_sc,
                        Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                            if sc.curve_data {
                                emit_curve_aabb_candidate(fb, query, sc)?;
                            }
                            if sc.motion_time.is_some() {
                                emit_motion_aabb_candidate(fb, query, sc)?;
                            }
                            Ok(ArmEnd::FallThrough(Vec::new()))
                        }),
                        None,
                    )?;
                }
                Ok(())
            },
        ),
    )
}

/// The record of the committed intersection's `fields` (each with its member's lowered type), or
/// zero when nothing was committed, and whether something was.
fn committed(
    fb: &mut FunctionBuilder<'_>,
    query: SValue,
    fields: &[(ResultField, TypeId)],
    ccw: SValue,
    record_ty: TypeId,
    mlas: bool,
    sidecar: Option<SidecarState>,
    fault: &mut Option<ResultField>,
) -> BResult<(SValue, SValue)> {
    let get = |fb: &mut FunctionBuilder<'_>, v| fb.ray_query_get(query, v, true);
    let mut parts = Vec::with_capacity(fields.len());
    let mut kind = None;
    let mut raw_kind = None;
    let mut transforms = [None, None];
    let is_gen_curve = |fb: &mut FunctionBuilder<'_>, rk: SValue| -> BResult<SValue> {
        if let Some(ch) = sidecar.and_then(|s| s.curve_hit) {
            let is_gen = is(fb, rk, 2)?;
            let ch_v = fb.load(ch, MemAccess::default())?;
            fb.binary(BinOp::LogicalAnd, is_gen, ch_v)
        } else {
            bool_c(fb, false)
        }
    };
    let is_gen_motion = |fb: &mut FunctionBuilder<'_>, rk: SValue| -> BResult<SValue> {
        if let Some(mh) = sidecar.and_then(|s| s.motion_hit) {
            let is_gen = is(fb, rk, 2)?;
            let mh_v = fb.load(mh, MemAccess::default())?;
            fb.binary(BinOp::LogicalAnd, is_gen, mh_v)
        } else {
            bool_c(fb, false)
        }
    };
    for (f, member) in fields {
        let x = match f {
            ResultField::Type => {
                let k = get(fb, RayQueryValue::Type)?;
                raw_kind = Some(k);
                let mut metal_k = k;
                if sidecar.and_then(|s| s.curve_hit).is_some() {
                    let gc = is_gen_curve(fb, k)?;
                    let c3 = u32c(fb, 3)?;
                    metal_k = fb.select(gc, c3, metal_k)?;
                }
                if sidecar.and_then(|s| s.motion_hit).is_some() {
                    let gm = is_gen_motion(fb, k)?;
                    let c1 = u32c(fb, 1)?;
                    metal_k = fb.select(gm, c1, metal_k)?;
                }
                kind = Some(metal_k);
                metal_k
            }
            ResultField::Distance => get(fb, RayQueryValue::T)?,
            ResultField::PrimitiveId => get(fb, RayQueryValue::PrimitiveIndex)?,
            ResultField::GeometryId => get(fb, RayQueryValue::GeometryIndex)?,
            ResultField::InstanceId => get(fb, RayQueryValue::InstanceId)?,
            ResultField::UserInstanceId => get(fb, RayQueryValue::InstanceCustomIndex)?,
            ResultField::Barycentrics => {
                let hw = get(fb, RayQueryValue::Barycentrics)?;
                if let (Some(mb), Some(rk)) = (sidecar.and_then(|s| s.motion_bary), raw_kind) {
                    let gm = is_gen_motion(fb, rk)?;
                    let mv = fb.load(mb, MemAccess::default())?;
                    fb.select(gm, mv, hw)?
                } else {
                    hw
                }
            }
            ResultField::FrontFacing => {
                let hw = get(fb, RayQueryValue::FrontFace)?;
                let front =
                    if let (Some(mf), Some(rk)) = (sidecar.and_then(|s| s.motion_ff), raw_kind) {
                        let gm = is_gen_motion(fb, rk)?;
                        let mv = fb.load(mf, MemAccess::default())?;
                        fb.select(gm, mv, hw)?
                    } else {
                        hw
                    };
                fb.binary(BinOp::LogicalNotEqual, front, ccw)?
            }
            ResultField::WorldToObject(n) | ResultField::ObjectToWorld(n) => {
                let (slot, value) = match f {
                    ResultField::WorldToObject(_) => (0, RayQueryValue::WorldToObject),
                    _ => (1, RayQueryValue::ObjectToWorld),
                };
                let m = match transforms.get(slot).copied().flatten() {
                    Some(m) => m,
                    None => {
                        let m = get(fb, value)?;
                        if let Some(t) = transforms.get_mut(slot) {
                            *t = Some(m);
                        }
                        m
                    }
                };
                fb.composite_extract(m, &[u32::from(*n)])?
            }
            // With SPV_AMDX_multi_level_acceleration_structure, read the true hardware hierarchy
            // level count; otherwise a hit traversed the one instance level a Vulkan TLAS holds.
            ResultField::InstanceCount => {
                if mlas {
                    let raw = get(fb, RayQueryValue::InstanceLevelAmdx)?;
                    if *member == fb.uint_ty(32)? {
                        raw
                    } else {
                        fb.convert(ConvOp::UConvert, raw, *member)?
                    }
                } else {
                    let one = fb.module().constant(Constant::Scalar {
                        ty: *member,
                        bits: ConstBits(1),
                    })?;
                    fb.module().const_value(one)?
                }
            }
            ResultField::CurveParameter => {
                if let Some(cp) = sidecar.and_then(|s| s.curve_param) {
                    fb.load(cp, MemAccess::default())?
                } else {
                    f32v(fb, 0.0)?
                }
            }
            ResultField::PrimitiveData => {
                *fault = Some(*f);
                let zero = fb.module().constant(Constant::Null { ty: record_ty })?;
                let zero = fb.module().const_value(zero)?;
                let no = bool_c(fb, false)?;
                return Ok((zero, no));
            }
        };
        parts.push(x);
    }
    let record = fb.composite_construct(record_ty, &parts)?;
    let Some(kind) = kind else {
        *fault = Some(ResultField::Type);
        let no = bool_c(fb, false)?;
        return Ok((record, no));
    };
    let none = u32c(fb, 0)?;
    let hit = fb.binary(BinOp::INotEqual, kind, none)?;
    let zero = fb.module().constant(Constant::Null { ty: record_ty })?;
    let zero = fb.module().const_value(zero)?;
    Ok((fb.select(hit, record, zero)?, hit))
}

#[cfg(test)]
mod tests;
