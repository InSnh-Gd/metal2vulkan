//! Internal ray-query intrinsics produced by canonicalization when linking Metal intersection
//! functions (`[[intersection(...)]]`) into `air.intersect` loops.
//!
//! No AIR bitcode spells these names; [`super::canon::intersect_link`] constructs
//! `Callee::Air { op: AirIntrinsic::RayQuery(_), .. }` directly after decoding.

use super::intersect::{Instancing, Intersect};
use super::sig::{Operand, Signature};
use super::ty::{Elem, NumTy};
use crate::ir::AddrSpace;

/// Built-in candidate/ray attribute fetched inside a linked `[[intersection]]` function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RqBuiltin {
    /// `[[primitive_id]]` (`i32`).
    PrimitiveId,
    /// `[[geometry_id]]` (`i32`).
    GeometryId,
    /// `[[instance_id]]` (`i32`).
    InstanceId,
    /// `[[user_instance_id]]` (`i32`).
    UserInstanceId,
    /// `[[distance]]` (`f32`).
    Distance,
    /// `[[origin]]` (`vec3<f32>`, object-space).
    Origin,
    /// `[[direction]]` (`vec3<f32>`, object-space).
    Direction,
    /// `[[min_distance]]` (`f32`).
    MinDistance,
    /// `[[max_distance]]` (`f32`).
    MaxDistance,
    /// `[[barycentric_coord]]` (`vec2<f32>`).
    BarycentricCoord,
    /// `[[front_facing]]` (`i1`).
    FrontFacing,
    /// `[[curve_parameter]]` (`f32`).
    CurveParameter,
    /// `[[time]]` (`f32`).
    Time,
    /// `[[world_space_origin]]` (`vec3<f32>`).
    WorldSpaceOrigin,
    /// `[[world_space_direction]]` (`vec3<f32>`).
    WorldSpaceDirection,
    /// Column `0..4` of `[[object_to_world_transform]]` (`vec3<f32>`).
    ObjectToWorldCol(u8),
    /// Column `0..4` of `[[world_to_object_transform]]` (`vec3<f32>`).
    WorldToObjectCol(u8),
}

impl RqBuiltin {
    /// Typed AIR operand shape returned by this builtin query.
    pub const fn operand(self) -> Operand {
        let f32s = Operand::Num(NumTy::scalar(Elem::F32));
        let i32s = Operand::Num(NumTy::scalar(Elem::I32));
        let f32x2 = Operand::Num(NumTy {
            elem: Elem::F32,
            lanes: 2,
        });
        let f32x3 = Operand::Num(NumTy {
            elem: Elem::F32,
            lanes: 3,
        });
        match self {
            RqBuiltin::PrimitiveId
            | RqBuiltin::GeometryId
            | RqBuiltin::InstanceId
            | RqBuiltin::UserInstanceId => i32s,
            RqBuiltin::Distance
            | RqBuiltin::MinDistance
            | RqBuiltin::MaxDistance
            | RqBuiltin::CurveParameter
            | RqBuiltin::Time => f32s,
            RqBuiltin::Origin
            | RqBuiltin::Direction
            | RqBuiltin::WorldSpaceOrigin
            | RqBuiltin::WorldSpaceDirection
            | RqBuiltin::ObjectToWorldCol(_)
            | RqBuiltin::WorldToObjectCol(_) => f32x3,
            RqBuiltin::BarycentricCoord => f32x2,
            RqBuiltin::FrontFacing => Operand::Num(NumTy::scalar(Elem::I1)),
        }
    }

    /// Short unique suffix for synthetic declaration names.
    pub fn suffix(self) -> &'static str {
        match self {
            RqBuiltin::PrimitiveId => "primitive_id",
            RqBuiltin::GeometryId => "geometry_id",
            RqBuiltin::InstanceId => "instance_id",
            RqBuiltin::UserInstanceId => "user_instance_id",
            RqBuiltin::Distance => "distance",
            RqBuiltin::Origin => "origin",
            RqBuiltin::Direction => "direction",
            RqBuiltin::MinDistance => "min_distance",
            RqBuiltin::MaxDistance => "max_distance",
            RqBuiltin::BarycentricCoord => "barycentric_coord",
            RqBuiltin::FrontFacing => "front_facing",
            RqBuiltin::CurveParameter => "curve_parameter",
            RqBuiltin::Time => "time",
            RqBuiltin::WorldSpaceOrigin => "world_origin",
            RqBuiltin::WorldSpaceDirection => "world_direction",
            RqBuiltin::ObjectToWorldCol(0) => "o2w_0",
            RqBuiltin::ObjectToWorldCol(1) => "o2w_1",
            RqBuiltin::ObjectToWorldCol(2) => "o2w_2",
            RqBuiltin::ObjectToWorldCol(_) => "o2w_3",
            RqBuiltin::WorldToObjectCol(0) => "w2o_0",
            RqBuiltin::WorldToObjectCol(1) => "w2o_1",
            RqBuiltin::WorldToObjectCol(2) => "w2o_2",
            RqBuiltin::WorldToObjectCol(_) => "w2o_3",
        }
    }
}

/// Internal ray-query step lowered directly to `SPV_KHR_ray_query` in `lower::raytracing`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RqOp {
    /// Create and initialize a query from an `Intersect`'s operands (payload replaced by `null`);
    /// returns `i32` (`1` when valid and initialized, `0` when skipped).
    Init(Intersect),
    /// Advance traversal (`OpRayQueryProceedKHR`); returns `i1`.
    Proceed,
    /// Candidate intersection type (`OpRayQueryGetIntersectionTypeKHR(..., false)`):
    /// `0` = triangle, `1` = AABB/procedural. Returns `i32`.
    CandidateType,
    /// Resolve the intersection-function-table entry word (`FunctionHandle`) for the candidate's
    /// SBT offset (`0` = null/OOB, `1` = default triangle / unbound, `>= 2` = linked function).
    IftWord,
    /// Confirm the current candidate triangle (`OpRayQueryConfirmIntersectionKHR`).
    Confirm,
    /// Generate an intersection on the current procedural AABB at `hit_t` (`f32`).
    Generate,
    /// Read a built-in candidate or ray attribute.
    Builtin(RqBuiltin),
    /// Read the committed intersection result struct (`Operand::IntersectionResult`).
    Finish(Intersect),
}

impl RqOp {
    /// Typed AIR signature for verifier and handle-provenance consumers.
    pub fn signature(&self) -> Signature {
        let i1s = Operand::Num(NumTy::scalar(Elem::I1));
        let i32s = Operand::Num(NumTy::scalar(Elem::I32));
        let f32s = Operand::Num(NumTy::scalar(Elem::F32));
        match self {
            RqOp::Init(i) => {
                let inner = i.signature();
                Signature::new(i32s, inner.params())
            }
            RqOp::Proceed => Signature::new(i1s, &[i32s]),
            RqOp::CandidateType | RqOp::IftWord => Signature::new(i32s, &[i32s]),
            RqOp::Confirm => Signature::new(Operand::Void, &[i32s]),
            RqOp::Generate => Signature::new(Operand::Void, &[i32s, f32s]),
            RqOp::Builtin(b) => Signature::new(b.operand(), &[i32s]),
            RqOp::Finish(i) => {
                let ret = Operand::IntersectionResult(i.tags.result());
                if matches!(i.tags.instancing, Instancing::Multi) {
                    let thread = Operand::Ptr(AddrSpace::Thread);
                    Signature::new(ret, &[i32s, thread, thread])
                } else {
                    Signature::new(ret, &[i32s])
                }
            }
        }
    }
}
