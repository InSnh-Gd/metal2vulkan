//! `!air.intersection`: ray-tracing intersection functions (`[[intersection(...)]]`).
//!
//! Each list entry is `!{ptr @fn, !outputs, !inputs, <tag>*}`:
//!
//! - `!outputs` holds output field nodes (`air.accept_intersection`, `air.continue_search`,
//!   `air.distance`);
//! - `!inputs` holds parameter binding nodes (`i32 <param>, <role key>, ...`), including
//!   `air.payload` (`addrspace(5)`), intersection built-in attributes (`air.primitive_id`,
//!   `air.origin`, etc.), and resource bindings (`air.buffer`, `air.indirect_buffer`, etc.);
//! - trailing `<tag>` strings give the geometry kind (`air.triangle`, `air.bounding_box`, or
//!   `air.curve`) and capability flags (`air.instancing`, `air.multi_level_instancing`,
//!   `air.triangle_data`, `air.curve_data`, `air.world_space_data`, `air.user_data`,
//!   `air.primitive_motion`, `air.instance_motion`, `air.extended_limits`).

use super::args::Cx;
use super::keys::Key;
use super::md::{kept_diag, node_ops, saw_str, Ops, Site, Tok};
use super::{ParamBinding, StructRef};
use crate::error::{AbiError, DiagName, Error};
use crate::intrinsics::IntersectTags;
use crate::ir::{FuncId, MdId, Module, Type, TypeId};

/// Primitive kind an `!air.intersection` function intersects.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntersectionGeometry {
    /// Triangle primitive intersection (`[[intersection(triangle)]]`).
    Triangle,
    /// Bounding-box procedural intersection (`[[intersection(bounding_box)]]`).
    BoundingBox,
    /// Curve primitive intersection (`[[intersection(curve)]]`).
    Curve,
}

/// Role of an `!air.intersection` return value field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntersectionOutputRole {
    /// `air.accept_intersection`: `bool` accepting or rejecting the candidate.
    AcceptIntersection,
    /// `air.continue_search`: `bool` continuing traversal vs terminating early.
    ContinueSearch,
    /// `air.distance`: `float` reported hit distance for bounding-box/curve intersections.
    Distance,
}

/// One decoded `!air.intersection` return field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntersectionOutput {
    /// What the output field reports.
    pub role: IntersectionOutputRole,
    /// `air.arg_type_name`, for diagnostics.
    pub type_name: Option<DiagName>,
    /// `air.arg_name`, for diagnostics.
    pub name: Option<DiagName>,
}

/// Built-in intersection attribute read by an `[[intersection]]` parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntersectionInputAttr {
    /// `[[primitive_id]]` (`u32`).
    PrimitiveId,
    /// `[[geometry_id]]` (`u32`).
    GeometryId,
    /// `[[instance_id]]` (`u32`).
    InstanceId,
    /// `[[user_instance_id]]` (`u32`).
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
    /// `[[front_facing]]` (`bool`).
    FrontFacing,
    /// `[[curve_parameter]]` (`f32`).
    CurveParameter,
    /// `[[time]]` (`f32`).
    Time,
    /// `[[world_space_origin]]` (`vec3<f32>`).
    WorldSpaceOrigin,
    /// `[[world_space_direction]]` (`vec3<f32>`).
    WorldSpaceDirection,
    /// `[[object_to_world_transform]]` (`float4x3`).
    ObjectToWorldTransform,
    /// `[[world_to_object_transform]]` (`float4x3`).
    WorldToObjectTransform,
}

/// One parameter binding of an `!air.intersection` function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntersectionParamKind {
    /// `air.payload` (`[[ray_data]]`, `addrspace(5)`), with decoded byte size and optional layout.
    Payload {
        /// Byte size (`air.arg_type_size`).
        size: u32,
        /// Optional `air.struct_type_info`.
        layout: Option<StructRef>,
        /// Whether `air.arg_unused` marks the payload unused.
        unused: bool,
    },
    /// Resource binding (`air.buffer`, `air.indirect_buffer`, `air.texture`, `air.sampler`, etc.).
    Resource(ParamBinding),
    /// Built-in intersection attribute (`[[primitive_id]]`, `[[origin]]`, etc.).
    Attribute {
        /// Which built-in attribute this parameter receives.
        attr: IntersectionInputAttr,
        /// Whether `air.arg_unused` marks the attribute unused.
        unused: bool,
    },
    /// Unused padding parameter (`air.visible_padding`).
    Padding,
}

/// One parameter of an `!air.intersection` function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntersectionParam {
    /// LLVM parameter index.
    pub param: u32,
    /// Parameter role and metadata.
    pub kind: IntersectionParamKind,
}

/// One `!air.intersection` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntersectionFunction {
    /// The LLVM function defining the intersection shader.
    pub func: FuncId,
    /// Primitive geometry kind (`triangle`, `bounding_box`, or `curve`).
    pub geometry: IntersectionGeometry,
    /// Intersector capability tags attached to the function.
    pub tags: IntersectTags,
    /// Decoded return fields (`accept_intersection`, `continue_search`, `distance`).
    pub outputs: Vec<IntersectionOutput>,
    /// Decoded parameter bindings in metadata order.
    pub params: Vec<IntersectionParam>,
    /// Function symbol name, for diagnostics.
    pub name: DiagName,
}

/// Decode one `!air.intersection` entry.
pub(super) fn function(
    cx: &mut Cx<'_, '_>,
    m: &Module,
    id: MdId,
) -> Result<IntersectionFunction, Error> {
    cx.meter.tick(1)?;
    let module_site = Site::module();
    let list_key = Some("air.intersection");
    let mut n = Ops::node(m, id, module_site.clone())?;
    let func = match n.next(list_key)? {
        Tok::Func(f) => f,
        _ => return Err(module_site.err(AbiError::BadValue, list_key)),
    };
    let name_bytes = m
        .func(func)
        .and_then(|f| m.symbols().get(f.name))
        .ok_or_else(|| module_site.err(AbiError::BadValue, list_key))?;
    let name = kept_diag(name_bytes, cx.meter)?;
    let site = Site {
        entry: Some(name.clone()),
        arg: None,
    };
    n.site = site.clone();
    let outputs_node = n.child(list_key)?;
    let inputs_node = n.child(list_key)?;
    let mut geometry: Option<IntersectionGeometry> = None;
    let mut tags = IntersectTags::NONE;
    while !n.is_done() {
        cx.meter.tick(1)?;
        let raw = n.string(list_key)?;
        let k = Key::parse(raw).ok_or_else(|| site.unknown(list_key, saw_str(raw)))?;
        match k {
            Key::Triangle => set_geom(&mut geometry, IntersectionGeometry::Triangle, &site, k)?,
            Key::BoundingBox => {
                set_geom(&mut geometry, IntersectionGeometry::BoundingBox, &site, k)?
            }
            Key::Curve => set_geom(&mut geometry, IntersectionGeometry::Curve, &site, k)?,
            Key::Instancing => {
                set_instancing(&mut tags, crate::intrinsics::Instancing::Single, &site, k)?
            }
            Key::MultiLevelInstancing => {
                set_instancing(&mut tags, crate::intrinsics::Instancing::Multi, &site, k)?
            }
            Key::TriangleData => tags.triangle_data = true,
            Key::CurveData => tags.curve_data = true,
            Key::WorldSpaceData => tags.world_space_data = true,
            Key::UserData => tags.user_data = true,
            Key::PrimitiveMotion => tags.primitive_motion = true,
            Key::InstanceMotion => tags.instance_motion = true,
            Key::ExtendedLimits => tags.extended_limits = true,
            other => return Err(site.err(AbiError::UnknownKey, Some(other.name()))),
        }
    }
    n.finish()?;
    let geometry = geometry.ok_or_else(|| {
        site.err(
            AbiError::MissingKey,
            Some("air.triangle|air.bounding_box|air.curve"),
        )
    })?;

    let output_ids =
        node_ops(m, outputs_node).ok_or_else(|| site.err(AbiError::BadValue, list_key))?;
    let mut outputs = Vec::new();
    cx.meter.reserve(&mut outputs, output_ids.len())?;
    for &op in output_ids {
        let op = op.ok_or_else(|| site.err(AbiError::BadValue, list_key))?;
        outputs.push(cx.intersection_output(op, &name)?);
    }

    let param_types: &[TypeId] = match m.func(func).and_then(|f| m.types().get(f.ty)) {
        Some(Type::Function { params, .. }) => params,
        _ => return Err(site.err(AbiError::SignatureMismatch, list_key)),
    };
    let input_ids =
        node_ops(m, inputs_node).ok_or_else(|| site.err(AbiError::BadValue, list_key))?;
    let mut params = Vec::new();
    cx.meter.reserve(&mut params, input_ids.len())?;
    for &op in input_ids {
        let op = op.ok_or_else(|| site.err(AbiError::BadValue, list_key))?;
        params.push(cx.intersection_input(op, &name, param_types, func)?);
    }

    Ok(IntersectionFunction {
        func,
        geometry,
        tags,
        outputs,
        params,
        name,
    })
}

fn set_geom(
    slot: &mut Option<IntersectionGeometry>,
    g: IntersectionGeometry,
    site: &Site,
    k: Key,
) -> Result<(), Error> {
    if slot.is_some() {
        return Err(site.err(AbiError::BadValue, Some(k.name())));
    }
    *slot = Some(g);
    Ok(())
}

fn set_instancing(
    tags: &mut IntersectTags,
    inst: crate::intrinsics::Instancing,
    site: &Site,
    k: Key,
) -> Result<(), Error> {
    if !matches!(tags.instancing, crate::intrinsics::Instancing::None) {
        return Err(site.err(AbiError::BadValue, Some(k.name())));
    }
    tags.instancing = inst;
    Ok(())
}
