//! Texture and depth gather lowering.

use super::*;

#[derive(Clone, Copy)]
struct GatherRequest {
    result: Word,
    result_ty: Word,
    image: Word,
    dim: Dim,
    arrayed: bool,
    sampler: Word,
    coord: Word,
    layer: Option<Word>,
    offset: Option<Word>,
    component: Word,
    depth_image: bool,
    gather_v4: Word,
    sparse: bool,
}

/// Parse the stable AIR shape token shared by every gather family. The fixed MSL 2.1 text defines
/// gather for 2D, 2D-array, cube and cube-array textures; it defines no 3D gather overload.
fn gather_shape(name: &str, operation: &str) -> Result<(Dim, bool), String> {
    let shape = intrinsic_texture_shape(name)
        .ok_or_else(|| format!("{operation} has no recognized texture shape: {name}"))?;
    match shape {
        (Dim::Dim2D, _) | (Dim::DimCube, _) => Ok(shape),
        (dim, _) => Err(format!(
            "{operation} does not support {dim:?} texture gather"
        )),
    }
}

/// OpImageGather's Component operand must be a 32-bit integer constant in `[0, 3]`. AIR's i32
/// component operand is normally already a literal; canonicalize it to uint so every emitted form
/// has the scalar integer type SPIR-V requires.
fn gather_component(ctx: &mut Ctx, component: Word) -> Result<Word, String> {
    let ty = value_result_type(ctx, component)
        .ok_or("air.gather_texture component has no result type")?;
    if integer_shape(ctx, ty) != Some((32, 1)) {
        return Err("air.gather_texture component must be a 32-bit integer scalar".into());
    }
    let value = const_i32_scalar(ctx, component)
        .or_else(|| {
            const_inst(ctx, component)
                .filter(|inst| inst.class.opcode == Op::ConstantNull)
                .map(|_| 0)
        })
        .ok_or("air.gather_texture component must be a constant")?;
    if !(0..4).contains(&value) {
        return Err(format!(
            "air.gather_texture component {value} is out of range 0..3"
        ));
    }
    Ok(ctx.const_uint(value as u32))
}

/// Verify that a recovered image can be used by the gather operation named by the AIR symbol.
/// This is deliberately independent of the fixture name: shape, depth class and sampled access
/// are properties of the actual `OpTypeImage` and the stable intrinsic family.
fn validate_gather_image(
    ctx: &Ctx,
    image_ty: Word,
    dim: Dim,
    arrayed: bool,
    depth_image: bool,
    component: crate::passes::ImageComp,
) -> Result<u32, String> {
    let def = type_def_of(ctx, image_ty).ok_or("air.gather_texture image type is undefined")?;
    if def.class.opcode != Op::TypeImage {
        return Err("air.gather_texture operand is not an image".into());
    }
    let actual_dim = match def.operands.get(1) {
        Some(Operand::Dim(value)) => *value,
        _ => return Err("air.gather_texture image type has no dimension".into()),
    };
    let actual_depth = matches!(def.operands.get(2), Some(Operand::LiteralBit32(1)));
    let actual_arrayed = matches!(def.operands.get(3), Some(Operand::LiteralBit32(1)));
    let multisampled = matches!(def.operands.get(4), Some(Operand::LiteralBit32(1)));
    let sampled = match def.operands.get(5) {
        Some(Operand::LiteralBit32(value)) => *value,
        _ => return Err("air.gather_texture image type has no Sampled operand".into()),
    };
    if actual_dim != dim || actual_arrayed != arrayed {
        return Err(format!(
            "air.gather_texture intrinsic shape {dim:?}/arrayed={arrayed} does not match image \
             type {actual_dim:?}/arrayed={actual_arrayed}"
        ));
    }
    if actual_depth != depth_image {
        return Err(format!(
            "air.gather_texture {} requires a {} image",
            if depth_image { "depth" } else { "color" },
            if depth_image { "depth" } else { "color" }
        ));
    }
    if multisampled {
        return Err("air.gather_texture does not support multisampled images".into());
    }
    if depth_image && component != crate::passes::ImageComp::Float {
        return Err("air.gather_depth requires a float depth image".into());
    }
    Ok(sampled)
}

/// Validate a 2D gather offset against the MSL range and SPIR-V operand form.
///
/// A constant offset lowers to `ConstOffset`, which is core SPIR-V and does not require
/// `ImageGatherExtended`. A runtime offset is folded into the coordinate by
/// [`apply_dynamic_sample_offset`] instead of emitting a feature-gated `Offset` operand. Cube
/// gather overloads have no offset at all.
fn validated_gather_offset(
    ctx: &Ctx,
    offset: Option<Word>,
) -> Result<(Option<[i32; 2]>, Option<Word>), String> {
    let Some(offset) = offset else {
        return Ok((None, None));
    };
    let ty =
        value_result_type(ctx, offset).ok_or("air.gather_texture offset has no result type")?;
    if integer_shape(ctx, ty) != Some((32, 2)) {
        return Err(
            "air.gather_texture offset must be a two-component 32-bit integer vector".into(),
        );
    }
    let (constant, dynamic) = gather_const_or_dynamic_offset(ctx, offset)?;
    if let Some(value) = constant {
        if value.iter().any(|component| !(-8..=7).contains(component)) {
            return Err(format!(
                "air.gather_texture offset {value:?} is outside the MSL range [-8, 7]"
            ));
        }
    }
    Ok((constant, dynamic))
}

/// Lower `air.gather_texture_<shape>`. AIR uses two ABI families:
///
/// - 2D: `(texture, sampler, coord, [layer,] i1 has_offset, offset, component, flags)`
/// - cube: `(texture, sampler, float3 coord, [layer,] component, flags)`
///
/// `has_offset` names no coordinate domain; the sampler state supplies that. Cube has no MSL gather
/// offset overload, so its AIR call has no offset operand at all.
pub(in crate::passes) fn lower_gather(
    ctx: &mut Ctx,
    name: &str,
    res: Option<Word>,
    rty: Option<Word>,
    args: &[Word],
    v4: Word,
) -> Result<Vec<Instruction>, String> {
    let (res, rty) = match (res, rty) {
        (Some(r), Some(t)) => (r, t),
        _ => return Err("air.gather_texture has no result".into()),
    };
    let (dim, arrayed) = gather_shape(name, "air.gather_texture")?;
    let (layer, offset, component) = match (dim, arrayed) {
        (Dim::Dim2D, false) => {
            if args.len() < 7 {
                return Err(
                    "air.gather_texture 2D form missing texture/sampler/coord/offset/component"
                        .into(),
                );
            }
            (None, Some(args[4]), args[5])
        }
        (Dim::Dim2D, true) => {
            if args.len() < 8 {
                return Err(
                    "air.gather_texture 2D-array form missing layer/offset/component".into(),
                );
            }
            (Some(args[3]), Some(args[5]), args[6])
        }
        (Dim::DimCube, false) => {
            if args.len() < 5 {
                return Err(
                    "air.gather_texture cube form missing texture/sampler/coord/component".into(),
                );
            }
            (None, None, args[3])
        }
        (Dim::DimCube, true) => {
            if args.len() < 6 {
                return Err("air.gather_texture cube-array form missing layer/component".into());
            }
            (Some(args[3]), None, args[4])
        }
        _ => unreachable!("gather_shape filters unsupported dimensions"),
    };
    let sparse = is_sparse_texture_call(ctx, name, res, rty);
    let component = gather_component(ctx, component)?;
    let samp = args[1];
    let mut img = resolve_image_value(ctx, args[0]);
    if texture_operand_is_absent(ctx, img) {
        if let Some(sampled_img) =
            recovered_image_for_private_operand(ctx, img, name, ImageOperandUse::Sampled)
        {
            img = sampled_img;
        } else {
            return lower_null_texture_result_with_sparse(ctx, res, rty, sparse);
        }
    }
    lower_gather_image(
        ctx,
        GatherRequest {
            result: res,
            result_ty: rty,
            image: img,
            dim,
            arrayed,
            sampler: samp,
            coord: args[2],
            layer,
            offset,
            component,
            depth_image: false,
            gather_v4: v4,
            sparse,
        },
    )
}

/// Lower `air.gather_depth_<shape>`. Depth is always component zero and uses the depth ABI's extra
/// control operand before the coordinate. As with color gather, cube has no offset operand.
pub(in crate::passes) fn lower_gather_depth(
    ctx: &mut Ctx,
    name: &str,
    res: Option<Word>,
    rty: Option<Word>,
    args: &[Word],
    v4: Word,
) -> Result<Vec<Instruction>, String> {
    let (res, rty) = match (res, rty) {
        (Some(r), Some(t)) => (r, t),
        _ => return Err("air.gather_depth has no result".into()),
    };
    let (dim, arrayed) = gather_shape(name, "air.gather_depth")?;
    let (layer, offset) = match (dim, arrayed) {
        (Dim::Dim2D, false) => {
            if args.len() < 7 {
                return Err("air.gather_depth 2D form missing coord/offset".into());
            }
            (None, Some(args[5]))
        }
        (Dim::Dim2D, true) => {
            if args.len() < 8 {
                return Err("air.gather_depth 2D-array form missing layer/offset".into());
            }
            (Some(args[4]), Some(args[6]))
        }
        (Dim::DimCube, false) => {
            if args.len() < 5 {
                return Err("air.gather_depth cube form missing coord".into());
            }
            (None, None)
        }
        (Dim::DimCube, true) => {
            if args.len() < 6 {
                return Err("air.gather_depth cube-array form missing layer".into());
            }
            (Some(args[4]), None)
        }
        _ => unreachable!("gather_shape filters unsupported dimensions"),
    };
    let sparse = is_sparse_texture_call(ctx, name, res, rty);
    let samp = args[1];
    let mut img = resolve_image_value(ctx, args[0]);
    if texture_operand_is_absent(ctx, img) {
        if let Some(sampled_img) =
            recovered_image_for_private_operand(ctx, img, name, ImageOperandUse::Sampled)
        {
            img = sampled_img;
        } else {
            return lower_null_texture_result_with_sparse(ctx, res, rty, sparse);
        }
    }
    let component = ctx.const_uint(0);
    lower_gather_image(
        ctx,
        GatherRequest {
            result: res,
            result_ty: rty,
            image: img,
            dim,
            arrayed,
            sampler: samp,
            coord: args[3],
            layer,
            offset,
            component,
            depth_image: true,
            gather_v4: v4,
            sparse,
        },
    )
}

/// Lower `air.gather_compare_depth_2d[_array].f32`: gather four depth comparisons around the
/// coordinate.
///
/// The non-array AIR ABI observed in real fragment AIR is
/// `(texture, sampler, i32 control, coord, compare_reference, i1, offset, i32 flags)`. Keep the
/// comparison in Vulkan: `OpImageDrefGather` consumes the sampler's runtime comparison state and
/// returns the four comparison results in the same shape as Metal's `gather_compare`. This is
/// uses the same runtime comparison state as the scalar Dref `sample_compare` path.
///
/// The image type carries `Depth=1`, derived from the AIR `depth2d...` type name. Although
/// `OpImageDrefGather` also validates against a `Depth=0` image type, the runtime derives the shape
/// of a null descriptor from that operand. A null depth descriptor built as a color image therefore
/// selects the wrong image format/view and cannot be bound as the depth texture the call describes.
pub(in crate::passes) fn lower_gather_compare_depth(
    ctx: &mut Ctx,
    name: &str,
    res: Option<Word>,
    rty: Option<Word>,
    args: &[Word],
    v4: Word,
) -> Result<Vec<Instruction>, String> {
    let (res, rty) = match (res, rty) {
        (Some(r), Some(t)) => (r, t),
        _ => return Err("air.gather_compare_depth has no result".into()),
    };
    let (dim, arrayed) = gather_shape(name, "air.gather_compare_depth")?;
    let (layer, reference, offset) = match (dim, arrayed) {
        (Dim::Dim2D, false) => {
            if args.len() < 8 {
                return Err(
                    "air.gather_compare_depth 2D form missing coord/reference/offset".into(),
                );
            }
            (None, args[4], Some(args[6]))
        }
        (Dim::Dim2D, true) => {
            if args.len() < 9 {
                return Err(
                    "air.gather_compare_depth 2D-array form missing layer/reference/offset".into(),
                );
            }
            (Some(args[4]), args[5], Some(args[7]))
        }
        (Dim::DimCube, false) => {
            if args.len() < 6 {
                return Err("air.gather_compare_depth cube form missing coord/reference".into());
            }
            (None, args[4], None)
        }
        (Dim::DimCube, true) => {
            if args.len() < 7 {
                return Err(
                    "air.gather_compare_depth cube-array form missing layer/reference".into(),
                );
            }
            (Some(args[4]), args[5], None)
        }
        _ => unreachable!("gather_shape filters unsupported dimensions"),
    };
    let sparse = is_sparse_texture_call(ctx, name, res, rty);
    let samp = args[1];
    let coord = args[3];
    let mut img = resolve_image_value(ctx, args[0]);
    if texture_operand_is_absent(ctx, img) {
        if let Some(sampled_img) =
            recovered_image_for_private_operand(ctx, img, name, ImageOperandUse::Sampled)
        {
            img = sampled_img;
        } else {
            return lower_null_texture_result_with_sparse(ctx, res, rty, sparse);
        }
    }

    let mut out = vec![];
    img = load_image_if_pointer(ctx, img, &mut out);
    let (fallback_dim, fallback_arrayed, fallback_comp) = image_shape_or_recorded(ctx, img);
    let (img_ty, _, _, comp) =
        sampled_operand_image_info(ctx, img, fallback_dim, fallback_arrayed, fallback_comp);
    if comp != crate::passes::ImageComp::Float {
        return Err("air.gather_compare_depth on non-float texture".into());
    }
    let sampled = validate_gather_image(ctx, img_ty, dim, arrayed, true, comp)?;
    if sampled != 1 {
        return Err("air.gather_compare_depth requires a sampled image".into());
    }

    let sampler_state = ctx.sampler_states.get(&samp).copied();
    let zero_lod = ctx.const_uint(0);
    let coord =
        normalize_sampler_coordinate(ctx, samp, img, dim, arrayed, coord, zero_lod, &mut out)?;
    if sampler_state.is_some_and(|state| state.uses_pixel_coordinates())
        && !ctx.normalized_sampler_coordinates
    {
        return Err(
            "air.gather_compare_depth with pixel-coordinate samplers is not supported".into(),
        );
    }
    let mut coord_for_gather = build_gather_coord(ctx, dim, arrayed, coord, layer, &mut out)?;
    let (const_offset, dynamic_offset) = validated_gather_offset(ctx, offset)?;
    if let Some(offset) = dynamic_offset {
        if dim != Dim::Dim2D {
            return Err(
                "air.gather_compare_depth dynamic offsets are supported only for 2D textures"
                    .into(),
            );
        }
        coord_for_gather =
            apply_dynamic_sample_offset(ctx, img, arrayed, coord_for_gather, offset, 2, &mut out)?;
    }

    let si_ty = ctx.ty_sampled_image(img_ty);
    let valid_sampler = valid_sampler_value(ctx, samp, &mut out)?;
    let si = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::SampledImage,
        Some(si_ty),
        Some(si),
        vec![Operand::IdRef(img), Operand::IdRef(valid_sampler)],
    ));

    let mut ops = vec![
        Operand::IdRef(si),
        Operand::IdRef(coord_for_gather),
        Operand::IdRef(reference),
    ];
    if let Some(offset) = const_offset {
        if offset != [0, 0] {
            ops.push(Operand::ImageOperands(spirv::ImageOperands::CONST_OFFSET));
            ops.push(Operand::IdRef(const_sint_vec(ctx, &offset)));
        }
    }
    let (color, resident_bool) = if sparse {
        let sparse_ty = ctx.ty_sparse_result(v4);
        let sparse_res = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::ImageSparseDrefGather,
            Some(sparse_ty),
            Some(sparse_res),
            ops,
        ));
        let (texel, res_b) = emit_sparse_unpack(ctx, &mut out, sparse_res, v4);
        (texel, Some(res_b))
    } else {
        let color = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::ImageDrefGather,
            Some(v4),
            Some(color),
            ops,
        ));
        (color, None)
    };

    finish_sample_result_with_residency(ctx, res, rty, color, v4, resident_bool, out)
}

fn lower_gather_image(ctx: &mut Ctx, request: GatherRequest) -> Result<Vec<Instruction>, String> {
    let mut out = vec![];
    let img = load_image_if_pointer(ctx, request.image, &mut out);
    let (fallback_dim, fallback_arrayed, fallback_comp) = image_shape_or_recorded(ctx, img);
    let (img_ty, _, _, comp) =
        sampled_operand_image_info(ctx, img, fallback_dim, fallback_arrayed, fallback_comp);
    let sampled = validate_gather_image(
        ctx,
        img_ty,
        request.dim,
        request.arrayed,
        request.depth_image,
        comp,
    )?;
    let gather_v4 = image_fetch_v4(ctx, img, request.gather_v4);
    if request.dim != Dim::Dim2D
        && ctx
            .sampler_states
            .get(&request.sampler)
            .is_some_and(|state| state.uses_pixel_coordinates())
    {
        return Err(format!(
            "air.gather_texture with pixel-coordinate samplers does not support {:?}",
            request.dim
        ));
    }
    let pixel_state = (!ctx.normalized_sampler_coordinates)
        .then(|| ctx.sampler_states.get(&request.sampler).copied())
        .flatten()
        .filter(|state| state.uses_pixel_coordinates());
    let zero_lod = ctx.const_uint(0);
    let coord = normalize_sampler_coordinate(
        ctx,
        request.sampler,
        img,
        request.dim,
        request.arrayed,
        request.coord,
        zero_lod,
        &mut out,
    )?;

    if let Some(sampler_state) = pixel_state {
        if request.dim != Dim::Dim2D {
            return Err(format!(
                "air.gather_texture with pixel-coordinate samplers does not support {:?}",
                request.dim
            ));
        }
        // ABI8 kept storage-image pixel gathers working by reconstructing their four fetches.
        // The ABI9 ImageShape/Access rollout narrows this to Sampled images once every legacy
        // pixel-sampler producer reports access explicitly.
        if !matches!(sampled, 1 | 2) {
            return Err("air.gather_texture requires a sampled or storage image".into());
        }
        return lower_pixel_gather_2d(
            ctx,
            request.result,
            request.result_ty,
            img,
            request.arrayed,
            sampler_state,
            coord,
            request.layer,
            request.offset,
            request.component,
            gather_v4,
            request.sparse,
            out,
        );
    }
    if sampled != 1 {
        return Err("air.gather_texture requires a sampled image".into());
    }

    let si_ty = ctx.ty_sampled_image(img_ty);
    let samp = valid_sampler_value(ctx, request.sampler, &mut out)?;
    let si = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::SampledImage,
        Some(si_ty),
        Some(si),
        vec![Operand::IdRef(img), Operand::IdRef(samp)],
    ));

    let mut coord_for_gather = build_gather_coord(
        ctx,
        request.dim,
        request.arrayed,
        coord,
        request.layer,
        &mut out,
    )?;
    let (const_offset, dynamic_offset) = validated_gather_offset(ctx, request.offset)?;
    if let Some(offset) = dynamic_offset {
        if request.dim != Dim::Dim2D {
            return Err(
                "air.gather_texture dynamic offsets are supported only for 2D textures".into(),
            );
        }
        coord_for_gather = apply_dynamic_sample_offset(
            ctx,
            img,
            request.arrayed,
            coord_for_gather,
            offset,
            2,
            &mut out,
        )?;
    }

    let mut ops = vec![
        Operand::IdRef(si),
        Operand::IdRef(coord_for_gather),
        Operand::IdRef(request.component),
    ];
    if let Some(offset) = const_offset {
        if offset != [0, 0] {
            let offset_id = const_sint_vec(ctx, &offset);
            ops.push(Operand::ImageOperands(spirv::ImageOperands::CONST_OFFSET));
            ops.push(Operand::IdRef(offset_id));
        }
    }
    // MSL and Vulkan both number gather lanes counter-clockwise from the lower-left texel:
    // (-,+), (+,+), (+,-), (-,-). There is no order conversion to perform.
    let (color, resident_bool) = if request.sparse {
        let sparse_ty = ctx.ty_sparse_result(gather_v4);
        let sparse_res = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::ImageSparseGather,
            Some(sparse_ty),
            Some(sparse_res),
            ops,
        ));
        let (texel, res_b) = emit_sparse_unpack(ctx, &mut out, sparse_res, gather_v4);
        (texel, Some(res_b))
    } else {
        let color = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::ImageGather,
            Some(gather_v4),
            Some(color),
            ops,
        ));
        (color, None)
    };

    finish_sample_result_with_residency(
        ctx,
        request.result,
        request.result_ty,
        color,
        gather_v4,
        resident_bool,
        out,
    )
}

/// Assemble an arrayed sampled-image coordinate: the `spatial` float components of `coord` plus the
/// array `layer` converted to a trailing float component, as a `vecf(spatial + 1)`. Shared by
/// normalized sampling (`build_sample_coord`) and gather, which differ only in where the layer word
/// originates (sample: `args[3]`; gather: an explicit operand) and the spatial component count.
pub(in crate::passes) fn build_arrayed_sample_coord(
    ctx: &mut Ctx,
    spatial: u32,
    coord: Word,
    layer: Word,
    out: &mut Vec<Instruction>,
) -> Result<Word, String> {
    let layer_f = sample_layer_to_float(ctx, layer, out)?;
    let mut comps = sample_coord_components(ctx, coord, spatial, out)?;
    comps.push(Operand::IdRef(layer_f));
    let combined = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::CompositeConstruct,
        Some(ctx.ty_vecf(spatial + 1)),
        Some(combined),
        comps,
    ));
    Ok(combined)
}

fn build_gather_coord(
    ctx: &mut Ctx,
    dim: Dim,
    arrayed: bool,
    coord: Word,
    layer: Option<Word>,
    out: &mut Vec<Instruction>,
) -> Result<Word, String> {
    if !arrayed {
        return Ok(coord);
    }
    let layer = layer.ok_or("air.gather_texture array texture missing layer")?;
    let spatial = match dim {
        Dim::Dim2D => 2,
        Dim::DimCube => 3,
        _ => {
            return Err(format!(
                "air.gather_texture unsupported arrayed dimension {dim:?}"
            ))
        }
    };
    build_arrayed_sample_coord(ctx, spatial, coord, layer, out)
}

#[cfg(test)]
pub(in crate::passes) fn build_gather_coord_2d(
    ctx: &mut Ctx,
    arrayed: bool,
    coord: Word,
    layer: Option<Word>,
    out: &mut Vec<Instruction>,
) -> Result<Word, String> {
    build_gather_coord(ctx, Dim::Dim2D, arrayed, coord, layer, out)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::passes) fn lower_pixel_gather_2d(
    ctx: &mut Ctx,
    res: Word,
    rty: Word,
    img: Word,
    arrayed: bool,
    sampler_state: StaticSamplerState,
    coord: Word,
    layer: Option<Word>,
    offset: Option<Word>,
    component: Word,
    v4: Word,
    sparse: bool,
    mut out: Vec<Instruction>,
) -> Result<Vec<Instruction>, String> {
    let component = gather_component(ctx, component)?;
    let component = const_i32_scalar(ctx, component)
        .ok_or("air.gather_texture component must be a constant scalar")?;
    let component = component as u32;
    let selected_ty = vector_element_type(ctx, v4).unwrap_or_else(|| ctx.ty_float());
    let (const_offset, dynamic_offset) = validated_gather_offset(ctx, offset)?;
    let sample_v4 = image_fetch_v4(ctx, img, v4);
    let lod = ctx.const_uint(0);
    // Metal's `texture.gather()` returns the bilinear footprint whose base texel is
    // floor(coord - 0.5): the four samples are floor(coord - 0.5) + {(0,1),(1,1),(1,0),(0,0)}.
    // Reconstruct that footprint exactly by pre-subtracting 0.5 from the pixel coordinate (the
    // floor happens inside build_pixel_fetch_coord_from_parts). This is correct for ALL fractional
    // coordinates, whereas a static whole-texel bias only matches when frac(coord) < 0.5 — the
    // residual that left one gathered texel off (e.g. an integer-max differing by <=3 at a fractional
    // coord). Subtracting 0.5 also subsumes the half-pixel-center special case: coord = p + 0.5 →
    // floor(p) = p, the same texel the old no-bias path produced. So the static footprint_bias /
    // half-pixel-center heuristic is no longer needed.
    let coord = subtract_half_from_gather_coord(ctx, coord, &mut out);
    let bool_ty = ctx.ty_bool();
    let mut values = Vec::with_capacity(4);
    let mut all_resident: Option<Word> = None;
    for texel_offset in [[0, 1], [1, 1], [1, 0], [0, 0]] {
        let (fetch_offset, dynamic_fetch_offset) = pixel_gather_fetch_offset(
            ctx,
            const_offset,
            dynamic_offset,
            texel_offset,
            /*footprint_bias=*/ false,
            &mut out,
        )?;
        let fetch = build_pixel_fetch_coord_from_parts(
            ctx,
            sampler_state,
            img,
            Dim::Dim2D,
            arrayed,
            coord,
            layer,
            fetch_offset,
            dynamic_fetch_offset,
            lod,
            &mut out,
        )?;
        let (color, tap_res) = push_image_read_or_fetch_maybe_sparse(
            ctx,
            &mut out,
            img,
            fetch.coord,
            Some(lod),
            sample_v4,
            sparse,
        )?;
        if let Some(mut tap_res) = tap_res {
            if let Some(in_bounds) = fetch.in_bounds {
                let true_c = ctx.const_bool_of(bool_ty, true);
                let guarded_res = ctx.module.fresh_id();
                out.push(Instruction::new(
                    Op::Select,
                    Some(bool_ty),
                    Some(guarded_res),
                    vec![
                        Operand::IdRef(in_bounds),
                        Operand::IdRef(tap_res),
                        Operand::IdRef(true_c),
                    ],
                ));
                tap_res = guarded_res;
            }
            all_resident = Some(match all_resident {
                None => tap_res,
                Some(prev) => logical_and(ctx, prev, tap_res, &mut out),
            });
        }
        let mut selected = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::CompositeExtract,
            Some(selected_ty),
            Some(selected),
            vec![Operand::IdRef(color), Operand::LiteralBit32(component)],
        ));
        if let Some(in_bounds) = fetch.in_bounds {
            let guarded = ctx.module.fresh_id();
            let zero = const_null_of(ctx, selected_ty);
            out.push(Instruction::new(
                Op::Select,
                Some(selected_ty),
                Some(guarded),
                vec![
                    Operand::IdRef(in_bounds),
                    Operand::IdRef(selected),
                    Operand::IdRef(zero),
                ],
            ));
            selected = guarded;
        }
        values.push(Operand::IdRef(selected));
    }
    let color = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::CompositeConstruct,
        Some(v4),
        Some(color),
        values,
    ));
    finish_sample_result_with_residency(ctx, res, rty, color, v4, all_resident, out)
}

/// Subtract 0.5 from each spatial component of a 2D gather's pixel coordinate, so a subsequent
/// `floor` yields `floor(coord - 0.5)` — the base texel of Metal's hardware gather footprint. The
/// coordinate is a `<2 x float>`; a scalar or wider vector is returned unchanged (only the 2D pixel
/// gather path calls this, but stay defensive).
pub(in crate::passes) fn subtract_half_from_gather_coord(
    ctx: &mut Ctx,
    coord: Word,
    out: &mut Vec<Instruction>,
) -> Word {
    // Only the 2D pixel-gather path calls this; its coordinate is a `<2 x float>`. Guard on the
    // coordinate's own result type matching the canonical vec2f so a stray non-vec2 coordinate is
    // returned untouched rather than mistyped.
    let vec2f = ctx.ty_vecf(2);
    if value_result_type(ctx, coord) != Some(vec2f) {
        return coord;
    }
    let half = ctx.const_float(0.5);
    let half_splat = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::CompositeConstruct,
        Some(vec2f),
        Some(half_splat),
        vec![Operand::IdRef(half), Operand::IdRef(half)],
    ));
    let shifted = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::FSub,
        Some(vec2f),
        Some(shifted),
        vec![Operand::IdRef(coord), Operand::IdRef(half_splat)],
    ));
    shifted
}

pub(in crate::passes) fn pixel_gather_fetch_offset(
    ctx: &mut Ctx,
    const_offset: Option<[i32; 2]>,
    dynamic_offset: Option<Word>,
    mut texel_offset: [i32; 2],
    footprint_bias: bool,
    out: &mut Vec<Instruction>,
) -> Result<(Option<Vec<i32>>, Option<Vec<Word>>), String> {
    if footprint_bias {
        texel_offset = [texel_offset[0] - 1, texel_offset[1] - 1];
    }
    if let Some(offset) = const_offset {
        return Ok((
            Some(vec![
                offset[0] + texel_offset[0],
                offset[1] + texel_offset[1],
            ]),
            None,
        ));
    }
    let Some(offset) = dynamic_offset else {
        return Ok((Some(texel_offset.to_vec()), None));
    };
    let sint = ctx.ty_sint();
    let components = dynamic_i32_integer_offset_components(ctx, offset, 2, out)?;
    let mut shifted = Vec::with_capacity(2);
    for (component, delta) in components.into_iter().zip(texel_offset) {
        if delta == 0 {
            shifted.push(component);
            continue;
        }
        let value = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::IAdd,
            Some(sint),
            Some(value),
            vec![
                Operand::IdRef(component),
                Operand::IdRef(ctx.const_int_of(sint, delta as i64)),
            ],
        ));
        shifted.push(value);
    }
    Ok((None, Some(shifted)))
}

pub(in crate::passes) fn valid_sampler_value(
    ctx: &mut Ctx,
    samp: Word,
    out: &mut Vec<Instruction>,
) -> Result<Word, String> {
    validate_runtime_sampler_specialization(ctx, samp)?;
    let sty = ctx.ty_sampler();
    if value_result_type(ctx, samp) == Some(sty) {
        return Ok(samp);
    }
    if !value_is_pointer(ctx, samp) {
        return Err("air.sample_texture sampler operand is not a sampler".into());
    }

    // A still-pointer-shaped sampler operand is a legal `OpSampledImage` operand in exactly one
    // case: `air.get_read_sampler()`, whose result this same pass replaces with a load of the
    // synthesized default resource (the type snapshot this query reads predates that rewrite). AIR
    // declares no state for it and the sampler-less read that consumes it ignores the sampler, so
    // materializing the default here is the same answer.
    //
    // Every other pointer-shaped operand — notably a select/phi over embedded `__air_sampler_state`
    // globals that the native pointer-select fallback left as a private placeholder — names a
    // sampler state the shader chose. Substituting the translator's nearest/clamp default there
    // would sample with the wrong filter and address modes in a module that otherwise validates,
    // binds and reflects cleanly, so refuse instead.
    if !ctx.read_sampler_values.contains(&samp) {
        return Err(
            "sampler operand is a pointer whose exact sampler state was not recovered".into(),
        );
    }
    let var = ctx.default_read_sampler()?;
    let loaded = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::Load,
        Some(sty),
        Some(loaded),
        vec![Operand::IdRef(var)],
    ));
    Ok(loaded)
}

/// Refuse any path that would silently replace a specialized runtime sampler after its exact state
/// was lost. Most callers subsequently need a real `OpTypeSampler`, but integer-image LOD queries
/// intentionally substitute a nearest sampler and therefore need this check independently.
pub(in crate::passes) fn validate_runtime_sampler_specialization(
    ctx: &Ctx,
    samp: Word,
) -> Result<(), String> {
    if ctx.ambiguous_sampler_states.contains(&samp) {
        return Err(
            "runtime sampler specialization is ambiguous after an SSA select/phi join".into(),
        );
    }
    if value_is_pointer(ctx, samp) && !ctx.specialized_runtime_sampler_values.is_empty() {
        return Err(
            "runtime sampler specialization cannot recover an exact state after pointer selection"
                .into(),
        );
    }
    Ok(())
}
