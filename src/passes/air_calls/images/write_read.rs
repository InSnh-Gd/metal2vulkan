//! Texture image writes and defined texel-lane preservation.

use super::*;

/// Lower `air.write_texture_<dim>.<coord>.<texel>(image, coord, texel, lod, access)` -> `OpImageWrite`.
/// The image (arg0) must be a bound STORAGE image (Sampled=2 with an explicit ImageFormat). AIR passes
/// non-arrayed writes as `(image, coord, texel, lod, access)`, cube writes as
/// `(image, coord, face, texel, lod, access)`, and array writes as
/// `(image, coord, layer, texel, lod, access)`. We coerce float writes to `<4 x float>` and integer
/// writes to the storage image's signedness, while the coord becomes the integer coordinate shape the
/// image expects. macOS (MSL 2.1) requires storage texture writes to use LOD zero, so any other
/// LOD -> Err rather than silently dropping the caller-visible level. Anything else we can't express
/// (non-storage image or unexpected texel/coord shape) also -> Err so the shader FALLBACKs cleanly
/// rather than emitting an invalid or differently-addressed OpImageWrite.
pub(in crate::passes) fn lower_write(
    ctx: &mut Ctx,
    name: &str,
    args: &[Word],
    v4: Word,
) -> Result<Vec<Instruction>, String> {
    if name
        .split('.')
        .nth(1)
        .is_some_and(|family| family.ends_with("_ms") || family.ends_with("_ms_array"))
    {
        return Err("multisampled storage image writes are unsupported".into());
    }
    if args.len() < 3 {
        return Err("air.write_texture missing image/coord/texel".into());
    }
    // The stable AIR intrinsic symbol defines the call's operand ABI. A texture handle loaded from
    // an array or routed through a local carrier can lose the top-level resource side-table entry,
    // but `_2d_array` still unambiguously says that arg2 is the layer and arg3 is the texel. It is
    // also the shape any recovered image operand has to be able to address, so read it first.
    let (dim, arrayed) = intrinsic_texture_shape(name)
        .ok_or_else(|| format!("unsupported air.write_texture intrinsic shape: {name}"))?;
    let mut img = resolve_image_value(ctx, args[0]);
    if !image_is_storage(ctx, img) {
        if let Some(storage_img) =
            recovered_image_for_private_operand(ctx, img, name, ImageOperandUse::Storage)
        {
            img = storage_img;
        } else if texture_operand_is_absent(ctx, img) {
            // An absent resource stores nowhere -- the write half of the read fold below.
            return lower_absent_texture_write(ctx);
        } else {
            // Not a storage image (e.g. a texture also sampled, bound as Sampled=1) -> can't
            // OpImageWrite.
            return Err(format!(
                "air.write_texture on non-storage image id {img} ({})",
                describe_value(ctx, img)
            ));
        }
    }
    ctx.require_runtime_storage_image_use(img, RuntimeStorageImageUse::Write)?;
    let mut out = vec![];
    let (_, _, comp) = image_shape_or_recorded(ctx, img);
    if crate::env_vars::tex_dbg() {
        let tys: Vec<String> = args
            .iter()
            .map(|a| {
                value_result_type(ctx, *a)
                    .and_then(|t| type_def_of(ctx, t))
                    .map(|d| format!("{}:{:?}", a, d.class.opcode))
                    .unwrap_or_else(|| format!("{a}:?"))
            })
            .collect();
        eprintln!("WRITE-TEX img {img} dim {dim:?} arrayed {arrayed} args {tys:?}");
    }
    let (coord, layer, texel, lod_index) = match (dim == Dim::DimCube, arrayed) {
        (true, true) => {
            if args.len() < 5 {
                return Err("air.write_texture cube array write missing face/slice/texel".into());
            }
            let combined = combine_cube_array_layer(
                ctx,
                args[2],
                args[3],
                &mut out,
                "air.write_texture cube array layer",
            )?;
            (args[1], Some(combined), args[4], 5)
        }
        (true, false) => {
            if args.len() < 4 {
                return Err("air.write_texture cube write missing face/texel".into());
            }
            (args[1], Some(args[2]), args[3], 4)
        }
        (false, true) => {
            if args.len() < 4 {
                return Err("air.write_texture array write missing layer/texel".into());
            }
            (args[1], Some(args[2]), args[3], 4)
        }
        (false, false) => (args[1], None, args[2], 3),
    };
    if dim != Dim::DimBuffer {
        let lod = *args.get(lod_index).ok_or("air.write_texture missing LOD")?;
        if !integer_operand_is_constant_zero(ctx, lod) {
            return Err("air.write_texture requires zero LOD".into());
        }
    }

    let coord32 = build_fetch_coord(ctx, dim, arrayed, coord, layer, &mut out)?;

    let texel32 = match comp {
        crate::passes::ImageComp::Float => match vector_shape(ctx, texel) {
            Some((elem, 4)) if is_float_width(ctx, elem, 32) => texel,
            Some((elem, 4)) if is_float_width(ctx, elem, 16) => {
                let t = ctx.module.fresh_id();
                out.push(Instruction::new(
                    Op::FConvert,
                    Some(v4),
                    Some(t),
                    vec![Operand::IdRef(texel)],
                ));
                t
            }
            _ => {
                return Err(format!(
                    "air.write_texture: unsupported texel shape id {texel} ({})",
                    describe_value(ctx, texel)
                ));
            }
        },
        crate::passes::ImageComp::Uint | crate::passes::ImageComp::Sint => {
            let texel_ty = value_result_type(ctx, texel)
                .ok_or("air.write_texture: integer texel has no result type")?;
            if !matches!(resolve::integer_shape(ctx, texel_ty), Some((_bits, 4))) {
                return Err("air.write_texture: unsupported integer texel shape".into());
            }
            let target_ty = match comp {
                crate::passes::ImageComp::Uint => ctx.ty_vec_uint(4),
                crate::passes::ImageComp::Sint => ctx.ty_vec_sint(4),
                crate::passes::ImageComp::Float => {
                    return Err("air.write_texture: Float comp in the integer texel path".into())
                }
            };
            coerce_same_shape_integer(ctx, &mut out, texel, texel_ty, target_ty)?
        }
    };

    let texel32 = preserve_defined_texel_lanes(ctx, &mut out, img, coord32, texel, texel32)?;

    out.push(Instruction::new(
        Op::ImageWrite,
        None,
        None,
        vec![
            Operand::IdRef(img),
            Operand::IdRef(coord32),
            Operand::IdRef(texel32),
        ],
    ));
    Ok(out)
}

fn preserve_defined_texel_lanes(
    ctx: &mut Ctx,
    out: &mut Vec<Instruction>,
    img: Word,
    coord32: Word,
    source_texel: Word,
    write_texel: Word,
) -> Result<Word, String> {
    let undefined = (0..4)
        .map(|lane| texel_lane_is_statically_undef(ctx, out, source_texel, lane))
        .collect::<Vec<_>>();
    if undefined.iter().all(|is_undef| !*is_undef) {
        return Ok(write_texel);
    }

    let Some(write_ty) = pending_or_module_result_type(ctx, out, write_texel) else {
        return Ok(write_texel);
    };
    let lane_ty = element_type(ctx, write_ty);
    let current = ctx.module.fresh_id();
    ctx.require_runtime_storage_image_use(img, RuntimeStorageImageUse::Read)?;
    out.push(Instruction::new(
        Op::ImageRead,
        Some(write_ty),
        Some(current),
        vec![Operand::IdRef(img), Operand::IdRef(coord32)],
    ));

    let mut merged = current;
    for (lane, is_undef) in undefined.into_iter().enumerate() {
        if is_undef {
            continue;
        }
        let lane_value = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::CompositeExtract,
            Some(lane_ty),
            Some(lane_value),
            vec![
                Operand::IdRef(write_texel),
                Operand::LiteralBit32(lane as u32),
            ],
        ));
        let next = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::CompositeInsert,
            Some(write_ty),
            Some(next),
            vec![
                Operand::IdRef(lane_value),
                Operand::IdRef(merged),
                Operand::LiteralBit32(lane as u32),
            ],
        ));
        merged = next;
    }
    Ok(merged)
}

fn pending_or_module_result_type(ctx: &Ctx, pending: &[Instruction], value: Word) -> Option<Word> {
    pending
        .iter()
        .rev()
        .find(|inst| inst.result_id == Some(value))
        .and_then(|inst| inst.result_type)
        .or_else(|| value_result_type(ctx, value))
}

fn texel_lane_is_statically_undef(
    ctx: &Ctx,
    pending: &[Instruction],
    value: Word,
    lane: usize,
) -> bool {
    let Some(inst) = pending
        .iter()
        .rev()
        .find(|inst| inst.result_id == Some(value))
        .or_else(|| value_inst(ctx, value))
    else {
        return false;
    };
    match inst.class.opcode {
        Op::Undef => true,
        Op::CompositeConstruct => inst
            .operands
            .get(lane)
            .and_then(|operand| match operand {
                Operand::IdRef(id) => Some(texel_lane_is_statically_undef(ctx, pending, *id, 0)),
                _ => None,
            })
            .unwrap_or(false),
        Op::CompositeInsert => {
            let inserted = inst.operands.first().and_then(|operand| match operand {
                Operand::IdRef(id) => Some(*id),
                _ => None,
            });
            let base = inst.operands.get(1).and_then(|operand| match operand {
                Operand::IdRef(id) => Some(*id),
                _ => None,
            });
            let target_lane = inst.operands.get(2).and_then(|operand| match operand {
                Operand::LiteralBit32(index) => Some(*index as usize),
                _ => None,
            });
            if target_lane == Some(lane) {
                inserted
                    .map(|id| texel_lane_is_statically_undef(ctx, pending, id, 0))
                    .unwrap_or(false)
            } else {
                base.map(|id| texel_lane_is_statically_undef(ctx, pending, id, lane))
                    .unwrap_or(false)
            }
        }
        Op::CopyObject | Op::UConvert | Op::SConvert | Op::FConvert | Op::Bitcast => inst
            .operands
            .first()
            .and_then(|operand| match operand {
                Operand::IdRef(id) => Some(texel_lane_is_statically_undef(ctx, pending, *id, lane)),
                _ => None,
            })
            .unwrap_or(false),
        _ => false,
    }
}
