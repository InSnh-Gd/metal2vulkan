//! Storage-image atomic lowering.

use super::*;

#[derive(Clone, Copy)]
enum TextureAtomicOp {
    Add,
    Sub,
    Min,
    Max,
    And,
    Or,
    Xor,
    Exchange,
    Load,
    Store,
    CompareExchangeWeak,
}

fn classify_texture_atomic(name: &str) -> Option<TextureAtomicOp> {
    if name.starts_with("air.atomic_fetch_add_explicit_texture_") {
        Some(TextureAtomicOp::Add)
    } else if name.starts_with("air.atomic_fetch_sub_explicit_texture_") {
        Some(TextureAtomicOp::Sub)
    } else if name.starts_with("air.atomic_fetch_min_explicit_texture_") {
        Some(TextureAtomicOp::Min)
    } else if name.starts_with("air.atomic_fetch_max_explicit_texture_") {
        Some(TextureAtomicOp::Max)
    } else if name.starts_with("air.atomic_fetch_and_explicit_texture_") {
        Some(TextureAtomicOp::And)
    } else if name.starts_with("air.atomic_fetch_or_explicit_texture_") {
        Some(TextureAtomicOp::Or)
    } else if name.starts_with("air.atomic_fetch_xor_explicit_texture_") {
        Some(TextureAtomicOp::Xor)
    } else if name.starts_with("air.atomic_exchange_explicit_texture_") {
        Some(TextureAtomicOp::Exchange)
    } else if name.starts_with("air.atomic_load_explicit_texture_") {
        Some(TextureAtomicOp::Load)
    } else if name.starts_with("air.atomic_store_explicit_texture_") {
        Some(TextureAtomicOp::Store)
    } else if name.starts_with("air.atomic_compare_exchange_weak_explicit_texture_") {
        Some(TextureAtomicOp::CompareExchangeWeak)
    } else {
        None
    }
}

fn image_sampled_scalar_type(ctx: &Ctx, image: Word) -> Option<Word> {
    let mut ty = value_result_type(ctx, image)?;
    let def = type_def_of(ctx, ty)?;
    if def.class.opcode == Op::TypePointer {
        ty = match def.operands.get(1)? {
            Operand::IdRef(pt) => *pt,
            _ => return None,
        };
    }
    let img_def = type_def_of(ctx, ty)?;
    if img_def.class.opcode != Op::TypeImage {
        return None;
    }
    match img_def.operands.first()? {
        Operand::IdRef(sampled) => Some(*sampled),
        _ => None,
    }
}

fn scalar_int_width(ctx: &Ctx, ty: Word) -> Option<u32> {
    let def = type_def_of(ctx, ty)?;
    if def.class.opcode != Op::TypeInt {
        return None;
    }
    match def.operands.first() {
        Some(Operand::LiteralBit32(bits)) => Some(*bits),
        _ => None,
    }
}

fn coerce_to_scalar_type(
    ctx: &mut Ctx,
    val: Word,
    val_ty: Word,
    target_ty: Word,
    out: &mut Vec<Instruction>,
) -> Word {
    if val_ty == target_ty {
        return val;
    }
    let cast = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::Bitcast,
        Some(target_ty),
        Some(cast),
        vec![Operand::IdRef(val)],
    ));
    cast
}

fn extract_atomic_scalar(
    ctx: &mut Ctx,
    name: &str,
    arg: Word,
    target_ty: Word,
    target_bits: u32,
    out: &mut Vec<Instruction>,
) -> Result<Word, String> {
    let arg_ty = value_result_type(ctx, arg).ok_or_else(|| format!("{name} value untyped"))?;
    match resolve::integer_shape(ctx, arg_ty) {
        Some((bits, 1)) if bits == target_bits => {
            Ok(coerce_to_scalar_type(ctx, arg, arg_ty, target_ty, out))
        }
        Some((bits, 4)) if bits == target_bits => {
            let elem_ty = type_def_of(ctx, arg_ty)
                .and_then(|d| match d.operands.first() {
                    Some(Operand::IdRef(e)) => Some(*e),
                    _ => None,
                })
                .unwrap_or(target_ty);
            let extracted = ctx.module.fresh_id();
            out.push(Instruction::new(
                Op::CompositeExtract,
                Some(elem_ty),
                Some(extracted),
                vec![Operand::IdRef(arg), Operand::LiteralBit32(0)],
            ));
            Ok(coerce_to_scalar_type(ctx, extracted, elem_ty, target_ty, out))
        }
        _ => Err(format!(
            "{name} value must be a scalar or four-lane i{target_bits} integer"
        )),
    }
}

fn pack_atomic_result(
    ctx: &mut Ctx,
    name: &str,
    res: Word,
    rty: Word,
    scalar_val: Word,
    scalar_ty: Word,
    target_bits: u32,
    out: &mut Vec<Instruction>,
) -> Result<(), String> {
    match resolve::integer_shape(ctx, rty) {
        Some((bits, 1)) if bits == target_bits => {
            if rty == scalar_ty {
                out.push(Instruction::new(
                    Op::CopyObject,
                    Some(rty),
                    Some(res),
                    vec![Operand::IdRef(scalar_val)],
                ));
            } else {
                out.push(Instruction::new(
                    Op::Bitcast,
                    Some(rty),
                    Some(res),
                    vec![Operand::IdRef(scalar_val)],
                ));
            }
            Ok(())
        }
        Some((bits, 4)) if bits == target_bits => {
            let elem_ty = type_def_of(ctx, rty)
                .and_then(|d| match d.operands.first() {
                    Some(Operand::IdRef(e)) => Some(*e),
                    _ => None,
                })
                .unwrap_or(scalar_ty);
            let lane0 = coerce_to_scalar_type(ctx, scalar_val, scalar_ty, elem_ty, out);
            let undefined = ctx.module.fresh_id();
            out.push(Instruction::new(Op::Undef, Some(rty), Some(undefined), vec![]));
            out.push(Instruction::new(
                Op::CompositeInsert,
                Some(rty),
                Some(res),
                vec![
                    Operand::IdRef(lane0),
                    Operand::IdRef(undefined),
                    Operand::LiteralBit32(0),
                ],
            ));
            Ok(())
        }
        _ => Err(format!(
            "{name} result type must be scalar or four-lane i{target_bits}"
        )),
    }
}

/// Lower Metal 3.1/3.2 storage-texture atomic intrinsics (`air.atomic_*_explicit_texture_<dim>`)
/// to `OpImageTexelPointer` + `OpAtomic*`. Supports 1D/1D_array/2D/2D_array/3D/buffer_1d, signed
/// and unsigned 32/64-bit scalar atomic formats (`R32ui`, `R32i`, `R64ui`, `R64i`), optional
/// integer coordinate offsets, and both 4-lane vector and scalar AIR operand/result ABIs.
pub(in crate::passes) fn lower_atomic_texture(
    ctx: &mut Ctx,
    name: &str,
    res: Option<Word>,
    rty: Option<Word>,
    args: &[Word],
) -> Result<Vec<Instruction>, String> {
    let op_kind = classify_texture_atomic(name)
        .ok_or_else(|| format!("unsupported texture atomic intrinsic: {name}"))?;
    let (dim, arrayed) = intrinsic_texture_shape(name)
        .ok_or_else(|| format!("unsupported texture atomic shape: {name}"))?;
    if args.len() < 4 {
        return Err(format!("{name} has too few operands ({})", args.len()));
    }

    let mut image = resolve_image_value(ctx, args[0]);
    if !image_is_storage(ctx, image) {
        image = recovered_image_for_private_operand(ctx, image, name, ImageOperandUse::Storage)
            .ok_or_else(|| format!("{name} on non-storage image id {image}"))?;
    }
    let (_, _, comp) = image_shape_or_recorded(ctx, image);
    if !matches!(
        comp,
        crate::passes::ImageComp::Uint | crate::passes::ImageComp::Sint
    ) {
        return Err(format!("{name} requires an integer storage image"));
    }
    ctx.require_runtime_storage_image_use(image, RuntimeStorageImageUse::Atomic)?;
    let image_pointer = if value_is_pointer(ctx, image) {
        image
    } else {
        value_inst(ctx, image)
            .filter(|instruction| instruction.class.opcode == Op::Load)
            .and_then(|instruction| instruction.operands.first())
            .and_then(|operand| match operand {
                Operand::IdRef(pointer) => Some(*pointer),
                _ => None,
            })
            .ok_or_else(|| format!("{name} image has no descriptor pointer"))?
    };

    let scalar_ty = image_sampled_scalar_type(ctx, image_pointer).unwrap_or_else(|| match comp {
        crate::passes::ImageComp::Sint => ctx.ty_sint(),
        _ => ctx.ty_uint(),
    });
    let target_bits = scalar_int_width(ctx, scalar_ty)
        .ok_or_else(|| format!("{name} image sampled type is not an integer"))?;

    let mut out = Vec::new();
    let (coord0, coord_ty) =
        coerce_image_coord32_typed(ctx, args[1], &mut out, "texture atomic coordinate")?;
    let (layer, rest) = if arrayed {
        (Some(args[2]), &args[3..])
    } else {
        (None, &args[2..])
    };

    let (offset_arg, payload_args) = match op_kind {
        TextureAtomicOp::Load => match rest.len() {
            2 => (None, &rest[..0]),
            3 => (Some(rest[0]), &rest[1..1]),
            _ => return Err(format!("{name} unexpected operand count {}", args.len())),
        },
        TextureAtomicOp::CompareExchangeWeak => match rest.len() {
            5 => (None, &rest[..2]),
            6 => (Some(rest[0]), &rest[1..3]),
            _ => return Err(format!("{name} unexpected operand count {}", args.len())),
        },
        _ => match rest.len() {
            3 => (None, &rest[..1]),
            4 => (Some(rest[0]), &rest[1..2]),
            _ => return Err(format!("{name} unexpected operand count {}", args.len())),
        },
    };

    let spatial_coord = if let Some(off_raw) = offset_arg {
        let (offset, offset_ty) =
            coerce_image_coord32_typed(ctx, off_raw, &mut out, "texture atomic offset")?;
        if offset_ty != coord_ty {
            return Err(format!("{name} coordinate and offset shapes differ"));
        }
        let added = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::IAdd,
            Some(coord_ty),
            Some(added),
            vec![Operand::IdRef(coord0), Operand::IdRef(offset)],
        ));
        added
    } else {
        coord0
    };
    let final_coord = if arrayed || dim == Dim::DimCube {
        build_fetch_coord(ctx, dim, arrayed, spatial_coord, layer, &mut out)?
    } else {
        spatial_coord
    };

    let pointer_ty = ctx.ty_ptr(StorageClass::Image, scalar_ty);
    let pointer = ctx.module.fresh_id();
    let sample = ctx.const_uint(0);
    out.push(Instruction::new(
        Op::ImageTexelPointer,
        Some(pointer_ty),
        Some(pointer),
        vec![
            Operand::IdRef(image_pointer),
            Operand::IdRef(final_coord),
            Operand::IdRef(sample),
        ],
    ));

    let scope = ctx.const_uint(Scope::Device as u32);
    let semantics = ctx.const_uint(MemorySemantics::RELAXED.bits());
    let is_signed = comp == crate::passes::ImageComp::Sint || name.contains(".s.");

    match op_kind {
        TextureAtomicOp::Store => {
            let value =
                extract_atomic_scalar(ctx, name, payload_args[0], scalar_ty, target_bits, &mut out)?;
            out.push(Instruction::new(
                Op::AtomicStore,
                None,
                None,
                vec![
                    Operand::IdRef(pointer),
                    Operand::IdScope(scope),
                    Operand::IdMemorySemantics(semantics),
                    Operand::IdRef(value),
                ],
            ));
            return Ok(out);
        }
        TextureAtomicOp::Load => {
            let res = res.ok_or_else(|| format!("{name} has no result"))?;
            let rty = rty.ok_or_else(|| format!("{name} has no result type"))?;
            let direct = rty == scalar_ty;
            let loaded = if direct { res } else { ctx.module.fresh_id() };
            out.push(Instruction::new(
                Op::AtomicLoad,
                Some(scalar_ty),
                Some(loaded),
                vec![
                    Operand::IdRef(pointer),
                    Operand::IdScope(scope),
                    Operand::IdMemorySemantics(semantics),
                ],
            ));
            if !direct {
                pack_atomic_result(ctx, name, res, rty, loaded, scalar_ty, target_bits, &mut out)?;
            }
            return Ok(out);
        }
        TextureAtomicOp::CompareExchangeWeak => {
            let res = res.ok_or_else(|| format!("{name} has no result"))?;
            let rty = rty.ok_or_else(|| format!("{name} has no result type"))?;
            let expected_arg = payload_args[0];
            let desired =
                extract_atomic_scalar(ctx, name, payload_args[1], scalar_ty, target_bits, &mut out)?;

            let (expected_ptr_info, expected_scalar) = if value_is_pointer(ctx, expected_arg) {
                let ptr_ty = value_result_type(ctx, expected_arg)
                    .ok_or_else(|| format!("{name} expected pointer untyped"))?;
                let pointee_ty = match type_def_of(ctx, ptr_ty) {
                    Some(def) if def.class.opcode == Op::TypePointer => match def.operands.get(1) {
                        Some(Operand::IdRef(pt)) => *pt,
                        _ => return Err(format!("{name} malformed expected pointer")),
                    },
                    _ => return Err(format!("{name} expected operand is not a pointer")),
                };
                let loaded_exp = ctx.module.fresh_id();
                out.push(Instruction::new(
                    Op::Load,
                    Some(pointee_ty),
                    Some(loaded_exp),
                    vec![Operand::IdRef(expected_arg)],
                ));
                let scalar = match resolve::integer_shape(ctx, pointee_ty) {
                    Some((bits, 1)) if bits == target_bits => {
                        coerce_to_scalar_type(ctx, loaded_exp, pointee_ty, scalar_ty, &mut out)
                    }
                    Some((bits, 4)) if bits == target_bits => {
                        let elem_ty = type_def_of(ctx, pointee_ty)
                            .and_then(|d| match d.operands.first() {
                                Some(Operand::IdRef(e)) => Some(*e),
                                _ => None,
                            })
                            .unwrap_or(scalar_ty);
                        let extracted = ctx.module.fresh_id();
                        out.push(Instruction::new(
                            Op::CompositeExtract,
                            Some(elem_ty),
                            Some(extracted),
                            vec![Operand::IdRef(loaded_exp), Operand::LiteralBit32(0)],
                        ));
                        coerce_to_scalar_type(ctx, extracted, elem_ty, scalar_ty, &mut out)
                    }
                    _ => {
                        return Err(format!(
                            "{name} expected pointee must be scalar or v4 i{target_bits}"
                        ));
                    }
                };
                (Some((expected_arg, pointee_ty)), scalar)
            } else {
                let scalar = extract_atomic_scalar(
                    ctx,
                    name,
                    expected_arg,
                    scalar_ty,
                    target_bits,
                    &mut out,
                )?;
                (None, scalar)
            };

            let observed = ctx.module.fresh_id();
            out.push(Instruction::new(
                Op::AtomicCompareExchange,
                Some(scalar_ty),
                Some(observed),
                vec![
                    Operand::IdRef(pointer),
                    Operand::IdScope(scope),
                    Operand::IdMemorySemantics(semantics),
                    Operand::IdMemorySemantics(semantics),
                    Operand::IdRef(desired),
                    Operand::IdRef(expected_scalar),
                ],
            ));

            if let Some((exp_ptr, pointee_ty)) = expected_ptr_info {
                let to_store = if pointee_ty == scalar_ty {
                    observed
                } else {
                    let packed = ctx.module.fresh_id();
                    pack_atomic_result(
                        ctx,
                        name,
                        packed,
                        pointee_ty,
                        observed,
                        scalar_ty,
                        target_bits,
                        &mut out,
                    )?;
                    packed
                };
                out.push(Instruction::new(
                    Op::Store,
                    None,
                    None,
                    vec![Operand::IdRef(exp_ptr), Operand::IdRef(to_store)],
                ));
            }

            if type_def_of(ctx, rty).is_some_and(|d| d.class.opcode == Op::TypeBool) {
                out.push(Instruction::new(
                    Op::IEqual,
                    Some(rty),
                    Some(res),
                    vec![Operand::IdRef(observed), Operand::IdRef(expected_scalar)],
                ));
            } else {
                pack_atomic_result(ctx, name, res, rty, observed, scalar_ty, target_bits, &mut out)?;
            }
            return Ok(out);
        }
        _ => {}
    }

    let res = res.ok_or_else(|| format!("{name} has no result"))?;
    let rty = rty.ok_or_else(|| format!("{name} has no result type"))?;
    let value =
        extract_atomic_scalar(ctx, name, payload_args[0], scalar_ty, target_bits, &mut out)?;
    let atomic_op = match op_kind {
        TextureAtomicOp::Add => Op::AtomicIAdd,
        TextureAtomicOp::Sub => Op::AtomicISub,
        TextureAtomicOp::Min => {
            if is_signed {
                Op::AtomicSMin
            } else {
                Op::AtomicUMin
            }
        }
        TextureAtomicOp::Max => {
            if is_signed {
                Op::AtomicSMax
            } else {
                Op::AtomicUMax
            }
        }
        TextureAtomicOp::And => Op::AtomicAnd,
        TextureAtomicOp::Or => Op::AtomicOr,
        TextureAtomicOp::Xor => Op::AtomicXor,
        TextureAtomicOp::Exchange => Op::AtomicExchange,
        TextureAtomicOp::Load
        | TextureAtomicOp::Store
        | TextureAtomicOp::CompareExchangeWeak => unreachable!(),
    };
    let direct = rty == scalar_ty;
    let previous = if direct { res } else { ctx.module.fresh_id() };
    out.push(Instruction::new(
        atomic_op,
        Some(scalar_ty),
        Some(previous),
        vec![
            Operand::IdRef(pointer),
            Operand::IdScope(scope),
            Operand::IdMemorySemantics(semantics),
            Operand::IdRef(value),
        ],
    ));
    if !direct {
        pack_atomic_result(ctx, name, res, rty, previous, scalar_ty, target_bits, &mut out)?;
    }
    Ok(out)
}
