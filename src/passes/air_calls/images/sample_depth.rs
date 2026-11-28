//! Depth sampling and comparison lowering.

use super::*;

/// Lower `air.sample_depth_<dim>.f32` without comparison and return its depth component.
pub(in crate::passes) fn lower_sample_depth(
    ctx: &mut Ctx,
    name: &str,
    res: Option<Word>,
    rty: Option<Word>,
    args: &[Word],
    v4: Word,
) -> Result<Vec<Instruction>, String> {
    let (res, rty) = match (res, rty) {
        (Some(r), Some(t)) => (r, t),
        _ => return Err("air.sample_depth has no result".into()),
    };
    if args.len() < 4 {
        return Err("air.sample_depth missing texture/sampler/coord".into());
    }
    let sparse = is_sparse_texture_call(ctx, name, res, rty);
    let (mut img, samp, coord) = (resolve_image_value(ctx, args[0]), args[1], args[3]);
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
    let (img_ty, dim, arrayed, comp) =
        sampled_operand_image_info(ctx, img, fallback_dim, fallback_arrayed, fallback_comp);
    if comp != crate::passes::ImageComp::Float {
        return Err("air.sample_depth on non-float texture".into());
    }
    let zero_lod = ctx.const_uint(0);
    let coord =
        normalize_sampler_coordinate(ctx, samp, img, dim, arrayed, coord, zero_lod, &mut out)?;
    let mut sample_args = vec![args[0], args[1], coord];
    if arrayed {
        sample_args.push(
            args.get(4)
                .copied()
                .ok_or("air.sample_depth array texture missing layer")?,
        );
        sample_args.extend_from_slice(&args[5..]);
    } else {
        sample_args.extend_from_slice(&args[4..]);
    }
    validate_cube_sample_operands(ctx, dim, arrayed, &sample_args)?;
    let derivative_dims = if dim == Dim::DimCube {
        3
    } else {
        sample_spatial_dims(dim).unwrap_or(0)
    };
    let grad = sample_gradient_pair(ctx, name, arrayed, &sample_args, derivative_dims)?;
    let pixel_state = (!ctx.normalized_sampler_coordinates)
        .then(|| ctx.sampler_states.get(&samp).copied())
        .flatten()
        .filter(|state| state.uses_pixel_coordinates());
    let resident_bool;
    let color = if let Some(state) = pixel_state {
        if grad.is_some() {
            return Err("pixel-coordinate depth gradients are unsupported".into());
        }
        // These emulations fetch one mip level, so the level the call names is the one to fetch.
        // The base level is the fallback for a call that names none, not the answer for all of
        // them -- this is the same read the colour pixel-coordinate path makes.
        let lod = match find_sample_lod(ctx, arrayed, &sample_args, &mut out) {
            Some(lod) => sample_lod_to_fetch_lod(ctx, lod, &mut out)?,
            None => ctx.const_uint(0),
        };
        if state.uses_linear_filter() && matches!(dim, Dim::Dim1D | Dim::Dim2D | Dim::Dim3D) {
            let (fetched, res_b) = lower_pixel_linear_sample_maybe_sparse(
                ctx,
                state,
                img,
                dim,
                arrayed,
                coord,
                &sample_args,
                lod,
                v4,
                sparse,
                &mut out,
            )?;
            resident_bool = res_b;
            fetched
        } else if state.uses_pixel_nearest() {
            let fetch = build_pixel_fetch_coord(
                ctx,
                state,
                img,
                dim,
                arrayed,
                coord,
                &sample_args,
                lod,
                &mut out,
            )?;
            let (fetched, res_b) =
                push_image_read_or_fetch_maybe_sparse(ctx, &mut out, img, fetch.coord, Some(lod), v4, sparse)?;
            if let Some(in_bounds) = fetch.in_bounds {
                resident_bool = guard_residency_in_bounds(ctx, &mut out, res_b, in_bounds);
                let guarded = ctx.module.fresh_id();
                let zero = const_null_of(ctx, v4);
                out.push(Instruction::new(
                    Op::Select,
                    Some(v4),
                    Some(guarded),
                    vec![
                        Operand::IdRef(in_bounds),
                        Operand::IdRef(fetched),
                        Operand::IdRef(zero),
                    ],
                ));
                guarded
            } else {
                resident_bool = res_b;
                fetched
            }
        } else {
            return Err(format!(
                "pixel-coordinate depth sampling does not support {dim:?} with {:?} filtering",
                state.min_filter
            ));
        }
    } else {
        let si_ty = ctx.ty_sampled_image(img_ty);
        let si = ctx.module.fresh_id();
        let samp = valid_sampler_value(ctx, samp, &mut out)?;
        out.push(Instruction::new(
            Op::SampledImage,
            Some(si_ty),
            Some(si),
            vec![Operand::IdRef(img), Operand::IdRef(samp)],
        ));
        // Depth-sample AIR has an extra scalar ABI operand before its spatial coordinate:
        // texture, sampler, control, coord, then layer for arrayed images. Ordinary color samples
        // put coord/layer at operands 2/3, so preserve the depth ABI explicitly.
        let mut coord_for_sample = if arrayed {
            let layer = args[4];
            let spatial = match dim {
                Dim::Dim1D => 1,
                Dim::Dim2D => 2,
                Dim::DimCube | Dim::Dim3D => 3,
                _ => return Err("air.sample_depth unsupported arrayed dimension".into()),
            };
            build_arrayed_sample_coord(ctx, spatial, coord, layer, &mut out)?
        } else {
            coord
        };
        // The level and offset slots are the colour ABI's, and `sample_args` is already that
        // shape: every one of these readers starts scanning past `(texture, sampler, coord)` plus
        // the layer, which is exactly where the depth ABI's control operand has been dropped. A
        // depth `sample()` that names `level(n)` or a pixel offset means them, so read them here
        // rather than sampling implicitly at the untouched coordinate.
        let level = if grad.is_some() {
            None
        } else {
            find_sample_level(ctx, arrayed, &sample_args, &mut out)
        };
        let spatial = sample_spatial_dims(dim);
        let (const_offset, dynamic_offset) = match spatial {
            Some(spatial) => {
                let (const_offset, dynamic_offset) =
                    sample_const_or_dynamic_offset(ctx, arrayed, &sample_args, spatial as u32)?;
                let const_offset = const_offset.and_then(|offset| {
                    if offset.iter().all(|delta| *delta == 0) {
                        None
                    } else {
                        Some(const_sint_vec(ctx, &offset))
                    }
                });
                (const_offset, dynamic_offset)
            }
            None => (None, None),
        };
        if let (Some(spatial), Some(offset)) = (spatial, dynamic_offset) {
            coord_for_sample = apply_dynamic_sample_offset(
                ctx,
                img,
                arrayed,
                coord_for_sample,
                offset,
                spatial,
                &mut out,
            )?;
        }
        let (color, sample_inst_id, res_b) = push_image_sample_maybe_sparse(
            ctx,
            &mut out,
            v4,
            si,
            coord_for_sample,
            None,
            level,
            false,
            const_offset,
            grad,
            sparse,
        );
        resident_bool = res_b;
        record_source_sample_coordinate(ctx, &out, sample_inst_id, args[3]);
        color
    };
    let depth = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::CompositeExtract,
        Some(ctx.ty_float()),
        Some(depth),
        vec![Operand::IdRef(color), Operand::LiteralBit32(0)],
    ));

    let rdef = type_def_of(ctx, rty);
    let is_struct = rdef
        .as_ref()
        .map(|d| d.class.opcode == Op::TypeStruct)
        .unwrap_or(false);
    if is_struct {
        let res_field = encode_residency_member(ctx, &mut out, rdef.as_ref(), resident_bool);
        out.push(Instruction::new(
            Op::CompositeConstruct,
            Some(rty),
            Some(res),
            vec![Operand::IdRef(depth), Operand::IdRef(res_field)],
        ));
    } else {
        out.push(Instruction::new(
            Op::CopyObject,
            Some(rty),
            Some(res),
            vec![Operand::IdRef(depth)],
        ));
    }
    Ok(out)
}

/// Lower normalized depth comparison through the sampler's actual comparison operation.
/// Pixel-coordinate samplers retain the fetch-based coordinate emulation.
pub(in crate::passes) fn lower_sample_compare_depth(
    ctx: &mut Ctx,
    name: &str,
    res: Option<Word>,
    rty: Option<Word>,
    args: &[Word],
    v4: Word,
) -> Result<Vec<Instruction>, String> {
    let (res, rty) = match (res, rty) {
        (Some(r), Some(t)) => (r, t),
        _ => return Err("air.sample_compare_depth has no result".into()),
    };
    if args.len() < 5 {
        return Err("air.sample_compare_depth missing texture/sampler/coord/reference".into());
    }
    let sparse = is_sparse_texture_call(ctx, name, res, rty);
    let (mut img, samp, coord) = (resolve_image_value(ctx, args[0]), args[1], args[3]);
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
    let (img_ty, dim, arrayed, comp) =
        sampled_operand_image_info(ctx, img, fallback_dim, fallback_arrayed, fallback_comp);
    if comp != crate::passes::ImageComp::Float {
        return Err("air.sample_compare_depth on non-float texture".into());
    }
    let zero_lod = ctx.const_uint(0);
    let coord =
        normalize_sampler_coordinate(ctx, samp, img, dim, arrayed, coord, zero_lod, &mut out)?;
    // Compare-depth uses the depth-sample ABI, not the ordinary color-sample ABI:
    // texture, sampler, control, spatial coord, [array layer], reference, flags...
    let (mut coord_for_sample, reference) = if arrayed {
        let layer = args
            .get(4)
            .copied()
            .ok_or("air.sample_compare_depth array texture missing layer")?;
        let reference = args
            .get(5)
            .copied()
            .ok_or("air.sample_compare_depth array texture missing reference")?;
        let spatial = match dim {
            Dim::Dim1D => 1,
            Dim::Dim2D => 2,
            Dim::DimCube | Dim::Dim3D => 3,
            _ => return Err("air.sample_compare_depth unsupported arrayed dimension".into()),
        };
        (
            build_arrayed_sample_coord(ctx, spatial, coord, layer, &mut out)?,
            reference,
        )
    } else {
        (coord, args[4])
    };
    let float_ty = ctx.ty_float();
    let bool_ty = ctx.ty_bool();
    let sampler_state = ctx.sampler_states.get(&samp).copied();
    // The flag operands past the reference are the colour ABI's, so restate them in the colour
    // shape once and let both arms below read them the way the colour path does.
    let mut sample_args = vec![args[0], args[1], coord];
    let trailing = if arrayed {
        sample_args.push(args[4]);
        args.get(6..).unwrap_or_default()
    } else {
        args.get(5..).unwrap_or_default()
    };
    sample_args.extend_from_slice(trailing);
    if name.split('.').any(|token| token.ends_with("_grad")) {
        return Err("macOS depth comparison does not support gradients".into());
    }
    match classify_sample_level(ctx, arrayed, &sample_args) {
        Some(SampleLevel::Explicit(lod)) if !float_operand_is_constant_zero(ctx, lod) => {
            return Err("macOS depth comparison requires level(0)".into());
        }
        Some(SampleLevel::Bias(_)) => {
            return Err("macOS depth comparison does not support bias".into());
        }
        _ => {}
    }
    validate_cube_sample_operands(ctx, dim, arrayed, &sample_args)?;
    let pixel_state = (!ctx.normalized_sampler_coordinates)
        .then_some(sampler_state)
        .flatten()
        .filter(|state| state.uses_pixel_coordinates());
    let resident_bool;
    let sampled = if let Some(state) = pixel_state {
        let lod = match find_sample_lod(ctx, arrayed, &sample_args, &mut out) {
            Some(lod) => sample_lod_to_fetch_lod(ctx, lod, &mut out)?,
            None => ctx.const_uint(0),
        };
        if state.uses_linear_filter() && matches!(dim, Dim::Dim2D | Dim::Dim3D) {
            let (fetched, res_b) = lower_pixel_linear_sample_maybe_sparse(
                ctx,
                state,
                img,
                dim,
                arrayed,
                coord,
                &sample_args,
                lod,
                v4,
                sparse,
                &mut out,
            )?;
            resident_bool = res_b;
            fetched
        } else if state.uses_pixel_nearest() {
            let fetch = build_pixel_fetch_coord(
                ctx,
                state,
                img,
                dim,
                arrayed,
                coord,
                &sample_args,
                lod,
                &mut out,
            )?;
            let (fetched, res_b) = push_image_read_or_fetch_maybe_sparse(
                ctx,
                &mut out,
                img,
                fetch.coord,
                Some(lod),
                v4,
                sparse,
            )?;
            if let Some(in_bounds) = fetch.in_bounds {
                resident_bool = guard_residency_in_bounds(ctx, &mut out, res_b, in_bounds);
                let guarded = ctx.module.fresh_id();
                let zero_color = const_null_of(ctx, v4);
                out.push(Instruction::new(
                    Op::Select,
                    Some(v4),
                    Some(guarded),
                    vec![
                        Operand::IdRef(in_bounds),
                        Operand::IdRef(fetched),
                        Operand::IdRef(zero_color),
                    ],
                ));
                guarded
            } else {
                resident_bool = res_b;
                fetched
            }
        } else {
            return Err(format!(
                "pixel-coordinate depth comparison does not support {dim:?} with {:?} filtering",
                state.min_filter
            ));
        }
    } else {
        let si_ty = ctx.ty_sampled_image(img_ty);
        let si = ctx.module.fresh_id();
        let valid_sampler = valid_sampler_value(ctx, samp, &mut out)?;
        out.push(Instruction::new(
            Op::SampledImage,
            Some(si_ty),
            Some(si),
            vec![Operand::IdRef(img), Operand::IdRef(valid_sampler)],
        ));
        // A shadow tap that names a pixel offset means it: the whole point of a PCF cross is that
        // the taps read different texels. Dropping it made every tap read the same one.
        let level = find_sample_level(ctx, arrayed, &sample_args, &mut out);
        let spatial = sample_spatial_dims(dim);
        let (const_offset, dynamic_offset) = match spatial {
            Some(spatial) => {
                let (const_offset, dynamic_offset) =
                    sample_const_or_dynamic_offset(ctx, arrayed, &sample_args, spatial as u32)?;
                let const_offset = const_offset.and_then(|offset| {
                    if offset.iter().all(|delta| *delta == 0) {
                        None
                    } else {
                        Some(const_sint_vec(ctx, &offset))
                    }
                });
                (const_offset, dynamic_offset)
            }
            None => (None, None),
        };
        if let (Some(spatial), Some(offset)) = (spatial, dynamic_offset) {
            coord_for_sample = apply_dynamic_sample_offset(
                ctx,
                img,
                arrayed,
                coord_for_sample,
                offset,
                spatial,
                &mut out,
            )?;
        }
        let (shadow, sample_inst_id, res_b) = push_image_sample_maybe_sparse(
            ctx,
            &mut out,
            float_ty,
            si,
            coord_for_sample,
            Some(reference),
            level,
            false,
            const_offset,
            None,
            sparse,
        );
        resident_bool = res_b;
        record_source_sample_coordinate(ctx, &out, sample_inst_id, args[3]);
        shadow
    };
    let shadow = if let Some(state) = pixel_state {
        let depth = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::CompositeExtract,
            Some(float_ty),
            Some(depth),
            vec![Operand::IdRef(sampled), Operand::LiteralBit32(0)],
        ));
        let passed = match state.compare_function {
            crate::reflect::SamplerCompareFunction::None
            | crate::reflect::SamplerCompareFunction::Never => ctx.const_bool_of(bool_ty, false),
            crate::reflect::SamplerCompareFunction::Always => ctx.const_bool_of(bool_ty, true),
            compare => {
                let passed = ctx.module.fresh_id();
                let opcode = match compare {
                    crate::reflect::SamplerCompareFunction::Less => Op::FOrdLessThan,
                    crate::reflect::SamplerCompareFunction::LessEqual => Op::FOrdLessThanEqual,
                    crate::reflect::SamplerCompareFunction::Greater => Op::FOrdGreaterThan,
                    crate::reflect::SamplerCompareFunction::GreaterEqual => {
                        Op::FOrdGreaterThanEqual
                    }
                    crate::reflect::SamplerCompareFunction::Equal => Op::FOrdEqual,
                    crate::reflect::SamplerCompareFunction::NotEqual => Op::FOrdNotEqual,
                    crate::reflect::SamplerCompareFunction::None
                    | crate::reflect::SamplerCompareFunction::Always
                    | crate::reflect::SamplerCompareFunction::Never => unreachable!(),
                };
                // Metal compares the incoming reference (the new value) against the sampled depth
                // (the existing value), matching MTLCompareFunction's ordering contract.
                out.push(Instruction::new(
                    opcode,
                    Some(bool_ty),
                    Some(passed),
                    vec![Operand::IdRef(reference), Operand::IdRef(depth)],
                ));
                passed
            }
        };
        let shadow = ctx.module.fresh_id();
        let one = ctx.const_float(1.0);
        let zero = ctx.const_float(0.0);
        out.push(Instruction::new(
            Op::Select,
            Some(float_ty),
            Some(shadow),
            vec![
                Operand::IdRef(passed),
                Operand::IdRef(one),
                Operand::IdRef(zero),
            ],
        ));
        shadow
    } else {
        sampled
    };

    let rdef = type_def_of(ctx, rty);
    let is_struct = rdef
        .as_ref()
        .map(|d| d.class.opcode == Op::TypeStruct)
        .unwrap_or(false);
    if is_struct {
        let res_field = encode_residency_member(ctx, &mut out, rdef.as_ref(), resident_bool);
        out.push(Instruction::new(
            Op::CompositeConstruct,
            Some(rty),
            Some(res),
            vec![Operand::IdRef(shadow), Operand::IdRef(res_field)],
        ));
    } else {
        out.push(Instruction::new(
            Op::CopyObject,
            Some(rty),
            Some(res),
            vec![Operand::IdRef(shadow)],
        ));
    }
    Ok(out)
}

/// Which of Metal's two mip-level spellings the AIR level slot holds.
///
/// `sample()` takes `level(l)` or `bias(b)` in the same argument position and AIR encodes both in
/// the same slot, so the slot alone does not say which one the shader wrote.
#[derive(Clone, Copy)]
pub(in crate::passes) enum SampleLevel {
    /// `level(l)`: the level to sample, replacing the one derivatives would give.
    Explicit(Word),
    /// `bias(b)`: an offset added to the level derivatives give, so it needs them to exist.
    Bias(Word),
}

/// Read the AIR level slot without emitting anything.
///
/// Ordinary AIR sample forms put coord at arg[2]. Arrayed forms consume arg[3] as the layer, so a
/// scalar float after that is the slot. The slot is always present: AIR passes a zero placeholder
/// for a plain `sample()` and states whether it is a level in the `i1` immediately before it.
/// Reading the float without the flag turned every implicit-LOD sample into an explicit level 0,
/// which is a different mip whenever the sampler filters mips; reading the flag without the float
/// drops the bias a `sample(..., bias(b))` put there.
fn classify_sample_level(ctx: &Ctx, arrayed: bool, args: &[Word]) -> Option<SampleLevel> {
    let start = if arrayed { 4 } else { 3 };
    let rest = args.get(start..)?;
    let (offset, &slot) = rest
        .iter()
        .enumerate()
        .find(|(_, arg)| scalar_float_width(ctx, **arg).is_some())?;
    // No flag means this family encodes neither spelling in that position, so the float the search
    // found belongs to something else -- `sample_compare` puts its compare value and a scalar-coord
    // gradient form puts its derivatives where a scalar float would be found. Neither is a level and
    // neither is a bias.
    if !sample_level_flag(ctx, args, start + offset)? {
        // The zero placeholder AIR writes for a plain `sample()` is the identity bias. Naming it
        // would put an image operand on every sample in the corpus and change nothing.
        if float_operand_is_constant_zero(ctx, slot) {
            return None;
        }
        return Some(SampleLevel::Bias(slot));
    }
    Some(SampleLevel::Explicit(slot))
}

/// The AIR level slot, widened to the `f32` SPIR-V image operands take.
pub(in crate::passes) fn find_sample_level(
    ctx: &mut Ctx,
    arrayed: bool,
    args: &[Word],
    out: &mut Vec<Instruction>,
) -> Option<SampleLevel> {
    match classify_sample_level(ctx, arrayed, args)? {
        SampleLevel::Explicit(lod) => sample_lod_as_f32(ctx, lod, out).map(SampleLevel::Explicit),
        SampleLevel::Bias(bias) => sample_lod_as_f32(ctx, bias, out).map(SampleLevel::Bias),
    }
}

/// The AIR level slot when it holds an explicit level.
///
/// The emulated sampling paths fetch a single level, so they have nowhere to put a bias: they read
/// the level the same way and otherwise fall back to the base level, as they already did before the
/// slot was classified at all.
pub(in crate::passes) fn find_sample_lod(
    ctx: &mut Ctx,
    arrayed: bool,
    args: &[Word],
    out: &mut Vec<Instruction>,
) -> Option<Word> {
    match classify_sample_level(ctx, arrayed, args)? {
        SampleLevel::Explicit(lod) => sample_lod_as_f32(ctx, lod, out),
        SampleLevel::Bias(_) => None,
    }
}

/// Whether `value` is a float constant of exactly positive zero.
fn float_operand_is_constant_zero(ctx: &Ctx, value: Word) -> bool {
    let Some(def) = value_def_instruction(ctx, value) else {
        return false;
    };
    match def.class.opcode {
        Op::ConstantNull => true,
        Op::Constant => matches!(def.operands.first(), Some(Operand::LiteralBit32(0))),
        _ => false,
    }
}

/// What AIR states about the level slot at `index`: `Some(true)` a level, `Some(false)` a bias, and
/// `None` that this family says nothing there at all.
///
/// The flag is the `i1` immediately before the slot in every sample family that has one -- with an
/// offset (`..., i1 has_offset, offset, i1 has_level, float level, float clamp, i32`) and without
/// (`..., i1 has_level, float level, float clamp, i32`). Compiling one MSL probe per sample form
/// confirms both shapes, and confirms that the families with no flag there put an unrelated scalar
/// float in reach of the search: `sample_compare` its compare value, a scalar-coordinate gradient
/// form its derivatives. Distinguishing "no flag" from "the flag says no" is what keeps those out.
fn sample_level_flag(ctx: &Ctx, args: &[Word], index: usize) -> Option<bool> {
    let &flag = index
        .checked_sub(1)
        .and_then(|previous| args.get(previous))?;
    let ty = value_result_type(ctx, flag)?;
    if type_def_of(ctx, ty).is_none_or(|def| def.class.opcode != Op::TypeBool) {
        return None;
    }
    // A non-constant flag would need one instruction to be two; nothing in the corpus has one, and
    // answering it with the explicit level is the conservative half (it is what AIR wrote there).
    Some(
        value_def_instruction(ctx, flag)
            .is_none_or(|def| !matches!(def.class.opcode, Op::ConstantFalse)),
    )
}

/// The bit width of `value` when it is a scalar float, else `None`.
fn scalar_float_width(ctx: &Ctx, value: Word) -> Option<u32> {
    let ty = value_result_type(ctx, value)?;
    let def = type_def_of(ctx, ty)?;
    if def.class.opcode != Op::TypeFloat {
        return None;
    }
    match def.operands.first() {
        Some(Operand::LiteralBit32(width)) => Some(*width),
        _ => None,
    }
}

pub(in crate::passes) fn sample_spatial_dims(dim: Dim) -> Option<usize> {
    match dim {
        Dim::Dim1D => Some(1),
        Dim::Dim2D => Some(2),
        Dim::Dim3D => Some(3),
        _ => None,
    }
}

pub(in crate::passes) fn validate_cube_sample_operands(
    ctx: &Ctx,
    dim: Dim,
    arrayed: bool,
    args: &[Word],
) -> Result<(), String> {
    if dim == Dim::DimCube {
        let start = if arrayed { 4 } else { 3 };
        if args.iter().skip(start).any(|arg| {
            value_result_type(ctx, *arg)
                .and_then(|ty| vector_type_shape(ctx, ty))
                .is_some_and(|(element, _)| {
                    type_def_of(ctx, element).is_some_and(|ty| ty.class.opcode == Op::TypeInt)
                })
        }) {
            return Err("cube sample has no offset overload".into());
        }
    }
    Ok(())
}

/// Emit a regular or sparse sample (`OpImageSample*` or `OpImageSparseSample*` +
/// `OpImageSparseTexelsResident`). Returns `(texel_id, sample_inst_id, Option<resident_bool>)`.
#[allow(clippy::too_many_arguments)]
pub(in crate::passes) fn push_image_sample_maybe_sparse(
    ctx: &mut Ctx,
    out: &mut Vec<Instruction>,
    result_ty: Word,
    sampled_image: Word,
    coord: Word,
    dref: Option<Word>,
    level: Option<SampleLevel>,
    force_lod0: bool,
    const_offset: Option<Word>,
    grad: Option<(Word, Word)>,
    sparse: bool,
) -> (Word, Word, Option<Word>) {
    let lod = if grad.is_some() {
        None
    } else {
        match level {
            Some(SampleLevel::Explicit(lod)) => Some(lod),
            _ => {
                // Implicit LOD needs the derivatives only a fragment invocation has. Metal's
                // `sample()` outside one reads the base level, so name it.
                (force_lod0 || !matches!(ctx.stage, Stage::Fragment)).then(|| ctx.const_float(0.0))
            }
        }
    };
    let bias = match level {
        Some(SampleLevel::Bias(bias)) if lod.is_none() && grad.is_none() => Some(bias),
        _ => None,
    };
    let mut operands = vec![Operand::IdRef(sampled_image), Operand::IdRef(coord)];
    if let Some(reference) = dref {
        operands.push(Operand::IdRef(reference));
    }
    let mut image_operands = spirv::ImageOperands::empty();
    if bias.is_some() {
        image_operands |= spirv::ImageOperands::BIAS;
    }
    if lod.is_some() {
        image_operands |= spirv::ImageOperands::LOD;
    }
    if grad.is_some() {
        image_operands |= spirv::ImageOperands::GRAD;
    }
    if const_offset.is_some() {
        image_operands |= spirv::ImageOperands::CONST_OFFSET;
    }
    if !image_operands.is_empty() {
        operands.push(Operand::ImageOperands(image_operands));
        if let Some(bias) = bias {
            operands.push(Operand::IdRef(bias));
        }
        if let Some(lod) = lod {
            operands.push(Operand::IdRef(lod));
        }
        if let Some((dx, dy)) = grad {
            operands.push(Operand::IdRef(dx));
            operands.push(Operand::IdRef(dy));
        }
        if let Some(offset) = const_offset {
            operands.push(Operand::IdRef(offset));
        }
    }
    let explicit = lod.is_some() || grad.is_some();
    if sparse {
        let sparse_ty = ctx.ty_sparse_result(result_ty);
        let sparse_id = ctx.module.fresh_id();
        out.push(Instruction::new(
            match (dref.is_some(), explicit) {
                (true, true) => Op::ImageSparseSampleDrefExplicitLod,
                (true, false) => Op::ImageSparseSampleDrefImplicitLod,
                (false, true) => Op::ImageSparseSampleExplicitLod,
                (false, false) => Op::ImageSparseSampleImplicitLod,
            },
            Some(sparse_ty),
            Some(sparse_id),
            operands,
        ));
        let (texel, resident_bool) = emit_sparse_unpack(ctx, out, sparse_id, result_ty);
        (texel, sparse_id, Some(resident_bool))
    } else {
        let result = ctx.module.fresh_id();
        out.push(Instruction::new(
            match (dref.is_some(), explicit) {
                (true, true) => Op::ImageSampleDrefExplicitLod,
                (true, false) => Op::ImageSampleDrefImplicitLod,
                (false, true) => Op::ImageSampleExplicitLod,
                (false, false) => Op::ImageSampleImplicitLod,
            },
            Some(result_ty),
            Some(result),
            operands,
        ));
        (result, result, None)
    }
}

pub(in crate::passes) fn sample_lod_as_f32(
    ctx: &mut Ctx,
    lod: Word,
    out: &mut Vec<Instruction>,
) -> Option<Word> {
    let ty = value_result_type(ctx, lod)?;
    let def = type_def_of(ctx, ty)?;
    if def.class.opcode != Op::TypeFloat {
        return None;
    }
    let width = match def.operands.first() {
        Some(Operand::LiteralBit32(w)) => *w,
        _ => return None,
    };
    if width == 32 {
        return Some(lod);
    }
    if width == 16 {
        let widened = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::FConvert,
            Some(ctx.ty_float()),
            Some(widened),
            vec![Operand::IdRef(lod)],
        ));
        return Some(widened);
    }
    None
}
