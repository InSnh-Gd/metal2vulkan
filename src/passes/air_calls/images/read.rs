//! Sampler-less texture and depth reads.

use super::*;

/// Lower `air.read_texture_<dim>.<ret>`: a sampler-less texel read by integer coordinate (Metal's
/// `texture.read(uint2 coord, lod)`). AIR args: a0=texture(loaded image), a1=integer coord, a2=lod,
/// (a3=access flag, ignored). Sampled images use `OpImageFetch` with the integer coord + Lod when
/// the SPIR-V image dimension permits it; texel-buffer fetches (`Dim Buffer`) have no mip levels and
/// must omit Lod.
/// read-write storage images use `OpImageRead`, which has no LOD operand. macOS therefore requires
/// every storage read to name a constant zero LOD; other values are refused rather than silently
/// reading a different level. The read produces the image component vector, then converts to the AIR
/// result shape when needed.
pub(in crate::passes) fn lower_read(
    ctx: &mut Ctx,
    name: &str,
    res: Option<Word>,
    rty: Option<Word>,
    args: &[Word],
    v4: Word,
) -> Result<Vec<Instruction>, String> {
    let (res, rty) = match (res, rty) {
        (Some(r), Some(t)) => (r, t),
        _ => return Err("air.read_texture has no result".into()),
    };
    if args.len() < 2 {
        return Err("air.read_texture missing texture/coord".into());
    }
    let sparse = is_sparse_texture_call(ctx, name, res, rty);
    // AIR `read_texture_<dim>` comes in several arg shapes:
    //   * no-sampler: (texture, coord, lod, access)                       -> coord=a1, lod=a2
    //   * array no-sampler: (texture, coord, layer, lod, access)          -> coord=a1, layer=a2, lod=a3
    //   * with-sampler: (texture, sampler, coord, lod, access)            -> coord=a2, lod=a3
    //   * array with-sampler: (texture, sampler, coord, layer, lod, access) -> coord=a2, layer=a3, lod=a4
    //   * with-sampler+offset: (texture, sampler, coord, offset, lod, access) -> coord=a2, lod=a4
    // Distinguish by whether a1 is the integer COORD (no-sampler) or a sampler value (with-sampler):
    // the coord is an integer scalar/vector; a sampler is a pointer/sampler type.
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
    if image_is_storage(ctx, img) {
        ctx.require_runtime_storage_image_use(img, RuntimeStorageImageUse::Read)?;
    }
    let (dim, arrayed) = ctx
        .image_dims
        .get(&img)
        .copied()
        .unwrap_or((Dim::Dim2D, false));
    // A cube read carries the face index in the array-layer slot (`(tex[, sampler], coord, face,
    // lod, access)`), so parse it with the arrayed shape.
    let cube = dim == Dim::DimCube;
    let (coord, layer, lod, slice) = if dim == Dim::DimBuffer {
        // Texture-buffer reads carry a final access selector, not a mip level. AIR can also
        // include an otherwise-unused sampler operand, so locate the integer coordinate by type.
        let coord = if value_is_int_or_intvec(ctx, args[1]) {
            args[1]
        } else {
            *args.get(2).ok_or("air.read_texture buffer missing coord")?
        };
        (coord, None, None, None)
    } else if cube && arrayed {
        cube_array_read_operands(ctx, args)?
    } else {
        let (coord, layer, lod) = read_operands(ctx, args, arrayed || cube)?;
        (coord, layer, lod, None)
    };
    if dim == Dim::Dim1D && lod.is_some_and(|lod| !integer_operand_is_constant_zero(ctx, lod)) {
        return Err("1D texture requires zero LOD".into());
    }
    if image_is_storage(ctx, img)
        && lod.is_some_and(|lod| !integer_operand_is_constant_zero(ctx, lod))
    {
        return Err("storage image read requires zero LOD".into());
    }
    let mut out = vec![];
    let fetch_v4 = image_fetch_v4(ctx, img, v4);
    let (color, resident_bool) = if cube && !image_is_storage(ctx, img) {
        let texel = CubeReadTexel {
            coord,
            face: layer.ok_or("air.read_texture cube read missing face")?,
            slice,
            lod: lod.ok_or("air.read_texture cube read missing LOD")?,
        };
        cube_fetch_as_center_sample_maybe_sparse(ctx, &mut out, img, texel, fetch_v4, None, sparse)?
    } else {
        let layer = match (layer, slice) {
            (Some(face), Some(slice)) => Some(combine_cube_array_layer(
                ctx,
                face,
                slice,
                &mut out,
                "air.read_texture cube array layer",
            )?),
            (layer, _) => layer,
        };
        let coord32 = build_fetch_coord(ctx, dim, arrayed, coord, layer, &mut out)?;
        read_texel(ctx, &mut out, img, dim, coord32, lod, fetch_v4, sparse)?
    };
    finish_read(ctx, out, res, rty, v4, fetch_v4, color, resident_bool)
}

/// Parse the non-cube-array read ABIs; cube faces occupy the ordinary array-layer slot.
fn read_operands(
    ctx: &Ctx,
    args: &[Word],
    layered: bool,
) -> Result<(Word, Option<Word>, Option<Word>), String> {
    Ok(if value_is_int_or_intvec(ctx, args[1]) {
        if layered {
            (args[1], args.get(2).copied(), args.get(3).copied())
        } else {
            (args[1], None, args.get(2).copied())
        }
    } else if layered {
        let lod_idx = if args.len() >= 7 { 5 } else { 4 };
        (
            *args.get(2).ok_or("air.read_texture missing coord")?,
            args.get(3).copied(),
            args.get(lod_idx).copied(),
        )
    } else if args.len() == 5 {
        (
            *args.get(2).ok_or("air.read_texture missing coord")?,
            None,
            args.get(3).copied(),
        )
    } else {
        (
            *args.get(2).ok_or("air.read_texture missing coord")?,
            None,
            args.get(4).copied(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn read_texel(
    ctx: &mut Ctx,
    out: &mut Vec<Instruction>,
    img: Word,
    dim: Dim,
    coord32: Word,
    lod: Option<Word>,
    fetch_v4: Word,
    sparse: bool,
) -> Result<(Word, Option<Word>), String> {
    let lod32 = match lod {
        Some(lod) => Some(coerce_image_coord32(ctx, lod, out, "air.read_texture lod")?),
        None => None,
    };
    let mut ops = vec![Operand::IdRef(img), Operand::IdRef(coord32)];
    let is_storage = image_is_storage(ctx, img);
    let op = if is_storage {
        if sparse {
            Op::ImageSparseRead
        } else {
            Op::ImageRead
        }
    } else {
        if image_value_is_multisampled(ctx, img) {
            if let Some(sample) = lod32 {
                ops.push(Operand::ImageOperands(spirv::ImageOperands::SAMPLE));
                ops.push(Operand::IdRef(sample));
            }
        } else if dim != Dim::DimBuffer {
            if let Some(lod) = lod32 {
                ops.push(Operand::ImageOperands(spirv::ImageOperands::LOD));
                ops.push(Operand::IdRef(lod));
            }
        }
        if sparse {
            Op::ImageSparseFetch
        } else {
            Op::ImageFetch
        }
    };
    if sparse {
        let sparse_ty = ctx.ty_sparse_result(fetch_v4);
        let sparse_res = ctx.module.fresh_id();
        out.push(Instruction::new(op, Some(sparse_ty), Some(sparse_res), ops));
        let (texel, resident_bool) = emit_sparse_unpack(ctx, out, sparse_res, fetch_v4);
        return Ok((texel, Some(resident_bool)));
    }
    let color = ctx.module.fresh_id();
    out.push(Instruction::new(op, Some(fetch_v4), Some(color), ops));
    Ok((color, None))
}

#[allow(clippy::too_many_arguments)]
fn finish_read(
    ctx: &mut Ctx,
    mut out: Vec<Instruction>,
    res: Word,
    rty: Word,
    v4: Word,
    fetch_v4: Word,
    color: Word,
    resident_bool: Option<Word>,
) -> Result<Vec<Instruction>, String> {
    // Result shape: bare `<4 x half>` -> FConvert; `{<4 x half>, i8}` struct -> build; v4float -> copy.
    let rdef = type_def_of(ctx, rty);
    let is_struct = rdef
        .as_ref()
        .map(|d| d.class.opcode == Op::TypeStruct)
        .unwrap_or(false);
    if is_struct {
        let member0 = rdef
            .as_ref()
            .and_then(|d| d.operands.first())
            .and_then(|o| match o {
                Operand::IdRef(m) => Some(*m),
                _ => None,
            });
        let c = match member0 {
            Some(m) if m != v4 && is_half_vector(ctx, m) => {
                let cc = ctx.module.fresh_id();
                out.push(Instruction::new(
                    Op::FConvert,
                    Some(m),
                    Some(cc),
                    vec![Operand::IdRef(color)],
                ));
                cc
            }
            Some(m) => coerce_same_shape_integer(ctx, &mut out, color, fetch_v4, m)?,
            _ => color,
        };
        let res_field = encode_residency_member(ctx, &mut out, rdef.as_ref(), resident_bool);
        out.push(Instruction::new(
            Op::CompositeConstruct,
            Some(rty),
            Some(res),
            vec![Operand::IdRef(c), Operand::IdRef(res_field)],
        ));
    } else if rty != v4 && is_half_vector(ctx, rty) {
        out.push(Instruction::new(
            Op::FConvert,
            Some(rty),
            Some(res),
            vec![Operand::IdRef(color)],
        ));
    } else if resolve::integer_shape(ctx, rty).is_some() {
        let c = coerce_same_shape_integer(ctx, &mut out, color, fetch_v4, rty)?;
        out.push(Instruction::new(
            Op::CopyObject,
            Some(rty),
            Some(res),
            vec![Operand::IdRef(c)],
        ));
    } else {
        out.push(Instruction::new(
            Op::CopyObject,
            Some(rty),
            Some(res),
            vec![Operand::IdRef(color)],
        ));
    }
    Ok(out)
}

/// Whether `value` is a scalar integer constant of exactly zero.
pub(in crate::passes) fn integer_operand_is_constant_zero(ctx: &Ctx, value: Word) -> bool {
    let Some(def) = value_def_instruction(ctx, value) else {
        return false;
    };
    let Some(ty) = def.result_type else {
        return false;
    };
    if type_def_of(ctx, ty).is_none_or(|ty| ty.class.opcode != Op::TypeInt) {
        return false;
    }
    match def.class.opcode {
        Op::ConstantNull => true,
        Op::Constant => matches!(
            def.operands.first(),
            Some(Operand::LiteralBit32(0) | Operand::LiteralBit64(0))
        ),
        _ => false,
    }
}

/// Read the named depth texel and rebuild AIR's scalar `{float, i8}` result shape.
pub(in crate::passes) fn lower_read_depth(
    ctx: &mut Ctx,
    name: &str,
    res: Option<Word>,
    rty: Option<Word>,
    args: &[Word],
    v4: Word,
) -> Result<Vec<Instruction>, String> {
    let (res, rty) = match (res, rty) {
        (Some(r), Some(t)) => (r, t),
        _ => return Err("air.read_depth has no result".into()),
    };
    if args.len() < 3 {
        return Err("air.read_depth missing texture/coord".into());
    }
    let sparse = is_sparse_texture_call(ctx, name, res, rty);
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
    let (dim, arrayed) = ctx
        .image_dims
        .get(&img)
        .copied()
        .unwrap_or((Dim::Dim2D, false));
    let comp = ctx
        .image_comp
        .get(&img)
        .copied()
        .unwrap_or(crate::passes::ImageComp::Float);
    if comp != crate::passes::ImageComp::Float {
        return Err("air.read_depth on non-float texture".into());
    }
    let mut out = vec![];
    let (color, resident_bool) = if dim == Dim::DimCube {
        let base = if value_is_int_or_intvec(ctx, args[1]) {
            if vector_shape(ctx, args[1]).is_some() {
                1
            } else {
                2
            }
        } else {
            3
        };
        let texel = CubeReadTexel {
            coord: *args.get(base).ok_or("air.read_depth cube missing coord")?,
            face: *args
                .get(base + 1)
                .ok_or("air.read_depth cube missing face")?,
            slice: if arrayed {
                Some(
                    *args
                        .get(base + 2)
                        .ok_or("air.read_depth cube array missing slice")?,
                )
            } else {
                None
            },
            lod: *args
                .get(base + 2 + usize::from(arrayed))
                .ok_or("air.read_depth cube missing LOD")?,
        };
        cube_fetch_as_center_sample_maybe_sparse(ctx, &mut out, img, texel, v4, None, sparse)?
    } else {
        // AIR read_depth forms mirror read_texture behind one extra scalar operand that sits between the
        // texture (or sampler) and the coordinate. That operand is NOT the sample index: it is `1` at
        // every corpus call site of every form, including the non-multisample ones, which have no sample
        // to name. The sample index of a multisample depth read sits exactly where read_texture puts it,
        // in the slot after the coordinate and after `layer` -- the same slot a non-multisample read
        // spends on `lod`. Array forms insert `layer` immediately after the coord, e.g.
        // `air.read_depth_2d_array.f32(tex, sampler, 1, coord, layer, offset, lod, access)`:
        //   * no-sampler: (texture, coord, lod, access) -> coord=a1, lod=a2
        //     array: (texture, coord, layer, lod, access) -> coord=a1, layer=a2, lod=a3
        //   * no-sampler/leading scalar: (texture, 1, coord, lod, access) -> coord=a2, lod=a3
        //     array: (texture, 1, coord, layer, lod, access) -> coord=a2, layer=a3, lod=a4
        //   * with-sampler: (texture, sampler, 1, coord, offset, lod, access) -> coord=a3, lod=a5
        //     array (+offset): (texture, sampler, 1, coord, layer, offset, lod, access)
        //       -> coord=a3, layer=a4, lod=a6
        //   * with-sampler/no-offset: (texture, sampler, 1, coord, lod, access) -> coord=a3, lod=a4
        //     array/no-offset: (texture, sampler, 1, coord, layer, lod, access)
        //       -> coord=a3, layer=a4, lod=a5
        let (coord, layer, lod) = if value_is_int_or_intvec(ctx, args[1]) {
            // No-sampler: a1 is the coord, unless a1 is the leading scalar before a vector coord.
            let coord_idx = if vector_shape(ctx, args[1]).is_none()
                && args
                    .get(2)
                    .is_some_and(|coord| vector_shape(ctx, *coord).is_some())
            {
                2
            } else {
                1
            };
            let coord = *args.get(coord_idx).ok_or("air.read_depth missing coord")?;
            if arrayed {
                (
                    coord,
                    args.get(coord_idx + 1).copied(),
                    args.get(coord_idx + 2).copied(),
                )
            } else {
                (coord, None, args.get(coord_idx + 1).copied())
            }
        } else {
            let coord = *args.get(3).ok_or("air.read_depth missing coord")?;
            if arrayed {
                // layer at a4; an optional offset sits between layer and lod (8 args ⇒ offset present).
                (
                    coord,
                    args.get(4).copied(),
                    args.get(if args.len() >= 8 { 6 } else { 5 }).copied(),
                )
            } else {
                (
                    coord,
                    None,
                    args.get(if args.len() >= 7 { 5 } else { 4 }).copied(),
                )
            }
        };
        let coord32 = build_fetch_coord(ctx, dim, arrayed, coord, layer, &mut out)?;
        let lod32 = match lod {
            Some(lod) => Some(coerce_image_coord32(
                ctx,
                lod,
                &mut out,
                "air.read_depth lod",
            )?),
            None => None,
        };
        let mut ops = vec![Operand::IdRef(img), Operand::IdRef(coord32)];
        if image_value_is_multisampled(ctx, img) {
            // The slot a single-sample read spends on `lod` is the sample index on a multisample one.
            let sample = lod.ok_or("air.read_depth multisample read missing sample index")?;
            let sample32 = coerce_image_coord32(ctx, sample, &mut out, "air.read_depth sample")?;
            ops.push(Operand::ImageOperands(spirv::ImageOperands::SAMPLE));
            ops.push(Operand::IdRef(sample32));
        } else if let Some(lod) = lod32 {
            ops.push(Operand::ImageOperands(spirv::ImageOperands::LOD));
            ops.push(Operand::IdRef(lod));
        }
        if sparse {
            let sparse_ty = ctx.ty_sparse_result(v4);
            let sparse_res = ctx.module.fresh_id();
            out.push(Instruction::new(
                Op::ImageSparseFetch,
                Some(sparse_ty),
                Some(sparse_res),
                ops,
            ));
            let (texel, res_b) = emit_sparse_unpack(ctx, &mut out, sparse_res, v4);
            (texel, Some(res_b))
        } else {
            let color = ctx.module.fresh_id();
            out.push(Instruction::new(Op::ImageFetch, Some(v4), Some(color), ops));
            (color, None)
        }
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

/// Unpack AIR `read_texture_cube_array` arguments:
/// `(tex[, sampler], coord, face, slice[, offset], lod, access)`.
fn cube_array_read_operands(
    ctx: &Ctx,
    args: &[Word],
) -> Result<(Word, Option<Word>, Option<Word>, Option<Word>), String> {
    let has_sampler = !value_is_int_or_intvec(ctx, args[1]);
    let coord_slot = if has_sampler { 2 } else { 1 };
    let has_offset = has_sampler && args.len() >= 8;
    let lod_slot = coord_slot + if has_offset { 4 } else { 3 };
    let coord = *args
        .get(coord_slot)
        .ok_or("air.read_texture missing coord")?;
    let face = *args
        .get(coord_slot + 1)
        .ok_or("cube array read missing face")?;
    let slice = *args
        .get(coord_slot + 2)
        .ok_or("cube array read missing slice")?;
    let lod = *args
        .get(lod_slot)
        .ok_or("cube array read missing LOD")?;
    Ok((coord, Some(face), Some(lod), Some(slice)))
}
