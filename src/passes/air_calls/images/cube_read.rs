//! Cube texel reads through texel-center nearest sampling.

use super::*;

pub(in crate::passes) struct CubeReadTexel {
    pub coord: Word,
    pub face: Word,
    pub slice: Option<Word>,
    pub lod: Word,
}

/// Emit a cube texel read as a direction sample: build the normalized cube direction that passes
/// through the exact center of texel `(coord, face)` and sample with a NEAREST sampler at explicit
/// LOD. Face orientation follows the shared Metal/Vulkan/GL cube convention (+X,-X,+Y,-Y,+Z,-Z
/// with s growing right and t growing down on each face): for in-face offsets s,t in (-1,1),
///   +X:( 1,-t,-s)  -X:(-1,-t, s)  +Y:( s, 1, t)  -Y:( s,-1,-t)  +Z:( s,-t, 1)  -Z:(-s,-t,-1).
/// MSL 2.1 §7.7 requires read coordinates inside the texture. Within that domain, a texel-center
/// direction is interior to the named texel, so nearest sampling returns exactly that texel.
pub(in crate::passes) fn cube_fetch_as_center_sample_maybe_sparse(
    ctx: &mut Ctx,
    out: &mut Vec<Instruction>,
    img: Word,
    texel: CubeReadTexel,
    fetch_v4: Word,
    non_sparse_color: Option<Word>,
    sparse: bool,
) -> Result<(Word, Option<Word>), String> {
    let img = load_image_if_pointer(ctx, img, out);
    let float = ctx.ty_float();
    let v3f = ctx.ty_vecf(3);
    // Integer texel coord -> uint32 x,y.
    let (coord32, coord_ty) =
        coerce_image_coord32_typed(ctx, texel.coord, out, "air.read_texture cube coord")?;
    if !matches!(resolve::integer_shape(ctx, coord_ty), Some((32, 2))) {
        return Err("air.read_texture cube coordinate must have two integer components".into());
    }
    let scalar = |ctx: &mut Ctx, value, out: &mut Vec<Instruction>| -> Result<Word, String> {
        let (value, ty) =
            coerce_image_coord32_typed(ctx, value, out, "air.read_texture cube index")?;
        if !matches!(resolve::integer_shape(ctx, ty), Some((32, 1))) {
            return Err("air.read_texture cube face/slice/LOD must be scalar integers".into());
        }
        Ok(value)
    };
    let face32 = scalar(ctx, texel.face, out)?;
    let lod32 = scalar(ctx, texel.lod, out)?;
    let slice32 = texel
        .slice
        .map(|slice| scalar(ctx, slice, out))
        .transpose()?;
    let uint = ctx.ty_uint();
    let extract = |vec: Word, idx: u32, ctx: &mut Ctx, out: &mut Vec<Instruction>| {
        let id = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::CompositeExtract,
            Some(uint),
            Some(id),
            vec![Operand::IdRef(vec), Operand::LiteralBit32(idx)],
        ));
        id
    };
    let x = extract(coord32, 0, ctx, out);
    let y = extract(coord32, 1, ctx, out);
    // The center direction must use the extent of the same mip that the read names.
    let size = query_image_size(ctx, img, 2, slice32.is_some(), lod32, out);
    let w = extract(size, 0, ctx, out);
    let h = extract(size, 1, ctx, out);
    let to_float = |v: Word, ctx: &mut Ctx, out: &mut Vec<Instruction>| {
        let id = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::ConvertUToF,
            Some(float),
            Some(id),
            vec![Operand::IdRef(v)],
        ));
        id
    };
    let xf = to_float(x, ctx, out);
    let yf = to_float(y, ctx, out);
    let wf = to_float(w, ctx, out);
    let hf = to_float(h, ctx, out);
    let one = ctx.const_float(1.0);
    let two = ctx.const_float(2.0);
    // s = (2x + 1)/w - 1 ; t = (2y + 1)/h - 1  (texel-center offsets in (-1, 1)).
    let center_offset =
        |p: Word, extent: Word, ctx: &mut Ctx, out: &mut Vec<Instruction>| -> Word {
            let doubled = ctx.module.fresh_id();
            out.push(Instruction::new(
                Op::FMul,
                Some(float),
                Some(doubled),
                vec![Operand::IdRef(p), Operand::IdRef(two)],
            ));
            let biased = ctx.module.fresh_id();
            out.push(Instruction::new(
                Op::FAdd,
                Some(float),
                Some(biased),
                vec![Operand::IdRef(doubled), Operand::IdRef(one)],
            ));
            let scaled = ctx.module.fresh_id();
            out.push(Instruction::new(
                Op::FDiv,
                Some(float),
                Some(scaled),
                vec![Operand::IdRef(biased), Operand::IdRef(extent)],
            ));
            let centered = ctx.module.fresh_id();
            out.push(Instruction::new(
                Op::FSub,
                Some(float),
                Some(centered),
                vec![Operand::IdRef(scaled), Operand::IdRef(one)],
            ));
            centered
        };
    let s = center_offset(xf, wf, ctx, out);
    let t = center_offset(yf, hf, ctx, out);
    let negate = |v: Word, ctx: &mut Ctx, out: &mut Vec<Instruction>| -> Word {
        let id = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::FNegate,
            Some(float),
            Some(id),
            vec![Operand::IdRef(v)],
        ));
        id
    };
    let neg_one = negate(one, ctx, out);
    let neg_s = negate(s, ctx, out);
    let neg_t = negate(t, ctx, out);
    let vec3 = |c: [Word; 3], ctx: &mut Ctx, out: &mut Vec<Instruction>| -> Word {
        let id = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::CompositeConstruct,
            Some(v3f),
            Some(id),
            c.iter().map(|w| Operand::IdRef(*w)).collect(),
        ));
        id
    };
    let dirs = [
        vec3([one, neg_t, neg_s], ctx, out),     // +X
        vec3([neg_one, neg_t, s], ctx, out),     // -X
        vec3([s, one, t], ctx, out),             // +Y
        vec3([s, neg_one, neg_t], ctx, out),     // -Y
        vec3([s, neg_t, one], ctx, out),         // +Z
        vec3([neg_s, neg_t, neg_one], ctx, out), // -Z
    ];
    // dir = face == 0 ? dirs[0] : face == 1 ? dirs[1] : ... : dirs[5]. The bool condition is
    // splatted to bvec3 so the vector OpSelect stays valid pre-SPIR-V-1.4.
    let bool_ty = ctx.ty_bool();
    let bvec3 = ctx.ty_vec_bool(3);
    let mut dir = dirs[5];
    for face_idx in (0..5).rev() {
        let face_const = ctx.const_uint(face_idx as u32);
        let is_face = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::IEqual,
            Some(bool_ty),
            Some(is_face),
            vec![Operand::IdRef(face32), Operand::IdRef(face_const)],
        ));
        let is_face_v3 = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::CompositeConstruct,
            Some(bvec3),
            Some(is_face_v3),
            vec![
                Operand::IdRef(is_face),
                Operand::IdRef(is_face),
                Operand::IdRef(is_face),
            ],
        ));
        let selected = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::Select,
            Some(v3f),
            Some(selected),
            vec![
                Operand::IdRef(is_face_v3),
                Operand::IdRef(dirs[face_idx]),
                Operand::IdRef(dir),
            ],
        ));
        dir = selected;
    }
    let coord = if let Some(slice) = slice32 {
        let slice = to_float(slice, ctx, out);
        let coord = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::CompositeConstruct,
            Some(ctx.ty_vecf(4)),
            Some(coord),
            vec![Operand::IdRef(dir), Operand::IdRef(slice)],
        ));
        coord
    } else {
        dir
    };
    // A read has no application sampler state. Reflection supplies the existing exact nearest /
    // nearest-mip / unclamped synthesized-read sampler for this descriptor.
    let sty = ctx.ty_sampler();
    let var = ctx.default_read_sampler()?;
    let sampler = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::Load,
        Some(sty),
        Some(sampler),
        vec![Operand::IdRef(var)],
    ));
    let (fallback_dim, fallback_arrayed, fallback_comp) = image_shape_or_recorded(ctx, img);
    let (img_ty, _, _, _) =
        sampled_operand_image_info(ctx, img, fallback_dim, fallback_arrayed, fallback_comp);
    let si_ty = ctx.ty_sampled_image(img_ty);
    let si = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::SampledImage,
        Some(si_ty),
        Some(si),
        vec![Operand::IdRef(img), Operand::IdRef(sampler)],
    ));
    let lod = to_float(lod32, ctx, out);
    let ops = vec![
        Operand::IdRef(si),
        Operand::IdRef(coord),
        Operand::ImageOperands(spirv::ImageOperands::LOD),
        Operand::IdRef(lod),
    ];
    if sparse {
        let sparse_ty = ctx.ty_sparse_result(fetch_v4);
        let sparse_res = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::ImageSparseSampleExplicitLod,
            Some(sparse_ty),
            Some(sparse_res),
            ops,
        ));
        let (texel, resident_bool) = emit_sparse_unpack(ctx, out, sparse_res, fetch_v4);
        return Ok((texel, Some(resident_bool)));
    }
    let color = non_sparse_color.unwrap_or_else(|| ctx.module.fresh_id());
    out.push(Instruction::new(
        Op::ImageSampleExplicitLod,
        Some(fetch_v4),
        Some(color),
        ops,
    ));
    Ok((color, None))
}
