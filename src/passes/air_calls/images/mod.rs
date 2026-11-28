//! Texture image resolution, coordinate, sample, gather, read, and write helpers.

use super::*;

mod sample;
pub(in crate::passes) use sample::*;
mod gather;
pub(in crate::passes) use gather::*;
mod sample_depth;
pub(in crate::passes) use sample_depth::*;
mod write_read;
pub(in crate::passes) use write_read::*;
mod read;
pub(in crate::passes) use read::*;
mod cube_read;
pub(in crate::passes) use cube_read::*;
mod atomic;
pub(in crate::passes) use atomic::*;
mod fetch_coord;
pub(in crate::passes) use fetch_coord::*;
mod query_offset;
pub(in crate::passes) use query_offset::*;
mod resolve;
pub(in crate::passes) use resolve::*;
mod sampler_coordinates;
pub(in crate::passes) use sampler_coordinates::*;

pub(in crate::passes) fn sampled_operand_image_info(
    ctx: &mut Ctx,
    image: Word,
    dim: Dim,
    arrayed: bool,
    comp: crate::passes::ImageComp,
) -> (Word, Dim, bool, crate::passes::ImageComp) {
    if let Some((ty, dim, arrayed, comp)) = image_type_from_value(ctx, image) {
        return (ty, dim, arrayed, comp);
    }
    // A null-image load emitted earlier in this block is not in the module yet.
    if let Some(shape) = ctx.image_facts.get(&image).and_then(|facts| facts.shape) {
        return (
            ctx.ty_image_shape(shape),
            shape.dim,
            shape.arrayed,
            shape.comp,
        );
    }
    (ctx.ty_image(dim, arrayed, comp), dim, arrayed, comp)
}

pub(in crate::passes) fn image_shape_or_recorded(
    ctx: &Ctx,
    image: Word,
) -> (Dim, bool, crate::passes::ImageComp) {
    if let Some((_, dim, arrayed, comp)) = image_type_from_value_or_pointer(ctx, image) {
        return (dim, arrayed, comp);
    }
    if let Some((dim, arrayed, comp)) = selected_image_shape(ctx, image) {
        return (dim, arrayed, comp);
    }
    let (dim, arrayed) = ctx
        .image_dims
        .get(&image)
        .copied()
        .unwrap_or((Dim::Dim2D, false));
    let comp = ctx
        .image_comp
        .get(&image)
        .copied()
        .unwrap_or(crate::passes::ImageComp::Float);
    (dim, arrayed, comp)
}

fn selected_image_shape(ctx: &Ctx, image: Word) -> Option<(Dim, bool, crate::passes::ImageComp)> {
    let inst = value_inst(ctx, image)?;
    if inst.class.opcode != Op::Select {
        return None;
    }
    let mut arms = inst
        .operands
        .iter()
        .skip(1)
        .filter_map(|operand| match operand {
            Operand::IdRef(id) => image_type_from_value_or_pointer(ctx, *id)
                .map(|(_, dim, arrayed, comp)| (dim, arrayed, comp))
                .or_else(|| {
                    let (dim, arrayed) = ctx.image_dims.get(id).copied()?;
                    let comp = ctx
                        .image_comp
                        .get(id)
                        .copied()
                        .unwrap_or(crate::passes::ImageComp::Float);
                    Some((dim, arrayed, comp))
                }),
            _ => None,
        });
    let first = arms.next()?;
    if arms.all(|shape| shape == first) {
        Some(first)
    } else {
        None
    }
}

pub(in crate::passes) fn load_image_if_pointer(
    ctx: &mut Ctx,
    image: Word,
    out: &mut Vec<Instruction>,
) -> Word {
    let Some(ty) = value_result_type(ctx, image) else {
        return image;
    };
    let Some(pointee) = type_def_of(ctx, ty).and_then(|def| {
        if def.class.opcode != Op::TypePointer {
            return None;
        }
        match def.operands.get(1) {
            Some(Operand::IdRef(pointee)) => Some(*pointee),
            _ => None,
        }
    }) else {
        return image;
    };
    let Some((dim, arrayed, comp)) = image_type_info(ctx, pointee) else {
        return image;
    };
    let loaded = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::Load,
        Some(pointee),
        Some(loaded),
        vec![Operand::IdRef(image)],
    ));
    ctx.image_dims.insert(loaded, (dim, arrayed));
    ctx.image_comp.insert(loaded, comp);
    if ctx.image_multisampled.contains(&image) || image_type_is_multisampled(ctx, pointee) {
        ctx.image_multisampled.insert(loaded);
    }
    if ctx.image_storage.contains(&image) || image_type_is_storage(ctx, pointee) {
        ctx.image_storage.insert(loaded);
        if let Some((metal_index, state)) = ctx.runtime_storage_image_values.get(&image).copied() {
            ctx.register_runtime_storage_image_value(loaded, metal_index, Some(state));
        }
    }
    loaded
}

fn image_type_from_value(
    ctx: &Ctx,
    image: Word,
) -> Option<(Word, Dim, bool, crate::passes::ImageComp)> {
    let ty = value_result_type(ctx, image)?;
    let (dim, arrayed, comp) = image_type_info(ctx, ty)?;
    Some((ty, dim, arrayed, comp))
}

fn image_type_from_value_or_pointer(
    ctx: &Ctx,
    image: Word,
) -> Option<(Word, Dim, bool, crate::passes::ImageComp)> {
    if let Some(info) = image_type_from_value(ctx, image) {
        return Some(info);
    }
    let ty = value_result_type(ctx, image)?;
    let def = type_def_of(ctx, ty)?;
    if def.class.opcode != Op::TypePointer {
        return None;
    }
    let pointee = match def.operands.get(1)? {
        Operand::IdRef(pointee) => *pointee,
        _ => return None,
    };
    let (dim, arrayed, comp) = image_type_info(ctx, pointee)?;
    Some((pointee, dim, arrayed, comp))
}

fn image_type_info(ctx: &Ctx, image_ty: Word) -> Option<(Dim, bool, crate::passes::ImageComp)> {
    let def = type_def_of(ctx, image_ty)?;
    if def.class.opcode != Op::TypeImage {
        return None;
    }
    let sampled_ty = match def.operands.first()? {
        Operand::IdRef(id) => *id,
        _ => return None,
    };
    let dim = match def.operands.get(1)? {
        Operand::Dim(dim) => *dim,
        _ => return None,
    };
    let arrayed = match def.operands.get(3)? {
        Operand::LiteralBit32(value) => *value != 0,
        _ => return None,
    };
    let sampled_def = type_def_of(ctx, sampled_ty)?;
    let comp = match sampled_def.class.opcode {
        Op::TypeFloat => crate::passes::ImageComp::Float,
        Op::TypeInt => match sampled_def.operands.get(1) {
            Some(Operand::LiteralBit32(0)) => crate::passes::ImageComp::Uint,
            Some(Operand::LiteralBit32(_)) => crate::passes::ImageComp::Sint,
            _ => return None,
        },
        _ => return None,
    };
    Some((dim, arrayed, comp))
}

fn image_type_is_storage(ctx: &Ctx, image_ty: Word) -> bool {
    type_def_of(ctx, image_ty).is_some_and(|def| {
        def.class.opcode == Op::TypeImage
            && matches!(def.operands.get(5), Some(Operand::LiteralBit32(2)))
    })
}

pub(in crate::passes) fn image_value_is_multisampled(ctx: &Ctx, image: Word) -> bool {
    ctx.image_multisampled.contains(&image)
        || value_result_type(ctx, image).is_some_and(|ty| image_type_is_multisampled(ctx, ty))
}

fn image_type_is_multisampled(ctx: &Ctx, image_ty: Word) -> bool {
    type_def_of(ctx, image_ty).is_some_and(|def| {
        def.class.opcode == Op::TypeImage
            && matches!(def.operands.get(4), Some(Operand::LiteralBit32(1)))
    })
}

/// The `Dim` this image value carries, from the pass-side record when there is one and from the
/// emitted `OpTypeImage` otherwise.
pub(in crate::passes) fn image_value_dim(ctx: &Ctx, image: Word) -> Option<spirv::Dim> {
    if let Some((dim, _)) = ctx.image_dims.get(&image) {
        return Some(*dim);
    }
    let def = type_def_of(ctx, value_result_type(ctx, image)?)?;
    match (def.class.opcode, def.operands.get(1)) {
        (Op::TypeImage, Some(Operand::Dim(dim))) => Some(*dim),
        _ => None,
    }
}

/// The size-query opcode this image value requires.
///
/// SPIR-V allows `OpImageQuerySizeLod` only on an image whose `Dim` is 1D, 2D, 3D, or Cube, whose
/// `MS` is 0, and whose `Sampled` operand is not 2. Every other image -- a buffer texture, a
/// multisample texture, a storage image -- must use `OpImageQuerySize`, which takes no LOD operand.
///
/// Two lowerings emit a size query, and they had drifted: one handled multisample images and the
/// other did not, and neither handled `Dim Buffer`, so `texture_buffer::get_width()` produced an
/// `OpImageQuerySizeLod` the owned-module check rejected and the whole translation fell back.
/// Stating the rule here is what keeps them from disagreeing again.
pub(in crate::passes) fn image_size_query_op(ctx: &Ctx, image: Word) -> Op {
    if image_is_storage(ctx, image)
        || image_value_is_multisampled(ctx, image)
        || image_value_dim(ctx, image) == Some(spirv::Dim::DimBuffer)
    {
        Op::ImageQuerySize
    } else {
        Op::ImageQuerySizeLod
    }
}

#[cfg(test)]
mod coord_tests {
    //! Behavior pins for the texture-coordinate builders (S22). images.rs had no unit tests; these
    //! lock the observable shape of the sampled-image coordinate assembly BEFORE the coord builders
    //! are unified, so a byte-changing regression in the CompositeConstruct type/width/operand count
    //! is caught at the unit level (not only end-to-end via the execution gates).
    use super::*;
    use crate::spirv_module::Module;

    /// A minimal `Ctx` plus a fresh `%coord` value defined (in `out`) with the given vector type, and
    /// a `%layer` u32 constant defined in the module so `value_result_type` can resolve it.
    fn ctx_with_coord(vec_lanes: u32) -> (Ctx, Word, Word, Vec<Instruction>) {
        let mut ctx = Ctx::new(Module::new());
        let vty = ctx.ty_vecf(vec_lanes);
        let layer = ctx.const_uint(0);
        let coord = ctx.module.fresh_id();
        let out = vec![Instruction::new(Op::Undef, Some(vty), Some(coord), vec![])];
        (ctx, coord, layer, out)
    }

    #[test]
    fn build_sample_coord_non_arrayed_passes_coord_through() {
        for dim in [Dim::Dim1D, Dim::Dim2D, Dim::Dim3D, Dim::DimCube] {
            let (mut ctx, coord, _layer, mut out) = ctx_with_coord(2);
            let n_before = out.len();
            let got = build_sample_coord(&mut ctx, dim, false, coord, &[], &mut out).unwrap();
            assert_eq!(
                got, coord,
                "non-arrayed {dim:?} must return the coord unchanged"
            );
            assert_eq!(out.len(), n_before, "non-arrayed path emits nothing");
        }
    }

    #[test]
    fn build_sample_coord_2d_arrayed_appends_layer_as_vecf3() {
        let (mut ctx, coord, layer, mut out) = ctx_with_coord(2);
        let args = [0u32, 0, 0, layer];
        let combined =
            build_sample_coord(&mut ctx, Dim::Dim2D, true, coord, &args, &mut out).unwrap();
        let vf3 = ctx.ty_vecf(3);
        let last = out.last().unwrap();
        assert_eq!(last.class.opcode, Op::CompositeConstruct);
        assert_eq!(last.result_type, Some(vf3), "arrayed 2D coord is v3float");
        assert_eq!(last.result_id, Some(combined));
        // 2 extracted spatial floats + 1 float layer.
        assert_eq!(last.operands.len(), 3);
    }

    /// The gather-2D builder must produce the SAME coordinate shape as `build_sample_coord` at
    /// `dim = 2D` — the invariant the unification relies on.
    #[test]
    fn build_gather_coord_2d_matches_sample_coord_shape() {
        let (mut ctx_s, coord_s, layer_s, mut out_s) = ctx_with_coord(2);
        let args = [0u32, 0, 0, layer_s];
        let sample =
            build_sample_coord(&mut ctx_s, Dim::Dim2D, true, coord_s, &args, &mut out_s).unwrap();
        let sample_last = out_s.last().unwrap().clone();

        let (mut ctx_g, coord_g, layer_g, mut out_g) = ctx_with_coord(2);
        let gather =
            build_gather_coord_2d(&mut ctx_g, true, coord_g, Some(layer_g), &mut out_g).unwrap();
        let gather_last = out_g.last().unwrap();

        assert_eq!(sample_last.class.opcode, gather_last.class.opcode);
        assert_eq!(sample_last.result_type, gather_last.result_type);
        assert_eq!(sample_last.operands.len(), gather_last.operands.len());
        // Same instruction count emitted (extracts + layer convert + construct).
        assert_eq!(out_s.len(), out_g.len());
        let _ = (sample, gather);
    }

    fn translate_sparse_asm(ll: &str, stage: Stage) -> String {
        let tmp = std::env::temp_dir().join(format!(
            "metal2vulkan_sparse_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let (spv, _) = crate::translate_sanitized_native_reflected_unvalidated(
            ll,
            stage,
            &tmp,
            crate::passes::TransformOptions::default(),
            None,
        )
        .expect("translate sparse module");
        crate::disassemble(&spv).expect("disassemble SPIR-V")
    }

    #[test]
    fn sparse_sample_implicit_and_explicit_lod_emit_sparse_ops_and_capability() {
        let frag_ll = r#"
target triple = "spirv-unknown-vulkan1.2"
define <4 x float> @frag(ptr addrspace(1) %tex, ptr addrspace(2) %sampler, <2 x float> %uv) {
entry:
  %sample = tail call { <4 x float>, i8 } @air.sample_texture_2d.sparse.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %sampler, <2 x float> %uv)
  %color = extractvalue { <4 x float>, i8 } %sample, 0
  %res = extractvalue { <4 x float>, i8 } %sample, 1
  %is_res = icmp ne i8 %res, 0
  %alpha = select i1 %is_res, float 1.000000e+00, float 0.000000e+00
  %out = insertelement <4 x float> %color, float %alpha, i32 3
  ret <4 x float> %out
}

declare { <4 x float>, i8 } @air.sample_texture_2d.sparse.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>)

!air.fragment = !{!0}
!0 = !{ptr @frag, !1, !2}
!1 = !{!3}
!2 = !{!4, !5, !6}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!4 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"tex"}
!5 = !{i32 1, !"air.sampler", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"sampler"}
!6 = !{i32 2, !"air.fragment_input", !"air.location_index", i32 0, i32 1, !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
"#;
        let frag_asm = translate_sparse_asm(frag_ll, Stage::Fragment);
        assert!(frag_asm.contains("OpCapability SparseResidency"), "{frag_asm}");
        assert!(frag_asm.contains("OpImageSparseSampleImplicitLod"), "{frag_asm}");
        assert!(frag_asm.contains("OpImageSparseTexelsResident"), "{frag_asm}");
        assert!(!frag_asm.contains("OpImageSampleImplicitLod"), "{frag_asm}");

        let compute_ll = r#"
target triple = "spirv-unknown-vulkan1.2"
define void @k(ptr addrspace(1) %tex, ptr addrspace(2) %sampler, ptr addrspace(1) %out) {
entry:
  %sample = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %sampler, <2 x float> <float 2.500000e-01, float 7.500000e-01>)
  %color = extractvalue { <4 x float>, i8 } %sample, 0
  %res = extractvalue { <4 x float>, i8 } %sample, 1
  %is_res = icmp ne i8 %res, 0
  %alpha = select i1 %is_res, float 1.000000e+00, float 0.000000e+00
  %packed = insertelement <4 x float> %color, float %alpha, i32 3
  store <4 x float> %packed, ptr addrspace(1) %out, align 16
  ret void
}

declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>)

!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"tex"}
!4 = !{i32 1, !"air.sampler", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"sampler"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4*", !"air.arg_name", !"out"}
"#;
        let comp_asm = translate_sparse_asm(compute_ll, Stage::Kernel);
        assert!(comp_asm.contains("OpCapability SparseResidency"), "{comp_asm}");
        assert!(comp_asm.contains("OpImageSparseSampleExplicitLod"), "{comp_asm}");
        assert!(comp_asm.contains("OpImageSparseTexelsResident"), "{comp_asm}");
        assert!(!comp_asm.contains("OpImageSampleExplicitLod"), "{comp_asm}");
    }

    #[test]
    fn sparse_read_fetch_and_gather_emit_sparse_ops() {
        let ll = r#"
target triple = "spirv-unknown-vulkan1.2"
define void @k(ptr addrspace(1) %sampled_tex, ptr addrspace(1) %storage_tex, ptr addrspace(2) %sampler, ptr addrspace(1) %out, <2 x i32> %tid) {
entry:
  %r0 = tail call { <4 x float>, i8 } @air.read_texture_2d.sparse.v4f32(ptr addrspace(1) %sampled_tex, <2 x i32> %tid, i32 0, i32 1)
  %r1 = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %storage_tex, <2 x i32> %tid, i32 0, i32 3)
  %g0 = tail call { <4 x float>, i8 } @air.gather_texture_2d.sparse.v4f32(ptr addrspace(1) %sampled_tex, ptr addrspace(2) %sampler, <2 x float> <float 5.000000e-01, float 5.000000e-01>, i1 false, <2 x i32> zeroinitializer, i32 0, i32 0)
  %c0 = extractvalue { <4 x float>, i8 } %r0, 0
  %b0 = extractvalue { <4 x float>, i8 } %r0, 1
  %c1 = extractvalue { <4 x float>, i8 } %r1, 0
  %b1 = extractvalue { <4 x float>, i8 } %r1, 1
  %cg = extractvalue { <4 x float>, i8 } %g0, 0
  %bg = extractvalue { <4 x float>, i8 } %g0, 1
  %sum0 = fadd <4 x float> %c0, %c1
  %sum1 = fadd <4 x float> %sum0, %cg
  %b01 = and i8 %b0, %b1
  %ball = and i8 %b01, %bg
  %is_res = icmp ne i8 %ball, 0
  %flag = select i1 %is_res, float 1.000000e+00, float 0.000000e+00
  %packed = insertelement <4 x float> %sum1, float %flag, i32 3
  store <4 x float> %packed, ptr addrspace(1) %out, align 16
  ret void
}

declare { <4 x float>, i8 } @air.read_texture_2d.sparse.v4f32(ptr addrspace(1), <2 x i32>, i32, i32)
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, i32, i32)
declare { <4 x float>, i8 } @air.gather_texture_2d.sparse.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i32, i32)

!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"sampled_tex"}
!4 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<float, read_write>", !"air.arg_name", !"storage_tex"}
!5 = !{i32 2, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"sampler"}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4*", !"air.arg_name", !"out"}
!7 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"tid"}
"#;
        let asm = translate_sparse_asm(ll, Stage::Kernel);
        assert!(asm.contains("OpCapability SparseResidency"), "{asm}");
        assert!(asm.contains("OpImageSparseFetch"), "{asm}");
        assert!(asm.contains("OpImageSparseRead"), "{asm}");
        assert!(asm.contains("OpImageSparseGather"), "{asm}");
        assert_eq!(asm.matches("OpImageSparseTexelsResident").count(), 3, "{asm}");
    }

    #[test]
    fn sparse_color_struct_propagates_through_select_and_alloca() {
        let ll = r#"
target triple = "spirv-unknown-vulkan1.2"
define void @k(ptr addrspace(1) %tex, ptr addrspace(2) %sampler, ptr addrspace(1) %out, <2 x i32> %tid) {
entry:
  %slot = alloca { <4 x float>, i8 }, align 16
  %s0 = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %sampler, <2 x float> <float 1.250000e-01, float 1.250000e-01>)
  %s1 = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %sampler, <2 x float> <float 8.750000e-01, float 8.750000e-01>)
  %x = extractelement <2 x i32> %tid, i32 0
  %pick = icmp eq i32 %x, 0
  %chosen = select i1 %pick, { <4 x float>, i8 } %s0, { <4 x float>, i8 } %s1
  store { <4 x float>, i8 } %chosen, ptr %slot, align 16
  %loaded = load { <4 x float>, i8 }, ptr %slot, align 16
  %val = extractvalue { <4 x float>, i8 } %loaded, 0
  %res = extractvalue { <4 x float>, i8 } %loaded, 1
  %ok = icmp ne i8 %res, 0
  %w = select i1 %ok, float 1.000000e+00, float 0.000000e+00
  %packed = insertelement <4 x float> %val, float %w, i32 3
  store <4 x float> %packed, ptr addrspace(1) %out, align 16
  ret void
}

declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>)

!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"tex"}
!4 = !{i32 1, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"sampler"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4*", !"air.arg_name", !"out"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"tid"}
"#;
        let asm = translate_sparse_asm(ll, Stage::Kernel);
        assert!(asm.contains("OpCapability SparseResidency"), "{asm}");
        assert_eq!(asm.matches("OpImageSparseSampleExplicitLod").count(), 2, "{asm}");
        assert_eq!(asm.matches("OpImageSparseTexelsResident").count(), 2, "{asm}");
    }

    #[test]
    fn non_sparse_texture_ops_omit_sparse_residency_capability() {
        let ll = r#"
target triple = "spirv-unknown-vulkan1.2"
define void @k(ptr addrspace(1) %tex, ptr addrspace(2) %sampler, ptr addrspace(1) %out, <2 x i32> %tid) {
entry:
  %s = tail call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %sampler, <2 x float> <float 2.500000e-01, float 7.500000e-01>)
  %r = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %tex, <2 x i32> %tid, i32 0, i32 1)
  %g = tail call { <4 x float>, i8 } @air.gather_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %sampler, <2 x float> <float 5.000000e-01, float 5.000000e-01>, i1 false, <2 x i32> zeroinitializer, i32 0, i32 0)
  %cs = extractvalue { <4 x float>, i8 } %s, 0
  %cr = extractvalue { <4 x float>, i8 } %r, 0
  %cg = extractvalue { <4 x float>, i8 } %g, 0
  %a = fadd <4 x float> %cs, %cr
  %b = fadd <4 x float> %a, %cg
  store <4 x float> %b, ptr addrspace(1) %out, align 16
  ret void
}

declare { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>)
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, i32, i32)
declare { <4 x float>, i8 } @air.gather_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i32, i32)

!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"tex"}
!4 = !{i32 1, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"sampler"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4*", !"air.arg_name", !"out"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"tid"}
"#;
        let asm = translate_sparse_asm(ll, Stage::Kernel);
        assert!(!asm.contains("OpCapability SparseResidency"), "{asm}");
        assert!(!asm.contains("OpImageSparseSampleExplicitLod"), "{asm}");
        assert!(!asm.contains("OpImageSparseFetch"), "{asm}");
        assert!(!asm.contains("OpImageSparseGather"), "{asm}");
        assert!(!asm.contains("OpImageSparseTexelsResident"), "{asm}");
        assert!(asm.contains("OpImageSampleExplicitLod"), "{asm}");
        assert!(asm.contains("OpImageFetch"), "{asm}");
        assert!(asm.contains("OpImageGather"), "{asm}");
    }

    #[test]
    fn sparse_fragment_implicit_sample_preserves_uniform_control_sampling_coordinates() {
        let frag_ll = r#"
target triple = "spirv-unknown-vulkan1.2"
define <4 x float> @frag(ptr addrspace(1) %tex, ptr addrspace(2) %sampler, <2 x float> %uv) {
entry:
  %sample = tail call { <4 x float>, i8 } @air.sample_texture_2d.sparse.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %sampler, <2 x float> %uv)
  %color = extractvalue { <4 x float>, i8 } %sample, 0
  %res = extractvalue { <4 x float>, i8 } %sample, 1
  %is_res = icmp ne i8 %res, 0
  %alpha = select i1 %is_res, float 1.000000e+00, float 0.000000e+00
  %out = insertelement <4 x float> %color, float %alpha, i32 3
  ret <4 x float> %out
}

declare { <4 x float>, i8 } @air.sample_texture_2d.sparse.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>)

!air.fragment = !{!0}
!0 = !{ptr @frag, !1, !2}
!1 = !{!3}
!2 = !{!4, !5, !6}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!4 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"tex"}
!5 = !{i32 1, !"air.sampler", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"sampler"}
!6 = !{i32 2, !"air.fragment_input", !"air.location_index", i32 0, i32 1, !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
"#;
        let tmp = std::env::temp_dir().join(format!(
            "metal2vulkan_sparse_proof_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let (spv, _, _, proof) =
            crate::translate_sanitized_native_reflected_unvalidated_with_uniform_control_proof(
                frag_ll,
                Stage::Fragment,
                &tmp,
                crate::passes::TransformOptions::default().with_normalized_sampler_coordinates(),
                None,
            )
            .expect("translate sparse fragment with uniform control proof");
        let asm = crate::disassemble(&spv).expect("disassemble");
        assert!(asm.contains("OpImageSparseSampleImplicitLod"), "{asm}");
        assert!(
            !proof.sampling_coordinates.is_empty(),
            "sparse implicit sample must retain uniform_control_proof.sampling_coordinates:\n{asm}"
        );
    }

    #[test]
    fn sparse_pixel_nearest_clamp_to_zero_guards_residency_with_in_bounds() {
        // Static sampler word 32768 = bit 15 (coord::pixel), filter::nearest, address::clamp_to_zero.
        let ll = r#"
target triple = "spirv-unknown-vulkan1.2"
@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 32768, i64 0], align 8
define void @k(ptr addrspace(1) %tex, ptr addrspace(1) %out) {
entry:
  %sample = tail call { <4 x float>, i8 } @air.sample_texture_2d.sparse.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) @__air_sampler_state, <2 x float> <float -1.000000e+00, float 0.500000e+00>, i1 false, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %color = extractvalue { <4 x float>, i8 } %sample, 0
  %res = extractvalue { <4 x float>, i8 } %sample, 1
  %is_res = icmp ne i8 %res, 0
  %w = select i1 %is_res, float 1.000000e+00, float 0.000000e+00
  %packed = insertelement <4 x float> %color, float %w, i32 3
  store <4 x float> %packed, ptr addrspace(1) %out, align 16
  ret void
}
declare { <4 x float>, i8 } @air.sample_texture_2d.sparse.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
!air.kernel = !{!0}
!air.sampler_states = !{!5}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"tex"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4*", !"air.arg_name", !"out"}
!5 = !{!"air.sampler_state", ptr addrspace(2) @__air_sampler_state}
"#;
        let asm = translate_sparse_asm(ll, Stage::Kernel);
        assert!(asm.contains("OpImageSparseFetch"), "{asm}");
        assert!(asm.contains("OpImageSparseTexelsResident"), "{asm}");
        // Must guard the residency boolean with OpSelect <bool> <in_bounds> <res_id> <const_true>.
        let bool_ty = asm
            .lines()
            .find_map(|l| l.strip_suffix(" = OpTypeBool"))
            .expect("OpTypeBool");
        let true_id = asm
            .lines()
            .find_map(|l| l.contains("OpConstantTrue").then(|| l.split_whitespace().next()).flatten())
            .expect("OpConstantTrue");
        let res_id = asm
            .lines()
            .find_map(|l| {
                l.contains("OpImageSparseTexelsResident")
                    .then(|| l.split_whitespace().next())
                    .flatten()
            })
            .expect("OpImageSparseTexelsResident");
        assert!(
            asm.lines().any(|l| {
                l.contains(&format!("OpSelect  {bool_ty} "))
                    && l.contains(res_id)
                    && l.contains(true_id)
            }),
            "pixel-nearest clamp_to_zero sparse fetch must guard residency with OpSelect {bool_ty} ... {res_id} {true_id}:\n{asm}"
        );
    }
}
