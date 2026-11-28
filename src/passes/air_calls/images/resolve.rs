//! Structural image-value resolution and image/type coercion.

use super::*;

pub(in crate::passes) fn resolve_image_value(ctx: &Ctx, value: Word) -> Word {
    let mut current = value;
    for _ in 0..8 {
        if ctx.image_dims.contains_key(&current) || ctx.image_storage.contains(&current) {
            if !value_is_pointer(ctx, current) {
                return current;
            }
            if let Some(loaded) = single_loaded_value(ctx, current) {
                current = loaded;
                continue;
            }
        }
        let Some(inst) = value_inst(ctx, current) else {
            return current;
        };
        match inst.class.opcode {
            Op::CompositeExtract => {
                let Some(Operand::IdRef(composite)) = inst.operands.first() else {
                    return current;
                };
                let path = literal_path(&inst.operands[1..]);
                let Some(source) = resolve_composite_insert_path(ctx, *composite, &path) else {
                    return current;
                };
                current = source;
            }
            Op::CopyObject => {
                let Some(Operand::IdRef(source)) = inst.operands.first() else {
                    return current;
                };
                current = *source;
            }
            Op::Load => {
                let Some(Operand::IdRef(pointer)) = inst.operands.first() else {
                    return current;
                };
                let Some(stored) = single_stored_value(ctx, *pointer) else {
                    return current;
                };
                current = stored;
            }
            Op::Variable if value_is_pointer(ctx, current) => {
                let Some(loaded) = single_loaded_value(ctx, current) else {
                    return current;
                };
                current = loaded;
            }
            _ => return current,
        }
    }
    current
}

pub(in crate::passes) fn resolve_composite_insert_path(
    ctx: &Ctx,
    value: Word,
    path: &[u32],
) -> Option<Word> {
    let inst = value_inst(ctx, value)?;
    match inst.class.opcode {
        Op::CompositeInsert => {
            let inserted = match inst.operands.first()? {
                Operand::IdRef(id) => *id,
                _ => return None,
            };
            let base = match inst.operands.get(1)? {
                Operand::IdRef(id) => *id,
                _ => return None,
            };
            let insert_path = literal_path(&inst.operands[2..]);
            if insert_path == path {
                Some(inserted)
            } else {
                resolve_composite_insert_path(ctx, base, path)
            }
        }
        Op::CopyObject => match inst.operands.first()? {
            Operand::IdRef(source) => resolve_composite_insert_path(ctx, *source, path),
            _ => None,
        },
        _ => None,
    }
}

pub(in crate::passes) use crate::passes::resources::literal_path;

pub(in crate::passes) fn value_inst(ctx: &Ctx, value: Word) -> Option<&Instruction> {
    ctx.module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
        .chain(
            ctx.module
                .functions
                .iter()
                .flat_map(|function| function.blocks.iter())
                .flat_map(|block| block.instructions.iter()),
        )
        .find(|inst| inst.result_id == Some(value))
}

pub(in crate::passes) fn single_stored_value(ctx: &Ctx, pointer: Word) -> Option<Word> {
    let mut found = None;
    for inst in ctx
        .module
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter())
        .flat_map(|block| block.instructions.iter())
    {
        if inst.class.opcode != Op::Store {
            continue;
        }
        if inst.operands.first() != Some(&Operand::IdRef(pointer)) {
            continue;
        }
        let Some(Operand::IdRef(value)) = inst.operands.get(1) else {
            return None;
        };
        if found.replace(*value).is_some() {
            return None;
        }
    }
    found
}

pub(in crate::passes) fn single_loaded_value(ctx: &Ctx, pointer: Word) -> Option<Word> {
    let mut found = None;
    for inst in ctx
        .module
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter())
        .flat_map(|block| block.instructions.iter())
    {
        if inst.class.opcode != Op::Load {
            continue;
        }
        if inst.operands.first() != Some(&Operand::IdRef(pointer)) {
            continue;
        }
        let value = inst.result_id?;
        if found.replace(value).is_some() {
            return None;
        }
    }
    found
}

pub(in crate::passes) fn image_is_storage(ctx: &Ctx, img: Word) -> bool {
    if ctx.image_storage.contains(&img) {
        return true;
    }
    let Some(ty) = value_result_type(ctx, img) else {
        return false;
    };
    let Some(def) = type_def_of(ctx, ty) else {
        return false;
    };
    if def.class.opcode != Op::TypeImage {
        return false;
    }
    matches!(def.operands.get(5), Some(Operand::LiteralBit32(2)))
}

/// What an image operand is about to be used AS, which decides which bindings could possibly be the
/// one a lost handle names. See [`recovered_image_for_private_operand`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::passes) enum ImageOperandUse {
    /// Sampled or read through a sampled binding: a non-storage, non-null image.
    Sampled,
    /// Written or atomically updated: a storage image.
    Storage,
    /// Queried for size, level or sample count, which either binding can answer.
    Query,
}

/// The texture SHAPE an AIR texture intrinsic's symbol states: the dimensionality token that
/// follows its `_texture_` or `_depth_` marker, and whether that token is arrayed.
///
/// The symbol is stable AIR ABI -- `air.write_texture_2d_array.v4f32` says "arrayed 2D" no matter
/// what the operand's side-table entry survived as -- so this is the shape any image standing in for
/// a lost operand has to be able to address. `None` for an intrinsic that names no texture shape.
pub(in crate::passes) fn intrinsic_texture_shape(name: &str) -> Option<(Dim, bool)> {
    let tail = ["_texture_", "_depth_"]
        .iter()
        .find_map(|marker| name.rfind(marker).map(|at| &name[at + marker.len()..]))?;
    let token = tail.split('.').next()?;
    // Longest first: `2d_array` must not be read as `2d` with an `_array` modifier after it.
    for (candidate, dim, arrayed) in [
        ("cube_array", Dim::DimCube, true),
        ("buffer_1d", Dim::DimBuffer, false),
        ("1d_array", Dim::Dim1D, true),
        ("2d_ms_array", Dim::Dim2D, true),
        ("2d_array", Dim::Dim2D, true),
        ("buffer", Dim::DimBuffer, false),
        ("cube", Dim::DimCube, false),
        ("1d", Dim::Dim1D, false),
        ("2d", Dim::Dim2D, false),
        ("3d", Dim::Dim3D, false),
    ] {
        let Some(rest) = token.strip_prefix(candidate) else {
            continue;
        };
        // Anything left is a modifier on that shape (`_grad`, `_ms`), not a different shape.
        if rest.is_empty() || rest.starts_with('_') {
            return Some((dim, arrayed));
        }
    }
    None
}

/// True when this operand is the placeholder for a texture argument the variant declares no slot
/// for.
///
/// `Ctx::variant_absent_texture_values` holds the placeholder VARIABLES; an operand reaches a
/// lowering either as the variable itself or as the value loaded from it.
pub(in crate::passes) fn operand_is_variant_absent_texture(ctx: &Ctx, img: Word) -> bool {
    if ctx.variant_absent_texture_values.contains(&img) {
        return true;
    }
    value_inst(ctx, img).is_some_and(|inst| {
        inst.class.opcode == Op::Load
            && matches!(inst.operands.first(),
                Some(Operand::IdRef(pointer)) if ctx.variant_absent_texture_values.contains(pointer))
    })
}

/// The image a Private placeholder texture operand stands for, or `None` when nothing may stand in
/// and the operand has to be treated as the ABSENT resource it looks like.
///
/// Helper wrappers can store a texture inside a Function aggregate and load it again from a callee.
/// The native emitter models Function pointer fields as integer storage, so if field replay misses
/// the cross-function case, the inlined operation sees a Private zero pointer. When metadata
/// produced exactly one binding this operation could possibly mean, that binding is the operand.
///
/// THREE conditions, not one. "Exactly one candidate" alone is not evidence, because a Private
/// placeholder is ALSO what a texture this pipeline variant does not declare looks like (see
/// `meta::variant_texture_slot`).
///
/// The first two conditions are about the CANDIDATE, and they only cover the case where the absent
/// argument is a differently shaped alternative of the live one. Recovering a `texture2d_array`
/// write onto the module's only `texture2d` binding writes through a coordinate that cannot address
/// it; recovering a cube sample onto a 2D binding samples the wrong texture through a sampled-image
/// type that does not match. So the candidate must have the shape the intrinsic's own symbol
/// states.
///
/// The third is about the OPERAND, and it is the one that covers the rest: where the live binding
/// happens to have exactly the shape the absent argument had, no fact about the candidate can tell
/// them apart, and standing it in reads and writes a texture the shader never named. Only the
/// parameter binding knows which placeholder is which, so it records the ones it creates for a
/// `VariantAbsentTexture` argument and [`operand_is_variant_absent_texture`] asks.
///
/// And the candidate has to REACH this call. The one binding is an SSA image value -- the result of
/// the load that bound it -- and that load sits in whichever block first needed it. Standing it in
/// for an operand in a block the load does not dominate emits an `OpSampledImage` (or read, or
/// write) over a definition that does not reach the use, which the owned-construction contract
/// rejects and which a later pass can turn into a dangling id by deleting the defining block. An
/// operand whose only candidate is out of reach stays absent, and the absent-resource contract
/// answers it.
pub(in crate::passes) fn recovered_image_for_private_operand(
    ctx: &Ctx,
    img: Word,
    name: &str,
    use_as: ImageOperandUse,
) -> Option<Word> {
    if !texture_operand_is_absent(ctx, img) {
        return None;
    }
    // A placeholder standing in for a texture the variant does not declare is not a lost handle.
    // It is the absent resource itself, and the absent-resource contract below answers it.
    if operand_is_variant_absent_texture(ctx, img) {
        return None;
    }
    let mut candidates: Box<dyn Iterator<Item = Word> + '_> =
        match use_as {
            // A storage binding is tracked by `image_storage` itself; the other two are every image
            // binding the interface produced, minus the translator's own synthesized null images.
            ImageOperandUse::Storage => Box::new(ctx.image_storage.iter().copied()),
            ImageOperandUse::Sampled => Box::new(ctx.image_dims.keys().copied().filter(|id| {
                !ctx.image_storage.contains(id) && !ctx.null_image_values.contains(id)
            })),
            ImageOperandUse::Query => Box::new(
                ctx.image_dims
                    .keys()
                    .copied()
                    .filter(|id| !ctx.null_image_values.contains(id)),
            ),
        };
    let candidate = candidates.next()?;
    if candidates.next().is_some() {
        return None;
    }
    drop(candidates);
    if !ctx.dominates_air_call_site(candidate) {
        return None;
    }
    let (dim, arrayed) = intrinsic_texture_shape(name)?;
    let (candidate_dim, candidate_arrayed, _) = image_shape_or_recorded(ctx, candidate);
    (candidate_dim == dim && candidate_arrayed == arrayed).then_some(candidate)
}

pub(in crate::passes) fn describe_value(ctx: &Ctx, value: Word) -> String {
    let Some(inst) = value_inst(ctx, value) else {
        return "no defining instruction".to_string();
    };
    let operands = inst
        .operands
        .iter()
        .map(|operand| match operand {
            Operand::IdRef(id) => format!("IdRef({id}: {})", describe_value(ctx, *id)),
            _ => format!("{operand:?}"),
        })
        .collect::<Vec<_>>()
        .join(", ");
    let stores = store_count(ctx, value);
    format!("{:?} [{}] stores={stores}", inst.class.opcode, operands)
}

pub(in crate::passes) fn store_count(ctx: &Ctx, pointer: Word) -> usize {
    ctx.module
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter())
        .flat_map(|block| block.instructions.iter())
        .filter(|inst| {
            inst.class.opcode == Op::Store
                && inst.operands.first() == Some(&Operand::IdRef(pointer))
        })
        .count()
}

/// True when a texture operand names no bound image.
///
/// Two shapes reach a texture lowering. The Private placeholder itself -- this translator's
/// representation of a resource the pipeline does not provide -- and the `OpConstantNull` that
/// placeholder's VALUE is, once [`resolve_image_value`] has walked the load through to what was
/// stored. They are the same fact about the same argument, and recognizing only the first left the
/// second to be lowered as though it were an image: an `air.get_array_size_texture_2d_array` on it
/// took the default non-arrayed 2D shape and refused, and a sample on it built a sampled-image type
/// around a null constant.
pub(in crate::passes) fn texture_operand_is_absent(ctx: &Ctx, img: Word) -> bool {
    if texture_operand_is_private_pointer(ctx, img) {
        return true;
    }
    value_inst(ctx, img).is_some_and(|inst| inst.class.opcode == Op::ConstantNull)
}

pub(in crate::passes) fn texture_operand_is_private_pointer(ctx: &Ctx, img: Word) -> bool {
    let Some(ty) = value_result_type(ctx, img) else {
        return false;
    };
    let Some(def) = type_def_of(ctx, ty) else {
        return false;
    };
    def.class.opcode == Op::TypePointer
        && matches!(
            def.operands.first(),
            Some(Operand::StorageClass(StorageClass::Private))
        )
}

pub(in crate::passes) fn value_is_pointer(ctx: &Ctx, value: Word) -> bool {
    let Some(ty) = value_result_type(ctx, value) else {
        return false;
    };
    type_def_of(ctx, ty)
        .map(|def| def.class.opcode == Op::TypePointer)
        .unwrap_or(false)
}

/// The result of a texture operation whose image operand is an ABSENT resource: zero, and an
/// undefined "was it resident" flag for the struct-returning forms.
///
/// Metal gives a texture operation on a resource the pipeline does not provide a zero result, and a
/// `[[function_constant]]`-gated texture whose constant is off is exactly that resource. The
/// operand reaches here as a Private placeholder because no descriptor was bound for it.
///
/// A placeholder is NOT proof of absence, though — it is also what an argument-buffer resource this
/// translator failed to surface looks like. Where the module declares such a resource, answering
/// zero is a shader that silently samples black in a module that validates and binds cleanly, so
/// refuse there instead. See `meta::embedded::unsurfaced_embedded_resources`.
/// Refuse to answer an absent-resource texture operation while the module declares a resource the
/// argument-buffer walk did not surface.
///
/// A Private placeholder is the translator's representation of a resource the pipeline does not
/// provide, but it is ALSO what an argument-buffer handle this walk missed looks like. Where the
/// module declares one of those, "absent" is not a fact, and answering as though it were produces a
/// shader that silently reads black or drops a store in a module that validates and binds cleanly.
/// See `meta::embedded::unsurfaced_embedded_resources`.
fn absent_texture_operand_is_certain(ctx: &Ctx) -> Result<(), String> {
    match ctx.unsurfaced_embedded_resources.first() {
        None => Ok(()),
        Some(declared) => Err(format!(
            "texture operand resolved to no image, and this module declares a resource the argument-buffer \
             walk does not surface ({declared}), so an absent-resource zero result cannot be \
             distinguished from a resource that was missed"
        )),
    }
}

/// A texture WRITE whose image operand is an ABSENT resource: nothing at all.
///
/// This is the store half of [`lower_null_texture_result`]'s contract, and the same Metal rule:
/// a texture operation on a resource the pipeline does not provide reads zero and stores nowhere. A
/// `[[function_constant]]`-gated texture the variant leaves out is exactly that resource, and its
/// `air.location_index` is a running sum that names a LIVE texture's slot (see
/// `meta::variant_texture_slot`) -- so the alternative to dropping the store is not "store
/// somewhere harmless", it is "overwrite the texture the pipeline did bind".
pub(in crate::passes) fn lower_absent_texture_write(ctx: &Ctx) -> Result<Vec<Instruction>, String> {
    absent_texture_operand_is_certain(ctx)?;
    Ok(vec![])
}

pub(in crate::passes) fn lower_null_texture_result_with_sparse(
    ctx: &mut Ctx,
    res: Word,
    rty: Word,
    sparse: bool,
) -> Result<Vec<Instruction>, String> {
    absent_texture_operand_is_certain(ctx)?;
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
            })
            .ok_or("null texture result struct missing member 0")?;
        let member1 = rdef
            .as_ref()
            .and_then(|d| d.operands.get(1))
            .and_then(|o| match o {
                Operand::IdRef(m) => Some(*m),
                _ => None,
            })
            .unwrap_or_else(|| ctx.ty_int8());
        let zero_color = const_null_of(ctx, member0);
        let mut out = Vec::new();
        let res_field = if sparse {
            // Apple AIR `{ texel, i8 }` uses TFE polarity: 0 = resident, 1 = non-resident.
            if type_def_of(ctx, member1).is_some_and(|d| d.class.opcode == Op::TypeBool) {
                ctx.const_bool_of(member1, true)
            } else {
                ctx.const_int_of(member1, 1)
            }
        } else {
            let undef = ctx.module.fresh_id();
            out.push(Instruction::new(Op::Undef, Some(member1), Some(undef), vec![]));
            undef
        };
        out.push(Instruction::new(
            Op::CompositeConstruct,
            Some(rty),
            Some(res),
            vec![Operand::IdRef(zero_color), Operand::IdRef(res_field)],
        ));
        return Ok(out);
    }

    let zero = const_null_of(ctx, rty);
    Ok(vec![Instruction::new(
        Op::CopyObject,
        Some(rty),
        Some(res),
        vec![Operand::IdRef(zero)],
    )])
}

/// Decide whether a texture `sample`/`read`/`gather` call must lower to `OpImageSparse*` +
/// `OpImageSparseTexelsResident` (emitting `OpCapability SparseResidency`).
///
/// Triggers either when the AIR intrinsic explicitly names `.sparse` (e.g.,
/// `air.sample_texture_2d.sparse.v4f32`) OR when the call returns Metal's `{ texel, i8 }`
/// `sparse_color<T>` struct and member 1 (the residency flag) is actually read/escaped in the
/// function body. Ordinary non-sparse calls that only extract member 0 stay non-sparse so
/// `SparseResidency` is never requested unless needed.
pub(in crate::passes) fn is_sparse_texture_call(
    ctx: &Ctx,
    name: &str,
    res: Word,
    rty: Word,
) -> bool {
    let explicit_sparse = name.split('.').any(|tok| tok == "sparse") || name.contains("_sparse_");
    let Some(rdef) = type_def_of(ctx, rty) else {
        return false;
    };
    if rdef.class.opcode != Op::TypeStruct || rdef.operands.len() < 2 {
        return false;
    }
    if explicit_sparse {
        return true;
    }
    residency_member_is_used(ctx, res)
}

fn residency_member_is_used(ctx: &Ctx, root: Word) -> bool {
    let Some(body) = ctx.air_call_body.as_ref() else {
        return false;
    };
    let Some(function) = ctx.module.functions.get(body.function) else {
        return false;
    };
    let mut function_vars = HashSet::<Word>::new();
    for block in &function.blocks {
        for inst in &block.instructions {
            if inst.class.opcode == Op::Variable
                && inst.operands.first() == Some(&Operand::StorageClass(StorageClass::Function))
            {
                if let Some(id) = inst.result_id {
                    function_vars.insert(id);
                }
            }
        }
    }

    let mut worklist = vec![root];
    let mut visited = HashSet::from([root]);
    let mut tracked_ptrs = HashSet::<Word>::new();
    while let Some(val) = worklist.pop() {
        for block in &function.blocks {
            for inst in &block.instructions {
                match inst.class.opcode {
                    Op::CompositeExtract => {
                        if inst.operands.first() == Some(&Operand::IdRef(val)) {
                            if inst.operands.get(1) != Some(&Operand::LiteralBit32(0)) {
                                return true;
                            }
                        }
                    }
                    Op::CopyObject | Op::Phi | Op::Select => {
                        let uses_val = inst
                            .operands
                            .iter()
                            .any(|op| op == &Operand::IdRef(val));
                        if uses_val {
                            if let Some(rid) = inst.result_id {
                                if visited.insert(rid) {
                                    worklist.push(rid);
                                }
                            }
                        }
                    }
                    Op::Store => {
                        if inst.operands.get(1) == Some(&Operand::IdRef(val)) {
                            if let Some(Operand::IdRef(ptr)) = inst.operands.first() {
                                if function_vars.contains(ptr) {
                                    if tracked_ptrs.insert(*ptr) {
                                        for blk in &function.blocks {
                                            for use_inst in &blk.instructions {
                                                match use_inst.class.opcode {
                                                    Op::Load
                                                        if use_inst.operands.first()
                                                            == Some(&Operand::IdRef(*ptr)) =>
                                                    {
                                                        if let Some(lid) = use_inst.result_id {
                                                            if visited.insert(lid) {
                                                                worklist.push(lid);
                                                            }
                                                        }
                                                    }
                                                    Op::AccessChain | Op::InBoundsAccessChain
                                                        if use_inst.operands.first()
                                                            == Some(&Operand::IdRef(*ptr)) =>
                                                    {
                                                        let idx_is_zero = use_inst
                                                            .operands
                                                            .get(1)
                                                            .and_then(|op| match op {
                                                                Operand::IdRef(id) => Some(
                                                                    integer_operand_is_constant_zero(
                                                                        ctx, *id,
                                                                    ),
                                                                ),
                                                                _ => None,
                                                            })
                                                            .unwrap_or(false);
                                                        if !idx_is_zero {
                                                            return true;
                                                        }
                                                    }
                                                    _ => {}
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    // Stored to Output / StorageBuffer / Private: whole struct escapes.
                                    return true;
                                }
                            }
                        }
                    }
                    Op::ReturnValue | Op::FunctionCall | Op::CompositeConstruct | Op::CompositeInsert => {
                        if inst.operands.iter().any(|op| op == &Operand::IdRef(val)) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

/// Unpack a SPIR-V `OpImageSparse*` result `{ u32 residency_code, texel }` into
/// `(texel, resident_bool)` using `OpImageSparseTexelsResident`.
pub(in crate::passes) fn emit_sparse_unpack(
    ctx: &mut Ctx,
    out: &mut Vec<Instruction>,
    sparse_result: Word,
    texel_ty: Word,
) -> (Word, Word) {
    let uint_ty = ctx.ty_uint();
    let bool_ty = ctx.ty_bool();
    let res_code = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::CompositeExtract,
        Some(uint_ty),
        Some(res_code),
        vec![Operand::IdRef(sparse_result), Operand::LiteralBit32(0)],
    ));
    let texel = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::CompositeExtract,
        Some(texel_ty),
        Some(texel),
        vec![Operand::IdRef(sparse_result), Operand::LiteralBit32(1)],
    ));
    let resident_bool = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::ImageSparseTexelsResident,
        Some(bool_ty),
        Some(resident_bool),
        vec![Operand::IdRef(res_code)],
    ));
    (texel, resident_bool)
}

/// Guard a sparse residency boolean for a clamped-to-border out-of-bounds fetch: an out-of-bounds
/// border texel is synthesized as zero by the sampler (resident = true) rather than reflecting an
/// unbound tile at a clamped coordinate.
pub(in crate::passes) fn guard_residency_in_bounds(
    ctx: &mut Ctx,
    out: &mut Vec<Instruction>,
    resident_bool: Option<Word>,
    in_bounds: Word,
) -> Option<Word> {
    let res_b = resident_bool?;
    let bool_ty = ctx.ty_bool();
    let true_c = ctx.const_bool_of(bool_ty, true);
    let guarded = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::Select,
        Some(bool_ty),
        Some(guarded),
        vec![
            Operand::IdRef(in_bounds),
            Operand::IdRef(res_b),
            Operand::IdRef(true_c),
        ],
    ));
    Some(guarded)
}

/// Materialize member 1 of AIR's `{ texel, sparse_status }` struct: `OpUndef` on non-sparse ops,
/// or Apple AIR's TFE-polarity status flag (`0`/`false` = resident, `1`/`true` = non-resident;
/// Apple's `<metal_texture>` `sparse_color::resident()` computes `((status & 1) ^ 1)`).
pub(in crate::passes) fn encode_residency_member(
    ctx: &mut Ctx,
    out: &mut Vec<Instruction>,
    rdef: Option<&Instruction>,
    resident_bool: Option<Word>,
) -> Word {
    let member1_ty = rdef
        .and_then(|d| d.operands.get(1))
        .and_then(|o| match o {
            Operand::IdRef(m) => Some(*m),
            _ => None,
        })
        .unwrap_or_else(|| ctx.ty_int8());
    let Some(is_res) = resident_bool else {
        let undef = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::Undef,
            Some(member1_ty),
            Some(undef),
            vec![],
        ));
        return undef;
    };
    if type_def_of(ctx, member1_ty).is_some_and(|d| d.class.opcode == Op::TypeBool) {
        let not_res = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::LogicalNot,
            Some(member1_ty),
            Some(not_res),
            vec![Operand::IdRef(is_res)],
        ));
        return not_res;
    }
    let zero = ctx.const_int_of(member1_ty, 0);
    let one = ctx.const_int_of(member1_ty, 1);
    let flag = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::Select,
        Some(member1_ty),
        Some(flag),
        vec![Operand::IdRef(is_res), Operand::IdRef(zero), Operand::IdRef(one)],
    ));
    flag
}

/// One null per type, not one per call. `OpConstantNull` has no operands, so a per-call `fresh_id`
/// mints a byte-identical global every time -- ten call sites across the image lowerings share this
/// helper, and one corpus module ended up with 33 `OpConstantNull %v4float` where one would do.
pub(in crate::passes) fn const_null_of(ctx: &mut Ctx, ty: Word) -> Word {
    ctx.get_or_create(Op::ConstantNull, Some(ty), vec![])
}

pub(in crate::passes) fn coerce_same_shape_integer(
    ctx: &mut Ctx,
    out: &mut Vec<Instruction>,
    value: Word,
    value_ty: Word,
    target_ty: Word,
) -> Result<Word, String> {
    if value_ty == target_ty {
        return Ok(value);
    }
    let Some(value_shape) = integer_shape(ctx, value_ty) else {
        return Ok(value);
    };
    let Some(target_shape) = integer_shape(ctx, target_ty) else {
        return Ok(value);
    };
    if value_shape.1 != target_shape.1 {
        return Ok(value);
    }
    let cast = ctx.module.fresh_id();
    let op = if value_shape.0 == target_shape.0 {
        Op::Bitcast
    } else if integer_is_signed(ctx, target_ty).unwrap_or(false) {
        Op::SConvert
    } else {
        Op::UConvert
    };
    out.push(Instruction::new(
        op,
        Some(target_ty),
        Some(cast),
        vec![Operand::IdRef(value)],
    ));
    Ok(cast)
}

pub(in crate::passes) fn integer_shape(ctx: &Ctx, ty: Word) -> Option<(u32, u32)> {
    let def = type_def_of(ctx, ty)?;
    match def.class.opcode {
        Op::TypeInt => {
            let bits = match def.operands.first()? {
                Operand::LiteralBit32(bits) => *bits,
                _ => return None,
            };
            Some((bits, 1))
        }
        Op::TypeVector => {
            let elem = match def.operands.first()? {
                Operand::IdRef(elem) => *elem,
                _ => return None,
            };
            let lanes = match def.operands.get(1)? {
                Operand::LiteralBit32(lanes) => *lanes,
                _ => return None,
            };
            let (bits, elem_lanes) = integer_shape(ctx, elem)?;
            (elem_lanes == 1).then_some((bits, lanes))
        }
        _ => None,
    }
}

pub(in crate::passes) fn integer_is_signed(ctx: &Ctx, ty: Word) -> Option<bool> {
    let def = type_def_of(ctx, ty)?;
    match def.class.opcode {
        Op::TypeInt => {
            let signed = match def.operands.get(1)? {
                Operand::LiteralBit32(signed) => *signed,
                _ => return None,
            };
            Some(signed != 0)
        }
        Op::TypeVector => {
            let elem = match def.operands.first()? {
                Operand::IdRef(elem) => *elem,
                _ => return None,
            };
            integer_is_signed(ctx, elem)
        }
        _ => None,
    }
}

pub(in crate::passes) fn gather_const_or_dynamic_offset(
    ctx: &Ctx,
    value: Word,
) -> Result<(Option<[i32; 2]>, Option<Word>), String> {
    let ty = value_result_type(ctx, value).ok_or("air.gather_texture offset has no type")?;
    let def = type_def_of(ctx, ty).ok_or("air.gather_texture offset type is undefined")?;
    let lanes = match def.class.opcode {
        Op::TypeVector => match def.operands.get(1) {
            Some(Operand::LiteralBit32(lanes)) => *lanes,
            _ => return Err("air.gather_texture offset vector missing length".into()),
        },
        _ => return Err("air.gather_texture offset is not an integer vector".into()),
    };
    if lanes != 2 {
        return Err("air.gather_texture offset has unexpected vector length".into());
    }
    match const_i32_component_slots::<2>(ctx, value) {
        Ok(Some(slots)) => {
            let mut values = [0; 2];
            for (idx, slot) in slots.into_iter().enumerate() {
                let Some(value) = slot else {
                    return Err("air.gather_texture offset component is undef".into());
                };
                values[idx] = value;
            }
            Ok((Some(values), None))
        }
        Ok(None) => Ok((None, Some(value))),
        Err(err)
            if err.contains("offset component is not i32")
                || err.contains("offset composite insert base is not constant") =>
        {
            Ok((None, Some(value)))
        }
        Err(err) => Err(err),
    }
}

pub(in crate::passes) fn const_i32_components<const N: usize>(
    ctx: &Ctx,
    value: Word,
    expected_lanes: u32,
) -> Result<Option<[i32; N]>, String> {
    let ty = value_result_type(ctx, value).ok_or("air.gather_texture offset has no type")?;
    let def = type_def_of(ctx, ty).ok_or("air.gather_texture offset type is undefined")?;
    let lanes = match def.class.opcode {
        Op::TypeVector => match def.operands.get(1) {
            Some(Operand::LiteralBit32(lanes)) => *lanes,
            _ => return Err("air.gather_texture offset vector missing length".into()),
        },
        _ => return Err("air.gather_texture offset is not an integer vector".into()),
    };
    if lanes != expected_lanes || lanes as usize != N {
        return Err("air.gather_texture offset has unexpected vector length".into());
    }
    let slots = const_i32_component_slots::<N>(ctx, value)?
        .ok_or("air.gather_texture offset is not constant")?;
    let mut values = [0; N];
    for (idx, slot) in slots.into_iter().enumerate() {
        let Some(value) = slot else {
            return Err("air.gather_texture offset component is undef".into());
        };
        values[idx] = value;
    }
    Ok(Some(values))
}

pub(in crate::passes) fn const_i32_component_slots<const N: usize>(
    ctx: &Ctx,
    value: Word,
) -> Result<Option<[Option<i32>; N]>, String> {
    let Some(inst) = value_inst(ctx, value) else {
        return Ok(None);
    };
    match inst.class.opcode {
        Op::ConstantNull => Ok(Some([Some(0); N])),
        Op::ConstantComposite | Op::CompositeConstruct => {
            let mut values = [None; N];
            for (idx, operand) in inst.operands.iter().enumerate().take(N) {
                let Operand::IdRef(id) = operand else {
                    return Err("air.gather_texture offset component is not an id".into());
                };
                values[idx] = Some(const_i32_scalar(ctx, *id).ok_or_else(|| {
                    format!(
                        "air.gather_texture offset component is not i32: {:?}",
                        value_inst(ctx, *id).map(|inst| inst.class.opcode)
                    )
                })?);
            }
            Ok(Some(values))
        }
        Op::CompositeInsert => {
            if inst.operands.len() != 3 {
                return Err(
                    "air.gather_texture offset composite insert has unexpected shape".into(),
                );
            }
            let Operand::IdRef(component) = inst.operands[0] else {
                return Err(
                    "air.gather_texture offset composite insert component is not an id".into(),
                );
            };
            let Operand::IdRef(base) = inst.operands[1] else {
                return Err("air.gather_texture offset composite insert base is not an id".into());
            };
            let Operand::LiteralBit32(lane) = inst.operands[2] else {
                return Err(
                    "air.gather_texture offset composite insert lane is not literal".into(),
                );
            };
            let lane = lane as usize;
            if lane >= N {
                return Err(
                    "air.gather_texture offset composite insert lane is out of range".into(),
                );
            }
            let mut values = const_i32_component_slots::<N>(ctx, base)?
                .ok_or("air.gather_texture offset composite insert base is not constant")?;
            values[lane] = Some(const_i32_scalar(ctx, component).ok_or_else(|| {
                format!(
                    "air.gather_texture offset component is not i32: {:?}",
                    value_inst(ctx, component).map(|inst| inst.class.opcode)
                )
            })?);
            Ok(Some(values))
        }
        Op::Undef => Ok(Some([None; N])),
        _ => Ok(None),
    }
}

pub(in crate::passes) fn const_i32_scalar(ctx: &Ctx, value: Word) -> Option<i32> {
    let inst = const_inst(ctx, value)?;
    if inst.class.opcode != Op::Constant {
        return None;
    }
    match inst.operands.first()? {
        Operand::LiteralBit32(value) => Some(*value as i32),
        _ => None,
    }
}

pub(in crate::passes) fn const_inst(ctx: &Ctx, value: Word) -> Option<&Instruction> {
    ctx.module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
        .find(|inst| inst.result_id == Some(value))
}

pub(in crate::passes) fn const_sint_vec(ctx: &mut Ctx, values: &[i32]) -> Word {
    let ty = ctx.ty_vec_sint(values.len() as u32);
    let int_ty = ctx.ty_sint();
    let constituents = values
        .iter()
        .copied()
        .map(|value| ctx.const_int_of(int_ty, value as i64))
        .collect();
    ctx.const_composite(ty, constituents)
}

/// The v4 vector type an OpImageFetch/OpImageSample on image `img` must produce: v4uint / v4int for an
/// integer texture (recorded in `image_comp`), else the supplied float `v4`.
pub(in crate::passes) fn image_fetch_v4(ctx: &mut Ctx, img: Word, v4: Word) -> Word {
    match ctx.image_comp.get(&img).copied() {
        Some(crate::passes::ImageComp::Uint) => ctx.ty_vec_uint(4),
        Some(crate::passes::ImageComp::Sint) => ctx.ty_vec_sint(4),
        _ => v4,
    }
}

pub(in crate::passes) fn vector_element_type(ctx: &Ctx, ty: Word) -> Option<Word> {
    let def = type_def_of(ctx, ty)?;
    if def.class.opcode != Op::TypeVector {
        return None;
    }
    match def.operands.first()? {
        Operand::IdRef(elem) => Some(*elem),
        _ => None,
    }
}

/// Build the coordinate operand for an OpImageSample matching `(dim, arrayed)`. AIR's spatial coord is
/// `coord` (arg[2]); for arrayed samples the integer layer index is arg[3], which we convert to float
/// and append as the last coordinate component (Vulkan array sampling encodes the layer in the coord).
pub(in crate::passes) fn sample_coord_components(
    ctx: &mut Ctx,
    coord: Word,
    ncomp: u32,
    out: &mut Vec<Instruction>,
) -> Result<Vec<Operand>, String> {
    // The coord may be a value built earlier in THIS lowering and still buffered in `out` (e.g. the
    // combined array/cube coord from `build_sample_coord`, a `CompositeConstruct` not yet committed to
    // the module). `value_result_type` only scans `ctx.module`/`new_globals`, so resolve the in-progress
    // `out` buffer first before falling back to the committed module.
    let ty = out
        .iter()
        .rev()
        .find(|i| i.result_id == Some(coord))
        .and_then(|i| i.result_type)
        .or_else(|| value_result_type(ctx, coord))
        .ok_or("air.sample_texture coord has no type")?;
    let def = type_def_of(ctx, ty).ok_or("air.sample_texture coord type is undefined")?;
    match def.class.opcode {
        Op::TypeFloat if ncomp == 1 => Ok(vec![Operand::IdRef(coord)]),
        Op::TypeVector => {
            let Some(Operand::IdRef(elem)) = def.operands.first() else {
                return Err("air.sample_texture vector coord missing element type".into());
            };
            let Some(Operand::LiteralBit32(n)) = def.operands.get(1) else {
                return Err("air.sample_texture vector coord missing length".into());
            };
            let is_float_elem = type_def_of(ctx, *elem)
                .map(|e| e.class.opcode == Op::TypeFloat)
                .unwrap_or(false);
            if !is_float_elem || *n != ncomp {
                return Err("air.sample_texture unexpected vector coord shape".into());
            }
            let mut comps = Vec::new();
            for c in 0..*n {
                let id = ctx.module.fresh_id();
                out.push(Instruction::new(
                    Op::CompositeExtract,
                    Some(ctx.ty_float()),
                    Some(id),
                    vec![Operand::IdRef(coord), Operand::LiteralBit32(c)],
                ));
                comps.push(Operand::IdRef(id));
            }
            Ok(comps)
        }
        _ => Err("air.sample_texture unsupported coord shape".into()),
    }
}

pub(in crate::passes) fn sample_layer_to_float(
    ctx: &mut Ctx,
    layer: Word,
    out: &mut Vec<Instruction>,
) -> Result<Word, String> {
    let ty = value_result_type(ctx, layer).ok_or("air.sample_texture layer has no type")?;
    let def = type_def_of(ctx, ty).ok_or("air.sample_texture layer type is undefined")?;
    if def.class.opcode == Op::TypeFloat {
        return Ok(layer);
    }
    if def.class.opcode != Op::TypeInt {
        return Err("air.sample_texture layer is not scalar int/float".into());
    }
    let signed = matches!(def.operands.get(1), Some(Operand::LiteralBit32(1)));
    let layer_f = ctx.module.fresh_id();
    out.push(Instruction::new(
        if signed {
            Op::ConvertSToF
        } else {
            Op::ConvertUToF
        },
        Some(ctx.ty_float()),
        Some(layer_f),
        vec![Operand::IdRef(layer)],
    ));
    Ok(layer_f)
}

pub(in crate::passes) fn build_sample_coord(
    ctx: &mut Ctx,
    dim: Dim,
    arrayed: bool,
    coord: Word,
    args: &[Word],
    out: &mut Vec<Instruction>,
) -> Result<Word, String> {
    if !arrayed {
        return Ok(coord); // 1D->float, 2D->v2float, 3D/cube->v3float: pass the AIR coord directly.
    }
    // Arrayed samples encode the layer as the final float coordinate component.
    let layer_i = args
        .get(3)
        .copied()
        .ok_or("air.sample_texture array texture missing layer")?;
    let spatial = match dim {
        Dim::Dim1D => 1,
        Dim::Dim2D => 2,
        Dim::DimCube | Dim::Dim3D => 3,
        _ => return Err("air.sample_texture unsupported arrayed dimension".into()),
    };
    build_arrayed_sample_coord(ctx, spatial, coord, layer_i, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every AIR texture-intrinsic FAMILY the local corpus contains, so the shape a recovered image
    /// operand is checked against is read from the same symbol AIR uses to define the call's ABI.
    /// A family that stops parsing here stops CHECKING there, silently: `None` means "no expectation"
    /// at the parse site and "no recovery" at the use site, and the difference between those two is
    /// a wrong texture rather than an error.
    #[test]
    fn every_corpus_texture_intrinsic_family_states_its_shape() {
        for (name, shape) in [
            ("air.sample_texture_1d.v4f32", (Dim::Dim1D, false)),
            ("air.sample_texture_1d_array.v4f32", (Dim::Dim1D, true)),
            ("air.sample_texture_2d.v4f32", (Dim::Dim2D, false)),
            ("air.sample_texture_2d_array.v4f32", (Dim::Dim2D, true)),
            // A trailing modifier is a modifier ON a shape, not a different one.
            ("air.sample_texture_2d_grad.v4f32", (Dim::Dim2D, false)),
            ("air.sample_texture_3d.v4f32", (Dim::Dim3D, false)),
            ("air.sample_texture_cube.v4f32", (Dim::DimCube, false)),
            ("air.sample_texture_cube_array.v4f32", (Dim::DimCube, true)),
            ("air.sample_depth_2d.f32", (Dim::Dim2D, false)),
            ("air.sample_depth_2d_array.f32", (Dim::Dim2D, true)),
            ("air.sample_compare_depth_2d.f32", (Dim::Dim2D, false)),
            ("air.gather_texture_2d.v4f32", (Dim::Dim2D, false)),
            ("air.gather_texture_2d_array.v4f32", (Dim::Dim2D, true)),
            ("air.gather_compare_depth_2d.f32", (Dim::Dim2D, false)),
            ("air.gather_compare_depth_2d_array.f32", (Dim::Dim2D, true)),
            ("air.gather_depth_2d.v4f32", (Dim::Dim2D, false)),
            ("air.read_texture_2d.v4f32", (Dim::Dim2D, false)),
            ("air.read_texture_2d_array.v4f32", (Dim::Dim2D, true)),
            ("air.read_texture_2d_ms.v4f32", (Dim::Dim2D, false)),
            ("air.read_texture_cube.v4f32", (Dim::DimCube, false)),
            ("air.read_depth_2d.f32", (Dim::Dim2D, false)),
            ("air.read_depth_2d_ms.f32", (Dim::Dim2D, false)),
            ("air.write_texture_2d.i16.v4f32", (Dim::Dim2D, false)),
            ("air.write_texture_2d_array.v4f32", (Dim::Dim2D, true)),
            ("air.write_texture_3d.v4f32", (Dim::Dim3D, false)),
            ("air.write_texture_cube.v4f32", (Dim::DimCube, false)),
            ("air.write_texture_cube_array.v4f32", (Dim::DimCube, true)),
            (
                "air.write_texture_buffer_1d.u.v4i32",
                (Dim::DimBuffer, false),
            ),
            (
                "air.write_imageblock_slice_to_texture_2d",
                (Dim::Dim2D, false),
            ),
            (
                "air.write_imageblock_slice_to_texture_2d_array",
                (Dim::Dim2D, true),
            ),
            (
                "air.atomic_fetch_max_explicit_texture_2d.i16.u.v4i32",
                (Dim::Dim2D, false),
            ),
            ("air.get_width_texture_2d", (Dim::Dim2D, false)),
            ("air.get_height_texture_2d_array", (Dim::Dim2D, true)),
            ("air.get_height_texture_cube", (Dim::DimCube, false)),
            ("air.get_depth_texture_3d", (Dim::Dim3D, false)),
            ("air.get_array_size_texture_2d_array", (Dim::Dim2D, true)),
            (
                "air.get_num_mip_levels_texture_cube_array",
                (Dim::DimCube, true),
            ),
            ("air.get_num_samples_texture_2d_ms", (Dim::Dim2D, false)),
            ("air.get_width_depth_2d", (Dim::Dim2D, false)),
            ("air.get_num_mip_levels_depth_2d", (Dim::Dim2D, false)),
        ] {
            assert_eq!(intrinsic_texture_shape(name), Some(shape), "{name}");
        }
    }

    /// A module whose only sampled binding is loaded on one arm of a diamond, with an absent
    /// (Private placeholder) texture operand on the other arm. Returns `(ctx, placeholder, load)`.
    fn diamond_with_one_binding_loaded_on_the_second_arm() -> (Ctx, Word, Word) {
        let mut ctx = Ctx::new(crate::spirv_module::Module::new());
        let image_ty = ctx.ty_image(Dim::Dim2D, false, crate::passes::ImageComp::Float);
        let private_ptr = ctx.ty_ptr(StorageClass::Private, image_ty);
        let placeholder = ctx.module.fresh_id();
        ctx.new_globals.push(Instruction::new(
            Op::Variable,
            Some(private_ptr),
            Some(placeholder),
            vec![Operand::StorageClass(StorageClass::Private)],
        ));
        let uniform_ptr = ctx.ty_ptr(StorageClass::UniformConstant, image_ty);
        let binding = ctx.module.fresh_id();
        ctx.new_globals.push(Instruction::new(
            Op::Variable,
            Some(uniform_ptr),
            Some(binding),
            vec![Operand::StorageClass(StorageClass::UniformConstant)],
        ));
        let load = ctx.module.fresh_id();
        ctx.image_dims.insert(load, (Dim::Dim2D, false));

        let labels: Vec<Word> = (0..4).map(|_| ctx.module.fresh_id()).collect();
        let bool_ty = ctx.ty_bool();
        let cond = ctx.module.fresh_id();
        ctx.new_globals.push(Instruction::new(
            Op::Undef,
            Some(bool_ty),
            Some(cond),
            vec![],
        ));
        let mut function = crate::spirv_module::Function::new();
        let block = |label: Word, instructions: Vec<Instruction>| crate::spirv_module::Block {
            label: Some(Instruction::new(Op::Label, None, Some(label), vec![])),
            instructions,
        };
        function.blocks.push(block(
            labels[0],
            vec![Instruction::new(
                Op::BranchConditional,
                None,
                None,
                vec![
                    Operand::IdRef(cond),
                    Operand::IdRef(labels[1]),
                    Operand::IdRef(labels[2]),
                ],
            )],
        ));
        // Block 1: the arm carrying the absent operand. Nothing defines the binding here.
        function.blocks.push(block(
            labels[1],
            vec![Instruction::new(
                Op::Branch,
                None,
                None,
                vec![Operand::IdRef(labels[3])],
            )],
        ));
        // Block 2: the arm that loads the module's only sampled binding.
        function.blocks.push(block(
            labels[2],
            vec![
                Instruction::new(
                    Op::Load,
                    Some(image_ty),
                    Some(load),
                    vec![Operand::IdRef(binding)],
                ),
                Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(labels[3])]),
            ],
        ));
        function.blocks.push(block(
            labels[3],
            vec![Instruction::new(Op::Return, None, None, vec![])],
        ));
        ctx.module.functions.push(function);
        (ctx, placeholder, load)
    }

    fn air_call_body(ctx: &Ctx) -> crate::passes::AirCallBody {
        crate::passes::AirCallBody {
            function: 0,
            dominance: crate::passes::spirv_cfg::BlockDominance::of(
                &ctx.module.functions[0].blocks,
            ),
        }
    }

    /// A recovered image operand has to REACH the call it stands in for.
    ///
    /// The one candidate binding is an SSA value -- the load that bound it -- sitting in whichever
    /// block first needed it. Standing that load in for an absent operand on a sibling arm emits an
    /// image operation over a definition that does not dominate its use: the owned-construction
    /// contract rejects the module, and a later pass that deletes the defining block turns the
    /// operand into a dangling id instead. Only the shape of the candidate used to be checked.
    #[test]
    fn a_candidate_that_does_not_reach_the_call_does_not_recover() {
        let (mut ctx, placeholder, _) = diamond_with_one_binding_loaded_on_the_second_arm();
        // The merge block, which the loading arm does not dominate either.
        for block in [1, 3] {
            ctx.air_call_body = Some(air_call_body(&ctx));
            ctx.air_call_block = block;
            assert_eq!(
                recovered_image_for_private_operand(
                    &ctx,
                    placeholder,
                    "air.sample_texture_2d.v4f32",
                    ImageOperandUse::Sampled,
                ),
                None,
                "block {block} is not dominated by the arm that loads the binding"
            );
        }
    }

    /// The guard is dominance, not "anywhere else in the body": the same single candidate still
    /// recovers where it does reach the call, which is every recovery the corpus exercises.
    #[test]
    fn a_candidate_that_reaches_the_call_still_recovers() {
        let (mut ctx, placeholder, load) = diamond_with_one_binding_loaded_on_the_second_arm();
        ctx.air_call_body = Some(air_call_body(&ctx));
        ctx.air_call_block = 2;
        assert_eq!(
            recovered_image_for_private_operand(
                &ctx,
                placeholder,
                "air.sample_texture_2d.v4f32",
                ImageOperandUse::Sampled,
            ),
            Some(load),
        );
    }

    /// Outside AIR-call lowering there is no site to prove reachability against, and an unproven
    /// substitution is the defect itself.
    #[test]
    fn no_call_site_recovers_nothing() {
        let (ctx, placeholder, _) = diamond_with_one_binding_loaded_on_the_second_arm();
        assert!(ctx.air_call_body.is_none());
        assert_eq!(
            recovered_image_for_private_operand(
                &ctx,
                placeholder,
                "air.sample_texture_2d.v4f32",
                ImageOperandUse::Sampled,
            ),
            None,
        );
    }

    /// An intrinsic that names no texture shape must say so, rather than reporting one that then
    /// admits a recovery it was never evidence for.
    #[test]
    fn an_intrinsic_that_names_no_texture_shape_states_none() {
        for name in [
            "air.get_num_samples",
            "air.get_read_sampler",
            "air.get_simdgroup_size",
            "air.get_data_pointer_instance_acceleration_structure",
            "air.get_function_pointer_visible_function_table",
            "air.write_texture_7d.v4f32",
        ] {
            assert_eq!(intrinsic_texture_shape(name), None, "{name}");
        }
    }
}
