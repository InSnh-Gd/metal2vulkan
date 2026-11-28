use super::*;

pub(super) struct UnwrappedCoordinate {
    pub raw: Word,
    pub dead_candidates: Vec<Word>,
}

fn is_zero_constant(id: Word, defs: &HashMap<Word, Instruction>) -> bool {
    let Some(def) = defs.get(&id) else {
        return false;
    };
    def.class.opcode == Op::ConstantNull
        || (def.class.opcode == Op::Constant
            && def.operands.as_slice() == [Operand::LiteralBit32(0)])
}

/// Unwrap an earlier `normalize_sampler_coordinate` `OpSelect` when postpass re-lowers a fragment LOD query.
pub(super) fn unwrap_normalized_query_coordinate(
    coord: Word,
    image: Word,
    defs: &HashMap<Word, Instruction>,
) -> Option<UnwrappedCoordinate> {
    let select = defs.get(&coord)?;
    if select.class.opcode != Op::Select {
        return None;
    }
    let [Operand::IdRef(cond), Operand::IdRef(norm), Operand::IdRef(raw)] =
        select.operands.as_slice()
    else {
        return None;
    };
    let construct = defs.get(norm)?;
    if construct.class.opcode != Op::CompositeConstruct {
        return None;
    }
    let [Operand::IdRef(div0), Operand::IdRef(div1)] = construct.operands.as_slice() else {
        return None;
    };
    let mut size_query = None;
    let mut dead = vec![coord, *norm];
    for (axis, div_id) in [(0u32, *div0), (1u32, *div1)] {
        let div = defs.get(&div_id)?;
        if div.class.opcode != Op::FDiv {
            return None;
        }
        let [Operand::IdRef(raw_comp), Operand::IdRef(u2f)] = div.operands.as_slice() else {
            return None;
        };
        let raw_ext = defs.get(raw_comp)?;
        if raw_ext.class.opcode != Op::CompositeExtract
            || raw_ext.operands.as_slice() != [Operand::IdRef(*raw), Operand::LiteralBit32(axis)]
        {
            return None;
        }
        let convert = defs.get(u2f)?;
        if convert.class.opcode != Op::ConvertUToF {
            return None;
        }
        let [Operand::IdRef(size_ext_id)] = convert.operands.as_slice() else {
            return None;
        };
        let size_ext = defs.get(size_ext_id)?;
        if size_ext.class.opcode != Op::CompositeExtract {
            return None;
        }
        let [Operand::IdRef(size_id), Operand::LiteralBit32(s_axis)] = size_ext.operands.as_slice()
        else {
            return None;
        };
        if *s_axis != axis {
            return None;
        }
        if let Some(prev) = size_query {
            if prev != *size_id {
                return None;
            }
        } else {
            size_query = Some(*size_id);
        }
        dead.extend([div_id, *raw_comp, *u2f, *size_ext_id]);
    }
    let size_id = size_query?;
    let query = defs.get(&size_id)?;
    if query.class.opcode != Op::ImageQuerySizeLod {
        return None;
    }
    let [Operand::IdRef(query_img), Operand::IdRef(lod)] = query.operands.as_slice() else {
        return None;
    };
    if *query_img != image || !is_zero_constant(*lod, defs) {
        return None;
    }
    dead.push(size_id);
    if let Some(neq) = defs.get(cond).filter(|i| i.class.opcode == Op::INotEqual) {
        if let [Operand::IdRef(and_id), Operand::IdRef(zero_id)] = neq.operands.as_slice() {
            if is_zero_constant(*zero_id, defs) {
                if let Some(band) = defs
                    .get(and_id)
                    .filter(|i| i.class.opcode == Op::BitwiseAnd)
                {
                    dead.extend([*cond, *and_id]);
                    if let Some(Operand::IdRef(flag_word)) = band.operands.first() {
                        if let Some(load) =
                            defs.get(flag_word).filter(|i| i.class.opcode == Op::Load)
                        {
                            dead.push(*flag_word);
                            if let Some(Operand::IdRef(ptr)) = load.operands.first() {
                                if defs.get(ptr).is_some_and(|i| {
                                    matches!(
                                        i.class.opcode,
                                        Op::AccessChain | Op::InBoundsAccessChain
                                    )
                                }) {
                                    dead.push(*ptr);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Some(UnwrappedCoordinate {
        raw: *raw,
        dead_candidates: dead,
    })
}

pub(super) fn prune_dead_candidates(ctx: &mut Ctx, function_index: usize, candidates: &[Word]) {
    if candidates.is_empty() {
        return;
    }
    let mut protected = HashSet::new();
    for inst in ctx
        .module
        .annotations
        .iter()
        .chain(&ctx.module.debug_names)
        .chain(&ctx.module.entry_points)
        .chain(&ctx.module.execution_modes)
        .chain(&ctx.module.types_global_values)
    {
        for op in &inst.operands {
            if let Operand::IdRef(id) = op {
                protected.insert(*id);
            }
        }
    }
    let candidate_set: HashSet<Word> = candidates
        .iter()
        .copied()
        .filter(|id| !protected.contains(id))
        .collect();
    if candidate_set.is_empty() {
        return;
    }
    loop {
        let mut used = HashSet::new();
        for block in &ctx.module.functions[function_index].blocks {
            for inst in &block.instructions {
                for op in &inst.operands {
                    if let Operand::IdRef(id) = op {
                        used.insert(*id);
                    }
                }
            }
        }
        let mut removed = false;
        for block in &mut ctx.module.functions[function_index].blocks {
            let before = block.instructions.len();
            block.instructions.retain(|inst| {
                let Some(id) = inst.result_id else {
                    return true;
                };
                !candidate_set.contains(&id) || used.contains(&id)
            });
            if block.instructions.len() != before {
                removed = true;
            }
        }
        if !removed {
            break;
        }
    }
}

pub(super) fn normalize_uniform_query(
    ctx: &mut Ctx,
    function_index: usize,
    block_index: usize,
    query_index: usize,
    rewrite: &QueryRewrite,
) -> Result<(), String> {
    if !ctx.normalized_sampler_coordinates {
        return Ok(());
    }
    let original =
        ctx.module.functions[function_index].blocks[block_index].instructions[query_index].clone();
    let Some(Operand::IdRef(sampled)) = original.operands.first() else {
        return Err("fragment LOD query has no sampled image".into());
    };
    let Some(Operand::IdRef(coord)) = original.operands.get(1) else {
        return Err("fragment LOD query has no coordinate".into());
    };
    let defs = definitions(ctx);
    let sampled_definition = defs
        .get(sampled)
        .filter(|instruction| instruction.class.opcode == Op::SampledImage)
        .ok_or("fragment LOD query operand is not an OpSampledImage")?;
    let [Operand::IdRef(image), Operand::IdRef(sampler)] = sampled_definition.operands.as_slice()
    else {
        return Err("fragment LOD query sampled image has invalid operands".into());
    };
    if unwrap_normalized_query_coordinate(*coord, *image, &defs).is_some() {
        return Ok(());
    }
    let mut prefix = Vec::new();
    let zero = ctx.const_uint(0);
    let normalized = crate::passes::air_calls::normalize_sampler_coordinate(
        ctx,
        *sampler,
        *image,
        rewrite.shape.dim,
        rewrite.shape.arrayed,
        *coord,
        zero,
        &mut prefix,
    )?;
    if normalized == *coord {
        return Ok(());
    }
    let mut replacement = original;
    replacement.operands[1] = Operand::IdRef(normalized);
    prefix.push(replacement);
    let instructions = &mut ctx.module.functions[function_index].blocks[block_index].instructions;
    instructions.splice(query_index..=query_index, prefix);
    Ok(())
}

pub(super) fn broadcast_index(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    uint: Word,
    index: Word,
    source_lane: u32,
) -> Word {
    let scope = ctx.const_uint(Scope::Subgroup as u32);
    let lane = ctx.const_uint(source_lane);
    crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::GroupNonUniformQuadBroadcast,
        uint,
        vec![
            Operand::IdScope(scope),
            Operand::IdRef(index),
            Operand::IdRef(lane),
        ],
    )
}

pub(super) fn load_count(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    table: Word,
    pointer: Word,
    uint: Word,
    zero: Word,
    word: u32,
) -> Word {
    let word = ctx.const_uint(word);
    load_word(ctx, body, table, pointer, uint, zero, word)
}

pub(super) fn bounded_count(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    uint: Word,
    count: Word,
    maximum: Word,
) -> Word {
    let bool_type = ctx.ty_bool();
    let over_maximum = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::UGreaterThan,
        bool_type,
        vec![Operand::IdRef(count), Operand::IdRef(maximum)],
    );
    let count = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::Select,
        uint,
        vec![
            Operand::IdRef(over_maximum),
            Operand::IdRef(maximum),
            Operand::IdRef(count),
        ],
    );
    let one = ctx.const_uint(1);
    let below_one = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::ULessThan,
        bool_type,
        vec![Operand::IdRef(count), Operand::IdRef(one)],
    );
    crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::Select,
        uint,
        vec![
            Operand::IdRef(below_one),
            Operand::IdRef(one),
            Operand::IdRef(count),
        ],
    )
}

pub(super) fn clamp_index(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    uint: Word,
    bool_type: Word,
    index: Word,
    count: Word,
    zero: Word,
) -> Word {
    let in_range = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::ULessThan,
        bool_type,
        vec![Operand::IdRef(index), Operand::IdRef(count)],
    );
    crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::Select,
        uint,
        vec![
            Operand::IdRef(in_range),
            Operand::IdRef(index),
            Operand::IdRef(zero),
        ],
    )
}

pub(super) fn dimension_base(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    query_table: Word,
    pointer: Word,
    uint: Word,
    bool_type: Word,
    zero: Word,
    sampler_count: Word,
) -> Word {
    let sampler_offset = bounded_table_base(ctx, body, query_table, pointer, uint, bool_type, zero);
    let three = ctx.const_uint(3);
    let trailing = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::IMul,
        uint,
        vec![Operand::IdRef(sampler_count), Operand::IdRef(three)],
    );
    crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(sampler_offset), Operand::IdRef(trailing)],
    )
}

pub(super) fn bounded_table_base(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    query_table: Word,
    pointer: Word,
    uint: Word,
    bool_type: Word,
    zero: Word,
) -> Word {
    let offset = load_count(ctx, body, query_table, pointer, uint, zero, 4);
    let maximum = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::ArrayLength,
        uint,
        vec![Operand::IdRef(query_table), Operand::LiteralBit32(0)],
    );
    let too_large = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::UGreaterThan,
        bool_type,
        vec![Operand::IdRef(offset), Operand::IdRef(maximum)],
    );
    crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::Select,
        uint,
        vec![
            Operand::IdRef(too_large),
            Operand::IdRef(zero),
            Operand::IdRef(offset),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn query_coordinate(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    query_table: Word,
    word_pointer: Word,
    uint: Word,
    bool_type: Word,
    zero: Word,
    sampler_count: Word,
    image: Word,
    sampler: Word,
    sampler_token: Option<Word>,
    coord: Word,
    lod: Word,
) -> Result<Word, String> {
    if !ctx.normalized_sampler_coordinates {
        return Ok(coord);
    }
    let Some(sampler_token) = sampler_token else {
        return crate::passes::air_calls::normalize_sampler_coordinate(
            ctx,
            sampler,
            image,
            Dim::Dim2D,
            false,
            coord,
            lod,
            body,
        );
    };
    let flag = sampler_flag_word(
        ctx,
        body,
        query_table,
        word_pointer,
        uint,
        zero,
        sampler_count,
        sampler_token,
    );
    let one = ctx.const_uint(1);
    let masked = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::BitwiseAnd,
        uint,
        vec![Operand::IdRef(flag), Operand::IdRef(one)],
    );
    let pixel = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::INotEqual,
        bool_type,
        vec![Operand::IdRef(masked), Operand::IdRef(zero)],
    );
    let vector_float_type = ctx.ty_vecf(2);
    let normalized = pixel_coordinate_to_normalized_2d(ctx, body, image, coord, lod)?;
    Ok(crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::Select,
        vector_float_type,
        vec![
            Operand::IdRef(pixel),
            Operand::IdRef(normalized),
            Operand::IdRef(coord),
        ],
    ))
}

pub(super) fn sampler_flag_word(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    query_table: Word,
    pointer: Word,
    uint: Word,
    zero: Word,
    sampler_count: Word,
    sampler_token: Word,
) -> Word {
    let bool_type = ctx.ty_bool();
    let sampler_offset = bounded_table_base(ctx, body, query_table, pointer, uint, bool_type, zero);
    let one = ctx.const_uint(1);
    let twice_count = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::ShiftLeftLogical,
        uint,
        vec![Operand::IdRef(sampler_count), Operand::IdRef(one)],
    );
    let flags_base = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(sampler_offset), Operand::IdRef(twice_count)],
    );
    let at = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(flags_base), Operand::IdRef(sampler_token)],
    );
    load_word(ctx, body, query_table, pointer, uint, zero, at)
}

pub(super) fn pixel_coordinate_to_normalized_2d(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    image: Word,
    coord: Word,
    lod: Word,
) -> Result<Word, String> {
    let defs = definitions(ctx);
    let coord_type = type_from_value_or_alias(coord, &defs)
        .ok_or("fragment LOD query coordinate has no type")?;
    let float_type = ctx.ty_float();
    let vector_float_type = ctx.ty_vecf(2);
    if coord_type != vector_float_type {
        return Err("fragment LOD query pixel coordinate is not a two-component float".into());
    }
    let size_type = ctx.ty_vec_uint(2);
    let size = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::ImageQuerySizeLod,
        size_type,
        vec![Operand::IdRef(image), Operand::IdRef(lod)],
    );
    let uint = ctx.ty_uint();
    let mut components = Vec::with_capacity(2);
    for component in 0..2 {
        let extent = crate::passes::resources::gpu_arguments::value(
            ctx,
            body,
            Op::CompositeExtract,
            uint,
            vec![Operand::IdRef(size), Operand::LiteralBit32(component)],
        );
        let extent_float = crate::passes::resources::gpu_arguments::value(
            ctx,
            body,
            Op::ConvertUToF,
            float_type,
            vec![Operand::IdRef(extent)],
        );
        let coordinate = crate::passes::resources::gpu_arguments::value(
            ctx,
            body,
            Op::CompositeExtract,
            float_type,
            vec![Operand::IdRef(coord), Operand::LiteralBit32(component)],
        );
        let normalized = crate::passes::resources::gpu_arguments::value(
            ctx,
            body,
            Op::FDiv,
            float_type,
            vec![Operand::IdRef(coordinate), Operand::IdRef(extent_float)],
        );
        components.push(Operand::IdRef(normalized));
    }
    Ok(crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::CompositeConstruct,
        vector_float_type,
        components,
    ))
}

pub(super) fn safe_image_index(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    query_table: Word,
    pointer: Word,
    uint: Word,
    bool_type: Word,
    zero: Word,
    base: Word,
    image_count: Word,
    image_index: Word,
    shape: SampledDescriptorShape,
) -> Result<SafeImageIndex, String> {
    let clamped = clamp_index(ctx, body, uint, bool_type, image_index, image_count, zero);
    let eight = ctx.const_uint(8);
    let row = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::IMul,
        uint,
        vec![Operand::IdRef(clamped), Operand::IdRef(eight)],
    );
    let row = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(base), Operand::IdRef(row)],
    );
    let six = ctx.const_uint(6);
    let seven = ctx.const_uint(7);
    let shape_at = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(row), Operand::IdRef(six)],
    );
    let flags_at = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(row), Operand::IdRef(seven)],
    );
    let stored_shape = load_word(ctx, body, query_table, pointer, uint, zero, shape_at);
    let stored_flags = load_word(ctx, body, query_table, pointer, uint, zero, flags_at);
    let tag = ctx.const_uint(shape_tag(shape)?);
    let shape_ok = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::IEqual,
        bool_type,
        vec![Operand::IdRef(stored_shape), Operand::IdRef(tag)],
    );
    let expected_ms = ctx.const_uint(u32::from(shape.multisampled));
    let ms_ok = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::IEqual,
        bool_type,
        vec![Operand::IdRef(stored_flags), Operand::IdRef(expected_ms)],
    );
    let valid = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::LogicalAnd,
        bool_type,
        vec![Operand::IdRef(shape_ok), Operand::IdRef(ms_ok)],
    );
    let nonzero = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::INotEqual,
        bool_type,
        vec![Operand::IdRef(clamped), Operand::IdRef(zero)],
    );
    let valid = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::LogicalAnd,
        bool_type,
        vec![Operand::IdRef(valid), Operand::IdRef(nonzero)],
    );
    let dummy = if ctx.argument_table_version >= 9 {
        ctx.null_descriptor_index(
            ImageShape {
                dim: shape.dim,
                arrayed: shape.arrayed,
                depth: shape.depth,
                comp: shape.comp,
                multisampled: shape.multisampled,
                access: ImageAccess::Sampled,
            },
            Some(
                resource_variable(&ctx.module, 0, ARGUMENT_RESOURCE_TABLE_BINDING)
                    .ok_or("query replay lost the token table")?,
            ),
            body,
        )?
    } else {
        crate::passes::resources::gpu_arguments::value(
            ctx,
            body,
            Op::IAdd,
            uint,
            vec![Operand::IdRef(image_count), Operand::IdRef(tag)],
        )
    };
    let index = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::Select,
        uint,
        vec![
            Operand::IdRef(valid),
            Operand::IdRef(clamped),
            Operand::IdRef(dummy),
        ],
    );
    Ok(SafeImageIndex { index, valid })
}

pub(super) fn descriptor_load(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    operand: DescriptorOperand,
    index: Word,
) -> Word {
    let pointer = crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::AccessChain,
        operand.pointer_type,
        vec![Operand::IdRef(operand.array), Operand::IdRef(index)],
    );
    crate::passes::resources::gpu_arguments::value(
        ctx,
        body,
        Op::Load,
        operand.element_type,
        vec![Operand::IdRef(pointer)],
    )
}
