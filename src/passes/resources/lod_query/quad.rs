use super::*;

pub(super) fn rewrite_quad_query(
    ctx: &mut Ctx,
    function_index: usize,
    block_index: usize,
    query_index: usize,
    rewrite: &QueryRewrite,
    table: Word,
    query_table: Word,
) -> Result<Vec<Word>, String> {
    let original =
        ctx.module.functions[function_index].blocks[block_index].instructions[query_index].clone();
    let Some(Operand::IdRef(sampled)) = original.operands.first() else {
        return Err("fragment LOD query has no sampled image".into());
    };
    let Some(Operand::IdRef(coord)) = original.operands.get(1) else {
        return Err("fragment LOD query has no coordinate".into());
    };
    let defs = definitions(ctx);
    let sampled_type = defs
        .get(sampled)
        .and_then(|definition| definition.result_type)
        .ok_or("fragment LOD query sampled image has no type")?;
    let sampled_definition = defs
        .get(sampled)
        .ok_or("fragment LOD query sampled image is undefined")?;
    let [Operand::IdRef(original_image), Operand::IdRef(original_sampler)] =
        sampled_definition.operands.as_slice()
    else {
        return Err("fragment LOD query sampled image has invalid operands".into());
    };
    let result_type = original
        .result_type
        .ok_or("fragment LOD query has no result type")?;
    let result_id = original
        .result_id
        .ok_or("fragment LOD query has no result id")?;
    let uint = ctx.ty_uint();
    let bool_type = ctx.ty_bool();
    let word_pointer = ctx.ty_ptr(StorageClass::StorageBuffer, uint);
    let zero = ctx.const_uint(0);
    let mut prefix = Vec::new();
    let table_words = crate::passes::resources::gpu_arguments::value(
        ctx,
        &mut prefix,
        Op::ArrayLength,
        uint,
        vec![Operand::IdRef(query_table), Operand::LiteralBit32(0)],
    );
    let eight = ctx.const_uint(8);
    let three = ctx.const_uint(3);
    let maximum_images = crate::passes::resources::gpu_arguments::value(
        ctx,
        &mut prefix,
        Op::UDiv,
        uint,
        vec![Operand::IdRef(table_words), Operand::IdRef(eight)],
    );
    let maximum_samplers = crate::passes::resources::gpu_arguments::value(
        ctx,
        &mut prefix,
        Op::UDiv,
        uint,
        vec![Operand::IdRef(table_words), Operand::IdRef(three)],
    );
    let image_count = load_count(ctx, &mut prefix, table, word_pointer, uint, zero, 1);
    let image_count = bounded_count(ctx, &mut prefix, uint, image_count, maximum_images);
    let sampler_count = load_count(ctx, &mut prefix, table, word_pointer, uint, zero, 5);
    let sampler_count = bounded_count(ctx, &mut prefix, uint, sampler_count, maximum_samplers);
    let base = dimension_base(
        ctx,
        &mut prefix,
        query_table,
        word_pointer,
        uint,
        bool_type,
        zero,
        sampler_count,
    );
    let image_token = rewrite
        .image
        .map(|image| {
            safe_image_index(
                ctx,
                &mut prefix,
                query_table,
                word_pointer,
                uint,
                bool_type,
                zero,
                base,
                image_count,
                image.token_index,
                rewrite.shape,
            )
        })
        .transpose()?;
    let image_valid = image_token.map(|safe| safe.valid);
    let image_source_index = image_token.map(|safe| safe.index);
    let sampler_token = rewrite.sampler.map(|sampler| {
        clamp_index(
            ctx,
            &mut prefix,
            uint,
            bool_type,
            sampler.token_index,
            sampler_count,
            zero,
        )
    });

    let (source_coord, dead_candidates) =
        match unwrap_normalized_query_coordinate(*coord, *original_image, &defs) {
            Some(unwrapped) => (unwrapped.raw, unwrapped.dead_candidates),
            None => (*coord, Vec::new()),
        };

    let mut broadcasts = [0; QUAD_LANES];
    let mut sampler_broadcasts = [0; QUAD_LANES];
    let mut queries = [0; QUAD_LANES];
    let mut matches = [0; QUAD_LANES];
    for lane in 0..QUAD_LANES {
        let image_index = if let Some(image_source_index) = image_source_index {
            let broadcast =
                broadcast_index(ctx, &mut prefix, uint, image_source_index, lane as u32);
            broadcasts[lane] = broadcast;
            broadcast
        } else {
            *original_image
        };
        let sampler_index = if let Some(sampler_token) = sampler_token {
            let broadcast = broadcast_index(ctx, &mut prefix, uint, sampler_token, lane as u32);
            sampler_broadcasts[lane] = broadcast;
            broadcast
        } else {
            *original_sampler
        };
        let image = if let Some(image) = rewrite.image {
            descriptor_load(ctx, &mut prefix, image, image_index)
        } else {
            image_index
        };
        let sampler = if let Some(sampler) = rewrite.sampler {
            descriptor_load(ctx, &mut prefix, sampler, sampler_index)
        } else {
            sampler_index
        };
        let query_coord = query_coordinate(
            ctx,
            &mut prefix,
            query_table,
            word_pointer,
            uint,
            bool_type,
            zero,
            sampler_count,
            image,
            sampler,
            rewrite.sampler.map(|_| sampler_index),
            source_coord,
            zero,
        )?;
        let sampled_image = crate::passes::resources::gpu_arguments::value(
            ctx,
            &mut prefix,
            Op::SampledImage,
            sampled_type,
            vec![Operand::IdRef(image), Operand::IdRef(sampler)],
        );
        queries[lane] = crate::passes::resources::gpu_arguments::value(
            ctx,
            &mut prefix,
            Op::ImageQueryLod,
            result_type,
            vec![Operand::IdRef(sampled_image), Operand::IdRef(query_coord)],
        );
        matches[lane] = image_valid.unwrap_or_else(|| ctx.const_bool_of(bool_type, true));
        if let Some(image_source_index) = image_source_index {
            matches[lane] = crate::passes::resources::gpu_arguments::value(
                ctx,
                &mut prefix,
                Op::IEqual,
                bool_type,
                vec![
                    Operand::IdRef(image_source_index),
                    Operand::IdRef(broadcasts[lane]),
                ],
            );
            if let Some(image_valid) = image_valid {
                matches[lane] = crate::passes::resources::gpu_arguments::value(
                    ctx,
                    &mut prefix,
                    Op::LogicalAnd,
                    bool_type,
                    vec![Operand::IdRef(image_valid), Operand::IdRef(matches[lane])],
                );
            }
        }
        if let Some(sampler_token) = sampler_token {
            let equal = crate::passes::resources::gpu_arguments::value(
                ctx,
                &mut prefix,
                Op::IEqual,
                bool_type,
                vec![
                    Operand::IdRef(sampler_token),
                    Operand::IdRef(sampler_broadcasts[lane]),
                ],
            );
            matches[lane] = if rewrite.image.is_some() {
                crate::passes::resources::gpu_arguments::value(
                    ctx,
                    &mut prefix,
                    Op::LogicalAnd,
                    bool_type,
                    vec![Operand::IdRef(matches[lane]), Operand::IdRef(equal)],
                )
            } else {
                equal
            };
        }
    }
    let initial = ctx.get_or_create(Op::ConstantNull, Some(result_type), vec![]);
    let mut selected = initial;
    for lane in 0..QUAD_LANES {
        selected = crate::passes::resources::gpu_arguments::value(
            ctx,
            &mut prefix,
            Op::Select,
            result_type,
            vec![
                Operand::IdRef(matches[lane]),
                Operand::IdRef(queries[lane]),
                Operand::IdRef(selected),
            ],
        );
    }
    prefix.push(Instruction::new(
        Op::CopyObject,
        Some(result_type),
        Some(result_id),
        vec![Operand::IdRef(selected)],
    ));
    let instructions = &mut ctx.module.functions[function_index].blocks[block_index].instructions;
    instructions.splice(query_index..=query_index, prefix);
    Ok(dead_candidates)
}
