use super::*;

pub(super) fn rewrite_query_as_enumeration(
    ctx: &mut Ctx,
    function_index: usize,
    block_index: usize,
    query_index: usize,
    rewrite: &QueryRewrite,
    table: Word,
    query_table: Word,
) -> Result<Vec<Word>, String> {
    let block = ctx.module.functions[function_index].blocks[block_index].clone();
    if block
        .instructions
        .iter()
        .any(|instruction| instruction.class.opcode == Op::LoopMerge)
    {
        return Err("descriptor enumeration cannot split a structured loop-header block".into());
    }
    let original = block.instructions[query_index].clone();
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
    let (source_coord, dead_candidates) =
        match unwrap_normalized_query_coordinate(*coord, *original_image, &defs) {
            Some(unwrapped) => (unwrapped.raw, unwrapped.dead_candidates),
            None => (*coord, Vec::new()),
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
    let one = ctx.const_uint(1);
    let original_label = block
        .label
        .as_ref()
        .and_then(|label| label.result_id)
        .ok_or("fragment LOD query block has no label")?;
    let mut prefix = block.instructions[..query_index].to_vec();
    let tail = block.instructions[query_index + 1..].to_vec();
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
    let image_limit = if rewrite.image.is_some() {
        image_count
    } else {
        one
    };
    let sampler_limit = if rewrite.sampler.is_some() {
        sampler_count
    } else {
        one
    };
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
    let sampler_token = rewrite.sampler.map(|sampler| {
        clamp_index(
            ctx,
            &mut prefix,
            uint,
            bool_type,
            sampler.token_index,
            sampler_limit,
            zero,
        )
    });
    let initial = ctx.get_or_create(Op::ConstantNull, Some(result_type), vec![]);

    let outer_header = ctx.module.fresh_id();
    let outer_body = ctx.module.fresh_id();
    let inner_header = ctx.module.fresh_id();
    let inner_body = ctx.module.fresh_id();
    let inner_continue = ctx.module.fresh_id();
    let inner_merge = ctx.module.fresh_id();
    let outer_continue = ctx.module.fresh_id();
    let outer_merge = ctx.module.fresh_id();

    prefix.push(Instruction::new(
        Op::Branch,
        None,
        None,
        vec![Operand::IdRef(outer_header)],
    ));

    let outer_index = ctx.module.fresh_id();
    let outer_value = ctx.module.fresh_id();
    let outer_next_index = ctx.module.fresh_id();
    let outer_next_value = ctx.module.fresh_id();
    let inner_index = ctx.module.fresh_id();
    let inner_value = ctx.module.fresh_id();
    let inner_next_index = ctx.module.fresh_id();
    let inner_next_value = ctx.module.fresh_id();
    let outer_condition = ctx.module.fresh_id();
    let inner_condition = ctx.module.fresh_id();

    let mut outer_header_body = vec![
        Instruction::new(
            Op::Phi,
            Some(uint),
            Some(outer_index),
            vec![
                Operand::IdRef(zero),
                Operand::IdRef(original_label),
                Operand::IdRef(outer_next_index),
                Operand::IdRef(outer_continue),
            ],
        ),
        Instruction::new(
            Op::Phi,
            Some(result_type),
            Some(outer_value),
            vec![
                Operand::IdRef(initial),
                Operand::IdRef(original_label),
                Operand::IdRef(outer_next_value),
                Operand::IdRef(outer_continue),
            ],
        ),
        Instruction::new(
            Op::ULessThan,
            Some(bool_type),
            Some(outer_condition),
            vec![Operand::IdRef(outer_index), Operand::IdRef(image_limit)],
        ),
        Instruction::new(
            Op::LoopMerge,
            None,
            None,
            vec![
                Operand::IdRef(outer_merge),
                Operand::IdRef(outer_continue),
                Operand::LoopControl(LoopControl::NONE),
            ],
        ),
    ];
    outer_header_body.push(Instruction::new(
        Op::BranchConditional,
        None,
        None,
        vec![
            Operand::IdRef(outer_condition),
            Operand::IdRef(outer_body),
            Operand::IdRef(outer_merge),
        ],
    ));

    let outer_body_body = vec![Instruction::new(
        Op::Branch,
        None,
        None,
        vec![Operand::IdRef(inner_header)],
    )];

    let mut inner_header_body = vec![
        Instruction::new(
            Op::Phi,
            Some(uint),
            Some(inner_index),
            vec![
                Operand::IdRef(zero),
                Operand::IdRef(outer_body),
                Operand::IdRef(inner_next_index),
                Operand::IdRef(inner_continue),
            ],
        ),
        Instruction::new(
            Op::Phi,
            Some(result_type),
            Some(inner_value),
            vec![
                Operand::IdRef(outer_value),
                Operand::IdRef(outer_body),
                Operand::IdRef(inner_next_value),
                Operand::IdRef(inner_continue),
            ],
        ),
        Instruction::new(
            Op::ULessThan,
            Some(bool_type),
            Some(inner_condition),
            vec![Operand::IdRef(inner_index), Operand::IdRef(sampler_limit)],
        ),
        Instruction::new(
            Op::LoopMerge,
            None,
            None,
            vec![
                Operand::IdRef(inner_merge),
                Operand::IdRef(inner_continue),
                Operand::LoopControl(LoopControl::NONE),
            ],
        ),
    ];
    inner_header_body.push(Instruction::new(
        Op::BranchConditional,
        None,
        None,
        vec![
            Operand::IdRef(inner_condition),
            Operand::IdRef(inner_body),
            Operand::IdRef(inner_merge),
        ],
    ));

    let mut inner_body_body = Vec::new();
    let safe_image = if rewrite.image.is_some() {
        Some(safe_image_index(
            ctx,
            &mut inner_body_body,
            query_table,
            word_pointer,
            uint,
            bool_type,
            zero,
            base,
            image_limit,
            outer_index,
            rewrite.shape,
        )?)
    } else {
        None
    };
    let image = if let (Some(image), Some(safe_image)) = (rewrite.image, safe_image) {
        descriptor_load(ctx, &mut inner_body_body, image, safe_image.index)
    } else {
        *original_image
    };
    let sampler = if let Some(sampler) = rewrite.sampler {
        let sampler_index = clamp_index(
            ctx,
            &mut inner_body_body,
            uint,
            bool_type,
            inner_index,
            sampler_limit,
            zero,
        );
        descriptor_load(ctx, &mut inner_body_body, sampler, sampler_index)
    } else {
        *original_sampler
    };
    let query_coord = query_coordinate(
        ctx,
        &mut inner_body_body,
        query_table,
        word_pointer,
        uint,
        bool_type,
        zero,
        sampler_count,
        image,
        sampler,
        rewrite.sampler.map(|_| inner_index),
        source_coord,
        zero,
    )?;
    let sampled_image = crate::passes::resources::gpu_arguments::value(
        ctx,
        &mut inner_body_body,
        Op::SampledImage,
        sampled_type,
        vec![Operand::IdRef(image), Operand::IdRef(sampler)],
    );
    let query = crate::passes::resources::gpu_arguments::value(
        ctx,
        &mut inner_body_body,
        Op::ImageQueryLod,
        result_type,
        vec![Operand::IdRef(sampled_image), Operand::IdRef(query_coord)],
    );
    let image_match = if let (Some(image_token), Some(safe_image)) = (image_token, safe_image) {
        let equal = crate::passes::resources::gpu_arguments::value(
            ctx,
            &mut inner_body_body,
            Op::IEqual,
            bool_type,
            vec![
                Operand::IdRef(image_token.index),
                Operand::IdRef(outer_index),
            ],
        );
        crate::passes::resources::gpu_arguments::value(
            ctx,
            &mut inner_body_body,
            Op::LogicalAnd,
            bool_type,
            vec![Operand::IdRef(safe_image.valid), Operand::IdRef(equal)],
        )
    } else {
        ctx.const_bool_of(bool_type, true)
    };
    let selected = if let Some(sampler_token) = sampler_token {
        let sampler_match = crate::passes::resources::gpu_arguments::value(
            ctx,
            &mut inner_body_body,
            Op::IEqual,
            bool_type,
            vec![Operand::IdRef(sampler_token), Operand::IdRef(inner_index)],
        );
        let both = crate::passes::resources::gpu_arguments::value(
            ctx,
            &mut inner_body_body,
            Op::LogicalAnd,
            bool_type,
            vec![Operand::IdRef(image_match), Operand::IdRef(sampler_match)],
        );
        crate::passes::resources::gpu_arguments::value(
            ctx,
            &mut inner_body_body,
            Op::Select,
            result_type,
            vec![
                Operand::IdRef(both),
                Operand::IdRef(query),
                Operand::IdRef(inner_value),
            ],
        )
    } else {
        crate::passes::resources::gpu_arguments::value(
            ctx,
            &mut inner_body_body,
            Op::Select,
            result_type,
            vec![
                Operand::IdRef(image_match),
                Operand::IdRef(query),
                Operand::IdRef(inner_value),
            ],
        )
    };
    inner_body_body.push(Instruction::new(
        Op::Branch,
        None,
        None,
        vec![Operand::IdRef(inner_continue)],
    ));

    let inner_continue_body = vec![
        Instruction::new(
            Op::IAdd,
            Some(uint),
            Some(inner_next_index),
            vec![Operand::IdRef(inner_index), Operand::IdRef(one)],
        ),
        Instruction::new(
            Op::CopyObject,
            Some(result_type),
            Some(inner_next_value),
            vec![Operand::IdRef(selected)],
        ),
        Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(inner_header)]),
    ];
    let inner_merge_body = vec![Instruction::new(
        Op::Branch,
        None,
        None,
        vec![Operand::IdRef(outer_continue)],
    )];
    let outer_continue_body = vec![
        Instruction::new(
            Op::IAdd,
            Some(uint),
            Some(outer_next_index),
            vec![Operand::IdRef(outer_index), Operand::IdRef(one)],
        ),
        Instruction::new(
            Op::CopyObject,
            Some(result_type),
            Some(outer_next_value),
            vec![Operand::IdRef(inner_value)],
        ),
        Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(outer_header)]),
    ];
    let mut outer_merge_body = vec![Instruction::new(
        Op::CopyObject,
        Some(result_type),
        Some(result_id),
        vec![Operand::IdRef(outer_value)],
    )];
    outer_merge_body.extend(tail);

    let make_block = |label: Word, instructions: Vec<Instruction>| Block {
        label: Some(Instruction::new(Op::Label, None, Some(label), vec![])),
        instructions,
    };
    let inserted = vec![
        make_block(outer_header, outer_header_body),
        make_block(outer_body, outer_body_body),
        make_block(inner_header, inner_header_body),
        make_block(inner_body, inner_body_body),
        make_block(inner_continue, inner_continue_body),
        make_block(inner_merge, inner_merge_body),
        make_block(outer_continue, outer_continue_body),
        make_block(outer_merge, outer_merge_body),
    ];
    ctx.module.functions[function_index].blocks[block_index].instructions = prefix;
    // Update existing successor phis before inserting phis whose initial edge still comes from
    // the original block.
    repoint_phi_predecessor(
        &mut ctx.module.functions[function_index],
        original_label,
        outer_merge,
    );
    ctx.module.functions[function_index]
        .blocks
        .splice(block_index + 1..block_index + 1, inserted);
    Ok(dead_candidates)
}

pub(super) fn repoint_phi_predecessor(function: &mut Function, old: Word, new: Word) {
    for block in &mut function.blocks {
        for instruction in &mut block.instructions {
            if instruction.class.opcode != Op::Phi {
                continue;
            }
            for pair in instruction.operands.chunks_exact_mut(2) {
                if pair.get(1) == Some(&Operand::IdRef(old)) {
                    pair[1] = Operand::IdRef(new);
                }
            }
        }
    }
}
