//! Resource handles reached through affine record indexing or device-address pointers.

use super::gpu_arguments::{
    deduplicate_pure_lookup_calls, load_word, lookup_function, raw_buffer, value,
};
use super::*;
use crate::meta::{EmbeddedSampler, EmbeddedTexture};
use spirv::Capability;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ImageShape {
    dim: Dim,
    arrayed: bool,
    depth: bool,
    comp: ImageComp,
    storage: bool,
    multisampled: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PayloadWords {
    low: Word,
    high: Word,
}

#[derive(Clone, Copy, Debug)]
struct SelectPayload {
    result: Word,
    condition: Word,
    true_value: Word,
    false_value: Word,
    words: PayloadWords,
}

#[derive(Clone, Debug)]
struct PhiPayload {
    result: Word,
    incoming: Vec<(Word, Word)>,
    words: PayloadWords,
}

fn word_select(
    select: &SelectPayload,
    payloads: &HashMap<Word, PayloadWords>,
    uint: Word,
) -> [Instruction; 2] {
    let true_words = payloads[&select.true_value];
    let false_words = payloads[&select.false_value];
    [
        Instruction::new(
            Op::Select,
            Some(uint),
            Some(select.words.low),
            vec![
                Operand::IdRef(select.condition),
                Operand::IdRef(true_words.low),
                Operand::IdRef(false_words.low),
            ],
        ),
        Instruction::new(
            Op::Select,
            Some(uint),
            Some(select.words.high),
            vec![
                Operand::IdRef(select.condition),
                Operand::IdRef(true_words.high),
                Operand::IdRef(false_words.high),
            ],
        ),
    ]
}

fn word_phi(
    phi: &PhiPayload,
    payloads: &HashMap<Word, PayloadWords>,
    uint: Word,
) -> [Instruction; 2] {
    let mut low_operands = Vec::with_capacity(phi.incoming.len() * 2);
    let mut high_operands = Vec::with_capacity(phi.incoming.len() * 2);
    for (value, label) in &phi.incoming {
        let words = if *value == phi.result {
            phi.words
        } else {
            payloads[value]
        };
        low_operands.extend([Operand::IdRef(words.low), Operand::IdRef(*label)]);
        high_operands.extend([Operand::IdRef(words.high), Operand::IdRef(*label)]);
    }
    [
        Instruction::new(Op::Phi, Some(uint), Some(phi.words.low), low_operands),
        Instruction::new(Op::Phi, Some(uint), Some(phi.words.high), high_operands),
    ]
}

fn record_payload(
    payloads: &mut HashMap<Word, PayloadWords>,
    id: Word,
    words: PayloadWords,
) -> Result<bool, String> {
    match payloads.get(&id) {
        Some(existing) if *existing != words => Err(format!(
            "GPU argument resource merge has conflicting payloads for value {id}"
        )),
        Some(_) => Ok(false),
        None => {
            payloads.insert(id, words);
            Ok(true)
        }
    }
}

fn record_shape(
    shapes: &mut HashMap<Word, ImageShape>,
    id: Word,
    shape: ImageShape,
) -> Result<bool, String> {
    match shapes.get(&id) {
        Some(existing) if *existing != shape => {
            Err("conflicting image types for one GPU argument resource".into())
        }
        Some(_) => Ok(false),
        None => {
            shapes.insert(id, shape);
            Ok(true)
        }
    }
}

fn lod_query(name: &str) -> bool {
    matches!(
        name,
        "air.calculate_clamped_lod_texture_2d" | "air.calculate_unclamped_lod_texture_2d"
    )
}

fn sampled_operation(name: &str) -> bool {
    name.starts_with("air.sample_") || name.starts_with("air.gather_") || lod_query(name)
}

fn image_query(name: &str) -> Option<(u32, bool)> {
    for (prefix, field, mip) in [
        ("air.get_width_", 0, true),
        ("air.get_height_", 1, true),
        ("air.get_depth_", 2, true),
        ("air.get_array_size_", 3, false),
        ("air.get_num_mip_levels_", 4, false),
        ("air.get_num_samples_", 5, false),
    ] {
        if name.starts_with(prefix) && (name.contains("_texture_") || name.contains("_depth_")) {
            return Some((field, mip));
        }
    }
    None
}

fn image_operation(name: &str) -> bool {
    sampled_operation(name)
        || name.starts_with("air.read_texture")
        || name.starts_with("air.read_depth")
        || name.starts_with("air.write_texture")
        || (name.starts_with("air.get_")
            && super::super::air_calls::intrinsic_texture_shape(name).is_some())
}

fn lower_query(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    inst: &Instruction,
    table: Word,
    selected: Word,
    query: (u32, bool, Dim),
    defs: &HashMap<Word, Instruction>,
) -> Result<(), String> {
    let (field, mip, dim) = query;
    let uint = ctx.ty_uint();
    if inst.result_type != Some(uint) || inst.result_id.is_none() {
        return Err("GPU argument image query must return a 32-bit integer".into());
    }
    let args = &inst.operands[1..];
    if args.is_empty() || args.len() > if mip { 2 } else { 1 } {
        return Err("invalid GPU argument image query operands".into());
    }
    if dim == Dim::Dim1D {
        if mip
            && args.get(1).is_some_and(|arg| {
                !matches!(arg, Operand::IdRef(lod) if defs.get(lod).is_some_and(|def| {
                    def.result_type == Some(uint) && (def.class.opcode == Op::ConstantNull
                        || (def.class.opcode == Op::Constant
                            && def.operands.first() == Some(&Operand::LiteralBit32(0))))
                }))
            })
        {
            return Err("1D texture requires zero LOD".into());
        }
        if field == 4 {
            let zero = ctx.const_uint(0);
            body.push(Instruction::new(
                Op::CopyObject,
                Some(uint),
                inst.result_id,
                vec![Operand::IdRef(zero)],
            ));
            return Ok(());
        }
    }
    let pointer = ctx.ty_ptr(StorageClass::StorageBuffer, uint);
    let zero = ctx.const_uint(0);
    let four = ctx.const_uint(4);
    let five = ctx.const_uint(5);
    let one = ctx.const_uint(1);
    let eight = ctx.const_uint(8);
    let field = ctx.const_uint(field);
    // The dimensions follow the final token list. Both descriptors alias the same immutable table.
    let last = load_word(ctx, body, table, pointer, uint, zero, four);
    let count = load_word(ctx, body, table, pointer, uint, zero, five);
    // ABI 8 inserts one sampler-coordinate flag word after the ordinary/comparison token
    // pair for every sampler token. Query rows follow that tail.
    let tail_factor = ctx.const_uint(if ctx.normalized_sampler_coordinates {
        3
    } else {
        2
    });
    let tokens_and_flags = value(
        ctx,
        body,
        Op::IMul,
        uint,
        vec![Operand::IdRef(count), Operand::IdRef(tail_factor)],
    );
    let base = value(
        ctx,
        body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(last), Operand::IdRef(tokens_and_flags)],
    );
    let row = value(
        ctx,
        body,
        Op::IMul,
        uint,
        vec![Operand::IdRef(selected), Operand::IdRef(eight)],
    );
    let row = value(
        ctx,
        body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(base), Operand::IdRef(row)],
    );
    let offset = value(
        ctx,
        body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(row), Operand::IdRef(field)],
    );
    let extent = load_word(ctx, body, table, pointer, uint, zero, offset);
    let result = if mip && dim != Dim::Dim1D {
        let lod = match args.get(1) {
            Some(Operand::IdRef(lod)) => {
                if defs.get(lod).and_then(|inst| inst.result_type) != Some(uint) {
                    return Err("GPU argument mip level must contain 32 bits".into());
                }
                *lod
            }
            None => zero,
            _ => return Err("GPU argument mip level must be an integer value".into()),
        };
        let levels_at = value(
            ctx,
            body,
            Op::IAdd,
            uint,
            vec![Operand::IdRef(row), Operand::IdRef(four)],
        );
        let levels = load_word(ctx, body, table, pointer, uint, zero, levels_at);
        let boolean = ctx.ty_bool();
        let valid = value(
            ctx,
            body,
            Op::ULessThan,
            boolean,
            vec![Operand::IdRef(lod), Operand::IdRef(levels)],
        );
        let limit = ctx.const_uint(31);
        let small = value(
            ctx,
            body,
            Op::ULessThanEqual,
            boolean,
            vec![Operand::IdRef(lod), Operand::IdRef(limit)],
        );
        let safe_lod = value(
            ctx,
            body,
            Op::Select,
            uint,
            vec![
                Operand::IdRef(small),
                Operand::IdRef(lod),
                Operand::IdRef(limit),
            ],
        );
        let scaled = value(
            ctx,
            body,
            Op::ShiftRightLogical,
            uint,
            vec![Operand::IdRef(extent), Operand::IdRef(safe_lod)],
        );
        let empty = value(
            ctx,
            body,
            Op::IEqual,
            boolean,
            vec![Operand::IdRef(scaled), Operand::IdRef(zero)],
        );
        let scaled = value(
            ctx,
            body,
            Op::Select,
            uint,
            vec![
                Operand::IdRef(empty),
                Operand::IdRef(one),
                Operand::IdRef(scaled),
            ],
        );
        value(
            ctx,
            body,
            Op::Select,
            uint,
            vec![
                Operand::IdRef(valid),
                Operand::IdRef(scaled),
                Operand::IdRef(zero),
            ],
        )
    } else {
        extent
    };
    body.push(Instruction::new(
        Op::CopyObject,
        inst.result_type,
        inst.result_id,
        vec![Operand::IdRef(result)],
    ));
    Ok(())
}

fn image_shape(
    name: &str,
    inst: &Instruction,
    defs: &HashMap<Word, Instruction>,
) -> Result<Option<ImageShape>, String> {
    let sample = sampled_operation(name);
    let read = name.starts_with("air.read_texture") || name.starts_with("air.read_depth");
    let write = name.starts_with("air.write_texture");
    if !(sample || read || write) {
        return Ok(None);
    }
    let (dim, arrayed) = super::super::air_calls::intrinsic_texture_shape(name)
        .ok_or("GPU argument texture intrinsic has no known shape")?;
    let component = name
        .rsplit('.')
        .next()
        .ok_or("missing image component type")?;
    let comp = match component {
        "v4f16" | "v4f32" | "f16" | "f32" => ImageComp::Float,
        "v4i16" | "v4i32" | "i16" | "i32" => {
            if name.split('.').any(|part| part == "u") {
                ImageComp::Uint
            } else {
                ImageComp::Sint
            }
        }
        // LOD query symbols do not encode the component type; another typed use must establish it.
        _ if lod_query(name) => return Ok(None),
        _ => return Err(format!("unknown GPU argument image component in {name}")),
    };
    let storage = if sample {
        false
    } else {
        let access = inst
            .operands
            .last()
            .and_then(|operand| match operand {
                Operand::IdRef(id) => defs.get(id),
                _ => None,
            })
            .filter(|def| def.class.opcode == Op::Constant)
            .and_then(|def| match def.operands.as_slice() {
                [Operand::LiteralBit32(value)] => Some(*value),
                _ => None,
            })
            .ok_or("GPU argument image access must be a constant AIR access class")?;
        match access {
            0 | 1 if !write => false,
            2 if write => true,
            3 => true,
            _ => {
                return Err(format!(
                    "invalid GPU argument image access {access} for {name}"
                ))
            }
        }
    };
    let multisampled = name
        .split('.')
        .nth(1)
        .is_some_and(|family| family.ends_with("_ms") || family.ends_with("_ms_array"));
    if storage && multisampled {
        return Err("GPU argument multisampled storage images are unsupported".into());
    }
    Ok(Some(ImageShape {
        dim,
        arrayed,
        depth: super::discovery::texture_intrinsic_uses_depth_image(name),
        comp,
        storage,
        multisampled,
    }))
}

/// Keep the static ABI when every token has a representable root/field coordinate. Otherwise
/// consume the emitter's actual token words, so nested addresses are evaluated on the GPU.
pub(in crate::passes) fn lower_argument_resource_graph(
    ctx: &mut Ctx,
    entry: usize,
    textures: &[EmbeddedTexture],
    samplers: &[EmbeddedSampler],
) -> Result<bool, String> {
    let mut payloads = ctx
        .emit_sidecar
        .opaque_resource_payloads
        .iter()
        .map(|fact| {
            (
                fact.id,
                PayloadWords {
                    low: fact.low,
                    high: fact.high,
                },
            )
        })
        .collect::<HashMap<_, _>>();
    if payloads.is_empty() {
        return Ok(false);
    }
    let mut covered = HashSet::new();
    for (param, offset, length) in textures
        .iter()
        .map(|field| {
            (
                field.buffer_param_index,
                field.field_offset,
                field.array_length.unwrap_or(1),
            )
        })
        .chain(samplers.iter().map(|field| {
            (
                field.buffer_param_index,
                field.field_offset,
                field.array_length.unwrap_or(1),
            )
        }))
    {
        let Some(root) = ctx.module.functions[entry]
            .parameters
            .get(param as usize)
            .and_then(|p| p.result_id)
        else {
            continue;
        };
        let start = u64::from(offset);
        let end = start + u64::from(length) * 8;
        covered.extend(
            ctx.emit_sidecar
                .buffer_pointer_field_loads
                .iter()
                .filter(|fact| {
                    fact.root == root
                        && fact.byte_offset >= start
                        && fact.byte_offset < end
                        && (fact.byte_offset - start) % 8 == 0
                })
                .map(|fact| fact.id),
        );
        covered.extend(
            ctx.emit_sidecar
                .buffer_pointer_dynamic_field_loads
                .iter()
                .filter(|fact| fact.root == root && fact.byte_offset == start)
                .map(|fact| fact.id),
        );
    }
    let instructions = ctx.module.functions[entry]
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .cloned()
        .collect::<Vec<_>>();
    let entry_used = instructions
        .iter()
        .flat_map(|instruction| &instruction.operands)
        .filter_map(|operand| match operand {
            Operand::IdRef(id) => Some(*id),
            _ => None,
        })
        .collect::<HashSet<_>>();
    let entry_defined = instructions
        .iter()
        .filter_map(|instruction| instruction.result_id)
        .collect::<HashSet<_>>();
    let merge_facts = ctx
        .emit_sidecar
        .opaque_resource_merges
        .iter()
        .map(|fact| (fact.result, fact))
        .collect::<HashMap<_, _>>();
    let mut relevant_merges = HashSet::new();
    let mut pending_merges = merge_facts
        .keys()
        .filter(|result| entry_used.contains(result) || entry_defined.contains(result))
        .copied()
        .collect::<Vec<_>>();
    while let Some(result) = pending_merges.pop() {
        if !relevant_merges.insert(result) {
            continue;
        }
        let Some(fact) = merge_facts.get(&result) else {
            continue;
        };
        let inputs = match &fact.kind {
            crate::emit_sidecar::OpaqueResourceMergeKind::Select {
                true_value,
                false_value,
                ..
            } => vec![*true_value, *false_value],
            crate::emit_sidecar::OpaqueResourceMergeKind::Phi { incoming } => {
                incoming.iter().map(|(value, _)| *value).collect()
            }
        };
        pending_merges.extend(
            inputs
                .into_iter()
                .filter(|value| merge_facts.contains_key(value)),
        );
    }
    let copies = instructions
        .iter()
        .filter(|inst| matches!(inst.class.opcode, Op::CopyObject | Op::Bitcast))
        .filter_map(|inst| match (inst.result_id, inst.operands.first()) {
            (Some(id), Some(Operand::IdRef(source))) => Some((id, *source)),
            _ => None,
        })
        .collect::<Vec<_>>();
    // The native emitter preserves opaque resource selects/phis as typed sidecar facts. It cannot
    // leave the source pointer merge in SPIR-V: a Logical entry placeholder has no descriptor
    // identity, and final image-select construction runs only after this resource pass.
    let mut select_candidates = Vec::new();
    let mut phi_candidates = Vec::new();
    for fact in &ctx.emit_sidecar.opaque_resource_merges {
        if !relevant_merges.contains(&fact.result) {
            continue;
        }
        match &fact.kind {
            crate::emit_sidecar::OpaqueResourceMergeKind::Select {
                condition,
                true_value,
                false_value,
            } => {
                select_candidates.push((fact.result, *condition, *true_value, *false_value));
            }
            crate::emit_sidecar::OpaqueResourceMergeKind::Phi { incoming } => {
                phi_candidates.push((fact.result, incoming.clone()));
            }
        }
    }
    let candidate_results = select_candidates
        .iter()
        .map(|(result, ..)| *result)
        .chain(phi_candidates.iter().map(|(result, _)| *result))
        .collect::<HashSet<_>>();
    let merge_blocks = ctx
        .emit_sidecar
        .opaque_resource_merges
        .iter()
        .filter(|fact| relevant_merges.contains(&fact.result))
        .map(|fact| (fact.result, fact.block))
        .collect::<HashMap<_, _>>();
    let present_merge_results = instructions
        .iter()
        .filter(|instruction| matches!(instruction.class.opcode, Op::Select | Op::Phi))
        .filter_map(|instruction| instruction.result_id)
        .collect::<HashSet<_>>();
    let mut selects = HashMap::<Word, SelectPayload>::new();
    let mut phis = HashMap::<Word, PhiPayload>::new();
    loop {
        let before = (payloads.len(), covered.len());
        for &(id, source) in &copies {
            if let Some(&words) = payloads.get(&source) {
                record_payload(&mut payloads, id, words)?;
            }
            if let Some(&words) = payloads.get(&id) {
                record_payload(&mut payloads, source, words)?;
            }
            if covered.contains(&source) {
                covered.insert(id);
            }
            if covered.contains(&id) {
                covered.insert(source);
            }
        }
        for &(result, condition, true_value, false_value) in &select_candidates {
            if selects.contains_key(&result) {
                continue;
            }
            if !payloads.contains_key(&true_value) || !payloads.contains_key(&false_value) {
                continue;
            }
            let words = PayloadWords {
                low: ctx.module.fresh_id(),
                high: ctx.module.fresh_id(),
            };
            record_payload(&mut payloads, result, words)?;
            selects.insert(
                result,
                SelectPayload {
                    result,
                    condition,
                    true_value,
                    false_value,
                    words,
                },
            );
        }
        for (result, incoming) in &phi_candidates {
            if phis.contains_key(result) {
                continue;
            }
            let non_self = incoming
                .iter()
                .filter(|(value, _)| value != result)
                .map(|(value, _)| *value)
                .collect::<Vec<_>>();
            if non_self.is_empty() || !non_self.iter().any(|value| payloads.contains_key(value)) {
                continue;
            }
            let words = PayloadWords {
                low: ctx.module.fresh_id(),
                high: ctx.module.fresh_id(),
            };
            record_payload(&mut payloads, *result, words)?;
            phis.insert(
                *result,
                PhiPayload {
                    result: *result,
                    incoming: incoming.clone(),
                    words,
                },
            );
        }
        if before == (payloads.len(), covered.len()) {
            break;
        }
    }
    let names = air_names(&ctx.module);
    for select in selects.values() {
        if !payloads.contains_key(&select.true_value) || !payloads.contains_key(&select.false_value)
        {
            return Err(format!(
                "GPU argument select {} has an unresolved resource payload",
                select.result
            ));
        }
    }
    for phi in phis.values() {
        if phi
            .incoming
            .iter()
            .any(|(value, _)| !payloads.contains_key(value))
        {
            return Err(format!(
                "GPU argument phi {} has an unresolved resource payload",
                phi.result
            ));
        }
    }
    for inst in &instructions {
        let (Op::FunctionCall, Some(Operand::IdRef(callee))) =
            (inst.class.opcode, inst.operands.first())
        else {
            continue;
        };
        let Some(name) = names.get(callee) else {
            continue;
        };
        if !image_operation(name) {
            continue;
        }
        for operand in inst.operands.iter().skip(1).take(2) {
            let Operand::IdRef(handle) = operand else {
                continue;
            };
            if !candidate_results.contains(handle) {
                continue;
            }
            if !payloads.contains_key(handle)
                || (!selects.contains_key(handle) && !phis.contains_key(handle))
            {
                return Err(format!(
                    "GPU argument image merge {handle} has no complete resource payload"
                ));
            }
        }
    }
    // Nullness belongs to the serialized handle, including fields that keep the static ABI.
    for block in 0..ctx.module.functions[entry].blocks.len() {
        let instructions = ctx.module.functions[entry].blocks[block]
            .instructions
            .clone();
        let mut body = Vec::with_capacity(instructions.len());
        for inst in instructions {
            let token = match (inst.class.opcode, inst.operands.as_slice()) {
                (Op::FunctionCall, [Operand::IdRef(callee), Operand::IdRef(handle)])
                    if names.get(callee).is_some_and(|name| {
                        crate::air_intrinsics::is_null_texture_intrinsic(name)
                    }) =>
                {
                    payloads.get(handle)
                }
                _ => None,
            };
            if let Some(words) = token {
                let uint = ctx.ty_uint();
                let zero = ctx.const_uint(0);
                let words = value(
                    ctx,
                    &mut body,
                    Op::BitwiseOr,
                    uint,
                    vec![Operand::IdRef(words.low), Operand::IdRef(words.high)],
                );
                body.push(Instruction::new(
                    Op::IEqual,
                    inst.result_type,
                    inst.result_id,
                    vec![Operand::IdRef(words), Operand::IdRef(zero)],
                ));
            } else {
                body.push(inst);
            }
        }
        ctx.module.functions[entry].blocks[block].instructions = body;
    }
    let needs_graph = ctx.module.functions[entry].blocks.iter().flat_map(|block| &block.instructions)
        .filter(|inst| inst.class.opcode == Op::FunctionCall)
        .filter(|inst| matches!(inst.operands.first(), Some(Operand::IdRef(callee)) if names.get(callee).is_some_and(|name| name.starts_with("air.") && (name.contains("_texture_") || name.contains("_depth_")))))
        .any(|inst| inst.operands.iter().skip(1).take(2).any(|operand|
            matches!(operand, Operand::IdRef(id) if payloads.contains_key(id) && !covered.contains(id))));
    if !needs_graph {
        return Ok(false);
    }
    if ctx.descriptor_layout != crate::reflect::DescriptorLayout::default() {
        return Err("GPU argument graphs require the default stage descriptor ABI".into());
    }
    let replaced_merges = selects
        .keys()
        .chain(phis.keys())
        .copied()
        .collect::<HashSet<_>>();
    let uint = ctx.ty_uint();
    let block_by_label = ctx.module.functions[entry]
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(index, block)| {
            block
                .label
                .as_ref()
                .and_then(|label| label.result_id)
                .map(|label| (label, index))
        })
        .collect::<HashMap<_, _>>();
    let mut missing_phis = phis
        .values()
        .filter(|phi| !present_merge_results.contains(&phi.result))
        .cloned()
        .collect::<Vec<_>>();
    missing_phis.sort_by_key(|phi| phi.result);
    let mut pending_phi_by_block = HashMap::<usize, Vec<Instruction>>::new();
    for phi in missing_phis {
        let block = merge_blocks
            .get(&phi.result)
            .and_then(|label| block_by_label.get(label))
            .copied()
            .ok_or_else(|| {
                format!(
                    "GPU argument phi {} has no emitted block for its token materialization",
                    phi.result
                )
            })?;
        pending_phi_by_block
            .entry(block)
            .or_default()
            .extend(word_phi(&phi, &payloads, uint));
    }

    let missing_selects = selects
        .values()
        .filter(|select| !present_merge_results.contains(&select.result))
        .copied()
        .collect::<Vec<_>>();
    let missing_select_results = missing_selects
        .iter()
        .map(|select| select.result)
        .collect::<HashSet<_>>();
    let mut ordered_selects = Vec::with_capacity(missing_selects.len());
    let mut ready_selects = HashSet::new();
    let mut pending_selects = missing_selects;
    while !pending_selects.is_empty() {
        let before = pending_selects.len();
        let mut index = 0;
        while index < pending_selects.len() {
            let select = pending_selects[index];
            let dependencies_ready = [select.true_value, select.false_value]
                .into_iter()
                .filter(|value| missing_select_results.contains(value))
                .all(|value| ready_selects.contains(&value));
            if dependencies_ready {
                ready_selects.insert(select.result);
                ordered_selects.push(pending_selects.remove(index));
            } else {
                index += 1;
            }
        }
        if pending_selects.len() == before {
            // A scalar select cycle has no SSA definition order and is invalid source IR. Keep the
            // remaining deterministic order so the owned module check reports the exact bad use.
            ordered_selects.append(&mut pending_selects);
        }
    }
    let mut pending_select_by_block = HashMap::<usize, HashMap<usize, Vec<Instruction>>>::new();
    for select in ordered_selects {
        let block = merge_blocks
            .get(&select.result)
            .and_then(|label| block_by_label.get(label))
            .copied()
            .ok_or_else(|| {
                format!(
                    "GPU argument select {} has no emitted block for its token materialization",
                    select.result
                )
            })?;
        let instructions = &ctx.module.functions[entry].blocks[block].instructions;
        let terminator = instructions.len().checked_sub(1).ok_or_else(|| {
            format!(
                "GPU argument select {} has an empty emitted block",
                select.result
            )
        })?;
        let anchor = instructions
            .iter()
            .position(|instruction| {
                instruction
                    .operands
                    .iter()
                    .any(|operand| matches!(operand, Operand::IdRef(id) if *id == select.result))
            })
            .unwrap_or(terminator);
        pending_select_by_block
            .entry(block)
            .or_default()
            .entry(anchor)
            .or_default()
            .extend(word_select(&select, &payloads, uint));
    }
    for block in 0..ctx.module.functions[entry].blocks.len() {
        let old = ctx.module.functions[entry].blocks[block]
            .instructions
            .clone();
        let existing_phi_prefix = old
            .iter()
            .take_while(|instruction| instruction.class.opcode == Op::Phi)
            .count();
        let mut rebuilt = Vec::with_capacity(
            old.len()
                + pending_phi_by_block.get(&block).map_or(0, Vec::len)
                + pending_select_by_block
                    .get(&block)
                    .map_or(0, |pending| pending.values().map(Vec::len).sum()),
        );
        for (index, inst) in old.into_iter().enumerate() {
            if index == existing_phi_prefix {
                if let Some(pending) = pending_phi_by_block.get(&block) {
                    rebuilt.extend(pending.iter().cloned());
                }
            }
            if let Some(pending) = pending_select_by_block
                .get(&block)
                .and_then(|pending| pending.get(&index))
            {
                rebuilt.extend(pending.iter().cloned());
            }
            if let Some(select) = inst.result_id.and_then(|id| selects.get(&id)).copied() {
                rebuilt.extend(word_select(&select, &payloads, uint));
                continue;
            }
            if let Some(phi) = inst.result_id.and_then(|id| phis.get(&id)).cloned() {
                rebuilt.extend(word_phi(&phi, &payloads, uint));
                continue;
            }
            rebuilt.push(inst);
        }
        ctx.module.functions[entry].blocks[block].instructions = rebuilt;
    }
    let rebuilt_results = ctx.module.functions[entry]
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|instruction| instruction.result_id)
        .collect::<HashSet<_>>();
    let removed_results = entry_defined
        .difference(&rebuilt_results)
        .copied()
        .collect::<HashSet<_>>();
    ctx.module.debug_names.retain(|inst| {
        !matches!(
            inst.operands.first(),
            Some(Operand::IdRef(id)) if removed_results.contains(id)
        )
    });
    ctx.module.annotations.retain(|inst| {
        !matches!(
            inst.operands.first(),
            Some(Operand::IdRef(id)) if removed_results.contains(id)
        )
    });
    let defs = ctx
        .module
        .all_inst_iter()
        .filter_map(|inst| inst.result_id.map(|id| (id, inst.clone())))
        .collect::<HashMap<_, _>>();
    let mut shapes = HashMap::new();
    for inst in &instructions {
        let (Op::FunctionCall, Some(Operand::IdRef(callee)), Some(Operand::IdRef(handle))) = (
            inst.class.opcode,
            inst.operands.first(),
            inst.operands.get(1),
        ) else {
            continue;
        };
        let (Some(name), Some(_)) = (names.get(callee), payloads.get(handle)) else {
            continue;
        };
        if let Some(shape) = image_shape(name, inst, &defs)? {
            record_shape(&mut shapes, *handle, shape)?;
        }
    }
    loop {
        let mut changed = false;
        for &(id, source) in &copies {
            if let Some(&shape) = shapes.get(&source) {
                changed |= record_shape(&mut shapes, id, shape)?;
            }
            if let Some(&shape) = shapes.get(&id) {
                changed |= record_shape(&mut shapes, source, shape)?;
            }
        }
        for select in selects.values() {
            let arm_shapes = (
                shapes.get(&select.true_value),
                shapes.get(&select.false_value),
            );
            if let (Some(&true_shape), Some(&false_shape)) = arm_shapes {
                if true_shape != false_shape {
                    return Err(format!(
                        "GPU argument select {} merges incompatible image types",
                        select.result
                    ));
                }
                changed |= record_shape(&mut shapes, select.result, true_shape)?;
            }
            let Some(&result_shape) = shapes.get(&select.result) else {
                continue;
            };
            for arm in [select.true_value, select.false_value] {
                if shapes
                    .get(&arm)
                    .is_some_and(|arm_shape| *arm_shape != result_shape)
                {
                    return Err(format!(
                        "GPU argument select {} merges incompatible image types",
                        select.result
                    ));
                }
                changed |= record_shape(&mut shapes, arm, result_shape)?;
            }
        }
        for phi in phis.values() {
            let incoming = phi
                .incoming
                .iter()
                .filter(|(value, _)| *value != phi.result)
                .map(|(value, _)| *value)
                .collect::<Vec<_>>();
            let incoming_shapes = incoming
                .iter()
                .map(|value| shapes.get(value).copied())
                .collect::<Option<Vec<_>>>();
            if let Some(incoming_shapes) = incoming_shapes {
                let Some((&shape, rest)) = incoming_shapes.split_first() else {
                    continue;
                };
                if rest.iter().any(|other| *other != shape) {
                    return Err(format!(
                        "GPU argument phi {} merges incompatible image types",
                        phi.result
                    ));
                }
                changed |= record_shape(&mut shapes, phi.result, shape)?;
            }
            let Some(&result_shape) = shapes.get(&phi.result) else {
                continue;
            };
            for value in incoming {
                if shapes
                    .get(&value)
                    .is_some_and(|incoming_shape| *incoming_shape != result_shape)
                {
                    return Err(format!(
                        "GPU argument phi {} merges incompatible image types",
                        phi.result
                    ));
                }
                changed |= record_shape(&mut shapes, value, result_shape)?;
            }
        }
        if !changed {
            break;
        }
    }
    let table = raw_buffer(ctx, super::gpu_arguments::ARGUMENT_RESOURCE_TABLE_BINDING);
    ctx.interface_buffer_var(table);
    let lookup = lookup_function(ctx, table);
    let queries = ctx.module.functions[entry].blocks.iter().flat_map(|block| &block.instructions).any(|inst| {
        matches!((inst.class.opcode, inst.operands.first(), inst.operands.get(1)),
            (Op::FunctionCall, Some(Operand::IdRef(callee)), Some(Operand::IdRef(handle)))
            if names.get(callee).is_some_and(|name| image_query(name).is_some()) && payloads.contains_key(handle))
    });
    let query_table = queries.then(|| {
        let var = raw_buffer(ctx, 673);
        ctx.interface_buffer_var(var);
        var
    });
    let uint = ctx.ty_uint();
    let mut globals = BTreeMap::new();
    for block in 0..ctx.module.functions[entry].blocks.len() {
        let instructions = ctx.module.functions[entry].blocks[block]
            .instructions
            .clone();
        let mut body = Vec::with_capacity(instructions.len());
        for mut inst in instructions {
            let name = match (inst.class.opcode, inst.operands.first()) {
                (Op::FunctionCall, Some(Operand::IdRef(callee))) => names.get(callee),
                _ => None,
            };
            if let Some(name) = name {
                let query_handle = inst.operands.get(1).and_then(|operand| match operand {
                    Operand::IdRef(id) => Some(*id),
                    _ => None,
                });
                if let (Some((field, mip)), Some(handle), Some(query_table)) =
                    (image_query(name), query_handle, query_table)
                {
                    let payload = payloads[&handle];
                    let shape = super::super::air_calls::intrinsic_texture_shape(name)
                        .ok_or("GPU argument image query has no known shape")?;
                    if shapes.get(&handle).is_some_and(|typed| {
                        (typed.dim, typed.arrayed) != shape
                            || typed.depth
                                != super::discovery::texture_intrinsic_uses_depth_image(name)
                    }) {
                        return Err(
                            "GPU argument image query shape disagrees with its resource".into()
                        );
                    }
                    let category = ctx.const_uint(0);
                    let selected = value(
                        ctx,
                        &mut body,
                        Op::FunctionCall,
                        uint,
                        vec![
                            Operand::IdRef(lookup),
                            Operand::IdRef(payload.low),
                            Operand::IdRef(payload.high),
                            Operand::IdRef(category),
                        ],
                    );
                    lower_query(
                        ctx,
                        &mut body,
                        &inst,
                        query_table,
                        selected,
                        (field, mip, shape.0),
                        &defs,
                    )?;
                    continue;
                }
                for position in 1..=2 {
                    let Some(Operand::IdRef(handle)) = inst.operands.get(position) else {
                        continue;
                    };
                    let Some(words) = payloads.get(handle).copied() else {
                        continue;
                    };
                    if !image_operation(name) {
                        continue;
                    }
                    let sampler = position == 2 && sampled_operation(name);
                    if position == 2 && !sampler {
                        continue;
                    }
                    let (category, element, shape) = if sampler {
                        (2, ctx.ty_sampler(), None)
                    } else {
                        let shape = *shapes.get(handle).ok_or(
                            "GPU argument image query has no established component/access type",
                        )?;
                        if lod_query(name) && (shape.storage || shape.multisampled) {
                            return Err(
                                "GPU argument LOD query requires a non-multisampled sampled texture"
                                    .into(),
                            );
                        }
                        if super::super::air_calls::intrinsic_texture_shape(name)
                            != Some((shape.dim, shape.arrayed))
                            || shape.depth
                                != super::discovery::texture_intrinsic_uses_depth_image(name)
                        {
                            return Err(
                                "GPU argument image query shape disagrees with its resource".into(),
                            );
                        }
                        let ty = if shape.storage {
                            if shape.dim != Dim::DimBuffer {
                                ctx.add_capability(Capability::StorageImageReadWithoutFormat);
                                ctx.add_capability(Capability::StorageImageWriteWithoutFormat);
                            }
                            ctx.ty_storage_image(
                                shape.dim,
                                shape.arrayed,
                                spirv::ImageFormat::Unknown,
                                shape.comp,
                            )
                        } else {
                            ctx.ty_image_ms(
                                shape.dim,
                                shape.arrayed,
                                shape.comp,
                                shape.multisampled,
                                shape.depth,
                            )
                        };
                        let category = if shape.dim == Dim::DimBuffer {
                            ctx.add_capability(if shape.storage {
                                Capability::StorageTexelBufferArrayDynamicIndexing
                            } else {
                                Capability::UniformTexelBufferArrayDynamicIndexing
                            });
                            if shape.storage {
                                ctx.add_capability(Capability::ImageBuffer);
                                4
                            } else {
                                ctx.add_capability(Capability::SampledBuffer);
                                3
                            }
                        } else {
                            u32::from(shape.storage)
                        };
                        (category, ty, Some(shape))
                    };
                    let category_number = category;
                    let global = *globals.entry((category, element)).or_insert_with(|| {
                        let array = ctx.ty_runtime_array(element);
                        let pointer = ctx.ty_ptr(StorageClass::UniformConstant, array);
                        let global = ctx.module.fresh_id();
                        ctx.new_globals.push(Instruction::new(
                            Op::Variable,
                            Some(pointer),
                            Some(global),
                            vec![Operand::StorageClass(StorageClass::UniformConstant)],
                        ));
                        let (set, binding) = match category {
                            3 => (2, 1),
                            4 => (3, 1),
                            category => (2 + category, 0),
                        };
                        decorate_binding(&mut ctx.module, global, set, binding);
                        ctx.interface_buffer_var(global);
                        global
                    });
                    let category = ctx.const_uint(category);
                    let index = value(
                        ctx,
                        &mut body,
                        Op::FunctionCall,
                        uint,
                        vec![
                            Operand::IdRef(lookup),
                            Operand::IdRef(words.low),
                            Operand::IdRef(words.high),
                            Operand::IdRef(category),
                        ],
                    );
                    let token_index = index;
                    let index =
                        if let Some(shape) = shape.filter(|shape| shape.dim != Dim::DimBuffer) {
                            let shape = super::super::ImageShape {
                                dim: shape.dim,
                                arrayed: shape.arrayed,
                                depth: shape.depth,
                                comp: shape.comp,
                                multisampled: shape.multisampled,
                                access: if shape.storage {
                                    ImageAccess::Storage
                                } else {
                                    ImageAccess::Sampled
                                },
                            };
                            let dummy = ctx.null_descriptor_index(shape, Some(table), &mut body)?;
                            let zero = ctx.const_uint(0);
                            let boolean = ctx.ty_bool();
                            let missing = value(
                                ctx,
                                &mut body,
                                Op::IEqual,
                                boolean,
                                vec![Operand::IdRef(token_index), Operand::IdRef(zero)],
                            );
                            value(
                                ctx,
                                &mut body,
                                Op::Select,
                                uint,
                                vec![
                                    Operand::IdRef(missing),
                                    Operand::IdRef(dummy),
                                    Operand::IdRef(token_index),
                                ],
                            )
                        } else {
                            index
                        };
                    let pointer_ty = ctx.ty_ptr(StorageClass::UniformConstant, element);
                    let pointer = value(
                        ctx,
                        &mut body,
                        Op::AccessChain,
                        pointer_ty,
                        vec![Operand::IdRef(global), Operand::IdRef(index)],
                    );
                    let loaded = value(
                        ctx,
                        &mut body,
                        Op::Load,
                        element,
                        vec![Operand::IdRef(pointer)],
                    );
                    ctx.sampled_descriptor_accesses.insert(
                        loaded,
                        SampledDescriptorAccess {
                            category: category_number,
                            token_index,
                            physical_index: index,
                            shape: shape.map(|shape| SampledDescriptorShape {
                                dim: shape.dim,
                                arrayed: shape.arrayed,
                                depth: shape.depth,
                                comp: shape.comp,
                                storage: shape.storage,
                                multisampled: shape.multisampled,
                            }),
                        },
                    );
                    if let Some(shape) = shape {
                        ctx.image_dims.insert(loaded, (shape.dim, shape.arrayed));
                        ctx.image_comp.insert(loaded, shape.comp);
                        if shape.storage {
                            ctx.image_storage.insert(loaded);
                        }
                        if shape.multisampled {
                            ctx.image_multisampled.insert(loaded);
                        }
                    }
                    inst.operands[position] = Operand::IdRef(loaded);
                }
            }
            body.push(inst);
        }
        ctx.module.functions[entry].blocks[block].instructions = body;
    }
    deduplicate_pure_lookup_calls(ctx, entry, lookup);
    for inst in ctx.module.functions[entry]
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
    {
        if inst
            .operands
            .iter()
            .any(|operand| matches!(operand, Operand::IdRef(id) if replaced_merges.contains(id)))
        {
            return Err("GPU argument resource merge still has a non-image consumer".into());
        }
    }
    if !globals.is_empty() {
        ctx.add_capability(Capability::RuntimeDescriptorArray);
    }
    Ok(true)
}
