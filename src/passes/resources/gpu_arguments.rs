//! GPU-visible opaque argument tokens, resolved against dense per-command resource tables.

use super::*;
use crate::reflect::{module_has_comparison_sampler_operation, ArgumentResourceTables};
use crate::spirv_module::{Block, Function, Operand};
use crate::{UniformControlProof, UniformControlValue};
use spirv::{Capability, Decoration, ExecutionModel, FunctionControl, LoopControl};
use std::collections::{BTreeMap, HashMap, HashSet};

pub const ARGUMENT_RESOURCE_TABLE_BINDING: u32 = 672;
pub const ARGUMENT_RESOURCE_ROOT_BINDING: u32 = 704;
pub const ARGUMENT_RESOURCE_FIRST_SET: u32 = 2;

/// Check cached table metadata against the descriptor interface in its SPIR-V module.
pub fn validate_argument_resource_tables(
    bytes: &[u8],
    tables: &ArgumentResourceTables,
) -> Result<(), String> {
    let module = crate::spirv_module::load_bytes(bytes)
        .map_err(|error| format!("cached GPU argument SPIR-V: {error:?}"))?;
    let mut sets = HashMap::new();
    let mut bindings = HashMap::new();
    for instruction in &module.annotations {
        if instruction.class.opcode != spirv::Op::Decorate {
            continue;
        }
        match instruction.operands.as_slice() {
            [Operand::IdRef(id), Operand::Decoration(Decoration::DescriptorSet), Operand::LiteralBit32(set)] =>
            {
                sets.insert(*id, *set);
            }
            [Operand::IdRef(id), Operand::Decoration(Decoration::Binding), Operand::LiteralBit32(binding)] =>
            {
                bindings.insert(*id, *binding);
            }
            _ => {}
        }
    }
    let mut categories = sets
        .iter()
        .filter(|(id, set)| {
            (ARGUMENT_RESOURCE_FIRST_SET..=4).contains(*set) && bindings.get(*id) == Some(&0)
        })
        .map(|(_, set)| *set - ARGUMENT_RESOURCE_FIRST_SET)
        .collect::<Vec<_>>();
    let defs = module
        .all_inst_iter()
        .filter_map(|inst| inst.result_id.map(|id| (id, inst.clone())))
        .collect::<HashMap<_, _>>();
    for (&id, &binding) in &bindings {
        let Some(&set) = sets.get(&id) else { continue };
        if binding != 1 || !matches!(set, 2 | 3) {
            continue;
        }
        let Some(pointer) = defs.get(&id).and_then(|inst| inst.result_type) else {
            continue;
        };
        let Some(image) = ptr_pointee(&defs, pointer).and_then(|ty| defs.get(&ty)) else {
            continue;
        };
        if image.class.opcode == spirv::Op::TypeImage
            && image.operands.get(1) == Some(&Operand::Dim(spirv::Dim::DimBuffer))
        {
            categories.push(if set == 2 { 3 } else { 4 });
        }
    }
    categories.sort_unstable();
    categories.dedup();
    let image_query_binding = bindings
        .iter()
        .any(|(id, binding)| *binding == 673 && sets.get(id) == Some(&0))
        .then_some(673);
    let has_table = bindings.iter().any(|(id, binding)| {
        *binding == ARGUMENT_RESOURCE_TABLE_BINDING && sets.get(id) == Some(&0)
    });
    let comparison_sampler =
        categories.contains(&2) && module_has_comparison_sampler_operation(&module);
    if tables.table_binding != ARGUMENT_RESOURCE_TABLE_BINDING
        || tables.categories != categories
        || tables.image_query_binding != image_query_binding
        || tables.comparison_sampler != comparison_sampler
        || ((!categories.is_empty() || image_query_binding.is_some()) && !has_table)
    {
        return Err("cached GPU argument metadata disagrees with SPIR-V interface".into());
    }
    Ok(())
}

/// The original standalone descriptor and its exact serialized argument-buffer coordinate.
#[derive(Clone, Copy, Debug)]
pub struct ArgumentResourceField {
    pub binding: u32,
    pub buffer_index: u32,
    pub byte_offset: u32,
}

/// Replace finished static argument descriptors with GPU token loads and runtime descriptor arrays.
///
/// Set 0 binding 672 is a read-only u32 token table. Its first six words are
/// `(word_offset, count)` for sampled images, storage images and samplers. ABI 6 adds
/// the runtime maxSamplerLodBias as float32 bits in word 6. Each
/// sorted list contains low/high token words, with index zero reserved for a dummy.
/// The matching descriptor arrays use binding zero of sets 2, 3 and 4. Argument
/// buffer roots are raw u32 views at set 0 binding `704 + buffer_index`.
/// Missing tokens select dummy index zero; no token becomes a device address.
pub fn lower_argument_resource_tables(
    bytes: &[u8],
    fields: &[ArgumentResourceField],
) -> Result<Vec<u8>, String> {
    lower_argument_resource_tables_with_table_version(bytes, fields, 7)
}

/// Lower the table with an explicit ABI version.
///
/// Version 8 enables the normalized sampler-coordinate contract: an embedded sampler that needs
/// runtime coordinate flags reads the table's ABI 8 flag tail instead of the stage-local direct
/// sampler word array.
pub fn lower_argument_resource_tables_with_table_version(
    bytes: &[u8],
    fields: &[ArgumentResourceField],
    table_version: u32,
) -> Result<Vec<u8>, String> {
    lower_argument_resource_tables_with_table_version_and_uniform_control_proof(
        bytes,
        fields,
        table_version,
        None,
    )
}

/// Lower a historical table contract with its hash-verified uniformity proof.
pub fn lower_argument_resource_tables_with_table_version_and_uniform_control_proof(
    bytes: &[u8],
    fields: &[ArgumentResourceField],
    table_version: u32,
    proof: Option<&UniformControlProof>,
) -> Result<Vec<u8>, String> {
    lower_argument_resource_tables_versioned(
        bytes,
        fields,
        table_version,
        table_version == 8,
        &[],
        proof,
    )
    .map(|result| result.0)
}

/// ABI 9 preserves the explicit coordinate option independently from the null registry.
pub fn lower_argument_resource_tables_versioned(
    bytes: &[u8],
    fields: &[ArgumentResourceField],
    table_version: u32,
    normalized: bool,
    null_shapes: &[u32],
    proof: Option<&UniformControlProof>,
) -> Result<(Vec<u8>, Vec<u32>, bool), String> {
    lower_argument_resource_tables_versioned_with_query_lod_replay(
        bytes,
        fields,
        table_version,
        normalized,
        null_shapes,
        proof,
        QueryLodReplay::UniformOnly,
    )
}

/// Preserve the versioned null registry while selecting a backend query replay strategy.
pub fn lower_argument_resource_tables_versioned_with_query_lod_replay(
    bytes: &[u8],
    fields: &[ArgumentResourceField],
    table_version: u32,
    normalized: bool,
    null_shapes: &[u32],
    proof: Option<&UniformControlProof>,
    replay: QueryLodReplay,
) -> Result<(Vec<u8>, Vec<u32>, bool), String> {
    if !matches!(table_version, 7..=10) {
        return Err(format!(
            "unsupported GPU argument table version {table_version}"
        ));
    }
    if !matches!(table_version, 9 | 10) && normalized != (table_version == 8) {
        return Err("table and coordinate versions disagree".into());
    }
    if null_shapes.len() > 64 || null_shapes.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err("invalid ABI 9 null shape registry ordering or extent".into());
    }
    if table_version < 9 && !null_shapes.is_empty() {
        return Err("null registry requires ABI 9".into());
    }
    for word in null_shapes {
        super::super::validate_canonical_null_shape_word(*word)?;
    }
    if fields.is_empty() {
        return Ok((bytes.to_vec(), null_shapes.to_vec(), false));
    }
    let module = crate::spirv_module::load_bytes(bytes)
        .map_err(|error| format!("argument resource SPIR-V: {error:?}"))?;
    let sidecar = uniform_control_sidecar(&module, proof)?;
    let options = TransformOptions {
        normalized_sampler_coordinates: normalized,
        query_lod_replay: replay,
        ..TransformOptions::default()
    };
    let fragment_entry = module.entry_points.iter().find_map(|entry| {
        match entry.operands.as_slice() {
            [Operand::ExecutionModel(ExecutionModel::Fragment), Operand::IdRef(function), ..] => {
                Some(*function)
            }
            _ => None,
        }
    });
    let stage = if fragment_entry.is_some() {
        Stage::Fragment
    } else {
        Stage::Kernel
    };
    let mut ctx = Ctx::with_options_and_sidecar(module, sidecar, stage, options);
    ctx.argument_table_version = table_version;
    let rebase = if table_version >= 9 {
        ctx.restore_null_shape_indices(null_shapes)?
    } else {
        HashMap::new()
    };
    lower(
        &mut ctx,
        fields,
        if normalized { 8 } else { 7 },
        table_version >= 9,
    )?;
    ctx.rebase_cached_null_images(&rebase)?;
    super::null_texels::guard_argument_texel_accesses(&mut ctx)?;
    super::null_sampling::protect_argument_sampling(&mut ctx)?;
    ctx.module.types_global_values.append(&mut ctx.new_globals);
    let sampler_usage_changed = super::sampler_usage::select_sampler_operation_usage(&mut ctx)?;
    ctx.module.types_global_values.append(&mut ctx.new_globals);
    if sampler_usage_changed {
        crate::native::eliminate_dead_values_module(&mut ctx.module, &HashSet::new());
    }
    let address_scaffolding_changed =
        super::buffer_addresses::prune_unused_buffer_address_scaffolding(&mut ctx);
    if sampler_usage_changed || address_scaffolding_changed {
        super::super::module_cleanup::drop_unreferenced_global_variables(&mut ctx.module);
    }
    super::nonuniform::decorate_nonuniform_descriptor_accesses(&mut ctx);
    super::quad_sampling::lower_argument_implicit_lod(&mut ctx)?;
    if let Some(entry) = fragment_entry {
        let index = ctx
            .module
            .functions
            .iter()
            .position(|function| function.def.as_ref().and_then(|def| def.result_id) == Some(entry))
            .ok_or("fragment entry missing from cached SPIR-V")?;
        super::lod_query::lower_argument_lod_queries(&mut ctx, index)?;
    }
    ctx.module.types_global_values.append(&mut ctx.new_globals);
    if table_version >= 9 {
        super::super::null_shapes::finalize_null_shape_indices(&mut ctx)?;
        ctx.module.types_global_values.append(&mut ctx.new_globals);
    }
    let null_shapes = ctx.null_shape_registry.all_words();
    let has_metadata = ctx.module.annotations.iter().any(|inst| {
        matches!(
            inst.operands.as_slice(),
            [
                _,
                Operand::Decoration(Decoration::Binding),
                Operand::LiteralBit32(674)
            ]
        )
    });
    super::nonuniform::decorate_nonuniform_descriptor_accesses(&mut ctx);
    super::super::canonicalize_ids(&mut ctx.module);
    Ok((
        ctx.module
            .assemble()
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect(),
        null_shapes,
        has_metadata,
    ))
}

fn uniform_control_sidecar(
    module: &Module,
    proof: Option<&UniformControlProof>,
) -> Result<crate::emit_sidecar::EmitSidecar, String> {
    let mut sidecar = crate::emit_sidecar::EmitSidecar::default();
    let Some(proof) = proof else {
        return Ok(sidecar);
    };

    let mut actual_entries = module
        .entry_points
        .iter()
        .filter(|entry| {
            entry.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::Fragment))
        })
        .filter_map(|entry| match entry.operands.as_slice() {
            [
                Operand::ExecutionModel(_),
                Operand::IdRef(function),
                Operand::LiteralString(name),
                ..,
            ] => Some((*function, name.clone())),
            _ => None,
        })
        .collect::<Vec<_>>();
    actual_entries
        .sort_by(|left, right| (left.0, left.1.as_str()).cmp(&(right.0, right.1.as_str())));
    actual_entries.dedup();
    let mut claimed_entries = proof
        .entries
        .iter()
        .map(|entry| (entry.function, entry.name.clone()))
        .collect::<Vec<_>>();
    claimed_entries
        .sort_by(|left, right| (left.0, left.1.as_str()).cmp(&(right.0, right.1.as_str())));
    let claimed_len = claimed_entries.len();
    claimed_entries.dedup();
    if claimed_entries.len() != claimed_len || claimed_entries != actual_entries {
        return Err(
            "uniform control proof does not name this SPIR-V module's fragment entries".into(),
        );
    }

    let mut seen = HashSet::new();
    for UniformControlValue { function, value } in proof.values.iter().copied() {
        if !seen.insert((function, value)) {
            return Err(format!(
                "uniform control proof repeats function %{function} value %{value}"
            ));
        }
        let definition = module
            .functions
            .iter()
            .find(|definition| {
                definition.def.as_ref().and_then(|def| def.result_id) == Some(function)
            })
            .ok_or_else(|| format!("uniform control proof names unknown function %{function}"))?;
        if !definition
            .all_inst_iter()
            .any(|instruction| instruction.result_id == Some(value))
        {
            return Err(format!(
                "uniform control proof names value %{value} outside function %{function}"
            ));
        }
        sidecar
            .uniform_value_facts
            .push(crate::emit_sidecar::UniformValueFact { function, value });
    }
    let globals = module
        .types_global_values
        .iter()
        .filter_map(|i| i.result_id)
        .collect::<HashSet<_>>();
    let mut definitions = HashMap::new();
    for (function, definition) in module.functions.iter().enumerate() {
        for (block, definition) in definition.blocks.iter().enumerate() {
            for (position, instruction) in definition.instructions.iter().enumerate() {
                if let Some(id) = instruction.result_id {
                    definitions.insert(id, (function, block, position, instruction));
                }
            }
        }
    }
    let mut dominance = HashMap::new();
    let mut samples = HashSet::new();
    for fact in &proof.sampling_coordinates {
        if !samples.insert(fact.sample) {
            return Err("source proof repeats a sampling coordinate".into());
        }
        let &(function, block, position, sample) = definitions
            .get(&fact.sample)
            .ok_or("source sampling coordinate names an unknown sample")?;
        if !matches!(
            sample.class.opcode,
            Op::ImageSampleImplicitLod
                | Op::ImageSampleDrefImplicitLod
                | Op::ImageSparseSampleImplicitLod
                | Op::ImageSparseSampleDrefImplicitLod
        ) {
            return Err("source sampling coordinate does not name an implicit sample".into());
        }
        if !globals.contains(&fact.coordinate) {
            let &(owner, source_block, source_position, _) = definitions
                .get(&fact.coordinate)
                .ok_or("source sampling coordinate has an unknown coordinate")?;
            let dominance = dominance.entry(function).or_insert_with(|| {
                crate::passes::spirv_cfg::BlockDominance::of(&module.functions[function].blocks)
            });
            if owner != function
                || !dominance.dominates(source_block, block)
                || (source_block == block && source_position >= position)
            {
                return Err(
                    "source sampling coordinate does not dominate its sample in the same function"
                        .into(),
                );
            }
        }
        sidecar.source_sample_coordinates.push(*fact);
    }
    Ok(sidecar)
}

#[derive(Clone, Copy)]
struct Resource {
    owner: u32,
    offset: u32,
    element: Word,
    category: u32,
    array: bool,
    coordinate_word: Option<u32>,
}

fn sampler_coordinate_word(binding: u32) -> Option<u32> {
    let ordinary = if crate::reflect::COMPARISON_SAMPLER_BINDING_RANGE.contains(binding) {
        binding.checked_sub(crate::reflect::COMPARISON_SAMPLER_BINDING_OFFSET)?
    } else {
        binding
    };
    crate::reflect::SAMPLER_BINDING_RANGE
        .contains(ordinary)
        .then(|| ordinary - crate::reflect::SAMPLER_BINDING_BASE)
}

fn constant_word(defs: &HashMap<Word, Instruction>, id: Word) -> Option<u32> {
    let instruction = defs.get(&id)?;
    match (instruction.class.opcode, instruction.operands.as_slice()) {
        (Op::Constant, [Operand::LiteralBit32(value)]) => Some(*value),
        _ => None,
    }
}

fn coordinate_flag_loads(
    ctx: &Ctx,
    flags: Word,
    defs: &HashMap<Word, Instruction>,
) -> Result<HashMap<u32, Vec<Word>>, String> {
    let mut projections = HashMap::new();
    for function in &ctx.module.functions {
        for instruction in function.blocks.iter().flat_map(|block| &block.instructions) {
            if !matches!(
                instruction.class.opcode,
                Op::AccessChain | Op::InBoundsAccessChain
            ) {
                continue;
            }
            let [Operand::IdRef(base), Operand::IdRef(zero), Operand::IdRef(word_index)] =
                instruction.operands.as_slice()
            else {
                continue;
            };
            if *base != flags || constant_word(defs, *zero) != Some(0) {
                continue;
            }
            let Some(word) = constant_word(defs, *word_index) else {
                return Err("ABI 8 sampler-coordinate flag index is not constant".into());
            };
            if word >= 32 {
                continue;
            }
            let Some(pointer) = instruction.result_id else {
                return Err("ABI 8 sampler-coordinate flag projection has no result".into());
            };
            projections.insert(pointer, word);
        }
    }
    let mut loads = HashMap::<u32, Vec<Word>>::new();
    for function in &ctx.module.functions {
        for instruction in function.blocks.iter().flat_map(|block| &block.instructions) {
            if instruction.class.opcode != Op::Load {
                continue;
            }
            let Some(Operand::IdRef(pointer)) = instruction.operands.first() else {
                continue;
            };
            let Some(word) = projections.get(pointer) else {
                continue;
            };
            let Some(loaded) = instruction.result_id else {
                return Err("ABI 8 sampler-coordinate flag load has no result".into());
            };
            loads.entry(*word).or_default().push(loaded);
        }
    }
    Ok(loads)
}

fn remove_flag_loads_before(
    body: &mut Vec<Instruction>,
    ids: &HashSet<Word>,
    before: usize,
) -> usize {
    let mut removed = 0;
    for index in (0..before).rev() {
        if body[index].class.opcode == Op::Load
            && body[index]
                .result_id
                .is_some_and(|result| ids.contains(&result))
        {
            body.remove(index);
            removed += 1;
        }
    }
    before - removed
}

fn hoist_chain_before_first_use(
    body: &mut Vec<Instruction>,
    chain_start: usize,
    old_flags: &HashSet<Word>,
) -> Result<(), String> {
    let Some(insert_at) = body[..chain_start].iter().position(|inst| {
        inst.operands
            .iter()
            .any(|operand| matches!(operand, Operand::IdRef(id) if old_flags.contains(id)))
    }) else {
        return Ok(());
    };
    let definitions_before = body[..insert_at]
        .iter()
        .filter_map(|inst| inst.result_id)
        .collect::<HashSet<_>>();
    let definitions_after = body[insert_at..chain_start]
        .iter()
        .filter_map(|inst| inst.result_id)
        .collect::<HashSet<_>>();
    let chain = body.split_off(chain_start);
    let mut chain_definitions = HashSet::new();
    for instruction in &chain {
        for operand in &instruction.operands {
            let Operand::IdRef(id) = operand else {
                continue;
            };
            if !chain_definitions.contains(id)
                && !definitions_before.contains(id)
                && definitions_after.contains(id)
            {
                return Err(
                    "ABI 8 sampler flags depend on a descriptor index defined after their use"
                        .into(),
                );
            }
        }
        chain_definitions.extend(instruction.result_id);
    }
    body.splice(insert_at..insert_at, chain);
    Ok(())
}

pub(in crate::passes) fn table_sampler_flag_word(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    table: Word,
    token_index: Word,
) -> Word {
    let uint = ctx.ty_uint();
    let pointer = ctx.ty_ptr(StorageClass::StorageBuffer, uint);
    let zero = ctx.const_uint(0);
    let one = ctx.const_uint(1);
    let four = ctx.const_uint(4);
    let five = ctx.const_uint(5);
    let sampler_offset = load_word(ctx, body, table, pointer, uint, zero, four);
    let sampler_count = load_word(ctx, body, table, pointer, uint, zero, five);
    let twice_count = value(
        ctx,
        body,
        Op::ShiftLeftLogical,
        uint,
        vec![Operand::IdRef(sampler_count), Operand::IdRef(one)],
    );
    let flags_base = value(
        ctx,
        body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(sampler_offset), Operand::IdRef(twice_count)],
    );
    let index = value(
        ctx,
        body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(flags_base), Operand::IdRef(token_index)],
    );
    load_word(ctx, body, table, pointer, uint, zero, index)
}

fn lower(
    ctx: &mut Ctx,
    fields: &[ArgumentResourceField],
    table_version: u32,
    abi9: bool,
) -> Result<(), String> {
    let defs = type_defs(&ctx.module);
    let mut sets = HashMap::new();
    let mut bindings = HashMap::new();
    for inst in &ctx.module.annotations {
        if inst.class.opcode != Op::Decorate {
            continue;
        }
        match inst.operands.as_slice() {
            [Operand::IdRef(id), Operand::Decoration(Decoration::DescriptorSet), Operand::LiteralBit32(set)] =>
            {
                sets.insert(*id, *set);
            }
            [Operand::IdRef(id), Operand::Decoration(Decoration::Binding), Operand::LiteralBit32(binding)] =>
            {
                bindings.insert(*id, *binding);
            }
            _ => {}
        }
    }
    if !abi9 && sets.values().any(|set| *set >= ARGUMENT_RESOURCE_FIRST_SET) {
        return Err("GPU argument resource sets 2..4 are already occupied".into());
    }
    if bindings.iter().any(|(id, binding)| {
        sets.get(id) == Some(&0)
            && (*binding == ARGUMENT_RESOURCE_TABLE_BINDING
                || (ARGUMENT_RESOURCE_ROOT_BINDING..ARGUMENT_RESOURCE_ROOT_BINDING + 31)
                    .contains(binding))
    }) {
        return Err("GPU argument table/root bindings are already occupied".into());
    }
    if abi9 {
        ctx.sampler_coordinate_flags_var = bindings.iter().find_map(|(&id, &binding)| {
            (binding == 674 && sets.get(&id) == Some(&0)).then_some(id)
        });
    }
    let coordinate_flags = (table_version >= 8)
        .then(|| {
            bindings.iter().find_map(|(&id, &binding)| {
                (binding == crate::reflect::SAMPLER_COORDINATE_FLAGS_BINDING
                    && sets.get(&id) == Some(&0))
                .then_some(id)
            })
        })
        .flatten();
    let coordinate_loads = coordinate_flags
        .map(|flags| coordinate_flag_loads(ctx, flags, &defs))
        .transpose()?
        .unwrap_or_default();
    let mut resources = BTreeMap::new();
    let mut seen = HashSet::new();
    for field in fields {
        if field.buffer_index >= 31 || field.byte_offset % 8 != 0 || !seen.insert(field.binding) {
            return Err("invalid or duplicate GPU argument resource coordinate".into());
        }
        let vars = bindings
            .iter()
            .filter(|(id, binding)| **binding == field.binding && sets.get(id) == Some(&0))
            .map(|(&id, _)| id)
            .collect::<Vec<_>>();
        if vars.len() != 1 {
            return Err("GPU argument resource descriptor is missing or ambiguous".into());
        }
        let var = vars[0];
        let pointer = defs
            .get(&var)
            .filter(|inst| inst.class.opcode == Op::Variable)
            .and_then(|inst| inst.result_type)
            .ok_or("GPU argument descriptor has no variable type")?;
        let mut element =
            ptr_pointee(&defs, pointer).ok_or("GPU argument descriptor has no pointee")?;
        let mut array = false;
        let mut count = 1;
        if defs
            .get(&element)
            .is_some_and(|inst| inst.class.opcode == Op::TypeArray)
        {
            count = match defs[&element].operands.get(1) {
                Some(Operand::IdRef(id)) => match defs.get(id) {
                    Some(inst) if inst.class.opcode == Op::Constant => {
                        match inst.operands.as_slice() {
                            [Operand::LiteralBit32(count)] => *count,
                            _ => return Err("invalid resource array length".into()),
                        }
                    }
                    _ => return Err("nonconstant resource array length".into()),
                },
                _ => return Err("missing resource array length".into()),
            };
            element = match defs[&element].operands.first() {
                Some(Operand::IdRef(id)) => *id,
                _ => return Err("invalid resource array".into()),
            };
            array = true;
        }
        if count == 0
            || count
                .checked_mul(8)
                .and_then(|size| field.byte_offset.checked_add(size))
                .is_none()
        {
            return Err("GPU argument resource extent exceeds its raw descriptor view".into());
        }
        let category = match defs.get(&element) {
            Some(inst) if inst.class.opcode == Op::TypeSampler => 2,
            Some(inst) if inst.class.opcode == Op::TypeImage => {
                let storage = inst.operands.get(5) == Some(&Operand::LiteralBit32(2));
                if inst.operands.get(1) == Some(&Operand::Dim(spirv::Dim::DimBuffer)) {
                    if storage {
                        4
                    } else {
                        3
                    }
                } else if storage {
                    1
                } else {
                    0
                }
            }
            _ => return Err("GPU argument descriptor is not a texture or sampler".into()),
        };
        let coordinate_word = (table_version >= 8 && category == 2)
            .then(|| sampler_coordinate_word(field.binding))
            .flatten();
        resources.insert(
            var,
            Resource {
                owner: field.buffer_index,
                offset: field.byte_offset,
                element,
                category,
                array,
                coordinate_word,
            },
        );
    }
    let table = raw_buffer(ctx, ARGUMENT_RESOURCE_TABLE_BINDING);
    let mut roots = BTreeMap::new();
    for resource in resources.values() {
        roots
            .entry(resource.owner)
            .or_insert_with(|| raw_buffer(ctx, ARGUMENT_RESOURCE_ROOT_BINDING + resource.owner));
    }
    let lookup = lookup_function(ctx, table);
    let mut globals = BTreeMap::new();
    let mut replacement = BTreeMap::new();
    let mut flag_replacements = HashMap::<Word, Word>::new();
    let mut removed_flag_loads = HashSet::<Word>::new();
    for (&var, resource) in &resources {
        let new_var = *globals
            .entry((resource.category, resource.element))
            .or_insert_with(|| {
                let array_ty = ctx.ty_runtime_array(resource.element);
                let pointer = ctx.ty_ptr(StorageClass::UniformConstant, array_ty);
                let id = ctx.module.fresh_id();
                ctx.new_globals.push(Instruction::new(
                    Op::Variable,
                    Some(pointer),
                    Some(id),
                    vec![Operand::StorageClass(StorageClass::UniformConstant)],
                ));
                let (set, binding) = match resource.category {
                    3 => (2, 1),
                    4 => (3, 1),
                    category => (ARGUMENT_RESOURCE_FIRST_SET + category, 0),
                };
                decorate_binding(&mut ctx.module, id, set, binding);
                if resource.category == 3 {
                    ctx.add_capability(Capability::UniformTexelBufferArrayDynamicIndexing);
                    ctx.add_capability(Capability::SampledBuffer);
                } else if resource.category == 4 {
                    ctx.add_capability(Capability::StorageTexelBufferArrayDynamicIndexing);
                    ctx.add_capability(Capability::ImageBuffer);
                }
                id
            });
        replacement.insert(var, new_var);
    }
    let uint = ctx.ty_uint();
    let zero = ctx.const_uint(0);
    let one = ctx.const_uint(1);
    let two = ctx.const_uint(2);
    let word_ptr = ctx.ty_ptr(StorageClass::StorageBuffer, uint);
    let value_types = ctx
        .module
        .all_inst_iter()
        .filter_map(|inst| Some((inst.result_id?, inst.result_type?)))
        .collect::<HashMap<_, _>>();
    let mut retired = resources.keys().copied().collect::<HashSet<_>>();
    for function_index in 0..ctx.module.functions.len() - 1 {
        let mut projections = HashMap::<Word, (Word, Word)>::new();
        for block in &ctx.module.functions[function_index].blocks {
            for inst in &block.instructions {
                if matches!(inst.class.opcode, Op::AccessChain | Op::InBoundsAccessChain) {
                    if let [Operand::IdRef(base), Operand::IdRef(index)] = inst.operands.as_slice()
                    {
                        if resources.get(base).is_some_and(|resource| resource.array) {
                            projections.insert(
                                inst.result_id.ok_or("resource access has no result")?,
                                (*base, *index),
                            );
                        }
                    }
                }
            }
        }
        retired.extend(projections.keys().copied());
        for block_index in 0..ctx.module.functions[function_index].blocks.len() {
            let old = ctx.module.functions[function_index].blocks[block_index]
                .instructions
                .clone();
            let local_values = old
                .iter()
                .filter_map(|inst| inst.result_id)
                .collect::<HashSet<_>>();
            // Token lookup results are block-local SSA values; another branch needs its own flags.
            let mut flag_replacement_by_word = HashMap::<u32, Word>::new();
            let mut body = Vec::with_capacity(old.len());
            for mut inst in old {
                if inst
                    .result_id
                    .is_some_and(|result| removed_flag_loads.contains(&result))
                {
                    continue;
                }
                if inst.class.opcode == Op::Load {
                    let coordinate = match inst.operands.first() {
                        Some(Operand::IdRef(pointer)) => resources
                            .get(pointer)
                            .filter(|resource| !resource.array)
                            .map(|_| (*pointer, zero))
                            .or_else(|| projections.get(pointer).copied()),
                        _ => None,
                    };
                    if let Some((var, index)) = coordinate {
                        let resource = resources[&var];
                        let chain_start = body.len();
                        let index = if index == zero || value_types.get(&index) == Some(&uint) {
                            index
                        } else {
                            let operation = if value_types
                                .get(&index)
                                .and_then(|ty| defs.get(ty))
                                .is_some_and(|ty| {
                                    ty.class.opcode == Op::TypeInt
                                        && ty.operands.first() == Some(&Operand::LiteralBit32(32))
                                }) {
                                Op::Bitcast
                            } else {
                                Op::UConvert
                            };
                            value(ctx, &mut body, operation, uint, vec![Operand::IdRef(index)])
                        };
                        let base = ctx.const_uint(resource.offset / 4);
                        let scaled = value(
                            ctx,
                            &mut body,
                            Op::IMul,
                            uint,
                            vec![Operand::IdRef(index), Operand::IdRef(two)],
                        );
                        let at = value(
                            ctx,
                            &mut body,
                            Op::IAdd,
                            uint,
                            vec![Operand::IdRef(base), Operand::IdRef(scaled)],
                        );
                        let next = value(
                            ctx,
                            &mut body,
                            Op::IAdd,
                            uint,
                            vec![Operand::IdRef(at), Operand::IdRef(one)],
                        );
                        let low = load_word(
                            ctx,
                            &mut body,
                            roots[&resource.owner],
                            word_ptr,
                            uint,
                            zero,
                            at,
                        );
                        let high = load_word(
                            ctx,
                            &mut body,
                            roots[&resource.owner],
                            word_ptr,
                            uint,
                            zero,
                            next,
                        );
                        let category = ctx.const_uint(resource.category);
                        let selected = value(
                            ctx,
                            &mut body,
                            Op::FunctionCall,
                            uint,
                            vec![
                                Operand::IdRef(lookup),
                                Operand::IdRef(low),
                                Operand::IdRef(high),
                                Operand::IdRef(category),
                            ],
                        );
                        let token_index = selected;
                        let selected = if abi9 && resource.category < 2 {
                            let shape = ctx.null_shape_from_type(resource.element)?;
                            let dummy = ctx.null_descriptor_index(shape, Some(table), &mut body)?;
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
                            selected
                        };
                        if let Some(old) = inst.result_id {
                            ctx.sampled_descriptor_accesses.insert(
                                old,
                                SampledDescriptorAccess {
                                    category: resource.category,
                                    token_index,
                                    physical_index: selected,
                                    shape: None,
                                },
                            );
                        }
                        if let (Some(word), Some(_)) = (resource.coordinate_word, coordinate_flags)
                        {
                            if let std::collections::hash_map::Entry::Vacant(entry) =
                                flag_replacement_by_word.entry(word)
                            {
                                let old_words = coordinate_loads
                                    .get(&word)
                                    .into_iter()
                                    .flatten()
                                    .copied()
                                    .filter(|id| local_values.contains(id))
                                    .collect::<Vec<_>>();
                                if !old_words.is_empty() {
                                    let old_flags =
                                        old_words.iter().copied().collect::<HashSet<_>>();
                                    let chain_start = remove_flag_loads_before(
                                        &mut body,
                                        &old_flags,
                                        chain_start,
                                    );
                                    removed_flag_loads.extend(old_flags.iter().copied());
                                    let replacement =
                                        table_sampler_flag_word(ctx, &mut body, table, selected);
                                    hoist_chain_before_first_use(
                                        &mut body,
                                        chain_start,
                                        &old_flags,
                                    )?;
                                    for old_word in old_words {
                                        if let Some(previous) =
                                            flag_replacements.insert(old_word, replacement)
                                        {
                                            return Err(format!(
                                                "ABI 8 sampler-coordinate word {word} is shared by multiple table tokens ({previous}, {replacement})"
                                            ));
                                        }
                                    }
                                    entry.insert(replacement);
                                }
                            }
                        }
                        let pointer_ty =
                            ctx.ty_ptr(StorageClass::UniformConstant, resource.element);
                        let pointer = value(
                            ctx,
                            &mut body,
                            Op::AccessChain,
                            pointer_ty,
                            vec![Operand::IdRef(replacement[&var]), Operand::IdRef(selected)],
                        );
                        inst.operands[0] = Operand::IdRef(pointer);
                        body.push(inst);
                        continue;
                    }
                }
                if inst
                    .result_id
                    .is_some_and(|id| projections.contains_key(&id))
                {
                    continue;
                }
                body.push(inst);
            }
            ctx.module.functions[function_index].blocks[block_index].instructions = body;
        }
    }
    if !flag_replacements.is_empty() {
        for function in &mut ctx.module.functions {
            for instruction in function
                .blocks
                .iter_mut()
                .flat_map(|block| &mut block.instructions)
            {
                for operand in &mut instruction.operands {
                    let Operand::IdRef(id) = operand else {
                        continue;
                    };
                    if let Some(replacement) = flag_replacements.get(id) {
                        *id = *replacement;
                    }
                }
            }
        }
    }
    for function_index in 0..ctx.module.functions.len() - 1 {
        deduplicate_pure_lookup_calls(ctx, function_index, lookup);
    }
    // Refuse a representation we did not consume; retaining an old descriptor here would lie.
    for function in &ctx.module.functions {
        if function.all_inst_iter().any(|inst| {
            inst.operands
                .iter()
                .any(|operand| matches!(operand, Operand::IdRef(id) if retired.contains(id)))
        }) {
            return Err("unsupported GPU argument resource projection".into());
        }
    }
    ctx.module
        .types_global_values
        .retain(|inst| !inst.result_id.is_some_and(|id| retired.contains(&id)));
    ctx.module.annotations.retain(
        |inst| !matches!(inst.operands.first(), Some(Operand::IdRef(id)) if retired.contains(id)),
    );
    ctx.module.debug_names.retain(
        |inst| !matches!(inst.operands.first(), Some(Operand::IdRef(id)) if retired.contains(id)),
    );
    let mut interface = globals
        .values()
        .copied()
        .chain(roots.values().copied())
        .chain([table])
        .collect::<Vec<_>>();
    interface.sort_unstable();
    interface.dedup();
    for entry in &mut ctx.module.entry_points {
        entry
            .operands
            .retain(|operand| !matches!(operand, Operand::IdRef(id) if retired.contains(id)));
        entry
            .operands
            .extend(interface.iter().copied().map(Operand::IdRef));
    }
    crate::native::eliminate_dead_values_module(&mut ctx.module, &HashSet::new());
    super::super::module_cleanup::drop_unreferenced_global_variables(&mut ctx.module);
    if let Some(flags) = coordinate_flags.filter(|_| !abi9) {
        if ctx.module.all_inst_iter().any(|inst| {
            inst.operands
                .iter()
                .any(|operand| matches!(operand, Operand::IdRef(id) if *id == flags))
        }) {
            return Err(
                "ABI 8 sampler-coordinate flags remain in the stage-local direct channel".into(),
            );
        }
    }
    ctx.add_capability(Capability::RuntimeDescriptorArray);
    Ok(())
}

pub(super) fn raw_buffer(ctx: &mut Ctx, binding: u32) -> Word {
    let uint = ctx.ty_uint();
    let array = ctx.ty_runtime_array(uint);
    let stride = vec![
        Operand::IdRef(array),
        Operand::Decoration(Decoration::ArrayStride),
        Operand::LiteralBit32(4),
    ];
    if !ctx
        .module
        .annotations
        .iter()
        .any(|inst| inst.class.opcode == Op::Decorate && inst.operands == stride)
    {
        ctx.module
            .annotations
            .push(Instruction::new(Op::Decorate, None, None, stride));
    }
    let structure = ctx.module.fresh_id();
    ctx.new_globals.push(type_inst(
        Op::TypeStruct,
        structure,
        vec![Operand::IdRef(array)],
    ));
    ctx.module.annotations.push(Instruction::new(
        Op::Decorate,
        None,
        None,
        vec![
            Operand::IdRef(structure),
            Operand::Decoration(Decoration::Block),
        ],
    ));
    ctx.module.annotations.push(Instruction::new(
        Op::MemberDecorate,
        None,
        None,
        vec![
            Operand::IdRef(structure),
            Operand::LiteralBit32(0),
            Operand::Decoration(Decoration::Offset),
            Operand::LiteralBit32(0),
        ],
    ));
    let ptr = ctx.ty_ptr(StorageClass::StorageBuffer, structure);
    let var = ctx.module.fresh_id();
    ctx.new_globals.push(Instruction::new(
        Op::Variable,
        Some(ptr),
        Some(var),
        vec![Operand::StorageClass(StorageClass::StorageBuffer)],
    ));
    decorate_binding(&mut ctx.module, var, 0, binding);
    ctx.module.annotations.push(Instruction::new(
        Op::Decorate,
        None,
        None,
        vec![
            Operand::IdRef(var),
            Operand::Decoration(Decoration::NonWritable),
        ],
    ));
    var
}

pub(super) fn value(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    op: Op,
    ty: Word,
    operands: Vec<Operand>,
) -> Word {
    let id = ctx.module.fresh_id();
    body.push(Instruction::new(op, Some(ty), Some(id), operands));
    id
}

pub(super) fn load_word(
    ctx: &mut Ctx,
    body: &mut Vec<Instruction>,
    var: Word,
    pointer: Word,
    uint: Word,
    zero: Word,
    index: Word,
) -> Word {
    let ptr = value(
        ctx,
        body,
        Op::AccessChain,
        pointer,
        vec![
            Operand::IdRef(var),
            Operand::IdRef(zero),
            Operand::IdRef(index),
        ],
    );
    value(ctx, body, Op::Load, uint, vec![Operand::IdRef(ptr)])
}

fn block(label: Word, instructions: Vec<Instruction>) -> Block {
    Block {
        label: Some(Instruction::new(Op::Label, None, Some(label), vec![])),
        instructions,
    }
}

pub(super) fn lookup_function(ctx: &mut Ctx, table: Word) -> Word {
    let uint = ctx.ty_uint();
    let boolean = ctx.ty_bool();
    let pointer = ctx.ty_ptr(StorageClass::StorageBuffer, uint);
    let zero = ctx.const_uint(0);
    let one = ctx.const_uint(1);
    let two = ctx.const_uint(2);
    let ty = ctx.get_or_create(Op::TypeFunction, None, vec![Operand::IdRef(uint); 4]);
    let function = ctx.module.fresh_id();
    let low_key = ctx.module.fresh_id();
    let high_key = ctx.module.fresh_id();
    let category = ctx.module.fresh_id();
    let entry = ctx.module.fresh_id();
    let header = ctx.module.fresh_id();
    let search = ctx.module.fresh_id();
    let continuing = ctx.module.fresh_id();
    let exit = ctx.module.fresh_id();
    let low = ctx.module.fresh_id();
    let high = ctx.module.fresh_id();
    let next_low = ctx.module.fresh_id();
    let next_high = ctx.module.fresh_id();
    let mut first = vec![];
    let three = ctx.const_uint(3);
    let seven = ctx.const_uint(7);
    let image_pair = value(
        ctx,
        &mut first,
        Op::IMul,
        uint,
        vec![Operand::IdRef(category), Operand::IdRef(two)],
    );
    let texel_category = value(
        ctx,
        &mut first,
        Op::UGreaterThanEqual,
        boolean,
        vec![Operand::IdRef(category), Operand::IdRef(three)],
    );
    let texel_index = value(
        ctx,
        &mut first,
        Op::ISub,
        uint,
        vec![Operand::IdRef(category), Operand::IdRef(three)],
    );
    let texel_pair = value(
        ctx,
        &mut first,
        Op::IMul,
        uint,
        vec![Operand::IdRef(texel_index), Operand::IdRef(two)],
    );
    let texel_pair = value(
        ctx,
        &mut first,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(texel_pair), Operand::IdRef(seven)],
    );
    let pair = value(
        ctx,
        &mut first,
        Op::Select,
        uint,
        vec![
            Operand::IdRef(texel_category),
            Operand::IdRef(texel_pair),
            Operand::IdRef(image_pair),
        ],
    );
    let count_at = value(
        ctx,
        &mut first,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(pair), Operand::IdRef(one)],
    );
    let offset = load_word(ctx, &mut first, table, pointer, uint, zero, pair);
    let count = load_word(ctx, &mut first, table, pointer, uint, zero, count_at);
    first.push(Instruction::new(
        Op::Branch,
        None,
        None,
        vec![Operand::IdRef(header)],
    ));
    let mut loop_header = vec![
        Instruction::new(
            Op::Phi,
            Some(uint),
            Some(low),
            vec![
                Operand::IdRef(zero),
                Operand::IdRef(entry),
                Operand::IdRef(next_low),
                Operand::IdRef(continuing),
            ],
        ),
        Instruction::new(
            Op::Phi,
            Some(uint),
            Some(high),
            vec![
                Operand::IdRef(count),
                Operand::IdRef(entry),
                Operand::IdRef(next_high),
                Operand::IdRef(continuing),
            ],
        ),
    ];
    let active = value(
        ctx,
        &mut loop_header,
        Op::ULessThan,
        boolean,
        vec![Operand::IdRef(low), Operand::IdRef(high)],
    );
    loop_header.push(Instruction::new(
        Op::LoopMerge,
        None,
        None,
        vec![
            Operand::IdRef(exit),
            Operand::IdRef(continuing),
            Operand::LoopControl(LoopControl::NONE),
        ],
    ));
    loop_header.push(Instruction::new(
        Op::BranchConditional,
        None,
        None,
        vec![
            Operand::IdRef(active),
            Operand::IdRef(search),
            Operand::IdRef(exit),
        ],
    ));
    let mut body = vec![];
    let remaining = value(
        ctx,
        &mut body,
        Op::ISub,
        uint,
        vec![Operand::IdRef(high), Operand::IdRef(low)],
    );
    let half = value(
        ctx,
        &mut body,
        Op::ShiftRightLogical,
        uint,
        vec![Operand::IdRef(remaining), Operand::IdRef(one)],
    );
    let middle = value(
        ctx,
        &mut body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(low), Operand::IdRef(half)],
    );
    let scaled = value(
        ctx,
        &mut body,
        Op::IMul,
        uint,
        vec![Operand::IdRef(middle), Operand::IdRef(two)],
    );
    let at = value(
        ctx,
        &mut body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(offset), Operand::IdRef(scaled)],
    );
    let high_at = value(
        ctx,
        &mut body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(at), Operand::IdRef(one)],
    );
    let row_low = load_word(ctx, &mut body, table, pointer, uint, zero, at);
    let row_high = load_word(ctx, &mut body, table, pointer, uint, zero, high_at);
    let high_less = value(
        ctx,
        &mut body,
        Op::ULessThan,
        boolean,
        vec![Operand::IdRef(row_high), Operand::IdRef(high_key)],
    );
    let high_equal = value(
        ctx,
        &mut body,
        Op::IEqual,
        boolean,
        vec![Operand::IdRef(row_high), Operand::IdRef(high_key)],
    );
    let low_less = value(
        ctx,
        &mut body,
        Op::ULessThan,
        boolean,
        vec![Operand::IdRef(row_low), Operand::IdRef(low_key)],
    );
    let low_when_equal = value(
        ctx,
        &mut body,
        Op::LogicalAnd,
        boolean,
        vec![Operand::IdRef(high_equal), Operand::IdRef(low_less)],
    );
    let less = value(
        ctx,
        &mut body,
        Op::LogicalOr,
        boolean,
        vec![Operand::IdRef(high_less), Operand::IdRef(low_when_equal)],
    );
    let after = value(
        ctx,
        &mut body,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(middle), Operand::IdRef(one)],
    );
    body.push(Instruction::new(
        Op::Select,
        Some(uint),
        Some(next_low),
        vec![
            Operand::IdRef(less),
            Operand::IdRef(after),
            Operand::IdRef(low),
        ],
    ));
    body.push(Instruction::new(
        Op::Select,
        Some(uint),
        Some(next_high),
        vec![
            Operand::IdRef(less),
            Operand::IdRef(high),
            Operand::IdRef(middle),
        ],
    ));
    body.push(Instruction::new(
        Op::Branch,
        None,
        None,
        vec![Operand::IdRef(continuing)],
    ));
    let mut last = vec![];
    let in_range = value(
        ctx,
        &mut last,
        Op::ULessThan,
        boolean,
        vec![Operand::IdRef(low), Operand::IdRef(count)],
    );
    let candidate = value(
        ctx,
        &mut last,
        Op::Select,
        uint,
        vec![
            Operand::IdRef(in_range),
            Operand::IdRef(low),
            Operand::IdRef(zero),
        ],
    );
    let scaled = value(
        ctx,
        &mut last,
        Op::IMul,
        uint,
        vec![Operand::IdRef(candidate), Operand::IdRef(two)],
    );
    let at = value(
        ctx,
        &mut last,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(offset), Operand::IdRef(scaled)],
    );
    let high_at = value(
        ctx,
        &mut last,
        Op::IAdd,
        uint,
        vec![Operand::IdRef(at), Operand::IdRef(one)],
    );
    let row_low = load_word(ctx, &mut last, table, pointer, uint, zero, at);
    let row_high = load_word(ctx, &mut last, table, pointer, uint, zero, high_at);
    let low_equal = value(
        ctx,
        &mut last,
        Op::IEqual,
        boolean,
        vec![Operand::IdRef(row_low), Operand::IdRef(low_key)],
    );
    let high_equal = value(
        ctx,
        &mut last,
        Op::IEqual,
        boolean,
        vec![Operand::IdRef(row_high), Operand::IdRef(high_key)],
    );
    let equal = value(
        ctx,
        &mut last,
        Op::LogicalAnd,
        boolean,
        vec![Operand::IdRef(low_equal), Operand::IdRef(high_equal)],
    );
    let result = value(
        ctx,
        &mut last,
        Op::Select,
        uint,
        vec![
            Operand::IdRef(equal),
            Operand::IdRef(candidate),
            Operand::IdRef(zero),
        ],
    );
    last.push(Instruction::new(
        Op::ReturnValue,
        None,
        None,
        vec![Operand::IdRef(result)],
    ));
    ctx.module.functions.push(Function {
        def: Some(Instruction::new(
            Op::Function,
            Some(uint),
            Some(function),
            vec![
                Operand::FunctionControl(FunctionControl::NONE),
                Operand::IdRef(ty),
            ],
        )),
        end: Some(Instruction::new(Op::FunctionEnd, None, None, vec![])),
        parameters: [low_key, high_key, category]
            .into_iter()
            .map(|id| Instruction::new(Op::FunctionParameter, Some(uint), Some(id), vec![]))
            .collect(),
        blocks: vec![
            block(entry, first),
            block(header, loop_header),
            block(search, body),
            block(
                continuing,
                vec![Instruction::new(
                    Op::Branch,
                    None,
                    None,
                    vec![Operand::IdRef(header)],
                )],
            ),
            block(exit, last),
        ],
    });
    function
}

/// Deduplicate and hoist calls to the pure, read-only binding-672 `lookup` helper inside one
/// function when multiple sites invoke it with identical `(low_key, high_key, category)` SSA
/// arguments (for example, all 8 arms of a `static_sampler_table` `OpSwitch` sampling the same
/// runtime texture token).
///
/// For each repeated `(lo, hi, cat)` key in reachable blocks:
/// - If an existing call already resides in the lowest common dominator (`lca`) of all sites,
///   every other duplicate reuses that dominating result directly.
/// - Otherwise, if `(lo, hi, cat)` all dominate `lca`, one call is hoisted to `lca` immediately
///   before its merge/terminator instruction and every duplicate reuses the hoisted result.
///
/// `lookup_function` reads only the immutable `NonWritable` binding-672 table (whose dummy row 0
/// is always valid) and terminates cleanly for any `(u32, u32)` key, so hoisting is 100%
/// semantics-preserving and eliminates redundant 6-BB binary-search loops prior to RADV inlining.
pub(super) fn deduplicate_pure_lookup_calls(ctx: &mut Ctx, func_idx: usize, lookup: Word) {
    let blocks = &ctx.module.functions[func_idx].blocks;
    if blocks.is_empty() {
        return;
    }
    let dom = crate::passes::spirv_cfg::BlockDominance::of(blocks);

    // Map local SSA definitions to (block_index, inst_index) and chase simple `OpCopyObject`
    // chains whose source is defined in a dominating position.
    let mut def_pos: HashMap<Word, (usize, usize)> = HashMap::new();
    let mut copy_src: HashMap<Word, Word> = HashMap::new();
    for (bi, block) in blocks.iter().enumerate() {
        for (ii, inst) in block.instructions.iter().enumerate() {
            if let Some(res) = inst.result_id {
                def_pos.insert(res, (bi, ii));
                if inst.class.opcode == Op::CopyObject {
                    if let [Operand::IdRef(src)] = inst.operands.as_slice() {
                        copy_src.insert(res, *src);
                    }
                }
            }
        }
    }
    let canonical_arg = |mut id: Word| -> Word {
        for _ in 0..8 {
            let Some(&src) = copy_src.get(&id) else {
                break;
            };
            if src == id {
                break;
            }
            id = src;
        }
        id
    };

    // Group reachable `OpFunctionCall %uint %lookup %lo %hi %cat` sites by canonical `(lo, hi, cat)`.
    let mut groups: HashMap<(Word, Word, Word), Vec<(usize, usize, Word)>> = HashMap::new();
    let mut group_order: Vec<(Word, Word, Word)> = Vec::new();
    for (bi, block) in blocks.iter().enumerate() {
        if !dom.dominates(0, bi) {
            continue;
        }
        for (ii, inst) in block.instructions.iter().enumerate() {
            if inst.class.opcode != Op::FunctionCall {
                continue;
            }
            let Some(res) = inst.result_id else {
                continue;
            };
            let [Operand::IdRef(callee), Operand::IdRef(lo), Operand::IdRef(hi), Operand::IdRef(cat)] =
                inst.operands.as_slice()
            else {
                continue;
            };
            if *callee != lookup {
                continue;
            }
            let key = (canonical_arg(*lo), canonical_arg(*hi), canonical_arg(*cat));
            groups
                .entry(key)
                .or_insert_with(|| {
                    group_order.push(key);
                    Vec::new()
                })
                .push((bi, ii, res));
        }
    }

    let uint = ctx.ty_uint();
    let mut remove_ids: HashSet<Word> = HashSet::new();
    let mut replace: HashMap<Word, Word> = HashMap::new();
    let mut hoists: BTreeMap<usize, Vec<Instruction>> = BTreeMap::new();

    for key in group_order {
        let sites = &groups[&key];
        if sites.len() < 2 {
            continue;
        }
        let (lo, hi, cat) = key;
        let mut lca = sites[0].0;
        for &(bi, _, _) in &sites[1..] {
            while !dom.dominates(lca, bi) {
                let Some(parent) = dom.immediate_dominator(lca) else {
                    break;
                };
                lca = parent;
            }
        }
        if !sites.iter().all(|&(bi, _, _)| dom.dominates(lca, bi)) {
            continue;
        }
        let args_dominate_lca = [lo, hi, cat].into_iter().all(|arg| {
            def_pos
                .get(&arg)
                .is_none_or(|&(db, _)| dom.dominates(db, lca))
        });
        if !args_dominate_lca {
            continue;
        }

        if let Some(&(_, _, dom_id)) = sites
            .iter()
            .filter(|&&(bi, _, _)| bi == lca)
            .min_by_key(|&&(_, ii, _)| ii)
        {
            for &(_, _, id) in sites {
                if id != dom_id {
                    remove_ids.insert(id);
                    replace.insert(id, dom_id);
                }
            }
            continue;
        }

        let lca_insts = &ctx.module.functions[func_idx].blocks[lca].instructions;
        if lca_insts.is_empty() {
            continue;
        }
        let term_idx = if lca_insts.len() >= 2
            && matches!(
                lca_insts[lca_insts.len() - 2].class.opcode,
                Op::SelectionMerge | Op::LoopMerge
            ) {
            lca_insts.len() - 2
        } else {
            lca_insts.len() - 1
        };
        let mut min_idx = lca_insts
            .iter()
            .take_while(|inst| matches!(inst.class.opcode, Op::Phi | Op::Variable))
            .count();
        for arg in [lo, hi, cat] {
            if let Some(&(db, di)) = def_pos.get(&arg) {
                if db == lca {
                    min_idx = min_idx.max(di + 1);
                }
            }
        }
        if min_idx > term_idx {
            continue;
        }

        let canonical = ctx.module.fresh_id();
        hoists.entry(lca).or_default().push(Instruction::new(
            Op::FunctionCall,
            Some(uint),
            Some(canonical),
            vec![
                Operand::IdRef(lookup),
                Operand::IdRef(lo),
                Operand::IdRef(hi),
                Operand::IdRef(cat),
            ],
        ));
        for &(_, _, id) in sites {
            remove_ids.insert(id);
            replace.insert(id, canonical);
        }
    }

    if replace.is_empty() {
        return;
    }

    for (bi, block) in ctx.module.functions[func_idx].blocks.iter_mut().enumerate() {
        block
            .instructions
            .retain(|inst| !inst.result_id.is_some_and(|id| remove_ids.contains(&id)));
        if let Some(inserted) = hoists.remove(&bi) {
            let len = block.instructions.len();
            let term_idx = if len >= 2
                && matches!(
                    block.instructions[len - 2].class.opcode,
                    Op::SelectionMerge | Op::LoopMerge
                ) {
                len - 2
            } else {
                len.saturating_sub(1)
            };
            block
                .instructions
                .splice(term_idx..term_idx, inserted);
        }
        for inst in &mut block.instructions {
            for operand in &mut inst.operands {
                if let Operand::IdRef(id) = operand {
                    if let Some(&new_id) = replace.get(id) {
                        *id = new_id;
                    }
                }
            }
        }
    }

    for access in ctx.sampled_descriptor_accesses.values_mut() {
        if let Some(&new_id) = replace.get(&access.token_index) {
            access.token_index = new_id;
        }
        if let Some(&new_id) = replace.get(&access.physical_index) {
            access.physical_index = new_id;
        }
    }
}

#[cfg(test)]
mod lookup_cse_tests {
    use super::*;
    use crate::spirv_module::{Block, Function, Module};

    #[test]
    fn deduplicate_pure_lookup_calls_hoists_switch_arms_and_reuses_dominators() {
        let mut ctx = Ctx::new(Module::new());
        let void = ctx.ty_void();
        let uint = ctx.ty_uint();
        let fn_ty = ctx.get_or_create(Op::TypeFunction, None, vec![Operand::IdRef(void)]);
        let table = raw_buffer(&mut ctx, ARGUMENT_RESOURCE_TABLE_BINDING);
        let lookup = lookup_function(&mut ctx, table);

        let entry_fn = ctx.module.fresh_id();
        let b_hdr = ctx.module.fresh_id();
        let b_arm0 = ctx.module.fresh_id();
        let b_arm1 = ctx.module.fresh_id();
        let b_arm2 = ctx.module.fresh_id();
        let b_merge = ctx.module.fresh_id();

        let sel = ctx.const_uint(1);
        let lo_a = ctx.const_uint(11);
        let hi_a = ctx.const_uint(22);
        let lo_b = ctx.const_uint(33);
        let hi_b = ctx.const_uint(44);
        let cat0 = ctx.const_uint(0);

        let call_a0 = ctx.module.fresh_id();
        let call_a1 = ctx.module.fresh_id();
        let call_a2 = ctx.module.fresh_id();
        let call_a_after = ctx.module.fresh_id();
        let call_b = ctx.module.fresh_id();
        let sum0 = ctx.module.fresh_id();
        let sum1 = ctx.module.fresh_id();
        let sum2 = ctx.module.fresh_id();
        let merged = ctx.module.fresh_id();
        let final_sum = ctx.module.fresh_id();

        let make_call = |res, lo, hi, cat| {
            Instruction::new(
                Op::FunctionCall,
                Some(uint),
                Some(res),
                vec![
                    Operand::IdRef(lookup),
                    Operand::IdRef(lo),
                    Operand::IdRef(hi),
                    Operand::IdRef(cat),
                ],
            )
        };
        let br = |lbl| Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(lbl)]);
        let blk = |lbl, instructions| Block {
            label: Some(Instruction::new(Op::Label, None, Some(lbl), vec![])),
            instructions,
        };

        let entry_idx = ctx.module.functions.len();
        ctx.module.functions.push(Function {
            def: Some(Instruction::new(
                Op::Function,
                Some(void),
                Some(entry_fn),
                vec![
                    Operand::FunctionControl(FunctionControl::NONE),
                    Operand::IdRef(fn_ty),
                ],
            )),
            end: Some(Instruction::new(Op::FunctionEnd, None, None, vec![])),
            parameters: vec![],
            blocks: vec![
                blk(
                    b_hdr,
                    vec![
                        Instruction::new(
                            Op::SelectionMerge,
                            None,
                            None,
                            vec![
                                Operand::IdRef(b_merge),
                                Operand::SelectionControl(spirv::SelectionControl::NONE),
                            ],
                        ),
                        Instruction::new(
                            Op::Switch,
                            None,
                            None,
                            vec![
                                Operand::IdRef(sel),
                                Operand::IdRef(b_arm0),
                                Operand::LiteralBit32(1),
                                Operand::IdRef(b_arm1),
                                Operand::LiteralBit32(2),
                                Operand::IdRef(b_arm2),
                            ],
                        ),
                    ],
                ),
                blk(
                    b_arm0,
                    vec![
                        make_call(call_a0, lo_a, hi_a, cat0),
                        make_call(call_b, lo_b, hi_b, cat0),
                        Instruction::new(
                            Op::IAdd,
                            Some(uint),
                            Some(sum0),
                            vec![Operand::IdRef(call_a0), Operand::IdRef(call_b)],
                        ),
                        br(b_merge),
                    ],
                ),
                blk(
                    b_arm1,
                    vec![
                        make_call(call_a1, lo_a, hi_a, cat0),
                        Instruction::new(
                            Op::CopyObject,
                            Some(uint),
                            Some(sum1),
                            vec![Operand::IdRef(call_a1)],
                        ),
                        br(b_merge),
                    ],
                ),
                blk(
                    b_arm2,
                    vec![
                        make_call(call_a2, lo_a, hi_a, cat0),
                        Instruction::new(
                            Op::CopyObject,
                            Some(uint),
                            Some(sum2),
                            vec![Operand::IdRef(call_a2)],
                        ),
                        br(b_merge),
                    ],
                ),
                blk(
                    b_merge,
                    vec![
                        Instruction::new(
                            Op::Phi,
                            Some(uint),
                            Some(merged),
                            vec![
                                Operand::IdRef(sum0),
                                Operand::IdRef(b_arm0),
                                Operand::IdRef(sum1),
                                Operand::IdRef(b_arm1),
                                Operand::IdRef(sum2),
                                Operand::IdRef(b_arm2),
                            ],
                        ),
                        make_call(call_a_after, lo_a, hi_a, cat0),
                        Instruction::new(
                            Op::IAdd,
                            Some(uint),
                            Some(final_sum),
                            vec![Operand::IdRef(merged), Operand::IdRef(call_a_after)],
                        ),
                        Instruction::new(Op::Return, None, None, vec![]),
                    ],
                ),
            ],
        });

        let fake_load = ctx.module.fresh_id();
        ctx.sampled_descriptor_accesses.insert(
            fake_load,
            SampledDescriptorAccess {
                category: 0,
                token_index: call_a1,
                physical_index: call_a1,
                shape: None,
            },
        );

        deduplicate_pure_lookup_calls(&mut ctx, entry_idx, lookup);

        let entry = &ctx.module.functions[entry_idx];
        let calls_for = |lo, hi| -> Vec<(usize, Word)> {
            entry
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(bi, b)| {
                    b.instructions.iter().filter_map(move |inst| {
                        (inst.class.opcode == Op::FunctionCall
                            && inst.operands.as_slice()
                                == [
                                    Operand::IdRef(lookup),
                                    Operand::IdRef(lo),
                                    Operand::IdRef(hi),
                                    Operand::IdRef(cat0),
                                ])
                        .then(|| (bi, inst.result_id.unwrap()))
                    })
                })
                .collect()
        };
        let a_calls = calls_for(lo_a, hi_a);
        assert_eq!(a_calls.len(), 1, "4 duplicate (lo_a, hi_a) calls must collapse to 1: {a_calls:?}");
        assert_eq!(a_calls[0].0, 0, "hoisted call must land in switch header block 0");
        let hoisted_id = a_calls[0].1;
        // Must be placed before OpSelectionMerge (len - 2) in block 0.
        let hdr_insts = &entry.blocks[0].instructions;
        assert_eq!(hdr_insts[hdr_insts.len() - 2].class.opcode, Op::SelectionMerge);
        assert_eq!(hdr_insts[hdr_insts.len() - 1].class.opcode, Op::Switch);
        assert_eq!(hdr_insts[hdr_insts.len() - 3].result_id, Some(hoisted_id));
        // Distinct (lo_b, hi_b) call must remain untouched in arm 0 (block 1).
        let b_calls = calls_for(lo_b, hi_b);
        assert_eq!(b_calls, vec![(1, call_b)]);
        // Sampled descriptor access side-table must point to the canonical hoisted id.
        let access = ctx.sampled_descriptor_accesses[&fake_load];
        assert_eq!(access.token_index, hoisted_id);
        assert_eq!(access.physical_index, hoisted_id);
    }
}
