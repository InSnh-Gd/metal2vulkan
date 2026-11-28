//! Compute derivatives before the backend serializes nonuniform image/sampler selection.
//!
//! Uniform CFG instances keep their derivatives in place. Otherwise, coordinate recomputation at a
//! uniform dominator must preserve the loop instance and may only speculate pure value operations
//! and immutable stage inputs. Descriptor operations and sampling remain at the original site.

use super::*;
use spirv::{Decoration, ExecutionModel, GlslStd450Op, ImageOperands};
use std::collections::BTreeMap;

mod placement;

pub(in crate::passes) fn lower_argument_implicit_lod(ctx: &mut Ctx) -> Result<(), String> {
    if !ctx.module.entry_points.iter().any(|entry| {
        entry.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::Fragment))
    }) {
        return Ok(());
    }
    let mut sets = HashMap::new();
    let mut bindings = HashMap::new();
    let mut nonuniform = HashSet::new();
    for annotation in &ctx.module.annotations {
        match annotation.operands.as_slice() {
            [Operand::IdRef(id), Operand::Decoration(Decoration::DescriptorSet), Operand::LiteralBit32(set)] =>
            {
                sets.insert(*id, *set);
            }
            [Operand::IdRef(id), Operand::Decoration(Decoration::Binding), Operand::LiteralBit32(binding)] =>
            {
                bindings.insert(*id, *binding);
            }
            [Operand::IdRef(id), Operand::Decoration(Decoration::NonUniform)] => {
                nonuniform.insert(*id);
            }
            _ => {}
        }
    }
    let table = bindings.iter().find_map(|(&id, &binding)| {
        (binding == gpu_arguments::ARGUMENT_RESOURCE_TABLE_BINDING && sets.get(&id) == Some(&0))
            .then_some(id)
    });
    let inferred_proof_needed = !ctx.emit_sidecar.readonly_uniform_addresses.is_empty()
        || ctx.module.annotations.iter().any(|annotation| {
            matches!(
                annotation.operands.as_slice(),
                [
                    Operand::IdRef(_),
                    Operand::Decoration(Decoration::NonWritable)
                ]
            )
        });
    if table.is_none() && !inferred_proof_needed {
        return Ok(());
    }
    let control = super::fragment_control::analyze(ctx)?;
    let mut recorded = ctx
        .emit_sidecar
        .uniform_value_facts
        .iter()
        .map(|fact| (fact.function, fact.value))
        .collect::<HashSet<_>>();
    for (function, definition) in ctx.module.functions.iter().enumerate() {
        if !(0..definition.blocks.len()).any(|block| {
            control.status(function, block) == super::fragment_control::ControlStatus::Uniform
        }) {
            continue;
        }
        let Some(function_id) = definition
            .def
            .as_ref()
            .and_then(|definition| definition.result_id)
        else {
            continue;
        };
        for value in definition
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|instruction| instruction.result_id)
            .filter(|value| control.value_is_uniform(function, *value))
        {
            let fact = crate::emit_sidecar::UniformValueFact {
                function: function_id,
                value,
            };
            if recorded.insert((fact.function, fact.value)) {
                ctx.emit_sidecar.uniform_value_facts.push(fact);
            }
        }
    }
    let Some(table) = table else {
        return Ok(());
    };
    // Resolve every executable fragment-entry closure and control-flow fact before this pass edits
    // any instruction. A helper body that no fragment entry reaches is not part of the program; a
    // residual reachable call is rejected because its call-site guard is no longer represented at
    // the callee.
    let defs = ctx
        .module
        .all_inst_iter()
        .chain(ctx.new_globals.iter())
        .filter_map(|inst| inst.result_id.map(|id| (id, inst.clone())))
        .collect::<HashMap<_, _>>();
    let source_coordinates = ctx
        .emit_sidecar
        .source_sample_coordinates
        .iter()
        .map(|fact| (fact.sample, fact.coordinate))
        .collect::<HashMap<_, _>>();
    for function in 0..ctx.module.functions.len() {
        if (0..ctx.module.functions[function].blocks.len()).all(|block| {
            control.status(function, block) == super::fragment_control::ControlStatus::NotReachable
        }) {
            continue;
        }
        let placement = placement::CoordinatePlacement::new(ctx, function, &defs)?;
        let mut hoisted = BTreeMap::<usize, Vec<Instruction>>::new();
        for block in 0..ctx.module.functions[function].blocks.len() {
            let control_status = control.status(function, block);
            if control_status == super::fragment_control::ControlStatus::NotReachable {
                continue;
            }
            let original = ctx.module.functions[function].blocks[block]
                .instructions
                .clone();
            let mut body = Vec::with_capacity(original.len());
            for mut inst in original {
                let (opcode, operands) = match inst.class.opcode {
                    Op::ImageSampleImplicitLod => (Op::ImageSampleExplicitLod, 2),
                    Op::ImageSampleDrefImplicitLod => (Op::ImageSampleDrefExplicitLod, 3),
                    Op::ImageSparseSampleImplicitLod => (Op::ImageSparseSampleExplicitLod, 2),
                    Op::ImageSparseSampleDrefImplicitLod => {
                        (Op::ImageSparseSampleDrefExplicitLod, 3)
                    }
                    Op::ImageSampleProjImplicitLod
                    | Op::ImageSampleProjDrefImplicitLod
                    | Op::ImageSparseSampleProjImplicitLod
                    | Op::ImageSparseSampleProjDrefImplicitLod
                        if inst.operands.first().is_some_and(|operand| {
                            matches!(operand, Operand::IdRef(sampled) if nonuniform.contains(sampled))
                        }) =>
                    {
                        return Err("nonuniform projected implicit argument sampling requires projection before derivative lowering".into());
                    }
                    _ => {
                        body.push(inst);
                        continue;
                    }
                };
                let Some(Operand::IdRef(sampled)) = inst.operands.first() else {
                    return Err("implicit image sample has no sampled image".into());
                };
                if !nonuniform.contains(sampled) {
                    body.push(inst);
                    continue;
                }
                let image = defs
                    .get(sampled)
                    .and_then(|value| value.result_type)
                    .and_then(|ty| defs.get(&ty))
                    .filter(|ty| ty.class.opcode == Op::TypeSampledImage)
                    .and_then(|ty| ty.operands.first())
                    .and_then(|operand| match operand {
                        Operand::IdRef(id) => defs.get(id),
                        _ => None,
                    })
                    .ok_or("nonuniform sample has no image type")?;
                let spatial = match image.operands.get(1) {
                    Some(Operand::Dim(Dim::Dim1D)) => 1,
                    Some(Operand::Dim(Dim::Dim2D)) => 2,
                    Some(Operand::Dim(Dim::Dim3D | Dim::DimCube)) => 3,
                    _ => {
                        return Err(
                            "implicit argument sampling has an unsupported image dimension".into(),
                        )
                    }
                };
                if image.operands.get(4) != Some(&Operand::LiteralBit32(0)) {
                    return Err(
                        "implicit argument sampling requires a non-multisampled image".into(),
                    );
                }
                let arrayed = match image.operands.get(3) {
                    Some(Operand::LiteralBit32(0)) => 0,
                    Some(Operand::LiteralBit32(1)) => 1,
                    _ => {
                        return Err(
                            "implicit argument sample has an invalid array image type".into()
                        )
                    }
                };
                let Some(Operand::IdRef(coord)) = inst.operands.get(1) else {
                    return Err("implicit argument sample has no coordinate".into());
                };
                let source_coordinate = inst
                    .result_id
                    .and_then(|id| source_coordinates.get(&id))
                    .copied();
                if ctx.normalized_sampler_coordinates && source_coordinate.is_none() {
                    return Err("normalized implicit argument sampling requires its source spatial coordinate proof".into());
                }
                let coord = source_coordinate.unwrap_or(*coord);
                let coord_type = defs
                    .get(&coord)
                    .and_then(|value| value.result_type)
                    .ok_or("implicit argument sample coordinate has no type")?;
                let coordinate_type = defs
                    .get(&coord_type)
                    .ok_or("implicit argument sample coordinate type is undefined")?;
                let (component, components) = match coordinate_type.operands.as_slice() {
                    [Operand::LiteralBit32(32)]
                        if coordinate_type.class.opcode == Op::TypeFloat =>
                    {
                        (coord_type, 1)
                    }
                    [Operand::IdRef(component), Operand::LiteralBit32(components)]
                        if coordinate_type.class.opcode == Op::TypeVector =>
                    {
                        (*component, *components)
                    }
                    _ => return Err("implicit argument sample requires float32 coordinates".into()),
                };
                if components
                    != spatial
                        + if source_coordinate.is_some() {
                            0
                        } else {
                            arrayed
                        }
                    || !defs.get(&component).is_some_and(|component| {
                        component.class.opcode == Op::TypeFloat
                            && component.operands == [Operand::LiteralBit32(32)]
                    })
                {
                    return Err(
                        "implicit argument sample coordinate shape does not match its image".into(),
                    );
                }
                let plan = placement.plan(&control, function, block, coord, &defs).map_err(|error| {
                    let function_id = ctx.module.functions[function].def.as_ref().and_then(|i| i.result_id);
                    let block_id = ctx.module.functions[function].blocks[block].label.as_ref().and_then(|i| i.result_id);
                    format!("nonuniform argument implicit sample in fragment function {function_id:?} block {block_id:?}: {error}")
                })?;
                let target = plan.block;
                let (derivative_coord, mut derivative_body) = plan.materialize(ctx);
                let gradient_type = if spatial == 1 {
                    ctx.ty_float()
                } else {
                    ctx.ty_vecf(spatial)
                };
                let gradient_coord = if coord_type == gradient_type {
                    derivative_coord
                } else {
                    let id = ctx.module.fresh_id();
                    let (op, args) = if spatial == 1 {
                        (
                            Op::CompositeExtract,
                            vec![Operand::IdRef(derivative_coord), Operand::LiteralBit32(0)],
                        )
                    } else {
                        let mut args = vec![
                            Operand::IdRef(derivative_coord),
                            Operand::IdRef(derivative_coord),
                        ];
                        args.extend((0..spatial).map(Operand::LiteralBit32));
                        (Op::VectorShuffle, args)
                    };
                    derivative_body.push(Instruction::new(op, Some(gradient_type), Some(id), args));
                    id
                };
                let mut gradients = [0; 2];
                for (gradient, op) in gradients.iter_mut().zip([Op::DPdx, Op::DPdy]) {
                    *gradient = ctx.module.fresh_id();
                    derivative_body.push(Instruction::new(
                        op,
                        Some(gradient_type),
                        Some(*gradient),
                        vec![Operand::IdRef(gradient_coord)],
                    ));
                }
                if target == block {
                    body.extend(derivative_body);
                } else {
                    hoisted.entry(target).or_default().extend(derivative_body);
                }
                let (mut mask, mut trailing) = match inst.operands.get(operands) {
                    None => (ImageOperands::empty(), Vec::new()),
                    Some(Operand::ImageOperands(mask)) => {
                        (*mask, inst.operands[operands + 1..].to_vec())
                    }
                    _ => return Err("implicit argument sample has invalid image operands".into()),
                };
                if mask.intersects(ImageOperands::LOD | ImageOperands::GRAD) {
                    return Err(
                        "implicit argument sample unexpectedly names a level or gradient".into(),
                    );
                }
                if mask.contains(ImageOperands::BIAS) {
                    let Some(Operand::IdRef(bias)) = trailing.first().cloned() else {
                        return Err("implicit argument sample has no bias operand".into());
                    };
                    trailing.remove(0);
                    mask.remove(ImageOperands::BIAS);
                    // ABI 6 stores the actual Vulkan bias limit after the three offset/count pairs.
                    let uint = ctx.ty_uint();
                    let pointer = ctx.ty_ptr(StorageClass::StorageBuffer, uint);
                    let zero = ctx.const_uint(0);
                    let slot = ctx.const_uint(6);
                    let bits =
                        gpu_arguments::load_word(ctx, &mut body, table, pointer, uint, zero, slot);
                    let float = ctx.ty_float();
                    let limit = gpu_arguments::value(
                        ctx,
                        &mut body,
                        Op::Bitcast,
                        float,
                        vec![Operand::IdRef(bits)],
                    );
                    let negative = gpu_arguments::value(
                        ctx,
                        &mut body,
                        Op::FNegate,
                        float,
                        vec![Operand::IdRef(limit)],
                    );
                    let glsl = ctx.glsl();
                    let bias = gpu_arguments::value(
                        ctx,
                        &mut body,
                        Op::ExtInst,
                        float,
                        vec![
                            Operand::IdRef(glsl),
                            Operand::LiteralExtInstInteger(GlslStd450Op::FClamp as u32),
                            Operand::IdRef(bias),
                            Operand::IdRef(negative),
                            Operand::IdRef(limit),
                        ],
                    );
                    let scale = gpu_arguments::value(
                        ctx,
                        &mut body,
                        Op::ExtInst,
                        float,
                        vec![
                            Operand::IdRef(glsl),
                            Operand::LiteralExtInstInteger(GlslStd450Op::Exp2 as u32),
                            Operand::IdRef(bias),
                        ],
                    );
                    for gradient in &mut gradients {
                        *gradient = gpu_arguments::value(
                            ctx,
                            &mut body,
                            if spatial == 1 {
                                Op::FMul
                            } else {
                                Op::VectorTimesScalar
                            },
                            gradient_type,
                            vec![Operand::IdRef(*gradient), Operand::IdRef(scale)],
                        );
                    }
                }
                mask.insert(ImageOperands::GRAD);
                inst.class.opcode = opcode;
                inst.operands.truncate(operands);
                inst.operands.push(Operand::ImageOperands(mask));
                inst.operands.extend(gradients.map(Operand::IdRef));
                inst.operands.extend(trailing);
                body.push(inst);
            }
            ctx.module.functions[function].blocks[block].instructions = body;
        }
        for (block, instructions) in hoisted {
            let body = &mut ctx.module.functions[function].blocks[block].instructions;
            let position = body
                .iter()
                .position(|instruction| {
                    matches!(instruction.class.opcode, Op::LoopMerge | Op::SelectionMerge)
                })
                .unwrap_or(body.len() - 1);
            body.splice(position..position, instructions);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
