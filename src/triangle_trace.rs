use crate::spirv_module::{load_bytes, Instruction, Operand};
use spirv::{Capability, Decoration, ExecutionModel, Op, StorageClass};

pub(crate) fn lower_triangle_trace(raygen: &[u8]) -> Result<Vec<u8>, String> {
    let mut module = load_bytes(raygen).map_err(|error| format!("SPIR-V load: {error:?}"))?;
    if module.entry_points.len() != 1
        || module.entry_points[0].operands.first()
            != Some(&Operand::ExecutionModel(ExecutionModel::RayGenerationKHR))
    {
        return Err("Triangle tracing requires a ray-generation entry".into());
    }
    let globals = &module.types_global_values;
    let int = globals
        .iter()
        .find(|inst| {
            inst.class.opcode == Op::TypeInt
                && inst.operands == [Operand::LiteralBit32(32), Operand::LiteralBit32(0)]
        })
        .and_then(|inst| inst.result_id)
        .ok_or("Trace payload requires a 32-bit unsigned type")?;
    let float = globals
        .iter()
        .find(|inst| {
            inst.class.opcode == Op::TypeFloat && inst.operands == [Operand::LiteralBit32(32)]
        })
        .and_then(|inst| inst.result_id)
        .ok_or("Trace payload requires a floating point type")?;
    let bary = globals
        .iter()
        .find(|inst| {
            inst.class.opcode == Op::TypeVector
                && inst.operands == [Operand::IdRef(float), Operand::LiteralBit32(2)]
        })
        .and_then(|inst| inst.result_id)
        .ok_or("Trace payload requires triangle barycentrics")?;
    let query_types: Vec<_> = globals
        .iter()
        .filter(|inst| inst.class.opcode == Op::TypeRayQueryKHR)
        .filter_map(|inst| inst.result_id)
        .collect();
    let query_pointers: Vec<_> = globals
        .iter()
        .filter(|inst| {
            inst.class.opcode == Op::TypePointer
                && query_types
                    .iter()
                    .any(|id| inst.operands.get(1) == Some(&Operand::IdRef(*id)))
        })
        .filter_map(|inst| inst.result_id)
        .collect();
    let zero = globals
        .iter()
        .find(|inst| {
            inst.class.opcode == Op::Constant
                && inst.result_type == Some(int)
                && inst.operands == [Operand::LiteralBit32(0)]
        })
        .and_then(|inst| inst.result_id)
        .ok_or("Missing unsigned zero")?;
    let one = globals
        .iter()
        .find(|inst| {
            inst.class.opcode == Op::Constant
                && inst.result_type == Some(int)
                && inst.operands == [Operand::LiteralBit32(1)]
        })
        .and_then(|inst| inst.result_id)
        .ok_or("Missing unsigned one")?;
    let false_id = globals
        .iter()
        .find(|inst| inst.class.opcode == Op::ConstantFalse)
        .and_then(|inst| inst.result_id)
        .ok_or("Missing false constant")?;
    let query_variables: Vec<_> = module
        .all_inst_iter()
        .filter(|inst| {
            inst.class.opcode == Op::Variable
                && inst
                    .result_type
                    .is_some_and(|ty| query_pointers.contains(&ty))
        })
        .filter_map(|inst| inst.result_id)
        .collect();
    if query_variables.len() != 1
        || module
            .all_inst_iter()
            .filter(|inst| inst.class.opcode == Op::RayQueryInitializeKHR)
            .count()
            != 1
    {
        return Err("Triangle tracing requires a single independent intersector".into());
    }
    for inst in module.all_inst_iter() {
        if !inst
            .operands
            .iter()
            .any(|operand| matches!(operand, Operand::IdRef(id) if query_variables.contains(id)))
        {
            continue;
        }
        match inst.class.opcode {
            Op::RayQueryInitializeKHR
            | Op::RayQueryProceedKHR
            | Op::RayQueryConfirmIntersectionKHR
            | Op::Name => {}
            Op::RayQueryGetIntersectionTypeKHR
                if inst.operands.get(1) == Some(&Operand::IdRef(zero)) => {}
            Op::RayQueryGetIntersectionTypeKHR
            | Op::RayQueryGetIntersectionTKHR
            | Op::RayQueryGetIntersectionPrimitiveIndexKHR
            | Op::RayQueryGetIntersectionGeometryIndexKHR
            | Op::RayQueryGetIntersectionInstanceIdKHR
            | Op::RayQueryGetIntersectionInstanceCustomIndexKHR
            | Op::RayQueryGetIntersectionBarycentricsKHR
            | Op::RayQueryGetIntersectionFrontFaceKHR
                if inst.operands.get(1) == Some(&Operand::IdRef(one)) => {}
            other => return Err(format!("Triangle tracing cannot preserve {other:?}")),
        }
    }
    let mut ids = module.reserve_ids(5);
    let payload_type = ids.next().unwrap();
    let pointer = ids.next().unwrap();
    let payload = ids.next().unwrap();
    let empty = ids.next().unwrap();
    let skip_aabbs = ids.next().unwrap();
    let id = Operand::IdRef;
    module.types_global_values.retain(|inst| {
        !inst
            .result_id
            .is_some_and(|value| query_types.contains(&value) || query_pointers.contains(&value))
    });
    module
        .capabilities
        .retain(|inst| inst.operands != [Operand::Capability(Capability::RayQueryKHR)]);
    module.capabilities.push(Instruction::new(
        Op::Capability,
        None,
        None,
        vec![Operand::Capability(
            Capability::RayTraversalPrimitiveCullingKHR,
        )],
    ));
    module.extensions.retain(|inst| !matches!(inst.operands.first(), Some(Operand::LiteralString(name)) if name == "SPV_KHR_ray_query"));
    module.debug_names.retain(|inst| !matches!(inst.operands.first(), Some(Operand::IdRef(value)) if query_variables.contains(value) || query_types.contains(value) || query_pointers.contains(value)));
    module.types_global_values.extend([
        Instruction::new(
            Op::TypeStruct,
            None,
            Some(payload_type),
            [int, float, int, int, int, int, bary, int]
                .into_iter()
                .map(id)
                .collect(),
        ),
        Instruction::new(
            Op::TypePointer,
            None,
            Some(pointer),
            vec![
                Operand::StorageClass(StorageClass::RayPayloadKHR),
                id(payload_type),
            ],
        ),
        Instruction::new(Op::ConstantNull, Some(payload_type), Some(empty), vec![]),
        Instruction::new(
            Op::Constant,
            Some(int),
            Some(skip_aabbs),
            vec![Operand::LiteralBit32(0x200)],
        ),
        Instruction::new(
            Op::Variable,
            Some(pointer),
            Some(payload),
            vec![Operand::StorageClass(StorageClass::RayPayloadKHR)],
        ),
    ]);
    module.annotations.push(Instruction::new(
        Op::Decorate,
        None,
        None,
        vec![
            id(payload),
            Operand::Decoration(Decoration::Location),
            Operand::LiteralBit32(0),
        ],
    ));
    module.entry_points[0].operands.push(id(payload));
    for function_index in 0..module.functions.len() {
        for block_index in 0..module.functions[function_index].blocks.len() {
            let source = std::mem::take(
                &mut module.functions[function_index].blocks[block_index].instructions,
            );
            let mut lowered = Vec::with_capacity(source.len());
            for inst in source {
                let field = match inst.class.opcode {
                    Op::Variable
                        if inst
                            .result_id
                            .is_some_and(|value| query_variables.contains(&value)) =>
                    {
                        continue
                    }
                    Op::RayQueryConfirmIntersectionKHR => continue,
                    Op::RayQueryProceedKHR => {
                        lowered.push(Instruction::new(
                            Op::CopyObject,
                            inst.result_type,
                            inst.result_id,
                            vec![id(false_id)],
                        ));
                        continue;
                    }
                    Op::RayQueryInitializeKHR => {
                        let [_, acceleration, flags, mask, origin, tmin, direction, tmax] =
                            inst.operands.as_slice()
                        else {
                            return Err("Unexpected ray query arguments".into());
                        };
                        let trace_flags = module.fresh_id();
                        let initial = module.fresh_id();
                        lowered.extend([
                            Instruction::new(
                                Op::BitwiseOr,
                                Some(int),
                                Some(trace_flags),
                                vec![flags.clone(), id(skip_aabbs)],
                            ),
                            Instruction::new(
                                Op::CompositeInsert,
                                Some(payload_type),
                                Some(initial),
                                vec![tmax.clone(), id(empty), Operand::LiteralBit32(1)],
                            ),
                            Instruction::new(Op::Store, None, None, vec![id(payload), id(initial)]),
                            Instruction::new(
                                Op::TraceRayKHR,
                                None,
                                None,
                                vec![
                                    acceleration.clone(),
                                    id(trace_flags),
                                    mask.clone(),
                                    id(zero),
                                    id(zero),
                                    id(zero),
                                    origin.clone(),
                                    tmin.clone(),
                                    direction.clone(),
                                    tmax.clone(),
                                    id(payload),
                                ],
                            ),
                        ]);
                        continue;
                    }
                    Op::RayQueryGetIntersectionTypeKHR if inst.operands[1] == id(zero) => {
                        lowered.push(Instruction::new(
                            Op::CopyObject,
                            inst.result_type,
                            inst.result_id,
                            vec![id(zero)],
                        ));
                        continue;
                    }
                    Op::RayQueryGetIntersectionTypeKHR => 0,
                    Op::RayQueryGetIntersectionTKHR => 1,
                    Op::RayQueryGetIntersectionPrimitiveIndexKHR => 2,
                    Op::RayQueryGetIntersectionGeometryIndexKHR => 3,
                    Op::RayQueryGetIntersectionInstanceIdKHR => 4,
                    Op::RayQueryGetIntersectionInstanceCustomIndexKHR => 5,
                    Op::RayQueryGetIntersectionBarycentricsKHR => 6,
                    Op::RayQueryGetIntersectionFrontFaceKHR => 7,
                    _ => {
                        lowered.push(inst);
                        continue;
                    }
                };
                let result = module.fresh_id();
                lowered.push(Instruction::new(
                    Op::Load,
                    Some(payload_type),
                    Some(result),
                    vec![id(payload)],
                ));
                if field == 7 {
                    let face = module.fresh_id();
                    lowered.push(Instruction::new(
                        Op::CompositeExtract,
                        Some(int),
                        Some(face),
                        vec![id(result), Operand::LiteralBit32(field)],
                    ));
                    lowered.push(Instruction::new(
                        Op::INotEqual,
                        inst.result_type,
                        inst.result_id,
                        vec![id(face), id(zero)],
                    ));
                } else {
                    lowered.push(Instruction::new(
                        Op::CompositeExtract,
                        inst.result_type,
                        inst.result_id,
                        vec![id(result), Operand::LiteralBit32(field)],
                    ));
                }
            }
            module.functions[function_index].blocks[block_index].instructions = lowered;
        }
    }
    Ok(module
        .assemble()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect())
}
