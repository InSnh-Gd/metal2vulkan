use crate::spirv_module::{load_bytes, Instruction, Operand};
use spirv::{BuiltIn, Capability, ExecutionMode, ExecutionModel, Op, StorageClass};

/// Retargets an intersector prototype to a ray-generation entry point, retaining ray queries.
pub fn retarget_raygen_prototype(spv: &[u8]) -> Result<Vec<u8>, String> {
    let mut module = load_bytes(spv).map_err(|error| format!("SPIR-V load: {error:?}"))?;
    let [entry] = module.entry_points.as_mut_slice() else {
        return Err("Ray generation requires a single entry point".into());
    };
    if entry.operands.first() != Some(&Operand::ExecutionModel(ExecutionModel::GLCompute)) {
        return Err("Ray generation requires a compute entry point".into());
    }
    if module.all_inst_iter().any(|instruction| {
        matches!(
            instruction.class.opcode,
            Op::ControlBarrier | Op::ControlBarrierArriveINTEL | Op::ControlBarrierWaitINTEL
        ) || instruction
            .operands
            .contains(&Operand::StorageClass(StorageClass::Workgroup))
    }) {
        return Err("Ray generation cannot use workgroup memory or execution barriers".into());
    }
    if module.execution_modes.iter().any(|instruction| {
        !matches!(
            instruction.operands.get(1),
            Some(Operand::ExecutionMode(
                ExecutionMode::LocalSize | ExecutionMode::LocalSizeId
            ))
        )
    }) {
        return Err("Ray generation cannot preserve the kernel execution mode".into());
    }
    if let Some(size) = module.annotations.iter().position(|instruction| {
        instruction.class.opcode == Op::Decorate
            && instruction
                .operands
                .contains(&Operand::BuiltIn(BuiltIn::WorkgroupSize))
    }) {
        let target = &module.annotations[size].operands[0];
        if module.all_inst_iter().any(|instruction| {
            !matches!(instruction.class.opcode, Op::Decorate | Op::Name)
                && instruction.operands.contains(target)
        }) {
            return Err("Ray generation cannot preserve a workgroup-size dependency".into());
        }
        module.annotations.remove(size);
    }
    for instruction in &mut module.annotations {
        for operand in &mut instruction.operands {
            if let Operand::BuiltIn(builtin) = operand {
                match builtin {
                    BuiltIn::GlobalInvocationId => *builtin = BuiltIn::LaunchIdKHR,
                    other => return Err(format!("Ray generation cannot preserve {other:?}")),
                }
            }
        }
    }
    let header = module.header.as_mut().ok_or("Missing SPIR-V header")?;
    if header.version() < (1, 4) {
        return Err("Ray generation requires SPIR-V 1.4 or newer".into());
    }
    module.entry_points[0].operands[0] = Operand::ExecutionModel(ExecutionModel::RayGenerationKHR);
    module.execution_modes.clear();
    module.capabilities.push(Instruction::new(
        Op::Capability,
        None,
        None,
        vec![Operand::Capability(Capability::RayTracingKHR)],
    ));
    module.extensions.push(Instruction::new(
        Op::Extension,
        None,
        None,
        vec![Operand::LiteralString("SPV_KHR_ray_tracing".into())],
    ));
    Ok(module
        .assemble()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect())
}
