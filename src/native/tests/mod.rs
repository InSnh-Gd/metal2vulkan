// Shared test-helper infrastructure. The ~422 `#[test]` functions themselves live in the semantic
// submodules declared below (buffers/control_flow/textures/… — the T1 split); this file keeps only the
// imports the helpers need. Each submodule re-imports the emitter/cfg/ir surface it exercises and globs
// `use super::*` to reach these helpers.
use crate::native::cfg::id_ref_operand;
use crate::spirv_module::Operand;
use crate::spirv_module::{load_bytes, Module};
use spirv::{Decoration, Op, StorageClass, Word};
use std::collections::{HashMap, HashSet};

mod bounded_work;
mod buffers;
mod control_flow;
mod float_to_int_convert;
mod interface;
mod intrinsics;
mod misc;
mod textures;
mod threadgroup;
mod types;

fn asm_has_line(asm: &str, needle: &str) -> bool {
    asm.lines().any(|line| line.trim() == needle)
}

fn physical_memory_operations(
    module: &Module,
    opcode: Op,
) -> Vec<&crate::spirv_module::Instruction> {
    let definitions = module
        .all_inst_iter()
        .filter_map(|inst| Some((inst.result_id?, inst)))
        .collect::<HashMap<_, _>>();
    module
        .all_inst_iter()
        .filter(|inst| {
            inst.class.opcode == opcode
                && inst
                    .operands
                    .first()
                    .and_then(id_ref_operand)
                    .and_then(|pointer| definitions.get(&pointer))
                    .and_then(|pointer| pointer.result_type)
                    .and_then(|ty| pointer_type_storage_class(module, ty))
                    == Some(StorageClass::PhysicalStorageBuffer)
        })
        .collect()
}

fn assert_physical_memory_bytes(module: &Module, load_bytes: u64, store_bytes: u64, checked: bool) {
    let definitions = module
        .all_inst_iter()
        .filter_map(|inst| Some((inst.result_id?, inst)))
        .collect::<HashMap<_, _>>();
    fn value_bytes(module: &Module, ty: Word) -> u64 {
        let def = module
            .types_global_values
            .iter()
            .find(|inst| inst.result_id == Some(ty))
            .unwrap();
        match (def.class.opcode, def.operands.as_slice()) {
            (Op::TypeInt | Op::TypeFloat, [Operand::LiteralBit32(bits), ..]) => {
                u64::from(*bits).div_ceil(8)
            }
            (Op::TypeVector, [Operand::IdRef(elem), Operand::LiteralBit32(lanes)]) => {
                value_bytes(module, *elem) * u64::from(*lanes)
            }
            _ => panic!("unexpected memory value type: {def:?}"),
        }
    }
    for (opcode, expected) in [(Op::Load, load_bytes), (Op::Store, store_bytes)] {
        let accesses = physical_memory_operations(module, opcode);
        let bytes: u64 = accesses
            .iter()
            .map(|inst| {
                let ty = match opcode {
                    Op::Load => inst.result_type.unwrap(),
                    _ => definitions[&inst.operands.get(1).and_then(id_ref_operand).unwrap()]
                        .result_type
                        .unwrap(),
                };
                value_bytes(module, ty)
            })
            .sum();
        assert_eq!(bytes, expected, "{opcode:?}: {accesses:?}");
        if !checked {
            continue;
        }
        for access in accesses {
            let block = module
                .functions
                .iter()
                .flat_map(|function| &function.blocks)
                .find(|block| {
                    block
                        .instructions
                        .iter()
                        .any(|inst| std::ptr::eq(inst, access))
                })
                .unwrap();
            let label = block
                .label
                .as_ref()
                .and_then(|inst| inst.result_id)
                .unwrap();
            let guards = module
                .all_inst_iter()
                .filter_map(|inst| match (inst.class.opcode, inst.operands.as_slice()) {
                    (
                        Op::BranchConditional,
                        [Operand::IdRef(condition), Operand::IdRef(target), ..],
                    ) if *target == label => Some(*condition),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert!(!guards.is_empty(), "unguarded physical access: {access:?}");
            let mut pending = guards;
            let mut seen = HashSet::new();
            let mut opcodes = HashSet::new();
            while let Some(id) = pending.pop() {
                if !seen.insert(id) {
                    continue;
                }
                if let Some(inst) = definitions.get(&id) {
                    opcodes.insert(inst.class.opcode);
                    pending.extend(inst.operands.iter().filter_map(id_ref_operand));
                }
            }
            for required in [
                Op::UGreaterThanEqual,
                Op::ULessThanEqual,
                Op::BitwiseAnd,
                Op::IEqual,
            ] {
                assert!(
                    opcodes.contains(&required),
                    "physical access lost {required:?}: {access:?}"
                );
            }
        }
    }
}

/// Isolate non-dispatch lowering tests from the safe dynamic-grid prologue. Tests using this helper
/// explicitly model a caller that dispatches complete workgroups.
fn whole_workgroup_options() -> crate::passes::TransformOptions {
    crate::passes::TransformOptions {
        kernel_dispatch: Some(crate::reflect::KernelDispatch::Workgroups),
        ..crate::passes::TransformOptions::default()
    }
}

fn assert_no_pointer_bitcasts(spv: &[u8]) {
    let module = load_bytes(spv).expect("load spv");
    let pointer_types = module
        .types_global_values
        .iter()
        .filter_map(|inst| {
            (inst.class.opcode == Op::TypePointer)
                .then_some(inst.result_id)
                .flatten()
        })
        .collect::<HashSet<_>>();
    let pointer_bitcast = module.all_inst_iter().find(|inst| {
        inst.class.opcode == Op::Bitcast
            && inst
                .result_type
                .is_some_and(|ty| pointer_types.contains(&ty))
    });
    assert!(pointer_bitcast.is_none(), "{pointer_bitcast:?}");
}

/// The disassembly id of the 32-bit unsigned int type (`OpTypeInt 32 0`). Ids are canonicalized to a
/// deterministic numbering, so tests resolve type ids by structure rather than hardcoding numbers.
fn uint32_type_id(asm: &str) -> String {
    asm.lines()
        .find(|line| line.trim_end().ends_with("OpTypeInt 32 0"))
        .and_then(|line| line.split_whitespace().next())
        .unwrap_or("%uint")
        .to_string()
}

fn interface_variable_at_location(
    module: &Module,
    storage: StorageClass,
    location: u32,
) -> Option<Word> {
    module.annotations.iter().find_map(|inst| {
        if inst.class.opcode != Op::Decorate {
            return None;
        }
        let [
            Operand::IdRef(id),
            Operand::Decoration(Decoration::Location),
            Operand::LiteralBit32(loc),
        ] = inst.operands.as_slice()
        else {
            return None;
        };
        if *loc != location || variable_storage_class(module, *id) != Some(storage) {
            return None;
        }
        Some(*id)
    })
}

fn variable_storage_class(module: &Module, var: Word) -> Option<StorageClass> {
    module.types_global_values.iter().find_map(|inst| {
        if inst.class.opcode == Op::Variable && inst.result_id == Some(var) {
            if let Some(Operand::StorageClass(storage)) = inst.operands.first() {
                return Some(*storage);
            }
        }
        None
    })
}

fn pointer_type_storage_class(module: &Module, ptr_ty: Word) -> Option<StorageClass> {
    module.types_global_values.iter().find_map(|inst| {
        if inst.class.opcode == Op::TypePointer && inst.result_id == Some(ptr_ty) {
            if let Some(Operand::StorageClass(storage)) = inst.operands.first() {
                return Some(*storage);
            }
        }
        None
    })
}

fn variable_pointee_type(module: &Module, var: Word) -> Option<Word> {
    let ptr_ty = module.types_global_values.iter().find_map(|inst| {
        if inst.class.opcode == Op::Variable && inst.result_id == Some(var) {
            inst.result_type
        } else {
            None
        }
    })?;
    module.types_global_values.iter().find_map(|inst| {
        if inst.class.opcode == Op::TypePointer && inst.result_id == Some(ptr_ty) {
            if let Some(Operand::IdRef(pointee)) = inst.operands.get(1) {
                return Some(*pointee);
            }
        }
        None
    })
}

fn assert_phi_operand_types_match(module: &Module, asm: &str) {
    let result_types = module
        .all_inst_iter()
        .filter_map(|inst| Some((inst.result_id?, inst.result_type?)))
        .collect::<HashMap<_, _>>();
    for inst in module.all_inst_iter() {
        if inst.class.opcode != Op::Phi {
            continue;
        }
        let Some(result_type) = inst.result_type else {
            continue;
        };
        for incoming in inst.operands.chunks(2) {
            let [Operand::IdRef(value), Operand::IdRef(_label)] = incoming else {
                continue;
            };
            assert_eq!(
                result_types.get(value),
                Some(&result_type),
                "phi {:?} incoming value {value} has mismatched type\n{asm}",
                inst.result_id
            );
        }
    }
}

fn is_unsigned_int_vector(module: &Module, ty: Word, bits: u32, lanes: u32) -> bool {
    let Some(elem) = module.types_global_values.iter().find_map(|inst| {
        if inst.class.opcode == Op::TypeVector
            && inst.result_id == Some(ty)
            && inst.operands.get(1) == Some(&Operand::LiteralBit32(lanes))
        {
            if let Some(Operand::IdRef(elem)) = inst.operands.first() {
                return Some(*elem);
            }
        }
        None
    }) else {
        return false;
    };
    module.types_global_values.iter().any(|inst| {
        inst.class.opcode == Op::TypeInt
            && inst.result_id == Some(elem)
            && inst.operands.first() == Some(&Operand::LiteralBit32(bits))
            && inst.operands.get(1) == Some(&Operand::LiteralBit32(0))
    })
}

fn is_unsigned_int_scalar(module: &Module, ty: Word, bits: u32) -> bool {
    module.types_global_values.iter().any(|inst| {
        inst.class.opcode == Op::TypeInt
            && inst.result_id == Some(ty)
            && inst.operands.as_slice() == [Operand::LiteralBit32(bits), Operand::LiteralBit32(0)]
    })
}

fn is_float_vector(module: &Module, ty: Word, lanes: u32) -> bool {
    let Some(elem) = module.types_global_values.iter().find_map(|inst| {
        if inst.class.opcode == Op::TypeVector
            && inst.result_id == Some(ty)
            && inst.operands.get(1) == Some(&Operand::LiteralBit32(lanes))
        {
            if let Some(Operand::IdRef(elem)) = inst.operands.first() {
                return Some(*elem);
            }
        }
        None
    }) else {
        return false;
    };
    module.types_global_values.iter().any(|inst| {
        inst.class.opcode == Op::TypeFloat
            && inst.result_id == Some(elem)
            && inst.operands.first() == Some(&Operand::LiteralBit32(32))
    })
}

fn is_signed_i32_vector(module: &Module, ty: Word, lanes: u32) -> bool {
    let Some(elem) = module.types_global_values.iter().find_map(|inst| {
        if inst.class.opcode == Op::TypeVector
            && inst.result_id == Some(ty)
            && inst.operands.get(1) == Some(&Operand::LiteralBit32(lanes))
        {
            if let Some(Operand::IdRef(elem)) = inst.operands.first() {
                return Some(*elem);
            }
        }
        None
    }) else {
        return false;
    };
    module.types_global_values.iter().any(|inst| {
        inst.class.opcode == Op::TypeInt
            && inst.result_id == Some(elem)
            && inst.operands.first() == Some(&Operand::LiteralBit32(32))
            && inst.operands.get(1) == Some(&Operand::LiteralBit32(1))
    })
}
