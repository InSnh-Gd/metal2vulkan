use crate::spirv_module::{load_bytes, Operand};
use spirv::Op;
use std::collections::HashMap;

trait RegistryId {
    fn registry_id(&self) -> u32;
}
impl RegistryId for Operand {
    fn registry_id(&self) -> u32 {
        match self {
            Self::IdRef(id) => *id,
            _ => panic!("expected an id: {self:?}"),
        }
    }
}

// Interpret the generated registry helper so boundary tests exercise its actual SPIR-V branches.
fn execute_guard(bytes: &[u8], table: &[u64], arguments: [u64; 3]) -> bool {
    let module = load_bytes(bytes).unwrap();
    let call = module
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.instructions)
        .find(|instruction| instruction.class.opcode == Op::FunctionCall)
        .unwrap();
    let function_id = call.operands[0].registry_id();
    let function = module
        .functions
        .iter()
        .find(|function| function.def.as_ref().unwrap().result_id == Some(function_id))
        .unwrap();
    let mut values = HashMap::new();
    for instruction in &module.types_global_values {
        let value = match instruction.class.opcode {
            Op::Constant => match instruction.operands[0] {
                Operand::LiteralBit32(value) => u64::from(value),
                Operand::LiteralBit64(value) => value,
                _ => panic!("unexpected constant {instruction:?}"),
            },
            Op::ConstantTrue => 1,
            Op::ConstantFalse => 0,
            _ => continue,
        };
        values.insert(instruction.result_id.unwrap(), value);
    }
    for (parameter, value) in function.parameters.iter().zip(arguments) {
        values.insert(parameter.result_id.unwrap(), value);
    }
    let mut current = function.blocks[0]
        .label
        .as_ref()
        .unwrap()
        .result_id
        .unwrap();
    let mut previous = 0;
    for _ in 0..4096 {
        let block = function
            .blocks
            .iter()
            .find(|block| block.label.as_ref().unwrap().result_id == Some(current))
            .unwrap();
        for instruction in &block.instructions {
            let id = |index: usize| instruction.operands[index].registry_id();
            let read = |index: usize| values[&id(index)];
            let value = match instruction.class.opcode {
                Op::ArrayLength => table.len() as u64,
                Op::AccessChain => read(2),
                Op::Load => table[read(0) as usize],
                Op::Bitcast | Op::CopyObject | Op::UConvert => read(0),
                Op::CompositeExtract => match instruction.operands[1] {
                    Operand::LiteralBit32(component) => (read(0) >> (32 * component)) & 0xffff_ffff,
                    _ => panic!("unexpected registry vector extraction"),
                },
                Op::CompositeConstruct => (read(0) & 0xffff_ffff) | (read(1) << 32),
                Op::IAdd => read(0).wrapping_add(read(1)),
                Op::ISub => read(0).wrapping_sub(read(1)),
                Op::IMul => read(0).wrapping_mul(read(1)),
                Op::UDiv => read(0) / read(1),
                Op::IEqual => u64::from(read(0) == read(1)),
                Op::INotEqual => u64::from(read(0) != read(1)),
                Op::UGreaterThanEqual => u64::from(read(0) >= read(1)),
                Op::ULessThanEqual => u64::from(read(0) <= read(1)),
                Op::ULessThan => u64::from(read(0) < read(1)),
                Op::BitwiseAnd => read(0) & read(1),
                Op::ShiftRightLogical => read(0) >> read(1),
                Op::ShiftLeftLogical => read(0) << read(1),
                Op::BitwiseOr => read(0) | read(1),
                Op::LogicalAnd => u64::from(read(0) != 0 && read(1) != 0),
                Op::LogicalOr => u64::from(read(0) != 0 || read(1) != 0),
                Op::LogicalNot => u64::from(read(0) == 0),
                Op::Select => {
                    if read(0) != 0 {
                        read(1)
                    } else {
                        read(2)
                    }
                }
                Op::Phi => {
                    let pair = instruction
                        .operands
                        .chunks_exact(2)
                        .find(|pair| pair[1].registry_id() == previous)
                        .unwrap();
                    values[&pair[0].registry_id()]
                }
                Op::SelectionMerge | Op::LoopMerge => continue,
                Op::Branch | Op::BranchConditional => {
                    let target = if instruction.class.opcode == Op::Branch {
                        id(0)
                    } else if read(0) != 0 {
                        id(1)
                    } else {
                        id(2)
                    };
                    previous = current;
                    current = target;
                    break;
                }
                Op::ReturnValue => return read(0) != 0,
                _ => panic!("unmodeled registry instruction {instruction:?}"),
            };
            if let Some(result) = instruction.result_id {
                values.insert(result, value);
            }
        }
    }
    panic!("registry failed to terminate within the test's row bound");
}

#[test]
fn emitted_registry_checks_complete_ranges_permissions_and_malformed_headers() {
    let source = r#"
define void @consume(ptr addrspace(2) %args, ptr addrspace(1) %out) {
entry:
  %child = load ptr addrspace(1), ptr addrspace(2) %args, align 8
  %value = load i32, ptr addrspace(1) %child, align 4
  store i32 %value, ptr addrspace(1) %out, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @consume, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"uint*"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint"}
"#;
    let bytes = crate::translate_sanitized_native(
        source,
        crate::passes::Stage::Kernel,
        &std::env::temp_dir(),
    )
    .unwrap();
    let base = 0x18_0000_0000;
    let mut table = vec![0; 100 + 257 * 3];
    let extent = (table.len() * 8) as u64;
    table[96..100].copy_from_slice(&[257, 24, extent, 0]);
    let last = 100 + 256 * 3;
    table[last..].copy_from_slice(&[base, 64, 1]);
    for (address, size, access, expected) in [
        (base, 4, 1, true),
        (base + 60, 4, 1, true),
        (base + 61, 4, 1, false),
        (base - 1, 4, 1, false),
        (base, 65, 1, false),
        (base, 4, 2, false),
        (base, 4, 3, false),
        (base & 0xffff_ffff, 4, 1, false),
        (0, 4, 1, false),
        (u64::MAX - 1, 4, 1, false),
    ] {
        assert_eq!(
            execute_guard(&bytes, &table, [address, size, access]),
            expected,
            "address={address:x} size={size} access={access}"
        );
    }
    table[last + 2] = 3;
    assert!(execute_guard(&bytes, &table, [base, 64, 3]));
    table[last] = u64::MAX - 1;
    assert!(!execute_guard(&bytes, &table, [u64::MAX - 1, 4, 1]));
    table[last] = base;
    for (word, malformed) in [(96, u64::MAX), (96, 258), (97, 16), (98, 800), (99, 1)] {
        let valid = table[word];
        table[word] = malformed;
        assert!(
            !execute_guard(&bytes, &table, [base, 4, 1]),
            "header word {word}"
        );
        table[word] = valid;
    }
    assert!(!execute_guard(&bytes, &table[..99], [base, 4, 1]));
}

#[test]
fn dominated_duplicate_bda_guards_coalesce_to_single_registry_call() {
    let source = r#"
define void @coalesce(ptr addrspace(2) %args, ptr addrspace(1) %out) {
entry:
  %child = load ptr addrspace(1), ptr addrspace(2) %args, align 8
  %v0 = load i32, ptr addrspace(1) %child, align 4
  %v1 = load i32, ptr addrspace(1) %child, align 4
  %sum = add i32 %v0, %v1
  store i32 %sum, ptr addrspace(1) %out, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @coalesce, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"uint*"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint"}
"#;
    let bytes = crate::translate_sanitized_native(
        source,
        crate::passes::Stage::Kernel,
        &std::env::temp_dir(),
    )
    .unwrap();
    let module = load_bytes(&bytes).unwrap();
    let call_count = module
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|inst| inst.class.opcode == Op::FunctionCall)
        .count();
    assert_eq!(
        call_count, 1,
        "two identical dominated BDA loads must share a single registry guard call"
    );
}

#[test]
fn offset_plus_dynamic_guard_does_not_subsume_zero_offset_dynamic_guard() {
    // Regression test: when `(base + 16) + dyn_idx * 32` is guarded BEFORE `base + dyn_idx * 32`,
    // both share the synthetic `base + dyn_idx * 32` root with distinct offsets (+16 vs +0) and
    // must NOT alias or coalesce.
    let source = r#"
%struct.Item = type { i32, i32, i32, i32, i32, i32, i32, i32 }
define void @order_check(ptr addrspace(2) %args, ptr addrspace(1) %out, i32 %tid) {
entry:
  %child = load ptr addrspace(1), ptr addrspace(2) %args, align 8
  %idx = zext i32 %tid to i64
  %p16 = getelementptr inbounds %struct.Item, ptr addrspace(1) %child, i64 %idx, i32 4
  %v16 = load i32, ptr addrspace(1) %p16, align 4
  %p0 = getelementptr inbounds %struct.Item, ptr addrspace(1) %child, i64 %idx, i32 0
  %v0 = load i32, ptr addrspace(1) %p0, align 4
  %sum = add i32 %v16, %v0
  store i32 %sum, ptr addrspace(1) %out, align 4
  ret void
}
!air.kernel = !{!0}
!0 = !{ptr @order_check, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"Item*"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint"}
"#;
    let bytes = crate::translate_sanitized_native(
        source,
        crate::passes::Stage::Kernel,
        &std::env::temp_dir(),
    )
    .unwrap();
    let module = load_bytes(&bytes).unwrap();
    let call_count = module
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|inst| inst.class.opcode == Op::FunctionCall)
        .count();
    assert_eq!(
        call_count, 2,
        "guard at (base + 16) + dyn must NOT subsume guard at base + dyn"
    );
}

#[test]
fn high_guard_count_uses_loop_free_header_validator_and_rejects_malformed_headers() {
    use std::fmt::Write as _;
    let mut body = String::from(
        "define void @many_bda(ptr addrspace(2) %args, ptr addrspace(1) %out) {\nentry:\n  %child = load ptr addrspace(1), ptr addrspace(2) %args, align 8\n",
    );
    let mut prev = String::from("0");
    let count = super::super::buffer_addresses::REGISTRY_LOOP_GUARD_LIMIT + 8;
    for i in 0..count {
        let _ = writeln!(
            body,
            "  %p{i} = getelementptr inbounds i32, ptr addrspace(1) %child, i64 {i}\n  %v{i} = load i32, ptr addrspace(1) %p{i}, align 4\n  %s{i} = add i32 {prev}, %v{i}"
        );
        prev = format!("%s{i}");
    }
    let _ = writeln!(
        body,
        "  store i32 {prev}, ptr addrspace(1) %out, align 4\n  ret void\n}}\n\
!air.kernel = !{{!0}}\n\
!0 = !{{ptr @many_bda, !1, !2}}\n\
!1 = !{{}}\n\
!2 = !{{!3, !4}}\n\
!3 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 3, i32 1, !\"air.read\", !\"air.address_space\", i32 2, !\"air.arg_type_name\", !\"uint*\"}}\n\
!4 = !{{i32 1, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.write\", !\"air.address_space\", i32 1, !\"air.arg_type_name\", !\"uint\"}}"
    );
    let bytes = crate::translate_sanitized_native(
        &body,
        crate::passes::Stage::Kernel,
        &std::env::temp_dir(),
    )
    .unwrap();
    let module = load_bytes(&bytes).unwrap();
    let calls: Vec<_> = module
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|inst| inst.class.opcode == Op::FunctionCall)
        .collect();
    assert_eq!(
        calls.len(),
        1,
        "high-guard shader must emit exactly one entry-block header-validation call"
    );
    let helper_id = calls[0].operands[0].registry_id();
    let helper = module
        .functions
        .iter()
        .find(|f| f.def.as_ref().unwrap().result_id == Some(helper_id))
        .unwrap();
    assert!(
        helper.parameters.is_empty(),
        "loop-free header validator takes 0 parameters"
    );
    assert!(
        helper
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .all(|inst| inst.class.opcode != Op::LoopMerge),
        "loop-free header validator must contain zero loops"
    );

    // Execute the emitted 0-arg header validator via the SPIR-V interpreter.
    let mut table = vec![0u64; 100 + 4 * 3];
    let extent = (table.len() * 8) as u64;
    table[96..100].copy_from_slice(&[4, 24, extent, 0]);
    assert!(execute_guard(&bytes, &table, [0, 0, 0]));
    // Empty count (0) and malformed header fields must fail closed.
    for (word, bad) in [(96, 0), (96, 5), (97, 16), (98, 800), (99, 1)] {
        let saved = table[word];
        table[word] = bad;
        assert!(
            !execute_guard(&bytes, &table, [0, 0, 0]),
            "malformed header word {word}={bad} must be rejected"
        );
        table[word] = saved;
    }
    assert!(!execute_guard(&bytes, &table[..99], [0, 0, 0]));
}
