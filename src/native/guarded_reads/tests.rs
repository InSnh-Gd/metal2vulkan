use super::*;
use crate::native::ir::LlType;

fn sample(value: &str) -> String {
    format!("%sample = call float @air.sample_texture_2d.f32(ptr addrspace(1) %image, ptr addrspace(2) %sampler, float {value})")
}

fn source(prefix: &str, load: &str) -> String {
    format!("define float @main(ptr addrspace(2) %buffer, ptr addrspace(1) %output, ptr addrspace(1) %image, ptr addrspace(2) %sampler, i1 %condition, i64 %index) {{\nentry:\n br i1 %condition, label %arm, label %exit\narm:\n {prefix}\n %p = getelementptr i8, ptr addrspace(2) %buffer, i64 8\n %value = load {load}, ptr addrspace(2) %p, align 4\n {}\n br label %exit\nexit:\n %result = phi float [ %sample, %arm ], [ 0.0, %entry ]\n ret float %result\n}}\n", sample("%value"))
}

fn rewritten(source: &str) -> Vec<BodyBlock> {
    let parsed = LlModule::parse_with_stage_meta(source, None, Some("main")).unwrap();
    let function = &parsed.functions[0];
    let mut blocks = function.blocks.clone();
    reconverge(&parsed, function, &mut blocks);
    blocks
}

fn named<'a>(blocks: &'a [BodyBlock], name: &str) -> &'a TirBlock {
    blocks
        .iter()
        .find(|b| b.name == name)
        .unwrap()
        .typed
        .as_ref()
        .unwrap()
}

#[test]
fn guarded_read_retains_true_predicate_and_reconverges_before_original_selection() {
    let source = source("", "float");
    let blocks = rewritten(&source);
    assert_eq!(blocks.len(), 5);
    let entry = &blocks[0];
    assert!(!entry
        .typed
        .as_ref()
        .unwrap()
        .insts
        .iter()
        .any(|i| i.load().is_some()));
    let TirTerminator::BrCond { cond, t, f } = &entry.typed.as_ref().unwrap().terminator else {
        panic!()
    };
    assert_eq!(cond, "%condition");
    let guard = named(&blocks, t);
    assert_eq!(guard.insts.iter().filter(|i| i.load().is_some()).count(), 1);
    let merge = named(&blocks, f);
    assert_eq!(guard.terminator, TirTerminator::Br(f.clone()));
    assert_eq!(
        merge.terminator,
        TirTerminator::BrCond {
            cond: cond.clone(),
            t: "%arm".into(),
            f: "%exit".into()
        }
    );
    let phi = merge
        .insts
        .iter()
        .find(|i| i.result.as_deref() == Some("%value"))
        .unwrap();
    let Some((ty, incoming)) = phi.phi_incoming() else {
        panic!()
    };
    assert_eq!(*ty, LlType::Float);
    assert_eq!(incoming[1], (LlValue::Zero, entry.name.clone()));
    assert!(!named(&blocks, "%arm")
        .insts
        .iter()
        .any(|i| i.load().is_some()));
    assert!(named(&blocks, "%arm")
        .insts
        .iter()
        .any(|i| i.call().is_some()));
    assert!(named(&blocks, "%exit").insts[0]
        .phi_incoming()
        .as_ref()
        .unwrap()
        .1
        .iter()
        .any(|(_, pred)| pred == f));
    let parsed = LlModule::parse_with_stage_meta(&source, None, Some("main")).unwrap();
    let mut repeated = blocks.clone();
    reconverge(&parsed, &parsed.functions[0], &mut repeated);
    assert_eq!(
        repeated.iter().map(BodyBlock::lines).collect::<Vec<_>>(),
        blocks.iter().map(BodyBlock::lines).collect::<Vec<_>>()
    );
}

#[test]
fn side_effects_and_ordered_reads_remain_in_the_source_arm() {
    for (prefix, load) in [
        ("store volatile i32 7, ptr addrspace(1) %output", "float"),
        (
            "store atomic i32 7, ptr addrspace(1) %output seq_cst",
            "float",
        ),
        ("call void @side_effect()", "float"),
        ("fence seq_cst", "float"),
        ("", "volatile float"),
        ("", "atomic float"),
    ] {
        let blocks = rewritten(&source(prefix, load));
        assert_eq!(blocks.len(), 3, "{prefix} {load}");
        assert!(named(&blocks, "%arm")
            .insts
            .iter()
            .any(|i| i.opcode == TirOpcode::Load));
    }
}

#[test]
fn ordinary_store_and_all_preceding_reads_keep_their_order_and_execute_once() {
    let text = source(
        "%before = load i32, ptr addrspace(2) %buffer, align 4\n \
         store i32 %before, ptr addrspace(1) %output, align 4",
        "float",
    )
    .replace(
        " br label %exit\nexit:",
        " store i32 %before, ptr addrspace(1) %output, align 4\n br label %exit\nexit:",
    );
    let blocks = rewritten(&text);
    assert_eq!(blocks.len(), 5);
    let TirTerminator::BrCond { t, f, .. } = &blocks[0].typed.as_ref().unwrap().terminator else {
        panic!()
    };
    let guard = named(&blocks, t);
    assert_eq!(
        guard
            .insts
            .iter()
            .map(|i| i.opcode.clone())
            .collect::<Vec<_>>(),
        [
            TirOpcode::Load,
            TirOpcode::Store,
            TirOpcode::GetElementPtr,
            TirOpcode::Load
        ]
    );
    let merge = named(&blocks, f);
    assert_eq!(merge.insts.len(), 2);
    assert!(merge
        .insts
        .iter()
        .any(|i| i.result.as_deref() == Some("%before")));
    let arm = named(&blocks, "%arm");
    assert!(!arm.insts.iter().any(|i| i.load().is_some()));
    assert_eq!(arm.insts.iter().filter(|i| i.store().is_some()).count(), 1);
    assert_eq!(
        blocks
            .iter()
            .flat_map(|b| &b.typed.as_ref().unwrap().insts)
            .filter(|i| i.store().is_some())
            .count(),
        2
    );
    let parsed = LlModule::parse_with_stage_meta(&text, None, Some("main")).unwrap();
    let mut repeated = blocks.clone();
    reconverge(&parsed, &parsed.functions[0], &mut repeated);
    assert_eq!(
        repeated.iter().map(BodyBlock::lines).collect::<Vec<_>>(),
        blocks.iter().map(BodyBlock::lines).collect::<Vec<_>>()
    );
}

#[test]
fn store_prefix_cannot_reorder_opaque_or_ordered_preceding_reads() {
    for prefix in [
        "%opaque = load ptr addrspace(1), ptr addrspace(2) %buffer, align 8\n store i32 7, ptr addrspace(1) %output",
        "%old = load volatile i32, ptr addrspace(2) %buffer, align 4\n store i32 7, ptr addrspace(1) %output",
        "store ptr addrspace(2) %sampler, ptr addrspace(1) %output",
    ] {
        assert_eq!(rewritten(&source(prefix, "float")).len(), 3, "{prefix}");
    }
}

#[test]
fn numeric_air_conversion_keeps_the_original_store_guard_and_order() {
    let text = source(
        "%converted = call i32 @air.convert.u.i32.f.f32(float 0.25)\n \
         store i32 %converted, ptr addrspace(1) %output, align 4",
        "float",
    );
    let blocks = rewritten(&text);
    assert_eq!(blocks.len(), 5);
    let TirTerminator::BrCond { t, .. } = &blocks[0].typed.as_ref().unwrap().terminator else {
        panic!()
    };
    assert_eq!(
        named(&blocks, t)
            .insts
            .iter()
            .map(|i| i.opcode.clone())
            .collect::<Vec<_>>(),
        [
            TirOpcode::Call,
            TirOpcode::Store,
            TirOpcode::GetElementPtr,
            TirOpcode::Load
        ]
    );
    assert!(!named(&blocks, "%arm")
        .insts
        .iter()
        .any(|i| i.store().is_some()));
}

#[test]
fn dynamic_addresses_keep_local_integer_dependencies_inside_the_original_guard() {
    let text = source(
        "%step = mul i64 %index, 4\n %offset = add i64 %step, 8",
        "float",
    )
    .replace("%buffer, i64 8", "%buffer, i64 %offset");
    let blocks = rewritten(&text);
    assert_eq!(blocks.len(), 5);
    let TirTerminator::BrCond { t, .. } = &blocks[0].typed.as_ref().unwrap().terminator else {
        panic!()
    };
    let guard = named(&blocks, t);
    assert_eq!(
        guard
            .insts
            .iter()
            .map(|i| i.opcode.clone())
            .collect::<Vec<_>>(),
        [
            TirOpcode::Mul,
            TirOpcode::Add,
            TirOpcode::GetElementPtr,
            TirOpcode::Load
        ]
    );
    let defs = guard
        .insts
        .iter()
        .filter_map(|i| i.result.as_deref())
        .collect::<HashSet<_>>();
    for instruction in &guard.insts {
        instruction.visit_uses(|name| {
            assert!(
                defs.contains(name) || name == "%index" || name == "%buffer",
                "{name}"
            )
        });
    }
}

#[test]
fn linear_coordinate_region_preserves_cross_block_memory_order_and_source_edges() {
    let text = source(
        "%before = load i32, ptr addrspace(2) %buffer, align 4\n \
         store i32 %before, ptr addrspace(1) %output, align 4\n \
         br label %read\nread:\n %offset = add i64 %index, 8\n \
         br label %sample_block\nsample_block:",
        "float",
    )
    .replace("%buffer, i64 8", "%buffer, i64 %offset")
    .replace("[ %sample, %arm ]", "[ %sample, %sample_block ]");
    let blocks = rewritten(&text);
    assert_eq!(blocks.len(), 7);
    let TirTerminator::BrCond { t, f, .. } = &named(&blocks, "%entry").terminator else {
        panic!()
    };
    let guard = named(&blocks, t);
    assert_eq!(
        guard
            .insts
            .iter()
            .map(|i| i.opcode.clone())
            .collect::<Vec<_>>(),
        [
            TirOpcode::Load,
            TirOpcode::Store,
            TirOpcode::Add,
            TirOpcode::GetElementPtr,
            TirOpcode::Load
        ]
    );
    assert_eq!(named(&blocks, f).insts.len(), 2);
    assert_eq!(
        named(&blocks, "%arm").terminator,
        TirTerminator::Br("%read".into())
    );
    assert_eq!(
        named(&blocks, "%read").terminator,
        TirTerminator::Br("%sample_block".into())
    );
    for name in ["%arm", "%read", "%sample_block"] {
        assert!(!named(&blocks, name)
            .insts
            .iter()
            .any(|i| i.load().is_some() || i.store().is_some()));
    }
    assert!(named(&blocks, "%exit").insts[0]
        .phi_incoming()
        .as_ref()
        .unwrap()
        .1
        .iter()
        .any(|(_, pred)| pred == "%sample_block"));
    let parsed = LlModule::parse_with_stage_meta(&text, None, Some("main")).unwrap();
    let mut repeated = blocks.clone();
    reconverge(&parsed, &parsed.functions[0], &mut repeated);
    assert_eq!(
        repeated.iter().map(BodyBlock::lines).collect::<Vec<_>>(),
        blocks.iter().map(BodyBlock::lines).collect::<Vec<_>>()
    );
}

#[test]
fn linear_regions_stop_at_joins_conditionals_cycles_and_ordered_prefixes() {
    let original = source("", "float");
    for prefix in [
        "call void @side_effect()",
        "fence seq_cst",
        "store volatile i32 7, ptr addrspace(1) %output",
    ] {
        let text = source(prefix, "float")
            .replace(" %p =", " br label %read\nread:\n %p =")
            .replace("[ %sample, %arm ]", "[ %sample, %read ]");
        assert_eq!(rewritten(&text).len(), 4, "{prefix}");
    }
    let conditional = original
        .replace(
            "arm:\n",
            "arm:\n br i1 %condition, label %read, label %exit\nread:\n",
        )
        .replace(
            "[ %sample, %arm ], [ 0.0, %entry ]",
            "[ %sample, %read ], [ 0.0, %entry ], [ 0.0, %arm ]",
        );
    let blocks = rewritten(&conditional);
    // The nested condition may plan its own read, but the outer selection must not do so.
    assert_eq!(
        named(&blocks, "%entry").terminator,
        TirTerminator::BrCond {
            cond: "%condition".into(),
            t: "%arm".into(),
            f: "%exit".into()
        }
    );
    let joined = original
        .replace("label %arm, label %exit", "label %arm, label %other")
        .replace(
            "arm:\n",
            "other:\n br label %read\narm:\n br label %read\nread:\n",
        )
        .replace("[ %sample, %arm ], [ 0.0, %entry ]", "[ %sample, %read ]");
    assert_eq!(rewritten(&joined).len(), 5);
    let cycle = original
        .replace(
            "arm:\n",
            "arm:\n br label %cycle\ncycle:\n br label %arm\nunreachable_sample:\n",
        )
        .replace("[ %sample, %arm ]", "[ %sample, %unreachable_sample ]");
    assert_eq!(rewritten(&cycle).len(), 5);
}

#[test]
fn single_predecessor_address_identities_are_resolved_before_region_planning() {
    let text = source("", "float")
        .replace("arm:\n", "arm:\n %offset = add i64 %index, 8\n br label %read\nread:\n %forward = phi i64 [ %offset, %arm ]\n %base = phi ptr addrspace(2) [ %buffer, %arm ]\n")
        .replace("%buffer, i64 8", "%base, i64 %forward")
        .replace("[ %sample, %arm ]", "[ %sample, %read ]");
    let blocks = rewritten(&text);
    assert_eq!(blocks.len(), 6);
    let TirTerminator::BrCond { t, .. } = &named(&blocks, "%entry").terminator else {
        panic!()
    };
    assert_eq!(
        named(&blocks, t)
            .insts
            .iter()
            .filter(|i| i.load().is_some())
            .count(),
        1
    );
    assert!(!blocks
        .iter()
        .flat_map(|b| &b.typed.as_ref().unwrap().insts)
        .any(|i| matches!(i.result.as_deref(), Some("%base" | "%forward"))));
}

#[test]
fn loaded_runtime_indices_move_with_the_read_but_unproven_address_roots_do_not() {
    let text = source(
        "%index_ptr = getelementptr i8, ptr addrspace(2) %buffer, i64 0\n \
         %loaded_index = load i64, ptr addrspace(2) %index_ptr, align 8\n \
         %offset = shl i64 %loaded_index, 2",
        "float",
    )
    .replace("%buffer, i64 8", "%buffer, i64 %offset");
    let blocks = rewritten(&text);
    assert_eq!(blocks.len(), 5);
    let TirTerminator::BrCond { t, f, .. } = &blocks[0].typed.as_ref().unwrap().terminator else {
        panic!()
    };
    assert_eq!(
        named(&blocks, t)
            .insts
            .iter()
            .filter(|i| i.load().is_some())
            .count(),
        2
    );
    assert_eq!(named(&blocks, f).insts.len(), 2);
    assert!(!named(&blocks, "%arm")
        .insts
        .iter()
        .any(|i| i.load().is_some()));
    for prefix in [
        "%raw = ptrtoint ptr addrspace(2) %buffer to i64\n %p = inttoptr i64 %raw to ptr addrspace(2)",
        "%p = load ptr addrspace(2), ptr addrspace(2) %buffer, align 8",
    ] {
        let text = source("", "float").replace(
            "%p = getelementptr i8, ptr addrspace(2) %buffer, i64 8", prefix);
        assert_eq!(rewritten(&text).len(), 3, "{prefix}");
    }
}

#[test]
fn unrelated_numeric_loads_do_not_create_a_coordinate_phase() {
    let source = source("", "float").replace(&sample("%value"), &sample("0.25"));
    assert_eq!(rewritten(&source).len(), 3);
}

#[test]
fn duplicate_predecessors_cannot_be_replaced_by_a_single_branch_guard() {
    let source = source("", "float")
        .replace("label %arm, label %exit", "label %arm, label %other")
        .replace("arm:\n", "other:\n br label %arm\narm:\n");
    assert_eq!(rewritten(&source).len(), 4);
}

#[test]
fn generated_names_never_capture_existing_parameter_names() {
    let source = source("", "float").replace("%index", "%metal2vulkan.guarded.read.0");
    let blocks = rewritten(&source);
    assert!(!blocks
        .iter()
        .any(|b| b.name == "%metal2vulkan.guarded.read.0"));
}

#[test]
fn false_and_two_sided_guards_preserve_selected_values() {
    let false_arm =
        source("", "float").replace("label %arm, label %exit", "label %exit, label %arm");
    let blocks = rewritten(&false_arm);
    let TirTerminator::BrCond { t, f, .. } = &blocks[0].typed.as_ref().unwrap().terminator else {
        panic!()
    };
    assert_eq!(
        named(&blocks, f)
            .insts
            .iter()
            .filter(|i| i.load().is_some())
            .count(),
        1
    );
    assert_eq!(named(&blocks, f).terminator, TirTerminator::Br(t.clone()));
    let mut both =
        source("", "float").replace("label %arm, label %exit", "label %arm, label %other");
    both = both.replace("exit:\n", &format!("other:\n %other_p = getelementptr i8, ptr addrspace(2) %buffer, i64 12\n %other_value = load float, ptr addrspace(2) %other_p, align 4\n {}\n br label %exit\nexit:\n", sample("%other_value").replace("%sample", "%other_sample")))
        .replace("[ 0.0, %entry ]", "[ %other_sample, %other ]");
    let blocks = rewritten(&both);
    assert_eq!(blocks.len(), 7);
    let TirTerminator::BrCond { t, f, .. } = &blocks[0].typed.as_ref().unwrap().terminator else {
        panic!()
    };
    for guard in [t, f] {
        assert_eq!(
            named(&blocks, guard)
                .insts
                .iter()
                .filter(|i| i.load().is_some())
                .count(),
            1
        );
    }
    let TirTerminator::Br(merge) = &named(&blocks, t).terminator else {
        panic!()
    };
    assert_eq!(named(&blocks, merge).insts.len(), 2);
    for phi in &named(&blocks, merge).insts {
        let (_, incoming) = phi.phi_incoming().as_ref().unwrap();
        assert!(incoming.iter().any(|(v, _)| v == &LlValue::Zero));
        assert_eq!(
            incoming.iter().map(|(_, p)| p).collect::<HashSet<_>>(),
            HashSet::from([t, f])
        );
    }
}
