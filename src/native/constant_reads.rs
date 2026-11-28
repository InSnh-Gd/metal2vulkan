//! Move only unconditionally accessible constant-buffer reads to their entry invocation.
//!
//! LLVM `readonly` alone does not make a guarded access safe. The entry parameter must also
//! promise `dereferenceable(n)`, and the complete constant-offset load must fit that span.
//! Moving the source read before interface construction gives direct and cached paths the same
//! dominating value without teaching derivative placement to speculate arbitrary storage loads.

use super::cfg::BodyBlock;
use super::ir::{LlFunction, LlModule, LlType, LlValue};
use super::tir::{TirInst, TirOpcode};
use std::collections::{HashMap, HashSet};

pub(super) fn hoist(parsed: &LlModule, function: &LlFunction, blocks: &mut [BodyBlock]) {
    // A helper's dereferenceable promise only holds when called, possibly behind a guard.
    if !parsed.entry_functions.contains(&function.name) || function.constant_read_spans.is_empty() {
        return;
    }
    let Some(entry) = blocks.first().and_then(|block| block.typed.as_ref()) else {
        return;
    };
    let entry_values = entry
        .insts
        .iter()
        .filter_map(|i| i.result.as_deref())
        .collect::<HashSet<_>>();
    let definitions = blocks
        .iter()
        .filter_map(|block| block.typed.as_ref())
        .flat_map(|block| &block.insts)
        .filter_map(|i| Some((i.result.as_deref()?, i)))
        .collect::<HashMap<_, _>>();
    let mut moved = HashSet::new();
    let mut prologue = Vec::new();
    for block in blocks
        .iter()
        .skip(1)
        .filter_map(|block| block.typed.as_ref())
    {
        for instruction in &block.insts {
            let Some(path) = read_path(parsed, function, &definitions, instruction) else {
                continue;
            };
            for dependency in path {
                let name = dependency
                    .result
                    .as_deref()
                    .expect("read path has SSA results");
                if !entry_values.contains(name) && moved.insert(name.to_string()) {
                    prologue.push(dependency.clone());
                }
            }
        }
    }
    if prologue.is_empty() {
        return;
    }
    for block in blocks.iter_mut().skip(1).filter_map(BodyBlock::typed_mut) {
        block
            .insts
            .retain(|i| i.result.as_ref().is_none_or(|name| !moved.contains(name)));
    }
    blocks[0]
        .typed_mut()
        .expect("entry checked above")
        .insts
        .extend(prologue);
}

fn read_path<'a>(
    parsed: &LlModule,
    function: &LlFunction,
    definitions: &HashMap<&str, &'a TirInst>,
    instruction: &'a TirInst,
) -> Option<Vec<&'a TirInst>> {
    let (path, root) = entry_read_path(parsed, function, definitions, instruction)?;
    let load = instruction.load().as_deref()?;
    let span = function.constant_read_spans.get(&root)?;
    let (bytes, natural_align) = parsed.native_memcpy_type_size_align(&load.result_ty)?;
    let mut offset = 0i128;
    for dependency in &path {
        if let Some(gep) = dependency.gep().as_deref() {
            offset =
                offset.checked_add(super::emit_tiers::constant_gep_byte_offset(parsed, gep)?)?;
            // An intermediate inbounds pointer can be poison even when the final offset fits.
            if offset < 0 || offset > i128::from(span.bytes) {
                return None;
            }
        }
    }
    let align = load.align.unwrap_or(natural_align);
    if offset < 0
        || offset.checked_add(i128::from(bytes))? > i128::from(span.bytes)
        || align == 0
        || span.align < align
        || offset % i128::from(align) != 0
    {
        return None;
    }
    Some(path)
}

/// A numeric read rooted in an entry buffer. This alone does not permit speculation:
/// callers must prove an accessible span or retain the original branch guard.
pub(super) fn entry_read_path<'a>(
    parsed: &LlModule,
    function: &LlFunction,
    definitions: &HashMap<&str, &'a TirInst>,
    instruction: &'a TirInst,
) -> Option<(Vec<&'a TirInst>, String)> {
    let load = instruction.load().as_deref()?;
    if load.ordered || !numeric_type(parsed, &load.result_ty) {
        return None;
    }
    let LlValue::Local(mut pointer) = load.ptr.value.clone() else {
        return None;
    };
    let mut path = vec![instruction];
    let mut visited = HashSet::new();
    while !function
        .params
        .iter()
        .any(|(name, ty)| name == &pointer && matches!(ty, LlType::Ptr(1 | 2)))
    {
        if !visited.insert(pointer.clone()) {
            return None;
        }
        let definition = *definitions.get(pointer.as_str())?;
        if let Some(gep) = definition.gep().as_deref() {
            let LlValue::Local(base) = &gep.base.value else {
                return None;
            };
            pointer = base.clone();
        } else if let Some((_, base)) = definition.identity_ptr_bitcast() {
            pointer = base.to_string();
        } else if definition.opcode == TirOpcode::Metal2VulkanInlineParameter {
            let argument = definition.operands.first()?.as_typed_value()?;
            if !matches!(argument.ty, LlType::Ptr(1 | 2)) {
                return None;
            }
            let LlValue::Local(base) = argument.value else {
                return None;
            };
            pointer = base;
        } else {
            return None;
        }
        path.push(definition);
    }
    path.reverse();
    Some((path, pointer))
}

pub(super) fn numeric_type(parsed: &LlModule, ty: &LlType) -> bool {
    match parsed.resolve_known_type(ty) {
        LlType::Int(_) | LlType::Float | LlType::Half | LlType::BFloat => true,
        LlType::Vector(element, _) => matches!(
            parsed.resolve_known_type(&element),
            LlType::Int(_) | LlType::Float | LlType::Half | LlType::BFloat
        ),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rewritten(parameter: &str, body: &str, entry: bool) -> Vec<BodyBlock> {
        let source = format!("define float @main({parameter} %buffer, i1 %condition, i64 %index) {{\nentry:\n br i1 %condition, label %arm, label %exit\narm:\n {body}\n br label %exit\nexit:\n ret float 0.0\n}}\n");
        let mut parsed = LlModule::parse(&source).unwrap();
        if entry {
            parsed.entry_functions.insert("main".into());
        }
        let function = &parsed.functions[0];
        let mut blocks = function.blocks.clone();
        hoist(&parsed, function, &mut blocks);
        blocks
    }

    fn names(block: &BodyBlock) -> Vec<&str> {
        block
            .typed
            .as_ref()
            .unwrap()
            .insts
            .iter()
            .filter_map(|i| i.result.as_deref())
            .collect()
    }

    #[test]
    fn bounded_aligned_read_moves_with_shared_pointer_path_once() {
        let blocks = rewritten(
            "ptr addrspace(2) readonly align 16 dereferenceable(32)",
            "%base = getelementptr i8, ptr addrspace(2) %buffer, i64 16\n \
             %p = getelementptr i8, ptr addrspace(2) %base, i64 12\n \
             %first = load float, ptr addrspace(2) %p, align 4\n \
             %second = load float, ptr addrspace(2) %p, align 4",
            true,
        );
        assert_eq!(names(&blocks[0]), ["%base", "%p", "%first", "%second"]);
        assert!(names(&blocks[1]).is_empty());
    }

    #[test]
    fn guards_are_preserved_without_an_unconditional_span_and_alignment() {
        for parameter in [
            "ptr addrspace(2) readonly align 4",
            "ptr addrspace(2) readonly nonnull align 4",
            "ptr addrspace(2) readonly align 4 dereferenceable_or_null(32)",
            "ptr addrspace(2) readonly align 4 dereferenceable(31)",
            "ptr addrspace(2) readonly align 1 dereferenceable(32)",
            "ptr addrspace(2) align 4 dereferenceable(32)",
            "ptr addrspace(1) readonly align 4 dereferenceable(32)",
        ] {
            let blocks = rewritten(parameter, "%p = getelementptr i8, ptr addrspace(2) %buffer, i64 28\n %value = load float, ptr addrspace(2) %p, align 4", true);
            assert!(names(&blocks[0]).is_empty(), "{parameter}");
            assert_eq!(names(&blocks[1]), ["%p", "%value"], "{parameter}");
        }
    }

    #[test]
    fn negative_overflow_dynamic_misaligned_and_ordered_reads_stay_guarded() {
        for (offset, load) in [
            ("-4", "float"),
            ("29", "float"),
            ("%index", "float"),
            ("9223372036854775807", "float"),
            ("28", "volatile float"),
            ("28", "atomic float"),
        ] {
            let body = format!("%p = getelementptr i8, ptr addrspace(2) %buffer, i64 {offset}\n %value = load {load}, ptr addrspace(2) %p, align 4");
            let blocks = rewritten(
                "ptr addrspace(2) readonly align 4 dereferenceable(32)",
                &body,
                true,
            );
            assert!(names(&blocks[0]).is_empty(), "{offset} {load}");
            assert_eq!(names(&blocks[1]), ["%p", "%value"]);
        }
    }

    #[test]
    fn an_inbounds_path_cannot_leave_the_promised_object_and_reenter_it() {
        for (first, second) in [(-4, 4), (40, -40)] {
            let body = format!("%outside = getelementptr inbounds i8, ptr addrspace(2) %buffer, i64 {first}\n %p = getelementptr i8, ptr addrspace(2) %outside, i64 {second}\n %value = load float, ptr addrspace(2) %p, align 4");
            let blocks = rewritten(
                "ptr addrspace(2) readonly align 4 dereferenceable(32)",
                &body,
                true,
            );
            assert!(names(&blocks[0]).is_empty(), "{first} {second}");
            assert_eq!(names(&blocks[1]), ["%outside", "%p", "%value"]);
        }
    }

    #[test]
    fn helper_attribute_never_establishes_an_entry_promise() {
        let blocks = rewritten(
            "ptr addrspace(2) readonly align 4 dereferenceable(32)",
            "%value = load float, ptr addrspace(2) %buffer, align 4",
            false,
        );
        assert!(names(&blocks[0]).is_empty());
        assert_eq!(names(&blocks[1]), ["%value"]);
    }
}
