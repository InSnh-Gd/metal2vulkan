//! Reconverge guarded coordinate reads without speculating their memory accesses.
//!
//! Memory prefixes keep their source condition and order, then reads supply zero on inactive
//! paths at a new merge. Derivatives can use the dominating value after reconvergence while
//! descriptor selection and sampling keep their original execution sites.

use super::cfg::{BlockRole, BodyBlock};
use super::ir::{LlFunction, LlModule, LlValue};
use super::tir::{TirBlock, TirInst, TirOpcode, TirTerminator};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[cfg(test)]
mod tests;

struct Arm {
    reads: Vec<TirInst>,
    dependencies: Vec<TirInst>,
    removed: Vec<(usize, usize)>,
}

pub(super) fn reconverge(parsed: &LlModule, function: &LlFunction, blocks: &mut Vec<BodyBlock>) {
    if !parsed.entry_functions.contains(&function.name) {
        return;
    }
    // Identity phis are already values; resolve them before tracing guarded address/read paths.
    super::tir::canonicalize_single_predecessor_phis(blocks);
    let positions = blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.name.clone(), i))
        .collect::<HashMap<_, _>>();
    let definitions = blocks
        .iter()
        .filter_map(|b| b.typed.as_ref())
        .flat_map(|b| &b.insts)
        .filter_map(|i| Some((i.result.as_deref()?, i)))
        .collect::<HashMap<_, _>>();
    let mut predecessors = HashMap::<&str, Vec<usize>>::new();
    for (index, block) in blocks.iter().enumerate() {
        if let Some(typed) = &block.typed {
            for successor in typed.terminator.successors() {
                predecessors.entry(successor).or_default().push(index);
            }
        }
    }
    let plans = blocks
        .iter()
        .enumerate()
        .filter_map(|(header, block)| {
            let TirTerminator::BrCond { t, f, .. } = &block.typed.as_ref()?.terminator else {
                return None;
            };
            if t == f {
                return None;
            }
            let arms = [t, f].map(|name| {
                let index = *positions.get(name)?;
                if index == header || predecessors.get(name.as_str())?.as_slice() != [header] {
                    return None;
                }
                plan_arm(
                    parsed,
                    function,
                    &linear_arm(header, index, blocks, &positions, &predecessors),
                    &definitions,
                )
            });
            arms.iter().any(Option::is_some).then_some((header, arms))
        })
        .collect::<Vec<_>>();
    if plans.is_empty() {
        return;
    }
    let mut names = positions
        .keys()
        .cloned()
        .chain(definitions.keys().map(|s| s.to_string()))
        .chain(function.params.iter().map(|(name, _)| name.clone()))
        .collect::<HashSet<_>>();
    let mut serial = 0usize;
    let mut additions = Vec::new();
    for (header, arms) in plans {
        let merge_name = fresh(&mut names, &mut serial);
        let guard_names = arms
            .each_ref()
            .map(|arm| arm.as_ref().map(|_| fresh(&mut names, &mut serial)));
        let original_header = blocks[header].name.clone();
        let typed = blocks[header].typed.as_ref().expect("planned typed header");
        let mut merge = typed.terminator_only_block(&merge_name);
        let successors = typed
            .terminator
            .successors()
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>();
        for successor in &successors {
            if let Some(&index) = positions.get(successor) {
                blocks[index]
                    .typed_mut()
                    .expect("planned typed arm")
                    .rewrite_phi_predecessor(&original_header, &merge_name);
            }
        }
        for (side, arm) in arms.into_iter().enumerate() {
            let target = guard_names[side].as_deref().unwrap_or(&merge_name);
            blocks[header]
                .typed_mut()
                .expect("planned typed header")
                .redirect_successor(&successors[side], target);
            let Some(arm) = arm else {
                continue;
            };
            let name = guard_names[side].as_ref().expect("active arm label");
            let inactive = guard_names[1 - side].as_ref().unwrap_or(&original_header);
            let mut guard = merge.terminator_only_block(name);
            guard.set_unconditional_branch(&merge_name);
            let remap = arm
                .dependencies
                .iter()
                .filter_map(|i| i.result.as_ref())
                .map(|value| (value.clone(), fresh(&mut names, &mut serial)))
                .collect::<HashMap<_, _>>();
            guard.insts = arm.dependencies;
            guard.rename(&remap);
            for read in &arm.reads {
                let value = read.result.as_ref().expect("planned read result");
                let ty = &read.load().as_ref().expect("planned read").result_ty;
                merge.push_value_phi(
                    value,
                    ty,
                    &[
                        (LlValue::Local(remap[value].clone()), name.clone()),
                        (LlValue::Zero, inactive.clone()),
                    ],
                );
            }
            let mut removed = HashMap::<usize, HashSet<usize>>::new();
            for (block, position) in arm.removed {
                removed.entry(block).or_default().insert(position);
            }
            for (block, positions) in removed {
                let mut index = 0;
                blocks[block]
                    .typed_mut()
                    .expect("planned source arm")
                    .insts
                    .retain(|_| {
                        let keep = !positions.contains(&index);
                        index += 1;
                        keep
                    });
            }
            additions.push(body(guard));
        }
        additions.push(body(merge));
    }
    blocks.extend(additions);
}

fn linear_arm<'a>(
    header: usize,
    mut index: usize,
    blocks: &'a [BodyBlock],
    positions: &HashMap<String, usize>,
    predecessors: &HashMap<&str, Vec<usize>>,
) -> Vec<(usize, usize, &'a TirInst)> {
    let mut instructions = Vec::new();
    let mut visited = HashSet::from([header]);
    while visited.insert(index) {
        let Some(block) = &blocks[index].typed else {
            break;
        };
        instructions.extend(
            block
                .insts
                .iter()
                .enumerate()
                .map(|(position, i)| (index, position, i)),
        );
        let TirTerminator::Br(next) = &block.terminator else {
            break;
        };
        // A join or backedge has a different predicate or dynamic instance.
        if predecessors.get(next.as_str()).map(Vec::as_slice) != Some(&[index]) {
            break;
        }
        let Some(&next) = positions.get(next) else {
            break;
        };
        index = next;
    }
    instructions
}

fn fresh(names: &mut HashSet<String>, serial: &mut usize) -> String {
    loop {
        let name = format!("%metal2vulkan.guarded.read.{serial}");
        *serial += 1;
        if names.insert(name.clone()) {
            return name;
        }
    }
}

fn body(block: TirBlock) -> BodyBlock {
    BodyBlock {
        name: block.label.clone(),
        role: BlockRole::Normal,
        typed: Some(Arc::new(block)),
    }
}

fn plan_arm(
    parsed: &LlModule,
    function: &LlFunction,
    instructions: &[(usize, usize, &TirInst)],
    definitions: &HashMap<&str, &TirInst>,
) -> Option<Arm> {
    let local = instructions
        .iter()
        .filter_map(|(_, _, i)| i.result.as_deref())
        .collect::<HashSet<_>>();
    let mut needed = HashSet::new();
    let mut pending = instructions
        .iter()
        .filter_map(|(_, _, i)| i.call().as_ref())
        .filter(|call| {
            [
                "air.sample_texture",
                "air.sample_depth",
                "air.sample_compare_depth",
            ]
            .iter()
            .any(|prefix| call.callee.starts_with(prefix))
        })
        .filter_map(|call| {
            match &call
                .args
                .get(if call.callee.starts_with("air.sample_texture") {
                    2
                } else {
                    3
                })?
                .value
            {
                LlValue::Local(name) => Some(name.clone()),
                _ => None,
            }
        })
        .collect::<Vec<_>>();
    while let Some(name) = pending.pop() {
        if !needed.insert(name.clone()) {
            continue;
        }
        if let Some(instruction) = definitions
            .get(name.as_str())
            .filter(|_| local.contains(name.as_str()))
        {
            instruction.visit_uses(|value| pending.push(value.to_string()));
        }
    }
    let mut reads = Vec::new();
    let mut copied = HashSet::new();
    let mut removed = HashSet::new();
    let mut last_read = None;
    for (position, (_, _, instruction)) in instructions.iter().enumerate() {
        if !readable_prefix(instruction) && !ordinary_store(parsed, instruction) {
            break;
        }
        if !instruction
            .result
            .as_ref()
            .is_some_and(|name| needed.contains(name))
        {
            continue;
        }
        if instruction.load().is_none() {
            continue;
        }
        let Some(path) = read_dependencies(parsed, function, instruction, &local, definitions)
        else {
            continue;
        };
        copied.extend(path);
        reads.push((*instruction).clone());
        removed.insert(position);
        last_read = Some(position);
    }
    let end = last_read? + 1;
    let prefix = &instructions[..end];
    if prefix.iter().any(|(_, _, i)| i.opcode == TirOpcode::Store) {
        reads.clear();
        for (position, (_, _, instruction)) in prefix.iter().enumerate() {
            if instruction.opcode == TirOpcode::Load {
                super::constant_reads::entry_read_path(parsed, function, definitions, instruction)?;
                reads.push((*instruction).clone());
                removed.insert(position);
            } else if instruction.opcode == TirOpcode::Store {
                removed.insert(position);
            }
        }
        // Move the complete memory prefix; leaving an earlier read behind a write changes its value.
        return Some(Arm {
            reads,
            dependencies: prefix.iter().map(|(_, _, i)| (*i).clone()).collect(),
            removed: removed
                .into_iter()
                .map(|p| (instructions[p].0, instructions[p].1))
                .collect(),
        });
    }
    let dependencies = instructions
        .iter()
        .filter(|(_, _, i)| i.result.as_ref().is_some_and(|name| copied.contains(name)))
        .map(|(_, _, i)| (*i).clone())
        .collect();
    (!reads.is_empty()).then_some(Arm {
        reads,
        dependencies,
        removed: removed
            .into_iter()
            .map(|p| (instructions[p].0, instructions[p].1))
            .collect(),
    })
}

fn ordinary_store(parsed: &LlModule, instruction: &TirInst) -> bool {
    !instruction.ordered_memory()
        && instruction
            .store()
            .as_ref()
            .is_some_and(|store| super::constant_reads::numeric_type(parsed, &store.0.ty))
}

fn read_dependencies(
    parsed: &LlModule,
    function: &LlFunction,
    instruction: &TirInst,
    local: &HashSet<&str>,
    definitions: &HashMap<&str, &TirInst>,
) -> Option<HashSet<String>> {
    let mut pending = vec![instruction.result.clone()?];
    let mut copied = HashSet::new();
    while let Some(name) = pending.pop() {
        if !local.contains(name.as_str()) || !copied.insert(name.clone()) {
            continue;
        }
        let dependency = definitions.get(name.as_str())?;
        if !readable_prefix(dependency) {
            return None;
        }
        if dependency.load().is_some() {
            super::constant_reads::entry_read_path(parsed, function, definitions, dependency)?;
        }
        dependency.visit_uses(|name| pending.push(name.to_string()));
    }
    Some(copied)
}

fn readable_prefix(instruction: &TirInst) -> bool {
    if let Some(load) = instruction.load().as_ref() {
        return !load.ordered;
    }
    if let Some(call) = instruction.call().as_ref() {
        return call.callee.starts_with("air.convert.");
    }
    matches!(
        instruction.opcode,
        TirOpcode::GetElementPtr
            | TirOpcode::Bitcast
            | TirOpcode::Metal2VulkanInlineParameter
            | TirOpcode::ExtractElement
            | TirOpcode::InsertElement
            | TirOpcode::ShuffleVector
            | TirOpcode::ExtractValue
            | TirOpcode::InsertValue
            | TirOpcode::FAdd
            | TirOpcode::FSub
            | TirOpcode::FMul
            | TirOpcode::FDiv
            | TirOpcode::FNeg
            | TirOpcode::Add
            | TirOpcode::Sub
            | TirOpcode::Mul
            | TirOpcode::And
            | TirOpcode::Or
            | TirOpcode::Xor
            | TirOpcode::Shl
            | TirOpcode::LShr
            | TirOpcode::Ashr
            | TirOpcode::ICmp
            | TirOpcode::ZExt
            | TirOpcode::SExt
            | TirOpcode::Trunc
            | TirOpcode::Select
    )
}
