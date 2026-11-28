//! Fragment-entry reachability and derivative-group control-flow facts.
//!
//! The Vulkan 1.2 baseline used by this translator does not enable `QuadDerivativesKHR`, so a
//! fragment derivative's group is the primitive scope instance. An explicit derivative must execute
//! in control flow uniform within that group. This analysis is deliberately separate from
//! `BlockDominance`: dominance answers whether a value is available, not whether every invocation
//! in a derivative group executes the same dynamic instruction.
//!
//! A predecessor meet is not sufficient here. SPIR-V explicitly allows divergent control flow to
//! reconverge at a structured merge, so a block whose incoming edges have mixed path histories can
//! still execute uniformly after the merge. The analysis below instead computes control dependence
//! on each conditional/switch through the post-dominator tree of the executable CFG.

use super::*;

mod uniform_calls;
mod uniform_memory;

pub(in crate::passes) fn record_readonly_aliases(ctx: &mut Ctx) {
    let mut facts = ctx.emit_sidecar.readonly_uniform_addresses.clone();
    for fact in &ctx.emit_sidecar.readonly_uniform_addresses {
        facts.extend(
            uniform_memory::readonly_aliases(&ctx.module, &[fact.value])
                .into_iter()
                .map(|value| crate::emit_sidecar::UniformValueFact {
                    function: fact.function,
                    value,
                }),
        );
    }
    facts.sort_unstable_by_key(|fact| (fact.function, fact.value));
    facts.dedup_by_key(|fact| (fact.function, fact.value));
    ctx.emit_sidecar.readonly_uniform_addresses = facts;
}
use spirv::ExecutionModel;
use std::collections::{BTreeSet, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::passes) enum ControlStatus {
    NotReachable,
    Uniform,
    NonUniform,
    PartialDemote,
}

#[derive(Default)]
pub(in crate::passes) struct FragmentControl {
    functions: HashMap<usize, FunctionControl>,
    entry_context: HashMap<usize, bool>,
}

struct FunctionControl {
    /// Indexed by the function's original `Block` position.
    status: Vec<ControlStatus>,
    calls: Vec<CallSite>,
    uniform_values: HashSet<Word>,
}

#[derive(Clone, Copy)]
struct CallSite {
    block: usize,
    callee: usize,
}

impl FragmentControl {
    /// Whether a value is equal within the derivative group at this function's uniform instances.
    /// Callers must separately require `status(function, block) == Uniform` at the use site.
    pub(in crate::passes) fn value_is_uniform(&self, function: usize, value: Word) -> bool {
        self.functions
            .get(&function)
            .is_some_and(|control| control.uniform_values.contains(&value))
    }

    pub(in crate::passes) fn status(&self, function: usize, block: usize) -> ControlStatus {
        self.functions
            .get(&function)
            .and_then(|control| control.status.get(block))
            .copied()
            .map(|status| {
                if status == ControlStatus::Uniform
                    && !self.entry_context.get(&function).copied().unwrap_or(false)
                {
                    ControlStatus::NonUniform
                } else {
                    status
                }
            })
            .unwrap_or(ControlStatus::NotReachable)
    }
}

/// Specialize residual bodied helper calls at each fragment entry's calls path before AIR lowering.
///
/// A single helper body has one CFG but can be reached from both uniform and nonuniform call sites.
/// Leaving it shared cannot represent that distinction: the helper's blocks would have to be both
/// uniform and nonuniform. Splice a clone at every resolvable callsite first, so a later
/// `air.is_uniform` assertion is recorded against the exact caller value and derivative analysis
/// sees the guard that actually reaches each clone. AIR declarations remain bodyless and are left
/// for `lower_air_calls`.
pub(in crate::passes) fn prepare_fragment_control(
    ctx: &mut Ctx,
    entry_idx: usize,
) -> Result<(), String> {
    if ctx.stage != Stage::Fragment {
        return Ok(());
    }
    let entry_ids = ctx
        .module
        .entry_points
        .iter()
        .filter(|entry| {
            entry.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::Fragment))
        })
        .filter_map(|entry| match entry.operands.get(1) {
            Some(Operand::IdRef(id)) => Some(*id),
            _ => None,
        })
        .collect::<BTreeSet<_>>();
    let declared_entry_functions = entry_ids
        .iter()
        .map(|entry_id| {
            ctx.module
                .functions
                .iter()
                .position(|function| {
                    function
                        .def
                        .as_ref()
                        .and_then(|definition| definition.result_id)
                        == Some(*entry_id)
                })
                .ok_or_else(|| {
                    format!(
                        "fragment OpEntryPoint names function %{entry_id}, but no owned function \
                         definition has that result id"
                    )
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let entry_id = ctx.module.functions[entry_idx]
        .def
        .as_ref()
        .and_then(|definition| definition.result_id)
        .ok_or_else(|| format!("selected fragment entry function #{entry_idx} has no result id"))?;
    let mut entry_functions = vec![entry_idx];
    entry_functions.extend(
        declared_entry_functions
            .into_iter()
            .filter(|&declared| declared != entry_idx),
    );
    entry_functions.sort_unstable();
    entry_functions.dedup();
    let selected = ctx
        .module
        .functions
        .iter()
        .filter(|function| !function.blocks.is_empty())
        .filter_map(|function| function.def.as_ref()?.result_id)
        .filter(|function| *function != entry_id && !entry_ids.contains(function))
        .collect::<HashSet<_>>();
    if selected.is_empty() {
        return Ok(());
    }

    let mut splices = 0usize;
    for entry in entry_functions {
        let stats = crate::passes::emitted_inline::inline_selected_helpers(ctx, entry, &selected)?;
        splices = splices.saturating_add(stats.splices);
    }
    if splices != 0 {
        ctx.module.types_global_values.append(&mut ctx.new_globals);
    }
    Ok(())
}

/// Analyze every declared fragment entry independently, following only executable terminator edges.
///
/// This compatibility entry is for modules whose `OpEntryPoint` instructions already exist, such as
/// the cached SPIR-V post-pass. Pre-finalize lowering passes must use [`analyze_entry`], because
/// native finalization has not synthesized `OpEntryPoint` yet and `entry_idx` is authoritative.
pub(in crate::passes) fn analyze(ctx: &Ctx) -> Result<FragmentControl, String> {
    let fragment_entries = ctx
        .module
        .entry_points
        .iter()
        .filter(|entry| {
            entry.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::Fragment))
        })
        .filter_map(|entry| match entry.operands.get(1) {
            Some(Operand::IdRef(id)) => Some(*id),
            _ => None,
        })
        .collect::<BTreeSet<_>>();
    if fragment_entries.is_empty() {
        return Ok(FragmentControl::default());
    }

    let functions_by_id = ctx
        .module
        .functions
        .iter()
        .enumerate()
        .filter_map(|(index, function)| Some((function.def.as_ref()?.result_id?, index)))
        .collect::<HashMap<_, _>>();
    let entry_functions = fragment_entries
        .iter()
        .map(|entry_id| {
            functions_by_id.get(entry_id).copied().ok_or_else(|| {
                format!(
                    "fragment OpEntryPoint names function %{entry_id}, but no owned function \
                     definition has that result id"
                )
            })
        })
        .collect::<Result<BTreeSet<_>, _>>()?;
    if ctx.stage == Stage::Fragment && entry_functions.len() == 1 {
        return analyze_entry(ctx, *entry_functions.first().unwrap());
    }
    analyze_roots(ctx, entry_functions)
}

/// Analyze the selected fragment entry before `OpEntryPoint` finalization.
///
/// The native pipeline chooses the entry by body/name before the module has any `OpEntryPoint`
/// instructions. Treating that module list as the source of truth here would return an empty
/// `FragmentControl` and make every real block appear unreachable.
pub(in crate::passes) fn analyze_entry(
    ctx: &Ctx,
    entry_idx: usize,
) -> Result<FragmentControl, String> {
    if ctx.stage != Stage::Fragment {
        return Err("selected-entry fragment control analysis requires the fragment stage".into());
    }
    let function = ctx.module.functions.get(entry_idx).ok_or_else(|| {
        format!("selected fragment entry function #{entry_idx} is outside the module")
    })?;
    if function.blocks.is_empty() {
        return Err(format!(
            "selected fragment entry function #{entry_idx} has no executable block"
        ));
    }
    analyze_roots(ctx, BTreeSet::from([entry_idx]))
}

/// Analyze one or more executable roots, following only executable terminator edges.
///
/// Bodied helpers left in the graph inherit the conjunction of every reachable call-site context;
/// `prepare_fragment_control` specializes mixed call sites first. Any remaining bodyless call is
/// rejected because an unresolved AIR call has no executable CFG whose control condition this
/// analysis can inspect.
fn analyze_roots(ctx: &Ctx, entry_functions: BTreeSet<usize>) -> Result<FragmentControl, String> {
    let mut facts_by_function: HashMap<Word, Vec<Word>> = HashMap::new();
    for fact in &ctx.emit_sidecar.uniform_value_facts {
        facts_by_function
            .entry(fact.function)
            .or_default()
            .push(fact.value);
    }

    let mut readonly_by_function: HashMap<Word, Vec<Word>> = HashMap::new();
    for fact in &ctx.emit_sidecar.readonly_uniform_addresses {
        readonly_by_function
            .entry(fact.function)
            .or_default()
            .push(fact.value);
    }

    // Discover the executable function closure from all selected roots. A callee remains
    // context-sensitive only at the granularity of "every reachable call site executes in a
    // uniform context"; a helper called from both uniform and nonuniform sites is therefore not
    // claimed uniform. Call-site cloning is required before that can be relaxed.
    let mut reachable_functions = entry_functions.clone();
    let mut work = entry_functions.iter().copied().collect::<VecDeque<_>>();
    while let Some(function_index) = work.pop_front() {
        let function = &ctx.module.functions[function_index];
        let function_id = function
            .def
            .as_ref()
            .and_then(|definition| definition.result_id);
        let Some(function_id) = function_id else {
            return Err(format!(
                "reachable function #{function_index} has no result id"
            ));
        };
        let local = analyze_function(
            function,
            function_id,
            facts_by_function
                .get(&function_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            readonly_by_function
                .get(&function_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            &ctx.module,
            &HashSet::new(),
        )?;
        for call in &local.calls {
            let callee_id = ctx.module.functions[call.callee]
                .def
                .as_ref()
                .and_then(|definition| definition.result_id)
                .ok_or_else(|| format!("reachable callee #{function_index} has no result id"))?;
            if ctx.module.functions[call.callee].blocks.is_empty() {
                return Err(format!(
                    "fragment entry function %{function_id} reaches a call to bodyless function \
                     %{callee_id}; unresolved AIR calls must be lowered before derivative analysis"
                ));
            }
            if reachable_functions.insert(call.callee) {
                work.push_back(call.callee);
            }
        }
    }

    let initial = reachable_functions
        .iter()
        .map(|&function_index| {
            let function = &ctx.module.functions[function_index];
            let function_id = function
                .def
                .as_ref()
                .and_then(|definition| definition.result_id)
                .ok_or_else(|| format!("reachable function #{function_index} has no result id"))?;
            let control = analyze_function(
                function,
                function_id,
                facts_by_function
                    .get(&function_id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]),
                readonly_by_function
                    .get(&function_id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]),
                &ctx.module,
                &HashSet::new(),
            )?;
            Ok((function_index, control))
        })
        .collect::<Result<HashMap<_, _>, String>>()?;

    // A callee that can terminate only some group invocations makes every caller continuation
    // partial. Exit effects in a provably uniform block act on every invocation that reaches the
    // call, so they cannot split the group and do not taint the caller continuation.
    let function_ids = ctx
        .module
        .functions
        .iter()
        .enumerate()
        .filter_map(|(index, function)| Some((index, function.def.as_ref()?.result_id?)))
        .collect::<HashMap<_, _>>();
    let mut effectful = HashSet::new();
    for (&function_index, control) in &initial {
        if function_has_local_exit_effect(&ctx.module.functions[function_index], &control.status) {
            effectful.insert(function_ids[&function_index]);
        }
    }
    loop {
        let before = effectful.len();
        for (&function_index, control) in &initial {
            if control.calls.iter().any(|call| {
                function_ids
                    .get(&call.callee)
                    .is_some_and(|callee| effectful.contains(callee))
            }) {
                effectful.insert(function_ids[&function_index]);
            }
        }
        if effectful.len() == before {
            break;
        }
    }

    let mut controls = HashMap::new();
    let mut calls = Vec::new();
    for &function_index in &reachable_functions {
        let function = &ctx.module.functions[function_index];
        let function_id = function_ids[&function_index];
        let control = analyze_function(
            function,
            function_id,
            facts_by_function
                .get(&function_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            readonly_by_function
                .get(&function_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            &ctx.module,
            &effectful,
        )?;
        calls.extend(control.calls.iter().map(|call| (function_index, *call)));
        controls.insert(function_index, control);
    }

    let mut entry_context = reachable_functions
        .iter()
        .map(|&function| (function, true))
        .collect::<HashMap<_, _>>();
    loop {
        let mut changed = false;
        for &(caller, call) in &calls {
            let uniform_call = entry_context[&caller]
                && controls[&caller].status[call.block] == ControlStatus::Uniform;
            if !uniform_call && entry_context[&call.callee] {
                entry_context.insert(call.callee, false);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    Ok(FragmentControl {
        functions: controls,
        entry_context,
    })
}

fn analyze_function(
    function: &Function,
    function_id: Word,
    asserted_uniform: &[Word],
    readonly_addresses: &[Word],
    module: &Module,
    effectful_callees: &HashSet<Word>,
) -> Result<FunctionControl, String> {
    if function.blocks.is_empty() {
        return Err(format!(
            "fragment entry function %{function_id} has no executable block"
        ));
    }
    let positions = function
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(index, block)| Some((block.label.as_ref()?.result_id?, index)))
        .collect::<HashMap<_, _>>();
    if positions.len() != function.blocks.len() {
        return Err(format!(
            "fragment entry function %{function_id} has a block without a label"
        ));
    }

    let mut successors = vec![Vec::new(); function.blocks.len()];
    for (block_index, block) in function.blocks.iter().enumerate() {
        let terminator = block.instructions.last().ok_or_else(|| {
            format!(
                "fragment entry function %{function_id} block {} has no terminator",
                block
                    .label
                    .as_ref()
                    .and_then(|label| label.result_id)
                    .map(|id| format!("%{id}"))
                    .unwrap_or_else(|| format!("#{block_index}"))
            )
        })?;
        if !is_supported_fragment_terminator(terminator.class.opcode) {
            return Err(format!(
                "fragment control-flow analysis does not support {:?} terminating block {} in \
                 function %{function_id}",
                terminator.class.opcode,
                block
                    .label
                    .as_ref()
                    .and_then(|label| label.result_id)
                    .map(|id| format!("%{id}"))
                    .unwrap_or_else(|| format!("#{block_index}"))
            ));
        }
        let mut targets = crate::spirv_module::block_successors(block)
            .into_iter()
            .map(|label| {
                positions.get(&label).copied().ok_or_else(|| {
                    format!(
                        "fragment entry function %{function_id} block {} branches to unknown \
                         block %{label}",
                        block
                            .label
                            .as_ref()
                            .and_then(|label| label.result_id)
                            .map(|id| format!("%{id}"))
                            .unwrap_or_else(|| format!("#{block_index}"))
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        targets.sort_unstable();
        targets.dedup();
        successors[block_index] = targets;
    }

    // The crate's single dominator implementation roots at dense index zero. Assign zero to the
    // executable entry block, then visit only blocks reachable through actual terminator edges.
    let mut order = Vec::with_capacity(function.blocks.len());
    let mut dense_position = vec![None; function.blocks.len()];
    let mut work = VecDeque::from([0usize]);
    dense_position[0] = Some(0);
    while let Some(block) = work.pop_front() {
        order.push(block);
        for &target in &successors[block] {
            if dense_position[target].is_none() {
                dense_position[target] = Some(order.len() + work.len());
                work.push_back(target);
            }
        }
    }
    // The provisional numbering above is not stable while the queue drains. Rebuild it from the
    // completed order so it is exactly the dense index in `successors`.
    for (dense, &original) in order.iter().enumerate() {
        dense_position[original] = Some(dense);
    }
    let dense_successors = order
        .iter()
        .map(|&block| {
            successors[block]
                .iter()
                .filter_map(|target| dense_position[*target])
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    let (_, postdominators, _) = reverse_post_dominance(&dense_successors);
    let dominance = crate::passes::spirv_cfg::BlockDominance::of(&function.blocks);
    let predecessors = crate::dominators::build_predecessors(&dense_successors);
    let loops = order
        .iter()
        .enumerate()
        .filter_map(|(header, &block)| {
            let merge = function.blocks[block]
                .instructions
                .iter()
                .find_map(|instruction| {
                    if instruction.class.opcode != Op::LoopMerge {
                        return None;
                    }
                    match instruction.operands.first() {
                        Some(Operand::IdRef(merge)) => positions.get(merge).copied(),
                        _ => None,
                    }
                })?;
            let backedges = predecessors[header]
                .iter()
                .copied()
                .filter(|&node| dominance.dominates(block, order[node]))
                .collect::<Vec<_>>();
            Some((block, merge, backedges))
        })
        .collect::<Vec<_>>();
    let mut uniform_phi_predecessors = order
        .iter()
        .filter_map(|&block| function.blocks[block].label.as_ref()?.result_id)
        .collect::<HashSet<_>>();
    let (nonuniform, uniform_values) = loop {
        let uniform_values = uniform_values(
            function,
            asserted_uniform,
            readonly_addresses,
            module,
            &uniform_phi_predecessors,
            &[],
        );
        let mut nonuniform = vec![false; order.len()];
        for (header, &block) in order.iter().enumerate() {
            let terminator = function.blocks[block].instructions.last().unwrap();
            let condition = match terminator.class.opcode {
                Op::BranchConditional => match terminator.operands.first() {
                    Some(Operand::IdRef(id)) => Some(*id),
                    _ => {
                        return Err(format!(
                            "fragment function %{function_id} has malformed OpBranchConditional"
                        ))
                    }
                },
                Op::Switch => match terminator.operands.first() {
                    Some(Operand::IdRef(id)) => Some(*id),
                    _ => {
                        return Err(format!(
                            "fragment function %{function_id} has malformed OpSwitch"
                        ))
                    }
                },
                _ => None,
            };
            let Some(condition) = condition else {
                continue;
            };
            if uniform_values.contains(&condition) || dense_successors[header].len() < 2 {
                continue;
            }

            for &successor in &dense_successors[header] {
                let mut pending = vec![successor];
                let mut visited = HashSet::new();
                while let Some(node) = pending.pop() {
                    if !visited.insert(node) {
                        continue;
                    }
                    // This node is where the paths reconverge. The branch no longer controls it, and
                    // neither it nor anything after it inherits this branch's divergence.
                    if crate::dominators::dominates_interval(&postdominators, node + 1, header + 1)
                    {
                        continue;
                    }
                    nonuniform[node] = true;
                    pending.extend(dense_successors[node].iter().copied());
                }
            }
        }

        // A loop header reconverges the first visit, but a varying backedge can reach its later
        // dynamic instances with only part of the derivative group. Include nested loop effects.
        loop {
            let mut changed = false;
            for &(header, merge, ref backedges) in &loops {
                if backedges.iter().any(|&node| nonuniform[node]) {
                    for (node, &block) in order.iter().enumerate() {
                        if dominance.dominates(header, block) && !dominance.dominates(merge, block)
                        {
                            changed |= !nonuniform[node];
                            nonuniform[node] = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Loop-carried pure values and their control edges prove each other inductively. Begin
        // with candidate edges, then remove any proof that depends on varying data or control.
        let before = uniform_phi_predecessors.len();
        for (node, &block) in order.iter().enumerate() {
            if nonuniform[node] {
                uniform_phi_predecessors.remove(
                    &function.blocks[block]
                        .label
                        .as_ref()
                        .unwrap()
                        .result_id
                        .unwrap(),
                );
            }
        }
        if uniform_phi_predecessors.len() == before {
            break (nonuniform, uniform_values);
        }
    };

    // `OpDemoteToHelperInvocation` is not a flow-control instruction, so the CFG can reconverge even
    // after some lanes executed discard_fragment. Metal 2.1 leaves every following derivative
    // undefined in that case. Carry that fact forward independently of the control-dependence mark.
    let mut partial_demote = vec![false; order.len()];
    let mut pending = Vec::new();
    let mut effective_call_blocks = Vec::new();
    for (node, &block) in order.iter().enumerate() {
        let local_demote = nonuniform[node]
            && function.blocks[block]
                .instructions
                .iter()
                .any(|instruction| instruction.class.opcode == Op::DemoteToHelperInvocation);
        let effective_call = function.blocks[block]
            .instructions
            .iter()
            .any(|instruction| {
                instruction.class.opcode == Op::FunctionCall
                    && instruction.operands.first().is_some_and(|operand| {
                        matches!(operand, Operand::IdRef(callee) if effectful_callees.contains(callee))
                    })
            });
        effective_call_blocks.extend(effective_call.then_some(node));
        if local_demote || effective_call {
            pending.extend(dense_successors[node].iter().copied());
        }
    }
    while let Some(node) = pending.pop() {
        if partial_demote[node] {
            continue;
        }
        partial_demote[node] = true;
        pending.extend(dense_successors[node].iter().copied());
    }
    // The block is a conservative boundary: a sample later in this same block must not be treated
    // as before the call, and the current block-level representation cannot split at the
    // instruction.
    for block in effective_call_blocks {
        partial_demote[block] = true;
    }

    let mut status = vec![ControlStatus::NotReachable; function.blocks.len()];
    for (node, &block) in order.iter().enumerate() {
        status[block] = if partial_demote[node] {
            ControlStatus::PartialDemote
        } else if nonuniform[node] {
            ControlStatus::NonUniform
        } else {
            ControlStatus::Uniform
        };
    }
    let calls = order
        .iter()
        .flat_map(|&block| {
            function.blocks[block]
                .instructions
                .iter()
                .filter_map(move |instruction| {
                    if instruction.class.opcode != Op::FunctionCall {
                        return None;
                    }
                    let Some(Operand::IdRef(callee)) = instruction.operands.first() else {
                        return None;
                    };
                    let target = module.functions.iter().position(|function| {
                        function
                            .def
                            .as_ref()
                            .and_then(|definition| definition.result_id)
                            == Some(*callee)
                    })?;
                    Some(CallSite {
                        block,
                        callee: target,
                    })
                })
        })
        .collect();
    Ok(FunctionControl {
        status,
        calls,
        uniform_values,
    })
}

fn function_has_local_exit_effect(function: &Function, status: &[ControlStatus]) -> bool {
    function.blocks.iter().enumerate().any(|(block, value)| {
        matches!(
            status
                .get(block)
                .copied()
                .unwrap_or(ControlStatus::NotReachable),
            ControlStatus::NonUniform | ControlStatus::PartialDemote
        ) && value.instructions.iter().any(|instruction| {
            matches!(
                instruction.class.opcode,
                Op::DemoteToHelperInvocation | Op::Kill | Op::TerminateInvocation | Op::Unreachable
            )
        })
    })
}

fn is_supported_fragment_terminator(opcode: Op) -> bool {
    matches!(
        opcode,
        Op::Branch
            | Op::BranchConditional
            | Op::Switch
            | Op::Return
            | Op::ReturnValue
            | Op::Kill
            | Op::TerminateInvocation
            | Op::Unreachable
    )
}

/// Post-dominators of a dense executable CFG, rooted at a synthetic exit.
///
/// The crate's dominance implementation always roots at index zero. Reversing the graph and putting
/// the virtual exit there therefore computes post-dominators with the same CHK implementation used
/// by the rest of the translator. Dense block `n` has reverse-graph index `n + 1`.
fn reverse_post_dominance(
    successors: &[Vec<usize>],
) -> (Vec<bool>, Vec<Option<(usize, usize)>>, Vec<Option<usize>>) {
    let mut reverse = vec![Vec::new(); successors.len() + 1];
    for (source, targets) in successors.iter().enumerate() {
        for &target in targets {
            reverse[target + 1].push(source + 1);
        }
        if targets.is_empty() {
            reverse[0].push(source + 1);
        }
    }
    let predecessors = crate::dominators::build_predecessors(&reverse);
    crate::dominators::dominance(&reverse, &predecessors)
}

fn uniform_values(
    function: &Function,
    asserted_uniform: &[Word],
    readonly_addresses: &[Word],
    module: &Module,
    uniform_phi_predecessors: &HashSet<Word>,
    callees: &[Word],
) -> HashSet<Word> {
    let math_imports = super::glsl_math::imports(module);
    let readonly_aliases = uniform_memory::readonly_aliases(module, readonly_addresses);
    let readonly_addresses = readonly_aliases.as_slice();
    let mut roots = module
        .types_global_values
        .iter()
        .filter(|instruction| is_uniform_constant(instruction.class.opcode))
        .filter_map(|instruction| instruction.result_id)
        .collect::<HashSet<_>>();
    roots.extend(asserted_uniform.iter().copied());
    roots.extend(readonly_addresses.iter().copied());
    let mut uniform = roots.clone();
    uniform.extend(
        function
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|instruction| instruction.result_id),
    );

    let mut flat_pointers = flat_or_primitive_input_variables(module);
    flat_pointers.extend(readonly_addresses.iter().copied());
    let nonwritable = module
        .annotations
        .iter()
        .filter_map(|annotation| match annotation.operands.as_slice() {
            [Operand::IdRef(id), Operand::Decoration(Decoration::NonWritable)] => Some(*id),
            _ => None,
        })
        .collect::<HashSet<_>>();
    flat_pointers.extend(module.types_global_values.iter().filter_map(|instruction| {
        (instruction.class.opcode == Op::Variable
            && (matches!(
                instruction.operands.first(),
                Some(Operand::StorageClass(
                    StorageClass::Uniform
                        | StorageClass::PushConstant
                        | StorageClass::UniformConstant
                ))
            ) || (instruction.operands.first()
                == Some(&Operand::StorageClass(StorageClass::StorageBuffer))
                && instruction
                    .result_id
                    .is_some_and(|id| nonwritable.contains(&id)))))
        .then_some(instruction.result_id)
        .flatten()
    }));
    let mut readonly_integer_addresses = readonly_addresses.iter().copied().collect::<HashSet<_>>();
    readonly_integer_addresses.extend(
        function
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|instruction| {
                matches!(
                    instruction.class.opcode,
                    Op::IAdd | Op::ISub | Op::CopyObject | Op::Bitcast | Op::Select | Op::Phi
                )
                .then_some(instruction.result_id)
                .flatten()
            }),
    );
    let mut uniform_input_pointers = flat_pointers.clone();
    uniform_input_pointers.extend(
        function
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|instruction| {
                matches!(
                    instruction.class.opcode,
                    Op::AccessChain
                        | Op::InBoundsAccessChain
                        | Op::PtrAccessChain
                        | Op::ConvertUToPtr
                        | Op::CopyObject
                        | Op::Bitcast
                )
                .then_some(instruction.result_id)
                .flatten()
            }),
    );
    loop {
        let before = uniform.len();
        let pointers_before = uniform_input_pointers.len();
        let addresses_before = readonly_integer_addresses.len();
        for block in &function.blocks {
            for instruction in &block.instructions {
                let Some(result) = instruction.result_id else {
                    continue;
                };
                let all_uniform = || {
                    instruction.operands.iter().all(|operand| match operand {
                        Operand::IdRef(id) => uniform.contains(id),
                        _ => true,
                    })
                };
                let pointer = instruction.operands.first().is_some_and(|operand| {
                    matches!(operand, Operand::IdRef(id) if uniform_input_pointers.contains(id))
                });
                let readonly_address_operand = |operand: &Operand| matches!(operand, Operand::IdRef(id) if readonly_integer_addresses.contains(id));
                let address_proof = match instruction.class.opcode {
                    Op::IAdd => {
                        instruction.operands.iter().any(readonly_address_operand) && all_uniform()
                    }
                    Op::ISub | Op::CopyObject | Op::Bitcast => {
                        instruction
                            .operands
                            .first()
                            .is_some_and(readonly_address_operand)
                            && all_uniform()
                    }
                    Op::Select => {
                        instruction
                            .operands
                            .iter()
                            .skip(1)
                            .all(readonly_address_operand)
                            && all_uniform()
                    }
                    Op::Phi => {
                        instruction
                            .operands
                            .chunks_exact(2)
                            .all(|pair| pair.first().is_some_and(readonly_address_operand))
                            && uniform.contains(&result)
                    }
                    _ => false,
                };
                let (value_proof, pointer_proof) = match instruction.class.opcode {
                    Op::AccessChain | Op::InBoundsAccessChain | Op::PtrAccessChain => {
                        let indices_uniform =
                            instruction
                                .operands
                                .iter()
                                .skip(1)
                                .all(|operand| match operand {
                                    Operand::IdRef(id) => uniform.contains(id),
                                    _ => true,
                                });
                        (pointer && indices_uniform, pointer && indices_uniform)
                    }
                    Op::ConvertUToPtr => {
                        let readonly = instruction
                            .operands
                            .first()
                            .is_some_and(readonly_address_operand);
                        (all_uniform(), readonly && all_uniform())
                    }
                    Op::CopyObject | Op::Bitcast => (all_uniform(), pointer),
                    Op::Load => (pointer, false),
                    Op::ExtInst => (
                        super::glsl_math::arguments(instruction, &math_imports).is_some_and(
                            |args| {
                                args.iter().all(
                                    |arg| matches!(arg, Operand::IdRef(id) if uniform.contains(id)),
                                )
                            },
                        ),
                        false,
                    ),
                    Op::FunctionCall => (
                        uniform_calls::result_is_uniform(
                            instruction,
                            &uniform,
                            &uniform_input_pointers,
                            module,
                            callees,
                        ),
                        false,
                    ),
                    Op::Phi => {
                        let sources = instruction
                            .operands
                            .chunks_exact(2)
                            .filter_map(|pair| match pair.first() {
                                Some(Operand::IdRef(id)) => Some(*id),
                                _ => None,
                            })
                            .collect::<Vec<_>>();
                        let same_source = sources
                            .first()
                            .is_some_and(|first| sources.iter().all(|source| source == first));
                        let uniform_edges = instruction.operands.chunks_exact(2).all(|pair| {
                            matches!(pair.get(1), Some(Operand::IdRef(label))
                                if uniform_phi_predecessors.contains(label))
                        });
                        (
                            !sources.is_empty()
                                && sources.iter().all(|id| uniform.contains(id))
                                && (same_source || uniform_edges),
                            false,
                        )
                    }
                    op if is_uniform_preserving_operation(op) => (all_uniform(), false),
                    _ => (false, false),
                };
                if !value_proof && !roots.contains(&result) {
                    uniform.remove(&result);
                }
                if !address_proof && !readonly_addresses.contains(&result) {
                    readonly_integer_addresses.remove(&result);
                }
                if !pointer_proof && !flat_pointers.contains(&result) {
                    uniform_input_pointers.remove(&result);
                }
            }
        }
        if uniform.len() == before
            && uniform_input_pointers.len() == pointers_before
            && readonly_integer_addresses.len() == addresses_before
        {
            break;
        }
    }
    uniform
}

fn flat_or_primitive_input_variables(module: &Module) -> HashSet<Word> {
    let mut flat = HashSet::new();
    let mut primitive_id = HashSet::new();
    for annotation in &module.annotations {
        let [Operand::IdRef(id), Operand::Decoration(decoration), rest @ ..] =
            annotation.operands.as_slice()
        else {
            continue;
        };
        match (annotation.class.opcode, decoration, rest) {
            (Op::Decorate, Decoration::Flat, []) => {
                flat.insert(*id);
            }
            (Op::Decorate, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::PrimitiveId)]) => {
                primitive_id.insert(*id);
            }
            _ => {}
        }
    }
    let input_variables = module
        .types_global_values
        .iter()
        .filter(|instruction| instruction.class.opcode == Op::Variable)
        .filter(|instruction| {
            instruction.operands.first() == Some(&Operand::StorageClass(StorageClass::Input))
        })
        .filter_map(|instruction| instruction.result_id)
        .collect::<HashSet<_>>();
    flat.intersection(&input_variables)
        .chain(primitive_id.intersection(&input_variables))
        .copied()
        .collect()
}

fn is_uniform_constant(opcode: Op) -> bool {
    matches!(
        opcode,
        Op::Constant
            | Op::ConstantTrue
            | Op::ConstantFalse
            | Op::ConstantComposite
            | Op::ConstantNull
            | Op::ConstantSampler
            | Op::SpecConstant
            | Op::SpecConstantComposite
            | Op::SpecConstantOp
            | Op::SpecConstantTrue
            | Op::SpecConstantFalse
    )
}

fn is_uniform_preserving_operation(opcode: Op) -> bool {
    matches!(
        opcode,
        Op::Select
            | Op::CompositeConstruct
            | Op::CompositeExtract
            | Op::CompositeInsert
            | Op::VectorShuffle
            | Op::VectorExtractDynamic
            | Op::VectorInsertDynamic
            | Op::SampledImage
            | Op::Image
            | Op::SNegate
            | Op::FNegate
            | Op::IAdd
            | Op::FAdd
            | Op::ISub
            | Op::FSub
            | Op::IMul
            | Op::FMul
            | Op::UDiv
            | Op::SDiv
            | Op::FDiv
            | Op::UMod
            | Op::SRem
            | Op::SMod
            | Op::FRem
            | Op::FMod
            | Op::VectorTimesScalar
            | Op::MatrixTimesScalar
            | Op::VectorTimesMatrix
            | Op::MatrixTimesVector
            | Op::MatrixTimesMatrix
            | Op::OuterProduct
            | Op::Dot
            | Op::IAddCarry
            | Op::ISubBorrow
            | Op::UMulExtended
            | Op::SMulExtended
            | Op::Any
            | Op::All
            | Op::IsNan
            | Op::IsInf
            | Op::IsFinite
            | Op::IsNormal
            | Op::LogicalEqual
            | Op::LogicalNotEqual
            | Op::LogicalOr
            | Op::LogicalAnd
            | Op::LogicalNot
            | Op::IEqual
            | Op::INotEqual
            | Op::UGreaterThan
            | Op::SGreaterThan
            | Op::UGreaterThanEqual
            | Op::SGreaterThanEqual
            | Op::ULessThan
            | Op::SLessThan
            | Op::ULessThanEqual
            | Op::SLessThanEqual
            | Op::FOrdEqual
            | Op::FUnordEqual
            | Op::FOrdNotEqual
            | Op::FUnordNotEqual
            | Op::FOrdLessThan
            | Op::FUnordLessThan
            | Op::FOrdGreaterThan
            | Op::FUnordGreaterThan
            | Op::FOrdLessThanEqual
            | Op::FUnordLessThanEqual
            | Op::FOrdGreaterThanEqual
            | Op::FUnordGreaterThanEqual
            | Op::ShiftRightLogical
            | Op::ShiftRightArithmetic
            | Op::ShiftLeftLogical
            | Op::BitwiseOr
            | Op::BitwiseXor
            | Op::BitwiseAnd
            | Op::Not
            | Op::BitFieldInsert
            | Op::BitFieldSExtract
            | Op::BitFieldUExtract
            | Op::BitReverse
            | Op::BitCount
            | Op::ConvertFToU
            | Op::ConvertFToS
            | Op::ConvertSToF
            | Op::ConvertUToF
            | Op::UConvert
            | Op::SConvert
            | Op::FConvert
            | Op::QuantizeToF16
            | Op::ConvertPtrToU
            | Op::SatConvertSToU
            | Op::SatConvertUToS
            | Op::ConvertUToPtr
            | Op::PtrCastToGeneric
            | Op::GenericCastToPtr
            | Op::GenericCastToPtrExplicit
            | Op::Bitcast
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn assemble(source: &str) -> Option<Module> {
        if std::process::Command::new("spirv-as")
            .arg("--version")
            .output()
            .is_err()
        {
            return None;
        }
        let directory = std::env::temp_dir().join(format!(
            "metal2vulkan-fragment-control-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let source_path = directory.join("input.spvasm");
        let binary_path = directory.join("output.spv");
        std::fs::write(&source_path, source).unwrap();
        let output = std::process::Command::new("spirv-as")
            .args(["--target-env", crate::tools::VULKAN_TARGET_ENV])
            .arg(&source_path)
            .arg("-o")
            .arg(&binary_path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "spirv-as: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let bytes = std::fs::read(binary_path).unwrap();
        std::fs::remove_dir_all(directory).unwrap();
        crate::spirv_module::load_bytes(&bytes).ok()
    }

    fn named_id(module: &Module, wanted: &str) -> Word {
        module
            .debug_names
            .iter()
            .find_map(|instruction| match instruction.operands.as_slice() {
                [Operand::IdRef(id), Operand::LiteralString(name)]
                    if instruction.class.opcode == Op::Name && name == wanted =>
                {
                    Some(*id)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing OpName {wanted:?}"))
    }

    fn function_index(module: &Module, function: Word) -> usize {
        module
            .functions
            .iter()
            .position(|definition| {
                definition.def.as_ref().and_then(|def| def.result_id) == Some(function)
            })
            .unwrap()
    }

    fn block_index(module: &Module, function: usize, block: Word) -> usize {
        module.functions[function]
            .blocks
            .iter()
            .position(|value| value.label.as_ref().and_then(|label| label.result_id) == Some(block))
            .unwrap()
    }

    fn analyze_module(module: Module, facts: &[(Word, Word)]) -> FragmentControl {
        let sidecar = crate::emit_sidecar::EmitSidecar {
            uniform_value_facts: facts
                .iter()
                .map(|&(function, value)| crate::emit_sidecar::UniformValueFact { function, value })
                .collect(),
            ..crate::emit_sidecar::EmitSidecar::default()
        };
        let ctx = Ctx::with_options_and_sidecar(
            module,
            sidecar,
            Stage::Fragment,
            TransformOptions::default(),
        );
        analyze(&ctx).unwrap()
    }

    fn status(
        control: &FragmentControl,
        module: &Module,
        function: Word,
        block: Word,
    ) -> ControlStatus {
        let function = function_index(module, function);
        let block = block_index(module, function, block);
        control.status(function, block)
    }

    const PREAMBLE: &str = r#"
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %flat_input %position
OpExecutionMode %main OriginUpperLeft
OpDecorate %flat_input Location 0
OpDecorate %flat_input Flat
OpDecorate %position BuiltIn FragCoord
OpName %main "entry"
OpName %entry "entry_block"
OpName %then "then_block"
OpName %else "else_block"
OpName %merge "merge_block"
OpName %flat_input "flat_input"
OpName %position "position"
OpName %flat_cond "flat_cond"
OpName %varying_cond "varying_cond"
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%float = OpTypeFloat 32
%v4float = OpTypeVector %float 4
%input_float = OpTypePointer Input %float
%input_v4float = OpTypePointer Input %v4float
%float_0 = OpConstant %float 0
%flat_input = OpVariable %input_float Input
%position = OpVariable %input_v4float Input
"#;

    #[test]
    fn structured_merge_reconverges_after_nonuniform_selection_and_flat_selection_is_uniform() {
        let selection = |loads: &str, condition: &str| {
            format!(
                "{PREAMBLE}
OpName %varying \"varying_value\"
%main = OpFunction %void None %fn
%entry = OpLabel
{loads}
OpSelectionMerge %merge None
OpBranchConditional {condition} %then %else
%then = OpLabel
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
OpReturn
OpFunctionEnd
"
            )
        };

        let flat_source = selection(
            "%flat = OpLoad %float %flat_input\n%flat_cond = OpFOrdGreaterThan %bool %flat %float_0",
            "%flat_cond",
        );
        let Some(flat_module) = assemble(&flat_source) else {
            return;
        };
        let main = named_id(&flat_module, "entry");
        let then = named_id(&flat_module, "then_block");
        let merge = named_id(&flat_module, "merge_block");
        let flat_control = analyze_module(flat_module.clone(), &[]);
        assert_eq!(
            status(&flat_control, &flat_module, main, then),
            ControlStatus::Uniform
        );
        assert_eq!(
            status(&flat_control, &flat_module, main, merge),
            ControlStatus::Uniform
        );

        let varying_source = selection(
            "%pos = OpLoad %v4float %position\n%varying = OpCompositeExtract %float %pos 0\n%varying_cond = OpFOrdGreaterThan %bool %varying %float_0",
            "%varying_cond",
        );
        let Some(varying_module) = assemble(&varying_source) else {
            return;
        };
        let main = named_id(&varying_module, "entry");
        let then = named_id(&varying_module, "then_block");
        let else_block = named_id(&varying_module, "else_block");
        let merge = named_id(&varying_module, "merge_block");
        let varying = named_id(&varying_module, "varying_value");
        let varying_control = analyze_module(varying_module.clone(), &[]);
        assert_eq!(
            status(&varying_control, &varying_module, main, then),
            ControlStatus::NonUniform
        );
        assert_eq!(
            status(&varying_control, &varying_module, main, else_block),
            ControlStatus::NonUniform
        );
        assert_eq!(
            status(&varying_control, &varying_module, main, merge),
            ControlStatus::Uniform
        );

        let uniform_position = analyze_module(varying_module.clone(), &[(main, varying)]);
        assert_eq!(
            status(&uniform_position, &varying_module, main, then),
            ControlStatus::Uniform
        );
    }

    #[test]
    fn phi_uniformity_depends_on_its_incoming_control_edges() {
        for (varying, same_source, expected) in [
            (true, false, ControlStatus::NonUniform),
            (false, false, ControlStatus::Uniform),
            (true, true, ControlStatus::Uniform),
        ] {
            let input = if varying {
                "%position_value = OpLoad %v4float %position\n\
                 %input = OpCompositeExtract %float %position_value 0"
            } else {
                "%input = OpLoad %float %flat_input"
            };
            let right = if same_source { "%true" } else { "%false" };
            let Some(module) = assemble(&format!(
                "{PREAMBLE}
OpName %target \"target\"
%true = OpConstantTrue %bool
%false = OpConstantFalse %bool
%main = OpFunction %void None %fn
%entry = OpLabel
{input}
%condition = OpFOrdGreaterThan %bool %input %float_0
OpSelectionMerge %merge None
OpBranchConditional %condition %then %else
%then = OpLabel
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%selected = OpPhi %bool %true %then {right} %else
OpSelectionMerge %done None
OpBranchConditional %selected %target %done
%target = OpLabel
OpBranch %done
%done = OpLabel
OpReturn
OpFunctionEnd
"
            )) else {
                return;
            };
            let main = named_id(&module, "entry");
            let target = named_id(&module, "target");
            let control = analyze_module(module.clone(), &[]);
            assert_eq!(
                status(&control, &module, main, target),
                expected,
                "varying={varying}, same_source={same_source}"
            );
        }
    }

    #[test]
    fn selected_entry_analysis_is_authoritative_before_op_entry_point_finalization() {
        let Some(module) = assemble(&format!(
            "{PREAMBLE}
%main = OpFunction %void None %fn
%entry = OpLabel
%flat = OpLoad %float %flat_input
%flat_cond = OpFOrdGreaterThan %bool %flat %float_0
OpSelectionMerge %merge None
OpBranchConditional %flat_cond %then %else
%then = OpLabel
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
OpReturn
OpFunctionEnd
"
        )) else {
            return;
        };
        let main = named_id(&module, "entry");
        let then = named_id(&module, "then_block");
        let main_index = function_index(&module, main);
        let mut ctx = Ctx::with_options_and_sidecar(
            module,
            crate::emit_sidecar::EmitSidecar::default(),
            Stage::Fragment,
            TransformOptions::default(),
        );
        // The native emitter has not synthesized OpEntryPoint when pre-finalize passes run.
        ctx.module.entry_points.clear();
        let without_entry = analyze(&ctx).unwrap();
        assert_eq!(
            without_entry.status(main_index, block_index(&ctx.module, main_index, then)),
            ControlStatus::NotReachable
        );
        let selected = analyze_entry(&ctx, main_index).unwrap();
        assert_eq!(
            selected.status(main_index, block_index(&ctx.module, main_index, then)),
            ControlStatus::Uniform
        );
    }

    #[test]
    fn uniform_loop_body_is_uniform_and_varying_loop_rejoins_at_its_merge() {
        let loop_body = |loads: &str, condition: &str| {
            format!(
                "{PREAMBLE}
OpName %body \"body\"
OpName %continue \"continue\"
%main = OpFunction %void None %fn
%entry = OpLabel
{loads}
OpBranch %header
%header = OpLabel
OpLoopMerge %merge %continue None
OpBranchConditional {condition} %body %merge
%body = OpLabel
OpBranch %continue
%continue = OpLabel
OpBranch %header
%merge = OpLabel
OpReturn
OpFunctionEnd
"
            )
        };
        let flat_source = loop_body(
            "%flat = OpLoad %float %flat_input\n%flat_cond = OpFOrdGreaterThan %bool %flat %float_0",
            "%flat_cond",
        );
        let Some(flat_module) = assemble(&flat_source) else {
            return;
        };
        let flat_main = named_id(&flat_module, "entry");
        let flat_cond = named_id(&flat_module, "flat_cond");
        let flat_control = analyze_module(flat_module.clone(), &[(flat_main, flat_cond)]);
        let flat_body = named_id(&flat_module, "body");
        let flat_merge = named_id(&flat_module, "merge_block");
        assert_eq!(
            status(&flat_control, &flat_module, flat_main, flat_body),
            ControlStatus::Uniform
        );
        assert_eq!(
            status(&flat_control, &flat_module, flat_main, flat_merge),
            ControlStatus::Uniform
        );

        let varying_source = loop_body(
            "%pos = OpLoad %v4float %position\n%varying = OpCompositeExtract %float %pos 0\n%varying_cond = OpFOrdGreaterThan %bool %varying %float_0",
            "%varying_cond",
        );
        let Some(varying_module) = assemble(&varying_source) else {
            return;
        };
        let varying_main = named_id(&varying_module, "entry");
        let varying_control = analyze_module(varying_module.clone(), &[]);
        let varying_body = named_id(&varying_module, "body");
        let varying_merge = named_id(&varying_module, "merge_block");
        assert_eq!(
            status(
                &varying_control,
                &varying_module,
                varying_main,
                varying_body
            ),
            ControlStatus::NonUniform
        );
        assert_eq!(
            status(
                &varying_control,
                &varying_module,
                varying_main,
                varying_merge
            ),
            ControlStatus::Uniform
        );
    }

    #[test]
    fn unannotated_loop_induction_is_uniform_only_with_uniform_bound_and_step() {
        for (bound, step, expected) in [
            ("%float_2", "%float_1", ControlStatus::Uniform),
            ("%float_2", "%flat", ControlStatus::Uniform),
            ("%varying", "%float_1", ControlStatus::NonUniform),
            ("%float_2", "%varying", ControlStatus::NonUniform),
        ] {
            let Some(module) = assemble(&format!(
                "{PREAMBLE}
OpName %body \"body\"
OpName %iteration \"iteration\"
OpName %accumulated \"accumulated\"
%float_1 = OpConstant %float 1
%float_2 = OpConstant %float 2
%main = OpFunction %void None %fn
%entry = OpLabel
%pos = OpLoad %v4float %position
%varying = OpCompositeExtract %float %pos 0
%flat = OpLoad %float %flat_input
OpBranch %header
%header = OpLabel
%iteration = OpPhi %float %float_0 %entry %next %continue
%accumulated = OpPhi %float %float_0 %entry %varying %continue
%again = OpFOrdLessThan %bool %iteration {bound}
OpLoopMerge %merge %continue None
OpBranchConditional %again %body %merge
%body = OpLabel
OpBranch %continue
%continue = OpLabel
%next = OpFAdd %float %iteration {step}
OpBranch %header
%merge = OpLabel
OpReturn
OpFunctionEnd
"
            )) else {
                return;
            };
            let main = named_id(&module, "entry");
            let body = named_id(&module, "body");
            let control = analyze_module(module.clone(), &[]);
            assert_eq!(
                status(&control, &module, main, body),
                expected,
                "bound={bound}, step={step}"
            );
            let function = function_index(&module, main);
            assert!(!control.value_is_uniform(function, named_id(&module, "accumulated")));
            assert_eq!(
                control.value_is_uniform(function, named_id(&module, "iteration")),
                expected == ControlStatus::Uniform,
                "bound={bound}, step={step}"
            );
        }
    }

    #[test]
    fn nonuniform_demote_taints_the_reconverged_continuation() {
        let Some(module) = assemble(&format!(
            "{PREAMBLE}
%main = OpFunction %void None %fn
%entry = OpLabel
%pos = OpLoad %v4float %position
%varying = OpCompositeExtract %float %pos 0
%varying_cond = OpFOrdGreaterThan %bool %varying %float_0
OpSelectionMerge %merge None
OpBranchConditional %varying_cond %then %else
%then = OpLabel
OpDemoteToHelperInvocation
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
OpReturn
OpFunctionEnd
"
        )) else {
            return;
        };
        let main = named_id(&module, "entry");
        let merge = named_id(&module, "merge_block");
        let control = analyze_module(module.clone(), &[]);
        assert_eq!(
            status(&control, &module, main, merge),
            ControlStatus::PartialDemote
        );
    }

    #[test]
    fn an_early_return_keeps_every_continuation_control_dependent_on_the_branch() {
        let Some(module) = assemble(&format!(
            "{PREAMBLE}
%main = OpFunction %void None %fn
%entry = OpLabel
%pos = OpLoad %v4float %position
%varying = OpCompositeExtract %float %pos 0
%condition = OpFOrdGreaterThan %bool %varying %float_0
OpSelectionMerge %merge None
OpBranchConditional %condition %then %else
%then = OpLabel
OpReturn
%else = OpLabel
OpBranch %merge
%merge = OpLabel
OpReturn
OpFunctionEnd
"
        )) else {
            return;
        };
        let main = named_id(&module, "entry");
        let merge = named_id(&module, "merge_block");
        let control = analyze_module(module.clone(), &[]);
        assert_eq!(
            status(&control, &module, main, merge),
            ControlStatus::NonUniform
        );
    }

    #[test]
    fn every_fragment_entry_is_analyzed_and_other_execution_models_are_ignored() {
        let source = r#"
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main_a "a" %flat_input
OpEntryPoint Fragment %main_b "b" %position
OpEntryPoint GLCompute %main_c "c"
OpExecutionMode %main_a OriginUpperLeft
OpExecutionMode %main_b OriginUpperLeft
OpExecutionMode %main_c LocalSize 1 1 1
OpDecorate %flat_input Flat
OpDecorate %position BuiltIn FragCoord
OpName %main_a "entry_a"
OpName %a_entry "a_entry"
OpName %a_then "a_then"
OpName %a_merge "a_merge"
OpName %main_b "entry_b"
OpName %b_entry "b_entry"
OpName %b_then "b_then"
OpName %b_merge "b_merge"
OpName %main_c "entry_c"
OpName %c_entry "c_entry"
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%float = OpTypeFloat 32
%v4float = OpTypeVector %float 4
%input_float = OpTypePointer Input %float
%input_v4float = OpTypePointer Input %v4float
%float_0 = OpConstant %float 0
%flat_input = OpVariable %input_float Input
%position = OpVariable %input_v4float Input
%main_a = OpFunction %void None %fn
%a_entry = OpLabel
%flat = OpLoad %float %flat_input
%a_cond = OpFOrdGreaterThan %bool %flat %float_0
OpSelectionMerge %a_merge None
OpBranchConditional %a_cond %a_then %a_merge
%a_then = OpLabel
OpBranch %a_merge
%a_merge = OpLabel
OpReturn
OpFunctionEnd
%main_b = OpFunction %void None %fn
%b_entry = OpLabel
%pos = OpLoad %v4float %position
%varying = OpCompositeExtract %float %pos 0
%b_cond = OpFOrdGreaterThan %bool %varying %float_0
OpSelectionMerge %b_merge None
OpBranchConditional %b_cond %b_then %b_merge
%b_then = OpLabel
OpBranch %b_merge
%b_merge = OpLabel
OpReturn
OpFunctionEnd
%main_c = OpFunction %void None %fn
%c_entry = OpLabel
OpReturn
OpFunctionEnd
"#;
        let Some(module) = assemble(source) else {
            return;
        };
        let entry_a = named_id(&module, "entry_a");
        let entry_b = named_id(&module, "entry_b");
        let entry_c = named_id(&module, "entry_c");
        let control = analyze_module(module.clone(), &[]);
        assert_eq!(
            status(&control, &module, entry_a, named_id(&module, "a_then")),
            ControlStatus::Uniform
        );
        assert_eq!(
            status(&control, &module, entry_b, named_id(&module, "b_then")),
            ControlStatus::NonUniform
        );
        assert_eq!(
            status(&control, &module, entry_c, named_id(&module, "c_entry")),
            ControlStatus::NotReachable
        );
    }

    #[test]
    fn a_helper_inherits_its_call_sites_but_a_nonuniform_call_site_cannot_be_promoted() {
        let source = r#"
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %flat_input %position
OpExecutionMode %main OriginUpperLeft
OpDecorate %flat_input Flat
OpDecorate %position BuiltIn FragCoord
OpName %main "entry"
OpName %entry "entry_block"
OpName %uniform_arm "uniform_arm"
OpName %varying_arm "varying_arm"
OpName %merge "merge_block"
OpName %helper "helper"
OpName %helper_entry "helper_entry"
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%float = OpTypeFloat 32
%v4float = OpTypeVector %float 4
%input_float = OpTypePointer Input %float
%input_v4float = OpTypePointer Input %v4float
%float_0 = OpConstant %float 0
%flat_input = OpVariable %input_float Input
%position = OpVariable %input_v4float Input
%main = OpFunction %void None %fn
%entry = OpLabel
%flat = OpLoad %float %flat_input
OpSelectionMerge %merge None
OpBranchConditional %flat %uniform_arm %varying_arm
%uniform_arm = OpLabel
%uniform_call = OpFunctionCall %void %helper
OpBranch %merge
%varying_arm = OpLabel
%pos = OpLoad %v4float %position
%varying = OpCompositeExtract %float %pos 0
%varying_cond = OpFOrdGreaterThan %bool %varying %float_0
OpSelectionMerge %merge None
OpBranchConditional %varying_cond %uniform_call_site %varying_skip
%uniform_call_site = OpLabel
%second_call = OpFunctionCall %void %helper
OpBranch %merge
%varying_skip = OpLabel
OpBranch %merge
%merge = OpLabel
OpReturn
OpFunctionEnd
%helper = OpFunction %void None %fn
%helper_entry = OpLabel
OpReturn
OpFunctionEnd
"#;
        let Some(module) = assemble(source) else {
            return;
        };
        let main = named_id(&module, "entry");
        let helper = named_id(&module, "helper");
        let control = analyze_module(module.clone(), &[]);
        let helper_entry = named_id(&module, "helper_entry");
        assert_eq!(
            status(&control, &module, helper, helper_entry),
            ControlStatus::NonUniform
        );
        assert_eq!(
            status(&control, &module, main, named_id(&module, "entry_block")),
            ControlStatus::Uniform
        );
    }

    #[test]
    fn mixed_call_sites_are_specialized_before_fragment_control_analysis() {
        let source = r#"
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %flat_input %position
OpExecutionMode %main OriginUpperLeft
OpDecorate %flat_input Flat
OpDecorate %position BuiltIn FragCoord
OpName %main "entry"
OpName %entry "entry_block"
OpName %uniform_arm "uniform_arm"
OpName %varying_arm "varying_arm"
OpName %varying_call "varying_call"
OpName %varying_skip "varying_skip"
OpName %merge "merge_block"
OpName %varying "varying_value"
OpName %helper "helper"
OpName %helper_entry "helper_entry"
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%float = OpTypeFloat 32
%v4float = OpTypeVector %float 4
%input_float = OpTypePointer Input %float
%input_v4float = OpTypePointer Input %v4float
%float_0 = OpConstant %float 0
%flat_input = OpVariable %input_float Input
%position = OpVariable %input_v4float Input
%main = OpFunction %void None %fn
%entry = OpLabel
%flat = OpLoad %float %flat_input
OpSelectionMerge %merge None
OpBranchConditional %flat %uniform_arm %varying_arm
%uniform_arm = OpLabel
%uniform_call = OpFunctionCall %void %helper
OpBranch %merge
%varying_arm = OpLabel
%pos = OpLoad %v4float %position
%varying = OpCompositeExtract %float %pos 0
%varying_cond = OpFOrdGreaterThan %bool %varying %float_0
OpSelectionMerge %merge None
OpBranchConditional %varying_cond %varying_call %varying_skip
%varying_call = OpLabel
%varying_call_result = OpFunctionCall %void %helper
OpBranch %merge
%varying_skip = OpLabel
OpBranch %merge
%merge = OpLabel
OpReturn
OpFunctionEnd
%helper = OpFunction %void None %fn
%helper_entry = OpLabel
%helper_flat = OpLoad %float %flat_input
OpReturn
OpFunctionEnd
"#;
        let Some(module) = assemble(source) else {
            return;
        };
        let main = named_id(&module, "entry");
        let helper = named_id(&module, "helper");
        let before = analyze_module(module.clone(), &[]);
        assert_eq!(
            status(&before, &module, helper, named_id(&module, "helper_entry")),
            ControlStatus::NonUniform
        );

        let mut ctx = Ctx::with_options_and_sidecar(
            module.clone(),
            crate::emit_sidecar::EmitSidecar::default(),
            Stage::Fragment,
            TransformOptions::default(),
        );
        let main_index = function_index(&ctx.module, main);
        prepare_fragment_control(&mut ctx, main_index).unwrap();
        let after = analyze(&ctx).unwrap();
        assert_eq!(
            status(
                &after,
                &ctx.module,
                main,
                named_id(&ctx.module, "uniform_arm")
            ),
            ControlStatus::Uniform
        );
        assert_eq!(
            status(
                &after,
                &ctx.module,
                main,
                named_id(&ctx.module, "varying_call")
            ),
            ControlStatus::NonUniform
        );
        assert_eq!(
            status(
                &after,
                &ctx.module,
                helper,
                named_id(&ctx.module, "helper_entry")
            ),
            ControlStatus::NotReachable
        );
        let main_index = function_index(&ctx.module, main);
        assert!(ctx.module.functions[main_index]
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .all(|instruction| instruction.class.opcode != Op::FunctionCall));
        for block in ["uniform_arm", "varying_call"] {
            let block = block_index(&ctx.module, main_index, named_id(&ctx.module, block));
            assert!(
                ctx.module.functions[main_index].blocks[block]
                    .instructions
                    .iter()
                    .any(|instruction| instruction.class.opcode == Op::Load),
                "helper body was not cloned into {block}"
            );
        }
    }

    #[test]
    fn inlined_air_is_uniform_assertions_are_recorded_per_call_argument() {
        let source = r#"
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %flat_input %position
OpExecutionMode %main OriginUpperLeft
OpDecorate %flat_input Flat
OpDecorate %position BuiltIn FragCoord
OpName %main "entry"
OpName %entry "entry_block"
OpName %flat "flat"
OpName %uniform_arm "uniform_arm"
OpName %varying_arm "varying_arm"
OpName %varying_call "varying_call"
OpName %varying_skip "varying_skip"
OpName %merge "merge_block"
OpName %varying "varying_value"
OpName %helper "helper"
OpName %helper_entry "helper_entry"
OpName %air_is_uniform "air.is_uniform.f32"
%void = OpTypeVoid
%void_fn = OpTypeFunction %void
%bool = OpTypeBool
%bool_float_fn = OpTypeFunction %bool %float
%void_float_fn = OpTypeFunction %void %float
%float = OpTypeFloat 32
%v4float = OpTypeVector %float 4
%input_float = OpTypePointer Input %float
%input_v4float = OpTypePointer Input %v4float
%float_0 = OpConstant %float 0
%flat_input = OpVariable %input_float Input
%position = OpVariable %input_v4float Input
%main = OpFunction %void None %void_fn
%entry = OpLabel
%flat = OpLoad %float %flat_input
OpSelectionMerge %merge None
OpBranchConditional %flat %uniform_arm %varying_arm
%uniform_arm = OpLabel
%uniform_call = OpFunctionCall %void %helper %flat
OpBranch %merge
%varying_arm = OpLabel
%pos = OpLoad %v4float %position
%varying = OpCompositeExtract %float %pos 0
%varying_cond = OpFOrdGreaterThan %bool %varying %float_0
OpSelectionMerge %merge None
OpBranchConditional %varying_cond %varying_call %varying_skip
%varying_call = OpLabel
%varying_helper_call = OpFunctionCall %void %helper %varying
OpBranch %merge
%varying_skip = OpLabel
OpBranch %merge
%merge = OpLabel
OpReturn
OpFunctionEnd
%helper = OpFunction %void None %void_float_fn
%helper_value = OpFunctionParameter %float
%helper_entry = OpLabel
%asserted = OpFunctionCall %bool %air_is_uniform %helper_value
OpReturn
OpFunctionEnd
%air_is_uniform = OpFunction %bool None %bool_float_fn
OpFunctionEnd
"#;
        let Some(module) = assemble(source) else {
            return;
        };
        let flat = named_id(&module, "flat");
        let varying = named_id(&module, "varying_value");
        let main = named_id(&module, "entry");
        let mut ctx = Ctx::with_options_and_sidecar(
            module,
            crate::emit_sidecar::EmitSidecar::default(),
            Stage::Fragment,
            TransformOptions::default(),
        );
        // The native emitter has not synthesized the final OpEntryPoint yet when this preparation
        // runs; the selected entry index is the authoritative anchor in that phase.
        ctx.module.entry_points.clear();
        let main_index = function_index(&ctx.module, main);
        prepare_fragment_control(&mut ctx, main_index).unwrap();
        ctx.phase_value_types = Some(crate::passes::function_value_types(&ctx, main_index));
        crate::passes::lower_air_calls(&mut ctx, main_index).unwrap();
        let facts = ctx
            .emit_sidecar
            .uniform_value_facts
            .iter()
            .map(|fact| (fact.function, fact.value))
            .collect::<HashSet<_>>();
        assert_eq!(facts, HashSet::from([(main, flat), (main, varying)]));
    }
}
