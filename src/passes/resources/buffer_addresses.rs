use super::*;

/// Retract unused synthetic address reads left after opaque resource helpers become descriptors.
pub(in crate::passes) fn prune_unused_buffer_address_scaffolding(ctx: &mut Ctx) -> bool {
    let mut bindings = HashMap::new();
    let mut sets = HashMap::new();
    for annotation in &ctx.module.annotations {
        match annotation.operands.as_slice() {
            [Operand::IdRef(id), Operand::Decoration(Decoration::Binding), Operand::LiteralBit32(binding)] =>
            {
                bindings.insert(*id, *binding);
            }
            [Operand::IdRef(id), Operand::Decoration(Decoration::DescriptorSet), Operand::LiteralBit32(set)] =>
            {
                sets.insert(*id, *set);
            }
            _ => {}
        }
    }
    let mut pointers = ctx
        .module
        .types_global_values
        .iter()
        .filter_map(|inst| {
            let id = inst.result_id?;
            (inst.class.opcode == Op::Variable
                && inst.operands.first()
                    == Some(&Operand::StorageClass(StorageClass::StorageBuffer))
                && sets.get(&id) == Some(&ctx.descriptor_layout.set)
                && bindings
                    .get(&id)
                    .is_some_and(|binding| ctx.descriptor_layout.synthetic.contains(*binding)))
            .then_some(id)
        })
        .collect::<HashSet<_>>();
    if pointers.is_empty() {
        return false;
    }
    let mut candidates = pointers.clone();
    loop {
        let before = candidates.len();
        for inst in ctx
            .module
            .functions
            .iter()
            .flat_map(|function| function.all_inst_iter())
        {
            let Some(id) = inst.result_id else { continue };
            let base_is_table = matches!(inst.operands.first(), Some(Operand::IdRef(base)) if pointers.contains(base));
            if matches!(
                inst.class.opcode,
                Op::AccessChain | Op::InBoundsAccessChain | Op::CopyObject
            ) && base_is_table
            {
                pointers.insert(id);
                candidates.insert(id);
            } else if inst.class.opcode == Op::Load && base_is_table && inst.operands.len() == 1 {
                // Only the generated plain readonly table loads qualify, never volatile/device reads.
                candidates.insert(id);
            } else if matches!(
                inst.class.opcode,
                Op::CopyObject
                    | Op::Bitcast
                    | Op::UConvert
                    | Op::SConvert
                    | Op::ShiftLeftLogical
                    | Op::ShiftRightLogical
                    | Op::BitwiseOr
                    | Op::BitwiseAnd
                    | Op::CompositeConstruct
                    | Op::CompositeExtract
                    | Op::VectorShuffle
            ) && inst.operands.iter().any(
                |operand| matches!(operand, Operand::IdRef(input) if candidates.contains(input)),
            ) {
                candidates.insert(id);
            }
        }
        if candidates.len() == before {
            break;
        }
    }
    // Keep every other value rooted: this cleanup is limited to address scaffolding, not a new
    // whole-shader optimization. Live address consumers keep the entire table chain through DCE.
    let preserved = ctx
        .module
        .all_inst_iter()
        .filter_map(|inst| inst.result_id)
        .filter(|id| !candidates.contains(id))
        .collect();
    crate::native::eliminate_dead_values_module(&mut ctx.module, &preserved)
}

/// Maximum number of unique registry guard sites that emit the full per-row `RegistryV3` scan
/// loop. Above this threshold, RADV's mandatory `nir_inline_functions` expands each call into 10
/// basic blocks with a loop back-edge and triggers quadratic `aco::spill` memory blowup on giant
/// BDA kernels (e.g. Blender Cycles `shade_light`/`shade_background`/`shade_surface`). Shaders
/// above this threshold validate the `RegistryV3` header once in the entry block and check
/// `header_ok && address != 0 && size <= u64::MAX - address` inline at each access.
pub(in crate::passes) const REGISTRY_LOOP_GUARD_LIMIT: usize = 64;

/// Coalesce dominated registry guards whose `(base, [offset, offset + size), access)` range is
/// mathematically subsumed by an earlier dominating guard on the same canonical address expression.
/// Returns `guard_id -> dominating_guard_id` for every subsumed guard.
fn coalesce_dominated_registry_guards(
    ctx: &Ctx,
    entry_idx: usize,
    guards: &[crate::emit_sidecar::BufferRegistryGuard],
) -> HashMap<Word, Word> {
    if guards.len() < 2 {
        return HashMap::new();
    }
    let guard_map: HashMap<Word, &crate::emit_sidecar::BufferRegistryGuard> =
        guards.iter().map(|g| (g.id, g)).collect();
    let mut const_u64: HashMap<Word, u64> = HashMap::new();
    for inst in ctx
        .module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
    {
        let Some(id) = inst.result_id else { continue };
        match inst.class.opcode {
            Op::Constant => match inst.operands.first() {
                Some(Operand::LiteralBit64(v)) => {
                    const_u64.insert(id, *v);
                }
                Some(Operand::LiteralBit32(v)) => {
                    const_u64.insert(id, u64::from(*v));
                }
                _ => {}
            },
            Op::ConstantNull => {
                const_u64.insert(id, 0);
            }
            _ => {}
        }
    }

    // Structural value numbering for pure integer address expressions so duplicate
    // `materialize_device_address` sums (`base + idx * stride + const_off`) share a canonical base.
    // Synthetic canonical ids live in a separate namespace (`VnId::Synth`) from SSA ids and every
    // key includes the instruction result type so distinct integer bit-widths or offsets never
    // alias in `expr_vn`.
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Ord, PartialOrd)]
    enum VnId {
        Ssa(Word),
        Synth(u32),
    }

    #[derive(Clone, Debug, Eq, Hash, PartialEq)]
    enum AddrKey {
        Add(Word, VnId, VnId),
        BasePlusOff(Word, VnId, u64),
        Mul(Word, VnId, VnId),
        SConvert(Word, VnId),
        UConvert(Word, VnId),
    }

    let func = &ctx.module.functions[entry_idx];
    let mut next_synth = 0u32;
    let mut expr_vn: HashMap<AddrKey, VnId> = HashMap::new();
    let mut exact_vn: HashMap<Word, VnId> = HashMap::new();
    let mut val_rep: HashMap<Word, (VnId, u64)> = HashMap::new();
    let mut guard_sites: Vec<(usize, usize, Word, VnId, u64, u64, u64)> = Vec::new();

    let mut intern = |key: AddrKey| -> VnId {
        *expr_vn.entry(key).or_insert_with(|| {
            let id = VnId::Synth(next_synth);
            next_synth += 1;
            id
        })
    };
    let resolve_exact = |id: Word, exact_vn: &HashMap<Word, VnId>| -> VnId {
        exact_vn.get(&id).copied().unwrap_or(VnId::Ssa(id))
    };
    let resolve_base_off =
        |id: Word, val_rep: &HashMap<Word, (VnId, u64)>| -> (VnId, u64) {
            val_rep.get(&id).copied().unwrap_or((VnId::Ssa(id), 0))
        };

    for (bi, block) in func.blocks.iter().enumerate() {
        for (ii, inst) in block.instructions.iter().enumerate() {
            let Some(res) = inst.result_id else { continue };
            if let Some(guard) = guard_map.get(&res) {
                let (base, off) = resolve_base_off(guard.address, &val_rep);
                guard_sites.push((bi, ii, res, base, off, guard.size, guard.access));
                continue;
            }
            let Some(res_ty) = inst.result_type else {
                continue;
            };
            match inst.class.opcode {
                Op::CopyObject => {
                    if let Some(Operand::IdRef(src)) = inst.operands.first() {
                        let ex = resolve_exact(*src, &exact_vn);
                        let rep = resolve_base_off(*src, &val_rep);
                        exact_vn.insert(res, ex);
                        val_rep.insert(res, rep);
                    }
                }
                Op::SConvert | Op::UConvert => {
                    if let Some(Operand::IdRef(src)) = inst.operands.first() {
                        let s = resolve_exact(*src, &exact_vn);
                        let key = if inst.class.opcode == Op::SConvert {
                            AddrKey::SConvert(res_ty, s)
                        } else {
                            AddrKey::UConvert(res_ty, s)
                        };
                        let c = intern(key);
                        exact_vn.insert(res, c);
                        val_rep.insert(res, (c, 0));
                    }
                }
                Op::IMul => {
                    if let [Operand::IdRef(a), Operand::IdRef(b)] = inst.operands.as_slice() {
                        let ca = resolve_exact(*a, &exact_vn);
                        let cb = resolve_exact(*b, &exact_vn);
                        let (lo, hi) = if ca <= cb { (ca, cb) } else { (cb, ca) };
                        let c = intern(AddrKey::Mul(res_ty, lo, hi));
                        exact_vn.insert(res, c);
                        val_rep.insert(res, (c, 0));
                    }
                }
                Op::IAdd => {
                    if let [Operand::IdRef(a), Operand::IdRef(b)] = inst.operands.as_slice() {
                        let (ba, oa) = resolve_base_off(*a, &val_rep);
                        let (bb, ob) = resolve_base_off(*b, &val_rep);
                        if let Some(&cb) = const_u64.get(b) {
                            if cb <= 1_048_576 {
                                if let Some(total) = oa.checked_add(cb) {
                                    if total <= 1_048_576 {
                                        let ex = if total == 0 {
                                            ba
                                        } else {
                                            intern(AddrKey::BasePlusOff(res_ty, ba, total))
                                        };
                                        exact_vn.insert(res, ex);
                                        val_rep.insert(res, (ba, total));
                                        continue;
                                    }
                                }
                            }
                        }
                        if let Some(&ca) = const_u64.get(a) {
                            if ca <= 1_048_576 {
                                if let Some(total) = ob.checked_add(ca) {
                                    if total <= 1_048_576 {
                                        let ex = if total == 0 {
                                            bb
                                        } else {
                                            intern(AddrKey::BasePlusOff(res_ty, bb, total))
                                        };
                                        exact_vn.insert(res, ex);
                                        val_rep.insert(res, (bb, total));
                                        continue;
                                    }
                                }
                            }
                        }
                        // Fold `(base + const_off) + dyn_term` -> `(Synth(base + dyn_term), const_off)`.
                        let (lo, hi) = if ba <= bb { (ba, bb) } else { (bb, ba) };
                        let sum_base = intern(AddrKey::Add(res_ty, lo, hi));
                        let total_off = oa.checked_add(ob).filter(|&t| t <= 1_048_576);
                        if let Some(total_off) = total_off {
                            let ex = if total_off == 0 {
                                sum_base
                            } else {
                                intern(AddrKey::BasePlusOff(res_ty, sum_base, total_off))
                            };
                            exact_vn.insert(res, ex);
                            val_rep.insert(res, (sum_base, total_off));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if guard_sites.len() < 2 {
        return HashMap::new();
    }
    let dom = crate::passes::spirv_cfg::BlockDominance::of(&func.blocks);
    let mut by_base: HashMap<VnId, Vec<(usize, usize, Word, u64, u64, u64)>> = HashMap::new();
    let mut subsumed: HashMap<Word, Word> = HashMap::new();
    for (bi, ii, id, base, off, size, access) in guard_sites {
        let entry = by_base.entry(base).or_default();
        let dominator = entry.iter().find_map(|&(dbi, dii, did, doff, dsize, daccess)| {
            let dominates = if dbi == bi {
                dii < ii
            } else {
                dom.dominates(dbi, bi)
            };
            if !dominates || (daccess & access) != access || doff > off {
                return None;
            }
            let delta = off - doff;
            if delta.checked_add(size).is_some_and(|need| need <= dsize) {
                Some(did)
            } else {
                None
            }
        });
        if let Some(dom_id) = dominator {
            subsumed.insert(id, dom_id);
        } else {
            entry.push((bi, ii, id, off, size, access));
        }
    }
    subsumed
}
pub(in crate::passes) fn lower_buffer_address_facts(
    ctx: &mut Ctx,
    entry_idx: usize,
    stage: Stage,
    frag: Option<&FragMeta>,
    vert: Option<&VertMeta>,
    kern: Option<&KernMeta>,
) -> Result<(), String> {
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    enum Field {
        Address,
        Length,
        Access,
    }

    impl Field {
        fn vector_offset(self) -> u32 {
            match self {
                Self::Address => 0,
                Self::Length => 32,
                Self::Access => 64,
            }
        }
    }

    let mut facts = ctx
        .emit_sidecar
        .buffer_address_words
        .iter()
        .map(|fact| (fact.id, (fact.param_index, Field::Address, fact.component)))
        .chain(ctx.emit_sidecar.buffer_range_words.iter().map(|fact| {
            let field = match fact.field {
                crate::emit_sidecar::BufferRangeField::Length => Field::Length,
                crate::emit_sidecar::BufferRangeField::Access => Field::Access,
            };
            (fact.id, (fact.param_index, field, fact.component))
        }))
        .collect::<HashMap<_, _>>();
    let guards = ctx.emit_sidecar.buffer_registry_guards.clone();
    if facts.is_empty() && guards.is_empty() {
        return Ok(());
    }
    let mut locations = HashMap::new();
    for (id, (param_index, field, component)) in facts.drain() {
        let location = match stage {
            Stage::Fragment => match frag.and_then(|meta| meta.role_of(param_index)) {
                Some(FragRole::Buffer(location)) => Some(*location),
                _ => None,
            },
            Stage::Vertex => match vert.and_then(|meta| meta.role_of(param_index)) {
                Some(VertRole::Buffer(location)) => Some(*location),
                _ => None,
            },
            Stage::Kernel | Stage::Object | Stage::Mesh => {
                let kern = kern.ok_or("buffer-address facts require kernel metadata")?;
                match kern.role_of(param_index) {
                    Some(
                        KernRole::Buffer(location)
                        | KernRole::AccelerationStructureShadow(location)
                        | KernRole::PrimitiveAccelerationStructureShadow(location),
                    ) => Some(*location),
                    _ => kern
                        .function_constant_buffer_locations
                        .get(&param_index)
                        .copied(),
                }
            }
        };
        let Some(location) = location else {
            return Err(format!(
                "buffer-address fact {id} references a kernel parameter without a buffer-backed resource {param_index}"
            ));
        };
        locations.insert(id, (field.vector_offset() + location, component));
    }

    let uint_ty = ctx.ty_uint();
    let vec_ty = ctx.ty_vec_uint(2);
    let array_ty = ctx.module.fresh_id();
    ctx.new_globals.push(type_inst(
        Op::TypeRuntimeArray,
        array_ty,
        vec![Operand::IdRef(vec_ty)],
    ));
    ctx.module.annotations.push(Instruction::new(
        Op::Decorate,
        None,
        None,
        vec![
            Operand::IdRef(array_ty),
            Operand::Decoration(Decoration::ArrayStride),
            Operand::LiteralBit32(std::mem::size_of::<u64>() as u32),
        ],
    ));
    let block_ty = ctx.module.fresh_id();
    ctx.new_globals.push(type_inst(
        Op::TypeStruct,
        block_ty,
        vec![Operand::IdRef(array_ty)],
    ));
    ctx.module.annotations.push(Instruction::new(
        Op::MemberDecorate,
        None,
        None,
        vec![
            Operand::IdRef(block_ty),
            Operand::LiteralBit32(0),
            Operand::Decoration(Decoration::Offset),
            Operand::LiteralBit32(0),
        ],
    ));
    ctx.module.annotations.push(Instruction::new(
        Op::Decorate,
        None,
        None,
        vec![
            Operand::IdRef(block_ty),
            Operand::Decoration(Decoration::Block),
        ],
    ));
    let block_ptr_ty = ctx.ty_ptr(StorageClass::StorageBuffer, block_ty);
    let uint_ptr_ty = ctx.ty_ptr(StorageClass::StorageBuffer, uint_ty);
    let table = ctx.module.fresh_id();
    ctx.new_globals.push(Instruction::new(
        Op::Variable,
        Some(block_ptr_ty),
        Some(table),
        vec![Operand::StorageClass(StorageClass::StorageBuffer)],
    ));
    let layout = ctx.descriptor_layout;
    let occupied = crate::spirv_module::descriptor_bindings_in_set(&ctx.module, layout.set);
    let binding = (layout.synthetic.start..layout.synthetic.end)
        .find(|binding| !occupied.contains(binding))
        .ok_or_else(|| "descriptor binding space exhausted for buffer-address table".to_string())?;
    decorate_binding(&mut ctx.module, table, layout.set, binding);
    ctx.module.annotations.push(Instruction::new(
        Op::Decorate,
        None,
        None,
        vec![
            Operand::IdRef(table),
            Operand::Decoration(Decoration::NonWritable),
        ],
    ));
    ctx.interface_buffer_var(table);
    let subsumed_guards = coalesce_dominated_registry_guards(ctx, entry_idx, &guards);
    let active_guard_count = guards
        .iter()
        .filter(|guard| !subsumed_guards.contains_key(&guard.id))
        .count();
    let use_loop_free_guard = active_guard_count > REGISTRY_LOOP_GUARD_LIMIT;
    let guard_function = (active_guard_count > 0 && !use_loop_free_guard)
        .then(|| super::buffer_registry::registry_guard_function(ctx, table, vec_ty));
    let header_valid_id = use_loop_free_guard.then(|| {
        let header_fn = super::buffer_registry::registry_header_valid_function(ctx, table, vec_ty);
        let boolean = ctx.ty_bool();
        let valid = ctx.module.fresh_id();
        let entry_insts = &mut ctx.module.functions[entry_idx].blocks[0].instructions;
        let insert_at = entry_insts
            .iter()
            .take_while(|inst| inst.class.opcode == Op::Variable)
            .count();
        entry_insts.insert(
            insert_at,
            Instruction::new(
                Op::FunctionCall,
                Some(boolean),
                Some(valid),
                vec![Operand::IdRef(header_fn)],
            ),
        );
        valid
    });
    let guards = guards
        .into_iter()
        .map(|fact| (fact.id, fact))
        .collect::<HashMap<_, _>>();

    let zero = ctx.const_uint(0);
    // `ctx.const_uint` mints a new constant the first time it sees a value, so the order these are
    // requested in is the order they are declared in the emitted module. Taking that order from a
    // hash set would make the same input translate to different bytes on every run.
    let mut distinct_locations = locations.values().map(|(row, _)| *row).collect::<Vec<_>>();
    distinct_locations.sort_unstable();
    distinct_locations.dedup();
    let location_constants = distinct_locations
        .into_iter()
        .map(|location| (location, ctx.const_uint(location)))
        .collect::<HashMap<_, _>>();
    let component_constants = [ctx.const_uint(0), ctx.const_uint(1)];
    let block_count = ctx.module.functions[entry_idx].blocks.len();
    for block_index in 0..block_count {
        let instructions = ctx.module.functions[entry_idx].blocks[block_index]
            .instructions
            .clone();
        let mut rewritten = Vec::with_capacity(instructions.len());
        for inst in instructions {
            let Some(result) = inst.result_id else {
                rewritten.push(inst);
                continue;
            };
            if let Some(guard) = guards.get(&result) {
                let boolean = ctx.ty_bool();
                if let Some(&dom_guard_id) = subsumed_guards.get(&result) {
                    rewritten.push(Instruction::new(
                        Op::CopyObject,
                        Some(boolean),
                        Some(result),
                        vec![Operand::IdRef(dom_guard_id)],
                    ));
                    continue;
                }
                if let Some(header_ok) = header_valid_id {
                    if guard.access == 0 {
                        let denied = ctx.const_bool_of(boolean, false);
                        rewritten.push(Instruction::new(
                            Op::CopyObject,
                            Some(boolean),
                            Some(result),
                            vec![Operand::IdRef(denied)],
                        ));
                    } else {
                        let ulong = ctx.ty_ulong();
                        let zero64 = ctx.const_int_of(ulong, 0);
                        let max64 = ctx.const_int_of(ulong, -1);
                        let size = ctx.const_int_of(ulong, guard.size as i64);
                        let nonzero = ctx.module.fresh_id();
                        rewritten.push(Instruction::new(
                            Op::INotEqual,
                            Some(boolean),
                            Some(nonzero),
                            vec![Operand::IdRef(guard.address), Operand::IdRef(zero64)],
                        ));
                        let max_len = ctx.module.fresh_id();
                        rewritten.push(Instruction::new(
                            Op::ISub,
                            Some(ulong),
                            Some(max_len),
                            vec![Operand::IdRef(max64), Operand::IdRef(guard.address)],
                        ));
                        let no_wrap = ctx.module.fresh_id();
                        rewritten.push(Instruction::new(
                            Op::ULessThanEqual,
                            Some(boolean),
                            Some(no_wrap),
                            vec![Operand::IdRef(size), Operand::IdRef(max_len)],
                        ));
                        let addr_ok = ctx.module.fresh_id();
                        rewritten.push(Instruction::new(
                            Op::LogicalAnd,
                            Some(boolean),
                            Some(addr_ok),
                            vec![Operand::IdRef(nonzero), Operand::IdRef(no_wrap)],
                        ));
                        rewritten.push(Instruction::new(
                            Op::LogicalAnd,
                            Some(boolean),
                            Some(result),
                            vec![Operand::IdRef(header_ok), Operand::IdRef(addr_ok)],
                        ));
                    }
                    continue;
                }
                let ulong = ctx.ty_ulong();
                let size = ctx.const_int_of(ulong, guard.size as i64);
                let access = ctx.const_int_of(ulong, guard.access as i64);
                rewritten.push(Instruction::new(
                    Op::FunctionCall,
                    Some(boolean),
                    Some(result),
                    vec![
                        Operand::IdRef(guard_function.unwrap()),
                        Operand::IdRef(guard.address),
                        Operand::IdRef(size),
                        Operand::IdRef(access),
                    ],
                ));
                continue;
            }
            let Some((row, component)) = locations.get(&result).copied() else {
                rewritten.push(inst);
                continue;
            };
            let pointer = ctx.module.fresh_id();
            rewritten.push(Instruction::new(
                Op::AccessChain,
                Some(uint_ptr_ty),
                Some(pointer),
                vec![
                    Operand::IdRef(table),
                    Operand::IdRef(zero),
                    Operand::IdRef(location_constants[&row]),
                    Operand::IdRef(component_constants[component as usize]),
                ],
            ));
            rewritten.push(Instruction::new(
                Op::Load,
                Some(uint_ty),
                Some(result),
                vec![Operand::IdRef(pointer)],
            ));
        }
        ctx.module.functions[entry_idx].blocks[block_index].instructions = rewritten;
    }
    ctx.emit_sidecar.buffer_address_words.clear();
    ctx.emit_sidecar.buffer_range_words.clear();
    ctx.emit_sidecar.buffer_registry_guards.clear();
    Ok(())
}
