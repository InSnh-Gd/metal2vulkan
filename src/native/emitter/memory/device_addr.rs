//! Byte-neutral responsibility split of the former monolith impl; see the parent module.

use super::*;

#[derive(Clone, Debug)]
enum ForwardTableBounds {
    Checked(RawBufferBounds),
    Unchecked,
    Recursive,
}

impl Emitter {
    pub(in crate::native::emitter) fn emit_raw_load(
        &mut self,
        result: Word,
        ty: &LlType,
        raw: &RawBufferOffset,
        access_align: Option<u64>,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        if raw.unmodelable {
            return Err("native emitter: raw buffer offset is not modelable".into());
        }
        if raw.device_addr_base.is_some() {
            let ty = self.resolve_type(ty)?;
            return self.emit_device_addr_load(result, &ty, raw, access_align, instructions);
        }
        self.emit_raw_value_load(result, ty, raw, 0, access_align, instructions)
    }

    /// Load a (possibly aggregate) value of `ty` from `raw` + `base_byte`: scalars through
    /// `emit_raw_scalar_load`, vectors lane-wise, and arrays element-wise at the LLVM allocation
    /// stride (`raw_type_size_align`: element size rounded up to the element alignment), each
    /// element recursively, reassembled with `OpCompositeConstruct`. Structural: keyed only on the
    /// loaded type (e.g. a by-value `[4 x <4 x float>]` kernel argument read from a constant buffer).
    pub(in crate::native::emitter) fn emit_raw_value_load(
        &mut self,
        result: Word,
        ty: &LlType,
        raw: &RawBufferOffset,
        base_byte: u64,
        access_align: Option<u64>,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        match self.resolve_type(ty)? {
            LlType::Vector(elem, lanes) => {
                let elem = self.resolve_type(&elem)?;
                let (elem_size, _) = self.raw_type_size_align(&elem)?;
                let mut lane_ids = Vec::with_capacity(lanes as usize);
                for lane in 0..lanes {
                    let lane_id = self.fresh();
                    self.emit_raw_scalar_load(
                        lane_id,
                        &elem,
                        raw,
                        base_byte + lane as u64 * elem_size,
                        access_align,
                        instructions,
                    )?;
                    lane_ids.push(lane_id);
                }
                let result_type = self.type_id(&LlType::Vector(Box::new(elem), lanes))?;
                instructions.push(Self::inst(
                    Op::CompositeConstruct,
                    Some(result_type),
                    Some(result),
                    lane_ids.into_iter().map(Operand::IdRef).collect(),
                ));
            }
            LlType::Array(elem, len) => {
                if len == 0 {
                    return Err("native emitter: raw load of a zero-length array".into());
                }
                let elem = self.resolve_type(&elem)?;
                let (elem_size, elem_align) = self.raw_type_size_align(&elem)?;
                let stride = elem_size.div_ceil(elem_align) * elem_align;
                let mut element_ids = Vec::with_capacity(len as usize);
                for index in 0..len {
                    let element_id = self.fresh();
                    self.emit_raw_value_load(
                        element_id,
                        &elem,
                        raw,
                        base_byte + u64::from(index) * stride,
                        access_align,
                        instructions,
                    )?;
                    element_ids.push(element_id);
                }
                let result_type = self.type_id(&LlType::Array(Box::new(elem), len))?;
                instructions.push(Self::inst(
                    Op::CompositeConstruct,
                    Some(result_type),
                    Some(result),
                    element_ids.into_iter().map(Operand::IdRef).collect(),
                ));
            }
            scalar => self.emit_raw_scalar_load(
                result,
                &scalar,
                raw,
                base_byte,
                access_align,
                instructions,
            )?,
        }
        Ok(())
    }

    /// Materialize the 64-bit device byte ADDRESS of a `device_addr_base`-rooted offset:
    /// `base + const_off + Σ(index * stride)`, all in `Int(64)`. `base` is the address value the kernel
    /// loaded from device memory; `const_off`/`dyn_terms` are the byte offsets folded in by GEP. Used by
    /// the BDA leaf load/store below to feed `OpConvertUToPtr`. Byte-exact: the same address arithmetic
    /// the descriptor path applies as a logical access chain, computed here as an explicit integer sum.
    pub(in crate::native::emitter) fn materialize_device_address(
        &mut self,
        raw: &RawBufferOffset,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Word, String> {
        let base = raw
            .device_addr_base
            .ok_or("native emitter: device address offset has no base")?;
        let i64_ty = self.type_id(&LlType::Int(64))?;
        let mut addr = base;
        if raw.const_off != 0 {
            let c = self.const_signed_int(64, raw.const_off)?;
            let sum = self.fresh();
            instructions.push(Self::inst(
                Op::IAdd,
                Some(i64_ty),
                Some(sum),
                vec![Operand::IdRef(addr), Operand::IdRef(c)],
            ));
            addr = sum;
        }
        // Clone the dyn-term descriptors so the value materialization can borrow `self` mutably.
        let terms = raw.dyn_terms.clone();
        for (tv, stride) in &terms {
            let idx = self.value_id_in(&tv.value, &tv.ty, instructions)?;
            let idx64 = match self.resolve_type(&tv.ty)? {
                LlType::Int(64) => idx,
                _ => {
                    // GEP indices are signed; sign-extend to 64-bit for the address sum.
                    let w = self.fresh();
                    instructions.push(Self::inst(
                        Op::SConvert,
                        Some(i64_ty),
                        Some(w),
                        vec![Operand::IdRef(idx)],
                    ));
                    w
                }
            };
            let term = if *stride == 1 {
                idx64
            } else {
                let s = self.const_signed_int(64, *stride)?;
                let m = self.fresh();
                instructions.push(Self::inst(
                    Op::IMul,
                    Some(i64_ty),
                    Some(m),
                    vec![Operand::IdRef(idx64), Operand::IdRef(s)],
                ));
                m
            };
            let sum = self.fresh();
            instructions.push(Self::inst(
                Op::IAdd,
                Some(i64_ty),
                Some(sum),
                vec![Operand::IdRef(addr), Operand::IdRef(term)],
            ));
            addr = sum;
        }
        Ok(addr)
    }

    fn select_i64(
        &mut self,
        condition: Word,
        true_value: Word,
        false_value: Word,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Word, String> {
        let ty = self.type_id(&LlType::Int(64))?;
        let result = self.fresh();
        instructions.push(Self::inst(
            Op::Select,
            Some(ty),
            Some(result),
            vec![
                Operand::IdRef(condition),
                Operand::IdRef(true_value),
                Operand::IdRef(false_value),
            ],
        ));
        Ok(result)
    }

    /// Carry one checked row through a pointer select. `base`, `length`, and `access` are selected by
    /// the same condition as the pointer. If only one arm is checked, the resulting row is gated by
    /// that arm's selection so the unchecked arm remains unchecked rather than inheriting a false
    /// guard.
    pub(in crate::native::emitter) fn emit_selected_raw_table_bounds(
        &mut self,
        true_bounds: Option<&RawBufferBounds>,
        false_bounds: Option<&RawBufferBounds>,
        condition: Word,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Option<RawBufferBounds>, String> {
        if !self.large_buffer_addressing {
            return Ok(None);
        }
        let Some(fallback) = true_bounds.or(false_bounds) else {
            return Ok(None);
        };
        let true_active = match true_bounds {
            Some(bounds) => Some(bounds.when.unwrap_or(self.const_bool(true)?)),
            None => Some(self.const_bool(false)?),
        };
        let false_active = match false_bounds {
            Some(bounds) => Some(bounds.when.unwrap_or(self.const_bool(true)?)),
            None => Some(self.const_bool(false)?),
        };
        let both_always_checked = true_bounds.is_some_and(|bounds| bounds.when.is_none())
            && false_bounds.is_some_and(|bounds| bounds.when.is_none());
        let true_bounds = true_bounds.unwrap_or(fallback);
        let false_bounds = false_bounds.unwrap_or(fallback);
        let address = self.select_i64(
            condition,
            true_bounds.address,
            false_bounds.address,
            instructions,
        )?;
        let length = self.select_i64(
            condition,
            true_bounds.length,
            false_bounds.length,
            instructions,
        )?;
        let access = self.select_i64(
            condition,
            true_bounds.access,
            false_bounds.access,
            instructions,
        )?;
        let when = if both_always_checked {
            None
        } else {
            let bool_ty = self.type_id(&LlType::Bool)?;
            let true_active = true_active.unwrap_or(self.const_bool(true)?);
            let false_active = false_active.unwrap_or(self.const_bool(false)?);
            let when = self.fresh();
            instructions.push(Self::inst(
                Op::Select,
                Some(bool_ty),
                Some(when),
                vec![
                    Operand::IdRef(condition),
                    Operand::IdRef(true_active),
                    Operand::IdRef(false_active),
                ],
            ));
            Some(when)
        };
        Ok(Some(RawBufferBounds {
            address,
            length,
            access,
            when,
        }))
    }

    /// Carry checked rows through a pointer phi. Each component is a phi over the same incoming
    /// arms as the pointer; a parallel predicate phi marks which arms actually supplied checked
    /// rows. This preserves different roots without forcing their base/length/access values to be
    /// identical.
    pub(in crate::native::emitter) fn emit_phi_raw_table_bounds(
        &mut self,
        name: &str,
        incoming: &[(LlValue, String)],
        instructions: &mut Vec<Instruction>,
    ) -> Result<Option<RawBufferBounds>, String> {
        if !self.large_buffer_addressing {
            return Ok(None);
        }
        let mut arms = Vec::with_capacity(incoming.len());
        for (value, label) in incoming {
            let mut edge_instructions = Vec::new();
            let bounds = self.resolve_forward_table_bounds(
                value,
                &mut HashSet::from([name.to_string()]),
                &mut edge_instructions,
            )?;
            let label_id = self.label_id(label)?;
            self.record_phi_edge_instructions(label_id, edge_instructions);
            arms.push((bounds, label_id));
        }
        let recursive = arms
            .iter()
            .any(|(bounds, _)| matches!(bounds, ForwardTableBounds::Recursive));
        if recursive {
            let has_unchecked = arms
                .iter()
                .any(|(bounds, _)| matches!(bounds, ForwardTableBounds::Unchecked));
            let checked = arms
                .iter()
                .filter_map(|(bounds, _)| match bounds {
                    ForwardTableBounds::Checked(bounds) => Some(bounds.clone()),
                    ForwardTableBounds::Unchecked | ForwardTableBounds::Recursive => None,
                })
                .collect::<Vec<_>>();
            let Some(fallback) = checked.first().cloned() else {
                // A recursive network made only of pointers outside the large-buffer table has no
                // row to carry. The selected direct roots remain checked at their own leaves.
                return Ok(None);
            };
            let ambiguous = checked.iter().skip(1).any(|bounds| bounds != &fallback);
            if has_unchecked || ambiguous {
                return Err(format!(
                    "native emitter: loop-carried pointer phi {name} has ambiguous checked \
                     bounds provenance"
                ));
            }
            for (bounds, _) in &mut arms {
                if matches!(bounds, ForwardTableBounds::Recursive) {
                    *bounds = ForwardTableBounds::Checked(fallback.clone());
                }
            }
        }

        let labels: Vec<Word> = arms.iter().map(|(_, label)| *label).collect();
        let bounds: Vec<Option<RawBufferBounds>> = arms
            .into_iter()
            .map(|(bounds, _)| match bounds {
                ForwardTableBounds::Checked(bounds) => Some(bounds),
                ForwardTableBounds::Unchecked | ForwardTableBounds::Recursive => None,
            })
            .collect();
        let Some(fallback) = bounds.iter().flatten().next().cloned() else {
            return Ok(None);
        };
        let phi_i64 = |emitter: &mut Self,
                       component: fn(&RawBufferBounds) -> Word,
                       instructions: &mut Vec<Instruction>|
         -> Result<Word, String> {
            let ty = emitter.type_id(&LlType::Int(64))?;
            let result = emitter.fresh();
            let mut operands = Vec::with_capacity(bounds.len() * 2);
            for (position, arm) in bounds.iter().enumerate() {
                operands.push(Operand::IdRef(component(arm.as_ref().unwrap_or(&fallback))));
                operands.push(Operand::IdRef(labels[position]));
            }
            instructions.push(Self::inst(Op::Phi, Some(ty), Some(result), operands));
            Ok(result)
        };
        let address = phi_i64(self, |bounds| bounds.address, instructions)?;
        let length = phi_i64(self, |bounds| bounds.length, instructions)?;
        let access = phi_i64(self, |bounds| bounds.access, instructions)?;
        let all_always_checked = bounds
            .iter()
            .all(|bounds| bounds.as_ref().is_some_and(|bounds| bounds.when.is_none()));
        let when = if all_always_checked {
            None
        } else {
            let bool_ty = self.type_id(&LlType::Bool)?;
            let when = self.fresh();
            let mut operands = Vec::with_capacity(bounds.len() * 2);
            for (position, bounds) in bounds.iter().enumerate() {
                let active = match bounds {
                    Some(bounds) => bounds.when.unwrap_or(self.const_bool(true)?),
                    None => self.const_bool(false)?,
                };
                operands.push(Operand::IdRef(active));
                operands.push(Operand::IdRef(labels[position]));
            }
            instructions.push(Self::inst(Op::Phi, Some(bool_ty), Some(when), operands));
            Some(when)
        };
        Ok(Some(RawBufferBounds {
            address,
            length,
            access,
            when,
        }))
    }

    fn resolve_forward_table_bounds(
        &mut self,
        value: &LlValue,
        active: &mut HashSet<String>,
        instructions: &mut Vec<Instruction>,
    ) -> Result<ForwardTableBounds, String> {
        let LlValue::Local(name) = value else {
            return Ok(ForwardTableBounds::Unchecked);
        };
        if !active.insert(name.clone()) {
            return Ok(ForwardTableBounds::Recursive);
        }
        let result = self.resolve_forward_local_table_bounds(name, active, instructions);
        active.remove(name);
        result
    }

    fn resolve_forward_local_table_bounds(
        &mut self,
        name: &str,
        active: &mut HashSet<String>,
        instructions: &mut Vec<Instruction>,
    ) -> Result<ForwardTableBounds, String> {
        if let Some(bounds) = self
            .raw_offsets
            .get(name)
            .and_then(|raw| raw.table_bounds.clone())
        {
            return Ok(ForwardTableBounds::Checked(bounds));
        }
        if let Some(bounds) = self.bda_integer_bounds.get(name).cloned() {
            return Ok(ForwardTableBounds::Checked(bounds));
        }
        if let Some(gep) = self.forward_geps.get(name).cloned() {
            return self.resolve_forward_table_bounds(&gep.base.value, active, instructions);
        }
        if let Some(source) = self.bda_forward_sources.get(name).cloned() {
            return self.resolve_forward_table_bounds(&source.value, active, instructions);
        }
        if let Some(source) = self.bda_inttoptr_sources.get(name).cloned() {
            return self.resolve_forward_table_bounds(&source.value, active, instructions);
        }
        if let Some((op, lhs, rhs)) = self.bda_integer_arithmetic.get(name).cloned() {
            let lhs = self.resolve_forward_table_bounds(&lhs.value, active, instructions)?;
            let rhs = self.resolve_forward_table_bounds(&rhs.value, active, instructions)?;
            return match (lhs, rhs) {
                (bounds, ForwardTableBounds::Unchecked) => Ok(bounds),
                (ForwardTableBounds::Unchecked, bounds) if op == Op::IAdd => Ok(bounds),
                (ForwardTableBounds::Recursive, _) | (_, ForwardTableBounds::Recursive) => {
                    Ok(ForwardTableBounds::Recursive)
                }
                _ => Err(format!(
                    "native emitter: checked buffer address arithmetic {name} has no single base"
                )),
            };
        }
        if let (Some((true_value, false_value)), Some(condition)) = (
            self.forward_pointer_selects.get(name).cloned(),
            self.forward_pointer_select_conditions.get(name).cloned(),
        ) {
            let true_bounds =
                self.resolve_forward_table_bounds(&true_value.value, active, instructions)?;
            let false_bounds =
                self.resolve_forward_table_bounds(&false_value.value, active, instructions)?;
            if matches!(true_bounds, ForwardTableBounds::Recursive)
                || matches!(false_bounds, ForwardTableBounds::Recursive)
            {
                // Both arms can still be inside the same loop-carried table row. The enclosing phi
                // resolves that row from its concrete entry arm; inventing a gate here would be
                // premature, because neither arm has a bound value yet.
                return Ok(ForwardTableBounds::Recursive);
            }
            let (true_bounds, false_bounds) = match (true_bounds, false_bounds) {
                (
                    ForwardTableBounds::Checked(true_bounds),
                    ForwardTableBounds::Checked(false_bounds),
                ) if true_bounds == false_bounds => {
                    return Ok(ForwardTableBounds::Checked(true_bounds));
                }
                (ForwardTableBounds::Checked(bounds), ForwardTableBounds::Unchecked) => {
                    (Some(bounds), None)
                }
                (ForwardTableBounds::Unchecked, ForwardTableBounds::Checked(bounds)) => {
                    (None, Some(bounds))
                }
                (
                    ForwardTableBounds::Checked(true_bounds),
                    ForwardTableBounds::Checked(false_bounds),
                ) => (Some(true_bounds), Some(false_bounds)),
                (ForwardTableBounds::Unchecked, ForwardTableBounds::Unchecked) => {
                    return Ok(ForwardTableBounds::Unchecked)
                }
                (ForwardTableBounds::Recursive, _) | (_, ForwardTableBounds::Recursive) => {
                    unreachable!()
                }
            };
            let condition = self.value_id_in(&condition.value, &condition.ty, instructions)?;
            let bounds = self.emit_selected_raw_table_bounds(
                true_bounds.as_ref(),
                false_bounds.as_ref(),
                condition,
                instructions,
            )?;
            return Ok(match bounds {
                Some(bounds) => ForwardTableBounds::Checked(bounds),
                None => ForwardTableBounds::Unchecked,
            });
        }
        if let Some(incoming) = self.tir_phi_incomings.get(name).cloned() {
            let mut resolutions = Vec::with_capacity(incoming.len());
            for (value, _) in &incoming {
                resolutions.push(self.resolve_forward_table_bounds(value, active, instructions)?);
            }
            let has_recursive = resolutions
                .iter()
                .any(|bounds| matches!(bounds, ForwardTableBounds::Recursive));
            let has_unchecked = resolutions
                .iter()
                .any(|bounds| matches!(bounds, ForwardTableBounds::Unchecked));
            let mut checked = resolutions.iter().filter_map(|bounds| match bounds {
                ForwardTableBounds::Checked(bounds) => Some(bounds.clone()),
                ForwardTableBounds::Unchecked | ForwardTableBounds::Recursive => None,
            });
            let fallback = checked.next();
            let ambiguous = checked.any(|bounds| Some(&bounds) != fallback.as_ref());
            if fallback.is_none() {
                return Ok(if has_recursive {
                    ForwardTableBounds::Recursive
                } else {
                    ForwardTableBounds::Unchecked
                });
            }
            if ambiguous || (has_recursive && has_unchecked) {
                return Err(format!(
                    "native emitter: forward pointer phi {name} has ambiguous checked bounds \
                     provenance"
                ));
            }
            if fallback.is_some() && has_unchecked {
                return Err(format!(
                    "native emitter: forward pointer phi {name} mixes checked and unchecked \
                     bounds provenance without an explicit gate"
                ));
            }
            if let Some(fallback) = fallback {
                return Ok(ForwardTableBounds::Checked(fallback));
            }
            if has_recursive {
                return Ok(ForwardTableBounds::Recursive);
            }
            return Ok(ForwardTableBounds::Unchecked);
        }
        if self.raw_offsets.contains_key(name) {
            return Ok(ForwardTableBounds::Unchecked);
        }
        Ok(ForwardTableBounds::Unchecked)
    }

    /// Merge two checked large-buffer arms by selecting their complete 64-bit addresses. The GEP
    /// machinery has already folded each arm's constants and dynamic terms into its `RawBufferOffset`.
    /// Keeping the merge in the address domain avoids narrowing a runtime i64 GEP to a 32-bit word or
    /// byte index, and carries the shared table row forward to every later leaf access.
    pub(in crate::native::emitter) fn emit_raw_device_address_merge(
        &mut self,
        name: &str,
        true_raw: &RawBufferOffset,
        false_raw: &RawBufferOffset,
        condition: Word,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Option<RawBufferOffset>, String> {
        if !self.large_buffer_addressing {
            return Ok(None);
        }
        let table_bounds = self.emit_selected_raw_table_bounds(
            true_raw.table_bounds.as_ref(),
            false_raw.table_bounds.as_ref(),
            condition,
            instructions,
        )?;
        let (Some(_), Some(_)) = (true_raw.device_addr_base, false_raw.device_addr_base) else {
            if table_bounds.is_some() {
                return Err(
                    "native emitter: large-buffer pointer merge mixes device-address and \
                     descriptor-bound rows"
                        .into(),
                );
            }
            return Ok(None);
        };
        if true_raw.addrspace != false_raw.addrspace {
            return Err("native emitter: large-buffer pointer merge mixes address spaces".into());
        }
        let true_address = self.materialize_device_address(true_raw, instructions)?;
        let false_address = self.materialize_device_address(false_raw, instructions)?;
        let address_ty = self.type_id(&LlType::Int(64))?;
        let address = self.fresh();
        instructions.push(Self::inst(
            Op::Select,
            Some(address_ty),
            Some(address),
            vec![
                Operand::IdRef(condition),
                Operand::IdRef(true_address),
                Operand::IdRef(false_address),
            ],
        ));
        self.bda_address_values.insert(address);
        self.used_device_address = true;
        Ok(Some(RawBufferOffset {
            const_off: 0,
            dyn_terms: Vec::new(),
            root: if true_raw.root == false_raw.root {
                true_raw.root.clone()
            } else {
                format!(".bda_merge_{name}")
            },
            addrspace: true_raw.addrspace,
            unmodelable: false,
            device_addr_base: Some(address),
            table_bounds,
            trusted_ro_bda: true_raw.trusted_ro_bda && false_raw.trusted_ro_bda,
        }))
    }

    pub(in crate::native::emitter) fn materialize_reserved_bda_address(
        &mut self,
        name: &str,
        raw: &RawBufferOffset,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let address_name = bda_address_name(name);
        let Some((reserved, _)) = self.values.get(&address_name).cloned() else {
            return Ok(());
        };
        let address = self.materialize_device_address(raw, instructions)?;
        if address != reserved {
            let address_ty = self.type_id(&LlType::Int(64))?;
            instructions.push(Self::inst(
                Op::CopyObject,
                Some(address_ty),
                Some(reserved),
                vec![Operand::IdRef(address)],
            ));
        }
        self.bda_address_values.insert(reserved);
        Ok(())
    }

    /// The `Aligned` memory-operand value for a PhysicalStorageBuffer load/store of `ty`: the component
    /// (scalar) size in bytes, a power of two (`VUID-StandaloneSpirv-PhysicalStorageBuffer64-06314`
    /// requires the operand to be a power of two and present).
    pub(in crate::native::emitter) fn device_addr_align(&mut self, ty: &LlType) -> u32 {
        let scalar = match ty {
            LlType::Vector(elem, _) => elem.as_ref().clone(),
            other => other.clone(),
        };
        match scalar {
            LlType::Int(64) | LlType::Ptr(_) => 8,
            LlType::Int(32) | LlType::Float => 4,
            LlType::Int(16) | LlType::Half | LlType::BFloat => 2,
            LlType::Int(8) => 1,
            _ => 4,
        }
    }

    pub(in crate::native::emitter) fn zero_bda_value(
        &mut self,
        ty: &LlType,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Word, String> {
        let ty = self.resolve_type(ty)?;
        match &ty {
            LlType::Ptr(_) => {
                let result_ty = self.type_id(&ty)?;
                let zero = self.const_int(64, 0)?;
                let value = self.fresh();
                instructions.push(Self::inst(
                    Op::ConvertUToPtr,
                    Some(result_ty),
                    Some(value),
                    vec![Operand::IdRef(zero)],
                ));
                Ok(value)
            }
            LlType::Vector(elem, lanes) => {
                let mut fields = Vec::with_capacity(*lanes as usize);
                for _ in 0..*lanes {
                    fields.push(self.zero_bda_value(elem, instructions)?);
                }
                let result_ty = self.type_id(&ty)?;
                let value = self.fresh();
                instructions.push(Self::inst(
                    Op::CompositeConstruct,
                    Some(result_ty),
                    Some(value),
                    fields.into_iter().map(Operand::IdRef).collect(),
                ));
                Ok(value)
            }
            LlType::Array(elem, lanes) => {
                let mut fields = Vec::with_capacity(*lanes as usize);
                for _ in 0..*lanes {
                    fields.push(self.zero_bda_value(elem, instructions)?);
                }
                let result_ty = self.type_id(&ty)?;
                let value = self.fresh();
                instructions.push(Self::inst(
                    Op::CompositeConstruct,
                    Some(result_ty),
                    Some(value),
                    fields.into_iter().map(Operand::IdRef).collect(),
                ));
                Ok(value)
            }
            LlType::Struct(fields) => {
                let mut members = Vec::with_capacity(fields.len());
                for field in fields {
                    members.push(self.zero_bda_value(field, instructions)?);
                }
                let result_ty = self.type_id(&ty)?;
                let value = self.fresh();
                instructions.push(Self::inst(
                    Op::CompositeConstruct,
                    Some(result_ty),
                    Some(value),
                    members.into_iter().map(Operand::IdRef).collect(),
                ));
                Ok(value)
            }
            _ => self.const_null(&ty),
        }
    }

    /// A direct buffer's v2 table row supplies its 64-bit base, remaining length, and access mask.
    /// Compute the complete leaf range and required read/write bit before the physical access.
    pub(in crate::native::emitter) fn bda_access_guard(
        &mut self,
        raw: &RawBufferOffset,
        address: Word,
        access_size: u64,
        required_access: u64,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Option<Word>, String> {
        if raw.addrspace == 2 && required_access & 2 != 0 {
            return Err(
                "native emitter: cannot write through a constant-space buffer pointer".into(),
            );
        }
        if raw.trusted_ro_bda {
            if required_access & 2 != 0 {
                return Err(
                    "native emitter: cannot write through a read-only primitive_data pointer".into(),
                );
            }
            let check_addr = raw.device_addr_base.unwrap_or(address);
            let zero = self.const_int(64, 0)?;
            let bool_ty = self.type_id(&LlType::Bool)?;
            let non_null = self.fresh();
            instructions.push(Self::inst(
                Op::INotEqual,
                Some(bool_ty),
                Some(non_null),
                vec![Operand::IdRef(check_addr), Operand::IdRef(zero)],
            ));
            return Ok(Some(non_null));
        }
        let Some(bounds) = raw.table_bounds.as_ref() else {
            return self
                .emit_buffer_registry_guard(address, access_size, required_access, instructions)
                .map(Some);
        };
        let i64_ty = self.type_id(&LlType::Int(64))?;
        let bool_ty = self.type_id(&LlType::Bool)?;

        let allowed = self.fresh();
        instructions.push(Self::inst(
            Op::BitwiseAnd,
            Some(i64_ty),
            Some(allowed),
            vec![
                Operand::IdRef(bounds.access),
                Operand::IdRef(self.const_int(64, required_access)?),
            ],
        ));
        let required_access_id = self.const_int(64, required_access)?;
        let has_access = self.fresh();
        instructions.push(Self::inst(
            Op::IEqual,
            Some(bool_ty),
            Some(has_access),
            vec![Operand::IdRef(allowed), Operand::IdRef(required_access_id)],
        ));

        let above_base = self.fresh();
        instructions.push(Self::inst(
            Op::UGreaterThanEqual,
            Some(bool_ty),
            Some(above_base),
            vec![Operand::IdRef(address), Operand::IdRef(bounds.address)],
        ));
        let size = self.const_int(64, access_size)?;
        let length_fits = self.fresh();
        instructions.push(Self::inst(
            Op::UGreaterThanEqual,
            Some(bool_ty),
            Some(length_fits),
            vec![Operand::IdRef(bounds.length), Operand::IdRef(size)],
        ));
        let delta = self.fresh();
        instructions.push(Self::inst(
            Op::ISub,
            Some(i64_ty),
            Some(delta),
            vec![Operand::IdRef(address), Operand::IdRef(bounds.address)],
        ));
        let remaining = self.fresh();
        instructions.push(Self::inst(
            Op::ISub,
            Some(i64_ty),
            Some(remaining),
            vec![Operand::IdRef(bounds.length), Operand::IdRef(size)],
        ));
        let range_fits = self.fresh();
        instructions.push(Self::inst(
            Op::ULessThanEqual,
            Some(bool_ty),
            Some(range_fits),
            vec![Operand::IdRef(delta), Operand::IdRef(remaining)],
        ));
        let in_bounds = self.fresh();
        instructions.push(Self::inst(
            Op::LogicalAnd,
            Some(bool_ty),
            Some(in_bounds),
            vec![Operand::IdRef(above_base), Operand::IdRef(length_fits)],
        ));
        let bounded = self.fresh();
        instructions.push(Self::inst(
            Op::LogicalAnd,
            Some(bool_ty),
            Some(bounded),
            vec![Operand::IdRef(in_bounds), Operand::IdRef(range_fits)],
        ));
        let valid = self.fresh();
        instructions.push(Self::inst(
            Op::LogicalAnd,
            Some(bool_ty),
            Some(valid),
            vec![Operand::IdRef(bounded), Operand::IdRef(has_access)],
        ));
        let Some(when) = bounds.when else {
            return Ok(Some(valid));
        };
        let registry =
            self.emit_buffer_registry_guard(address, access_size, required_access, instructions)?;
        let gated = self.fresh();
        instructions.push(Self::inst(
            Op::Select,
            Some(bool_ty),
            Some(gated),
            vec![
                Operand::IdRef(when),
                Operand::IdRef(valid),
                Operand::IdRef(registry),
            ],
        ));
        Ok(Some(gated))
    }

    fn emit_buffer_registry_guard(
        &mut self,
        address: Word,
        size: u64,
        access: u64,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Word, String> {
        let ty = self.type_id(&LlType::Bool)?;
        let id = self.fresh();
        let denied = self.const_bool(false)?;
        instructions.push(Self::inst(
            Op::CopyObject,
            Some(ty),
            Some(id),
            vec![Operand::IdRef(denied)],
        ));
        self.emit_sidecar
            .buffer_registry_guards
            .push(crate::emit_sidecar::BufferRegistryGuard {
                id,
                address,
                size,
                access,
            });
        Ok(id)
    }

    pub(in crate::native::emitter) fn emit_guarded_bda_load(
        &mut self,
        result: Word,
        ty: &LlType,
        ptr: Word,
        align: u32,
        guard: Word,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let access_label = self.fresh();
        let zero_label = self.fresh();
        let merge_label = self.fresh();
        let zero = self.zero_bda_value(ty, instructions)?;
        let loaded = self.fresh();
        let result_ty = self.type_id(ty)?;

        instructions.push(Self::inst(
            Op::SelectionMerge,
            None,
            None,
            vec![
                Operand::IdRef(merge_label),
                Operand::SelectionControl(SelectionControl::NONE),
            ],
        ));
        instructions.push(Self::inst(
            Op::BranchConditional,
            None,
            None,
            vec![
                Operand::IdRef(guard),
                Operand::IdRef(access_label),
                Operand::IdRef(zero_label),
            ],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(access_label), vec![]));
        instructions.push(Self::inst(
            Op::Load,
            Some(result_ty),
            Some(loaded),
            vec![
                Operand::IdRef(ptr),
                Operand::MemoryAccess(spirv::MemoryAccess::ALIGNED),
                Operand::LiteralBit32(align),
            ],
        ));
        instructions.push(Self::inst(
            Op::Branch,
            None,
            None,
            vec![Operand::IdRef(merge_label)],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(zero_label), vec![]));
        instructions.push(Self::inst(
            Op::Branch,
            None,
            None,
            vec![Operand::IdRef(merge_label)],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(merge_label), vec![]));
        instructions.push(Self::inst(
            Op::Phi,
            Some(result_ty),
            Some(result),
            vec![
                Operand::IdRef(zero),
                Operand::IdRef(zero_label),
                Operand::IdRef(loaded),
                Operand::IdRef(access_label),
            ],
        ));
        Ok(())
    }

    pub(in crate::native::emitter) fn emit_guarded_bda_store(
        &mut self,
        ptr: Word,
        value: Word,
        align: u32,
        guard: Word,
        instructions: &mut Vec<Instruction>,
    ) {
        let store_label = self.fresh();
        let merge_label = self.fresh();
        instructions.push(Self::inst(
            Op::SelectionMerge,
            None,
            None,
            vec![
                Operand::IdRef(merge_label),
                Operand::SelectionControl(SelectionControl::NONE),
            ],
        ));
        instructions.push(Self::inst(
            Op::BranchConditional,
            None,
            None,
            vec![
                Operand::IdRef(guard),
                Operand::IdRef(store_label),
                Operand::IdRef(merge_label),
            ],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(store_label), vec![]));
        instructions.push(Self::inst(
            Op::Store,
            None,
            None,
            vec![
                Operand::IdRef(ptr),
                Operand::IdRef(value),
                Operand::MemoryAccess(spirv::MemoryAccess::ALIGNED),
                Operand::LiteralBit32(align),
            ],
        ));
        instructions.push(Self::inst(
            Op::Branch,
            None,
            None,
            vec![Operand::IdRef(merge_label)],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(merge_label), vec![]));
    }

    /// BDA leaf load: read `ty` from the device address of a `device_addr_base`-rooted offset via
    /// `OpConvertUToPtr` to a `PhysicalStorageBuffer` pointer + an `Aligned` `OpLoad`. Byte-exact (a
    /// typed read at the exact loaded address + folded offset).
    pub(in crate::native::emitter) fn emit_device_addr_load(
        &mut self,
        result: Word,
        ty: &LlType,
        raw: &RawBufferOffset,
        access_align: Option<u64>,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        self.used_device_address = true;
        let addr = self.materialize_device_address(raw, instructions)?;
        let natural_align = self.device_addr_align(ty);
        let under_aligned = access_align.is_some_and(|align| align < u64::from(natural_align));
        let align = access_align
            .map(|align| align.min(u64::from(natural_align)) as u32)
            .unwrap_or(natural_align);
        let access_size = self.raw_memory_store_size(ty)?;
        let guard = self.bda_access_guard(raw, addr, access_size, 1, instructions)?;
        if under_aligned {
            return self.emit_under_aligned_bda_load(result, ty, addr, guard, instructions);
        }
        let result_ty = self.type_id(ty)?;
        let ptr_ty = self.ptr_type_id(StorageClass::PhysicalStorageBuffer, ty)?;
        let p = self.fresh();
        instructions.push(Self::inst(
            Op::ConvertUToPtr,
            Some(ptr_ty),
            Some(p),
            vec![Operand::IdRef(addr)],
        ));
        if let Some(guard) = guard {
            return self.emit_guarded_bda_load(result, ty, p, align, guard, instructions);
        }
        instructions.push(Self::inst(
            Op::Load,
            Some(result_ty),
            Some(result),
            vec![
                Operand::IdRef(p),
                Operand::MemoryAccess(spirv::MemoryAccess::ALIGNED),
                Operand::LiteralBit32(align),
            ],
        ));
        Ok(())
    }

    /// BDA leaf store: write `value: ty` to the device address of a `device_addr_base`-rooted offset via
    /// `OpConvertUToPtr` + an `Aligned` `OpStore`. Byte-exact (writes the exact bytes at the loaded
    /// address + folded offset).
    pub(in crate::native::emitter) fn emit_device_addr_store(
        &mut self,
        ty: &LlType,
        value: Word,
        raw: &RawBufferOffset,
        access_align: Option<u64>,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        self.used_device_address = true;
        let addr = self.materialize_device_address(raw, instructions)?;
        let natural_align = self.device_addr_align(ty);
        let under_aligned = access_align.is_some_and(|align| align < u64::from(natural_align));
        let align = access_align
            .map(|align| align.min(u64::from(natural_align)) as u32)
            .unwrap_or(natural_align);
        let access_size = self.raw_memory_store_size(ty)?;
        let guard = self.bda_access_guard(raw, addr, access_size, 2, instructions)?;
        if under_aligned {
            return self.emit_under_aligned_bda_store(ty, value, addr, guard, instructions);
        }
        let ptr_ty = self.ptr_type_id(StorageClass::PhysicalStorageBuffer, ty)?;
        let p = self.fresh();
        instructions.push(Self::inst(
            Op::ConvertUToPtr,
            Some(ptr_ty),
            Some(p),
            vec![Operand::IdRef(addr)],
        ));
        if let Some(guard) = guard {
            self.emit_guarded_bda_store(p, value, align, guard, instructions);
            return Ok(());
        }
        instructions.push(Self::inst(
            Op::Store,
            None,
            None,
            vec![
                Operand::IdRef(p),
                Operand::IdRef(value),
                Operand::MemoryAccess(spirv::MemoryAccess::ALIGNED),
                Operand::LiteralBit32(align),
            ],
        ));
        Ok(())
    }

    fn bda_address_at_byte(
        &mut self,
        address: Word,
        byte: u64,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Word, String> {
        let i64_ty = self.type_id(&LlType::Int(64))?;
        Ok(if byte == 0 {
            address
        } else {
            let offset = self.const_signed_int(64, byte as i64)?;
            let adjusted = self.fresh();
            instructions.push(Self::inst(
                Op::IAdd,
                Some(i64_ty),
                Some(adjusted),
                vec![Operand::IdRef(address), Operand::IdRef(offset)],
            ));
            adjusted
        })
    }

    fn bda_byte_pointer(
        &mut self,
        address: Word,
        byte: u64,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Word, String> {
        let byte_address = self.bda_address_at_byte(address, byte, instructions)?;
        let ptr_ty = self.ptr_type_id(StorageClass::PhysicalStorageBuffer, &LlType::Int(8))?;
        let ptr = self.fresh();
        instructions.push(Self::inst(
            Op::ConvertUToPtr,
            Some(ptr_ty),
            Some(ptr),
            vec![Operand::IdRef(byte_address)],
        ));
        Ok(ptr)
    }

    fn emit_bda_byte_load(
        &mut self,
        address: Word,
        byte: u64,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Word, String> {
        let ptr = self.bda_byte_pointer(address, byte, instructions)?;
        let uchar_ty = self.type_id(&LlType::Int(8))?;
        let value = self.fresh();
        instructions.push(Self::inst(
            Op::Load,
            Some(uchar_ty),
            Some(value),
            vec![
                Operand::IdRef(ptr),
                Operand::MemoryAccess(spirv::MemoryAccess::ALIGNED),
                Operand::LiteralBit32(1),
            ],
        ));
        Ok(value)
    }

    fn emit_bda_byte_store(
        &mut self,
        address: Word,
        byte: u64,
        value: Word,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let ptr = self.bda_byte_pointer(address, byte, instructions)?;
        instructions.push(Self::inst(
            Op::Store,
            None,
            None,
            vec![
                Operand::IdRef(ptr),
                Operand::IdRef(value),
                Operand::MemoryAccess(spirv::MemoryAccess::ALIGNED),
                Operand::LiteralBit32(1),
            ],
        ));
        Ok(())
    }

    fn under_aligned_bda_bit_width(ty: &LlType) -> Option<u32> {
        match ty {
            LlType::Int(bits @ (8 | 16 | 32 | 64)) => Some(*bits),
            LlType::Float => Some(32),
            LlType::Half | LlType::BFloat => Some(16),
            _ => None,
        }
    }

    pub(in crate::native::emitter) fn bda_aggregate_elements(
        &self,
        ty: &LlType,
    ) -> Result<Option<Vec<(u64, LlType)>>, String> {
        match ty {
            LlType::Vector(elem, count) | LlType::Array(elem, count) => {
                let stride = if matches!(ty, LlType::Vector(_, _)) {
                    self.raw_memory_store_size(elem)?
                } else {
                    self.raw_type_size_align(elem)?.0
                };
                Ok(Some(
                    (0..*count)
                        .map(|index| (u64::from(index) * stride, *elem.clone()))
                        .collect(),
                ))
            }
            LlType::Struct(fields) => (0..fields.len())
                .map(|index| self.raw_struct_member(fields, index as u64))
                .collect::<Result<Vec<_>, _>>()
                .map(Some),
            _ => Ok(None),
        }
    }

    fn emit_under_aligned_bda_value_load(
        &mut self,
        result: Word,
        ty: &LlType,
        address: Word,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let ty = self.resolve_type(ty)?;
        if let Some(elements) = self.bda_aggregate_elements(&ty)? {
            let mut values = Vec::with_capacity(elements.len());
            for (offset, elem) in elements {
                let elem_address = self.bda_address_at_byte(address, offset, instructions)?;
                let elem_value = self.fresh();
                self.emit_under_aligned_bda_value_load(
                    elem_value,
                    &elem,
                    elem_address,
                    instructions,
                )?;
                values.push(Operand::IdRef(elem_value));
            }
            let result_type = self.type_id(&ty)?;
            instructions.push(Self::inst(
                Op::CompositeConstruct,
                Some(result_type),
                Some(result),
                values,
            ));
            return Ok(());
        }
        let bits = Self::under_aligned_bda_bit_width(&ty).ok_or_else(|| {
            format!("native emitter: under-aligned physical load of {ty:?} is not byte-lowerable")
        })?;
        let result_ty = self.type_id(&ty)?;
        if bits == 8 {
            let value = self.emit_bda_byte_load(address, 0, instructions)?;
            instructions.push(Self::inst(
                Op::CopyObject,
                Some(result_ty),
                Some(result),
                vec![Operand::IdRef(value)],
            ));
            return Ok(());
        }

        let acc_ty_ll = LlType::Int(bits);
        let acc_ty = self.type_id(&acc_ty_ll)?;
        let mut acc = None;
        for byte in 0..u64::from(bits / 8) {
            let byte_value = self.emit_bda_byte_load(address, byte, instructions)?;
            let widened = self.fresh();
            instructions.push(Self::inst(
                Op::UConvert,
                Some(acc_ty),
                Some(widened),
                vec![Operand::IdRef(byte_value)],
            ));
            let shifted = if byte == 0 {
                widened
            } else {
                let shift = self.const_int(bits, byte * 8)?;
                let shifted = self.fresh();
                instructions.push(Self::inst(
                    Op::ShiftLeftLogical,
                    Some(acc_ty),
                    Some(shifted),
                    vec![Operand::IdRef(widened), Operand::IdRef(shift)],
                ));
                shifted
            };
            acc = Some(match acc {
                None => shifted,
                Some(acc) => {
                    let merged = self.fresh();
                    instructions.push(Self::inst(
                        Op::BitwiseOr,
                        Some(acc_ty),
                        Some(merged),
                        vec![Operand::IdRef(acc), Operand::IdRef(shifted)],
                    ));
                    merged
                }
            });
        }
        let acc = acc.ok_or("native emitter: empty under-aligned load")?;
        if acc_ty != result_ty {
            instructions.push(Self::inst(
                Op::Bitcast,
                Some(result_ty),
                Some(result),
                vec![Operand::IdRef(acc)],
            ));
        } else if acc != result {
            instructions.push(Self::inst(
                Op::CopyObject,
                Some(result_ty),
                Some(result),
                vec![Operand::IdRef(acc)],
            ));
        }
        Ok(())
    }

    fn emit_under_aligned_bda_value_store(
        &mut self,
        ty: &LlType,
        value: Word,
        address: Word,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let ty = self.resolve_type(ty)?;
        if let Some(elements) = self.bda_aggregate_elements(&ty)? {
            for (index, (offset, elem)) in elements.into_iter().enumerate() {
                let elem_address = self.bda_address_at_byte(address, offset, instructions)?;
                let elem_value = self.fresh();
                let elem_type = self.type_id(&elem)?;
                instructions.push(Self::inst(
                    Op::CompositeExtract,
                    Some(elem_type),
                    Some(elem_value),
                    vec![Operand::IdRef(value), Operand::LiteralBit32(index as u32)],
                ));
                self.emit_under_aligned_bda_value_store(
                    &elem,
                    elem_value,
                    elem_address,
                    instructions,
                )?;
            }
            return Ok(());
        }
        let bits = Self::under_aligned_bda_bit_width(&ty).ok_or_else(|| {
            format!("native emitter: under-aligned physical store of {ty:?} is not byte-lowerable")
        })?;
        let int_ty = self.type_id(&LlType::Int(bits))?;
        let int_value = if matches!(ty, LlType::Float | LlType::Half | LlType::BFloat) {
            let bits_value = self.fresh();
            instructions.push(Self::inst(
                Op::Bitcast,
                Some(int_ty),
                Some(bits_value),
                vec![Operand::IdRef(value)],
            ));
            bits_value
        } else {
            value
        };
        if bits == 8 {
            return self.emit_bda_byte_store(address, 0, int_value, instructions);
        }

        let uchar_ty = self.type_id(&LlType::Int(8))?;
        for byte in 0..u64::from(bits / 8) {
            let shifted = if byte == 0 {
                int_value
            } else {
                let shift = self.const_int(bits, byte * 8)?;
                let shifted = self.fresh();
                instructions.push(Self::inst(
                    Op::ShiftRightLogical,
                    Some(int_ty),
                    Some(shifted),
                    vec![Operand::IdRef(int_value), Operand::IdRef(shift)],
                ));
                shifted
            };
            let byte_value = self.fresh();
            instructions.push(Self::inst(
                Op::UConvert,
                Some(uchar_ty),
                Some(byte_value),
                vec![Operand::IdRef(shifted)],
            ));
            self.emit_bda_byte_store(address, byte, byte_value, instructions)?;
        }
        Ok(())
    }

    fn emit_under_aligned_bda_load(
        &mut self,
        result: Word,
        ty: &LlType,
        address: Word,
        guard: Option<Word>,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let Some(guard) = guard else {
            return self.emit_under_aligned_bda_value_load(result, ty, address, instructions);
        };
        let access_label = self.fresh();
        let zero_label = self.fresh();
        let merge_label = self.fresh();
        let zero = self.zero_bda_value(ty, instructions)?;
        let loaded = self.fresh();
        let result_ty = self.type_id(ty)?;

        instructions.push(Self::inst(
            Op::SelectionMerge,
            None,
            None,
            vec![
                Operand::IdRef(merge_label),
                Operand::SelectionControl(SelectionControl::NONE),
            ],
        ));
        instructions.push(Self::inst(
            Op::BranchConditional,
            None,
            None,
            vec![
                Operand::IdRef(guard),
                Operand::IdRef(access_label),
                Operand::IdRef(zero_label),
            ],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(access_label), vec![]));
        self.emit_under_aligned_bda_value_load(loaded, ty, address, instructions)?;
        instructions.push(Self::inst(
            Op::Branch,
            None,
            None,
            vec![Operand::IdRef(merge_label)],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(zero_label), vec![]));
        instructions.push(Self::inst(
            Op::Branch,
            None,
            None,
            vec![Operand::IdRef(merge_label)],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(merge_label), vec![]));
        instructions.push(Self::inst(
            Op::Phi,
            Some(result_ty),
            Some(result),
            vec![
                Operand::IdRef(zero),
                Operand::IdRef(zero_label),
                Operand::IdRef(loaded),
                Operand::IdRef(access_label),
            ],
        ));
        Ok(())
    }

    fn emit_under_aligned_bda_store(
        &mut self,
        ty: &LlType,
        value: Word,
        address: Word,
        guard: Option<Word>,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let Some(guard) = guard else {
            return self.emit_under_aligned_bda_value_store(ty, value, address, instructions);
        };
        let store_label = self.fresh();
        let merge_label = self.fresh();
        instructions.push(Self::inst(
            Op::SelectionMerge,
            None,
            None,
            vec![
                Operand::IdRef(merge_label),
                Operand::SelectionControl(SelectionControl::NONE),
            ],
        ));
        instructions.push(Self::inst(
            Op::BranchConditional,
            None,
            None,
            vec![
                Operand::IdRef(guard),
                Operand::IdRef(store_label),
                Operand::IdRef(merge_label),
            ],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(store_label), vec![]));
        self.emit_under_aligned_bda_value_store(ty, value, address, instructions)?;
        instructions.push(Self::inst(
            Op::Branch,
            None,
            None,
            vec![Operand::IdRef(merge_label)],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(merge_label), vec![]));
        Ok(())
    }
}
