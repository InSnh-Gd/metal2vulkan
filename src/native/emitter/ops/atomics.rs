//! Byte-neutral responsibility split of the former monolith impl; see the parent module.

use super::*;

pub(in crate::native::emitter) enum AtomicF32Target {
    FloatPtr(Word),
    U32Ptr(Word),
}

#[derive(Clone, Copy)]
pub(in crate::native::emitter) enum FloatCasOp {
    Add,
    Sub,
    Min,
    Max,
}

impl Emitter {
    /// The scope an atomic on `ptr_arg` is performed over: the storage class of the pointer
    /// [`Self::atomic_i32_pointer_id`] will emit for the SAME argument.
    ///
    /// The two must test `raw_offsets` and `unmodeled_pointers` in the SAME order, because a
    /// placeholder name is in BOTH sets -- an unmodelled pointer carries its real addressing in
    /// `raw_offsets` and only falls back to a Workgroup slot when it has no such entry. Testing
    /// `unmodeled_pointers` first here while the pointer side tests `raw_offsets` first answered
    /// `Workgroup` for 32 atomics in 8 corpus modules whose emitted pointer is
    /// `PhysicalStorageBuffer`: a device-address atomic scoped to one threadgroup, which is not
    /// atomic against any other threadgroup, and whose semantics named `WorkgroupMemory` for a
    /// device-memory access.
    pub(in crate::native::emitter) fn atomic_i32_scope_for_arg(
        &self,
        ptr_arg: &TypedValue,
    ) -> Result<Scope, String> {
        let storage = if let LlValue::Local(name) = &ptr_arg.value {
            if let Some(raw) = self.raw_offsets.get(name) {
                self.raw_access_storage(raw)?
            } else if self.unmodeled_pointers.contains(name) {
                StorageClass::Workgroup
            } else {
                let LlType::Ptr(addrspace) = self.resolve_type(&ptr_arg.ty)? else {
                    return Err(format!(
                        "native emitter: atomic i32 pointer argument has type {:?}",
                        ptr_arg.ty
                    ));
                };
                self.pointer_storage_for(&ptr_arg.value, addrspace)?
            }
        } else {
            let LlType::Ptr(addrspace) = self.resolve_type(&ptr_arg.ty)? else {
                return Err(format!(
                    "native emitter: atomic i32 pointer argument has type {:?}",
                    ptr_arg.ty
                ));
            };
            self.pointer_storage_for(&ptr_arg.value, addrspace)?
        };
        Ok(if storage == StorageClass::Workgroup {
            Scope::Workgroup
        } else {
            Scope::Device
        })
    }

    pub(in crate::native::emitter) fn atomic_i32_memory_semantics(
        scope: Scope,
        workgroup_semantics: MemorySemantics,
    ) -> MemorySemantics {
        if scope == Scope::Workgroup {
            workgroup_semantics | MemorySemantics::WORKGROUP_MEMORY
        } else {
            MemorySemantics::RELAXED
        }
    }

    pub(in crate::native::emitter) fn atomic_int_pointer_id(
        &mut self,
        ptr_arg: &TypedValue,
        bits: u32,
        required_access: u64,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Word, String> {
        let int_ty = LlType::Int(bits);
        let access_bytes = u64::from(bits / 8);
        if let LlValue::IntToPtr {
            source,
            destination,
        } = &ptr_arg.value
        {
            if bits != 32 {
                return Err(format!(
                    "native emitter: {bits}-bit Workgroup atomic inttoptr is unsupported"
                ));
            }
            if self.resolve_type(destination)? != LlType::Ptr(3) {
                return Err(format!(
                    "native emitter: atomic inttoptr constant expression targets {destination:?}, expected Workgroup pointer"
                ));
            }
            let address = match source.value {
                LlValue::Int(value) | LlValue::Hex(value) => value,
                LlValue::SignedInt(value) if value >= 0 => value as u64,
                _ => {
                    return Err(
                        "native emitter: Workgroup atomic inttoptr address is not a nonnegative integer literal"
                            .into(),
                    )
                }
            };
            return self.workgroup_i32_pointer_for_address(address);
        }
        if let LlValue::Local(name) = &ptr_arg.value {
            if let Some(raw) = self.raw_offsets.get(name).cloned() {
                if raw.device_addr_base.is_some() {
                    self.used_device_address = true;
                    let address = self.materialize_device_address(&raw, instructions)?;
                    let ptr_type =
                        self.ptr_type_id(StorageClass::PhysicalStorageBuffer, &int_ty)?;
                    let ptr = self.fresh();
                    instructions.push(Self::inst(
                        Op::ConvertUToPtr,
                        Some(ptr_type),
                        Some(ptr),
                        vec![Operand::IdRef(address)],
                    ));
                    if let Some(guard) = self.bda_access_guard(
                        &raw,
                        address,
                        access_bytes,
                        required_access,
                        instructions,
                    )? {
                        self.atomic_pointer_guards.insert(ptr, guard);
                    }
                    return Ok(ptr);
                }
                if bits == 32 {
                    return self.emit_raw_word_pointer_for_access(&raw, 0, Some(4), instructions);
                }
                return Err(format!(
                    "native emitter: {bits}-bit atomic on raw 32-bit buffer `{name}` requires typed i64 storage or BDA"
                ));
            }
        }
        if matches!(&ptr_arg.value, LlValue::Local(name) if self.unmodeled_pointers.contains(name))
        {
            return self.unmodeled_atomic_int_pointer(bits);
        }
        let ptr = self.value_id_in(&ptr_arg.value, &ptr_arg.ty, instructions)?;
        let Some(pointee) = self.pointer_pointee_for_value(&ptr_arg.value)? else {
            return Ok(ptr);
        };
        let pointee = self.resolve_type(&pointee)?;
        if pointee == int_ty {
            return Ok(ptr);
        }
        if bits == 32 && pointee == LlType::Float {
            return self.bitcast_pointer_to_atomic_i32(ptr_arg, ptr, instructions);
        }

        if !matches!(pointee, LlType::Struct(_) | LlType::Array(_, _)) {
            return Err(format!(
                "native emitter: atomic i{bits} pointer targets {pointee:?}"
            ));
        }
        let mut field = pointee;
        let mut depth = 0usize;
        let leaf_ty = loop {
            field = self.resolve_type(&field)?;
            match field {
                LlType::Int(w) if w == bits => break int_ty.clone(),
                LlType::Float if bits == 32 => break LlType::Float,
                LlType::Struct(ref fields) if !fields.is_empty() => {
                    field = fields[0].clone();
                    depth += 1;
                }
                LlType::Array(ref element, count) if count > 0 => {
                    field = element.as_ref().clone();
                    depth += 1;
                }
                _ => {
                    return Err(format!(
                        "native emitter: atomic i{bits} pointer first-field chain targets {field:?}"
                    ));
                }
            }
        };
        let LlType::Ptr(addrspace) = self.resolve_type(&ptr_arg.ty)? else {
            return Err(format!(
                "native emitter: atomic i{bits} pointer argument has type {:?}",
                ptr_arg.ty
            ));
        };
        let storage = self.pointer_storage_for(&ptr_arg.value, addrspace)?;
        let ptr_type = self.ptr_type_id(storage, &leaf_ty)?;
        let zero = self.const_uint(0)?;
        let result = self.fresh();
        instructions.push(Self::inst(
            Op::InBoundsAccessChain,
            Some(ptr_type),
            Some(result),
            std::iter::once(Operand::IdRef(ptr))
                .chain(std::iter::repeat_n(Operand::IdRef(zero), depth))
                .collect(),
        ));
        if leaf_ty == LlType::Float {
            return self.bitcast_pointer_to_atomic_i32(ptr_arg, result, instructions);
        }
        Ok(result)
    }

    pub(in crate::native::emitter) fn atomic_pointer_guard(&self, ptr: Word) -> Option<Word> {
        self.atomic_pointer_guards.get(&ptr).copied()
    }

    pub(in crate::native::emitter) fn emit_guarded_atomic_value<F>(
        &mut self,
        result: Word,
        result_ll_ty: &LlType,
        guard: Word,
        instructions: &mut Vec<Instruction>,
        emit_atomic: F,
    ) -> Result<(), String>
    where
        F: FnOnce(&mut Self, Word, &mut Vec<Instruction>) -> Result<(), String>,
    {
        let access_label = self.fresh();
        let zero_label = self.fresh();
        let merge_label = self.fresh();
        let atomic_result = self.fresh();
        let result_ty = self.type_id(result_ll_ty)?;
        let zero = if *result_ll_ty == LlType::Int(32) {
            self.const_uint(0)?
        } else {
            self.const_null(result_ll_ty)?
        };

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
        emit_atomic(self, atomic_result, instructions)?;
        // If `emit_atomic` introduced local control flow (e.g. a CAS retry loop), the incoming
        // edge to `merge_label` leaves its exit block rather than `access_label`.
        let access_exit_label = instructions
            .iter()
            .rev()
            .find(|inst| inst.class.opcode == Op::Label)
            .and_then(|inst| inst.result_id)
            .unwrap_or(access_label);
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
                Operand::IdRef(atomic_result),
                Operand::IdRef(access_exit_label),
            ],
        ));
        Ok(())
    }

    pub(in crate::native::emitter) fn emit_guarded_i32_atomic_store<F>(
        &mut self,
        guard: Word,
        instructions: &mut Vec<Instruction>,
        emit_atomic: F,
    ) -> Result<(), String>
    where
        F: FnOnce(&mut Vec<Instruction>) -> Result<(), String>,
    {
        let access_label = self.fresh();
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
                Operand::IdRef(access_label),
                Operand::IdRef(merge_label),
            ],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(access_label), vec![]));
        emit_atomic(instructions)?;
        instructions.push(Self::inst(
            Op::Branch,
            None,
            None,
            vec![Operand::IdRef(merge_label)],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(merge_label), vec![]));
        Ok(())
    }

    pub(in crate::native::emitter) fn bitcast_pointer_to_atomic_i32(
        &mut self,
        ptr_arg: &TypedValue,
        ptr: Word,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Word, String> {
        let LlType::Ptr(addrspace) = self.resolve_type(&ptr_arg.ty)? else {
            return Err(format!(
                "native emitter: atomic i32 pointer argument has type {:?}",
                ptr_arg.ty
            ));
        };
        let storage = self.pointer_storage_for(&ptr_arg.value, addrspace)?;
        let ptr_type = self.ptr_type_id(storage, &LlType::Int(32))?;
        let result = self.fresh();
        instructions.push(Self::inst(
            Op::Bitcast,
            Some(ptr_type),
            Some(result),
            vec![Operand::IdRef(ptr)],
        ));
        Ok(result)
    }

    pub(in crate::native::emitter) fn atomic_f32_target(
        &mut self,
        ptr_arg: &TypedValue,
        prefer_u32: bool,
        required_access: u64,
        instructions: &mut Vec<Instruction>,
    ) -> Result<AtomicF32Target, String> {
        if let LlValue::Local(name) = &ptr_arg.value {
            if let Some(raw) = self.raw_offsets.get(name).cloned() {
                if raw.device_addr_base.is_some() {
                    self.used_device_address = true;
                    let address = self.materialize_device_address(&raw, instructions)?;
                    let leaf_ty = if prefer_u32 {
                        LlType::Int(32)
                    } else {
                        LlType::Float
                    };
                    let ptr_type =
                        self.ptr_type_id(StorageClass::PhysicalStorageBuffer, &leaf_ty)?;
                    let ptr = self.fresh();
                    instructions.push(Self::inst(
                        Op::ConvertUToPtr,
                        Some(ptr_type),
                        Some(ptr),
                        vec![Operand::IdRef(address)],
                    ));
                    if let Some(guard) =
                        self.bda_access_guard(&raw, address, 4, required_access, instructions)?
                    {
                        self.atomic_pointer_guards.insert(ptr, guard);
                    }
                    return Ok(if prefer_u32 {
                        AtomicF32Target::U32Ptr(ptr)
                    } else {
                        AtomicF32Target::FloatPtr(ptr)
                    });
                }
                let ptr = self.emit_raw_word_pointer_for_access(&raw, 0, Some(4), instructions)?;
                return Ok(AtomicF32Target::U32Ptr(ptr));
            }
        }
        if matches!(&ptr_arg.value, LlValue::Local(name) if self.unmodeled_pointers.contains(name))
        {
            return Ok(if prefer_u32 {
                AtomicF32Target::U32Ptr(self.unmodeled_atomic_i32_pointer()?)
            } else {
                AtomicF32Target::FloatPtr(self.unmodeled_atomic_f32_pointer()?)
            });
        }
        let ptr = self.value_id_in(&ptr_arg.value, &ptr_arg.ty, instructions)?;
        let Some(pointee) = self.pointer_pointee_for_value(&ptr_arg.value)? else {
            return Ok(if prefer_u32 {
                AtomicF32Target::U32Ptr(ptr)
            } else {
                AtomicF32Target::FloatPtr(ptr)
            });
        };
        let pointee = self.resolve_type(&pointee)?;
        if pointee == LlType::Float {
            return Ok(AtomicF32Target::FloatPtr(ptr));
        }
        if pointee == LlType::Int(32) {
            return Ok(AtomicF32Target::U32Ptr(ptr));
        }

        if !matches!(pointee, LlType::Struct(_) | LlType::Array(_, _)) {
            return Err(format!(
                "native emitter: atomic f32 pointer targets {pointee:?}"
            ));
        }
        let mut field = pointee;
        let mut depth = 0usize;
        let leaf_ty = loop {
            field = self.resolve_type(&field)?;
            match field {
                LlType::Float => break LlType::Float,
                LlType::Int(32) => break LlType::Int(32),
                LlType::Struct(ref fields) if !fields.is_empty() => {
                    field = fields[0].clone();
                    depth += 1;
                }
                LlType::Array(ref element, count) if count > 0 => {
                    field = element.as_ref().clone();
                    depth += 1;
                }
                _ => {
                    return Err(format!(
                        "native emitter: atomic f32 pointer first-field chain targets {field:?}"
                    ));
                }
            }
        };
        let LlType::Ptr(addrspace) = self.resolve_type(&ptr_arg.ty)? else {
            return Err(format!(
                "native emitter: atomic f32 pointer argument has type {:?}",
                ptr_arg.ty
            ));
        };
        let storage = self.pointer_storage_for(&ptr_arg.value, addrspace)?;
        let ptr_type = self.ptr_type_id(storage, &leaf_ty)?;
        let zero = self.const_uint(0)?;
        let result = self.fresh();
        instructions.push(Self::inst(
            Op::InBoundsAccessChain,
            Some(ptr_type),
            Some(result),
            std::iter::once(Operand::IdRef(ptr))
                .chain(std::iter::repeat_n(Operand::IdRef(zero), depth))
                .collect(),
        ));
        Ok(if leaf_ty == LlType::Int(32) {
            AtomicF32Target::U32Ptr(result)
        } else {
            AtomicF32Target::FloatPtr(result)
        })
    }

    /// Structured CAS retry loop performing float32 RMW (`add`/`sub`/`min`/`max`) over a `u32`
    /// atomic word pointer. Emits a canonical `do { ... } while (actual != expected)` loop where
    /// the latch (`cont_lbl`) carries the conditional back-edge to `hdr_lbl` / `exit_lbl`.
    pub(in crate::native::emitter) fn emit_f32_cas_loop(
        &mut self,
        result: Word,
        u32_ptr: Word,
        operand_f32: Word,
        op: FloatCasOp,
        scope_kind: Scope,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let u32_ty = self.type_id(&LlType::Int(32))?;
        let f32_ty = self.type_id(&LlType::Float)?;
        let bool_ty = self.type_id(&LlType::Bool)?;
        let scope = self.const_uint(scope_kind as u32)?;
        let load_sem = self.const_uint(
            Self::atomic_i32_memory_semantics(scope_kind, MemorySemantics::ACQUIRE).bits(),
        )?;
        let succ_sem = self.const_uint(
            Self::atomic_i32_memory_semantics(scope_kind, MemorySemantics::ACQUIRE_RELEASE).bits(),
        )?;
        let fail_sem = load_sem;

        let init_bits = self.fresh();
        let pre_lbl = self.fresh();
        let hdr_lbl = self.fresh();
        let body_lbl = self.fresh();
        let cont_lbl = self.fresh();
        let exit_lbl = self.fresh();
        let expected = self.fresh();
        let expected_f = self.fresh();
        let desired_f = self.fresh();
        let desired = self.fresh();
        let actual = self.fresh();
        let retry = self.fresh();

        instructions.push(Self::inst(
            Op::AtomicLoad,
            Some(u32_ty),
            Some(init_bits),
            vec![
                Operand::IdRef(u32_ptr),
                Operand::IdScope(scope),
                Operand::IdMemorySemantics(load_sem),
            ],
        ));
        instructions.push(Self::inst(
            Op::Branch,
            None,
            None,
            vec![Operand::IdRef(pre_lbl)],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(pre_lbl), vec![]));
        instructions.push(Self::inst(
            Op::Branch,
            None,
            None,
            vec![Operand::IdRef(hdr_lbl)],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(hdr_lbl), vec![]));
        instructions.push(Self::inst(
            Op::Phi,
            Some(u32_ty),
            Some(expected),
            vec![
                Operand::IdRef(init_bits),
                Operand::IdRef(pre_lbl),
                Operand::IdRef(actual),
                Operand::IdRef(cont_lbl),
            ],
        ));
        instructions.push(Self::inst(
            Op::LoopMerge,
            None,
            None,
            vec![
                Operand::IdRef(exit_lbl),
                Operand::IdRef(cont_lbl),
                Operand::LoopControl(spirv::LoopControl::NONE),
            ],
        ));
        instructions.push(Self::inst(
            Op::Branch,
            None,
            None,
            vec![Operand::IdRef(body_lbl)],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(body_lbl), vec![]));
        instructions.push(Self::inst(
            Op::Bitcast,
            Some(f32_ty),
            Some(expected_f),
            vec![Operand::IdRef(expected)],
        ));
        match op {
            FloatCasOp::Add => instructions.push(Self::inst(
                Op::FAdd,
                Some(f32_ty),
                Some(desired_f),
                vec![Operand::IdRef(expected_f), Operand::IdRef(operand_f32)],
            )),
            FloatCasOp::Sub => instructions.push(Self::inst(
                Op::FSub,
                Some(f32_ty),
                Some(desired_f),
                vec![Operand::IdRef(expected_f), Operand::IdRef(operand_f32)],
            )),
            FloatCasOp::Min | FloatCasOp::Max => {
                let glsl = self.glsl_ext_inst_import();
                let ext_op = if matches!(op, FloatCasOp::Min) {
                    GlslStd450Op::NMin
                } else {
                    GlslStd450Op::NMax
                };
                instructions.push(Self::inst(
                    Op::ExtInst,
                    Some(f32_ty),
                    Some(desired_f),
                    vec![
                        Operand::IdRef(glsl),
                        Operand::LiteralExtInstInteger(ext_op as u32),
                        Operand::IdRef(expected_f),
                        Operand::IdRef(operand_f32),
                    ],
                ));
            }
        }
        instructions.push(Self::inst(
            Op::Bitcast,
            Some(u32_ty),
            Some(desired),
            vec![Operand::IdRef(desired_f)],
        ));
        instructions.push(Self::inst(
            Op::AtomicCompareExchange,
            Some(u32_ty),
            Some(actual),
            vec![
                Operand::IdRef(u32_ptr),
                Operand::IdScope(scope),
                Operand::IdMemorySemantics(succ_sem),
                Operand::IdMemorySemantics(fail_sem),
                Operand::IdRef(desired),
                Operand::IdRef(expected),
            ],
        ));
        instructions.push(Self::inst(
            Op::INotEqual,
            Some(bool_ty),
            Some(retry),
            vec![Operand::IdRef(actual), Operand::IdRef(expected)],
        ));
        instructions.push(Self::inst(
            Op::Branch,
            None,
            None,
            vec![Operand::IdRef(cont_lbl)],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(cont_lbl), vec![]));
        instructions.push(Self::inst(
            Op::BranchConditional,
            None,
            None,
            vec![
                Operand::IdRef(retry),
                Operand::IdRef(hdr_lbl),
                Operand::IdRef(exit_lbl),
            ],
        ));
        instructions.push(Self::inst(Op::Label, None, Some(exit_lbl), vec![]));
        instructions.push(Self::inst(
            Op::Bitcast,
            Some(f32_ty),
            Some(result),
            vec![Operand::IdRef(expected)],
        ));
        Ok(())
    }

    pub(in crate::native::emitter) fn unmodeled_atomic_int_pointer(
        &mut self,
        bits: u32,
    ) -> Result<Word, String> {
        let ptr_type = self.ptr_type_id(StorageClass::Workgroup, &LlType::Int(bits))?;
        let result = self.fresh();
        self.module.types_global_values.push(Self::inst(
            Op::Variable,
            Some(ptr_type),
            Some(result),
            vec![Operand::StorageClass(StorageClass::Workgroup)],
        ));
        Ok(result)
    }

    pub(in crate::native::emitter) fn unmodeled_atomic_i32_pointer(
        &mut self,
    ) -> Result<Word, String> {
        self.unmodeled_atomic_int_pointer(32)
    }

    fn workgroup_i32_pointer_for_address(&mut self, address: u64) -> Result<Word, String> {
        if let Some(pointer) = self.workgroup_i32_addresses.get(&address) {
            return Ok(*pointer);
        }
        let ptr_type = self.ptr_type_id(StorageClass::Workgroup, &LlType::Int(32))?;
        let pointer = self.fresh();
        self.module.types_global_values.push(Self::inst(
            Op::Variable,
            Some(ptr_type),
            Some(pointer),
            vec![Operand::StorageClass(StorageClass::Workgroup)],
        ));
        self.workgroup_i32_addresses.insert(address, pointer);
        Ok(pointer)
    }

    pub(in crate::native::emitter) fn unmodeled_atomic_f32_pointer(
        &mut self,
    ) -> Result<Word, String> {
        let ptr_type = self.ptr_type_id(StorageClass::Workgroup, &LlType::Float)?;
        let result = self.fresh();
        self.module.types_global_values.push(Self::inst(
            Op::Variable,
            Some(ptr_type),
            Some(result),
            vec![Operand::StorageClass(StorageClass::Workgroup)],
        ));
        Ok(result)
    }
}
