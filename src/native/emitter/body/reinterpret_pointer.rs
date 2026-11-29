//! Byte-neutral responsibility split of the former monolith impl; see the parent module.

use super::*;

impl Emitter {
    pub(in crate::native::emitter) fn emit_aggregate_prefix_pointer_reinterpret_load(
        &mut self,
        result_name: &str,
        pointee: &LlType,
        result_ty: &LlType,
        ptr_value: &TypedValue,
        ptr: Word,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        if !self.bda_device_pointers || !matches!(result_ty, LlType::Ptr(_)) {
            return Ok(false);
        }
        let storage = match self.resolve_type(&ptr_value.ty)? {
            LlType::Ptr(addrspace) => self.pointer_storage_for(&ptr_value.value, addrspace)?,
            other => {
                return Err(format!(
                    "native emitter: load pointer is not a pointer: {other:?}"
                ))
            }
        };
        let (address, payload_words) = if let Some((field_ty, access_path)) =
            first_aggregate_leaf(pointee, &|ty| *ty == LlType::Int(64), false)
        {
            let field_ptr_ty = self.ptr_type_id(storage, &field_ty)?;
            let field_ptr = self.fresh();
            let mut operands = vec![Operand::IdRef(ptr)];
            for index in access_path {
                operands.push(Operand::IdRef(self.const_uint(index)?));
            }
            instructions.push(Self::inst(
                Op::InBoundsAccessChain,
                Some(field_ptr_ty),
                Some(field_ptr),
                operands,
            ));
            let field_type = self.type_id(&field_ty)?;
            let address = self.fresh();
            instructions.push(Self::inst(
                Op::Load,
                Some(field_type),
                Some(address),
                vec![Operand::IdRef(field_ptr)],
            ));
            (address, None)
        } else {
            let Some(fields) = self.leading_i32_scalar_accesses(pointee, 8)? else {
                return Ok(false);
            };
            if fields.len() != 2 {
                return Ok(false);
            }
            let mut words = fields.into_iter().map(|(access_path, field_ty)| {
                self.emit_i32_scalar_field_load(ptr, storage, &access_path, &field_ty, instructions)
            });
            let low = words.next().transpose()?.expect("two leading words");
            let high = words.next().transpose()?.expect("two leading words");
            (
                self.combine_pointer_payload_words(low, high, instructions)?,
                Some((low, high)),
            )
        };
        self.emit_device_address_nullness(result_name, address, instructions)?;
        let LlType::Ptr(addrspace) = result_ty else {
            unreachable!()
        };
        let mut raw = RawBufferOffset::root(format!(".bda_{address}"), *addrspace);
        raw.device_addr_base = Some(address);
        self.raw_offsets.insert(result_name.to_string(), raw);
        if let Some(payload_words) = payload_words {
            self.pointer_payload_words
                .insert(result_name.to_string(), payload_words);
        }
        self.pointer_storage
            .insert(result_name.to_string(), StorageClass::PhysicalStorageBuffer);
        self.pointer_pointees
            .insert(result_name.to_string(), LlType::Int(8));
        self.used_device_address = true;
        Ok(true)
    }

    pub(in crate::native::emitter) fn emit_i32_pair_struct_to_i64_load(
        &mut self,
        result: Word,
        pointee: &LlType,
        result_ty: &LlType,
        ptr: Word,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        if !is_i32_pair_struct(pointee) || *result_ty != LlType::Int(64) {
            return Ok(false);
        }
        let struct_type = self.type_id(pointee)?;
        let loaded = self.fresh();
        instructions.push(Self::inst(
            Op::Load,
            Some(struct_type),
            Some(loaded),
            vec![Operand::IdRef(ptr)],
        ));
        let uint = self.type_id(&LlType::Int(32))?;
        let low_word = self.fresh();
        instructions.push(Self::inst(
            Op::CompositeExtract,
            Some(uint),
            Some(low_word),
            vec![Operand::IdRef(loaded), Operand::LiteralBit32(0)],
        ));
        let high_word = self.fresh();
        instructions.push(Self::inst(
            Op::CompositeExtract,
            Some(uint),
            Some(high_word),
            vec![Operand::IdRef(loaded), Operand::LiteralBit32(1)],
        ));
        self.emit_join_i32_words_as_i64(result, low_word, high_word, instructions)?;
        Ok(true)
    }

    pub(in crate::native::emitter) fn emit_aggregate_prefix_integer_reinterpret_load(
        &mut self,
        result: Word,
        pointee: &LlType,
        result_ty: &LlType,
        ptr_value: &TypedValue,
        ptr: Word,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        if !matches!(
            pointee,
            LlType::Array(_, _) | LlType::Struct(_) | LlType::Vector(_, _)
        ) {
            return Ok(false);
        }
        let LlType::Int(bits) = result_ty else {
            return Ok(false);
        };
        if *bits == 0 || bits % 32 != 0 {
            return Ok(false);
        }
        let byte_count = u64::from(bits / 8);
        let Some(fields) = self.leading_i32_scalar_accesses(pointee, byte_count)? else {
            return Ok(false);
        };

        let storage = match self.resolve_type(&ptr_value.ty)? {
            LlType::Ptr(addrspace) => self.pointer_storage_for(&ptr_value.value, addrspace)?,
            other => {
                return Err(format!(
                    "native emitter: load pointer is not a pointer: {other:?}"
                ))
            }
        };
        let result_type = self.type_id(result_ty)?;
        let mut acc = None;
        for (word_index, (access_path, field_ty)) in fields.into_iter().enumerate() {
            let word = self.emit_i32_scalar_field_load(
                ptr,
                storage,
                &access_path,
                &field_ty,
                instructions,
            )?;
            let term = if *bits == 32 {
                word
            } else {
                let widened = self.fresh();
                instructions.push(Self::inst(
                    Op::UConvert,
                    Some(result_type),
                    Some(widened),
                    vec![Operand::IdRef(word)],
                ));
                if word_index == 0 {
                    widened
                } else {
                    let shifted = self.fresh();
                    let shift = self.const_signed_int(*bits, (word_index as i64) * 32)?;
                    instructions.push(Self::inst(
                        Op::ShiftLeftLogical,
                        Some(result_type),
                        Some(shifted),
                        vec![Operand::IdRef(widened), Operand::IdRef(shift)],
                    ));
                    shifted
                }
            };
            acc = Some(if let Some(prev) = acc {
                let combined = if word_index + 1 == (*bits / 32) as usize {
                    result
                } else {
                    self.fresh()
                };
                instructions.push(Self::inst(
                    Op::BitwiseOr,
                    Some(result_type),
                    Some(combined),
                    vec![Operand::IdRef(prev), Operand::IdRef(term)],
                ));
                combined
            } else {
                term
            });
        }
        if acc != Some(result) {
            instructions.push(Self::inst(
                Op::CopyObject,
                Some(result_type),
                Some(result),
                vec![Operand::IdRef(acc.ok_or_else(|| {
                    "native emitter: aggregate-prefix reinterpret load produced no accumulator"
                        .to_string()
                })?)],
            ));
        }
        Ok(true)
    }

    pub(in crate::native::emitter) fn emit_pointer_to_local_field_store(
        &mut self,
        object: &TypedValue,
        ptr: &TypedValue,
        pointee: &LlType,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        let object_ty = self.resolve_type(&object.ty)?;
        if !matches!(object_ty, LlType::Ptr(_)) {
            return Ok(false);
        }
        // LLVM writes a pointer into a local aggregate's first pointer member either through a GEP
        // at the member or through `bitcast ptr %aggregate to ptr`. The bitcast spells a one-word
        // store at the aggregate's address, which is the same member when that member is first.
        let aggregate_prefix = if local_pointer_field_pointee(pointee) {
            None
        } else if matches!(pointee, LlType::Array(_, _) | LlType::Struct(_)) {
            first_aggregate_leaf(pointee, &|leaf| bitcast_width(leaf) == Some(64), false)
                .filter(|(_, path)| path.iter().all(|index| *index == 0))
        } else {
            None
        };
        if !local_pointer_field_pointee(pointee) && aggregate_prefix.is_none() {
            return Ok(false);
        }
        if self.large_buffer_addressing && self.bda_phi_value_is_addressable(&object.value) {
            if let Some(slots) = self.local_bda_bounds_slots_for_pointer(ptr, instructions)? {
                let address = self.bda_phi_address_id(&object.value, instructions)?;
                self.emit_local_bda_bounds_slots_store(slots, object, instructions)?;
                let pointer = self.value_id_in(&ptr.value, &ptr.ty, instructions)?;
                instructions.push(Self::inst(
                    Op::Store,
                    None,
                    None,
                    vec![Operand::IdRef(pointer), Operand::IdRef(address)],
                ));
                if let Some(key) = self.local_pointer_field_key(ptr)? {
                    self.local_pointer_fields.insert(key, object.clone());
                }
                return Ok(true);
            }
        }
        let Some(mut key) = self.local_pointer_field_key(ptr)? else {
            return Ok(false);
        };
        if let Some((_, path)) = &aggregate_prefix {
            key.indices.extend(path.iter().copied());
        }

        let mut ptr_id = self.value_id(&ptr.value, &ptr.ty)?;
        if let Some((_, path)) = &aggregate_prefix {
            let storage = match self.resolve_type(&ptr.ty)? {
                LlType::Ptr(addrspace) => self.pointer_storage_for(&ptr.value, addrspace)?,
                other => {
                    return Err(format!(
                        "native emitter: local pointer field store is not a pointer: {other:?}"
                    ))
                }
            };
            ptr_id = self.emit_aggregate_field_pointer(
                storage,
                &LlType::Int(64),
                ptr_id,
                path,
                instructions,
            )?;
        }
        let object_has_concrete_bda = match &object.value {
            LlValue::Local(name) => {
                self.bda_direct_addresses.contains_key(name)
                    || self.raw_offsets.get(name).is_some_and(|raw| {
                        !raw.unmodelable
                            && (raw.device_addr_base.is_some()
                                || self.bda_direct_addresses.contains_key(&raw.root))
                    })
            }
            _ => false,
        };
        if self.bda_device_pointers
            && ((*pointee == LlType::Int(64) && self.bda_phi_value_is_addressable(&object.value))
                || (matches!(pointee, LlType::Ptr(1 | 2))
                    && matches!(object_ty, LlType::Ptr(1 | 2))
                    && object_has_concrete_bda))
        {
            let address = self.bda_phi_address_id(&object.value, instructions)?;
            if self.large_buffer_addressing {
                self.emit_local_bda_bounds_store(&key, object, instructions)?;
            }
            self.emit_sidecar.local_pointer_field_stores.push(
                crate::emit_sidecar::LocalPointerFieldStore {
                    id: address,
                    source: address,
                    root: key.root,
                    indices: key.indices.clone(),
                },
            );
            instructions.push(Self::inst(
                Op::Store,
                None,
                None,
                vec![Operand::IdRef(ptr_id), Operand::IdRef(address)],
            ));
            self.local_pointer_fields.insert(key, object.clone());
            return Ok(true);
        }
        if self.bda_device_pointers && *pointee == LlType::Int(64) {
            if let LlValue::Local(object_name) = &object.value {
                if let Some(address) = self.bda_direct_addresses.get(object_name).copied() {
                    self.emit_sidecar.local_pointer_field_stores.push(
                        crate::emit_sidecar::LocalPointerFieldStore {
                            id: address,
                            source: address,
                            root: key.root,
                            indices: key.indices.clone(),
                        },
                    );
                    instructions.push(Self::inst(
                        Op::Store,
                        None,
                        None,
                        vec![Operand::IdRef(ptr_id), Operand::IdRef(address)],
                    ));
                    self.local_pointer_fields.insert(key, object.clone());
                    return Ok(true);
                }
            }
        }
        let zero_ty = self.type_id(&LlType::Int(64))?;
        let zero = self.fresh();
        self.module.types_global_values.push(Self::inst(
            Op::ConstantNull,
            Some(zero_ty),
            Some(zero),
            vec![],
        ));
        // Local pointer fields use an integer payload plus the typed sidecar carrier. A literal
        // null/undef has no pointer payload to preserve: its exact stored representation is this
        // integer zero. Do not construct a Private/Function OpConstantNull merely to name the
        // sidecar source; such logical pointer constants are not legal Vulkan SPIR-V.
        let source = if matches!(object.value, LlValue::Zero | LlValue::Undef) {
            zero
        } else {
            self.value_id(&object.value, &object.ty)?
        };
        self.emit_sidecar.local_pointer_field_stores.push(
            crate::emit_sidecar::LocalPointerFieldStore {
                id: zero,
                source,
                root: key.root,
                indices: key.indices.clone(),
            },
        );
        instructions.push(Self::inst(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(ptr_id), Operand::IdRef(zero)],
        ));
        self.local_pointer_fields.insert(key, object.clone());
        Ok(true)
    }

    pub(in crate::native::emitter) fn emit_pointer_from_local_field_load(
        &mut self,
        result_name: &str,
        result: Word,
        result_ty: &LlType,
        ptr: &TypedValue,
        pointee: &LlType,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        let LlType::Ptr(_addrspace) = result_ty else {
            return Ok(false);
        };
        if !local_pointer_field_pointee(pointee) {
            return Ok(false);
        }
        let Some(key) = self.local_pointer_field_key(ptr)? else {
            return Ok(false);
        };
        let stored_addressable = self
            .local_pointer_fields
            .get(&key)
            .is_some_and(|stored| self.bda_phi_value_is_addressable(&stored.value));
        if !self.opaque_resource_pointers.contains(result_name)
            && (self.bda_forwards_local_pointer_field(result_name, result_ty)
                || (self.large_buffer_addressing
                    && matches!(result_ty, LlType::Ptr(1 | 2))
                    && stored_addressable))
        {
            let pointer = self.value_id_in(&ptr.value, &ptr.ty, instructions)?;
            self.emit_bda_address_from_field(result_name, result_ty, pointer, &key, instructions)?;
            return Ok(true);
        }
        self.emit_pointer_from_local_field_key(result_name, result, result_ty, &key, instructions)?;
        Ok(true)
    }

    /// True when a pointer read out of a LOCAL aggregate field is a device address this module
    /// forwards, i.e. the field holds an `i64` payload that is really a `device` pointer. Both
    /// spellings of the field access have to ask the same question: LLVM writes the zero-offset
    /// member either as a GEP or as a bare `bitcast`, and only the GEP arrives with the field's own
    /// `i64` pointee attached.
    pub(in crate::native::emitter) fn bda_forwards_local_pointer_field(
        &self,
        result_name: &str,
        result_ty: &LlType,
    ) -> bool {
        self.bda_device_pointers
            && !self.opaque_resource_pointers.contains(result_name)
            && matches!(result_ty, LlType::Ptr(1 | 2))
            && self.bda_forward_addresses.contains(result_name)
    }

    /// Read the 64-bit device address a local aggregate field holds and register the result as an
    /// address-rooted pointer. `field_pointer` must already point AT the field (an `i64` payload),
    /// not at the aggregate containing it.
    fn is_trusted_ro_bda_value(&self, name: &str) -> bool {
        self.ir
            .trusted_ro_bda_values
            .contains(&(self.current_function.clone(), name.to_string()))
    }

    pub(in crate::native::emitter) fn emit_bda_address_from_field(
        &mut self,
        result_name: &str,
        result_ty: &LlType,
        field_pointer: Word,
        key: &LocalPointerField,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let bounds = self.emit_local_bda_bounds_load(key, instructions)?;
        let trusted_ro = self.is_trusted_ro_bda_value(result_name);
        self.emit_local_bda_pointer_load(
            result_name,
            result_ty,
            field_pointer,
            bounds,
            trusted_ro,
            instructions,
        )
    }

    fn emit_local_bda_pointer_load(
        &mut self,
        result_name: &str,
        result_ty: &LlType,
        field_pointer: Word,
        bounds: Option<RawBufferBounds>,
        trusted_ro: bool,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let LlType::Ptr(addrspace) = result_ty else {
            return Err("native emitter: local BDA field load is not a pointer".into());
        };
        let address_type = self.type_id(&LlType::Int(64))?;
        let address = self.result_id(&bda_address_name(result_name), &LlType::Int(64))?;
        instructions.push(Self::inst(
            Op::Load,
            Some(address_type),
            Some(address),
            vec![Operand::IdRef(field_pointer)],
        ));
        self.bda_address_values.insert(address);
        self.bda_direct_addresses
            .insert(result_name.to_string(), address);
        let mut raw = RawBufferOffset::root(format!(".bda_{address}"), *addrspace);
        raw.device_addr_base = Some(address);
        raw.table_bounds = bounds;
        raw.trusted_ro_bda = trusted_ro;
        self.raw_offsets.insert(result_name.to_string(), raw);
        self.pointer_storage
            .insert(result_name.to_string(), StorageClass::PhysicalStorageBuffer);
        self.pointer_pointees
            .insert(result_name.to_string(), LlType::Int(8));
        self.emit_device_address_nullness(result_name, address, instructions)?;
        self.used_device_address = true;
        Ok(())
    }

    fn local_bda_bounds_type(&self, ty: &LlType) -> Result<(LlType, bool), String> {
        Ok(match self.resolve_type(ty)? {
            LlType::Ptr(1 | 2) => (
                LlType::Struct(vec![
                    LlType::Int(64),
                    LlType::Int(64),
                    LlType::Int(64),
                    LlType::Bool,
                ]),
                true,
            ),
            LlType::Ptr(_) => (LlType::Int(64), false),
            LlType::Struct(fields) => {
                let mut shadow = Vec::with_capacity(fields.len());
                let mut contains_device_pointer = false;
                for field in fields {
                    let (ty, contains) = self.local_bda_bounds_type(&field)?;
                    shadow.push(ty);
                    contains_device_pointer |= contains;
                }
                (LlType::Struct(shadow), contains_device_pointer)
            }
            LlType::Array(element, count) => {
                let (ty, contains) = self.local_bda_bounds_type(&element)?;
                (LlType::Array(Box::new(ty), count), contains)
            }
            ty => (ty, false),
        })
    }

    pub(in crate::native::emitter) fn emit_local_bda_bounds_allocation(
        &mut self,
        root: Word,
        ty: &LlType,
    ) -> Result<(), String> {
        if !self.large_buffer_addressing {
            return Ok(());
        }
        let (ty, contains) = self.local_bda_bounds_type(ty)?;
        if contains {
            let pointer_ty = self.ptr_type_id(StorageClass::Function, &ty)?;
            let zero = self.const_null(&ty)?;
            let shadow = self.fresh();
            self.bda_local_variables.push(Self::inst(
                Op::Variable,
                Some(pointer_ty),
                Some(shadow),
                vec![
                    Operand::StorageClass(StorageClass::Function),
                    Operand::IdRef(zero),
                ],
            ));
            self.bda_local_bounds_roots.insert(root, shadow);
            self.bda_local_bounds_root_types.insert(root, ty);
        }
        Ok(())
    }

    fn emit_local_bda_shadow_slots(
        &mut self,
        shadow: Word,
        indices: &[Word],
        instructions: &mut Vec<Instruction>,
    ) -> Result<[Word; 4], String> {
        let mut slots = [0; 4];
        for (index, slot) in slots.iter_mut().enumerate() {
            let ty = if index == 3 {
                LlType::Bool
            } else {
                LlType::Int(64)
            };
            let pointer_ty = self.ptr_type_id(StorageClass::Function, &ty)?;
            let mut operands = vec![Operand::IdRef(shadow)];
            operands.extend(indices.iter().copied().map(Operand::IdRef));
            operands.push(Operand::IdRef(self.const_uint(index as u32)?));
            *slot = self.fresh();
            instructions.push(Self::inst(
                Op::InBoundsAccessChain,
                Some(pointer_ty),
                Some(*slot),
                operands,
            ));
        }
        Ok(slots)
    }

    fn local_bda_bounds_slots_for_pointer(
        &mut self,
        pointer: &TypedValue,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Option<[Word; 4]>, String> {
        let LlValue::Local(name) = &pointer.value else {
            return Ok(None);
        };
        let (root, indices) = if let Some(provenance) = self.gep_provenance.get(name).cloned() {
            if !self.bda_local_bounds_roots.contains_key(&provenance.root)
                || !matches!(
                    self.resolve_type(&gep_pointee(&provenance.source_ty, &provenance.indices)?)?,
                    LlType::Ptr(1 | 2)
                )
            {
                return Ok(None);
            }
            let indices = gep_spirv_indices(&provenance.indices)?
                .iter()
                .map(|index| self.value_id_in(&index.value, &index.ty, instructions))
                .collect::<Result<Vec<_>, _>>()?;
            (provenance.root, indices)
        } else if let Some((id, _)) = self.values.get(name) {
            (*id, Vec::new())
        } else {
            return Ok(None);
        };
        let Some(shadow) = self.bda_local_bounds_roots.get(&root).copied() else {
            return Ok(None);
        };
        self.emit_local_bda_shadow_slots(shadow, &indices, instructions)
            .map(Some)
    }

    fn local_bda_bounds_slots(
        &mut self,
        key: &LocalPointerField,
        instructions: &mut Vec<Instruction>,
    ) -> Result<[Word; 4], String> {
        // `local_bda_bounds_type` shadows `Ptr(1|2)` only; at any other path the shadow holds a
        // scalar, and appending descriptor slots there would index into it.
        let shadow_slots = self
            .bda_local_bounds_roots
            .get(&key.root)
            .copied()
            .filter(|_| {
                self.bda_local_bounds_root_types
                    .get(&key.root)
                    .is_some_and(|ty| shadow_path_is_bounds_descriptor(ty, &key.indices))
            });
        if let Some(shadow) = shadow_slots {
            let indices = key
                .indices
                .iter()
                .map(|&index| self.const_uint(index))
                .collect::<Result<Vec<_>, _>>()?;
            return self.emit_local_bda_shadow_slots(shadow, &indices, instructions);
        }
        if let Some(slots) = self.bda_local_field_bounds.get(key) {
            return Ok(*slots);
        }
        let mut slots = [0; 4];
        for (index, slot) in slots.iter_mut().enumerate() {
            let ty = if index == 3 {
                LlType::Bool
            } else {
                LlType::Int(64)
            };
            let pointer_ty = self.ptr_type_id(StorageClass::Function, &ty)?;
            let zero = self.const_null(&ty)?;
            *slot = self.fresh();
            self.bda_local_variables.push(Self::inst(
                Op::Variable,
                Some(pointer_ty),
                Some(*slot),
                vec![
                    Operand::StorageClass(StorageClass::Function),
                    Operand::IdRef(zero),
                ],
            ));
        }
        self.bda_local_field_bounds.insert(key.clone(), slots);
        Ok(slots)
    }

    fn emit_local_bda_bounds_store(
        &mut self,
        key: &LocalPointerField,
        object: &TypedValue,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let slots = self.local_bda_bounds_slots(key, instructions)?;
        self.emit_local_bda_bounds_slots_store(slots, object, instructions)
    }

    fn emit_local_bda_bounds_slots_store(
        &mut self,
        slots: [Word; 4],
        object: &TypedValue,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let bounds = match &object.value {
            LlValue::Local(source) => self
                .raw_offsets
                .get(source)
                .and_then(|raw| raw.table_bounds.clone()),
            _ => None,
        };
        let values = match bounds {
            Some(bounds) => [
                bounds.address,
                bounds.length,
                bounds.access,
                bounds.when.unwrap_or(self.const_bool(true)?),
            ],
            None => {
                let zero = self.const_int(64, 0)?;
                [zero, zero, zero, self.const_bool(false)?]
            }
        };
        for (slot, value) in slots.into_iter().zip(values) {
            instructions.push(Self::inst(
                Op::Store,
                None,
                None,
                vec![Operand::IdRef(slot), Operand::IdRef(value)],
            ));
        }
        Ok(())
    }

    fn emit_local_bda_bounds_load(
        &mut self,
        key: &LocalPointerField,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Option<RawBufferBounds>, String> {
        if !self.large_buffer_addressing {
            return Ok(None);
        }
        let slots = self.local_bda_bounds_slots(key, instructions)?;
        self.emit_local_bda_bounds_slots_load(slots, instructions)
            .map(Some)
    }

    fn emit_local_bda_bounds_slots_load(
        &mut self,
        slots: [Word; 4],
        instructions: &mut Vec<Instruction>,
    ) -> Result<RawBufferBounds, String> {
        let mut values = [0; 4];
        for (index, slot) in slots.into_iter().enumerate() {
            let ty = self.type_id(&if index == 3 {
                LlType::Bool
            } else {
                LlType::Int(64)
            })?;
            values[index] = self.fresh();
            instructions.push(Self::inst(
                Op::Load,
                Some(ty),
                Some(values[index]),
                vec![Operand::IdRef(slot)],
            ));
        }
        Ok(RawBufferBounds {
            address: values[0],
            length: values[1],
            access: values[2],
            when: Some(values[3]),
        })
    }

    pub(in crate::native::emitter) fn emit_pointer_from_local_field_key(
        &mut self,
        result_name: &str,
        result: Word,
        result_ty: &LlType,
        key: &LocalPointerField,
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let LlType::Ptr(addrspace) = result_ty else {
            return Err(format!(
                "native emitter: local pointer field loaded as non-pointer {result_ty:?}"
            ));
        };
        let stored = self
            .local_pointer_fields
            .get(key)
            .cloned()
            .filter(|stored| {
                if !self
                    .ir
                    .preinlined_helper_pointer_loads
                    .contains(result_name)
                {
                    return true;
                }
                match &stored.value {
                    LlValue::Local(source_name) => {
                        self.bda_direct_addresses.contains_key(source_name)
                            || self.raw_offsets.get(source_name).is_some_and(|raw| {
                                raw.device_addr_base.is_some()
                                    || self.bda_direct_addresses.contains_key(&raw.root)
                            })
                            || self.bda_phi_value_is_addressable(&stored.value)
                    }
                    _ => false,
                }
            });
        let Some(stored) = stored else {
            self.emit_unmodeled_byte_pointer_copy(result_name, result, *addrspace, instructions)?;
            self.emit_sidecar.local_pointer_field_loads.push(
                crate::emit_sidecar::LocalPointerFieldLoad {
                    id: result,
                    root: key.root,
                    indices: key.indices.clone(),
                },
            );
            return Ok(());
        };
        self.pointer_forward_values
            .insert(result_name.to_string(), stored.clone());

        if matches!(stored.value, LlValue::Zero | LlValue::Undef) {
            let storage = self.pointer_storage_for(&stored.value, *addrspace)?;
            let pointee = self
                .pointer_pointee_for_value(&stored.value)?
                .unwrap_or(LlType::Int(8));
            let result_type = self.ptr_type_id(storage, &pointee)?;
            self.module.types_global_values.push(Self::inst(
                Op::Undef,
                Some(result_type),
                Some(result),
                vec![],
            ));
            self.pointer_storage
                .insert(result_name.to_string(), storage);
            self.pointer_pointees
                .insert(result_name.to_string(), pointee);
            let is_null = self.const_bool(true)?;
            self.record_pointer_nullness(result_name.to_string(), is_null);
            return Ok(());
        }

        if let LlValue::Local(source_name) = &stored.value {
            if self.pointer_phi_values.contains(source_name)
                && !self.raw_offsets.contains_key(source_name)
            {
                if let Some(incoming) = self.tir_phi_incomings.get(source_name).cloned() {
                    let source_ty = self.resolve_type(&stored.ty)?;
                    self.reserve_bda_address_phi(source_name, &incoming, &source_ty)?;
                }
            }
        }

        let storage = self.pointer_storage_for(&stored.value, *addrspace)?;
        let pointee = self
            .pointer_pointee_for_value(&stored.value)?
            .unwrap_or(LlType::Int(8));
        let address =
            if self.bda_device_pointers && self.bda_phi_value_is_addressable(&stored.value) {
                Some(self.bda_phi_address_id(&stored.value, instructions)?)
            } else {
                None
            };
        let (result_type, source) = if let Some(address) = address {
            self.bda_direct_addresses
                .insert(result_name.to_string(), result);
            let mut raw = RawBufferOffset::root(format!(".bda_{result}"), *addrspace);
            raw.device_addr_base = Some(result);
            if let LlValue::Local(source) = &stored.value {
                if let Some(src_raw) = self.raw_offsets.get(source) {
                    raw.table_bounds = src_raw.table_bounds.clone();
                }
            }
            raw.trusted_ro_bda = self.is_trusted_ro_bda_value(result_name);
            self.raw_offsets.insert(result_name.to_string(), raw);
            self.bda_address_values.insert(result);
            (self.type_id(&LlType::Int(64))?, address)
        } else {
            (
                self.ptr_type_id(storage, &pointee)?,
                self.value_id_in(&stored.value, &stored.ty, instructions)?,
            )
        };
        instructions.push(Self::inst(
            Op::CopyObject,
            Some(result_type),
            Some(result),
            vec![Operand::IdRef(source)],
        ));
        // A logical pointer copy can still be an opaque AIR resource handle whose final image or
        // sampler type is assigned during interface binding. Preserve that field identity so the
        // recovery pass can forward its stored source before retyping. A physical-address copy is
        // already the final 64-bit representation; marking it as a logical field load would make
        // recovery replace the address with the original pointer-typed SSA id.
        if address.is_none() {
            self.emit_sidecar.local_pointer_field_loads.push(
                crate::emit_sidecar::LocalPointerFieldLoad {
                    id: result,
                    root: key.root,
                    indices: key.indices.clone(),
                },
            );
        }
        self.pointer_storage.insert(
            result_name.to_string(),
            if address.is_some() {
                StorageClass::PhysicalStorageBuffer
            } else {
                storage
            },
        );
        self.pointer_pointees
            .insert(result_name.to_string(), pointee);
        if let LlValue::Local(source_name) = &stored.value {
            if address.is_none() {
                if let Some(raw) = self.raw_offsets.get(source_name).cloned() {
                    self.raw_offsets.insert(result_name.to_string(), raw);
                }
            }
            if let Some(nullness) = self.pointer_nullness.get(source_name).copied() {
                self.record_pointer_nullness(result_name.to_string(), nullness);
            }
        }
        Ok(())
    }

    pub(in crate::native::emitter) fn emit_pointer_from_local_dynamic_field_load(
        &mut self,
        result_name: &str,
        result: Word,
        result_ty: &LlType,
        ptr: &TypedValue,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        let static_non_addressable = self
            .local_pointer_field_key(ptr)?
            .and_then(|key| self.local_pointer_fields.get(&key))
            .is_some_and(|stored| !self.bda_phi_value_is_addressable(&stored.value));
        if self.large_buffer_addressing
            && matches!(result_ty, LlType::Ptr(1 | 2))
            && !self.opaque_resource_pointers.contains(result_name)
            && !static_non_addressable
        {
            if let Some(slots) = self.local_bda_bounds_slots_for_pointer(ptr, instructions)? {
                let bounds = self.emit_local_bda_bounds_slots_load(slots, instructions)?;
                let trusted_ro = self.is_trusted_ro_bda_value(result_name);
                let pointer = self.value_id_in(&ptr.value, &ptr.ty, instructions)?;
                self.emit_local_bda_pointer_load(
                    result_name,
                    result_ty,
                    pointer,
                    Some(bounds),
                    trusted_ro,
                    instructions,
                )?;
                return Ok(true);
            }
        }
        staged_emit(instructions, |instructions| {
            let LlType::Ptr(_) = result_ty else {
                return Ok(false);
            };
            let Some((root, prefix, index, suffix)) =
                self.local_pointer_dynamic_field_index(ptr)?
            else {
                return self.emit_pointer_from_local_multidynamic_field_load(
                    result_name,
                    result,
                    result_ty,
                    ptr,
                    instructions,
                );
            };
            let values = self
                .local_pointer_fields
                .iter()
                .filter_map(|(key, value)| {
                    let suffix_start = prefix.len() + 1;
                    (key.root == root
                        && key.indices.len() == suffix_start + suffix.len()
                        && key.indices.starts_with(&prefix)
                        && &key.indices[suffix_start..] == suffix.as_slice())
                    .then(|| (key.indices[prefix.len()], value.clone()))
                })
                .collect::<Vec<_>>();
            let index_id = self.value_id_in(&index.value, &index.ty, instructions)?;
            // Built here, where its inputs are in scope, but recorded only on the paths that
            // actually define `result`. It names `result` as a dynamic field load, and the handlers
            // this one declines to are given the same `result` — so recording it before the
            // remaining checks leaves the sidecar describing an id a different lowering produced.
            let dynamic_field_load = crate::emit_sidecar::LocalPointerDynamicFieldLoad {
                id: result,
                root,
                prefix: prefix.clone(),
                index: index_id,
                suffix: suffix.clone(),
            };
            if values.is_empty() {
                if !self.opaque_resource_pointers.contains(result_name)
                    && self.bda_forwards_local_pointer_field(result_name, result_ty)
                {
                    let pointer = self.value_id_in(&ptr.value, &ptr.ty, instructions)?;
                    let trusted_ro = self.is_trusted_ro_bda_value(result_name);
                    self.emit_local_bda_pointer_load(
                        result_name,
                        result_ty,
                        pointer,
                        None,
                        trusted_ro,
                        instructions,
                    )?;
                    return Ok(true);
                }
                let LlType::Ptr(addrspace) = result_ty else {
                    return Ok(false);
                };
                self.emit_unmodeled_byte_pointer_copy(
                    result_name,
                    result,
                    *addrspace,
                    instructions,
                )?;
                self.emit_sidecar
                    .local_pointer_dynamic_field_loads
                    .push(dynamic_field_load);
                return Ok(true);
            }
            let mut values = values;
            values.sort_by_key(|(idx, _)| *idx);

            if self.bda_device_pointers
                && values
                    .iter()
                    .all(|(_, value)| self.bda_phi_value_is_addressable(&value.value))
            {
                let LlType::Int(bits) = self.resolve_type(&index.ty)? else {
                    return Ok(false);
                };
                let bool_ty = self.type_id(&LlType::Bool)?;
                let mut choices = Vec::with_capacity(values.len());
                for (position, (stored_index, _)) in values.iter().enumerate() {
                    let condition = if position == 0 {
                        None
                    } else {
                        let expected = self.const_int(bits, u64::from(*stored_index))?;
                        let condition = self.fresh();
                        instructions.push(Self::inst(
                            Op::IEqual,
                            Some(bool_ty),
                            Some(condition),
                            vec![Operand::IdRef(index_id), Operand::IdRef(expected)],
                        ));
                        Some(condition)
                    };
                    let mut indices = prefix.clone();
                    indices.push(*stored_index);
                    indices.extend_from_slice(&suffix);
                    choices.push((condition, LocalPointerField { root, indices }));
                }
                self.emit_local_bda_pointer_choice(
                    result_name,
                    result,
                    result_ty,
                    &choices,
                    instructions,
                )?;
                return Ok(true);
            }

            let value_refs = values
                .iter()
                .map(|(_, value)| &value.value)
                .collect::<Vec<_>>();
            let Some(pointer_meta) = self.pointer_merge_meta(&value_refs, result_ty)? else {
                return Ok(false);
            };
            if !matches!(
                pointer_meta.storage,
                StorageClass::StorageBuffer
                    | StorageClass::UniformConstant
                    | StorageClass::Workgroup
            ) {
                return Ok(false);
            }

            let index_ty = self.resolve_type(&index.ty)?;
            let LlType::Int(index_bits) = index_ty else {
                return Ok(false);
            };
            let result_type = self.pointer_aware_type_id(result_ty, Some(&pointer_meta))?;
            let bool_type = self.type_id(&LlType::Bool)?;

            let mut current =
                self.value_id_in(&values[0].1.value, &values[0].1.ty, instructions)?;
            if values.len() == 1 {
                instructions.push(Self::inst(
                    Op::CopyObject,
                    Some(result_type),
                    Some(result),
                    vec![Operand::IdRef(current)],
                ));
            } else {
                for (entry_idx, (stored_index, stored_value)) in values.iter().enumerate().skip(1) {
                    let stored_id =
                        self.value_id_in(&stored_value.value, &stored_value.ty, instructions)?;
                    let index_const = self.const_int(index_bits, *stored_index as u64)?;
                    let is_entry = self.fresh();
                    instructions.push(Self::inst(
                        Op::IEqual,
                        Some(bool_type),
                        Some(is_entry),
                        vec![Operand::IdRef(index_id), Operand::IdRef(index_const)],
                    ));
                    let selected = if entry_idx + 1 == values.len() {
                        result
                    } else {
                        self.fresh()
                    };
                    instructions.push(Self::inst(
                        Op::Select,
                        Some(result_type),
                        Some(selected),
                        vec![
                            Operand::IdRef(is_entry),
                            Operand::IdRef(stored_id),
                            Operand::IdRef(current),
                        ],
                    ));
                    current = selected;
                }
            }

            self.record_pointer_meta(result_name.to_string(), pointer_meta);
            self.dynamic_pointer_tables.insert(
                result_name.to_string(),
                DynamicPointerTable {
                    selector: index_id,
                    selector_bits: index_bits,
                    entries: values,
                },
            );
            if !self.pointer_phi_values.is_empty()
                && !self.pointer_nullness.contains_key(result_name)
            {
                let is_null = self.const_bool(false)?;
                self.record_pointer_nullness(result_name.to_string(), is_null);
            }
            self.emit_sidecar
                .local_pointer_dynamic_field_loads
                .push(dynamic_field_load);
            Ok(true)
        })
    }

    fn emit_local_bda_pointer_choice(
        &mut self,
        name: &str,
        result: Word,
        result_ty: &LlType,
        choices: &[(Option<Word>, LocalPointerField)],
        instructions: &mut Vec<Instruction>,
    ) -> Result<(), String> {
        let LlType::Ptr(addrspace) = result_ty else {
            return Err("native emitter: local BDA choice is not a pointer".into());
        };
        let ty = self.type_id(&LlType::Int(64))?;
        let mut current = None;
        let mut bounds = None;
        for (condition, key) in choices {
            let pointer = if key.indices.is_empty() {
                key.root
            } else {
                let pointer_ty = self.ptr_type_id(StorageClass::Function, &LlType::Int(64))?;
                let pointer = self.fresh();
                let mut operands = vec![Operand::IdRef(key.root)];
                for &index in &key.indices {
                    operands.push(Operand::IdRef(self.const_uint(index)?));
                }
                instructions.push(Self::inst(
                    Op::InBoundsAccessChain,
                    Some(pointer_ty),
                    Some(pointer),
                    operands,
                ));
                pointer
            };
            let address = self.fresh();
            instructions.push(Self::inst(
                Op::Load,
                Some(ty),
                Some(address),
                vec![Operand::IdRef(pointer)],
            ));
            let arm_bounds = self.emit_local_bda_bounds_load(key, instructions)?;
            current = Some(match (current, condition) {
                (Some(previous), Some(condition)) => {
                    bounds = self.emit_selected_raw_table_bounds(
                        arm_bounds.as_ref(),
                        bounds.as_ref(),
                        *condition,
                        instructions,
                    )?;
                    let selected = self.fresh();
                    instructions.push(Self::inst(
                        Op::Select,
                        Some(ty),
                        Some(selected),
                        vec![
                            Operand::IdRef(*condition),
                            Operand::IdRef(address),
                            Operand::IdRef(previous),
                        ],
                    ));
                    selected
                }
                (None, None) => {
                    bounds = arm_bounds;
                    address
                }
                _ => return Err("native emitter: malformed local BDA choices".into()),
            });
        }
        let address = current.ok_or("native emitter: empty local BDA choices")?;
        instructions.push(Self::inst(
            Op::CopyObject,
            Some(ty),
            Some(result),
            vec![Operand::IdRef(address)],
        ));
        let mut raw = RawBufferOffset::root(format!(".bda_local_{name}"), *addrspace);
        raw.device_addr_base = Some(result);
        raw.table_bounds = bounds;
        raw.trusted_ro_bda = self.is_trusted_ro_bda_value(name);
        self.raw_offsets.insert(name.to_string(), raw);
        self.bda_address_values.insert(result);
        self.pointer_storage
            .insert(name.to_string(), StorageClass::PhysicalStorageBuffer);
        self.pointer_pointees
            .insert(name.to_string(), LlType::Int(8));
        self.emit_device_address_nullness(name, result, instructions)?;
        self.used_device_address = true;
        Ok(())
    }

    /// Load from a local pointer table addressed by two or more dynamic aggregate indices. Each
    /// concrete stored field is selected by the conjunction of its per-dimension index comparisons.
    /// This is the multidimensional counterpart of `emit_pointer_from_local_dynamic_field_load`:
    /// it uses only exact store facts for the same aggregate root and never infers an unstored arm.
    pub(in crate::native::emitter) fn emit_pointer_from_local_multidynamic_field_load(
        &mut self,
        result_name: &str,
        result: Word,
        result_ty: &LlType,
        ptr: &TypedValue,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        let LlType::Ptr(_) = result_ty else {
            return Ok(false);
        };
        let LlValue::Local(pointer_name) = &ptr.value else {
            return Ok(false);
        };
        let Some(provenance) = self.gep_provenance.get(pointer_name).cloned() else {
            return Ok(false);
        };
        let LlType::Ptr(addrspace) = self.resolve_type(&ptr.ty)? else {
            return Ok(false);
        };
        if self.pointer_storage_for(&ptr.value, addrspace)? != StorageClass::Function {
            return Ok(false);
        }
        let mut indices = provenance.indices;
        if indices.len() > 1 && const_index(indices.first()) == Some(0) {
            indices.remove(0);
        }
        let dynamic_positions = indices
            .iter()
            .enumerate()
            .filter_map(|(position, index)| const_index(Some(index)).is_none().then_some(position))
            .collect::<Vec<_>>();
        if dynamic_positions.len() < 2 {
            return Ok(false);
        }

        let mut values = self
            .local_pointer_fields
            .iter()
            .filter_map(|(key, value)| {
                if key.root != provenance.root || key.indices.len() != indices.len() {
                    return None;
                }
                let matches_constants = indices.iter().enumerate().all(|(position, index)| {
                    const_index(Some(index)).is_none()
                        || const_index(Some(index)) == Some(key.indices[position])
                });
                matches_constants.then(|| (key.indices.clone(), value.clone()))
            })
            .collect::<Vec<_>>();
        if values.is_empty() {
            return Ok(false);
        }
        values.sort_by(|(left, _), (right, _)| left.cmp(right));

        let mut dynamic_ids = Vec::with_capacity(dynamic_positions.len());
        for &position in &dynamic_positions {
            let index = &indices[position];
            let LlType::Int(bits) = self.resolve_type(&index.ty)? else {
                return Ok(false);
            };
            let id = self.value_id_in(&index.value, &index.ty, instructions)?;
            dynamic_ids.push((position, id, bits));
        }
        let bool_type = self.type_id(&LlType::Bool)?;
        let mut choices = vec![(None, values[0].1.clone())];
        for (stored_key, stored_value) in values.iter().skip(1) {
            let mut condition = None;
            for &(position, index_id, index_bits) in &dynamic_ids {
                let expected = self.const_int(index_bits, stored_key[position] as u64)?;
                let equal = self.fresh();
                instructions.push(Self::inst(
                    Op::IEqual,
                    Some(bool_type),
                    Some(equal),
                    vec![Operand::IdRef(index_id), Operand::IdRef(expected)],
                ));
                condition = Some(match condition {
                    None => equal,
                    Some(previous) => {
                        let both = self.fresh();
                        instructions.push(Self::inst(
                            Op::LogicalAnd,
                            Some(bool_type),
                            Some(both),
                            vec![Operand::IdRef(previous), Operand::IdRef(equal)],
                        ));
                        both
                    }
                });
            }
            let condition = condition.expect("multidynamic field load has at least two indices");
            choices.push((Some(condition), stored_value.clone()));
        }
        if self.bda_device_pointers
            && values
                .iter()
                .all(|(_, value)| self.bda_phi_value_is_addressable(&value.value))
        {
            let field_choices = choices
                .iter()
                .zip(&values)
                .map(|((condition, _), (indices, _))| {
                    (
                        *condition,
                        LocalPointerField {
                            root: provenance.root,
                            indices: indices.clone(),
                        },
                    )
                })
                .collect::<Vec<_>>();
            self.emit_local_bda_pointer_choice(
                result_name,
                result,
                result_ty,
                &field_choices,
                instructions,
            )?;
            return Ok(true);
        }
        let value_refs = values
            .iter()
            .map(|(_, value)| &value.value)
            .collect::<Vec<_>>();
        let Some(pointer_meta) = self.pointer_merge_meta(&value_refs, result_ty)? else {
            return Ok(false);
        };
        if !matches!(
            pointer_meta.storage,
            StorageClass::StorageBuffer | StorageClass::UniformConstant | StorageClass::Workgroup
        ) {
            return Ok(false);
        }
        let result_type = self.pointer_aware_type_id(result_ty, Some(&pointer_meta))?;
        let selector_bits = 32;
        let selector_type = self.type_id(&LlType::Int(selector_bits))?;
        let mut current = self.value_id_in(&values[0].1.value, &values[0].1.ty, instructions)?;
        let mut selector = self.const_int(selector_bits, 0)?;
        for (ordinal, (condition, stored_value)) in choices.iter().enumerate().skip(1) {
            let condition = condition.expect("noninitial pointer choice has a condition");
            let stored_id =
                self.value_id_in(&stored_value.value, &stored_value.ty, instructions)?;
            let selected = if ordinal + 1 == values.len() {
                result
            } else {
                self.fresh()
            };
            instructions.push(Self::inst(
                Op::Select,
                Some(result_type),
                Some(selected),
                vec![
                    Operand::IdRef(condition),
                    Operand::IdRef(stored_id),
                    Operand::IdRef(current),
                ],
            ));
            current = selected;

            let ordinal_id = self.const_int(selector_bits, ordinal as u64)?;
            let selected_ordinal = self.fresh();
            instructions.push(Self::inst(
                Op::Select,
                Some(selector_type),
                Some(selected_ordinal),
                vec![
                    Operand::IdRef(condition),
                    Operand::IdRef(ordinal_id),
                    Operand::IdRef(selector),
                ],
            ));
            selector = selected_ordinal;
        }
        if values.len() == 1 {
            instructions.push(Self::inst(
                Op::CopyObject,
                Some(result_type),
                Some(result),
                vec![Operand::IdRef(current)],
            ));
        }

        self.record_pointer_meta(result_name.to_string(), pointer_meta);
        self.dynamic_pointer_tables.insert(
            result_name.to_string(),
            DynamicPointerTable {
                selector,
                selector_bits,
                entries: values
                    .into_iter()
                    .enumerate()
                    .map(|(ordinal, (_, value))| (ordinal as u32, value))
                    .collect(),
            },
        );
        if !self.pointer_phi_values.is_empty() && !self.pointer_nullness.contains_key(result_name) {
            let is_null = self.const_bool(false)?;
            self.record_pointer_nullness(result_name.to_string(), is_null);
        }
        Ok(true)
    }

    pub(in crate::native::emitter) fn emit_dynamic_pointer_table_gep(
        &mut self,
        name: &str,
        addrspace: u32,
        table: &DynamicPointerTable,
        source_ty: &LlType,
        indices: &[TypedValue],
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        if table.entries.is_empty() {
            return Ok(false);
        }
        let pointee = gep_pointee(source_ty, indices)?;
        let mut storage = None;
        for (_, entry) in &table.entries {
            let LlValue::Local(entry_name) = &entry.value else {
                return Ok(false);
            };
            if !self.param_values.contains(entry_name) {
                return Ok(false);
            }
            let entry_storage = self.pointer_storage_for(&entry.value, addrspace)?;
            if !matches!(
                entry_storage,
                StorageClass::StorageBuffer
                    | StorageClass::UniformConstant
                    | StorageClass::Workgroup
            ) {
                return Ok(false);
            }
            match storage {
                Some(existing) if existing != entry_storage => return Ok(false),
                Some(_) => {}
                None => storage = Some(entry_storage),
            }
            let Some(entry_pointee) = self.pointer_pointee_for_value(&entry.value)? else {
                return Ok(false);
            };
            if !types_compatible(&self.resolve_type(&entry_pointee)?, source_ty) {
                return Ok(false);
            }
        }
        let Some(storage) = storage else {
            return Ok(false);
        };

        let result_type = self.ptr_type_id(storage, &pointee)?;
        let bool_type = self.type_id(&LlType::Bool)?;
        let result = self.result_id(name, &LlType::Ptr(addrspace))?;

        let mut current = self.emit_dynamic_pointer_table_entry_gep(
            result_type,
            &table.entries[0].1,
            indices,
            instructions,
        )?;
        if table.entries.len() == 1 {
            instructions.push(Self::inst(
                Op::CopyObject,
                Some(result_type),
                Some(result),
                vec![Operand::IdRef(current)],
            ));
        } else {
            for (entry_idx, (stored_index, entry)) in table.entries.iter().enumerate().skip(1) {
                let entry_ptr = self.emit_dynamic_pointer_table_entry_gep(
                    result_type,
                    entry,
                    indices,
                    instructions,
                )?;
                let index_const = self.const_int(table.selector_bits, *stored_index as u64)?;
                let is_entry = self.fresh();
                instructions.push(Self::inst(
                    Op::IEqual,
                    Some(bool_type),
                    Some(is_entry),
                    vec![Operand::IdRef(table.selector), Operand::IdRef(index_const)],
                ));
                let selected = if entry_idx + 1 == table.entries.len() {
                    result
                } else {
                    self.fresh()
                };
                instructions.push(Self::inst(
                    Op::Select,
                    Some(result_type),
                    Some(selected),
                    vec![
                        Operand::IdRef(is_entry),
                        Operand::IdRef(entry_ptr),
                        Operand::IdRef(current),
                    ],
                ));
                current = selected;
            }
        }

        self.pointer_storage.insert(name.to_string(), storage);
        self.pointer_pointees.insert(name.to_string(), pointee);
        if !self.pointer_phi_values.is_empty() {
            let is_null = self.const_bool(false)?;
            self.record_pointer_nullness(name.to_string(), is_null);
        }
        Ok(true)
    }

    pub(in crate::native::emitter) fn emit_dynamic_pointer_table_entry_gep(
        &mut self,
        ptr_type: Word,
        entry: &TypedValue,
        indices: &[TypedValue],
        instructions: &mut Vec<Instruction>,
    ) -> Result<Word, String> {
        let base = self.value_id_in(&entry.value, &entry.ty, instructions)?;
        let mut ops = vec![Operand::IdRef(base)];
        for idx in gep_spirv_indices(indices)? {
            ops.push(Operand::IdRef(self.value_id(&idx.value, &idx.ty)?));
        }
        let result = self.fresh();
        instructions.push(Self::inst(
            Op::AccessChain,
            Some(ptr_type),
            Some(result),
            ops,
        ));
        Ok(result)
    }

    pub(in crate::native::emitter) fn emit_i64_to_i32_pair_struct_store(
        &mut self,
        object: &TypedValue,
        ptr: &TypedValue,
        pointee: &LlType,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        let object_ty = self.resolve_type(&object.ty)?;
        if !is_i32_pair_struct(pointee) || object_ty != LlType::Int(64) {
            return Ok(false);
        }
        let ptr_id = self.value_id(&ptr.value, &ptr.ty)?;
        let value = self.value_id_in(&object.value, &object.ty, instructions)?;
        let uint = self.type_id(&LlType::Int(32))?;
        let low_word = self.fresh();
        instructions.push(Self::inst(
            Op::UConvert,
            Some(uint),
            Some(low_word),
            vec![Operand::IdRef(value)],
        ));
        let uint64 = self.type_id(&LlType::Int(64))?;
        let shift = self.const_signed_int(64, 32)?;
        let shifted_high = self.fresh();
        instructions.push(Self::inst(
            Op::ShiftRightLogical,
            Some(uint64),
            Some(shifted_high),
            vec![Operand::IdRef(value), Operand::IdRef(shift)],
        ));
        let high_word = self.fresh();
        instructions.push(Self::inst(
            Op::UConvert,
            Some(uint),
            Some(high_word),
            vec![Operand::IdRef(shifted_high)],
        ));

        let storage = match self.resolve_type(&ptr.ty)? {
            LlType::Ptr(addrspace) => self.pointer_storage_for(&ptr.value, addrspace)?,
            other => {
                return Err(format!(
                    "native emitter: store pointer is not a pointer: {other:?}"
                ))
            }
        };
        self.emit_i32_pair_struct_field_store(ptr_id, storage, 0, low_word, instructions)?;
        self.emit_i32_pair_struct_field_store(ptr_id, storage, 1, high_word, instructions)?;
        Ok(true)
    }

    pub(in crate::native::emitter) fn emit_aggregate_prefix_integer_reinterpret_store(
        &mut self,
        object: &TypedValue,
        ptr: &TypedValue,
        object_ty: &LlType,
        pointee: &LlType,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        if !matches!(
            pointee,
            LlType::Array(_, _) | LlType::Struct(_) | LlType::Vector(_, _)
        ) {
            return Ok(false);
        }
        let LlType::Int(bits) = object_ty else {
            return Ok(false);
        };
        if *bits == 0 || bits % 32 != 0 {
            return Ok(false);
        }
        let byte_count = u64::from(bits / 8);
        let Some(fields) = self.leading_i32_scalar_accesses(pointee, byte_count)? else {
            return Ok(false);
        };

        let ptr_id = self.value_id(&ptr.value, &ptr.ty)?;
        let object_id = self.value_id_in(&object.value, &object.ty, instructions)?;
        let storage = match self.resolve_type(&ptr.ty)? {
            LlType::Ptr(addrspace) => self.pointer_storage_for(&ptr.value, addrspace)?,
            other => {
                return Err(format!(
                    "native emitter: store pointer is not a pointer: {other:?}"
                ))
            }
        };
        for (word_index, (access_path, field_ty)) in fields.into_iter().enumerate() {
            let word = if *bits == 32 {
                object_id
            } else {
                let shifted = if word_index == 0 {
                    object_id
                } else {
                    let shifted = self.fresh();
                    let shift = self.const_signed_int(*bits, (word_index as i64) * 32)?;
                    instructions.push(Self::inst(
                        Op::ShiftRightLogical,
                        Some(self.type_id(object_ty)?),
                        Some(shifted),
                        vec![Operand::IdRef(object_id), Operand::IdRef(shift)],
                    ));
                    shifted
                };
                let uint = self.type_id(&LlType::Int(32))?;
                let word = self.fresh();
                instructions.push(Self::inst(
                    Op::UConvert,
                    Some(uint),
                    Some(word),
                    vec![Operand::IdRef(shifted)],
                ));
                word
            };
            self.emit_i32_scalar_field_store(
                ptr_id,
                storage,
                &access_path,
                &field_ty,
                word,
                instructions,
            )?;
        }
        Ok(true)
    }

    pub(in crate::native::emitter) fn emit_byte_array_integer_reinterpret_load(
        &mut self,
        result: Word,
        pointee: &LlType,
        result_ty: &LlType,
        ptr_value: &TypedValue,
        ptr: Word,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        let (elem, len) = match pointee {
            LlType::Array(elem, len) => (elem, len),
            // SPIR-V's native vector width stops at four lanes. Wider LLVM byte vectors are emitted
            // as fixed arrays, so dereferencing one through an opaque-pointer alias requires the
            // same byte-wise value reconstruction as an LLVM array.
            LlType::Vector(elem, len) if *len > 4 => (elem, len),
            _ => return Ok(false),
        };
        if elem.as_ref() != &LlType::Int(8) {
            return Ok(false);
        }
        let LlType::Int(bits) = result_ty else {
            return Ok(false);
        };
        if bits % 8 != 0 {
            return Ok(false);
        }
        let byte_count = bits / 8;
        if byte_count == 0 || byte_count > *len {
            return Ok(false);
        }

        let storage = match self.resolve_type(&ptr_value.ty)? {
            LlType::Ptr(addrspace) => self.pointer_storage_for(&ptr_value.value, addrspace)?,
            other => {
                return Err(format!(
                    "native emitter: load pointer is not a pointer: {other:?}"
                ))
            }
        };
        let byte_ty = self.type_id(&LlType::Int(8))?;
        let byte_ptr_ty = self.ptr_type_id(storage, &LlType::Int(8))?;
        let result_ty_id = self.type_id(result_ty)?;
        let mut acc = None;
        for byte in 0..byte_count {
            let byte_ptr = self.fresh();
            instructions.push(Self::inst(
                Op::InBoundsAccessChain,
                Some(byte_ptr_ty),
                Some(byte_ptr),
                vec![Operand::IdRef(ptr), Operand::IdRef(self.const_uint(byte)?)],
            ));
            let loaded = self.fresh();
            instructions.push(Self::inst(
                Op::Load,
                Some(byte_ty),
                Some(loaded),
                vec![Operand::IdRef(byte_ptr)],
            ));
            let widened = if *bits == 8 {
                loaded
            } else {
                let widened = self.fresh();
                instructions.push(Self::inst(
                    Op::UConvert,
                    Some(result_ty_id),
                    Some(widened),
                    vec![Operand::IdRef(loaded)],
                ));
                widened
            };
            let term = if byte == 0 {
                widened
            } else {
                let shift = self.const_signed_int(*bits, i64::from(byte * 8))?;
                let shifted = self.fresh();
                instructions.push(Self::inst(
                    Op::ShiftLeftLogical,
                    Some(result_ty_id),
                    Some(shifted),
                    vec![Operand::IdRef(widened), Operand::IdRef(shift)],
                ));
                shifted
            };
            acc = Some(if let Some(prev) = acc {
                let combined = if byte + 1 == byte_count {
                    result
                } else {
                    self.fresh()
                };
                instructions.push(Self::inst(
                    Op::BitwiseOr,
                    Some(result_ty_id),
                    Some(combined),
                    vec![Operand::IdRef(prev), Operand::IdRef(term)],
                ));
                combined
            } else {
                term
            });
        }
        if acc != Some(result) {
            instructions.push(Self::inst(
                Op::CopyObject,
                Some(result_ty_id),
                Some(result),
                vec![Operand::IdRef(acc.ok_or_else(|| {
                    "native emitter: byte-array reinterpret load produced no accumulator"
                        .to_string()
                })?)],
            ));
        }
        Ok(true)
    }

    /// Store-side twin of [`Self::emit_trailing_byte_array_integer_load`]: a wider value written
    /// through a byte-view pointer (`store float, ptr %byte_view`) is split into its little-endian
    /// bytes and each byte is stored through the same replayed path. Byte-exact: the pointer's own
    /// declared pointee is one byte, so the only faithful write of the object's bytes is the sequence
    /// of the bytes it is made of.
    pub(in crate::native::emitter) fn emit_trailing_byte_array_integer_store(
        &mut self,
        object: &TypedValue,
        ptr: &TypedValue,
        object_ty: &LlType,
        pointee: &LlType,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        if self.resolve_type(pointee)? != LlType::Int(8) {
            return Ok(false);
        }
        let LlValue::Local(pointer_name) = &ptr.value else {
            return Ok(false);
        };
        let Some(provenance) = self.gep_provenance.get(pointer_name).cloned() else {
            return Ok(false);
        };
        let storage = self.pointer_storage_for(&ptr.value, provenance.addrspace)?;
        if !matches!(storage, StorageClass::Function | StorageClass::Private) {
            return Ok(false);
        }
        let (bits, needs_bitcast) = match self.resolve_type(object_ty)? {
            LlType::Int(bits) if bits != 0 && bits % 8 == 0 => (bits, false),
            LlType::Float => (32, true),
            LlType::Half => (16, true),
            _ => return Ok(false),
        };
        let byte_count = bits / 8;
        if provenance.indices.len() < 2 {
            return Ok(false);
        }
        let Some(first_byte) = const_index(provenance.indices.last()) else {
            return Ok(false);
        };
        let parent = self.resolve_type(&gep_pointee(
            &provenance.source_ty,
            &provenance.indices[..provenance.indices.len() - 1],
        )?)?;
        let LlType::Array(element, length) = parent else {
            return Ok(false);
        };
        if self.resolve_type(&element)? != LlType::Int(8)
            || first_byte
                .checked_add(byte_count)
                .is_none_or(|end| end > length)
        {
            return Ok(false);
        }

        let int_ty = self.type_id(&LlType::Int(bits))?;
        let byte_ty = self.type_id(&LlType::Int(8))?;
        let byte_ptr_ty = self.ptr_type_id(storage, &LlType::Int(8))?;
        let object_id = self.value_id_in(&object.value, &object.ty, instructions)?;
        let word = if needs_bitcast {
            let word = self.fresh();
            instructions.push(Self::inst(
                Op::Bitcast,
                Some(int_ty),
                Some(word),
                vec![Operand::IdRef(object_id)],
            ));
            word
        } else {
            object_id
        };
        let llvm_byte = provenance.indices.last().map(|index| index.value.clone());
        let index_path = provenance
            .access_indices
            .clone()
            .filter(|indices| {
                indices
                    .last()
                    .is_some_and(|index| Some(&index.value) == llvm_byte.as_ref())
            })
            .unwrap_or(gep_spirv_indices(&provenance.indices)?);
        for byte in 0..byte_count {
            let shifted = if byte == 0 {
                word
            } else {
                let amount = self.const_signed_int(bits, i64::from(byte * 8))?;
                let shifted = self.fresh();
                instructions.push(Self::inst(
                    Op::ShiftRightLogical,
                    Some(int_ty),
                    Some(shifted),
                    vec![Operand::IdRef(word), Operand::IdRef(amount)],
                ));
                shifted
            };
            let value = if bits == 8 {
                shifted
            } else {
                let narrowed = self.fresh();
                instructions.push(Self::inst(
                    Op::UConvert,
                    Some(byte_ty),
                    Some(narrowed),
                    vec![Operand::IdRef(shifted)],
                ));
                narrowed
            };
            let mut indices = index_path.clone();
            let last = indices.last_mut().expect("checked non-empty index path");
            last.value = LlValue::Int(u64::from(first_byte + byte));
            let mut operands = vec![Operand::IdRef(provenance.root)];
            for index in &indices {
                operands.push(Operand::IdRef(self.value_id(&index.value, &index.ty)?));
            }
            let byte_ptr = self.fresh();
            instructions.push(Self::inst(
                Op::InBoundsAccessChain,
                Some(byte_ptr_ty),
                Some(byte_ptr),
                operands,
            ));
            instructions.push(Self::inst(
                Op::Store,
                None,
                None,
                vec![Operand::IdRef(byte_ptr), Operand::IdRef(value)],
            ));
        }
        Ok(true)
    }

    /// Reconstruct an integer load whose LLVM GEP selects one byte inside a fixed byte-array leaf
    /// of Function/Private aggregate storage. Logical SPIR-V cannot widen that leaf pointer or walk
    /// to its sibling bytes with `OpPtrAccessChain`; replay the aggregate path once per byte and
    /// pack the loads little-endian instead.
    pub(in crate::native::emitter) fn emit_trailing_byte_array_integer_load(
        &mut self,
        result: Word,
        result_ty: &LlType,
        ptr_value: &TypedValue,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        let LlValue::Local(pointer_name) = &ptr_value.value else {
            return Ok(false);
        };
        let Some(provenance) = self.gep_provenance.get(pointer_name).cloned() else {
            return Ok(false);
        };
        let storage = self.pointer_storage_for(&ptr_value.value, provenance.addrspace)?;
        if !matches!(storage, StorageClass::Function | StorageClass::Private) {
            return Ok(false);
        }
        let LlType::Int(bits) = self.resolve_type(result_ty)? else {
            return Ok(false);
        };
        if bits == 0 || bits % 8 != 0 || provenance.indices.len() < 2 {
            return Ok(false);
        }
        let byte_count = bits / 8;
        let Some(first_byte) = const_index(provenance.indices.last()) else {
            return Ok(false);
        };
        let parent = self.resolve_type(&gep_pointee(
            &provenance.source_ty,
            &provenance.indices[..provenance.indices.len() - 1],
        )?)?;
        let LlType::Array(element, length) = parent else {
            return Ok(false);
        };
        if self.resolve_type(&element)? != LlType::Int(8)
            || first_byte
                .checked_add(byte_count)
                .is_none_or(|end| end > length)
        {
            return Ok(false);
        }

        let byte_ty = self.type_id(&LlType::Int(8))?;
        let byte_ptr_ty = self.ptr_type_id(storage, &LlType::Int(8))?;
        let result_ty_id = self.type_id(result_ty)?;
        let mut acc = None;
        // Replay the index list the GEP actually emitted, not a freshly re-derived one: the leading
        // LLVM stride index is dropped from SPIR-V only when the base pointer really points straight
        // at `source_ty`. A byte-view base that points at a single-member wrapper (`{[8 x i8]}`) keeps
        // that member step, and replaying without it would select member `byte` of a one-member
        // struct. The recorded list is only usable when its last index is the byte this load names;
        // otherwise fall back to the old derivation.
        let llvm_byte = provenance.indices.last().map(|index| index.value.clone());
        let index_path = provenance
            .access_indices
            .clone()
            .filter(|indices| {
                indices
                    .last()
                    .is_some_and(|index| Some(&index.value) == llvm_byte.as_ref())
            })
            .unwrap_or(gep_spirv_indices(&provenance.indices)?);
        for byte in 0..byte_count {
            let mut indices = index_path.clone();
            let last = indices.last_mut().expect("checked non-empty index path");
            last.value = LlValue::Int(u64::from(first_byte + byte));
            let mut operands = vec![Operand::IdRef(provenance.root)];
            for index in &indices {
                operands.push(Operand::IdRef(self.value_id(&index.value, &index.ty)?));
            }
            let byte_ptr = self.fresh();
            instructions.push(Self::inst(
                Op::InBoundsAccessChain,
                Some(byte_ptr_ty),
                Some(byte_ptr),
                operands,
            ));
            let loaded = self.fresh();
            instructions.push(Self::inst(
                Op::Load,
                Some(byte_ty),
                Some(loaded),
                vec![Operand::IdRef(byte_ptr)],
            ));
            let widened = if bits == 8 {
                loaded
            } else {
                let widened = self.fresh();
                instructions.push(Self::inst(
                    Op::UConvert,
                    Some(result_ty_id),
                    Some(widened),
                    vec![Operand::IdRef(loaded)],
                ));
                widened
            };
            let term = if byte == 0 {
                widened
            } else {
                let shifted = self.fresh();
                let shift = self.const_signed_int(bits, i64::from(byte * 8))?;
                instructions.push(Self::inst(
                    Op::ShiftLeftLogical,
                    Some(result_ty_id),
                    Some(shifted),
                    vec![Operand::IdRef(widened), Operand::IdRef(shift)],
                ));
                shifted
            };
            acc = Some(if let Some(previous) = acc {
                let combined = if byte + 1 == byte_count {
                    result
                } else {
                    self.fresh()
                };
                instructions.push(Self::inst(
                    Op::BitwiseOr,
                    Some(result_ty_id),
                    Some(combined),
                    vec![Operand::IdRef(previous), Operand::IdRef(term)],
                ));
                combined
            } else {
                term
            });
        }
        if acc != Some(result) {
            instructions.push(Self::inst(
                Op::CopyObject,
                Some(result_ty_id),
                Some(result),
                vec![Operand::IdRef(acc.expect("positive byte count"))],
            ));
        }
        Ok(true)
    }

    pub(in crate::native::emitter) fn local_pointer_field_key(
        &self,
        ptr: &TypedValue,
    ) -> Result<Option<LocalPointerField>, String> {
        let LlValue::Local(name) = &ptr.value else {
            return Ok(None);
        };
        let LlType::Ptr(addrspace) = self.resolve_type(&ptr.ty)? else {
            return Err(format!(
                "native emitter: local pointer field key for non-pointer {:?}",
                ptr.ty
            ));
        };
        let storage = self.pointer_storage_for(&ptr.value, addrspace)?;
        if !matches!(storage, StorageClass::Function | StorageClass::Private) {
            return Ok(None);
        }
        let Some(provenance) = self.gep_provenance.get(name) else {
            // A direct `alloca ptr` is itself the complete local pointer field. Its pointee was
            // stored as an i64 payload by `function_storage_local_type`, but the typed pointer fact
            // remains in `pointer_pointees`; use the allocation id as an empty-path field root so
            // pointer stores and later loads share the same address-domain record.
            if storage == StorageClass::Function
                && self
                    .pointer_pointees
                    .get(name)
                    .is_some_and(local_pointer_field_pointee)
            {
                return Ok(self.values.get(name).map(|(root, _)| LocalPointerField {
                    root: *root,
                    indices: Vec::new(),
                }));
            }
            return Ok(None);
        };
        let Some(mut indices) = provenance
            .indices
            .iter()
            .map(|idx| const_index(Some(idx)))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        if indices.len() > 1 && indices.first() == Some(&0) {
            indices.remove(0);
        }
        Ok(Some(LocalPointerField {
            root: provenance.root,
            indices,
        }))
    }

    pub(in crate::native::emitter) fn local_pointer_dynamic_field_index(
        &self,
        ptr: &TypedValue,
    ) -> Result<Option<(Word, Vec<u32>, TypedValue, Vec<u32>)>, String> {
        let LlValue::Local(name) = &ptr.value else {
            return Ok(None);
        };
        let Some(provenance) = self.gep_provenance.get(name) else {
            return Ok(None);
        };
        let LlType::Ptr(addrspace) = self.resolve_type(&ptr.ty)? else {
            return Err(format!(
                "native emitter: local pointer dynamic field key for non-pointer {:?}",
                ptr.ty
            ));
        };
        if self.pointer_storage_for(&ptr.value, addrspace)? != StorageClass::Function {
            return Ok(None);
        }
        let mut indices = provenance.indices.clone();
        if indices.len() > 1 && const_index(indices.first()) == Some(0) {
            indices.remove(0);
        }
        let dynamic_positions = indices
            .iter()
            .enumerate()
            .filter_map(|(idx, value)| const_index(Some(value)).is_none().then_some(idx))
            .collect::<Vec<_>>();
        let [dynamic_pos] = dynamic_positions.as_slice() else {
            return Ok(None);
        };
        let prefix = indices[..*dynamic_pos]
            .iter()
            .map(|idx| const_index(Some(idx)))
            .collect::<Option<Vec<_>>>();
        let suffix = indices[*dynamic_pos + 1..]
            .iter()
            .map(|idx| const_index(Some(idx)))
            .collect::<Option<Vec<_>>>();
        let (Some(prefix), Some(suffix)) = (prefix, suffix) else {
            return Ok(None);
        };
        Ok(Some((
            provenance.root,
            prefix,
            indices[*dynamic_pos].clone(),
            suffix,
        )))
    }

    pub(in crate::native::emitter) fn local_alloca_storage_compatible(
        &self,
        original: &LlType,
        candidate: &LlType,
    ) -> bool {
        let original = function_storage_local_type(original);
        let candidate = function_storage_local_type(candidate);
        match (
            self.raw_type_size_align(&original),
            self.raw_type_size_align(&candidate),
        ) {
            (Ok((original_size, _)), Ok((candidate_size, _))) => original_size == candidate_size,
            _ => false,
        }
    }
}

fn local_pointer_field_pointee(pointee: &LlType) -> bool {
    matches!(pointee, LlType::Ptr(_) | LlType::Int(64))
}

fn shadow_path_is_bounds_descriptor(ty: &LlType, indices: &[u32]) -> bool {
    let mut ty = ty;
    for index in indices {
        ty = match ty {
            LlType::Struct(fields) => match fields.get(*index as usize) {
                Some(field) => field,
                None => return false,
            },
            LlType::Array(element, _) | LlType::Vector(element, _) => element,
            _ => return false,
        };
    }
    matches!(
        ty,
        LlType::Struct(fields)
            if matches!(
                fields.as_slice(),
                [LlType::Int(64), LlType::Int(64), LlType::Int(64), LlType::Bool]
            )
    )
}
