//! Byte-neutral responsibility split of the former monolith impl; see the parent module.

use super::atomics::{AtomicF32Target, FloatCasOp};
use super::*;

impl Emitter {
    pub(in crate::native::emitter) fn emit_void_air_call(
        &mut self,
        call: &LlCall,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        match call.callee.as_str() {
            "air.wg.barrier" | "air.simdgroup.barrier" => {
                if call.args.len() != 2 {
                    return Err(format!(
                        "native emitter: {} expects 2 operands",
                        call.callee
                    ));
                }
                // The execution scope is the second operand, not the intrinsic name. The two
                // intrinsics differ only in the scope Apple's `threadgroup_barrier` and
                // `simdgroup_barrier` happen to pass, and AIR spells a threadgroup-wide barrier
                // through the simdgroup intrinsic often enough to matter.
                let execution = air_barrier_execution_scope(call)?;
                let scope = self.const_uint(execution as u32)?;
                let memory_scope =
                    self.const_uint(air_barrier_memory_scope(call, execution) as u32)?;
                let semantics = self.const_uint(air_barrier_memory_semantics(call).bits())?;
                instructions.push(Self::inst(
                    Op::ControlBarrier,
                    None,
                    None,
                    vec![
                        Operand::IdScope(scope),
                        Operand::IdScope(memory_scope),
                        Operand::IdMemorySemantics(semantics),
                    ],
                ));
                Ok(true)
            }
            "air.atomic.fence" => {
                if call.args.len() != 3 {
                    return Err("native emitter: air.atomic.fence expects 3 operands".to_string());
                }
                // Which memory a fence covers is its FIRST operand, exactly as it is for the two
                // barriers above; the third names the scope over which that memory is ordered.
                // Deriving the memory classes from the scope instead answered `mem_threadgroup`
                // with device semantics and no `WORKGROUP_MEMORY` at all.
                let scope_kind = air_fence_memory_scope(call);
                let scope = self.const_uint(scope_kind as u32)?;
                let semantics = self.const_uint(air_barrier_memory_semantics(call).bits())?;
                instructions.push(Self::inst(
                    Op::MemoryBarrier,
                    None,
                    None,
                    vec![
                        Operand::IdScope(scope),
                        Operand::IdMemorySemantics(semantics),
                    ],
                ));
                Ok(true)
            }
            callee if callee.starts_with("air.fence_texture") => {
                if call.args.len() != 1 {
                    return Err(format!("native emitter: {} expects 1 operand", call.callee));
                }
                let scope = self.const_uint(Scope::Device as u32)?;
                let semantics = self.const_uint(
                    (MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::IMAGE_MEMORY).bits(),
                )?;
                instructions.push(Self::inst(
                    Op::MemoryBarrier,
                    None,
                    None,
                    vec![
                        Operand::IdScope(scope),
                        Operand::IdMemorySemantics(semantics),
                    ],
                ));
                Ok(true)
            }
            callee if crate::air_intrinsics::is_icb_intrinsic(callee) => {
                self.emit_icb_void_air_call(call, instructions)?;
                Ok(true)
            }
            callee if is_coherent_air_store(callee) => {
                if call.args.len() != 2 {
                    return Err(format!(
                        "native emitter: {} expects 2 operands",
                        call.callee
                    ));
                }
                let value =
                    self.value_id_in(&call.args[0].value, &call.args[0].ty, instructions)?;
                let ptr_arg = &call.args[1];
                if let LlValue::Local(name) = &ptr_arg.value {
                    if let Some(raw) = self.raw_offsets.get(name).cloned() {
                        self.emit_raw_store(&call.args[0].ty, value, &raw, None, instructions)?;
                        return Ok(true);
                    }
                    if self.unmodeled_pointers.contains(name) {
                        return Ok(true);
                    }
                }
                let ptr = self.value_id_in(&ptr_arg.value, &ptr_arg.ty, instructions)?;
                instructions.push(Self::inst(
                    Op::Store,
                    None,
                    None,
                    vec![Operand::IdRef(ptr), Operand::IdRef(value)],
                ));
                Ok(true)
            }
            "air.atomic.local.store.i32"
            | "air.atomic.global.store.i32"
            | "air.atomic.local.store.i64"
            | "air.atomic.global.store.i64" => {
                if call.args.len() != 5 {
                    return Err(format!(
                        "native emitter: {} expects 5 operands",
                        call.callee
                    ));
                }
                let bits = if call.callee.ends_with(".i64") {
                    self.require_capability(Capability::Int64);
                    self.require_capability(Capability::Int64Atomics);
                    64
                } else {
                    32
                };
                let ptr = self.atomic_int_pointer_id(&call.args[0], bits, 2, instructions)?;
                let value =
                    self.value_id_in(&call.args[1].value, &call.args[1].ty, instructions)?;
                let scope_kind = self.atomic_i32_scope_for_arg(&call.args[0])?;
                let scope = self.const_uint(scope_kind as u32)?;
                let semantics_kind =
                    Self::atomic_i32_memory_semantics(scope_kind, MemorySemantics::RELEASE);
                let semantics = self.const_uint(semantics_kind.bits())?;
                if let Some(guard) = self.atomic_pointer_guard(ptr) {
                    self.emit_guarded_i32_atomic_store(guard, instructions, |instructions| {
                        instructions.push(Self::inst(
                            Op::AtomicStore,
                            None,
                            None,
                            vec![
                                Operand::IdRef(ptr),
                                Operand::IdScope(scope),
                                Operand::IdMemorySemantics(semantics),
                                Operand::IdRef(value),
                            ],
                        ));
                        Ok(())
                    })?;
                } else {
                    instructions.push(Self::inst(
                        Op::AtomicStore,
                        None,
                        None,
                        vec![
                            Operand::IdRef(ptr),
                            Operand::IdScope(scope),
                            Operand::IdMemorySemantics(semantics),
                            Operand::IdRef(value),
                        ],
                    ));
                }
                Ok(true)
            }
            "air.atomic.local.store.f32"
            | "air.atomic.global.store.f32"
            | "air.atomic.local.store.f.f32"
            | "air.atomic.global.store.f.f32" => {
                if call.args.len() != 5 {
                    return Err(format!(
                        "native emitter: {} expects 5 operands",
                        call.callee
                    ));
                }
                let target = self.atomic_f32_target(&call.args[0], false, 2, instructions)?;
                let value_f32 =
                    self.value_id_in(&call.args[1].value, &call.args[1].ty, instructions)?;
                let scope_kind = self.atomic_i32_scope_for_arg(&call.args[0])?;
                let scope = self.const_uint(scope_kind as u32)?;
                let semantics = self.const_uint(
                    Self::atomic_i32_memory_semantics(scope_kind, MemorySemantics::RELEASE).bits(),
                )?;
                let (ptr, stored_value) = match target {
                    AtomicF32Target::FloatPtr(ptr) => (ptr, value_f32),
                    AtomicF32Target::U32Ptr(ptr) => {
                        let u32_ty = self.type_id(&LlType::Int(32))?;
                        let bits = self.fresh();
                        instructions.push(Self::inst(
                            Op::Bitcast,
                            Some(u32_ty),
                            Some(bits),
                            vec![Operand::IdRef(value_f32)],
                        ));
                        (ptr, bits)
                    }
                };
                if let Some(guard) = self.atomic_pointer_guard(ptr) {
                    self.emit_guarded_i32_atomic_store(guard, instructions, |instructions| {
                        instructions.push(Self::inst(
                            Op::AtomicStore,
                            None,
                            None,
                            vec![
                                Operand::IdRef(ptr),
                                Operand::IdScope(scope),
                                Operand::IdMemorySemantics(semantics),
                                Operand::IdRef(stored_value),
                            ],
                        ));
                        Ok(())
                    })?;
                } else {
                    instructions.push(Self::inst(
                        Op::AtomicStore,
                        None,
                        None,
                        vec![
                            Operand::IdRef(ptr),
                            Operand::IdScope(scope),
                            Operand::IdMemorySemantics(semantics),
                            Operand::IdRef(stored_value),
                        ],
                    ));
                }
                Ok(true)
            }
            _ => self.emit_atomic_rmw_air_call(call, None, instructions),
        }
    }

    pub(in crate::native::emitter) fn emit_value_air_call(
        &mut self,
        call: &LlCall,
        name: &str,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        match call.callee.as_str() {
            // `llvm.agx2.cluster.num` names the PHYSICAL GPU cluster the threadgroup landed on,
            // not any position within it. Device-measured on an M3 Max (`xcrun metal -x ir` over a
            // hand-written AIR probe, since MSL has no spelling for the intrinsic): the value is
            // identical for every thread of a threadgroup, and over 32768 threadgroups it took every
            // value in 0..=36 with no dependence on the thread's coordinates. Vulkan exposes no
            // physical cluster, and nothing about the invocation could reproduce one — a per-thread
            // answer would make a predicate the hardware guarantees uniform diverge inside a
            // threadgroup, which is worse than any single answer. Zero is the answer given, and it
            // is one the device itself gives: it says this threadgroup ran on cluster 0, which is a
            // legal execution of a value the hardware picks nondeterministically. The corpus uses it
            // only as `icmp ult %n, 10` guarding a per-cluster slot claimed by an atomic cmpxchg,
            // so the effect is that every threadgroup contends for slot 0 and one wins, as it would
            // on a device with a single cluster.
            "llvm.agx2.cluster.num" => {
                if !call.args.is_empty() {
                    return Err(format!(
                        "native emitter: {} expects no operands",
                        call.callee
                    ));
                }
                let result_ty = self.resolve_type(&call.ret)?;
                if result_ty != LlType::Int(32) {
                    return Err(format!(
                        "native emitter: {} returned {result_ty:?}, expected i32",
                        call.callee
                    ));
                }
                let result_type = self.type_id(&result_ty)?;
                let result = self.result_id(name, &result_ty)?;
                let zero = self.const_uint(0)?;
                instructions.push(Self::inst(
                    Op::CopyObject,
                    Some(result_type),
                    Some(result),
                    vec![Operand::IdRef(zero)],
                ));
                Ok(true)
            }
            // `air.is_null_texture_<dim>(%tex)` asks whether a texture handle is the null texture.
            // We consume it HERE only when `%tex` is a value we ourselves synthesized from
            // `air.get_null_texture_*` (tracked in `null_texture_values`): that value never crosses
            // the emitter->reparse seam as a recognizable image, so the passes-layer null tracking
            // (`ctx.null_image_values`) can't see it and would answer FALSE. A real bound texture is
            // NOT in the set, so it falls through to the default emission and the passes layer lowers
            // it exactly as before — keeping every regression case byte-identical. Dispatches on a stable
            // `air.*` ABI symbol plus our own data-flow set, never a shader name.
            callee if crate::air_intrinsics::is_null_texture_intrinsic(callee) => {
                if call.args.len() == 1 {
                    if let LlValue::Local(arg_name) = &call.args[0].value {
                        if self.null_texture_values.contains(arg_name) {
                            let result_ty = self.resolve_type(&call.ret)?;
                            let result_type = self.type_id(&result_ty)?;
                            let result = self.result_id(name, &result_ty)?;
                            let c = self.const_bool(true)?;
                            instructions.push(Self::inst(
                                Op::CopyObject,
                                Some(result_type),
                                Some(result),
                                vec![Operand::IdRef(c)],
                            ));
                            return Ok(true);
                        }
                    }
                }
                Ok(false)
            }
            "air.get_null_intersection_function_table" => {
                if !call.args.is_empty() {
                    return Err(format!(
                        "native emitter: {} expects no operands",
                        call.callee
                    ));
                }
                let result_ty = self.resolve_type(&call.ret)?;
                let LlType::Ptr(addrspace) = result_ty else {
                    return Err(format!(
                        "native emitter: {} returned {result_ty:?}, expected pointer",
                        call.callee
                    ));
                };
                self.define_unmodeled_byte_pointer_value(name, addrspace)?;
                let is_null = self.const_bool(true)?;
                self.record_pointer_nullness(name.to_string(), is_null);
                Ok(true)
            }
            "air.get_instance_count_instance_acceleration_structure" => {
                if call.args.len() != 1 {
                    return Err(format!("native emitter: {} expects 1 operand", call.callee));
                }
                let LlValue::Local(shadow_name) = &call.args[0].value else {
                    return Err(format!(
                        "native emitter: {} shadow operand is not SSA",
                        call.callee
                    ));
                };
                let Some(mut raw) = self.raw_offsets.get(shadow_name).cloned() else {
                    return Ok(false);
                };
                raw.const_off += crate::as_shadow::INSTANCE_COUNT_BYTE_OFFSET as i64;
                let result_ty = self.resolve_type(&call.ret)?;
                if result_ty != LlType::Int(32) {
                    return Err(format!(
                        "native emitter: {} returned {result_ty:?}, expected i32",
                        call.callee
                    ));
                }
                let result = self.result_id(name, &result_ty)?;
                self.emit_raw_load(result, &result_ty, &raw, Some(4), instructions)?;
                Ok(true)
            }
            "air.get_primitive_acceleration_structure_instance_acceleration_structure" => {
                if call.args.len() != 2 {
                    return Err(format!(
                        "native emitter: {} expects 2 operands",
                        call.callee
                    ));
                }
                let LlValue::Local(shadow_name) = &call.args[0].value else {
                    return Err(format!(
                        "native emitter: {} shadow operand is not SSA",
                        call.callee
                    ));
                };
                let Some(mut raw) = self.raw_offsets.get(shadow_name).cloned() else {
                    return Ok(false);
                };
                let result_ty = self.resolve_type(&call.ret)?;
                let LlType::Ptr(addrspace) = result_ty else {
                    return Err(format!(
                        "native emitter: {} returned {result_ty:?}, expected pointer",
                        call.callee
                    ));
                };
                raw.const_off += crate::as_shadow::CHILD_REFERENCES_BYTE_OFFSET as i64;
                raw.dyn_terms.push((
                    call.args[1].clone(),
                    crate::as_shadow::CHILD_REFERENCE_BYTE_STRIDE as i64,
                ));
                self.define_unmodeled_byte_pointer_value(name, addrspace)?;
                let (payload, is_null) =
                    self.emit_raw_pointer_payload(&raw, 0, Some(8), instructions)?;
                self.pointer_payload_words.insert(name.to_string(), payload);
                self.record_pointer_nullness(name.to_string(), is_null);
                Ok(true)
            }
            // `air.get_data_pointer_instance_acceleration_structure(%p)` returns the data pointer of an
            // instance acceleration structure. In the paravirt AS ABI (a design decision this stack
            // co-designs — see the AS-pointer-passthrough note) the instance AS's data pointer IS its
            // device address, so the intrinsic is an IDENTITY passthrough of `%p`. The argument is a
            // device pointer loaded from the instances buffer (BDA-eligible); when BDA mode has rooted
            // it at a device address, alias the result to that same device-address offset. A later
            // store of the result then copies the address verbatim and a field-offset GEP/deref reads
            // through it — exactly the plain-BDA path the 12 `store ptr addrspace(1)` cases use, with no
            // intervening tag-bit arithmetic. Byte-correct GIVEN the host rail lays out the instance AS
            // at this device address (the contract). Dispatches on a stable `air.*` ABI symbol, never a
            // shader name; outside BDA mode it returns `Ok(false)` so the default emit is untouched.
            "air.get_data_pointer_instance_acceleration_structure" => {
                if self.bda_device_pointers && call.args.len() == 1 {
                    if let LlValue::Local(arg_name) = &call.args[0].value {
                        if let Some(raw) = self.raw_offsets.get(arg_name).cloned() {
                            if raw.device_addr_base.is_some() {
                                self.used_device_address = true;
                                self.raw_offsets.insert(name.to_string(), raw);
                                self.pointer_storage
                                    .insert(name.to_string(), StorageClass::PhysicalStorageBuffer);
                                return Ok(true);
                            }
                        }
                    }
                }

                Ok(false)
            }
            callee if is_coherent_air_load(callee) => {
                if call.args.len() != 1 {
                    return Err(format!("native emitter: {} expects 1 operand", call.callee));
                }
                let result_ty = self.resolve_type(&call.ret)?;
                let result_type = self.type_id(&result_ty)?;
                let result = self.result_id(name, &result_ty)?;
                let ptr_arg = &call.args[0];
                if let LlValue::Local(ptr_name) = &ptr_arg.value {
                    if let Some(raw) = self.raw_offsets.get(ptr_name).cloned() {
                        self.emit_raw_load(result, &result_ty, &raw, None, instructions)?;
                        return Ok(true);
                    }
                    if self.unmodeled_pointers.contains(ptr_name) {
                        let zero = self.const_null(&result_ty)?;
                        instructions.push(Self::inst(
                            Op::CopyObject,
                            Some(result_type),
                            Some(result),
                            vec![Operand::IdRef(zero)],
                        ));
                        return Ok(true);
                    }
                }
                let ptr = self.value_id_in(&ptr_arg.value, &ptr_arg.ty, instructions)?;
                instructions.push(Self::inst(
                    Op::Load,
                    Some(result_type),
                    Some(result),
                    vec![Operand::IdRef(ptr)],
                ));
                Ok(true)
            }
            "air.atomic.local.load.i32"
            | "air.atomic.global.load.i32"
            | "air.atomic.local.load.i64"
            | "air.atomic.global.load.i64" => {
                if call.args.len() != 4 {
                    return Err(format!(
                        "native emitter: {} expects 4 operands",
                        call.callee
                    ));
                }
                let bits = if call.callee.ends_with(".i64") {
                    self.require_capability(Capability::Int64);
                    self.require_capability(Capability::Int64Atomics);
                    64
                } else {
                    32
                };
                let result_ty = self.resolve_type(&call.ret)?;
                if result_ty != LlType::Int(bits) {
                    return Err(format!(
                        "native emitter: {} returned {result_ty:?}",
                        call.callee
                    ));
                }
                let result_type = self.type_id(&result_ty)?;
                let result = self.result_id(name, &result_ty)?;
                let ptr = self.atomic_int_pointer_id(&call.args[0], bits, 1, instructions)?;
                let scope_kind = self.atomic_i32_scope_for_arg(&call.args[0])?;
                let scope = self.const_uint(scope_kind as u32)?;
                let semantics_kind =
                    Self::atomic_i32_memory_semantics(scope_kind, MemorySemantics::ACQUIRE);
                let semantics = self.const_uint(semantics_kind.bits())?;
                if let Some(guard) = self.atomic_pointer_guard(ptr) {
                    self.emit_guarded_atomic_value(
                        result,
                        &result_ty,
                        guard,
                        instructions,
                        |_this, atomic_result, instructions| {
                            instructions.push(Self::inst(
                                Op::AtomicLoad,
                                Some(result_type),
                                Some(atomic_result),
                                vec![
                                    Operand::IdRef(ptr),
                                    Operand::IdScope(scope),
                                    Operand::IdMemorySemantics(semantics),
                                ],
                            ));
                            Ok(())
                        },
                    )?;
                } else {
                    instructions.push(Self::inst(
                        Op::AtomicLoad,
                        Some(result_type),
                        Some(result),
                        vec![
                            Operand::IdRef(ptr),
                            Operand::IdScope(scope),
                            Operand::IdMemorySemantics(semantics),
                        ],
                    ));
                }
                Ok(true)
            }
            "air.atomic.local.load.f32"
            | "air.atomic.global.load.f32"
            | "air.atomic.local.load.f.f32"
            | "air.atomic.global.load.f.f32" => {
                if call.args.len() != 4 {
                    return Err(format!(
                        "native emitter: {} expects 4 operands",
                        call.callee
                    ));
                }
                let result_ty = self.resolve_type(&call.ret)?;
                if result_ty != LlType::Float {
                    return Err(format!(
                        "native emitter: {} returned {result_ty:?}",
                        call.callee
                    ));
                }
                let f32_ty = self.type_id(&LlType::Float)?;
                let result = self.result_id(name, &LlType::Float)?;
                let target = self.atomic_f32_target(&call.args[0], false, 1, instructions)?;
                let scope_kind = self.atomic_i32_scope_for_arg(&call.args[0])?;
                let scope = self.const_uint(scope_kind as u32)?;
                let semantics = self.const_uint(
                    Self::atomic_i32_memory_semantics(scope_kind, MemorySemantics::ACQUIRE).bits(),
                )?;
                match target {
                    AtomicF32Target::FloatPtr(ptr) => {
                        if let Some(guard) = self.atomic_pointer_guard(ptr) {
                            self.emit_guarded_atomic_value(
                                result,
                                &LlType::Float,
                                guard,
                                instructions,
                                |_this, atomic_result, instructions| {
                                    instructions.push(Self::inst(
                                        Op::AtomicLoad,
                                        Some(f32_ty),
                                        Some(atomic_result),
                                        vec![
                                            Operand::IdRef(ptr),
                                            Operand::IdScope(scope),
                                            Operand::IdMemorySemantics(semantics),
                                        ],
                                    ));
                                    Ok(())
                                },
                            )?;
                        } else {
                            instructions.push(Self::inst(
                                Op::AtomicLoad,
                                Some(f32_ty),
                                Some(result),
                                vec![
                                    Operand::IdRef(ptr),
                                    Operand::IdScope(scope),
                                    Operand::IdMemorySemantics(semantics),
                                ],
                            ));
                        }
                    }
                    AtomicF32Target::U32Ptr(ptr) => {
                        let u32_ty = self.type_id(&LlType::Int(32))?;
                        let bits = self.fresh();
                        if let Some(guard) = self.atomic_pointer_guard(ptr) {
                            self.emit_guarded_atomic_value(
                                bits,
                                &LlType::Int(32),
                                guard,
                                instructions,
                                |_this, atomic_result, instructions| {
                                    instructions.push(Self::inst(
                                        Op::AtomicLoad,
                                        Some(u32_ty),
                                        Some(atomic_result),
                                        vec![
                                            Operand::IdRef(ptr),
                                            Operand::IdScope(scope),
                                            Operand::IdMemorySemantics(semantics),
                                        ],
                                    ));
                                    Ok(())
                                },
                            )?;
                        } else {
                            instructions.push(Self::inst(
                                Op::AtomicLoad,
                                Some(u32_ty),
                                Some(bits),
                                vec![
                                    Operand::IdRef(ptr),
                                    Operand::IdScope(scope),
                                    Operand::IdMemorySemantics(semantics),
                                ],
                            ));
                        }
                        instructions.push(Self::inst(
                            Op::Bitcast,
                            Some(f32_ty),
                            Some(result),
                            vec![Operand::IdRef(bits)],
                        ));
                    }
                }
                Ok(true)
            }
            "air.atomic.local.cmpxchg.weak.f32"
            | "air.atomic.global.cmpxchg.weak.f32"
            | "air.atomic.local.cmpxchg.weak.f.f32"
            | "air.atomic.global.cmpxchg.weak.f.f32" => {
                if !matches!(call.args.len(), 6 | 7) {
                    return Err(format!(
                        "native emitter: {} expects 6 or 7 operands",
                        call.callee
                    ));
                }
                let result_ty = self.resolve_type(&call.ret)?;
                if !matches!(result_ty, LlType::Bool | LlType::Float) {
                    return Err(format!(
                        "native emitter: {} returned {result_ty:?}",
                        call.callee
                    ));
                }
                let compare_ptr_ty = self.resolve_type(&call.args[1].ty)?;
                if !matches!(compare_ptr_ty, LlType::Ptr(_)) {
                    return Err(format!(
                        "native emitter: {} compare operand is {compare_ptr_ty:?}",
                        call.callee
                    ));
                }
                let target = self.atomic_f32_target(&call.args[0], true, 3, instructions)?;
                let AtomicF32Target::U32Ptr(u32_ptr) = target else {
                    return Err(format!(
                        "native emitter: {} requires a u32-addressable slot for CAS lowering",
                        call.callee
                    ));
                };
                let f32_ty = self.type_id(&LlType::Float)?;
                let u32_ty = self.type_id(&LlType::Int(32))?;
                let bool_ty = self.type_id(&LlType::Bool)?;
                let result = self.result_id(name, &result_ty)?;
                let compare_ptr = self.value_id(&call.args[1].value, &call.args[1].ty)?;
                let compare_f32 = self.fresh();
                instructions.push(Self::inst(
                    Op::Load,
                    Some(f32_ty),
                    Some(compare_f32),
                    vec![Operand::IdRef(compare_ptr)],
                ));
                let compare_u32 = self.fresh();
                instructions.push(Self::inst(
                    Op::Bitcast,
                    Some(u32_ty),
                    Some(compare_u32),
                    vec![Operand::IdRef(compare_f32)],
                ));
                let desired_f32 =
                    self.value_id_in(&call.args[2].value, &call.args[2].ty, instructions)?;
                let desired_u32 = self.fresh();
                instructions.push(Self::inst(
                    Op::Bitcast,
                    Some(u32_ty),
                    Some(desired_u32),
                    vec![Operand::IdRef(desired_f32)],
                ));
                let scope_kind = self.atomic_i32_scope_for_arg(&call.args[0])?;
                let scope = self.const_uint(scope_kind as u32)?;
                let success_semantics = self.const_uint(
                    Self::atomic_i32_memory_semantics(scope_kind, MemorySemantics::ACQUIRE_RELEASE)
                        .bits(),
                )?;
                let failure_semantics = self.const_uint(
                    Self::atomic_i32_memory_semantics(scope_kind, MemorySemantics::ACQUIRE).bits(),
                )?;
                let observed_u32 = self.fresh();
                if let Some(guard) = self.atomic_pointer_guard(u32_ptr) {
                    self.emit_guarded_atomic_value(
                        observed_u32,
                        &LlType::Int(32),
                        guard,
                        instructions,
                        |_this, atomic_result, instructions| {
                            instructions.push(Self::inst(
                                Op::AtomicCompareExchange,
                                Some(u32_ty),
                                Some(atomic_result),
                                vec![
                                    Operand::IdRef(u32_ptr),
                                    Operand::IdScope(scope),
                                    Operand::IdMemorySemantics(success_semantics),
                                    Operand::IdMemorySemantics(failure_semantics),
                                    Operand::IdRef(desired_u32),
                                    Operand::IdRef(compare_u32),
                                ],
                            ));
                            Ok(())
                        },
                    )?;
                } else {
                    instructions.push(Self::inst(
                        Op::AtomicCompareExchange,
                        Some(u32_ty),
                        Some(observed_u32),
                        vec![
                            Operand::IdRef(u32_ptr),
                            Operand::IdScope(scope),
                            Operand::IdMemorySemantics(success_semantics),
                            Operand::IdMemorySemantics(failure_semantics),
                            Operand::IdRef(desired_u32),
                            Operand::IdRef(compare_u32),
                        ],
                    ));
                }
                let observed_f32 = if result_ty == LlType::Float {
                    result
                } else {
                    self.fresh()
                };
                instructions.push(Self::inst(
                    Op::Bitcast,
                    Some(f32_ty),
                    Some(observed_f32),
                    vec![Operand::IdRef(observed_u32)],
                ));
                instructions.push(Self::inst(
                    Op::Store,
                    None,
                    None,
                    vec![Operand::IdRef(compare_ptr), Operand::IdRef(observed_f32)],
                ));
                if result_ty == LlType::Bool {
                    instructions.push(Self::inst(
                        Op::IEqual,
                        Some(bool_ty),
                        Some(result),
                        vec![Operand::IdRef(observed_u32), Operand::IdRef(compare_u32)],
                    ));
                }
                Ok(true)
            }
            "air.atomic.local.cmpxchg.weak.i32"
            | "air.atomic.global.cmpxchg.weak.i32"
            | "air.atomic.local.cmpxchg.weak.i64"
            | "air.atomic.global.cmpxchg.weak.i64" => {
                if !matches!(call.args.len(), 6 | 7) {
                    return Err(format!(
                        "native emitter: {} expects 6 or 7 operands",
                        call.callee
                    ));
                }
                let bits = if call.callee.ends_with(".i64") {
                    self.require_capability(Capability::Int64);
                    self.require_capability(Capability::Int64Atomics);
                    64
                } else {
                    32
                };
                let int_ll_ty = LlType::Int(bits);
                let result_ty = self.resolve_type(&call.ret)?;
                if result_ty != int_ll_ty && result_ty != LlType::Bool {
                    return Err(format!(
                        "native emitter: {} returned {result_ty:?}",
                        call.callee
                    ));
                }
                let compare_ptr_ty = self.resolve_type(&call.args[1].ty)?;
                if !matches!(compare_ptr_ty, LlType::Ptr(_)) {
                    return Err(format!(
                        "native emitter: {} compare operand is {compare_ptr_ty:?}",
                        call.callee
                    ));
                }
                let int_type = self.type_id(&int_ll_ty)?;
                let result = self.result_id(name, &result_ty)?;
                let observed = if result_ty == int_ll_ty {
                    result
                } else {
                    self.fresh()
                };
                let ptr = self.atomic_int_pointer_id(&call.args[0], bits, 3, instructions)?;
                let compare_ptr = self.value_id(&call.args[1].value, &call.args[1].ty)?;
                let compare = self.fresh();
                instructions.push(Self::inst(
                    Op::Load,
                    Some(int_type),
                    Some(compare),
                    vec![Operand::IdRef(compare_ptr)],
                ));
                let value =
                    self.value_id_in(&call.args[2].value, &call.args[2].ty, instructions)?;
                let scope_kind = self.atomic_i32_scope_for_arg(&call.args[0])?;
                let scope = self.const_uint(scope_kind as u32)?;
                let success_semantics_kind =
                    Self::atomic_i32_memory_semantics(scope_kind, MemorySemantics::ACQUIRE_RELEASE);
                let failure_semantics_kind =
                    Self::atomic_i32_memory_semantics(scope_kind, MemorySemantics::ACQUIRE);
                let success_semantics = self.const_uint(success_semantics_kind.bits())?;
                let failure_semantics = self.const_uint(failure_semantics_kind.bits())?;
                if let Some(guard) = self.atomic_pointer_guard(ptr) {
                    self.emit_guarded_atomic_value(
                        observed,
                        &int_ll_ty,
                        guard,
                        instructions,
                        |_this, atomic_result, instructions| {
                            instructions.push(Self::inst(
                                Op::AtomicCompareExchange,
                                Some(int_type),
                                Some(atomic_result),
                                vec![
                                    Operand::IdRef(ptr),
                                    Operand::IdScope(scope),
                                    Operand::IdMemorySemantics(success_semantics),
                                    Operand::IdMemorySemantics(failure_semantics),
                                    Operand::IdRef(value),
                                    Operand::IdRef(compare),
                                ],
                            ));
                            Ok(())
                        },
                    )?;
                } else {
                    instructions.push(Self::inst(
                        Op::AtomicCompareExchange,
                        Some(int_type),
                        Some(observed),
                        vec![
                            Operand::IdRef(ptr),
                            Operand::IdScope(scope),
                            Operand::IdMemorySemantics(success_semantics),
                            Operand::IdMemorySemantics(failure_semantics),
                            Operand::IdRef(value),
                            Operand::IdRef(compare),
                        ],
                    ));
                }
                instructions.push(Self::inst(
                    Op::Store,
                    None,
                    None,
                    vec![Operand::IdRef(compare_ptr), Operand::IdRef(observed)],
                ));
                if result_ty == LlType::Bool {
                    let bool_ty = self.type_id(&LlType::Bool)?;
                    instructions.push(Self::inst(
                        Op::IEqual,
                        Some(bool_ty),
                        Some(result),
                        vec![Operand::IdRef(observed), Operand::IdRef(compare)],
                    ));
                }
                Ok(true)
            }
            _ => self.emit_atomic_rmw_air_call(call, Some(name), instructions),
        }
    }

    fn atomic_rmw_result_id(
        &mut self,
        call: &LlCall,
        result_name: Option<&str>,
        elem_ty: &LlType,
    ) -> Result<Word, String> {
        let ret_ty = self.resolve_type(&call.ret)?;
        let expected_ret = if result_name.is_some() {
            elem_ty
        } else {
            &LlType::Void
        };
        if &ret_ty != expected_ret {
            return Err(format!(
                "native emitter: {} returned {ret_ty:?}",
                call.callee
            ));
        }
        match result_name {
            Some(name) => self.result_id(name, elem_ty),
            None => Ok(self.fresh()),
        }
    }

    /// Lower value-returning or void-returning buffer atomic RMW calls (`xchg`, `add`, `sub`,
    /// `min`, `max`, `and`, `or`, `xor`) for `i32`/`i64`/`f32`. Apple `air64_v28` emits
    /// `atomic_{min,max}_explicit` (and dead-result RMWs) with `void` return; SPIR-V atomic RMW
    /// instructions still produce a result id, which is discarded when `result_name` is `None`.
    fn emit_atomic_rmw_air_call(
        &mut self,
        call: &LlCall,
        result_name: Option<&str>,
        instructions: &mut Vec<Instruction>,
    ) -> Result<bool, String> {
        match call.callee.as_str() {
            "air.atomic.local.xchg.f32"
            | "air.atomic.global.xchg.f32"
            | "air.atomic.local.xchg.f.f32"
            | "air.atomic.global.xchg.f.f32" => {
                if call.args.len() != 5 {
                    return Err(format!(
                        "native emitter: {} expects 5 operands",
                        call.callee
                    ));
                }
                let f32_ty = self.type_id(&LlType::Float)?;
                let result = self.atomic_rmw_result_id(call, result_name, &LlType::Float)?;
                let target = self.atomic_f32_target(&call.args[0], false, 3, instructions)?;
                let value_f32 =
                    self.value_id_in(&call.args[1].value, &call.args[1].ty, instructions)?;
                let scope_kind = self.atomic_i32_scope_for_arg(&call.args[0])?;
                let scope = self.const_uint(scope_kind as u32)?;
                let semantics = self.const_uint(
                    Self::atomic_i32_memory_semantics(scope_kind, MemorySemantics::ACQUIRE_RELEASE)
                        .bits(),
                )?;
                match target {
                    AtomicF32Target::FloatPtr(ptr) => {
                        if let Some(guard) = self.atomic_pointer_guard(ptr) {
                            self.emit_guarded_atomic_value(
                                result,
                                &LlType::Float,
                                guard,
                                instructions,
                                |_this, atomic_result, instructions| {
                                    instructions.push(Self::inst(
                                        Op::AtomicExchange,
                                        Some(f32_ty),
                                        Some(atomic_result),
                                        vec![
                                            Operand::IdRef(ptr),
                                            Operand::IdScope(scope),
                                            Operand::IdMemorySemantics(semantics),
                                            Operand::IdRef(value_f32),
                                        ],
                                    ));
                                    Ok(())
                                },
                            )?;
                        } else {
                            instructions.push(Self::inst(
                                Op::AtomicExchange,
                                Some(f32_ty),
                                Some(result),
                                vec![
                                    Operand::IdRef(ptr),
                                    Operand::IdScope(scope),
                                    Operand::IdMemorySemantics(semantics),
                                    Operand::IdRef(value_f32),
                                ],
                            ));
                        }
                    }
                    AtomicF32Target::U32Ptr(ptr) => {
                        let u32_ty = self.type_id(&LlType::Int(32))?;
                        let value_u32 = self.fresh();
                        instructions.push(Self::inst(
                            Op::Bitcast,
                            Some(u32_ty),
                            Some(value_u32),
                            vec![Operand::IdRef(value_f32)],
                        ));
                        let prev_u32 = self.fresh();
                        if let Some(guard) = self.atomic_pointer_guard(ptr) {
                            self.emit_guarded_atomic_value(
                                prev_u32,
                                &LlType::Int(32),
                                guard,
                                instructions,
                                |_this, atomic_result, instructions| {
                                    instructions.push(Self::inst(
                                        Op::AtomicExchange,
                                        Some(u32_ty),
                                        Some(atomic_result),
                                        vec![
                                            Operand::IdRef(ptr),
                                            Operand::IdScope(scope),
                                            Operand::IdMemorySemantics(semantics),
                                            Operand::IdRef(value_u32),
                                        ],
                                    ));
                                    Ok(())
                                },
                            )?;
                        } else {
                            instructions.push(Self::inst(
                                Op::AtomicExchange,
                                Some(u32_ty),
                                Some(prev_u32),
                                vec![
                                    Operand::IdRef(ptr),
                                    Operand::IdScope(scope),
                                    Operand::IdMemorySemantics(semantics),
                                    Operand::IdRef(value_u32),
                                ],
                            ));
                        }
                        instructions.push(Self::inst(
                            Op::Bitcast,
                            Some(f32_ty),
                            Some(result),
                            vec![Operand::IdRef(prev_u32)],
                        ));
                    }
                }
                Ok(true)
            }
            "air.atomic.global.add.f32"
            | "air.atomic.global.add.f.f32"
            | "air.atomic.local.add.f32"
            | "air.atomic.local.add.f.f32"
            | "air.atomic.global.sub.f32"
            | "air.atomic.global.sub.f.f32"
            | "air.atomic.local.sub.f32"
            | "air.atomic.local.sub.f.f32" => {
                if call.args.len() != 5 {
                    return Err(format!(
                        "native emitter: {} expects 5 operands",
                        call.callee
                    ));
                }
                let is_sub = call.callee.contains(".sub.");
                let result_type = self.type_id(&LlType::Float)?;
                let result = self.atomic_rmw_result_id(call, result_name, &LlType::Float)?;
                let target = self.atomic_f32_target(&call.args[0], false, 3, instructions)?;
                let value =
                    self.value_id_in(&call.args[1].value, &call.args[1].ty, instructions)?;
                let scope_kind = self.atomic_i32_scope_for_arg(&call.args[0])?;
                match target {
                    AtomicF32Target::FloatPtr(ptr) => {
                        self.require_capability(Capability::AtomicFloat32AddEXT);
                        self.require_extension("SPV_EXT_shader_atomic_float_add");
                        let addend = if is_sub {
                            let negated = self.fresh();
                            instructions.push(Self::inst(
                                Op::FNegate,
                                Some(result_type),
                                Some(negated),
                                vec![Operand::IdRef(value)],
                            ));
                            negated
                        } else {
                            value
                        };
                        let scope = self.const_uint(scope_kind as u32)?;
                        let semantics = self.const_uint(
                            Self::atomic_i32_memory_semantics(
                                scope_kind,
                                MemorySemantics::ACQUIRE_RELEASE,
                            )
                            .bits(),
                        )?;
                        if let Some(guard) = self.atomic_pointer_guard(ptr) {
                            self.emit_guarded_atomic_value(
                                result,
                                &LlType::Float,
                                guard,
                                instructions,
                                |_this, atomic_result, instructions| {
                                    instructions.push(Self::inst(
                                        Op::AtomicFAddEXT,
                                        Some(result_type),
                                        Some(atomic_result),
                                        vec![
                                            Operand::IdRef(ptr),
                                            Operand::IdScope(scope),
                                            Operand::IdMemorySemantics(semantics),
                                            Operand::IdRef(addend),
                                        ],
                                    ));
                                    Ok(())
                                },
                            )?;
                        } else {
                            instructions.push(Self::inst(
                                Op::AtomicFAddEXT,
                                Some(result_type),
                                Some(result),
                                vec![
                                    Operand::IdRef(ptr),
                                    Operand::IdScope(scope),
                                    Operand::IdMemorySemantics(semantics),
                                    Operand::IdRef(addend),
                                ],
                            ));
                        }
                    }
                    AtomicF32Target::U32Ptr(u32_ptr) => {
                        let cas_op = if is_sub {
                            FloatCasOp::Sub
                        } else {
                            FloatCasOp::Add
                        };
                        if let Some(guard) = self.atomic_pointer_guard(u32_ptr) {
                            self.emit_guarded_atomic_value(
                                result,
                                &LlType::Float,
                                guard,
                                instructions,
                                |this, atomic_result, instructions| {
                                    this.emit_f32_cas_loop(
                                        atomic_result,
                                        u32_ptr,
                                        value,
                                        cas_op,
                                        scope_kind,
                                        instructions,
                                    )
                                },
                            )?;
                        } else {
                            self.emit_f32_cas_loop(
                                result,
                                u32_ptr,
                                value,
                                cas_op,
                                scope_kind,
                                instructions,
                            )?;
                        }
                    }
                }
                Ok(true)
            }
            "air.atomic.global.min.f32"
            | "air.atomic.global.min.f.f32"
            | "air.atomic.local.min.f32"
            | "air.atomic.local.min.f.f32"
            | "air.atomic.global.max.f32"
            | "air.atomic.global.max.f.f32"
            | "air.atomic.local.max.f32"
            | "air.atomic.local.max.f.f32" => {
                if call.args.len() != 5 {
                    return Err(format!(
                        "native emitter: {} expects 5 operands",
                        call.callee
                    ));
                }
                let cas_op = if call.callee.contains(".min.") {
                    FloatCasOp::Min
                } else {
                    FloatCasOp::Max
                };
                let result = self.atomic_rmw_result_id(call, result_name, &LlType::Float)?;
                let target = self.atomic_f32_target(&call.args[0], true, 3, instructions)?;
                let AtomicF32Target::U32Ptr(u32_ptr) = target else {
                    return Err(format!(
                        "native emitter: {} requires a u32-addressable slot for CAS lowering",
                        call.callee
                    ));
                };
                let value =
                    self.value_id_in(&call.args[1].value, &call.args[1].ty, instructions)?;
                let scope_kind = self.atomic_i32_scope_for_arg(&call.args[0])?;
                if let Some(guard) = self.atomic_pointer_guard(u32_ptr) {
                    self.emit_guarded_atomic_value(
                        result,
                        &LlType::Float,
                        guard,
                        instructions,
                        |this, atomic_result, instructions| {
                            this.emit_f32_cas_loop(
                                atomic_result,
                                u32_ptr,
                                value,
                                cas_op,
                                scope_kind,
                                instructions,
                            )
                        },
                    )?;
                } else {
                    self.emit_f32_cas_loop(
                        result,
                        u32_ptr,
                        value,
                        cas_op,
                        scope_kind,
                        instructions,
                    )?;
                }
                Ok(true)
            }
            "air.atomic.local.add.s.i32"
            | "air.atomic.local.add.u.i32"
            | "air.atomic.local.sub.s.i32"
            | "air.atomic.local.sub.u.i32"
            | "air.atomic.local.max.s.i32"
            | "air.atomic.local.max.u.i32"
            | "air.atomic.local.min.s.i32"
            | "air.atomic.local.min.u.i32"
            | "air.atomic.local.and.s.i32"
            | "air.atomic.local.and.u.i32"
            | "air.atomic.local.or.s.i32"
            | "air.atomic.local.or.u.i32"
            | "air.atomic.local.xor.s.i32"
            | "air.atomic.local.xor.u.i32"
            | "air.atomic.local.xchg.i32"
            | "air.atomic.global.add.s.i32"
            | "air.atomic.global.add.u.i32"
            | "air.atomic.global.and.s.i32"
            | "air.atomic.global.and.u.i32"
            | "air.atomic.global.or.s.i32"
            | "air.atomic.global.or.u.i32"
            | "air.atomic.global.xor.s.i32"
            | "air.atomic.global.xor.u.i32"
            | "air.atomic.global.xchg.i32"
            | "air.atomic.global.max.s.i32"
            | "air.atomic.global.max.u.i32"
            | "air.atomic.global.min.s.i32"
            | "air.atomic.global.min.u.i32"
            | "air.atomic.global.sub.s.i32"
            | "air.atomic.global.sub.u.i32"
            | "air.atomic.local.add.s.i64"
            | "air.atomic.local.add.u.i64"
            | "air.atomic.local.sub.s.i64"
            | "air.atomic.local.sub.u.i64"
            | "air.atomic.local.max.s.i64"
            | "air.atomic.local.max.u.i64"
            | "air.atomic.local.min.s.i64"
            | "air.atomic.local.min.u.i64"
            | "air.atomic.local.and.s.i64"
            | "air.atomic.local.and.u.i64"
            | "air.atomic.local.or.s.i64"
            | "air.atomic.local.or.u.i64"
            | "air.atomic.local.xor.s.i64"
            | "air.atomic.local.xor.u.i64"
            | "air.atomic.local.xchg.i64"
            | "air.atomic.global.add.s.i64"
            | "air.atomic.global.add.u.i64"
            | "air.atomic.global.sub.s.i64"
            | "air.atomic.global.sub.u.i64"
            | "air.atomic.global.max.s.i64"
            | "air.atomic.global.max.u.i64"
            | "air.atomic.global.min.s.i64"
            | "air.atomic.global.min.u.i64"
            | "air.atomic.global.and.s.i64"
            | "air.atomic.global.and.u.i64"
            | "air.atomic.global.or.s.i64"
            | "air.atomic.global.or.u.i64"
            | "air.atomic.global.xor.s.i64"
            | "air.atomic.global.xor.u.i64"
            | "air.atomic.global.xchg.i64" => {
                if call.args.len() != 5 {
                    return Err(format!(
                        "native emitter: {} expects 5 operands",
                        call.callee
                    ));
                }
                let bits = if call.callee.ends_with(".i64") {
                    self.require_capability(Capability::Int64);
                    self.require_capability(Capability::Int64Atomics);
                    64
                } else {
                    32
                };
                let elem_ty = LlType::Int(bits);
                let result_type = self.type_id(&elem_ty)?;
                let result = self.atomic_rmw_result_id(call, result_name, &elem_ty)?;
                let ptr = self.atomic_int_pointer_id(&call.args[0], bits, 3, instructions)?;
                let value =
                    self.value_id_in(&call.args[1].value, &call.args[1].ty, instructions)?;
                let suffix = call
                    .callee
                    .strip_prefix("air.atomic.local.")
                    .or_else(|| call.callee.strip_prefix("air.atomic.global."))
                    .unwrap_or("");
                let op = if suffix.starts_with("add.") {
                    Op::AtomicIAdd
                } else if suffix.starts_with("sub.") {
                    Op::AtomicISub
                } else if suffix.starts_with("max.s.") {
                    Op::AtomicSMax
                } else if suffix.starts_with("max.u.") {
                    Op::AtomicUMax
                } else if suffix.starts_with("min.s.") {
                    Op::AtomicSMin
                } else if suffix.starts_with("min.u.") {
                    Op::AtomicUMin
                } else if suffix.starts_with("and.") {
                    Op::AtomicAnd
                } else if suffix.starts_with("or.") {
                    Op::AtomicOr
                } else if suffix.starts_with("xor.") {
                    Op::AtomicXor
                } else if suffix.starts_with("xchg.") {
                    Op::AtomicExchange
                } else {
                    return Err(format!(
                        "native emitter: unhandled integer atomic {}",
                        call.callee
                    ));
                };
                let scope_kind = self.atomic_i32_scope_for_arg(&call.args[0])?;
                let scope = self.const_uint(scope_kind as u32)?;
                let semantics_kind =
                    Self::atomic_i32_memory_semantics(scope_kind, MemorySemantics::ACQUIRE_RELEASE);
                let semantics = self.const_uint(semantics_kind.bits())?;
                if let Some(guard) = self.atomic_pointer_guard(ptr) {
                    self.emit_guarded_atomic_value(
                        result,
                        &elem_ty,
                        guard,
                        instructions,
                        |_this, atomic_result, instructions| {
                            instructions.push(Self::inst(
                                op,
                                Some(result_type),
                                Some(atomic_result),
                                vec![
                                    Operand::IdRef(ptr),
                                    Operand::IdScope(scope),
                                    Operand::IdMemorySemantics(semantics),
                                    Operand::IdRef(value),
                                ],
                            ));
                            Ok(())
                        },
                    )?;
                } else {
                    instructions.push(Self::inst(
                        op,
                        Some(result_type),
                        Some(result),
                        vec![
                            Operand::IdRef(ptr),
                            Operand::IdScope(scope),
                            Operand::IdMemorySemantics(semantics),
                            Operand::IdRef(value),
                        ],
                    ));
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

/// Which memories a barrier synchronizes, from AIR's `mem_flags` word.
///
/// `metal_compute`'s enum, confirmed one setter per probe kernel: `mem_device` is 1,
/// `mem_threadgroup` 2, `mem_texture` 4, `mem_threadgroup_imageblock` 8. An imageblock is
/// threadgroup memory -- the shared-cell lowering puts it in `Workgroup` storage -- so bit 3
/// names the same semantic bit as bit 1 rather than a new one.
fn air_barrier_memory_semantics(call: &LlCall) -> MemorySemantics {
    let flags = call
        .args
        .first()
        .and_then(|arg| air_i32_literal(&arg.value))
        .unwrap_or(0);
    let mut semantics = MemorySemantics::ACQUIRE_RELEASE;
    if flags & 1 != 0 {
        semantics |= MemorySemantics::UNIFORM_MEMORY | MemorySemantics::CROSS_WORKGROUP_MEMORY;
    }
    if flags & (2 | 8) != 0 {
        semantics |= MemorySemantics::WORKGROUP_MEMORY;
    }
    if flags & 4 != 0 {
        semantics |= MemorySemantics::IMAGE_MEMORY;
    }
    if semantics == MemorySemantics::ACQUIRE_RELEASE {
        semantics |= MemorySemantics::WORKGROUP_MEMORY;
    }
    semantics
}

/// The execution scope AIR states in a barrier's second operand: 1 threadgroup, 4 simdgroup.
///
/// Both barrier intrinsics carry it and both take both values. Apple's `threadgroup_barrier`
/// compiles to `air.wg.barrier(flags, 1)` and `simdgroup_barrier` to
/// `air.simdgroup.barrier(flags, 4)`, but AIR also spells a threadgroup-wide execution barrier
/// through the simdgroup intrinsic: 42 such calls across 13 corpus sources. Reading the scope off
/// the callee name instead of the operand made those synchronize one simdgroup where Metal
/// synchronizes the whole threadgroup.
///
/// Only 1 and 4 appear in the corpus and only those two are documented by the headers, so any
/// other value fails visibly rather than picking a scope for it.
fn air_barrier_execution_scope(call: &LlCall) -> Result<Scope, String> {
    match call.args.get(1).and_then(|arg| air_i32_literal(&arg.value)) {
        Some(1) => Ok(Scope::Workgroup),
        Some(4) => Ok(Scope::Subgroup),
        Some(other) => Err(format!(
            "native emitter: {} states execution scope {other}, which is neither AIR's threadgroup \
             (1) nor its simdgroup (4)",
            call.callee
        )),
        None => Err(format!(
            "native emitter: {} has no constant execution scope operand",
            call.callee
        )),
    }
}

/// The scope AIR states in `air.atomic.fence`'s third operand.
///
/// `atomic_thread_fence(flags, order, scope)` lowers to `air.atomic.fence(int(flags), int(order),
/// int(scope))`, and `thread_scope` is `thread_scope_thread` 0, `thread_scope_threadgroup` 1,
/// `thread_scope_device` 2 and `thread_scope_simdgroup` 4 — read one enumerator at a time out of
/// the Metal front end, not out of the enum's declaration order, which does not match the values.
///
/// Corpus fences state only 2 and a legacy 3, the OpenCL-derived all-devices scope this Metal has
/// dropped; both are Device, which is the widest scope a Vulkan shader can name. Anything else
/// unrecognised is Device too: a wider fence orders strictly more than a narrower one, so guessing
/// wide cannot lose an ordering the shader asked for.
fn air_fence_memory_scope(call: &LlCall) -> Scope {
    match call.args.get(2).and_then(|arg| air_i32_literal(&arg.value)) {
        Some(0) => Scope::Invocation,
        Some(1) => Scope::Workgroup,
        Some(4) => Scope::Subgroup,
        _ => Scope::Device,
    }
}

fn air_barrier_memory_scope(call: &LlCall, default_scope: Scope) -> Scope {
    let flags = call
        .args
        .first()
        .and_then(|arg| air_i32_literal(&arg.value))
        .unwrap_or(0);
    if flags & (1 | 4) != 0 {
        Scope::Device
    } else {
        default_scope
    }
}
