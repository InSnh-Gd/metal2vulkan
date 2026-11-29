//! Byte-image local pointers handed across a helper call boundary.
//!
//! A `Function`/`Private` allocation whose leaves are all `i8` is modeled as a flat byte run
//! (`local_alloca_pointees`), so every view of it — byte, struct cell, `float` field — is placed at
//! its exact byte offset. That model lives in emitter state (`raw_offsets`), and SPIR-V has no way
//! to advance a derived `Function` pointer by a runtime number of bytes (`OpPtrAccessChain` is not
//! allowed on function storage). Handing the derived pointer to a helper would therefore silently
//! drop its cursor.
//!
//! Instead the caller passes the allocation's ROOT pointer plus the computed byte offset as one
//! trailing `i64` argument; the callee binds that argument as the pointer's `raw_offsets` dynamic
//! term, so every access it emits is rooted at the real allocation and still lands on the exact
//! byte. Constant and dynamic offsets take the same path, which is why the cursor no longer has to
//! be a compile-time constant for the call to be representable.

use super::*;

fn is_i8_array_type(ty: &LlType) -> bool {
    matches!(ty, LlType::Array(elem, _) if elem.as_ref() == &LlType::Int(8))
}

/// SSA name of the trailing byte-offset parameter a callee binds for `param`.
pub(super) fn byte_cursor_param_name(func: &str, param: &str) -> String {
    format!(
        "%metal2vulkan.byte_cursor.{}.{}",
        func.trim_start_matches('%'),
        param.trim_start_matches('%')
    )
}

/// `(callee, parameter)` pairs that receive a byte-image local pointer, mapped to the byte-array
/// pointee both sides agree on. A parameter handed different byte-array types by different call
/// sites cannot be delivered by one pointer type and is dropped here, leaving the existing refusal
/// to report it.
pub(super) fn infer_byte_image_param_pointees(ir: &LlModule) -> HashMap<(String, String), LlType> {
    // Every call site of one parameter must agree on the byte-array type, because the callee takes
    // a single pointer type. A parameter with an unresolved or differing site keeps its ordinary
    // lowering, where the existing refusal names the seam.
    let mut sites: HashMap<(String, String), Vec<Option<LlType>>> = HashMap::new();
    for function in &ir.functions {
        let mut defs: HashMap<&str, &crate::native::tir::TirInst> = HashMap::new();
        for instruction in function.carrier_insts() {
            if let Some(result) = instruction.result.as_deref() {
                defs.insert(result, instruction);
            }
        }
        for instruction in function.carrier_insts() {
            let Some(call) = instruction.alias_call() else {
                continue;
            };
            let Some(callee) = ir
                .functions
                .iter()
                .find(|candidate| candidate.name == call.callee)
            else {
                continue;
            };
            if call.args.len() != callee.params.len() {
                continue;
            }
            for (argument, (parameter, parameter_ty)) in call.args.iter().zip(&callee.params) {
                if !matches!(parameter_ty, LlType::Ptr(0)) || !matches!(argument.ty, LlType::Ptr(0))
                {
                    continue;
                }
                let LlValue::Local(argument_name) = &argument.value else {
                    continue;
                };
                let pointee = byte_image_local_pointee(
                    &ir.local_alloca_pointees,
                    &defs,
                    &function.name,
                    argument_name,
                );
                sites
                    .entry((call.callee.clone(), parameter.clone()))
                    .or_default()
                    .push(pointee);
            }
        }
    }
    sites
        .into_iter()
        .filter_map(|(key, pointees)| {
            let mut pointees = pointees.into_iter();
            let first = pointees.next()??;
            pointees
                .all(|pointee| pointee.as_ref() == Some(&first))
                .then_some((key, first))
        })
        .collect()
}

/// Walk `name` back to the allocation it addresses and return that allocation's byte-array pointee.
fn byte_image_local_pointee(
    allocas: &HashMap<(String, String), LlType>,
    defs: &HashMap<&str, &crate::native::tir::TirInst>,
    func: &str,
    name: &str,
) -> Option<LlType> {
    if let Some(pointee) = allocas.get(&(func.to_string(), name.to_string())) {
        return is_i8_array_type(pointee).then(|| pointee.clone());
    }
    let instruction = defs.get(name)?;
    if let Some(gep) = instruction.gep() {
        if let LlValue::Local(base) = &gep.base.value {
            return byte_image_local_pointee(allocas, defs, func, base);
        }
    }
    if let Some((_result, base)) = instruction.identity_ptr_bitcast() {
        return byte_image_local_pointee(allocas, defs, func, base);
    }
    None
}

impl Emitter {
    /// The `(root pointer, byte offset)` pair that hands a byte-image local to `callee`'s
    /// `param_name`. `Ok(None)` means this argument is not a byte-image local, which for a
    /// parameter the callee binds as one is a structural disagreement rather than a decline.
    pub(super) fn byte_image_call_args(
        &mut self,
        callee: &str,
        param_name: &str,
        arg: &TypedValue,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Option<(Word, Word)>, String> {
        let Some(pointee) = self
            .byte_image_param_pointees
            .get(&(callee.to_string(), param_name.to_string()))
            .cloned()
        else {
            return Ok(None);
        };
        let LlValue::Local(arg_name) = &arg.value else {
            return Err(format!(
                "native emitter: helper @{callee} parameter {param_name} binds a byte-image local \
                 pointer but the call passes a non-local value"
            ));
        };
        // A bare allocation is the root itself, at cursor 0; only a derived pointer carries a
        // recorded offset.
        let raw = match self.raw_offsets.get(arg_name).cloned() {
            Some(raw) => raw,
            None if self.local_alloca_pointees.get(arg_name) == Some(&pointee) => {
                RawBufferOffset::root(arg_name.clone(), 0)
            }
            None => {
                return Err(format!(
                    "native emitter: helper @{callee} parameter {param_name} binds a byte-image \
                     local pointer but {arg_name} carries neither a byte offset nor a matching \
                     allocation"
                ))
            }
        };
        if raw.unmodelable || raw.device_addr_base.is_some() || raw.const_off < 0 {
            return Err(format!(
                "native emitter: helper @{callee} parameter {param_name} is handed a byte-image \
                 pointer that cannot be expressed as a root plus byte offset"
            ));
        }
        if self.pointer_storage.get(&raw.root).copied() != Some(StorageClass::Function) {
            return Err(format!(
                "native emitter: helper @{callee} parameter {param_name} is handed a byte-image \
                 pointer rooted at {}, which is not a function-local allocation",
                raw.root
            ));
        }
        match self.pointer_pointees.get(&raw.root) {
            Some(root_pointee) if root_pointee == &pointee => {}
            other => {
                return Err(format!(
                    "native emitter: helper @{callee} parameter {param_name} is handed \
                     {other:?}, but its call sites agree on {pointee:?}"
                ))
            }
        }
        let offset = self.materialize_byte_cursor(&raw, instructions)?;
        let root = self.value_id_in(
            &LlValue::Local(raw.root.clone()),
            &LlType::Ptr(0),
            instructions,
        )?;
        Ok(Some((root, offset)))
    }

    /// Materialize `raw.const_off + Σ(index * stride)` as an `i64` byte cursor.
    fn materialize_byte_cursor(
        &mut self,
        raw: &RawBufferOffset,
        instructions: &mut Vec<Instruction>,
    ) -> Result<Word, String> {
        if raw.const_off < 0 {
            return Err("native emitter: byte-image pointer offset is negative".to_string());
        }
        let i64_ty = self.type_id(&LlType::Int(64))?;
        let mut cursor = self.const_signed_int(64, raw.const_off)?;
        for (index, stride) in &raw.dyn_terms {
            if *stride < 0 {
                return Err("native emitter: byte-image pointer stride is negative".to_string());
            }
            let index_ty = self.resolve_type(&index.ty)?;
            let index_id = self.value_id_in(&index.value, &index.ty, instructions)?;
            let index64 = match index_ty {
                LlType::Int(64) => index_id,
                LlType::Int(_) => {
                    let widened = self.fresh();
                    instructions.push(Self::inst(
                        Op::SConvert,
                        Some(i64_ty),
                        Some(widened),
                        vec![Operand::IdRef(index_id)],
                    ));
                    widened
                }
                other => {
                    return Err(format!(
                        "native emitter: byte-image pointer index has non-integer type {other:?}"
                    ))
                }
            };
            let term = if *stride == 1 {
                index64
            } else {
                let stride_id = self.const_signed_int(64, *stride)?;
                let scaled = self.fresh();
                instructions.push(Self::inst(
                    Op::IMul,
                    Some(i64_ty),
                    Some(scaled),
                    vec![Operand::IdRef(index64), Operand::IdRef(stride_id)],
                ));
                scaled
            };
            let sum = self.fresh();
            instructions.push(Self::inst(
                Op::IAdd,
                Some(i64_ty),
                Some(sum),
                vec![Operand::IdRef(cursor), Operand::IdRef(term)],
            ));
            cursor = sum;
        }
        Ok(cursor)
    }
}
