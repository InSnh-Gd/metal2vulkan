//! SPIR-V `SPV_KHR_ray_query` lowering pass.
//!
//! Lowers internal `@__m2v.rq.*` function calls (emitted by `native::ray_query_air` and
//! `linked_functions::specialize_runtime_intersection_function_tables`) directly into
//! hardware `OpRayQuery*KHR` SPIR-V instructions and cleans up their temporary declarations.

use super::*;
use std::collections::{BTreeMap, HashMap};

fn find_or_add_type(ctx: &mut Ctx, op: Op, operands: Vec<Operand>) -> Word {
    for inst in ctx
        .module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
    {
        if inst.class.opcode == op && inst.operands == operands {
            if let Some(id) = inst.result_id {
                return id;
            }
        }
    }
    let id = ctx.module.fresh_id();
    ctx.new_globals.push(type_inst(op, id, operands));
    id
}

pub(in crate::passes) fn ty_acceleration_structure(ctx: &mut Ctx) -> Word {
    find_or_add_type(ctx, Op::TypeAccelerationStructureKHR, vec![])
}

fn ty_ray_query(ctx: &mut Ctx) -> Word {
    find_or_add_type(ctx, Op::TypeRayQueryKHR, vec![])
}

fn ty_mat4x3(ctx: &mut Ctx) -> Word {
    let v3f = ctx.ty_vecf(3);
    find_or_add_type(
        ctx,
        Op::TypeMatrix,
        vec![Operand::IdRef(v3f), Operand::LiteralBit32(4)],
    )
}

fn ty_u64(ctx: &mut Ctx) -> Word {
    find_or_add_type(
        ctx,
        Op::TypeInt,
        vec![Operand::LiteralBit32(64), Operand::LiteralBit32(0)],
    )
}

fn is_prim_table_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "__m2v.rq.prim_table_bda" | "__m2v.rq.prim_table_mask" | "__m2v.rq.slot_as_bda"
    )
}

/// Lazily emit the read-only `[33 x u64]` StorageBuffer at `(descriptor_layout.set, 676)` for
/// RT `primitiveDataBuffer` table lookup:
/// - `words64[0]`: `global_table_bda` (u64)
/// - `words64[1]`: `table_mask` (u64, low 32 bits = `capacity - 1`)
/// - `words64[2 + slot]` (`slot` 0..30): `slot_as_bda[slot]` (u64)
fn ensure_rt_prim_data_table_var(
    ctx: &mut Ctx,
    cache: &mut Option<(Word, Word, Word)>,
) -> (Word, Word, Word) {
    if let Some(cached) = *cache {
        return cached;
    }
    ctx.add_capability(spirv::Capability::Int64);
    let u64_ty = ty_u64(ctx);
    let len_33 = ctx.const_uint(33);
    let arr_ty = ctx.module.fresh_id();
    ctx.new_globals.push(type_inst(
        Op::TypeArray,
        arr_ty,
        vec![Operand::IdRef(u64_ty), Operand::IdRef(len_33)],
    ));
    ctx.module.annotations.push(Instruction::new(
        Op::Decorate,
        None,
        None,
        vec![
            Operand::IdRef(arr_ty),
            Operand::Decoration(Decoration::ArrayStride),
            Operand::LiteralBit32(8),
        ],
    ));
    let struct_ty = ctx.module.fresh_id();
    ctx.new_globals
        .push(type_inst(Op::TypeStruct, struct_ty, vec![Operand::IdRef(arr_ty)]));
    ctx.module.annotations.push(Instruction::new(
        Op::Decorate,
        None,
        None,
        vec![
            Operand::IdRef(struct_ty),
            Operand::Decoration(Decoration::Block),
        ],
    ));
    ctx.module.annotations.push(Instruction::new(
        Op::MemberDecorate,
        None,
        None,
        vec![
            Operand::IdRef(struct_ty),
            Operand::LiteralBit32(0),
            Operand::Decoration(Decoration::Offset),
            Operand::LiteralBit32(0),
        ],
    ));
    let ptr_struct_ty = ctx.ty_ptr(StorageClass::StorageBuffer, struct_ty);
    let var = ctx.module.fresh_id();
    ctx.new_globals.push(Instruction::new(
        Op::Variable,
        Some(ptr_struct_ty),
        Some(var),
        vec![Operand::StorageClass(StorageClass::StorageBuffer)],
    ));
    decorate_binding(
        &mut ctx.module,
        var,
        ctx.descriptor_layout.set,
        crate::reflect::RT_PRIM_DATA_BINDING,
    );
    ctx.module.annotations.push(Instruction::new(
        Op::Decorate,
        None,
        None,
        vec![
            Operand::IdRef(var),
            Operand::Decoration(Decoration::NonWritable),
        ],
    ));
    ctx.interface_buffer_var(var);
    let ptr_u64_ty = ctx.ty_ptr(StorageClass::StorageBuffer, u64_ty);
    let entry = (var, ptr_u64_ty, u64_ty);
    *cache = Some(entry);
    entry
}

fn const_u32_from_defs(defs: &HashMap<Word, Instruction>, id: Word) -> Option<u32> {
    let inst = defs.get(&id)?;
    match inst.class.opcode {
        Op::Constant => match inst.operands.first() {
            Some(Operand::LiteralBit32(v)) => Some(*v),
            _ => None,
        },
        Op::ConstantNull => Some(0),
        _ => None,
    }
}

fn ensure_uint(
    ctx: &mut Ctx,
    defs: &HashMap<Word, Instruction>,
    val_tys: &HashMap<Word, Word>,
    val: Word,
    out: &mut Vec<Instruction>,
) -> Word {
    let uint_ty = ctx.ty_uint();
    let Some(&vty) = val_tys.get(&val) else {
        return val;
    };
    if vty == uint_ty {
        return val;
    }
    if let Some(def) = defs.get(&vty) {
        if def.class.opcode == Op::TypeInt
            && def.operands.first() == Some(&Operand::LiteralBit32(32))
        {
            let cast = ctx.module.fresh_id();
            out.push(Instruction::new(
                Op::Bitcast,
                Some(uint_ty),
                Some(cast),
                vec![Operand::IdRef(val)],
            ));
            return cast;
        }
    }
    val
}

fn ensure_accel_value(
    ctx: &mut Ctx,
    defs: &HashMap<Word, Instruction>,
    val_tys: &HashMap<Word, Word>,
    val: Word,
    out: &mut Vec<Instruction>,
) -> Result<Word, String> {
    let accel_ty = ty_acceleration_structure(ctx);
    let Some(&vty) = val_tys.get(&val) else {
        return Ok(val);
    };
    if vty == accel_ty {
        return Ok(val);
    }
    let Some(ty_def) = defs.get(&vty) else {
        return Err(format!(
            "ray_query: acceleration structure operand {val} has unknown type {vty}"
        ));
    };
    match ty_def.class.opcode {
        Op::TypeAccelerationStructureKHR => Ok(val),
        Op::TypeInt if ty_def.operands.first() == Some(&Operand::LiteralBit32(64)) => {
            let u64_ty = ty_u64(ctx);
            let src = if vty == u64_ty {
                val
            } else {
                let cast = ctx.module.fresh_id();
                out.push(Instruction::new(
                    Op::Bitcast,
                    Some(u64_ty),
                    Some(cast),
                    vec![Operand::IdRef(val)],
                ));
                cast
            };
            let accel = ctx.module.fresh_id();
            out.push(Instruction::new(
                Op::ConvertUToAccelerationStructureKHR,
                Some(accel_ty),
                Some(accel),
                vec![Operand::IdRef(src)],
            ));
            Ok(accel)
        }
        Op::TypeVector if ty_def.operands.get(1) == Some(&Operand::LiteralBit32(2)) => {
            let accel = ctx.module.fresh_id();
            out.push(Instruction::new(
                Op::ConvertUToAccelerationStructureKHR,
                Some(accel_ty),
                Some(accel),
                vec![Operand::IdRef(val)],
            ));
            Ok(accel)
        }
        Op::TypePointer
            if ty_def.operands.first()
                == Some(&Operand::StorageClass(StorageClass::PhysicalStorageBuffer)) =>
        {
            let u64_ty = ty_u64(ctx);
            let addr = ctx.module.fresh_id();
            out.push(Instruction::new(
                Op::ConvertPtrToU,
                Some(u64_ty),
                Some(addr),
                vec![Operand::IdRef(val)],
            ));
            let accel = ctx.module.fresh_id();
            out.push(Instruction::new(
                Op::ConvertUToAccelerationStructureKHR,
                Some(accel_ty),
                Some(accel),
                vec![Operand::IdRef(addr)],
            ));
            Ok(accel)
        }
        Op::TypePointer => {
            // If an AS variable pointer was passed directly instead of a loaded AS value, load it.
            if let Some(Operand::IdRef(pointee)) = ty_def.operands.get(1) {
                if defs
                    .get(pointee)
                    .is_some_and(|d| d.class.opcode == Op::TypeAccelerationStructureKHR)
                {
                    let loaded = ctx.module.fresh_id();
                    out.push(Instruction::new(
                        Op::Load,
                        Some(accel_ty),
                        Some(loaded),
                        vec![Operand::IdRef(val)],
                    ));
                    return Ok(loaded);
                }
            }
            Err(format!(
                "ray_query: cannot convert pointer operand {val} (type {vty}) to AccelerationStructureKHR"
            ))
        }
        other => Err(format!(
            "ray_query: unsupported acceleration structure operand {val} of opcode {other:?}"
        )),
    }
}

/// Lower all `@__m2v.rq.*` function calls in `entry_idx` to `OpRayQuery*KHR` instructions.
pub(in crate::passes) fn lower_ray_query_calls(
    ctx: &mut Ctx,
    entry_idx: usize,
) -> Result<(), String> {
    let mut rq_fn_names: HashMap<Word, String> = HashMap::new();
    for inst in &ctx.module.debug_names {
        if inst.class.opcode != Op::Name {
            continue;
        }
        if let [Operand::IdRef(id), Operand::LiteralString(name)] = inst.operands.as_slice() {
            if name.starts_with("__m2v.rq.") {
                rq_fn_names.insert(*id, name.clone());
            }
        }
    }
    if rq_fn_names.is_empty() {
        return Ok(());
    }

    // Collect definitions (types + constants) and value types in the entry function.
    let mut defs: HashMap<Word, Instruction> = HashMap::new();
    for inst in ctx
        .module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
    {
        if let Some(id) = inst.result_id {
            defs.insert(id, inst.clone());
        }
    }
    let mut val_tys: HashMap<Word, Word> = HashMap::new();
    for inst in ctx
        .module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
    {
        if let (Some(id), Some(ty)) = (inst.result_id, inst.result_type) {
            val_tys.insert(id, ty);
        }
    }
    for param in &ctx.module.functions[entry_idx].parameters {
        if let (Some(id), Some(ty)) = (param.result_id, param.result_type) {
            val_tys.insert(id, ty);
        }
    }
    for blk in &ctx.module.functions[entry_idx].blocks {
        for inst in &blk.instructions {
            if let (Some(id), Some(ty)) = (inst.result_id, inst.result_type) {
                val_tys.insert(id, ty);
            }
        }
    }

    // Scan entry blocks to discover all unique ray-query slot IDs referenced.
    let mut slots: BTreeMap<u32, Word> = BTreeMap::new();
    let mut has_any_call = false;
    for blk in &ctx.module.functions[entry_idx].blocks {
        for inst in &blk.instructions {
            if inst.class.opcode != Op::FunctionCall {
                continue;
            }
            let Some(Operand::IdRef(callee)) = inst.operands.first() else {
                continue;
            };
            let Some(name) = rq_fn_names.get(callee) else {
                continue;
            };
            has_any_call = true;
            if is_prim_table_intrinsic(name) {
                continue;
            }
            let slot = inst
                .operands
                .get(1)
                .and_then(|op| match op {
                    Operand::IdRef(id) => const_u32_from_defs(&defs, *id),
                    _ => None,
                })
                .unwrap_or(0);
            slots.entry(slot).or_insert(0);
        }
    }
    if !has_any_call {
        return Ok(());
    }

    // Allocate one Function-storage OpTypeRayQueryKHR OpVariable per unique slot.
    if !slots.is_empty() {
        let rq_ty = ty_ray_query(ctx);
        let rq_ptr_ty = ctx.ty_ptr(StorageClass::Function, rq_ty);
        let mut rq_vars = Vec::with_capacity(slots.len());
        for (_, var_id) in slots.iter_mut() {
            let id = ctx.module.fresh_id();
            *var_id = id;
            rq_vars.push(Instruction::new(
                Op::Variable,
                Some(rq_ptr_ty),
                Some(id),
                vec![Operand::StorageClass(StorageClass::Function)],
            ));
        }
        // Insert all OpVariable instructions at the very start of block 0.
        if let Some(entry_blk) = ctx.module.functions[entry_idx].blocks.first_mut() {
            for (i, var_inst) in rq_vars.into_iter().enumerate() {
                entry_blk.instructions.insert(i, var_inst);
            }
        }
    }

    // Rewrite every `@__m2v.rq.*` OpFunctionCall across all blocks.
    let uint_ty = ctx.ty_uint();
    let bool_ty = ctx.ty_bool();
    let f32_ty = ctx.ty_float();
    let v2f_ty = ctx.ty_vecf(2);
    let v3f_ty = ctx.ty_vecf(3);
    let mat4x3_ty = ty_mat4x3(ctx);
    let mut prim_table_var: Option<(Word, Word, Word)> = None;

    let block_count = ctx.module.functions[entry_idx].blocks.len();
    for bi in 0..block_count {
        let old_insts =
            std::mem::take(&mut ctx.module.functions[entry_idx].blocks[bi].instructions);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for inst in old_insts {
            if inst.class.opcode != Op::FunctionCall {
                new_insts.push(inst);
                continue;
            }
            let Some(&Operand::IdRef(callee)) = inst.operands.first() else {
                new_insts.push(inst);
                continue;
            };
            let Some(name) = rq_fn_names.get(&callee).cloned() else {
                new_insts.push(inst);
                continue;
            };
            let args: Vec<Word> = inst
                .operands
                .iter()
                .skip(1)
                .filter_map(|op| match op {
                    Operand::IdRef(id) => Some(*id),
                    _ => None,
                })
                .collect();
            let res = inst.result_id;
            let rty = inst.result_type;

            if is_prim_table_intrinsic(&name) {
                let (table_var, ptr_u64_ty, u64_ty) =
                    ensure_rt_prim_data_table_var(ctx, &mut prim_table_var);
                let zero = ctx.const_uint(0);
                match name.as_str() {
                    "__m2v.rq.prim_table_bda" => {
                        let ptr = ctx.module.fresh_id();
                        new_insts.push(Instruction::new(
                            Op::AccessChain,
                            Some(ptr_u64_ty),
                            Some(ptr),
                            vec![
                                Operand::IdRef(table_var),
                                Operand::IdRef(zero),
                                Operand::IdRef(zero),
                            ],
                        ));
                        let target_ty = rty.unwrap_or(u64_ty);
                        if target_ty == u64_ty {
                            new_insts.push(Instruction::new(
                                Op::Load,
                                Some(u64_ty),
                                res,
                                vec![Operand::IdRef(ptr)],
                            ));
                        } else {
                            let raw = ctx.module.fresh_id();
                            new_insts.push(Instruction::new(
                                Op::Load,
                                Some(u64_ty),
                                Some(raw),
                                vec![Operand::IdRef(ptr)],
                            ));
                            new_insts.push(Instruction::new(
                                Op::Bitcast,
                                Some(target_ty),
                                res,
                                vec![Operand::IdRef(raw)],
                            ));
                        }
                    }
                    "__m2v.rq.prim_table_mask" => {
                        let one = ctx.const_uint(1);
                        let ptr = ctx.module.fresh_id();
                        new_insts.push(Instruction::new(
                            Op::AccessChain,
                            Some(ptr_u64_ty),
                            Some(ptr),
                            vec![
                                Operand::IdRef(table_var),
                                Operand::IdRef(zero),
                                Operand::IdRef(one),
                            ],
                        ));
                        let raw64 = ctx.module.fresh_id();
                        new_insts.push(Instruction::new(
                            Op::Load,
                            Some(u64_ty),
                            Some(raw64),
                            vec![Operand::IdRef(ptr)],
                        ));
                        let target_ty = rty.unwrap_or(uint_ty);
                        if target_ty == uint_ty {
                            new_insts.push(Instruction::new(
                                Op::UConvert,
                                Some(uint_ty),
                                res,
                                vec![Operand::IdRef(raw64)],
                            ));
                        } else {
                            let mask32 = ctx.module.fresh_id();
                            new_insts.push(Instruction::new(
                                Op::UConvert,
                                Some(uint_ty),
                                Some(mask32),
                                vec![Operand::IdRef(raw64)],
                            ));
                            new_insts.push(Instruction::new(
                                Op::Bitcast,
                                Some(target_ty),
                                res,
                                vec![Operand::IdRef(mask32)],
                            ));
                        }
                    }
                    "__m2v.rq.slot_as_bda" => {
                        if args.is_empty() {
                            return Err(format!("{name} expects 1 operand"));
                        }
                        let idx_word = if let Some(slot_idx) = const_u32_from_defs(&defs, args[0]) {
                            ctx.const_uint(2 + slot_idx.min(30))
                        } else {
                            let slot_u = ensure_uint(ctx, &defs, &val_tys, args[0], &mut new_insts);
                            let max_slot = ctx.const_uint(30);
                            let in_range = ctx.module.fresh_id();
                            new_insts.push(Instruction::new(
                                Op::ULessThanEqual,
                                Some(bool_ty),
                                Some(in_range),
                                vec![Operand::IdRef(slot_u), Operand::IdRef(max_slot)],
                            ));
                            let clamped = ctx.module.fresh_id();
                            new_insts.push(Instruction::new(
                                Op::Select,
                                Some(uint_ty),
                                Some(clamped),
                                vec![
                                    Operand::IdRef(in_range),
                                    Operand::IdRef(slot_u),
                                    Operand::IdRef(max_slot),
                                ],
                            ));
                            let two = ctx.const_uint(2);
                            let idx = ctx.module.fresh_id();
                            new_insts.push(Instruction::new(
                                Op::IAdd,
                                Some(uint_ty),
                                Some(idx),
                                vec![Operand::IdRef(clamped), Operand::IdRef(two)],
                            ));
                            idx
                        };
                        let ptr = ctx.module.fresh_id();
                        new_insts.push(Instruction::new(
                            Op::AccessChain,
                            Some(ptr_u64_ty),
                            Some(ptr),
                            vec![
                                Operand::IdRef(table_var),
                                Operand::IdRef(zero),
                                Operand::IdRef(idx_word),
                            ],
                        ));
                        let target_ty = rty.unwrap_or(u64_ty);
                        if target_ty == u64_ty {
                            new_insts.push(Instruction::new(
                                Op::Load,
                                Some(u64_ty),
                                res,
                                vec![Operand::IdRef(ptr)],
                            ));
                        } else {
                            let raw = ctx.module.fresh_id();
                            new_insts.push(Instruction::new(
                                Op::Load,
                                Some(u64_ty),
                                Some(raw),
                                vec![Operand::IdRef(ptr)],
                            ));
                            new_insts.push(Instruction::new(
                                Op::Bitcast,
                                Some(target_ty),
                                res,
                                vec![Operand::IdRef(raw)],
                            ));
                        }
                    }
                    _ => unreachable!(),
                }
                continue;
            }

            let slot = args
                .first()
                .and_then(|&id| const_u32_from_defs(&defs, id))
                .unwrap_or(0);
            let rq_var = *slots
                .get(&slot)
                .ok_or_else(|| format!("ray_query: missing allocated slot {slot}"))?;

            match name.as_str() {
                "__m2v.rq.init" | "__m2v.rq.init.bda" => {
                    if args.len() < 8 {
                        return Err(format!("{name} expects 8 operands, got {}", args.len()));
                    }
                    let accel = ensure_accel_value(ctx, &defs, &val_tys, args[1], &mut new_insts)?;
                    let flags = ensure_uint(ctx, &defs, &val_tys, args[2], &mut new_insts);
                    let mask = ensure_uint(ctx, &defs, &val_tys, args[3], &mut new_insts);
                    new_insts.push(Instruction::new(
                        Op::RayQueryInitializeKHR,
                        None,
                        None,
                        vec![
                            Operand::IdRef(rq_var),
                            Operand::IdRef(accel),
                            Operand::IdRef(flags),
                            Operand::IdRef(mask),
                            Operand::IdRef(args[4]), // origin (v3f)
                            Operand::IdRef(args[5]), // tmin (f32)
                            Operand::IdRef(args[6]), // direction (v3f)
                            Operand::IdRef(args[7]), // tmax (f32)
                        ],
                    ));
                }
                "__m2v.rq.proceed" => {
                    new_insts.push(Instruction::new(
                        Op::RayQueryProceedKHR,
                        Some(rty.unwrap_or(bool_ty)),
                        res,
                        vec![Operand::IdRef(rq_var)],
                    ));
                }
                "__m2v.rq.terminate" => {
                    new_insts.push(Instruction::new(
                        Op::RayQueryTerminateKHR,
                        None,
                        None,
                        vec![Operand::IdRef(rq_var)],
                    ));
                }
                "__m2v.rq.confirm" => {
                    new_insts.push(Instruction::new(
                        Op::RayQueryConfirmIntersectionKHR,
                        None,
                        None,
                        vec![Operand::IdRef(rq_var)],
                    ));
                }
                "__m2v.rq.generate" => {
                    if args.len() < 2 {
                        return Err(format!("{name} expects 2 operands"));
                    }
                    new_insts.push(Instruction::new(
                        Op::RayQueryGenerateIntersectionKHR,
                        None,
                        None,
                        vec![Operand::IdRef(rq_var), Operand::IdRef(args[1])],
                    ));
                }
                "__m2v.rq.get_tmin" => {
                    new_insts.push(Instruction::new(
                        Op::RayQueryGetRayTMinKHR,
                        Some(rty.unwrap_or(f32_ty)),
                        res,
                        vec![Operand::IdRef(rq_var)],
                    ));
                }
                "__m2v.rq.get_world_ray_origin" => {
                    new_insts.push(Instruction::new(
                        Op::RayQueryGetWorldRayOriginKHR,
                        Some(rty.unwrap_or(v3f_ty)),
                        res,
                        vec![Operand::IdRef(rq_var)],
                    ));
                }
                "__m2v.rq.get_world_ray_direction" => {
                    new_insts.push(Instruction::new(
                        Op::RayQueryGetWorldRayDirectionKHR,
                        Some(rty.unwrap_or(v3f_ty)),
                        res,
                        vec![Operand::IdRef(rq_var)],
                    ));
                }
                "__m2v.rq.get_candidate_aabb_opaque" => {
                    new_insts.push(Instruction::new(
                        Op::RayQueryGetIntersectionCandidateAABBOpaqueKHR,
                        Some(rty.unwrap_or(bool_ty)),
                        res,
                        vec![Operand::IdRef(rq_var)],
                    ));
                }
                "__m2v.rq.get_type"
                | "__m2v.rq.get_primitive_index"
                | "__m2v.rq.get_geometry_index"
                | "__m2v.rq.get_instance_id"
                | "__m2v.rq.get_instance_custom_index"
                | "__m2v.rq.get_sbt_offset" => {
                    if args.len() < 2 {
                        return Err(format!("{name} expects 2 operands"));
                    }
                    let op = match name.as_str() {
                        "__m2v.rq.get_type" => Op::RayQueryGetIntersectionTypeKHR,
                        "__m2v.rq.get_primitive_index" => {
                            Op::RayQueryGetIntersectionPrimitiveIndexKHR
                        }
                        "__m2v.rq.get_geometry_index" => {
                            Op::RayQueryGetIntersectionGeometryIndexKHR
                        }
                        "__m2v.rq.get_instance_id" => Op::RayQueryGetIntersectionInstanceIdKHR,
                        "__m2v.rq.get_instance_custom_index" => {
                            Op::RayQueryGetIntersectionInstanceCustomIndexKHR
                        }
                        "__m2v.rq.get_sbt_offset" => {
                            Op::RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR
                        }
                        _ => unreachable!(),
                    };
                    let isect_val = const_u32_from_defs(&defs, args[1]).unwrap_or(1);
                    let isect_const = ctx.const_uint(isect_val);
                    let target_ty = rty.unwrap_or(uint_ty);
                    if target_ty == uint_ty {
                        new_insts.push(Instruction::new(
                            op,
                            Some(uint_ty),
                            res,
                            vec![Operand::IdRef(rq_var), Operand::IdRef(isect_const)],
                        ));
                    } else {
                        let raw = ctx.module.fresh_id();
                        new_insts.push(Instruction::new(
                            op,
                            Some(uint_ty),
                            Some(raw),
                            vec![Operand::IdRef(rq_var), Operand::IdRef(isect_const)],
                        ));
                        new_insts.push(Instruction::new(
                            Op::Bitcast,
                            Some(target_ty),
                            res,
                            vec![Operand::IdRef(raw)],
                        ));
                    }
                }
                "__m2v.rq.get_t" => {
                    if args.len() < 2 {
                        return Err(format!("{name} expects 2 operands"));
                    }
                    let isect_val = const_u32_from_defs(&defs, args[1]).unwrap_or(1);
                    let isect_const = ctx.const_uint(isect_val);
                    new_insts.push(Instruction::new(
                        Op::RayQueryGetIntersectionTKHR,
                        Some(rty.unwrap_or(f32_ty)),
                        res,
                        vec![Operand::IdRef(rq_var), Operand::IdRef(isect_const)],
                    ));
                }
                "__m2v.rq.get_barycentrics" => {
                    if args.len() < 2 {
                        return Err(format!("{name} expects 2 operands"));
                    }
                    let isect_val = const_u32_from_defs(&defs, args[1]).unwrap_or(1);
                    let isect_const = ctx.const_uint(isect_val);
                    new_insts.push(Instruction::new(
                        Op::RayQueryGetIntersectionBarycentricsKHR,
                        Some(rty.unwrap_or(v2f_ty)),
                        res,
                        vec![Operand::IdRef(rq_var), Operand::IdRef(isect_const)],
                    ));
                }
                "__m2v.rq.get_front_face" => {
                    if args.len() < 2 {
                        return Err(format!("{name} expects 2 operands"));
                    }
                    let isect_val = const_u32_from_defs(&defs, args[1]).unwrap_or(1);
                    let isect_const = ctx.const_uint(isect_val);
                    new_insts.push(Instruction::new(
                        Op::RayQueryGetIntersectionFrontFaceKHR,
                        Some(rty.unwrap_or(bool_ty)),
                        res,
                        vec![Operand::IdRef(rq_var), Operand::IdRef(isect_const)],
                    ));
                }
                "__m2v.rq.get_object_ray_origin" => {
                    if args.len() < 2 {
                        return Err(format!("{name} expects 2 operands"));
                    }
                    let isect_val = const_u32_from_defs(&defs, args[1]).unwrap_or(0);
                    let isect_const = ctx.const_uint(isect_val);
                    new_insts.push(Instruction::new(
                        Op::RayQueryGetIntersectionObjectRayOriginKHR,
                        Some(rty.unwrap_or(v3f_ty)),
                        res,
                        vec![Operand::IdRef(rq_var), Operand::IdRef(isect_const)],
                    ));
                }
                "__m2v.rq.get_object_ray_direction" => {
                    if args.len() < 2 {
                        return Err(format!("{name} expects 2 operands"));
                    }
                    let isect_val = const_u32_from_defs(&defs, args[1]).unwrap_or(0);
                    let isect_const = ctx.const_uint(isect_val);
                    new_insts.push(Instruction::new(
                        Op::RayQueryGetIntersectionObjectRayDirectionKHR,
                        Some(rty.unwrap_or(v3f_ty)),
                        res,
                        vec![Operand::IdRef(rq_var), Operand::IdRef(isect_const)],
                    ));
                }
                "__m2v.rq.get_object_to_world_col" | "__m2v.rq.get_world_to_object_col" => {
                    if args.len() < 3 {
                        return Err(format!("{name} expects 3 operands"));
                    }
                    let isect_val = const_u32_from_defs(&defs, args[1]).unwrap_or(1);
                    let isect_const = ctx.const_uint(isect_val);
                    let col = const_u32_from_defs(&defs, args[2]).unwrap_or(0).min(3);
                    let op = if name == "__m2v.rq.get_object_to_world_col" {
                        Op::RayQueryGetIntersectionObjectToWorldKHR
                    } else {
                        Op::RayQueryGetIntersectionWorldToObjectKHR
                    };
                    let mat_id = ctx.module.fresh_id();
                    new_insts.push(Instruction::new(
                        op,
                        Some(mat4x3_ty),
                        Some(mat_id),
                        vec![Operand::IdRef(rq_var), Operand::IdRef(isect_const)],
                    ));
                    new_insts.push(Instruction::new(
                        Op::CompositeExtract,
                        Some(rty.unwrap_or(v3f_ty)),
                        res,
                        vec![Operand::IdRef(mat_id), Operand::LiteralBit32(col)],
                    ));
                }
                other => {
                    return Err(format!("ray_query: unknown internal intrinsic {other}"));
                }
            }
        }
        ctx.module.functions[entry_idx].blocks[bi].instructions = new_insts;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::linked_functions::{
        IntersectionFunctionKind, LinkedFunctionLinkage, LinkedIntersectionFunction,
    };
    use crate::passes::{Stage, TransformOptions};
    use crate::reflect::{
        AccelerationStructureBindingMode, AccelerationStructureKind, ResourceKind,
    };
    use crate::spirv_module::load_bytes;
    use crate::spirv_operand::Operand;
    use spirv::{Capability, Op};
    use std::path::Path;

    fn translate_rq(
        ll: &str,
        stage: Stage,
    ) -> (crate::spirv_module::Module, crate::reflect::ShaderReflection) {
        let opts = TransformOptions::default().with_hardware_ray_query();
        let (bytes, refl) = crate::translate_sanitized_native_reflected_unvalidated(
            ll,
            stage,
            Path::new(""),
            opts,
            None,
        )
        .expect("translate ray query shader");
        let module = load_bytes(&bytes).expect("parse SPIR-V");
        (module, refl)
    }

    fn has_op(m: &crate::spirv_module::Module, op: Op) -> bool {
        m.all_inst_iter().any(|i| i.class.opcode == op)
    }

    fn has_cap(m: &crate::spirv_module::Module, cap: Capability) -> bool {
        m.capabilities
            .iter()
            .any(|i| i.operands.first() == Some(&Operand::Capability(cap)))
    }

    fn has_ext(m: &crate::spirv_module::Module, ext: &str) -> bool {
        m.extensions
            .iter()
            .any(|i| i.operands.first() == Some(&Operand::LiteralString(ext.to_string())))
    }

    #[test]
    fn compute_descriptor_as_instancing_triangle_and_world_space_data() {
        let ll = r#"
define void @rt_compute(ptr addrspace(1) %as, ptr addrspace(1) %out, i32 %tid) {
entry:
  %accept_any = icmp ne i32 %tid, 0
  %hit = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.intersect.instancing.triangle_data.world_space_data(<3 x float> <float 0.0, float 0.0, float -2.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.001, float 100.0, ptr addrspace(1) %as, i32 255, ptr addrspace(1) null, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, i1 %accept_any, i1 false)
  %t = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %hit, 1
  %bary = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %hit, 7
  %o2w3 = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } %hit, 16
  %bx = extractelement <2 x float> %bary, i32 0
  %tx = extractelement <3 x float> %o2w3, i32 0
  %s0 = fadd float %t, %bx
  %s1 = fadd float %s0, %tx
  %dst = getelementptr inbounds float, ptr addrspace(1) %out, i32 %tid
  store float %s1, ptr addrspace(1) %dst, align 4
  ret void
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.intersect.instancing.triangle_data.world_space_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
!air.kernel = !{!0}
!0 = !{ptr @rt_compute, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<instancing>"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.thread_index_in_threadgroup"}
"#;
        let (m, refl) = translate_rq(ll, Stage::Kernel);
        assert!(has_cap(&m, Capability::RayQueryKHR));
        assert!(has_ext(&m, "SPV_KHR_ray_query"));
        assert!(has_op(&m, Op::TypeAccelerationStructureKHR));
        assert!(has_op(&m, Op::TypeRayQueryKHR));
        assert!(has_op(&m, Op::RayQueryInitializeKHR));
        assert!(has_op(&m, Op::RayQueryProceedKHR));
        assert!(has_op(&m, Op::RayQueryConfirmIntersectionKHR));
        assert!(has_op(&m, Op::RayQueryTerminateKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionTypeKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionTKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionBarycentricsKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionFrontFaceKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionInstanceIdKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionInstanceCustomIndexKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionPrimitiveIndexKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionGeometryIndexKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionObjectToWorldKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionWorldToObjectKHR));

        assert!(refl
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::AccelerationStructure && b.metal_index == 0));
        assert_eq!(refl.acceleration_structures.len(), 1);
        assert_eq!(
            refl.acceleration_structures[0].kind,
            AccelerationStructureKind::Instance
        );
        assert_eq!(
            refl.acceleration_structures[0].binding_mode,
            AccelerationStructureBindingMode::Descriptor
        );
    }

    #[test]
    fn argument_buffer_bda_acceleration_structure_emits_convert_u_to_as() {
        let ll = r#"
%struct.SceneArgs = type { ptr addrspace(1) }

define void @rt_bda(ptr addrspace(1) %args, ptr addrspace(1) %out, i32 %tid) {
entry:
  %as_ptr = getelementptr inbounds %struct.SceneArgs, ptr addrspace(1) %args, i32 0, i32 0
  %as = load ptr addrspace(1), ptr addrspace(1) %as_ptr, align 8
  %hit = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0, float 50.0, ptr addrspace(1) %as, i32 255, ptr addrspace(1) null, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, i1 false, i1 false)
  %kind = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } %hit, 0
  %dst = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %tid
  store i32 %kind, ptr addrspace(1) %dst, align 4
  ret void
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
!air.kernel = !{!0}
!0 = !{ptr @rt_bda, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.indirect_buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.struct_type_info", !6}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint"}
!5 = !{i32 2, !"air.thread_index_in_threadgroup"}
!6 = !{i32 0, i32 8, i32 0, !"acceleration_structure<instancing>", !"tlas", !"air.indirect_argument", !7}
!7 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<instancing>"}
"#;
        let (m, refl) = translate_rq(ll, Stage::Kernel);
        assert!(has_cap(&m, Capability::RayQueryKHR));
        assert!(has_op(&m, Op::ConvertUToAccelerationStructureKHR));
        assert!(has_op(&m, Op::RayQueryInitializeKHR));
        assert_eq!(refl.acceleration_structures.len(), 1);
        let as_info = &refl.acceleration_structures[0];
        assert_eq!(as_info.kind, AccelerationStructureKind::Instance);
        assert_eq!(
            as_info.binding_mode,
            AccelerationStructureBindingMode::BufferDeviceAddress
        );
        assert_eq!(as_info.argument_buffer_index, Some(0));
        assert_eq!(as_info.byte_offset, Some(0));
        assert_eq!(as_info.bda_abi.as_deref(), Some("u64_device_address"));
    }

    #[test]
    fn runtime_ift_bbox_and_triangle_anyhit_in_compute_and_fragment() {
        let bbox_fn = r#"
define { i1, float } @sphere_intersect(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) {
entry:
  %oz = extractelement <3 x float> %origin, i32 2
  %t = fsub float 5.0, %oz
  %ok0 = fcmp oge float %t, %tmin
  %ok1 = fcmp ole float %t, %tmax
  %ok = and i1 %ok0, %ok1
  %r0 = insertvalue { i1, float } poison, i1 %ok, 0
  %r1 = insertvalue { i1, float } %r0, float %t, 1
  ret { i1, float } %r1
}
"#;
        let anyhit_fn = r#"
define i1 @alpha_anyhit(<3 x float> %origin, <3 x float> %dir, float %tmin, float %t_cand, <2 x float> %bary, i1 %front) {
entry:
  %u = extractelement <2 x float> %bary, i32 0
  %keep = fcmp ogt float %u, 2.500000e-01
  ret i1 %keep
}
"#;
        let frag_entry = r#"
define <4 x float> @rt_frag(<4 x float> %uv, ptr addrspace(1) %as, ptr addrspace(1) %ift) {
entry:
  %u = extractelement <4 x float> %uv, i32 0
  %v = extractelement <4 x float> %uv, i32 1
  %o0 = insertelement <3 x float> zeroinitializer, float %u, i32 0
  %org = insertelement <3 x float> %o0, float %v, i32 1
  %hit = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.intersection_function_buffer.instancing.triangle_data(<3 x float> %org, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.01, float 100.0, ptr addrspace(1) %as, i32 255, ptr addrspace(1) %ift, i64 4, i64 8, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, i1 false, i1 false, i32 0, i32 0)
  %kind = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } %hit, 0
  %dist = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } %hit, 1
  %kf = sitofp i32 %kind to float
  %c0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %kf, i32 0
  %c1 = insertelement <4 x float> %c0, float %dist, i32 1
  ret <4 x float> %c1
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.intersection_function_buffer.instancing.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), i64, i64, ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1, i32, i32)
!air.fragment = !{!0}
!0 = !{ptr @rt_frag, !1, !2}
!1 = !{!6}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.fragment_input", !"air.location_index", i32 0, !"air.arg_type_name", !"float4"}
!4 = !{i32 1, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read"}
!5 = !{i32 2, !"air.intersection_function_table", !"air.location_index", i32 1, i32 1, !"air.read"}
!6 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
"#;
        let linkage = LinkedFunctionLinkage {
            runtime_intersection_functions: vec![
                LinkedIntersectionFunction {
                    symbol: "sphere_intersect".to_string(),
                    kind: IntersectionFunctionKind::BoundingBox,
                    module_ll: bbox_fn.to_string(),
                },
                LinkedIntersectionFunction {
                    symbol: "alpha_anyhit".to_string(),
                    kind: IntersectionFunctionKind::TriangleAnyHit,
                    module_ll: anyhit_fn.to_string(),
                },
            ],
            runtime_intersection_tables: true,
            ..Default::default()
        };
        let (linked_ll, vft_info, ift_info) =
            crate::specialize_linked_module_with_tables(frag_entry, Stage::Fragment, &linkage)
                .expect("specialize IFT in fragment");
        assert!(vft_info.is_none());
        let ift = ift_info.expect("IFT metadata");
        assert_eq!(ift.abi_version, 1);
        assert_eq!(ift.header_words, 1);
        assert_eq!(ift.tables.len(), 1);
        assert_eq!(ift.tables[0].metal_index, 1);
        // Alphabetical 1-based handles: alpha_anyhit = 1, sphere_intersect = 2.
        assert_eq!(ift.handles.len(), 2);
        assert_eq!(ift.handles[0].symbol, "alpha_anyhit");
        assert_eq!(ift.handles[0].handle_id, 1);
        assert_eq!(ift.handles[0].kind, IntersectionFunctionKind::TriangleAnyHit);
        assert_eq!(ift.handles[1].symbol, "sphere_intersect");
        assert_eq!(ift.handles[1].handle_id, 2);
        assert_eq!(ift.handles[1].kind, IntersectionFunctionKind::BoundingBox);

        let (m, refl) = translate_rq(&linked_ll, Stage::Fragment);
        assert!(has_cap(&m, Capability::RayQueryKHR));
        assert!(has_op(&m, Op::Switch));
        assert!(has_op(&m, Op::RayQueryGenerateIntersectionKHR));
        assert!(has_op(&m, Op::RayQueryConfirmIntersectionKHR));
        assert!(has_op(
            &m,
            Op::RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR
        ));
        assert!(has_op(&m, Op::RayQueryGetIntersectionObjectRayOriginKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionObjectRayDirectionKHR));
        assert!(refl
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::AccelerationStructure && b.metal_index == 0));
        assert!(refl
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::Buffer && b.metal_index == 1));
    }

    #[test]
    fn vertex_stage_ray_query_and_compute_runtime_ift() {
        let vert_ll = r#"
define <4 x float> @rt_vert(i32 %vid, ptr addrspace(1) %as) {
entry:
  %xf = sitofp i32 %vid to float
  %o0 = insertelement <3 x float> zeroinitializer, float %xf, i32 0
  %hit = call { i32, float, i32, i32, ptr addrspace(1), i32, i32 } @air.intersect.instancing(<3 x float> %o0, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.001, float 50.0, ptr addrspace(1) %as, i32 255, ptr addrspace(1) null, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, i1 false, i1 false)
  %t = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32 } %hit, 1
  %p0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %t, i32 0
  ret <4 x float> %p0
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32 } @air.intersect.instancing(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
!air.vertex = !{!0}
!0 = !{ptr @rt_vert, !1, !2}
!1 = !{!5}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.vertex_id"}
!4 = !{i32 1, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read"}
!5 = !{!"air.position", !"air.arg_type_name", !"float4"}
"#;
        let (vm, vrefl) = translate_rq(vert_ll, Stage::Vertex);
        assert!(has_cap(&vm, Capability::RayQueryKHR));
        assert!(has_op(&vm, Op::RayQueryInitializeKHR));
        assert!(has_op(&vm, Op::RayQueryProceedKHR));
        assert_eq!(vrefl.acceleration_structures.len(), 1);
        assert_eq!(vrefl.acceleration_structures[0].metal_index, 0);

        let comp_ll = r#"
define void @rt_comp_ift(ptr addrspace(1) %as, ptr addrspace(1) %ift, ptr addrspace(1) %out, i32 %tid) {
entry:
  %hit = call { i32, float, i32, i32, ptr addrspace(1), i32, i32 } @air.intersect.intersection_function_buffer.instancing(<3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.01, float 100.0, ptr addrspace(1) %as, i32 255, ptr addrspace(1) %ift, i64 4, i64 8, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, i1 false, i1 false, i32 0, i32 0)
  %t = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32 } %hit, 1
  %dst = getelementptr inbounds float, ptr addrspace(1) %out, i32 %tid
  store float %t, ptr addrspace(1) %dst, align 4
  ret void
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32 } @air.intersect.intersection_function_buffer.instancing(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), i64, i64, ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1, i32, i32)
!air.kernel = !{!0}
!0 = !{ptr @rt_comp_ift, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read"}
!4 = !{i32 1, !"air.intersection_function_table", !"air.location_index", i32 1, i32 1, !"air.read"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!6 = !{i32 3, !"air.thread_index_in_threadgroup"}
"#;
        let bbox_fn = r#"
define { i1, float } @box_hit(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) {
entry:
  %r0 = insertvalue { i1, float } poison, i1 true, 0
  %r1 = insertvalue { i1, float } %r0, float 3.5, 1
  ret { i1, float } %r1
}
"#;
        let linkage = LinkedFunctionLinkage {
            runtime_intersection_functions: vec![LinkedIntersectionFunction {
                symbol: "box_hit".to_string(),
                kind: IntersectionFunctionKind::BoundingBox,
                module_ll: bbox_fn.to_string(),
            }],
            runtime_intersection_tables: true,
            ..Default::default()
        };
        let (linked_ll, _, ift_info) =
            crate::specialize_linked_module_with_tables(comp_ll, Stage::Kernel, &linkage)
                .expect("specialize IFT in compute");
        assert_eq!(ift_info.expect("IFT metadata").handles.len(), 1);
        let (cm, crefl) = translate_rq(&linked_ll, Stage::Kernel);
        assert!(has_op(&cm, Op::Switch));
        assert!(has_op(&cm, Op::RayQueryGenerateIntersectionKHR));
        assert!(crefl
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::AccelerationStructure && b.metal_index == 0));
    }

    #[test]
    fn default_options_still_refuse_intersection_function_buffer() {
        let ll = r#"
define void @rt_legacy(ptr addrspace(1) %as, ptr addrspace(1) %ift, ptr addrspace(1) %out) {
entry:
  %hit = call { i32, float, i32, i32, ptr addrspace(1), i32, i32 } @air.intersect.intersection_function_buffer.instancing(<3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.01, float 100.0, ptr addrspace(1) %as, i32 255, ptr addrspace(1) %ift, i64 4, i64 8, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, i1 false, i1 false, i32 0, i32 0)
  %t = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32 } %hit, 1
  store float %t, ptr addrspace(1) %out, align 4
  ret void
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32 } @air.intersect.intersection_function_buffer.instancing(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), i64, i64, ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1, i32, i32)
!air.kernel = !{!0}
!0 = !{ptr @rt_legacy, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read"}
!4 = !{i32 1, !"air.intersection_function_table", !"air.location_index", i32 1, i32 1, !"air.read"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
"#;
        let err = crate::translate_sanitized_native_reflected_unvalidated(
            ll,
            Stage::Kernel,
            Path::new(""),
            TransformOptions::default(),
            None,
        )
        .expect_err("default options must still reject intersection_function_buffer");
        assert!(!err.is_empty());
    }

    #[test]
    fn ray_query_survives_ordinary_inline_of_helper_dylib_and_vft_with_ift() {
        // Reproduces #140 bug 1: any 1-block helper/dylib/VFT triggers `ordinary_inline`, which
        // previously deleted `@__m2v.rq.query.0` because `is_residual_intrinsic` matched `__m2v.rq.`.
        let dylib_ll = r#"
define float @ext_shade(float %t) {
entry:
  %r = fmul float %t, 2.000000e+00
  ret float %r
}
"#;
        let vis_ll = r#"
define float @vis_boost(float %x) {
entry:
  %r = fadd float %x, 1.000000e+00
  ret float %r
}
"#;
        let bbox_ll = r#"
define { i1, float } @box_hit(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) {
entry:
  %r0 = insertvalue { i1, float } poison, i1 true, 0
  %r1 = insertvalue { i1, float } %r0, float 3.250000e+00, 1
  ret { i1, float } %r1
}
"#;
        let entry_ll = r#"
define internal float @local_bias(float %x) {
entry:
  %y = fadd float %x, 5.000000e-01
  ret float %y
}

define void @rt_combo(ptr addrspace(1) %as, ptr addrspace(1) %ift, ptr addrspace(1) %vft, ptr addrspace(1) %out, i32 %tid) {
entry:
  %hit = call { i32, float, i32, i32, ptr addrspace(1), i32, i32 } @air.intersect.intersection_function_buffer.instancing(<3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.01, float 100.0, ptr addrspace(1) %as, i32 255, ptr addrspace(1) %ift, i64 4, i64 8, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, i1 false, i1 false, i32 0, i32 0)
  %t = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32 } %hit, 1
  %s0 = call float @local_bias(float %t)
  %s1 = call float @ext_shade(float %s0)
  %vfn = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %vft, i32 0)
  %s2 = call float %vfn(float %s1)
  %dst = getelementptr inbounds float, ptr addrspace(1) %out, i32 %tid
  store float %s2, ptr addrspace(1) %dst, align 4
  ret void
}
declare float @ext_shade(float)
declare ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1), i32)
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32 } @air.intersect.intersection_function_buffer.instancing(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), i64, i64, ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1, i32, i32)
!air.kernel = !{!0}
!0 = !{ptr @rt_combo, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7}
!3 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read"}
!4 = !{i32 1, !"air.intersection_function_table", !"air.location_index", i32 1, i32 1, !"air.read"}
!5 = !{i32 2, !"air.visible_function_table", !"air.location_index", i32 2, i32 1, !"air.read"}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!7 = !{i32 4, !"air.thread_index_in_threadgroup"}
"#;
        let linkage = LinkedFunctionLinkage {
            dynamic_libraries: vec![crate::linked_functions::DynamicLibraryModule {
                name: "shade.metallib".to_string(),
                module_ll: dylib_ll.to_string(),
            }],
            runtime_visible_functions: vec![crate::linked_functions::LinkedFunctionReference {
                symbol: "vis_boost".to_string(),
                module_ll: vis_ll.to_string(),
            }],
            runtime_visible_tables: true,
            runtime_intersection_functions: vec![LinkedIntersectionFunction {
                symbol: "box_hit".to_string(),
                kind: IntersectionFunctionKind::BoundingBox,
                module_ll: bbox_ll.to_string(),
            }],
            runtime_intersection_tables: true,
            ..Default::default()
        };
        let (linked_ll, vft_info, ift_info) =
            crate::specialize_linked_module_with_tables(entry_ll, Stage::Kernel, &linkage)
                .expect("link dylib + VFT + IFT together");
        assert!(vft_info.is_some());
        assert!(ift_info.is_some());
        let (m, _refl) = translate_rq(&linked_ll, Stage::Kernel);
        assert!(has_cap(&m, Capability::RayQueryKHR));
        assert!(has_op(&m, Op::RayQueryInitializeKHR));
        assert!(has_op(&m, Op::RayQueryProceedKHR));
        assert!(has_op(&m, Op::RayQueryGenerateIntersectionKHR));
        assert!(has_op(&m, Op::Switch));
    }

    #[test]
    fn same_library_whole_module_ift_dedups_and_rejects_conflicts() {
        // Reproduces #140 bug 2: single-MTLLibrary module defining both `@rt_k` and `@sphere_hit`
        // passed as both entry and `runtime_intersection_functions[0].module_ll`.
        let whole_lib = r#"
define { i1, float } @sphere_hit(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) {
entry:
  %r0 = insertvalue { i1, float } poison, i1 true, 0
  %r1 = insertvalue { i1, float } %r0, float 4.000000e+00, 1
  ret { i1, float } %r1
}

define void @rt_k(ptr addrspace(1) %as, ptr addrspace(1) %ift, ptr addrspace(1) %out, i32 %tid) {
entry:
  %hit = call { i32, float, i32, i32, ptr addrspace(1), i32, i32 } @air.intersect.intersection_function_buffer.instancing(<3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.01, float 100.0, ptr addrspace(1) %as, i32 255, ptr addrspace(1) %ift, i64 4, i64 8, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, i1 false, i1 false, i32 0, i32 0)
  %t = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32 } %hit, 1
  %dst = getelementptr inbounds float, ptr addrspace(1) %out, i32 %tid
  store float %t, ptr addrspace(1) %dst, align 4
  ret void
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32 } @air.intersect.intersection_function_buffer.instancing(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), i64, i64, ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1, i32, i32)
!air.kernel = !{!0}
!0 = !{ptr @rt_k, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read"}
!4 = !{i32 1, !"air.intersection_function_table", !"air.location_index", i32 1, i32 1, !"air.read"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!6 = !{i32 3, !"air.thread_index_in_threadgroup"}
"#;
        let same_lib_linkage = LinkedFunctionLinkage {
            runtime_intersection_functions: vec![LinkedIntersectionFunction {
                symbol: "sphere_hit".to_string(),
                kind: IntersectionFunctionKind::BoundingBox,
                module_ll: whole_lib.to_string(),
            }],
            runtime_intersection_tables: true,
            ..Default::default()
        };
        let (linked_ll, _, ift_info) =
            crate::specialize_linked_module_with_tables(whole_lib, Stage::Kernel, &same_lib_linkage)
                .expect("same-library whole-module IFT must succeed without false @rt_k conflict");
        assert_eq!(ift_info.expect("IFT metadata").handles.len(), 1);
        let (m, _) = translate_rq(&linked_ll, Stage::Kernel);
        assert!(has_op(&m, Op::RayQueryGenerateIntersectionKHR));

        // Genuine body conflict on `@sphere_hit` must still be rejected cleanly.
        let conflicting_sphere = r#"
define { i1, float } @sphere_hit(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) {
entry:
  %r0 = insertvalue { i1, float } poison, i1 false, 0
  %r1 = insertvalue { i1, float } %r0, float 9.000000e+00, 1
  ret { i1, float } %r1
}
"#;
        let conflict_linkage = LinkedFunctionLinkage {
            runtime_intersection_functions: vec![LinkedIntersectionFunction {
                symbol: "sphere_hit".to_string(),
                kind: IntersectionFunctionKind::BoundingBox,
                module_ll: conflicting_sphere.to_string(),
            }],
            runtime_intersection_tables: true,
            ..Default::default()
        };
        let err =
            crate::specialize_linked_module_with_tables(whole_lib, Stage::Kernel, &conflict_linkage)
                .expect_err("conflicting @sphere_hit definition must fail");
        assert!(err.contains("conflicts"), "{err}");
    }

    #[test]
    fn apple_air_v28_ift_dispatch_packed_bbox_and_triangle_anyhit() {
        // Exact Apple `air64_v28` `trace_ift` + `aabb_sphere` (`<{ i1, float }>`) +
        // `tri_anyhit_filter` (`i1`) pattern from #169 #4:
        // 20-arg `@air.intersect.instancing.triangle_data` with `%ift.coerce` and `i32 3` at arg 14.
        let trace_ift_ll = r#"
define void @trace_ift(ptr addrspace(1) %rays, ptr addrspace(1) %out, ptr addrspace(1) readonly %scene.coerce, ptr addrspace(1) readonly %ift.coerce, i32 %tid) {
entry:
  %hit = tail call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float> <float 0.0, float 0.0, float 0.0>, <3 x float> <float 0.0, float 0.0, float -1.0>, float 1.000000e-03, float 1.000000e+02, ptr addrspace(1) readonly %scene.coerce, i32 255, ptr addrspace(1) readonly %ift.coerce, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 0, i32 0, i32 0, i1 false, i1 false)
  %ht = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } %hit, 0
  %dst = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %tid
  store i32 %ht, ptr addrspace(1) %dst, align 4
  ret void
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
!air.kernel = !{!0}
!0 = !{ptr @trace_ift, !1, !2}
!1 = !{}
!2 = !{!19, !20, !21, !22, !23}
!19 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint"}
!20 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint"}
!21 = !{i32 2, !"air.instance_acceleration_structure", !"air.location_index", i32 2, i32 1, !"air.read"}
!22 = !{i32 3, !"air.intersection_function_table", !"air.location_index", i32 3, i32 1, !"air.read", !"air.arg_type_name", !"intersection_function_table<instancing, triangle_data>", !"air.arg_name", !"ift"}
!23 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint"}
"#;
        let aabb_sphere_ll = r#"
define <{ i1, float }> @aabb_sphere(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) {
entry:
  %r0 = insertvalue <{ i1, float }> poison, i1 true, 0
  %r1 = insertvalue <{ i1, float }> %r0, float 3.500000e+00, 1
  ret <{ i1, float }> %r1
}
!air.intersection = !{!14}
!14 = !{ptr @aabb_sphere, !15, !18, !"air.bounding_box", !"air.instancing"}
!15 = !{}
!18 = !{!19, !20, !21, !22}
!19 = !{i32 0, !"air.origin", !"air.arg_type_name", !"float3"}
!20 = !{i32 1, !"air.direction", !"air.arg_type_name", !"float3"}
!21 = !{i32 2, !"air.min_distance", !"air.arg_type_name", !"float"}
!22 = !{i32 3, !"air.max_distance", !"air.arg_type_name", !"float"}
"#;
        let tri_anyhit_ll = r#"
define i1 @tri_anyhit_filter(<2 x float> %bary) {
entry:
  %bx = extractelement <2 x float> %bary, i32 0
  %ok = fcmp oge float %bx, 3.000000e-01
  ret i1 %ok
}
!air.intersection = !{!14}
!14 = !{ptr @tri_anyhit_filter, !15, !17, !"air.triangle", !"air.instancing", !"air.triangle_data"}
!15 = !{}
!17 = !{!18}
!18 = !{i32 0, !"air.barycentric_coord", !"air.arg_type_name", !"float2"}
"#;
        let linkage = LinkedFunctionLinkage {
            runtime_intersection_functions: vec![
                LinkedIntersectionFunction {
                    symbol: "aabb_sphere".to_string(),
                    kind: IntersectionFunctionKind::BoundingBox,
                    module_ll: aabb_sphere_ll.to_string(),
                },
                LinkedIntersectionFunction {
                    symbol: "tri_anyhit_filter".to_string(),
                    kind: IntersectionFunctionKind::TriangleAnyHit,
                    module_ll: tri_anyhit_ll.to_string(),
                },
            ],
            runtime_intersection_tables: true,
            ..Default::default()
        };
        let (linked_ll, _, ift_info) =
            crate::specialize_linked_module_with_tables(trace_ift_ll, Stage::Kernel, &linkage)
                .expect("specialize real Apple AIR trace_ift");
        let ift = ift_info.expect("IFT metadata");
        assert_eq!(ift.handles.len(), 2);
        assert_eq!(ift.handles[0].symbol, "aabb_sphere");
        assert_eq!(ift.handles[0].handle_id, 1);
        assert_eq!(ift.handles[1].symbol, "tri_anyhit_filter");
        assert_eq!(ift.handles[1].handle_id, 2);
        // Must use arg 17 (`%p17`, 0), NOT arg 14 (`%p14`, geometry_type = 3)!
        assert!(
            linked_ll.contains("%fto_neg = icmp slt i32 %p17, 0"),
            "IFT offset must read arg 17, not geometry_type arg 14:\n{linked_ll}"
        );
        assert!(
            !linked_ll.contains("intersection_function_table<"),
            "parameterized IFT type name must rewrite to uint:\n{linked_ll}"
        );

        let (m, refl) = translate_rq(&linked_ll, Stage::Kernel);
        assert!(has_cap(&m, Capability::RayQueryKHR));
        assert!(has_op(&m, Op::Switch));
        assert!(has_op(&m, Op::RayQueryGenerateIntersectionKHR));
        assert!(has_op(&m, Op::RayQueryConfirmIntersectionKHR));
        assert!(refl
            .bindings
            .iter()
            .any(|b| b.kind == ResourceKind::Buffer && b.metal_index == 3));

        // Also test single-MTLLibrary combined module where both `!air.intersection` roots coexist
        // (verifies per-symbol scoped param role decoding doesn't cross-contaminate param 0).
        let combined_ll = r#"
define <{ i1, float }> @aabb_sphere(<3 x float> %origin, <3 x float> %dir, float %tmin, float %tmax) {
entry:
  %r0 = insertvalue <{ i1, float }> poison, i1 true, 0
  %r1 = insertvalue <{ i1, float }> %r0, float 3.500000e+00, 1
  ret <{ i1, float }> %r1
}
define i1 @tri_anyhit_filter(<2 x float> %bary) {
entry:
  %bx = extractelement <2 x float> %bary, i32 0
  %ok = fcmp oge float %bx, 3.000000e-01
  ret i1 %ok
}
define void @trace_ift(ptr addrspace(1) %rays, ptr addrspace(1) %out, ptr addrspace(1) readonly %scene.coerce, ptr addrspace(1) readonly %ift.coerce, i32 %tid) {
entry:
  %hit = tail call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float> <float 0.0, float 0.0, float 0.0>, <3 x float> <float 0.0, float 0.0, float -1.0>, float 1.000000e-03, float 1.000000e+02, ptr addrspace(1) readonly %scene.coerce, i32 255, ptr addrspace(1) readonly %ift.coerce, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 0, i32 0, i32 0, i1 false, i1 false)
  %ht = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } %hit, 0
  %dst = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %tid
  store i32 %ht, ptr addrspace(1) %dst, align 4
  ret void
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
!air.kernel = !{!0}
!0 = !{ptr @trace_ift, !1, !2}
!1 = !{}
!2 = !{!19, !20, !21, !22, !23}
!19 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"uint"}
!20 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint"}
!21 = !{i32 2, !"air.instance_acceleration_structure", !"air.location_index", i32 2, i32 1, !"air.read"}
!22 = !{i32 3, !"air.intersection_function_table", !"air.location_index", i32 3, i32 1, !"air.read", !"air.arg_type_name", !"intersection_function_table<instancing, triangle_data>", !"air.arg_name", !"ift"}
!23 = !{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint"}
!air.intersection = !{!30, !40}
!30 = !{ptr @aabb_sphere, !1, !31, !"air.bounding_box", !"air.instancing"}
!31 = !{!32, !33, !34, !35}
!32 = !{i32 0, !"air.origin", !"air.arg_type_name", !"float3"}
!33 = !{i32 1, !"air.direction", !"air.arg_type_name", !"float3"}
!34 = !{i32 2, !"air.min_distance", !"air.arg_type_name", !"float"}
!35 = !{i32 3, !"air.max_distance", !"air.arg_type_name", !"float"}
!40 = !{ptr @tri_anyhit_filter, !1, !41, !"air.triangle", !"air.instancing", !"air.triangle_data"}
!41 = !{!42}
!42 = !{i32 0, !"air.barycentric_coord", !"air.arg_type_name", !"float2"}
"#;
        let combined_linkage = LinkedFunctionLinkage {
            runtime_intersection_functions: vec![
                LinkedIntersectionFunction {
                    symbol: "aabb_sphere".to_string(),
                    kind: IntersectionFunctionKind::BoundingBox,
                    module_ll: combined_ll.to_string(),
                },
                LinkedIntersectionFunction {
                    symbol: "tri_anyhit_filter".to_string(),
                    kind: IntersectionFunctionKind::TriangleAnyHit,
                    module_ll: combined_ll.to_string(),
                },
            ],
            runtime_intersection_tables: true,
            ..Default::default()
        };
        let (comb_linked, _, _) =
            crate::specialize_linked_module_with_tables(combined_ll, Stage::Kernel, &combined_linkage)
                .expect("single-library multi-intersection specialization");
        assert!(
            comb_linked.contains("call <2 x float> @__m2v.rq.get_barycentrics"),
            "tri_anyhit_filter must receive barycentrics, not aabb_sphere origin:\n{comb_linked}"
        );
        let (cm, _) = translate_rq(&comb_linked, Stage::Kernel);
        assert!(has_op(&cm, Op::Switch));
        assert!(has_op(&cm, Op::RayQueryGenerateIntersectionKHR));
    }

    #[test]
    fn cull_and_winding_polarity_inverts_cw_not_ccw() {
        // Wave 0 Bug #1: Vulkan ray query default front face is CCW (dot(e1 x e2, D) < 0),
        // whereas Metal winding::clockwise == 0 and winding::counterclockwise == 1.
        // Therefore CW (0) must invert Vulkan cull/front_face, and CCW (1) must NOT invert.
        let ll = r#"
define void @rt_cull(ptr addrspace(1) %as, ptr addrspace(1) %out) {
entry:
  %hit = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float -1.0>, float 0.001, float 100.0, ptr addrspace(1) %as, i32 255, ptr addrspace(1) null, ptr null, i64 0, i32 1, i32 2, i32 0, i32 0, i32 0, i32 3, i32 0, i32 0, i32 0, i1 false, i1 false)
  %ff = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } %hit, 8
  %ffi = zext i1 %ff to i32
  store i32 %ffi, ptr addrspace(1) %out, align 4
  ret void
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
!air.kernel = !{!0}
!0 = !{ptr @rt_cull, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"uint"}
"#;
        let lowered = crate::native::ray_query_air::lower_air_ray_queries(ll, &[])
            .expect("lower ray query")
            .expect("lowered IR");
        assert!(
            lowered.contains("%cw = icmp eq i32 %p9, 0")
                && lowered.contains("%cull_vk_front = select i1 %cw, i1 %cull_back_req, i1 %cull_front_req")
                && lowered.contains("%hit_front = xor i1 %hit_front_raw, %cw"),
            "must invert on CW (0), not CCW (1):\n{lowered}"
        );
    }

    #[test]
    fn ray_data_payload_addrspace5_callback_translates_and_forwards_payload_ptr() {
        // Wave 0 Bug #2: exact Apple Clang 21 AIR shape from inter30_k_inter_prim_pl.ll + inter30_tri_pl_cb.ll.
        let entry_ll = r#"
%struct.MyPl = type { float, i32 }
define void @k_inter_prim_pl(ptr addrspace(1) %scene.coerce, ptr addrspace(1) %ift.coerce, ptr addrspace(1) nocapture writeonly %out) {
entry:
  %pl = alloca %struct.MyPl, align 4
  %0 = bitcast ptr %pl to ptr
  %1 = getelementptr inbounds %struct.MyPl, ptr %pl, i64 0, i32 0
  store float 1.000000e+00, ptr %1, align 4
  %2 = getelementptr inbounds %struct.MyPl, ptr %pl, i64 0, i32 1
  store i32 0, ptr %2, align 4
  %3 = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float> <float 5.000000e-01, float 5.000000e-01, float 0.000000e+00>, <3 x float> <float 0.000000e+00, float 0.000000e+00, float -1.000000e+00>, float 1.000000e-03, float 1.000000e+02, ptr addrspace(1) readonly %scene.coerce, i32 255, ptr addrspace(1) readonly %ift.coerce, ptr nonnull align 4 %0, i64 8, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 0, i32 0, i32 0, i1 false, i1 false)
  %7 = load float, ptr %1, align 4
  %8 = load i32, ptr %2, align 4
  %9 = uitofp i32 %8 to float
  %sum = fadd float %7, %9
  store float %sum, ptr addrspace(1) %out, align 4
  ret void
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1) readonly, i32, ptr addrspace(1) readonly, ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
!air.kernel = !{!14}
!14 = !{ptr @k_inter_prim_pl, !15, !16}
!15 = !{}
!16 = !{!17, !18, !19}
!17 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read"}
!18 = !{i32 1, !"air.intersection_function_table", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"intersection_function_table<instancing, triangle_data>"}
!19 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
"#;
        let cb_ll = r#"
%struct.MyPl = type { float, i32 }
define i1 @tri_pl_cb(<2 x float> %bary, ptr addrspace(5) nocapture align 4 dereferenceable(8) %pl) {
entry:
  %0 = extractelement <2 x float> %bary, i64 0
  %add = fadd float %0, 1.000000e+01
  %accum = getelementptr inbounds %struct.MyPl, ptr addrspace(5) %pl, i64 0, i32 0
  %1 = load float, ptr addrspace(5) %accum, align 4
  %add1 = fadd float %add, %1
  store float %add1, ptr addrspace(5) %accum, align 4
  %count = getelementptr inbounds %struct.MyPl, ptr addrspace(5) %pl, i64 0, i32 1
  %2 = load i32, ptr addrspace(5) %count, align 4
  %add2 = add i32 %2, 1
  store i32 %add2, ptr addrspace(5) %count, align 4
  %cmp = fcmp oge float %0, 3.000000e-01
  ret i1 %cmp
}
!air.intersection = !{!14}
!14 = !{ptr @tri_pl_cb, !15, !17, !"air.triangle", !"air.instancing", !"air.triangle_data"}
!15 = !{}
!17 = !{!18, !19}
!18 = !{i32 0, !"air.barycentric_coord", !"air.arg_type_name", !"float2"}
!19 = !{i32 1, !"air.payload", !"air.arg_type_name", !"MyPl"}
"#;
        let linkage = LinkedFunctionLinkage {
            runtime_intersection_functions: vec![LinkedIntersectionFunction {
                symbol: "tri_pl_cb".to_string(),
                kind: IntersectionFunctionKind::TriangleAnyHit,
                module_ll: cb_ll.to_string(),
            }],
            runtime_intersection_tables: true,
            ..Default::default()
        };
        let (linked_ll, _, _) =
            crate::specialize_linked_module_with_tables(entry_ll, Stage::Kernel, &linkage)
                .expect("specialize ray_data payload callback");
        assert!(
            !linked_ll.contains("addrspace(5)"),
            "addrspace(5) ray_data pointers must be normalized:\n{linked_ll}"
        );
        assert!(
            linked_ll.contains("call i1 @tri_pl_cb(<2 x float> %tc1_a0, ptr %p7)"),
            "callback must receive real payload pointer %p7, not null:\n{linked_ll}"
        );
        let (m, _) = translate_rq(&linked_ll, Stage::Kernel);
        assert!(has_cap(&m, Capability::RayQueryKHR));
        assert!(has_op(&m, Op::RayQueryInitializeKHR));
        assert!(has_op(&m, Op::RayQueryProceedKHR));
        assert!(has_op(&m, Op::RayQueryConfirmIntersectionKHR));
    }

    #[test]
    fn metal3_intersection_query_tlas_and_raw_blas_lower_to_spirv_ray_query() {
        // Exact Apple Clang 21 Metal 3.0 intersection_query AIR shape (TLAS + raw BLAS).
        let iq_tlas_ll = r#"
define void @k_iq_full(ptr addrspace(1) %scene.coerce, ptr addrspace(1) %out) {
entry:
  %0 = tail call ptr @air.allocate_intersection_query.instancing.triangle_data()
  tail call void @air.reset_intersection_query.instancing.triangle_data(ptr %0, <3 x float> <float 5.000000e-01, float 5.000000e-01, float 0.000000e+00>, <3 x float> <float 0.000000e+00, float 0.000000e+00, float -1.000000e+00>, float 1.000000e-03, float 1.000000e+02, ptr addrspace(1) readonly %scene.coerce, i32 255, i32 1, i32 2, i32 0, i32 0, i32 0, i32 3, i32 0, i32 0, i32 0, i1 false, i1 false)
  %1 = tail call i1 @air.next_intersection_query.instancing.triangle_data(ptr %0)
  br i1 %1, label %while.body, label %while.end
while.body:
  %2 = tail call i32 @air.get_candidate_intersection_type_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  switch i32 %2, label %next_it [
    i32 1, label %tri
    i32 2, label %box
  ]
tri:
  %cb = tail call <2 x float> @air.get_candidate_triangle_barycentric_coord_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %ct = tail call float @air.get_candidate_triangle_distance_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %co = tail call <3 x float> @air.get_candidate_ray_origin_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %cd = tail call <3 x float> @air.get_candidate_ray_direction_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %cff = tail call i1 @air.is_candidate_triangle_front_facing_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %co2w = tail call { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_candidate_object_to_world_transform_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %cw2o = tail call { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_candidate_world_to_object_transform_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %cpd = tail call ptr addrspace(1) @air.get_candidate_primitive_data_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %cg = tail call i32 @air.get_candidate_geometry_id_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %cp = tail call i32 @air.get_candidate_primitive_id_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %ci = tail call i32 @air.get_candidate_instance_id_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %cu = tail call i32 @air.get_candidate_user_instance_id_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %null_ok = icmp eq ptr addrspace(1) %cpd, null
  %bx = extractelement <2 x float> %cb, i64 0
  %ok0 = fcmp oge float %bx, 2.000000e-01
  %ok1 = and i1 %ok0, %cff
  %ok2 = and i1 %ok1, %null_ok
  br i1 %ok2, label %commit_tri, label %next_it
commit_tri:
  tail call void @air.commit_triangle_intersection_intersection_query.instancing.triangle_data(ptr %0)
  br label %next_it
box:
  %tmin = tail call float @air.get_ray_min_distance_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %bt = fadd float %tmin, 5.000000e-01
  tail call void @air.commit_bounding_box_intersection_intersection_query.instancing.triangle_data(ptr %0, float %bt)
  tail call void @air.abort_intersection_query.instancing.triangle_data(ptr %0)
  br label %next_it
next_it:
  %more = tail call i1 @air.next_intersection_query.instancing.triangle_data(ptr %0)
  br i1 %more, label %while.body, label %while.end
while.end:
  %ht = tail call i32 @air.get_committed_intersection_type_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %t = tail call float @air.get_committed_distance_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %bary = tail call <2 x float> @air.get_committed_triangle_barycentric_coord_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %ff = tail call i1 @air.is_committed_triangle_front_facing_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %pid = tail call i32 @air.get_committed_primitive_id_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %gid = tail call i32 @air.get_committed_geometry_id_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %iid = tail call i32 @air.get_committed_instance_id_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %uid = tail call i32 @air.get_committed_user_instance_id_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %o2w = tail call { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_committed_object_to_world_transform_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %w2o = tail call { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_committed_world_to_object_transform_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %wo = tail call <3 x float> @air.get_world_space_ray_origin_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %wd = tail call <3 x float> @air.get_world_space_ray_direction_intersection_query.instancing.triangle_data(ptr nocapture readonly %0)
  %o2w3 = extractvalue { <3 x float>, <3 x float>, <3 x float>, <3 x float> } %o2w, 3
  %w2o3 = extractvalue { <3 x float>, <3 x float>, <3 x float>, <3 x float> } %w2o, 3
  %s0 = fadd float %t, %ct
  %ox = extractelement <3 x float> %o2w3, i64 0
  %wx = extractelement <3 x float> %w2o3, i64 0
  %wox = extractelement <3 x float> %wo, i64 0
  %wdx = extractelement <3 x float> %wd, i64 0
  %s1 = fadd float %ox, %wx
  %s2 = fadd float %wox, %wdx
  %s3 = fadd float %s1, %s2
  %s4 = fadd float %t, %s3
  store float %s4, ptr addrspace(1) %out, align 4
  tail call void @air.deallocate_intersection_query.instancing.triangle_data(ptr %0)
  ret void
}
declare ptr @air.allocate_intersection_query.instancing.triangle_data()
declare void @air.deallocate_intersection_query.instancing.triangle_data(ptr)
declare void @air.reset_intersection_query.instancing.triangle_data(ptr, <3 x float>, <3 x float>, float, float, ptr addrspace(1) readonly, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
declare i1 @air.next_intersection_query.instancing.triangle_data(ptr)
declare void @air.commit_triangle_intersection_intersection_query.instancing.triangle_data(ptr)
declare void @air.commit_bounding_box_intersection_intersection_query.instancing.triangle_data(ptr, float)
declare void @air.abort_intersection_query.instancing.triangle_data(ptr)
declare i32 @air.get_candidate_intersection_type_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare <2 x float> @air.get_candidate_triangle_barycentric_coord_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare float @air.get_candidate_triangle_distance_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare <3 x float> @air.get_candidate_ray_origin_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare <3 x float> @air.get_candidate_ray_direction_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare i1 @air.is_candidate_triangle_front_facing_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_candidate_object_to_world_transform_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_candidate_world_to_object_transform_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare ptr addrspace(1) @air.get_candidate_primitive_data_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare i32 @air.get_candidate_geometry_id_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare i32 @air.get_candidate_primitive_id_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare i32 @air.get_candidate_instance_id_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare i32 @air.get_candidate_user_instance_id_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare float @air.get_ray_min_distance_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare i32 @air.get_committed_intersection_type_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare float @air.get_committed_distance_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare <2 x float> @air.get_committed_triangle_barycentric_coord_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare i1 @air.is_committed_triangle_front_facing_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare i32 @air.get_committed_primitive_id_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare i32 @air.get_committed_geometry_id_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare i32 @air.get_committed_instance_id_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare i32 @air.get_committed_user_instance_id_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_committed_object_to_world_transform_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare { <3 x float>, <3 x float>, <3 x float>, <3 x float> } @air.get_committed_world_to_object_transform_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare <3 x float> @air.get_world_space_ray_origin_intersection_query.instancing.triangle_data(ptr nocapture readonly)
declare <3 x float> @air.get_world_space_ray_direction_intersection_query.instancing.triangle_data(ptr nocapture readonly)
!air.kernel = !{!14}
!14 = !{ptr @k_iq_full, !15, !16}
!15 = !{}
!16 = !{!17, !18}
!17 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read"}
!18 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
"#;
        // Fix unused %ct dominance in test IR (don't reference %ct outside %tri block).
        let iq_tlas_ll = iq_tlas_ll.replace("%s0 = fadd float %t, %ct\n", "");
        let (m, refl) = translate_rq(&iq_tlas_ll, Stage::Kernel);
        assert!(has_cap(&m, Capability::RayQueryKHR));
        assert!(has_op(&m, Op::RayQueryInitializeKHR));
        assert!(has_op(&m, Op::RayQueryProceedKHR));
        assert!(has_op(&m, Op::RayQueryConfirmIntersectionKHR));
        assert!(has_op(&m, Op::RayQueryGenerateIntersectionKHR));
        assert!(has_op(&m, Op::RayQueryTerminateKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionTypeKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionTKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionBarycentricsKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionFrontFaceKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionObjectToWorldKHR));
        assert!(has_op(&m, Op::RayQueryGetIntersectionWorldToObjectKHR));
        assert!(has_op(&m, Op::RayQueryGetWorldRayOriginKHR));
        assert!(has_op(&m, Op::RayQueryGetWorldRayDirectionKHR));
        assert_eq!(refl.acceleration_structures.len(), 1);

        // Raw BLAS intersection_query (no instancing mask, 16-arg reset).
        let iq_blas_ll = r#"
define void @k_iq_blas(ptr addrspace(1) %blas.coerce, ptr addrspace(1) %out) {
entry:
  %0 = tail call ptr @air.allocate_intersection_query.triangle_data()
  tail call void @air.reset_intersection_query.triangle_data(ptr %0, <3 x float> <float 5.000000e-01, float 5.000000e-01, float 2.000000e+00>, <3 x float> <float 0.000000e+00, float 0.000000e+00, float -1.000000e+00>, float 1.000000e-03, float 1.000000e+02, ptr addrspace(1) readonly %blas.coerce, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 0, i32 0, i32 0, i1 false)
  %1 = tail call i1 @air.next_intersection_query.triangle_data(ptr %0)
  br i1 %1, label %while.body, label %while.end
while.body:
  %2 = tail call i32 @air.get_candidate_intersection_type_intersection_query.triangle_data(ptr nocapture readonly %0)
  %cmp = icmp eq i32 %2, 1
  br i1 %cmp, label %if.then, label %if.end
if.then:
  tail call void @air.commit_triangle_intersection_intersection_query.triangle_data(ptr %0)
  br label %if.end
if.end:
  %3 = tail call i1 @air.next_intersection_query.triangle_data(ptr %0)
  br i1 %3, label %while.body, label %while.end
while.end:
  %4 = tail call i32 @air.get_committed_intersection_type_intersection_query.triangle_data(ptr nocapture readonly %0)
  %6 = tail call float @air.get_committed_distance_intersection_query.triangle_data(ptr nocapture readonly %0)
  store float %6, ptr addrspace(1) %out, align 4
  tail call void @air.deallocate_intersection_query.triangle_data(ptr %0)
  ret void
}
declare ptr @air.allocate_intersection_query.triangle_data()
declare void @air.deallocate_intersection_query.triangle_data(ptr)
declare void @air.reset_intersection_query.triangle_data(ptr, <3 x float>, <3 x float>, float, float, ptr addrspace(1) readonly, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1)
declare i1 @air.next_intersection_query.triangle_data(ptr)
declare i32 @air.get_candidate_intersection_type_intersection_query.triangle_data(ptr nocapture readonly)
declare void @air.commit_triangle_intersection_intersection_query.triangle_data(ptr)
declare i32 @air.get_committed_intersection_type_intersection_query.triangle_data(ptr nocapture readonly)
declare float @air.get_committed_distance_intersection_query.triangle_data(ptr nocapture readonly)
!air.kernel = !{!14}
!14 = !{ptr @k_iq_blas, !15, !16}
!15 = !{}
!16 = !{!17, !18}
!17 = !{i32 0, !"air.primitive_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read"}
!18 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
"#;
        let (mb, reflb) = translate_rq(iq_blas_ll, Stage::Kernel);
        assert!(has_op(&mb, Op::RayQueryInitializeKHR));
        assert!(has_op(&mb, Op::RayQueryProceedKHR));
        assert!(has_op(&mb, Op::RayQueryConfirmIntersectionKHR));
        assert_eq!(reflb.acceleration_structures.len(), 1);
        assert_eq!(
            reflb.acceleration_structures[0].kind,
            AccelerationStructureKind::Primitive
        );

        // Also verify BDA AS intersection_query, dual simultaneous query slots, and
        // spirv-val validation when available.
        let iq_bda_dual_ll = r#"
%struct.SceneArgs = type { ptr addrspace(1) }
define void @k_iq_bda_dual(ptr addrspace(1) %args, ptr addrspace(1) %out) {
entry:
  %as_ptr = getelementptr inbounds %struct.SceneArgs, ptr addrspace(1) %args, i32 0, i32 0
  %as = load ptr addrspace(1), ptr addrspace(1) %as_ptr, align 8
  %q0 = call ptr @air.allocate_intersection_query.instancing.triangle_data()
  %q1 = call ptr @air.allocate_intersection_query.instancing.triangle_data()
  call void @air.reset_intersection_query.instancing.triangle_data(ptr %q0, <3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float -1.0>, float 0.001, float 50.0, ptr addrspace(1) %as, i32 255, i32 0, i32 2, i32 0, i32 0, i32 0, i32 3, i32 0, i32 0, i32 0, i1 false, i1 false)
  call void @air.reset_intersection_query.instancing.triangle_data(ptr %q1, <3 x float> zeroinitializer, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.001, float 50.0, ptr addrspace(1) %as, i32 255, i32 1, i32 2, i32 0, i32 0, i32 0, i32 3, i32 0, i32 0, i32 0, i1 false, i1 true)
  %m0 = call i1 @air.next_intersection_query.instancing.triangle_data(ptr %q0)
  %m1 = call i1 @air.next_intersection_query.instancing.triangle_data(ptr %q1)
  %t0 = call float @air.get_committed_distance_intersection_query.instancing.triangle_data(ptr %q0)
  %t1 = call float @air.get_committed_distance_intersection_query.instancing.triangle_data(ptr %q1)
  %s = fadd float %t0, %t1
  store float %s, ptr addrspace(1) %out, align 4
  call void @air.deallocate_intersection_query.instancing.triangle_data(ptr %q0)
  call void @air.deallocate_intersection_query.instancing.triangle_data(ptr %q1)
  ret void
}
declare ptr @air.allocate_intersection_query.instancing.triangle_data()
declare void @air.deallocate_intersection_query.instancing.triangle_data(ptr)
declare void @air.reset_intersection_query.instancing.triangle_data(ptr, <3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
declare i1 @air.next_intersection_query.instancing.triangle_data(ptr)
declare float @air.get_committed_distance_intersection_query.instancing.triangle_data(ptr)
!air.kernel = !{!0}
!0 = !{ptr @k_iq_bda_dual, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.indirect_buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.struct_type_info", !6}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!6 = !{i32 0, i32 8, i32 0, !"acceleration_structure<instancing>", !"tlas", !"air.indirect_argument", !7}
!7 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<instancing>"}
"#;
        let (md, refld) = translate_rq(iq_bda_dual_ll, Stage::Kernel);
        assert!(has_op(&md, Op::ConvertUToAccelerationStructureKHR));
        assert!(has_op(&md, Op::RayQueryInitializeKHR));
        assert_eq!(refld.acceleration_structures.len(), 1);
        assert_eq!(
            refld.acceleration_structures[0].binding_mode,
            AccelerationStructureBindingMode::BufferDeviceAddress
        );
        // Must allocate 2 distinct OpTypeRayQueryKHR OpVariables (slots 0 and 1).
        let rq_type_id = md
            .types_global_values
            .iter()
            .find(|i| i.class.opcode == Op::TypeRayQueryKHR)
            .and_then(|i| i.result_id)
            .expect("TypeRayQueryKHR");
        let rq_ptr_ids: Vec<_> = md
            .types_global_values
            .iter()
            .filter(|i| {
                i.class.opcode == Op::TypePointer
                    && i.operands.get(1) == Some(&Operand::IdRef(rq_type_id))
            })
            .filter_map(|i| i.result_id)
            .collect();
        let rq_var_count = md
            .all_inst_iter()
            .filter(|i| {
                i.class.opcode == Op::Variable
                    && i.result_type.is_some_and(|t| rq_ptr_ids.contains(&t))
            })
            .count();
        assert_eq!(rq_var_count, 2, "dual intersection_query must allocate 2 RayQuery variables");
    }
}
