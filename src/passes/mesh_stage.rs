//! Metal 3 Object (`TaskEXT`) and Mesh (`MeshEXT`) shader lowering pass.
//!
//! Lowers residual `air.set_mesh_*` / `air.mesh_grid_properties.*` intrinsics into valid
//! SPIR-V 1.4+ `SPV_EXT_mesh_shader` instructions:
//! - `Stage::Object`: stages `set_threadgroups_per_grid` into a `Workgroup` `[3 x uint]` grid,
//!   synchronizes with `OpControlBarrier(Workgroup)` at exit, and terminates with uniform
//!   `OpEmitMeshTasksEXT %gx %gy %gz [%payload]`.
//! - `Stage::Mesh`: synthesizes `gl_MeshPerVertexEXT` (`Block` struct array),
//!   `Primitive{Point,Line,Triangle}IndicesEXT`, per-vertex `Location` output arrays,
//!   `PerPrimitiveEXT` per-primitive `Location` and built-in (`CullPrimitiveEXT`, `Layer`,
//!   `ViewportIndex`, `PrimitiveId`) output arrays, and uniform `OpSetMeshOutputsEXT`.

use super::*;
use crate::meta::{MeshOutputKind, MeshStageMeta, MeshTopology};
use crate::passes::stage_input::{
    decorate_builtin, decorate_flat, decorate_location, decorate_with,
};

fn is_object_grid_setter(name: &str) -> bool {
    name == "air.set_mesh_properties"
        || name.starts_with("air.set_mesh_properties.")
        || name == "air.set_threadgroups_per_grid"
        || name.starts_with("air.set_threadgroups_per_grid.")
        || name == "air.set_threadgroups_per_grid_mesh_properties"
        || name.starts_with("air.set_threadgroups_per_grid_mesh_properties.")
        || name == "air.mesh_grid_properties.set_threadgroups_per_grid"
        || name.starts_with("air.mesh_grid_properties.set_threadgroups_per_grid.")
}

fn is_mesh_count_setter(name: &str) -> bool {
    name == "air.set_mesh_primitive_count"
        || name.starts_with("air.set_mesh_primitive_count.")
        || name == "air.set_primitive_count_mesh"
        || name.starts_with("air.set_primitive_count_mesh.")
        || name == "air.mesh.set_primitive_count"
        || name.starts_with("air.mesh.set_primitive_count.")
        || name == "air.set_mesh_outputs"
        || name.starts_with("air.set_mesh_outputs.")
}

fn is_mesh_output_setter(name: &str) -> bool {
    crate::air_intrinsics::is_object_mesh_intrinsic(name)
        && !is_object_grid_setter(name)
        && !is_mesh_count_setter(name)
}

fn is_pointer_type(defs: &HashMap<Word, Instruction>, ty: Word) -> bool {
    defs.get(&ty)
        .is_some_and(|inst| inst.class.opcode == Op::TypePointer)
}

fn collect_defs_and_value_types(
    ctx: &Ctx,
    entry_idx: usize,
) -> (HashMap<Word, Instruction>, HashMap<Word, Word>) {
    let mut defs = HashMap::new();
    let mut val_tys = HashMap::new();
    for inst in ctx
        .module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
    {
        if let Some(id) = inst.result_id {
            defs.insert(id, inst.clone());
            if let Some(ty) = inst.result_type {
                val_tys.insert(id, ty);
            }
        }
    }
    if let Some(func) = ctx.module.functions.get(entry_idx) {
        for p in &func.parameters {
            if let (Some(id), Some(ty)) = (p.result_id, p.result_type) {
                val_tys.insert(id, ty);
            }
        }
        for blk in &func.blocks {
            for inst in &blk.instructions {
                if let (Some(id), Some(ty)) = (inst.result_id, inst.result_type) {
                    val_tys.insert(id, ty);
                }
            }
        }
    }
    (defs, val_tys)
}

fn coerce_to_uint(
    ctx: &mut Ctx,
    defs: &HashMap<Word, Instruction>,
    val_tys: &HashMap<Word, Word>,
    val: Word,
    out: &mut Vec<Instruction>,
) -> Word {
    let uint_ty = ctx.ty_uint();
    let Some(&ty) = val_tys.get(&val) else {
        return val;
    };
    if ty == uint_ty {
        return val;
    }
    if let Some(def) = defs.get(&ty) {
        if def.class.opcode == Op::TypeInt {
            let bits = match def.operands.first() {
                Some(Operand::LiteralBit32(b)) => *b,
                _ => 32,
            };
            if bits < 32 {
                if let Some(c) = extract_const_u32(defs, val) {
                    let mask = (1u32 << bits) - 1;
                    return ctx.const_uint(c & mask);
                }
            }
            let res = ctx.module.fresh_id();
            let op = if bits == 32 { Op::Bitcast } else { Op::UConvert };
            out.push(Instruction::new(
                op,
                Some(uint_ty),
                Some(res),
                vec![Operand::IdRef(val)],
            ));
            return res;
        }
        if def.class.opcode == Op::TypeBool {
            let res = ctx.module.fresh_id();
            let one = ctx.const_uint(1);
            let zero = ctx.const_uint(0);
            out.push(Instruction::new(
                Op::Select,
                Some(uint_ty),
                Some(res),
                vec![Operand::IdRef(val), Operand::IdRef(one), Operand::IdRef(zero)],
            ));
            return res;
        }
    }
    val
}

fn coerce_to_sint(
    ctx: &mut Ctx,
    defs: &HashMap<Word, Instruction>,
    val_tys: &HashMap<Word, Word>,
    val: Word,
    out: &mut Vec<Instruction>,
) -> Word {
    let sint_ty = ctx.ty_sint();
    let Some(&ty) = val_tys.get(&val) else {
        return val;
    };
    if ty == sint_ty {
        return val;
    }
    if let Some(def) = defs.get(&ty) {
        if def.class.opcode == Op::TypeInt {
            let bits = match def.operands.first() {
                Some(Operand::LiteralBit32(b)) => *b,
                _ => 32,
            };
            let res = ctx.module.fresh_id();
            let op = if bits == 32 { Op::Bitcast } else { Op::SConvert };
            out.push(Instruction::new(
                op,
                Some(sint_ty),
                Some(res),
                vec![Operand::IdRef(val)],
            ));
            return res;
        }
    }
    val
}

fn coerce_to_bool(
    ctx: &mut Ctx,
    defs: &HashMap<Word, Instruction>,
    val_tys: &HashMap<Word, Word>,
    val: Word,
    out: &mut Vec<Instruction>,
) -> Word {
    let bool_ty = ctx.ty_bool();
    let Some(&ty) = val_tys.get(&val) else {
        return val;
    };
    if ty == bool_ty {
        return val;
    }
    if defs
        .get(&ty)
        .is_some_and(|def| def.class.opcode == Op::TypeInt)
    {
        let zero = ctx.const_int_of(ty, 0);
        let res = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::INotEqual,
            Some(bool_ty),
            Some(res),
            vec![Operand::IdRef(val), Operand::IdRef(zero)],
        ));
        return res;
    }
    val
}

fn is_half_type(defs: &HashMap<Word, Instruction>, ty: Word) -> Option<Option<u32>> {
    let def = defs.get(&ty)?;
    match def.class.opcode {
        Op::TypeFloat if def.operands.first() == Some(&Operand::LiteralBit32(16)) => Some(None),
        Op::TypeVector => {
            let (Some(Operand::IdRef(comp)), Some(Operand::LiteralBit32(lanes))) =
                (def.operands.first(), def.operands.get(1))
            else {
                return None;
            };
            let comp_def = defs.get(comp)?;
            (comp_def.class.opcode == Op::TypeFloat
                && comp_def.operands.first() == Some(&Operand::LiteralBit32(16))
                && (2..=4).contains(lanes))
            .then_some(Some(*lanes))
        }
        _ => None,
    }
}

fn mesh_varying_interface_type(
    ctx: &mut Ctx,
    defs: &HashMap<Word, Instruction>,
    src_ty: Word,
) -> Word {
    if defs
        .get(&src_ty)
        .is_some_and(|d| d.class.opcode == Op::TypeBool)
    {
        return ctx.ty_uint();
    }
    if let Some(lanes) = is_half_type(defs, src_ty) {
        return match lanes {
            None => ctx.ty_float(),
            Some(n) => ctx.ty_vecf(n),
        };
    }
    src_ty
}

fn coerce_store_value(
    ctx: &mut Ctx,
    defs: &HashMap<Word, Instruction>,
    val: Word,
    src_ty: Word,
    dst_ty: Word,
    out: &mut Vec<Instruction>,
) -> Word {
    if src_ty == dst_ty {
        return val;
    }
    let src_is_bool = defs
        .get(&src_ty)
        .is_some_and(|d| d.class.opcode == Op::TypeBool);
    let dst_is_uint = dst_ty == ctx.ty_uint();
    if src_is_bool && dst_is_uint {
        let res = ctx.module.fresh_id();
        let one = ctx.const_uint(1);
        let zero = ctx.const_uint(0);
        out.push(Instruction::new(
            Op::Select,
            Some(dst_ty),
            Some(res),
            vec![Operand::IdRef(val), Operand::IdRef(one), Operand::IdRef(zero)],
        ));
        return res;
    }
    if is_half_type(defs, src_ty).is_some() {
        let res = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::FConvert,
            Some(dst_ty),
            Some(res),
            vec![Operand::IdRef(val)],
        ));
        return res;
    }
    let res = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::Bitcast,
        Some(dst_ty),
        Some(res),
        vec![Operand::IdRef(val)],
    ));
    res
}

fn emit_workgroup_barrier(ctx: &mut Ctx, out: &mut Vec<Instruction>) {
    let wg_scope = ctx.const_uint(Scope::Workgroup as u32);
    let sem = ctx.const_uint(
        (MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY).bits(),
    );
    out.push(Instruction::new(
        Op::ControlBarrier,
        None,
        None,
        vec![
            Operand::IdScope(wg_scope),
            Operand::IdScope(wg_scope),
            Operand::IdMemorySemantics(sem),
        ],
    ));
}

fn extract_const_u32(defs: &HashMap<Word, Instruction>, id: Word) -> Option<u32> {
    let def = defs.get(&id)?;
    if def.class.opcode == Op::Constant {
        match def.operands.first() {
            Some(Operand::LiteralBit32(v)) => Some(*v),
            _ => None,
        }
    } else if def.class.opcode == Op::ConstantNull {
        Some(0)
    } else {
        None
    }
}

fn strip_optional_handle_arg<'a>(
    args: &'a [Word],
    defs: &HashMap<Word, Instruction>,
    val_tys: &HashMap<Word, Word>,
) -> &'a [Word] {
    if let Some(&first) = args.first() {
        if val_tys
            .get(&first)
            .is_some_and(|&ty| is_pointer_type(defs, ty))
        {
            return &args[1..];
        }
    }
    args
}

/// Entry point called from `passes::transform_with_options_and_sidecar` for `Stage::Object` and
/// `Stage::Mesh`.
pub(in crate::passes) fn lower_object_mesh_stage(
    ctx: &mut Ctx,
    entry_idx: usize,
    stage: &Stage,
    kern: Option<&KernMeta>,
) -> Result<(), String> {
    match stage {
        Stage::Object => lower_object_stage(ctx, entry_idx),
        Stage::Mesh => lower_mesh_stage(ctx, entry_idx, kern),
        _ => Ok(()),
    }
}

fn lower_object_stage(ctx: &mut Ctx, entry_idx: usize) -> Result<(), String> {
    let names = air_names(&ctx.module);
    let (defs, val_tys) = collect_defs_and_value_types(ctx, entry_idx);

    let uint_ty = ctx.ty_uint();
    let arr3_ty = ctx.ty_array(uint_ty, 3);
    let wg_arr_ptr_ty = ctx.ty_ptr(StorageClass::Workgroup, arr3_ty);
    let wg_u32_ptr_ty = ctx.ty_ptr(StorageClass::Workgroup, uint_ty);
    let grid_var = ctx.module.fresh_id();
    ctx.new_globals.push(Instruction::new(
        Op::Variable,
        Some(wg_arr_ptr_ty),
        Some(grid_var),
        vec![Operand::StorageClass(StorageClass::Workgroup)],
    ));
    ctx.interface_buffer_var(grid_var);
    ctx.task_mesh_grid_var = Some(grid_var);

    let c0 = ctx.const_uint(0);
    let c1 = ctx.const_uint(1);
    let c2 = ctx.const_uint(2);

    for bi in 0..ctx.module.functions[entry_idx].blocks.len() {
        let old = ctx.module.functions[entry_idx].blocks[bi]
            .instructions
            .clone();
        let mut rewritten = Vec::with_capacity(old.len() + 8);
        for inst in old {
            if inst.class.opcode == Op::FunctionCall {
                if let Some(Operand::IdRef(callee)) = inst.operands.first() {
                    if let Some(name) = names.get(callee) {
                        if is_object_grid_setter(name) {
                            let raw_args: Vec<Word> = inst
                                .operands
                                .iter()
                                .skip(1)
                                .filter_map(|o| match o {
                                    Operand::IdRef(id) => Some(*id),
                                    _ => None,
                                })
                                .collect();
                            let args = strip_optional_handle_arg(&raw_args, &defs, &val_tys);
                            let (gx, gy, gz) = match args {
                                [vec_id] => {
                                    let vty = val_tys.get(vec_id).copied();
                                    let vec_def = vty.and_then(|t| defs.get(&t));
                                    if let Some(def) = vec_def.filter(|d| d.class.opcode == Op::TypeVector) {
                                        let elem_ty = match def.operands.first() {
                                            Some(Operand::IdRef(e)) => *e,
                                            _ => uint_ty,
                                        };
                                        let lanes = match def.operands.get(1) {
                                            Some(Operand::LiteralBit32(n)) => *n,
                                            _ => 3,
                                        };
                                        let mut comps = [c1, c1, c1];
                                        for lane in 0..lanes.min(3) {
                                            let ex = ctx.module.fresh_id();
                                            rewritten.push(Instruction::new(
                                                Op::CompositeExtract,
                                                Some(elem_ty),
                                                Some(ex),
                                                vec![
                                                    Operand::IdRef(*vec_id),
                                                    Operand::LiteralBit32(lane),
                                                ],
                                            ));
                                            let mut tmp_tys = val_tys.clone();
                                            tmp_tys.insert(ex, elem_ty);
                                            comps[lane as usize] =
                                                coerce_to_uint(ctx, &defs, &tmp_tys, ex, &mut rewritten);
                                        }
                                        (comps[0], comps[1], comps[2])
                                    } else {
                                        let x = coerce_to_uint(ctx, &defs, &val_tys, *vec_id, &mut rewritten);
                                        (x, c1, c1)
                                    }
                                }
                                [x, y] => {
                                    let gx = coerce_to_uint(ctx, &defs, &val_tys, *x, &mut rewritten);
                                    let gy = coerce_to_uint(ctx, &defs, &val_tys, *y, &mut rewritten);
                                    (gx, gy, c1)
                                }
                                [x, y, z, ..] => {
                                    let gx = coerce_to_uint(ctx, &defs, &val_tys, *x, &mut rewritten);
                                    let gy = coerce_to_uint(ctx, &defs, &val_tys, *y, &mut rewritten);
                                    let gz = coerce_to_uint(ctx, &defs, &val_tys, *z, &mut rewritten);
                                    (gx, gy, gz)
                                }
                                [] => (c0, c0, c0),
                            };
                            for (idx_const, val) in [(c0, gx), (c1, gy), (c2, gz)] {
                                let p = ctx.module.fresh_id();
                                rewritten.push(Instruction::new(
                                    Op::AccessChain,
                                    Some(wg_u32_ptr_ty),
                                    Some(p),
                                    vec![Operand::IdRef(grid_var), Operand::IdRef(idx_const)],
                                ));
                                rewritten.push(Instruction::new(
                                    Op::Store,
                                    None,
                                    None,
                                    vec![Operand::IdRef(p), Operand::IdRef(val)],
                                ));
                            }
                            continue;
                        }
                    }
                }
            }
            if inst.class.opcode == Op::Return && !ctx.emulated_mesh_payload {
                emit_workgroup_barrier(ctx, &mut rewritten);
                let mut loaded = [c0; 3];
                for (i, idx_const) in [c0, c1, c2].into_iter().enumerate() {
                    let p = ctx.module.fresh_id();
                    rewritten.push(Instruction::new(
                        Op::AccessChain,
                        Some(wg_u32_ptr_ty),
                        Some(p),
                        vec![Operand::IdRef(grid_var), Operand::IdRef(idx_const)],
                    ));
                    let v = ctx.module.fresh_id();
                    rewritten.push(Instruction::new(
                        Op::Load,
                        Some(uint_ty),
                        Some(v),
                        vec![Operand::IdRef(p)],
                    ));
                    loaded[i] = v;
                }
                let mut ops = vec![
                    Operand::IdRef(loaded[0]),
                    Operand::IdRef(loaded[1]),
                    Operand::IdRef(loaded[2]),
                ];
                if let Some(payload_var) = ctx.task_payload_var {
                    ops.push(Operand::IdRef(payload_var));
                }
                rewritten.push(Instruction::new(Op::EmitMeshTasksEXT, None, None, ops));
                continue;
            }
            rewritten.push(inst);
        }
        ctx.module.functions[entry_idx].blocks[bi].instructions = rewritten;
    }
    Ok(())
}

struct MeshOutputs {
    topology: MeshTopology,
    max_vertices: u32,
    max_primitives: u32,
    per_vertex_var: Word,
    has_point_size: bool,
    prim_indices_var: Word,
    prim_indices_elem_ty: Word,
    cull_var: Option<Word>,
    layer_var: Option<Word>,
    viewport_var: Option<Word>,
    prim_id_var: Option<Word>,
    vertex_loc_vars: HashMap<u32, (Word, Word)>,    // loc -> (var, elem_ty)
    primitive_loc_vars: HashMap<u32, (Word, Word)>, // loc -> (var, elem_ty)
}

impl MeshOutputs {
    fn new(ctx: &mut Ctx, meta: &MeshStageMeta, has_point_size: bool) -> Self {
        let v4f = ctx.ty_vecf(4);
        let float_ty = ctx.ty_float();
        let uint_ty = ctx.ty_uint();

        // `gl_MeshPerVertexEXT` Block struct array: `{ Position, [PointSize] }`.
        let per_vert_struct = ctx.module.fresh_id();
        let mut members = vec![Operand::IdRef(v4f)];
        if has_point_size {
            members.push(Operand::IdRef(float_ty));
        }
        ctx.new_globals
            .push(type_inst(Op::TypeStruct, per_vert_struct, members));
        ctx.module.annotations.push(Instruction::new(
            Op::Decorate,
            None,
            None,
            vec![
                Operand::IdRef(per_vert_struct),
                Operand::Decoration(Decoration::Block),
            ],
        ));
        ctx.module.annotations.push(Instruction::new(
            Op::MemberDecorate,
            None,
            None,
            vec![
                Operand::IdRef(per_vert_struct),
                Operand::LiteralBit32(0),
                Operand::Decoration(Decoration::BuiltIn),
                Operand::BuiltIn(BuiltIn::Position),
            ],
        ));
        if has_point_size {
            ctx.module.annotations.push(Instruction::new(
                Op::MemberDecorate,
                None,
                None,
                vec![
                    Operand::IdRef(per_vert_struct),
                    Operand::LiteralBit32(1),
                    Operand::Decoration(Decoration::BuiltIn),
                    Operand::BuiltIn(BuiltIn::PointSize),
                ],
            ));
        }
        let per_vert_arr = ctx.ty_array(per_vert_struct, meta.max_vertices);
        let per_vert_ptr = ctx.ty_ptr(StorageClass::Output, per_vert_arr);
        let per_vertex_var = ctx.module.fresh_id();
        ctx.new_globals.push(Instruction::new(
            Op::Variable,
            Some(per_vert_ptr),
            Some(per_vertex_var),
            vec![Operand::StorageClass(StorageClass::Output)],
        ));
        ctx.interface.push(per_vertex_var);

        let (prim_indices_elem_ty, indices_builtin) = match meta.topology {
            MeshTopology::Point => (uint_ty, BuiltIn::PrimitivePointIndicesEXT),
            MeshTopology::Line => (ctx.ty_vec_uint(2), BuiltIn::PrimitiveLineIndicesEXT),
            MeshTopology::Triangle => (ctx.ty_vec_uint(3), BuiltIn::PrimitiveTriangleIndicesEXT),
        };
        let indices_arr = ctx.ty_array(prim_indices_elem_ty, meta.max_primitives);
        let indices_ptr = ctx.ty_ptr(StorageClass::Output, indices_arr);
        let prim_indices_var = ctx.module.fresh_id();
        ctx.new_globals.push(Instruction::new(
            Op::Variable,
            Some(indices_ptr),
            Some(prim_indices_var),
            vec![Operand::StorageClass(StorageClass::Output)],
        ));
        decorate_builtin(&mut ctx.module, prim_indices_var, indices_builtin);
        ctx.interface.push(prim_indices_var);

        Self {
            topology: meta.topology,
            max_vertices: meta.max_vertices,
            max_primitives: meta.max_primitives,
            per_vertex_var,
            has_point_size,
            prim_indices_var,
            prim_indices_elem_ty,
            cull_var: None,
            layer_var: None,
            viewport_var: None,
            prim_id_var: None,
            vertex_loc_vars: HashMap::new(),
            primitive_loc_vars: HashMap::new(),
        }
    }

    fn ensure_cull_var(&mut self, ctx: &mut Ctx) -> Word {
        if let Some(v) = self.cull_var {
            return v;
        }
        let bool_ty = ctx.ty_bool();
        let arr_ty = ctx.ty_array(bool_ty, self.max_primitives);
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, arr_ty);
        let var = ctx.module.fresh_id();
        ctx.new_globals.push(Instruction::new(
            Op::Variable,
            Some(ptr_ty),
            Some(var),
            vec![Operand::StorageClass(StorageClass::Output)],
        ));
        decorate_with(&mut ctx.module, var, Decoration::PerPrimitiveEXT);
        decorate_builtin(&mut ctx.module, var, BuiltIn::CullPrimitiveEXT);
        ctx.interface.push(var);
        self.cull_var = Some(var);
        var
    }

    fn ensure_layer_var(&mut self, ctx: &mut Ctx) -> Word {
        if let Some(v) = self.layer_var {
            return v;
        }
        let sint_ty = ctx.ty_sint();
        let arr_ty = ctx.ty_array(sint_ty, self.max_primitives);
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, arr_ty);
        let var = ctx.module.fresh_id();
        ctx.new_globals.push(Instruction::new(
            Op::Variable,
            Some(ptr_ty),
            Some(var),
            vec![Operand::StorageClass(StorageClass::Output)],
        ));
        decorate_with(&mut ctx.module, var, Decoration::PerPrimitiveEXT);
        decorate_builtin(&mut ctx.module, var, BuiltIn::Layer);
        ctx.interface.push(var);
        self.layer_var = Some(var);
        var
    }

    fn ensure_viewport_var(&mut self, ctx: &mut Ctx) -> Word {
        if let Some(v) = self.viewport_var {
            return v;
        }
        let sint_ty = ctx.ty_sint();
        let arr_ty = ctx.ty_array(sint_ty, self.max_primitives);
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, arr_ty);
        let var = ctx.module.fresh_id();
        ctx.new_globals.push(Instruction::new(
            Op::Variable,
            Some(ptr_ty),
            Some(var),
            vec![Operand::StorageClass(StorageClass::Output)],
        ));
        decorate_with(&mut ctx.module, var, Decoration::PerPrimitiveEXT);
        decorate_builtin(&mut ctx.module, var, BuiltIn::ViewportIndex);
        ctx.interface.push(var);
        self.viewport_var = Some(var);
        var
    }

    fn ensure_prim_id_var(&mut self, ctx: &mut Ctx) -> Word {
        if let Some(v) = self.prim_id_var {
            return v;
        }
        let uint_ty = ctx.ty_uint();
        let arr_ty = ctx.ty_array(uint_ty, self.max_primitives);
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, arr_ty);
        let var = ctx.module.fresh_id();
        ctx.new_globals.push(Instruction::new(
            Op::Variable,
            Some(ptr_ty),
            Some(var),
            vec![Operand::StorageClass(StorageClass::Output)],
        ));
        decorate_with(&mut ctx.module, var, Decoration::PerPrimitiveEXT);
        decorate_builtin(&mut ctx.module, var, BuiltIn::PrimitiveId);
        ctx.interface.push(var);
        self.prim_id_var = Some(var);
        var
    }

    fn ensure_vertex_loc_var(
        &mut self,
        ctx: &mut Ctx,
        defs: &HashMap<Word, Instruction>,
        loc: u32,
        src_ty: Word,
        meta: &MeshStageMeta,
    ) -> (Word, Word) {
        if let Some(&entry) = self.vertex_loc_vars.get(&loc) {
            return entry;
        }
        let elem_ty = mesh_varying_interface_type(ctx, defs, src_ty);
        let arr_ty = ctx.ty_array(elem_ty, self.max_vertices);
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, arr_ty);
        let var = ctx.module.fresh_id();
        ctx.new_globals.push(Instruction::new(
            Op::Variable,
            Some(ptr_ty),
            Some(var),
            vec![Operand::StorageClass(StorageClass::Output)],
        ));
        decorate_location(&mut ctx.module, var, loc);
        if let Some(member) = meta
            .vertex_outputs
            .iter()
            .find(|m| m.kind == MeshOutputKind::VertexVarying(loc))
        {
            if member.interpolation.flat {
                decorate_flat(&mut ctx.module, var);
            }
            if member.interpolation.no_perspective {
                decorate_with(&mut ctx.module, var, Decoration::NoPerspective);
            }
        }
        ctx.interface.push(var);
        self.vertex_loc_vars.insert(loc, (var, elem_ty));
        (var, elem_ty)
    }

    fn ensure_primitive_loc_var(
        &mut self,
        ctx: &mut Ctx,
        defs: &HashMap<Word, Instruction>,
        loc: u32,
        src_ty: Word,
    ) -> (Word, Word) {
        if let Some(&entry) = self.primitive_loc_vars.get(&loc) {
            return entry;
        }
        let elem_ty = mesh_varying_interface_type(ctx, defs, src_ty);
        let arr_ty = ctx.ty_array(elem_ty, self.max_primitives);
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, arr_ty);
        let var = ctx.module.fresh_id();
        ctx.new_globals.push(Instruction::new(
            Op::Variable,
            Some(ptr_ty),
            Some(var),
            vec![Operand::StorageClass(StorageClass::Output)],
        ));
        decorate_with(&mut ctx.module, var, Decoration::PerPrimitiveEXT);
        decorate_location(&mut ctx.module, var, loc);
        ctx.interface.push(var);
        self.primitive_loc_vars.insert(loc, (var, elem_ty));
        (var, elem_ty)
    }

    fn store_position(
        &self,
        ctx: &mut Ctx,
        vidx: Word,
        pos_val: Word,
        out: &mut Vec<Instruction>,
    ) {
        let v4f = ctx.ty_vecf(4);
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, v4f);
        let c0 = ctx.const_uint(0);
        let p = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::AccessChain,
            Some(ptr_ty),
            Some(p),
            vec![
                Operand::IdRef(self.per_vertex_var),
                Operand::IdRef(vidx),
                Operand::IdRef(c0),
            ],
        ));
        out.push(Instruction::new(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(p), Operand::IdRef(pos_val)],
        ));
    }

    fn store_point_size(
        &self,
        ctx: &mut Ctx,
        vidx: Word,
        psize_val: Word,
        out: &mut Vec<Instruction>,
    ) {
        if !self.has_point_size {
            return;
        }
        let float_ty = ctx.ty_float();
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, float_ty);
        let c1 = ctx.const_uint(1);
        let p = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::AccessChain,
            Some(ptr_ty),
            Some(p),
            vec![
                Operand::IdRef(self.per_vertex_var),
                Operand::IdRef(vidx),
                Operand::IdRef(c1),
            ],
        ));
        out.push(Instruction::new(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(p), Operand::IdRef(psize_val)],
        ));
    }

    fn store_flat_index(
        &self,
        ctx: &mut Ctx,
        flat_idx: Word,
        vidx: Word,
        out: &mut Vec<Instruction>,
    ) {
        let uint_ty = ctx.ty_uint();
        let out_u32_ptr = ctx.ty_ptr(StorageClass::Output, uint_ty);
        match self.topology {
            MeshTopology::Point => {
                let p = ctx.module.fresh_id();
                out.push(Instruction::new(
                    Op::AccessChain,
                    Some(out_u32_ptr),
                    Some(p),
                    vec![Operand::IdRef(self.prim_indices_var), Operand::IdRef(flat_idx)],
                ));
                out.push(Instruction::new(
                    Op::Store,
                    None,
                    None,
                    vec![Operand::IdRef(p), Operand::IdRef(vidx)],
                ));
            }
            MeshTopology::Line | MeshTopology::Triangle => {
                let stride = ctx.const_uint(self.topology.vertices_per_primitive());
                let prim_idx = ctx.module.fresh_id();
                out.push(Instruction::new(
                    Op::UDiv,
                    Some(uint_ty),
                    Some(prim_idx),
                    vec![Operand::IdRef(flat_idx), Operand::IdRef(stride)],
                ));
                let corner = ctx.module.fresh_id();
                out.push(Instruction::new(
                    Op::UMod,
                    Some(uint_ty),
                    Some(corner),
                    vec![Operand::IdRef(flat_idx), Operand::IdRef(stride)],
                ));
                let p = ctx.module.fresh_id();
                out.push(Instruction::new(
                    Op::AccessChain,
                    Some(out_u32_ptr),
                    Some(p),
                    vec![
                        Operand::IdRef(self.prim_indices_var),
                        Operand::IdRef(prim_idx),
                        Operand::IdRef(corner),
                    ],
                ));
                out.push(Instruction::new(
                    Op::Store,
                    None,
                    None,
                    vec![Operand::IdRef(p), Operand::IdRef(vidx)],
                ));
            }
        }
    }
}

fn emit_clamped_set_mesh_outputs(
    ctx: &mut Ctx,
    vc_var: Word,
    pc_var: Word,
    max_v: u32,
    max_p: u32,
    out: &mut Vec<Instruction>,
) {
    let uint_ty = ctx.ty_uint();
    let bool_ty = ctx.ty_bool();
    let wg_u32_ptr = ctx.ty_ptr(StorageClass::Workgroup, uint_ty);
    emit_workgroup_barrier(ctx, out);
    let raw_vc = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::Load,
        Some(uint_ty),
        Some(raw_vc),
        vec![Operand::IdRef(vc_var)],
    ));
    let raw_pc = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::Load,
        Some(uint_ty),
        Some(raw_pc),
        vec![Operand::IdRef(pc_var)],
    ));
    let c_max_v = ctx.const_uint(max_v);
    let c_max_p = ctx.const_uint(max_p);
    let vc_in = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::ULessThanEqual,
        Some(bool_ty),
        Some(vc_in),
        vec![Operand::IdRef(raw_vc), Operand::IdRef(c_max_v)],
    ));
    let vc = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::Select,
        Some(uint_ty),
        Some(vc),
        vec![Operand::IdRef(vc_in), Operand::IdRef(raw_vc), Operand::IdRef(c_max_v)],
    ));
    let pc_in = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::ULessThanEqual,
        Some(bool_ty),
        Some(pc_in),
        vec![Operand::IdRef(raw_pc), Operand::IdRef(c_max_p)],
    ));
    let pc = ctx.module.fresh_id();
    out.push(Instruction::new(
        Op::Select,
        Some(uint_ty),
        Some(pc),
        vec![Operand::IdRef(pc_in), Operand::IdRef(raw_pc), Operand::IdRef(c_max_p)],
    ));
    let _ = wg_u32_ptr;
    out.push(Instruction::new(
        Op::SetMeshOutputsEXT,
        None,
        None,
        vec![Operand::IdRef(vc), Operand::IdRef(pc)],
    ));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SetOutputsPlacement {
    /// No count call present -> emit `OpSetMeshOutputsEXT 0 0` at entry.
    ZeroAtEntry,
    /// Count call(s) appear unconditionally in block 0 before any output write -> emit
    /// barrier + `OpSetMeshOutputsEXT` immediately after the last count call in block 0.
    AfterBlock0Index(usize),
    /// Count call(s) appear in a pre-write selection arm whose merge block dominates all writes
    /// -> emit barrier + `OpSetMeshOutputsEXT` at the start of that merge block (after Phis).
    StartOfBlock(usize),
    /// General fallback when count is set after some mesh output write -> emit
    /// `OpSetMeshOutputsEXT max_v max_p` at entry and cull `[pc .. max_p)` via `CullPrimitiveEXT`.
    MaxAtEntryCullAtExit,
}

fn plan_set_mesh_outputs(
    func: &Function,
    names: &HashMap<Word, String>,
) -> SetOutputsPlacement {
    let mut count_sites: Vec<(usize, usize)> = Vec::new();
    let mut write_sites: Vec<(usize, usize)> = Vec::new();
    for (bi, blk) in func.blocks.iter().enumerate() {
        for (ii, inst) in blk.instructions.iter().enumerate() {
            if inst.class.opcode != Op::FunctionCall {
                continue;
            }
            let Some(Operand::IdRef(callee)) = inst.operands.first() else {
                continue;
            };
            let Some(name) = names.get(callee) else {
                continue;
            };
            if is_mesh_count_setter(name) {
                count_sites.push((bi, ii));
            } else if is_mesh_output_setter(name) {
                write_sites.push((bi, ii));
            }
        }
    }
    if count_sites.is_empty() {
        return SetOutputsPlacement::ZeroAtEntry;
    }
    // Subcase A: all count sites are in block 0 and strictly precede all writes in block 0.
    if count_sites.iter().all(|&(bi, _)| bi == 0) {
        let last_count_ii = count_sites.iter().map(|&(_, ii)| ii).max().unwrap_or(0);
        let write_before = write_sites
            .iter()
            .any(|&(bi, ii)| bi == 0 && ii < last_count_ii);
        if !write_before {
            return SetOutputsPlacement::AfterBlock0Index(last_count_ii);
        }
    }
    // Subcase B: block 0 has an OpSelectionMerge %merge_label before any write, count calls live
    // only in blocks strictly before merge_bi, and all writes live in merge_bi or later blocks.
    let label_to_bi: HashMap<Word, usize> = func
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(bi, blk)| Some((blk.label.as_ref()?.result_id?, bi)))
        .collect();
    if let Some(b0) = func.blocks.first() {
        let write_in_b0 = write_sites.iter().any(|&(bi, _)| bi == 0);
        if !write_in_b0 {
            if let Some(merge_label) = b0.instructions.iter().find_map(|inst| {
                (inst.class.opcode == Op::SelectionMerge).then(|| match inst.operands.first() {
                    Some(Operand::IdRef(l)) => Some(*l),
                    _ => None,
                })?
            }) {
                if let Some(&merge_bi) = label_to_bi.get(&merge_label) {
                    let all_counts_before = count_sites.iter().all(|&(bi, _)| bi < merge_bi);
                    let all_writes_from_merge = write_sites.iter().all(|&(bi, _)| bi >= merge_bi);
                    if all_counts_before && all_writes_from_merge {
                        return SetOutputsPlacement::StartOfBlock(merge_bi);
                    }
                }
            }
        }
    }
    SetOutputsPlacement::MaxAtEntryCullAtExit
}

fn lower_mesh_stage(
    ctx: &mut Ctx,
    entry_idx: usize,
    kern: Option<&KernMeta>,
) -> Result<(), String> {
    let meta = kern
        .and_then(|k| k.mesh_meta.clone())
        .unwrap_or_default();
    let names = air_names(&ctx.module);
    let (defs, val_tys) = collect_defs_and_value_types(ctx, entry_idx);

    let has_point_size = meta
        .vertex_outputs
        .iter()
        .any(|m| m.kind == MeshOutputKind::PointSize)
        || ctx.module.functions[entry_idx]
            .blocks
            .iter()
            .flat_map(|b| b.instructions.iter())
            .any(|inst| {
                inst.class.opcode == Op::FunctionCall
                    && inst.operands.first().is_some_and(|op| match op {
                        Operand::IdRef(c) => names.get(c).is_some_and(|n| {
                            n.starts_with("air.set_mesh_point_size")
                                || n.starts_with("air.set_mesh_vertex_point_size")
                                || n.starts_with("air.set_point_size_mesh")
                        }),
                        _ => false,
                    })
            });

    let placement = plan_set_mesh_outputs(&ctx.module.functions[entry_idx], &names);
    let mut outputs = MeshOutputs::new(ctx, &meta, has_point_size);

    let uint_ty = ctx.ty_uint();
    let wg_u32_ptr = ctx.ty_ptr(StorageClass::Workgroup, uint_ty);
    let vc_var = ctx.module.fresh_id();
    let pc_var = ctx.module.fresh_id();
    if placement != SetOutputsPlacement::ZeroAtEntry {
        for var in [vc_var, pc_var] {
            ctx.new_globals.push(Instruction::new(
                Op::Variable,
                Some(wg_u32_ptr),
                Some(var),
                vec![Operand::StorageClass(StorageClass::Workgroup)],
            ));
            ctx.interface_buffer_var(var);
        }
    }

    let c_max_v = ctx.const_uint(meta.max_vertices);
    let c_max_p = ctx.const_uint(meta.max_primitives);
    let c0 = ctx.const_uint(0);
    let mut explicit_cull_written = false;

    let mut late_cull_return_blocks: Vec<usize> = Vec::new();
    for bi in 0..ctx.module.functions[entry_idx].blocks.len() {
        let old = ctx.module.functions[entry_idx].blocks[bi]
            .instructions
            .clone();
        let mut rewritten = Vec::with_capacity(old.len() + 16);

        // Placement: ZeroAtEntry or MaxAtEntryCullAtExit emits OpSetMeshOutputsEXT after OpVariables in block 0.
        let mut entry_emitted = false;
        let mut start_of_block_emitted = false;

        for (ii, inst) in old.into_iter().enumerate() {
            if bi == 0 && !entry_emitted && inst.class.opcode != Op::Variable {
                entry_emitted = true;
                match placement {
                    SetOutputsPlacement::ZeroAtEntry => {
                        rewritten.push(Instruction::new(
                            Op::SetMeshOutputsEXT,
                            None,
                            None,
                            vec![Operand::IdRef(c0), Operand::IdRef(c0)],
                        ));
                    }
                    SetOutputsPlacement::MaxAtEntryCullAtExit => {
                        rewritten.push(Instruction::new(
                            Op::SetMeshOutputsEXT,
                            None,
                            None,
                            vec![Operand::IdRef(c_max_v), Operand::IdRef(c_max_p)],
                        ));
                        let _ = outputs.ensure_cull_var(ctx);
                    }
                    _ => {}
                }
            }
            if placement == SetOutputsPlacement::StartOfBlock(bi)
                && !start_of_block_emitted
                && inst.class.opcode != Op::Phi
                && inst.class.opcode != Op::Variable
            {
                start_of_block_emitted = true;
                emit_clamped_set_mesh_outputs(
                    ctx,
                    vc_var,
                    pc_var,
                    meta.max_vertices,
                    meta.max_primitives,
                    &mut rewritten,
                );
            }

            if inst.class.opcode == Op::FunctionCall {
                if let Some(Operand::IdRef(callee)) = inst.operands.first() {
                    if let Some(name) = names.get(callee) {
                        if crate::air_intrinsics::is_object_mesh_intrinsic(name) {
                            let raw_args: Vec<Word> = inst
                                .operands
                                .iter()
                                .skip(1)
                                .filter_map(|o| match o {
                                    Operand::IdRef(id) => Some(*id),
                                    _ => None,
                                })
                                .collect();
                            let args = strip_optional_handle_arg(&raw_args, &defs, &val_tys);
                            if is_mesh_count_setter(name) {
                                if name == "air.set_mesh_outputs"
                                    || name.starts_with("air.set_mesh_outputs.")
                                {
                                    if args.len() >= 2 {
                                        let vc = coerce_to_uint(
                                            ctx,
                                            &defs,
                                            &val_tys,
                                            args[0],
                                            &mut rewritten,
                                        );
                                        let pc = coerce_to_uint(
                                            ctx,
                                            &defs,
                                            &val_tys,
                                            args[1],
                                            &mut rewritten,
                                        );
                                        rewritten.push(Instruction::new(
                                            Op::Store,
                                            None,
                                            None,
                                            vec![Operand::IdRef(vc_var), Operand::IdRef(vc)],
                                        ));
                                        rewritten.push(Instruction::new(
                                            Op::Store,
                                            None,
                                            None,
                                            vec![Operand::IdRef(pc_var), Operand::IdRef(pc)],
                                        ));
                                    }
                                } else if let Some(&pc_raw) = args.first() {
                                    let pc = coerce_to_uint(
                                        ctx,
                                        &defs,
                                        &val_tys,
                                        pc_raw,
                                        &mut rewritten,
                                    );
                                    rewritten.push(Instruction::new(
                                        Op::Store,
                                        None,
                                        None,
                                        vec![Operand::IdRef(vc_var), Operand::IdRef(c_max_v)],
                                    ));
                                    rewritten.push(Instruction::new(
                                        Op::Store,
                                        None,
                                        None,
                                        vec![Operand::IdRef(pc_var), Operand::IdRef(pc)],
                                    ));
                                }
                                if placement == SetOutputsPlacement::AfterBlock0Index(ii) && bi == 0
                                {
                                    emit_clamped_set_mesh_outputs(
                                        ctx,
                                        vc_var,
                                        pc_var,
                                        meta.max_vertices,
                                        meta.max_primitives,
                                        &mut rewritten,
                                    );
                                }
                                continue;
                            }

                            lower_mesh_output_call(
                                ctx,
                                name,
                                args,
                                &defs,
                                &val_tys,
                                &meta,
                                &mut outputs,
                                &mut explicit_cull_written,
                                &mut rewritten,
                            )?;
                            continue;
                        }
                    }
                }
            }

            if inst.class.opcode == Op::Return
                && placement == SetOutputsPlacement::MaxAtEntryCullAtExit
            {
                late_cull_return_blocks.push(bi);
            }
            rewritten.push(inst);
        }
        ctx.module.functions[entry_idx].blocks[bi].instructions = rewritten;
    }

    if !late_cull_return_blocks.is_empty() {
        inject_late_primitive_cull_loops(
            ctx,
            entry_idx,
            &late_cull_return_blocks,
            pc_var,
            &mut outputs,
            explicit_cull_written,
        );
    }
    Ok(())
}

/// Replace each `OpReturn` in `return_blocks` with a structured write-only loop that culls every
/// primitive `p >= pc` (and initializes `CullPrimitiveEXT[p] = false` for `p < pc` when the shader
/// did not explicitly write `CullPrimitiveEXT`), never loading from write-only `MeshEXT` Outputs.
fn inject_late_primitive_cull_loops(
    ctx: &mut Ctx,
    entry_idx: usize,
    return_blocks: &[usize],
    pc_var: Word,
    outputs: &mut MeshOutputs,
    explicit_cull_written: bool,
) {
    let uint_ty = ctx.ty_uint();
    let bool_ty = ctx.ty_bool();
    let cull_var = outputs.ensure_cull_var(ctx);
    let out_bool_ptr = ctx.ty_ptr(StorageClass::Output, bool_ty);
    let out_idx_ptr = ctx.ty_ptr(StorageClass::Output, outputs.prim_indices_elem_ty);
    let zero_idx_val = ctx.const_null(outputs.prim_indices_elem_ty);
    let bool_ty = ctx.ty_bool();
    let c_true = ctx.const_bool_of(bool_ty, true);
    let c_false = ctx.const_bool_of(bool_ty, false);
    let c_max_p = ctx.const_uint(outputs.max_primitives);
    let total = ctx.kernel_local_size[0]
        .saturating_mul(ctx.kernel_local_size[1])
        .saturating_mul(ctx.kernel_local_size[2])
        .max(1);
    let c_total = ctx.const_uint(total);

    let existing_lid_var = ctx.module.annotations.iter().find_map(|ann| {
        if ann.class.opcode == Op::Decorate
            && ann.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn))
            && ann.operands.get(2) == Some(&Operand::BuiltIn(BuiltIn::LocalInvocationIndex))
        {
            match ann.operands.first() {
                Some(Operand::IdRef(id)) => Some(*id),
                _ => None,
            }
        } else {
            None
        }
    });
    let lid_var = if let Some(var) = existing_lid_var {
        var
    } else {
        let lid_ptr_ty = ctx.ty_ptr(StorageClass::Input, uint_ty);
        let var = ctx.module.fresh_id();
        ctx.new_globals.push(Instruction::new(
            Op::Variable,
            Some(lid_ptr_ty),
            Some(var),
            vec![Operand::StorageClass(StorageClass::Input)],
        ));
        decorate_builtin(&mut ctx.module, var, BuiltIn::LocalInvocationIndex);
        ctx.interface.push(var);
        var
    };

    // Process in reverse block order so splicing new blocks preserves earlier block indices.
    for &bi in return_blocks.iter().rev() {
        let Some(pre_label) = ctx.module.functions[entry_idx].blocks[bi]
            .label
            .as_ref()
            .and_then(|l| l.result_id)
        else {
            continue;
        };
        let ret_pos = ctx.module.functions[entry_idx].blocks[bi]
            .instructions
            .iter()
            .position(|i| i.class.opcode == Op::Return);
        let Some(ret_pos) = ret_pos else { continue };

        let hdr_lbl = ctx.module.fresh_id();
        let body_lbl = ctx.module.fresh_id();
        let cull_lbl = ctx.module.fresh_id();
        let keep_lbl = (!explicit_cull_written).then(|| ctx.module.fresh_id());
        let merge_lbl = ctx.module.fresh_id();
        let cont_lbl = ctx.module.fresh_id();
        let after_lbl = ctx.module.fresh_id();

        let mut pre_tail = Vec::new();
        emit_workgroup_barrier(ctx, &mut pre_tail);
        let pc = ctx.module.fresh_id();
        pre_tail.push(Instruction::new(
            Op::Load,
            Some(uint_ty),
            Some(pc),
            vec![Operand::IdRef(pc_var)],
        ));
        let lid = ctx.module.fresh_id();
        pre_tail.push(Instruction::new(
            Op::Load,
            Some(uint_ty),
            Some(lid),
            vec![Operand::IdRef(lid_var)],
        ));
        pre_tail.push(Instruction::new(
            Op::Branch,
            None,
            None,
            vec![Operand::IdRef(hdr_lbl)],
        ));
        ctx.module.functions[entry_idx].blocks[bi]
            .instructions
            .splice(ret_pos..=ret_pos, pre_tail);

        let p_phi = ctx.module.fresh_id();
        let p_next = ctx.module.fresh_id();
        let in_bounds = ctx.module.fresh_id();
        let hdr_block = Block {
            label: Some(Instruction::new(Op::Label, None, Some(hdr_lbl), vec![])),
            instructions: vec![
                Instruction::new(
                    Op::Phi,
                    Some(uint_ty),
                    Some(p_phi),
                    vec![
                        Operand::IdRef(lid),
                        Operand::IdRef(pre_label),
                        Operand::IdRef(p_next),
                        Operand::IdRef(cont_lbl),
                    ],
                ),
                Instruction::new(
                    Op::ULessThan,
                    Some(bool_ty),
                    Some(in_bounds),
                    vec![Operand::IdRef(p_phi), Operand::IdRef(c_max_p)],
                ),
                Instruction::new(
                    Op::LoopMerge,
                    None,
                    None,
                    vec![
                        Operand::IdRef(after_lbl),
                        Operand::IdRef(cont_lbl),
                        Operand::LoopControl(spirv::LoopControl::NONE),
                    ],
                ),
                Instruction::new(
                    Op::BranchConditional,
                    None,
                    None,
                    vec![
                        Operand::IdRef(in_bounds),
                        Operand::IdRef(body_lbl),
                        Operand::IdRef(after_lbl),
                    ],
                ),
            ],
        };

        let past_pc = ctx.module.fresh_id();
        let false_target = keep_lbl.unwrap_or(merge_lbl);
        let body_insts = vec![
            Instruction::new(
                Op::UGreaterThanEqual,
                Some(bool_ty),
                Some(past_pc),
                vec![Operand::IdRef(p_phi), Operand::IdRef(pc)],
            ),
            Instruction::new(
                Op::SelectionMerge,
                None,
                None,
                vec![
                    Operand::IdRef(merge_lbl),
                    Operand::SelectionControl(spirv::SelectionControl::NONE),
                ],
            ),
            Instruction::new(
                Op::BranchConditional,
                None,
                None,
                vec![
                    Operand::IdRef(past_pc),
                    Operand::IdRef(cull_lbl),
                    Operand::IdRef(false_target),
                ],
            ),
        ];
        let body_block = Block {
            label: Some(Instruction::new(Op::Label, None, Some(body_lbl), vec![])),
            instructions: body_insts,
        };

        let cp = ctx.module.fresh_id();
        let ip = ctx.module.fresh_id();
        let cull_block = Block {
            label: Some(Instruction::new(Op::Label, None, Some(cull_lbl), vec![])),
            instructions: vec![
                Instruction::new(
                    Op::AccessChain,
                    Some(out_bool_ptr),
                    Some(cp),
                    vec![Operand::IdRef(cull_var), Operand::IdRef(p_phi)],
                ),
                Instruction::new(
                    Op::Store,
                    None,
                    None,
                    vec![Operand::IdRef(cp), Operand::IdRef(c_true)],
                ),
                Instruction::new(
                    Op::AccessChain,
                    Some(out_idx_ptr),
                    Some(ip),
                    vec![Operand::IdRef(outputs.prim_indices_var), Operand::IdRef(p_phi)],
                ),
                Instruction::new(
                    Op::Store,
                    None,
                    None,
                    vec![Operand::IdRef(ip), Operand::IdRef(zero_idx_val)],
                ),
                Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(merge_lbl)]),
            ],
        };

        let keep_block = keep_lbl.map(|kl| {
            let kcp = ctx.module.fresh_id();
            Block {
                label: Some(Instruction::new(Op::Label, None, Some(kl), vec![])),
                instructions: vec![
                    Instruction::new(
                        Op::AccessChain,
                        Some(out_bool_ptr),
                        Some(kcp),
                        vec![Operand::IdRef(cull_var), Operand::IdRef(p_phi)],
                    ),
                    Instruction::new(
                        Op::Store,
                        None,
                        None,
                        vec![Operand::IdRef(kcp), Operand::IdRef(c_false)],
                    ),
                    Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(merge_lbl)]),
                ],
            }
        });

        let merge_block = Block {
            label: Some(Instruction::new(Op::Label, None, Some(merge_lbl), vec![])),
            instructions: vec![Instruction::new(
                Op::Branch,
                None,
                None,
                vec![Operand::IdRef(cont_lbl)],
            )],
        };

        let cont_block = Block {
            label: Some(Instruction::new(Op::Label, None, Some(cont_lbl), vec![])),
            instructions: vec![
                Instruction::new(
                    Op::IAdd,
                    Some(uint_ty),
                    Some(p_next),
                    vec![Operand::IdRef(p_phi), Operand::IdRef(c_total)],
                ),
                Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(hdr_lbl)]),
            ],
        };

        let after_block = Block {
            label: Some(Instruction::new(Op::Label, None, Some(after_lbl), vec![])),
            instructions: vec![Instruction::new(Op::Return, None, None, vec![])],
        };

        let mut new_blocks = vec![hdr_block, body_block, cull_block];
        if let Some(kb) = keep_block {
            new_blocks.push(kb);
        }
        new_blocks.extend([merge_block, cont_block, after_block]);
        ctx.module.functions[entry_idx]
            .blocks
            .splice((bi + 1)..(bi + 1), new_blocks);
    }
}

fn lower_mesh_output_call(
    ctx: &mut Ctx,
    name: &str,
    args: &[Word],
    defs: &HashMap<Word, Instruction>,
    val_tys: &HashMap<Word, Word>,
    meta: &MeshStageMeta,
    outputs: &mut MeshOutputs,
    explicit_cull_written: &mut bool,
    out: &mut Vec<Instruction>,
) -> Result<(), String> {
    if name == "air.set_mesh_index"
        || name.starts_with("air.set_mesh_index.")
        || name == "air.set_index_mesh"
        || name.starts_with("air.set_index_mesh.")
    {
        if args.len() < 2 {
            return Err(format!("{name} expects at least 2 operands"));
        }
        let flat_idx = coerce_to_uint(ctx, defs, val_tys, args[0], out);
        let vidx = coerce_to_uint(ctx, defs, val_tys, args[1], out);
        outputs.store_flat_index(ctx, flat_idx, vidx, out);
        return Ok(());
    }
    if name == "air.set_mesh_primitive_indices"
        || name.starts_with("air.set_mesh_primitive_indices.")
    {
        if args.len() < 2 {
            return Err(format!("{name} expects at least 2 operands"));
        }
        let pidx = coerce_to_uint(ctx, defs, val_tys, args[0], out);
        let val = args[1];
        let src_ty = val_tys
            .get(&val)
            .copied()
            .unwrap_or(outputs.prim_indices_elem_ty);
        let coerced = coerce_store_value(ctx, defs, val, src_ty, outputs.prim_indices_elem_ty, out);
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, outputs.prim_indices_elem_ty);
        let p = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::AccessChain,
            Some(ptr_ty),
            Some(p),
            vec![
                Operand::IdRef(outputs.prim_indices_var),
                Operand::IdRef(pidx),
            ],
        ));
        out.push(Instruction::new(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(p), Operand::IdRef(coerced)],
        ));
        return Ok(());
    }
    if name == "air.set_mesh_position"
        || name.starts_with("air.set_mesh_position.")
        || name == "air.set_mesh_vertex_position"
        || name.starts_with("air.set_mesh_vertex_position.")
        || name == "air.set_position_mesh"
        || name.starts_with("air.set_position_mesh.")
    {
        if args.len() < 2 {
            return Err(format!("{name} expects at least 2 operands"));
        }
        let vidx = coerce_to_uint(ctx, defs, val_tys, args[0], out);
        outputs.store_position(ctx, vidx, args[1], out);
        return Ok(());
    }
    if name == "air.set_mesh_point_size"
        || name.starts_with("air.set_mesh_point_size.")
        || name == "air.set_mesh_vertex_point_size"
        || name.starts_with("air.set_mesh_vertex_point_size.")
        || name == "air.set_point_size_mesh"
        || name.starts_with("air.set_point_size_mesh.")
    {
        if args.len() < 2 {
            return Err(format!("{name} expects at least 2 operands"));
        }
        let vidx = coerce_to_uint(ctx, defs, val_tys, args[0], out);
        outputs.store_point_size(ctx, vidx, args[1], out);
        return Ok(());
    }
    if name == "air.set_mesh_primitive_culled"
        || name.starts_with("air.set_mesh_primitive_culled.")
        || name == "air.set_mesh_cull_primitive"
        || name.starts_with("air.set_mesh_cull_primitive.")
        || name == "air.set_primitive_culled_mesh"
        || name.starts_with("air.set_primitive_culled_mesh.")
    {
        if args.len() < 2 {
            return Err(format!("{name} expects at least 2 operands"));
        }
        *explicit_cull_written = true;
        let pidx = coerce_to_uint(ctx, defs, val_tys, args[0], out);
        let culled = coerce_to_bool(ctx, defs, val_tys, args[1], out);
        let cull_var = outputs.ensure_cull_var(ctx);
        let bool_ty = ctx.ty_bool();
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, bool_ty);
        let p = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::AccessChain,
            Some(ptr_ty),
            Some(p),
            vec![Operand::IdRef(cull_var), Operand::IdRef(pidx)],
        ));
        out.push(Instruction::new(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(p), Operand::IdRef(culled)],
        ));
        return Ok(());
    }
    if name == "air.set_mesh_render_target_array_index"
        || name.starts_with("air.set_mesh_render_target_array_index.")
        || name == "air.set_mesh_layer"
        || name.starts_with("air.set_mesh_layer.")
        || name == "air.set_render_target_array_index_mesh"
        || name.starts_with("air.set_render_target_array_index_mesh.")
    {
        if args.len() < 2 {
            return Err(format!("{name} expects at least 2 operands"));
        }
        let pidx = coerce_to_uint(ctx, defs, val_tys, args[0], out);
        let layer = coerce_to_sint(ctx, defs, val_tys, args[1], out);
        let layer_var = outputs.ensure_layer_var(ctx);
        let sint_ty = ctx.ty_sint();
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, sint_ty);
        let p = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::AccessChain,
            Some(ptr_ty),
            Some(p),
            vec![Operand::IdRef(layer_var), Operand::IdRef(pidx)],
        ));
        out.push(Instruction::new(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(p), Operand::IdRef(layer)],
        ));
        return Ok(());
    }
    if name == "air.set_mesh_viewport_array_index"
        || name.starts_with("air.set_mesh_viewport_array_index.")
        || name == "air.set_mesh_viewport_index"
        || name.starts_with("air.set_mesh_viewport_index.")
        || name == "air.set_viewport_array_index_mesh"
        || name.starts_with("air.set_viewport_array_index_mesh.")
    {
        if args.len() < 2 {
            return Err(format!("{name} expects at least 2 operands"));
        }
        let pidx = coerce_to_uint(ctx, defs, val_tys, args[0], out);
        let vp = coerce_to_sint(ctx, defs, val_tys, args[1], out);
        let vp_var = outputs.ensure_viewport_var(ctx);
        let sint_ty = ctx.ty_sint();
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, sint_ty);
        let p = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::AccessChain,
            Some(ptr_ty),
            Some(p),
            vec![Operand::IdRef(vp_var), Operand::IdRef(pidx)],
        ));
        out.push(Instruction::new(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(p), Operand::IdRef(vp)],
        ));
        return Ok(());
    }
    if name == "air.set_mesh_primitive_id"
        || name.starts_with("air.set_mesh_primitive_id.")
        || name == "air.set_primitive_id_mesh"
        || name.starts_with("air.set_primitive_id_mesh.")
    {
        if args.len() < 2 {
            return Err(format!("{name} expects at least 2 operands"));
        }
        let pidx = coerce_to_uint(ctx, defs, val_tys, args[0], out);
        let pid = coerce_to_uint(ctx, defs, val_tys, args[1], out);
        let pid_var = outputs.ensure_prim_id_var(ctx);
        let uint_ty = ctx.ty_uint();
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, uint_ty);
        let p = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::AccessChain,
            Some(ptr_ty),
            Some(p),
            vec![Operand::IdRef(pid_var), Operand::IdRef(pidx)],
        ));
        out.push(Instruction::new(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(p), Operand::IdRef(pid)],
        ));
        return Ok(());
    }
    if name == "air.set_vertex_data_mesh" || name.starts_with("air.set_vertex_data_mesh.") {
        if args.len() < 3 {
            return Err(format!("{name} expects (attr_idx, vertex_idx, value)"));
        }
        let attr_idx = extract_const_u32(defs, args[0])
            .ok_or_else(|| format!("{name} requires a constant vertex attribute index"))?;
        let vidx = coerce_to_uint(ctx, defs, val_tys, args[1], out);
        let val = args[2];
        let src_ty = val_tys
            .get(&val)
            .copied()
            .ok_or_else(|| format!("{name} value operand has no type"))?;
        let loc = meta
            .vertex_outputs
            .iter()
            .find_map(|m| match m.kind {
                MeshOutputKind::VertexVarying(l) if m.member_index == attr_idx => Some(l),
                _ => None,
            })
            .unwrap_or(attr_idx);
        let (var, elem_ty) = outputs.ensure_vertex_loc_var(ctx, defs, loc, src_ty, meta);
        let coerced = coerce_store_value(ctx, defs, val, src_ty, elem_ty, out);
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, elem_ty);
        let p = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::AccessChain,
            Some(ptr_ty),
            Some(p),
            vec![Operand::IdRef(var), Operand::IdRef(vidx)],
        ));
        out.push(Instruction::new(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(p), Operand::IdRef(coerced)],
        ));
        return Ok(());
    }
    if name == "air.set_primitive_data_mesh" || name.starts_with("air.set_primitive_data_mesh.") {
        if args.len() < 3 {
            return Err(format!("{name} expects (attr_idx, primitive_idx, value)"));
        }
        let attr_idx = extract_const_u32(defs, args[0])
            .ok_or_else(|| format!("{name} requires a constant primitive attribute index"))?;
        let pidx = coerce_to_uint(ctx, defs, val_tys, args[1], out);
        let val = args[2];
        let src_ty = val_tys
            .get(&val)
            .copied()
            .ok_or_else(|| format!("{name} value operand has no type"))?;
        let base_prim_loc = meta
            .vertex_outputs
            .iter()
            .filter_map(|m| match m.kind {
                MeshOutputKind::VertexVarying(l) => Some(l + 1),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let loc = meta
            .primitive_outputs
            .iter()
            .find_map(|m| match m.kind {
                MeshOutputKind::PrimitiveVarying(l) if m.member_index == attr_idx => Some(l),
                _ => None,
            })
            .unwrap_or(base_prim_loc + attr_idx);
        let (var, elem_ty) = outputs.ensure_primitive_loc_var(ctx, defs, loc, src_ty);
        let coerced = coerce_store_value(ctx, defs, val, src_ty, elem_ty, out);
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, elem_ty);
        let p = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::AccessChain,
            Some(ptr_ty),
            Some(p),
            vec![Operand::IdRef(var), Operand::IdRef(pidx)],
        ));
        out.push(Instruction::new(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(p), Operand::IdRef(coerced)],
        ));
        return Ok(());
    }
    if name == "air.set_mesh_vertex_output"
        || name.starts_with("air.set_mesh_vertex_output.")
        || name == "air.set_mesh_vertex_attribute"
        || name.starts_with("air.set_mesh_vertex_attribute.")
    {
        if args.len() < 3 {
            return Err(format!("{name} expects (vertex_idx, location, value)"));
        }
        let vidx = coerce_to_uint(ctx, defs, val_tys, args[0], out);
        let loc = extract_const_u32(defs, args[1]).ok_or_else(|| {
            format!("{name} requires a constant output location index")
        })?;
        let val = args[2];
        let src_ty = val_tys
            .get(&val)
            .copied()
            .ok_or_else(|| format!("{name} value operand has no type"))?;
        let (var, elem_ty) = outputs.ensure_vertex_loc_var(ctx, defs, loc, src_ty, meta);
        let coerced = coerce_store_value(ctx, defs, val, src_ty, elem_ty, out);
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, elem_ty);
        let p = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::AccessChain,
            Some(ptr_ty),
            Some(p),
            vec![Operand::IdRef(var), Operand::IdRef(vidx)],
        ));
        out.push(Instruction::new(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(p), Operand::IdRef(coerced)],
        ));
        return Ok(());
    }
    if name == "air.set_mesh_primitive_output"
        || name.starts_with("air.set_mesh_primitive_output.")
        || name == "air.set_mesh_primitive_attribute"
        || name.starts_with("air.set_mesh_primitive_attribute.")
    {
        if args.len() < 3 {
            return Err(format!("{name} expects (primitive_idx, location, value)"));
        }
        let pidx = coerce_to_uint(ctx, defs, val_tys, args[0], out);
        let loc = extract_const_u32(defs, args[1]).ok_or_else(|| {
            format!("{name} requires a constant output location index")
        })?;
        let val = args[2];
        let src_ty = val_tys
            .get(&val)
            .copied()
            .ok_or_else(|| format!("{name} value operand has no type"))?;
        let (var, elem_ty) = outputs.ensure_primitive_loc_var(ctx, defs, loc, src_ty);
        let coerced = coerce_store_value(ctx, defs, val, src_ty, elem_ty, out);
        let ptr_ty = ctx.ty_ptr(StorageClass::Output, elem_ty);
        let p = ctx.module.fresh_id();
        out.push(Instruction::new(
            Op::AccessChain,
            Some(ptr_ty),
            Some(p),
            vec![Operand::IdRef(var), Operand::IdRef(pidx)],
        ));
        out.push(Instruction::new(
            Op::Store,
            None,
            None,
            vec![Operand::IdRef(p), Operand::IdRef(coerced)],
        ));
        return Ok(());
    }
    if name == "air.set_mesh_vertex" || name.starts_with("air.set_mesh_vertex.") {
        if args.len() < 2 {
            return Err(format!("{name} expects (vertex_idx, struct_or_pos)"));
        }
        let vidx = coerce_to_uint(ctx, defs, val_tys, args[0], out);
        let val = args[1];
        let src_ty = val_tys
            .get(&val)
            .copied()
            .ok_or_else(|| format!("{name} value has no type"))?;
        if let Some(sdef) = defs.get(&src_ty).filter(|d| d.class.opcode == Op::TypeStruct) {
            let member_tys: Vec<Word> = sdef
                .operands
                .iter()
                .filter_map(|o| match o {
                    Operand::IdRef(id) => Some(*id),
                    _ => None,
                })
                .collect();
            for (mi, &mty) in member_tys.iter().enumerate() {
                let mval = ctx.module.fresh_id();
                out.push(Instruction::new(
                    Op::CompositeExtract,
                    Some(mty),
                    Some(mval),
                    vec![Operand::IdRef(val), Operand::LiteralBit32(mi as u32)],
                ));
                let kind = meta
                    .vertex_outputs
                    .iter()
                    .find(|m| m.member_index == mi as u32)
                    .map(|m| m.kind)
                    .unwrap_or(if mi == 0 {
                        MeshOutputKind::Position
                    } else {
                        MeshOutputKind::VertexVarying((mi - 1) as u32)
                    });
                match kind {
                    MeshOutputKind::Position => outputs.store_position(ctx, vidx, mval, out),
                    MeshOutputKind::PointSize => outputs.store_point_size(ctx, vidx, mval, out),
                    MeshOutputKind::VertexVarying(loc) => {
                        let (var, elem_ty) =
                            outputs.ensure_vertex_loc_var(ctx, defs, loc, mty, meta);
                        let coerced = coerce_store_value(ctx, defs, mval, mty, elem_ty, out);
                        let ptr_ty = ctx.ty_ptr(StorageClass::Output, elem_ty);
                        let p = ctx.module.fresh_id();
                        out.push(Instruction::new(
                            Op::AccessChain,
                            Some(ptr_ty),
                            Some(p),
                            vec![Operand::IdRef(var), Operand::IdRef(vidx)],
                        ));
                        out.push(Instruction::new(
                            Op::Store,
                            None,
                            None,
                            vec![Operand::IdRef(p), Operand::IdRef(coerced)],
                        ));
                    }
                    _ => {}
                }
            }
        } else {
            outputs.store_position(ctx, vidx, val, out);
        }
        return Ok(());
    }
    if name == "air.set_mesh_primitive" || name.starts_with("air.set_mesh_primitive.") {
        if args.len() < 2 {
            return Err(format!("{name} expects (primitive_idx, struct_or_val)"));
        }
        let pidx = coerce_to_uint(ctx, defs, val_tys, args[0], out);
        let val = args[1];
        let src_ty = val_tys
            .get(&val)
            .copied()
            .ok_or_else(|| format!("{name} value has no type"))?;
        let base_prim_loc = meta
            .vertex_outputs
            .iter()
            .filter_map(|m| match m.kind {
                MeshOutputKind::VertexVarying(l) => Some(l + 1),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        if let Some(sdef) = defs.get(&src_ty).filter(|d| d.class.opcode == Op::TypeStruct) {
            let member_tys: Vec<Word> = sdef
                .operands
                .iter()
                .filter_map(|o| match o {
                    Operand::IdRef(id) => Some(*id),
                    _ => None,
                })
                .collect();
            for (mi, &mty) in member_tys.iter().enumerate() {
                let mval = ctx.module.fresh_id();
                out.push(Instruction::new(
                    Op::CompositeExtract,
                    Some(mty),
                    Some(mval),
                    vec![Operand::IdRef(val), Operand::LiteralBit32(mi as u32)],
                ));
                let mut local_tys = val_tys.clone();
                local_tys.insert(mval, mty);
                let kind = meta
                    .primitive_outputs
                    .iter()
                    .find(|m| m.member_index == mi as u32)
                    .map(|m| m.kind)
                    .unwrap_or(MeshOutputKind::PrimitiveVarying(base_prim_loc + mi as u32));
                match kind {
                    MeshOutputKind::CullPrimitive => {
                        *explicit_cull_written = true;
                        let b = coerce_to_bool(ctx, defs, &local_tys, mval, out);
                        let cull_var = outputs.ensure_cull_var(ctx);
                        let bool_ty = ctx.ty_bool();
                        let ptr_ty = ctx.ty_ptr(StorageClass::Output, bool_ty);
                        let p = ctx.module.fresh_id();
                        out.push(Instruction::new(
                            Op::AccessChain,
                            Some(ptr_ty),
                            Some(p),
                            vec![Operand::IdRef(cull_var), Operand::IdRef(pidx)],
                        ));
                        out.push(Instruction::new(
                            Op::Store,
                            None,
                            None,
                            vec![Operand::IdRef(p), Operand::IdRef(b)],
                        ));
                    }
                    MeshOutputKind::Layer => {
                        let l = coerce_to_sint(ctx, defs, &local_tys, mval, out);
                        let layer_var = outputs.ensure_layer_var(ctx);
                        let sint_ty = ctx.ty_sint();
                        let ptr_ty = ctx.ty_ptr(StorageClass::Output, sint_ty);
                        let p = ctx.module.fresh_id();
                        out.push(Instruction::new(
                            Op::AccessChain,
                            Some(ptr_ty),
                            Some(p),
                            vec![Operand::IdRef(layer_var), Operand::IdRef(pidx)],
                        ));
                        out.push(Instruction::new(
                            Op::Store,
                            None,
                            None,
                            vec![Operand::IdRef(p), Operand::IdRef(l)],
                        ));
                    }
                    MeshOutputKind::ViewportIndex => {
                        let vp = coerce_to_sint(ctx, defs, &local_tys, mval, out);
                        let vp_var = outputs.ensure_viewport_var(ctx);
                        let sint_ty = ctx.ty_sint();
                        let ptr_ty = ctx.ty_ptr(StorageClass::Output, sint_ty);
                        let p = ctx.module.fresh_id();
                        out.push(Instruction::new(
                            Op::AccessChain,
                            Some(ptr_ty),
                            Some(p),
                            vec![Operand::IdRef(vp_var), Operand::IdRef(pidx)],
                        ));
                        out.push(Instruction::new(
                            Op::Store,
                            None,
                            None,
                            vec![Operand::IdRef(p), Operand::IdRef(vp)],
                        ));
                    }
                    MeshOutputKind::PrimitiveId => {
                        let pid = coerce_to_uint(ctx, defs, &local_tys, mval, out);
                        let pid_var = outputs.ensure_prim_id_var(ctx);
                        let uint_ty = ctx.ty_uint();
                        let ptr_ty = ctx.ty_ptr(StorageClass::Output, uint_ty);
                        let p = ctx.module.fresh_id();
                        out.push(Instruction::new(
                            Op::AccessChain,
                            Some(ptr_ty),
                            Some(p),
                            vec![Operand::IdRef(pid_var), Operand::IdRef(pidx)],
                        ));
                        out.push(Instruction::new(
                            Op::Store,
                            None,
                            None,
                            vec![Operand::IdRef(p), Operand::IdRef(pid)],
                        ));
                    }
                    MeshOutputKind::PrimitiveVarying(loc) => {
                        let (var, elem_ty) =
                            outputs.ensure_primitive_loc_var(ctx, defs, loc, mty);
                        let coerced = coerce_store_value(ctx, defs, mval, mty, elem_ty, out);
                        let ptr_ty = ctx.ty_ptr(StorageClass::Output, elem_ty);
                        let p = ctx.module.fresh_id();
                        out.push(Instruction::new(
                            Op::AccessChain,
                            Some(ptr_ty),
                            Some(p),
                            vec![Operand::IdRef(var), Operand::IdRef(pidx)],
                        ));
                        out.push(Instruction::new(
                            Op::Store,
                            None,
                            None,
                            vec![Operand::IdRef(p), Operand::IdRef(coerced)],
                        ));
                    }
                    _ => {}
                }
            }
        } else {
            let loc = meta
                .primitive_outputs
                .first()
                .and_then(|m| match m.kind {
                    MeshOutputKind::PrimitiveVarying(l) => Some(l),
                    _ => None,
                })
                .unwrap_or(base_prim_loc);
            let (var, elem_ty) = outputs.ensure_primitive_loc_var(ctx, defs, loc, src_ty);
            let coerced = coerce_store_value(ctx, defs, val, src_ty, elem_ty, out);
            let ptr_ty = ctx.ty_ptr(StorageClass::Output, elem_ty);
            let p = ctx.module.fresh_id();
            out.push(Instruction::new(
                Op::AccessChain,
                Some(ptr_ty),
                Some(p),
                vec![Operand::IdRef(var), Operand::IdRef(pidx)],
            ));
            out.push(Instruction::new(
                Op::Store,
                None,
                None,
                vec![Operand::IdRef(p), Operand::IdRef(coerced)],
            ));
        }
        return Ok(());
    }
    Err(format!("unsupported mesh/object intrinsic: {name}"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PayloadCopyDir {
    WorkgroupToSsbo,
    SsboToWorkgroup,
}

struct CfgBuilder {
    blocks: Vec<Block>,
    cur_label: Word,
    cur_insts: Vec<Instruction>,
}

impl CfgBuilder {
    fn new(start_label: Word, initial_insts: Vec<Instruction>) -> Self {
        Self {
            blocks: Vec::new(),
            cur_label: start_label,
            cur_insts: initial_insts,
        }
    }

    fn push(&mut self, inst: Instruction) {
        self.cur_insts.push(inst);
    }

    fn terminate_and_start(&mut self, term: Instruction, next_label: Word) {
        self.cur_insts.push(term);
        let insts = std::mem::take(&mut self.cur_insts);
        let label = self.cur_label;
        self.blocks.push(Block {
            label: Some(Instruction::new(Op::Label, None, Some(label), vec![])),
            instructions: insts,
        });
        self.cur_label = next_label;
    }

    fn finish(mut self) -> Vec<Block> {
        let insts = std::mem::take(&mut self.cur_insts);
        self.blocks.push(Block {
            label: Some(Instruction::new(
                Op::Label,
                None,
                Some(self.cur_label),
                vec![],
            )),
            instructions: insts,
        });
        self.blocks
    }
}

fn ensure_input_builtin_var(ctx: &mut Ctx, builtin: BuiltIn, ty: Word) -> Word {
    let want_ptr = ctx.ty_ptr(StorageClass::Input, ty);
    let existing = ctx.module.annotations.iter().find_map(|ann| {
        if ann.class.opcode == Op::Decorate
            && ann.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn))
            && ann.operands.get(2) == Some(&Operand::BuiltIn(builtin))
        {
            if let Some(&Operand::IdRef(id)) = ann.operands.first() {
                let matches_var = ctx
                    .module
                    .types_global_values
                    .iter()
                    .chain(ctx.new_globals.iter())
                    .any(|g| {
                        g.result_id == Some(id)
                            && g.class.opcode == Op::Variable
                            && g.result_type == Some(want_ptr)
                            && g.operands.first() == Some(&Operand::StorageClass(StorageClass::Input))
                    });
                if matches_var {
                    return Some(id);
                }
            }
        }
        None
    });
    if let Some(var) = existing {
        return var;
    }
    let var = ctx.module.fresh_id();
    ctx.new_globals.push(Instruction::new(
        Op::Variable,
        Some(want_ptr),
        Some(var),
        vec![Operand::StorageClass(StorageClass::Input)],
    ));
    decorate_builtin(&mut ctx.module, var, builtin);
    ctx.interface.push(var);
    var
}

fn check_emulated_binding_free(ctx: &Ctx, binding: u32) -> Result<(), String> {
    let target_set = ctx.descriptor_layout.set;
    let mut sets = HashMap::new();
    let mut bindings = HashMap::new();
    for ann in &ctx.module.annotations {
        if ann.class.opcode != Op::Decorate {
            continue;
        }
        match ann.operands.as_slice() {
            [Operand::IdRef(id), Operand::Decoration(Decoration::DescriptorSet), Operand::LiteralBit32(s)] =>
            {
                sets.insert(*id, *s);
            }
            [Operand::IdRef(id), Operand::Decoration(Decoration::Binding), Operand::LiteralBit32(b)] =>
            {
                bindings.insert(*id, *b);
            }
            _ => {}
        }
    }
    let live_vars: HashSet<Word> = ctx
        .module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
        .filter(|i| i.class.opcode == Op::Variable)
        .filter_map(|i| i.result_id)
        .collect();
    if live_vars
        .into_iter()
        .any(|id| sets.get(&id) == Some(&target_set) && bindings.get(&id) == Some(&binding))
    {
        return Err(format!(
            "emulated Object/Mesh reserved binding (set {target_set}, binding {binding}) collides with an existing stage resource binding"
        ));
    }
    Ok(())
}

fn make_emulated_grid_params_ssbo(ctx: &mut Ctx) -> Result<Word, String> {
    check_emulated_binding_free(ctx, crate::reflect::MESH_EMULATED_GRID_PARAMS_BINDING)?;
    let uint_ty = ctx.ty_uint();
    let struct_ty = ctx.module.fresh_id();
    ctx.new_globals.push(type_inst(
        Op::TypeStruct,
        struct_ty,
        vec![
            Operand::IdRef(uint_ty),
            Operand::IdRef(uint_ty),
            Operand::IdRef(uint_ty),
            Operand::IdRef(uint_ty),
        ],
    ));
    decorate_with(&mut ctx.module, struct_ty, Decoration::Block);
    for m in 0u32..4 {
        ctx.module.annotations.push(Instruction::new(
            Op::MemberDecorate,
            None,
            None,
            vec![
                Operand::IdRef(struct_ty),
                Operand::LiteralBit32(m),
                Operand::Decoration(Decoration::Offset),
                Operand::LiteralBit32(m * 4),
            ],
        ));
    }
    let ptr_ty = ctx.ty_ptr(StorageClass::StorageBuffer, struct_ty);
    let var = ctx.module.fresh_id();
    ctx.new_globals.push(Instruction::new(
        Op::Variable,
        Some(ptr_ty),
        Some(var),
        vec![Operand::StorageClass(StorageClass::StorageBuffer)],
    ));
    super::decorate_binding(
        &mut ctx.module,
        var,
        ctx.descriptor_layout.set,
        crate::reflect::MESH_EMULATED_GRID_PARAMS_BINDING,
    );
    decorate_with(&mut ctx.module, var, Decoration::NonWritable);
    ctx.interface_buffer_var(var);
    ctx.bound_buffer_vars.insert(var);
    Ok(var)
}

fn make_emulated_u32_ssbo(ctx: &mut Ctx, binding: u32, non_writable: bool) -> Result<Word, String> {
    check_emulated_binding_free(ctx, binding)?;
    let uint_ty = ctx.ty_uint();
    let rt_arr = ctx.module.fresh_id();
    ctx.new_globals.push(type_inst(
        Op::TypeRuntimeArray,
        rt_arr,
        vec![Operand::IdRef(uint_ty)],
    ));
    ctx.module.annotations.push(Instruction::new(
        Op::Decorate,
        None,
        None,
        vec![
            Operand::IdRef(rt_arr),
            Operand::Decoration(Decoration::ArrayStride),
            Operand::LiteralBit32(4),
        ],
    ));
    let struct_ty = ctx.module.fresh_id();
    ctx.new_globals
        .push(type_inst(Op::TypeStruct, struct_ty, vec![Operand::IdRef(rt_arr)]));
    decorate_with(&mut ctx.module, struct_ty, Decoration::Block);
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
    let ptr_ty = ctx.ty_ptr(StorageClass::StorageBuffer, struct_ty);
    let var = ctx.module.fresh_id();
    ctx.new_globals.push(Instruction::new(
        Op::Variable,
        Some(ptr_ty),
        Some(var),
        vec![Operand::StorageClass(StorageClass::StorageBuffer)],
    ));
    super::decorate_binding(
        &mut ctx.module,
        var,
        ctx.descriptor_layout.set,
        binding,
    );
    if non_writable {
        decorate_with(&mut ctx.module, var, Decoration::NonWritable);
    }
    ctx.interface_buffer_var(var);
    ctx.bound_buffer_vars.insert(var);
    Ok(var)
}

fn ssbo_u32_load(ctx: &mut Ctx, cfg: &mut CfgBuilder, ssbo_var: Word, word_idx: Word) -> Word {
    let uint_ty = ctx.ty_uint();
    let sb_u32_ptr = ctx.ty_ptr(StorageClass::StorageBuffer, uint_ty);
    let c0 = ctx.const_uint(0);
    let ptr = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::AccessChain,
        Some(sb_u32_ptr),
        Some(ptr),
        vec![
            Operand::IdRef(ssbo_var),
            Operand::IdRef(c0),
            Operand::IdRef(word_idx),
        ],
    ));
    let val = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::Load,
        Some(uint_ty),
        Some(val),
        vec![Operand::IdRef(ptr)],
    ));
    val
}

fn ssbo_u32_store(
    ctx: &mut Ctx,
    cfg: &mut CfgBuilder,
    ssbo_var: Word,
    word_idx: Word,
    val: Word,
) {
    let uint_ty = ctx.ty_uint();
    let sb_u32_ptr = ctx.ty_ptr(StorageClass::StorageBuffer, uint_ty);
    let c0 = ctx.const_uint(0);
    let ptr = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::AccessChain,
        Some(sb_u32_ptr),
        Some(ptr),
        vec![
            Operand::IdRef(ssbo_var),
            Operand::IdRef(c0),
            Operand::IdRef(word_idx),
        ],
    ));
    cfg.push(Instruction::new(
        Op::Store,
        None,
        None,
        vec![Operand::IdRef(ptr), Operand::IdRef(val)],
    ));
}

fn grid_params_load_field(ctx: &mut Ctx, cfg: &mut CfgBuilder, grid_params_var: Word, field: u32) -> Word {
    let uint_ty = ctx.ty_uint();
    let sb_u32_ptr = ctx.ty_ptr(StorageClass::StorageBuffer, uint_ty);
    let cf = ctx.const_uint(field);
    let ptr = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::AccessChain,
        Some(sb_u32_ptr),
        Some(ptr),
        vec![Operand::IdRef(grid_params_var), Operand::IdRef(cf)],
    ));
    let val = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::Load,
        Some(uint_ty),
        Some(val),
        vec![Operand::IdRef(ptr)],
    ));
    val
}

fn wg_access_ptr(
    ctx: &mut Ctx,
    cfg: &mut CfgBuilder,
    wg_var: Word,
    indices: &[Word],
    leaf_ty: Word,
) -> Word {
    if indices.is_empty() {
        return wg_var;
    }
    let ptr_ty = ctx.ty_ptr(StorageClass::Workgroup, leaf_ty);
    let ptr = ctx.module.fresh_id();
    let mut ops = Vec::with_capacity(indices.len() + 1);
    ops.push(Operand::IdRef(wg_var));
    for &idx in indices {
        ops.push(Operand::IdRef(idx));
    }
    cfg.push(Instruction::new(
        Op::AccessChain,
        Some(ptr_ty),
        Some(ptr),
        ops,
    ));
    ptr
}

fn scalar_to_u32_bits(
    ctx: &mut Ctx,
    defs: &HashMap<Word, Instruction>,
    cfg: &mut CfgBuilder,
    ty: Word,
    val: Word,
) -> Option<(u32, Word)> {
    let uint_ty = ctx.ty_uint();
    let def = defs.get(&ty)?;
    match def.class.opcode {
        Op::TypeBool => {
            let c1 = ctx.const_uint(1);
            let c0 = ctx.const_uint(0);
            let u = ctx.module.fresh_id();
            cfg.push(Instruction::new(
                Op::Select,
                Some(uint_ty),
                Some(u),
                vec![Operand::IdRef(val), Operand::IdRef(c1), Operand::IdRef(c0)],
            ));
            Some((8, u))
        }
        Op::TypeInt => {
            let bits = match def.operands.first() {
                Some(Operand::LiteralBit32(b)) => *b,
                _ => 32,
            };
            match bits {
                8 | 16 => {
                    let u = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::UConvert,
                        Some(uint_ty),
                        Some(u),
                        vec![Operand::IdRef(val)],
                    ));
                    Some((bits, u))
                }
                32 => {
                    let u = if ty == uint_ty {
                        val
                    } else {
                        let b = ctx.module.fresh_id();
                        cfg.push(Instruction::new(
                            Op::Bitcast,
                            Some(uint_ty),
                            Some(b),
                            vec![Operand::IdRef(val)],
                        ));
                        b
                    };
                    Some((32, u))
                }
                _ => None,
            }
        }
        Op::TypeFloat => {
            let bits = match def.operands.first() {
                Some(Operand::LiteralBit32(b)) => *b,
                _ => 32,
            };
            match bits {
                16 => {
                    let u16_ty = ctx.ty_air_scalar(AirScalar::UShort);
                    let raw16 = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::Bitcast,
                        Some(u16_ty),
                        Some(raw16),
                        vec![Operand::IdRef(val)],
                    ));
                    let u = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::UConvert,
                        Some(uint_ty),
                        Some(u),
                        vec![Operand::IdRef(raw16)],
                    ));
                    Some((16, u))
                }
                32 => {
                    let b = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::Bitcast,
                        Some(uint_ty),
                        Some(b),
                        vec![Operand::IdRef(val)],
                    ));
                    Some((32, b))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn u32_bits_to_scalar(
    ctx: &mut Ctx,
    defs: &HashMap<Word, Instruction>,
    cfg: &mut CfgBuilder,
    ty: Word,
    raw_u32: Word,
) -> Option<Word> {
    let uint_ty = ctx.ty_uint();
    let def = defs.get(&ty)?;
    match def.class.opcode {
        Op::TypeBool => {
            let bool_ty = ctx.ty_bool();
            let c1 = ctx.const_uint(1);
            let c0 = ctx.const_uint(0);
            let bit = ctx.module.fresh_id();
            cfg.push(Instruction::new(
                Op::BitwiseAnd,
                Some(uint_ty),
                Some(bit),
                vec![Operand::IdRef(raw_u32), Operand::IdRef(c1)],
            ));
            let b = ctx.module.fresh_id();
            cfg.push(Instruction::new(
                Op::INotEqual,
                Some(bool_ty),
                Some(b),
                vec![Operand::IdRef(bit), Operand::IdRef(c0)],
            ));
            Some(b)
        }
        Op::TypeInt => {
            let bits = match def.operands.first() {
                Some(Operand::LiteralBit32(b)) => *b,
                _ => 32,
            };
            let signed = matches!(def.operands.get(1), Some(Operand::LiteralBit32(1)));
            match bits {
                8 => {
                    let u8_ty = ctx.ty_air_scalar(AirScalar::UChar);
                    let u8v = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::UConvert,
                        Some(u8_ty),
                        Some(u8v),
                        vec![Operand::IdRef(raw_u32)],
                    ));
                    if signed || u8_ty != ty {
                        let s = ctx.module.fresh_id();
                        cfg.push(Instruction::new(
                            Op::Bitcast,
                            Some(ty),
                            Some(s),
                            vec![Operand::IdRef(u8v)],
                        ));
                        Some(s)
                    } else {
                        Some(u8v)
                    }
                }
                16 => {
                    let u16_ty = ctx.ty_air_scalar(AirScalar::UShort);
                    let u16v = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::UConvert,
                        Some(u16_ty),
                        Some(u16v),
                        vec![Operand::IdRef(raw_u32)],
                    ));
                    if signed || u16_ty != ty {
                        let s = ctx.module.fresh_id();
                        cfg.push(Instruction::new(
                            Op::Bitcast,
                            Some(ty),
                            Some(s),
                            vec![Operand::IdRef(u16v)],
                        ));
                        Some(s)
                    } else {
                        Some(u16v)
                    }
                }
                32 => {
                    if ty == uint_ty {
                        Some(raw_u32)
                    } else {
                        let b = ctx.module.fresh_id();
                        cfg.push(Instruction::new(
                            Op::Bitcast,
                            Some(ty),
                            Some(b),
                            vec![Operand::IdRef(raw_u32)],
                        ));
                        Some(b)
                    }
                }
                _ => None,
            }
        }
        Op::TypeFloat => {
            let bits = match def.operands.first() {
                Some(Operand::LiteralBit32(b)) => *b,
                _ => 32,
            };
            match bits {
                16 => {
                    let u16_ty = ctx.ty_air_scalar(AirScalar::UShort);
                    let u16v = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::UConvert,
                        Some(u16_ty),
                        Some(u16v),
                        vec![Operand::IdRef(raw_u32)],
                    ));
                    let f = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::Bitcast,
                        Some(ty),
                        Some(f),
                        vec![Operand::IdRef(u16v)],
                    ));
                    Some(f)
                }
                32 => {
                    let f = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::Bitcast,
                        Some(ty),
                        Some(f),
                        vec![Operand::IdRef(raw_u32)],
                    ));
                    Some(f)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn copy_subword_or_word_scalar(
    ctx: &mut Ctx,
    defs: &HashMap<Word, Instruction>,
    cfg: &mut CfgBuilder,
    dir: PayloadCopyDir,
    wg_var: Word,
    indices: &[Word],
    ty: Word,
    byte_off: Word,
    ssbo_var: Word,
    base_word: Word,
) -> Result<(), String> {
    let uint_ty = ctx.ty_uint();
    let c2 = ctx.const_uint(2);
    let c3 = ctx.const_uint(3);
    let word_off = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::ShiftRightLogical,
        Some(uint_ty),
        Some(word_off),
        vec![Operand::IdRef(byte_off), Operand::IdRef(c2)],
    ));
    let word_idx = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::IAdd,
        Some(uint_ty),
        Some(word_idx),
        vec![Operand::IdRef(base_word), Operand::IdRef(word_off)],
    ));
    let def = defs
        .get(&ty)
        .ok_or_else(|| format!("emulated payload: missing type def {ty}"))?;
    let is_64 = matches!(def.class.opcode, Op::TypeInt | Op::TypeFloat)
        && def.operands.first() == Some(&Operand::LiteralBit32(64));
    let wg_ptr = wg_access_ptr(ctx, cfg, wg_var, indices, ty);
    if is_64 {
        let u64_ty = ctx.ty_ulong();
        let c1 = ctx.const_uint(1);
        let c32_64 = ctx.const_int_of(u64_ty, 32);
        let word_idx_hi = ctx.module.fresh_id();
        cfg.push(Instruction::new(
            Op::IAdd,
            Some(uint_ty),
            Some(word_idx_hi),
            vec![Operand::IdRef(word_idx), Operand::IdRef(c1)],
        ));
        match dir {
            PayloadCopyDir::WorkgroupToSsbo => {
                let raw = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::Load,
                    Some(ty),
                    Some(raw),
                    vec![Operand::IdRef(wg_ptr)],
                ));
                let v64 = if ty == u64_ty {
                    raw
                } else {
                    let b = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::Bitcast,
                        Some(u64_ty),
                        Some(b),
                        vec![Operand::IdRef(raw)],
                    ));
                    b
                };
                let lo = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::UConvert,
                    Some(uint_ty),
                    Some(lo),
                    vec![Operand::IdRef(v64)],
                ));
                let shifted = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::ShiftRightLogical,
                    Some(u64_ty),
                    Some(shifted),
                    vec![Operand::IdRef(v64), Operand::IdRef(c32_64)],
                ));
                let hi = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::UConvert,
                    Some(uint_ty),
                    Some(hi),
                    vec![Operand::IdRef(shifted)],
                ));
                ssbo_u32_store(ctx, cfg, ssbo_var, word_idx, lo);
                ssbo_u32_store(ctx, cfg, ssbo_var, word_idx_hi, hi);
            }
            PayloadCopyDir::SsboToWorkgroup => {
                let lo = ssbo_u32_load(ctx, cfg, ssbo_var, word_idx);
                let hi = ssbo_u32_load(ctx, cfg, ssbo_var, word_idx_hi);
                let lo64 = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::UConvert,
                    Some(u64_ty),
                    Some(lo64),
                    vec![Operand::IdRef(lo)],
                ));
                let hi64_low = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::UConvert,
                    Some(u64_ty),
                    Some(hi64_low),
                    vec![Operand::IdRef(hi)],
                ));
                let hi64 = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::ShiftLeftLogical,
                    Some(u64_ty),
                    Some(hi64),
                    vec![Operand::IdRef(hi64_low), Operand::IdRef(c32_64)],
                ));
                let v64 = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::BitwiseOr,
                    Some(u64_ty),
                    Some(v64),
                    vec![Operand::IdRef(lo64), Operand::IdRef(hi64)],
                ));
                let final_val = if ty == u64_ty {
                    v64
                } else {
                    let b = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::Bitcast,
                        Some(ty),
                        Some(b),
                        vec![Operand::IdRef(v64)],
                    ));
                    b
                };
                cfg.push(Instruction::new(
                    Op::Store,
                    None,
                    None,
                    vec![Operand::IdRef(wg_ptr), Operand::IdRef(final_val)],
                ));
            }
        }
        return Ok(());
    }

    match dir {
        PayloadCopyDir::WorkgroupToSsbo => {
            let loaded = ctx.module.fresh_id();
            cfg.push(Instruction::new(
                Op::Load,
                Some(ty),
                Some(loaded),
                vec![Operand::IdRef(wg_ptr)],
            ));
            let (bits, uval) = scalar_to_u32_bits(ctx, defs, cfg, ty, loaded)
                .ok_or_else(|| format!("emulated payload: unsupported scalar leaf type {ty}"))?;
            if bits == 32 {
                ssbo_u32_store(ctx, cfg, ssbo_var, word_idx, uval);
            } else {
                let mask = ctx.const_uint(if bits == 8 { 0xff } else { 0xffff });
                let sub = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::BitwiseAnd,
                    Some(uint_ty),
                    Some(sub),
                    vec![Operand::IdRef(byte_off), Operand::IdRef(c3)],
                ));
                let shift = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::ShiftLeftLogical,
                    Some(uint_ty),
                    Some(shift),
                    vec![Operand::IdRef(sub), Operand::IdRef(c3)],
                ));
                let old_word = ssbo_u32_load(ctx, cfg, ssbo_var, word_idx);
                let shifted_mask = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::ShiftLeftLogical,
                    Some(uint_ty),
                    Some(shifted_mask),
                    vec![Operand::IdRef(mask), Operand::IdRef(shift)],
                ));
                let inv_mask = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::Not,
                    Some(uint_ty),
                    Some(inv_mask),
                    vec![Operand::IdRef(shifted_mask)],
                ));
                let cleared = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::BitwiseAnd,
                    Some(uint_ty),
                    Some(cleared),
                    vec![Operand::IdRef(old_word), Operand::IdRef(inv_mask)],
                ));
                let masked_val = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::BitwiseAnd,
                    Some(uint_ty),
                    Some(masked_val),
                    vec![Operand::IdRef(uval), Operand::IdRef(mask)],
                ));
                let placed = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::ShiftLeftLogical,
                    Some(uint_ty),
                    Some(placed),
                    vec![Operand::IdRef(masked_val), Operand::IdRef(shift)],
                ));
                let merged = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::BitwiseOr,
                    Some(uint_ty),
                    Some(merged),
                    vec![Operand::IdRef(cleared), Operand::IdRef(placed)],
                ));
                ssbo_u32_store(ctx, cfg, ssbo_var, word_idx, merged);
            }
        }
        PayloadCopyDir::SsboToWorkgroup => {
            let loaded_word = ssbo_u32_load(ctx, cfg, ssbo_var, word_idx);
            let bits = match def.class.opcode {
                Op::TypeBool => 8,
                Op::TypeInt | Op::TypeFloat => match def.operands.first() {
                    Some(Operand::LiteralBit32(b)) => *b,
                    _ => 32,
                },
                _ => 32,
            };
            let raw = if bits == 32 {
                loaded_word
            } else {
                let sub = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::BitwiseAnd,
                    Some(uint_ty),
                    Some(sub),
                    vec![Operand::IdRef(byte_off), Operand::IdRef(c3)],
                ));
                let shift = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::ShiftLeftLogical,
                    Some(uint_ty),
                    Some(shift),
                    vec![Operand::IdRef(sub), Operand::IdRef(c3)],
                ));
                let shifted = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::ShiftRightLogical,
                    Some(uint_ty),
                    Some(shifted),
                    vec![Operand::IdRef(loaded_word), Operand::IdRef(shift)],
                ));
                shifted
            };
            let val = u32_bits_to_scalar(ctx, defs, cfg, ty, raw)
                .ok_or_else(|| format!("emulated payload: unsupported scalar leaf type {ty}"))?;
            cfg.push(Instruction::new(
                Op::Store,
                None,
                None,
                vec![Operand::IdRef(wg_ptr), Operand::IdRef(val)],
            ));
        }
    }
    Ok(())
}

fn type_has_parallel_array(
    ctx: &Ctx,
    defs: &HashMap<Word, Instruction>,
    ty: Word,
    field_offset: u32,
) -> bool {
    let Some(def) = defs.get(&ty) else {
        return false;
    };
    match def.class.opcode {
        Op::TypeArray => {
            let Some(Operand::IdRef(elem)) = def.operands.first() else {
                return false;
            };
            let len = def
                .operands
                .get(1)
                .and_then(|o| match o {
                    Operand::IdRef(c) => extract_const_u32(defs, *c),
                    _ => None,
                })
                .unwrap_or(0);
            if len <= 1 {
                return len == 1 && type_has_parallel_array(ctx, defs, *elem, field_offset);
            }
            let (elem_sz, elem_al) = crate::passes::stage_input::layout_ty_size_align(ctx, *elem, defs);
            let stride = crate::passes::stage_input::round_up(elem_sz, elem_al);
            let elem_def = defs.get(elem);
            let elem_is_u8 = elem_def.is_some_and(|d| {
                d.class.opcode == Op::TypeInt
                    && d.operands.first() == Some(&Operand::LiteralBit32(8))
            });
            let elem_is_16 = elem_def.is_some_and(|d| {
                matches!(d.class.opcode, Op::TypeInt | Op::TypeFloat)
                    && d.operands.first() == Some(&Operand::LiteralBit32(16))
            });
            field_offset % 4 == 0
                && ((elem_is_u8 && len >= 4)
                    || (elem_is_16 && len >= 2)
                    || (stride >= 4 && stride % 4 == 0))
        }
        Op::TypeStruct => {
            let rule = crate::layout::SpirvLayout::air_offsets(
                &ctx.air_struct_offsets,
                ctx.air_data_layout.as_ref(),
            );
            (0..def.operands.len()).any(|mi| {
                crate::layout::spirv_struct_member(ty, mi, defs, rule).is_some_and(
                    |(off, fty)| type_has_parallel_array(ctx, defs, fty, field_offset + off),
                )
            })
        }
        _ => false,
    }
}

fn emit_lane0_guard<F>(
    ctx: &mut Ctx,
    cfg: &mut CfgBuilder,
    lid: Word,
    body_fn: F,
) -> Result<(), String>
where
    F: FnOnce(&mut Ctx, &mut CfgBuilder) -> Result<(), String>,
{
    let bool_ty = ctx.ty_bool();
    let c0 = ctx.const_uint(0);
    let is0 = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::IEqual,
        Some(bool_ty),
        Some(is0),
        vec![Operand::IdRef(lid), Operand::IdRef(c0)],
    ));
    let then_lbl = ctx.module.fresh_id();
    let merge_lbl = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::SelectionMerge,
        None,
        None,
        vec![
            Operand::IdRef(merge_lbl),
            Operand::SelectionControl(spirv::SelectionControl::NONE),
        ],
    ));
    cfg.terminate_and_start(
        Instruction::new(
            Op::BranchConditional,
            None,
            None,
            vec![
                Operand::IdRef(is0),
                Operand::IdRef(then_lbl),
                Operand::IdRef(merge_lbl),
            ],
        ),
        then_lbl,
    );
    body_fn(ctx, cfg)?;
    cfg.terminate_and_start(
        Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(merge_lbl)]),
        merge_lbl,
    );
    Ok(())
}

fn emit_u32_for_loop<F>(
    ctx: &mut Ctx,
    cfg: &mut CfgBuilder,
    start: Word,
    limit: Word,
    step: Word,
    body_fn: F,
) -> Result<(), String>
where
    F: FnOnce(&mut Ctx, &mut CfgBuilder, Word) -> Result<(), String>,
{
    let uint_ty = ctx.ty_uint();
    let bool_ty = ctx.ty_bool();
    let pre_lbl = cfg.cur_label;
    let hdr_lbl = ctx.module.fresh_id();
    let body_lbl = ctx.module.fresh_id();
    let cont_lbl = ctx.module.fresh_id();
    let after_lbl = ctx.module.fresh_id();
    let i_phi = ctx.module.fresh_id();
    let i_next = ctx.module.fresh_id();
    let cond = ctx.module.fresh_id();

    cfg.terminate_and_start(
        Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(hdr_lbl)]),
        hdr_lbl,
    );
    cfg.push(Instruction::new(
        Op::Phi,
        Some(uint_ty),
        Some(i_phi),
        vec![
            Operand::IdRef(start),
            Operand::IdRef(pre_lbl),
            Operand::IdRef(i_next),
            Operand::IdRef(cont_lbl),
        ],
    ));
    cfg.push(Instruction::new(
        Op::ULessThan,
        Some(bool_ty),
        Some(cond),
        vec![Operand::IdRef(i_phi), Operand::IdRef(limit)],
    ));
    cfg.push(Instruction::new(
        Op::LoopMerge,
        None,
        None,
        vec![
            Operand::IdRef(after_lbl),
            Operand::IdRef(cont_lbl),
            Operand::LoopControl(spirv::LoopControl::NONE),
        ],
    ));
    cfg.terminate_and_start(
        Instruction::new(
            Op::BranchConditional,
            None,
            None,
            vec![
                Operand::IdRef(cond),
                Operand::IdRef(body_lbl),
                Operand::IdRef(after_lbl),
            ],
        ),
        body_lbl,
    );
    body_fn(ctx, cfg, i_phi)?;
    cfg.terminate_and_start(
        Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(cont_lbl)]),
        cont_lbl,
    );
    cfg.push(Instruction::new(
        Op::IAdd,
        Some(uint_ty),
        Some(i_next),
        vec![Operand::IdRef(i_phi), Operand::IdRef(step)],
    ));
    cfg.terminate_and_start(
        Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(hdr_lbl)]),
        after_lbl,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_payload_copy_at(
    ctx: &mut Ctx,
    defs: &HashMap<Word, Instruction>,
    cfg: &mut CfgBuilder,
    dir: PayloadCopyDir,
    wg_var: Word,
    indices: &mut Vec<Word>,
    ty: Word,
    byte_off: Word,
    const_byte_off: Option<u32>,
    ssbo_var: Word,
    base_word: Word,
    lid: Word,
    local_total: u32,
    in_lane_scope: bool,
) -> Result<(), String> {
    let uint_ty = ctx.ty_uint();
    let c0 = ctx.const_uint(0);
    let c1 = ctx.const_uint(1);
    let c2 = ctx.const_uint(2);
    let def = defs
        .get(&ty)
        .ok_or_else(|| format!("emulated payload: missing type def {ty}"))?
        .clone();

    match def.class.opcode {
        Op::TypeArray => {
            let Some(&Operand::IdRef(elem_ty)) = def.operands.first() else {
                return Err("emulated payload: malformed OpTypeArray".into());
            };
            let len = def
                .operands
                .get(1)
                .and_then(|o| match o {
                    Operand::IdRef(c) => extract_const_u32(defs, *c),
                    _ => None,
                })
                .unwrap_or(0);
            if len == 0 {
                return Ok(());
            }
            if len == 1 {
                indices.push(c0);
                let res = emit_payload_copy_at(
                    ctx,
                    defs,
                    cfg,
                    dir,
                    wg_var,
                    indices,
                    elem_ty,
                    byte_off,
                    const_byte_off,
                    ssbo_var,
                    base_word,
                    lid,
                    local_total,
                    in_lane_scope,
                );
                indices.pop();
                return res;
            }
            let (elem_sz, elem_al) =
                crate::passes::stage_input::layout_ty_size_align(ctx, elem_ty, defs);
            let elem_stride = crate::passes::stage_input::round_up(elem_sz, elem_al).max(1);
            let elem_def = defs.get(&elem_ty);
            let elem_is_u8 = elem_def.is_some_and(|d| {
                d.class.opcode == Op::TypeInt && d.operands.first() == Some(&Operand::LiteralBit32(8))
            });
            let elem_is_16 = elem_def.is_some_and(|d| {
                matches!(d.class.opcode, Op::TypeInt | Op::TypeFloat)
                    && d.operands.first() == Some(&Operand::LiteralBit32(16))
            });
            let aligned4 = const_byte_off.is_some_and(|o| o % 4 == 0);

            if elem_is_u8 && aligned4 && len >= 4 {
                let n_words = len / 4;
                let base_off_words = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::ShiftRightLogical,
                    Some(uint_ty),
                    Some(base_off_words),
                    vec![Operand::IdRef(byte_off), Operand::IdRef(c2)],
                ));
                let loop_start = if in_lane_scope { c0 } else { lid };
                let loop_step = if in_lane_scope {
                    c1
                } else {
                    ctx.const_uint(local_total)
                };
                let limit = ctx.const_uint(n_words);
                let c4 = ctx.const_uint(4);
                let c8 = ctx.const_uint(8);
                let c16 = ctx.const_uint(16);
                let c24 = ctx.const_uint(24);
                emit_u32_for_loop(ctx, cfg, loop_start, limit, loop_step, |ctx, cfg, w| {
                    let word_idx_0 = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::IAdd,
                        Some(uint_ty),
                        Some(word_idx_0),
                        vec![Operand::IdRef(base_word), Operand::IdRef(base_off_words)],
                    ));
                    let word_idx = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::IAdd,
                        Some(uint_ty),
                        Some(word_idx),
                        vec![Operand::IdRef(word_idx_0), Operand::IdRef(w)],
                    ));
                    let elem_base = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::IMul,
                        Some(uint_ty),
                        Some(elem_base),
                        vec![Operand::IdRef(w), Operand::IdRef(c4)],
                    ));
                    match dir {
                        PayloadCopyDir::WorkgroupToSsbo => {
                            let mut acc = c0;
                            for (lane, sh) in [c0, c8, c16, c24].into_iter().enumerate() {
                                let idx_lane = if lane == 0 {
                                    elem_base
                                } else {
                                    let cl = ctx.const_uint(lane as u32);
                                    let id = ctx.module.fresh_id();
                                    cfg.push(Instruction::new(
                                        Op::IAdd,
                                        Some(uint_ty),
                                        Some(id),
                                        vec![Operand::IdRef(elem_base), Operand::IdRef(cl)],
                                    ));
                                    id
                                };
                                indices.push(idx_lane);
                                let ptr = wg_access_ptr(ctx, cfg, wg_var, indices, elem_ty);
                                indices.pop();
                                let b = ctx.module.fresh_id();
                                cfg.push(Instruction::new(
                                    Op::Load,
                                    Some(elem_ty),
                                    Some(b),
                                    vec![Operand::IdRef(ptr)],
                                ));
                                let u = ctx.module.fresh_id();
                                cfg.push(Instruction::new(
                                    Op::UConvert,
                                    Some(uint_ty),
                                    Some(u),
                                    vec![Operand::IdRef(b)],
                                ));
                                let part = if lane == 0 {
                                    u
                                } else {
                                    let s = ctx.module.fresh_id();
                                    cfg.push(Instruction::new(
                                        Op::ShiftLeftLogical,
                                        Some(uint_ty),
                                        Some(s),
                                        vec![Operand::IdRef(u), Operand::IdRef(sh)],
                                    ));
                                    s
                                };
                                acc = if lane == 0 {
                                    part
                                } else {
                                    let o = ctx.module.fresh_id();
                                    cfg.push(Instruction::new(
                                        Op::BitwiseOr,
                                        Some(uint_ty),
                                        Some(o),
                                        vec![Operand::IdRef(acc), Operand::IdRef(part)],
                                    ));
                                    o
                                };
                            }
                            ssbo_u32_store(ctx, cfg, ssbo_var, word_idx, acc);
                        }
                        PayloadCopyDir::SsboToWorkgroup => {
                            let word = ssbo_u32_load(ctx, cfg, ssbo_var, word_idx);
                            for (lane, sh) in [c0, c8, c16, c24].into_iter().enumerate() {
                                let shifted = if lane == 0 {
                                    word
                                } else {
                                    let s = ctx.module.fresh_id();
                                    cfg.push(Instruction::new(
                                        Op::ShiftRightLogical,
                                        Some(uint_ty),
                                        Some(s),
                                        vec![Operand::IdRef(word), Operand::IdRef(sh)],
                                    ));
                                    s
                                };
                                let bv = u32_bits_to_scalar(ctx, defs, cfg, elem_ty, shifted)
                                    .ok_or_else(|| "emulated payload: u8 unpack failed".to_string())?;
                                let idx_lane = if lane == 0 {
                                    elem_base
                                } else {
                                    let cl = ctx.const_uint(lane as u32);
                                    let id = ctx.module.fresh_id();
                                    cfg.push(Instruction::new(
                                        Op::IAdd,
                                        Some(uint_ty),
                                        Some(id),
                                        vec![Operand::IdRef(elem_base), Operand::IdRef(cl)],
                                    ));
                                    id
                                };
                                indices.push(idx_lane);
                                let ptr = wg_access_ptr(ctx, cfg, wg_var, indices, elem_ty);
                                indices.pop();
                                cfg.push(Instruction::new(
                                    Op::Store,
                                    None,
                                    None,
                                    vec![Operand::IdRef(ptr), Operand::IdRef(bv)],
                                ));
                            }
                        }
                    }
                    Ok(())
                })?;
                if len % 4 != 0 {
                    let emit_tail = |ctx: &mut Ctx, cfg: &mut CfgBuilder, indices: &mut Vec<Word>| -> Result<(), String> {
                        for k in (n_words * 4)..len {
                            let ck = ctx.const_uint(k);
                            let off_k = ctx.module.fresh_id();
                            cfg.push(Instruction::new(
                                Op::IAdd,
                                Some(uint_ty),
                                Some(off_k),
                                vec![Operand::IdRef(byte_off), Operand::IdRef(ck)],
                            ));
                            indices.push(ck);
                            let r = copy_subword_or_word_scalar(
                                ctx, defs, cfg, dir, wg_var, indices, elem_ty, off_k, ssbo_var, base_word,
                            );
                            indices.pop();
                            r?;
                        }
                        Ok(())
                    };
                    if in_lane_scope {
                        emit_tail(ctx, cfg, indices)?;
                    } else {
                        emit_lane0_guard(ctx, cfg, lid, |ctx, cfg| emit_tail(ctx, cfg, indices))?;
                    }
                }
                return Ok(());
            }

            if elem_is_16 && aligned4 && len >= 2 {
                let n_words = len / 2;
                let base_off_words = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::ShiftRightLogical,
                    Some(uint_ty),
                    Some(base_off_words),
                    vec![Operand::IdRef(byte_off), Operand::IdRef(c2)],
                ));
                let loop_start = if in_lane_scope { c0 } else { lid };
                let loop_step = if in_lane_scope {
                    c1
                } else {
                    ctx.const_uint(local_total)
                };
                let limit = ctx.const_uint(n_words);
                let c16 = ctx.const_uint(16);
                emit_u32_for_loop(ctx, cfg, loop_start, limit, loop_step, |ctx, cfg, w| {
                    let word_idx_0 = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::IAdd,
                        Some(uint_ty),
                        Some(word_idx_0),
                        vec![Operand::IdRef(base_word), Operand::IdRef(base_off_words)],
                    ));
                    let word_idx = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::IAdd,
                        Some(uint_ty),
                        Some(word_idx),
                        vec![Operand::IdRef(word_idx_0), Operand::IdRef(w)],
                    ));
                    let elem0 = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::IMul,
                        Some(uint_ty),
                        Some(elem0),
                        vec![Operand::IdRef(w), Operand::IdRef(c2)],
                    ));
                    let elem1 = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::IAdd,
                        Some(uint_ty),
                        Some(elem1),
                        vec![Operand::IdRef(elem0), Operand::IdRef(c1)],
                    ));
                    match dir {
                        PayloadCopyDir::WorkgroupToSsbo => {
                            indices.push(elem0);
                            let p0 = wg_access_ptr(ctx, cfg, wg_var, indices, elem_ty);
                            indices.pop();
                            let v0 = ctx.module.fresh_id();
                            cfg.push(Instruction::new(
                                Op::Load,
                                Some(elem_ty),
                                Some(v0),
                                vec![Operand::IdRef(p0)],
                            ));
                            let (_, u0) = scalar_to_u32_bits(ctx, defs, cfg, elem_ty, v0)
                                .ok_or_else(|| "emulated payload: 16-bit pack failed".to_string())?;
                            indices.push(elem1);
                            let p1 = wg_access_ptr(ctx, cfg, wg_var, indices, elem_ty);
                            indices.pop();
                            let v1 = ctx.module.fresh_id();
                            cfg.push(Instruction::new(
                                Op::Load,
                                Some(elem_ty),
                                Some(v1),
                                vec![Operand::IdRef(p1)],
                            ));
                            let (_, u1) = scalar_to_u32_bits(ctx, defs, cfg, elem_ty, v1)
                                .ok_or_else(|| "emulated payload: 16-bit pack failed".to_string())?;
                            let hi = ctx.module.fresh_id();
                            cfg.push(Instruction::new(
                                Op::ShiftLeftLogical,
                                Some(uint_ty),
                                Some(hi),
                                vec![Operand::IdRef(u1), Operand::IdRef(c16)],
                            ));
                            let packed = ctx.module.fresh_id();
                            cfg.push(Instruction::new(
                                Op::BitwiseOr,
                                Some(uint_ty),
                                Some(packed),
                                vec![Operand::IdRef(u0), Operand::IdRef(hi)],
                            ));
                            ssbo_u32_store(ctx, cfg, ssbo_var, word_idx, packed);
                        }
                        PayloadCopyDir::SsboToWorkgroup => {
                            let word = ssbo_u32_load(ctx, cfg, ssbo_var, word_idx);
                            let hi = ctx.module.fresh_id();
                            cfg.push(Instruction::new(
                                Op::ShiftRightLogical,
                                Some(uint_ty),
                                Some(hi),
                                vec![Operand::IdRef(word), Operand::IdRef(c16)],
                            ));
                            let v0 = u32_bits_to_scalar(ctx, defs, cfg, elem_ty, word)
                                .ok_or_else(|| "emulated payload: 16-bit unpack failed".to_string())?;
                            let v1 = u32_bits_to_scalar(ctx, defs, cfg, elem_ty, hi)
                                .ok_or_else(|| "emulated payload: 16-bit unpack failed".to_string())?;
                            indices.push(elem0);
                            let p0 = wg_access_ptr(ctx, cfg, wg_var, indices, elem_ty);
                            indices.pop();
                            cfg.push(Instruction::new(
                                Op::Store,
                                None,
                                None,
                                vec![Operand::IdRef(p0), Operand::IdRef(v0)],
                            ));
                            indices.push(elem1);
                            let p1 = wg_access_ptr(ctx, cfg, wg_var, indices, elem_ty);
                            indices.pop();
                            cfg.push(Instruction::new(
                                Op::Store,
                                None,
                                None,
                                vec![Operand::IdRef(p1), Operand::IdRef(v1)],
                            ));
                        }
                    }
                    Ok(())
                })?;
                if len % 2 != 0 {
                    let last = len - 1;
                    let emit_tail = |ctx: &mut Ctx, cfg: &mut CfgBuilder, indices: &mut Vec<Word>| -> Result<(), String> {
                        let cl = ctx.const_uint(last);
                        let c_off = ctx.const_uint(last * 2);
                        let off_k = ctx.module.fresh_id();
                        cfg.push(Instruction::new(
                            Op::IAdd,
                            Some(uint_ty),
                            Some(off_k),
                            vec![Operand::IdRef(byte_off), Operand::IdRef(c_off)],
                        ));
                        indices.push(cl);
                        let r = copy_subword_or_word_scalar(
                            ctx, defs, cfg, dir, wg_var, indices, elem_ty, off_k, ssbo_var, base_word,
                        );
                        indices.pop();
                        r
                    };
                    if in_lane_scope {
                        emit_tail(ctx, cfg, indices)?;
                    } else {
                        emit_lane0_guard(ctx, cfg, lid, |ctx, cfg| emit_tail(ctx, cfg, indices))?;
                    }
                }
                return Ok(());
            }

            // General array: parallel across workgroup only when element stride is a multiple of 4
            // bytes at a 4-byte-aligned offset so distinct lanes never share an SSBO u32 word.
            let can_parallelize =
                !in_lane_scope && elem_stride >= 4 && elem_stride % 4 == 0 && aligned4;
            let emit_loop = |ctx: &mut Ctx, cfg: &mut CfgBuilder, indices: &mut Vec<Word>, parallel: bool| -> Result<(), String> {
                let loop_start = if parallel { lid } else { c0 };
                let loop_step = if parallel {
                    ctx.const_uint(local_total)
                } else {
                    c1
                };
                let limit = ctx.const_uint(len);
                let c_stride = ctx.const_uint(elem_stride);
                emit_u32_for_loop(ctx, cfg, loop_start, limit, loop_step, |ctx, cfg, i| {
                    let delta = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::IMul,
                        Some(uint_ty),
                        Some(delta),
                        vec![Operand::IdRef(i), Operand::IdRef(c_stride)],
                    ));
                    let elem_off = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::IAdd,
                        Some(uint_ty),
                        Some(elem_off),
                        vec![Operand::IdRef(byte_off), Operand::IdRef(delta)],
                    ));
                    indices.push(i);
                    let r = emit_payload_copy_at(
                        ctx,
                        defs,
                        cfg,
                        dir,
                        wg_var,
                        indices,
                        elem_ty,
                        elem_off,
                        None,
                        ssbo_var,
                        base_word,
                        lid,
                        local_total,
                        true,
                    );
                    indices.pop();
                    r
                })
            };
            if can_parallelize {
                emit_loop(ctx, cfg, indices, true)
            } else if in_lane_scope {
                emit_loop(ctx, cfg, indices, false)
            } else {
                emit_lane0_guard(ctx, cfg, lid, |ctx, cfg| {
                    emit_loop(ctx, cfg, indices, false)
                })
            }
        }
        Op::TypeStruct => {
            let rule = crate::layout::SpirvLayout::air_offsets(
                &ctx.air_struct_offsets,
                ctx.air_data_layout.as_ref(),
            );
            let mut fields = Vec::with_capacity(def.operands.len());
            for mi in 0..def.operands.len() {
                if let Some((off, fty)) = crate::layout::spirv_struct_member(ty, mi, defs, rule) {
                    fields.push((mi as u32, off, fty));
                }
            }
            if in_lane_scope {
                for (mi, off, fty) in fields {
                    let f_off = if off == 0 {
                        byte_off
                    } else {
                        let c_off = ctx.const_uint(off);
                        let id = ctx.module.fresh_id();
                        cfg.push(Instruction::new(
                            Op::IAdd,
                            Some(uint_ty),
                            Some(id),
                            vec![Operand::IdRef(byte_off), Operand::IdRef(c_off)],
                        ));
                        id
                    };
                    indices.push(ctx.const_uint(mi));
                    let r = emit_payload_copy_at(
                        ctx,
                        defs,
                        cfg,
                        dir,
                        wg_var,
                        indices,
                        fty,
                        f_off,
                        const_byte_off.map(|b| b + off),
                        ssbo_var,
                        base_word,
                        lid,
                        local_total,
                        true,
                    );
                    indices.pop();
                    r?;
                }
                return Ok(());
            }
            let base_const = const_byte_off.unwrap_or(0);
            let mut lane0_fields = Vec::new();
            let mut parallel_fields = Vec::new();
            for (mi, off, fty) in fields {
                if type_has_parallel_array(ctx, defs, fty, base_const + off) {
                    parallel_fields.push((mi, off, fty));
                } else {
                    lane0_fields.push((mi, off, fty));
                }
            }
            if !lane0_fields.is_empty() {
                emit_lane0_guard(ctx, cfg, lid, |ctx, cfg| {
                    for (mi, off, fty) in lane0_fields {
                        let f_off = if off == 0 {
                            byte_off
                        } else {
                            let c_off = ctx.const_uint(off);
                            let id = ctx.module.fresh_id();
                            cfg.push(Instruction::new(
                                Op::IAdd,
                                Some(uint_ty),
                                Some(id),
                                vec![Operand::IdRef(byte_off), Operand::IdRef(c_off)],
                            ));
                            id
                        };
                        indices.push(ctx.const_uint(mi));
                        let r = emit_payload_copy_at(
                            ctx,
                            defs,
                            cfg,
                            dir,
                            wg_var,
                            indices,
                            fty,
                            f_off,
                            const_byte_off.map(|b| b + off),
                            ssbo_var,
                            base_word,
                            lid,
                            local_total,
                            true,
                        );
                        indices.pop();
                        r?;
                    }
                    Ok(())
                })?;
            }
            for (mi, off, fty) in parallel_fields {
                let f_off = if off == 0 {
                    byte_off
                } else {
                    let c_off = ctx.const_uint(off);
                    let id = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::IAdd,
                        Some(uint_ty),
                        Some(id),
                        vec![Operand::IdRef(byte_off), Operand::IdRef(c_off)],
                    ));
                    id
                };
                indices.push(ctx.const_uint(mi));
                let r = emit_payload_copy_at(
                    ctx,
                    defs,
                    cfg,
                    dir,
                    wg_var,
                    indices,
                    fty,
                    f_off,
                    const_byte_off.map(|b| b + off),
                    ssbo_var,
                    base_word,
                    lid,
                    local_total,
                    false,
                );
                indices.pop();
                r?;
            }
            Ok(())
        }
        Op::TypeVector => {
            let Some(&Operand::IdRef(comp_ty)) = def.operands.first() else {
                return Err("emulated payload: malformed OpTypeVector".into());
            };
            let lanes = match def.operands.get(1) {
                Some(Operand::LiteralBit32(n)) => *n,
                _ => return Err("emulated payload: malformed vector lane count".into()),
            };
            let (comp_sz, _) =
                crate::passes::stage_input::layout_ty_size_align(ctx, comp_ty, defs);
            let do_vec = |ctx: &mut Ctx, cfg: &mut CfgBuilder, indices: &mut Vec<Word>| -> Result<(), String> {
                for lane in 0..lanes {
                    let c_lane = ctx.const_uint(lane);
                    let lane_off = if lane == 0 {
                        byte_off
                    } else {
                        let c_delta = ctx.const_uint(lane * comp_sz);
                        let id = ctx.module.fresh_id();
                        cfg.push(Instruction::new(
                            Op::IAdd,
                            Some(uint_ty),
                            Some(id),
                            vec![Operand::IdRef(byte_off), Operand::IdRef(c_delta)],
                        ));
                        id
                    };
                    indices.push(c_lane);
                    let r = copy_subword_or_word_scalar(
                        ctx, defs, cfg, dir, wg_var, indices, comp_ty, lane_off, ssbo_var, base_word,
                    );
                    indices.pop();
                    r?;
                }
                Ok(())
            };
            if in_lane_scope {
                do_vec(ctx, cfg, indices)
            } else {
                emit_lane0_guard(ctx, cfg, lid, |ctx, cfg| do_vec(ctx, cfg, indices))
            }
        }
        _ => {
            if in_lane_scope {
                copy_subword_or_word_scalar(
                    ctx, defs, cfg, dir, wg_var, indices, ty, byte_off, ssbo_var, base_word,
                )
            } else {
                emit_lane0_guard(ctx, cfg, lid, |ctx, cfg| {
                    copy_subword_or_word_scalar(
                        ctx, defs, cfg, dir, wg_var, indices, ty, byte_off, ssbo_var, base_word,
                    )
                })
            }
        }
    }
}

fn find_variable_pointee_type(ctx: &Ctx, var: Word) -> Option<Word> {
    let ptr_ty = ctx
        .module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
        .find(|i| i.result_id == Some(var) && i.class.opcode == Op::Variable)?
        .result_type?;
    let ptr_def = ctx
        .module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
        .find(|i| i.result_id == Some(ptr_ty) && i.class.opcode == Op::TypePointer)?;
    match ptr_def.operands.get(1) {
        Some(Operand::IdRef(pt)) => Some(*pt),
        _ => None,
    }
}

/// Finalize GFX-ring emulated Object+Mesh stages after Workgroup passes and zero-initialization:
/// - `Stage::Object`: replaces each `OpReturn` with a barrier, `ogid` calculation from
///   `WorkgroupId` + binding 673 (`grid_params`), parallel `Workgroup -> SSBO` copy to binding
///   674 (`payload`), barrier, and lane-0 write of `grid_var[0..2]` to binding 675 (`indirect`).
/// - `Stage::Mesh` (only when `task_payload_var` is present): splices a prologue after entry
///   Workgroup zero-init reading `BuiltIn DrawIndex` + binding 673 (`payload_stride_bytes`),
///   copying binding 674 (`payload`) -> `Workgroup` payload in parallel, and synchronizing via a
///   Workgroup barrier before any mesh shader instruction reads the payload.
pub(in crate::passes) fn finalize_emulated_object_mesh_stage(
    ctx: &mut Ctx,
    entry_idx: usize,
    stage: &Stage,
) -> Result<(), String> {
    match stage {
        Stage::Object => finalize_emulated_object_stage(ctx, entry_idx),
        Stage::Mesh => finalize_emulated_mesh_stage(ctx, entry_idx),
        _ => Ok(()),
    }
}

fn finalize_emulated_object_stage(ctx: &mut Ctx, entry_idx: usize) -> Result<(), String> {
    let Some(grid_var) = ctx.task_mesh_grid_var else {
        return Err("emulated object stage missing workgroup mesh grid variable".into());
    };
    let uint_ty = ctx.ty_uint();
    let v3u_ty = ctx.ty_vec_uint(3);
    let wg_u32_ptr_ty = ctx.ty_ptr(StorageClass::Workgroup, uint_ty);
    let grid_params_var = make_emulated_grid_params_ssbo(ctx)?;
    let indirect_var = make_emulated_u32_ssbo(
        ctx,
        crate::reflect::MESH_EMULATED_INDIRECT_BINDING,
        false,
    )?;
    let payload_info = if let Some(wg_payload_var) = ctx.task_payload_var {
        let pointee = find_variable_pointee_type(ctx, wg_payload_var)
            .ok_or_else(|| "emulated object payload variable has no pointee type".to_string())?;
        let payload_ssbo_var = make_emulated_u32_ssbo(
            ctx,
            crate::reflect::MESH_EMULATED_PAYLOAD_BINDING,
            false,
        )?;
        Some((wg_payload_var, pointee, payload_ssbo_var))
    } else {
        None
    };
    let wg_id_var = ensure_input_builtin_var(ctx, BuiltIn::WorkgroupId, v3u_ty);
    let lid_var = ensure_input_builtin_var(ctx, BuiltIn::LocalInvocationIndex, uint_ty);
    let (defs, _) = collect_defs_and_value_types(ctx, entry_idx);
    let local_total = ctx.kernel_local_size[0]
        .saturating_mul(ctx.kernel_local_size[1])
        .saturating_mul(ctx.kernel_local_size[2])
        .max(1);

    let return_blocks: Vec<usize> = ctx.module.functions[entry_idx]
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(bi, blk)| {
            blk.instructions
                .iter()
                .any(|i| i.class.opcode == Op::Return)
                .then_some(bi)
        })
        .collect();

    let c0 = ctx.const_uint(0);
    let c1 = ctx.const_uint(1);
    let c2 = ctx.const_uint(2);
    let c3 = ctx.const_uint(3);

    for bi in return_blocks.into_iter().rev() {
        let Some(orig_label) = ctx.module.functions[entry_idx].blocks[bi]
            .label
            .as_ref()
            .and_then(|l| l.result_id)
        else {
            continue;
        };
        let Some(ret_pos) = ctx.module.functions[entry_idx].blocks[bi]
            .instructions
            .iter()
            .position(|i| i.class.opcode == Op::Return)
        else {
            continue;
        };
        let prefix = ctx.module.functions[entry_idx].blocks[bi].instructions[..ret_pos].to_vec();
        let mut cfg = CfgBuilder::new(orig_label, prefix);

        // Ensure all object-workgroup stores to payload and grid_var complete before reading.
        emit_workgroup_barrier(ctx, &mut cfg.cur_insts);

        let wg_vec = ctx.module.fresh_id();
        cfg.push(Instruction::new(
            Op::Load,
            Some(v3u_ty),
            Some(wg_vec),
            vec![Operand::IdRef(wg_id_var)],
        ));
        let wg_x = ctx.module.fresh_id();
        cfg.push(Instruction::new(
            Op::CompositeExtract,
            Some(uint_ty),
            Some(wg_x),
            vec![Operand::IdRef(wg_vec), Operand::LiteralBit32(0)],
        ));
        let wg_y = ctx.module.fresh_id();
        cfg.push(Instruction::new(
            Op::CompositeExtract,
            Some(uint_ty),
            Some(wg_y),
            vec![Operand::IdRef(wg_vec), Operand::LiteralBit32(1)],
        ));
        let wg_z = ctx.module.fresh_id();
        cfg.push(Instruction::new(
            Op::CompositeExtract,
            Some(uint_ty),
            Some(wg_z),
            vec![Operand::IdRef(wg_vec), Operand::LiteralBit32(2)],
        ));
        let grid_x = grid_params_load_field(ctx, &mut cfg, grid_params_var, 0);
        let grid_y = grid_params_load_field(ctx, &mut cfg, grid_params_var, 1);
        let grid_xy = ctx.module.fresh_id();
        cfg.push(Instruction::new(
            Op::IMul,
            Some(uint_ty),
            Some(grid_xy),
            vec![Operand::IdRef(grid_x), Operand::IdRef(grid_y)],
        ));
        let z_term = ctx.module.fresh_id();
        cfg.push(Instruction::new(
            Op::IMul,
            Some(uint_ty),
            Some(z_term),
            vec![Operand::IdRef(wg_z), Operand::IdRef(grid_xy)],
        ));
        let y_term = ctx.module.fresh_id();
        cfg.push(Instruction::new(
            Op::IMul,
            Some(uint_ty),
            Some(y_term),
            vec![Operand::IdRef(wg_y), Operand::IdRef(grid_x)],
        ));
        let z_plus_y = ctx.module.fresh_id();
        cfg.push(Instruction::new(
            Op::IAdd,
            Some(uint_ty),
            Some(z_plus_y),
            vec![Operand::IdRef(z_term), Operand::IdRef(y_term)],
        ));
        let ogid = ctx.module.fresh_id();
        cfg.push(Instruction::new(
            Op::IAdd,
            Some(uint_ty),
            Some(ogid),
            vec![Operand::IdRef(z_plus_y), Operand::IdRef(wg_x)],
        ));
        let lid = ctx.module.fresh_id();
        cfg.push(Instruction::new(
            Op::Load,
            Some(uint_ty),
            Some(lid),
            vec![Operand::IdRef(lid_var)],
        ));

        if let Some((wg_payload_var, payload_pointee, payload_ssbo_var)) = payload_info {
            let stride_bytes = grid_params_load_field(ctx, &mut cfg, grid_params_var, 3);
            let stride_words = ctx.module.fresh_id();
            cfg.push(Instruction::new(
                Op::ShiftRightLogical,
                Some(uint_ty),
                Some(stride_words),
                vec![Operand::IdRef(stride_bytes), Operand::IdRef(c2)],
            ));
            let base_word = ctx.module.fresh_id();
            cfg.push(Instruction::new(
                Op::IMul,
                Some(uint_ty),
                Some(base_word),
                vec![Operand::IdRef(ogid), Operand::IdRef(stride_words)],
            ));
            let mut indices = Vec::new();
            emit_payload_copy_at(
                ctx,
                &defs,
                &mut cfg,
                PayloadCopyDir::WorkgroupToSsbo,
                wg_payload_var,
                &mut indices,
                payload_pointee,
                c0,
                Some(0),
                payload_ssbo_var,
                base_word,
                lid,
                local_total,
                false,
            )?;
            let wg_scope = ctx.const_uint(Scope::Workgroup as u32);
            let sem = ctx.const_uint(
                (MemorySemantics::ACQUIRE_RELEASE
                    | MemorySemantics::WORKGROUP_MEMORY
                    | MemorySemantics::UNIFORM_MEMORY)
                    .bits(),
            );
            cfg.push(Instruction::new(
                Op::ControlBarrier,
                None,
                None,
                vec![
                    Operand::IdScope(wg_scope),
                    Operand::IdScope(wg_scope),
                    Operand::IdMemorySemantics(sem),
                ],
            ));
        }

        emit_lane0_guard(ctx, &mut cfg, lid, |ctx, cfg| {
            let ind_base = ctx.module.fresh_id();
            cfg.push(Instruction::new(
                Op::IMul,
                Some(uint_ty),
                Some(ind_base),
                vec![Operand::IdRef(ogid), Operand::IdRef(c3)],
            ));
            for (lane, idx_const) in [c0, c1, c2].into_iter().enumerate() {
                let p = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::AccessChain,
                    Some(wg_u32_ptr_ty),
                    Some(p),
                    vec![Operand::IdRef(grid_var), Operand::IdRef(idx_const)],
                ));
                let dim = ctx.module.fresh_id();
                cfg.push(Instruction::new(
                    Op::Load,
                    Some(uint_ty),
                    Some(dim),
                    vec![Operand::IdRef(p)],
                ));
                let dst_idx = if lane == 0 {
                    ind_base
                } else {
                    let id = ctx.module.fresh_id();
                    cfg.push(Instruction::new(
                        Op::IAdd,
                        Some(uint_ty),
                        Some(id),
                        vec![Operand::IdRef(ind_base), Operand::IdRef(idx_const)],
                    ));
                    id
                };
                ssbo_u32_store(ctx, cfg, indirect_var, dst_idx, dim);
            }
            Ok(())
        })?;
        cfg.push(Instruction::new(Op::Return, None, None, vec![]));

        let new_blocks = cfg.finish();
        ctx.module.functions[entry_idx]
            .blocks
            .splice(bi..=bi, new_blocks);
    }
    Ok(())
}

fn finalize_emulated_mesh_stage(ctx: &mut Ctx, entry_idx: usize) -> Result<(), String> {
    let Some(wg_payload_var) = ctx.task_payload_var else {
        // Mesh-only stage without payload: keep 100% pure hardware MeshEXT with no 673..675 bindings.
        return Ok(());
    };
    let payload_pointee = find_variable_pointee_type(ctx, wg_payload_var)
        .ok_or_else(|| "emulated mesh payload variable has no pointee type".to_string())?;
    let uint_ty = ctx.ty_uint();
    let sint_ty = ctx.ty_sint();
    let grid_params_var = make_emulated_grid_params_ssbo(ctx)?;
    let payload_ssbo_var = make_emulated_u32_ssbo(
        ctx,
        crate::reflect::MESH_EMULATED_PAYLOAD_BINDING,
        true,
    )?;
    let draw_id_var = ensure_input_builtin_var(ctx, BuiltIn::DrawIndex, sint_ty);
    let lid_var = ensure_input_builtin_var(ctx, BuiltIn::LocalInvocationIndex, uint_ty);
    let (defs, _) = collect_defs_and_value_types(ctx, entry_idx);
    let local_total = ctx.kernel_local_size[0]
        .saturating_mul(ctx.kernel_local_size[1])
        .saturating_mul(ctx.kernel_local_size[2])
        .max(1);

    let Some(orig_label) = ctx.module.functions[entry_idx]
        .blocks
        .first()
        .and_then(|b| b.label.as_ref())
        .and_then(|l| l.result_id)
    else {
        return Ok(());
    };
    let old_insts = ctx.module.functions[entry_idx].blocks[0].instructions.clone();
    // Split right after leading OpVariables + zero_initialize_workgroup_memory's stores & barrier.
    let wg_vars: HashSet<Word> = ctx
        .module
        .types_global_values
        .iter()
        .chain(ctx.new_globals.iter())
        .filter(|i| {
            i.class.opcode == Op::Variable
                && i.operands.first() == Some(&Operand::StorageClass(StorageClass::Workgroup))
        })
        .filter_map(|i| i.result_id)
        .collect();
    let first_non_var = old_insts
        .iter()
        .position(|i| i.class.opcode != Op::Variable)
        .unwrap_or(old_insts.len());
    let mut split_at = first_non_var;
    {
        let mut cursor = first_non_var;
        while cursor < old_insts.len()
            && old_insts[cursor].class.opcode == Op::Store
            && matches!(
                old_insts[cursor].operands.first(),
                Some(Operand::IdRef(dst)) if wg_vars.contains(dst)
            )
        {
            cursor += 1;
        }
        if cursor > first_non_var
            && cursor < old_insts.len()
            && old_insts[cursor].class.opcode == Op::ControlBarrier
        {
            split_at = cursor + 1;
        }
    }

    let prefix = old_insts[..split_at].to_vec();
    let suffix = old_insts[split_at..].to_vec();
    let c0 = ctx.const_uint(0);
    let c2 = ctx.const_uint(2);

    let mut cfg = CfgBuilder::new(orig_label, prefix);
    let draw_id_s = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::Load,
        Some(sint_ty),
        Some(draw_id_s),
        vec![Operand::IdRef(draw_id_var)],
    ));
    let draw_id = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::Bitcast,
        Some(uint_ty),
        Some(draw_id),
        vec![Operand::IdRef(draw_id_s)],
    ));
    let stride_bytes = grid_params_load_field(ctx, &mut cfg, grid_params_var, 3);
    let stride_words = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::ShiftRightLogical,
        Some(uint_ty),
        Some(stride_words),
        vec![Operand::IdRef(stride_bytes), Operand::IdRef(c2)],
    ));
    let base_word = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::IMul,
        Some(uint_ty),
        Some(base_word),
        vec![Operand::IdRef(draw_id), Operand::IdRef(stride_words)],
    ));
    let lid = ctx.module.fresh_id();
    cfg.push(Instruction::new(
        Op::Load,
        Some(uint_ty),
        Some(lid),
        vec![Operand::IdRef(lid_var)],
    ));
    let mut indices = Vec::new();
    emit_payload_copy_at(
        ctx,
        &defs,
        &mut cfg,
        PayloadCopyDir::SsboToWorkgroup,
        wg_payload_var,
        &mut indices,
        payload_pointee,
        c0,
        Some(0),
        payload_ssbo_var,
        base_word,
        lid,
        local_total,
        false,
    )?;
    emit_workgroup_barrier(ctx, &mut cfg.cur_insts);
    let tail_label = cfg.cur_label;
    cfg.cur_insts.extend(suffix);
    let new_blocks = cfg.finish();
    let new_block_count = new_blocks.len();

    ctx.module.functions[entry_idx]
        .blocks
        .splice(0..=0, new_blocks);
    // Remap any OpPhi predecessor in original successor blocks referencing block 0's original
    // label to the split tail label (never rewrite OpPhis inside the newly spliced prologue blocks!).
    if tail_label != orig_label {
        for blk in &mut ctx.module.functions[entry_idx].blocks[new_block_count..] {
            for inst in &mut blk.instructions {
                if inst.class.opcode == Op::Phi {
                    for pair in inst.operands.chunks_exact_mut(2) {
                        if pair[1] == Operand::IdRef(orig_label) {
                            pair[1] = Operand::IdRef(tail_label);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::meta::MeshTopology;
    use crate::passes::{Stage, TransformOptions};
    use crate::reflect::ShaderStage;
    use crate::spirv_module::load_bytes;
    use crate::spirv_operand::Operand;
    use spirv::{BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, Op, StorageClass};
    use std::path::Path;

    fn translate_unvalidated(
        ll: &str,
        stage: Stage,
        local_size: [u32; 3],
    ) -> (crate::spirv_module::Module, crate::reflect::ShaderReflection) {
        let mut opts = TransformOptions::default();
        opts.kernel_local_size = local_size;
        let (bytes, refl) = crate::translate_sanitized_native_reflected_unvalidated(
            ll,
            stage,
            Path::new(""),
            opts,
            None,
        )
        .expect("translate mesh/object shader");
        let module = load_bytes(&bytes).expect("parse emitted SPIR-V");
        (module, refl)
    }

    fn has_capability(m: &crate::spirv_module::Module, cap: Capability) -> bool {
        m.capabilities
            .iter()
            .any(|i| i.operands.first() == Some(&Operand::Capability(cap)))
    }

    fn has_extension(m: &crate::spirv_module::Module, ext: &str) -> bool {
        m.extensions
            .iter()
            .any(|i| i.operands.first() == Some(&Operand::LiteralString(ext.to_string())))
    }

    fn has_exec_mode(m: &crate::spirv_module::Module, mode: ExecutionMode, lit: Option<u32>) -> bool {
        m.execution_modes.iter().any(|i| {
            i.operands.get(1) == Some(&Operand::ExecutionMode(mode))
                && lit.map_or(true, |v| i.operands.get(2) == Some(&Operand::LiteralBit32(v)))
        })
    }

    fn has_builtin(m: &crate::spirv_module::Module, b: BuiltIn) -> bool {
        m.annotations.iter().any(|i| match i.class.opcode {
            Op::Decorate => {
                i.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn))
                    && i.operands.get(2) == Some(&Operand::BuiltIn(b))
            }
            Op::MemberDecorate => {
                i.operands.get(2) == Some(&Operand::Decoration(Decoration::BuiltIn))
                    && i.operands.get(3) == Some(&Operand::BuiltIn(b))
            }
            _ => false,
        })
    }

    fn assert_no_output_loads(m: &crate::spirv_module::Module) {
        let mut ptr_sc = std::collections::HashMap::new();
        for inst in &m.types_global_values {
            if inst.class.opcode == Op::TypePointer {
                if let (Some(id), Some(Operand::StorageClass(sc))) =
                    (inst.result_id, inst.operands.first())
                {
                    ptr_sc.insert(id, *sc);
                }
            }
        }
        let mut val_sc = std::collections::HashMap::new();
        for inst in m.all_inst_iter() {
            if let (Some(id), Some(rty)) = (inst.result_id, inst.result_type) {
                if let Some(&sc) = ptr_sc.get(&rty) {
                    val_sc.insert(id, sc);
                }
            }
        }
        for inst in m.all_inst_iter() {
            if inst.class.opcode == Op::Load {
                if let Some(Operand::IdRef(ptr)) = inst.operands.first() {
                    assert_ne!(
                        val_sc.get(ptr),
                        Some(&StorageClass::Output),
                        "MeshEXT Output variables are write-only; found illegal OpLoad on {ptr}"
                    );
                }
            }
        }
    }

    #[test]
    fn object_stage_16kib_payload_and_emit_mesh_tasks() {
        let ll = r#"
%struct.Payload = type { <4 x float>, [4092 x i32] }

define void @obj_main(ptr addrspace(6) %payload, ptr addrspace(1) %mgp, i32 %tid) {
entry:
  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %do_emit, label %done

do_emit:
  %p0 = getelementptr inbounds %struct.Payload, ptr addrspace(6) %payload, i32 0, i32 0
  store <4 x float> <float 0.25, float -0.25, float 0.0, float 1.0>, ptr addrspace(6) %p0
  %p_last = getelementptr inbounds %struct.Payload, ptr addrspace(6) %payload, i32 0, i32 1, i32 4091
  store i32 42, ptr addrspace(6) %p_last
  call void @air.set_mesh_properties(ptr addrspace(1) %mgp, <3 x i32> <i32 2, i32 1, i32 1>)
  br label %done

done:
  ret void
}

declare void @air.set_mesh_properties(ptr addrspace(1), <3 x i32>)

!air.object = !{!0}
!0 = !{ptr @obj_main, !1, !2, !6}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.payload", !"air.arg_type_size", i32 16384, !"air.arg_type_name", !"Payload"}
!4 = !{i32 1, !"air.mesh_grid_properties"}
!5 = !{i32 2, !"air.thread_index_in_threadgroup"}
!6 = !{!"air.max_total_threadgroups_per_mesh_grid", i32 64}
"#;
        let (module, refl) = translate_unvalidated(ll, Stage::Object, [32, 1, 1]);
        assert!(has_capability(&module, Capability::MeshShadingEXT));
        assert!(has_extension(&module, "SPV_EXT_mesh_shader"));
        assert!(module
            .entry_points
            .iter()
            .any(|e| e.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::TaskEXT))));
        assert!(has_exec_mode(&module, ExecutionMode::LocalSize, Some(32)));
        let payload_var = module
            .types_global_values
            .iter()
            .find(|i| {
                i.class.opcode == Op::Variable
                    && i.operands.first()
                        == Some(&Operand::StorageClass(StorageClass::TaskPayloadWorkgroupEXT))
            })
            .expect("TaskPayloadWorkgroupEXT variable");
        let emit_inst = module
            .all_inst_iter()
            .find(|i| i.class.opcode == Op::EmitMeshTasksEXT)
            .expect("OpEmitMeshTasksEXT terminator");
        assert_eq!(
            emit_inst.operands.get(3),
            Some(&Operand::IdRef(payload_var.result_id.unwrap())),
            "OpEmitMeshTasksEXT must reference the TaskPayloadWorkgroupEXT variable"
        );
        assert_eq!(refl.stage, ShaderStage::Object);
        assert_eq!(refl.kernel_dispatch, None);
        let obj = refl.object.expect("object reflection");
        assert!(obj.has_payload);
        assert_eq!(obj.payload_size, Some(16384));
        assert_eq!(obj.max_total_threadgroups_per_mesh_grid, Some(64));
    }

    #[test]
    fn mesh_stage_triangle_payload_per_primitive_and_builtins() {
        let ll = r#"
%struct.Payload = type { <4 x float>, [4092 x i32] }

define void @mesh_main(ptr addrspace(6) %payload, ptr addrspace(1) %out_mesh, i32 %tid) {
entry:
  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %emit, label %done

emit:
  call void @air.set_mesh_primitive_count(ptr addrspace(1) %out_mesh, i32 1)
  %p0 = getelementptr inbounds %struct.Payload, ptr addrspace(6) %payload, i32 0, i32 0
  %off = load <4 x float>, ptr addrspace(6) %p0
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 0, <4 x float> %off)
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 1, <4 x float> <float 0.5, float -0.5, float 0.0, float 1.0>)
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 2, <4 x float> <float 0.0, float 0.5, float 0.0, float 1.0>)
  call void @air.set_mesh_vertex_attribute.v4f32(ptr addrspace(1) %out_mesh, i32 0, i32 0, <4 x float> <float 1.0, float 0.0, float 0.0, float 1.0>)
  call void @air.set_mesh_vertex_attribute.v4f32(ptr addrspace(1) %out_mesh, i32 1, i32 0, <4 x float> <float 0.0, float 1.0, float 0.0, float 1.0>)
  call void @air.set_mesh_vertex_attribute.v4f32(ptr addrspace(1) %out_mesh, i32 2, i32 0, <4 x float> <float 0.0, float 0.0, float 1.0, float 1.0>)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 0, i32 0)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 1, i32 1)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 2, i32 2)
  call void @air.set_mesh_primitive_attribute.v4f32(ptr addrspace(1) %out_mesh, i32 0, i32 1, <4 x float> <float 0.5, float 0.5, float 0.5, float 1.0>)
  call void @air.set_mesh_primitive_culled(ptr addrspace(1) %out_mesh, i32 0, i1 false)
  call void @air.set_mesh_render_target_array_index(ptr addrspace(1) %out_mesh, i32 0, i32 0)
  call void @air.set_mesh_viewport_array_index(ptr addrspace(1) %out_mesh, i32 0, i32 0)
  br label %done

done:
  ret void
}

declare void @air.set_mesh_primitive_count(ptr addrspace(1), i32)
declare void @air.set_mesh_vertex_position(ptr addrspace(1), i32, <4 x float>)
declare void @air.set_mesh_vertex_attribute.v4f32(ptr addrspace(1), i32, i32, <4 x float>)
declare void @air.set_mesh_index(ptr addrspace(1), i32, i32)
declare void @air.set_mesh_primitive_attribute.v4f32(ptr addrspace(1), i32, i32, <4 x float>)
declare void @air.set_mesh_primitive_culled(ptr addrspace(1), i32, i1)
declare void @air.set_mesh_render_target_array_index(ptr addrspace(1), i32, i32)
declare void @air.set_mesh_viewport_array_index(ptr addrspace(1), i32, i32)

!air.mesh = !{!0}
!0 = !{ptr @mesh_main, !1, !2, !10}
!1 = !{!6, !7, !8, !9}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.payload", !"air.arg_type_size", i32 16384, !"air.arg_type_name", !"Payload"}
!4 = !{i32 1, !"air.mesh", !"air.arg_type_name", !"mesh<VertexOut, PrimOut, 3, 1, topology::triangle>"}
!5 = !{i32 2, !"air.thread_index_in_threadgroup"}
!6 = !{i32 0, !"air.position"}
!7 = !{i32 1, !"air.vertex_output", !"air.location_index", i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"v_color"}
!8 = !{i32 0, !"air.primitive_output", !"air.location_index", i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"p_tint"}
!9 = !{i32 1, !"air.primitive_culled"}
!10 = !{!"air.mesh_topology", !"triangle", !"air.max_vertices", i32 3, !"air.max_primitives", i32 1}
"#;
        let (module, refl) = translate_unvalidated(ll, Stage::Mesh, [32, 1, 1]);
        assert!(has_capability(&module, Capability::MeshShadingEXT));
        assert!(has_extension(&module, "SPV_EXT_mesh_shader"));
        assert!(module
            .entry_points
            .iter()
            .any(|e| e.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::MeshEXT))));
        assert!(has_exec_mode(&module, ExecutionMode::OutputVertices, Some(3)));
        assert!(has_exec_mode(&module, ExecutionMode::OutputPrimitivesEXT, Some(1)));
        assert!(has_exec_mode(&module, ExecutionMode::OutputTrianglesEXT, None));
        assert!(has_builtin(&module, BuiltIn::Position));
        assert!(has_builtin(&module, BuiltIn::PrimitiveTriangleIndicesEXT));
        assert!(has_builtin(&module, BuiltIn::CullPrimitiveEXT));
        assert!(has_builtin(&module, BuiltIn::Layer));
        assert!(has_builtin(&module, BuiltIn::ViewportIndex));
        assert!(module
            .all_inst_iter()
            .any(|i| i.class.opcode == Op::SetMeshOutputsEXT));
        assert!(module.annotations.iter().any(|i| {
            i.class.opcode == Op::Decorate
                && i.operands.get(1) == Some(&Operand::Decoration(Decoration::PerPrimitiveEXT))
        }));
        assert_no_output_loads(&module);

        assert_eq!(refl.stage, ShaderStage::Mesh);
        assert_eq!(refl.kernel_dispatch, None);
        let mesh = refl.mesh.expect("mesh reflection");
        assert_eq!(mesh.topology, MeshTopology::Triangle);
        assert_eq!(mesh.max_vertices, 3);
        assert_eq!(mesh.max_primitives, 1);
        assert!(mesh.has_payload);
        assert_eq!(mesh.payload_size, Some(16384));
        assert!(mesh.writes_position);
        assert!(mesh.writes_cull_primitive);
        assert!(mesh.writes_layer);
        assert!(mesh.writes_viewport_index);
        assert_eq!(mesh.vertex_outputs.len(), 1);
        assert_eq!(mesh.vertex_outputs[0].location, 0);
        assert_eq!(mesh.primitive_outputs.len(), 1);
        assert_eq!(mesh.primitive_outputs[0].location, 1);
        assert!(mesh.primitive_outputs[0].per_primitive);
    }

    #[test]
    fn mesh_stage_point_line_and_late_primitive_count_cull_loop() {
        let ll_line = r#"
define void @line_mesh(ptr addrspace(1) %out_mesh, i32 %tid, ptr addrspace(1) %count_buf) {
entry:
  %c = load i32, ptr addrspace(1) %count_buf
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 0, <4 x float> <float -0.5, float 0.0, float 0.0, float 1.0>)
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 1, <4 x float> <float 0.5, float 0.0, float 0.0, float 1.0>)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 0, i32 0)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 1, i32 1)
  call void @air.set_mesh_primitive_count(ptr addrspace(1) %out_mesh, i32 %c)
  ret void
}
declare void @air.set_mesh_vertex_position(ptr addrspace(1), i32, <4 x float>)
declare void @air.set_mesh_index(ptr addrspace(1), i32, i32)
declare void @air.set_mesh_primitive_count(ptr addrspace(1), i32)
!air.mesh = !{!0}
!0 = !{ptr @line_mesh, !1, !2, !6}
!1 = !{!5}
!2 = !{!3, !4, !7}
!3 = !{i32 0, !"air.mesh", !"air.arg_type_name", !"mesh<V, void, 4, 2, topology::line>"}
!4 = !{i32 1, !"air.thread_index_in_threadgroup"}
!5 = !{i32 0, !"air.position"}
!6 = !{!"air.mesh_topology", !"line", !"air.max_vertices", i32 4, !"air.max_primitives", i32 2}
!7 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1}
"#;
        let (module, refl) = translate_unvalidated(ll_line, Stage::Mesh, [1, 1, 1]);
        assert!(has_exec_mode(&module, ExecutionMode::OutputLinesEXT, None));
        assert!(has_builtin(&module, BuiltIn::PrimitiveLineIndicesEXT));
        assert!(has_builtin(&module, BuiltIn::CullPrimitiveEXT));
        assert_no_output_loads(&module);
        assert_eq!(refl.mesh.unwrap().topology, MeshTopology::Line);

        let ll_point = r#"
define void @point_mesh(ptr addrspace(1) %out_mesh, <3 x i32> %wgid, <3 x i32> %lid, <3 x i32> %gid) {
entry:
  call void @air.mesh.set_primitive_count(ptr addrspace(1) %out_mesh, i32 1)
  %x = extractelement <3 x i32> %gid, i32 0
  %xf = sitofp i32 %x to float
  %p0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %xf, i32 0
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 0, <4 x float> %p0)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 0, i32 0)
  ret void
}
declare void @air.mesh.set_primitive_count(ptr addrspace(1), i32)
declare void @air.set_mesh_vertex_position(ptr addrspace(1), i32, <4 x float>)
declare void @air.set_mesh_index(ptr addrspace(1), i32, i32)
!air.mesh = !{!0}
!0 = !{ptr @point_mesh, !1, !2, !8}
!1 = !{!7}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.mesh", !"air.arg_type_name", !"mesh<V, void, 1, 1, topology::point>"}
!4 = !{i32 1, !"air.threadgroup_position_in_grid"}
!5 = !{i32 2, !"air.thread_position_in_threadgroup"}
!6 = !{i32 3, !"air.thread_position_in_grid"}
!7 = !{i32 0, !"air.position"}
!8 = !{!"air.mesh_topology", !"point", !"air.max_vertices", i32 1, !"air.max_primitives", i32 1}
"#;
        let (pt_mod, pt_refl) = translate_unvalidated(ll_point, Stage::Mesh, [1, 1, 1]);
        assert!(has_exec_mode(&pt_mod, ExecutionMode::OutputPoints, None));
        assert!(has_builtin(&pt_mod, BuiltIn::PrimitivePointIndicesEXT));
        assert!(has_builtin(&pt_mod, BuiltIn::WorkgroupId));
        assert!(has_builtin(&pt_mod, BuiltIn::LocalInvocationId));
        assert!(has_builtin(&pt_mod, BuiltIn::GlobalInvocationId));
        assert_no_output_loads(&pt_mod);
        let pt_mesh = pt_refl.mesh.unwrap();
        assert_eq!(pt_mesh.topology, MeshTopology::Point);
        assert!(!pt_mesh.has_payload);
    }

    #[test]
    fn fragment_per_primitive_input_emits_mesh_capability_and_decoration() {
        let ll = r#"
define <4 x float> @frag_main(<4 x float> %v_col, <4 x float> %p_tint) {
entry:
  %out = fmul <4 x float> %v_col, %p_tint
  ret <4 x float> %out
}
!air.fragment = !{!0}
!0 = !{ptr @frag_main, !1, !2}
!1 = !{!5}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.fragment_input", !"air.location_index", i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"v_color"}
!4 = !{i32 1, !"air.primitive_data", !"air.location_index", i32 1, !"air.arg_type_name", !"float4", !"air.arg_name", !"p_tint"}
!5 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
"#;
        let (module, refl) = translate_unvalidated(ll, Stage::Fragment, [1, 1, 1]);
        assert!(has_capability(&module, Capability::MeshShadingEXT));
        assert!(has_extension(&module, "SPV_EXT_mesh_shader"));
        assert!(module.annotations.iter().any(|i| {
            i.class.opcode == Op::Decorate
                && i.operands.get(1) == Some(&Operand::Decoration(Decoration::PerPrimitiveEXT))
        }));
        assert_eq!(refl.varyings.len(), 2);
        assert!(!refl.varyings[0].per_primitive);
        assert!(refl.varyings[1].per_primitive);
    }

    fn translate_emulated(
        ll: &str,
        stage: Stage,
        local_size: [u32; 3],
    ) -> (crate::spirv_module::Module, crate::reflect::ShaderReflection) {
        let mut opts = TransformOptions::default().with_emulated_mesh_payload();
        opts.kernel_local_size = local_size;
        let (bytes, refl) = crate::translate_sanitized_native_reflected_unvalidated(
            ll,
            stage,
            Path::new(""),
            opts,
            None,
        )
        .expect("translate emulated mesh/object shader");
        let module = load_bytes(&bytes).expect("parse emitted SPIR-V");
        (module, refl)
    }

    fn has_binding(m: &crate::spirv_module::Module, binding: u32) -> bool {
        m.annotations.iter().any(|i| {
            i.class.opcode == Op::Decorate
                && i.operands.get(1) == Some(&Operand::Decoration(Decoration::Binding))
                && i.operands.get(2) == Some(&Operand::LiteralBit32(binding))
        })
    }

    #[test]
    fn emulated_object_stage_16kib_payload_emits_glcompute_and_ssbo_bindings() {
        let ll = r#"
%struct.Payload = type { <4 x float>, [4092 x i32] }

define void @obj_main(ptr addrspace(6) %payload, ptr addrspace(1) %mgp, i32 %tid) {
entry:
  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %do_emit, label %done

do_emit:
  %p0 = getelementptr inbounds %struct.Payload, ptr addrspace(6) %payload, i32 0, i32 0
  store <4 x float> <float 0.25, float -0.25, float 0.0, float 1.0>, ptr addrspace(6) %p0
  %p_last = getelementptr inbounds %struct.Payload, ptr addrspace(6) %payload, i32 0, i32 1, i32 4091
  store i32 42, ptr addrspace(6) %p_last
  call void @air.set_mesh_properties(ptr addrspace(1) %mgp, <3 x i32> <i32 2, i32 1, i32 1>)
  br label %done

done:
  ret void
}

declare void @air.set_mesh_properties(ptr addrspace(1), <3 x i32>)

!air.object = !{!0}
!0 = !{ptr @obj_main, !1, !2, !6}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.payload", !"air.arg_type_size", i32 16384, !"air.arg_type_name", !"Payload"}
!4 = !{i32 1, !"air.mesh_grid_properties"}
!5 = !{i32 2, !"air.thread_index_in_threadgroup"}
!6 = !{!"air.max_total_threadgroups_per_mesh_grid", i32 64}
"#;
        let (module, refl) = translate_emulated(ll, Stage::Object, [32, 1, 1]);
        assert!(
            !has_capability(&module, Capability::MeshShadingEXT),
            "emulated Object stage must NOT require MeshShadingEXT"
        );
        assert!(!has_extension(&module, "SPV_EXT_mesh_shader"));
        assert!(module.entry_points.iter().any(|e| {
            e.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::GLCompute))
        }));
        assert!(has_exec_mode(&module, ExecutionMode::LocalSize, Some(32)));
        assert!(!module
            .all_inst_iter()
            .any(|i| i.class.opcode == Op::EmitMeshTasksEXT));
        assert!(!module.types_global_values.iter().any(|i| {
            i.class.opcode == Op::Variable
                && i.operands.first()
                    == Some(&Operand::StorageClass(StorageClass::TaskPayloadWorkgroupEXT))
        }));
        assert!(has_builtin(&module, BuiltIn::WorkgroupId));
        assert!(has_builtin(&module, BuiltIn::LocalInvocationIndex));
        assert!(has_binding(&module, 673));
        assert!(has_binding(&module, 674));
        assert!(has_binding(&module, 675));

        assert_eq!(refl.stage, ShaderStage::Object);
        let obj = refl.object.expect("object reflection");
        assert!(obj.has_payload);
        assert_eq!(obj.payload_size, Some(16384));
        assert!(obj.emulated_payload);
        assert_eq!(obj.payload_stride, Some(16384));
        assert!(refl.bindings.iter().any(|b| {
            b.kind == crate::reflect::ResourceKind::MeshEmulatedGridParams
                && b.descriptor
                    .as_ref()
                    .is_some_and(|d| d.set == 0 && d.binding == 673)
        }));
        assert!(refl.bindings.iter().any(|b| {
            b.kind == crate::reflect::ResourceKind::MeshEmulatedPayload
                && b.descriptor
                    .as_ref()
                    .is_some_and(|d| d.set == 0 && d.binding == 674)
        }));
        assert!(refl.bindings.iter().any(|b| {
            b.kind == crate::reflect::ResourceKind::MeshEmulatedIndirect
                && b.descriptor
                    .as_ref()
                    .is_some_and(|d| d.set == 0 && d.binding == 675)
        }));
    }

    #[test]
    fn emulated_object_stage_without_payload_emits_673_and_675_only() {
        let ll = r#"
define void @obj_nopayload(ptr addrspace(1) %mgp) {
entry:
  call void @air.set_mesh_properties(ptr addrspace(1) %mgp, <3 x i32> <i32 1, i32 1, i32 1>)
  ret void
}
declare void @air.set_mesh_properties(ptr addrspace(1), <3 x i32>)
!air.object = !{!0}
!0 = !{ptr @obj_nopayload, !1, !2}
!1 = !{}
!2 = !{!3}
!3 = !{i32 0, !"air.mesh_grid_properties"}
"#;
        let (module, refl) = translate_emulated(ll, Stage::Object, [1, 1, 1]);
        assert!(!has_capability(&module, Capability::MeshShadingEXT));
        assert!(module.entry_points.iter().any(|e| {
            e.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::GLCompute))
        }));
        assert!(has_binding(&module, 673));
        assert!(!has_binding(&module, 674));
        assert!(has_binding(&module, 675));
        let obj = refl.object.expect("object reflection");
        assert!(!obj.has_payload);
        assert!(obj.emulated_payload);
        assert_eq!(obj.payload_stride, None);
    }

    #[test]
    fn emulated_mesh_stage_with_payload_uses_draw_index_and_ssbo_and_mesh_only_unchanged() {
        let ll_with_payload = r#"
%struct.Payload = type { <4 x float>, [4092 x i32] }

define void @mesh_main(ptr addrspace(6) %payload, ptr addrspace(1) %out_mesh, i32 %tid) {
entry:
  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %emit, label %done

emit:
  call void @air.set_mesh_primitive_count(ptr addrspace(1) %out_mesh, i32 1)
  %p0 = getelementptr inbounds %struct.Payload, ptr addrspace(6) %payload, i32 0, i32 0
  %off = load <4 x float>, ptr addrspace(6) %p0
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 0, <4 x float> %off)
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 1, <4 x float> <float 0.5, float -0.5, float 0.0, float 1.0>)
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 2, <4 x float> <float 0.0, float 0.5, float 0.0, float 1.0>)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 0, i32 0)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 1, i32 1)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 2, i32 2)
  br label %done

done:
  ret void
}
declare void @air.set_mesh_primitive_count(ptr addrspace(1), i32)
declare void @air.set_mesh_vertex_position(ptr addrspace(1), i32, <4 x float>)
declare void @air.set_mesh_index(ptr addrspace(1), i32, i32)
!air.mesh = !{!0}
!0 = !{ptr @mesh_main, !1, !2, !7}
!1 = !{!6}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.payload", !"air.arg_type_size", i32 16384, !"air.arg_type_name", !"Payload"}
!4 = !{i32 1, !"air.mesh", !"air.arg_type_name", !"mesh<V, void, 3, 1, topology::triangle>"}
!5 = !{i32 2, !"air.thread_index_in_threadgroup"}
!6 = !{i32 0, !"air.position"}
!7 = !{!"air.mesh_topology", !"triangle", !"air.max_vertices", i32 3, !"air.max_primitives", i32 1}
"#;
        let (module, refl) = translate_emulated(ll_with_payload, Stage::Mesh, [32, 1, 1]);
        assert!(has_capability(&module, Capability::MeshShadingEXT));
        assert!(has_capability(&module, Capability::DrawParameters));
        assert!(has_extension(&module, "SPV_EXT_mesh_shader"));
        assert!(module.entry_points.iter().any(|e| {
            e.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::MeshEXT))
        }));
        assert!(has_builtin(&module, BuiltIn::DrawIndex));
        assert!(!module.types_global_values.iter().any(|i| {
            i.class.opcode == Op::Variable
                && i.operands.first()
                    == Some(&Operand::StorageClass(StorageClass::TaskPayloadWorkgroupEXT))
        }));
        assert!(has_binding(&module, 673));
        assert!(has_binding(&module, 674));
        assert!(!has_binding(&module, 675));
        assert_no_output_loads(&module);

        let mesh = refl.mesh.expect("mesh reflection");
        assert!(mesh.has_payload);
        assert!(mesh.emulated_payload);
        assert_eq!(mesh.payload_stride, Some(16384));
        assert!(refl.bindings.iter().any(|b| {
            b.kind == crate::reflect::ResourceKind::MeshEmulatedGridParams
                && b.descriptor
                    .as_ref()
                    .is_some_and(|d| d.set == 0 && d.binding == 673)
        }));
        assert!(refl.bindings.iter().any(|b| {
            b.kind == crate::reflect::ResourceKind::MeshEmulatedPayload
                && b.descriptor
                    .as_ref()
                    .is_some_and(|d| d.set == 0 && d.binding == 674)
        }));

        // Mesh-only (no payload) must stay pure hardware MeshEXT with no 673..675 or DrawParameters.
        let ll_no_payload = r#"
define void @mesh_only(ptr addrspace(1) %out_mesh) {
entry:
  call void @air.set_mesh_primitive_count(ptr addrspace(1) %out_mesh, i32 1)
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 0, <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 0, i32 0)
  ret void
}
declare void @air.set_mesh_primitive_count(ptr addrspace(1), i32)
declare void @air.set_mesh_vertex_position(ptr addrspace(1), i32, <4 x float>)
declare void @air.set_mesh_index(ptr addrspace(1), i32, i32)
!air.mesh = !{!0}
!0 = !{ptr @mesh_only, !1, !2, !5}
!1 = !{!4}
!2 = !{!3}
!3 = !{i32 0, !"air.mesh", !"air.arg_type_name", !"mesh<V, void, 1, 1, topology::point>"}
!4 = !{i32 0, !"air.position"}
!5 = !{!"air.mesh_topology", !"point", !"air.max_vertices", i32 1, !"air.max_primitives", i32 1}
"#;
        let (mo_mod, mo_refl) = translate_emulated(ll_no_payload, Stage::Mesh, [1, 1, 1]);
        assert!(has_capability(&mo_mod, Capability::MeshShadingEXT));
        assert!(!has_capability(&mo_mod, Capability::DrawParameters));
        assert!(!has_builtin(&mo_mod, BuiltIn::DrawIndex));
        assert!(!has_binding(&mo_mod, 673));
        assert!(!has_binding(&mo_mod, 674));
        assert!(!has_binding(&mo_mod, 675));
        let mo = mo_refl.mesh.expect("mesh-only reflection");
        assert!(!mo.has_payload);
        assert!(!mo.emulated_payload);
        assert_eq!(mo.payload_stride, None);
    }

    #[test]
    fn emulated_object_and_mesh_subword_and_mixed_struct_payloads_lower_cleanly() {
        let ll_obj = r#"
%struct.Mixed = type { i8, i16, half, i32, i64, <3 x float>, [8 x i8], [4 x half] }

define void @obj_mixed(ptr addrspace(6) %payload, ptr addrspace(1) %mgp) {
entry:
  %p0 = getelementptr inbounds %struct.Mixed, ptr addrspace(6) %payload, i32 0, i32 0
  store i8 7, ptr addrspace(6) %p0
  %p4 = getelementptr inbounds %struct.Mixed, ptr addrspace(6) %payload, i32 0, i32 4
  store i64 123456789012345, ptr addrspace(6) %p4
  call void @air.set_mesh_properties(ptr addrspace(1) %mgp, <3 x i32> <i32 1, i32 1, i32 1>)
  ret void
}
declare void @air.set_mesh_properties(ptr addrspace(1), <3 x i32>)
!air.object = !{!0}
!0 = !{ptr @obj_mixed, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.payload", !"air.arg_type_size", i32 64, !"air.arg_type_name", !"Mixed"}
!4 = !{i32 1, !"air.mesh_grid_properties"}
"#;
        let (omod, orefl) = translate_emulated(ll_obj, Stage::Object, [4, 1, 1]);
        assert!(has_binding(&omod, 673) && has_binding(&omod, 674) && has_binding(&omod, 675));
        assert_eq!(orefl.object.unwrap().payload_stride, Some(64));

        let ll_mesh = r#"
%struct.Mixed = type { i8, i16, half, i32, i64, <3 x float>, [8 x i8], [4 x half] }

define void @mesh_mixed(ptr addrspace(6) %payload, ptr addrspace(1) %out_mesh) {
entry:
  %p0 = getelementptr inbounds %struct.Mixed, ptr addrspace(6) %payload, i32 0, i32 0
  %b = load i8, ptr addrspace(6) %p0
  %bi = zext i8 %b to i32
  %bf = uitofp i32 %bi to float
  %pos = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %bf, i32 0
  call void @air.set_mesh_primitive_count(ptr addrspace(1) %out_mesh, i32 1)
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 0, <4 x float> %pos)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 0, i32 0)
  ret void
}
declare void @air.set_mesh_primitive_count(ptr addrspace(1), i32)
declare void @air.set_mesh_vertex_position(ptr addrspace(1), i32, <4 x float>)
declare void @air.set_mesh_index(ptr addrspace(1), i32, i32)
!air.mesh = !{!0}
!0 = !{ptr @mesh_mixed, !1, !2, !6}
!1 = !{!5}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.payload", !"air.arg_type_size", i32 64, !"air.arg_type_name", !"Mixed"}
!4 = !{i32 1, !"air.mesh", !"air.arg_type_name", !"mesh<V, void, 1, 1, topology::point>"}
!5 = !{i32 0, !"air.position"}
!6 = !{!"air.mesh_topology", !"point", !"air.max_vertices", i32 1, !"air.max_primitives", i32 1}
"#;
        let (mmod, mrefl) = translate_emulated(ll_mesh, Stage::Mesh, [4, 1, 1]);
        assert!(has_capability(&mmod, Capability::DrawParameters));
        assert!(has_binding(&mmod, 673) && has_binding(&mmod, 674));
        assert_eq!(mrefl.mesh.unwrap().payload_stride, Some(64));
    }

    #[test]
    fn emulated_mesh_array_first_payload_preserves_phi_seeded_by_local_invocation_index() {
        let ll = r#"
%struct.Payload16K = type { [4096 x i32] }

define void @mesh_arr_first(ptr addrspace(7) %payload, ptr addrspace(1) %out_mesh, i32 %tid) {
entry:
  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %emit, label %done

emit:
  call void @air.set_mesh_primitive_count(ptr addrspace(1) %out_mesh, i32 1)
  %p0 = getelementptr inbounds %struct.Payload16K, ptr addrspace(7) %payload, i32 0, i32 0, i32 0
  %p31 = getelementptr inbounds %struct.Payload16K, ptr addrspace(7) %payload, i32 0, i32 0, i32 31
  %plast = getelementptr inbounds %struct.Payload16K, ptr addrspace(7) %payload, i32 0, i32 0, i32 4095
  %w0 = load i32, ptr addrspace(7) %p0, align 4
  %w31 = load i32, ptr addrspace(7) %p31, align 4
  %wl = load i32, ptr addrspace(7) %plast, align 4
  %s0 = add i32 %w0, %w31
  %s1 = add i32 %s0, %wl
  %sf = sitofp i32 %s1 to float
  %pos = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %sf, i32 0
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 0, <4 x float> %pos)
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 1, <4 x float> <float 1.0, float 0.0, float 0.0, float 1.0>)
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 2, <4 x float> <float 0.0, float 1.0, float 0.0, float 1.0>)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 0, i32 0)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 1, i32 1)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 2, i32 2)
  br label %done

done:
  ret void
}
declare void @air.set_mesh_primitive_count(ptr addrspace(1), i32)
declare void @air.set_mesh_vertex_position(ptr addrspace(1), i32, <4 x float>)
declare void @air.set_mesh_index(ptr addrspace(1), i32, i32)
!air.mesh = !{!0}
!0 = !{ptr @mesh_arr_first, !1, !2, !7}
!1 = !{!6}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.payload", !"air.arg_type_size", i32 16384, !"air.arg_type_name", !"Payload16K"}
!4 = !{i32 1, !"air.mesh", !"air.arg_type_name", !"mesh<V, void, 3, 1, topology::triangle>"}
!5 = !{i32 2, !"air.thread_index_in_threadgroup"}
!6 = !{i32 0, !"air.position"}
!7 = !{!"air.mesh_topology", !"triangle", !"air.max_vertices", i32 3, !"air.max_primitives", i32 1}
"#;
        let (module, refl) = translate_emulated(ll, Stage::Mesh, [32, 1, 1]);
        assert!(refl.mesh.as_ref().is_some_and(|m| m.emulated_payload));
        let lid_var = module
            .annotations
            .iter()
            .find_map(|a| {
                (a.class.opcode == Op::Decorate
                    && a.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn))
                    && a.operands.get(2) == Some(&Operand::BuiltIn(BuiltIn::LocalInvocationIndex)))
                .then(|| match a.operands.first() {
                    Some(Operand::IdRef(id)) => *id,
                    _ => 0,
                })
            })
            .expect("BuiltIn LocalInvocationIndex variable");
        let entry = &module.functions[0];
        let mut preds: std::collections::HashMap<u32, std::collections::HashSet<u32>> =
            std::collections::HashMap::new();
        let mut lid_loads: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for blk in &entry.blocks {
            let lbl = blk.label.as_ref().and_then(|l| l.result_id).unwrap();
            for inst in &blk.instructions {
                if inst.class.opcode == Op::Load
                    && inst.operands.first() == Some(&Operand::IdRef(lid_var))
                {
                    if let Some(res) = inst.result_id {
                        lid_loads.insert(res, lbl);
                    }
                }
            }
            if let Some(term) = blk.instructions.last() {
                match term.class.opcode {
                    Op::Branch => {
                        if let Some(&Operand::IdRef(dst)) = term.operands.first() {
                            preds.entry(dst).or_default().insert(lbl);
                        }
                    }
                    Op::BranchConditional => {
                        for idx in [1, 2] {
                            if let Some(&Operand::IdRef(dst)) = term.operands.get(idx) {
                                preds.entry(dst).or_default().insert(lbl);
                            }
                        }
                    }
                    Op::Switch => {
                        if let Some(&Operand::IdRef(def)) = term.operands.get(1) {
                            preds.entry(def).or_default().insert(lbl);
                        }
                        for pair in term.operands.iter().skip(2).collect::<Vec<_>>().chunks_exact(2)
                        {
                            if let Operand::IdRef(dst) = pair[1] {
                                preds.entry(*dst).or_default().insert(lbl);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut saw_lid_seeded_phi = false;
        for blk in &entry.blocks {
            let lbl = blk.label.as_ref().and_then(|l| l.result_id).unwrap();
            let blk_preds = preds.get(&lbl);
            for inst in &blk.instructions {
                if inst.class.opcode == Op::Phi {
                    for pair in inst.operands.chunks_exact(2) {
                        let (Operand::IdRef(val), Operand::IdRef(pred_lbl)) = (&pair[0], &pair[1])
                        else {
                            panic!("malformed OpPhi operands");
                        };
                        assert!(
                            blk_preds.is_some_and(|p| p.contains(pred_lbl)),
                            "OpPhi in block {lbl} references non-predecessor {pred_lbl}"
                        );
                        if lid_loads.get(val) == Some(pred_lbl) {
                            saw_lid_seeded_phi = true;
                        }
                    }
                }
            }
        }
        assert!(
            saw_lid_seeded_phi,
            "array-first emulated Mesh payload loop must keep an OpPhi seeded by LocalInvocationIndex from its real preheader"
        );
    }

    #[test]
    fn emulated_object_and_mesh_binding_674_collision_and_payloadless_dynamic_sampler() {
        let obj_payload_sampler = r#"
%struct.Payload = type { [16 x i32] }
%struct._texture_2d_t = type opaque
%struct._sampler_t = type opaque

define void @obj_samp_payload(ptr addrspace(6) %payload, ptr addrspace(1) %mgp, ptr addrspace(1) %tex, ptr addrspace(2) %samp) {
entry:
  %c = call <4 x float> @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %samp, <2 x float> <float 0.5, float 0.5>, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %x = extractelement <4 x float> %c, i32 0
  %xi = fptosi float %x to i32
  %p0 = getelementptr inbounds %struct.Payload, ptr addrspace(6) %payload, i32 0, i32 0, i32 0
  store i32 %xi, ptr addrspace(6) %p0, align 4
  call void @air.set_mesh_properties(ptr addrspace(1) %mgp, <3 x i32> <i32 1, i32 1, i32 1>)
  ret void
}
declare <4 x float> @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
declare void @air.set_mesh_properties(ptr addrspace(1), <3 x i32>)
!air.object = !{!0}
!0 = !{ptr @obj_samp_payload, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.payload", !"air.arg_type_size", i32 64, !"air.arg_type_name", !"Payload"}
!4 = !{i32 1, !"air.mesh_grid_properties"}
!5 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, access::sample>"}
!6 = !{i32 3, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler"}
"#;
        let mut opts = TransformOptions::default()
            .with_normalized_sampler_coordinates()
            .with_emulated_mesh_payload();
        opts.kernel_local_size = [4, 1, 1];
        let err = crate::translate_sanitized_native_reflected_unvalidated(
            obj_payload_sampler,
            Stage::Object,
            Path::new(""),
            opts.clone(),
            None,
        )
        .expect_err("emulated object with payload + dynamic sampler must refuse binding 674 collision");
        assert!(err.contains("674"), "expected binding 674 collision error, got: {err}");

        let mesh_payload_sampler = r#"
%struct.Payload = type { [16 x i32] }
%struct._texture_2d_t = type opaque
%struct._sampler_t = type opaque

define void @mesh_samp_payload(ptr addrspace(6) %payload, ptr addrspace(1) %out_mesh, ptr addrspace(1) %tex, ptr addrspace(2) %samp) {
entry:
  %c = call <4 x float> @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %samp, <2 x float> <float 0.5, float 0.5>, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %p0 = getelementptr inbounds %struct.Payload, ptr addrspace(6) %payload, i32 0, i32 0, i32 0
  %w = load i32, ptr addrspace(6) %p0, align 4
  %wf = sitofp i32 %w to float
  %pos = insertelement <4 x float> %c, float %wf, i32 0
  call void @air.set_mesh_primitive_count(ptr addrspace(1) %out_mesh, i32 1)
  call void @air.set_mesh_vertex_position(ptr addrspace(1) %out_mesh, i32 0, <4 x float> %pos)
  call void @air.set_mesh_index(ptr addrspace(1) %out_mesh, i32 0, i32 0)
  ret void
}
declare <4 x float> @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
declare void @air.set_mesh_primitive_count(ptr addrspace(1), i32)
declare void @air.set_mesh_vertex_position(ptr addrspace(1), i32, <4 x float>)
declare void @air.set_mesh_index(ptr addrspace(1), i32, i32)
!air.mesh = !{!0}
!0 = !{ptr @mesh_samp_payload, !1, !2, !8}
!1 = !{!7}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.payload", !"air.arg_type_size", i32 64, !"air.arg_type_name", !"Payload"}
!4 = !{i32 1, !"air.mesh", !"air.arg_type_name", !"mesh<V, void, 1, 1, topology::point>"}
!5 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, access::sample>"}
!6 = !{i32 3, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler"}
!7 = !{i32 0, !"air.position"}
!8 = !{!"air.mesh_topology", !"point", !"air.max_vertices", i32 1, !"air.max_primitives", i32 1}
"#;
        let merr = crate::translate_sanitized_native_reflected_unvalidated(
            mesh_payload_sampler,
            Stage::Mesh,
            Path::new(""),
            opts.clone(),
            None,
        )
        .expect_err("emulated mesh with payload + dynamic sampler must refuse binding 674 collision");
        assert!(merr.contains("674"), "expected binding 674 collision error, got: {merr}");

        // Payload-less emulated Object + dynamic sampler: 673=GridParams, 674=StageResourceMetadata, 675=Indirect.
        let obj_nopayload_sampler = r#"
%struct._texture_2d_t = type opaque
%struct._sampler_t = type opaque

define void @obj_samp_nopayload(ptr addrspace(1) %mgp, ptr addrspace(1) %tex, ptr addrspace(2) %samp) {
entry:
  %c = call <4 x float> @air.sample_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %samp, <2 x float> <float 0.5, float 0.5>, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %x = extractelement <4 x float> %c, i32 0
  %gt = fcmp ogt float %x, 0.0
  %cnt = select i1 %gt, i32 1, i32 0
  %g = insertelement <3 x i32> <i32 1, i32 1, i32 1>, i32 %cnt, i32 0
  call void @air.set_mesh_properties(ptr addrspace(1) %mgp, <3 x i32> %g)
  ret void
}
declare <4 x float> @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
declare void @air.set_mesh_properties(ptr addrspace(1), <3 x i32>)
!air.object = !{!0}
!0 = !{ptr @obj_samp_nopayload, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.mesh_grid_properties"}
!4 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, access::sample>"}
!5 = !{i32 2, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler"}
"#;
        let (bytes, refl) = crate::translate_sanitized_native_reflected_unvalidated(
            obj_nopayload_sampler,
            Stage::Object,
            Path::new(""),
            opts,
            None,
        )
        .expect("payload-less emulated object with dynamic sampler must succeed");
        let module = load_bytes(&bytes).expect("parse SPIR-V");
        let b674_count = module
            .annotations
            .iter()
            .filter(|a| {
                a.class.opcode == Op::Decorate
                    && a.operands.get(1) == Some(&Operand::Decoration(Decoration::Binding))
                    && a.operands.get(2) == Some(&Operand::LiteralBit32(674))
            })
            .count();
        assert_eq!(b674_count, 1, "must have exactly one binding 674 variable");
        let obj = refl.object.expect("object reflection");
        assert!(obj.emulated_payload);
        assert!(!obj.has_payload, "dynamic sampler at 674 must not set has_payload=true");
        assert_eq!(obj.payload_stride, None);
        assert!(refl.bindings.iter().any(|b| {
            b.kind == crate::reflect::ResourceKind::MeshEmulatedGridParams
                && b.descriptor.as_ref().is_some_and(|d| d.binding == 673)
        }));
        assert!(refl.bindings.iter().any(|b| {
            b.kind == crate::reflect::ResourceKind::StageResourceMetadata
                && b.descriptor.as_ref().is_some_and(|d| d.binding == 674)
        }));
        assert!(!refl
            .bindings
            .iter()
            .any(|b| b.kind == crate::reflect::ResourceKind::MeshEmulatedPayload));
        assert!(refl.bindings.iter().any(|b| {
            b.kind == crate::reflect::ResourceKind::MeshEmulatedIndirect
                && b.descriptor.as_ref().is_some_and(|d| d.binding == 675)
        }));
    }

    #[test]
    fn apple_air_v28_mesh_object_intrinsics_metadata_emulated_and_visible_ref() {
        // Exact Apple `air64_v28` (`metalfe-32023.886.1`) mesh/object IR patterns from #169:
        // `air.set_position_mesh`, `air.set_vertex_data_mesh.*`, `air.set_primitive_data_mesh.*`,
        // `air.set_index_mesh` (with `i8` vertex index), `air.set_primitive_count_mesh`,
        // `air.set_threadgroups_per_grid_mesh_properties`, `!air.mesh_type_info`,
        // `!air.mesh_vertex_data` / `!air.mesh_primitive_data`, `!air.max_mesh_work_groups`,
        // and `@helper_add_blue.MTL_VISIBLE_FN_REF` without companion metadata.
        let obj_ll = r#"
%struct.Payload16K = type { [4096 x i32] }

define void @obj_payload_16k(ptr addrspace(6) nocapture writeonly align 4 dereferenceable(16384) %payload, ptr addrspace(3) %mgp.0, ptr addrspace(2) nocapture readonly "air-buffer-no-alias" %cfg, i32 %tid, i32 %tgid) {
entry:
  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %w, label %done
w:
  %c = load <4 x i32>, ptr addrspace(2) %cfg, align 16
  %cx = extractelement <4 x i32> %c, i32 0
  %cy = extractelement <4 x i32> %c, i32 1
  %cz = extractelement <4 x i32> %c, i32 2
  %w0 = add i32 %cx, %tgid
  %p0 = getelementptr inbounds %struct.Payload16K, ptr addrspace(6) %payload, i32 0, i32 0, i32 0
  store i32 %w0, ptr addrspace(6) %p0, align 4
  %p4095 = getelementptr inbounds %struct.Payload16K, ptr addrspace(6) %payload, i32 0, i32 0, i32 4095
  store i32 %cy, ptr addrspace(6) %p4095, align 4
  %g0 = insertelement <3 x i32> <i32 poison, i32 1, i32 1>, i32 %cz, i32 0
  tail call void @air.set_threadgroups_per_grid_mesh_properties(ptr addrspace(3) nocapture %mgp.0, <3 x i32> %g0)
  br label %done
done:
  ret void
}
declare void @air.set_threadgroups_per_grid_mesh_properties(ptr addrspace(3) nocapture, <3 x i32>)
!air.object = !{!14}
!14 = !{ptr @obj_payload_16k, !15, !16, !23}
!15 = !{}
!16 = !{!17, !19, !20, !21, !22}
!17 = !{i32 0, !"air.payload", !"air.struct_type_info", !18, !"air.arg_type_size", i32 16384, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"Payload16K", !"air.arg_name", !"payload"}
!18 = !{i32 0, i32 16384, i32 4, !"uint", !"words", i32 4096}
!19 = !{i32 1, !"air.mesh_grid_properties", !"air.arg_type_name", !"mesh_grid_properties", !"air.arg_name", !"mgp"}
!20 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"cfg"}
!21 = !{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint"}
!22 = !{i32 4, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint"}
!23 = !{!"air.max_mesh_work_groups", i32 4}
"#;
        // Native TaskEXT mode:
        let (nat_obj, nat_obj_refl) = translate_unvalidated(obj_ll, Stage::Object, [32, 1, 1]);
        assert!(nat_obj.entry_points.iter().any(|e| {
            e.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::TaskEXT))
        }));
        assert!(nat_obj
            .functions
            .iter()
            .flat_map(|f| f.blocks.iter())
            .flat_map(|b| b.instructions.iter())
            .any(|i| i.class.opcode == Op::EmitMeshTasksEXT));
        let obj_meta = nat_obj_refl.object.expect("object meta");
        assert_eq!(obj_meta.max_total_threadgroups_per_mesh_grid, Some(4));
        assert_eq!(obj_meta.payload_size, Some(16384));

        // Emulated Object mode (GLCompute + bindings 673/674/675):
        let mut emul_opts = TransformOptions::default().with_emulated_mesh_payload();
        emul_opts.kernel_local_size = [32, 1, 1];
        let (emul_obj_spv, emul_obj_refl) = crate::translate_sanitized_native_reflected_unvalidated(
            obj_ll,
            Stage::Object,
            Path::new(""),
            emul_opts.clone(),
            None,
        )
        .expect("emulated Apple AIR object");
        let emul_obj_m = load_bytes(&emul_obj_spv).expect("parse emulated obj");
        assert!(emul_obj_m.entry_points.iter().any(|e| {
            e.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::GLCompute))
        }));
        assert!(emul_obj_refl.object.as_ref().is_some_and(|o| o.emulated_payload));

        let mesh_ll = r#"
%struct.Payload16K = type { [4096 x i32] }

define void @mesh_payload_16k(ptr addrspace(7) %out.coerce, ptr addrspace(6) nocapture readonly align 4 dereferenceable(16384) %payload, i32 %tid) {
entry:
  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %emit, label %done
emit:
  %p0 = getelementptr inbounds %struct.Payload16K, ptr addrspace(6) %payload, i32 0, i32 0, i32 0
  %w0 = load i32, ptr addrspace(6) %p0, align 4
  %rf = uitofp i32 %w0 to float
  %vc0 = insertelement <4 x float> <float poison, float 0.25, float 0.0, float 1.0>, float %rf, i32 0
  %vc = call <4 x float> @helper_add_blue.MTL_VISIBLE_FN_REF(<4 x float> %vc0)
  tail call void @air.set_position_mesh(ptr addrspace(7) nocapture %out.coerce, i32 0, <4 x float> <float -1.0, float -1.0, float 0.0, float 1.0>)
  tail call void @air.set_position_mesh(ptr addrspace(7) nocapture %out.coerce, i32 1, <4 x float> <float 1.0, float -1.0, float 0.0, float 1.0>)
  tail call void @air.set_position_mesh(ptr addrspace(7) nocapture %out.coerce, i32 2, <4 x float> <float -1.0, float 1.0, float 0.0, float 1.0>)
  tail call void @air.set_position_mesh(ptr addrspace(7) nocapture %out.coerce, i32 3, <4 x float> <float 1.0, float 1.0, float 0.0, float 1.0>)
  tail call void @air.set_vertex_data_mesh.v4f32(ptr addrspace(7) nocapture %out.coerce, i32 0, i32 0, <4 x float> %vc)
  tail call void @air.set_vertex_data_mesh.v4f32(ptr addrspace(7) nocapture %out.coerce, i32 0, i32 1, <4 x float> %vc)
  tail call void @air.set_vertex_data_mesh.v4f32(ptr addrspace(7) nocapture %out.coerce, i32 0, i32 2, <4 x float> %vc)
  tail call void @air.set_vertex_data_mesh.v4f32(ptr addrspace(7) nocapture %out.coerce, i32 0, i32 3, <4 x float> %vc)
  tail call void @air.set_index_mesh(ptr addrspace(7) nocapture %out.coerce, i32 0, i8 0)
  tail call void @air.set_index_mesh(ptr addrspace(7) nocapture %out.coerce, i32 1, i8 1)
  tail call void @air.set_index_mesh(ptr addrspace(7) nocapture %out.coerce, i32 2, i8 3)
  tail call void @air.set_index_mesh(ptr addrspace(7) nocapture %out.coerce, i32 3, i8 0)
  tail call void @air.set_index_mesh(ptr addrspace(7) nocapture %out.coerce, i32 4, i8 3)
  tail call void @air.set_index_mesh(ptr addrspace(7) nocapture %out.coerce, i32 5, i8 2)
  tail call void @air.set_primitive_data_mesh.v4f32(ptr addrspace(7) nocapture %out.coerce, i32 0, i32 0, <4 x float> <float 0.0, float 0.5, float 0.25, float 0.0>)
  tail call void @air.set_primitive_data_mesh.v4f32(ptr addrspace(7) nocapture %out.coerce, i32 0, i32 1, <4 x float> <float 0.0, float 0.5, float 0.25, float 0.0>)
  tail call void @air.set_primitive_count_mesh(ptr addrspace(7) nocapture %out.coerce, i32 2)
  br label %done
done:
  ret void
}
declare void @air.set_position_mesh(ptr addrspace(7) nocapture, i32, <4 x float>)
declare void @air.set_vertex_data_mesh.v4f32(ptr addrspace(7) nocapture, i32, i32, <4 x float>)
declare void @air.set_primitive_data_mesh.v4f32(ptr addrspace(7) nocapture, i32, i32, <4 x float>)
declare void @air.set_index_mesh(ptr addrspace(7) nocapture, i32, i8)
declare void @air.set_primitive_count_mesh(ptr addrspace(7) nocapture, i32)
declare <4 x float> @helper_add_blue.MTL_VISIBLE_FN_REF(<4 x float>) section "air.externally_defined"

!air.mesh = !{!14}
!14 = !{ptr @mesh_payload_16k, !15, !16}
!15 = !{}
!16 = !{!17, !24, !26}
!17 = !{i32 0, !"air.mesh", !18, !"air.arg_type_name", !"mesh<VertOut, PrimOut, 4, 2, triangle>", !"air.arg_name", !"out"}
!18 = !{!"air.mesh_type_info", !19, !22, i32 4, i32 2, !"air.triangle"}
!19 = !{!20, !21}
!20 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!21 = !{!"air.mesh_vertex_data", i32 0, !"user(locn0)", !"air.arg_type_name", !"float4", !"air.arg_name", !"vcolor"}
!22 = !{!23}
!23 = !{!"air.mesh_primitive_data", i32 0, !"user(locn1)", !"air.arg_type_name", !"float4", !"air.arg_name", !"pcolor"}
!24 = !{i32 1, !"air.payload", !"air.struct_type_info", !25, !"air.arg_type_size", i32 16384, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"Payload16K", !"air.arg_name", !"payload"}
!25 = !{i32 0, i32 16384, i32 4, !"uint", !"words", i32 4096}
!26 = !{i32 2, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint"}
"#;
        let helper_ll = r#"
define <4 x float> @helper_add_blue(<4 x float> %c) {
entry:
  %r = insertelement <4 x float> %c, float 1.0, i32 2
  ret <4 x float> %r
}
"#;
        assert_eq!(
            crate::linked_functions::visible_function_reference_symbols(mesh_ll).unwrap(),
            vec!["helper_add_blue".to_string()]
        );
        let linkage = crate::linked_functions::LinkedFunctionLinkage {
            visible_references: vec![crate::linked_functions::LinkedFunctionReference {
                symbol: "helper_add_blue".to_string(),
                module_ll: helper_ll.to_string(),
            }],
            ..Default::default()
        };
        let (linked_mesh, _, _) =
            crate::specialize_linked_module_with_tables(mesh_ll, Stage::Mesh, &linkage)
                .expect("link helper_add_blue.MTL_VISIBLE_FN_REF");
        assert!(!linked_mesh.contains("MTL_VISIBLE_FN_REF"));

        // Native MeshEXT:
        let (nat_m, nat_m_refl) = translate_unvalidated(&linked_mesh, Stage::Mesh, [32, 1, 1]);
        assert!(has_exec_mode(&nat_m, ExecutionMode::OutputTrianglesEXT, None));
        assert!(has_exec_mode(&nat_m, ExecutionMode::OutputVertices, Some(4)));
        assert!(has_exec_mode(&nat_m, ExecutionMode::OutputPrimitivesEXT, Some(2)));
        let mm = nat_m_refl.mesh.expect("mesh reflection");
        assert_eq!(mm.topology, MeshTopology::Triangle);
        assert_eq!(mm.max_vertices, 4);
        assert_eq!(mm.max_primitives, 2);
        assert_eq!(mm.vertex_outputs.len(), 1);
        assert_eq!(mm.vertex_outputs[0].location, 0);
        assert_eq!(mm.vertex_outputs[0].user_semantic.as_deref(), Some("user(locn0)"));
        assert_eq!(mm.primitive_outputs.len(), 1);
        assert_eq!(mm.primitive_outputs[0].location, 1);
        assert!(mm.primitive_outputs[0].per_primitive);
        assert_eq!(mm.primitive_outputs[0].user_semantic.as_deref(), Some("user(locn1)"));

        // Emulated MeshEXT (DrawIndex + bindings 673/674):
        let (emul_m_spv, emul_m_refl) = crate::translate_sanitized_native_reflected_unvalidated(
            &linked_mesh,
            Stage::Mesh,
            Path::new(""),
            emul_opts,
            None,
        )
        .expect("emulated Apple AIR mesh");
        let emul_m = load_bytes(&emul_m_spv).expect("parse emulated mesh");
        assert!(has_builtin(&emul_m, BuiltIn::DrawIndex));
        assert!(emul_m_refl.mesh.as_ref().is_some_and(|m| m.emulated_payload));
    }

    #[test]
    fn apple_air_v28_mesh_type_variants_topologies_and_folded_payload_gep() {
        // 1) All scalar/vector type variants on air.set_{vertex,primitive}_data_mesh.<ty>,
        //    dynamic i8/i16/i32 indices on air.set_index_mesh, and air.line / air.point topologies.
        let line_mesh_ll = r#"
target triple = "air64-apple-macosx26.0.0"

declare void @air.set_position_mesh(ptr addrspace(7) nocapture, i32, <4 x float>)
declare void @air.set_vertex_data_mesh.f32(ptr addrspace(7) nocapture, i32, i32, float)
declare void @air.set_vertex_data_mesh.v2f32(ptr addrspace(7) nocapture, i32, i32, <2 x float>)
declare void @air.set_vertex_data_mesh.v3f32(ptr addrspace(7) nocapture, i32, i32, <3 x float>)
declare void @air.set_vertex_data_mesh.f16(ptr addrspace(7) nocapture, i32, i32, half)
declare void @air.set_vertex_data_mesh.v2f16(ptr addrspace(7) nocapture, i32, i32, <2 x half>)
declare void @air.set_vertex_data_mesh.v4f16(ptr addrspace(7) nocapture, i32, i32, <4 x half>)
declare void @air.set_vertex_data_mesh.i32(ptr addrspace(7) nocapture, i32, i32, i32)
declare void @air.set_vertex_data_mesh.v2i32(ptr addrspace(7) nocapture, i32, i32, <2 x i32>)
declare void @air.set_vertex_data_mesh.v4i32(ptr addrspace(7) nocapture, i32, i32, <4 x i32>)
declare void @air.set_primitive_data_mesh.f32(ptr addrspace(7) nocapture, i32, i32, float)
declare void @air.set_primitive_data_mesh.v2f16(ptr addrspace(7) nocapture, i32, i32, <2 x half>)
declare void @air.set_primitive_data_mesh.v4i32(ptr addrspace(7) nocapture, i32, i32, <4 x i32>)
declare void @air.set_index_mesh.i8(ptr addrspace(7) nocapture, i32, i8)
declare void @air.set_index_mesh.i16(ptr addrspace(7) nocapture, i32, i16)
declare void @air.set_primitive_count_mesh(ptr addrspace(7) nocapture, i32)

define void @mesh_variants(ptr addrspace(7) %out.coerce, i32 %tid) {
entry:
  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %emit, label %done
emit:
  %i8v = trunc i32 %tid to i8
  %i16v = trunc i32 %tid to i16
  %i16_next = add i16 %i16v, 1
  tail call void @air.set_position_mesh(ptr addrspace(7) %out.coerce, i32 0, <4 x float> <float -1.0, float 0.0, float 0.0, float 1.0>)
  tail call void @air.set_position_mesh(ptr addrspace(7) %out.coerce, i32 1, <4 x float> <float 1.0, float 0.0, float 0.0, float 1.0>)
  tail call void @air.set_vertex_data_mesh.f32(ptr addrspace(7) %out.coerce, i32 0, i32 0, float 1.0)
  tail call void @air.set_vertex_data_mesh.v2f32(ptr addrspace(7) %out.coerce, i32 1, i32 0, <2 x float> <float 1.0, float 2.0>)
  tail call void @air.set_vertex_data_mesh.v3f32(ptr addrspace(7) %out.coerce, i32 2, i32 0, <3 x float> <float 1.0, float 2.0, float 3.0>)
  tail call void @air.set_vertex_data_mesh.f16(ptr addrspace(7) %out.coerce, i32 3, i32 0, half 0xH3C00)
  tail call void @air.set_vertex_data_mesh.v2f16(ptr addrspace(7) %out.coerce, i32 4, i32 0, <2 x half> <half 0xH3C00, half 0xH4000>)
  tail call void @air.set_vertex_data_mesh.v4f16(ptr addrspace(7) %out.coerce, i32 5, i32 0, <4 x half> <half 0xH3C00, half 0xH4000, half 0xH4200, half 0xH4400>)
  tail call void @air.set_vertex_data_mesh.i32(ptr addrspace(7) %out.coerce, i32 6, i32 0, i32 7)
  tail call void @air.set_vertex_data_mesh.v2i32(ptr addrspace(7) %out.coerce, i32 7, i32 0, <2 x i32> <i32 1, i32 2>)
  tail call void @air.set_vertex_data_mesh.v4i32(ptr addrspace(7) %out.coerce, i32 8, i32 0, <4 x i32> <i32 1, i32 2, i32 3, i32 4>)
  tail call void @air.set_primitive_data_mesh.f32(ptr addrspace(7) %out.coerce, i32 0, i32 0, float 0.5)
  tail call void @air.set_primitive_data_mesh.v2f16(ptr addrspace(7) %out.coerce, i32 1, i32 0, <2 x half> <half 0xH3800, half 0xH3C00>)
  tail call void @air.set_primitive_data_mesh.v4i32(ptr addrspace(7) %out.coerce, i32 2, i32 0, <4 x i32> <i32 9, i32 8, i32 7, i32 6>)
  tail call void @air.set_index_mesh.i8(ptr addrspace(7) %out.coerce, i32 0, i8 %i8v)
  tail call void @air.set_index_mesh.i16(ptr addrspace(7) %out.coerce, i32 1, i16 %i16_next)
  tail call void @air.set_primitive_count_mesh(ptr addrspace(7) %out.coerce, i32 1)
  br label %done
done:
  ret void
}

!air.mesh = !{!1}
!1 = !{ptr @mesh_variants, !2, !3}
!2 = !{}
!3 = !{!4, !5}
!4 = !{i32 0, !"air.mesh", !6, !"air.arg_type_name", !"mesh<V, P, 2, 1, line>", !"air.arg_name", !"out"}
!5 = !{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!6 = !{!"air.mesh_type_info", !7, !18, i32 2, i32 1, !"air.line"}
!7 = !{!8, !9, !10, !11, !12, !13, !14, !15, !16, !17}
!8 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!9 = !{!"air.mesh_vertex_data", i32 0, !"user(locn0)", !"air.arg_type_name", !"float", !"air.arg_name", !"v0"}
!10 = !{!"air.mesh_vertex_data", i32 1, !"user(locn1)", !"air.arg_type_name", !"float2", !"air.arg_name", !"v1"}
!11 = !{!"air.mesh_vertex_data", i32 2, !"user(locn2)", !"air.arg_type_name", !"float3", !"air.arg_name", !"v2"}
!12 = !{!"air.mesh_vertex_data", i32 3, !"user(locn3)", !"air.arg_type_name", !"half", !"air.arg_name", !"v3"}
!13 = !{!"air.mesh_vertex_data", i32 4, !"user(locn4)", !"air.arg_type_name", !"half2", !"air.arg_name", !"v4"}
!14 = !{!"air.mesh_vertex_data", i32 5, !"user(locn5)", !"air.arg_type_name", !"half4", !"air.arg_name", !"v5"}
!15 = !{!"air.mesh_vertex_data", i32 6, !"user(locn6)", !"air.arg_type_name", !"int", !"air.arg_name", !"v6"}
!16 = !{!"air.mesh_vertex_data", i32 7, !"user(locn7)", !"air.arg_type_name", !"int2", !"air.arg_name", !"v7"}
!17 = !{!"air.mesh_vertex_data", i32 8, !"user(locn8)", !"air.arg_type_name", !"int4", !"air.arg_name", !"v8"}
!18 = !{!19, !20, !21}
!19 = !{!"air.mesh_primitive_data", i32 0, !"user(locn9)", !"air.arg_type_name", !"float", !"air.arg_name", !"p0"}
!20 = !{!"air.mesh_primitive_data", i32 1, !"user(locn10)", !"air.arg_type_name", !"half2", !"air.arg_name", !"p1"}
!21 = !{!"air.mesh_primitive_data", i32 2, !"user(locn11)", !"air.arg_type_name", !"int4", !"air.arg_name", !"p2"}
"#;
        let (lm, lrefl) = translate_unvalidated(line_mesh_ll, Stage::Mesh, [1, 1, 1]);
        assert!(has_exec_mode(&lm, ExecutionMode::OutputLinesEXT, None));
        let lmm = lrefl.mesh.expect("line mesh refl");
        assert_eq!(lmm.topology, MeshTopology::Line);
        assert_eq!(lmm.vertex_outputs.len(), 9);
        assert_eq!(lmm.primitive_outputs.len(), 3);
        // Verify half mesh varyings widened cleanly to f32 (no StorageInputOutput16 needed).
        let has_f16_output_var = lm.types_global_values.iter().any(|i| {
            i.class.opcode == Op::Variable
                && i.operands.first() == Some(&Operand::StorageClass(StorageClass::Output))
                && i.result_type.is_some_and(|pty| {
                    // Check for Output array of f16 / vec<f16>
                    let pointee = lm.types_global_values.iter().find_map(|d| {
                        (d.result_id == Some(pty) && d.class.opcode == Op::TypePointer)
                            .then(|| match d.operands.get(1) {
                                Some(Operand::IdRef(t)) => Some(*t),
                                _ => None,
                            })
                            .flatten()
                    });
                    let elem = pointee.and_then(|at| {
                        lm.types_global_values.iter().find_map(|d| {
                            (d.result_id == Some(at) && d.class.opcode == Op::TypeArray)
                                .then(|| match d.operands.first() {
                                    Some(Operand::IdRef(e)) => Some(*e),
                                    _ => None,
                                })
                                .flatten()
                        })
                    });
                    let scalar = elem.and_then(|et| {
                        lm.types_global_values.iter().find_map(|d| {
                            if d.result_id != Some(et) {
                                return None;
                            }
                            if d.class.opcode == Op::TypeVector {
                                match d.operands.first() {
                                    Some(Operand::IdRef(s)) => Some(*s),
                                    _ => None,
                                }
                            } else {
                                Some(et)
                            }
                        })
                    });
                    scalar.is_some_and(|st| {
                        lm.types_global_values.iter().any(|d| {
                            d.result_id == Some(st)
                                && d.class.opcode == Op::TypeFloat
                                && d.operands.first() == Some(&Operand::LiteralBit32(16))
                        })
                    })
                })
        });
        assert!(!has_f16_output_var, "half mesh outputs must widen to f32");

        // 2) Opaque-pointer index-0 folded store/load directly on %payload (before GEP on %struct.Payload16K).
        let folded_obj_ll = r#"
target triple = "air64-apple-macosx26.0.0"
%struct.Payload16K = type { [4096 x i32] }
declare void @air.set_threadgroups_per_grid_mesh_properties(ptr addrspace(3) nocapture, <3 x i32>)

define void @obj_folded(ptr addrspace(6) nocapture writeonly align 4 dereferenceable(16384) %payload, ptr addrspace(3) %mgp.0) {
entry:
  store i32 42, ptr addrspace(6) %payload, align 4
  %p1 = getelementptr inbounds %struct.Payload16K, ptr addrspace(6) %payload, i64 0, i32 0, i64 4095
  store i32 99, ptr addrspace(6) %p1, align 4
  tail call void @air.set_threadgroups_per_grid_mesh_properties(ptr addrspace(3) %mgp.0, <3 x i32> <i32 2, i32 1, i32 1>)
  ret void
}

!air.object = !{!1}
!1 = !{ptr @obj_folded, !2, !3, !6}
!2 = !{}
!3 = !{!4, !5}
!4 = !{i32 0, !"air.payload", !"air.arg_type_size", i32 16384, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"Payload16K", !"air.arg_name", !"payload"}
!5 = !{i32 1, !"air.mesh_grid_properties", !"air.arg_type_name", !"mesh_grid_properties", !"air.arg_name", !"mgp"}
!6 = !{!"air.max_mesh_work_groups", i32 4}
"#;
        let emul_opts = TransformOptions {
            kernel_local_size: [1, 1, 1],
            emulated_mesh_payload: true,
            ..Default::default()
        };
        let (nat_obj, _) = translate_unvalidated(folded_obj_ll, Stage::Object, [1, 1, 1]);
        assert!(nat_obj.functions.iter().any(|f| {
            f.blocks
                .iter()
                .any(|b| b.instructions.iter().any(|i| i.class.opcode == Op::EmitMeshTasksEXT))
        }));
        let (emul_spv, emul_refl) = crate::translate_sanitized_native_reflected_unvalidated(
            folded_obj_ll,
            Stage::Object,
            Path::new(""),
            emul_opts,
            None,
        )
        .expect("emulated folded payload object");
        assert!(emul_refl.object.as_ref().is_some_and(|o| o.emulated_payload));
        let emul_mod = load_bytes(&emul_spv).expect("parse emul folded obj");
        assert!(emul_mod.entry_points.iter().any(|ep| {
            ep.operands.first() == Some(&Operand::ExecutionModel(ExecutionModel::GLCompute))
        }));
    }
}
