// SPDX-License-Identifier: LGPL-3.0-or-later
//! Pure-Rust Metal 3.1 Ray Tracing Pipeline support for ABI v4 (`VK_KHR_ray_tracing_pipeline`):
//! - `rt_pipeline_profile`: classifies raw AIR bitcode / `.metallib` without `libLLVM`.
//! - `lower_rt_pipeline_raygen`: retargets a ray-query compute SPIR-V module to `RayGenerationKHR`
//!   + `OpTraceRayKHR` using Garnet's 8-field `RayPayloadKHR` ABI (fails closed on multi-level
//!     `SPV_AMDX` / overlapping queries / unsupported builtins so compute ray-query remains intact).
//! - `lower_rt_stage`: lowers Metal `[[intersection(bounding_box)]]`, `[[intersection(triangle)]]`,
//!   or `[[visible]]` functions directly from raw AIR bitcode to `IntersectionKHR` / `AnyHitKHR` /
//!   `CallableKHR` SPIR-V modules via `metal2vulkan`'s own lowerer + pure-Rust SPIR-V retargeting.

use std::collections::{HashMap, HashSet};

use metal2vulkan::device::Device;
use metal2vulkan::Budget;
use metal2vulkan_air::abi::{
    AbiInt, AirAbi, ArgTypeInfo, CompileOptions, EntryPoint, Interpolation, LanguageVersion,
    ModuleLimits, OutputBinding, OutputRole, ParamBinding, ParamRole, Stage as AbiStage, UserKey,
    Varying, Version,
};
use metal2vulkan_air::bitcode::{self, DecodeOptions, Decoded, PointeeTable};
use metal2vulkan_air::budget::{Budget as AirBudget, Meter as AirMeter};
use metal2vulkan_air::container;
use metal2vulkan_air::error::DiagName;
use metal2vulkan_air::intrinsics::{AirIntrinsic, Instancing};
use metal2vulkan_air::ir::{
    AddrSpace, Arena, ArgIdx, Block, Body, Call, CallConv, Callee, CastOp, Const, Constant,
    FastMath, FnAttrs, FuncId, Function, Inst, InstId, InstKind, Linkage, Md, MdId, Module, Param,
    ParamAttrs, TailKind, Type, TypeId, UnnamedAddr, Value, Visibility,
};

pub const RT_PROFILE_TRIANGLE_SINGLE: u32 = 1 << 0;
pub const RT_PROFILE_TRIANGLE_MULTI: u32 = 1 << 1;
pub const RT_PROFILE_PROCEDURAL_OR_ANY_HIT: u32 = 1 << 2;

pub const RT_RAYGEN_ALLOW_PROCEDURAL: u32 = 1 << 0;
pub const RT_RAYGEN_PER_GEOM_SBT: u32 = 1 << 1;
pub const RT_RAYGEN_ALLOW_ANY_HIT: u32 = 1 << 2;

pub const RT_STAGE_INTERSECTION: u32 = 0;
pub const RT_STAGE_ANY_HIT: u32 = 1;
pub const RT_STAGE_CALLABLE: u32 = 2;

// SPIR-V constants (Khronos unified1 + SPV_AMDX_multi_level_acceleration_structure).
const SPV_MAGIC: u32 = 0x0723_0203;
const OP_NAME: u16 = 5;
const OP_EXTENSION: u16 = 10;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_MATRIX: u16 = 24;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_NULL: u16 = 46;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COMPOSITE_INSERT: u16 = 82;
const OP_COPY_OBJECT: u16 = 83;
const OP_BITCAST: u16 = 124;
const OP_SELECT: u16 = 169;
const OP_IEQUAL: u16 = 170;
const OP_INOT_EQUAL: u16 = 171;
const OP_FORD_NOT_EQUAL: u16 = 182;
const OP_BITWISE_OR: u16 = 197;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;
const OP_EXECUTION_MODE_ID: u16 = 331;
const OP_TRACE_RAY_KHR: u16 = 4445;
const OP_REPORT_INTERSECTION_KHR: u16 = 5334;
const OP_IGNORE_INTERSECTION_KHR: u16 = 4448;
const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
const OP_RQ_INIT: u16 = 4473;
const OP_RQ_TERMINATE: u16 = 4474;
const OP_RQ_GENERATE: u16 = 4475;
const OP_RQ_CONFIRM: u16 = 4476;
const OP_RQ_PROCEED: u16 = 4477;
const OP_RQ_GET_TYPE: u16 = 4479;
const OP_RQ_GET_TMIN: u16 = 6016;
const OP_RQ_GET_T: u16 = 6018;
const OP_RQ_GET_CUSTOM_INDEX: u16 = 6019;
const OP_RQ_GET_INST_ID: u16 = 6020;
const OP_RQ_GET_SBT_OFFSET: u16 = 6021;
const OP_RQ_GET_GEOM_INDEX: u16 = 6022;
const OP_RQ_GET_PRIM_INDEX: u16 = 6023;
const OP_RQ_GET_BARY: u16 = 6024;
const OP_RQ_GET_FRONT_FACE: u16 = 6025;
const OP_RQ_GET_CAND_AABB_OPAQUE: u16 = 6026;
const OP_RQ_GET_OBJ_RAY_DIR: u16 = 6027;
const OP_RQ_GET_OBJ_RAY_ORIG: u16 = 6028;
const OP_RQ_GET_WORLD_RAY_DIR: u16 = 6029;
const OP_RQ_GET_WORLD_RAY_ORIG: u16 = 6030;
const OP_RQ_GET_OBJ_TO_WORLD: u16 = 6031;
const OP_RQ_GET_WORLD_TO_OBJ: u16 = 6032;
const OP_GET_CUSTOM_INDEX_AT_LEVEL_AMDX: u16 = 5193;
const OP_GET_INST_ID_AT_LEVEL_AMDX: u16 = 5194;
const OP_GET_OBJ_TO_WORLD_AT_LEVEL_AMDX: u16 = 5195;
const OP_GET_WORLD_TO_OBJ_AT_LEVEL_AMDX: u16 = 5196;
const OP_RQ_GET_INST_LEVEL_AMDX: u16 = 5197;
const OP_RQ_GET_CUSTOM_INDEX_AT_LEVEL_AMDX: u16 = 5198;
const OP_RQ_GET_INST_ID_AT_LEVEL_AMDX: u16 = 5199;
const OP_RQ_GET_OBJ_TO_WORLD_AT_LEVEL_AMDX: u16 = 5200;
const OP_RQ_GET_WORLD_TO_OBJ_AT_LEVEL_AMDX: u16 = 5201;

const CAP_RAY_TRACING_KHR: u32 = 4479;
const CAP_RAY_QUERY_KHR: u32 = 4472;
const CAP_RAY_TRAVERSAL_PRIMITIVE_CULLING_KHR: u32 = 4478;
const CAP_RT_MLAS_AMDX: u32 = 5191;
const CAP_RQ_MLAS_AMDX: u32 = 5192;

const EM_FRAGMENT: u32 = 4;
const EM_GLCOMPUTE: u32 = 5;
const EM_RAY_GENERATION_KHR: u32 = 5313;
const EM_INTERSECTION_KHR: u32 = 5314;
const EM_ANY_HIT_KHR: u32 = 5315;
const EM_CALLABLE_KHR: u32 = 5318;

const EMODE_LOCAL_SIZE: u32 = 17;
const EMODE_LOCAL_SIZE_ID: u32 = 38;

const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_RAY_PAYLOAD_KHR: u32 = 5338;
const SC_HIT_ATTRIBUTE_KHR: u32 = 5339;
const SC_INCOMING_CALLABLE_DATA_KHR: u32 = 5329;

const DEC_BUILTIN: u32 = 11;
const DEC_NOPERSPECTIVE: u32 = 13;
const DEC_FLAT: u32 = 14;
const DEC_PATCH: u32 = 15;
const DEC_CENTROID: u32 = 16;
const DEC_SAMPLE: u32 = 17;
const DEC_LOCATION: u32 = 30;
const DEC_COMPONENT: u32 = 31;

const BI_INSTANCE_ID: u32 = 6;
const BI_PRIMITIVE_ID: u32 = 7;
const BI_NUM_WORKGROUPS: u32 = 24;
const BI_WORKGROUP_SIZE: u32 = 25;
const BI_WORKGROUP_ID: u32 = 26;
const BI_LOCAL_INVOCATION_ID: u32 = 27;
const BI_GLOBAL_INVOCATION_ID: u32 = 28;
const BI_LOCAL_INVOCATION_INDEX: u32 = 29;
const BI_HIT_INSTANCE_LEVEL_AMDX: u32 = 5190;
const BI_LAUNCH_ID_KHR: u32 = 5319;
const BI_LAUNCH_SIZE_KHR: u32 = 5320;
const BI_WORLD_RAY_ORIGIN_KHR: u32 = 5321;
const BI_WORLD_RAY_DIRECTION_KHR: u32 = 5322;
const BI_OBJECT_RAY_ORIGIN_KHR: u32 = 5323;
const BI_OBJECT_RAY_DIRECTION_KHR: u32 = 5324;
const BI_RAY_TMIN_KHR: u32 = 5325;
const BI_RAY_TMAX_KHR: u32 = 5326;
const BI_INSTANCE_CUSTOM_INDEX_KHR: u32 = 5327;
const BI_OBJECT_TO_WORLD_KHR: u32 = 5330;
const BI_WORLD_TO_OBJECT_KHR: u32 = 5331;
const BI_HIT_KIND_KHR: u32 = 5333;
const BI_RAY_GEOMETRY_INDEX_KHR: u32 = 5352;

const SPV_EXT_MLAS_AMDX: &str = "SPV_AMDX_multi_level_acceleration_structure";

fn is_rq_amdx_op(op: u16) -> bool {
    (OP_RQ_GET_INST_LEVEL_AMDX..=OP_RQ_GET_WORLD_TO_OBJ_AT_LEVEL_AMDX).contains(&op)
}

fn is_rt_hit_amdx_op(op: u16) -> bool {
    (OP_GET_CUSTOM_INDEX_AT_LEVEL_AMDX..=OP_GET_WORLD_TO_OBJ_AT_LEVEL_AMDX).contains(&op)
}

// ============================================================================
// Part 1: Pure-Rust AIR / metallib RT pipeline eligibility profile
// ============================================================================

fn md_contains_any_str(
    module: &Module,
    id: MdId,
    needles: &[&str],
    visited: &mut HashSet<MdId>,
) -> bool {
    if !visited.insert(id) {
        return false;
    }
    let parts = module.parts();
    match parts.metadata.get(id) {
        Some(Md::String(sym)) => {
            if let Some(bytes) = parts.symbols.get(*sym) {
                let s = String::from_utf8_lossy(bytes);
                needles.iter().any(|n| s.contains(n))
            } else {
                false
            }
        }
        Some(Md::Node { ops, .. }) => ops
            .iter()
            .flatten()
            .any(|&child| md_contains_any_str(module, child, needles, visited)),
        _ => false,
    }
}

fn scan_module_rt_profile(stream: &[u8]) -> Result<u32, String> {
    let budget = AirBudget::standard();
    let mut meter = AirMeter::new(&budget);
    let (_, raw) = container::bitcode_stream(stream).map_err(|e| e.to_string())?;
    let tables = bitcode::decode_module(raw, DecodeOptions::default(), &mut meter)
        .map_err(|e| e.to_string())?;
    let module = Module::new(tables.parts, &mut meter).map_err(|e| e.to_string())?;
    let parts = module.parts();

    // Must declare a compute kernel entry.
    let Some(kernel_md) = parts.named_md.iter().find(|n| {
        parts
            .symbols
            .get(n.name)
            .is_some_and(|b| b == b"air.kernel")
    }) else {
        return Ok(0);
    };

    const FORBIDDEN_MD: &[&str] = &[
        "air.thread_position_in_threadgroup",
        "air.threadgroup_position_in_grid",
        "air.threads_per_threadgroup",
        "air.thread_index_in_threadgroup",
        "air.simd",
        "air.quad",
    ];
    let mut visited = HashSet::new();
    for &op in &kernel_md.ops {
        if md_contains_any_str(&module, op, FORBIDDEN_MD, &mut visited) {
            return Ok(0);
        }
    }
    let mut has_ift = false;
    visited.clear();
    for &op in &kernel_md.ops {
        if md_contains_any_str(&module, op, &["air.intersection_function"], &mut visited) {
            has_ift = true;
            break;
        }
    }

    // Reject threadgroup globals (addrspace 3).
    for (_, g) in parts.globals.iter() {
        if g.space == AddrSpace::Threadgroup {
            return Ok(0);
        }
    }

    let mut total_intersects = 0usize;
    let mut all_triangle = true;

    for (_, func) in parts.funcs.iter() {
        let Some(body) = &func.body else {
            continue;
        };
        for (_, inst) in body.insts.iter() {
            let InstKind::Call(call) = &inst.kind else {
                continue;
            };
            match &call.callee {
                Callee::Air {
                    op: AirIntrinsic::Intersect(intersect),
                    ..
                } => {
                    if intersect.tags.curve_data
                        || intersect.tags.motion()
                        || intersect.tags.world_space_data
                        || intersect.tags.instancing != Instancing::Single
                    {
                        return Ok(0);
                    }
                    total_intersects += 1;
                    if intersect.tags.function_buffer {
                        has_ift = true;
                        all_triangle = false;
                    } else if !intersect.tags.triangle_data {
                        all_triangle = false;
                    }
                }
                Callee::Air { decl, .. } => {
                    if let Some(cf) = parts.funcs.get(*decl) {
                        if let Some(bytes) = parts.symbols.get(cf.name) {
                            let s = String::from_utf8_lossy(bytes);
                            if s.contains("intersection_query")
                                || s.contains("air.simd")
                                || s.contains("air.quad")
                                || s.contains("air.barrier")
                                || s.contains("threadgroup")
                            {
                                return Ok(0);
                            }
                        }
                    }
                }
                Callee::Direct(fid) => {
                    if let Some(cf) = parts.funcs.get(*fid) {
                        if let Some(bytes) = parts.symbols.get(cf.name) {
                            let s = String::from_utf8_lossy(bytes);
                            if s.contains("_intersection_query.")
                                || s.contains("air.simd")
                                || s.contains("air.quad")
                                || s.contains("air.barrier")
                            {
                                return Ok(0);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if total_intersects == 0 {
        return Ok(0);
    }
    if has_ift {
        return Ok(RT_PROFILE_PROCEDURAL_OR_ANY_HIT);
    }
    if !all_triangle {
        return Ok(0);
    }
    Ok(if total_intersects == 1 {
        RT_PROFILE_TRIANGLE_SINGLE
    } else {
        RT_PROFILE_TRIANGLE_MULTI
    })
}

/// Classify raw AIR bitcode, bitcode wrapper, or `.metallib` bytes for `VK_KHR_ray_tracing_pipeline`.
pub fn rt_pipeline_profile(air_bytes: &[u8]) -> u32 {
    let Ok(parsed) = container::parse(air_bytes) else {
        return 0;
    };
    match parsed {
        container::Library::Module(m) => scan_module_rt_profile(m.bytes).unwrap_or(0),
        container::Library::Metallib(mtlb) => {
            for f in &mtlb.functions {
                if let Ok(p) = scan_module_rt_profile(f.bitcode) {
                    if p != 0 {
                        return p;
                    }
                }
            }
            0
        }
    }
}

// ============================================================================
// Part 2: Pure-Rust SPIR-V binary representation & RayGen rewriter
// ============================================================================

#[derive(Clone, Debug)]
struct SpvInst {
    op: u16,
    words: Vec<u32>, // operand words only (excluding word 0)
}

impl SpvInst {
    fn new(op: u16, words: Vec<u32>) -> Self {
        Self { op, words }
    }

    fn emit(&self, out: &mut Vec<u32>) {
        let wc = (self.words.len() + 1) as u32;
        out.push((wc << 16) | u32::from(self.op));
        out.extend_from_slice(&self.words);
    }
}

fn encode_spv_str(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let total = bytes.len() + 1;
    let nwords = total.div_ceil(4);
    let mut words = vec![0u32; nwords];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= u32::from(b) << ((i % 4) * 8);
    }
    words
}

fn decode_spv_str(words: &[u32]) -> (String, usize) {
    let mut bytes = Vec::new();
    for (wi, &w) in words.iter().enumerate() {
        for shift in [0, 8, 16, 24] {
            let b = ((w >> shift) & 0xff) as u8;
            if b == 0 {
                return (String::from_utf8_lossy(&bytes).into_owned(), wi + 1);
            }
            bytes.push(b);
        }
    }
    (String::from_utf8_lossy(&bytes).into_owned(), words.len())
}

struct SpvModule {
    header: [u32; 5],
    insts: Vec<SpvInst>,
}

impl SpvModule {
    fn parse_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 20 || (bytes.len() & 3) != 0 {
            return Err("invalid SPIR-V byte length".into());
        }
        let mut words = Vec::with_capacity(bytes.len() / 4);
        for &c in bytes.as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(c));
        }
        Self::parse_words(&words)
    }

    fn parse_words(words: &[u32]) -> Result<Self, String> {
        if words.len() < 5 || words[0] != SPV_MAGIC {
            return Err("invalid SPIR-V header".into());
        }
        let header = [words[0], words[1], words[2], words[3], words[4]];
        let mut insts = Vec::new();
        let mut i = 5usize;
        while i < words.len() {
            let w0 = words[i];
            let wc = (w0 >> 16) as usize;
            let op = (w0 & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() {
                return Err("truncated SPIR-V instruction".into());
            }
            insts.push(SpvInst {
                op,
                words: words[i + 1..i + wc].to_vec(),
            });
            i += wc;
        }
        Ok(Self { header, insts })
    }

    fn fresh_id(&mut self) -> u32 {
        let id = self.header[3];
        self.header[3] = id + 1;
        id
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut words = Vec::with_capacity(self.insts.len() * 4 + 5);
        words.extend_from_slice(&self.header);
        for inst in &self.insts {
            inst.emit(&mut words);
        }
        let mut out = Vec::with_capacity(words.len() * 4);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

fn find_section_insert(insts: &[SpvInst], op_pred: impl Fn(u16) -> bool, fallback: usize) -> usize {
    let mut last = None;
    for (idx, inst) in insts.iter().enumerate() {
        if op_pred(inst.op) {
            last = Some(idx + 1);
        }
    }
    last.unwrap_or(fallback)
}

fn first_function_idx(insts: &[SpvInst]) -> usize {
    insts
        .iter()
        .position(|i| i.op == OP_FUNCTION)
        .unwrap_or(insts.len())
}

fn first_global_var_or_fn(insts: &[SpvInst]) -> usize {
    first_function_idx(insts)
}

fn ensure_type_int32(m: &mut SpvModule) -> u32 {
    let fn_idx = first_function_idx(&m.insts);
    for inst in &m.insts[..fn_idx] {
        if inst.op == OP_TYPE_INT
            && inst.words.len() == 3
            && inst.words[1] == 32
            && inst.words[2] == 0
        {
            return inst.words[0];
        }
    }
    let id = m.fresh_id();
    let pos = first_global_var_or_fn(&m.insts);
    m.insts
        .insert(pos, SpvInst::new(OP_TYPE_INT, vec![id, 32, 0]));
    id
}

fn ensure_type_f32(m: &mut SpvModule) -> u32 {
    let fn_idx = first_function_idx(&m.insts);
    for inst in &m.insts[..fn_idx] {
        if inst.op == OP_TYPE_FLOAT && inst.words.len() == 2 && inst.words[1] == 32 {
            return inst.words[0];
        }
    }
    let id = m.fresh_id();
    let pos = first_global_var_or_fn(&m.insts);
    m.insts
        .insert(pos, SpvInst::new(OP_TYPE_FLOAT, vec![id, 32]));
    id
}

fn ensure_type_bool(m: &mut SpvModule) -> u32 {
    let fn_idx = first_function_idx(&m.insts);
    for inst in &m.insts[..fn_idx] {
        if inst.op == OP_TYPE_BOOL && inst.words.len() == 1 {
            return inst.words[0];
        }
    }
    let id = m.fresh_id();
    let pos = first_global_var_or_fn(&m.insts);
    m.insts.insert(pos, SpvInst::new(OP_TYPE_BOOL, vec![id]));
    id
}

fn ensure_type_vec2_f32(m: &mut SpvModule, f32_ty: u32) -> u32 {
    let fn_idx = first_function_idx(&m.insts);
    for inst in &m.insts[..fn_idx] {
        if inst.op == OP_TYPE_VECTOR
            && inst.words.len() == 3
            && inst.words[1] == f32_ty
            && inst.words[2] == 2
        {
            return inst.words[0];
        }
    }
    let id = m.fresh_id();
    let pos = first_global_var_or_fn(&m.insts);
    m.insts
        .insert(pos, SpvInst::new(OP_TYPE_VECTOR, vec![id, f32_ty, 2]));
    id
}

fn ensure_type_vec3_f32(m: &mut SpvModule, f32_ty: u32) -> u32 {
    let fn_idx = first_function_idx(&m.insts);
    for inst in &m.insts[..fn_idx] {
        if inst.op == OP_TYPE_VECTOR
            && inst.words.len() == 3
            && inst.words[1] == f32_ty
            && inst.words[2] == 3
        {
            return inst.words[0];
        }
    }
    let id = m.fresh_id();
    let pos = first_global_var_or_fn(&m.insts);
    m.insts
        .insert(pos, SpvInst::new(OP_TYPE_VECTOR, vec![id, f32_ty, 3]));
    id
}

fn ensure_type_mat4x3_f32(m: &mut SpvModule, vec3_ty: u32) -> u32 {
    let fn_idx = first_function_idx(&m.insts);
    for inst in &m.insts[..fn_idx] {
        if inst.op == OP_TYPE_MATRIX
            && inst.words.len() == 3
            && inst.words[1] == vec3_ty
            && inst.words[2] == 4
        {
            return inst.words[0];
        }
    }
    let id = m.fresh_id();
    let pos = first_global_var_or_fn(&m.insts);
    m.insts
        .insert(pos, SpvInst::new(OP_TYPE_MATRIX, vec![id, vec3_ty, 4]));
    id
}

fn ensure_type_ptr(m: &mut SpvModule, sc: u32, pointee: u32) -> u32 {
    let fn_idx = first_function_idx(&m.insts);
    for inst in &m.insts[..fn_idx] {
        if inst.op == OP_TYPE_POINTER
            && inst.words.len() == 3
            && inst.words[1] == sc
            && inst.words[2] == pointee
        {
            return inst.words[0];
        }
    }
    let id = m.fresh_id();
    let pos = first_global_var_or_fn(&m.insts);
    m.insts
        .insert(pos, SpvInst::new(OP_TYPE_POINTER, vec![id, sc, pointee]));
    id
}

fn ensure_const_u32(m: &mut SpvModule, u32_ty: u32, val: u32) -> u32 {
    let fn_idx = first_function_idx(&m.insts);
    for inst in &m.insts[..fn_idx] {
        if inst.op == OP_CONSTANT
            && inst.words.len() == 3
            && inst.words[0] == u32_ty
            && inst.words[2] == val
        {
            return inst.words[1];
        }
    }
    let id = m.fresh_id();
    let pos = first_global_var_or_fn(&m.insts);
    m.insts
        .insert(pos, SpvInst::new(OP_CONSTANT, vec![u32_ty, id, val]));
    id
}

fn ensure_const_f32_zero(m: &mut SpvModule, f32_ty: u32) -> u32 {
    let fn_idx = first_function_idx(&m.insts);
    for inst in &m.insts[..fn_idx] {
        if inst.op == OP_CONSTANT
            && inst.words.len() == 3
            && inst.words[0] == f32_ty
            && inst.words[2] == 0
        {
            return inst.words[1];
        }
        if inst.op == OP_CONSTANT_NULL && inst.words.len() == 2 && inst.words[0] == f32_ty {
            return inst.words[1];
        }
    }
    let id = m.fresh_id();
    let pos = first_global_var_or_fn(&m.insts);
    m.insts
        .insert(pos, SpvInst::new(OP_CONSTANT, vec![f32_ty, id, 0]));
    id
}

fn ensure_const_false(m: &mut SpvModule, bool_ty: u32) -> u32 {
    let fn_idx = first_function_idx(&m.insts);
    for inst in &m.insts[..fn_idx] {
        if inst.op == OP_CONSTANT_FALSE && inst.words.len() == 2 && inst.words[0] == bool_ty {
            return inst.words[1];
        }
    }
    let id = m.fresh_id();
    let pos = first_global_var_or_fn(&m.insts);
    m.insts
        .insert(pos, SpvInst::new(OP_CONSTANT_FALSE, vec![bool_ty, id]));
    id
}

fn ensure_const_null(m: &mut SpvModule, cache: &mut HashMap<u32, u32>, ty: u32) -> u32 {
    if let Some(&id) = cache.get(&ty) {
        return id;
    }
    let fn_idx = first_function_idx(&m.insts);
    for inst in &m.insts[..fn_idx] {
        if inst.op == OP_CONSTANT_NULL && inst.words.len() == 2 && inst.words[0] == ty {
            cache.insert(ty, inst.words[1]);
            return inst.words[1];
        }
    }
    let id = m.fresh_id();
    let pos = first_global_var_or_fn(&m.insts);
    m.insts
        .insert(pos, SpvInst::new(OP_CONSTANT_NULL, vec![ty, id]));
    cache.insert(ty, id);
    id
}

fn ensure_capability(m: &mut SpvModule, cap: u32) {
    if m.insts
        .iter()
        .any(|i| i.op == OP_CAPABILITY && i.words == [cap])
    {
        return;
    }
    let pos = find_section_insert(&m.insts, |op| op == OP_CAPABILITY, 0);
    m.insts.insert(pos, SpvInst::new(OP_CAPABILITY, vec![cap]));
}

fn ensure_extension(m: &mut SpvModule, ext: &str) {
    let encoded = encode_spv_str(ext);
    if m.insts
        .iter()
        .any(|i| i.op == OP_EXTENSION && i.words == encoded)
    {
        return;
    }
    let cap_end = find_section_insert(&m.insts, |op| op == OP_CAPABILITY, 0);
    let pos = find_section_insert(&m.insts, |op| op == OP_EXTENSION, cap_end);
    m.insts.insert(pos, SpvInst::new(OP_EXTENSION, encoded));
}

fn is_const_u32_val(m: &SpvModule, id: u32, want: u32) -> bool {
    let fn_idx = first_function_idx(&m.insts);
    m.insts[..fn_idx].iter().any(|i| {
        (i.op == OP_CONSTANT && i.words.len() == 3 && i.words[1] == id && i.words[2] == want)
            || (want == 0 && i.op == OP_CONSTANT_NULL && i.words.len() == 2 && i.words[1] == id)
    })
}

/// Retarget a compute ray-query SPIR-V module into a `VK_KHR_ray_tracing_pipeline` `RayGenerationKHR`
/// module using Garnet's 8-field `RayPayloadKHR` ABI.
pub fn lower_rt_pipeline_raygen(spv: &[u8], flags: u32) -> Result<Vec<u8>, String> {
    let mut m = SpvModule::parse_bytes(spv)?;
    if m.header[1] < 0x0001_0400 {
        return Err("Ray generation requires SPIR-V 1.4 or newer".into());
    }

    let entry_indices: Vec<usize> = m
        .insts
        .iter()
        .enumerate()
        .filter_map(|(i, inst)| (inst.op == OP_ENTRY_POINT).then_some(i))
        .collect();
    if entry_indices.len() != 1 {
        return Err("Ray generation requires a single entry point".into());
    }
    let ep_idx = entry_indices[0];
    let em = m.insts[ep_idx].words.first().copied().unwrap_or(0);
    if em != EM_GLCOMPUTE && em != EM_RAY_GENERATION_KHR {
        return Err("Ray generation requires a compute entry point".into());
    }

    // Reject workgroup memory, barriers, or hit-stage-only AMDX ops (5190, 5193..=5196).
    // Track whether the input RayQuery module uses SPV_AMDX_multi_level_acceleration_structure
    // so single-level shaders stay 100% free of SPV_AMDX capabilities (zero VGPR regression).
    let mut uses_mlas = false;
    for inst in &m.insts {
        if inst.op == OP_CONTROL_BARRIER {
            return Err("Ray generation cannot use execution barriers".into());
        }
        if inst.op == OP_CAPABILITY
            && (inst.words == [CAP_RQ_MLAS_AMDX] || inst.words == [CAP_RT_MLAS_AMDX])
        {
            uses_mlas = true;
        }
        if inst.op == OP_EXTENSION && decode_spv_str(&inst.words).0 == SPV_EXT_MLAS_AMDX {
            uses_mlas = true;
        }
        if is_rq_amdx_op(inst.op) {
            uses_mlas = true;
        }
        if is_rt_hit_amdx_op(inst.op) {
            return Err(format!(
                "Hit-stage SPV_AMDX op {} is invalid in RayGenerationKHR",
                inst.op
            ));
        }
        if (inst.op == OP_VARIABLE && inst.words.get(2) == Some(&SC_WORKGROUP))
            || (inst.op == OP_TYPE_POINTER && inst.words.get(1) == Some(&SC_WORKGROUP))
        {
            return Err("Ray generation cannot use workgroup memory".into());
        }
    }

    // Check execution modes: only LocalSize / LocalSizeId may be stripped.
    for inst in &m.insts {
        if inst.op == OP_EXECUTION_MODE || inst.op == OP_EXECUTION_MODE_ID {
            let mode = inst.words.get(1).copied().unwrap_or(0);
            if mode != EMODE_LOCAL_SIZE && mode != EMODE_LOCAL_SIZE_ID {
                return Err(format!(
                    "Ray generation cannot preserve execution mode {mode}"
                ));
            }
        }
    }

    // Rewrite BuiltIn decorations:
    // - GlobalInvocationId / WorkgroupId -> LaunchIdKHR (5319) (each raygen invocation is 1x1x1)
    // - NumWorkgroups -> LaunchSizeKHR (5320)
    // - LocalInvocationId / LocalInvocationIndex -> constant zero (0,0,0) / 0
    // - Unused WorkgroupSize -> dropped
    let mut wg_size_targets: Vec<u32> = Vec::new();
    let mut zero_builtin_vars: HashSet<u32> = HashSet::new();
    let mut launch_id_vars: Vec<u32> = Vec::new();
    for inst in &m.insts {
        if inst.op == OP_DECORATE && inst.words.len() >= 3 && inst.words[1] == DEC_BUILTIN {
            let target = inst.words[0];
            let bi = inst.words[2];
            match bi {
                BI_WORKGROUP_SIZE => wg_size_targets.push(target),
                BI_LOCAL_INVOCATION_ID | BI_LOCAL_INVOCATION_INDEX => {
                    zero_builtin_vars.insert(target);
                }
                BI_GLOBAL_INVOCATION_ID | BI_WORKGROUP_ID | BI_LAUNCH_ID_KHR => {
                    launch_id_vars.push(target);
                }
                BI_NUM_WORKGROUPS | BI_LAUNCH_SIZE_KHR => {}
                other => return Err(format!("Ray generation cannot preserve BuiltIn {other}")),
            }
        }
    }
    if launch_id_vars.len() > 1 {
        return Err("Ray generation cannot merge multiple LaunchIdKHR variables".into());
    }
    for &t in &wg_size_targets {
        let used = m.insts.iter().any(|i| {
            i.op != OP_DECORATE && i.op != OP_NAME && i.words.iter().skip(2).any(|&w| w == t)
        });
        if used {
            return Err("Ray generation cannot preserve a live WorkgroupSize dependency".into());
        }
    }
    m.insts.retain(|i| {
        if i.op == OP_EXECUTION_MODE || i.op == OP_EXECUTION_MODE_ID {
            return false;
        }
        if i.op == OP_DECORATE && i.words.len() >= 3 && i.words[1] == DEC_BUILTIN {
            let t = i.words[0];
            if i.words[2] == BI_WORKGROUP_SIZE || zero_builtin_vars.contains(&t) {
                return false;
            }
        }
        if i.op == OP_VARIABLE
            && i.words
                .get(1)
                .is_some_and(|id| zero_builtin_vars.contains(id))
        {
            return false;
        }
        if i.op == OP_NAME
            && i.words
                .first()
                .is_some_and(|id| zero_builtin_vars.contains(id))
        {
            return false;
        }
        true
    });
    for inst in &mut m.insts {
        if inst.op == OP_DECORATE && inst.words.len() >= 3 && inst.words[1] == DEC_BUILTIN {
            if inst.words[2] == BI_GLOBAL_INVOCATION_ID || inst.words[2] == BI_WORKGROUP_ID {
                inst.words[2] = BI_LAUNCH_ID_KHR;
            } else if inst.words[2] == BI_NUM_WORKGROUPS {
                inst.words[2] = BI_LAUNCH_SIZE_KHR;
            }
        }
    }
    if !zero_builtin_vars.is_empty() {
        if let Some(ep) = m.insts.iter_mut().find(|i| i.op == OP_ENTRY_POINT) {
            let (_, name_words) = decode_spv_str(&ep.words[2..]);
            let iface_start = 2 + name_words;
            let mut new_words = ep.words[..iface_start].to_vec();
            for &id in &ep.words[iface_start..] {
                if !zero_builtin_vars.contains(&id) {
                    new_words.push(id);
                }
            }
            ep.words = new_words;
        }
    }

    let allow_procedural = (flags & RT_RAYGEN_ALLOW_PROCEDURAL) != 0;
    let allow_any_hit = (flags & RT_RAYGEN_ALLOW_ANY_HIT) != 0;
    let allow_ift = allow_procedural || allow_any_hit;
    let per_geom_sbt = (flags & RT_RAYGEN_PER_GEOM_SBT) != 0;

    // Collect ray query types, pointers, and variables.
    let fn_idx = first_function_idx(&m.insts);
    let rq_types: HashSet<u32> = m.insts[..fn_idx]
        .iter()
        .filter(|i| i.op == OP_TYPE_RAY_QUERY_KHR && !i.words.is_empty())
        .map(|i| i.words[0])
        .collect();
    let rq_ptrs: HashSet<u32> = m.insts[..fn_idx]
        .iter()
        .filter(|i| i.op == OP_TYPE_POINTER && i.words.len() == 3 && rq_types.contains(&i.words[2]))
        .map(|i| i.words[0])
        .collect();
    let rq_vars: HashSet<u32> = m
        .insts
        .iter()
        .filter(|i| i.op == OP_VARIABLE && i.words.len() >= 2 && rq_ptrs.contains(&i.words[0]))
        .map(|i| i.words[1])
        .collect();
    let init_count = m.insts.iter().filter(|i| i.op == OP_RQ_INIT).count();
    if rq_vars.is_empty() || init_count == 0 {
        return Err("RT pipeline tracing requires at least one ray query intersector".into());
    }

    // Validate all ray query instructions and verify no overlapping live queries.
    let mut active_rq: Option<u32> = None;
    for inst in &m.insts {
        if inst.op == OP_FUNCTION || inst.op == OP_FUNCTION_END {
            active_rq = None;
            continue;
        }
        if inst.op == OP_VARIABLE || inst.op == OP_NAME {
            continue;
        }
        let rq_op = match inst.op {
            OP_RQ_INIT | OP_RQ_TERMINATE | OP_RQ_GENERATE | OP_RQ_CONFIRM => {
                inst.words.first().copied()
            }
            OP_RQ_PROCEED => inst.words.get(2).copied(),
            OP_RQ_GET_TYPE
            | OP_RQ_GET_T
            | OP_RQ_GET_CUSTOM_INDEX
            | OP_RQ_GET_INST_ID
            | OP_RQ_GET_SBT_OFFSET
            | OP_RQ_GET_GEOM_INDEX
            | OP_RQ_GET_PRIM_INDEX
            | OP_RQ_GET_BARY
            | OP_RQ_GET_FRONT_FACE
            | OP_RQ_GET_CAND_AABB_OPAQUE
            | OP_RQ_GET_OBJ_RAY_DIR
            | OP_RQ_GET_OBJ_RAY_ORIG
            | OP_RQ_GET_WORLD_RAY_DIR
            | OP_RQ_GET_WORLD_RAY_ORIG
            | OP_RQ_GET_OBJ_TO_WORLD
            | OP_RQ_GET_WORLD_TO_OBJ
            | OP_RQ_GET_TMIN
            | OP_RQ_GET_INST_LEVEL_AMDX
            | OP_RQ_GET_CUSTOM_INDEX_AT_LEVEL_AMDX
            | OP_RQ_GET_INST_ID_AT_LEVEL_AMDX
            | OP_RQ_GET_OBJ_TO_WORLD_AT_LEVEL_AMDX
            | OP_RQ_GET_WORLD_TO_OBJ_AT_LEVEL_AMDX => inst.words.get(2).copied(),
            _ => None,
        };
        let Some(q) = rq_op.filter(|id| rq_vars.contains(id)) else {
            if inst.op == OP_FUNCTION_CALL {
                active_rq = None;
            }
            continue;
        };
        if inst.op == OP_RQ_INIT {
            active_rq = Some(q);
            continue;
        }
        if active_rq.is_some() && active_rq != Some(q) {
            return Err("Overlapping ray queries require VK_KHR_ray_query".into());
        }
        let inter_id = inst.words.get(3).copied().unwrap_or(0);
        let is_cand = is_const_u32_val(&m, inter_id, 0);
        let is_comm = is_const_u32_val(&m, inter_id, 1);
        match inst.op {
            OP_RQ_PROCEED | OP_RQ_CONFIRM => {}
            OP_RQ_GENERATE | OP_RQ_TERMINATE if allow_ift => {}
            OP_RQ_GET_TYPE if is_cand => {}
            OP_RQ_GET_TYPE
            | OP_RQ_GET_T
            | OP_RQ_GET_PRIM_INDEX
            | OP_RQ_GET_GEOM_INDEX
            | OP_RQ_GET_INST_ID
            | OP_RQ_GET_CUSTOM_INDEX
            | OP_RQ_GET_BARY
            | OP_RQ_GET_FRONT_FACE
                if is_comm => {}
            OP_RQ_GET_T
            | OP_RQ_GET_PRIM_INDEX
            | OP_RQ_GET_GEOM_INDEX
            | OP_RQ_GET_INST_ID
            | OP_RQ_GET_CUSTOM_INDEX
            | OP_RQ_GET_BARY
            | OP_RQ_GET_FRONT_FACE
            | OP_RQ_GET_OBJ_RAY_ORIG
            | OP_RQ_GET_OBJ_RAY_DIR
            | OP_RQ_GET_WORLD_RAY_ORIG
            | OP_RQ_GET_WORLD_RAY_DIR
            | OP_RQ_GET_OBJ_TO_WORLD
            | OP_RQ_GET_WORLD_TO_OBJ
            | OP_RQ_GET_TMIN
            | OP_RQ_GET_SBT_OFFSET
            | OP_RQ_GET_CAND_AABB_OPAQUE
            | OP_RQ_GET_INST_LEVEL_AMDX
            | OP_RQ_GET_CUSTOM_INDEX_AT_LEVEL_AMDX
            | OP_RQ_GET_INST_ID_AT_LEVEL_AMDX
            | OP_RQ_GET_OBJ_TO_WORLD_AT_LEVEL_AMDX
            | OP_RQ_GET_WORLD_TO_OBJ_AT_LEVEL_AMDX
                if allow_ift && (is_cand || !is_comm) => {}
            other if is_rq_amdx_op(other) => {
                // Committed per-level SPV_AMDX queries are not carried by the 8-field
                // RayPayloadKHR ClosestHit ABI (and 5190/5193..5196 are hit-stage-only in RADV).
                return Err(format!(
                    "Committed multi-level RT (SPV_AMDX op {other}) stays on VK_KHR_ray_query"
                ));
            }
            other => {
                return Err(format!(
                    "RT pipeline tracing cannot preserve ray query opcode {other}"
                ));
            }
        }
    }

    // Prepare required types/constants for 8-field RayPayloadKHR.
    let u32_ty = ensure_type_int32(&mut m);
    let f32_ty = ensure_type_f32(&mut m);
    let bool_ty = ensure_type_bool(&mut m);
    let vec2_ty = ensure_type_vec2_f32(&mut m, f32_ty);
    let zero_u = ensure_const_u32(&mut m, u32_ty, 0);
    let one_u = ensure_const_u32(&mut m, u32_ty, 1);
    let false_id = ensure_const_false(&mut m, bool_ty);
    let skip_aabbs = ensure_const_u32(&mut m, u32_ty, 0x200);
    let sbt_stride = if per_geom_sbt { one_u } else { zero_u };
    let mut field_idx_consts = [0u32; 8];
    for i in 0..8u32 {
        field_idx_consts[i as usize] = ensure_const_u32(&mut m, u32_ty, i);
    }
    let ptr_pay_u32 = ensure_type_ptr(&mut m, SC_RAY_PAYLOAD_KHR, u32_ty);
    let ptr_pay_f32 = ensure_type_ptr(&mut m, SC_RAY_PAYLOAD_KHR, f32_ty);
    let ptr_pay_vec2 = ensure_type_ptr(&mut m, SC_RAY_PAYLOAD_KHR, vec2_ty);

    let payload_struct = m.fresh_id();
    let payload_ptr = m.fresh_id();
    let payload_empty = m.fresh_id();
    let payload_var = m.fresh_id();

    // Update capabilities, extensions, entry point, and remove ray query declarations.
    m.insts.retain(|i| {
        if i.op == OP_CAPABILITY
            && (i.words == [CAP_RAY_QUERY_KHR] || i.words == [CAP_RQ_MLAS_AMDX])
        {
            return false;
        }
        if i.op == OP_EXTENSION && decode_spv_str(&i.words).0 == "SPV_KHR_ray_query" {
            return false;
        }
        if i.op == OP_TYPE_RAY_QUERY_KHR && i.words.first().is_some_and(|id| rq_types.contains(id))
        {
            return false;
        }
        if i.op == OP_TYPE_POINTER && i.words.first().is_some_and(|id| rq_ptrs.contains(id)) {
            return false;
        }
        if i.op == OP_NAME
            && i.words.first().is_some_and(|id| {
                rq_vars.contains(id) || rq_types.contains(id) || rq_ptrs.contains(id)
            })
        {
            return false;
        }
        true
    });
    ensure_capability(&mut m, CAP_RAY_TRACING_KHR);
    if !allow_procedural {
        ensure_capability(&mut m, CAP_RAY_TRAVERSAL_PRIMITIVE_CULLING_KHR);
    }
    ensure_extension(&mut m, "SPV_KHR_ray_tracing");
    if uses_mlas {
        ensure_capability(&mut m, CAP_RT_MLAS_AMDX);
        ensure_extension(&mut m, SPV_EXT_MLAS_AMDX);
    }

    // Update OpEntryPoint to RayGenerationKHR and add payload_var to interface.
    if let Some(ep) = m.insts.iter_mut().find(|i| i.op == OP_ENTRY_POINT) {
        ep.words[0] = EM_RAY_GENERATION_KHR;
        ep.words.push(payload_var);
    }

    // Add Location 0 decoration for payload_var.
    let dec_pos = find_section_insert(
        &m.insts,
        |op| op == OP_DECORATE,
        find_section_insert(&m.insts, |op| op == OP_ENTRY_POINT, 0),
    );
    m.insts.insert(
        dec_pos,
        SpvInst::new(OP_DECORATE, vec![payload_var, DEC_LOCATION, 0]),
    );

    // Insert payload struct, pointer, constant null, and global variable before first OpFunction.
    let ins_pos = first_function_idx(&m.insts);
    m.insts.splice(
        ins_pos..ins_pos,
        [
            SpvInst::new(
                OP_TYPE_STRUCT,
                vec![
                    payload_struct,
                    u32_ty,
                    f32_ty,
                    u32_ty,
                    u32_ty,
                    u32_ty,
                    u32_ty,
                    vec2_ty,
                    u32_ty,
                ],
            ),
            SpvInst::new(
                OP_TYPE_POINTER,
                vec![payload_ptr, SC_RAY_PAYLOAD_KHR, payload_struct],
            ),
            SpvInst::new(OP_CONSTANT_NULL, vec![payload_struct, payload_empty]),
            SpvInst::new(
                OP_VARIABLE,
                vec![payload_ptr, payload_var, SC_RAY_PAYLOAD_KHR],
            ),
        ],
    );

    // Pre-collect null constants needed during rewrite (candidate ray queries + zeroed local builtins).
    let mut null_types_needed: Vec<u32> = Vec::new();
    for inst in &m.insts {
        if inst.op == OP_LOAD && inst.words.len() >= 3 && zero_builtin_vars.contains(&inst.words[2])
        {
            null_types_needed.push(inst.words[0]);
            continue;
        }
        if matches!(
            inst.op,
            OP_RQ_GET_TYPE
                | OP_RQ_GET_T
                | OP_RQ_GET_PRIM_INDEX
                | OP_RQ_GET_GEOM_INDEX
                | OP_RQ_GET_INST_ID
                | OP_RQ_GET_CUSTOM_INDEX
                | OP_RQ_GET_BARY
                | OP_RQ_GET_FRONT_FACE
                | OP_RQ_GET_OBJ_RAY_ORIG
                | OP_RQ_GET_OBJ_RAY_DIR
                | OP_RQ_GET_WORLD_RAY_ORIG
                | OP_RQ_GET_WORLD_RAY_DIR
                | OP_RQ_GET_OBJ_TO_WORLD
                | OP_RQ_GET_WORLD_TO_OBJ
                | OP_RQ_GET_TMIN
                | OP_RQ_GET_SBT_OFFSET
                | OP_RQ_GET_CAND_AABB_OPAQUE
                | OP_RQ_GET_INST_LEVEL_AMDX
                | OP_RQ_GET_CUSTOM_INDEX_AT_LEVEL_AMDX
                | OP_RQ_GET_INST_ID_AT_LEVEL_AMDX
                | OP_RQ_GET_OBJ_TO_WORLD_AT_LEVEL_AMDX
                | OP_RQ_GET_WORLD_TO_OBJ_AT_LEVEL_AMDX
        ) && inst.words.len() >= 3
            && rq_vars.contains(&inst.words[2])
        {
            let inter_id = inst.words.get(3).copied().unwrap_or(0);
            if !is_const_u32_val(&m, inter_id, 1) {
                null_types_needed.push(inst.words[0]);
            }
        }
    }
    let mut null_cache: HashMap<u32, u32> = HashMap::new();
    for ty in null_types_needed {
        ensure_const_null(&mut m, &mut null_cache, ty);
    }

    // Rewrite function instructions.
    let fn_start = first_function_idx(&m.insts);
    let body_insts = m.insts.split_off(fn_start);
    let mut rewritten = Vec::with_capacity(body_insts.len() + 64);
    for inst in body_insts {
        if inst.op == OP_LOAD && inst.words.len() >= 3 && zero_builtin_vars.contains(&inst.words[2])
        {
            let res_ty = inst.words[0];
            let res_id = inst.words[1];
            let z = *null_cache
                .get(&res_ty)
                .ok_or("missing cached null constant for local builtin")?;
            rewritten.push(SpvInst::new(OP_COPY_OBJECT, vec![res_ty, res_id, z]));
            continue;
        }
        if inst.op == OP_VARIABLE && inst.words.get(1).is_some_and(|id| rq_vars.contains(id)) {
            continue;
        }
        if matches!(inst.op, OP_RQ_CONFIRM | OP_RQ_GENERATE | OP_RQ_TERMINATE)
            && inst.words.first().is_some_and(|id| rq_vars.contains(id))
        {
            continue;
        }
        if inst.op == OP_RQ_PROCEED && inst.words.len() >= 3 && rq_vars.contains(&inst.words[2]) {
            rewritten.push(SpvInst::new(
                OP_COPY_OBJECT,
                vec![inst.words[0], inst.words[1], false_id],
            ));
            continue;
        }
        if inst.op == OP_RQ_INIT && inst.words.len() == 8 && rq_vars.contains(&inst.words[0]) {
            let accel = inst.words[1];
            let ray_flags = inst.words[2];
            let mask = inst.words[3];
            let origin = inst.words[4];
            let tmin = inst.words[5];
            let dir = inst.words[6];
            let tmax = inst.words[7];
            let trace_flags = if allow_procedural {
                ray_flags
            } else {
                let tf = m.fresh_id();
                rewritten.push(SpvInst::new(
                    OP_BITWISE_OR,
                    vec![u32_ty, tf, ray_flags, skip_aabbs],
                ));
                tf
            };
            let init_pay = m.fresh_id();
            rewritten.push(SpvInst::new(
                OP_COMPOSITE_INSERT,
                vec![payload_struct, init_pay, tmax, payload_empty, 1],
            ));
            rewritten.push(SpvInst::new(OP_STORE, vec![payload_var, init_pay]));
            rewritten.push(SpvInst::new(
                OP_TRACE_RAY_KHR,
                vec![
                    accel,
                    trace_flags,
                    mask,
                    zero_u,
                    sbt_stride,
                    zero_u,
                    origin,
                    tmin,
                    dir,
                    tmax,
                    payload_var,
                ],
            ));
            continue;
        }
        let is_rq_get = inst.words.len() >= 3
            && rq_vars.contains(&inst.words[2])
            && matches!(
                inst.op,
                OP_RQ_GET_TYPE
                    | OP_RQ_GET_T
                    | OP_RQ_GET_PRIM_INDEX
                    | OP_RQ_GET_GEOM_INDEX
                    | OP_RQ_GET_INST_ID
                    | OP_RQ_GET_CUSTOM_INDEX
                    | OP_RQ_GET_BARY
                    | OP_RQ_GET_FRONT_FACE
                    | OP_RQ_GET_OBJ_RAY_ORIG
                    | OP_RQ_GET_OBJ_RAY_DIR
                    | OP_RQ_GET_WORLD_RAY_ORIG
                    | OP_RQ_GET_WORLD_RAY_DIR
                    | OP_RQ_GET_OBJ_TO_WORLD
                    | OP_RQ_GET_WORLD_TO_OBJ
                    | OP_RQ_GET_TMIN
                    | OP_RQ_GET_SBT_OFFSET
                    | OP_RQ_GET_CAND_AABB_OPAQUE
                    | OP_RQ_GET_INST_LEVEL_AMDX
                    | OP_RQ_GET_CUSTOM_INDEX_AT_LEVEL_AMDX
                    | OP_RQ_GET_INST_ID_AT_LEVEL_AMDX
                    | OP_RQ_GET_OBJ_TO_WORLD_AT_LEVEL_AMDX
                    | OP_RQ_GET_WORLD_TO_OBJ_AT_LEVEL_AMDX
            );
        if is_rq_get {
            let res_ty = inst.words[0];
            let res_id = inst.words[1];
            let inter_id = inst.words.get(3).copied().unwrap_or(0);
            let is_comm = is_const_u32_val(&m, inter_id, 1);
            if !is_comm {
                let z = *null_cache
                    .get(&res_ty)
                    .ok_or("missing cached null constant")?;
                rewritten.push(SpvInst::new(OP_COPY_OBJECT, vec![res_ty, res_id, z]));
                continue;
            }
            let (field, ptr_ty, load_ty, is_bool) = match inst.op {
                OP_RQ_GET_TYPE => (0usize, ptr_pay_u32, u32_ty, false),
                OP_RQ_GET_T => (1, ptr_pay_f32, f32_ty, false),
                OP_RQ_GET_PRIM_INDEX => (2, ptr_pay_u32, u32_ty, false),
                OP_RQ_GET_GEOM_INDEX => (3, ptr_pay_u32, u32_ty, false),
                OP_RQ_GET_INST_ID => (4, ptr_pay_u32, u32_ty, false),
                OP_RQ_GET_CUSTOM_INDEX => (5, ptr_pay_u32, u32_ty, false),
                OP_RQ_GET_BARY => (6, ptr_pay_vec2, vec2_ty, false),
                OP_RQ_GET_FRONT_FACE => (7, ptr_pay_u32, u32_ty, true),
                other => {
                    return Err(format!(
                        "RT pipeline tracing cannot preserve committed opcode {other}"
                    ));
                }
            };
            let ptr_id = m.fresh_id();
            rewritten.push(SpvInst::new(
                OP_ACCESS_CHAIN,
                vec![ptr_ty, ptr_id, payload_var, field_idx_consts[field]],
            ));
            if is_bool {
                let raw_u = m.fresh_id();
                rewritten.push(SpvInst::new(OP_LOAD, vec![load_ty, raw_u, ptr_id]));
                rewritten.push(SpvInst::new(
                    OP_INOT_EQUAL,
                    vec![res_ty, res_id, raw_u, zero_u],
                ));
            } else {
                rewritten.push(SpvInst::new(OP_LOAD, vec![res_ty, res_id, ptr_id]));
            }
            continue;
        }
        rewritten.push(inst);
    }
    m.insts.extend(rewritten);
    Ok(m.to_bytes())
}

// ============================================================================
// Part 3: Pure-Rust Metal RT stage lowering (Intersection / AnyHit / Callable)
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum StageInputKind {
    BuiltIn(u32),
    FrontFacingHitKind,
    HitAttribute,
    IncomingCallable,
    MatrixColBuiltIn { builtin: u32, col: u32 },
    MultiLevelCountAmdx,
    MultiLevelCustomIndexAmdx(u32),
    MultiLevelInstanceIdAmdx(u32),
    MultiLevelObjectToWorldColAmdx { level: u32, col: u32 },
    MultiLevelWorldToObjectColAmdx { level: u32, col: u32 },
}

impl StageInputKind {
    fn is_mlas(self) -> bool {
        matches!(
            self,
            Self::MultiLevelCountAmdx
                | Self::MultiLevelCustomIndexAmdx(_)
                | Self::MultiLevelInstanceIdAmdx(_)
                | Self::MultiLevelObjectToWorldColAmdx { .. }
                | Self::MultiLevelWorldToObjectColAmdx { .. }
        )
    }
}

#[derive(Clone, Debug)]
enum StageParamPlan {
    Direct {
        kind: StageInputKind,
        ty: TypeId,
    },
    TruncFromI32 {
        kind: StageInputKind,
        target_ty: TypeId,
    },
    ArrayI32 {
        arr_ty: TypeId,
        kinds: Vec<StageInputKind>,
    },
    PtrI32Array {
        elem_ty: TypeId,
        kinds: Vec<StageInputKind>,
    },
    Transform4x3 {
        mat_ty: TypeId,
        kinds: [StageInputKind; 4],
    },
    ArrayTransform4x3 {
        arr_ty: TypeId,
        mat_ty: TypeId,
        levels: Vec<[StageInputKind; 4]>,
    },
}

const MAX_RT_STAGE_MLAS_LEVELS: usize = 16;
const DEFAULT_PTR_MLAS_LEVELS: usize = 3;

fn is_vec3_f32(parts: &metal2vulkan_air::ir::ModuleParts, ty: TypeId) -> bool {
    matches!(
        parts.types.get(ty),
        Some(Type::Vector { elem, len: 3 }) if matches!(parts.types.get(*elem), Some(Type::Float))
    )
}

fn is_transform_4x3(parts: &metal2vulkan_air::ir::ModuleParts, ty: TypeId) -> bool {
    match parts.types.get(ty) {
        Some(Type::Array { elem, len: 4 }) => is_vec3_f32(parts, *elem),
        Some(Type::Struct { fields, .. }) if fields.len() == 4 => {
            fields.iter().all(|&f| is_vec3_f32(parts, f))
        }
        _ => false,
    }
}

fn md_string(parts: &metal2vulkan_air::ir::ModuleParts, id: MdId) -> Option<&str> {
    match parts.metadata.get(id)? {
        Md::String(sym) => parts
            .symbols
            .get(*sym)
            .and_then(|b| std::str::from_utf8(b).ok()),
        _ => None,
    }
}

fn md_int(parts: &metal2vulkan_air::ir::ModuleParts, id: MdId) -> Option<u32> {
    match parts.metadata.get(id)? {
        Md::Value(cid) => match parts.consts.get(*cid)?.value {
            Const::Int(v) => u32::try_from(v).ok(),
            _ => None,
        },
        _ => None,
    }
}

fn md_func(parts: &metal2vulkan_air::ir::ModuleParts, id: MdId) -> Option<FuncId> {
    match parts.metadata.get(id)? {
        Md::Value(cid) => match parts.consts.get(*cid)?.value {
            Const::FuncAddr(fid) => Some(fid),
            _ => None,
        },
        _ => None,
    }
}

fn map_air_role_to_param_plan(
    parts: &metal2vulkan_air::ir::ModuleParts,
    role_key: &str,
    opt_level: Option<u32>,
    param_ty: TypeId,
    stage_kind: u32,
) -> Result<StageParamPlan, String> {
    let check_level = |lvl: u32| -> Result<u32, String> {
        if (lvl as usize) >= MAX_RT_STAGE_MLAS_LEVELS {
            return Err(format!(
                "RT stage multi-level index {lvl} exceeds max {MAX_RT_STAGE_MLAS_LEVELS}"
            ));
        }
        Ok(lvl)
    };
    let make_mat_cols = |builtin: u32| -> [StageInputKind; 4] {
        [
            StageInputKind::MatrixColBuiltIn { builtin, col: 0 },
            StageInputKind::MatrixColBuiltIn { builtin, col: 1 },
            StageInputKind::MatrixColBuiltIn { builtin, col: 2 },
            StageInputKind::MatrixColBuiltIn { builtin, col: 3 },
        ]
    };
    let make_mlas_mat_cols = |world_to_object: bool, level: u32| -> [StageInputKind; 4] {
        if world_to_object {
            [
                StageInputKind::MultiLevelWorldToObjectColAmdx { level, col: 0 },
                StageInputKind::MultiLevelWorldToObjectColAmdx { level, col: 1 },
                StageInputKind::MultiLevelWorldToObjectColAmdx { level, col: 2 },
                StageInputKind::MultiLevelWorldToObjectColAmdx { level, col: 3 },
            ]
        } else {
            [
                StageInputKind::MultiLevelObjectToWorldColAmdx { level, col: 0 },
                StageInputKind::MultiLevelObjectToWorldColAmdx { level, col: 1 },
                StageInputKind::MultiLevelObjectToWorldColAmdx { level, col: 2 },
                StageInputKind::MultiLevelObjectToWorldColAmdx { level, col: 3 },
            ]
        }
    };

    match role_key {
        "air.origin" => Ok(StageParamPlan::Direct {
            kind: StageInputKind::BuiltIn(BI_OBJECT_RAY_ORIGIN_KHR),
            ty: param_ty,
        }),
        "air.direction" => Ok(StageParamPlan::Direct {
            kind: StageInputKind::BuiltIn(BI_OBJECT_RAY_DIRECTION_KHR),
            ty: param_ty,
        }),
        "air.world_space_origin" => Ok(StageParamPlan::Direct {
            kind: StageInputKind::BuiltIn(BI_WORLD_RAY_ORIGIN_KHR),
            ty: param_ty,
        }),
        "air.world_space_direction" => Ok(StageParamPlan::Direct {
            kind: StageInputKind::BuiltIn(BI_WORLD_RAY_DIRECTION_KHR),
            ty: param_ty,
        }),
        "air.min_distance" => Ok(StageParamPlan::Direct {
            kind: StageInputKind::BuiltIn(BI_RAY_TMIN_KHR),
            ty: param_ty,
        }),
        "air.max_distance" | "air.distance" => Ok(StageParamPlan::Direct {
            kind: StageInputKind::BuiltIn(BI_RAY_TMAX_KHR),
            ty: param_ty,
        }),
        "air.primitive_id" => Ok(StageParamPlan::Direct {
            kind: StageInputKind::BuiltIn(BI_PRIMITIVE_ID),
            ty: param_ty,
        }),
        "air.geometry_id" => Ok(StageParamPlan::Direct {
            kind: StageInputKind::BuiltIn(BI_RAY_GEOMETRY_INDEX_KHR),
            ty: param_ty,
        }),
        "air.barycentric_coord" if stage_kind == RT_STAGE_ANY_HIT => Ok(StageParamPlan::Direct {
            kind: StageInputKind::HitAttribute,
            ty: param_ty,
        }),
        "air.front_facing" if stage_kind == RT_STAGE_ANY_HIT => Ok(StageParamPlan::Direct {
            kind: StageInputKind::FrontFacingHitKind,
            ty: param_ty,
        }),
        "air.instance_count" => match parts.types.get(param_ty) {
            Some(Type::Int(32)) => Ok(StageParamPlan::Direct {
                kind: StageInputKind::MultiLevelCountAmdx,
                ty: param_ty,
            }),
            Some(Type::Int(8)) | Some(Type::Int(16)) => Ok(StageParamPlan::TruncFromI32 {
                kind: StageInputKind::MultiLevelCountAmdx,
                target_ty: param_ty,
            }),
            _ => Err("RT stage 'air.instance_count' requires i8/i16/i32 parameter".into()),
        },
        "air.instance_id" | "air.user_instance_id" => {
            let is_user = role_key == "air.user_instance_id";
            let single_bi = if is_user {
                BI_INSTANCE_CUSTOM_INDEX_KHR
            } else {
                BI_INSTANCE_ID
            };
            let level_kind = |k: u32| {
                if is_user {
                    StageInputKind::MultiLevelCustomIndexAmdx(k)
                } else {
                    StageInputKind::MultiLevelInstanceIdAmdx(k)
                }
            };
            match parts.types.get(param_ty) {
                Some(Type::Int(32)) => Ok(StageParamPlan::Direct {
                    kind: StageInputKind::BuiltIn(single_bi),
                    ty: param_ty,
                }),
                Some(Type::Array { elem, len })
                    if matches!(parts.types.get(*elem), Some(Type::Int(32)))
                        && *len >= 1
                        && (*len as usize) <= MAX_RT_STAGE_MLAS_LEVELS =>
                {
                    let kinds = (0..(*len as u32)).map(level_kind).collect();
                    Ok(StageParamPlan::ArrayI32 {
                        arr_ty: param_ty,
                        kinds,
                    })
                }
                Some(Type::Ptr { .. }) => {
                    let kinds = (0..DEFAULT_PTR_MLAS_LEVELS as u32)
                        .map(level_kind)
                        .collect();
                    Ok(StageParamPlan::PtrI32Array {
                        elem_ty: param_ty,
                        kinds,
                    })
                }
                _ => Err(format!(
                    "RT stage '{role_key}' requires i32, [N x i32], or pointer parameter"
                )),
            }
        }
        "air.instance_id_at_level" | "air.user_instance_id_at_level" => {
            if !matches!(parts.types.get(param_ty), Some(Type::Int(32))) {
                return Err(format!("RT stage '{role_key}' requires i32 parameter"));
            }
            let lvl = check_level(opt_level.unwrap_or(0))?;
            let kind = if role_key == "air.user_instance_id_at_level" {
                StageInputKind::MultiLevelCustomIndexAmdx(lvl)
            } else {
                StageInputKind::MultiLevelInstanceIdAmdx(lvl)
            };
            Ok(StageParamPlan::Direct { kind, ty: param_ty })
        }
        "air.object_to_world_transform" | "air.world_to_object_transform" => {
            let is_w2o = role_key == "air.world_to_object_transform";
            if is_transform_4x3(parts, param_ty) {
                let bi = if is_w2o {
                    BI_WORLD_TO_OBJECT_KHR
                } else {
                    BI_OBJECT_TO_WORLD_KHR
                };
                return Ok(StageParamPlan::Transform4x3 {
                    mat_ty: param_ty,
                    kinds: make_mat_cols(bi),
                });
            }
            if let Some(Type::Array { elem, len }) = parts.types.get(param_ty) {
                if is_transform_4x3(parts, *elem)
                    && *len >= 1
                    && (*len as usize) <= MAX_RT_STAGE_MLAS_LEVELS
                {
                    let levels = (0..(*len as u32))
                        .map(|k| make_mlas_mat_cols(is_w2o, k))
                        .collect();
                    return Ok(StageParamPlan::ArrayTransform4x3 {
                        arr_ty: param_ty,
                        mat_ty: *elem,
                        levels,
                    });
                }
            }
            Err(format!(
                "RT stage '{role_key}' requires 4x3 float transform or [N x 4x3] array"
            ))
        }
        "air.object_to_world_transform_at_level" | "air.world_to_object_transform_at_level" => {
            if !is_transform_4x3(parts, param_ty) {
                return Err(format!(
                    "RT stage '{role_key}' requires 4x3 float transform parameter"
                ));
            }
            let lvl = check_level(opt_level.unwrap_or(0))?;
            let is_w2o = role_key == "air.world_to_object_transform_at_level";
            Ok(StageParamPlan::Transform4x3 {
                mat_ty: param_ty,
                kinds: make_mlas_mat_cols(is_w2o, lvl),
            })
        }
        other => Err(format!(
            "RT stage kind {stage_kind} does not support AIR parameter role '{other}'"
        )),
    }
}

type IntersectionMdPlan = (Vec<StageParamPlan>, Option<usize>, Option<usize>);

fn decode_intersection_md(
    parts: &metal2vulkan_air::ir::ModuleParts,
    target_fid: FuncId,
    param_tys: &[TypeId],
    stage_kind: u32,
) -> Result<IntersectionMdPlan, String> {
    let mut param_plans: Vec<Option<StageParamPlan>> = vec![None; param_tys.len()];
    let mut accept_idx = None;
    let mut dist_idx = None;

    if let Some(isect_md) = parts.named_md.iter().find(|n| {
        parts
            .symbols
            .get(n.name)
            .is_some_and(|b| b == b"air.intersection")
    }) {
        for &entry_md in &isect_md.ops {
            let Some(Md::Node { ops, .. }) = parts.metadata.get(entry_md) else {
                continue;
            };
            if ops
                .first()
                .and_then(|o| o.and_then(|id| md_func(parts, id)))
                != Some(target_fid)
            {
                continue;
            }
            // Outputs list at ops[1].
            if let Some(Some(out_list_id)) = ops.get(1) {
                if let Some(Md::Node { ops: out_ops, .. }) = parts.metadata.get(*out_list_id) {
                    for (idx, item) in out_ops.iter().enumerate() {
                        if let Some(item_id) = item {
                            if let Some(Md::Node { ops: item_ops, .. }) =
                                parts.metadata.get(*item_id)
                            {
                                for sub in item_ops.iter().flatten() {
                                    if let Some(s) = md_string(parts, *sub) {
                                        if s == "air.accept_intersection" {
                                            accept_idx = Some(idx);
                                        } else if s == "air.distance" {
                                            dist_idx = Some(idx);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Inputs list at ops[2].
            if let Some(Some(in_list_id)) = ops.get(2) {
                if let Some(Md::Node { ops: in_ops, .. }) = parts.metadata.get(*in_list_id) {
                    for item in in_ops.iter().flatten() {
                        if let Some(Md::Node { ops: item_ops, .. }) = parts.metadata.get(*item) {
                            let Some(pidx) = item_ops
                                .first()
                                .and_then(|o| o.and_then(|id| md_int(parts, id)))
                                .map(|v| v as usize)
                            else {
                                continue;
                            };
                            let Some(role_s) = item_ops
                                .get(1)
                                .and_then(|o| o.and_then(|id| md_string(parts, id)))
                            else {
                                continue;
                            };
                            let opt_level = item_ops
                                .get(2)
                                .and_then(|o| o.and_then(|id| md_int(parts, id)));
                            if pidx < param_plans.len() {
                                param_plans[pidx] = Some(map_air_role_to_param_plan(
                                    parts,
                                    role_s,
                                    opt_level,
                                    param_tys[pidx],
                                    stage_kind,
                                )?);
                            }
                        }
                    }
                }
            }
            break;
        }
    }

    let mut out = Vec::with_capacity(param_tys.len());
    for (i, r) in param_plans.into_iter().enumerate() {
        let plan = r.ok_or_else(|| {
            format!("RT stage parameter {i} lacks !air.intersection role metadata")
        })?;
        out.push(plan);
    }
    Ok((out, accept_idx, dist_idx))
}

fn find_bitcode_for_symbol<'a>(bytes: &'a [u8], symbol: &str) -> Result<&'a [u8], String> {
    let parsed = container::parse(bytes).map_err(|e| e.to_string())?;
    match parsed {
        container::Library::Module(m) => Ok(m.bytes),
        container::Library::Metallib(mtlb) => mtlb
            .functions
            .iter()
            .find(|f| f.name == symbol)
            .map(|f| f.bitcode)
            .ok_or_else(|| format!("symbol '{symbol}' not found in metallib")),
    }
}

/// Lower a Metal `[[intersection(bounding_box)]]`, `[[intersection(triangle)]]`, or `[[visible]]`
/// function from raw AIR bitcode (or `.metallib`) to a Vulkan `IntersectionKHR` / `AnyHitKHR` /
/// `CallableKHR` SPIR-V module.
pub fn lower_rt_stage(
    air_bytes: &[u8],
    symbol: &str,
    stage_kind: u32,
    device: &Device,
    allow_mlas: bool,
    budget: &Budget,
) -> Result<Vec<u8>, String> {
    if !matches!(
        stage_kind,
        RT_STAGE_INTERSECTION | RT_STAGE_ANY_HIT | RT_STAGE_CALLABLE
    ) {
        return Err(format!("unknown RT stage kind {stage_kind}"));
    }
    let slice = find_bitcode_for_symbol(air_bytes, symbol)?;
    let (_, raw_stream) = container::bitcode_stream(slice).map_err(|e| e.to_string())?;
    let air_budget = AirBudget::standard();
    let mut meter = AirMeter::new(&air_budget);
    let mut tables = bitcode::decode_module(raw_stream, DecodeOptions::default(), &mut meter)
        .map_err(|e| e.to_string())?;

    // Locate target function.
    let target_fid = tables
        .parts
        .funcs
        .iter()
        .find_map(|(fid, f)| {
            tables
                .parts
                .symbols
                .get(f.name)
                .filter(|b| *b == symbol.as_bytes())
                .map(|_| fid)
        })
        .ok_or_else(|| format!("symbol '{symbol}' not found in AIR bitcode"))?;

    let target_ty = tables
        .parts
        .funcs
        .get(target_fid)
        .ok_or_else(|| format!("symbol '{symbol}' missing"))?
        .ty;
    let (ret_ty, param_tys) = match tables.parts.types.get(target_ty) {
        Some(Type::Function { ret, params, .. }) => (*ret, params.to_vec()),
        _ => return Err(format!("symbol '{symbol}' has non-function type")),
    };

    // Determine parameter plans and synthetic Fragment wrapper return type.
    let (param_plans, wrapper_ret_ty, wrapper_mode) = match stage_kind {
        RT_STAGE_CALLABLE => {
            if param_tys.len() != 1 || param_tys[0] != ret_ty {
                return Err("Callable stage requires unary T -> T signature".into());
            }
            let valid_ty = match tables.parts.types.get(ret_ty) {
                Some(Type::Int(32)) | Some(Type::Float) => true,
                Some(Type::Vector { elem, len }) => {
                    matches!(len, 2..=4)
                        && matches!(
                            tables.parts.types.get(*elem),
                            Some(Type::Int(32)) | Some(Type::Float)
                        )
                }
                _ => false,
            };
            if !valid_ty {
                return Err("Callable stage supports 32-bit scalar/vector T -> T".into());
            }
            (
                vec![StageParamPlan::Direct {
                    kind: StageInputKind::IncomingCallable,
                    ty: ret_ty,
                }],
                ret_ty,
                2u32,
            )
        }
        RT_STAGE_ANY_HIT => {
            let (plans, accept_idx, _) =
                decode_intersection_md(&tables.parts, target_fid, &param_tys, stage_kind)?;
            let i32_ty = tables
                .parts
                .types
                .intern(Type::Int(32), &mut meter)
                .map_err(|e| e.to_string())?;
            let mode = match tables.parts.types.get(ret_ty) {
                Some(Type::Int(1)) => 10u32, // direct i1 -> zext i32
                Some(Type::Struct { fields, .. }) => {
                    let ai = accept_idx
                        .or_else(|| {
                            fields.iter().position(|&f| {
                                matches!(tables.parts.types.get(f), Some(Type::Int(1)))
                            })
                        })
                        .ok_or("AnyHit struct return lacks bool accept_intersection")?;
                    if !matches!(tables.parts.types.get(fields[ai]), Some(Type::Int(1))) {
                        return Err("AnyHit accept_intersection field must be i1".into());
                    }
                    100u32 + ai as u32
                }
                _ => return Err("Unsupported AnyHit return type".into()),
            };
            (plans, i32_ty, mode)
        }
        RT_STAGE_INTERSECTION => {
            let (plans, accept_idx, dist_idx) =
                decode_intersection_md(&tables.parts, target_fid, &param_tys, stage_kind)?;
            let (ai, di) = match tables.parts.types.get(ret_ty) {
                Some(Type::Struct { fields, .. }) => {
                    let ai = accept_idx
                        .or_else(|| {
                            fields.iter().position(|&f| {
                                matches!(tables.parts.types.get(f), Some(Type::Int(1)))
                            })
                        })
                        .ok_or("Intersection return lacks bool accept_intersection")?;
                    let di = dist_idx
                        .or_else(|| {
                            fields.iter().position(|&f| {
                                matches!(tables.parts.types.get(f), Some(Type::Float))
                            })
                        })
                        .ok_or("Intersection return lacks float distance")?;
                    if !matches!(tables.parts.types.get(fields[ai]), Some(Type::Int(1)))
                        || !matches!(tables.parts.types.get(fields[di]), Some(Type::Float))
                    {
                        return Err(
                            "Intersection fields must be (bool accept, float distance)".into()
                        );
                    }
                    (ai, di)
                }
                _ => return Err("Intersection callback must return a struct".into()),
            };
            let f32_ty = tables
                .parts
                .types
                .intern(Type::Float, &mut meter)
                .map_err(|e| e.to_string())?;
            let vec2_ty = tables
                .parts
                .types
                .intern(
                    Type::Vector {
                        elem: f32_ty,
                        len: 2,
                    },
                    &mut meter,
                )
                .map_err(|e| e.to_string())?;
            (plans, vec2_ty, 1000u32 + (ai as u32) * 16 + (di as u32))
        }
        _ => unreachable!(),
    };

    let void_ty = tables
        .parts
        .types
        .intern(Type::Void, &mut meter)
        .map_err(|e| e.to_string())?;
    let i1_ty = tables
        .parts
        .types
        .intern(Type::Int(1), &mut meter)
        .map_err(|e| e.to_string())?;
    let i32_ty = tables
        .parts
        .types
        .intern(Type::Int(32), &mut meter)
        .map_err(|e| e.to_string())?;
    let f32_ty = tables
        .parts
        .types
        .intern(Type::Float, &mut meter)
        .map_err(|e| e.to_string())?;
    let vec3_f32_ty = tables
        .parts
        .types
        .intern(
            Type::Vector {
                elem: f32_ty,
                len: 3,
            },
            &mut meter,
        )
        .map_err(|e| e.to_string())?;

    // Expand parameter plans into flat scalar/vec3 FragmentInput parameters for the wrapper.
    let mut wrap_param_tys: Vec<TypeId> = Vec::new();
    let mut input_kinds: Vec<StageInputKind> = Vec::new();
    let mut insts: Arena<InstId, Inst> = Arena::new();
    let mut call_args: Vec<Value> = Vec::with_capacity(param_plans.len());

    let mut push_wrap_input = |ty: TypeId, kind: StageInputKind| -> Value {
        let idx = wrap_param_tys.len() as u32;
        wrap_param_tys.push(ty);
        input_kinds.push(kind);
        Value::Arg(ArgIdx::new(idx))
    };

    for plan in &param_plans {
        match plan {
            StageParamPlan::Direct { kind, ty } => {
                call_args.push(push_wrap_input(*ty, *kind));
            }
            StageParamPlan::TruncFromI32 { kind, target_ty } => {
                let raw = push_wrap_input(i32_ty, *kind);
                let trunc_id = insts
                    .push(
                        Inst {
                            ty: *target_ty,
                            kind: InstKind::Cast {
                                op: CastOp::Trunc,
                                v: raw,
                            },
                        },
                        &mut meter,
                    )
                    .map_err(|e| e.to_string())?;
                call_args.push(Value::Inst(trunc_id));
            }
            StageParamPlan::ArrayI32 { arr_ty, kinds } => {
                let mut agg = Value::Const(
                    tables
                        .parts
                        .consts
                        .intern(
                            Constant {
                                ty: *arr_ty,
                                value: Const::Poison,
                            },
                            &mut meter,
                        )
                        .map_err(|e| e.to_string())?,
                );
                for (i, &kind) in kinds.iter().enumerate() {
                    let v = push_wrap_input(i32_ty, kind);
                    let id = insts
                        .push(
                            Inst {
                                ty: *arr_ty,
                                kind: InstKind::InsertValue {
                                    agg,
                                    val: v,
                                    indices: Box::new([i as u32]),
                                },
                            },
                            &mut meter,
                        )
                        .map_err(|e| e.to_string())?;
                    agg = Value::Inst(id);
                }
                call_args.push(agg);
            }
            StageParamPlan::PtrI32Array { elem_ty, kinds } => {
                let arr_ty = tables
                    .parts
                    .types
                    .intern(
                        Type::Array {
                            elem: i32_ty,
                            len: kinds.len() as u64,
                        },
                        &mut meter,
                    )
                    .map_err(|e| e.to_string())?;
                let c_one = tables
                    .parts
                    .consts
                    .intern(
                        Constant {
                            ty: i32_ty,
                            value: Const::Int(1),
                        },
                        &mut meter,
                    )
                    .map_err(|e| e.to_string())?;
                let alloca_id = insts
                    .push(
                        Inst {
                            ty: *elem_ty,
                            kind: InstKind::Alloca {
                                ty: arr_ty,
                                count: Value::Const(c_one),
                                align: None,
                            },
                        },
                        &mut meter,
                    )
                    .map_err(|e| e.to_string())?;
                let c_zero = tables
                    .parts
                    .consts
                    .intern(
                        Constant {
                            ty: i32_ty,
                            value: Const::Int(0),
                        },
                        &mut meter,
                    )
                    .map_err(|e| e.to_string())?;
                for (i, &kind) in kinds.iter().enumerate() {
                    let v = push_wrap_input(i32_ty, kind);
                    let c_idx = tables
                        .parts
                        .consts
                        .intern(
                            Constant {
                                ty: i32_ty,
                                value: Const::Int(i as u64),
                            },
                            &mut meter,
                        )
                        .map_err(|e| e.to_string())?;
                    let gep_id = insts
                        .push(
                            Inst {
                                ty: *elem_ty,
                                kind: InstKind::Gep {
                                    src_ty: arr_ty,
                                    base: Value::Inst(alloca_id),
                                    indices: Box::new([Value::Const(c_zero), Value::Const(c_idx)]),
                                    inbounds: true,
                                },
                            },
                            &mut meter,
                        )
                        .map_err(|e| e.to_string())?;
                    insts
                        .push(
                            Inst {
                                ty: void_ty,
                                kind: InstKind::Store {
                                    val: v,
                                    ptr: Value::Inst(gep_id),
                                    align: None,
                                    volatile: false,
                                    atomic: None,
                                },
                            },
                            &mut meter,
                        )
                        .map_err(|e| e.to_string())?;
                }
                call_args.push(Value::Inst(alloca_id));
            }
            StageParamPlan::Transform4x3 { mat_ty, kinds } => {
                let mut agg = Value::Const(
                    tables
                        .parts
                        .consts
                        .intern(
                            Constant {
                                ty: *mat_ty,
                                value: Const::Poison,
                            },
                            &mut meter,
                        )
                        .map_err(|e| e.to_string())?,
                );
                for (c, &kind) in kinds.iter().enumerate() {
                    let v = push_wrap_input(vec3_f32_ty, kind);
                    let id = insts
                        .push(
                            Inst {
                                ty: *mat_ty,
                                kind: InstKind::InsertValue {
                                    agg,
                                    val: v,
                                    indices: Box::new([c as u32]),
                                },
                            },
                            &mut meter,
                        )
                        .map_err(|e| e.to_string())?;
                    agg = Value::Inst(id);
                }
                call_args.push(agg);
            }
            StageParamPlan::ArrayTransform4x3 {
                arr_ty,
                mat_ty,
                levels,
            } => {
                let mut arr_agg = Value::Const(
                    tables
                        .parts
                        .consts
                        .intern(
                            Constant {
                                ty: *arr_ty,
                                value: Const::Poison,
                            },
                            &mut meter,
                        )
                        .map_err(|e| e.to_string())?,
                );
                for (k, cols) in levels.iter().enumerate() {
                    let mut mat_agg = Value::Const(
                        tables
                            .parts
                            .consts
                            .intern(
                                Constant {
                                    ty: *mat_ty,
                                    value: Const::Poison,
                                },
                                &mut meter,
                            )
                            .map_err(|e| e.to_string())?,
                    );
                    for (c, &kind) in cols.iter().enumerate() {
                        let v = push_wrap_input(vec3_f32_ty, kind);
                        let id = insts
                            .push(
                                Inst {
                                    ty: *mat_ty,
                                    kind: InstKind::InsertValue {
                                        agg: mat_agg,
                                        val: v,
                                        indices: Box::new([c as u32]),
                                    },
                                },
                                &mut meter,
                            )
                            .map_err(|e| e.to_string())?;
                        mat_agg = Value::Inst(id);
                    }
                    let id = insts
                        .push(
                            Inst {
                                ty: *arr_ty,
                                kind: InstKind::InsertValue {
                                    agg: arr_agg,
                                    val: mat_agg,
                                    indices: Box::new([k as u32]),
                                },
                            },
                            &mut meter,
                        )
                        .map_err(|e| e.to_string())?;
                    arr_agg = Value::Inst(id);
                }
                call_args.push(arr_agg);
            }
        }
    }

    if input_kinds.iter().any(|k| k.is_mlas()) && !allow_mlas {
        return Err(
            "RT stage uses multi-level RT-MLAS attributes without FEAT_MULTI_LEVEL_RT enabled"
                .into(),
        );
    }

    // Append synthetic Fragment wrapper function `__garnet_rt_stage_entry` calling `target_fid`.
    let wrap_name_str = "__garnet_rt_stage_entry";
    let wrap_sym = tables
        .parts
        .symbols
        .intern(wrap_name_str.as_bytes(), &mut meter)
        .map_err(|e| e.to_string())?;
    let wrap_fn_ty = tables
        .parts
        .types
        .intern(
            Type::Function {
                ret: wrapper_ret_ty,
                params: wrap_param_tys.clone().into_boxed_slice(),
                vararg: false,
            },
            &mut meter,
        )
        .map_err(|e| e.to_string())?;

    let call_id = insts
        .push(
            Inst {
                ty: ret_ty,
                kind: InstKind::Call(Box::new(Call {
                    callee: Callee::Direct(target_fid),
                    args: call_args.into_boxed_slice(),
                    fmf: FastMath::default(),
                    tail: TailKind::None,
                    attrs: None,
                    range: None,
                })),
            },
            &mut meter,
        )
        .map_err(|e| e.to_string())?;

    let final_ret_val = if wrapper_mode == 2 {
        Value::Inst(call_id)
    } else if wrapper_mode == 10 {
        let zext_id = insts
            .push(
                Inst {
                    ty: i32_ty,
                    kind: InstKind::Cast {
                        op: CastOp::ZExt,
                        v: Value::Inst(call_id),
                    },
                },
                &mut meter,
            )
            .map_err(|e| e.to_string())?;
        Value::Inst(zext_id)
    } else if (100..1000).contains(&wrapper_mode) {
        let ai = wrapper_mode - 100;
        let ext_id = insts
            .push(
                Inst {
                    ty: i1_ty,
                    kind: InstKind::ExtractValue {
                        agg: Value::Inst(call_id),
                        indices: Box::new([ai]),
                    },
                },
                &mut meter,
            )
            .map_err(|e| e.to_string())?;
        let zext_id = insts
            .push(
                Inst {
                    ty: i32_ty,
                    kind: InstKind::Cast {
                        op: CastOp::ZExt,
                        v: Value::Inst(ext_id),
                    },
                },
                &mut meter,
            )
            .map_err(|e| e.to_string())?;
        Value::Inst(zext_id)
    } else {
        let packed = wrapper_mode - 1000;
        let ai = packed / 16;
        let di = packed % 16;
        let acc_id = insts
            .push(
                Inst {
                    ty: i1_ty,
                    kind: InstKind::ExtractValue {
                        agg: Value::Inst(call_id),
                        indices: Box::new([ai]),
                    },
                },
                &mut meter,
            )
            .map_err(|e| e.to_string())?;
        let dist_id = insts
            .push(
                Inst {
                    ty: f32_ty,
                    kind: InstKind::ExtractValue {
                        agg: Value::Inst(call_id),
                        indices: Box::new([di]),
                    },
                },
                &mut meter,
            )
            .map_err(|e| e.to_string())?;
        let c_one = tables
            .parts
            .consts
            .intern(
                Constant {
                    ty: f32_ty,
                    value: Const::Float(u64::from(1.0f32.to_bits())),
                },
                &mut meter,
            )
            .map_err(|e| e.to_string())?;
        let c_zero = tables
            .parts
            .consts
            .intern(
                Constant {
                    ty: f32_ty,
                    value: Const::Float(0),
                },
                &mut meter,
            )
            .map_err(|e| e.to_string())?;
        let acc_f = insts
            .push(
                Inst {
                    ty: f32_ty,
                    kind: InstKind::Select {
                        c: Value::Inst(acc_id),
                        t: Value::Const(c_one),
                        f: Value::Const(c_zero),
                        fmf: FastMath::default(),
                    },
                },
                &mut meter,
            )
            .map_err(|e| e.to_string())?;
        let c_poison = tables
            .parts
            .consts
            .intern(
                Constant {
                    ty: wrapper_ret_ty,
                    value: Const::Poison,
                },
                &mut meter,
            )
            .map_err(|e| e.to_string())?;
        let c_idx0 = tables
            .parts
            .consts
            .intern(
                Constant {
                    ty: i32_ty,
                    value: Const::Int(0),
                },
                &mut meter,
            )
            .map_err(|e| e.to_string())?;
        let c_idx1 = tables
            .parts
            .consts
            .intern(
                Constant {
                    ty: i32_ty,
                    value: Const::Int(1),
                },
                &mut meter,
            )
            .map_err(|e| e.to_string())?;
        let v0 = insts
            .push(
                Inst {
                    ty: wrapper_ret_ty,
                    kind: InstKind::InsertElement {
                        vec: Value::Const(c_poison),
                        elt: Value::Inst(acc_f),
                        idx: Value::Const(c_idx0),
                    },
                },
                &mut meter,
            )
            .map_err(|e| e.to_string())?;
        let v1 = insts
            .push(
                Inst {
                    ty: wrapper_ret_ty,
                    kind: InstKind::InsertElement {
                        vec: Value::Inst(v0),
                        elt: Value::Inst(dist_id),
                        idx: Value::Const(c_idx1),
                    },
                },
                &mut meter,
            )
            .map_err(|e| e.to_string())?;
        Value::Inst(v1)
    };

    let ret_id = insts
        .push(
            Inst {
                ty: void_ty,
                kind: InstKind::Ret(Some(final_ret_val)),
            },
            &mut meter,
        )
        .map_err(|e| e.to_string())?;
    let mut blocks = Arena::new();
    blocks
        .push(
            Block {
                start: InstId::new(0),
                end: InstId::new(ret_id.raw() + 1),
                name: None,
            },
            &mut meter,
        )
        .map_err(|e| e.to_string())?;
    let wrap_params: Vec<Param> = (0..wrap_param_tys.len())
        .map(|_| Param {
            attrs: ParamAttrs::default(),
            name: None,
        })
        .collect();
    let wrap_fid = tables
        .parts
        .funcs
        .push(
            Function {
                name: wrap_sym,
                ty: wrap_fn_ty,
                linkage: Linkage::External,
                visibility: Visibility::Default,
                unnamed_addr: UnnamedAddr::Significant,
                cconv: CallConv::C,
                attrs: FnAttrs::default(),
                ret_attrs: ParamAttrs::default(),
                params: wrap_params.into_boxed_slice(),
                body: Some(Body { blocks, insts }),
                section: None,
                align: None,
            },
            &mut meter,
        )
        .map_err(|e| e.to_string())?;
    // Strip !air.* stage roots so only our synthetic ABI applies cleanly.
    tables.parts.named_md.retain(|n| {
        tables.parts.symbols.get(n.name).is_none_or(|b| {
            !matches!(
                b,
                b"air.intersection"
                    | b"air.kernel"
                    | b"air.vertex"
                    | b"air.fragment"
                    | b"air.mesh"
                    | b"air.object"
            )
        })
    });

    let pointees = PointeeTable::build(&tables, &mut meter).map_err(|e| e.to_string())?;
    let module = Module::new(tables.parts, &mut meter).map_err(|e| e.to_string())?;

    let mut params_abi = Vec::with_capacity(wrap_param_tys.len());
    let mut key_to_kind: HashMap<Vec<u8>, StageInputKind> = HashMap::new();
    for (idx, &kind) in input_kinds.iter().enumerate() {
        let key_bytes = format!("garnet_rt_in_{idx:03}").into_bytes();
        key_to_kind.insert(key_bytes.clone(), kind);
        params_abi.push(ParamBinding {
            param: idx as u32,
            role: ParamRole::FragmentInput(Varying {
                key: UserKey(key_bytes.into_boxed_slice()),
                interpolation: Interpolation::Flat,
            }),
            unused: false,
            predicate: None,
            ty: ArgTypeInfo {
                size: None,
                align: None,
                name: None,
            },
            name: None,
        });
    }

    let abi = AirAbi {
        air_version: Some(Version {
            major: 2,
            minor: 8,
            patch: 0,
        }),
        language: Some(LanguageVersion(Version {
            major: 3,
            minor: 1,
            patch: 0,
        })),
        compile: CompileOptions::default(),
        limits: ModuleLimits::default(),
        entries: vec![EntryPoint {
            func: wrap_fid,
            stage: AbiStage::Fragment {
                early_fragment_tests: false,
            },
            params: params_abi,
            outputs: vec![OutputBinding {
                field: 0,
                role: OutputRole::RenderTarget {
                    attachment: AbiInt::Const(0),
                    index: 0,
                    raster_order_group: None,
                },
                shared: false,
                predicate: None,
                ty: ArgTypeInfo {
                    size: None,
                    align: None,
                    name: None,
                },
                name: None,
            }],
            name: DiagName::new(wrap_name_str),
            user_annotation: None,
            mismatched_component_counts: false,
        }],
        function_constants: Vec::new(),
        static_samplers: Vec::new(),
        global_bindings: Vec::new(),
        visible_function_refs: Vec::new(),
        visible_functions: Vec::new(),
        intersection_functions: Vec::new(),
        core_image_kernels: Vec::new(),
        linkage_signature: None,
        structs: Vec::new(),
        producer: None,
    };

    let decoded = Decoded {
        module,
        abi,
        pointees,
        enum_attrs: tables.enum_attrs,
    };
    let (standalone, locs) = device
        .profile()
        .compile_decoded_standalone(&decoded, wrap_name_str, budget)
        .map_err(|e| e.to_string())?;
    let mut input_map: HashMap<(u32, u32), StageInputKind> = HashMap::new();
    for (kbytes, lc) in locs {
        if let Some(&kind) = key_to_kind.get(&kbytes) {
            input_map.insert(lc, kind);
        }
    }
    retarget_rt_stage_spirv(&standalone.words, stage_kind, &input_map)
}

fn retarget_rt_stage_spirv(
    words: &[u32],
    stage_kind: u32,
    input_map: &HashMap<(u32, u32), StageInputKind>,
) -> Result<Vec<u8>, String> {
    let mut m = SpvModule::parse_words(words)?;
    let target_em = match stage_kind {
        RT_STAGE_INTERSECTION => EM_INTERSECTION_KHR,
        RT_STAGE_ANY_HIT => EM_ANY_HIT_KHR,
        RT_STAGE_CALLABLE => EM_CALLABLE_KHR,
        _ => return Err("unknown RT stage kind".into()),
    };

    let fn_idx = first_function_idx(&m.insts);
    let mut ptr_pointee: HashMap<u32, u32> = HashMap::new();
    let mut var_sc: HashMap<u32, u32> = HashMap::new();
    let mut var_ptr_ty: HashMap<u32, u32> = HashMap::new();
    for inst in &m.insts[..fn_idx] {
        if inst.op == OP_TYPE_POINTER && inst.words.len() == 3 {
            ptr_pointee.insert(inst.words[0], inst.words[2]);
        } else if inst.op == OP_VARIABLE && inst.words.len() >= 3 {
            var_ptr_ty.insert(inst.words[1], inst.words[0]);
            var_sc.insert(inst.words[1], inst.words[2]);
        }
    }
    let mut var_loc: HashMap<u32, u32> = HashMap::new();
    let mut var_comp: HashMap<u32, u32> = HashMap::new();
    for inst in &m.insts[..fn_idx] {
        if inst.op == OP_DECORATE && inst.words.len() >= 3 {
            if inst.words[1] == DEC_LOCATION {
                var_loc.insert(inst.words[0], inst.words[2]);
            } else if inst.words[1] == DEC_COMPONENT {
                var_comp.insert(inst.words[0], inst.words[2]);
            }
        }
    }

    let mut out_var: Option<u32> = None;
    let mut callable_in_var: Option<u32> = None;
    let mut front_facing_vars: HashSet<u32> = HashSet::new();
    let mut stripped_vars: HashSet<u32> = HashSet::new();
    let mut removed_vars: HashSet<u32> = HashSet::new();
    let mut inline_var_kind: HashMap<u32, StageInputKind> = HashMap::new();
    let mut new_builtins: Vec<(u32, u32)> = Vec::new();
    let mut need_o2w_builtin = false;
    let mut need_w2o_builtin = false;
    let mut need_mat4x3 = false;
    let mut amdx_levels_needed: Vec<u32> = Vec::new();
    let mut uses_mlas = false;

    let var_ids: Vec<u32> = var_sc.keys().copied().collect();
    for vid in var_ids {
        let sc = var_sc[&vid];
        if sc == SC_OUTPUT {
            if var_loc.get(&vid) == Some(&0) {
                out_var = Some(vid);
            }
            continue;
        }
        if sc != SC_INPUT {
            continue;
        }
        let Some(&loc) = var_loc.get(&vid) else {
            continue;
        };
        let comp = var_comp.get(&vid).copied().unwrap_or(0);
        let Some(&kind) = input_map.get(&(loc, comp)) else {
            return Err(format!(
                "unmapped RT stage input at location {loc} component {comp}"
            ));
        };
        stripped_vars.insert(vid);
        match kind {
            StageInputKind::BuiltIn(bi) => {
                new_builtins.push((vid, bi));
            }
            StageInputKind::FrontFacingHitKind => {
                new_builtins.push((vid, BI_HIT_KIND_KHR));
                front_facing_vars.insert(vid);
            }
            StageInputKind::MultiLevelCountAmdx => {
                new_builtins.push((vid, BI_HIT_INSTANCE_LEVEL_AMDX));
                uses_mlas = true;
            }
            StageInputKind::MatrixColBuiltIn { builtin, .. } => {
                removed_vars.insert(vid);
                inline_var_kind.insert(vid, kind);
                need_mat4x3 = true;
                if builtin == BI_OBJECT_TO_WORLD_KHR {
                    need_o2w_builtin = true;
                } else {
                    need_w2o_builtin = true;
                }
            }
            StageInputKind::MultiLevelCustomIndexAmdx(level)
            | StageInputKind::MultiLevelInstanceIdAmdx(level) => {
                removed_vars.insert(vid);
                inline_var_kind.insert(vid, kind);
                amdx_levels_needed.push(level);
                uses_mlas = true;
            }
            StageInputKind::MultiLevelObjectToWorldColAmdx { level, .. }
            | StageInputKind::MultiLevelWorldToObjectColAmdx { level, .. } => {
                removed_vars.insert(vid);
                inline_var_kind.insert(vid, kind);
                need_mat4x3 = true;
                amdx_levels_needed.push(level);
                uses_mlas = true;
            }
            StageInputKind::HitAttribute => {
                let pointee = *ptr_pointee
                    .get(&var_ptr_ty[&vid])
                    .ok_or("missing HitAttributeKHR pointee type")?;
                let new_ptr = m.fresh_id();
                let fi = first_function_idx(&m.insts);
                if let Some(pos) = m.insts[..fi]
                    .iter()
                    .position(|i| i.op == OP_VARIABLE && i.words.get(1) == Some(&vid))
                {
                    m.insts[pos].words[0] = new_ptr;
                    m.insts[pos].words[2] = SC_HIT_ATTRIBUTE_KHR;
                    m.insts.insert(
                        pos,
                        SpvInst::new(
                            OP_TYPE_POINTER,
                            vec![new_ptr, SC_HIT_ATTRIBUTE_KHR, pointee],
                        ),
                    );
                }
            }
            StageInputKind::IncomingCallable => {
                let pointee = *ptr_pointee
                    .get(&var_ptr_ty[&vid])
                    .ok_or("missing IncomingCallableDataKHR pointee type")?;
                let new_ptr = m.fresh_id();
                let fi = first_function_idx(&m.insts);
                if let Some(pos) = m.insts[..fi]
                    .iter()
                    .position(|i| i.op == OP_VARIABLE && i.words.get(1) == Some(&vid))
                {
                    m.insts[pos].words[0] = new_ptr;
                    m.insts[pos].words[2] = SC_INCOMING_CALLABLE_DATA_KHR;
                    m.insts.insert(
                        pos,
                        SpvInst::new(
                            OP_TYPE_POINTER,
                            vec![new_ptr, SC_INCOMING_CALLABLE_DATA_KHR, pointee],
                        ),
                    );
                }
                callable_in_var = Some(vid);
            }
        }
    }

    let o2w_builtin_var = if need_o2w_builtin {
        let id = m.fresh_id();
        new_builtins.push((id, BI_OBJECT_TO_WORLD_KHR));
        Some(id)
    } else {
        None
    };
    let w2o_builtin_var = if need_w2o_builtin {
        let id = m.fresh_id();
        new_builtins.push((id, BI_WORLD_TO_OBJECT_KHR));
        Some(id)
    } else {
        None
    };

    let out_var_id = out_var.ok_or("RT stage wrapper missing Location 0 output variable")?;

    // Strip output variable, dummy replaced input variables, Location/interpolation decorations,
    // and Fragment execution modes.
    m.insts.retain(|i| {
        if i.op == OP_EXECUTION_MODE || i.op == OP_EXECUTION_MODE_ID {
            return false;
        }
        if i.op == OP_VARIABLE
            && i.words
                .get(1)
                .is_some_and(|id| *id == out_var_id || removed_vars.contains(id))
        {
            return false;
        }
        if i.op == OP_NAME
            && i.words
                .first()
                .is_some_and(|id| *id == out_var_id || removed_vars.contains(id))
        {
            return false;
        }
        if i.op == OP_DECORATE && !i.words.is_empty() {
            let t = i.words[0];
            if t == out_var_id || removed_vars.contains(&t) {
                return false;
            }
            if stripped_vars.contains(&t)
                && matches!(
                    i.words.get(1).copied(),
                    Some(
                        DEC_LOCATION
                            | DEC_COMPONENT
                            | DEC_FLAT
                            | DEC_NOPERSPECTIVE
                            | DEC_CENTROID
                            | DEC_SAMPLE
                            | DEC_PATCH
                    )
                )
            {
                return false;
            }
        }
        true
    });

    // Retarget OpEntryPoint to target RT execution model and "main", stripping out_var_id &
    // removed dummy inputs, and adding synthesized composite transform BuiltIn variables.
    if let Some(ep) = m.insts.iter_mut().find(|i| i.op == OP_ENTRY_POINT) {
        if ep.words.first() != Some(&EM_FRAGMENT) {
            return Err("expected Fragment wrapper entry point".into());
        }
        let fn_id = ep.words[1];
        let (_, name_words) = decode_spv_str(&ep.words[2..]);
        let mut iface: Vec<u32> = ep.words[2 + name_words..]
            .iter()
            .copied()
            .filter(|&id| id != out_var_id && !removed_vars.contains(&id))
            .collect();
        if let Some(id) = o2w_builtin_var {
            iface.push(id);
        }
        if let Some(id) = w2o_builtin_var {
            iface.push(id);
        }
        let mut new_words = vec![target_em, fn_id];
        new_words.extend(encode_spv_str("main"));
        new_words.extend(iface);
        ep.words = new_words;
    }

    // Add RayTracingKHR (+ SPV_AMDX ONLY if multi-level attributes are actually used) & BuiltIns.
    ensure_capability(&mut m, CAP_RAY_TRACING_KHR);
    ensure_extension(&mut m, "SPV_KHR_ray_tracing");
    if uses_mlas {
        ensure_capability(&mut m, CAP_RT_MLAS_AMDX);
        ensure_extension(&mut m, SPV_EXT_MLAS_AMDX);
    }
    let dec_pos = find_section_insert(
        &m.insts,
        |op| op == OP_DECORATE,
        find_section_insert(&m.insts, |op| op == OP_ENTRY_POINT, 0),
    );
    let builtin_decs: Vec<SpvInst> = new_builtins
        .into_iter()
        .map(|(vid, bi)| SpvInst::new(OP_DECORATE, vec![vid, DEC_BUILTIN, bi]))
        .collect();
    m.insts.splice(dec_pos..dec_pos, builtin_decs);

    let bool_ty = ensure_type_bool(&mut m);
    let u32_ty = ensure_type_int32(&mut m);
    let f32_ty = ensure_type_f32(&mut m);
    let c0_u = ensure_const_u32(&mut m, u32_ty, 0);
    let c1_u = ensure_const_u32(&mut m, u32_ty, 1);
    let c254_u = ensure_const_u32(&mut m, u32_ty, 254);
    let c0_f = ensure_const_f32_zero(&mut m, f32_ty);

    let mut level_consts: HashMap<u32, u32> = HashMap::new();
    for lvl in amdx_levels_needed {
        level_consts
            .entry(lvl)
            .or_insert_with(|| ensure_const_u32(&mut m, u32_ty, lvl));
    }

    let mat4x3_ty = if need_mat4x3 {
        let vec3_ty = ensure_type_vec3_f32(&mut m, f32_ty);
        Some(ensure_type_mat4x3_f32(&mut m, vec3_ty))
    } else {
        None
    };
    if let Some(mty) = mat4x3_ty {
        if o2w_builtin_var.is_some() || w2o_builtin_var.is_some() {
            let ptr_in_mat = ensure_type_ptr(&mut m, SC_INPUT, mty);
            if let Some(id) = o2w_builtin_var {
                let pos = first_function_idx(&m.insts);
                m.insts.insert(
                    pos,
                    SpvInst::new(OP_VARIABLE, vec![ptr_in_mat, id, SC_INPUT]),
                );
            }
            if let Some(id) = w2o_builtin_var {
                let pos = first_function_idx(&m.insts);
                m.insts.insert(
                    pos,
                    SpvInst::new(OP_VARIABLE, vec![ptr_in_mat, id, SC_INPUT]),
                );
            }
        }
    }

    // Rewrite function bodies:
    // 1. Replaced synthetic inputs -> ObjectToWorldKHR/WorldToObjectKHR or SPV_AMDX 5193..=5196.
    // 2. AnyHit front_facing HitKindKHR loads: raw_hit_kind == 254 ? 1 : 0.
    // 3. Stores to out_var_id -> OpIgnoreIntersectionKHR / OpReportIntersectionKHR / Callable store.
    let fn_start = first_function_idx(&m.insts);
    let body_insts = m.insts.split_off(fn_start);
    let mut rewritten = Vec::with_capacity(body_insts.len() + 32);

    for inst in body_insts {
        if inst.op == OP_LOAD && inst.words.len() >= 3 {
            if let Some(&kind) = inline_var_kind.get(&inst.words[2]) {
                let res_ty = inst.words[0];
                let res_id = inst.words[1];
                match kind {
                    StageInputKind::MatrixColBuiltIn { builtin, col } => {
                        let mty = mat4x3_ty.ok_or("missing mat4x3 type for transform builtin")?;
                        let mat_var = if builtin == BI_OBJECT_TO_WORLD_KHR {
                            o2w_builtin_var
                        } else {
                            w2o_builtin_var
                        }
                        .ok_or("missing transform builtin variable")?;
                        let mat_val = m.fresh_id();
                        rewritten.push(SpvInst::new(OP_LOAD, vec![mty, mat_val, mat_var]));
                        rewritten.push(SpvInst::new(
                            OP_COMPOSITE_EXTRACT,
                            vec![res_ty, res_id, mat_val, col],
                        ));
                    }
                    StageInputKind::MultiLevelCustomIndexAmdx(level)
                    | StageInputKind::MultiLevelInstanceIdAmdx(level) => {
                        let op = if matches!(kind, StageInputKind::MultiLevelCustomIndexAmdx(_)) {
                            OP_GET_CUSTOM_INDEX_AT_LEVEL_AMDX
                        } else {
                            OP_GET_INST_ID_AT_LEVEL_AMDX
                        };
                        let lvl_c = *level_consts
                            .get(&level)
                            .ok_or("missing cached level constant for AMDX query")?;
                        if res_ty == u32_ty {
                            rewritten.push(SpvInst::new(op, vec![u32_ty, res_id, lvl_c]));
                        } else {
                            let tmp = m.fresh_id();
                            rewritten.push(SpvInst::new(op, vec![u32_ty, tmp, lvl_c]));
                            rewritten.push(SpvInst::new(OP_BITCAST, vec![res_ty, res_id, tmp]));
                        }
                    }
                    StageInputKind::MultiLevelObjectToWorldColAmdx { level, col }
                    | StageInputKind::MultiLevelWorldToObjectColAmdx { level, col } => {
                        let op = if matches!(
                            kind,
                            StageInputKind::MultiLevelWorldToObjectColAmdx { .. }
                        ) {
                            OP_GET_WORLD_TO_OBJ_AT_LEVEL_AMDX
                        } else {
                            OP_GET_OBJ_TO_WORLD_AT_LEVEL_AMDX
                        };
                        let mty = mat4x3_ty.ok_or("missing mat4x3 type for AMDX transform")?;
                        let lvl_c = *level_consts
                            .get(&level)
                            .ok_or("missing cached level constant for AMDX transform")?;
                        let mat_val = m.fresh_id();
                        rewritten.push(SpvInst::new(op, vec![mty, mat_val, lvl_c]));
                        rewritten.push(SpvInst::new(
                            OP_COMPOSITE_EXTRACT,
                            vec![res_ty, res_id, mat_val, col],
                        ));
                    }
                    _ => unreachable!(),
                }
                continue;
            }
        }
        if inst.op == OP_LOAD && inst.words.len() >= 3 && front_facing_vars.contains(&inst.words[2])
        {
            let res_ty = inst.words[0];
            let res_id = inst.words[1];
            let raw_id = m.fresh_id();
            let eq_id = m.fresh_id();
            rewritten.push(SpvInst::new(OP_LOAD, vec![u32_ty, raw_id, inst.words[2]]));
            rewritten.push(SpvInst::new(
                OP_IEQUAL,
                vec![bool_ty, eq_id, raw_id, c254_u],
            ));
            if res_ty == bool_ty {
                rewritten.push(SpvInst::new(OP_COPY_OBJECT, vec![bool_ty, res_id, eq_id]));
            } else {
                rewritten.push(SpvInst::new(
                    OP_SELECT,
                    vec![res_ty, res_id, eq_id, c1_u, c0_u],
                ));
            }
            continue;
        }
        if inst.op == OP_STORE && inst.words.len() >= 2 && inst.words[0] == out_var_id {
            let val = inst.words[1];
            match stage_kind {
                RT_STAGE_CALLABLE => {
                    let dst = callable_in_var
                        .ok_or("Callable stage missing IncomingCallableDataKHR variable")?;
                    rewritten.push(SpvInst::new(OP_STORE, vec![dst, val]));
                }
                RT_STAGE_ANY_HIT => {
                    let is_reject = m.fresh_id();
                    let lbl_ign = m.fresh_id();
                    let lbl_cont = m.fresh_id();
                    rewritten.push(SpvInst::new(OP_IEQUAL, vec![bool_ty, is_reject, val, c0_u]));
                    rewritten.push(SpvInst::new(OP_SELECTION_MERGE, vec![lbl_cont, 0]));
                    rewritten.push(SpvInst::new(
                        OP_BRANCH_CONDITIONAL,
                        vec![is_reject, lbl_ign, lbl_cont],
                    ));
                    rewritten.push(SpvInst::new(OP_LABEL, vec![lbl_ign]));
                    rewritten.push(SpvInst::new(OP_IGNORE_INTERSECTION_KHR, vec![]));
                    rewritten.push(SpvInst::new(OP_LABEL, vec![lbl_cont]));
                }
                RT_STAGE_INTERSECTION => {
                    let acc_f = m.fresh_id();
                    let dist_f = m.fresh_id();
                    let accepted = m.fresh_id();
                    let lbl_rep = m.fresh_id();
                    let lbl_cont = m.fresh_id();
                    let rep_res = m.fresh_id();
                    rewritten.push(SpvInst::new(
                        OP_COMPOSITE_EXTRACT,
                        vec![f32_ty, acc_f, val, 0],
                    ));
                    rewritten.push(SpvInst::new(
                        OP_COMPOSITE_EXTRACT,
                        vec![f32_ty, dist_f, val, 1],
                    ));
                    rewritten.push(SpvInst::new(
                        OP_FORD_NOT_EQUAL,
                        vec![bool_ty, accepted, acc_f, c0_f],
                    ));
                    rewritten.push(SpvInst::new(OP_SELECTION_MERGE, vec![lbl_cont, 0]));
                    rewritten.push(SpvInst::new(
                        OP_BRANCH_CONDITIONAL,
                        vec![accepted, lbl_rep, lbl_cont],
                    ));
                    rewritten.push(SpvInst::new(OP_LABEL, vec![lbl_rep]));
                    rewritten.push(SpvInst::new(
                        OP_REPORT_INTERSECTION_KHR,
                        vec![bool_ty, rep_res, dist_f, c0_u],
                    ));
                    rewritten.push(SpvInst::new(OP_BRANCH, vec![lbl_cont]));
                    rewritten.push(SpvInst::new(OP_LABEL, vec![lbl_cont]));
                }
                _ => unreachable!(),
            }
            continue;
        }
        // Fail closed if a replaced dummy input variable is still referenced indirectly.
        if !removed_vars.is_empty() && inst.words.iter().any(|w| removed_vars.contains(w)) {
            return Err(format!(
                "RT stage input variable remained referenced by SPIR-V op {}",
                inst.op
            ));
        }
        rewritten.push(inst);
    }

    // Ensure every block ends cleanly (note: unused constants check).
    let _ = (
        OP_TYPE_VOID,
        OP_TYPE_FUNCTION,
        OP_CONSTANT_TRUE,
        OP_SWITCH,
        OP_RETURN,
        SC_FUNCTION,
    );
    m.insts.extend(rewritten);
    Ok(m.to_bytes())
}
