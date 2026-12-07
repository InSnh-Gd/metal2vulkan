// SPDX-License-Identifier: LGPL-3.0-or-later
//! Minimal self-contained SPIR-V 1.5 word emitter for GFX12 cooperative-matrix kernels.

use std::collections::HashMap;

pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

/// SPIR-V opcodes verified against SPIR-V unified grammar 1.4.363.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Extension = 10,
    MemoryModel = 14,
    EntryPoint = 15,
    ExecutionMode = 16,
    Capability = 17,
    TypeVoid = 19,
    TypeBool = 20,
    TypeInt = 21,
    TypeFloat = 22,
    TypeVector = 23,
    TypeArray = 28,
    TypeStruct = 30,
    TypePointer = 32,
    TypeFunction = 33,
    Constant = 43,
    ConstantComposite = 44,
    ConstantNull = 46,
    Function = 54,
    FunctionEnd = 56,
    Variable = 59,
    Load = 61,
    Store = 62,
    AccessChain = 65,
    Decorate = 71,
    MemberDecorate = 72,
    CompositeConstruct = 80,
    CompositeExtract = 81,
    UConvert = 113,
    ConvertUToPtr = 120,
    IAdd = 128,
    ISub = 130,
    IMul = 132,
    UDiv = 134,
    UMod = 137,
    LogicalOr = 166,
    LogicalAnd = 167,
    Select = 169,
    IEqual = 170,
    UGreaterThanEqual = 174,
    ULessThan = 176,
    ULessThanEqual = 178,
    ShiftRightLogical = 194,
    ShiftLeftLogical = 196,
    BitwiseOr = 197,
    BitwiseXor = 198,
    BitwiseAnd = 199,
    ControlBarrier = 224,
    Phi = 245,
    LoopMerge = 246,
    SelectionMerge = 247,
    Label = 248,
    Branch = 249,
    BranchConditional = 250,
    Return = 253,
    TypeCooperativeMatrixKHR = 4456,
    CooperativeMatrixLoadKHR = 4457,
    CooperativeMatrixStoreKHR = 4458,
    CooperativeMatrixMulAddKHR = 4459,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capability {
    Shader = 1,
    Float16 = 9,
    Int64 = 11,
    Int16 = 22,
    Int8 = 39,
    GroupNonUniform = 61,
    Float8EXT = 4212,
    Float8CooperativeMatrixEXT = 4213,
    StorageBuffer16BitAccess = 4433,
    StorageBuffer8BitAccess = 4448,
    BFloat16TypeKHR = 5116,
    BFloat16CooperativeMatrixKHR = 5118,
    VulkanMemoryModel = 5345,
    PhysicalStorageBufferAddresses = 5347,
    CooperativeMatrixKHR = 6022,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FPEncoding {
    BFloat16KHR = 0,
    Float8E4M3EXT = 4214,
    Float8E5M2EXT = 4215,
}

pub const ADDR_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
pub const MEM_MODEL_VULKAN: u32 = 3;
pub const EXEC_MODEL_GL_COMPUTE: u32 = 5;
pub const EXEC_MODE_LOCAL_SIZE: u32 = 17;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageClass {
    Input = 1,
    Workgroup = 4,
    PushConstant = 9,
    StorageBuffer = 12,
    PhysicalStorageBuffer = 5349,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decoration {
    Block = 2,
    ArrayStride = 6,
    BuiltIn = 11,
    NonWritable = 24,
    Binding = 33,
    DescriptorSet = 34,
    Offset = 35,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuiltIn {
    WorkgroupId = 26,
    LocalInvocationIndex = 29,
    SubgroupId = 40,
}

pub const SCOPE_WORKGROUP: u32 = 2;
pub const SCOPE_SUBGROUP: u32 = 3;

pub const MEM_SEM_ACQUIRE_RELEASE: u32 = 0x0008;
pub const MEM_SEM_WORKGROUP_MEMORY: u32 = 0x0100;
pub const MEM_SEM_WG_ACQ_REL: u32 = MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY;

pub const MEM_ACCESS_ALIGNED: u32 = 0x0002;

pub const COOP_LAYOUT_ROW_MAJOR: u32 = 0;
pub const COOP_LAYOUT_COL_MAJOR: u32 = 1;

pub const COOP_USE_A: u32 = 0;
pub const COOP_USE_B: u32 = 1;
pub const COOP_USE_ACC: u32 = 2;

pub fn push_inst(words: &mut Vec<u32>, op: Op, operands: &[u32]) {
    words.push((((operands.len() + 1) as u32) << 16) | (op as u32));
    words.extend_from_slice(operands);
}

pub fn encode_string(value: &str) -> Vec<u32> {
    let mut out = Vec::with_capacity(value.len() / 4 + 1);
    for chunk in value.as_bytes().chunks(4) {
        let mut word = [0u8; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        out.push(u32::from_le_bytes(word));
    }
    if value.len().is_multiple_of(4) {
        out.push(0);
    }
    out
}

/// Ordered SPIR-V module assembler with constant deduplication.
pub struct SpvBuilder {
    next_id: u32,
    caps: Vec<Capability>,
    exts: Vec<&'static str>,
    interface_vars: Vec<u32>,
    decorations: Vec<u32>,
    decls: Vec<u32>,
    body: Vec<u32>,
    // Core scalar/vector types populated at init.
    pub void_ty: u32,
    pub bool_ty: u32,
    pub u32_ty: u32,
    pub u64_ty: u32,
    pub uvec2_ty: u32,
    pub uvec3_ty: u32,
    pub uvec4_ty: u32,
    pub fn_void_ty: u32,
    pub entry_fn: u32,
    u32_consts: HashMap<u32, u32>,
    u64_consts: HashMap<u64, u32>,
}

impl Default for SpvBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SpvBuilder {
    pub fn new() -> Self {
        let mut b = Self {
            next_id: 0,
            caps: Vec::new(),
            exts: Vec::new(),
            interface_vars: Vec::new(),
            decorations: Vec::new(),
            decls: Vec::new(),
            body: Vec::new(),
            void_ty: 0,
            bool_ty: 0,
            u32_ty: 0,
            u64_ty: 0,
            uvec2_ty: 0,
            uvec3_ty: 0,
            uvec4_ty: 0,
            fn_void_ty: 0,
            entry_fn: 0,
            u32_consts: HashMap::new(),
            u64_consts: HashMap::new(),
        };
        b.entry_fn = b.id();
        b.void_ty = b.declare(Op::TypeVoid, &[]);
        b.bool_ty = b.declare(Op::TypeBool, &[]);
        b.u32_ty = b.declare(Op::TypeInt, &[32, 0]);
        b.u64_ty = b.declare(Op::TypeInt, &[64, 0]);
        b.uvec2_ty = b.declare(Op::TypeVector, &[b.u32_ty, 2]);
        b.uvec3_ty = b.declare(Op::TypeVector, &[b.u32_ty, 3]);
        b.uvec4_ty = b.declare(Op::TypeVector, &[b.u32_ty, 4]);
        b.fn_void_ty = b.declare(Op::TypeFunction, &[b.void_ty]);
        b
    }

    pub fn id(&mut self) -> u32 {
        self.next_id += 1;
        self.next_id
    }

    pub fn cap(&mut self, cap: Capability) {
        if !self.caps.contains(&cap) {
            self.caps.push(cap);
        }
    }

    pub fn ext(&mut self, ext: &'static str) {
        if !self.exts.contains(&ext) {
            self.exts.push(ext);
        }
    }

    pub fn add_interface(&mut self, var: u32) {
        if !self.interface_vars.contains(&var) {
            self.interface_vars.push(var);
        }
    }

    pub fn decorate(&mut self, target: u32, dec: Decoration, extra: &[u32]) {
        let mut ops = Vec::with_capacity(2 + extra.len());
        ops.push(target);
        ops.push(dec as u32);
        ops.extend_from_slice(extra);
        push_inst(&mut self.decorations, Op::Decorate, &ops);
    }

    pub fn member_decorate(&mut self, target: u32, member: u32, dec: Decoration, extra: &[u32]) {
        let mut ops = Vec::with_capacity(3 + extra.len());
        ops.push(target);
        ops.push(member);
        ops.push(dec as u32);
        ops.extend_from_slice(extra);
        push_inst(&mut self.decorations, Op::MemberDecorate, &ops);
    }

    /// Emit a declaration with result ID only (e.g. `OpType*`).
    pub fn declare(&mut self, op: Op, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = Vec::with_capacity(1 + operands.len());
        ops.push(id);
        ops.extend_from_slice(operands);
        push_inst(&mut self.decls, op, &ops);
        id
    }

    /// Emit a typed declaration (`OpConstant*`, `OpVariable`).
    pub fn decl_result(&mut self, op: Op, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = Vec::with_capacity(2 + operands.len());
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(operands);
        push_inst(&mut self.decls, op, &ops);
        id
    }

    pub fn ptr_type(&mut self, storage: StorageClass, pointee: u32) -> u32 {
        self.declare(Op::TypePointer, &[storage as u32, pointee])
    }

    pub fn global_var(&mut self, storage: StorageClass, pointee: u32) -> (u32, u32) {
        let pty = self.ptr_type(storage, pointee);
        let var = self.decl_result(Op::Variable, pty, &[storage as u32]);
        self.add_interface(var);
        (var, pty)
    }

    pub fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.decl_result(Op::Constant, self.u32_ty, &[val]);
        self.u32_consts.insert(val, id);
        id
    }

    pub fn const_u64(&mut self, val: u64) -> u32 {
        if let Some(&id) = self.u64_consts.get(&val) {
            return id;
        }
        let lo = val as u32;
        let hi = (val >> 32) as u32;
        let id = self.decl_result(Op::Constant, self.u64_ty, &[lo, hi]);
        self.u64_consts.insert(val, id);
        id
    }

    /// Emit a body instruction producing a result ID.
    pub fn result(&mut self, op: Op, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        self.result_with_id(op, ty, id, operands);
        id
    }

    /// Emit a body instruction with a pre-allocated result ID (for `OpPhi` forward refs).
    pub fn result_with_id(&mut self, op: Op, ty: u32, id: u32, operands: &[u32]) {
        let mut ops = Vec::with_capacity(2 + operands.len());
        ops.push(ty);
        ops.push(id);
        ops.extend_from_slice(operands);
        push_inst(&mut self.body, op, &ops);
    }

    pub fn emit(&mut self, op: Op, operands: &[u32]) {
        push_inst(&mut self.body, op, operands);
    }

    pub fn label(&mut self, id: u32) {
        self.emit(Op::Label, &[id]);
    }

    pub fn branch(&mut self, target: u32) {
        self.emit(Op::Branch, &[target]);
    }

    pub fn branch_cond(&mut self, cond: u32, true_blk: u32, false_blk: u32) {
        self.emit(Op::BranchConditional, &[cond, true_blk, false_blk]);
    }

    pub fn selection_merge(&mut self, merge_blk: u32) {
        self.emit(Op::SelectionMerge, &[merge_blk, 0]);
    }

    pub fn loop_merge(&mut self, merge_blk: u32, cont_blk: u32) {
        self.emit(Op::LoopMerge, &[merge_blk, cont_blk, 0]);
    }

    pub fn wg_barrier(&mut self) {
        let wg = self.const_u32(SCOPE_WORKGROUP);
        let sem = self.const_u32(MEM_SEM_WG_ACQ_REL);
        self.emit(Op::ControlBarrier, &[wg, wg, sem]);
    }

    pub fn sg_barrier(&mut self) {
        let sg = self.const_u32(SCOPE_SUBGROUP);
        let wg = self.const_u32(SCOPE_WORKGROUP);
        let sem = self.const_u32(MEM_SEM_WG_ACQ_REL);
        self.emit(Op::ControlBarrier, &[sg, wg, sem]);
    }

    /// Assemble the complete SPIR-V binary word stream.
    pub fn finish(self, entry_name: &str, local_size: [u32; 3]) -> Vec<u32> {
        let mut words =
            Vec::with_capacity(64 + self.decorations.len() + self.decls.len() + self.body.len());
        words.extend_from_slice(&[SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, self.next_id + 1, 0]);

        for cap in &self.caps {
            push_inst(&mut words, Op::Capability, &[*cap as u32]);
        }
        for ext in &self.exts {
            let encoded = encode_string(ext);
            push_inst(&mut words, Op::Extension, &encoded);
        }
        push_inst(
            &mut words,
            Op::MemoryModel,
            &[ADDR_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_VULKAN],
        );

        let mut ep_ops = vec![EXEC_MODEL_GL_COMPUTE, self.entry_fn];
        ep_ops.extend(encode_string(entry_name));
        ep_ops.extend_from_slice(&self.interface_vars);
        push_inst(&mut words, Op::EntryPoint, &ep_ops);

        push_inst(
            &mut words,
            Op::ExecutionMode,
            &[
                self.entry_fn,
                EXEC_MODE_LOCAL_SIZE,
                local_size[0],
                local_size[1],
                local_size[2],
            ],
        );

        words.extend_from_slice(&self.decorations);
        words.extend_from_slice(&self.decls);
        words.extend_from_slice(&self.body);
        words
    }
}
