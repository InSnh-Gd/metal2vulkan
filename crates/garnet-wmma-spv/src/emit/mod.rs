// SPDX-License-Identifier: LGPL-3.0-or-later
//! Cooperative-matrix SPIR-V kernel emission across Tier A, Tier B, and Tier B-direct.

mod direct;
mod epilogue;
mod tiled;

use crate::iface::{build_meta_v3, declare_iface, load_args, LoadedArgs};
use crate::spirv::{
    BuiltIn, Capability, Decoration, FPEncoding, Op, SpvBuilder, StorageClass, COOP_USE_A,
    COOP_USE_ACC, COOP_USE_B, MEM_ACCESS_ALIGNED, SCOPE_SUBGROUP,
};
use crate::tile::{Tier, SUBGROUP_SIZE, WMMA_DIM};
use crate::types::{AccType, ElemType, MmaType};
use crate::{Emitted, KernelSpec, Mode, Refuse};

/// Shared SPIR-V types, constants, LDS arrays, and live block cursor during emission.
pub(crate) struct EmitCtx {
    pub spv: SpvBuilder,
    pub spec: KernelSpec,
    pub cur_block: u32,
    // Scalar / vector types
    pub u8_ty: Option<u32>,
    pub u16_ty: Option<u32>,
    pub acc_ty: u32,
    // Function-scope temporary cooperative matrix variables for pure VGPR elementwise epilogue
    pub p_acc_fn: Option<u32>,
    pub tmp_mat_var: Option<u32>,
    pub tmp_bias_mat_var: Option<u32>,
    // PhysicalStorageBuffer pointer types
    pub p_u8_g: Option<u32>,
    pub p_u16_g: Option<u32>,
    pub p_u32_g: u32,
    pub p_uvec2_g: u32,
    pub p_uvec4_g: u32,
    pub p_a_g: u32,
    pub p_b_g: u32,
    pub p_acc_g: u32,
    // Cooperative matrix types + null zero
    pub mat_a: u32,
    pub mat_b: u32,
    pub mat_c: u32,
    pub mat_c_zero: u32,
    // Workgroup LDS arrays of `uvec2` (8 B each) + element pointer type
    pub p_uvec2_wg: u32,
    pub lds_a: Option<u32>,
    pub lds_b: Option<u32>,
    // Common workgroup / wave coordinates (populated at compute_blk entry)
    pub tid: u32,        // LocalInvocationIndex (0..32*sg-1)
    pub sg_id: u32,      // SubgroupId (SGPR-uniform across wave)
    pub lane: u32,       // tid & 31
    pub m0: u32,         // tile origin row
    pub n0: u32,         // tile origin col
    pub wave_m_off: u32, // wave row offset inside tile
    pub wave_n_off: u32, // wave col offset inside tile
    pub args: LoadedArgs,
}

impl EmitCtx {
    pub fn lds_scratch(&self) -> u32 {
        self.lds_a
            .or(self.lds_b)
            .expect("kernel declares at least one Workgroup LDS array")
    }

    pub fn set_block(&mut self, lbl: u32) {
        self.spv.label(lbl);
        self.cur_block = lbl;
    }

    pub fn emit_mul_add(&mut self, a: u32, b: u32, c: u32) -> u32 {
        match self.spec.ty.mul_add_flags() {
            Some(flags) => self.spv.result(
                Op::CooperativeMatrixMulAddKHR,
                self.mat_c,
                &[a, b, c, flags],
            ),
            None => self
                .spv
                .result(Op::CooperativeMatrixMulAddKHR, self.mat_c, &[a, b, c]),
        }
    }

    /// Compute 64-bit byte address `base + u64(row) * s1 + u64(col) * s0`.
    pub fn byte_addr(&mut self, base: u32, row: u32, s1: u32, col: u32, s0: u32) -> u32 {
        let u64t = self.spv.u64_ty;
        let row64 = self.spv.result(Op::UConvert, u64t, &[row]);
        let col64 = self.spv.result(Op::UConvert, u64t, &[col]);
        let r_off = self.spv.result(Op::IMul, u64t, &[row64, s1]);
        let c_off = self.spv.result(Op::IMul, u64t, &[col64, s0]);
        let off = self.spv.result(Op::IAdd, u64t, &[r_off, c_off]);
        self.spv.result(Op::IAdd, u64t, &[base, off])
    }

    /// Load a single element (`u16` or `u8`) as zero-extended `u32`, returning `0` when OOB or invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn load_elem_masked_u32(
        &mut self,
        base: u32,
        row: u32,
        col: u32,
        row_lim: u32,
        col_lim: u32,
        s1: u32,
        s0: u32,
        valid: u32,
        elem_bytes: u32,
    ) -> u32 {
        let boolt = self.spv.bool_ty;
        let u32t = self.spv.u32_ty;
        let c0 = self.spv.const_u32(0);

        let r_ok = self.spv.result(Op::ULessThan, boolt, &[row, row_lim]);
        let c_ok = self.spv.result(Op::ULessThan, boolt, &[col, col_lim]);
        let rc_ok = self.spv.result(Op::LogicalAnd, boolt, &[r_ok, c_ok]);
        let cond = self.spv.result(Op::LogicalAnd, boolt, &[rc_ok, valid]);

        let load_blk = self.spv.id();
        let merge_blk = self.spv.id();
        let pred_false = self.cur_block;
        self.spv.selection_merge(merge_blk);
        self.spv.branch_cond(cond, load_blk, merge_blk);

        self.set_block(load_blk);
        let addr = self.byte_addr(base, row, s1, col, s0);
        let val_u32 = if elem_bytes == 2 {
            let pty = self.p_u16_g.expect("u16 global ptr");
            let uty = self.u16_ty.expect("u16 ty");
            let ptr = self.spv.result(Op::ConvertUToPtr, pty, &[addr]);
            let v16 = self
                .spv
                .result(Op::Load, uty, &[ptr, MEM_ACCESS_ALIGNED, 2]);
            self.spv.result(Op::UConvert, u32t, &[v16])
        } else {
            let pty = self.p_u8_g.expect("u8 global ptr");
            let uty = self.u8_ty.expect("u8 ty");
            let ptr = self.spv.result(Op::ConvertUToPtr, pty, &[addr]);
            let v8 = self
                .spv
                .result(Op::Load, uty, &[ptr, MEM_ACCESS_ALIGNED, 1]);
            self.spv.result(Op::UConvert, u32t, &[v8])
        };
        let pred_true = self.cur_block;
        self.spv.branch(merge_blk);

        self.set_block(merge_blk);
        self.spv
            .result(Op::Phi, u32t, &[val_u32, pred_true, c0, pred_false])
    }

    /// Pack 4x `u16` (in low 16 bits of u32) or 8x `u8` (in low 8 bits of u32) into one `uvec2`
    /// and store into `lds_var[idx_u2]`.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_one_uvec2_safe(
        &mut self,
        lds_var: u32,
        idx_u2: u32,
        base: u32,
        outer_g: u32,
        k_g_base: u32,
        outer_lim: u32,
        k_lim: u32,
        s0: u32,
        s1: u32,
        valid: u32,
        k_contiguous: bool,
    ) {
        let eb = self.spec.ty.elem_bytes();
        let u32t = self.spv.u32_ty;
        let uvec2t = self.spv.uvec2_ty;
        let elems_per_u2 = 8 / eb;
        let mut vals = Vec::with_capacity(elems_per_u2 as usize);
        for e in 0..elems_per_u2 {
            let ce = self.spv.const_u32(e);
            let kg = if e == 0 {
                k_g_base
            } else {
                self.spv.result(Op::IAdd, u32t, &[k_g_base, ce])
            };
            let (row, col, row_lim, col_lim) = if k_contiguous {
                (outer_g, kg, outer_lim, k_lim)
            } else {
                (kg, outer_g, k_lim, outer_lim)
            };
            let v = self.load_elem_masked_u32(base, row, col, row_lim, col_lim, s1, s0, valid, eb);
            vals.push(v);
        }
        let (lo, hi) = if eb == 2 {
            let c16 = self.spv.const_u32(16);
            let s1_v = self.spv.result(Op::ShiftLeftLogical, u32t, &[vals[1], c16]);
            let lo = self.spv.result(Op::BitwiseOr, u32t, &[vals[0], s1_v]);
            let s3_v = self.spv.result(Op::ShiftLeftLogical, u32t, &[vals[3], c16]);
            let hi = self.spv.result(Op::BitwiseOr, u32t, &[vals[2], s3_v]);
            (lo, hi)
        } else {
            let pack4 = |spv: &mut SpvBuilder, b0: u32, b1: u32, b2: u32, b3: u32| {
                let c8 = spv.const_u32(8);
                let c16 = spv.const_u32(16);
                let c24 = spv.const_u32(24);
                let t1 = spv.result(Op::ShiftLeftLogical, u32t, &[b1, c8]);
                let t2 = spv.result(Op::ShiftLeftLogical, u32t, &[b2, c16]);
                let t3 = spv.result(Op::ShiftLeftLogical, u32t, &[b3, c24]);
                let a01 = spv.result(Op::BitwiseOr, u32t, &[b0, t1]);
                let a23 = spv.result(Op::BitwiseOr, u32t, &[t2, t3]);
                spv.result(Op::BitwiseOr, u32t, &[a01, a23])
            };
            let lo = pack4(&mut self.spv, vals[0], vals[1], vals[2], vals[3]);
            let hi = pack4(&mut self.spv, vals[4], vals[5], vals[6], vals[7]);
            (lo, hi)
        };
        let u2 = self.spv.result(Op::CompositeConstruct, uvec2t, &[lo, hi]);
        let ptr = self
            .spv
            .result(Op::AccessChain, self.p_uvec2_wg, &[lds_var, idx_u2]);
        self.spv.emit(Op::Store, &[ptr, u2]);
    }
}

pub(crate) fn declare_elem_type(spv: &mut SpvBuilder, ty: ElemType) -> u32 {
    match ty {
        ElemType::F16 => spv.declare(Op::TypeFloat, &[16]),
        ElemType::BF16 => spv.declare(Op::TypeFloat, &[16, FPEncoding::BFloat16KHR as u32]),
        ElemType::I8 => spv.declare(Op::TypeInt, &[8, 1]),
        ElemType::U8 => spv.declare(Op::TypeInt, &[8, 0]),
        ElemType::E4M3 => spv.declare(Op::TypeFloat, &[8, FPEncoding::Float8E4M3EXT as u32]),
        ElemType::E5M2 => spv.declare(Op::TypeFloat, &[8, FPEncoding::Float8E5M2EXT as u32]),
    }
}

pub(crate) fn declare_acc_type(spv: &mut SpvBuilder, ty: AccType, u32_ty: u32) -> u32 {
    match ty {
        AccType::F32 => spv.declare(Op::TypeFloat, &[32]),
        AccType::F16 => spv.declare(Op::TypeFloat, &[16]),
        AccType::BF16 => spv.declare(Op::TypeFloat, &[16, FPEncoding::BFloat16KHR as u32]),
        AccType::I32 => spv.declare(Op::TypeInt, &[32, 1]),
        AccType::U32 => u32_ty,
    }
}

pub(crate) fn register_capabilities(spv: &mut SpvBuilder, ty: MmaType) {
    spv.cap(Capability::Shader);
    spv.cap(Capability::GroupNonUniform);
    spv.cap(Capability::VulkanMemoryModel);
    spv.cap(Capability::PhysicalStorageBufferAddresses);
    spv.cap(Capability::CooperativeMatrixKHR);
    spv.cap(Capability::Int64);

    if ty.needs_16bit_storage() {
        spv.cap(Capability::Int16);
        spv.cap(Capability::StorageBuffer16BitAccess);
    }
    if ty.needs_8bit_storage() {
        spv.cap(Capability::Int8);
        spv.cap(Capability::StorageBuffer8BitAccess);
    }
    if ty.needs_f16() {
        spv.cap(Capability::Float16);
    }
    if ty.needs_bf16() {
        spv.cap(Capability::BFloat16TypeKHR);
        spv.cap(Capability::BFloat16CooperativeMatrixKHR);
    }
    if ty.needs_fp8() {
        spv.cap(Capability::Float8EXT);
        spv.cap(Capability::Float8CooperativeMatrixEXT);
    }

    spv.ext("SPV_KHR_cooperative_matrix");
    if ty.needs_bf16() {
        spv.ext("SPV_KHR_bfloat16");
    }
    if ty.needs_fp8() {
        spv.ext("SPV_EXT_float8");
    }
}

/// Emit a complete validated SPIR-V kernel for `spec`.
pub fn emit_kernel(spec: &KernelSpec) -> Result<Emitted, Refuse> {
    spec.ty.validate()?;
    spec.tile.validate()?;
    spec.iface.validate()?;
    spec.validate_epilogue()?;

    let mut spv = SpvBuilder::new();
    let use_split_barrier = spec.use_split_barrier && spec.tile.tier != Tier::A;
    register_capabilities(&mut spv, spec.ty);
    if use_split_barrier {
        spv.cap(Capability::SplitBarrierEXT);
        spv.ext("SPV_EXT_split_barrier");
    }

    // Built-in input variables
    let (wg_id_var, _) = spv.global_var(StorageClass::Input, spv.uvec3_ty);
    spv.decorate(
        wg_id_var,
        Decoration::BuiltIn,
        &[BuiltIn::WorkgroupId as u32],
    );
    let (local_idx_var, _) = spv.global_var(StorageClass::Input, spv.u32_ty);
    spv.decorate(
        local_idx_var,
        Decoration::BuiltIn,
        &[BuiltIn::LocalInvocationIndex as u32],
    );
    let (sg_id_var, _) = spv.global_var(StorageClass::Input, spv.u32_ty);
    spv.decorate(
        sg_id_var,
        Decoration::BuiltIn,
        &[BuiltIn::SubgroupId as u32],
    );

    // Scalar element types (avoid duplicate identical type declarations).
    let u8_ty = if spec.ty.needs_8bit_storage() {
        Some(spv.declare(Op::TypeInt, &[8, 0]))
    } else {
        None
    };
    let u16_ty = if spec.ty.needs_16bit_storage() {
        Some(spv.declare(Op::TypeInt, &[16, 0]))
    } else {
        None
    };
    let a_ty = if matches!(spec.ty.a, ElemType::U8) {
        u8_ty.unwrap()
    } else {
        declare_elem_type(&mut spv, spec.ty.a)
    };
    let b_ty = if spec.ty.b == spec.ty.a {
        a_ty
    } else if matches!(spec.ty.b, ElemType::U8) {
        u8_ty.unwrap()
    } else {
        declare_elem_type(&mut spv, spec.ty.b)
    };
    let spv_acc = spec.ty.spv_acc();
    let u32_ty_id = spv.u32_ty;
    let acc_ty = match (spv_acc, spec.ty.a) {
        (AccType::F16, ElemType::F16) | (AccType::BF16, ElemType::BF16) => a_ty,
        _ => declare_acc_type(&mut spv, spv_acc, u32_ty_id),
    };
    if spv_acc == AccType::F32 {
        spv.set_f32_ty(acc_ty);
    } else if spv_acc == AccType::I32 {
        spv.set_i32_ty(acc_ty);
    }

    let decl_iface = declare_iface(
        &mut spv,
        &spec.iface,
        spec.bias_binding(),
        acc_ty,
        spec.ty.acc_bytes(),
    );

    // PhysicalStorageBuffer pointer types
    let p_u8_g = u8_ty.map(|t| spv.ptr_type(StorageClass::PhysicalStorageBuffer, t));
    let p_u16_g = u16_ty.map(|t| spv.ptr_type(StorageClass::PhysicalStorageBuffer, t));
    let p_u32_g = spv.ptr_type(StorageClass::PhysicalStorageBuffer, spv.u32_ty);
    let p_uvec2_g = spv.ptr_type(StorageClass::PhysicalStorageBuffer, spv.uvec2_ty);
    let p_uvec4_g = spv.ptr_type(StorageClass::PhysicalStorageBuffer, spv.uvec4_ty);
    let p_a_g = if a_ty == u8_ty.unwrap_or(0) {
        p_u8_g.unwrap()
    } else {
        spv.ptr_type(StorageClass::PhysicalStorageBuffer, a_ty)
    };
    let p_b_g = if b_ty == a_ty {
        p_a_g
    } else if b_ty == u8_ty.unwrap_or(0) {
        p_u8_g.unwrap()
    } else {
        spv.ptr_type(StorageClass::PhysicalStorageBuffer, b_ty)
    };
    let p_acc_g = if acc_ty == spv.u32_ty {
        p_u32_g
    } else if acc_ty == a_ty {
        p_a_g
    } else {
        spv.ptr_type(StorageClass::PhysicalStorageBuffer, acc_ty)
    };

    // Cooperative matrix types (16x16 Subgroup)
    let c_sg = spv.const_u32(SCOPE_SUBGROUP);
    let c_16 = spv.const_u32(WMMA_DIM);
    let c_use_a = spv.const_u32(COOP_USE_A);
    let c_use_b = spv.const_u32(COOP_USE_B);
    let c_use_acc = spv.const_u32(COOP_USE_ACC);
    let mat_a = spv.declare(
        Op::TypeCooperativeMatrixKHR,
        &[a_ty, c_sg, c_16, c_16, c_use_a],
    );
    let mat_b = spv.declare(
        Op::TypeCooperativeMatrixKHR,
        &[b_ty, c_sg, c_16, c_16, c_use_b],
    );
    let mat_c = spv.declare(
        Op::TypeCooperativeMatrixKHR,
        &[acc_ty, c_sg, c_16, c_16, c_use_acc],
    );
    let mat_c_zero = spv.decl_result(Op::ConstantNull, mat_c, &[]);

    // Workgroup LDS arrays of `uvec2` (8 B each)
    let p_uvec2_wg = spv.ptr_type(StorageClass::Workgroup, spv.uvec2_ty);
    let lds_a = if spec.tile.lds_a_uvec2() > 0 {
        let len = spv.const_u32(spec.tile.lds_a_uvec2());
        let arr = spv.declare(Op::TypeArray, &[spv.uvec2_ty, len]);
        let (var, _) = spv.global_var(StorageClass::Workgroup, arr);
        Some(var)
    } else {
        None
    };
    let lds_b = if spec.tile.lds_b_uvec2() > 0 {
        let len = spv.const_u32(spec.tile.lds_b_uvec2());
        let arr = spv.declare(Op::TypeArray, &[spv.uvec2_ty, len]);
        let (var, _) = spv.global_var(StorageClass::Workgroup, arr);
        Some(var)
    } else {
        None
    };

    let needs_bf16_bias_loop = spv_acc == AccType::BF16 && spec.bias_binding().is_some();
    let needs_elem_epilogue = needs_bf16_bias_loop
        || spec
            .epilogue
            .iter()
            .any(|op| !matches!(op, crate::EpilogueOp::Bias1D(_)));
    let (p_mat_c_fn, p_acc_fn) = if needs_elem_epilogue {
        (
            Some(spv.ptr_type(StorageClass::Function, mat_c)),
            Some(spv.ptr_type(StorageClass::Function, acc_ty)),
        )
    } else {
        (None, None)
    };

    // Emit function prologue
    let entry_fn = spv.entry_fn;
    let void_ty = spv.void_ty;
    let fn_ty = spv.fn_void_ty;
    spv.emit(Op::Function, &[void_ty, entry_fn, 0, fn_ty]);
    let entry_lbl = spv.id();
    spv.label(entry_lbl);
    // SPIR-V requires Function-storage OpVariable instructions at the top of the entry block.
    let tmp_mat_var =
        p_mat_c_fn.map(|pty| spv.result(Op::Variable, pty, &[StorageClass::Function as u32]));
    let tmp_bias_mat_var = if needs_bf16_bias_loop {
        p_mat_c_fn.map(|pty| spv.result(Op::Variable, pty, &[StorageClass::Function as u32]))
    } else {
        None
    };

    let u32t = spv.u32_ty;
    let boolt = spv.bool_ty;
    let uvec3t = spv.uvec3_ty;
    let c0 = spv.const_u32(0);
    let c1 = spv.const_u32(1);
    let c31 = spv.const_u32(31);

    let wg_vec = spv.result(Op::Load, uvec3t, &[wg_id_var]);
    let wg_x = spv.result(Op::CompositeExtract, u32t, &[wg_vec, 0]);
    let wg_y = spv.result(Op::CompositeExtract, u32t, &[wg_vec, 1]);
    let wg_z = spv.result(Op::CompositeExtract, u32t, &[wg_vec, 2]);
    let tid = spv.result(Op::Load, u32t, &[local_idx_var]);
    let sg_id = spv.result(Op::Load, u32t, &[sg_id_var]);
    let lane = spv.result(Op::BitwiseAnd, u32t, &[tid, c31]);

    // Guard wg_z == 0 (important for GarnetTensorV1 2D dispatch safety).
    let z_ok = spv.result(Op::IEqual, boolt, &[wg_z, c0]);
    let active_lbl = spv.id();
    let ret_lbl = spv.id();
    spv.selection_merge(ret_lbl);
    spv.branch_cond(z_ok, active_lbl, ret_lbl);

    spv.label(active_lbl);
    let args = load_args(&mut spv, &decl_iface, spec);

    // Compute npm = ceil(m_c / BM), npn = ceil(n_c / BN) safely without overflow.
    let bm_c = spv.const_u32(spec.tile.bm);
    let bn_c = spv.const_u32(spec.tile.bn);
    let m_nz = spv.result(Op::ULessThan, boolt, &[c0, args.m_c]);
    let n_nz = spv.result(Op::ULessThan, boolt, &[c0, args.n_c]);
    let mn_nz = spv.result(Op::LogicalAnd, boolt, &[m_nz, n_nz]);
    let m_m1 = spv.result(Op::ISub, u32t, &[args.m_c, c1]);
    let n_m1 = spv.result(Op::ISub, u32t, &[args.n_c, c1]);
    let m_div = spv.result(Op::UDiv, u32t, &[m_m1, bm_c]);
    let n_div = spv.result(Op::UDiv, u32t, &[n_m1, bn_c]);
    let npm = spv.result(Op::IAdd, u32t, &[m_div, c1]);
    let npn = spv.result(Op::IAdd, u32t, &[n_div, c1]);

    let wx_ok = spv.result(Op::ULessThan, boolt, &[wg_x, npn]);
    let wy_ok = spv.result(Op::ULessThan, boolt, &[wg_y, npm]);
    let grid_ok1 = spv.result(Op::LogicalAnd, boolt, &[wx_ok, wy_ok]);
    let grid_ok = spv.result(Op::LogicalAnd, boolt, &[mn_nz, grid_ok1]);

    let compute_lbl = spv.id();
    let active_merge = spv.id();
    spv.selection_merge(active_merge);
    spv.branch_cond(grid_ok, compute_lbl, active_merge);

    spv.label(compute_lbl);

    // Grid swizzle: Triton-style M-fastest within group G, or identity (pm=wg_y, pn=wg_x).
    let (pm, pn) = if spec.swizzle_group_m <= 1 {
        (wg_y, wg_x)
    } else {
        let g_const = spv.const_u32(spec.swizzle_group_m);
        let wy_npn = spv.result(Op::IMul, u32t, &[wg_y, npn]);
        let pid = spv.result(Op::IAdd, u32t, &[wg_x, wy_npn]);
        let grp_elems = spv.result(Op::IMul, u32t, &[g_const, npn]);
        let g_id = spv.result(Op::UDiv, u32t, &[pid, grp_elems]);
        let fm = spv.result(Op::IMul, u32t, &[g_id, g_const]);
        let rem = spv.result(Op::ISub, u32t, &[npm, fm]);
        let rem_lt_g = spv.result(Op::ULessThan, boolt, &[rem, g_const]);
        let gs = spv.result(Op::Select, u32t, &[rem_lt_g, rem, g_const]);
        let pid_in_g = spv.result(Op::UMod, u32t, &[pid, grp_elems]);
        let pm_off = spv.result(Op::UMod, u32t, &[pid_in_g, gs]);
        let pm = spv.result(Op::IAdd, u32t, &[fm, pm_off]);
        let pn = spv.result(Op::UDiv, u32t, &[pid_in_g, gs]);
        (pm, pn)
    };

    let m0 = spv.result(Op::IMul, u32t, &[pm, bm_c]);
    let n0 = spv.result(Op::IMul, u32t, &[pn, bn_c]);

    // Subgroup tile origin within workgroup tile.
    let (wave_m_off, wave_n_off) = if spec.tile.simdgroups == 1 {
        (c0, c0)
    } else {
        let wn_c = spv.const_u32(spec.tile.wave_n);
        let wtm_c = spv.const_u32(spec.tile.wave_tile_m());
        let wtn_c = spv.const_u32(spec.tile.wave_tile_n());
        let wm_idx = spv.result(Op::UDiv, u32t, &[sg_id, wn_c]);
        let wn_idx = spv.result(Op::UMod, u32t, &[sg_id, wn_c]);
        let wmo = spv.result(Op::IMul, u32t, &[wm_idx, wtm_c]);
        let wno = spv.result(Op::IMul, u32t, &[wn_idx, wtn_c]);
        (wmo, wno)
    };

    // Overflow-free WG-uniform interior predicate:
    // aligned16_ab && (m0 <= m_a && m_a - m0 >= BM) && (m0 <= m_c && m_c - m0 >= BM)
    //              && (n0 <= n_b && n_b - n0 >= BN) && (n0 <= n_c && n_c - n0 >= BN)
    let fit_dim = |spv: &mut SpvBuilder, orig: u32, lim: u32, tile_dim: u32| {
        let le = spv.result(Op::ULessThanEqual, boolt, &[orig, lim]);
        let diff = spv.result(Op::ISub, u32t, &[lim, orig]);
        let ge = spv.result(Op::UGreaterThanEqual, boolt, &[diff, tile_dim]);
        spv.result(Op::LogicalAnd, boolt, &[le, ge])
    };
    let ma_ok = fit_dim(&mut spv, m0, args.m_a, bm_c);
    let mc_ok = fit_dim(&mut spv, m0, args.m_c, bm_c);
    let nb_ok = fit_dim(&mut spv, n0, args.n_b, bn_c);
    let nc_ok = fit_dim(&mut spv, n0, args.n_c, bn_c);
    let m_ok = spv.result(Op::LogicalAnd, boolt, &[ma_ok, mc_ok]);
    let n_ok = spv.result(Op::LogicalAnd, boolt, &[nb_ok, nc_ok]);
    let mn_ok = spv.result(Op::LogicalAnd, boolt, &[m_ok, n_ok]);
    let interior = spv.result(Op::LogicalAnd, boolt, &[args.aligned16_ab, mn_ok]);

    let mut ctx = EmitCtx {
        spv,
        spec: spec.clone(),
        cur_block: compute_lbl,
        u8_ty,
        u16_ty,
        acc_ty,
        p_acc_fn,
        tmp_mat_var,
        tmp_bias_mat_var,
        p_u8_g,
        p_u16_g,
        p_u32_g,
        p_uvec2_g,
        p_uvec4_g,
        p_a_g,
        p_b_g,
        p_acc_g,
        mat_a,
        mat_b,
        mat_c,
        mat_c_zero,
        p_uvec2_wg,
        lds_a,
        lds_b,
        tid,
        sg_id,
        lane,
        m0,
        n0,
        wave_m_off,
        wave_n_off,
        args,
    };

    // Initial accumulators
    let acc_count = spec.tile.acc_count() as usize;
    let init_accs = match spec.mode {
        Mode::Multiply => vec![ctx.mat_c_zero; acc_count],
        Mode::MultiplyAccumulate => {
            let accs = epilogue::emit_load_initial_c(&mut ctx);
            ctx.spv.wg_barrier();
            accs
        }
    };

    // Main GEMM body by tier
    let final_accs = match spec.tile.tier {
        Tier::A => direct::emit_tier_a(&mut ctx, interior, &init_accs),
        Tier::B => tiled::emit_tier_b(&mut ctx, interior, &init_accs),
        Tier::BDirect => tiled::emit_tier_b_direct(&mut ctx, interior, &init_accs),
        Tier::ADirect => tiled::emit_tier_a_direct(&mut ctx, interior, &init_accs),
    };

    // Ensure every wave finishes K-loop LDS reads before epilogue scratch reuse.
    if spec.tile.tier != Tier::A {
        ctx.spv.wg_barrier();
    }
    let post_accs = epilogue::emit_apply_epilogue(&mut ctx, &final_accs);
    epilogue::emit_store_c(&mut ctx, &post_accs);

    ctx.spv.branch(active_merge);
    ctx.set_block(active_merge);
    ctx.spv.branch(ret_lbl);
    ctx.set_block(ret_lbl);
    ctx.spv.emit(Op::Return, &[]);
    ctx.spv.emit(Op::FunctionEnd, &[]);

    let words = ctx
        .spv
        .finish(spec.iface.entry_name(), spec.tile.local_size());
    Ok(Emitted {
        words,
        local_size: spec.tile.local_size(),
        required_subgroup_size: SUBGROUP_SIZE,
        lds_bytes: spec.tile.lds_bytes(),
        meta_v3: build_meta_v3(spec),
    })
}
