// SPDX-License-Identifier: LGPL-3.0-or-later
//! Shader binding interfaces (`VulkanPush48` and `GarnetTensorV1`) and metadata synthesis.

use serde_json::{json, Value};

use crate::spirv::{Decoration, Op, SpvBuilder, StorageClass};
use crate::{BiasBinding, KDim, KernelSpec, Refuse, WMMA_VERSION};

/// Push-constant block size in bytes for `Interface::VulkanPush48`.
pub const VULKAN_PUSH48_BYTES: u32 = 48;

/// ABI surface through which matrix pointers, dimensions, and strides reach the kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Interface {
    /// 48-byte PushConstant block `{ u64 a, b, c; u32 M, N, K, lda, ldb, ldc }`,
    /// strides in elements.
    VulkanPush48,
    /// Garnet Metal 4 tensor binding ABI: three set-0 `StorageBuffer` bindings carrying
    /// 272-byte `rdna4_tensor_gpu_descriptor` records (offsets 0/264/268, `NonWritable`,
    /// dim 0 contiguous).
    GarnetTensorV1 { entry: String, slots: [u32; 3] },
}

impl Interface {
    pub fn entry_name(&self) -> &str {
        match self {
            Interface::VulkanPush48 => "main",
            Interface::GarnetTensorV1 { entry, .. } => entry.as_str(),
        }
    }

    pub fn validate(&self) -> Result<(), Refuse> {
        match self {
            Interface::VulkanPush48 => Ok(()),
            Interface::GarnetTensorV1 { entry, slots } => {
                if entry.is_empty() {
                    return Err(Refuse::InvalidBindings("empty entry point name".into()));
                }
                if slots.iter().any(|&s| s >= 31)
                    || slots[0] == slots[1]
                    || slots[0] == slots[2]
                    || slots[1] == slots[2]
                {
                    return Err(Refuse::InvalidBindings(format!(
                        "tensor slots must be distinct and < 31, got {slots:?}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Loaded 1D per-column bias source for `EpilogueOp::Bias1D`.
#[derive(Clone, Copy)]
pub enum LoadedBias {
    /// 272-byte rank-1 `GarnetTensorV1` descriptor.
    Tensor1D {
        addr: u32,      // u64
        len: u32,       // u32
        s0_bytes: u32,  // u64
        valid: u32,     // bool
        aligned16: u32, // bool (valid && s0 == ab && addr % 16 == 0)
    },
    /// Raw 1D StorageBuffer array of `acc_ty`.
    Buffer1D {
        buf_var: u32,
        p_acc_sb: u32,
    },
}

/// SSA values loaded from either `VulkanPush48` or `GarnetTensorV1`, consumed uniformly by
/// Tier A, Tier B, B-direct, and the epilogue.
#[derive(Clone, Copy)]
pub struct LoadedArgs {
    pub a_addr: u32,        // u64
    pub b_addr: u32,        // u64
    pub c_addr: u32,        // u64
    pub m_a: u32,           // u32 (logical M bound of A)
    pub m_c: u32,           // u32 (logical M bound of C)
    pub n_b: u32,           // u32 (logical N bound of B)
    pub n_c: u32,           // u32 (logical N bound of C)
    pub k_eff: u32,         // u32 (effective K loop bound)
    pub a_s0_bytes: u32,    // u64 byte stride along dim 0 (contiguous in fast path)
    pub a_s1_bytes: u32,    // u64 byte stride along dim 1 (outer row stride)
    pub b_s0_bytes: u32,    // u64
    pub b_s1_bytes: u32,    // u64
    pub c_s0_bytes: u32,    // u64
    pub c_s1_bytes: u32,    // u64
    pub lda_elems: u32,     // u32 (outer stride in elements; valid when aligned16_ab)
    pub ldb_elems: u32,     // u32
    pub ldc_elems: u32,     // u32 (valid when c_aligned16)
    pub a_valid: u32,       // bool
    pub b_valid: u32,       // bool
    pub c_valid: u32,       // bool
    pub aligned16_ab: u32,  // bool (WG-uniform: A & B valid, 16B aligned, unit dim0 stride)
    pub c_aligned16: u32,   // bool (WG-uniform: C valid, 16B aligned, unit dim0 stride)
    pub bias: Option<LoadedBias>,
}

/// Declared optional 1D bias binding.
#[derive(Clone, Copy)]
pub enum DeclaredBias {
    Tensor1D { buf_var: u32 },
    Buffer1D { buf_var: u32, p_acc_sb: u32 },
}

/// Declared interface variables (before function body starts).
pub enum DeclaredIface {
    VulkanPush48 {
        pc_var: u32,
        p_u64: u32,
        p_u32: u32,
    },
    GarnetTensorV1 {
        buffers: [u32; 3],
        p_u64: u32,
        p_u32: u32,
        bias: Option<DeclaredBias>,
    },
}

/// Declare the push-constant or tensor-descriptor storage buffer globals.
pub fn declare_iface(
    spv: &mut SpvBuilder,
    iface: &Interface,
    bias_binding: Option<BiasBinding>,
    acc_ty: u32,
    acc_bytes: u32,
) -> DeclaredIface {
    match iface {
        Interface::VulkanPush48 => {
            let u64t = spv.u64_ty;
            let u32t = spv.u32_ty;
            let pcs = spv.declare(
                Op::TypeStruct,
                &[u64t, u64t, u64t, u32t, u32t, u32t, u32t, u32t, u32t],
            );
            spv.decorate(pcs, Decoration::Block, &[]);
            let offsets: [u32; 9] = [0, 8, 16, 24, 28, 32, 36, 40, 44];
            for (i, off) in offsets.into_iter().enumerate() {
                spv.member_decorate(pcs, i as u32, Decoration::Offset, &[off]);
            }
            let (pc_var, _) = spv.global_var(StorageClass::PushConstant, pcs);
            let p_u64 = spv.ptr_type(StorageClass::PushConstant, u64t);
            let p_u32 = spv.ptr_type(StorageClass::PushConstant, u32t);
            DeclaredIface::VulkanPush48 {
                pc_var,
                p_u64,
                p_u32,
            }
        }
        Interface::GarnetTensorV1 { slots, .. } => {
            let u64t = spv.u64_ty;
            let u32t = spv.u32_ty;
            let c33 = spv.const_u32(33);
            let fields = spv.declare(Op::TypeArray, &[u64t, c33]);
            spv.decorate(fields, Decoration::ArrayStride, &[8]);
            let record = spv.declare(Op::TypeStruct, &[fields, u32t, u32t]);
            spv.decorate(record, Decoration::Block, &[]);
            for (idx, off) in [0u32, 264, 268].into_iter().enumerate() {
                spv.member_decorate(record, idx as u32, Decoration::Offset, &[off]);
                spv.member_decorate(record, idx as u32, Decoration::NonWritable, &[]);
            }
            let buffers = slots.map(|slot| {
                let (buf, _) = spv.global_var(StorageClass::StorageBuffer, record);
                spv.decorate(buf, Decoration::DescriptorSet, &[0]);
                spv.decorate(buf, Decoration::Binding, &[slot]);
                buf
            });
            let p_u64 = spv.ptr_type(StorageClass::StorageBuffer, u64t);
            let p_u32 = spv.ptr_type(StorageClass::StorageBuffer, u32t);
            let bias = bias_binding.map(|b| {
                if b.is_tensor {
                    let (buf_var, _) = spv.global_var(StorageClass::StorageBuffer, record);
                    spv.decorate(buf_var, Decoration::DescriptorSet, &[0]);
                    spv.decorate(buf_var, Decoration::Binding, &[b.slot]);
                    DeclaredBias::Tensor1D { buf_var }
                } else {
                    let rt_arr = spv.declare(Op::TypeRuntimeArray, &[acc_ty]);
                    spv.decorate(rt_arr, Decoration::ArrayStride, &[acc_bytes]);
                    let blk = spv.declare(Op::TypeStruct, &[rt_arr]);
                    spv.decorate(blk, Decoration::Block, &[]);
                    spv.member_decorate(blk, 0, Decoration::Offset, &[0]);
                    spv.member_decorate(blk, 0, Decoration::NonWritable, &[]);
                    let (buf_var, _) = spv.global_var(StorageClass::StorageBuffer, blk);
                    spv.decorate(buf_var, Decoration::DescriptorSet, &[0]);
                    spv.decorate(buf_var, Decoration::Binding, &[b.slot]);
                    let p_acc_sb = spv.ptr_type(StorageClass::StorageBuffer, acc_ty);
                    DeclaredBias::Buffer1D { buf_var, p_acc_sb }
                }
            });
            DeclaredIface::GarnetTensorV1 {
                buffers,
                p_u64,
                p_u32,
                bias,
            }
        }
    }
}

/// Emit entry-block loads decoding `DeclaredIface` into unified `LoadedArgs`.
pub fn load_args(
    spv: &mut SpvBuilder,
    decl: &DeclaredIface,
    spec: &KernelSpec,
) -> LoadedArgs {
    let eb = spec.ty.elem_bytes();
    let ab = spec.ty.acc_bytes();
    let u32t = spv.u32_ty;
    let u64t = spv.u64_ty;
    let boolt = spv.bool_ty;
    let c0_64 = spv.const_u64(0);
    let c15_64 = spv.const_u64(15);
    let eb_64 = spv.const_u64(u64::from(eb));
    let ab_64 = spv.const_u64(u64::from(ab));

    match decl {
        DeclaredIface::VulkanPush48 {
            pc_var,
            p_u64,
            p_u32,
        } => {
            let load64 = |spv: &mut SpvBuilder, member: u32| {
                let idx = spv.const_u32(member);
                let ptr = spv.result(Op::AccessChain, *p_u64, &[*pc_var, idx]);
                spv.result(Op::Load, u64t, &[ptr])
            };
            let load32 = |spv: &mut SpvBuilder, member: u32| {
                let idx = spv.const_u32(member);
                let ptr = spv.result(Op::AccessChain, *p_u32, &[*pc_var, idx]);
                spv.result(Op::Load, u32t, &[ptr])
            };
            let a_addr = load64(spv, 0);
            let b_addr = load64(spv, 1);
            let c_addr = load64(spv, 2);
            let m = load32(spv, 3);
            let n = load32(spv, 4);
            let k_raw = load32(spv, 5);
            let lda = load32(spv, 6);
            let ldb = load32(spv, 7);
            let ldc = load32(spv, 8);

            let k_eff = match spec.k {
                KDim::Dynamic => k_raw,
                KDim::Static(k_lim) => {
                    let lim = spv.const_u32(k_lim);
                    let lt = spv.result(Op::ULessThan, boolt, &[k_raw, lim]);
                    spv.result(Op::Select, u32t, &[lt, k_raw, lim])
                }
            };

            let lda_64 = spv.result(Op::UConvert, u64t, &[lda]);
            let ldb_64 = spv.result(Op::UConvert, u64t, &[ldb]);
            let ldc_64 = spv.result(Op::UConvert, u64t, &[ldc]);
            let a_s1_bytes = spv.result(Op::IMul, u64t, &[lda_64, eb_64]);
            let b_s1_bytes = spv.result(Op::IMul, u64t, &[ldb_64, eb_64]);
            let c_s1_bytes = spv.result(Op::IMul, u64t, &[ldc_64, ab_64]);

            // Check 16-byte alignment of A/B base addresses and outer strides.
            let ab_or1 = spv.result(Op::BitwiseOr, u64t, &[a_addr, b_addr]);
            let ab_or2 = spv.result(Op::BitwiseOr, u64t, &[a_s1_bytes, b_s1_bytes]);
            let ab_or = spv.result(Op::BitwiseOr, u64t, &[ab_or1, ab_or2]);
            let ab_rem = spv.result(Op::BitwiseAnd, u64t, &[ab_or, c15_64]);
            let aligned16_ab = spv.result(Op::IEqual, boolt, &[ab_rem, c0_64]);

            let c_or = spv.result(Op::BitwiseOr, u64t, &[c_addr, c_s1_bytes]);
            let c_rem = spv.result(Op::BitwiseAnd, u64t, &[c_or, c15_64]);
            let c_aligned16 = spv.result(Op::IEqual, boolt, &[c_rem, c0_64]);

            let c_true = spv.result(Op::IEqual, boolt, &[c0_64, c0_64]);

            LoadedArgs {
                a_addr,
                b_addr,
                c_addr,
                m_a: m,
                m_c: m,
                n_b: n,
                n_c: n,
                k_eff,
                a_s0_bytes: eb_64,
                a_s1_bytes,
                b_s0_bytes: eb_64,
                b_s1_bytes,
                c_s0_bytes: ab_64,
                c_s1_bytes,
                lda_elems: lda,
                ldb_elems: ldb,
                ldc_elems: ldc,
                a_valid: c_true,
                b_valid: c_true,
                c_valid: c_true,
                aligned16_ab,
                c_aligned16,
                bias: None,
            }
        }
        DeclaredIface::GarnetTensorV1 {
            buffers,
            p_u64,
            p_u32,
            bias: decl_bias,
        } => {
            let c0 = spv.const_u32(0);
            let c1 = spv.const_u32(1);
            let c2 = spv.const_u32(2);
            let c17 = spv.const_u32(17);
            let c18 = spv.const_u32(18);
            let max32_64 = spv.const_u64(u64::from(u32::MAX));

            struct RawTensor {
                addr: u32,
                ext0: u32, // u64
                ext1: u32, // u64
                s0: u32,   // u64
                s1: u32,   // u64
                valid: u32,
            }

            let raw = [0usize, 1, 2].map(|idx| {
                let buf = buffers[idx];
                let load_field = |spv: &mut SpvBuilder, field: u32| {
                    let ptr = spv.result(Op::AccessChain, *p_u64, &[buf, c0, field]);
                    spv.result(Op::Load, u64t, &[ptr])
                };
                let addr = load_field(spv, c0);
                let ext0 = load_field(spv, c1);
                let ext1 = load_field(spv, c2);
                let s0 = load_field(spv, c17);
                let s1 = load_field(spv, c18);

                let rank_ptr = spv.result(Op::AccessChain, *p_u32, &[buf, c1]);
                let size_ptr = spv.result(Op::AccessChain, *p_u32, &[buf, c2]);
                let rank = spv.result(Op::Load, u32t, &[rank_ptr]);
                let elem_sz = spv.result(Op::Load, u32t, &[size_ptr]);
                let exp_sz = spv.const_u32(if idx == 2 { ab } else { eb });
                let rank_ok = spv.result(Op::IEqual, boolt, &[rank, c2]);
                let size_ok = spv.result(Op::IEqual, boolt, &[elem_sz, exp_sz]);
                let valid = spv.result(Op::LogicalAnd, boolt, &[rank_ok, size_ok]);
                RawTensor {
                    addr,
                    ext0,
                    ext1,
                    s0,
                    s1,
                    valid,
                }
            });

            // Clamp u64 extents to u32::MAX before UConvert to u32.
            let clamp_u32 = |spv: &mut SpvBuilder, v64: u32| {
                let le = spv.result(Op::ULessThanEqual, boolt, &[v64, max32_64]);
                let clamped = spv.result(Op::Select, u64t, &[le, v64, max32_64]);
                spv.result(Op::UConvert, u32t, &[clamped])
            };

            let (k_a_64, m_a_64) = if spec.transpose.0 {
                (raw[0].ext1, raw[0].ext0)
            } else {
                (raw[0].ext0, raw[0].ext1)
            };
            let (n_b_64, k_b_64) = if spec.transpose.1 {
                (raw[1].ext1, raw[1].ext0)
            } else {
                (raw[1].ext0, raw[1].ext1)
            };
            let n_c_64 = raw[2].ext0;
            let m_c_64 = raw[2].ext1;

            let lt_k = spv.result(Op::ULessThan, boolt, &[k_a_64, k_b_64]);
            let shared_k_64 = spv.result(Op::Select, u64t, &[lt_k, k_a_64, k_b_64]);
            let clipped_k_64 = match spec.k {
                KDim::Dynamic => shared_k_64,
                KDim::Static(k_lim) => {
                    let lim64 = spv.const_u64(u64::from(k_lim));
                    let lt = spv.result(Op::ULessThan, boolt, &[shared_k_64, lim64]);
                    spv.result(Op::Select, u64t, &[lt, shared_k_64, lim64])
                }
            };

            let m_a = clamp_u32(spv, m_a_64);
            let m_c = clamp_u32(spv, m_c_64);
            let n_b = clamp_u32(spv, n_b_64);
            let n_c = clamp_u32(spv, n_c_64);
            let k_eff = clamp_u32(spv, clipped_k_64);

            // Fast-path element strides: byte_stride1 / elem_bytes.
            let eb_shift = spv.const_u64(u64::from(eb.trailing_zeros()));
            let ab_shift = spv.const_u64(u64::from(ab.trailing_zeros()));
            let lda_64 = spv.result(Op::ShiftRightLogical, u64t, &[raw[0].s1, eb_shift]);
            let ldb_64 = spv.result(Op::ShiftRightLogical, u64t, &[raw[1].s1, eb_shift]);
            let ldc_64 = spv.result(Op::ShiftRightLogical, u64t, &[raw[2].s1, ab_shift]);
            let lda_elems = spv.result(Op::UConvert, u32t, &[lda_64]);
            let ldb_elems = spv.result(Op::UConvert, u32t, &[ldb_64]);
            let ldc_elems = spv.result(Op::UConvert, u32t, &[ldc_64]);

            // Fast path requires: valid descriptors, unit dim0 stride, 16B aligned base & dim1 stride,
            // and stride fitting in u32 elements.
            let a_s0_ok = spv.result(Op::IEqual, boolt, &[raw[0].s0, eb_64]);
            let b_s0_ok = spv.result(Op::IEqual, boolt, &[raw[1].s0, eb_64]);
            let c_s0_ok = spv.result(Op::IEqual, boolt, &[raw[2].s0, ab_64]);
            let a_ld_ok = spv.result(Op::ULessThanEqual, boolt, &[lda_64, max32_64]);
            let b_ld_ok = spv.result(Op::ULessThanEqual, boolt, &[ldb_64, max32_64]);
            let c_ld_ok = spv.result(Op::ULessThanEqual, boolt, &[ldc_64, max32_64]);

            let ab_or1 = spv.result(Op::BitwiseOr, u64t, &[raw[0].addr, raw[1].addr]);
            let ab_or2 = spv.result(Op::BitwiseOr, u64t, &[raw[0].s1, raw[1].s1]);
            let ab_or = spv.result(Op::BitwiseOr, u64t, &[ab_or1, ab_or2]);
            let ab_rem = spv.result(Op::BitwiseAnd, u64t, &[ab_or, c15_64]);
            let ab_al = spv.result(Op::IEqual, boolt, &[ab_rem, c0_64]);

            let v_ab = spv.result(Op::LogicalAnd, boolt, &[raw[0].valid, raw[1].valid]);
            let s0_ab = spv.result(Op::LogicalAnd, boolt, &[a_s0_ok, b_s0_ok]);
            let ld_ab = spv.result(Op::LogicalAnd, boolt, &[a_ld_ok, b_ld_ok]);
            let t1 = spv.result(Op::LogicalAnd, boolt, &[v_ab, s0_ab]);
            let t2 = spv.result(Op::LogicalAnd, boolt, &[ld_ab, ab_al]);
            let aligned16_ab = spv.result(Op::LogicalAnd, boolt, &[t1, t2]);

            let c_or = spv.result(Op::BitwiseOr, u64t, &[raw[2].addr, raw[2].s1]);
            let c_rem = spv.result(Op::BitwiseAnd, u64t, &[c_or, c15_64]);
            let c_al = spv.result(Op::IEqual, boolt, &[c_rem, c0_64]);
            let ct1 = spv.result(Op::LogicalAnd, boolt, &[raw[2].valid, c_s0_ok]);
            let ct2 = spv.result(Op::LogicalAnd, boolt, &[c_ld_ok, c_al]);
            let c_aligned16 = spv.result(Op::LogicalAnd, boolt, &[ct1, ct2]);

            let loaded_bias = decl_bias.map(|db| match db {
                DeclaredBias::Tensor1D { buf_var } => {
                    let load_field = |spv: &mut SpvBuilder, field: u32| {
                        let ptr = spv.result(Op::AccessChain, *p_u64, &[buf_var, c0, field]);
                        spv.result(Op::Load, u64t, &[ptr])
                    };
                    let addr = load_field(spv, c0);
                    let ext0 = load_field(spv, c1);
                    let s0 = load_field(spv, c17);
                    let rank_ptr = spv.result(Op::AccessChain, *p_u32, &[buf_var, c1]);
                    let size_ptr = spv.result(Op::AccessChain, *p_u32, &[buf_var, c2]);
                    let rank = spv.result(Op::Load, u32t, &[rank_ptr]);
                    let elem_sz = spv.result(Op::Load, u32t, &[size_ptr]);
                    let exp_sz = spv.const_u32(ab);
                    let rank_ok = spv.result(Op::IEqual, boolt, &[rank, c1]);
                    let size_ok = spv.result(Op::IEqual, boolt, &[elem_sz, exp_sz]);
                    let addr_nz = spv.result(Op::ULessThan, boolt, &[c0_64, addr]);
                    let rs_ok = spv.result(Op::LogicalAnd, boolt, &[rank_ok, size_ok]);
                    let valid = spv.result(Op::LogicalAnd, boolt, &[rs_ok, addr_nz]);
                    let s0_ok = spv.result(Op::IEqual, boolt, &[s0, ab_64]);
                    let rem = spv.result(Op::BitwiseAnd, u64t, &[addr, c15_64]);
                    let al = spv.result(Op::IEqual, boolt, &[rem, c0_64]);
                    let t1 = spv.result(Op::LogicalAnd, boolt, &[valid, s0_ok]);
                    let aligned16 = spv.result(Op::LogicalAnd, boolt, &[t1, al]);
                    let len = clamp_u32(spv, ext0);
                    LoadedBias::Tensor1D {
                        addr,
                        len,
                        s0_bytes: s0,
                        valid,
                        aligned16,
                    }
                }
                DeclaredBias::Buffer1D { buf_var, p_acc_sb } => {
                    LoadedBias::Buffer1D { buf_var, p_acc_sb }
                }
            });

            LoadedArgs {
                a_addr: raw[0].addr,
                b_addr: raw[1].addr,
                c_addr: raw[2].addr,
                m_a,
                m_c,
                n_b,
                n_c,
                k_eff,
                a_s0_bytes: raw[0].s0,
                a_s1_bytes: raw[0].s1,
                b_s0_bytes: raw[1].s0,
                b_s1_bytes: raw[1].s1,
                c_s0_bytes: raw[2].s0,
                c_s1_bytes: raw[2].s1,
                lda_elems,
                ldb_elems,
                ldc_elems,
                a_valid: raw[0].valid,
                b_valid: raw[1].valid,
                c_valid: raw[2].valid,
                aligned16_ab,
                c_aligned16,
                bias: loaded_bias,
            }
        }
    }
}

/// Build `meta_v3` JSON metadata matching GarnetMetal's `_tensorMatrix` consumer ABI.
pub fn build_meta_v3(spec: &KernelSpec) -> Value {
    let local_size = spec.tile.local_size();
    let bk = spec.tile.bk(spec.ty.elem_bytes());
    let lds = spec.tile.lds_bytes();
    let tm_tag = spec.ty.tensor_matrix_tag().unwrap_or("custom");
    let split_barrier = spec.use_split_barrier && spec.tile.tier != crate::tile::Tier::A;
    let wmma = json!({
        "version": WMMA_VERSION,
        "tier": spec.tile.tier.as_str(),
        "tile": [spec.tile.bm, spec.tile.bn, bk],
        "lds": lds,
        "split_barrier": split_barrier,
    });
    match &spec.iface {
        Interface::GarnetTensorV1 { entry, slots } => {
            let mut bindings: Vec<Value> = slots
                .iter()
                .enumerate()
                .map(|(index, &slot)| {
                    json!({
                        "kind": "StorageBuffer",
                        "binding": slot,
                        "metal_index": slot,
                        "param_index": index,
                        "descriptor": { "set": 0, "binding": slot, "count": 1 },
                        "address_space": 1,
                        "declared_size": 272,
                        "type_name": "garnet_tensor_descriptor_v1",
                        "access": if index == 2 { "ReadWrite" } else { "ReadOnly" },
                        "extent": "Unbounded",
                    })
                })
                .collect();
            if let Some(bias) = spec.bias_binding() {
                bindings.push(json!({
                    "kind": "StorageBuffer",
                    "binding": bias.slot,
                    "metal_index": bias.slot,
                    "param_index": 3,
                    "descriptor": { "set": 0, "binding": bias.slot, "count": 1 },
                    "address_space": 1,
                    "declared_size": if bias.is_tensor { 272 } else { spec.ty.acc_bytes() },
                    "type_name": if bias.is_tensor {
                        "garnet_tensor_descriptor_v1"
                    } else {
                        "garnet_bias_buffer_v1"
                    },
                    "access": "ReadOnly",
                    "extent": "Unbounded",
                }));
            }
            json!({
                "trimmed_from_reflection_version": 66,
                "stage": "Kernel",
                "entry_point": entry,
                "bindings": bindings,
                "local_size": local_size,
                "kernel_dispatch": "Workgroups",
                "tensor_matrix": tm_tag,
                "wmma": wmma,
            })
        }
        Interface::VulkanPush48 => {
            json!({
                "stage": "Kernel",
                "entry_point": "main",
                "push_constant_bytes": VULKAN_PUSH48_BYTES,
                "local_size": local_size,
                "kernel_dispatch": "Workgroups",
                "tensor_matrix": tm_tag,
                "wmma": wmma,
            })
        }
    }
}
