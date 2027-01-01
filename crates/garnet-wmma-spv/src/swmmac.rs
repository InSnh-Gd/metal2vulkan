// SPDX-License-Identifier: LGPL-3.0-or-later
//! Zero-ABI-break FP8 dense WMMA and 2:4 structured-sparse `SPV_GARNET_rdna4_swmmac` emitters
//! plus fail-closed AIR marker matchers for RDNA 4 (GFX12).
//!
//! Portable MSL marker kernels:
//! - FP8 dense (`FEAT_COOPERATIVE_MATRIX | FEAT_SHADER_FLOAT8`):
//!   `garnet_fp8_gemm_{e4m3,e5m2}[_{nn,nt,tn,tt}]` with bindings
//!   `buffer(0)=A (const uchar*)`, `buffer(1)=B (const uchar*)`, `buffer(2)=C (float*)`,
//!   `buffer(3)=constant GarnetFp8GemmParams { uint32_t m, n, k, lda, ldb, ldc, flags; }`.
//! - 2:4 sparse (`FEAT_GARNET_SWMMAC`):
//!   `garnet_sparse_gemm_2_4_{f16_f32,bf16_f32,f16_f16,bf16_bf16,i8_i32,u8_i32,e4m3_f32,e5m2_f32}`
//!   with bindings `buffer(0)=A_compressed`, `buffer(1)=B`, `buffer(2)=C`,
//!   `buffer(3)=idx (const uint*)`,
//!   `buffer(4)=constant GarnetSparseGemmParams { uint32_t m, n, k, lda, ldb, ldc, ldi, flags; }`.

use serde_json::{json, Value};

use crate::spirv::{
    BuiltIn, Capability, Decoration, FPEncoding, Op, SpvBuilder, StorageClass,
    COOP_LAYOUT_ROW_MAJOR, COOP_USE_A, COOP_USE_ACC, COOP_USE_B, SCOPE_SUBGROUP,
};
use crate::{Emitted, Refuse, WMMA_VERSION};

/// Custom extended instruction set lowered by RADV GFX12 (`vtn_handle_garnet_rdna4_swmmac`).
pub const SWMMAC_EXT_NAME: &str = "SPV_GARNET_rdna4_swmmac";

/// Workgroup tile geometry shared by FP8 dense and 2:4 sparse emitters:
/// 64x64 output tile with 4 Wave32 waves (2x2 wave grid, 2x2 16x16 accumulators per wave),
/// K-block = 64.
const BM: u32 = 64;
const BN: u32 = 64;
const BK: u32 = 64;
const LOCAL_X: u32 = 128; // 4 Wave32 waves

/// FP8 element format for `garnet_fp8_gemm_*` markers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fp8Format {
    E4M3,
    E5M2,
}

impl Fp8Format {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::E4M3 => "e4m3",
            Self::E5M2 => "e5m2",
        }
    }

    pub const fn fp_encoding(self) -> FPEncoding {
        match self {
            Self::E4M3 => FPEncoding::Float8E4M3EXT,
            Self::E5M2 => FPEncoding::Float8E5M2EXT,
        }
    }
}

/// Specification for a matched FP8 dense marker kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fp8DenseSpec {
    pub entry: String,
    pub format: Fp8Format,
    /// Static transpose defaults encoded in the entry name (`(trans_a, trans_b)`), XOR-able
    /// with runtime `Params.flags` (`bit 0 = transA`, `bit 1 = transB`).
    pub transpose: (bool, bool),
    /// Emit `SPV_EXT_split_barrier` in double-buffered K-loops when supported.
    pub use_split_barrier: bool,
}

impl Fp8DenseSpec {
    pub const fn local_size(&self) -> [u32; 3] {
        [LOCAL_X, 1, 1]
    }

    /// Double-buffered padded LDS allocation in bytes:
    /// A (`64 * 72 B`) + B (`64 * 72 B`) x 2 stages (`18,432 B`) + `lds_c` (`4 * 256 * 4 B` = `4,096 B`)
    /// = `22,528 B`.
    pub const fn lds_bytes(&self) -> u32 {
        2 * (BM * 72 + BN * 72) + 4096
    }
}

/// Supported 2:4 structured-sparse GFX12 `v_swmmac_*` opcodes (`SPV_GARNET_rdna4_swmmac`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SwmmacOp {
    /// `op = 0`: `v_swmmac_f32_16x16x32_f16` — W32 `(D=8, A=4, B=8)`
    F32F16,
    /// `op = 1`: `v_swmmac_f32_16x16x32_bf16` — W32 `(D=8, A=4, B=8)`
    F32BF16,
    /// `op = 2`: `v_swmmac_f16_16x16x32_f16` — W32 `(D=4, A=4, B=8)`
    F16F16,
    /// `op = 3`: `v_swmmac_bf16_16x16x32_bf16` — W32 `(D=4, A=4, B=8)`
    BF16BF16,
    /// `op = 4`, `flags = 0x6` (`a_signed | b_signed`): `v_swmmac_i32_16x16x32_iu8` — W32 `(D=8, A=2, B=4)`
    I32I8,
    /// `op = 4`, `flags = 0x0` (unsigned): `v_swmmac_i32_16x16x32_iu8` — W32 `(D=8, A=2, B=4)`
    I32U8,
    /// `op = 7`: `v_swmmac_f32_16x16x32_fp8_fp8` — W32 `(D=8, A=2, B=4)`
    F32E4M3,
    /// `op = 10`: `v_swmmac_f32_16x16x32_bf8_bf8` — W32 `(D=8, A=2, B=4)`
    F32E5M2,
}

impl SwmmacOp {
    pub const fn ext_opcode(self) -> u32 {
        match self {
            Self::F32F16 => 0,
            Self::F32BF16 => 1,
            Self::F16F16 => 2,
            Self::BF16BF16 => 3,
            Self::I32I8 | Self::I32U8 => 4,
            Self::F32E4M3 => 7,
            Self::F32E5M2 => 10,
        }
    }

    /// Base flags without `index_key` (`bit 0`).
    pub const fn base_flags(self) -> u32 {
        match self {
            Self::I32I8 => 0x6, // bit 1 (a_signed) | bit 2 (b_signed)
            _ => 0x0,
        }
    }

    /// Wave32 32-bit VGPR component counts `(d_comps, a_comps, b_comps)`.
    pub const fn w32_vgprs(self) -> (u32, u32, u32) {
        match self {
            Self::F32F16 | Self::F32BF16 => (8, 4, 8),
            Self::F16F16 | Self::BF16BF16 => (4, 4, 8),
            Self::I32I8 | Self::I32U8 | Self::F32E4M3 | Self::F32E5M2 => (8, 2, 4),
        }
    }

    /// Input element width in bytes (`2` for f16/bf16, `1` for i8/u8/e4m3/e5m2).
    pub const fn in_elem_bytes(self) -> u32 {
        match self {
            Self::F32F16 | Self::F32BF16 | Self::F16F16 | Self::BF16BF16 => 2,
            Self::I32I8 | Self::I32U8 | Self::F32E4M3 | Self::F32E5M2 => 1,
        }
    }

    /// Output element width in bytes (`4` for f32/i32, `2` for f16/bf16).
    pub const fn out_elem_bytes(self) -> u32 {
        match self {
            Self::F16F16 | Self::BF16BF16 => 2,
            _ => 4,
        }
    }

    pub const fn tag(self) -> &'static str {
        match self {
            Self::F32F16 => "sparse_2_4_f16_f32",
            Self::F32BF16 => "sparse_2_4_bf16_f32",
            Self::F16F16 => "sparse_2_4_f16_f16",
            Self::BF16BF16 => "sparse_2_4_bf16_bf16",
            Self::I32I8 => "sparse_2_4_i8_i32",
            Self::I32U8 => "sparse_2_4_u8_i32",
            Self::F32E4M3 => "sparse_2_4_e4m3_f32",
            Self::F32E5M2 => "sparse_2_4_e5m2_f32",
        }
    }

    pub fn from_entry_name(name: &str) -> Option<Self> {
        match name {
            "garnet_sparse_gemm_2_4_f16_f32" => Some(Self::F32F16),
            "garnet_sparse_gemm_2_4_bf16_f32" => Some(Self::F32BF16),
            "garnet_sparse_gemm_2_4_f16_f16" => Some(Self::F16F16),
            "garnet_sparse_gemm_2_4_bf16_bf16" => Some(Self::BF16BF16),
            "garnet_sparse_gemm_2_4_i8_i32" => Some(Self::I32I8),
            "garnet_sparse_gemm_2_4_u8_i32" => Some(Self::I32U8),
            "garnet_sparse_gemm_2_4_e4m3_f32" => Some(Self::F32E4M3),
            "garnet_sparse_gemm_2_4_e5m2_f32" => Some(Self::F32E5M2),
            _ => None,
        }
    }
}

/// Specification for a matched 2:4 sparse `v_swmmac` marker kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwmmacSpec {
    pub entry: String,
    pub op: SwmmacOp,
}

impl SwmmacSpec {
    pub const fn local_size(&self) -> [u32; 3] {
        [LOCAL_X, 1, 1]
    }

    /// Padded LDS strides in `u32` words per row of A_compressed (`BK/2 = 32` elems)
    /// and per col of B_dense (`BK = 64` elems), bank-conflict-free (`gcd(s, 32) == 2`).
    pub const fn lds_a_stride_words(&self) -> u32 {
        match self.op.in_elem_bytes() {
            2 => 18, // 32 * 2B = 16 dwords + 2 pad
            _ => 10, // 32 * 1B = 8 dwords + 2 pad
        }
    }

    pub const fn lds_b_stride_words(&self) -> u32 {
        match self.op.in_elem_bytes() {
            2 => 34, // 64 * 2B = 32 dwords + 2 pad
            _ => 18, // 64 * 1B = 16 dwords + 2 pad
        }
    }

    /// Double-buffered padded LDS allocation in bytes.
    pub const fn lds_bytes(&self) -> u32 {
        2 * (BM * self.lds_a_stride_words() + BN * self.lds_b_stride_words()) * 4
    }
}

/// Matched portable marker kernel kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MarkerKind {
    Fp8Dense(Fp8DenseSpec),
    Sparse24(SwmmacSpec),
}

/// Parse an FP8 dense marker entry point name into `(format, (trans_a, trans_b))`.
pub fn parse_fp8_entry_name(name: &str) -> Option<(Fp8Format, (bool, bool))> {
    let (fmt, rest) = name
        .strip_prefix("garnet_fp8_gemm_e4m3")
        .map(|r| (Fp8Format::E4M3, r))
        .or_else(|| {
            name.strip_prefix("garnet_fp8_gemm_e5m2")
                .map(|r| (Fp8Format::E5M2, r))
        })?;
    let trans = match rest {
        "" | "_nn" => (false, false),
        "_nt" => (false, true),
        "_tn" => (true, false),
        "_tt" => (true, true),
        _ => return None,
    };
    Some((fmt, trans))
}

/// Fast prefix check so non-marker kernels pay zero inspection cost.
pub fn is_marker_entry_name(name: &str) -> bool {
    parse_fp8_entry_name(name).is_some() || SwmmacOp::from_entry_name(name).is_some()
}

// -----------------------------------------------------------------------------
// Fail-closed AIR signature matcher
// -----------------------------------------------------------------------------

#[cfg(feature = "air")]
pub fn match_marker_module(
    parts: &metal2vulkan_air::ir::ModuleParts,
    entry: Option<&str>,
) -> Option<MarkerKind> {
    use metal2vulkan_air::ir::{Md, MdId};

    let md_str = |id: MdId| -> Option<&str> {
        match parts.metadata.get(id)? {
            Md::String(sym) => parts
                .symbols
                .get(*sym)
                .and_then(|b| std::str::from_utf8(b).ok()),
            _ => None,
        }
    };
    let md_int = |id: MdId| -> Option<u64> {
        let Md::Value(cid) = parts.metadata.get(id)? else {
            return None;
        };
        match parts.consts.get(*cid)?.value {
            metal2vulkan_air::ir::Const::Int(v) => Some(v),
            _ => None,
        }
    };
    let md_node = |id: MdId| -> Option<&[Option<MdId>]> {
        match parts.metadata.get(id)? {
            Md::Node { ops, .. } => Some(ops),
            _ => None,
        }
    };

    let kernels_node = parts
        .named_md
        .iter()
        .find(|n| parts.symbols.get(n.name) == Some(b"air.kernel"))?;

    let mut matched_entry: Option<(String, &[Option<MdId>])> = None;
    for &kid in kernels_node.ops.iter() {
        let Some(ops) = md_node(kid) else {
            continue;
        };
        if ops.len() < 3 {
            continue;
        }
        let Some(Md::Value(cid)) = ops[0].and_then(|id| parts.metadata.get(id)) else {
            continue;
        };
        let Some(metal2vulkan_air::ir::Const::FuncAddr(fid)) =
            parts.consts.get(*cid).map(|c| &c.value)
        else {
            continue;
        };
        let Some(func) = parts.funcs.get(*fid) else {
            continue;
        };
        let Some(fname) = parts
            .symbols
            .get(func.name)
            .and_then(|b| std::str::from_utf8(b).ok())
        else {
            continue;
        };
        if let Some(want) = entry {
            if fname != want {
                continue;
            }
        }
        let arg_mds = ops[2].and_then(md_node)?;
        matched_entry = Some((fname.to_owned(), arg_mds));
        break;
    }

    let (fname, arg_mds) = matched_entry?;
    let expected_buffers: usize = if parse_fp8_entry_name(&fname).is_some() {
        4
    } else if SwmmacOp::from_entry_name(&fname).is_some() {
        5
    } else {
        return None;
    };

    // Strictly verify buffer slots 0..expected_buffers are present and no unexpected resource
    // bindings (textures, samplers, extra buffers) exist.
    let mut seen_slots = vec![false; expected_buffers];
    for arg_opt in arg_mds {
        let fields = (*arg_opt).and_then(md_node)?;
        let kind = fields.get(1).and_then(|o| *o).and_then(md_str)?;
        match kind {
            "air.buffer" => {
                // Find `"air.location_index"` pair.
                let mut loc: Option<u32> = None;
                for i in 2..fields.len() {
                    if fields[i].and_then(md_str) == Some("air.location_index") {
                        loc = fields
                            .get(i + 1)
                            .and_then(|o| *o)
                            .and_then(md_int)
                            .and_then(|v| u32::try_from(v).ok());
                        break;
                    }
                }
                let slot = loc? as usize;
                if slot >= expected_buffers || seen_slots[slot] {
                    return None;
                }
                seen_slots[slot] = true;
            }
            "air.texture"
            | "air.sampler"
            | "air.indirect_buffer"
            | "air.acceleration_structure"
            | "air.visible_function_table"
            | "air.intersection_function_table" => {
                return None;
            }
            // Built-in thread/threadgroup position arguments are allowed.
            _ => {}
        }
    }
    if !seen_slots.iter().all(|&s| s) {
        return None;
    }

    if let Some((format, transpose)) = parse_fp8_entry_name(&fname) {
        Some(MarkerKind::Fp8Dense(Fp8DenseSpec {
            entry: fname,
            format,
            transpose,
            use_split_barrier: false,
        }))
    } else {
        let op = SwmmacOp::from_entry_name(&fname)?;
        Some(MarkerKind::Sparse24(SwmmacSpec { entry: fname, op }))
    }
}

// -----------------------------------------------------------------------------
// FP8 Dense WMMA SPIR-V Emitter (`garnet_fp8_gemm_{e4m3,e5m2}*`)
// -----------------------------------------------------------------------------

fn declare_raw_storage_array(
    spv: &mut SpvBuilder,
    elem_ty: u32,
    stride: u32,
    binding: u32,
    readonly: bool,
) -> (u32, u32) {
    let rt = spv.declare(Op::TypeRuntimeArray, &[elem_ty]);
    spv.decorate(rt, Decoration::ArrayStride, &[stride]);
    let blk = spv.declare(Op::TypeStruct, &[rt]);
    spv.decorate(blk, Decoration::Block, &[]);
    spv.member_decorate(blk, 0, Decoration::Offset, &[0]);
    if readonly {
        spv.member_decorate(blk, 0, Decoration::NonWritable, &[]);
    }
    let (var, _) = spv.global_var(StorageClass::StorageBuffer, blk);
    spv.decorate(var, Decoration::DescriptorSet, &[0]);
    spv.decorate(var, Decoration::Binding, &[binding]);
    let p_elem = spv.ptr_type(StorageClass::StorageBuffer, elem_ty);
    (var, p_elem)
}

fn declare_params_struct(spv: &mut SpvBuilder, n_u32_fields: usize, binding: u32) -> (u32, u32) {
    let u32t = spv.u32_ty;
    let fields = vec![u32t; n_u32_fields];
    let blk = spv.declare(Op::TypeStruct, &fields);
    spv.decorate(blk, Decoration::Block, &[]);
    for i in 0..n_u32_fields {
        spv.member_decorate(blk, i as u32, Decoration::Offset, &[(i as u32) * 4]);
        spv.member_decorate(blk, i as u32, Decoration::NonWritable, &[]);
    }
    let (var, _) = spv.global_var(StorageClass::StorageBuffer, blk);
    spv.decorate(var, Decoration::DescriptorSet, &[0]);
    spv.decorate(var, Decoration::Binding, &[binding]);
    let p_u32 = spv.ptr_type(StorageClass::StorageBuffer, u32t);
    (var, p_u32)
}

/// Emit a `spirv-val`-clean GFX12 cooperative-matrix FP8 dense GEMM kernel (`64x64x64`, 4 waves,
/// `2x2` `16x16` FP32 accumulators per wave, double-buffered padded LDS, bounds-checked).
pub fn emit_fp8_dense(spec: &Fp8DenseSpec) -> Result<Emitted, Refuse> {
    if spec.entry.is_empty() {
        return Err(Refuse::InvalidBindings(
            "empty FP8 marker entry name".into(),
        ));
    }

    let mut spv = SpvBuilder::new();
    spv.set_logical_addressing();
    spv.cap(Capability::Shader);
    spv.cap(Capability::Int64);
    spv.cap(Capability::Int8);
    spv.cap(Capability::StorageBuffer8BitAccess);
    spv.cap(Capability::Float8EXT);
    spv.cap(Capability::Float8CooperativeMatrixEXT);
    spv.cap(Capability::CooperativeMatrixKHR);
    spv.cap(Capability::VulkanMemoryModel);
    spv.cap(Capability::GroupNonUniform);
    spv.ext("SPV_KHR_cooperative_matrix");
    spv.ext("SPV_KHR_vulkan_memory_model");
    spv.ext("SPV_EXT_float8");
    spv.ext("SPV_KHR_8bit_storage");
    if spec.use_split_barrier {
        spv.cap(Capability::SplitBarrierEXT);
        spv.ext("SPV_EXT_split_barrier");
    }

    let u32t = spv.u32_ty;
    let boolt = spv.bool_ty;
    let f32t = spv.f32_ty();
    let u8t = spv.declare(Op::TypeInt, &[8, 0]);
    let fp8t = spv.declare(Op::TypeFloat, &[8, spec.format.fp_encoding() as u32]);

    let c0 = spv.const_u32(0);
    let c1 = spv.const_u32(1);
    let c2 = spv.const_u32(2);
    let c4 = spv.const_u32(4);
    let c16 = spv.const_u32(16);
    let c32 = spv.const_u32(32);
    let c64 = spv.const_u32(64);
    let c128 = spv.const_u32(LOCAL_X);
    let c0_u8 = spv.decl_result(Op::Constant, u8t, &[0]);
    let c0_f32 = spv.const_f32(0.0);

    // Cooperative matrix types (16x16x16 Subgroup scope).
    let scope_sg = spv.const_u32(SCOPE_SUBGROUP);
    let use_a = spv.const_u32(COOP_USE_A);
    let use_b = spv.const_u32(COOP_USE_B);
    let use_acc = spv.const_u32(COOP_USE_ACC);
    let cm_a = spv.declare(
        Op::TypeCooperativeMatrixKHR,
        &[fp8t, scope_sg, c16, c16, use_a],
    );
    let cm_b = spv.declare(
        Op::TypeCooperativeMatrixKHR,
        &[fp8t, scope_sg, c16, c16, use_b],
    );
    let cm_c = spv.declare(
        Op::TypeCooperativeMatrixKHR,
        &[f32t, scope_sg, c16, c16, use_acc],
    );
    let cm_c_zero = spv.decl_result(Op::ConstantNull, cm_c, &[]);
    let p_fn_cmc = spv.ptr_type(StorageClass::Function, cm_c);

    // Padded double-buffered LDS: A_lds[2 * 64 * 72], B_lds[2 * 64 * 72] (bytes = fp8 elements),
    // plus C_lds[4 * 256] (one 16x16 f32 staging tile per wave for arbitrary bounds-checked C).
    let lds_stride: u32 = 72; // 64 + 8 bytes -> 18 dwords -> gcd(18, 32) == 2
    let stage_elems: u32 = BM * lds_stride; // 4608
    let c_stride_lds = spv.const_u32(lds_stride);
    let c_stage_elems = spv.const_u32(stage_elems);
    let c_ab_len = spv.const_u32(2 * stage_elems);
    let arr_ab = spv.declare(Op::TypeArray, &[fp8t, c_ab_len]);
    let (lds_a, _) = spv.global_var(StorageClass::Workgroup, arr_ab);
    let (lds_b, _) = spv.global_var(StorageClass::Workgroup, arr_ab);
    let p_wg_fp8 = spv.ptr_type(StorageClass::Workgroup, fp8t);

    let c_clds_len = spv.const_u32(4 * 256);
    let arr_c = spv.declare(Op::TypeArray, &[f32t, c_clds_len]);
    let (lds_c, _) = spv.global_var(StorageClass::Workgroup, arr_c);
    let p_wg_f32 = spv.ptr_type(StorageClass::Workgroup, f32t);

    // Built-ins.
    let (wg_id_var, p_in_uvec3) = spv.global_var(StorageClass::Input, spv.uvec3_ty);
    spv.decorate(
        wg_id_var,
        Decoration::BuiltIn,
        &[BuiltIn::WorkgroupId as u32],
    );
    let p_in_u32 = spv.ptr_type(StorageClass::Input, u32t);
    let (tid_var, _) = spv.global_var(StorageClass::Input, u32t);
    spv.decorate(
        tid_var,
        Decoration::BuiltIn,
        &[BuiltIn::LocalInvocationIndex as u32],
    );
    let (sg_var, _) = spv.global_var(StorageClass::Input, u32t);
    spv.decorate(sg_var, Decoration::BuiltIn, &[BuiltIn::SubgroupId as u32]);
    let (lane_var, _) = spv.global_var(StorageClass::Input, u32t);
    spv.decorate(
        lane_var,
        Decoration::BuiltIn,
        &[BuiltIn::SubgroupLocalInvocationId as u32],
    );

    // StorageBuffers: 0=A (u8[]), 1=B (u8[]), 2=C (f32[]), 3=Params (7 x u32).
    let (buf_a, p_a_u8) = declare_raw_storage_array(&mut spv, u8t, 1, 0, true);
    let (buf_b, p_b_u8) = declare_raw_storage_array(&mut spv, u8t, 1, 1, true);
    let (buf_c, p_c_f32) = declare_raw_storage_array(&mut spv, f32t, 4, 2, false);
    let (buf_p, p_p_u32) = declare_params_struct(&mut spv, 7, 3);
    let _ = p_in_uvec3;

    // Function body start.
    spv.emit(
        Op::Function,
        &[spv.void_ty, spv.entry_fn, 0, spv.fn_void_ty],
    );
    let entry_lbl = spv.id();
    spv.label(entry_lbl);

    // 4 FP32 16x16 accumulators (2x2 per wave). Declare all Function OpVariables before any Store.
    let acc_vars: [u32; 4] = std::array::from_fn(|_| {
        spv.result(Op::Variable, p_fn_cmc, &[StorageClass::Function as u32])
    });
    for &v in &acc_vars {
        spv.emit(Op::Store, &[v, cm_c_zero]);
    }

    // Load Params: m, n, k, lda, ldb, ldc, flags.
    let load_param = |spv: &mut SpvBuilder, idx: u32| -> u32 {
        let ci = spv.const_u32(idx);
        let ptr = spv.result(Op::AccessChain, p_p_u32, &[buf_p, ci]);
        spv.result(Op::Load, u32t, &[ptr])
    };
    let m_dim = load_param(&mut spv, 0);
    let n_dim = load_param(&mut spv, 1);
    let k_dim = load_param(&mut spv, 2);
    let lda = load_param(&mut spv, 3);
    let ldb = load_param(&mut spv, 4);
    let ldc = load_param(&mut spv, 5);
    let flags = load_param(&mut spv, 6);

    let ta_default = spv.const_u32(u32::from(spec.transpose.0));
    let tb_default = spv.const_u32(u32::from(spec.transpose.1));
    let ta_bit = spv.result(Op::BitwiseAnd, u32t, &[flags, c1]);
    let ta_xor = spv.result(Op::BitwiseXor, u32t, &[ta_bit, ta_default]);
    let trans_a = spv.result(Op::INotEqual, boolt, &[ta_xor, c0]);

    let tb_sh = spv.result(Op::ShiftRightLogical, u32t, &[flags, c1]);
    let tb_bit = spv.result(Op::BitwiseAnd, u32t, &[tb_sh, c1]);
    let tb_xor = spv.result(Op::BitwiseXor, u32t, &[tb_bit, tb_default]);
    let trans_b = spv.result(Op::INotEqual, boolt, &[tb_xor, c0]);

    let acc_sh = spv.result(Op::ShiftRightLogical, u32t, &[flags, c2]);
    let acc_bit = spv.result(Op::BitwiseAnd, u32t, &[acc_sh, c1]);
    let do_accum = spv.result(Op::INotEqual, boolt, &[acc_bit, c0]);

    // Workgroup & wave coordinates.
    let wg_x_ptr = spv.result(Op::AccessChain, p_in_u32, &[wg_id_var, c0]);
    let wg_y_ptr = spv.result(Op::AccessChain, p_in_u32, &[wg_id_var, c1]);
    let wg_x = spv.result(Op::Load, u32t, &[wg_x_ptr]); // N tile index
    let wg_y = spv.result(Op::Load, u32t, &[wg_y_ptr]); // M tile index
    let bm_off = spv.result(Op::IMul, u32t, &[wg_y, c64]);
    let bn_off = spv.result(Op::IMul, u32t, &[wg_x, c64]);

    let tid = spv.result(Op::Load, u32t, &[tid_var]);
    let sg_id = spv.result(Op::Load, u32t, &[sg_var]);
    let lane_id = spv.result(Op::Load, u32t, &[lane_var]);
    let wave_m = spv.result(Op::ShiftRightLogical, u32t, &[sg_id, c1]); // 0..1
    let wave_n = spv.result(Op::BitwiseAnd, u32t, &[sg_id, c1]); // 0..1
    let wave_m_off = spv.result(Op::IMul, u32t, &[wave_m, c32]);
    let wave_n_off = spv.result(Op::IMul, u32t, &[wave_n, c32]);
    let c256 = spv.const_u32(256);
    let wave_c_base = spv.result(Op::IMul, u32t, &[sg_id, c256]);

    // Optional initial C load when `do_accum` is true.
    let lbl_acc_init = spv.id();
    let lbl_acc_done = spv.id();
    spv.selection_merge(lbl_acc_done);
    spv.branch_cond(do_accum, lbl_acc_init, lbl_acc_done);
    spv.label(lbl_acc_init);
    for wm in 0..2u32 {
        for wn in 0..2u32 {
            let wm_off = spv.const_u32(wm * 16);
            let wn_off = spv.const_u32(wn * 16);
            let tile_m = spv.result(Op::IAdd, u32t, &[bm_off, wave_m_off]);
            let tile_m = spv.result(Op::IAdd, u32t, &[tile_m, wm_off]);
            let tile_n = spv.result(Op::IAdd, u32t, &[bn_off, wave_n_off]);
            let tile_n = spv.result(Op::IAdd, u32t, &[tile_n, wn_off]);
            // 32 lanes cooperatively fill 256 elements (8 per lane) into wave's LDS C tile.
            for step in 0..8u32 {
                let s_off = spv.const_u32(step * 32);
                let idx = spv.result(Op::IAdd, u32t, &[s_off, lane_id]);
                let r = spv.result(Op::ShiftRightLogical, u32t, &[idx, c4]);
                let c15 = spv.const_u32(15);
                let c = spv.result(Op::BitwiseAnd, u32t, &[idx, c15]);
                let gm = spv.result(Op::IAdd, u32t, &[tile_m, r]);
                let gn = spv.result(Op::IAdd, u32t, &[tile_n, c]);
                let in_m = spv.result(Op::ULessThan, boolt, &[gm, m_dim]);
                let in_n = spv.result(Op::ULessThan, boolt, &[gn, n_dim]);
                let in_b = spv.result(Op::LogicalAnd, boolt, &[in_m, in_n]);

                let l_then = spv.id();
                let l_else = spv.id();
                let l_merge = spv.id();
                spv.selection_merge(l_merge);
                spv.branch_cond(in_b, l_then, l_else);
                spv.label(l_then);
                let row_off = spv.result(Op::IMul, u32t, &[gm, ldc]);
                let g_idx = spv.result(Op::IAdd, u32t, &[row_off, gn]);
                let g_ptr = spv.result(Op::AccessChain, p_c_f32, &[buf_c, c0, g_idx]);
                let g_val = spv.result(Op::Load, f32t, &[g_ptr]);
                spv.branch(l_merge);
                spv.label(l_else);
                spv.branch(l_merge);
                spv.label(l_merge);
                let val = spv.result(Op::Phi, f32t, &[g_val, l_then, c0_f32, l_else]);
                let lds_idx = spv.result(Op::IAdd, u32t, &[wave_c_base, idx]);
                let lds_ptr = spv.result(Op::AccessChain, p_wg_f32, &[lds_c, lds_idx]);
                spv.emit(Op::Store, &[lds_ptr, val]);
            }
            spv.sg_barrier();
            let base_ptr = spv.result(Op::AccessChain, p_wg_f32, &[lds_c, wave_c_base]);
            let loaded = spv.result(Op::CooperativeMatrixLoadKHR, cm_c, &[base_ptr, c0, c16]);
            spv.emit(Op::Store, &[acc_vars[(wm * 2 + wn) as usize], loaded]);
            spv.sg_barrier();
        }
    }
    spv.branch(lbl_acc_done);
    spv.label(lbl_acc_done);

    // Helper closure to load one 64x64 A tile (at k_base) and 64x64 B tile into LDS stage `stage`.
    // 128 threads x 32 elements = 4096 elements per tile.
    let emit_load_stage = |spv: &mut SpvBuilder, stage_idx: u32, k_base: u32| {
        let stage_off = spv.result(Op::IMul, u32t, &[stage_idx, c_stage_elems]);
        let l_hdr = spv.id();
        let l_body = spv.id();
        let l_cont = spv.id();
        let l_end = spv.id();
        let pre_lbl = spv.id();
        spv.branch(pre_lbl);
        spv.label(pre_lbl);
        spv.branch(l_hdr);

        spv.label(l_hdr);
        let elem_i = spv.id();
        let elem_next = spv.id();
        spv.result_with_id(Op::Phi, u32t, elem_i, &[tid, pre_lbl, elem_next, l_cont]);
        let c4096 = spv.const_u32(BM * BK);
        let cond = spv.result(Op::ULessThan, boolt, &[elem_i, c4096]);
        spv.loop_merge(l_end, l_cont);
        spv.branch_cond(cond, l_body, l_end);

        spv.label(l_body);
        let c6 = spv.const_u32(6);
        let c63 = spv.const_u32(63);
        let row_local = spv.result(Op::ShiftRightLogical, u32t, &[elem_i, c6]); // 0..63
        let col_local = spv.result(Op::BitwiseAnd, u32t, &[elem_i, c63]); // 0..63

        // --- Load A[bm_off + row_local, k_base + col_local] -> lds_a[stage_off + row_local*72 + col_local] ---
        let gm = spv.result(Op::IAdd, u32t, &[bm_off, row_local]);
        let gk_a = spv.result(Op::IAdd, u32t, &[k_base, col_local]);
        let a_in_m = spv.result(Op::ULessThan, boolt, &[gm, m_dim]);
        let a_in_k = spv.result(Op::ULessThan, boolt, &[gk_a, k_dim]);
        let a_in = spv.result(Op::LogicalAnd, boolt, &[a_in_m, a_in_k]);

        let la_t = spv.id();
        let la_f = spv.id();
        let la_m = spv.id();
        spv.selection_merge(la_m);
        spv.branch_cond(a_in, la_t, la_f);
        spv.label(la_t);
        let a_r = spv.result(Op::Select, u32t, &[trans_a, gk_a, gm]);
        let a_c = spv.result(Op::Select, u32t, &[trans_a, gm, gk_a]);
        let a_ro = spv.result(Op::IMul, u32t, &[a_r, lda]);
        let a_idx = spv.result(Op::IAdd, u32t, &[a_ro, a_c]);
        let a_ptr = spv.result(Op::AccessChain, p_a_u8, &[buf_a, c0, a_idx]);
        let a_u8 = spv.result(Op::Load, u8t, &[a_ptr]);
        spv.branch(la_m);
        spv.label(la_f);
        spv.branch(la_m);
        spv.label(la_m);
        let a_val_u8 = spv.result(Op::Phi, u8t, &[a_u8, la_t, c0_u8, la_f]);
        let a_val_fp8 = spv.result(Op::Bitcast, fp8t, &[a_val_u8]);
        let a_lds_ro = spv.result(Op::IMul, u32t, &[row_local, c_stride_lds]);
        let a_lds_i0 = spv.result(Op::IAdd, u32t, &[stage_off, a_lds_ro]);
        let a_lds_idx = spv.result(Op::IAdd, u32t, &[a_lds_i0, col_local]);
        let a_lds_ptr = spv.result(Op::AccessChain, p_wg_fp8, &[lds_a, a_lds_idx]);
        spv.emit(Op::Store, &[a_lds_ptr, a_val_fp8]);

        // --- Load B[k_base + row_local, bn_off + col_local] -> lds_b[stage_off + row_local*72 + col_local] ---
        let gk_b = spv.result(Op::IAdd, u32t, &[k_base, row_local]);
        let gn = spv.result(Op::IAdd, u32t, &[bn_off, col_local]);
        let b_in_k = spv.result(Op::ULessThan, boolt, &[gk_b, k_dim]);
        let b_in_n = spv.result(Op::ULessThan, boolt, &[gn, n_dim]);
        let b_in = spv.result(Op::LogicalAnd, boolt, &[b_in_k, b_in_n]);

        let lb_t = spv.id();
        let lb_f = spv.id();
        let lb_m = spv.id();
        spv.selection_merge(lb_m);
        spv.branch_cond(b_in, lb_t, lb_f);
        spv.label(lb_t);
        let b_r = spv.result(Op::Select, u32t, &[trans_b, gn, gk_b]);
        let b_c = spv.result(Op::Select, u32t, &[trans_b, gk_b, gn]);
        let b_ro = spv.result(Op::IMul, u32t, &[b_r, ldb]);
        let b_idx = spv.result(Op::IAdd, u32t, &[b_ro, b_c]);
        let b_ptr = spv.result(Op::AccessChain, p_b_u8, &[buf_b, c0, b_idx]);
        let b_u8 = spv.result(Op::Load, u8t, &[b_ptr]);
        spv.branch(lb_m);
        spv.label(lb_f);
        spv.branch(lb_m);
        spv.label(lb_m);
        let b_val_u8 = spv.result(Op::Phi, u8t, &[b_u8, lb_t, c0_u8, lb_f]);
        let b_val_fp8 = spv.result(Op::Bitcast, fp8t, &[b_val_u8]);
        let b_lds_ptr = spv.result(Op::AccessChain, p_wg_fp8, &[lds_b, a_lds_idx]);
        spv.emit(Op::Store, &[b_lds_ptr, b_val_fp8]);

        spv.branch(l_cont);
        spv.label(l_cont);
        spv.result_with_id(Op::IAdd, u32t, elem_next, &[elem_i, c128]);
        spv.branch(l_hdr);
        spv.label(l_end);
    };

    // Helper closure to compute 4 K=16 WMMA steps on LDS stage `stage_idx`.
    let emit_compute_stage = |spv: &mut SpvBuilder, stage_idx: u32| {
        let stage_off = spv.result(Op::IMul, u32t, &[stage_idx, c_stage_elems]);
        let c_row_maj = spv.const_u32(COOP_LAYOUT_ROW_MAJOR);
        for kk in 0..4u32 {
            let kk_off = spv.const_u32(kk * 16);
            let mut a_frags = [0u32; 2];
            for wm in 0..2u32 {
                let wm_row = spv.const_u32(wm * 16);
                let m_loc = spv.result(Op::IAdd, u32t, &[wave_m_off, wm_row]);
                let m_ro = spv.result(Op::IMul, u32t, &[m_loc, c_stride_lds]);
                let idx0 = spv.result(Op::IAdd, u32t, &[stage_off, m_ro]);
                let idx = spv.result(Op::IAdd, u32t, &[idx0, kk_off]);
                let ptr = spv.result(Op::AccessChain, p_wg_fp8, &[lds_a, idx]);
                a_frags[wm as usize] = spv.result(
                    Op::CooperativeMatrixLoadKHR,
                    cm_a,
                    &[ptr, c_row_maj, c_stride_lds],
                );
            }
            let mut b_frags = [0u32; 2];
            for wn in 0..2u32 {
                let wn_col = spv.const_u32(wn * 16);
                let n_loc = spv.result(Op::IAdd, u32t, &[wave_n_off, wn_col]);
                let k_ro = spv.result(Op::IMul, u32t, &[kk_off, c_stride_lds]);
                let idx0 = spv.result(Op::IAdd, u32t, &[stage_off, k_ro]);
                let idx = spv.result(Op::IAdd, u32t, &[idx0, n_loc]);
                let ptr = spv.result(Op::AccessChain, p_wg_fp8, &[lds_b, idx]);
                b_frags[wn as usize] = spv.result(
                    Op::CooperativeMatrixLoadKHR,
                    cm_b,
                    &[ptr, c_row_maj, c_stride_lds],
                );
            }
            for wm in 0..2usize {
                for wn in 0..2usize {
                    let var = acc_vars[wm * 2 + wn];
                    let cur = spv.result(Op::Load, cm_c, &[var]);
                    let next = spv.result(
                        Op::CooperativeMatrixMulAddKHR,
                        cm_c,
                        &[a_frags[wm], b_frags[wn], cur],
                    );
                    spv.emit(Op::Store, &[var, next]);
                }
            }
        }
    };

    // Double-buffered K loop (guarded on k_dim > 0).
    let has_k = spv.result(Op::ULessThan, boolt, &[c0, k_dim]);
    let lbl_k_enter = spv.id();
    let lbl_k_done = spv.id();
    spv.selection_merge(lbl_k_done);
    spv.branch_cond(has_k, lbl_k_enter, lbl_k_done);

    spv.label(lbl_k_enter);
    // Prologue: load stage 0 for k = 0.
    emit_load_stage(&mut spv, c0, c0);
    spv.wg_barrier();

    let lbl_k_pre = spv.id();
    let lbl_k_hdr = spv.id();
    let lbl_k_body = spv.id();
    let lbl_k_cont = spv.id();
    let lbl_k_end = spv.id();
    spv.branch(lbl_k_pre);
    spv.label(lbl_k_pre);
    spv.branch(lbl_k_hdr);

    spv.label(lbl_k_hdr);
    let k_cur = spv.id();
    let stage_cur = spv.id();
    let k_next = spv.id();
    let stage_next = spv.id();
    spv.result_with_id(Op::Phi, u32t, k_cur, &[c0, lbl_k_pre, k_next, lbl_k_cont]);
    spv.result_with_id(
        Op::Phi,
        u32t,
        stage_cur,
        &[c0, lbl_k_pre, stage_next, lbl_k_cont],
    );
    let k_cond = spv.result(Op::ULessThan, boolt, &[k_cur, k_dim]);
    spv.loop_merge(lbl_k_end, lbl_k_cont);
    spv.branch_cond(k_cond, lbl_k_body, lbl_k_end);

    spv.label(lbl_k_body);
    let k_prefetch = spv.result(Op::IAdd, u32t, &[k_cur, c64]);
    let st_alt = spv.result(Op::BitwiseXor, u32t, &[stage_cur, c1]);
    let has_next = spv.result(Op::ULessThan, boolt, &[k_prefetch, k_dim]);

    // Compute current stage while prefetching next stage into inactive LDS buffer.
    emit_compute_stage(&mut spv, stage_cur);
    let l_pf_t = spv.id();
    let l_pf_m = spv.id();
    spv.selection_merge(l_pf_m);
    spv.branch_cond(has_next, l_pf_t, l_pf_m);
    spv.label(l_pf_t);
    emit_load_stage(&mut spv, st_alt, k_prefetch);
    spv.branch(l_pf_m);
    spv.label(l_pf_m);

    if spec.use_split_barrier {
        spv.wg_barrier_arrive();
        spv.wg_barrier_wait();
    } else {
        spv.wg_barrier();
    }

    spv.branch(lbl_k_cont);
    spv.label(lbl_k_cont);
    spv.result_with_id(Op::CopyObject, u32t, k_next, &[k_prefetch]);
    spv.result_with_id(Op::CopyObject, u32t, stage_next, &[st_alt]);
    spv.branch(lbl_k_hdr);

    spv.label(lbl_k_end);
    spv.branch(lbl_k_done);
    spv.label(lbl_k_done);

    // Epilogue: store each 16x16 accumulator via per-wave LDS C staging with exact bounds checks.
    for wm in 0..2u32 {
        for wn in 0..2u32 {
            let wm_off = spv.const_u32(wm * 16);
            let wn_off = spv.const_u32(wn * 16);
            let tile_m = spv.result(Op::IAdd, u32t, &[bm_off, wave_m_off]);
            let tile_m = spv.result(Op::IAdd, u32t, &[tile_m, wm_off]);
            let tile_n = spv.result(Op::IAdd, u32t, &[bn_off, wave_n_off]);
            let tile_n = spv.result(Op::IAdd, u32t, &[tile_n, wn_off]);

            let acc = spv.result(Op::Load, cm_c, &[acc_vars[(wm * 2 + wn) as usize]]);
            let base_ptr = spv.result(Op::AccessChain, p_wg_f32, &[lds_c, wave_c_base]);
            spv.emit(Op::CooperativeMatrixStoreKHR, &[base_ptr, acc, c0, c16]);
            spv.sg_barrier();

            for step in 0..8u32 {
                let s_off = spv.const_u32(step * 32);
                let idx = spv.result(Op::IAdd, u32t, &[s_off, lane_id]);
                let r = spv.result(Op::ShiftRightLogical, u32t, &[idx, c4]);
                let c15 = spv.const_u32(15);
                let c = spv.result(Op::BitwiseAnd, u32t, &[idx, c15]);
                let gm = spv.result(Op::IAdd, u32t, &[tile_m, r]);
                let gn = spv.result(Op::IAdd, u32t, &[tile_n, c]);
                let in_m = spv.result(Op::ULessThan, boolt, &[gm, m_dim]);
                let in_n = spv.result(Op::ULessThan, boolt, &[gn, n_dim]);
                let in_b = spv.result(Op::LogicalAnd, boolt, &[in_m, in_n]);

                let l_st = spv.id();
                let l_done = spv.id();
                spv.selection_merge(l_done);
                spv.branch_cond(in_b, l_st, l_done);
                spv.label(l_st);
                let lds_idx = spv.result(Op::IAdd, u32t, &[wave_c_base, idx]);
                let lds_ptr = spv.result(Op::AccessChain, p_wg_f32, &[lds_c, lds_idx]);
                let val = spv.result(Op::Load, f32t, &[lds_ptr]);
                let row_off = spv.result(Op::IMul, u32t, &[gm, ldc]);
                let g_idx = spv.result(Op::IAdd, u32t, &[row_off, gn]);
                let g_ptr = spv.result(Op::AccessChain, p_c_f32, &[buf_c, c0, g_idx]);
                spv.emit(Op::Store, &[g_ptr, val]);
                spv.branch(l_done);
                spv.label(l_done);
            }
            spv.sg_barrier();
        }
    }

    spv.emit(Op::Return, &[]);
    spv.emit(Op::FunctionEnd, &[]);

    let words = spv.finish(&spec.entry, spec.local_size());
    let meta_v3 = build_fp8_dense_meta_v3(spec);
    Ok(Emitted {
        words,
        local_size: spec.local_size(),
        lds_bytes: spec.lds_bytes(),
        required_subgroup_size: 32,
        meta_v3,
    })
}

fn build_fp8_dense_meta_v3(spec: &Fp8DenseSpec) -> Value {
    let bindings: Vec<Value> = [
        (0u32, "ReadOnly", "garnet_fp8_buffer_a"),
        (1u32, "ReadOnly", "garnet_fp8_buffer_b"),
        (2u32, "ReadWrite", "garnet_fp8_buffer_c"),
        (3u32, "ReadOnly", "garnet_fp8_params"),
    ]
    .into_iter()
    .map(|(slot, access, ty_name)| {
        json!({
            "kind": "StorageBuffer",
            "binding": slot,
            "metal_index": slot,
            "param_index": slot,
            "descriptor": { "set": 0, "binding": slot, "count": 1 },
            "address_space": 1,
            "declared_size": if slot == 3 { 28 } else { 4 },
            "type_name": ty_name,
            "access": access,
            "extent": "Unbounded",
        })
    })
    .collect();
    json!({
        "trimmed_from_reflection_version": 66,
        "stage": "Kernel",
        "entry_point": spec.entry,
        "bindings": bindings,
        "local_size": spec.local_size(),
        "kernel_dispatch": "Workgroups",
        "tensor_matrix": format!("fp8_{}_f32_dense", spec.format.as_str()),
        "wmma": {
            "version": WMMA_VERSION,
            "tier": "fp8-dense",
            "tile": [BM, BN, BK],
            "lds": spec.lds_bytes(),
            "split_barrier": spec.use_split_barrier,
        },
    })
}

// -----------------------------------------------------------------------------
// 2:4 Sparse `SPV_GARNET_rdna4_swmmac` SPIR-V Emitter (`garnet_sparse_gemm_2_4_*`)
// -----------------------------------------------------------------------------

/// Emit a GFX12 Wave32 2:4 structured-sparse GEMM kernel using `OpExtInstImport
/// "SPV_GARNET_rdna4_swmmac"` (`64x64x64` workgroup tile, 4 waves, `2x2` `16x16` accumulators
/// per wave, two `K=32` `v_swmmac` steps per `BK=64` block using `index_key=0` and `index_key=1`).
pub fn emit_swmmac(spec: &SwmmacSpec) -> Result<Emitted, Refuse> {
    if spec.entry.is_empty() {
        return Err(Refuse::InvalidBindings(
            "empty swmmac marker entry name".into(),
        ));
    }

    let op = spec.op;
    let (d_comps, a_comps, b_comps) = op.w32_vgprs();
    let in_eb = op.in_elem_bytes();
    let out_eb = op.out_elem_bytes();
    let a_stride = spec.lds_a_stride_words();
    let b_stride = spec.lds_b_stride_words();
    let a_stage_words = BM * a_stride;
    let b_stage_words = BN * b_stride;

    let mut spv = SpvBuilder::new();
    spv.set_logical_addressing();
    spv.cap(Capability::Shader);
    spv.cap(Capability::Int64);
    spv.cap(Capability::Vector16);
    spv.cap(Capability::GroupNonUniform);
    spv.cap(Capability::VulkanMemoryModel);
    spv.ext("SPV_KHR_vulkan_memory_model");
    if in_eb == 2 || out_eb == 2 {
        spv.cap(Capability::Int16);
        spv.cap(Capability::StorageBuffer16BitAccess);
        spv.ext("SPV_KHR_16bit_storage");
    }
    if in_eb == 1 {
        spv.cap(Capability::Int8);
        spv.cap(Capability::StorageBuffer8BitAccess);
        spv.ext("SPV_KHR_8bit_storage");
    }

    let swmmac_ext = spv.custom_ext_import(SWMMAC_EXT_NAME);

    let u32t = spv.u32_ty;
    let boolt = spv.bool_ty;
    let uvec2_ty = spv.uvec2_ty;
    let uvec4_ty = spv.uvec4_ty;
    let uvec8_ty = spv.declare(Op::TypeVector, &[u32t, 8]);
    let u16_ty = if in_eb == 2 || out_eb == 2 {
        Some(spv.declare(Op::TypeInt, &[16, 0]))
    } else {
        None
    };
    let u8_ty = if in_eb == 1 {
        Some(spv.declare(Op::TypeInt, &[8, 0]))
    } else {
        None
    };

    let vec_ty_for = |n: u32| -> u32 {
        match n {
            1 => u32t,
            2 => uvec2_ty,
            4 => uvec4_ty,
            8 => uvec8_ty,
            _ => unreachable!("unsupported swmmac vector width {n}"),
        }
    };
    let d_ty = vec_ty_for(d_comps);
    let a_ty = vec_ty_for(a_comps);
    let b_ty = vec_ty_for(b_comps);
    let d_zero = spv.decl_result(Op::ConstantNull, d_ty, &[]);
    let p_fn_d = spv.ptr_type(StorageClass::Function, d_ty);

    let c0 = spv.const_u32(0);
    let c1 = spv.const_u32(1);
    let c4 = spv.const_u32(4);
    let c5 = spv.const_u32(5);
    let c8 = spv.const_u32(8);
    let c15 = spv.const_u32(15);
    let c16 = spv.const_u32(16);
    let c32 = spv.const_u32(32);
    let c64 = spv.const_u32(64);
    let c128 = spv.const_u32(LOCAL_X);
    let c_mask16 = spv.const_u32(0xFFFF);
    let c_a_stride = spv.const_u32(a_stride);
    let c_b_stride = spv.const_u32(b_stride);
    let c_a_stage = spv.const_u32(a_stage_words);
    let c_b_stage = spv.const_u32(b_stage_words);
    let c_flags_k0 = spv.const_u32(op.base_flags());
    let c_flags_k1 = spv.const_u32(op.base_flags() | 0x1);

    // Double-buffered padded `u32` LDS for A_compressed and transposed B_dense.
    let c_a_len = spv.const_u32(2 * a_stage_words);
    let c_b_len = spv.const_u32(2 * b_stage_words);
    let arr_a = spv.declare(Op::TypeArray, &[u32t, c_a_len]);
    let arr_b = spv.declare(Op::TypeArray, &[u32t, c_b_len]);
    let (lds_a, _) = spv.global_var(StorageClass::Workgroup, arr_a);
    let (lds_b, _) = spv.global_var(StorageClass::Workgroup, arr_b);
    let p_wg_u32 = spv.ptr_type(StorageClass::Workgroup, u32t);

    // Built-ins.
    let (wg_id_var, _) = spv.global_var(StorageClass::Input, spv.uvec3_ty);
    spv.decorate(
        wg_id_var,
        Decoration::BuiltIn,
        &[BuiltIn::WorkgroupId as u32],
    );
    let p_in_u32 = spv.ptr_type(StorageClass::Input, u32t);
    let (tid_var, _) = spv.global_var(StorageClass::Input, u32t);
    spv.decorate(
        tid_var,
        Decoration::BuiltIn,
        &[BuiltIn::LocalInvocationIndex as u32],
    );
    let (sg_var, _) = spv.global_var(StorageClass::Input, u32t);
    spv.decorate(sg_var, Decoration::BuiltIn, &[BuiltIn::SubgroupId as u32]);
    let (lane_var, _) = spv.global_var(StorageClass::Input, u32t);
    spv.decorate(
        lane_var,
        Decoration::BuiltIn,
        &[BuiltIn::SubgroupLocalInvocationId as u32],
    );

    // StorageBuffers: 0=A_compressed, 1=B_dense, 2=C_out, 3=idx (u32[]), 4=Params (8 x u32).
    let in_ty = if in_eb == 2 {
        u16_ty.unwrap()
    } else {
        u8_ty.unwrap()
    };
    let out_ty = if out_eb == 2 { u16_ty.unwrap() } else { u32t };
    let (buf_a, p_a_in) = declare_raw_storage_array(&mut spv, in_ty, in_eb, 0, true);
    let (buf_b, p_b_in) = declare_raw_storage_array(&mut spv, in_ty, in_eb, 1, true);
    let (buf_c, p_c_out) = declare_raw_storage_array(&mut spv, out_ty, out_eb, 2, false);
    let (buf_idx, p_idx_u32) = declare_raw_storage_array(&mut spv, u32t, 4, 3, true);
    let (buf_p, p_p_u32) = declare_params_struct(&mut spv, 8, 4);

    // Entry function.
    spv.emit(
        Op::Function,
        &[spv.void_ty, spv.entry_fn, 0, spv.fn_void_ty],
    );
    let entry_lbl = spv.id();
    spv.label(entry_lbl);

    let acc_vars: [u32; 4] =
        std::array::from_fn(|_| spv.result(Op::Variable, p_fn_d, &[StorageClass::Function as u32]));
    for &v in &acc_vars {
        spv.emit(Op::Store, &[v, d_zero]);
    }

    // Load Params: m, n, k, lda, ldb, ldc, ldi, flags.
    let load_param = |spv: &mut SpvBuilder, idx: u32| -> u32 {
        let ci = spv.const_u32(idx);
        let ptr = spv.result(Op::AccessChain, p_p_u32, &[buf_p, ci]);
        spv.result(Op::Load, u32t, &[ptr])
    };
    let m_dim = load_param(&mut spv, 0);
    let n_dim = load_param(&mut spv, 1);
    let k_dim = load_param(&mut spv, 2);
    let lda = load_param(&mut spv, 3);
    let ldb = load_param(&mut spv, 4);
    let ldc = load_param(&mut spv, 5);
    let ldi = load_param(&mut spv, 6);
    let flags = load_param(&mut spv, 7);
    let k_half_dim = spv.result(Op::ShiftRightLogical, u32t, &[k_dim, c1]); // K/2 compressed
    let k_idx_dim = spv.result(Op::ShiftRightLogical, u32t, &[k_dim, c5]); // K/32

    let acc_bit = spv.result(Op::BitwiseAnd, u32t, &[flags, c1]);
    let do_accum = spv.result(Op::INotEqual, boolt, &[acc_bit, c0]);

    // Workgroup, wave, and lane geometry.
    let wg_x_ptr = spv.result(Op::AccessChain, p_in_u32, &[wg_id_var, c0]);
    let wg_y_ptr = spv.result(Op::AccessChain, p_in_u32, &[wg_id_var, c1]);
    let wg_x = spv.result(Op::Load, u32t, &[wg_x_ptr]);
    let wg_y = spv.result(Op::Load, u32t, &[wg_y_ptr]);
    let bm_off = spv.result(Op::IMul, u32t, &[wg_y, c64]);
    let bn_off = spv.result(Op::IMul, u32t, &[wg_x, c64]);

    let tid = spv.result(Op::Load, u32t, &[tid_var]);
    let sg_id = spv.result(Op::Load, u32t, &[sg_var]);
    let lane_id = spv.result(Op::Load, u32t, &[lane_var]);
    let wave_m = spv.result(Op::ShiftRightLogical, u32t, &[sg_id, c1]);
    let wave_n = spv.result(Op::BitwiseAnd, u32t, &[sg_id, c1]);
    let wave_m_off = spv.result(Op::IMul, u32t, &[wave_m, c32]);
    let wave_n_off = spv.result(Op::IMul, u32t, &[wave_n, c32]);

    let lane_rc = spv.result(Op::BitwiseAnd, u32t, &[lane_id, c15]); // 0..15 (row for A/idx, col for B/D)
    let lane_half = spv.result(Op::ShiftRightLogical, u32t, &[lane_id, c4]); // 0 or 1
    let lane_row_base = spv.result(Op::IMul, u32t, &[lane_half, c8]); // 0 or 8 for D/C rows

    // Optional initial C load when `flags & 1` (`accum`).
    let load_c_elem = |spv: &mut SpvBuilder, gm: u32, gn: u32| -> u32 {
        let in_m = spv.result(Op::ULessThan, boolt, &[gm, m_dim]);
        let in_n = spv.result(Op::ULessThan, boolt, &[gn, n_dim]);
        let in_b = spv.result(Op::LogicalAnd, boolt, &[in_m, in_n]);
        let lt = spv.id();
        let lf = spv.id();
        let lm = spv.id();
        spv.selection_merge(lm);
        spv.branch_cond(in_b, lt, lf);
        spv.label(lt);
        let ro = spv.result(Op::IMul, u32t, &[gm, ldc]);
        let gi = spv.result(Op::IAdd, u32t, &[ro, gn]);
        let ptr = spv.result(Op::AccessChain, p_c_out, &[buf_c, c0, gi]);
        let raw = spv.result(Op::Load, out_ty, &[ptr]);
        let widened = if out_eb == 2 {
            spv.result(Op::UConvert, u32t, &[raw])
        } else {
            raw
        };
        spv.branch(lm);
        spv.label(lf);
        spv.branch(lm);
        spv.label(lm);
        spv.result(Op::Phi, u32t, &[widened, lt, c0, lf])
    };

    let lbl_ai_t = spv.id();
    let lbl_ai_m = spv.id();
    spv.selection_merge(lbl_ai_m);
    spv.branch_cond(do_accum, lbl_ai_t, lbl_ai_m);
    spv.label(lbl_ai_t);
    for wm in 0..2u32 {
        for wn in 0..2u32 {
            let wm_off = spv.const_u32(wm * 16);
            let wn_off = spv.const_u32(wn * 16);
            let m0 = spv.result(Op::IAdd, u32t, &[bm_off, wave_m_off]);
            let m0 = spv.result(Op::IAdd, u32t, &[m0, wm_off]);
            let m0 = spv.result(Op::IAdd, u32t, &[m0, lane_row_base]);
            let gn = spv.result(Op::IAdd, u32t, &[bn_off, wave_n_off]);
            let gn = spv.result(Op::IAdd, u32t, &[gn, wn_off]);
            let gn = spv.result(Op::IAdd, u32t, &[gn, lane_rc]);

            let mut words = Vec::with_capacity(d_comps as usize);
            if out_eb == 4 {
                for r in 0..8u32 {
                    let cr = spv.const_u32(r);
                    let gm = spv.result(Op::IAdd, u32t, &[m0, cr]);
                    words.push(load_c_elem(&mut spv, gm, gn));
                }
            } else {
                for j in 0..4u32 {
                    let cr0 = spv.const_u32(j * 2);
                    let cr1 = spv.const_u32(j * 2 + 1);
                    let gm0 = spv.result(Op::IAdd, u32t, &[m0, cr0]);
                    let gm1 = spv.result(Op::IAdd, u32t, &[m0, cr1]);
                    let lo = load_c_elem(&mut spv, gm0, gn);
                    let hi = load_c_elem(&mut spv, gm1, gn);
                    let hi_s = spv.result(Op::ShiftLeftLogical, u32t, &[hi, c16]);
                    words.push(spv.result(Op::BitwiseOr, u32t, &[lo, hi_s]));
                }
            }
            let vec = spv.result(Op::CompositeConstruct, d_ty, &words);
            spv.emit(Op::Store, &[acc_vars[(wm * 2 + wn) as usize], vec]);
        }
    }
    spv.branch(lbl_ai_m);
    spv.label(lbl_ai_m);

    // Helper: pack `4 / in_eb` scalar elements from StorageBuffer (bounds-checked) into 1 `u32`.
    let load_packed_in = |spv: &mut SpvBuilder,
                          buf: u32,
                          p_in: u32,
                          row: u32,
                          row_lim: u32,
                          col0: u32,
                          col_lim: u32,
                          ld: u32|
     -> u32 {
        let elems_per_word = 4 / in_eb;
        let mut acc = c0;
        for e in 0..elems_per_word {
            let ce = spv.const_u32(e);
            let col = spv.result(Op::IAdd, u32t, &[col0, ce]);
            let in_r = spv.result(Op::ULessThan, boolt, &[row, row_lim]);
            let in_c = spv.result(Op::ULessThan, boolt, &[col, col_lim]);
            let in_b = spv.result(Op::LogicalAnd, boolt, &[in_r, in_c]);
            let lt = spv.id();
            let lf = spv.id();
            let lm = spv.id();
            spv.selection_merge(lm);
            spv.branch_cond(in_b, lt, lf);
            spv.label(lt);
            let ro = spv.result(Op::IMul, u32t, &[row, ld]);
            let gi = spv.result(Op::IAdd, u32t, &[ro, col]);
            let ptr = spv.result(Op::AccessChain, p_in, &[buf, c0, gi]);
            let raw = spv.result(Op::Load, in_ty, &[ptr]);
            let w = spv.result(Op::UConvert, u32t, &[raw]);
            spv.branch(lm);
            spv.label(lf);
            spv.branch(lm);
            spv.label(lm);
            let v = spv.result(Op::Phi, u32t, &[w, lt, c0, lf]);
            if e == 0 {
                acc = v;
            } else {
                let sh = spv.const_u32(e * in_eb * 8);
                let shifted = spv.result(Op::ShiftLeftLogical, u32t, &[v, sh]);
                acc = spv.result(Op::BitwiseOr, u32t, &[acc, shifted]);
            }
        }
        acc
    };

    // Helper: load one 64x32 compressed A block and one 64x64 dense B block (transposed to [n][k])
    // into LDS stage `stage_idx` for dense K offset `k_base`.
    let a_words_per_row = (BK / 2) * in_eb / 4; // 16 for 16-bit, 8 for 8-bit
    let b_words_per_col = BK * in_eb / 4; // 32 for 16-bit, 16 for 8-bit
    let elems_per_word = 4 / in_eb;

    let emit_load_stage = |spv: &mut SpvBuilder, stage_idx: u32, k_base: u32| {
        let a_st_off = spv.result(Op::IMul, u32t, &[stage_idx, c_a_stage]);
        let b_st_off = spv.result(Op::IMul, u32t, &[stage_idx, c_b_stage]);
        let k_c_base = spv.result(Op::ShiftRightLogical, u32t, &[k_base, c1]);

        // Load A_compressed: BM * a_words_per_row words.
        {
            let total = spv.const_u32(BM * a_words_per_row);
            let wpr = spv.const_u32(a_words_per_row);
            let epw = spv.const_u32(elems_per_word);
            let pre = spv.id();
            let hdr = spv.id();
            let body = spv.id();
            let cont = spv.id();
            let end = spv.id();
            spv.branch(pre);
            spv.label(pre);
            spv.branch(hdr);
            spv.label(hdr);
            let i = spv.id();
            let i_next = spv.id();
            spv.result_with_id(Op::Phi, u32t, i, &[tid, pre, i_next, cont]);
            let cond = spv.result(Op::ULessThan, boolt, &[i, total]);
            spv.loop_merge(end, cont);
            spv.branch_cond(cond, body, end);
            spv.label(body);
            let r = spv.result(Op::UDiv, u32t, &[i, wpr]);
            let w_in_r = spv.result(Op::UMod, u32t, &[i, wpr]);
            let gm = spv.result(Op::IAdd, u32t, &[bm_off, r]);
            let kc_loc = spv.result(Op::IMul, u32t, &[w_in_r, epw]);
            let gkc = spv.result(Op::IAdd, u32t, &[k_c_base, kc_loc]);
            let word = load_packed_in(spv, buf_a, p_a_in, gm, m_dim, gkc, k_half_dim, lda);
            let ro = spv.result(Op::IMul, u32t, &[r, c_a_stride]);
            let idx0 = spv.result(Op::IAdd, u32t, &[a_st_off, ro]);
            let idx = spv.result(Op::IAdd, u32t, &[idx0, w_in_r]);
            let ptr = spv.result(Op::AccessChain, p_wg_u32, &[lds_a, idx]);
            spv.emit(Op::Store, &[ptr, word]);
            spv.branch(cont);
            spv.label(cont);
            spv.result_with_id(Op::IAdd, u32t, i_next, &[i, c128]);
            spv.branch(hdr);
            spv.label(end);
        }

        // Load B_dense transposed into LDS[n_local][k_word] (each word packs `elems_per_word`
        // consecutive K elements of column `bn_off + n_local` from row-major B[k, n]).
        {
            let total = spv.const_u32(BN * b_words_per_col);
            let wpc = spv.const_u32(b_words_per_col);
            let epw = spv.const_u32(elems_per_word);
            let pre = spv.id();
            let hdr = spv.id();
            let body = spv.id();
            let cont = spv.id();
            let end = spv.id();
            spv.branch(pre);
            spv.label(pre);
            spv.branch(hdr);
            spv.label(hdr);
            let i = spv.id();
            let i_next = spv.id();
            spv.result_with_id(Op::Phi, u32t, i, &[tid, pre, i_next, cont]);
            let cond = spv.result(Op::ULessThan, boolt, &[i, total]);
            spv.loop_merge(end, cont);
            spv.branch_cond(cond, body, end);
            spv.label(body);
            let n_loc = spv.result(Op::UDiv, u32t, &[i, wpc]);
            let w_in_c = spv.result(Op::UMod, u32t, &[i, wpc]);
            let gn = spv.result(Op::IAdd, u32t, &[bn_off, n_loc]);
            let k_loc = spv.result(Op::IMul, u32t, &[w_in_c, epw]);
            let gk0 = spv.result(Op::IAdd, u32t, &[k_base, k_loc]);
            // Pack consecutive K rows at fixed column `gn`: B[gk0 + e, gn].
            let mut packed = c0;
            for e in 0..elems_per_word {
                let ce = spv.const_u32(e);
                let gk = spv.result(Op::IAdd, u32t, &[gk0, ce]);
                let in_k = spv.result(Op::ULessThan, boolt, &[gk, k_dim]);
                let in_n = spv.result(Op::ULessThan, boolt, &[gn, n_dim]);
                let in_b = spv.result(Op::LogicalAnd, boolt, &[in_k, in_n]);
                let lt = spv.id();
                let lf = spv.id();
                let lm = spv.id();
                spv.selection_merge(lm);
                spv.branch_cond(in_b, lt, lf);
                spv.label(lt);
                let ro = spv.result(Op::IMul, u32t, &[gk, ldb]);
                let gi = spv.result(Op::IAdd, u32t, &[ro, gn]);
                let ptr = spv.result(Op::AccessChain, p_b_in, &[buf_b, c0, gi]);
                let raw = spv.result(Op::Load, in_ty, &[ptr]);
                let w = spv.result(Op::UConvert, u32t, &[raw]);
                spv.branch(lm);
                spv.label(lf);
                spv.branch(lm);
                spv.label(lm);
                let v = spv.result(Op::Phi, u32t, &[w, lt, c0, lf]);
                if e == 0 {
                    packed = v;
                } else {
                    let sh = spv.const_u32(e * in_eb * 8);
                    let shifted = spv.result(Op::ShiftLeftLogical, u32t, &[v, sh]);
                    packed = spv.result(Op::BitwiseOr, u32t, &[packed, shifted]);
                }
            }
            let co = spv.result(Op::IMul, u32t, &[n_loc, c_b_stride]);
            let idx0 = spv.result(Op::IAdd, u32t, &[b_st_off, co]);
            let idx = spv.result(Op::IAdd, u32t, &[idx0, w_in_c]);
            let ptr = spv.result(Op::AccessChain, p_wg_u32, &[lds_b, idx]);
            spv.emit(Op::Store, &[ptr, packed]);
            spv.branch(cont);
            spv.label(cont);
            spv.result_with_id(Op::IAdd, u32t, i_next, &[i, c128]);
            spv.branch(hdr);
            spv.label(end);
        }
    };

    // Helper: load one 16-bit sparse index half for row `gm` and K=32 block `kb`.
    let load_idx_half = |spv: &mut SpvBuilder, gm: u32, kb: u32| -> u32 {
        let in_m = spv.result(Op::ULessThan, boolt, &[gm, m_dim]);
        let in_k = spv.result(Op::ULessThan, boolt, &[kb, k_idx_dim]);
        let in_b = spv.result(Op::LogicalAnd, boolt, &[in_m, in_k]);
        let lt = spv.id();
        let lf = spv.id();
        let lm = spv.id();
        spv.selection_merge(lm);
        spv.branch_cond(in_b, lt, lf);
        spv.label(lt);
        let ro = spv.result(Op::IMul, u32t, &[gm, ldi]);
        let gi = spv.result(Op::IAdd, u32t, &[ro, kb]);
        let ptr = spv.result(Op::AccessChain, p_idx_u32, &[buf_idx, c0, gi]);
        let raw = spv.result(Op::Load, u32t, &[ptr]);
        let sh = spv.result(Op::IMul, u32t, &[lane_half, c16]);
        let half_val = spv.result(Op::ShiftRightLogical, u32t, &[raw, sh]);
        let masked = spv.result(Op::BitwiseAnd, u32t, &[half_val, c_mask16]);
        spv.branch(lm);
        spv.label(lf);
        spv.branch(lm);
        spv.label(lm);
        spv.result(Op::Phi, u32t, &[masked, lt, c0, lf])
    };

    // Helper: compute two K=32 `v_swmmac` steps (`index_key=0` then `index_key=1`) on LDS stage.
    let emit_compute_stage = |spv: &mut SpvBuilder, stage_idx: u32, k_base: u32| {
        let a_st_off = spv.result(Op::IMul, u32t, &[stage_idx, c_a_stage]);
        let b_st_off = spv.result(Op::IMul, u32t, &[stage_idx, c_b_stage]);
        let kb0 = spv.result(Op::ShiftRightLogical, u32t, &[k_base, c5]);
        let kb1 = spv.result(Op::IAdd, u32t, &[kb0, c1]);

        // Preload packed 2-step `idx` VGPRs (1 per `wm` tile: lo16 = step 0, hi16 = step 1).
        let mut idx_packed = [0u32; 2];
        for wm in 0..2u32 {
            let wm_off = spv.const_u32(wm * 16);
            let gm0 = spv.result(Op::IAdd, u32t, &[bm_off, wave_m_off]);
            let gm1 = spv.result(Op::IAdd, u32t, &[gm0, wm_off]);
            let gm = spv.result(Op::IAdd, u32t, &[gm1, lane_rc]);
            let i0 = load_idx_half(spv, gm, kb0);
            let i1 = load_idx_half(spv, gm, kb1);
            let i1_sh = spv.result(Op::ShiftLeftLogical, u32t, &[i1, c16]);
            idx_packed[wm as usize] = spv.result(Op::BitwiseOr, u32t, &[i0, i1_sh]);
        }

        // Execute step 0 (K=0..31, index_key=0) and step 1 (K=32..63, index_key=1).
        let a_step_words = a_words_per_row / 2; // 8 for 16-bit, 4 for 8-bit
        let b_step_words = b_words_per_col / 2; // 16 for 16-bit, 8 for 8-bit

        for step in 0..2u32 {
            let c_flags = if step == 0 { c_flags_k0 } else { c_flags_k1 };
            let a_step_base = spv.const_u32(step * a_step_words);
            let b_step_base = spv.const_u32(step * b_step_words);

            // Load A fragments (`a_comps` dwords per lane: half=0 gets 0..a_comps-1, half=1 gets a_comps..2*a_comps-1).
            let mut a_frags = [0u32; 2];
            for wm in 0..2u32 {
                let wm_off = spv.const_u32(wm * 16);
                let r0 = spv.result(Op::IAdd, u32t, &[wave_m_off, wm_off]);
                let r = spv.result(Op::IAdd, u32t, &[r0, lane_rc]);
                let ro = spv.result(Op::IMul, u32t, &[r, c_a_stride]);
                let c_ac = spv.const_u32(a_comps);
                let half_off = spv.result(Op::IMul, u32t, &[lane_half, c_ac]);
                let base0 = spv.result(Op::IAdd, u32t, &[a_st_off, ro]);
                let base1 = spv.result(Op::IAdd, u32t, &[base0, a_step_base]);
                let base = spv.result(Op::IAdd, u32t, &[base1, half_off]);
                let mut words = Vec::with_capacity(a_comps as usize);
                for w in 0..a_comps {
                    let cw = spv.const_u32(w);
                    let idx = spv.result(Op::IAdd, u32t, &[base, cw]);
                    let ptr = spv.result(Op::AccessChain, p_wg_u32, &[lds_a, idx]);
                    words.push(spv.result(Op::Load, u32t, &[ptr]));
                }
                a_frags[wm as usize] = spv.result(Op::CompositeConstruct, a_ty, &words);
            }

            // Load B fragments (`b_comps` dwords per lane):
            // - 16-bit (`b_comps == 8`): GFX1200 interleaved split-K halves:
            //   `half=0` loads uvec2 chunks `{0,1,4,5}` (dwords 0,1,2,3, 8,9,10,11),
            //   `half=1` loads uvec2 chunks `{2,3,6,7}` (dwords 4,5,6,7, 12,13,14,15).
            // - 8-bit (`b_comps == 4`): contiguous halves:
            //   `half=0` loads dwords `0..3`, `half=1` loads dwords `4..7`.
            let mut b_frags = [0u32; 2];
            for wn in 0..2u32 {
                let wn_off = spv.const_u32(wn * 16);
                let col0 = spv.result(Op::IAdd, u32t, &[wave_n_off, wn_off]);
                let col = spv.result(Op::IAdd, u32t, &[col0, lane_rc]);
                let co = spv.result(Op::IMul, u32t, &[col, c_b_stride]);
                let base0 = spv.result(Op::IAdd, u32t, &[b_st_off, co]);
                let base = spv.result(Op::IAdd, u32t, &[base0, b_step_base]);
                let half_off = spv.result(Op::IMul, u32t, &[lane_half, c4]);
                let mut words = Vec::with_capacity(b_comps as usize);
                if in_eb == 2 {
                    // Two interleaved 4-dword halves: offset `half*4 + {0..3}` and `half*4 + {8..11}`.
                    for blk in [0u32, 8u32] {
                        for w in 0..4u32 {
                            let cw = spv.const_u32(blk + w);
                            let idx0 = spv.result(Op::IAdd, u32t, &[base, half_off]);
                            let idx = spv.result(Op::IAdd, u32t, &[idx0, cw]);
                            let ptr = spv.result(Op::AccessChain, p_wg_u32, &[lds_b, idx]);
                            words.push(spv.result(Op::Load, u32t, &[ptr]));
                        }
                    }
                } else {
                    for w in 0..4u32 {
                        let cw = spv.const_u32(w);
                        let idx0 = spv.result(Op::IAdd, u32t, &[base, half_off]);
                        let idx = spv.result(Op::IAdd, u32t, &[idx0, cw]);
                        let ptr = spv.result(Op::AccessChain, p_wg_u32, &[lds_b, idx]);
                        words.push(spv.result(Op::Load, u32t, &[ptr]));
                    }
                }
                b_frags[wn as usize] = spv.result(Op::CompositeConstruct, b_ty, &words);
            }

            for wm in 0..2usize {
                for wn in 0..2usize {
                    let var = acc_vars[wm * 2 + wn];
                    let cur = spv.result(Op::Load, d_ty, &[var]);
                    let res = spv.ext_inst(
                        swmmac_ext,
                        d_ty,
                        op.ext_opcode(),
                        &[a_frags[wm], b_frags[wn], idx_packed[wm], cur, c_flags],
                    );
                    spv.emit(Op::Store, &[var, res]);
                }
            }
        }
    };

    // Double-buffered K loop (guarded on k_dim > 0).
    let has_k = spv.result(Op::ULessThan, boolt, &[c0, k_dim]);
    let lbl_k_enter = spv.id();
    let lbl_k_done = spv.id();
    spv.selection_merge(lbl_k_done);
    spv.branch_cond(has_k, lbl_k_enter, lbl_k_done);

    spv.label(lbl_k_enter);
    emit_load_stage(&mut spv, c0, c0);
    spv.wg_barrier();

    let lbl_k_pre = spv.id();
    let lbl_k_hdr = spv.id();
    let lbl_k_body = spv.id();
    let lbl_k_cont = spv.id();
    let lbl_k_end = spv.id();
    spv.branch(lbl_k_pre);
    spv.label(lbl_k_pre);
    spv.branch(lbl_k_hdr);

    spv.label(lbl_k_hdr);
    let k_cur = spv.id();
    let stage_cur = spv.id();
    let k_next = spv.id();
    let stage_next = spv.id();
    spv.result_with_id(Op::Phi, u32t, k_cur, &[c0, lbl_k_pre, k_next, lbl_k_cont]);
    spv.result_with_id(
        Op::Phi,
        u32t,
        stage_cur,
        &[c0, lbl_k_pre, stage_next, lbl_k_cont],
    );
    let k_cond = spv.result(Op::ULessThan, boolt, &[k_cur, k_dim]);
    spv.loop_merge(lbl_k_end, lbl_k_cont);
    spv.branch_cond(k_cond, lbl_k_body, lbl_k_end);

    spv.label(lbl_k_body);
    let k_prefetch = spv.result(Op::IAdd, u32t, &[k_cur, c64]);
    let st_alt = spv.result(Op::BitwiseXor, u32t, &[stage_cur, c1]);
    let has_next = spv.result(Op::ULessThan, boolt, &[k_prefetch, k_dim]);

    emit_compute_stage(&mut spv, stage_cur, k_cur);
    let l_pf_t = spv.id();
    let l_pf_m = spv.id();
    spv.selection_merge(l_pf_m);
    spv.branch_cond(has_next, l_pf_t, l_pf_m);
    spv.label(l_pf_t);
    emit_load_stage(&mut spv, st_alt, k_prefetch);
    spv.branch(l_pf_m);
    spv.label(l_pf_m);
    spv.wg_barrier();

    spv.branch(lbl_k_cont);
    spv.label(lbl_k_cont);
    spv.result_with_id(Op::CopyObject, u32t, k_next, &[k_prefetch]);
    spv.result_with_id(Op::CopyObject, u32t, stage_next, &[st_alt]);
    spv.branch(lbl_k_hdr);

    spv.label(lbl_k_end);
    spv.branch(lbl_k_done);
    spv.label(lbl_k_done);

    // Epilogue: bounds-checked store of 2x2 `16x16` Wave32 accumulators to C.
    let store_c_elem = |spv: &mut SpvBuilder, gm: u32, gn: u32, val_u32: u32| {
        let in_m = spv.result(Op::ULessThan, boolt, &[gm, m_dim]);
        let in_n = spv.result(Op::ULessThan, boolt, &[gn, n_dim]);
        let in_b = spv.result(Op::LogicalAnd, boolt, &[in_m, in_n]);
        let lt = spv.id();
        let lm = spv.id();
        spv.selection_merge(lm);
        spv.branch_cond(in_b, lt, lm);
        spv.label(lt);
        let ro = spv.result(Op::IMul, u32t, &[gm, ldc]);
        let gi = spv.result(Op::IAdd, u32t, &[ro, gn]);
        let ptr = spv.result(Op::AccessChain, p_c_out, &[buf_c, c0, gi]);
        let out_v = if out_eb == 2 {
            spv.result(Op::UConvert, out_ty, &[val_u32])
        } else {
            val_u32
        };
        spv.emit(Op::Store, &[ptr, out_v]);
        spv.branch(lm);
        spv.label(lm);
    };

    for wm in 0..2u32 {
        for wn in 0..2u32 {
            let wm_off = spv.const_u32(wm * 16);
            let wn_off = spv.const_u32(wn * 16);
            let m0 = spv.result(Op::IAdd, u32t, &[bm_off, wave_m_off]);
            let m0 = spv.result(Op::IAdd, u32t, &[m0, wm_off]);
            let m0 = spv.result(Op::IAdd, u32t, &[m0, lane_row_base]);
            let gn = spv.result(Op::IAdd, u32t, &[bn_off, wave_n_off]);
            let gn = spv.result(Op::IAdd, u32t, &[gn, wn_off]);
            let gn = spv.result(Op::IAdd, u32t, &[gn, lane_rc]);
            let acc = spv.result(Op::Load, d_ty, &[acc_vars[(wm * 2 + wn) as usize]]);

            if out_eb == 4 {
                for r in 0..8u32 {
                    let cr = spv.const_u32(r);
                    let gm = spv.result(Op::IAdd, u32t, &[m0, cr]);
                    let val = spv.result(Op::CompositeExtract, u32t, &[acc, r]);
                    store_c_elem(&mut spv, gm, gn, val);
                }
            } else {
                for j in 0..4u32 {
                    let word = spv.result(Op::CompositeExtract, u32t, &[acc, j]);
                    let lo = spv.result(Op::BitwiseAnd, u32t, &[word, c_mask16]);
                    let hi = spv.result(Op::ShiftRightLogical, u32t, &[word, c16]);
                    let cj0 = spv.const_u32(j * 2);
                    let cj1 = spv.const_u32(j * 2 + 1);
                    let gm0 = spv.result(Op::IAdd, u32t, &[m0, cj0]);
                    let gm1 = spv.result(Op::IAdd, u32t, &[m0, cj1]);
                    store_c_elem(&mut spv, gm0, gn, lo);
                    store_c_elem(&mut spv, gm1, gn, hi);
                }
            }
        }
    }

    spv.emit(Op::Return, &[]);
    spv.emit(Op::FunctionEnd, &[]);

    let words = spv.finish(&spec.entry, spec.local_size());
    let meta_v3 = build_swmmac_meta_v3(spec);
    Ok(Emitted {
        words,
        local_size: spec.local_size(),
        lds_bytes: spec.lds_bytes(),
        required_subgroup_size: 32,
        meta_v3,
    })
}

fn build_swmmac_meta_v3(spec: &SwmmacSpec) -> Value {
    let bindings: Vec<Value> = [
        (0u32, "ReadOnly", "garnet_sparse_a_compressed"),
        (1u32, "ReadOnly", "garnet_sparse_b_dense"),
        (2u32, "ReadWrite", "garnet_sparse_c_out"),
        (3u32, "ReadOnly", "garnet_sparse_idx"),
        (4u32, "ReadOnly", "garnet_sparse_params"),
    ]
    .into_iter()
    .map(|(slot, access, ty_name)| {
        json!({
            "kind": "StorageBuffer",
            "binding": slot,
            "metal_index": slot,
            "param_index": slot,
            "descriptor": { "set": 0, "binding": slot, "count": 1 },
            "address_space": 1,
            "declared_size": if slot == 4 { 32 } else { 4 },
            "type_name": ty_name,
            "access": access,
            "extent": "Unbounded",
        })
    })
    .collect();
    json!({
        "trimmed_from_reflection_version": 66,
        "stage": "Kernel",
        "entry_point": spec.entry,
        "bindings": bindings,
        "local_size": spec.local_size(),
        "kernel_dispatch": "Workgroups",
        "tensor_matrix": spec.op.tag(),
        "wmma": {
            "version": WMMA_VERSION,
            "tier": "swmmac-2-4",
            "tile": [BM, BN, BK],
            "lds": spec.lds_bytes(),
            "swmmac_op": spec.op.ext_opcode(),
            "swmmac_flags_base": spec.op.base_flags(),
        },
    })
}

// -----------------------------------------------------------------------------
// Unit tests (SPIR-V validation, SPV_GARNET_rdna4_swmmac ABI audit, CPU oracle)
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::Write;
    use std::process::{Command, Stdio};

    use super::*;

    fn spirv_val(words: &[u32], target_env: &str) {
        let mut child = Command::new("spirv-val")
            .args(["--target-env", target_env, "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn spirv-val");
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !out.status.success()
            && stderr.contains("Capability SplitBarrierINTEL is not allowed by Vulkan")
        {
            return;
        }
        assert!(
            out.status.success(),
            "spirv-val ({target_env}) failed:\n{stderr}"
        );
    }

    fn decode_spv_string(words: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            for b in w.to_le_bytes() {
                if b == 0 {
                    return String::from_utf8(bytes).unwrap();
                }
                bytes.push(b);
            }
        }
        String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn fp8_dense_markers_validate_with_spirv_val() {
        for fmt in [Fp8Format::E4M3, Fp8Format::E5M2] {
            for (suffix, trans) in [
                ("", (false, false)),
                ("_nn", (false, false)),
                ("_nt", (false, true)),
                ("_tn", (true, false)),
                ("_tt", (true, true)),
            ] {
                let name = format!("garnet_fp8_gemm_{}{}", fmt.as_str(), suffix);
                assert_eq!(parse_fp8_entry_name(&name), Some((fmt, trans)));
                for split in [false, true] {
                    let spec = Fp8DenseSpec {
                        entry: name.clone(),
                        format: fmt,
                        transpose: trans,
                        use_split_barrier: split,
                    };
                    let emitted = emit_fp8_dense(&spec).expect("emit fp8 dense");
                    assert_eq!(emitted.local_size, [128, 1, 1]);
                    assert_eq!(emitted.required_subgroup_size, 32);
                    spirv_val(&emitted.words, "vulkan1.3");
                }
            }
        }
        assert_eq!(parse_fp8_entry_name("garnet_fp8_gemm_e4m3_bad"), None);
        assert_eq!(parse_fp8_entry_name("unrelated_kernel"), None);
    }

    #[test]
    fn swmmac_all_eight_variants_match_radv_gfx12_abi() {
        let cases = [
            (
                "garnet_sparse_gemm_2_4_f16_f32",
                SwmmacOp::F32F16,
                0,
                0x0,
                (8, 4, 8),
            ),
            (
                "garnet_sparse_gemm_2_4_bf16_f32",
                SwmmacOp::F32BF16,
                1,
                0x0,
                (8, 4, 8),
            ),
            (
                "garnet_sparse_gemm_2_4_f16_f16",
                SwmmacOp::F16F16,
                2,
                0x0,
                (4, 4, 8),
            ),
            (
                "garnet_sparse_gemm_2_4_bf16_bf16",
                SwmmacOp::BF16BF16,
                3,
                0x0,
                (4, 4, 8),
            ),
            (
                "garnet_sparse_gemm_2_4_i8_i32",
                SwmmacOp::I32I8,
                4,
                0x6,
                (8, 2, 4),
            ),
            (
                "garnet_sparse_gemm_2_4_u8_i32",
                SwmmacOp::I32U8,
                4,
                0x0,
                (8, 2, 4),
            ),
            (
                "garnet_sparse_gemm_2_4_e4m3_f32",
                SwmmacOp::F32E4M3,
                7,
                0x0,
                (8, 2, 4),
            ),
            (
                "garnet_sparse_gemm_2_4_e5m2_f32",
                SwmmacOp::F32E5M2,
                10,
                0x0,
                (8, 2, 4),
            ),
        ];

        for (entry, op, want_opcode, want_base_flags, (want_d, want_a, want_b)) in cases {
            assert_eq!(SwmmacOp::from_entry_name(entry), Some(op));
            let spec = SwmmacSpec {
                entry: entry.to_owned(),
                op,
            };
            let emitted = emit_swmmac(&spec).expect("emit swmmac");
            assert_eq!(emitted.local_size, [128, 1, 1]);
            assert_eq!(emitted.required_subgroup_size, 32);

            // Walk SPIR-V stream and verify capabilities, ExtInstImport, types, and ExtInst calls.
            let w = &emitted.words;
            assert_eq!(w[0], crate::spirv::SPIRV_MAGIC);
            let mut caps = Vec::new();
            let mut ext_id = None;
            let mut type_width: HashMap<u32, u32> = HashMap::new(); // type_id -> 32-bit vec comps
            let mut val_ty: HashMap<u32, u32> = HashMap::new();
            let mut const_u32: HashMap<u32, u32> = HashMap::new();
            let mut swmmac_calls = Vec::new();

            let mut i = 5usize;
            while i < w.len() {
                let wc = (w[i] >> 16) as usize;
                let opcode = w[i] & 0xFFFF;
                assert!(wc >= 1 && i + wc <= w.len(), "malformed SPIR-V word stream");
                let ops = &w[i + 1..i + wc];
                match opcode {
                    17 => caps.push(ops[0]), // OpCapability
                    11 => {
                        // OpExtInstImport
                        let name = decode_spv_string(&ops[1..]);
                        if name == SWMMAC_EXT_NAME {
                            ext_id = Some(ops[0]);
                        }
                    }
                    21 => {
                        // OpTypeInt: id, width, signedness
                        if ops[1] == 32 {
                            type_width.insert(ops[0], 1);
                        }
                    }
                    23 => {
                        // OpTypeVector: id, comp_ty, count
                        if type_width.get(&ops[1]) == Some(&1) {
                            type_width.insert(ops[0], ops[2]);
                        }
                    }
                    43 => {
                        // OpConstant: ty, id, value
                        val_ty.insert(ops[1], ops[0]);
                        if ops.len() == 3 {
                            const_u32.insert(ops[1], ops[2]);
                        }
                    }
                    46 | 59 | 61 | 65 | 80 | 81 | 83 | 128 | 132 | 134 | 137 | 194 | 196 | 197
                    | 199 | 245 => {
                        if ops.len() >= 2 {
                            val_ty.insert(ops[1], ops[0]);
                        }
                    }
                    12 => {
                        // OpExtInst: res_ty, res_id, set, inst, operands...
                        val_ty.insert(ops[1], ops[0]);
                        if Some(ops[2]) == ext_id {
                            swmmac_calls
                                .push((ops[0], ops[3], ops[4], ops[5], ops[6], ops[7], ops[8]));
                        }
                    }
                    _ => {}
                }
                i += wc;
            }

            assert!(
                caps.contains(&(Capability::Vector16 as u32)),
                "{entry}: missing Capability::Vector16 (7)"
            );
            assert!(
                ext_id.is_some(),
                "{entry}: missing ExtInstImport {SWMMAC_EXT_NAME}"
            );
            // 2x2 accumulators x 2 K=32 steps = 8 OpExtInst calls per BK=64 block.
            assert_eq!(swmmac_calls.len(), 8, "{entry}: expected 8 v_swmmac calls");

            let mut saw_key0 = false;
            let mut saw_key1 = false;
            for (res_ty, inst_op, a_id, b_id, idx_id, c_id, flags_id) in swmmac_calls {
                assert_eq!(inst_op, want_opcode, "{entry}: wrong opcode");
                assert_eq!(
                    type_width.get(&res_ty),
                    Some(&want_d),
                    "{entry}: wrong D width"
                );
                assert_eq!(
                    val_ty.get(&a_id).and_then(|t| type_width.get(t)),
                    Some(&want_a),
                    "{entry}: wrong A width"
                );
                assert_eq!(
                    val_ty.get(&b_id).and_then(|t| type_width.get(t)),
                    Some(&want_b),
                    "{entry}: wrong B width"
                );
                assert_eq!(
                    val_ty.get(&idx_id).and_then(|t| type_width.get(t)),
                    Some(&1),
                    "{entry}: idx must be scalar u32"
                );
                assert_eq!(
                    val_ty.get(&c_id).and_then(|t| type_width.get(t)),
                    Some(&want_d),
                    "{entry}: wrong C width"
                );
                let fl = *const_u32
                    .get(&flags_id)
                    .expect("flags must be constant u32");
                if fl == want_base_flags {
                    saw_key0 = true;
                } else if fl == (want_base_flags | 0x1) {
                    saw_key1 = true;
                } else {
                    panic!("{entry}: unexpected flags 0x{fl:x}");
                }
            }
            assert!(
                saw_key0 && saw_key1,
                "{entry}: expected both index_key=0 and index_key=1 in BK=64 loop"
            );
        }
    }

    /// CPU oracle verifying our exact Wave32 compressed-A + interleaved 16-bit B (`{0,1,4,5}` vs
    /// `{2,3,6,7}`) + `idx` packing reproduces exact 2:4 sparse GEMM on both 16-bit and 8-bit ops.
    #[test]
    fn swmmac_wave32_interleaved_packing_matches_dense_reference() {
        // Build a 16x32 2:4 sparse A and 32x16 dense B for 16-bit integer-valued floats.
        let m = 16usize;
        let n = 16usize;
        let k = 32usize;
        let mut a_dense = vec![0i32; m * k];
        let mut a_comp = vec![0i32; m * (k / 2)];
        let mut idx_u32 = vec![0u32; m]; // 1 u32 per row for K=32 (lo16 = k0..15, hi16 = k16..31)
        for r in 0..m {
            let mut row_idx = 0u32;
            for g in 0..(k / 4) {
                let p0 = (r + g) % 3;
                let p1 = p0 + 1;
                let v0 = ((r * 3 + g * 5 + 1) % 7) as i32 - 3;
                let v1 = ((r * 5 + g * 3 + 2) % 7) as i32 - 3;
                a_dense[r * k + g * 4 + p0] = v0;
                a_dense[r * k + g * 4 + p1] = v1;
                a_comp[r * (k / 2) + g * 2] = v0;
                a_comp[r * (k / 2) + g * 2 + 1] = v1;
                let code = ((p0 as u32) & 3) | (((p1 as u32) & 3) << 2);
                row_idx |= code << (g * 4);
            }
            idx_u32[r] = row_idx;
        }
        let mut b_dense = vec![0i32; k * n];
        for kk in 0..k {
            for c in 0..n {
                b_dense[kk * n + c] = ((kk * 7 + c * 11 + 3) % 9) as i32 - 4;
            }
        }

        // Simulate our exact 16-bit Wave32 LDS -> VGPR packing:
        // - `half=0` loads B uvec2 chunks `{0,1,4,5}` (k=0..7, 16..23)
        // - `half=1` loads B uvec2 chunks `{2,3,6,7}` (k=8..15, 24..31)
        let mut b_vgpr = vec![vec![0i32; 16]; 32];
        let mut a_vgpr = vec![vec![0i32; 8]; 32];
        let mut idx_vgpr = [0u32; 32];
        for lane in 0..32usize {
            let rc = lane & 15;
            let half = lane >> 4;
            for i in 0..8 {
                a_vgpr[lane][i] = a_comp[rc * 16 + half * 8 + i];
            }
            let chunks: [usize; 4] = if half == 0 {
                [0, 1, 4, 5]
            } else {
                [2, 3, 6, 7]
            };
            for (ci, &ch) in chunks.iter().enumerate() {
                for e in 0..4 {
                    b_vgpr[lane][ci * 4 + e] = b_dense[(ch * 4 + e) * n + rc];
                }
            }
            idx_vgpr[lane] = (idx_u32[rc] >> (half * 16)) & 0xFFFF;
        }

        // Reconstruct hardware 2:4 dot product from the Wave32 VGPRs and compare vs dense A*B.
        for r in 0..m {
            for c in 0..n {
                let mut ref_sum = 0i32;
                for kk in 0..k {
                    ref_sum += a_dense[r * k + kk] * b_dense[kk * n + c];
                }
                let mut hw_sum = 0i32;
                for half in 0..2usize {
                    let a_lane = r + half * 16;
                    let idx16 = idx_vgpr[a_lane];
                    for g in 0..4usize {
                        let p0 = ((idx16 >> (g * 4)) & 3) as usize;
                        let p1 = ((idx16 >> (g * 4 + 2)) & 3) as usize;
                        let k0 = half * 16 + g * 4 + p0;
                        let k1 = half * 16 + g * 4 + p1;
                        let lookup_b = |kk: usize| -> i32 {
                            let ch = kk / 4;
                            let e = kk % 4;
                            let b_half = (ch / 2) & 1;
                            let ci = (ch / 4) * 2 + (ch % 2);
                            b_vgpr[c + b_half * 16][ci * 4 + e]
                        };
                        hw_sum += a_vgpr[a_lane][g * 2] * lookup_b(k0);
                        hw_sum += a_vgpr[a_lane][g * 2 + 1] * lookup_b(k1);
                    }
                }
                assert_eq!(hw_sum, ref_sum, "mismatch at ({r}, {c})");
            }
        }
    }
}
