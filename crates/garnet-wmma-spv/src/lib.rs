// SPDX-License-Identifier: LGPL-3.0-or-later
//! High-performance GFX12 cooperative-matrix WMMA SPIR-V emitter and Metal 4 `matmul2d` matcher.

#[cfg(feature = "air")]
pub mod air_match;
pub mod conv2d;
#[cfg(test)]
mod cpu_ref;
mod emit;
pub mod iface;
pub mod plan;
pub mod spirv;
pub mod swmmac;
pub mod tile;
pub mod types;

use std::fmt;

pub use iface::{Interface, VULKAN_PUSH48_BYTES};
pub use tile::{
    select_tile, select_tile_for_matmul, Tier, TileCfg, ALL_TILES, A_DIRECT_BK64_TABLE,
    A_DIRECT_TABLE, B_DIRECT_BK64_TABLE, B_DIRECT_TABLE, TILE_TABLE,
};
pub use types::{AccType, ElemType, MmaType, RadvCoopMatProp, RADV_GFX12_PROPS};

/// Emitter version folded into shader-cache profile fingerprints.
pub const WMMA_VERSION: u32 = 2;

/// Inner K dimension mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KDim {
    /// Static K upper bound from the descriptor (clipped against runtime extents).
    Static(u32),
    /// Dynamic K read at runtime from push constants or tensor extents.
    Dynamic,
}

/// Matrix-multiply accumulation mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// `C = A * B`.
    Multiply,
    /// `C = A * B + C`.
    MultiplyAccumulate,
}

impl Mode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Mode::Multiply => "multiply",
            Mode::MultiplyAccumulate => "multiply_accumulate",
        }
    }
}

/// Bound 1D per-column bias source for `EpilogueOp::Bias1D`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BiasBinding {
    /// Metal buffer/tensor binding slot (`0..31`, distinct from A/B/C slots).
    pub slot: u32,
    /// `true` for a 272-byte rank-1 `GarnetTensorV1` descriptor; `false` for a raw 1D StorageBuffer array.
    pub is_tensor: bool,
}

/// Fused elementwise post-op applied in VGPRs to each cooperative accumulator element before store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EpilogueOp {
    /// `x + c` (float constant as IEEE-754 `f32` bits).
    AddScalarF32(u32),
    /// `x * c` (float constant as IEEE-754 `f32` bits).
    MulScalarF32(u32),
    /// `x + c` (integer constant).
    AddScalarI32(i32),
    /// `x * c` (integer constant).
    MulScalarI32(i32),
    /// `max(x, 0)` (`fmax(x, 0.0)` for float, `smax(x, 0)` for signed int, identity for unsigned int).
    ReLU,
    /// `clamp(x, lo, hi)` (float bounds as IEEE-754 `f32` bits).
    ClampF32 { lo_bits: u32, hi_bits: u32 },
    /// `clamp(x, lo, hi)` (signed/unsigned integer bounds).
    ClampI32 { lo: i32, hi: i32 },
    /// `x / (1 + exp(-x))` (SiLU / Swish).
    SiLU,
    /// Tanh-approximation GELU: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
    GeLUTanh,
    /// QuickGELU: `x / (1 + exp(-1.702 * x))`.
    GeLUQuick,
    /// Per-column 1D bias add: `C[m, n] += bias[n]`.
    Bias1D(BiasBinding),
}

/// Complete specification of a cooperative-matrix GEMM kernel to emit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelSpec {
    pub ty: MmaType,
    pub tile: TileCfg,
    pub k: KDim,
    pub transpose: (bool, bool),
    pub mode: Mode,
    pub iface: Interface,
    /// Grid swizzle group width along M (`0`/`1` = off, `4` or `8` M-fastest).
    pub swizzle_group_m: u32,
    /// Optional sequence of fused VGPR elementwise post-ops applied to the accumulator before store.
    pub epilogue: Vec<EpilogueOp>,
    /// Emit `SPV_EXT_split_barrier` (`OpControlBarrierArriveEXT`/`WaitEXT`) in double-buffered K loops.
    /// Must stay `false` unless the target device advertises `VK_EXT_shader_split_barrier`.
    pub use_split_barrier: bool,
}

impl KernelSpec {
    /// Return the bound 1D bias descriptor if `epilogue` references one.
    pub fn bias_binding(&self) -> Option<BiasBinding> {
        self.epilogue.iter().find_map(|op| match *op {
            EpilogueOp::Bias1D(b) => Some(b),
            _ => None,
        })
    }

    /// Fail-closed validation of `epilogue` compatibility with `ty` and `iface`.
    pub fn validate_epilogue(&self) -> Result<(), Refuse> {
        let mut bias: Option<BiasBinding> = None;
        for &op in &self.epilogue {
            match op {
                EpilogueOp::AddScalarF32(bits) | EpilogueOp::MulScalarF32(bits) => {
                    if !self.ty.out.is_float() {
                        return Err(Refuse::UnsupportedForm(
                            "float epilogue op on integer accumulator".into(),
                        ));
                    }
                    if f32::from_bits(bits).is_nan() {
                        return Err(Refuse::UnsupportedForm(
                            "NaN scalar constant in epilogue".into(),
                        ));
                    }
                }
                EpilogueOp::ClampF32 { lo_bits, hi_bits } => {
                    if !self.ty.out.is_float() {
                        return Err(Refuse::UnsupportedForm(
                            "float clamp epilogue on integer accumulator".into(),
                        ));
                    }
                    let lo = f32::from_bits(lo_bits);
                    let hi = f32::from_bits(hi_bits);
                    if lo.is_nan() || hi.is_nan() || lo > hi {
                        return Err(Refuse::UnsupportedForm(
                            "invalid clamp bounds in epilogue".into(),
                        ));
                    }
                }
                EpilogueOp::SiLU | EpilogueOp::GeLUTanh | EpilogueOp::GeLUQuick => {
                    if !self.ty.out.is_float() {
                        return Err(Refuse::UnsupportedForm(
                            "float activation epilogue on integer accumulator".into(),
                        ));
                    }
                }
                EpilogueOp::AddScalarI32(_) | EpilogueOp::MulScalarI32(_) => {
                    if self.ty.out.is_float() {
                        return Err(Refuse::UnsupportedForm(
                            "integer epilogue op on float accumulator".into(),
                        ));
                    }
                }
                EpilogueOp::ClampI32 { lo, hi } => {
                    if self.ty.out.is_float() {
                        return Err(Refuse::UnsupportedForm(
                            "integer clamp epilogue on float accumulator".into(),
                        ));
                    }
                    if lo > hi {
                        return Err(Refuse::UnsupportedForm(
                            "invalid integer clamp bounds in epilogue".into(),
                        ));
                    }
                }
                EpilogueOp::ReLU => {}
                EpilogueOp::Bias1D(b) => {
                    let Interface::GarnetTensorV1 { slots, .. } = &self.iface else {
                        return Err(Refuse::InvalidBindings(
                            "1D bias epilogue requires GarnetTensorV1 interface".into(),
                        ));
                    };
                    if b.slot >= 31 || slots.contains(&b.slot) {
                        return Err(Refuse::InvalidBindings(format!(
                            "bias slot {} invalid or collides with tensor slots {slots:?}",
                            b.slot
                        )));
                    }
                    if let Some(prev) = bias {
                        if prev != b {
                            return Err(Refuse::UnsupportedForm(
                                "multiple distinct bias bindings in epilogue".into(),
                            ));
                        }
                    } else {
                        bias = Some(b);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Emitted SPIR-V module and runtime pipeline contract.
#[derive(Clone, Debug)]
pub struct Emitted {
    pub words: Vec<u32>,
    pub local_size: [u32; 3],
    pub required_subgroup_size: u32,
    pub lds_bytes: u32,
    pub meta_v3: serde_json::Value,
}

impl Emitted {
    /// Little-endian byte stream of the emitted SPIR-V module.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Fail-closed refusal reasons for emission or Metal 4 AIR matching.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refuse {
    UnsupportedType(String),
    UnsupportedTile { m: u32, n: u32, simdgroups: u32 },
    InvalidBindings(String),
    InvalidAir(String),
    UnsupportedForm(String),
    NonAffineOrigin(String),
    SideEffect(String),
}

impl fmt::Display for Refuse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refuse::UnsupportedType(s) => write!(f, "unsupported matrix type: {s}"),
            Refuse::UnsupportedTile { m, n, simdgroups } => {
                write!(f, "unsupported tile {m}x{n} over {simdgroups} simdgroups")
            }
            Refuse::InvalidBindings(s) => write!(f, "invalid bindings: {s}"),
            Refuse::InvalidAir(s) => write!(f, "invalid AIR: {s}"),
            Refuse::UnsupportedForm(s) => write!(f, "unsupported matmul2d form: {s}"),
            Refuse::NonAffineOrigin(s) => write!(f, "non-affine slice origin: {s}"),
            Refuse::SideEffect(s) => write!(f, "disallowed side effect: {s}"),
        }
    }
}

impl std::error::Error for Refuse {}

/// Emit a validated SPIR-V cooperative-matrix GEMM module for `spec`.
pub fn emit(spec: &KernelSpec) -> Result<Emitted, Refuse> {
    emit::emit_kernel(spec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn spirv_val_check_env(words: &[u32], label: &str, target_env: &str) {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let path = std::env::temp_dir().join(format!(
            "garnet-wmma-spv-test-{}-{label}.spv",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write temp spv");
        let out = Command::new("spirv-val")
            .args(["--target-env", target_env])
            .arg(&path)
            .output()
            .expect("run spirv-val");
        let _ = std::fs::remove_file(&path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !out.status.success()
            && stderr.contains("Capability SplitBarrierINTEL is not allowed by Vulkan")
        {
            return;
        }
        assert!(
            out.status.success(),
            "spirv-val ({target_env}) failed for {label}:\n{stderr}"
        );
    }

    fn spirv_val_check(words: &[u32], label: &str) {
        spirv_val_check_env(words, label, "vulkan1.3");
    }

    fn walk_spv_insts(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
        let mut out = Vec::new();
        let mut idx = 5usize;
        while idx < words.len() {
            let head = words[idx];
            let count = (head >> 16) as usize;
            let op = (head & 0xFFFF) as u16;
            assert!(count >= 1 && idx + count <= words.len());
            out.push((op, words[idx + 1..idx + count].to_vec()));
            idx += count;
        }
        out
    }

    fn has_extension(words: &[u32], name: &str) -> bool {
        let want = spirv::encode_string(name);
        walk_spv_insts(words)
            .into_iter()
            .any(|(op, ops)| op == spirv::Op::Extension as u16 && ops == want)
    }

    fn has_capability(words: &[u32], cap: u32) -> bool {
        walk_spv_insts(words)
            .into_iter()
            .any(|(op, ops)| op == spirv::Op::Capability as u16 && ops == [cap])
    }

    #[test]
    fn garnet_tensor_v1_validates_all_dtypes_and_tiers() {
        let dtypes = [
            MmaType::F16_F32,
            MmaType::BF16_F32,
            MmaType::I8_I32,
            MmaType::U8_I32,
            MmaType::U8_U32,
            MmaType::F16_F16,
            MmaType::BF16_BF16,
            MmaType::E4M3_F32,
            MmaType::E5M2_F32,
        ];
        let tiles = [
            TILE_TABLE[0],          // Tier A 16x16 sg1
            TILE_TABLE[1],          // Tier A 32x32 sg1
            TILE_TABLE[3],          // Tier B 64x64 sg4
            TILE_TABLE[4],          // Tier B 128x64 sg4
            TILE_TABLE[5],          // Tier B 128x64 sg8 (tests active_waves guard)
            TILE_TABLE[7],          // Tier B 128x128 sg8
            B_DIRECT_TABLE[2],      // Tier B-direct 128x64 sg4
            B_DIRECT_TABLE[5],      // Tier B-direct 128x128 sg8
            A_DIRECT_TABLE[2],      // Tier A-direct 128x64 sg4
            A_DIRECT_TABLE[5],      // Tier A-direct 128x128 sg8
            B_DIRECT_BK64_TABLE[1], // Tier B-direct BK=64 128x64 sg4
            A_DIRECT_BK64_TABLE[1], // Tier A-direct BK=64 128x64 sg4
        ];
        let mut count = 0usize;
        for ty in dtypes {
            for tile in tiles {
                for (tr_i, &tr) in [(false, false), (false, true), (true, false), (true, true)]
                    .iter()
                    .enumerate()
                {
                    let mode = if tr_i % 2 == 0 {
                        Mode::Multiply
                    } else {
                        Mode::MultiplyAccumulate
                    };
                    let k = if tr_i < 2 {
                        KDim::Dynamic
                    } else {
                        KDim::Static(64)
                    };
                    let spec = KernelSpec {
                        ty,
                        tile,
                        k,
                        transpose: tr,
                        mode,
                        iface: Interface::GarnetTensorV1 {
                            entry: "tensor_gemm".to_owned(),
                            slots: [0, 1, 2],
                        },
                        swizzle_group_m: if tile.bm >= 64 { 8 } else { 0 },
                        epilogue: Vec::new(),
                        use_split_barrier: false,
                    };
                    let emitted = emit(&spec).expect("emit GarnetTensorV1");
                    assert_eq!(emitted.required_subgroup_size, 32);
                    assert_eq!(emitted.local_size, tile.local_size());
                    assert_eq!(emitted.meta_v3["entry_point"], "tensor_gemm");
                    assert_eq!(emitted.meta_v3["kernel_dispatch"], "Workgroups");
                    assert_eq!(
                        emitted.meta_v3["tensor_matrix"],
                        ty.tensor_matrix_tag().unwrap()
                    );
                    assert_eq!(emitted.meta_v3["wmma"]["version"], WMMA_VERSION);
                    assert_eq!(emitted.meta_v3["wmma"]["tier"], tile.tier.as_str());
                    let bindings = emitted.meta_v3["bindings"].as_array().unwrap();
                    assert_eq!(bindings.len(), 3);
                    for (i, b) in bindings.iter().enumerate() {
                        assert_eq!(b["kind"], "StorageBuffer");
                        assert_eq!(b["binding"], i as u64);
                        assert_eq!(b["metal_index"], i as u64);
                        assert_eq!(b["descriptor"]["set"], 0);
                        assert_eq!(b["descriptor"]["binding"], i as u64);
                        assert_eq!(b["access"], if i == 2 { "ReadWrite" } else { "ReadOnly" });
                    }
                    spirv_val_check(
                        &emitted.words,
                        &format!(
                            "gtv1_{}_{}_{}x{}_sg{}_bkp{}_{tr_i}",
                            ty.tensor_matrix_tag().unwrap(),
                            tile.tier.short_tag(),
                            tile.bm,
                            tile.bn,
                            tile.simdgroups,
                            tile.bk_payload_bytes
                        ),
                    );
                    count += 1;
                }
            }
        }
        assert!(count >= 384);
    }

    #[test]
    fn emit_refuses_invalid_specs() {
        let bad_slots = KernelSpec {
            ty: MmaType::F16_F32,
            tile: TILE_TABLE[0],
            k: KDim::Dynamic,
            transpose: (false, false),
            mode: Mode::Multiply,
            iface: Interface::GarnetTensorV1 {
                entry: "mm".into(),
                slots: [0, 0, 2],
            },
            swizzle_group_m: 0,
            epilogue: Vec::new(),
            use_split_barrier: false,
        };
        assert!(matches!(emit(&bad_slots), Err(Refuse::InvalidBindings(_))));

        let bad_tile = KernelSpec {
            ty: MmaType::F16_F32,
            tile: TileCfg::new(24, 24, 1, Tier::A, 1, 1),
            k: KDim::Dynamic,
            transpose: (false, false),
            mode: Mode::Multiply,
            iface: Interface::VulkanPush48,
            swizzle_group_m: 0,
            epilogue: Vec::new(),
            use_split_barrier: false,
        };
        assert!(matches!(
            emit(&bad_tile),
            Err(Refuse::UnsupportedTile { .. })
        ));
    }

    #[test]
    fn fused_vgpr_epilogues_validate_with_spirv_val() {
        let float_epilogues: &[(&str, Vec<EpilogueOp>)] = &[
            ("relu", vec![EpilogueOp::ReLU]),
            ("silu", vec![EpilogueOp::SiLU]),
            ("gelu_tanh", vec![EpilogueOp::GeLUTanh]),
            ("gelu_quick", vec![EpilogueOp::GeLUQuick]),
            (
                "scale_add_clamp",
                vec![
                    EpilogueOp::MulScalarF32(0.5f32.to_bits()),
                    EpilogueOp::AddScalarF32(1.25f32.to_bits()),
                    EpilogueOp::ClampF32 {
                        lo_bits: (-2.0f32).to_bits(),
                        hi_bits: 6.0f32.to_bits(),
                    },
                ],
            ),
            (
                "bias1d_tensor_relu",
                vec![
                    EpilogueOp::Bias1D(BiasBinding {
                        slot: 3,
                        is_tensor: true,
                    }),
                    EpilogueOp::ReLU,
                ],
            ),
            (
                "bias1d_buf_gelu",
                vec![
                    EpilogueOp::Bias1D(BiasBinding {
                        slot: 4,
                        is_tensor: false,
                    }),
                    EpilogueOp::GeLUTanh,
                ],
            ),
            (
                "bias1d_buf_silu_scale",
                vec![
                    EpilogueOp::Bias1D(BiasBinding {
                        slot: 5,
                        is_tensor: false,
                    }),
                    EpilogueOp::SiLU,
                    EpilogueOp::MulScalarF32(2.0f32.to_bits()),
                ],
            ),
        ];
        for &ty in &[
            MmaType::F16_F32,
            MmaType::BF16_F32,
            MmaType::F16_F16,
            MmaType::BF16_BF16,
            MmaType::E4M3_F32,
        ] {
            for &tile in &[TILE_TABLE[0], TILE_TABLE[3]] {
                for (name, ops) in float_epilogues {
                    let spec = KernelSpec {
                        ty,
                        tile,
                        k: KDim::Dynamic,
                        transpose: (false, true),
                        mode: Mode::Multiply,
                        iface: Interface::GarnetTensorV1 {
                            entry: "mm_ep".to_owned(),
                            slots: [0, 1, 2],
                        },
                        swizzle_group_m: if tile.bm >= 64 { 4 } else { 0 },
                        epilogue: ops.clone(),
                        use_split_barrier: false,
                    };
                    let emitted = emit(&spec).expect("emit float epilogue");
                    let expect_bindings = if spec.bias_binding().is_some() { 4 } else { 3 };
                    assert_eq!(
                        emitted.meta_v3["bindings"].as_array().unwrap().len(),
                        expect_bindings
                    );
                    spirv_val_check(
                        &emitted.words,
                        &format!(
                            "ep_{}_{}x{}_{name}",
                            ty.tensor_matrix_tag().unwrap(),
                            tile.bm,
                            tile.bn
                        ),
                    );
                }
            }
        }

        let int_epilogues: &[(&str, Vec<EpilogueOp>)] = &[
            ("irelu", vec![EpilogueOp::ReLU]),
            (
                "iscale_add_clamp",
                vec![
                    EpilogueOp::MulScalarI32(2),
                    EpilogueOp::AddScalarI32(-3),
                    EpilogueOp::ClampI32 { lo: -128, hi: 127 },
                ],
            ),
            (
                "ibias1d_relu",
                vec![
                    EpilogueOp::Bias1D(BiasBinding {
                        slot: 3,
                        is_tensor: false,
                    }),
                    EpilogueOp::ReLU,
                ],
            ),
        ];
        for &ty in &[MmaType::I8_I32, MmaType::U8_I32, MmaType::U8_U32] {
            for (name, ops) in int_epilogues {
                let spec = KernelSpec {
                    ty,
                    tile: TILE_TABLE[1],
                    k: KDim::Static(64),
                    transpose: (false, false),
                    mode: Mode::Multiply,
                    iface: Interface::GarnetTensorV1 {
                        entry: "mm_iep".to_owned(),
                        slots: [0, 1, 2],
                    },
                    swizzle_group_m: 0,
                    epilogue: ops.clone(),
                    use_split_barrier: false,
                };
                let emitted = emit(&spec).expect("emit int epilogue");
                spirv_val_check(
                    &emitted.words,
                    &format!("ep_{}_{name}", ty.tensor_matrix_tag().unwrap()),
                );
            }
        }

        // Fail-closed validation checks: float epilogue on int acc, invalid clamp, colliding bias slot.
        let bad_ep = KernelSpec {
            ty: MmaType::I8_I32,
            tile: TILE_TABLE[0],
            k: KDim::Dynamic,
            transpose: (false, false),
            mode: Mode::Multiply,
            iface: Interface::GarnetTensorV1 {
                entry: "bad".into(),
                slots: [0, 1, 2],
            },
            swizzle_group_m: 0,
            epilogue: vec![EpilogueOp::GeLUTanh],
            use_split_barrier: false,
        };
        assert!(matches!(emit(&bad_ep), Err(Refuse::UnsupportedForm(_))));

        let bad_bias = KernelSpec {
            ty: MmaType::F16_F32,
            tile: TILE_TABLE[0],
            k: KDim::Dynamic,
            transpose: (false, false),
            mode: Mode::Multiply,
            iface: Interface::GarnetTensorV1 {
                entry: "bad".into(),
                slots: [0, 1, 2],
            },
            swizzle_group_m: 0,
            epilogue: vec![EpilogueOp::Bias1D(BiasBinding {
                slot: 2,
                is_tensor: false,
            })],
            use_split_barrier: false,
        };
        assert!(matches!(emit(&bad_bias), Err(Refuse::InvalidBindings(_))));
    }

    #[test]
    fn split_barrier_emits_valid_vulkan14_pipeline_and_gates_on_capability() {
        const CAP_SPLIT_BARRIER_EXT: u32 = 6141;
        const OP_BARRIER_ARRIVE_EXT: u16 = 6142;
        const OP_BARRIER_WAIT_EXT: u16 = 6143;

        // 1. Default / legacy barrier path must NOT emit SPV_EXT_split_barrier or Arrive/Wait.
        let legacy_spec = KernelSpec {
            ty: MmaType::F16_F32,
            tile: TILE_TABLE[3], // Tier B 64x64 sg4
            k: KDim::Dynamic,
            transpose: (false, false),
            mode: Mode::Multiply,
            iface: Interface::GarnetTensorV1 {
                entry: "gemm_legacy".to_owned(),
                slots: [0, 1, 2],
            },
            swizzle_group_m: 4,
            epilogue: Vec::new(),
            use_split_barrier: false,
        };
        let legacy = emit(&legacy_spec).expect("emit legacy");
        assert!(!has_extension(&legacy.words, "SPV_EXT_split_barrier"));
        assert!(!has_capability(&legacy.words, CAP_SPLIT_BARRIER_EXT));
        let legacy_insts = walk_spv_insts(&legacy.words);
        assert!(legacy_insts
            .iter()
            .all(|(op, _)| *op != OP_BARRIER_ARRIVE_EXT && *op != OP_BARRIER_WAIT_EXT));
        spirv_val_check(&legacy.words, "sb_legacy_v13");

        // 2. Tier A has no double-buffered K-loop, so use_split_barrier=true must stay clean
        //    and omit SPV_EXT_split_barrier.
        let tier_a_spec = KernelSpec {
            ty: MmaType::BF16_F32,
            tile: TILE_TABLE[0], // Tier A 16x16 sg1
            k: KDim::Dynamic,
            transpose: (false, true),
            mode: Mode::Multiply,
            iface: Interface::GarnetTensorV1 {
                entry: "gemm_tiera".to_owned(),
                slots: [0, 1, 2],
            },
            swizzle_group_m: 0,
            epilogue: Vec::new(),
            use_split_barrier: true,
        };
        let tier_a = emit(&tier_a_spec).expect("emit tier A with split_barrier flag");
        assert!(!has_extension(&tier_a.words, "SPV_EXT_split_barrier"));
        assert!(!has_capability(&tier_a.words, CAP_SPLIT_BARRIER_EXT));
        spirv_val_check_env(&tier_a.words, "sb_tiera_v14", "vulkan1.4");

        // 3. Tier B and Tier B-direct across all dtypes, transposes, and guarded tiles
        //    (including 128x64 sg8 where TransposeStagePlan has active_waves < simdgroups).
        let dtypes = [
            MmaType::F16_F32,
            MmaType::BF16_F32,
            MmaType::I8_I32,
            MmaType::U8_I32,
            MmaType::U8_U32,
            MmaType::F16_F16,
            MmaType::BF16_BF16,
            MmaType::E4M3_F32,
            MmaType::E5M2_F32,
        ];
        let tiles = [
            TILE_TABLE[3],          // Tier B 64x64 sg4
            TILE_TABLE[4],          // Tier B 128x64 sg4
            TILE_TABLE[5],          // Tier B 128x64 sg8 (active_waves guard)
            TILE_TABLE[7],          // Tier B 128x128 sg8
            B_DIRECT_TABLE[2],      // Tier B-direct 128x64 sg4
            B_DIRECT_TABLE[5],      // Tier B-direct 128x128 sg8
            A_DIRECT_TABLE[2],      // Tier A-direct 128x64 sg4
            A_DIRECT_TABLE[5],      // Tier A-direct 128x128 sg8
            B_DIRECT_BK64_TABLE[2], // Tier B-direct BK=64 128x128 sg4
            A_DIRECT_BK64_TABLE[2], // Tier A-direct BK=64 128x128 sg4
        ];

        for ty in dtypes {
            for tile in tiles {
                for (tr_i, &tr) in [(false, false), (false, true), (true, false), (true, true)]
                    .iter()
                    .enumerate()
                {
                    let spec = KernelSpec {
                        ty,
                        tile,
                        k: if tr_i % 2 == 0 {
                            KDim::Dynamic
                        } else {
                            KDim::Static(128)
                        },
                        transpose: tr,
                        mode: if tr_i < 2 {
                            Mode::Multiply
                        } else {
                            Mode::MultiplyAccumulate
                        },
                        iface: if tr_i == 0 {
                            Interface::VulkanPush48
                        } else {
                            Interface::GarnetTensorV1 {
                                entry: "gemm_sb".to_owned(),
                                slots: [0, 1, 2],
                            }
                        },
                        swizzle_group_m: 4,
                        epilogue: Vec::new(),
                        use_split_barrier: true,
                    };
                    let emitted = emit(&spec).expect("emit split barrier kernel");
                    assert!(
                        has_extension(&emitted.words, "SPV_EXT_split_barrier"),
                        "missing SPV_EXT_split_barrier extension"
                    );
                    assert!(
                        has_capability(&emitted.words, CAP_SPLIT_BARRIER_EXT),
                        "missing SplitBarrierEXT capability"
                    );
                    let insts = walk_spv_insts(&emitted.words);
                    let arrive_positions: Vec<usize> = insts
                        .iter()
                        .enumerate()
                        .filter_map(|(i, (op, _))| (*op == OP_BARRIER_ARRIVE_EXT).then_some(i))
                        .collect();
                    let wait_positions: Vec<usize> = insts
                        .iter()
                        .enumerate()
                        .filter_map(|(i, (op, _))| (*op == OP_BARRIER_WAIT_EXT).then_some(i))
                        .collect();
                    assert_eq!(
                        arrive_positions.len(),
                        2,
                        "expected prologue + hot-loop Arrive barriers"
                    );
                    assert_eq!(
                        wait_positions.len(),
                        2,
                        "expected prologue + hot-loop Wait barriers"
                    );
                    for (&arr, &wt) in arrive_positions.iter().zip(wait_positions.iter()) {
                        assert!(arr < wt, "Arrive must precede Wait");
                        // Verify global prefetch loads execute strictly between Arrive and Wait.
                        let has_load_between = insts[arr + 1..wt]
                            .iter()
                            .any(|(op, _)| *op == spirv::Op::Load as u16);
                        assert!(
                            has_load_between,
                            "expected global prefetch OpLoad between Arrive and Wait"
                        );
                        // Verify NO LDS Store or CoopMatLoad executes between Arrive and Wait.
                        let has_lds_hazard_between = insts[arr + 1..wt].iter().any(|(op, _)| {
                            *op == spirv::Op::Store as u16
                                || *op == spirv::Op::CooperativeMatrixLoadKHR as u16
                        });
                        assert!(
                            !has_lds_hazard_between,
                            "LDS store or coop load must not occur between Arrive and Wait"
                        );
                    }
                    spirv_val_check_env(
                        &emitted.words,
                        &format!(
                            "sb_{}_{}_{}x{}_sg{}_{tr_i}",
                            ty.tensor_matrix_tag().unwrap(),
                            tile.tier.short_tag(),
                            tile.bm,
                            tile.bn,
                            tile.simdgroups
                        ),
                        "vulkan1.4",
                    );
                }
            }
        }
    }

    #[test]
    fn split_barrier_schedule_overlaps_wmma_and_double_buffers_frags() {
        const OP_BARRIER_ARRIVE_EXT: u16 = 6142;
        const OP_BARRIER_WAIT_EXT: u16 = 6143;

        const {
            assert!(
                WMMA_VERSION >= 2,
                "WMMA_VERSION must be bumped >= 2 for direct-tier/split-barrier schedule upgrade"
            );
        };

        for (tile, tr, expected_pre_wmma) in [
            (
                B_DIRECT_BK64_TABLE[2], // 128x128 sg4 B-direct BK=64
                (false, false),
                (B_DIRECT_BK64_TABLE[2].wm_sub() + 2 * B_DIRECT_BK64_TABLE[2].wn_sub()) as usize,
            ),
            (
                A_DIRECT_BK64_TABLE[2], // 128x128 sg4 A-direct BK=64
                (true, false),
                (2 * A_DIRECT_BK64_TABLE[2].wm_sub() + A_DIRECT_BK64_TABLE[2].wn_sub()) as usize,
            ),
        ] {
            let spec = KernelSpec {
                ty: MmaType::F16_F32,
                tile,
                k: KDim::Dynamic,
                transpose: tr,
                mode: Mode::Multiply,
                iface: Interface::GarnetTensorV1 {
                    entry: "mm_sb_order".to_owned(),
                    slots: [0, 1, 2],
                },
                swizzle_group_m: 8,
                epilogue: Vec::new(),
                use_split_barrier: true,
            };
            let emitted = emit(&spec).expect("emit direct-tier 128x128 sg4 split-barrier");
            let insts = walk_spv_insts(&emitted.words);

            let arrives: Vec<usize> = insts
                .iter()
                .enumerate()
                .filter_map(|(i, (op, _))| (*op == OP_BARRIER_ARRIVE_EXT).then_some(i))
                .collect();
            let waits: Vec<usize> = insts
                .iter()
                .enumerate()
                .filter_map(|(i, (op, _))| (*op == OP_BARRIER_WAIT_EXT).then_some(i))
                .collect();
            assert_eq!(arrives.len(), 2);
            assert_eq!(waits.len(), 2);

            let hot_arrive = arrives[1];
            let body_start = insts[..hot_arrive]
                .iter()
                .rposition(|(op, _)| *op == spirv::Op::Label as u16)
                .expect("loop_body label before hot Arrive");
            let body = &insts[body_start..hot_arrive];

            let first_wmma = body
                .iter()
                .position(|(op, _)| *op == spirv::Op::CooperativeMatrixMulAddKHR as u16)
                .expect("WMMA in hot loop body");
            let first_lds_store = body
                .iter()
                .position(|(op, _)| *op == spirv::Op::Store as u16)
                .expect("LDS store in hot loop body");
            assert!(
                first_wmma < first_lds_store,
                "WMMA compute must precede LDS drain store so prior-iter global prefetch overlaps WMMA (tier={:?}, first_wmma={first_wmma}, first_lds_store={first_lds_store})",
                tile.tier
            );

            // Double-buffered global fragments across kk steps: with bk_steps >= 2, the kk=1
            // global CoopLoad batch must be issued before the kk=0 WMMA batch starts.
            let coop_loads_before_first_wmma = body[..first_wmma]
                .iter()
                .filter(|(op, _)| *op == spirv::Op::CooperativeMatrixLoadKHR as u16)
                .count();
            assert!(
                coop_loads_before_first_wmma >= expected_pre_wmma,
                "expected kk=1 global frags double-buffered before kk=0 WMMA (tier={:?}): got {coop_loads_before_first_wmma} loads, want >= {expected_pre_wmma}",
                tile.tier
            );
        }
    }
}
