// SPDX-License-Identifier: LGPL-3.0-or-later
//! High-performance GFX12 cooperative-matrix WMMA SPIR-V emitter and Metal 4 `matmul2d` matcher.

#[cfg(feature = "air")]
pub mod air_match;
#[cfg(test)]
mod cpu_ref;
mod emit;
pub mod iface;
pub mod plan;
pub mod spirv;
pub mod tile;
pub mod types;

use std::fmt;

pub use iface::{Interface, VULKAN_PUSH48_BYTES};
pub use tile::{select_tile, Tier, TileCfg, ALL_TILES, B_DIRECT_TABLE, TILE_TABLE};
pub use types::{AccType, ElemType, MmaType, RadvCoopMatProp, RADV_GFX12_PROPS};

/// Emitter version folded into shader-cache profile fingerprints.
pub const WMMA_VERSION: u32 = 1;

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

    fn spirv_val_check(words: &[u32], label: &str) {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let path = std::env::temp_dir().join(format!(
            "garnet-wmma-spv-test-{}-{label}.spv",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write temp spv");
        let out = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&path)
            .output()
            .expect("run spirv-val");
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "spirv-val failed for {label}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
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
            TILE_TABLE[0],     // Tier A 16x16 sg1
            TILE_TABLE[1],     // Tier A 32x32 sg1
            TILE_TABLE[3],     // Tier B 64x64 sg4
            TILE_TABLE[4],     // Tier B 128x64 sg4
            TILE_TABLE[5],     // Tier B 128x64 sg8 (tests active_waves guard)
            TILE_TABLE[7],     // Tier B 128x128 sg8
            B_DIRECT_TABLE[2], // Tier B-direct 128x64 sg4
            B_DIRECT_TABLE[5], // Tier B-direct 128x128 sg8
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
                        swizzle_group_m: if tile.bm >= 64 { 4 } else { 0 },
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
                            "gtv1_{}_{}_{}x{}_sg{}_{tr_i}",
                            ty.tensor_matrix_tag().unwrap(),
                            tile.tier.short_tag(),
                            tile.bm,
                            tile.bn,
                            tile.simdgroups
                        ),
                    );
                    count += 1;
                }
            }
        }
        assert!(count >= 256);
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
        };
        assert!(matches!(
            emit(&bad_tile),
            Err(Refuse::UnsupportedTile { .. })
        ));
    }
}
