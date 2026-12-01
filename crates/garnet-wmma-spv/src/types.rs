// SPDX-License-Identifier: LGPL-3.0-or-later
//! Cooperative-matrix element/accumulator types and RADV GFX12 16x16x16 matrix properties.

use std::fmt;

use crate::Refuse;

/// Cooperative-matrix input element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElemType {
    F16,
    BF16,
    I8,
    U8,
    E4M3,
    E5M2,
}

impl ElemType {
    pub const ALL: [ElemType; 6] = [
        ElemType::F16,
        ElemType::BF16,
        ElemType::I8,
        ElemType::U8,
        ElemType::E4M3,
        ElemType::E5M2,
    ];

    pub const fn bytes(self) -> u32 {
        match self {
            ElemType::F16 | ElemType::BF16 => 2,
            ElemType::I8 | ElemType::U8 | ElemType::E4M3 | ElemType::E5M2 => 1,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(
            self,
            ElemType::F16 | ElemType::BF16 | ElemType::E4M3 | ElemType::E5M2
        )
    }

    pub const fn is_fp8(self) -> bool {
        matches!(self, ElemType::E4M3 | ElemType::E5M2)
    }

    pub const fn is_bf16(self) -> bool {
        matches!(self, ElemType::BF16)
    }

    pub const fn is_signed_int(self) -> bool {
        matches!(self, ElemType::I8)
    }

    pub const fn name(self) -> &'static str {
        match self {
            ElemType::F16 => "f16",
            ElemType::BF16 => "bf16",
            ElemType::I8 => "i8",
            ElemType::U8 => "u8",
            ElemType::E4M3 => "e4m3",
            ElemType::E5M2 => "e5m2",
        }
    }
}

impl fmt::Display for ElemType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Cooperative-matrix accumulator and output element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AccType {
    F32,
    F16,
    BF16,
    I32,
    U32,
}

impl AccType {
    pub const ALL: [AccType; 5] = [
        AccType::F32,
        AccType::F16,
        AccType::BF16,
        AccType::I32,
        AccType::U32,
    ];

    pub const fn bytes(self) -> u32 {
        match self {
            AccType::F32 | AccType::I32 | AccType::U32 => 4,
            AccType::F16 | AccType::BF16 => 2,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, AccType::F32 | AccType::F16 | AccType::BF16)
    }

    pub const fn is_bf16(self) -> bool {
        matches!(self, AccType::BF16)
    }

    pub const fn name(self) -> &'static str {
        match self {
            AccType::F32 => "f32",
            AccType::F16 => "f16",
            AccType::BF16 => "bf16",
            AccType::I32 => "i32",
            AccType::U32 => "u32",
        }
    }
}

impl fmt::Display for AccType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A cooperative-matrix multiply-accumulate type signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MmaType {
    pub a: ElemType,
    pub b: ElemType,
    pub acc: AccType,
    pub out: AccType,
}

/// One non-saturating RADV GFX12 16x16x16 subgroup cooperative-matrix property row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RadvCoopMatProp {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: ElemType,
    pub b: ElemType,
    pub acc: AccType,
    pub saturating: bool,
}

const fn prop(a: ElemType, b: ElemType, acc: AccType) -> RadvCoopMatProp {
    RadvCoopMatProp {
        m: 16,
        n: 16,
        k: 16,
        a,
        b,
        acc,
        saturating: false,
    }
}

/// Non-saturating 16x16x16 cooperative-matrix combinations exposed by RADV on GFX12.
pub const RADV_GFX12_PROPS: &[RadvCoopMatProp] = &[
    // FP8 (GFX11.7+ / GFX12)
    prop(ElemType::E4M3, ElemType::E4M3, AccType::F32),
    prop(ElemType::E4M3, ElemType::E5M2, AccType::F32),
    prop(ElemType::E5M2, ElemType::E4M3, AccType::F32),
    prop(ElemType::E5M2, ElemType::E5M2, AccType::F32),
    // INT8 / UINT8 -> I32 / U32 (never saturating)
    prop(ElemType::U8, ElemType::U8, AccType::U32),
    prop(ElemType::U8, ElemType::U8, AccType::I32),
    prop(ElemType::U8, ElemType::I8, AccType::U32),
    prop(ElemType::U8, ElemType::I8, AccType::I32),
    prop(ElemType::I8, ElemType::U8, AccType::U32),
    prop(ElemType::I8, ElemType::U8, AccType::I32),
    prop(ElemType::I8, ElemType::I8, AccType::U32),
    prop(ElemType::I8, ElemType::I8, AccType::I32),
    // FP16 / BF16
    prop(ElemType::F16, ElemType::F16, AccType::F16),
    prop(ElemType::BF16, ElemType::BF16, AccType::BF16),
    prop(ElemType::F16, ElemType::F16, AccType::F32),
    prop(ElemType::BF16, ElemType::BF16, AccType::F32),
];

/// SPIR-V `CooperativeMatrixOperands` bitmask flags (non-saturating only).
pub const COOP_MAT_A_SIGNED: u32 = 0x1;
pub const COOP_MAT_B_SIGNED: u32 = 0x2;
pub const COOP_MAT_C_SIGNED: u32 = 0x4;
pub const COOP_MAT_RESULT_SIGNED: u32 = 0x8;
pub const COOP_MAT_SATURATING: u32 = 0x10;

impl MmaType {
    pub const F16_F32: MmaType = MmaType {
        a: ElemType::F16,
        b: ElemType::F16,
        acc: AccType::F32,
        out: AccType::F32,
    };
    pub const BF16_F32: MmaType = MmaType {
        a: ElemType::BF16,
        b: ElemType::BF16,
        acc: AccType::F32,
        out: AccType::F32,
    };
    pub const I8_I32: MmaType = MmaType {
        a: ElemType::I8,
        b: ElemType::I8,
        acc: AccType::I32,
        out: AccType::I32,
    };
    pub const U8_U32: MmaType = MmaType {
        a: ElemType::U8,
        b: ElemType::U8,
        acc: AccType::U32,
        out: AccType::U32,
    };
    pub const U8_I32: MmaType = MmaType {
        a: ElemType::U8,
        b: ElemType::U8,
        acc: AccType::U32,
        out: AccType::I32,
    };
    pub const F16_F16: MmaType = MmaType {
        a: ElemType::F16,
        b: ElemType::F16,
        acc: AccType::F16,
        out: AccType::F16,
    };
    pub const BF16_BF16: MmaType = MmaType {
        a: ElemType::BF16,
        b: ElemType::BF16,
        acc: AccType::BF16,
        out: AccType::BF16,
    };
    pub const E4M3_F32: MmaType = MmaType {
        a: ElemType::E4M3,
        b: ElemType::E4M3,
        acc: AccType::F32,
        out: AccType::F32,
    };
    pub const E5M2_F32: MmaType = MmaType {
        a: ElemType::E5M2,
        b: ElemType::E5M2,
        acc: AccType::F32,
        out: AccType::F32,
    };

    /// The eight canonical Vulkan harness dtypes.
    pub const HARNESS_ALL: [MmaType; 8] = [
        MmaType::F16_F32,
        MmaType::BF16_F32,
        MmaType::I8_I32,
        MmaType::U8_U32,
        MmaType::F16_F16,
        MmaType::BF16_BF16,
        MmaType::E4M3_F32,
        MmaType::E5M2_F32,
    ];

    /// Input element byte width (A and B must share byte width for uniform BK/LDS layout).
    pub const fn elem_bytes(self) -> u32 {
        self.a.bytes()
    }

    /// Accumulator/output element byte width.
    pub const fn acc_bytes(self) -> u32 {
        self.acc.bytes()
    }

    /// Accumulator component type actually emitted in SPIR-V.
    ///
    /// For unsigned 8-bit inputs (`u8 x u8`), SPIR-V always uses `u32` accumulation with flags
    /// `0x0`; a Metal `uchar -> int` destination is bit-identical.
    pub const fn spv_acc(self) -> AccType {
        if matches!((self.a, self.b), (ElemType::U8, ElemType::U8))
            && matches!(self.acc, AccType::U32 | AccType::I32)
        {
            AccType::U32
        } else {
            self.acc
        }
    }

    /// Validate that this signature is supported by RADV GFX12 16x16x16 without saturating
    /// accumulation or cross-width A/B mismatches.
    pub fn validate(self) -> Result<(), Refuse> {
        if self.a.bytes() != self.b.bytes() {
            return Err(Refuse::UnsupportedType(format!(
                "mismatched input widths: {} x {}",
                self.a, self.b
            )));
        }
        let spv_acc = self.spv_acc();
        let out_ok = self.out == self.acc
            || (matches!((self.a, self.b), (ElemType::U8, ElemType::U8))
                && matches!(self.acc, AccType::U32 | AccType::I32)
                && matches!(self.out, AccType::U32 | AccType::I32));
        if !out_ok {
            return Err(Refuse::UnsupportedType(format!(
                "accumulator/output mismatch: {} -> {}",
                self.acc, self.out
            )));
        }
        let supported = RADV_GFX12_PROPS
            .iter()
            .any(|p| !p.saturating && p.a == self.a && p.b == self.b && p.acc == spv_acc);
        if !supported {
            return Err(Refuse::UnsupportedType(format!(
                "{} x {} -> {} (out {})",
                self.a, self.b, self.acc, self.out
            )));
        }
        Ok(())
    }

    /// `OpCooperativeMatrixMulAddKHR` operand flags (`None` for floating-point).
    /// Never sets `SaturatingAccumulationKHR`.
    pub const fn mul_add_flags(self) -> Option<u32> {
        if self.a.is_float() {
            return None;
        }
        let mut flags = 0u32;
        if self.a.is_signed_int() {
            flags |= COOP_MAT_A_SIGNED;
        }
        if self.b.is_signed_int() {
            flags |= COOP_MAT_B_SIGNED;
        }
        if matches!(self.spv_acc(), AccType::I32) {
            flags |= COOP_MAT_C_SIGNED | COOP_MAT_RESULT_SIGNED;
        }
        Some(flags)
    }

    pub const fn needs_f16(self) -> bool {
        matches!(self.a, ElemType::F16)
            || matches!(self.b, ElemType::F16)
            || matches!(self.spv_acc(), AccType::F16)
    }

    pub const fn needs_bf16(self) -> bool {
        self.a.is_bf16() || self.b.is_bf16() || self.spv_acc().is_bf16()
    }

    pub const fn needs_fp8(self) -> bool {
        self.a.is_fp8() || self.b.is_fp8()
    }

    pub const fn needs_8bit_storage(self) -> bool {
        self.a.bytes() == 1 || self.b.bytes() == 1
    }

    pub const fn needs_16bit_storage(self) -> bool {
        self.a.bytes() == 2 || self.b.bytes() == 2 || self.spv_acc().bytes() == 2
    }

    /// `meta_v3` `tensor_matrix` tag for `GarnetTensorV1`.
    pub const fn tensor_matrix_tag(self) -> Option<&'static str> {
        Some(match (self.a, self.b, self.spv_acc(), self.out) {
            (ElemType::F16, ElemType::F16, AccType::F32, AccType::F32) => "f16",
            (ElemType::BF16, ElemType::BF16, AccType::F32, AccType::F32) => "bf16",
            (ElemType::I8, ElemType::I8, AccType::I32, AccType::I32) => "i8",
            (ElemType::U8, ElemType::U8, AccType::U32, AccType::I32) => "u8_i32",
            (ElemType::U8, ElemType::U8, AccType::U32, AccType::U32) => "u8_u32",
            (ElemType::F16, ElemType::F16, AccType::F16, AccType::F16) => "f16_f16",
            (ElemType::BF16, ElemType::BF16, AccType::BF16, AccType::BF16) => "bf16_bf16",
            (ElemType::E4M3, ElemType::E4M3, AccType::F32, AccType::F32) => "e4m3",
            (ElemType::E5M2, ElemType::E5M2, AccType::F32, AccType::F32) => "e5m2",
            _ => return None,
        })
    }

    /// `manifest.json` `dtype` tag for `VulkanPush48`.
    pub const fn manifest_dtype(self) -> Option<&'static str> {
        Some(match (self.a, self.b, self.spv_acc()) {
            (ElemType::F16, ElemType::F16, AccType::F32) => "f16",
            (ElemType::BF16, ElemType::BF16, AccType::F32) => "bf16",
            (ElemType::I8, ElemType::I8, AccType::I32) => "i8",
            (ElemType::U8, ElemType::U8, AccType::U32) => "u8",
            (ElemType::F16, ElemType::F16, AccType::F16) => "f16_f16",
            (ElemType::BF16, ElemType::BF16, AccType::BF16) => "bf16_bf16",
            (ElemType::E4M3, ElemType::E4M3, AccType::F32) => "e4m3",
            (ElemType::E5M2, ElemType::E5M2, AccType::F32) => "e5m2",
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radv_property_table_and_mul_add_flags() {
        for ty in MmaType::HARNESS_ALL {
            ty.validate().expect("harness type must be valid");
            assert!(ty.manifest_dtype().is_some());
            assert!(ty.tensor_matrix_tag().is_some());
            if let Some(flags) = ty.mul_add_flags() {
                assert_eq!(flags & COOP_MAT_SATURATING, 0, "never saturating");
            }
        }
        assert_eq!(MmaType::I8_I32.mul_add_flags(), Some(0xF));
        assert_eq!(MmaType::U8_U32.mul_add_flags(), Some(0x0));
        assert_eq!(MmaType::U8_I32.mul_add_flags(), Some(0x0));
        assert_eq!(MmaType::U8_I32.spv_acc(), AccType::U32);
        assert_eq!(MmaType::U8_I32.tensor_matrix_tag(), Some("u8_i32"));
        assert_eq!(MmaType::U8_U32.tensor_matrix_tag(), Some("u8_u32"));
        assert_eq!(MmaType::F16_F32.mul_add_flags(), None);
        assert_eq!(MmaType::BF16_F32.mul_add_flags(), None);
        assert_eq!(MmaType::E4M3_F32.mul_add_flags(), None);
        assert_eq!(MmaType::E5M2_F32.mul_add_flags(), None);

        // Unsupported combinations fail closed.
        let bad_mixed = MmaType {
            a: ElemType::F16,
            b: ElemType::BF16,
            acc: AccType::F32,
            out: AccType::F32,
        };
        assert!(bad_mixed.validate().is_err());

        let bad_fp8_f16 = MmaType {
            a: ElemType::E4M3,
            b: ElemType::E4M3,
            acc: AccType::F16,
            out: AccType::F16,
        };
        assert!(bad_fp8_f16.validate().is_err());
    }
}
