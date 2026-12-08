//! `spirv-val` sweep: cooperative matrices (`SPV_KHR_cooperative_matrix`) and bfloat16
//! (`SPV_KHR_bfloat16`) for RDNA 4 16x16x16 Wave32 WMMA.

use super::{assert_spirv_valid, compute, cval, elem_ptr, float, int, ssbo};
use crate::device::requirements::{SpirvCapability, SpirvExtension, VkFeature};
use crate::spirv::builder::ModuleBuilder;
use crate::spirv::ir::{
    Constant, ConvOp, CoopMatrixLayout, CoopMatrixUse, ExecMode, ExecModel, MemAccess,
    StorageClass, Type,
};

fn build_coop_matmul_ssbo(
    ab_ty: Type,
    ab_bytes: u32,
    cd_ty: Type,
    cd_bytes: u32,
    a_layout: CoopMatrixLayout,
    b_layout: CoopMatrixLayout,
    splat_init: bool,
) -> crate::spirv::ir::TypedModule {
    let mut b = ModuleBuilder::new();
    let ab = b.ty(ab_ty).expect("ab elem");
    let cd = b.ty(cd_ty).expect("cd elem");
    let u32_ = int(&mut b, 32, false);
    let buf_a = ssbo(&mut b, 0, ab, ab_bytes);
    let buf_b = ssbo(&mut b, 1, ab, ab_bytes);
    let buf_c = ssbo(&mut b, 2, cd, cd_bytes);

    let mat_a = b
        .coop_matrix_ty(ab, 16, 16, CoopMatrixUse::MatrixA)
        .expect("mat A");
    let mat_b = b
        .coop_matrix_ty(ab, 16, 16, CoopMatrixUse::MatrixB)
        .expect("mat B");
    let mat_c = b
        .coop_matrix_ty(cd, 16, 16, CoopMatrixUse::MatrixAccumulator)
        .expect("mat C");

    let main = compute(&mut b, |f| {
        let zero = cval(f, u32_, 0);
        let stride = cval(f, u32_, 16);
        let pa = elem_ptr(f, buf_a, zero);
        let pb = elem_ptr(f, buf_b, zero);
        let pc = elem_ptr(f, buf_c, zero);

        let a = f
            .coop_matrix_load(mat_a, pa, a_layout, stride, MemAccess::default())
            .expect("load A");
        let b_val = f
            .coop_matrix_load(mat_b, pb, b_layout, stride, MemAccess::default())
            .expect("load B");
        let c_init = if splat_init {
            let z = f
                .module()
                .constant(Constant::Null { ty: cd })
                .expect("zero scalar");
            let z = f.module().const_value(z).expect("zero val");
            f.composite_construct(mat_c, &[z]).expect("splat C")
        } else {
            let z = f
                .module()
                .constant(Constant::Null { ty: mat_c })
                .expect("null C");
            f.module().const_value(z).expect("null val")
        };

        // Also exercise persistent Function-storage cooperative matrix accumulator variable.
        let acc_var = f.local_var(mat_c, None).expect("acc var");
        let acc_ptr = f.var_ptr(acc_var).expect("acc ptr");
        f.store(acc_ptr, c_init, MemAccess::default())
            .expect("store acc");
        let c_cur = f.load(acc_ptr, MemAccess::default()).expect("load acc");
        let d = f.coop_matrix_mul_add(a, b_val, c_cur).expect("muladd");
        f.store(acc_ptr, d, MemAccess::default()).expect("store d");
        let d_out = f.load(acc_ptr, MemAccess::default()).expect("load d");

        f.coop_matrix_store(
            pc,
            d_out,
            CoopMatrixLayout::RowMajor,
            stride,
            MemAccess::default(),
        )
        .expect("store D");
    });

    b.entry(
        ExecModel::GLCompute,
        main,
        vec![ExecMode::LocalSize { x: 32, y: 1, z: 1 }],
    )
    .expect("entry");
    b.finalize().expect("finalize")
}

#[test]
fn coop_matrix_f16_to_f32_validates() {
    let m = build_coop_matmul_ssbo(
        Type::Float { width: 16 },
        2,
        Type::Float { width: 32 },
        4,
        CoopMatrixLayout::RowMajor,
        CoopMatrixLayout::ColumnMajor,
        false,
    );
    assert!(m
        .requirements
        .spirv_capabilities
        .contains(&SpirvCapability::of(
            crate::spv::Capability::CooperativeMatrixKHR
        )));
    assert!(m
        .requirements
        .spirv_extensions
        .contains(&SpirvExtension::KhrCooperativeMatrix));
    assert!(m
        .requirements
        .features
        .contains(&VkFeature::CooperativeMatrix));
    assert_spirv_valid(m);
}

#[test]
fn coop_matrix_f16_to_f16_splat_validates() {
    let m = build_coop_matmul_ssbo(
        Type::Float { width: 16 },
        2,
        Type::Float { width: 16 },
        2,
        CoopMatrixLayout::ColumnMajor,
        CoopMatrixLayout::RowMajor,
        true,
    );
    assert_spirv_valid(m);
}

#[test]
fn coop_matrix_bf16_to_f32_and_bf16_validate() {
    let m1 = build_coop_matmul_ssbo(
        Type::BFloat16,
        2,
        Type::Float { width: 32 },
        4,
        CoopMatrixLayout::RowMajor,
        CoopMatrixLayout::RowMajor,
        false,
    );
    assert!(m1
        .requirements
        .spirv_extensions
        .contains(&SpirvExtension::KhrBfloat16));
    assert!(m1
        .requirements
        .features
        .contains(&VkFeature::ShaderBFloat16Type));
    assert!(m1
        .requirements
        .features
        .contains(&VkFeature::ShaderBFloat16CooperativeMatrix));
    assert_spirv_valid(m1);

    let m2 = build_coop_matmul_ssbo(
        Type::BFloat16,
        2,
        Type::BFloat16,
        2,
        CoopMatrixLayout::ColumnMajor,
        CoopMatrixLayout::ColumnMajor,
        true,
    );
    assert_spirv_valid(m2);
}

#[test]
fn coop_matrix_workgroup_u32_and_psb_validate() {
    let mut b = ModuleBuilder::new();
    let u32_ = int(&mut b, 32, false);
    let u64_ = int(&mut b, 64, false);
    let f16_ = float(&mut b, 16);
    let f32_ = float(&mut b, 32);

    // Workgroup [u32; 256] backing two 16x16 f16 tiles (128 u32 words each, stride = 8 u32 words).
    let len_c = super::scalar(&mut b, u32_, 256);
    let lds_ty = b
        .ty(Type::Array {
            elem: u32_,
            len: len_c,
            stride: None,
        })
        .expect("lds ty");
    let lds = b
        .plain_global(StorageClass::Workgroup, lds_ty, None)
        .expect("lds");

    // Push-constant u64 device address for PSB store of f32 16x16 matrix.
    let out_addr_slot = ssbo(&mut b, 0, u64_, 8);

    let mat_a = b
        .coop_matrix_ty(f16_, 16, 16, CoopMatrixUse::MatrixA)
        .expect("mat A");
    let mat_b = b
        .coop_matrix_ty(f16_, 16, 16, CoopMatrixUse::MatrixB)
        .expect("mat B");
    let mat_c = b
        .coop_matrix_ty(f32_, 16, 16, CoopMatrixUse::MatrixAccumulator)
        .expect("mat C");
    let psb_f32_ptr = b
        .ty(Type::Pointer {
            class: StorageClass::PhysicalStorageBuffer,
            pointee: f32_,
        })
        .expect("psb ptr");

    let main = compute(&mut b, |f| {
        let zero = cval(f, u32_, 0);
        let off_b = cval(f, u32_, 128);
        let stride_u32 = cval(f, u32_, 8);
        let stride_f32 = cval(f, u32_, 16);
        let lds_base = f.module().global_value(lds).expect("lds val");
        let pa = f.access_chain(lds_base, &[zero]).expect("pa");
        let pb = f.access_chain(lds_base, &[off_b]).expect("pb");
        let a = f
            .coop_matrix_load(
                mat_a,
                pa,
                CoopMatrixLayout::RowMajor,
                stride_u32,
                MemAccess::default(),
            )
            .expect("load A lds");
        let b_val = f
            .coop_matrix_load(
                mat_b,
                pb,
                CoopMatrixLayout::RowMajor,
                stride_u32,
                MemAccess::default(),
            )
            .expect("load B lds");
        let c0 = f
            .module()
            .constant(Constant::Null { ty: mat_c })
            .expect("null C");
        let c0 = f.module().const_value(c0).expect("null val");
        let d = f.coop_matrix_mul_add(a, b_val, c0).expect("muladd");

        let addr_ptr = elem_ptr(f, out_addr_slot, zero);
        let addr = f.load(addr_ptr, MemAccess::default()).expect("load addr");
        let pc = f
            .convert(ConvOp::ConvertUToPtr, addr, psb_f32_ptr)
            .expect("u to ptr");
        let access = MemAccess {
            aligned: Some(4),
            ..MemAccess::default()
        };
        f.coop_matrix_store(pc, d, CoopMatrixLayout::RowMajor, stride_f32, access)
            .expect("store psb");
    });

    b.entry(
        ExecModel::GLCompute,
        main,
        vec![ExecMode::LocalSize { x: 32, y: 1, z: 1 }],
    )
    .expect("entry");
    let m = b.finalize().expect("finalize");
    assert_spirv_valid(m);
}
