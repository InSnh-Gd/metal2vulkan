use crate::passes::Stage;
use crate::{disassemble, tools};

#[test]
fn native_llvm_float_to_int_conversions_cover_scalar_half_narrow_and_vectors() {
    let ll = r#"
target triple = "spirv-unknown-vulkan1.2"

define void @k(ptr addrspace(1) %in_f, ptr addrspace(1) %in_h, ptr addrspace(1) %in_vf, ptr addrspace(1) %out_u32, ptr addrspace(1) %out_s32, ptr addrspace(1) %out_u8, ptr addrspace(1) %out_s16, ptr addrspace(1) %out_vu8) {
entry:
  %f = load float, ptr addrspace(1) %in_f, align 4
  %h = load half, ptr addrspace(1) %in_h, align 2
  %vf = load <2 x float>, ptr addrspace(1) %in_vf, align 8
  %u32 = fptoui float %f to i32
  %s32 = fptosi float %f to i32
  %u8 = fptoui float %f to i8
  %s16 = fptosi half %h to i16
  %vu8 = fptoui <2 x float> %vf to <2 x i8>
  store i32 %u32, ptr addrspace(1) %out_u32, align 4
  store i32 %s32, ptr addrspace(1) %out_s32, align 4
  store i8 %u8, ptr addrspace(1) %out_u8, align 1
  store i16 %s16, ptr addrspace(1) %out_s16, align 2
  store <2 x i8> %vu8, ptr addrspace(1) %out_vu8, align 2
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7, !8, !9, !10}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float*", !"air.arg_name", !"in_f"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"half*", !"air.arg_name", !"in_h"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2*", !"air.arg_name", !"in_vf"}
!6 = !{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint*", !"air.arg_name", !"out_u32"}
!7 = !{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int*", !"air.arg_name", !"out_s32"}
!8 = !{i32 5, !"air.buffer", !"air.location_index", i32 5, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar*", !"air.arg_name", !"out_u8"}
!9 = !{i32 6, !"air.buffer", !"air.location_index", i32 6, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"short*", !"air.arg_name", !"out_s16"}
!10 = !{i32 7, !"air.buffer", !"air.location_index", i32 7, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"uchar2*", !"air.arg_name", !"out_vu8"}
"#;
    let tmp = std::env::temp_dir().join(format!(
        "metal2vulkan_native_float_to_int_convert_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&tmp);
    let spv = crate::translate_sanitized_native(ll, Stage::Kernel, &tmp).expect("translate");
    let asm = disassemble(&spv).expect("disassemble");
    assert_eq!(asm.matches("OpConvertFToU").count(), 3, "{asm}");
    assert_eq!(asm.matches("OpConvertFToS").count(), 2, "{asm}");
    assert!(!asm.contains("OpFunctionCall"), "{asm}");
    if std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok()
    {
        tools::spirv_val_bytes(&spv, &tmp).expect("spirv-val");
    }
    let _ = std::fs::remove_dir_all(tmp);
}

#[test]
fn native_llvm_float_to_int_conversion_rejects_mismatched_shapes() {
    let ll = r#"
target triple = "spirv-unknown-vulkan1.2"

define void @k(ptr addrspace(1) %in, ptr addrspace(1) %out) {
entry:
  %v = load <2 x float>, ptr addrspace(1) %in, align 8
  %bad = fptoui <2 x float> %v to i32
  store i32 %bad, ptr addrspace(1) %out, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2*", !"air.arg_name", !"in"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint*", !"air.arg_name", !"out"}
"#;
    let tmp = std::env::temp_dir().join(format!(
        "metal2vulkan_native_float_to_int_mismatch_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&tmp);
    let error = crate::translate_sanitized_native(ll, Stage::Kernel, &tmp)
        .expect_err("mismatched float-to-integer shapes must not translate");
    assert!(
        error.contains("float-to-integer conversion needs matching float-to-integer shapes"),
        "{error}"
    );
    let _ = std::fs::remove_dir_all(tmp);
}
