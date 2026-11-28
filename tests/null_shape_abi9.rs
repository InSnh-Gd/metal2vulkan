use metal2vulkan::{
    passes::{Stage, TransformOptions},
    reflect::ResourceKind,
};
use std::{path::PathBuf, process::Command};

fn translate(
    body: &str,
    declarations: &str,
    label: &str,
) -> (String, metal2vulkan::reflect::ShaderReflection) {
    translate_with_sampler(body, declarations, label, false)
}

fn translate_with_sampler(
    body: &str,
    declarations: &str,
    label: &str,
    sampler: bool,
) -> (String, metal2vulkan::reflect::ShaderReflection) {
    let source = format!(
        r#"target triple = "spirv-unknown-vulkan1.2"
define void @main_kernel(ptr addrspace(1) %out) {{
entry:
{body}
  ret void
}}
{declarations}
!air.kernel = !{{!0}}
!0 = !{{ptr @main_kernel, !1, !2}}
!1 = !{{}}
!2 = !{{!3}}
!3 = !{{i32 0, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint4", !"air.arg_name", !"out"}}
"#
    );
    let source = if sampler {
        source.replace("%out) {", "%out, ptr addrspace(2) %sampler) {")
            .replace("!2 = !{!3}", "!2 = !{!3, !4}")
            + "\n!4 = !{i32 1, !\"air.sampler\", !\"air.location_index\", i32 0, i32 1, !\"air.arg_type_name\", !\"sampler\", !\"air.arg_name\", !\"sampler\"}\n"
    } else if label.starts_with("bound_") {
        source.replace("%out) {", "%out, ptr addrspace(1) %bound) {")
            .replace("!2 = !{!3}", "!2 = !{!3, !4}")
            + "\n!4 = !{i32 1, !\"air.texture\", !\"air.location_index\", i32 0, i32 1, !\"air.read\", !\"air.arg_type_name\", !\"texture2d<float, read>\", !\"air.arg_name\", !\"bound\"}\n"
    } else {
        source
    };
    let dir: PathBuf =
        std::env::temp_dir().join(format!("nullshape_{}_{}", std::process::id(), label));
    std::fs::create_dir_all(&dir).unwrap();
    let (bytes, reflection) = metal2vulkan::translate_sanitized_native_reflected(
        &source,
        Stage::Kernel,
        &dir,
        TransformOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{label}: {e}"));
    let path = dir.join("shader.spv");
    std::fs::write(&path, bytes).unwrap();
    let output = Command::new("spirv-dis").arg(&path).output().unwrap();
    assert!(output.status.success());
    (String::from_utf8(output.stdout).unwrap(), reflection)
}

#[test]
fn null_multisample_read_keeps_exact_type_and_sample_operand() {
    let (spv, reflection) = translate("  %tex = call ptr addrspace(1) @air.get_null_texture_2d_ms()\n  %read = call <4 x float> @air.read_texture_2d_ms.v4f32(ptr addrspace(1) %tex, <2 x i32> zeroinitializer, i32 0, i32 1)\n  store <4 x float> %read, ptr addrspace(1) %out", "declare ptr addrspace(1) @air.get_null_texture_2d_ms()\ndeclare <4 x float> @air.read_texture_2d_ms.v4f32(ptr addrspace(1), <2 x i32>, i32, i32)", "ms");
    assert!(spv.contains("2D 0 0 1 1 Unknown"), "{spv}");
    assert!(
        spv.contains("OpImageFetch") && spv.contains("Sample"),
        "{spv}"
    );
    let tables = reflection.argument_resource_tables.unwrap();
    assert_eq!(tables.version, 9);
    assert_eq!(tables.null_shapes, vec![0x81]);
    assert!(!spv.contains("Binding 672"));
    let metadata = reflection
        .bindings
        .iter()
        .find(|b| b.kind == ResourceKind::StageResourceMetadata)
        .unwrap();
    assert_eq!(metadata.declared_size, Some(384));
}

#[test]
fn null_texel_fetch_uses_buffer_image_without_lod() {
    let (spv, reflection) = translate("  %tex = call ptr addrspace(1) @air.get_null_texture_buffer()\n  %read = call <4 x float> @air.read_texture_buffer.v4f32(ptr addrspace(1) %tex, i32 0, i32 1)\n  store <4 x float> %read, ptr addrspace(1) %out", "declare ptr addrspace(1) @air.get_null_texture_buffer()\ndeclare <4 x float> @air.read_texture_buffer.v4f32(ptr addrspace(1), i32, i32)", "texel");
    assert!(spv.contains("Buffer 0 0 0 1 Unknown"), "{spv}");
    let fetch = spv
        .lines()
        .find(|line| line.contains("OpImageFetch"))
        .unwrap();
    assert!(!fetch.contains("Lod"), "{fetch}");
    assert_eq!(
        reflection.argument_resource_tables.unwrap().null_shapes,
        vec![0x204]
    );
    assert!(spv.contains("Binding 1"));
}

#[test]
fn null_storage_texel_write_is_typed_and_guarded() {
    let (spv, reflection) = translate("  %tex = call ptr addrspace(1) @air.get_null_texture_buffer_1d()\n  call void @air.write_texture_buffer_1d.u.v4i32(ptr addrspace(1) %tex, i32 7, <4 x i32> <i32 1, i32 2, i32 3, i32 4>, i32 2)", "declare ptr addrspace(1) @air.get_null_texture_buffer_1d()\ndeclare void @air.write_texture_buffer_1d.u.v4i32(ptr addrspace(1), i32, <4 x i32>, i32)", "texel_write");
    assert!(spv.contains("Buffer 0 0 0 2 R32ui"), "{spv}");
    assert!(
        spv.contains("OpImageWrite") && spv.contains("OpBranchConditional"),
        "{spv}"
    );
    assert_eq!(
        reflection.argument_resource_tables.unwrap().null_shapes,
        vec![0x314]
    );
}

#[test]
fn late_lower_sorted_texel_shape_relocates_previous_access() {
    let (spv, reflection) = translate("  %uint_tex = call ptr addrspace(1) @air.get_null_texture_buffer_1d()\n  %uint_read = call <4 x i32> @air.read_texture_buffer_1d.u.v4i32(ptr addrspace(1) %uint_tex, i32 1, i32 1)\n  store <4 x i32> %uint_read, ptr addrspace(1) %out\n  %float_tex = call ptr addrspace(1) @air.get_null_texture_buffer_1d()\n  %float_read = call <4 x float> @air.read_texture_buffer_1d.v4f32(ptr addrspace(1) %float_tex, i32 2, i32 1)\n  store <4 x float> %float_read, ptr addrspace(1) %out", "declare ptr addrspace(1) @air.get_null_texture_buffer_1d()\ndeclare <4 x i32> @air.read_texture_buffer_1d.u.v4i32(ptr addrspace(1), i32, i32)\ndeclare <4 x float> @air.read_texture_buffer_1d.v4f32(ptr addrspace(1), i32, i32)", "sorted_texels");
    assert_eq!(
        reflection.argument_resource_tables.unwrap().null_shapes,
        vec![0x204, 0x214]
    );
    let remaps = spv
        .lines()
        .filter(|line| {
            line.contains("OpAccessChain %_ptr_StorageBuffer_uint")
                && (line.contains("%uint_32") || line.contains("%uint_33"))
        })
        .collect::<Vec<_>>();
    assert_eq!(remaps.len(), 2, "{spv}");
    assert!(
        remaps[0].contains("%uint_33"),
        "first Uint use must refer to final global registry slot 1: {spv}"
    );
    assert!(
        remaps[1].contains("%uint_32"),
        "later Float use must refer to final slot 0: {spv}"
    );
}

#[test]
fn explicit_is_null_select_is_a_boolean_predicate() {
    let (spv, _) = translate("  %condition_word = load i32, ptr addrspace(1) %out\n  %condition = icmp ne i32 %condition_word, 0\n  %a = call ptr addrspace(1) @air.get_null_texture_2d()\n  %b = call ptr addrspace(1) @air.get_null_texture_2d()\n  %selected = select i1 %condition, ptr addrspace(1) %a, ptr addrspace(1) %b\n  %null = call i1 @air.is_null_texture_2d(ptr addrspace(1) %selected)\n  %word = zext i1 %null to i32\n  store i32 %word, ptr addrspace(1) %out", "declare ptr addrspace(1) @air.get_null_texture_2d()\ndeclare i1 @air.is_null_texture_2d(ptr addrspace(1))", "isnull_select");
    assert!(
        spv.contains("OpSelect %bool") || spv.contains("OpConstantTrue %bool"),
        "{spv}"
    );
    assert!(!spv.contains("air.is_null_texture"));
    assert!(
        !spv.contains("OpCapability RuntimeDescriptorArray"),
        "{spv}"
    );
    assert!(!spv.contains("Binding 674"), "{spv}");
}

#[test]
fn bound_image_is_null_is_false() {
    let (spv, _) = translate("  %null = call i1 @air.is_null_texture_2d(ptr addrspace(1) %bound)\n  %word = zext i1 %null to i32\n  store i32 %word, ptr addrspace(1) %out", "declare i1 @air.is_null_texture_2d(ptr addrspace(1))", "bound_false");
    assert!(spv.contains("OpConstantFalse %bool"), "{spv}");
}

#[test]
fn selected_null_and_bound_image_follow_the_selected_value() {
    let (spv, _) = translate("  %condition_word = load i32, ptr addrspace(1) %out\n  %condition = icmp ne i32 %condition_word, 0\n  %null_image = call ptr addrspace(1) @air.get_null_texture_2d()\n  %selected = select i1 %condition, ptr addrspace(1) %null_image, ptr addrspace(1) %bound\n  %null = call i1 @air.is_null_texture_2d(ptr addrspace(1) %selected)\n  %word = zext i1 %null to i32\n  store i32 %word, ptr addrspace(1) %out", "declare ptr addrspace(1) @air.get_null_texture_2d()\ndeclare i1 @air.is_null_texture_2d(ptr addrspace(1))", "bound_select");
    assert!(
        spv.lines()
            .any(|line| line.contains("OpSelect %bool") && line.contains("%true %false")),
        "{spv}"
    );
}

#[test]
fn phi_nullness_has_matching_incoming_control_edges() {
    let (spv, _) = translate("  %condition_word = load i32, ptr addrspace(1) %out\n  %condition = icmp ne i32 %condition_word, 0\n  br i1 %condition, label %left, label %right\nleft:\n  %null_image = call ptr addrspace(1) @air.get_null_texture_2d()\n  br label %join\nright:\n  br label %join\njoin:\n  %selected = phi ptr addrspace(1) [%null_image, %left], [%bound, %right]\n  %null = call i1 @air.is_null_texture_2d(ptr addrspace(1) %selected)\n  %word = zext i1 %null to i32\n  store i32 %word, ptr addrspace(1) %out", "declare ptr addrspace(1) @air.get_null_texture_2d()\ndeclare i1 @air.is_null_texture_2d(ptr addrspace(1))", "bound_phi");
    assert!(
        spv.lines().any(|line| line.contains("OpPhi %bool")
            && line.contains("%true")
            && line.contains("%false")),
        "{spv}"
    );
}

#[test]
fn selected_null_and_bound_fetch_retains_a_zero_result_guard() {
    let (spv, reflection) = translate("  %condition_word = load i32, ptr addrspace(1) %out\n  %condition = icmp ne i32 %condition_word, 0\n  %null_image = call ptr addrspace(1) @air.get_null_texture_2d()\n  %selected = select i1 %condition, ptr addrspace(1) %null_image, ptr addrspace(1) %bound\n  %read = call <4 x float> @air.read_texture_2d.v4f32(ptr addrspace(1) %selected, <2 x i32> zeroinitializer, i32 0, i32 1)\n  store <4 x float> %read, ptr addrspace(1) %out", "declare ptr addrspace(1) @air.get_null_texture_2d()\ndeclare <4 x float> @air.read_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, i32, i32)", "bound_fetch");
    assert!(spv.contains("OpImageFetch"), "{spv}");
    assert!(spv.contains("OpConstantNull %v4float"), "{spv}");
    assert!(spv.contains("OpBranchConditional"), "{spv}");
    assert_eq!(
        reflection.argument_resource_tables.unwrap().null_shapes,
        vec![1]
    );
}

#[test]
fn null_depth_compare_masks_the_real_comparison_result_to_zero() {
    let (spv, reflection) = translate_with_sampler("  %tex = call ptr addrspace(1) @air.get_null_texture_2d()\n  %sample = call { float, i8 } @air.sample_compare_depth_2d.f32(ptr addrspace(1) %tex, ptr addrspace(2) %sampler, i32 1, <2 x float> <float 0.25, float 0.75>, float 0.5, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.0, float 0.0, i32 0)\n  %value = extractvalue { float, i8 } %sample, 0\n  store float %value, ptr addrspace(1) %out", "declare ptr addrspace(1) @air.get_null_texture_2d()\ndeclare { float, i8 } @air.sample_compare_depth_2d.f32(ptr addrspace(1), ptr addrspace(2), i32, <2 x float>, float, i1, <2 x i32>, i1, float, float, i32)", "null_compare", true);
    assert!(spv.contains("OpImageSampleDrefExplicitLod"), "{spv}");
    let definitions = spv
        .lines()
        .filter_map(|line| line.split_once(" = "))
        .map(|(id, instruction)| {
            (
                id.trim(),
                instruction.split_whitespace().collect::<Vec<_>>(),
            )
        })
        .collect::<std::collections::HashMap<_, _>>();
    let stores = spv
        .lines()
        .filter_map(|line| {
            let words = line.split_whitespace().collect::<Vec<_>>();
            (words.first() == Some(&"OpStore")).then_some(words)
        })
        .collect::<Vec<_>>();
    assert_eq!(stores.len(), 1, "{spv}");
    let mut value = stores[0][2];
    for _ in 0..definitions.len() {
        let definition = &definitions[value];
        match definition.as_slice() {
            ["OpCopyObject", _, source] => value = source,
            ["OpCompositeExtract", _, composite, index] => {
                let composite = &definitions[composite];
                assert_eq!(composite[0], "OpCompositeConstruct", "{spv}");
                value = composite[2 + index.parse::<usize>().unwrap()];
            }
            _ => break,
        }
    }
    // Constant folding may erase the select; the scalar actually stored must still be zero.
    assert!(
        matches!(
            definitions[value].as_slice(),
            ["OpConstantNull", "%float"] | ["OpConstant", "%float", "0"]
        ),
        "{spv}"
    );
    assert_eq!(
        reflection.argument_resource_tables.unwrap().null_shapes,
        vec![0x41]
    );
}
