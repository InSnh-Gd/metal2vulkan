use metal2vulkan::passes::Stage;
use metal2vulkan::reflect::{
    ResourceBinding, ResourceKind, SamplerCompareFunction, ShaderReflection,
};

const STATIC_NEVER: u64 = 34_901_797_601_017_929;
const STATIC_ALWAYS: u64 = 34_901_797_600_952_393;

#[derive(Clone, Copy)]
enum SamplerSource {
    Direct,
    Static(u64),
}

impl SamplerSource {
    fn operand(self) -> &'static str {
        match self {
            Self::Direct => "%sampler",
            Self::Static(_) => "@__air_sampler_state",
        }
    }
}

fn source(sampler: SamplerSource, ordinary: bool, comparison: bool) -> String {
    let (static_state, sampler_argument, sampler_metadata) = match sampler {
        SamplerSource::Direct => (
            String::new(),
            ", ptr addrspace(2) %sampler, ",
            r#"!5 = !{i32 2, !"air.sampler", !"air.location_index", i32 0, i32 1}"#,
        ),
        SamplerSource::Static(words) => (
            format!(
                "@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {words}, i64 0], align 8\n"
            ),
            ", ",
            "",
        ),
    };
    let (parameter_metadata, out_index, position_index, static_metadata) = match sampler {
        SamplerSource::Direct => ("!3, !4, !5, !6, !7", 3, 4, ""),
        SamplerSource::Static(_) => ("!3, !4, !6, !7", 2, 3, "\n!air.sampler_states = !{!8}\n!8 = !{!\"air.sampler_state\", ptr addrspace(2) @__air_sampler_state}"),
    };
    let ordinary_ir = if ordinary {
        format!(
            r#"  %ordinary = call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %color, ptr addrspace(2) {sampler_operand}, <2 x float> <float 0.25, float 0.75>, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %ordinary4 = extractvalue {{ <4 x float>, i8 }} %ordinary, 0
  %ordinary_value = extractelement <4 x float> %ordinary4, i32 0
"#,
            sampler_operand = sampler.operand()
        )
    } else {
        String::new()
    };
    let comparison_ir = if comparison {
        format!(
            r#"  %comparison = call {{ float, i8 }} @air.sample_compare_depth_2d.f32(ptr addrspace(1) %depth, ptr addrspace(2) {sampler_operand}, i32 1, <2 x float> <float 0.25, float 0.75>, float 0.5, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.0, float 0.0, i32 0)
  %comparison_value = extractvalue {{ float, i8 }} %comparison, 0
"#,
            sampler_operand = sampler.operand()
        )
    } else {
        String::new()
    };
    let result = match (ordinary, comparison) {
        (true, true) => "  %result = fadd float %ordinary_value, %comparison_value\n",
        (true, false) => "  %result = fadd float %ordinary_value, 0.0\n",
        (false, true) => "  %result = fadd float %comparison_value, 0.0\n",
        (false, false) => unreachable!(),
    };
    format!(
        r#"target triple = "air64-apple-macosx"
{static_state}define void @sampler_usage(ptr addrspace(1) %color, ptr addrspace(1) %depth{sampler_argument}ptr addrspace(1) %out, i32 %i) {{
entry:
{ordinary_ir}{comparison_ir}{result}  store float %result, ptr addrspace(1) %out, align 4
  ret void
}}
declare {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
declare {{ float, i8 }} @air.sample_compare_depth_2d.f32(ptr addrspace(1), ptr addrspace(2), i32, <2 x float>, float, i1, <2 x i32>, i1, float, float, i32)
!air.kernel = !{{!0}}{static_metadata}
!0 = !{{ptr @sampler_usage, !1, !2}}
!1 = !{{}}
!2 = !{{{parameter_metadata}}}
!3 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>"}}
!4 = !{{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.sample", !"air.arg_type_name", !"depth2d<float, sample>"}}
{sampler_metadata}
!6 = !{{i32 {out_index}, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float*"}}
!7 = !{{i32 {position_index}, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint"}}
"#
    )
}

fn translate(label: &str, source: &str) -> (Vec<u8>, ShaderReflection, String) {
    let directory = std::env::temp_dir().join(format!(
        "metal2vulkan-sampler-usage-{}-{label}",
        std::process::id()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let (spirv, reflection) = metal2vulkan::translate_sanitized_native_reflected_unvalidated(
        source,
        Stage::Kernel,
        &directory,
        Default::default(),
        None,
    )
    .unwrap_or_else(|error| panic!("{label}: {error}"));
    reflection
        .validate_descriptor_abi()
        .unwrap_or_else(|error| panic!("{label}: {error}"));
    metal2vulkan::tools::spirv_val_bytes(&spirv, &directory)
        .unwrap_or_else(|error| panic!("{label}: {error}"));
    let assembly = metal2vulkan::disassemble(&spirv).unwrap();
    std::fs::remove_dir_all(directory).unwrap();
    (spirv, reflection, assembly)
}

fn sampler(reflection: &ShaderReflection) -> &ResourceBinding {
    reflection
        .bindings
        .iter()
        .find(|binding| {
            matches!(
                binding.kind,
                ResourceKind::Sampler
                    | ResourceKind::EmbeddedArgBufferSampler
                    | ResourceKind::StaticSampler
            )
        })
        .expect("one Metal sampler")
}

fn assert_binding(assembly: &str, binding: u32, present: bool) {
    assert_eq!(
        assembly.contains(&format!("Binding {binding}")),
        present,
        "{assembly}"
    );
}

#[test]
fn direct_sampler_mixed_ordinary_and_comparison_keeps_both_representations() {
    let source = source(SamplerSource::Direct, true, true);
    let (_, reflection, assembly) = translate("direct-mixed", &source);
    let sampler = sampler(&reflection);
    assert_eq!(sampler.descriptor.unwrap().binding, 160);
    assert_eq!(sampler.comparison_descriptor.unwrap().binding, 160 + 576);
    assert!(assembly.contains("OpImageSampleExplicitLod"), "{assembly}");
    assert!(
        assembly.contains("OpImageSampleDrefExplicitLod"),
        "{assembly}"
    );
    assert_binding(&assembly, 160, true);
    assert_binding(&assembly, 736, true);
}

#[test]
fn repeated_comparison_uses_share_one_descriptor_per_sampler() {
    for ordinary in [false, true] {
        let input = source(SamplerSource::Direct, ordinary, true).replace(
            "  %comparison_value = extractvalue { float, i8 } %comparison, 0",
            r#"  %first = extractvalue { float, i8 } %comparison, 0
  %second = call { float, i8 } @air.sample_compare_depth_2d.f32(ptr addrspace(1) %depth, ptr addrspace(2) %sampler, i32 1, <2 x float> <float 0.75, float 0.25>, float 0.25, i1 true, <2 x i32> zeroinitializer, i1 true, float 0.0, float 0.0, i32 0)
  %next = extractvalue { float, i8 } %second, 0
  %comparison_value = fadd float %first, %next"#,
        );
        let (_, reflection, assembly) = translate("repeated-comparison", &input);
        assert_eq!(
            assembly
                .lines()
                .filter(|line| line.ends_with(" Binding 736"))
                .count(),
            1,
            "each sampler representation has one descriptor: {assembly}"
        );
        let sampler = sampler(&reflection);
        let comparison = sampler
            .comparison_descriptor
            .unwrap_or(sampler.descriptor.unwrap());
        assert_eq!(comparison.binding, 736);
        assert_eq!(assembly.matches("OpImageSampleDrefExplicitLod").count(), 2);
    }
}

fn array_source(element: u32) -> String {
    source(SamplerSource::Direct, true, true)
        .replacen(
            ", ptr addrspace(2) %sampler, ",
            ", ptr byval([2 x ptr addrspace(2)]) %samplers, ",
            1,
        )
        .replace(
            "entry:\n",
            &format!(
                "entry:\n  %slot = getelementptr inbounds [2 x ptr addrspace(2)], ptr %samplers, i32 0, i32 {element}\n  %sampler = load ptr addrspace(2), ptr %slot, align 8\n"
            ),
        )
        .replace(
            r#"!5 = !{i32 2, !"air.sampler", !"air.location_index", i32 0, i32 1}"#,
            r#"!5 = !{i32 2, !"air.sampler", !"air.location_index", i32 0, i32 2}"#,
        )
}

#[test]
fn direct_sampler_array_slot_preserves_normal_and_comparison_bindings() {
    let (_, reflection, assembly) = translate("direct-array-mixed", &array_source(1));
    let slot_binding = reflection
        .bindings
        .iter()
        .find(|row| row.kind == ResourceKind::Sampler && row.metal_index == 1)
        .expect("slot 1 reflection row");
    assert_eq!(slot_binding.param_index, Some(2));
    assert_eq!(slot_binding.descriptor.unwrap().binding, 161);
    assert_eq!(slot_binding.descriptor.unwrap().count, 1);
    assert_eq!(slot_binding.comparison_descriptor.unwrap().binding, 737);
    assert_eq!(slot_binding.comparison_descriptor.unwrap().count, 1);
    assert_binding(&assembly, 161, true);
    assert_binding(&assembly, 737, true);
    assert_binding(&assembly, 160, false);
    assert_binding(&assembly, 736, false);
    assert!(assembly.contains("OpImageSampleExplicitLod"), "{assembly}");
    assert!(
        assembly.contains("OpImageSampleDrefExplicitLod"),
        "{assembly}"
    );
}

#[test]
fn direct_sampler_array_refuses_oob_and_dynamic_indices() {
    for bad_ir in [
        array_source(2),
        array_source(1).replace(
            "i32 0, i32 1\n  %sampler = load",
            "i32 0, i32 %i\n  %sampler = load",
        ),
    ] {
        let dir = std::env::temp_dir().join(format!("m2v-bad-sampler-arr-{}", std::process::id()));
        let res = metal2vulkan::translate_sanitized_native(&bad_ir, Stage::Kernel, &dir);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(res.is_err(), "unproven sampler array slot must fail loudly");
    }
}

#[test]
fn direct_sampler_array_uses_selected_slot_coordinate_flag() {
    let dir = std::env::temp_dir().join(format!("m2v-sampler-arr-coord-{}", std::process::id()));
    let (bytes, reflection) = metal2vulkan::translate_sanitized_native_reflected_unvalidated(
        &array_source(1),
        Stage::Kernel,
        &dir,
        metal2vulkan::passes::TransformOptions {
            normalized_sampler_coordinates: true,
            ..Default::default()
        },
        None,
    )
    .expect("direct sampler array coordinate normalization");
    metal2vulkan::tools::spirv_val_bytes(&bytes, &dir).expect("valid SPIR-V");
    let assembly = metal2vulkan::disassemble(&bytes).unwrap();
    assert_binding(&assembly, 674, true);
    assert!(assembly.contains("OpImageQuerySizeLod"), "{assembly}");
    let flag_var = assembly
        .lines()
        .find_map(|line| {
            let cols: Vec<_> = line.split_whitespace().collect();
            (cols.len() == 4 && cols[0] == "OpDecorate" && cols[2] == "Binding" && cols[3] == "674")
                .then(|| cols[1])
        })
        .expect("flag metadata variable");
    let const_ones: Vec<_> = assembly
        .lines()
        .filter_map(|line| {
            let cols: Vec<_> = line.split_whitespace().collect();
            (cols.len() == 5 && cols[2] == "OpConstant" && cols[4] == "1").then(|| cols[0])
        })
        .collect();
    assert!(
        assembly.lines().any(|line| {
            let cols: Vec<_> = line.split_whitespace().collect();
            cols.len() == 7
                && cols[2] == "OpAccessChain"
                && cols[4] == flag_var
                && const_ones.contains(&cols[6])
        }),
        "slot 1 sampler must read coordinate flag word 1: {assembly}"
    );
    let flags_row = reflection
        .bindings
        .iter()
        .find(|row| row.descriptor.is_some_and(|loc| loc.binding == 674))
        .expect("coordinate flag reflection row");
    assert_eq!(
        flags_row.declared_size,
        Some(if reflection.reflection_version >= 65 {
            384
        } else {
            128
        })
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn direct_comparison_only_sampler_reports_the_comparison_binding_as_primary() {
    let source = source(SamplerSource::Direct, false, true);
    let (_, reflection, assembly) = translate("direct-comparison", &source);
    let sampler = sampler(&reflection);
    assert_eq!(sampler.descriptor.unwrap().binding, 736);
    assert!(sampler.comparison_descriptor.is_none());
    assert!(
        assembly.contains("OpImageSampleDrefExplicitLod"),
        "{assembly}"
    );
    assert_binding(&assembly, 160, false);
    assert_binding(&assembly, 736, true);
}

#[test]
fn direct_ordinary_only_sampler_keeps_one_representation() {
    let source = source(SamplerSource::Direct, true, false);
    let (_, reflection, assembly) = translate("direct-ordinary", &source);
    let sampler = sampler(&reflection);
    assert_eq!(sampler.descriptor.unwrap().binding, 160);
    assert!(sampler.comparison_descriptor.is_none());
    assert!(assembly.contains("OpImageSampleExplicitLod"), "{assembly}");
    assert!(
        !assembly.contains("OpImageSampleDrefExplicitLod"),
        "{assembly}"
    );
    assert_binding(&assembly, 160, true);
    assert_binding(&assembly, 736, false);
}

#[test]
fn constexpr_sampler_mixed_never_and_always_use_the_comparison_representation() {
    for (compare, label) in [
        (SamplerCompareFunction::Never, "never"),
        (SamplerCompareFunction::Always, "always"),
    ] {
        let words = match compare {
            SamplerCompareFunction::Never => STATIC_NEVER,
            SamplerCompareFunction::Always => STATIC_ALWAYS,
            _ => unreachable!(),
        };
        let source = source(SamplerSource::Static(words), true, true);
        let (_, reflection, assembly) = translate(&format!("static-{label}"), &source);
        let sampler = sampler(&reflection);
        assert_eq!(sampler.static_sampler.unwrap().compare_function, compare);
        assert_eq!(sampler.descriptor.unwrap().binding, 160);
        assert_eq!(sampler.comparison_descriptor.unwrap().binding, 736);
        assert_binding(&assembly, 160, true);
        assert_binding(&assembly, 736, true);
    }
}

#[test]
fn constexpr_comparison_only_sampler_keeps_only_the_comparison_representation() {
    let source = source(SamplerSource::Static(STATIC_NEVER), false, true);
    let (_, reflection, assembly) = translate("static-comparison", &source);
    let sampler = sampler(&reflection);
    assert_eq!(
        sampler.static_sampler.unwrap().compare_function,
        SamplerCompareFunction::Never
    );
    assert_eq!(sampler.descriptor.unwrap().binding, 736);
    assert!(sampler.comparison_descriptor.is_none());
    assert_binding(&assembly, 160, false);
    assert_binding(&assembly, 736, true);
}
