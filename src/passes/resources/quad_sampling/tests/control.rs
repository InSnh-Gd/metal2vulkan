use super::*;

#[test]
fn derivatives_stay_in_the_uniform_branch_that_contains_the_sample() {
    let Some(module) = assemble(&format!(
        "{PREAMBLE}
OpName %then \"then_block\"
OpName %else \"else_block\"
OpName %merge \"merge_block\"
OpName %varying \"varying_value\"
%main = OpFunction %void None %fn
%entry = OpLabel
%pos = OpLoad %v4float %position
%varying = OpCompositeExtract %float %pos 0
%condition = OpFOrdGreaterThan %bool %varying %float_0
OpSelectionMerge %merge None
OpBranchConditional %condition %then %else
%then = OpLabel
%sampled = OpLoad %sampled_type %sampled_var
%color = OpImageSampleImplicitLod %v4float %sampled %coord
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
OpReturn
OpFunctionEnd
"
    )) else {
        return;
    };
    let main = named_id(&module, "entry");
    let varying = named_id(&module, "varying_value");
    let lowered = run(module.clone(), &[(main, varying)]).unwrap();
    validate(&lowered);
    assert_eq!(
        has_derivatives(&lowered, main, named_id(&lowered, "then_block")),
        (true, true)
    );
    for block in ["entry_block", "else_block", "merge_block"] {
        assert_eq!(
            has_derivatives(&lowered, main, named_id(&lowered, block)),
            (false, false),
            "derivatives were hoisted into {block}"
        );
    }
    let hoisted = run(module, &[]).unwrap();
    validate(&hoisted);
    assert_eq!(
        has_derivatives(&hoisted, main, named_id(&hoisted, "entry_block")),
        (true, true)
    );
}

#[test]
fn derivatives_remain_inside_a_uniform_loop_body() {
    let Some(module) = assemble(&format!(
        "{PREAMBLE}
OpName %header \"header\"
OpName %body \"body\"
OpName %continue \"continue\"
OpName %merge \"merge_block\"
OpName %varying \"varying_value\"
%main = OpFunction %void None %fn
%entry = OpLabel
%pos = OpLoad %v4float %position
%varying = OpCompositeExtract %float %pos 0
%condition = OpFOrdGreaterThan %bool %varying %float_0
OpBranch %header
%header = OpLabel
OpLoopMerge %merge %continue None
OpBranchConditional %condition %body %merge
%body = OpLabel
%sampled = OpLoad %sampled_type %sampled_var
%color = OpImageSampleImplicitLod %v4float %sampled %coord
OpBranch %continue
%continue = OpLabel
OpBranch %header
%merge = OpLabel
OpReturn
OpFunctionEnd
"
    )) else {
        return;
    };
    let main = named_id(&module, "entry");
    let varying = named_id(&module, "varying_value");
    let lowered = run(module, &[(main, varying)]).unwrap();
    validate(&lowered);
    assert_eq!(
        has_derivatives(&lowered, main, named_id(&lowered, "body")),
        (true, true)
    );
    assert_eq!(
        has_derivatives(&lowered, main, named_id(&lowered, "entry_block")),
        (false, false)
    );
}

#[test]
fn derivatives_remain_inside_an_unannotated_induction_loop() {
    let Some(module) = assemble(&format!(
        "{PREAMBLE}
OpName %body \"sample_body\"
%float_1 = OpConstant %float 1
%float_2 = OpConstant %float 2
%main = OpFunction %void None %fn
%entry = OpLabel
OpBranch %header
%header = OpLabel
%iteration = OpPhi %float %float_0 %entry %next %continue
%again = OpFOrdLessThan %bool %iteration %float_2
OpLoopMerge %merge %continue None
OpBranchConditional %again %body %merge
%body = OpLabel
%sampled = OpLoad %sampled_type %sampled_var
%color = OpImageSampleImplicitLod %v4float %sampled %coord
OpBranch %continue
%continue = OpLabel
%next = OpFAdd %float %iteration %float_1
OpBranch %header
%merge = OpLabel
OpReturn
OpFunctionEnd
"
    )) else {
        return;
    };
    let main = named_id(&module, "entry");
    let body = named_id(&module, "sample_body");
    let lowered = run(module, &[]).unwrap();
    validate(&lowered);
    assert_eq!(has_derivatives(&lowered, main, body), (true, true));
    assert_eq!(
        has_derivatives(&lowered, main, named_id(&lowered, "entry_block")),
        (false, false)
    );
}

#[test]
fn helper_sample_is_lowered_at_the_helper_site_not_hoisted_to_the_caller() {
    let source = format!(
        "{PREAMBLE}
OpName %then \"then_block\"
OpName %else \"else_block\"
OpName %merge \"merge_block\"
OpName %helper \"helper\"
OpName %helper_entry \"helper_entry\"
%main = OpFunction %void None %fn
%entry = OpLabel
%flat = OpLoad %float %flat_input
%condition = OpFOrdGreaterThan %bool %flat %float_0
OpSelectionMerge %merge None
OpBranchConditional %condition %then %else
%then = OpLabel
%call = OpFunctionCall %void %helper
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
OpReturn
OpFunctionEnd
%helper = OpFunction %void None %fn
%helper_entry = OpLabel
%sampled = OpLoad %sampled_type %sampled_var
%color = OpImageSampleImplicitLod %v4float %sampled %coord
OpReturn
OpFunctionEnd
"
    );
    let Some(module) = assemble(&source) else {
        return;
    };
    let main = named_id(&module, "entry");
    let helper = named_id(&module, "helper");
    let lowered = run(module.clone(), &[]).unwrap();
    validate(&lowered);
    assert_eq!(
        has_derivatives(&lowered, helper, named_id(&lowered, "helper_entry")),
        (true, true)
    );
    assert_eq!(
        has_derivatives(&lowered, main, named_id(&lowered, "entry_block")),
        (false, false)
    );
    assert_eq!(
        has_derivatives(&lowered, main, named_id(&lowered, "then_block")),
        (false, false)
    );
}

#[test]
fn mixed_helper_call_sites_get_independent_derivative_placements() {
    let source = format!(
        "{PREAMBLE}
OpName %uniform_arm \"uniform_arm\"
OpName %varying_arm \"varying_arm\"
OpName %varying_call \"varying_call\"
OpName %varying_skip \"varying_skip\"
OpName %merge \"merge_block\"
OpName %helper \"helper\"
OpName %helper_entry \"helper_entry\"
%main = OpFunction %void None %fn
%entry = OpLabel
%flat = OpLoad %float %flat_input
%flat_condition = OpFOrdGreaterThan %bool %flat %float_0
OpSelectionMerge %merge None
OpBranchConditional %flat_condition %uniform_arm %varying_arm
%uniform_arm = OpLabel
%uniform_call = OpFunctionCall %void %helper
OpBranch %merge
%varying_arm = OpLabel
%pos = OpLoad %v4float %position
%varying = OpCompositeExtract %float %pos 0
%varying_cond = OpFOrdGreaterThan %bool %varying %float_0
OpSelectionMerge %varying_merge None
OpBranchConditional %varying_cond %varying_call %varying_skip
%varying_call = OpLabel
%varying_call_result = OpFunctionCall %void %helper
OpBranch %varying_merge
%varying_skip = OpLabel
OpBranch %varying_merge
%varying_merge = OpLabel
OpBranch %merge
%merge = OpLabel
OpReturn
OpFunctionEnd
%helper = OpFunction %void None %fn
%helper_entry = OpLabel
%sampled = OpLoad %sampled_type %sampled_var
%color = OpImageSampleImplicitLod %v4float %sampled %coord
OpReturn
OpFunctionEnd
"
    );
    let Some(module) = assemble(&source) else {
        return;
    };
    let mut ctx = Ctx::with_options_and_sidecar(
        module,
        crate::emit_sidecar::EmitSidecar::default(),
        Stage::Fragment,
        TransformOptions::default(),
    );
    let main = named_id(&ctx.module, "entry");
    let main_index = function_index(&ctx.module, main);
    super::fragment_control::prepare_fragment_control(&mut ctx, main_index).unwrap();
    lower_argument_implicit_lod(&mut ctx).unwrap();
    ctx.module.types_global_values.append(&mut ctx.new_globals);
    validate(&ctx.module);
    assert_eq!(
        has_derivatives(&ctx.module, main, named_id(&ctx.module, "varying_arm")),
        (true, true)
    );
    assert_eq!(
        has_derivatives(&ctx.module, main, named_id(&ctx.module, "uniform_arm")),
        (true, true),
        "the uniform clone must not be rejected because its sibling call site is nonuniform"
    );
}

#[test]
fn fragment_lowering_leaves_a_compute_entry_without_derivatives() {
    let source = r#"
OpCapability Shader
OpCapability ShaderNonUniform
OpCapability ComputeDerivativeGroupQuadsKHR
OpExtension "SPV_KHR_compute_shader_derivatives"
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %sampled_var %table
OpEntryPoint GLCompute %compute_main "compute" %sampled_var %table
OpExecutionMode %main OriginUpperLeft
OpExecutionMode %compute_main LocalSize 2 2 1
OpExecutionMode %compute_main DerivativeGroupQuadsKHR
OpDecorate %sampled_var DescriptorSet 0
OpDecorate %sampled_var Binding 32
OpDecorate %table DescriptorSet 0
OpDecorate %table Binding 672
OpDecorate %table_type Block
OpDecorate %table_words ArrayStride 4
OpMemberDecorate %table_type 0 Offset 0
OpDecorate %sampled_fragment NonUniform
OpDecorate %sampled_compute NonUniform
OpName %main "entry"
OpName %fragment_entry "fragment_entry"
OpName %compute_main "compute_main"
OpName %compute_entry "compute_entry"
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%v2float = OpTypeVector %float 2
%v4float = OpTypeVector %float 4
%image = OpTypeImage %float 2D 0 0 0 1 Unknown
%sampled_type = OpTypeSampledImage %image
%sampled_ptr = OpTypePointer UniformConstant %sampled_type
%table_words = OpTypeRuntimeArray %uint
%table_type = OpTypeStruct %table_words
%table_ptr = OpTypePointer StorageBuffer %table_type
%float_0 = OpConstant %float 0
%coord = OpConstantComposite %v2float %float_0 %float_0
%sampled_var = OpVariable %sampled_ptr UniformConstant
%table = OpVariable %table_ptr StorageBuffer
%main = OpFunction %void None %fn
%fragment_entry = OpLabel
%sampled_fragment = OpLoad %sampled_type %sampled_var
%fragment_color = OpImageSampleImplicitLod %v4float %sampled_fragment %coord
OpReturn
OpFunctionEnd
%compute_main = OpFunction %void None %fn
%compute_entry = OpLabel
%sampled_compute = OpLoad %sampled_type %sampled_var
%compute_color = OpImageSampleImplicitLod %v4float %sampled_compute %coord
OpReturn
OpFunctionEnd
"#;
    let Some(module) = assemble(source) else {
        return;
    };
    let fragment = named_id(&module, "entry");
    let compute = named_id(&module, "compute_main");
    let lowered = run(module, &[]).unwrap();
    validate(&lowered);
    assert_eq!(
        has_derivatives(&lowered, fragment, named_id(&lowered, "fragment_entry")),
        (true, true)
    );
    let compute_index = function_index(&lowered, compute);
    let compute_block = block_index(&lowered, compute, named_id(&lowered, "compute_entry"));
    let compute_body = &lowered.functions[compute_index].blocks[compute_block].instructions;
    assert!(compute_body
        .iter()
        .any(|instruction| instruction.class.opcode == Op::ImageSampleImplicitLod));
    assert!(compute_body
        .iter()
        .all(|instruction| { !matches!(instruction.class.opcode, Op::DPdx | Op::DPdy) }));
}
