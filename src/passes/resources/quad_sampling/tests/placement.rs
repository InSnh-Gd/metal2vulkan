use super::*;

fn branch_source(coordinate: &str) -> String {
    format!(
        "{PREAMBLE}
OpName %arm \"sample_arm\"
OpName %local_coord \"local_coordinate\"
%main = OpFunction %void None %fn
%entry = OpLabel
%pos = OpLoad %v4float %position
%x = OpCompositeExtract %float %pos 0
%condition = OpFOrdGreaterThan %bool %x %float_0
OpSelectionMerge %merge None
OpBranchConditional %condition %arm %merge
%arm = OpLabel
{coordinate}
%sampled = OpLoad %sampled_type %sampled_var
%color = OpImageSampleImplicitLod %v4float %sampled %local_coord
OpBranch %merge
%merge = OpLabel
OpReturn
OpFunctionEnd
"
    )
}

#[test]
fn branch_local_coordinate_is_recomputed_before_the_varying_branch() {
    let Some(module) = assemble(&branch_source(
        "%local_pos = OpLoad %v4float %position
%xy = OpVectorShuffle %v2float %local_pos %local_pos 0 1
%local_coord = OpFAdd %v2float %xy %xy",
    )) else {
        return;
    };
    let main = named_id(&module, "entry");
    let lowered = run(module, &[]).unwrap();
    validate(&lowered);
    assert_eq!(
        has_derivatives(&lowered, main, named_id(&lowered, "entry_block")),
        (true, true)
    );
    assert_eq!(
        has_derivatives(&lowered, main, named_id(&lowered, "sample_arm")),
        (false, false)
    );
    let entry = &lowered.functions[function_index(&lowered, main)].blocks[0].instructions;
    assert_eq!(
        entry.iter().filter(|i| i.class.opcode == Op::FAdd).count(),
        1
    );
    assert_eq!(
        entry.iter().filter(|i| i.class.opcode == Op::Load).count(),
        2
    );
    let local = named_id(&lowered, "local_coordinate");
    let sample = lowered
        .all_inst_iter()
        .find(|i| i.class.opcode == Op::ImageSampleExplicitLod)
        .unwrap();
    assert_eq!(sample.operands.get(1), Some(&Operand::IdRef(local)));
}

#[test]
fn branch_local_fma_coordinate_is_recomputed_without_moving_the_sample() {
    let source = branch_source(
        "%local_pos = OpLoad %v4float %position
%xy = OpVectorShuffle %v2float %local_pos %local_pos 1 0
%local_coord = OpExtInst %v2float %glsl Fma %xy %xy %coord",
    )
    .replace(
        "OpMemoryModel",
        "%glsl = OpExtInstImport \"GLSL.std.450\"\nOpMemoryModel",
    );
    let module = assemble(&source).expect("SPIR-V assembler is required");
    let main = named_id(&module, "entry");
    let local = named_id(&module, "local_coordinate");
    let lowered = run(module, &[]).unwrap();
    validate(&lowered);
    let definition = &lowered.functions[function_index(&lowered, main)];
    assert!(definition.blocks[0]
        .instructions
        .iter()
        .any(|i| i.class.opcode == Op::ExtInst));
    assert_eq!(
        has_derivatives(&lowered, main, named_id(&lowered, "entry_block")),
        (true, true)
    );
    let arm = block_index(&lowered, main, named_id(&lowered, "sample_arm"));
    assert!(definition.blocks[arm].instructions.iter().any(|i| {
        i.class.opcode == Op::ImageSampleExplicitLod
            && i.operands.get(1) == Some(&Operand::IdRef(local))
    }));
}

#[test]
fn pointer_output_math_is_not_speculated_as_coordinate_arithmetic() {
    for (opcode, output_type) in [("Modf", "%float"), ("Frexp", "%uint")] {
        let source = branch_source(&format!(
            "%fraction = OpExtInst %float %glsl {opcode} %x %integral\n\
             %local_coord = OpCompositeConstruct %v2float %fraction %fraction"
        ))
        .replace(
            "OpMemoryModel",
            "%glsl = OpExtInstImport \"GLSL.std.450\"\nOpMemoryModel",
        )
        .replace(
            "%input_float = OpTypePointer",
            &format!(
                "%out_ptr = OpTypePointer Function {output_type}\n%input_float = OpTypePointer"
            ),
        )
        .replace(
            "%entry = OpLabel",
            "%entry = OpLabel\n%integral = OpVariable %out_ptr Function",
        );
        let module = assemble(&source).expect("SPIR-V assembler is required");
        validate(&module);
        let error = run(module, &[]).unwrap_err();
        assert!(
            error.contains("cannot safely recompute") && error.contains("ExtInst"),
            "{opcode}: {error}"
        );
    }
}

#[test]
fn interpolation_state_is_not_speculated_as_coordinate_arithmetic() {
    for (opcode, extra) in [
        ("InterpolateAtCentroid", ""),
        ("InterpolateAtSample", " %uint_0"),
        ("InterpolateAtOffset", " %coord"),
    ] {
        let source = branch_source(&format!(
            "%part = OpExtInst %float %glsl {opcode} %interpolated{extra}\n\
             %local_coord = OpCompositeConstruct %v2float %part %part"
        ))
        .replace("OpMemoryModel", "OpCapability InterpolationFunction\n%glsl = OpExtInstImport \"GLSL.std.450\"\nOpMemoryModel")
        .replace("\"main\" %flat_input", "\"main\" %interpolated %flat_input")
        .replace("%void = OpTypeVoid", "OpDecorate %interpolated Location 1\n%void = OpTypeVoid")
        .replace("%float_0 = OpConstant", "%uint_0 = OpConstant %uint 0\n%interpolated = OpVariable %input_float Input\n%float_0 = OpConstant");
        let module = assemble(&source).expect("SPIR-V assembler is required");
        validate(&module);
        let error = run(module, &[]).unwrap_err();
        assert!(
            error.contains("cannot safely recompute") && error.contains("ExtInst"),
            "{opcode}: {error}"
        );
    }
}

#[test]
fn an_extinst_opcode_is_interpreted_only_in_its_declared_instruction_set() {
    let source = branch_source("%local_coord = OpExtInst %v2float %glsl Fma %coord %coord %coord")
        .replace(
            "OpMemoryModel",
            "%glsl = OpExtInstImport \"GLSL.std.450\"\nOpMemoryModel",
        );
    let original = assemble(&source).expect("SPIR-V assembler is required");
    validate(&original);
    for name in ["OpenCL.std", "NonSemantic.DebugPrintf", "unknown.math"] {
        let mut module = original.clone();
        let import = module
            .ext_inst_imports
            .iter_mut()
            .find(|i| i.class.opcode == Op::ExtInstImport)
            .unwrap();
        import.operands = vec![Operand::LiteralString(name.into())];
        let error = run(module, &[]).unwrap_err();
        assert!(
            error.contains("cannot safely recompute") && error.contains("ExtInst"),
            "{name}: {error}"
        );
    }
}

#[test]
fn a_dominating_input_load_is_reused_without_speculating_another_load() {
    let source = branch_source("%local_coord = OpVectorShuffle %v2float %pos %pos 0 1");
    let Some(module) = assemble(&source) else {
        return;
    };
    let lowered = run(module, &[]).unwrap();
    validate(&lowered);
    assert_eq!(
        lowered
            .all_inst_iter()
            .filter(|i| i.class.opcode == Op::Load)
            .count(),
        2,
        "only the existing input and sampled-image loads may remain"
    );
}

#[test]
fn recomputed_values_keep_their_no_contraction_decoration() {
    let source = branch_source("%local_coord = OpFAdd %v2float %coord %coord").replace(
        "%void = OpTypeVoid",
        "OpDecorate %local_coord NoContraction\n%void = OpTypeVoid",
    );
    let Some(module) = assemble(&source) else {
        return;
    };
    let lowered = run(module, &[]).unwrap();
    validate(&lowered);
    assert_eq!(
        lowered
            .annotations
            .iter()
            .filter(|i| matches!(
                i.operands.as_slice(),
                [
                    Operand::IdRef(_),
                    Operand::Decoration(Decoration::NoContraction)
                ]
            ))
            .count(),
        2
    );
}

#[test]
fn helper_invocation_state_is_not_treated_as_an_immutable_stage_input() {
    let source = branch_source(
        "%helper_state = OpLoad %bool %helper_input
%factor = OpSelect %float %helper_state %float_0 %float_0
%local_coord = OpCompositeConstruct %v2float %factor %factor",
    ).replace("\"main\" %flat_input", "\"main\" %helper_input %flat_input")
        .replace("%void = OpTypeVoid", "OpDecorate %helper_input BuiltIn HelperInvocation\n%void = OpTypeVoid")
        .replace("%float_0 = OpConstant %float 0", "%input_bool = OpTypePointer Input %bool\n%helper_input = OpVariable %input_bool Input\n%float_0 = OpConstant %float 0");
    let Some(module) = assemble(&source) else {
        return;
    };
    let error = run(module, &[]).unwrap_err();
    assert!(error.contains("cannot safely recompute"), "{error}");
}

#[test]
fn nearest_uniform_dominator_keeps_loop_carried_coordinates_in_their_iteration() {
    let source = format!(
        "{PREAMBLE}
OpName %body \"uniform_body\"
OpName %arm \"sample_arm\"
%float_1 = OpConstant %float 1
%float_2 = OpConstant %float 2
%main = OpFunction %void None %fn
%entry = OpLabel
%pos = OpLoad %v4float %position
%xy = OpVectorShuffle %v2float %pos %pos 0 1
%x = OpCompositeExtract %float %pos 0
%varying = OpFOrdGreaterThan %bool %x %float_0
OpBranch %header
%header = OpLabel
%iteration = OpPhi %float %float_0 %entry %next %continue
%again = OpFOrdLessThan %bool %iteration %float_2
OpLoopMerge %exit %continue None
OpBranchConditional %again %body %exit
%body = OpLabel
OpSelectionMerge %join None
OpBranchConditional %varying %arm %join
%arm = OpLabel
%coord_in_loop = OpVectorTimesScalar %v2float %xy %iteration
%sampled = OpLoad %sampled_type %sampled_var
%color = OpImageSampleImplicitLod %v4float %sampled %coord_in_loop
OpBranch %join
%join = OpLabel
OpBranch %continue
%continue = OpLabel
%next = OpFAdd %float %iteration %float_1
OpBranch %header
%exit = OpLabel
OpReturn
OpFunctionEnd
"
    );
    let Some(module) = assemble(&source) else {
        return;
    };
    let main = named_id(&module, "entry");
    let lowered = run(module, &[]).unwrap();
    validate(&lowered);
    assert_eq!(
        has_derivatives(&lowered, main, named_id(&lowered, "uniform_body")),
        (true, true)
    );
    assert_eq!(
        has_derivatives(&lowered, main, named_id(&lowered, "entry_block")),
        (false, false)
    );
}

#[test]
fn branch_local_storage_load_is_not_speculated_even_when_declared_readonly() {
    let source = branch_source(
        "%ptr = OpAccessChain %word_ptr %table %uint_0 %uint_0
%word = OpLoad %uint %ptr
%number = OpConvertUToF %float %word
%local_coord = OpCompositeConstruct %v2float %number %number",
    )
    .replace("%void = OpTypeVoid", "OpDecorate %table NonWritable\n%void = OpTypeVoid")
    .replace(
        "%float_0 = OpConstant %float 0",
        "%word_ptr = OpTypePointer StorageBuffer %uint\n%uint_0 = OpConstant %uint 0\n%float_0 = OpConstant %float 0",
    );
    let Some(module) = assemble(&source) else {
        return;
    };
    let error = run(module, &[]).unwrap_err();
    assert!(error.contains("cannot safely recompute"), "{error}");
}

#[test]
fn gradient_placement_does_not_cross_a_loop_instance() {
    let source = format!(
        "{PREAMBLE}
%main = OpFunction %void None %fn
%entry = OpLabel
%pos = OpLoad %v4float %position
%x = OpCompositeExtract %float %pos 0
%varying = OpFOrdGreaterThan %bool %x %float_0
OpBranch %header
%header = OpLabel
OpLoopMerge %exit %continue None
OpBranchConditional %varying %body %exit
%body = OpLabel
%sampled = OpLoad %sampled_type %sampled_var
%color = OpImageSampleImplicitLod %v4float %sampled %coord
OpBranch %continue
%continue = OpLabel
OpBranch %header
%exit = OpLabel
OpReturn
OpFunctionEnd
"
    );
    let Some(module) = assemble(&source) else {
        return;
    };
    let error = run(module, &[]).unwrap_err();
    assert!(error.contains("loop instance"), "{error}");
}

#[test]
fn a_deep_shared_coordinate_dag_is_recomputed_once_per_definition() {
    let count = 2048;
    let mut coordinate = String::from("%c0 = OpVectorShuffle %v2float %pos %pos 0 1\n");
    for index in 1..count {
        coordinate.push_str(&format!(
            "%c{index} = OpFAdd %v2float %c{} %c{}\n",
            index - 1,
            index - 1
        ));
    }
    coordinate.push_str(&format!(
        "%local_coord = OpCopyObject %v2float %c{}",
        count - 1
    ));
    let Some(module) = assemble(&branch_source(&coordinate)) else {
        return;
    };
    let lowered = run(module, &[]).unwrap();
    validate(&lowered);
    assert_eq!(
        lowered.functions[0].blocks[0]
            .instructions
            .iter()
            .filter(|i| i.class.opcode == Op::FAdd)
            .count(),
        count - 1
    );
}

#[test]
fn a_uniform_math_loop_bound_keeps_derivatives_in_each_loop_instance() {
    let preamble = PREAMBLE.replace(
        "OpMemoryModel",
        "%glsl = OpExtInstImport \"GLSL.std.450\"\nOpMemoryModel",
    );
    let source = format!(
        "{preamble}
OpName %body \"sample_body\"
%float_1 = OpConstant %float 1
%float_2 = OpConstant %float 2
%main = OpFunction %void None %fn
%entry = OpLabel
%flat = OpLoad %float %flat_input
%bound = OpExtInst %float %glsl Fma %flat %float_1 %float_2
OpBranch %header
%header = OpLabel
%iteration = OpPhi %float %float_0 %entry %next %continue
%again = OpFOrdLessThan %bool %iteration %bound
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
    );
    let module = assemble(&source).expect("SPIR-V assembler is required");
    validate(&module);
    let main = named_id(&module, "entry");
    let lowered = run(module, &[]).unwrap();
    validate(&lowered);
    assert_eq!(
        has_derivatives(&lowered, main, named_id(&lowered, "sample_body")),
        (true, true)
    );
    assert_eq!(
        has_derivatives(&lowered, main, named_id(&lowered, "entry_block")),
        (false, false)
    );
    let varying = source.replace(
        "%flat = OpLoad %float %flat_input",
        "%pos = OpLoad %v4float %position\n%flat = OpCompositeExtract %float %pos 0",
    );
    let module = assemble(&varying).expect("SPIR-V assembler is required");
    validate(&module);
    let error = run(module, &[]).unwrap_err();
    assert!(error.contains("cannot cross a loop instance"), "{error}");
}
