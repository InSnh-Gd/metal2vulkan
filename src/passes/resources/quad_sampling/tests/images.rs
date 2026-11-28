use super::*;

#[test]
fn supported_image_dimensions_use_only_spatial_gradient_components() {
    for (dimension, spatial, arrayed, capability) in [
        ("1D", 1, 0, "OpCapability Sampled1D\n"),
        ("1D", 1, 1, "OpCapability Sampled1D\n"),
        ("3D", 3, 0, ""),
        ("Cube", 3, 0, ""),
        ("Cube", 3, 1, "OpCapability SampledCubeArray\n"),
    ] {
        let components = spatial + arrayed;
        let coordinate = if components == 1 {
            "%coord = OpConstant %float 0".to_string()
        } else {
            format!(
                "%coord = OpConstantComposite %v{components}float {}",
                vec!["%float_0"; components].join(" ")
            )
        };
        let preamble = PREAMBLE
            .replace(
                "OpCapability Shader\n",
                &format!("OpCapability Shader\n{capability}"),
            )
            .replace(
                "%v2float = OpTypeVector %float 2\n",
                "%v2float = OpTypeVector %float 2\n%v3float = OpTypeVector %float 3\n",
            )
            .replace(
                "%coord = OpConstantComposite %v2float %float_0 %float_0",
                &coordinate,
            )
            .replace(
                "%image = OpTypeImage %float 2D 0 0 0 1 Unknown",
                &format!("%image = OpTypeImage %float {dimension} 0 {arrayed} 0 1 Unknown"),
            );
        let Some(module) = assemble(&format!(
            "{preamble}
%main = OpFunction %void None %fn
%entry = OpLabel
%sampled = OpLoad %sampled_type %sampled_var
%color = OpImageSampleImplicitLod %v4float %sampled %coord
OpReturn
OpFunctionEnd
"
        )) else {
            return;
        };
        let lowered = run(module, &[]).unwrap();
        validate(&lowered);
        for derivative in lowered
            .all_inst_iter()
            .filter(|inst| matches!(inst.class.opcode, Op::DPdx | Op::DPdy))
        {
            let ty = lowered
                .types_global_values
                .iter()
                .find(|ty| ty.result_id == derivative.result_type)
                .unwrap();
            if spatial == 1 {
                assert_eq!(ty.class.opcode, Op::TypeFloat);
            } else {
                assert_eq!(ty.class.opcode, Op::TypeVector);
                assert_eq!(
                    ty.operands.get(1),
                    Some(&Operand::LiteralBit32(spatial as u32))
                );
            }
        }
    }
}

#[test]
fn projected_nonuniform_sampling_requires_a_projection_lowering() {
    let preamble = PREAMBLE
        .replace(
            "%v2float = OpTypeVector %float 2\n",
            "%v2float = OpTypeVector %float 2\n%v3float = OpTypeVector %float 3\n",
        )
        .replace(
            "%coord = OpConstantComposite %v2float %float_0 %float_0",
            "%coord = OpConstantComposite %v3float %float_0 %float_0 %float_0",
        );
    let Some(module) = assemble(&format!(
        "{preamble}
%main = OpFunction %void None %fn
%entry = OpLabel
%sampled = OpLoad %sampled_type %sampled_var
%color = OpImageSampleProjImplicitLod %v4float %sampled %coord
OpReturn
OpFunctionEnd
"
    )) else {
        return;
    };
    assert!(run(module, &[])
        .unwrap_err()
        .contains("projection before derivative lowering"));
}

#[test]
fn invalid_coordinate_shapes_and_multisample_types_fail_before_derivatives() {
    for (preamble, expected) in [
        (
            PREAMBLE.replace(
                "%coord = OpConstantComposite %v2float %float_0 %float_0",
                "%coord = OpConstant %uint 0",
            ),
            "requires float32 coordinates",
        ),
        (
            PREAMBLE.replace(
                "%image = OpTypeImage %float 2D 0 0 0 1 Unknown",
                "%image = OpTypeImage %float 2D 0 1 0 1 Unknown",
            ),
            "coordinate shape does not match",
        ),
        (
            PREAMBLE.replace(
                "%image = OpTypeImage %float 2D 0 0 0 1 Unknown",
                "%image = OpTypeImage %float 2D 0 0 1 1 Unknown",
            ),
            "requires a non-multisampled image",
        ),
    ] {
        let Some(module) = assemble(&format!(
            "{preamble}
%main = OpFunction %void None %fn
%entry = OpLabel
%sampled = OpLoad %sampled_type %sampled_var
%color = OpImageSampleImplicitLod %v4float %sampled %coord
OpReturn
OpFunctionEnd
"
        )) else {
            return;
        };
        assert!(run(module, &[]).unwrap_err().contains(expected));
    }
}

#[test]
fn dref_implicit_sample_becomes_grad_and_explicit_controls_are_preserved() {
    let preamble = PREAMBLE.replace(
        "%image = OpTypeImage %float 2D 0 0 0 1 Unknown",
        "%image = OpTypeImage %float 2D 1 0 0 1 Unknown",
    );
    let Some(module) = assemble(&format!(
        "{preamble}
%main = OpFunction %void None %fn
%entry = OpLabel
%sampled = OpLoad %sampled_type %sampled_var
%implicit = OpImageSampleDrefImplicitLod %float %sampled %coord %float_0
%level = OpImageSampleDrefExplicitLod %float %sampled %coord %float_0 Lod %float_0
%gradient = OpImageSampleDrefExplicitLod %float %sampled %coord %float_0 Grad %coord %coord
OpReturn
OpFunctionEnd
"
    )) else {
        return;
    };
    let controls = module
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.instructions)
        .filter(|inst| inst.class.opcode == Op::ImageSampleDrefExplicitLod)
        .cloned()
        .collect::<Vec<_>>();
    let lowered = run(module, &[]).unwrap();
    validate(&lowered);
    let instructions = lowered
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.instructions)
        .collect::<Vec<_>>();
    assert_eq!(
        instructions
            .iter()
            .filter(|inst| inst.class.opcode == Op::ImageSampleDrefExplicitLod)
            .count(),
        3
    );
    for control in controls {
        assert!(instructions.contains(&&control));
    }
}

#[test]
fn array_layer_is_not_part_of_the_gradient() {
    let preamble = PREAMBLE
        .replace(
            "%v2float = OpTypeVector %float 2\n",
            "%v2float = OpTypeVector %float 2\n%v3float = OpTypeVector %float 3\n",
        )
        .replace(
            "%coord = OpConstantComposite %v2float %float_0 %float_0",
            "%coord = OpConstantComposite %v3float %float_0 %float_0 %float_0",
        )
        .replace(
            "%image = OpTypeImage %float 2D 0 0 0 1 Unknown",
            "%image = OpTypeImage %float 2D 0 1 0 1 Unknown",
        )
        .replace(
            "OpName %entry \"entry_block\"\n",
            "OpName %entry \"entry_block\"\nOpName %v2float \"v2float\"\n\
             OpName %coord \"array_coord\"\n",
        );
    let Some(module) = assemble(&format!(
        "{preamble}
%main = OpFunction %void None %fn
%entry = OpLabel
%sampled = OpLoad %sampled_type %sampled_var
%color = OpImageSampleImplicitLod %v4float %sampled %coord
OpReturn
OpFunctionEnd
"
    )) else {
        return;
    };
    let main = named_id(&module, "entry");
    let coord = named_id(&module, "array_coord");
    let v2float = named_id(&module, "v2float");
    let lowered = run(module, &[]).unwrap();
    validate(&lowered);
    let entry = block_index(&lowered, main, named_id(&lowered, "entry_block"));
    let body = &lowered.functions[function_index(&lowered, main)].blocks[entry].instructions;
    let shuffle = body
        .iter()
        .find(|instruction| instruction.class.opcode == Op::VectorShuffle)
        .expect("array coordinate projection must select the two spatial components");
    assert_eq!(shuffle.result_type, Some(v2float));
    assert_eq!(
        shuffle.operands,
        vec![
            Operand::IdRef(coord),
            Operand::IdRef(coord),
            Operand::LiteralBit32(0),
            Operand::LiteralBit32(1),
        ]
    );
    let shuffle_result = shuffle.result_id.unwrap();
    let dx = body
        .iter()
        .find(|instruction| instruction.class.opcode == Op::DPdx)
        .unwrap();
    let dy = body
        .iter()
        .find(|instruction| instruction.class.opcode == Op::DPdy)
        .unwrap();
    assert_eq!(dx.operands, vec![Operand::IdRef(shuffle_result)]);
    assert_eq!(dy.operands, vec![Operand::IdRef(shuffle_result)]);
    assert_eq!(dx.result_type, Some(v2float));
    assert_eq!(dy.result_type, Some(v2float));
}

#[test]
fn bias_uses_the_table_limit_and_scales_both_signed_operands() {
    let preamble = PREAMBLE
        .replace(
            "OpName %entry \"entry_block\"\n",
            "OpName %entry \"entry_block\"\nOpName %table \"table\"\n",
        )
        .replace(
            "%float_0 = OpConstant %float 0\n",
            "%float_0 = OpConstant %float 0\n\
         %bias_positive = OpConstant %float 2\n\
         %bias_negative = OpConstant %float -2\n",
        );
    let Some(module) = assemble(&format!(
        "{preamble}
%main = OpFunction %void None %fn
%entry = OpLabel
%sampled = OpLoad %sampled_type %sampled_var
%positive = OpImageSampleImplicitLod %v4float %sampled %coord Bias %bias_positive
%negative = OpImageSampleImplicitLod %v4float %sampled %coord Bias %bias_negative
OpReturn
OpFunctionEnd
"
    )) else {
        return;
    };
    let main = named_id(&module, "entry");
    let table = named_id(&module, "table");
    let lowered = run(module, &[]).unwrap();
    validate(&lowered);
    let entry = block_index(&lowered, main, named_id(&lowered, "entry_block"));
    let body = &lowered.functions[function_index(&lowered, main)].blocks[entry].instructions;

    let constant_six = body
        .iter()
        .filter(|instruction| instruction.class.opcode == Op::AccessChain)
        .filter(|instruction| instruction.operands.first() == Some(&Operand::IdRef(table)))
        .filter_map(|instruction| match instruction.operands.get(2) {
            Some(Operand::IdRef(index)) => Some(*index),
            _ => None,
        })
        .find(|index| {
            lowered
                .types_global_values
                .iter()
                .chain(lowered.functions.iter().flat_map(|function| {
                    function
                        .parameters
                        .iter()
                        .chain(function.blocks.iter().flat_map(|block| &block.instructions))
                }))
                .any(|instruction| {
                    instruction.result_id == Some(*index)
                        && instruction.class.opcode == Op::Constant
                        && instruction.operands == vec![Operand::LiteralBit32(6)]
                })
        });
    assert!(
        constant_six.is_some(),
        "bias limit must be loaded from table word 6"
    );
    assert_eq!(
        body.iter()
            .filter(|instruction| instruction.class.opcode == Op::FNegate)
            .count(),
        2
    );
    for op in [GlslStd450Op::FClamp, GlslStd450Op::Exp2] {
        assert_eq!(
            body.iter()
                .filter(|instruction| {
                    instruction.class.opcode == Op::ExtInst
                        && instruction.operands.get(1)
                            == Some(&Operand::LiteralExtInstInteger(op as u32))
                })
                .count(),
            2,
            "{op:?} must be emitted for both signed bias operands"
        );
    }
    for instruction in body
        .iter()
        .filter(|instruction| instruction.class.opcode == Op::ImageSampleExplicitLod)
    {
        let mask = instruction
            .operands
            .iter()
            .find_map(|operand| match operand {
                Operand::ImageOperands(mask) => Some(*mask),
                _ => None,
            })
            .unwrap();
        assert_eq!(mask, ImageOperands::GRAD);
    }
}

#[test]
fn bias_conversion_preserves_non_bias_image_operands_in_wire_order() {
    let preamble = PREAMBLE
        .replace(
            "OpCapability Shader\n",
            "OpCapability Shader\nOpCapability MinLod\n",
        )
        .replace(
            "OpName %entry \"entry_block\"\n",
            "OpName %entry \"entry_block\"\nOpName %bias \"bias\"\n\
             OpName %offset \"offset\"\nOpName %min_lod \"min_lod\"\n",
        )
        .replace(
            "%float_0 = OpConstant %float 0\n",
            "%int = OpTypeInt 32 1\n%v2int = OpTypeVector %int 2\n\
             %int_0 = OpConstant %int 0\n%offset = OpConstantComposite %v2int %int_0 %int_0\n\
             %float_0 = OpConstant %float 0\n%bias = OpConstant %float 2\n\
             %min_lod = OpConstant %float 0.5\n",
        );
    let Some(module) = assemble(&format!(
        "{preamble}
%main = OpFunction %void None %fn
%entry = OpLabel
%sampled = OpLoad %sampled_type %sampled_var
%color = OpImageSampleImplicitLod %v4float %sampled %coord Bias|ConstOffset|MinLod %bias %offset %min_lod
OpReturn
OpFunctionEnd
"
    )) else {
        return;
    };
    let main = named_id(&module, "entry");
    let offset = named_id(&module, "offset");
    let min_lod = named_id(&module, "min_lod");
    let lowered = run(module, &[]).unwrap();
    validate(&lowered);
    let entry = block_index(&lowered, main, named_id(&lowered, "entry_block"));
    let body = &lowered.functions[function_index(&lowered, main)].blocks[entry].instructions;
    let sample = body
        .iter()
        .find(|instruction| instruction.class.opcode == Op::ImageSampleExplicitLod)
        .expect("bias sample must become explicit Grad");
    assert_eq!(
        sample.operands.iter().find_map(|operand| match operand {
            Operand::ImageOperands(mask) => Some(*mask),
            _ => None,
        }),
        Some(ImageOperands::GRAD | ImageOperands::CONST_OFFSET | ImageOperands::MIN_LOD)
    );
    let tail = sample
        .operands
        .iter()
        .skip_while(|operand| !matches!(operand, Operand::ImageOperands(_)))
        .skip(1)
        .collect::<Vec<_>>();
    assert_eq!(tail.len(), 4);
    assert!(matches!(tail[0], Operand::IdRef(_)));
    assert!(matches!(tail[1], Operand::IdRef(_)));
    assert_eq!(tail[2], &Operand::IdRef(offset));
    assert_eq!(tail[3], &Operand::IdRef(min_lod));
}
