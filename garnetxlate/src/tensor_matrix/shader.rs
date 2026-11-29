use super::Element;
use spirv::{
    AddressingModel, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, MemoryModel,
    Op, StorageClass,
};

fn instruction(words: &mut Vec<u32>, op: Op, operands: &[u32]) {
    words.push((((operands.len() + 1) as u32) << 16) | op as u32);
    words.extend_from_slice(operands);
}

fn string(value: &str) -> impl Iterator<Item = u32> + '_ {
    value
        .as_bytes()
        .chunks(4)
        .map(|chunk| {
            let mut word = [0; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            u32::from_le_bytes(word)
        })
        .chain((value.len().is_multiple_of(4)).then_some(0))
}

struct Shader {
    ids: u32,
    declarations: Vec<u32>,
    body: Vec<u32>,
}

impl Shader {
    fn id(&mut self) -> u32 {
        self.ids += 1;
        self.ids
    }

    fn declare(&mut self, op: Op, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut args = vec![id];
        args.extend_from_slice(operands);
        instruction(&mut self.declarations, op, &args);
        id
    }

    fn result(&mut self, op: Op, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut args = vec![ty, id];
        args.extend_from_slice(operands);
        self.emit(op, &args);
        id
    }

    fn emit(&mut self, op: Op, operands: &[u32]) {
        instruction(&mut self.body, op, operands);
    }
}

#[derive(Clone, Copy)]
struct Scalar {
    ty: u32,
    shared_ptr: u32,
    physical_ptr: u32,
    zero: u32,
    bytes: u32,
}

#[derive(Clone, Copy)]
struct Tensor {
    address: u32,
    extents: [u32; 2],
    strides: [u32; 2],
    valid: u32,
    shared: u32,
    scalar: Scalar,
}

fn copy_lane(
    spv: &mut Shader,
    tensor: Tensor,
    work_index: u32,
    x: u32,
    y: u32,
    wide: u32,
    boolean: u32,
    store: bool,
) {
    let shared = spv.result(
        Op::AccessChain,
        tensor.scalar.shared_ptr,
        &[tensor.shared, work_index],
    );
    let x_ok = spv.result(Op::ULessThan, boolean, &[x, tensor.extents[0]]);
    let y_ok = spv.result(Op::ULessThan, boolean, &[y, tensor.extents[1]]);
    let inside = spv.result(Op::LogicalAnd, boolean, &[x_ok, y_ok]);
    let valid = spv.result(Op::LogicalAnd, boolean, &[inside, tensor.valid]);
    let access = spv.id();
    let skip = spv.id();
    let merge = spv.id();
    spv.emit(Op::SelectionMerge, &[merge, 0]);
    spv.emit(Op::BranchConditional, &[valid, access, skip]);
    spv.emit(Op::Label, &[access]);
    let x_offset = spv.result(Op::IMul, wide, &[x, tensor.strides[0]]);
    let y_offset = spv.result(Op::IMul, wide, &[y, tensor.strides[1]]);
    let offset = spv.result(Op::IAdd, wide, &[x_offset, y_offset]);
    let address = spv.result(Op::IAdd, wide, &[tensor.address, offset]);
    let pointer = spv.result(Op::ConvertUToPtr, tensor.scalar.physical_ptr, &[address]);
    if store {
        let value = spv.result(Op::Load, tensor.scalar.ty, &[shared]);
        spv.emit(Op::Store, &[pointer, value, 2, tensor.scalar.bytes]);
    } else {
        let value = spv.result(
            Op::Load,
            tensor.scalar.ty,
            &[pointer, 2, tensor.scalar.bytes],
        );
        spv.emit(Op::Store, &[shared, value]);
    }
    spv.emit(Op::Branch, &[merge]);
    spv.emit(Op::Label, &[skip]);
    if !store {
        spv.emit(Op::Store, &[shared, tensor.scalar.zero]);
    }
    spv.emit(Op::Branch, &[merge]);
    spv.emit(Op::Label, &[merge]);
}

pub(super) fn emit(
    entry: &str,
    slots: [u32; 3],
    element: Element,
    accumulate: bool,
    inner: u32,
) -> Vec<u8> {
    use StorageClass::{Input, PhysicalStorageBuffer, StorageBuffer, Workgroup};
    let mut spv = Shader {
        ids: 0,
        declarations: Vec::new(),
        body: Vec::new(),
    };
    let mut header = vec![0x07230203, 0x00010500, 0, 0, 0];
    let mut capabilities = vec![
        Capability::Shader,
        Capability::Int64,
        Capability::PhysicalStorageBufferAddresses,
        Capability::VulkanMemoryModel,
        Capability::CooperativeMatrixKHR,
    ];
    match element {
        Element::F16 => {
            capabilities.extend([Capability::Float16, Capability::StorageBuffer16BitAccess])
        }
        Element::BF16 => capabilities.extend([
            Capability::BFloat16TypeKHR,
            Capability::BFloat16CooperativeMatrixKHR,
            Capability::StorageBuffer16BitAccess,
        ]),
        Element::I8 | Element::U8 => {
            capabilities.extend([Capability::Int8, Capability::StorageBuffer8BitAccess])
        }
    }
    for capability in capabilities {
        instruction(&mut header, Op::Capability, &[capability as u32]);
    }
    instruction(
        &mut header,
        Op::Extension,
        &string("SPV_KHR_cooperative_matrix").collect::<Vec<_>>(),
    );
    if matches!(element, Element::BF16) {
        instruction(
            &mut header,
            Op::Extension,
            &string("SPV_KHR_bfloat16").collect::<Vec<_>>(),
        );
    }
    instruction(
        &mut header,
        Op::MemoryModel,
        &[
            AddressingModel::PhysicalStorageBuffer64 as u32,
            MemoryModel::Vulkan as u32,
        ],
    );
    let function = spv.id();
    let void = spv.declare(Op::TypeVoid, &[]);
    let boolean = spv.declare(Op::TypeBool, &[]);
    let word = spv.declare(Op::TypeInt, &[32, 0]);
    let wide = spv.declare(Op::TypeInt, &[64, 0]);
    let vector = spv.declare(Op::TypeVector, &[word, 3]);
    let fn_type = spv.declare(Op::TypeFunction, &[void]);
    let vector_input = spv.declare(Op::TypePointer, &[Input as u32, vector]);
    let lane_ptr = spv.declare(Op::TypePointer, &[Input as u32, word]);
    let workgroup = spv.result(Op::Variable, vector_input, &[Input as u32]);
    let lane = spv.result(Op::Variable, lane_ptr, &[Input as u32]);
    spv.declarations.append(&mut spv.body);
    let [zero, one, two, subgroup, four, tile, tile_mask, stride_index, height_stride, count, barrier] =
        [0, 1, 2, 3, 4, 16, 15, 17, 18, 256, 0x108].map(|value| {
            let id = spv.result(Op::Constant, word, &[value]);
            spv.declarations.append(&mut spv.body);
            id
        });
    let array_length = spv.result(Op::Constant, word, &[33]);
    let inner_limit = spv.result(
        Op::Constant,
        wide,
        &[if inner == 0 { i32::MAX as u32 } else { inner }, 0],
    );
    spv.declarations.append(&mut spv.body);
    let fields = spv.declare(Op::TypeArray, &[wide, array_length]);
    let record = spv.declare(Op::TypeStruct, &[fields, word, word]);
    let record_ptr = spv.declare(Op::TypePointer, &[StorageBuffer as u32, record]);
    let wide_field = spv.declare(Op::TypePointer, &[StorageBuffer as u32, wide]);
    let word_field = spv.declare(Op::TypePointer, &[StorageBuffer as u32, word]);
    let buffers = slots.map(|_| spv.result(Op::Variable, record_ptr, &[StorageBuffer as u32]));
    spv.declarations.append(&mut spv.body);
    let (input, input_bytes, output) = match element {
        Element::F16 => (
            spv.declare(Op::TypeFloat, &[16]),
            2,
            spv.declare(Op::TypeFloat, &[32]),
        ),
        Element::BF16 => (
            spv.declare(Op::TypeFloat, &[16, 0]),
            2,
            spv.declare(Op::TypeFloat, &[32]),
        ),
        Element::I8 => (
            spv.declare(Op::TypeInt, &[8, 1]),
            1,
            spv.declare(Op::TypeInt, &[32, 1]),
        ),
        Element::U8 => (spv.declare(Op::TypeInt, &[8, 0]), 1, word),
    };
    let [input_scalar, output_scalar] = [(input, input_bytes), (output, 4)].map(|(ty, bytes)| {
        let scalar = Scalar {
            ty,
            bytes,
            shared_ptr: spv.declare(Op::TypePointer, &[Workgroup as u32, ty]),
            physical_ptr: spv.declare(Op::TypePointer, &[PhysicalStorageBuffer as u32, ty]),
            zero: spv.result(Op::ConstantNull, ty, &[]),
        };
        spv.declarations.append(&mut spv.body);
        scalar
    });
    let input_array = spv.declare(Op::TypeArray, &[input, count]);
    let output_array = spv.declare(Op::TypeArray, &[output, count]);
    let input_array_ptr = spv.declare(Op::TypePointer, &[Workgroup as u32, input_array]);
    let output_array_ptr = spv.declare(Op::TypePointer, &[Workgroup as u32, output_array]);
    let shared = [input_array_ptr, input_array_ptr, output_array_ptr]
        .map(|ty| spv.result(Op::Variable, ty, &[Workgroup as u32]));
    spv.declarations.append(&mut spv.body);
    let shapes = [(input, zero), (input, one), (output, two)].map(|(ty, usage)| {
        spv.declare(
            Op::TypeCooperativeMatrixKHR,
            &[ty, subgroup, tile, tile, usage],
        )
    });
    let offsets: Vec<_> = (0..8)
        .map(|part| {
            let id = spv.result(Op::Constant, word, &[part * 32]);
            spv.declarations.append(&mut spv.body);
            id
        })
        .collect();
    let clear = spv.result(Op::ConstantComposite, shapes[2], &[output_scalar.zero]);
    spv.declarations.append(&mut spv.body);
    let mut interface = vec![ExecutionModel::GLCompute as u32, function];
    interface.extend(string(entry));
    interface.extend([lane, workgroup]);
    interface.extend(buffers);
    interface.extend(shared);
    instruction(&mut header, Op::EntryPoint, &interface);
    instruction(
        &mut header,
        Op::ExecutionMode,
        &[function, ExecutionMode::LocalSize as u32, 32, 1, 1],
    );
    for (id, builtin) in [
        (lane, BuiltIn::LocalInvocationIndex),
        (workgroup, BuiltIn::WorkgroupId),
    ] {
        instruction(
            &mut header,
            Op::Decorate,
            &[id, Decoration::BuiltIn as u32, builtin as u32],
        );
    }
    instruction(
        &mut header,
        Op::Decorate,
        &[fields, Decoration::ArrayStride as u32, 8],
    );
    instruction(
        &mut header,
        Op::Decorate,
        &[record, Decoration::Block as u32],
    );
    for (index, offset) in [0, 264, 268].into_iter().enumerate() {
        instruction(
            &mut header,
            Op::MemberDecorate,
            &[record, index as u32, Decoration::Offset as u32, offset],
        );
        instruction(
            &mut header,
            Op::MemberDecorate,
            &[record, index as u32, Decoration::NonWritable as u32],
        );
    }
    for (buffer, binding) in buffers.into_iter().zip(slots) {
        instruction(
            &mut header,
            Op::Decorate,
            &[buffer, Decoration::DescriptorSet as u32, 0],
        );
        instruction(
            &mut header,
            Op::Decorate,
            &[buffer, Decoration::Binding as u32, binding],
        );
    }
    spv.emit(Op::Function, &[void, function, 0, fn_type]);
    let label = spv.id();
    spv.emit(Op::Label, &[label]);
    let lane = spv.result(Op::Load, word, &[lane]);
    let group = spv.result(Op::Load, vector, &[workgroup]);
    let group_x = spv.result(Op::CompositeExtract, word, &[group, 0]);
    let group_y = spv.result(Op::CompositeExtract, word, &[group, 1]);
    let group_z = spv.result(Op::CompositeExtract, word, &[group, 2]);
    let in_plane = spv.result(Op::IEqual, boolean, &[group_z, zero]);
    let compute = spv.id();
    let done = spv.id();
    spv.emit(Op::SelectionMerge, &[done, 0]);
    spv.emit(Op::BranchConditional, &[in_plane, compute, done]);
    spv.emit(Op::Label, &[compute]);
    let group_x = spv.result(Op::UConvert, wide, &[group_x]);
    let group_y = spv.result(Op::UConvert, wide, &[group_y]);
    let wide_tile = spv.result(Op::UConvert, wide, &[tile]);
    let tile_x = spv.result(Op::IMul, wide, &[group_x, wide_tile]);
    let tile_y = spv.result(Op::IMul, wide, &[group_y, wide_tile]);
    let scalars = [input_scalar, input_scalar, output_scalar];
    let mut tensors = std::array::from_fn::<_, 3, _>(|index| {
        let buffer = buffers[index];
        let words = [zero, one, two, stride_index, height_stride].map(|field| {
            let pointer = spv.result(Op::AccessChain, wide_field, &[buffer, zero, field]);
            spv.result(Op::Load, wide, &[pointer])
        });
        let rank_slot = spv.result(Op::AccessChain, word_field, &[buffer, one]);
        let size_slot = spv.result(Op::AccessChain, word_field, &[buffer, two]);
        let rank = spv.result(Op::Load, word, &[rank_slot]);
        let size = spv.result(Op::Load, word, &[size_slot]);
        let rank_ok = spv.result(Op::IEqual, boolean, &[rank, two]);
        let size_ok = spv.result(
            Op::IEqual,
            boolean,
            &[
                size,
                if index == 2 {
                    four
                } else if input_bytes == 2 {
                    two
                } else {
                    one
                },
            ],
        );
        Tensor {
            address: words[0],
            extents: [words[1], words[2]],
            strides: [words[3], words[4]],
            valid: spv.result(Op::LogicalAnd, boolean, &[rank_ok, size_ok]),
            shared: shared[index],
            scalar: scalars[index],
        }
    });
    let left_inner = tensors[0].extents[0];
    let right_inner = tensors[1].extents[1];
    let left_smaller = spv.result(Op::ULessThan, boolean, &[left_inner, right_inner]);
    let shared_inner = spv.result(Op::Select, wide, &[left_smaller, left_inner, right_inner]);
    let within_limit = spv.result(Op::ULessThan, boolean, &[shared_inner, inner_limit]);
    let clipped_inner = spv.result(Op::Select, wide, &[within_limit, shared_inner, inner_limit]);
    tensors[0].extents[0] = clipped_inner;
    tensors[1].extents[1] = clipped_inner;
    let points: Vec<_> = offsets
        .into_iter()
        .map(|offset| {
            let index = spv.result(Op::IAdd, word, &[lane, offset]);
            let x = spv.result(Op::BitwiseAnd, word, &[index, tile_mask]);
            let y = spv.result(Op::UDiv, word, &[index, tile]);
            let wide_x = spv.result(Op::UConvert, wide, &[x]);
            let wide_y = spv.result(Op::UConvert, wide, &[y]);
            let abs_x = spv.result(Op::IAdd, wide, &[wide_x, tile_x]);
            let abs_y = spv.result(Op::IAdd, wide, &[wide_y, tile_y]);
            (index, x, y, abs_x, abs_y)
        })
        .collect();
    let starts = std::array::from_fn::<_, 3, _>(|index| {
        spv.result(
            Op::AccessChain,
            scalars[index].shared_ptr,
            &[shared[index], zero],
        )
    });
    let initial = if accumulate {
        for &(index, _, _, abs_x, abs_y) in &points {
            copy_lane(
                &mut spv, tensors[2], index, abs_x, abs_y, wide, boolean, false,
            );
        }
        spv.emit(Op::ControlBarrier, &[two, two, barrier]);
        spv.result(
            Op::CooperativeMatrixLoadKHR,
            shapes[2],
            &[starts[2], zero, tile],
        )
    } else {
        clear
    };
    let entry = spv.id();
    let loop_header = spv.id();
    let loop_body = spv.id();
    let loop_next = spv.id();
    let loop_done = spv.id();
    let next_inner = spv.id();
    let product = spv.id();
    spv.emit(Op::Branch, &[entry]);
    spv.emit(Op::Label, &[entry]);
    spv.emit(Op::Branch, &[loop_header]);
    spv.emit(Op::Label, &[loop_header]);
    let inner = spv.result(Op::Phi, word, &[zero, entry, next_inner, loop_next]);
    let accumulator = spv.result(Op::Phi, shapes[2], &[initial, entry, product, loop_next]);
    let inner_wide = spv.result(Op::UConvert, wide, &[inner]);
    let has_tile = spv.result(Op::ULessThan, boolean, &[inner_wide, clipped_inner]);
    spv.emit(Op::LoopMerge, &[loop_done, loop_next, 0]);
    spv.emit(Op::BranchConditional, &[has_tile, loop_body, loop_done]);
    spv.emit(Op::Label, &[loop_body]);
    for &(index, x, y, abs_x, abs_y) in &points {
        let left_x = spv.result(Op::IAdd, word, &[x, inner]);
        let right_y = spv.result(Op::IAdd, word, &[y, inner]);
        let left_x = spv.result(Op::UConvert, wide, &[left_x]);
        let right_y = spv.result(Op::UConvert, wide, &[right_y]);
        copy_lane(
            &mut spv, tensors[0], index, left_x, abs_y, wide, boolean, false,
        );
        copy_lane(
            &mut spv, tensors[1], index, abs_x, right_y, wide, boolean, false,
        );
    }
    spv.emit(Op::ControlBarrier, &[two, two, barrier]);
    let a = spv.result(
        Op::CooperativeMatrixLoadKHR,
        shapes[0],
        &[starts[0], zero, tile],
    );
    let b = spv.result(
        Op::CooperativeMatrixLoadKHR,
        shapes[1],
        &[starts[1], zero, tile],
    );
    let mut operands = vec![shapes[2], product, a, b, accumulator];
    if matches!(element, Element::I8) {
        operands.push(15);
    }
    spv.emit(Op::CooperativeMatrixMulAddKHR, &operands);
    spv.emit(Op::Branch, &[loop_next]);
    spv.emit(Op::Label, &[loop_next]);
    spv.emit(Op::IAdd, &[word, next_inner, inner, tile]);
    spv.emit(Op::ControlBarrier, &[two, two, barrier]);
    spv.emit(Op::Branch, &[loop_header]);
    spv.emit(Op::Label, &[loop_done]);
    spv.emit(
        Op::CooperativeMatrixStoreKHR,
        &[starts[2], accumulator, zero, tile],
    );
    spv.emit(Op::ControlBarrier, &[two, two, barrier]);
    for (index, _, _, abs_x, abs_y) in points {
        copy_lane(
            &mut spv, tensors[2], index, abs_x, abs_y, wide, boolean, true,
        );
    }
    spv.emit(Op::Branch, &[done]);
    spv.emit(Op::Label, &[done]);
    spv.emit(Op::Return, &[]);
    spv.emit(Op::FunctionEnd, &[]);
    header[3] = spv.ids + 1;
    header.extend(spv.declarations);
    header.extend(spv.body);
    header.into_iter().flat_map(u32::to_le_bytes).collect()
}
