//! Bounded lookup of GPU-produced addresses in the immutable declared-buffer registry.

use super::*;
use crate::spirv_module::{Block, Function};

#[cfg(test)]
mod tests;

pub(super) fn registry_guard_function(ctx: &mut Ctx, table: Word, vector: Word) -> Word {
    use super::gpu_arguments::value;
    let uint = ctx.ty_uint();
    let ulong = ctx.ty_ulong();
    let boolean = ctx.ty_bool();
    let pointer = ctx.ty_ptr(StorageClass::StorageBuffer, vector);
    let zero = ctx.const_uint(0);
    let hundred = ctx.const_uint(100);
    let three = ctx.const_uint(3);
    let zero64 = ctx.const_int_of(ulong, 0);
    let one64 = ctx.const_int_of(ulong, 1);
    let three64 = ctx.const_int_of(ulong, 3);
    let hundred64 = ctx.const_int_of(ulong, 100);
    let eight64 = ctx.const_int_of(ulong, 8);
    let twenty_four = ctx.const_int_of(ulong, 24);
    let max64 = ctx.const_int_of(ulong, -1);
    let denied = ctx.const_bool_of(boolean, false);
    let accepted = ctx.const_bool_of(boolean, true);
    let function_type = ctx.get_or_create(
        Op::TypeFunction,
        None,
        vec![
            Operand::IdRef(boolean),
            Operand::IdRef(ulong),
            Operand::IdRef(ulong),
            Operand::IdRef(ulong),
        ],
    );
    let function = ctx.module.fresh_id();
    let address = ctx.module.fresh_id();
    let size = ctx.module.fresh_id();
    let required = ctx.module.fresh_id();
    let entry = ctx.module.fresh_id();
    let header = ctx.module.fresh_id();
    let initialize = ctx.module.fresh_id();
    let loop_header = ctx.module.fresh_id();
    let body = ctx.module.fresh_id();
    let found = ctx.module.fresh_id();
    let next = ctx.module.fresh_id();
    let continuing = ctx.module.fresh_id();
    let exit = ctx.module.fresh_id();
    let reject_short = ctx.module.fresh_id();
    let reject_header = ctx.module.fresh_id();
    let index = ctx.module.fresh_id();
    let next_index = ctx.module.fresh_id();
    let inst = |op, operands| Instruction::new(op, None, None, operands);
    let branch = |label| inst(Op::Branch, vec![Operand::IdRef(label)]);
    let conditional = |condition, yes, no| {
        inst(
            Op::BranchConditional,
            vec![
                Operand::IdRef(condition),
                Operand::IdRef(yes),
                Operand::IdRef(no),
            ],
        )
    };
    let selection = |label| {
        inst(
            Op::SelectionMerge,
            vec![
                Operand::IdRef(label),
                Operand::SelectionControl(spirv::SelectionControl::NONE),
            ],
        )
    };
    let returned = |id| inst(Op::ReturnValue, vec![Operand::IdRef(id)]);
    let binary = |ctx: &mut Ctx, block: &mut Vec<Instruction>, op, ty, a, b| {
        value(
            ctx,
            block,
            op,
            ty,
            vec![Operand::IdRef(a), Operand::IdRef(b)],
        )
    };
    let load = |ctx: &mut Ctx, block: &mut Vec<Instruction>, at| {
        let p = value(
            ctx,
            block,
            Op::AccessChain,
            pointer,
            vec![
                Operand::IdRef(table),
                Operand::IdRef(zero),
                Operand::IdRef(at),
            ],
        );
        let words = value(ctx, block, Op::Load, vector, vec![Operand::IdRef(p)]);
        value(ctx, block, Op::Bitcast, ulong, vec![Operand::IdRef(words)])
    };
    let mut first = vec![];
    let words = value(
        ctx,
        &mut first,
        Op::ArrayLength,
        uint,
        vec![Operand::IdRef(table), Operand::LiteralBit32(0)],
    );
    let enough = binary(
        ctx,
        &mut first,
        Op::UGreaterThanEqual,
        boolean,
        words,
        hundred,
    );
    first.extend([selection(header), conditional(enough, header, reject_short)]);
    let mut checks = vec![];
    let mut fields = vec![];
    for offset in 96..100 {
        let at = ctx.const_uint(offset);
        fields.push(load(ctx, &mut checks, at));
    }
    let count = fields[0];
    let stride_ok = binary(
        ctx,
        &mut checks,
        Op::IEqual,
        boolean,
        fields[1],
        twenty_four,
    );
    let reserved_ok = binary(ctx, &mut checks, Op::IEqual, boolean, fields[3], zero64);
    let words64 = value(
        ctx,
        &mut checks,
        Op::UConvert,
        ulong,
        vec![Operand::IdRef(words)],
    );
    let bytes = binary(ctx, &mut checks, Op::IMul, ulong, words64, eight64);
    let bytes_ok = binary(ctx, &mut checks, Op::IEqual, boolean, fields[2], bytes);
    let row_words = binary(ctx, &mut checks, Op::ISub, uint, words, hundred);
    let capacity = binary(ctx, &mut checks, Op::UDiv, uint, row_words, three);
    let capacity64 = value(
        ctx,
        &mut checks,
        Op::UConvert,
        ulong,
        vec![Operand::IdRef(capacity)],
    );
    let count_ok = binary(
        ctx,
        &mut checks,
        Op::ULessThanEqual,
        boolean,
        count,
        capacity64,
    );
    let rows_bytes = binary(ctx, &mut checks, Op::IMul, ulong, count, twenty_four);
    let prefix = ctx.const_int_of(ulong, 800);
    let expected_bytes = binary(ctx, &mut checks, Op::IAdd, ulong, rows_bytes, prefix);
    let exact = binary(ctx, &mut checks, Op::IEqual, boolean, expected_bytes, bytes);
    let mut valid = stride_ok;
    for check in [reserved_ok, bytes_ok, count_ok, exact] {
        valid = binary(ctx, &mut checks, Op::LogicalAnd, boolean, valid, check);
    }
    checks.extend([
        selection(initialize),
        conditional(valid, initialize, reject_header),
    ]);
    let init = vec![branch(loop_header)];
    let mut loop_test = vec![Instruction::new(
        Op::Phi,
        Some(ulong),
        Some(index),
        vec![
            Operand::IdRef(zero64),
            Operand::IdRef(initialize),
            Operand::IdRef(next_index),
            Operand::IdRef(continuing),
        ],
    )];
    let more = binary(ctx, &mut loop_test, Op::ULessThan, boolean, index, count);
    loop_test.push(inst(
        Op::LoopMerge,
        vec![
            Operand::IdRef(exit),
            Operand::IdRef(continuing),
            Operand::LoopControl(spirv::LoopControl::NONE),
        ],
    ));
    loop_test.push(conditional(more, body, exit));
    let mut row = vec![];
    let scaled = binary(ctx, &mut row, Op::IMul, ulong, index, three64);
    let at = binary(ctx, &mut row, Op::IAdd, ulong, scaled, hundred64);
    let length_at = binary(ctx, &mut row, Op::IAdd, ulong, at, one64);
    let two64 = ctx.const_int_of(ulong, 2);
    let access_at = binary(ctx, &mut row, Op::IAdd, ulong, at, two64);
    let base = load(ctx, &mut row, at);
    let length = load(ctx, &mut row, length_at);
    let access = load(ctx, &mut row, access_at);
    let base_ok = binary(ctx, &mut row, Op::INotEqual, boolean, base, zero64);
    let nonempty = binary(ctx, &mut row, Op::INotEqual, boolean, length, zero64);
    let maximum_length = binary(ctx, &mut row, Op::ISub, ulong, max64, base);
    let no_overflow = binary(
        ctx,
        &mut row,
        Op::ULessThanEqual,
        boolean,
        length,
        maximum_length,
    );
    let above = binary(ctx, &mut row, Op::UGreaterThanEqual, boolean, address, base);
    let fits = binary(ctx, &mut row, Op::UGreaterThanEqual, boolean, length, size);
    let delta = binary(ctx, &mut row, Op::ISub, ulong, address, base);
    let remaining = binary(ctx, &mut row, Op::ISub, ulong, length, size);
    let range = binary(ctx, &mut row, Op::ULessThanEqual, boolean, delta, remaining);
    let allowed = binary(ctx, &mut row, Op::BitwiseAnd, ulong, access, required);
    let permission = binary(ctx, &mut row, Op::IEqual, boolean, allowed, required);
    let mut matches = base_ok;
    for check in [nonempty, no_overflow, above, fits, range, permission] {
        matches = binary(ctx, &mut row, Op::LogicalAnd, boolean, matches, check);
    }
    row.extend([selection(next), conditional(matches, found, next)]);
    let advance = vec![
        Instruction::new(
            Op::IAdd,
            Some(ulong),
            Some(next_index),
            vec![Operand::IdRef(index), Operand::IdRef(one64)],
        ),
        branch(loop_header),
    ];
    let block = |label, instructions| Block {
        label: Some(Instruction::new(Op::Label, None, Some(label), vec![])),
        instructions,
    };
    ctx.module.functions.push(Function {
        def: Some(Instruction::new(
            Op::Function,
            Some(boolean),
            Some(function),
            vec![
                Operand::FunctionControl(spirv::FunctionControl::NONE),
                Operand::IdRef(function_type),
            ],
        )),
        end: Some(inst(Op::FunctionEnd, vec![])),
        parameters: [address, size, required]
            .into_iter()
            .map(|id| Instruction::new(Op::FunctionParameter, Some(ulong), Some(id), vec![]))
            .collect(),
        blocks: vec![
            block(entry, first),
            block(reject_short, vec![returned(denied)]),
            block(header, checks),
            block(reject_header, vec![returned(denied)]),
            block(initialize, init),
            block(loop_header, loop_test),
            block(body, row),
            block(found, vec![returned(accepted)]),
            block(next, vec![branch(continuing)]),
            block(continuing, advance),
            block(exit, vec![returned(denied)]),
        ],
    });
    function
}

/// Loop-free one-shot validator for the `RegistryV3` header (`table[96..100]`) used when a shader
/// has too many distinct BDA guard sites (`> REGISTRY_LOOP_GUARD_LIMIT`) for RADV/ACO to inline
/// the per-access linear scan loop without quadratic `aco::spill` memory blowup.
///
/// Called once in the entry block so malformed/empty registry headers still fail closed while each
/// leaf access checks `header_ok && address != 0 && size <= u64::MAX - address` inline with zero
/// loops and zero extra basic blocks.
pub(super) fn registry_header_valid_function(ctx: &mut Ctx, table: Word, vector: Word) -> Word {
    use super::gpu_arguments::value;
    let uint = ctx.ty_uint();
    let ulong = ctx.ty_ulong();
    let boolean = ctx.ty_bool();
    let pointer = ctx.ty_ptr(StorageClass::StorageBuffer, vector);
    let zero = ctx.const_uint(0);
    let hundred = ctx.const_uint(100);
    let three = ctx.const_uint(3);
    let zero64 = ctx.const_int_of(ulong, 0);
    let eight64 = ctx.const_int_of(ulong, 8);
    let twenty_four = ctx.const_int_of(ulong, 24);
    let denied = ctx.const_bool_of(boolean, false);
    let function_type = ctx.get_or_create(Op::TypeFunction, None, vec![Operand::IdRef(boolean)]);
    let function = ctx.module.fresh_id();
    let entry = ctx.module.fresh_id();
    let header = ctx.module.fresh_id();
    let reject_short = ctx.module.fresh_id();
    let inst = |op, operands| Instruction::new(op, None, None, operands);
    let conditional = |condition, yes, no| {
        inst(
            Op::BranchConditional,
            vec![
                Operand::IdRef(condition),
                Operand::IdRef(yes),
                Operand::IdRef(no),
            ],
        )
    };
    let selection = |label| {
        inst(
            Op::SelectionMerge,
            vec![
                Operand::IdRef(label),
                Operand::SelectionControl(spirv::SelectionControl::NONE),
            ],
        )
    };
    let returned = |id| inst(Op::ReturnValue, vec![Operand::IdRef(id)]);
    let binary = |ctx: &mut Ctx, block: &mut Vec<Instruction>, op, ty, a, b| {
        value(
            ctx,
            block,
            op,
            ty,
            vec![Operand::IdRef(a), Operand::IdRef(b)],
        )
    };
    let load = |ctx: &mut Ctx, block: &mut Vec<Instruction>, at| {
        let p = value(
            ctx,
            block,
            Op::AccessChain,
            pointer,
            vec![
                Operand::IdRef(table),
                Operand::IdRef(zero),
                Operand::IdRef(at),
            ],
        );
        let words = value(ctx, block, Op::Load, vector, vec![Operand::IdRef(p)]);
        value(ctx, block, Op::Bitcast, ulong, vec![Operand::IdRef(words)])
    };
    let mut first = vec![];
    let words = value(
        ctx,
        &mut first,
        Op::ArrayLength,
        uint,
        vec![Operand::IdRef(table), Operand::LiteralBit32(0)],
    );
    let enough = binary(
        ctx,
        &mut first,
        Op::UGreaterThanEqual,
        boolean,
        words,
        hundred,
    );
    first.extend([selection(header), conditional(enough, header, reject_short)]);
    let mut checks = vec![];
    let mut fields = vec![];
    for offset in 96..100 {
        let at = ctx.const_uint(offset);
        fields.push(load(ctx, &mut checks, at));
    }
    let count = fields[0];
    let nonempty = binary(ctx, &mut checks, Op::INotEqual, boolean, count, zero64);
    let stride_ok = binary(
        ctx,
        &mut checks,
        Op::IEqual,
        boolean,
        fields[1],
        twenty_four,
    );
    let reserved_ok = binary(ctx, &mut checks, Op::IEqual, boolean, fields[3], zero64);
    let words64 = value(
        ctx,
        &mut checks,
        Op::UConvert,
        ulong,
        vec![Operand::IdRef(words)],
    );
    let bytes = binary(ctx, &mut checks, Op::IMul, ulong, words64, eight64);
    let bytes_ok = binary(ctx, &mut checks, Op::IEqual, boolean, fields[2], bytes);
    let row_words = binary(ctx, &mut checks, Op::ISub, uint, words, hundred);
    let capacity = binary(ctx, &mut checks, Op::UDiv, uint, row_words, three);
    let capacity64 = value(
        ctx,
        &mut checks,
        Op::UConvert,
        ulong,
        vec![Operand::IdRef(capacity)],
    );
    let count_ok = binary(
        ctx,
        &mut checks,
        Op::ULessThanEqual,
        boolean,
        count,
        capacity64,
    );
    let rows_bytes = binary(ctx, &mut checks, Op::IMul, ulong, count, twenty_four);
    let prefix = ctx.const_int_of(ulong, 800);
    let expected_bytes = binary(ctx, &mut checks, Op::IAdd, ulong, rows_bytes, prefix);
    let exact = binary(ctx, &mut checks, Op::IEqual, boolean, expected_bytes, bytes);
    let mut valid = nonempty;
    for check in [stride_ok, reserved_ok, bytes_ok, count_ok, exact] {
        valid = binary(ctx, &mut checks, Op::LogicalAnd, boolean, valid, check);
    }
    checks.push(returned(valid));
    let block = |label, instructions| Block {
        label: Some(Instruction::new(Op::Label, None, Some(label), vec![])),
        instructions,
    };
    ctx.module.functions.push(Function {
        def: Some(Instruction::new(
            Op::Function,
            Some(boolean),
            Some(function),
            vec![
                Operand::FunctionControl(spirv::FunctionControl::NONE),
                Operand::IdRef(function_type),
            ],
        )),
        end: Some(inst(Op::FunctionEnd, vec![])),
        parameters: vec![],
        blocks: vec![
            block(entry, first),
            block(reject_short, vec![returned(denied)]),
            block(header, checks),
        ],
    });
    function
}
