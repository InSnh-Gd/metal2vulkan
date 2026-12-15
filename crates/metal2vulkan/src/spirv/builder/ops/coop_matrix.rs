//! Cooperative matrix constructors (`SPV_KHR_cooperative_matrix`): type interning,
//! `OpCooperativeMatrixLoadKHR`, `OpCooperativeMatrixStoreKHR`, and
//! `OpCooperativeMatrixMulAddKHR`.

use crate::spirv::builder::function::{check_access, FunctionBuilder};
use crate::spirv::builder::module::ModuleBuilder;
use crate::spirv::builder::ops::err;
use crate::spirv::error::{BResult, OperandRule};
use crate::spirv::ids::{TypeId, Value};
use crate::spirv::ir::{
    ConstBits, Constant, CoopMatrixInst, CoopMatrixLayout, CoopMatrixType, CoopMatrixUse, Inst,
    MemAccess, Scope, ScopeId, StorageClass, Type,
};

impl ModuleBuilder {
    /// Intern `OpTypeCooperativeMatrixKHR` at `Scope::Subgroup` with element type `elem`,
    /// dimensions `(rows, cols)`, and use role `use_kind`.
    pub fn coop_matrix_ty(
        &mut self,
        elem: TypeId,
        rows: u32,
        cols: u32,
        use_kind: CoopMatrixUse,
    ) -> BResult<TypeId> {
        let u32_ty = self.ty(Type::Int {
            width: 32,
            signed: false,
        })?;
        let scope_id = self.constant(Constant::Scalar {
            ty: u32_ty,
            bits: ConstBits(Scope::Subgroup.to_spirv() as u64),
        })?;
        let rows_id = self.constant(Constant::Scalar {
            ty: u32_ty,
            bits: ConstBits(u64::from(rows)),
        })?;
        let cols_id = self.constant(Constant::Scalar {
            ty: u32_ty,
            bits: ConstBits(u64::from(cols)),
        })?;
        let use_id = self.constant(Constant::Scalar {
            ty: u32_ty,
            bits: ConstBits(u64::from(use_kind.to_spirv())),
        })?;
        self.ty(Type::CoopMatrix(CoopMatrixType {
            elem,
            scope: ScopeId {
                scope: Scope::Subgroup,
                id: scope_id,
            },
            rows: rows_id,
            cols: cols_id,
            use_kind,
            use_id,
        }))
    }
}

impl FunctionBuilder<'_> {
    /// Check that `ptr` is a `Workgroup`, `StorageBuffer`, or `PhysicalStorageBuffer` pointer to
    /// a scalar or vector suitable for `OpCooperativeMatrix{Load,Store}KHR`.
    fn coop_matrix_ptr(&self, op: crate::spv::Op, ptr: Value) -> BResult<StorageClass> {
        let (class, pointee, _) = self.pointer(op, ptr)?;
        if !matches!(
            class,
            StorageClass::Workgroup
                | StorageClass::StorageBuffer
                | StorageClass::PhysicalStorageBuffer
        ) {
            return Err(err(op, OperandRule::Class(class)));
        }
        let pointee_ok = match self.mb().types().get(pointee)? {
            Type::Int { .. }
            | Type::Float { .. }
            | Type::BFloat16
            | Type::Float8E4M3
            | Type::Float8E5M2 => true,
            Type::Vector { elem, .. } => matches!(
                self.mb().types().get(*elem)?,
                Type::Int { .. }
                    | Type::Float { .. }
                    | Type::BFloat16
                    | Type::Float8E4M3
                    | Type::Float8E5M2
            ),
            _ => false,
        };
        if !pointee_ok {
            return Err(err(op, OperandRule::Category(0)));
        }
        Ok(class)
    }

    /// `OpCooperativeMatrixLoadKHR`: load a cooperative matrix of type `ty` from `ptr` with
    /// `layout`, `stride` (a 32-bit integer in units of `ptr`'s pointee type), and `access`.
    pub fn coop_matrix_load(
        &mut self,
        ty: TypeId,
        ptr: Value,
        layout: CoopMatrixLayout,
        stride: Value,
        access: MemAccess,
    ) -> BResult<Value> {
        const OP: crate::spv::Op = crate::spv::Op::CooperativeMatrixLoadKHR;
        if !matches!(self.mb().types().get(ty)?, Type::CoopMatrix(_)) {
            return Err(err(OP, OperandRule::ResultType));
        }
        let class = self.coop_matrix_ptr(OP, ptr)?;
        self.want(OP, 2, stride, |n| {
            n.is_int() && n.is_scalar() && n.width == 32
        })?;
        check_access(OP, class, access)?;
        let layout_id = self.u32_const(layout.to_spirv())?;
        self.emit(
            Inst::CoopMatrix(CoopMatrixInst::Load {
                ptr,
                layout,
                layout_id,
                stride,
                access,
            }),
            ty,
        )
    }

    /// `OpCooperativeMatrixStoreKHR`: store cooperative matrix `object` to `ptr` with `layout`,
    /// `stride` (a 32-bit integer in units of `ptr`'s pointee type), and `access`.
    pub fn coop_matrix_store(
        &mut self,
        ptr: Value,
        object: Value,
        layout: CoopMatrixLayout,
        stride: Value,
        access: MemAccess,
    ) -> BResult<()> {
        const OP: crate::spv::Op = crate::spv::Op::CooperativeMatrixStoreKHR;
        let class = self.coop_matrix_ptr(OP, ptr)?;
        if !matches!(
            self.mb().types().get(self.value_ty(object)?)?,
            Type::CoopMatrix(_)
        ) {
            return Err(err(OP, OperandRule::Category(1)));
        }
        self.want(OP, 3, stride, |n| {
            n.is_int() && n.is_scalar() && n.width == 32
        })?;
        check_access(OP, class, access)?;
        let layout_id = self.u32_const(layout.to_spirv())?;
        self.emit_void(Inst::CoopMatrix(CoopMatrixInst::Store {
            ptr,
            object,
            layout,
            layout_id,
            stride,
            access,
        }))
    }

    /// `OpCooperativeMatrixMulAddKHR`: `a * b + c`, returning a cooperative matrix of `c`'s type.
    pub fn coop_matrix_mul_add(&mut self, a: Value, b: Value, c: Value) -> BResult<Value> {
        const OP: crate::spv::Op = crate::spv::Op::CooperativeMatrixMulAddKHR;
        let a_ty = self.value_ty(a)?;
        let b_ty = self.value_ty(b)?;
        let c_ty = self.value_ty(c)?;
        let cm_of = |ty: TypeId, pos: u8| -> BResult<CoopMatrixType> {
            match self.mb().types().get(ty)? {
                Type::CoopMatrix(cm) => Ok(*cm),
                _ => Err(err(OP, OperandRule::Category(pos))),
            }
        };
        let cm_a = cm_of(a_ty, 0)?;
        let cm_b = cm_of(b_ty, 1)?;
        let cm_c = cm_of(c_ty, 2)?;
        if cm_a.use_kind != CoopMatrixUse::MatrixA
            || cm_b.use_kind != CoopMatrixUse::MatrixB
            || cm_c.use_kind != CoopMatrixUse::MatrixAccumulator
        {
            return Err(err(OP, OperandRule::Mismatch(0)));
        }
        if cm_a.scope.scope != cm_b.scope.scope || cm_a.scope.scope != cm_c.scope.scope {
            return Err(err(OP, OperandRule::Mismatch(1)));
        }
        let dim = |id| self.mb().consts().scalar_bits(id).map(|b| b.0);
        if dim(cm_a.rows) != dim(cm_c.rows)
            || dim(cm_b.cols) != dim(cm_c.cols)
            || dim(cm_a.cols) != dim(cm_b.rows)
        {
            return Err(err(OP, OperandRule::Mismatch(2)));
        }
        self.emit(
            Inst::CoopMatrix(CoopMatrixInst::MulAdd {
                a,
                b,
                c,
                operands: None,
            }),
            c_ty,
        )
    }
}
