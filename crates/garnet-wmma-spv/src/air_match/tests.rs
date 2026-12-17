// SPDX-License-Identifier: LGPL-3.0-or-later
use super::*;
use metal2vulkan_air::intrinsics::{Elem, SimdgroupSize};
use metal2vulkan_air::ir::build::{FunctionBuilder, ModuleBuilder};
use metal2vulkan_air::ir::{CallAttrs, FastMath, Global, IntFlags, Linkage, TailKind};

/// Build a synthetic AIR module representing an F1 tensor-destination `matmul2d` kernel.
#[allow(clippy::too_many_arguments)]
fn build_f1_module(
    entry: &str,
    desc_fields: [u64; 7],
    sg: u32,
    run_symbol: &str,
    arg_types: [&str; 3],
    origin_scale_m: u64,
    origin_scale_n: u64,
    extra_side_effect: bool,
) -> ModuleParts {
    let mut mb = ModuleBuilder::new();
    let void = mb.void();
    let i8t = mb.int(8);
    let i32t = mb.int(32);
    let i64t = mb.int(64);
    let v2i32 = mb.vector(i32t, 2);
    let p_dev = mb.ptr(AddrSpace::Device);
    let p_th = mb.ptr(AddrSpace::Thread);
    let p_const = mb.ptr(AddrSpace::Constant);

    // Descriptor struct type & constant global.
    let desc_ty = mb.struct_ty(&[i32t, i32t, i32t, i8t, i8t, i8t, i32t]);
    let f_consts = [
        mb.constant(i32t, Const::Int(desc_fields[0])),
        mb.constant(i32t, Const::Int(desc_fields[1])),
        mb.constant(i32t, Const::Int(desc_fields[2])),
        mb.constant(i8t, Const::Int(desc_fields[3])),
        mb.constant(i8t, Const::Int(desc_fields[4])),
        mb.constant(i8t, Const::Int(desc_fields[5])),
        mb.constant(i32t, Const::Int(desc_fields[6])),
    ];
    let desc_init = mb.constant(desc_ty, Const::Aggregate(f_consts.into()));
    let g_name = mb.sym("desc_const");
    let desc_global = mb.global(Global {
        name: g_name,
        value_ty: desc_ty,
        space: AddrSpace::Constant,
        constant: true,
        init: Some(desc_init),
        externally_initialized: false,
        linkage: Linkage::Internal,
        visibility: Default::default(),
        unnamed_addr: Default::default(),
        align: None,
        section: None,
        thread_local: false,
    });
    let desc_addr = mb.global_addr(desc_global);

    // Tensor view wrapper struct: { [2 x i32], ptr addrspace(1) }
    let arr2 = mb.array(i32t, 2);
    let view_ty = mb.struct_ty(&[arr2, p_dev]);

    // Declarations: air.get_simdgroup_size.i32 and matmul2d run.
    let sg_fn_ty = mb.fn_ty(i32t, &[]);
    let sg_decl = mb.declare("air.get_simdgroup_size.i32", sg_fn_ty);

    let run_fn_ty = mb.fn_ty(void, &[p_const, p_th, i32t, p_th, i32t, p_th, i32t, i32t]);
    let run_decl = mb.declare(run_symbol, run_fn_ty);
    let sec_sym = mb.sym("air.externally_defined");
    mb.func_mut(run_decl).unwrap().section = Some(Section::Other(sec_sym));

    let extra_decl = if extra_side_effect {
        let et = mb.fn_ty(void, &[]);
        Some(mb.declare("unknown_side_effect", et))
    } else {
        None
    };

    // Define entry function.
    let k_fn_ty = mb.fn_ty(void, &[p_dev, p_dev, p_dev, v2i32]);
    let c0 = mb.const_int(i32t, 0);
    let c1 = mb.const_int(i32t, 1);
    let c0_64 = mb.const_int(i64t, 0);
    let c1_64 = mb.const_int(i64t, 1);
    let c_sm = mb.const_int(i32t, origin_scale_m);
    let c_sn = mb.const_int(i32t, origin_scale_n);
    let c_sg = mb.const_int(i32t, u64::from(sg));
    let c_off = mb.const_int(i32t, 1); // DescriptorType::Offset

    let mut fb = mb.define(entry, k_fn_ty);
    let k_id = fb.id();
    let a_arg = fb.arg(0);
    let b_arg = fb.arg(1);
    let c_arg = fb.arg(2);
    let tgid = fb.arg(3);

    let tgid_x = fb.push(i32t, InstKind::ExtractElement { vec: tgid, idx: c0 });
    let tgid_y = fb.push(i32t, InstKind::ExtractElement { vec: tgid, idx: c1 });
    let gx = fb.push(
        i32t,
        InstKind::BinOp {
            op: BinOp::Mul,
            flags: IntFlags::default(),
            fmf: FastMath::NONE,
            a: tgid_x,
            b: c_sn,
        },
    );
    let gy = fb.push(
        i32t,
        InstKind::BinOp {
            op: BinOp::Mul,
            flags: IntFlags::default(),
            fmf: FastMath::NONE,
            a: tgid_y,
            b: c_sm,
        },
    );

    let tl = desc_fields[3] != 0;
    let tr = desc_fields[4] != 0;
    let make_view = |fb: &mut FunctionBuilder<'_>, backing: Value, o0: Value, o1: Value| {
        let v = fb.push(
            p_th,
            InstKind::Alloca {
                ty: view_ty,
                count: c1,
                align: None,
            },
        );
        let p_back = fb.push(
            p_th,
            InstKind::Gep {
                src_ty: view_ty,
                base: v,
                indices: [c0_64, c1].into(),
                inbounds: true,
            },
        );
        fb.push(
            void,
            InstKind::Store {
                val: backing,
                ptr: p_back,
                align: None,
                volatile: false,
                atomic: None,
            },
        );
        let p_o0 = fb.push(
            p_th,
            InstKind::Gep {
                src_ty: view_ty,
                base: v,
                indices: [c0_64, c0, c0_64].into(),
                inbounds: true,
            },
        );
        fb.push(
            void,
            InstKind::Store {
                val: o0,
                ptr: p_o0,
                align: None,
                volatile: false,
                atomic: None,
            },
        );
        let p_o1 = fb.push(
            p_th,
            InstKind::Gep {
                src_ty: view_ty,
                base: v,
                indices: [c0_64, c0, c1_64].into(),
                inbounds: true,
            },
        );
        fb.push(
            void,
            InstKind::Store {
                val: o1,
                ptr: p_o1,
                align: None,
                volatile: false,
                atomic: None,
            },
        );
        v
    };

    let va = make_view(
        &mut fb,
        a_arg,
        if tl { gy } else { c0 },
        if tl { c0 } else { gy },
    );
    let vb = make_view(
        &mut fb,
        b_arg,
        if tr { c0 } else { gx },
        if tr { gx } else { c0 },
    );
    let vc = make_view(&mut fb, c_arg, gx, gy);

    let sg_sz = fb.push(
        i32t,
        InstKind::Call(Box::new(Call {
            callee: Callee::Air {
                decl: sg_decl,
                op: AirIntrinsic::SimdgroupSize(SimdgroupSize { ty: Elem::I32 }),
            },
            args: [].into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    let threads = fb.push(
        i32t,
        InstKind::BinOp {
            op: BinOp::Mul,
            flags: IntFlags::default(),
            fmf: FastMath::NONE,
            a: sg_sz,
            b: c_sg,
        },
    );
    if let Some(ed) = extra_decl {
        fb.push(
            void,
            InstKind::Call(Box::new(Call {
                callee: Callee::Direct(ed),
                args: [].into(),
                fmf: FastMath::NONE,
                tail: TailKind::None,
                attrs: Some(Box::new(CallAttrs::default())),
                range: None,
            })),
        );
    }
    fb.push(
        void,
        InstKind::Call(Box::new(Call {
            callee: Callee::Direct(run_decl),
            args: [desc_addr, va, c_off, vb, c_off, vc, c_off, threads].into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    fb.push(void, InstKind::Ret(None));
    fb.finish();

    // Build !air.kernel metadata.
    let mut input_mds = Vec::new();
    for (idx, ty_name) in arg_types.iter().enumerate() {
        let p_idx = mb.constant(i32t, Const::Int(idx as u64));
        let m_idx = mb.md(Md::Value(p_idx));
        let m_tensor = mb.md_string("air.tensor");
        let m_loc = mb.md_string("air.location_index");
        let slot_c = mb.constant(i32t, Const::Int(idx as u64));
        let m_slot = mb.md(Md::Value(slot_c));
        let one_c = mb.constant(i32t, Const::Int(1));
        let m_one = mb.md(Md::Value(one_c));
        let m_acc = mb.md_string(if idx == 2 {
            "air.read_write"
        } else {
            "air.read"
        });
        let m_as = mb.md_string("air.address_space");
        let m_tn_k = mb.md_string("air.arg_type_name");
        let m_tn_v = mb.md_string(&format!("tensor<{ty_name}, dextents<int, 2>>"));
        let node = mb.md_node(&[
            Some(m_idx),
            Some(m_tensor),
            Some(m_loc),
            Some(m_slot),
            Some(m_one),
            Some(m_acc),
            Some(m_as),
            Some(m_one),
            Some(m_tn_k),
            Some(m_tn_v),
        ]);
        input_mds.push(Some(node));
    }
    let p3 = mb.constant(i32t, Const::Int(3));
    let m_p3 = mb.md(Md::Value(p3));
    let m_tgid = mb.md_string("air.threadgroup_position_in_grid");
    input_mds.push(Some(mb.md_node(&[Some(m_p3), Some(m_tgid)])));

    let inputs_list = mb.md_node(&input_mds);
    let empty_out = mb.md_node(&[]);
    let fn_ptr = mb.ptr(AddrSpace::Generic);
    let fn_c = mb.constant(fn_ptr, Const::FuncAddr(k_id));
    let m_fn = mb.md(Md::Value(fn_c));
    let k_node = mb.md_node(&[Some(m_fn), Some(empty_out), Some(inputs_list)]);
    mb.named_md("air.kernel", &[k_node]);

    mb.finish_parts().unwrap()
}

#[test]
fn f1_matches_dynamic_and_static_k_and_transposes() {
    // Dynamic K (encoded as 0 like macOS 26), 128x64 sg=4 FP16->F32
    let p = build_f1_module(
        "gemm_f16",
        [128, 64, 0, 0, 0, 0, 0],
        4,
        "__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32",
        ["half", "half", "float"],
        128,
        64,
        false,
    );
    let m = match_module(&p, Some("gemm_f16")).expect("F1 f16 dynamic K");
    assert_eq!(m.form, MatchedForm::F1TensorDest);
    assert_eq!(m.spec.ty, MmaType::F16_F32);
    assert_eq!(m.spec.tile.bm, 128);
    assert_eq!(m.spec.tile.bn, 64);
    assert_eq!(m.spec.tile.simdgroups, 4);
    assert_eq!(m.spec.k, KDim::Dynamic);
    assert_eq!(m.spec.swizzle_group_m, 8);

    // Static K, NT transpose, uchar -> int (u8_i32)
    let p_u8 = build_f1_module(
        "gemm_u8_nt",
        [64, 64, 256, 0, 1, 0, 1],
        4,
        "__tensorops_impl_matmul2d_op_run_dv_ui8_dv_ui8_dv_i32",
        ["uchar", "uchar", "int"],
        64,
        64,
        false,
    );
    let m_u8 = match_module(&p_u8, None).expect("F1 u8->i32 static K NT");
    assert_eq!(m_u8.spec.ty, MmaType::U8_I32);
    assert_eq!(m_u8.spec.k, KDim::Static(256));
    assert_eq!(m_u8.spec.transpose, (false, true));
    assert_eq!(m_u8.spec.mode, Mode::MultiplyAccumulate);
    crate::emit(&m_u8.spec).expect("emitted matched F1 kernel");
}

#[test]
fn f2_matches_cooperative_tensor_k_loop() {
    let mut mb = ModuleBuilder::new();
    let void = mb.void();
    let i8t = mb.int(8);
    let i16t = mb.int(16);
    let i32t = mb.int(32);
    let i64t = mb.int(64);
    let i1t = mb.int(1);
    let v2i32 = mb.vector(i32t, 2);
    let p_dev = mb.ptr(AddrSpace::Device);
    let p_th = mb.ptr(AddrSpace::Thread);
    let p_const = mb.ptr(AddrSpace::Constant);

    let desc_ty = mb.struct_ty(&[i32t, i32t, i32t, i8t, i8t, i8t, i32t]);
    // 64x64x32 multiply_accumulate
    let f_consts = [
        mb.constant(i32t, Const::Int(64)),
        mb.constant(i32t, Const::Int(64)),
        mb.constant(i32t, Const::Int(32)),
        mb.constant(i8t, Const::Int(0)),
        mb.constant(i8t, Const::Int(0)),
        mb.constant(i8t, Const::Int(0)),
        mb.constant(i32t, Const::Int(1)),
    ];
    let desc_init = mb.constant(desc_ty, Const::Aggregate(f_consts.into()));
    let gn = mb.sym("d64");
    let dg = mb.global(Global {
        name: gn,
        value_ty: desc_ty,
        space: AddrSpace::Constant,
        constant: true,
        init: Some(desc_init),
        externally_initialized: false,
        linkage: Linkage::Internal,
        visibility: Default::default(),
        unnamed_addr: Default::default(),
        align: None,
        section: None,
        thread_local: false,
    });
    let desc_addr = mb.global_addr(dg);

    let arr2 = mb.array(i32t, 2);
    let view_ty = mb.struct_ty(&[arr2, p_dev]);

    let sec = mb.sym("air.externally_defined");
    let sg_ty = mb.fn_ty(i32t, &[]);
    let sg_decl = mb.declare("air.get_simdgroup_size.i32", sg_ty);
    let ext_ty = mb.fn_ty(i32t, &[p_dev, i16t, i16t]);
    let ext_decl = mb.declare("air.get_extent_global_tensor.i32", ext_ty);

    let init_ty = mb.fn_ty(
        void,
        &[
            i32t, i32t, i32t, i32t, i8t, i8t, i8t, i32t, p_th, i32t, i32t, i32t, i32t,
        ],
    );
    let init_decl = mb.declare(
        "__tensorops_impl_matmul2d_op_cooperative_tensor_init",
        init_ty,
    );
    mb.func_mut(init_decl).unwrap().section = Some(Section::Other(sec));

    let gep_ty = mb.fn_ty(
        p_th,
        &[
            i32t, i32t, i32t, i32t, i8t, i8t, i8t, i32t, p_th, i16t, i32t, i32t, i32t,
        ],
    );
    let gep_decl = mb.declare(
        "__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer",
        gep_ty,
    );
    mb.func_mut(gep_decl).unwrap().section = Some(Section::Other(sec));

    let run_ty = mb.fn_ty(void, &[p_const, p_th, i32t, p_th, i32t, p_th, i32t]);
    let run_decl = mb.declare(
        "__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32",
        run_ty,
    );
    mb.func_mut(run_decl).unwrap().section = Some(Section::Other(sec));

    let st_ty = mb.fn_ty(
        void,
        &[
            i32t, i32t, i32t, i32t, i8t, i8t, i8t, i32t, p_th, p_th, i32t, i32t, i32t, i32t, i32t,
        ],
    );
    let st_decl = mb.declare(
        "__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32",
        st_ty,
    );
    mb.func_mut(st_decl).unwrap().section = Some(Section::Other(sec));

    let k_fn_ty = mb.fn_ty(void, &[p_dev, p_dev, p_dev, v2i32]);
    let c0 = mb.const_int(i32t, 0);
    let c1 = mb.const_int(i32t, 1);
    let c2 = mb.const_int(i32t, 2);
    let c4 = mb.const_int(i32t, 4);
    let c32 = mb.const_int(i32t, 32);
    let c64 = mb.const_int(i32t, 64);
    let c0_8 = mb.const_int(i8t, 0);
    let c0_16 = mb.const_int(i16t, 0);
    let c2_16 = mb.const_int(i16t, 2);
    let c_res = mb.const_int(i16t, u64::from(RESERVED_INDEX));
    let c0_64 = mb.const_int(i64t, 0);
    let c1_64 = mb.const_int(i64t, 1);
    let c_b16 = mb.const_int(i32t, u64::from(AirDataType::BFloat16.bits()));
    let c_f32 = mb.const_int(i32t, u64::from(AirDataType::Float32.bits()));

    let mut fb = mb.define("f2_bf16", k_fn_ty);
    let k_id = fb.id();
    let b_entry = BlockId::new(0);
    let b_hdr = fb.block();
    let b_body = fb.block();
    let b_exit = fb.block();

    let a_arg = fb.arg(0);
    let b_arg = fb.arg(1);
    let c_arg = fb.arg(2);
    let tgid = fb.arg(3);

    let tx = fb.push(i32t, InstKind::ExtractElement { vec: tgid, idx: c0 });
    let ty = fb.push(i32t, InstKind::ExtractElement { vec: tgid, idx: c1 });
    let gx = fb.push(
        i32t,
        InstKind::BinOp {
            op: BinOp::Mul,
            flags: IntFlags::default(),
            fmf: FastMath::NONE,
            a: tx,
            b: c64,
        },
    );
    let gy = fb.push(
        i32t,
        InstKind::BinOp {
            op: BinOp::Mul,
            flags: IntFlags::default(),
            fmf: FastMath::NONE,
            a: ty,
            b: c64,
        },
    );
    let sg_sz = fb.push(
        i32t,
        InstKind::Call(Box::new(Call {
            callee: Callee::Air {
                decl: sg_decl,
                op: AirIntrinsic::SimdgroupSize(SimdgroupSize { ty: Elem::I32 }),
            },
            args: [].into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    let threads = fb.push(
        i32t,
        InstKind::BinOp {
            op: BinOp::Mul,
            flags: IntFlags::default(),
            fmf: FastMath::NONE,
            a: sg_sz,
            b: c4,
        },
    );
    let k_ext = fb.push(
        i32t,
        InstKind::Call(Box::new(Call {
            callee: Callee::UnknownIntrinsic(ext_decl),
            args: [a_arg, c2_16, c0_16].into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    let coop_buf = fb.push(
        p_th,
        InstKind::Alloca {
            ty: i8t,
            count: c64,
            align: None,
        },
    );
    fb.push(
        void,
        InstKind::Call(Box::new(Call {
            callee: Callee::Direct(init_decl),
            args: [
                c2, c64, c64, c32, c0_8, c0_8, c0_8, c1, coop_buf, c_b16, c_b16, c_f32, threads,
            ]
            .into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    let coop_ptr = fb.push(
        p_th,
        InstKind::Call(Box::new(Call {
            callee: Callee::Direct(gep_decl),
            args: [
                c2, c64, c64, c32, c0_8, c0_8, c0_8, c1, coop_buf, c_res, c_b16, c_b16, c_f32,
            ]
            .into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    fb.push(
        void,
        InstKind::Br {
            dest: b_hdr,
            hints: None,
        },
    );

    // Header
    fb.switch_to(b_hdr);
    // Reserve PHI placeholder after building body or use provisional ID via known next index.
    // Push k_next in body first so we can wire PHI cleanly.
    fb.switch_to(b_body);
    // Create k_phi in header first? FunctionBuilder appends per-block; compute k_phi ID by
    // pushing PHI in header referencing k_next once we know it—actually FunctionBuilder does
    // not allow patching, so let's test the clean loop with known provisional id:
    // Actually in FunctionBuilder, provisional IDs are sequential `tmp.len()`!
    // Let's switch back to header and compute exact provisional IDs:
    fb.switch_to(b_hdr);
    let k_phi_prov = InstId::new(11); // Wait: let's avoid brittle index math!
                                      // Push a placeholder-free loop by switching to body only AFTER we know k_next's id?
                                      // No: k_next depends on k_phi, k_phi depends on k_next. We can push k_next first? No,
                                      // k_next needs k_phi's Value. Let's inspect `fb.push` return value!
                                      // Wait: `k_phi` is the very next push, so `k_phi`'s Value is `Value::Inst(k_phi_id)`,
                                      // and we can compute `k_next_id` deterministically as `k_phi_id + 3` (phi, icmp, condbr, then k_next is the first inst of b_body)!
    let _ = k_phi_prov;
    let phi_id_est = match fb.push(
        i32t,
        InstKind::BinOp {
            op: BinOp::Add,
            flags: IntFlags::default(),
            fmf: FastMath::NONE,
            a: c0,
            b: c0,
        },
    ) {
        Value::Inst(id) => id.raw(),
        _ => unreachable!(),
    };
    let k_phi_id = InstId::new(phi_id_est + 1);
    let k_next_id = InstId::new(phi_id_est + 4);
    let k_phi = fb.push(
        i32t,
        InstKind::Phi {
            incoming: [(c0, b_entry), (Value::Inst(k_next_id), b_body)].into(),
            fmf: FastMath::NONE,
        },
    );
    assert_eq!(k_phi, Value::Inst(k_phi_id));
    let cond = fb.push(
        i1t,
        InstKind::ICmp {
            pred: IntPredicate::Ult,
            a: k_phi,
            b: k_ext,
        },
    );
    fb.push(
        void,
        InstKind::CondBr {
            c: cond,
            t: b_body,
            f: b_exit,
            hints: None,
        },
    );

    // Body
    fb.switch_to(b_body);
    let k_next = fb.push(
        i32t,
        InstKind::BinOp {
            op: BinOp::Add,
            flags: IntFlags::default(),
            fmf: FastMath::NONE,
            a: k_phi,
            b: c32,
        },
    );
    assert_eq!(k_next, Value::Inst(k_next_id));

    let push_view = |fb: &mut FunctionBuilder<'_>, backing: Value, o0: Value, o1: Value| {
        let v = fb.push(
            p_th,
            InstKind::Alloca {
                ty: view_ty,
                count: c1,
                align: None,
            },
        );
        let pb = fb.push(
            p_th,
            InstKind::Gep {
                src_ty: view_ty,
                base: v,
                indices: [c0_64, c1].into(),
                inbounds: true,
            },
        );
        fb.push(
            void,
            InstKind::Store {
                val: backing,
                ptr: pb,
                align: None,
                volatile: false,
                atomic: None,
            },
        );
        let p0 = fb.push(
            p_th,
            InstKind::Gep {
                src_ty: view_ty,
                base: v,
                indices: [c0_64, c0, c0_64].into(),
                inbounds: true,
            },
        );
        fb.push(
            void,
            InstKind::Store {
                val: o0,
                ptr: p0,
                align: None,
                volatile: false,
                atomic: None,
            },
        );
        let p1 = fb.push(
            p_th,
            InstKind::Gep {
                src_ty: view_ty,
                base: v,
                indices: [c0_64, c0, c1_64].into(),
                inbounds: true,
            },
        );
        fb.push(
            void,
            InstKind::Store {
                val: o1,
                ptr: p1,
                align: None,
                volatile: false,
                atomic: None,
            },
        );
        v
    };
    let va = push_view(&mut fb, a_arg, k_phi, gy);
    let vb = push_view(&mut fb, b_arg, gx, k_phi);
    fb.push(
        void,
        InstKind::Call(Box::new(Call {
            callee: Callee::Direct(run_decl),
            args: [desc_addr, va, c1, vb, c1, coop_ptr, threads].into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    fb.push(
        void,
        InstKind::Br {
            dest: b_hdr,
            hints: None,
        },
    );

    // Exit
    fb.switch_to(b_exit);
    let vc = push_view(&mut fb, c_arg, gx, gy);
    fb.push(
        void,
        InstKind::Call(Box::new(Call {
            callee: Callee::Direct(st_decl),
            args: [
                c2, c64, c64, c32, c0_8, c0_8, c0_8, c1, coop_buf, vc, c1, c2, c_b16, c_b16,
                threads,
            ]
            .into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    fb.push(void, InstKind::Ret(None));
    fb.finish();

    // Metadata
    let mut input_mds = Vec::new();
    for (idx, ty_name) in ["bfloat", "bfloat", "float"].iter().enumerate() {
        let p_idx = mb.constant(i32t, Const::Int(idx as u64));
        let m_idx = mb.md(Md::Value(p_idx));
        let m_tensor = mb.md_string("air.tensor");
        let m_loc = mb.md_string("air.location_index");
        let slot_c = mb.constant(i32t, Const::Int(idx as u64));
        let m_slot = mb.md(Md::Value(slot_c));
        let one_c = mb.constant(i32t, Const::Int(1));
        let m_one = mb.md(Md::Value(one_c));
        let m_acc = mb.md_string(if idx == 2 {
            "air.read_write"
        } else {
            "air.read"
        });
        let m_as = mb.md_string("air.address_space");
        let m_tn_k = mb.md_string("air.arg_type_name");
        let m_tn_v = mb.md_string(&format!("tensor<{ty_name}, dextents<int, 2>>"));
        input_mds.push(Some(mb.md_node(&[
            Some(m_idx),
            Some(m_tensor),
            Some(m_loc),
            Some(m_slot),
            Some(m_one),
            Some(m_acc),
            Some(m_as),
            Some(m_one),
            Some(m_tn_k),
            Some(m_tn_v),
        ])));
    }
    let p3 = mb.constant(i32t, Const::Int(3));
    let m_p3 = mb.md(Md::Value(p3));
    let m_tgid = mb.md_string("air.threadgroup_position_in_grid");
    input_mds.push(Some(mb.md_node(&[Some(m_p3), Some(m_tgid)])));

    let inputs_list = mb.md_node(&input_mds);
    let empty_out = mb.md_node(&[]);
    let fn_ptr = mb.ptr(AddrSpace::Generic);
    let fn_c = mb.constant(fn_ptr, Const::FuncAddr(k_id));
    let m_fn = mb.md(Md::Value(fn_c));
    let k_node = mb.md_node(&[Some(m_fn), Some(empty_out), Some(inputs_list)]);
    mb.named_md("air.kernel", &[k_node]);

    let parts = mb.finish_parts().unwrap();
    let matched = match_module(&parts, Some("f2_bf16")).expect("F2 bf16 K-loop");
    assert_eq!(matched.form, MatchedForm::F2CoopLoop);
    assert_eq!(matched.spec.ty, MmaType::BF16_F32);
    assert_eq!(matched.spec.k, KDim::Dynamic);
    assert_eq!(matched.spec.mode, Mode::Multiply);
    assert_eq!(matched.spec.tile.bm, 64);
    assert_eq!(matched.spec.tile.bn, 64);
    assert_eq!(matched.spec.tile.simdgroups, 4);
    crate::emit(&matched.spec).expect("emit matched F2 kernel");
}

#[test]
fn air_match_fails_closed_on_negative_cases() {
    // 1. Tile not in table (24x24)
    let bad_tile = build_f1_module(
        "bad_tile",
        [24, 24, 0, 0, 0, 0, 0],
        1,
        "__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32",
        ["half", "half", "float"],
        24,
        24,
        false,
    );
    assert!(matches!(
        match_module(&bad_tile, None),
        Err(Refuse::UnsupportedTile { .. })
    ));

    // 2. Unsupported element type (float x float -> float)
    let bad_ty = build_f1_module(
        "bad_ty",
        [16, 16, 0, 0, 0, 0, 0],
        1,
        "__tensorops_impl_matmul2d_op_run_dv_f32_dv_f32_dv_f32",
        ["float", "float", "float"],
        16,
        16,
        false,
    );
    assert!(matches!(
        match_module(&bad_ty, None),
        Err(Refuse::UnsupportedType(_))
    ));

    // 3. Non-affine / mismatched slice origin scale (32 instead of 16)
    let bad_origin = build_f1_module(
        "bad_origin",
        [16, 16, 0, 0, 0, 0, 0],
        1,
        "__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32",
        ["half", "half", "float"],
        32,
        16,
        false,
    );
    assert!(matches!(
        match_module(&bad_origin, None),
        Err(Refuse::NonAffineOrigin(_))
    ));

    // 4. Extra side effect call
    let side_fx = build_f1_module(
        "side_fx",
        [16, 16, 0, 0, 0, 0, 0],
        1,
        "__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32",
        ["half", "half", "float"],
        16,
        16,
        true,
    );
    assert!(matches!(
        match_module(&side_fx, None),
        Err(Refuse::SideEffect(_))
    ));

    // 5. Malformed binary container bytes
    assert!(matches!(
        match_air_bytes(b"NOT_A_METALLIB", None),
        Err(Refuse::InvalidAir(_))
    ));
}

#[derive(Clone, Copy)]
enum TestEpKind {
    BiasRelu,
    BiasReluBadIndex,
    SiLU,
    GeLUTanh,
    ScaleClamp,
    ExoticSin,
}

fn build_f2_epilogue_module(kind: TestEpKind) -> ModuleParts {
    use metal2vulkan_air::intrinsics::{NumTy, Precision};

    let with_bias = matches!(kind, TestEpKind::BiasRelu | TestEpKind::BiasReluBadIndex);
    let mut mb = ModuleBuilder::new();
    let void = mb.void();
    let i1t = mb.int(1);
    let i8t = mb.int(8);
    let i16t = mb.int(16);
    let i32t = mb.int(32);
    let i64t = mb.int(64);
    let f32t = mb.float();
    let v2i32 = mb.vector(i32t, 2);
    let p_dev = mb.ptr(AddrSpace::Device);
    let p_th = mb.ptr(AddrSpace::Thread);
    let p_const = mb.ptr(AddrSpace::Constant);

    let desc_ty = mb.struct_ty(&[i32t, i32t, i32t, i8t, i8t, i8t, i32t]);
    let f_consts = [
        mb.constant(i32t, Const::Int(32)),
        mb.constant(i32t, Const::Int(32)),
        mb.constant(i32t, Const::Int(32)),
        mb.constant(i8t, Const::Int(0)),
        mb.constant(i8t, Const::Int(0)),
        mb.constant(i8t, Const::Int(0)),
        mb.constant(i32t, Const::Int(1)),
    ];
    let desc_init = mb.constant(desc_ty, Const::Aggregate(f_consts.into()));
    let g_name = mb.sym("desc_ep");
    let desc_global = mb.global(Global {
        name: g_name,
        value_ty: desc_ty,
        space: AddrSpace::Constant,
        constant: true,
        init: Some(desc_init),
        externally_initialized: false,
        linkage: Linkage::Internal,
        visibility: Default::default(),
        unnamed_addr: Default::default(),
        align: None,
        section: None,
        thread_local: false,
    });
    let desc_addr = mb.global_addr(desc_global);

    let arr2 = mb.array(i32t, 2);
    let view_ty = mb.struct_ty(&[arr2, p_dev]);
    let sec = mb.sym("air.externally_defined");

    let sg_ty = mb.fn_ty(i32t, &[]);
    let sg_decl = mb.declare("air.get_simdgroup_size.i32", sg_ty);
    let init_ty = mb.fn_ty(
        void,
        &[
            i32t, i32t, i32t, i32t, i8t, i8t, i8t, i32t, p_th, i32t, i32t, i32t, i32t,
        ],
    );
    let init_decl = mb.declare(
        "__tensorops_impl_matmul2d_op_cooperative_tensor_init",
        init_ty,
    );
    mb.func_mut(init_decl).unwrap().section = Some(Section::Other(sec));

    let num_ty = mb.fn_ty(
        i16t,
        &[
            i32t, i32t, i32t, i32t, i8t, i8t, i8t, i32t, p_th, i32t, i32t, i32t,
        ],
    );
    let num_decl = mb.declare(
        "__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements",
        num_ty,
    );
    mb.func_mut(num_decl).unwrap().section = Some(Section::Other(sec));

    let valid_ty = mb.fn_ty(
        i1t,
        &[
            i32t, i32t, i32t, i32t, i8t, i8t, i8t, i32t, p_th, i16t, i32t, i32t, i32t, i32t,
        ],
    );
    let valid_decl = mb.declare(
        "__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element",
        valid_ty,
    );
    mb.func_mut(valid_decl).unwrap().section = Some(Section::Other(sec));

    let coord_ty = mb.fn_ty(
        void,
        &[
            i32t, i32t, i32t, i32t, i8t, i8t, i8t, i32t, p_th, i16t, p_th, i32t, i32t, i32t, i32t,
            i32t,
        ],
    );
    let coord_decl = mb.declare(
        "__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate",
        coord_ty,
    );
    mb.func_mut(coord_decl).unwrap().section = Some(Section::Other(sec));

    let gep_ty = mb.fn_ty(
        p_th,
        &[
            i32t, i32t, i32t, i32t, i8t, i8t, i8t, i32t, p_th, i16t, i32t, i32t, i32t,
        ],
    );
    let gep_decl = mb.declare(
        "__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer",
        gep_ty,
    );
    mb.func_mut(gep_decl).unwrap().section = Some(Section::Other(sec));

    let run_ty = mb.fn_ty(void, &[p_const, p_th, i32t, p_th, i32t, p_th, i32t]);
    let run_decl = mb.declare(
        "__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_f16_f32",
        run_ty,
    );
    mb.func_mut(run_decl).unwrap().section = Some(Section::Other(sec));

    let st_ty = mb.fn_ty(
        void,
        &[
            i32t, i32t, i32t, i32t, i8t, i8t, i8t, i32t, p_th, p_th, i32t, i32t, i32t, i32t, i32t,
        ],
    );
    let st_decl = mb.declare(
        "__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_f32",
        st_ty,
    );
    mb.func_mut(st_decl).unwrap().section = Some(Section::Other(sec));

    let f1_ty = mb.fn_ty(f32t, &[f32t]);
    let f2_ty = mb.fn_ty(f32t, &[f32t, f32t]);
    let f3_ty = mb.fn_ty(f32t, &[f32t, f32t, f32t]);
    let fmax_decl = mb.declare("air.fast_fmax.f32", f2_ty);
    let clamp_decl = mb.declare("air.clamp.f32", f3_ty);
    let exp_decl = mb.declare("air.fast_exp.f32", f1_ty);
    let tanh_decl = mb.declare("air.fast_tanh.f32", f1_ty);
    let sin_decl = mb.declare("air.sin.f32", f1_ty);

    let k_fn_ty = if with_bias {
        mb.fn_ty(void, &[p_dev, p_dev, p_dev, p_dev, v2i32])
    } else {
        mb.fn_ty(void, &[p_dev, p_dev, p_dev, v2i32])
    };

    let c0 = mb.const_int(i32t, 0);
    let c1 = mb.const_int(i32t, 1);
    let c2 = mb.const_int(i32t, 2);
    let c32 = mb.const_int(i32t, 32);
    let c0_8 = mb.const_int(i8t, 0);
    let c0_64 = mb.const_int(i64t, 0);
    let c1_64 = mb.const_int(i64t, 1);
    let c_res = mb.const_int(i16t, 0xFFFF);
    let c_f16 = mb.const_int(i32t, u64::from(AirDataType::Float16.bits()));
    let c_f32 = mb.const_int(i32t, u64::from(AirDataType::Float32.bits()));
    let c_i32_dt = mb.const_int(i32t, u64::from(AirDataType::Int32.bits()));
    let c_f0 = Value::Const(mb.constant(f32t, Const::Float(0.0f32.to_bits() as u64)));
    let c_f1 = Value::Const(mb.constant(f32t, Const::Float(1.0f32.to_bits() as u64)));
    let c_f05 = Value::Const(mb.constant(f32t, Const::Float(0.5f32.to_bits() as u64)));
    let c_fn1 = Value::Const(mb.constant(f32t, Const::Float((-1.0f32).to_bits() as u64)));
    let c_gelu_k = Value::Const(mb.constant(f32t, Const::Float(0.044_715f32.to_bits() as u64)));
    let c_gelu_s = Value::Const(mb.constant(f32t, Const::Float(0.797_884_6f32.to_bits() as u64)));

    let mut fb = mb.define("gemm_ep", k_fn_ty);
    let k_id = fb.id();
    let a_arg = fb.arg(0);
    let b_arg = fb.arg(1);
    let c_arg = fb.arg(2);
    let bias_arg = with_bias.then(|| fb.arg(3));
    let tgid = fb.arg(if with_bias { 4 } else { 3 });

    let b_entry = BlockId::new(0);
    let b_hdr = fb.block();
    let b_body = fb.block();
    let b_then = fb.block();
    let b_latch = fb.block();
    let b_exit = fb.block();

    let tgid_x = fb.push(i32t, InstKind::ExtractElement { vec: tgid, idx: c0 });
    let tgid_y = fb.push(i32t, InstKind::ExtractElement { vec: tgid, idx: c1 });
    let gx = fb.push(
        i32t,
        InstKind::BinOp {
            op: BinOp::Mul,
            flags: IntFlags::default(),
            fmf: FastMath::NONE,
            a: tgid_x,
            b: c32,
        },
    );
    let gy = fb.push(
        i32t,
        InstKind::BinOp {
            op: BinOp::Mul,
            flags: IntFlags::default(),
            fmf: FastMath::NONE,
            a: tgid_y,
            b: c32,
        },
    );
    let threads = fb.push(
        i32t,
        InstKind::Call(Box::new(Call {
            callee: Callee::Air {
                decl: sg_decl,
                op: AirIntrinsic::SimdgroupSize(SimdgroupSize { ty: Elem::I32 }),
            },
            args: [].into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    let coop_buf = fb.push(
        p_th,
        InstKind::Alloca {
            ty: i8t,
            count: c32,
            align: None,
        },
    );
    let coords_buf = fb.push(
        p_th,
        InstKind::Alloca {
            ty: arr2,
            count: c1,
            align: None,
        },
    );
    fb.push(
        void,
        InstKind::Call(Box::new(Call {
            callee: Callee::Direct(init_decl),
            args: [
                c2, c32, c32, c32, c0_8, c0_8, c0_8, c1, coop_buf, c_f16, c_f16, c_f32, threads,
            ]
            .into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    let coop_ptr = fb.push(
        p_th,
        InstKind::Call(Box::new(Call {
            callee: Callee::Direct(gep_decl),
            args: [
                c2, c32, c32, c32, c0_8, c0_8, c0_8, c1, coop_buf, c_res, c_f16, c_f16, c_f32,
            ]
            .into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    let push_view = |fb: &mut FunctionBuilder<'_>, backing: Value, o0: Value, o1: Value| {
        let v = fb.push(
            p_th,
            InstKind::Alloca {
                ty: view_ty,
                count: c1,
                align: None,
            },
        );
        let pb = fb.push(
            p_th,
            InstKind::Gep {
                src_ty: view_ty,
                base: v,
                indices: [c0_64, c1].into(),
                inbounds: true,
            },
        );
        fb.push(
            void,
            InstKind::Store {
                val: backing,
                ptr: pb,
                align: None,
                volatile: false,
                atomic: None,
            },
        );
        let p0 = fb.push(
            p_th,
            InstKind::Gep {
                src_ty: view_ty,
                base: v,
                indices: [c0_64, c0, c0_64].into(),
                inbounds: true,
            },
        );
        fb.push(
            void,
            InstKind::Store {
                val: o0,
                ptr: p0,
                align: None,
                volatile: false,
                atomic: None,
            },
        );
        let p1 = fb.push(
            p_th,
            InstKind::Gep {
                src_ty: view_ty,
                base: v,
                indices: [c0_64, c0, c1_64].into(),
                inbounds: true,
            },
        );
        fb.push(
            void,
            InstKind::Store {
                val: o1,
                ptr: p1,
                align: None,
                volatile: false,
                atomic: None,
            },
        );
        v
    };
    let va = push_view(&mut fb, a_arg, c0, gy);
    let vb = push_view(&mut fb, b_arg, gx, c0);
    fb.push(
        void,
        InstKind::Call(Box::new(Call {
            callee: Callee::Direct(run_decl),
            args: [desc_addr, va, c1, vb, c1, coop_ptr, threads].into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    fb.push(
        void,
        InstKind::Br {
            dest: b_hdr,
            hints: None,
        },
    );

    // Epilogue header (compute provisional IDs for i_phi and i_next pushed immediately in b_latch)
    fb.switch_to(b_hdr);
    let probe_id = match fb.push(
        i32t,
        InstKind::BinOp {
            op: BinOp::Add,
            flags: IntFlags::default(),
            fmf: FastMath::NONE,
            a: c0,
            b: c0,
        },
    ) {
        Value::Inst(id) => id.raw(),
        _ => unreachable!(),
    };
    let i_phi_id = InstId::new(probe_id + 1);
    // Header pushes: i_phi (+1), num_el (+2), num_32 (+3), cmp (+4), condbr (+5); then b_latch pushes i_next (+6).
    let i_next_id = InstId::new(probe_id + 6);
    let i_phi = fb.push(
        i32t,
        InstKind::Phi {
            incoming: [(c0, b_entry), (Value::Inst(i_next_id), b_latch)].into(),
            fmf: FastMath::NONE,
        },
    );
    assert_eq!(i_phi, Value::Inst(i_phi_id));
    let num_el = fb.push(
        i16t,
        InstKind::Call(Box::new(Call {
            callee: Callee::Direct(num_decl),
            args: [
                c2, c32, c32, c32, c0_8, c0_8, c0_8, c1, coop_buf, c_f16, c_f16, threads,
            ]
            .into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    let num_32 = fb.push(
        i32t,
        InstKind::Cast {
            op: CastOp::ZExt,
            v: num_el,
        },
    );
    let cmp = fb.push(
        i1t,
        InstKind::ICmp {
            pred: IntPredicate::Ult,
            a: i_phi,
            b: num_32,
        },
    );
    fb.push(
        void,
        InstKind::CondBr {
            c: cmp,
            t: b_body,
            f: b_exit,
            hints: None,
        },
    );

    // Epilogue latch pushed now so i_next gets exact provisional ID `i_next_id`.
    fb.switch_to(b_latch);
    let i_next = fb.push(
        i32t,
        InstKind::BinOp {
            op: BinOp::Add,
            flags: IntFlags::default(),
            fmf: FastMath::NONE,
            a: i_phi,
            b: c1,
        },
    );
    assert_eq!(i_next, Value::Inst(i_next_id));
    fb.push(
        void,
        InstKind::Br {
            dest: b_hdr,
            hints: None,
        },
    );

    // Epilogue guard block (`is_valid_element`)
    fb.switch_to(b_body);
    let i_16 = fb.push(
        i16t,
        InstKind::Cast {
            op: CastOp::Trunc,
            v: i_phi,
        },
    );
    let is_valid = fb.push(
        i1t,
        InstKind::Call(Box::new(Call {
            callee: Callee::Direct(valid_decl),
            args: [
                c2, c32, c32, c32, c0_8, c0_8, c0_8, c1, coop_buf, i_16, c_f16, c_f16, c_f32,
                threads,
            ]
            .into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    fb.push(
        void,
        InstKind::CondBr {
            c: is_valid,
            t: b_then,
            f: b_latch,
            hints: None,
        },
    );

    // Epilogue work block
    fb.switch_to(b_then);
    let ep_ptr = fb.push(
        p_th,
        InstKind::Call(Box::new(Call {
            callee: Callee::Direct(gep_decl),
            args: [
                c2, c32, c32, c32, c0_8, c0_8, c0_8, c1, coop_buf, i_16, c_f16, c_f16, c_f32,
            ]
            .into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    let x = fb.push(
        f32t,
        InstKind::Load {
            ptr: ep_ptr,
            align: None,
            volatile: false,
            atomic: None,
            range: None,
            speculative: false,
        },
    );

    let res = match kind {
        TestEpKind::BiasRelu | TestEpKind::BiasReluBadIndex => {
            fb.push(
                void,
                InstKind::Call(Box::new(Call {
                    callee: Callee::Direct(coord_decl),
                    args: [
                        c2, c32, c32, c32, c0_8, c0_8, c0_8, c1, coop_buf, i_16, coords_buf,
                        c_i32_dt, threads, c_f16, c_f16, c_f32,
                    ]
                    .into(),
                    fmf: FastMath::NONE,
                    tail: TailKind::None,
                    attrs: None,
                    range: None,
                })),
            );
            let cp0 = fb.push(
                p_th,
                InstKind::Gep {
                    src_ty: arr2,
                    base: coords_buf,
                    indices: [c0_64, c0_64].into(),
                    inbounds: true,
                },
            );
            let col_c = fb.push(
                i32t,
                InstKind::Load {
                    ptr: cp0,
                    align: None,
                    volatile: false,
                    atomic: None,
                    range: None,
                    speculative: false,
                },
            );
            let base_idx = if matches!(kind, TestEpKind::BiasRelu) {
                gx
            } else {
                gy
            };
            let gcol = fb.push(
                i32t,
                InstKind::BinOp {
                    op: BinOp::Add,
                    flags: IntFlags::default(),
                    fmf: FastMath::NONE,
                    a: base_idx,
                    b: col_c,
                },
            );
            let gcol64 = fb.push(
                i64t,
                InstKind::Cast {
                    op: CastOp::SExt,
                    v: gcol,
                },
            );
            let bp = fb.push(
                p_dev,
                InstKind::Gep {
                    src_ty: f32t,
                    base: bias_arg.unwrap(),
                    indices: [gcol64].into(),
                    inbounds: true,
                },
            );
            let bv = fb.push(
                f32t,
                InstKind::Load {
                    ptr: bp,
                    align: None,
                    volatile: false,
                    atomic: None,
                    range: None,
                    speculative: false,
                },
            );
            let added = fb.push(
                f32t,
                InstKind::BinOp {
                    op: BinOp::FAdd,
                    flags: IntFlags::default(),
                    fmf: FastMath::NONE,
                    a: x,
                    b: bv,
                },
            );
            fb.push(
                f32t,
                InstKind::Call(Box::new(Call {
                    callee: Callee::Air {
                        decl: fmax_decl,
                        op: AirIntrinsic::Math(Math {
                            f: MathFn::FMax,
                            precision: Precision::Fast,
                            ty: NumTy::scalar(Elem::F32),
                        }),
                    },
                    args: [added, c_f0].into(),
                    fmf: FastMath::NONE,
                    tail: TailKind::None,
                    attrs: None,
                    range: None,
                })),
            )
        }
        TestEpKind::SiLU => {
            let neg = fb.push(
                f32t,
                InstKind::FNeg {
                    v: x,
                    fmf: FastMath::NONE,
                },
            );
            let ex = fb.push(
                f32t,
                InstKind::Call(Box::new(Call {
                    callee: Callee::Air {
                        decl: exp_decl,
                        op: AirIntrinsic::Math(Math {
                            f: MathFn::Exp,
                            precision: Precision::Fast,
                            ty: NumTy::scalar(Elem::F32),
                        }),
                    },
                    args: [neg].into(),
                    fmf: FastMath::NONE,
                    tail: TailKind::None,
                    attrs: None,
                    range: None,
                })),
            );
            let den = fb.push(
                f32t,
                InstKind::BinOp {
                    op: BinOp::FAdd,
                    flags: IntFlags::default(),
                    fmf: FastMath::NONE,
                    a: c_f1,
                    b: ex,
                },
            );
            fb.push(
                f32t,
                InstKind::BinOp {
                    op: BinOp::FDiv,
                    flags: IntFlags::default(),
                    fmf: FastMath::NONE,
                    a: x,
                    b: den,
                },
            )
        }
        TestEpKind::GeLUTanh => {
            let x2 = fb.push(
                f32t,
                InstKind::BinOp {
                    op: BinOp::FMul,
                    flags: IntFlags::default(),
                    fmf: FastMath::NONE,
                    a: x,
                    b: x,
                },
            );
            let x3 = fb.push(
                f32t,
                InstKind::BinOp {
                    op: BinOp::FMul,
                    flags: IntFlags::default(),
                    fmf: FastMath::NONE,
                    a: x2,
                    b: x,
                },
            );
            let kx3 = fb.push(
                f32t,
                InstKind::BinOp {
                    op: BinOp::FMul,
                    flags: IntFlags::default(),
                    fmf: FastMath::NONE,
                    a: c_gelu_k,
                    b: x3,
                },
            );
            let inner = fb.push(
                f32t,
                InstKind::BinOp {
                    op: BinOp::FAdd,
                    flags: IntFlags::default(),
                    fmf: FastMath::NONE,
                    a: x,
                    b: kx3,
                },
            );
            let scaled = fb.push(
                f32t,
                InstKind::BinOp {
                    op: BinOp::FMul,
                    flags: IntFlags::default(),
                    fmf: FastMath::NONE,
                    a: c_gelu_s,
                    b: inner,
                },
            );
            let th = fb.push(
                f32t,
                InstKind::Call(Box::new(Call {
                    callee: Callee::Air {
                        decl: tanh_decl,
                        op: AirIntrinsic::Math(Math {
                            f: MathFn::Tanh,
                            precision: Precision::Fast,
                            ty: NumTy::scalar(Elem::F32),
                        }),
                    },
                    args: [scaled].into(),
                    fmf: FastMath::NONE,
                    tail: TailKind::None,
                    attrs: None,
                    range: None,
                })),
            );
            let one_p = fb.push(
                f32t,
                InstKind::BinOp {
                    op: BinOp::FAdd,
                    flags: IntFlags::default(),
                    fmf: FastMath::NONE,
                    a: c_f1,
                    b: th,
                },
            );
            let hx = fb.push(
                f32t,
                InstKind::BinOp {
                    op: BinOp::FMul,
                    flags: IntFlags::default(),
                    fmf: FastMath::NONE,
                    a: c_f05,
                    b: x,
                },
            );
            fb.push(
                f32t,
                InstKind::BinOp {
                    op: BinOp::FMul,
                    flags: IntFlags::default(),
                    fmf: FastMath::NONE,
                    a: hx,
                    b: one_p,
                },
            )
        }
        TestEpKind::ScaleClamp => {
            let s = fb.push(
                f32t,
                InstKind::BinOp {
                    op: BinOp::FMul,
                    flags: IntFlags::default(),
                    fmf: FastMath::NONE,
                    a: x,
                    b: c_f05,
                },
            );
            fb.push(
                f32t,
                InstKind::Call(Box::new(Call {
                    callee: Callee::Air {
                        decl: clamp_decl,
                        op: AirIntrinsic::Math(Math {
                            f: MathFn::Clamp,
                            precision: Precision::Precise,
                            ty: NumTy::scalar(Elem::F32),
                        }),
                    },
                    args: [s, c_fn1, c_f1].into(),
                    fmf: FastMath::NONE,
                    tail: TailKind::None,
                    attrs: None,
                    range: None,
                })),
            )
        }
        TestEpKind::ExoticSin => fb.push(
            f32t,
            InstKind::Call(Box::new(Call {
                callee: Callee::Air {
                    decl: sin_decl,
                    op: AirIntrinsic::Math(Math {
                        f: MathFn::Sin,
                        precision: Precision::Precise,
                        ty: NumTy::scalar(Elem::F32),
                    }),
                },
                args: [x].into(),
                fmf: FastMath::NONE,
                tail: TailKind::None,
                attrs: None,
                range: None,
            })),
        ),
    };

    let ep_ptr2 = fb.push(
        p_th,
        InstKind::Call(Box::new(Call {
            callee: Callee::Direct(gep_decl),
            args: [
                c2, c32, c32, c32, c0_8, c0_8, c0_8, c1, coop_buf, i_16, c_f16, c_f16, c_f32,
            ]
            .into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    fb.push(
        void,
        InstKind::Store {
            val: res,
            ptr: ep_ptr2,
            align: None,
            volatile: false,
            atomic: None,
        },
    );
    fb.push(
        void,
        InstKind::Br {
            dest: b_latch,
            hints: None,
        },
    );

    // Exit block: cooperative store
    fb.switch_to(b_exit);
    let vc = push_view(&mut fb, c_arg, gx, gy);
    fb.push(
        void,
        InstKind::Call(Box::new(Call {
            callee: Callee::Direct(st_decl),
            args: [
                c2, c32, c32, c32, c0_8, c0_8, c0_8, c1, coop_buf, vc, c1, c_f16, c_f16, c_f32,
                threads,
            ]
            .into(),
            fmf: FastMath::NONE,
            tail: TailKind::None,
            attrs: None,
            range: None,
        })),
    );
    fb.push(void, InstKind::Ret(None));
    fb.finish();

    // Metadata
    let mut input_mds = Vec::new();
    for (idx, ty_name) in ["half", "half", "float"].iter().enumerate() {
        let p_idx = mb.constant(i32t, Const::Int(idx as u64));
        let m_idx = mb.md(Md::Value(p_idx));
        let m_tensor = mb.md_string("air.tensor");
        let m_loc = mb.md_string("air.location_index");
        let slot_c = mb.constant(i32t, Const::Int(idx as u64));
        let m_slot = mb.md(Md::Value(slot_c));
        let one_c = mb.constant(i32t, Const::Int(1));
        let m_one = mb.md(Md::Value(one_c));
        let m_acc = mb.md_string(if idx == 2 {
            "air.read_write"
        } else {
            "air.read"
        });
        let m_as = mb.md_string("air.address_space");
        let m_tn_k = mb.md_string("air.arg_type_name");
        let m_tn_v = mb.md_string(&format!("tensor<{ty_name}, dextents<int, 2>>"));
        let node = mb.md_node(&[
            Some(m_idx),
            Some(m_tensor),
            Some(m_loc),
            Some(m_slot),
            Some(m_one),
            Some(m_acc),
            Some(m_as),
            Some(m_one),
            Some(m_tn_k),
            Some(m_tn_v),
        ]);
        input_mds.push(Some(node));
    }
    if with_bias {
        let p_idx = mb.constant(i32t, Const::Int(3));
        let m_idx = mb.md(Md::Value(p_idx));
        let m_buf = mb.md_string("air.buffer");
        let m_loc = mb.md_string("air.location_index");
        let slot_c = mb.constant(i32t, Const::Int(3));
        let m_slot = mb.md(Md::Value(slot_c));
        let one_c = mb.constant(i32t, Const::Int(1));
        let m_one = mb.md(Md::Value(one_c));
        let m_acc = mb.md_string("air.read");
        let m_as = mb.md_string("air.address_space");
        let m_tn_k = mb.md_string("air.arg_type_name");
        let m_tn_v = mb.md_string("float");
        input_mds.push(Some(mb.md_node(&[
            Some(m_idx),
            Some(m_buf),
            Some(m_loc),
            Some(m_slot),
            Some(m_one),
            Some(m_acc),
            Some(m_as),
            Some(m_one),
            Some(m_tn_k),
            Some(m_tn_v),
        ])));
    }
    let p_tg = mb.constant(i32t, Const::Int(if with_bias { 4 } else { 3 }));
    let m_tg = mb.md(Md::Value(p_tg));
    let m_tgid = mb.md_string("air.threadgroup_position_in_grid");
    input_mds.push(Some(mb.md_node(&[Some(m_tg), Some(m_tgid)])));

    let inputs_list = mb.md_node(&input_mds);
    let empty_out = mb.md_node(&[]);
    let fn_ptr = mb.ptr(AddrSpace::Generic);
    let fn_c = mb.constant(fn_ptr, Const::FuncAddr(k_id));
    let m_fn = mb.md(Md::Value(fn_c));
    let k_node = mb.md_node(&[Some(m_fn), Some(empty_out), Some(inputs_list)]);
    mb.named_md("air.kernel", &[k_node]);

    mb.finish_parts().unwrap()
}

#[test]
fn f2_matches_fused_vgpr_epilogues_and_refuses_exotic() {
    let m_br =
        match_module(&build_f2_epilogue_module(TestEpKind::BiasRelu), None).expect("Bias1D + ReLU");
    assert_eq!(
        m_br.spec.epilogue,
        vec![
            EpilogueOp::Bias1D(BiasBinding {
                slot: 3,
                is_tensor: false,
            }),
            EpilogueOp::ReLU,
        ]
    );
    crate::emit(&m_br.spec).expect("emit Bias1D + ReLU");

    let m_silu = match_module(&build_f2_epilogue_module(TestEpKind::SiLU), None).expect("SiLU");
    assert_eq!(m_silu.spec.epilogue, vec![EpilogueOp::SiLU]);
    crate::emit(&m_silu.spec).expect("emit SiLU");

    let m_gelu =
        match_module(&build_f2_epilogue_module(TestEpKind::GeLUTanh), None).expect("GeLUTanh");
    assert_eq!(m_gelu.spec.epilogue, vec![EpilogueOp::GeLUTanh]);
    crate::emit(&m_gelu.spec).expect("emit GeLUTanh");

    let m_sc = match_module(&build_f2_epilogue_module(TestEpKind::ScaleClamp), None)
        .expect("Scale + Clamp");
    assert_eq!(
        m_sc.spec.epilogue,
        vec![
            EpilogueOp::MulScalarF32(0.5f32.to_bits()),
            EpilogueOp::ClampF32 {
                lo_bits: (-1.0f32).to_bits(),
                hi_bits: 1.0f32.to_bits(),
            },
        ]
    );
    crate::emit(&m_sc.spec).expect("emit Scale + Clamp");

    // Exotic sin(x) epilogue and wrong-axis bias indexing must cleanly Refuse.
    assert!(match_module(&build_f2_epilogue_module(TestEpKind::ExoticSin), None).is_err());
    assert!(matches!(
        match_module(
            &build_f2_epilogue_module(TestEpKind::BiasReluBadIndex),
            None
        ),
        Err(Refuse::UnsupportedForm(_))
    ));
}
