//! Motion blur LLVM IR runtime helpers and proceed/trace builders for `SPV_KHR_ray_query`.
//!
//! Lowering for Metal 3 `primitive_motion` and `instance_motion` queries (`GARNETX_CAP_RT_MOTION_BLUR`):
//! - Time evaluation & border mode (`Clamp` / `Vanish`) matching `garnet_rt_motion.h`
//! - `TLAS_MOTION` (`RDNA4RT_PRIM_KIND_TLAS_MOTION == 2`) keyframe interpolation (4x3 matrix lerp
//!   and 64B `MTLComponentTransform` SRT + quaternion slerp) + exact 3x3 inversion
//! - Motion triangle keyframe lerp + Möller-Trumbore + Metal winding/culling
//! - Motion AABB keyframe lerp + slab test
//! - Structured dual-slot (`outer` + `inner`) traversal for `instance_motion` TLAS proxies

/// Emit scalar BDA motion-blur helper functions into `out` (deduplicated once per module).
/// All computed BDA integers use `%__m2v.rq.prim_data.*` names and `motion_*` function names are
/// allowlisted as `trusted_ro_bda` in `core_inst.rs` / `ir/mod.rs`.
pub(super) fn append_motion_rt_support(out: &mut String, inst_world: Option<bool>) {
    super::ray_query_air::append_prim_data_lookup_support(out);
    let decls: &[&str] = if inst_world.is_some() {
        &[
            "declare float @air.sqrt.f32(float)",
            "declare float @llvm.fabs.f32(float)",
            "declare float @air.fast_acos.f32(float)",
            "declare float @air.fast_sin.f32(float)",
            "declare float @air.fast_cos.f32(float)",
        ]
    } else {
        &[
            "declare float @air.sqrt.f32(float)",
            "declare float @llvm.fabs.f32(float)",
        ]
    };
    for decl in decls {
        let prefix = decl.split('(').next().unwrap_or(decl);
        if !out.contains(&format!("{prefix}(")) {
            out.push_str(decl);
            out.push('\n');
        }
    }

    if !out.contains("define internal <4 x float> @__m2v.rq.query.motion_eval_time(") {
        out.push_str(
            "\ndefine internal <4 x float> @__m2v.rq.query.motion_eval_time(float %t, float %t0, float %t1, i32 %sb, i32 %eb, i32 %nkf) {\n\
             entry:\n\
             \x20 %nkf_ok = icmp ugt i32 %nkf, 0\n\
             \x20 %rng_ok = fcmp ole float %t0, %t1\n\
             \x20 %lt_start = fcmp olt float %t, %t0\n\
             \x20 %gt_end = fcmp ogt float %t, %t1\n\
             \x20 %sb_van = icmp eq i32 %sb, 1\n\
             \x20 %eb_van = icmp eq i32 %eb, 1\n\
             \x20 %van0 = and i1 %lt_start, %sb_van\n\
             \x20 %van1 = and i1 %gt_end, %eb_van\n\
             \x20 %van = or i1 %van0, %van1\n\
             \x20 %not_van = xor i1 %van, true\n\
             \x20 %ok0 = and i1 %nkf_ok, %rng_ok\n\
             \x20 %active = and i1 %ok0, %not_van\n\
             \x20 %c0 = select i1 %lt_start, float %t0, float %t\n\
             \x20 %clamped = select i1 %gt_end, float %t1, float %c0\n\
             \x20 %multi = icmp ugt i32 %nkf, 1\n\
             \x20 %span = fsub float %t1, %t0\n\
             \x20 %span_pos = fcmp ogt float %span, 0.000000e+00\n\
             \x20 %has_interp = and i1 %multi, %span_pos\n\
             \x20 %safe_span = select i1 %span_pos, float %span, float 1.000000e+00\n\
             \x20 %num = fsub float %clamped, %t0\n\
             \x20 %u_raw = fdiv float %num, %safe_span\n\
             \x20 %u_lo = fcmp olt float %u_raw, 0.000000e+00\n\
             \x20 %u0 = select i1 %u_lo, float 0.000000e+00, float %u_raw\n\
             \x20 %u_hi = fcmp ogt float %u0, 1.000000e+00\n\
             \x20 %u = select i1 %u_hi, float 1.000000e+00, float %u0\n\
             \x20 %last = sub i32 %nkf, 1\n\
             \x20 %last_f = uitofp i32 %last to float\n\
             \x20 %scaled = fmul float %u, %last_f\n\
             \x20 %at_end = fcmp oge float %scaled, %last_f\n\
             \x20 %k_floor = fptoui float %scaled to i32\n\
             \x20 %k0_i = select i1 %at_end, i32 %last, i32 %k_floor\n\
             \x20 %k0_p1 = add i32 %k0_i, 1\n\
             \x20 %k1_i = select i1 %at_end, i32 %last, i32 %k0_p1\n\
             \x20 %k0_f = uitofp i32 %k0_i to float\n\
             \x20 %al_diff = fsub float %scaled, %k0_f\n\
             \x20 %al_i = select i1 %at_end, float 0.000000e+00, float %al_diff\n\
             \x20 %k0_use = select i1 %has_interp, i32 %k0_i, i32 0\n\
             \x20 %k1_use = select i1 %has_interp, i32 %k1_i, i32 0\n\
             \x20 %al_use = select i1 %has_interp, float %al_i, float 0.000000e+00\n\
             \x20 %act_f = select i1 %active, float 1.000000e+00, float 0.000000e+00\n\
             \x20 %k0_bits = bitcast i32 %k0_use to float\n\
             \x20 %k1_bits = bitcast i32 %k1_use to float\n\
             \x20 %v0 = insertelement <4 x float> poison, float %act_f, i64 0\n\
             \x20 %v1 = insertelement <4 x float> %v0, float %k0_bits, i64 1\n\
             \x20 %v2 = insertelement <4 x float> %v1, float %k1_bits, i64 2\n\
             \x20 %v3 = insertelement <4 x float> %v2, float %al_use, i64 3\n\
             \x20 ret <4 x float> %v3\n\
             }\n",
        );
    }

    if !out.contains("define internal i64 @__m2v.rq.query.motion_check_blas_hdr(") {
        out.push_str(
            "\ndefine internal i64 @__m2v.rq.query.motion_check_blas_hdr(i64 %blas_slot, i32 %geom_id) {\n\
             entry:\n\
             \x20 %slot_ok = icmp ne i64 %blas_slot, 0\n\
             \x20 br i1 %slot_ok, label %read_slot, label %exit\n\
             \n\
             read_slot:\n\
             \x20 %__m2v.rq.prim_data.m_p8 = add i64 %blas_slot, 8\n\
             \x20 %pay_p = inttoptr i64 %__m2v.rq.prim_data.m_p8 to ptr addrspace(1)\n\
             \x20 %pay = load i64, ptr addrspace(1) %pay_p, align 8\n\
             \x20 %__m2v.rq.prim_data.m_p16 = add i64 %blas_slot, 16\n\
             \x20 %cnt_p = inttoptr i64 %__m2v.rq.prim_data.m_p16 to ptr addrspace(1)\n\
             \x20 %cnt = load i32, ptr addrspace(1) %cnt_p, align 4\n\
             \x20 %__m2v.rq.prim_data.m_p24 = add i64 %blas_slot, 24\n\
             \x20 %ref_p = inttoptr i64 %__m2v.rq.prim_data.m_p24 to ptr addrspace(1)\n\
             \x20 %aux_off = load i32, ptr addrspace(1) %ref_p, align 4\n\
             \x20 %__m2v.rq.prim_data.m_p28 = add i64 %blas_slot, 28\n\
             \x20 %knd_p = inttoptr i64 %__m2v.rq.prim_data.m_p28 to ptr addrspace(1)\n\
             \x20 %knd = load i32, ptr addrspace(1) %knd_p, align 4\n\
             \x20 %is_blas = icmp eq i32 %knd, 0\n\
             \x20 %pay_ok = icmp ne i64 %pay, 0\n\
             \x20 %aux_ok = icmp ne i32 %aux_off, 0\n\
             \x20 %g_ok = icmp ult i32 %geom_id, %cnt\n\
             \x20 %o0 = and i1 %is_blas, %pay_ok\n\
             \x20 %o1 = and i1 %aux_ok, %g_ok\n\
             \x20 %hdr_in = and i1 %o0, %o1\n\
             \x20 br i1 %hdr_in, label %read_hdr, label %slot_done\n\
             \n\
             read_hdr:\n\
             \x20 %aux64 = zext i32 %aux_off to i64\n\
             \x20 %g64 = zext i32 %geom_id to i64\n\
             \x20 %goff = mul i64 %g64, 48\n\
             \x20 %base = add i64 %pay, %aux64\n\
             \x20 %__m2v.rq.prim_data.mhdr = add i64 %base, %goff\n\
             \x20 %mag_p = inttoptr i64 %__m2v.rq.prim_data.mhdr to ptr addrspace(1)\n\
             \x20 %mag = load i32, ptr addrspace(1) %mag_p, align 4\n\
             \x20 %__m2v.rq.prim_data.mh_kf = add i64 %__m2v.rq.prim_data.mhdr, 8\n\
             \x20 %kf_p = inttoptr i64 %__m2v.rq.prim_data.mh_kf to ptr addrspace(1)\n\
             \x20 %nkf = load i32, ptr addrspace(1) %kf_p, align 4\n\
             \x20 %__m2v.rq.prim_data.mh_pc = add i64 %__m2v.rq.prim_data.mhdr, 12\n\
             \x20 %pc_p = inttoptr i64 %__m2v.rq.prim_data.mh_pc to ptr addrspace(1)\n\
             \x20 %pc = load i32, ptr addrspace(1) %pc_p, align 4\n\
             \x20 %__m2v.rq.prim_data.mh_do = add i64 %__m2v.rq.prim_data.mhdr, 32\n\
             \x20 %do_p = inttoptr i64 %__m2v.rq.prim_data.mh_do to ptr addrspace(1)\n\
             \x20 %doff = load i64, ptr addrspace(1) %do_p, align 8\n\
             \x20 %mag_ok = icmp eq i32 %mag, 1381256519\n\
             \x20 %kf_ok = icmp uge i32 %nkf, 2\n\
             \x20 %pc_ok = icmp ne i32 %pc, 0\n\
             \x20 %do_ok = icmp ne i64 %doff, 0\n\
             \x20 %k0 = and i1 %mag_ok, %kf_ok\n\
             \x20 %k1 = and i1 %pc_ok, %do_ok\n\
             \x20 %all_ok = and i1 %k0, %k1\n\
             \x20 %hdr_res = select i1 %all_ok, i64 %__m2v.rq.prim_data.mhdr, i64 0\n\
             \x20 br label %slot_done\n\
             \n\
             slot_done:\n\
             \x20 %s_res = phi i64 [ %hdr_res, %read_hdr ], [ 0, %read_slot ]\n\
             \x20 br label %exit\n\
             \n\
             exit:\n\
             \x20 %res = phi i64 [ %s_res, %slot_done ], [ 0, %entry ]\n\
             \x20 ret i64 %res\n\
             }\n",
        );
    }

    append_motion_tri_helper(out);
    append_motion_aabb_helper(out);
    if let Some(world) = inst_world {
        append_motion_tlas_helpers(out, world);
    }
}

fn keyframe_lerp(out: &mut String, block: &str, base: &str, fields: usize, dest: impl Fn(usize) -> String) {
    for field in 0..fields {
        let off = field * 4;
        out.push_str(&format!("  %__m2v.rq.prim_data.{block}a{field} = add i64 %{base}0, {off}\n  %{block}ap{field} = inttoptr i64 %__m2v.rq.prim_data.{block}a{field} to ptr addrspace(1)\n  %{block}a{field} = load float, ptr addrspace(1) %{block}ap{field}, align 4\n"));
    }
    out.push_str(&format!("  %{block}_single = icmp eq i32 %k0, %k1\n  br i1 %{block}_single, label %{block}_key, label %{block}_blend\n\n{block}_key:\n"));
    for field in 0..fields {
        out.push_str(&format!("  %{block}zero{field} = fsub float %{block}a{field}, %{block}a{field}\n  %{block}key{field} = fadd float %{block}a{field}, %{block}zero{field}\n"));
    }
    out.push_str(&format!("  br label %{block}_ready\n\n{block}_blend:\n"));
    for field in 0..fields {
        let off = field * 4;
        out.push_str(&format!("  %__m2v.rq.prim_data.{block}b{field} = add i64 %{base}1, {off}\n  %{block}bp{field} = inttoptr i64 %__m2v.rq.prim_data.{block}b{field} to ptr addrspace(1)\n  %{block}b{field} = load float, ptr addrspace(1) %{block}bp{field}, align 4\n  %{block}d{field} = fsub float %{block}b{field}, %{block}a{field}\n  %{block}p{field} = fmul float %{block}d{field}, %alpha\n  %{block}mix{field} = fadd float %{block}a{field}, %{block}p{field}\n"));
    }
    out.push_str(&format!("  br label %{block}_ready\n\n{block}_ready:\n"));
    for field in 0..fields {
        out.push_str(&format!("  %{} = phi float [ %{block}key{field}, %{block}_key ], [ %{block}mix{field}, %{block}_blend ]\n", dest(field)));
    }
}

fn append_motion_tri_helper(out: &mut String) {
    if out.contains("define internal <4 x float> @__m2v.rq.query.motion_tri_intersect(") {
        return;
    }
    let mut s = String::from(
        "\ndefine internal <4 x float> @__m2v.rq.query.motion_tri_intersect(i64 %blas_slot, i64 %mhdr, i32 %prim_id, float %time, <3 x float> %ro, <3 x float> %rd, float %tmin, float %tmax, i1 %cw, i32 %cull_mode) {\n\
         entry:\n\
         \x20 %b_ok = icmp ne i64 %blas_slot, 0\n\
         \x20 %h_ok = icmp ne i64 %mhdr, 0\n\
         \x20 %t_ok = fcmp oge float %tmax, %tmin\n\
         \x20 %e0 = and i1 %b_ok, %h_ok\n\
         \x20 %e_ok = and i1 %e0, %t_ok\n\
         \x20 br i1 %e_ok, label %read_hdr, label %exit\n\
         \n\
         read_hdr:\n\
         \x20 %__m2v.rq.prim_data.mt_p8 = add i64 %blas_slot, 8\n\
         \x20 %pay_p = inttoptr i64 %__m2v.rq.prim_data.mt_p8 to ptr addrspace(1)\n\
         \x20 %pay = load i64, ptr addrspace(1) %pay_p, align 8\n\
         \x20 %__m2v.rq.prim_data.mt_kf = add i64 %mhdr, 8\n\
         \x20 %nkf_p = inttoptr i64 %__m2v.rq.prim_data.mt_kf to ptr addrspace(1)\n\
         \x20 %nkf = load i32, ptr addrspace(1) %nkf_p, align 4\n\
         \x20 %__m2v.rq.prim_data.mt_pc = add i64 %mhdr, 12\n\
         \x20 %pc_p = inttoptr i64 %__m2v.rq.prim_data.mt_pc to ptr addrspace(1)\n\
         \x20 %pc = load i32, ptr addrspace(1) %pc_p, align 4\n\
         \x20 %__m2v.rq.prim_data.mt_sb = add i64 %mhdr, 16\n\
         \x20 %sb_p = inttoptr i64 %__m2v.rq.prim_data.mt_sb to ptr addrspace(1)\n\
         \x20 %sb = load i32, ptr addrspace(1) %sb_p, align 4\n\
         \x20 %__m2v.rq.prim_data.mt_eb = add i64 %mhdr, 20\n\
         \x20 %eb_p = inttoptr i64 %__m2v.rq.prim_data.mt_eb to ptr addrspace(1)\n\
         \x20 %eb = load i32, ptr addrspace(1) %eb_p, align 4\n\
         \x20 %__m2v.rq.prim_data.mt_t0 = add i64 %mhdr, 24\n\
         \x20 %t0_p = inttoptr i64 %__m2v.rq.prim_data.mt_t0 to ptr addrspace(1)\n\
         \x20 %t0 = load float, ptr addrspace(1) %t0_p, align 4\n\
         \x20 %__m2v.rq.prim_data.mt_t1 = add i64 %mhdr, 28\n\
         \x20 %t1_p = inttoptr i64 %__m2v.rq.prim_data.mt_t1 to ptr addrspace(1)\n\
         \x20 %t1 = load float, ptr addrspace(1) %t1_p, align 4\n\
         \x20 %__m2v.rq.prim_data.mt_do = add i64 %mhdr, 32\n\
         \x20 %do_p = inttoptr i64 %__m2v.rq.prim_data.mt_do to ptr addrspace(1)\n\
         \x20 %doff = load i64, ptr addrspace(1) %do_p, align 8\n\
         \x20 %__m2v.rq.prim_data.mt_ps = add i64 %mhdr, 40\n\
         \x20 %ps_p = inttoptr i64 %__m2v.rq.prim_data.mt_ps to ptr addrspace(1)\n\
         \x20 %pstr = load i32, ptr addrspace(1) %ps_p, align 4\n\
         \x20 %in_b = icmp ult i32 %prim_id, %pc\n\
         \x20 %pay_ok = icmp ne i64 %pay, 0\n\
         \x20 %do_ok = icmp ne i64 %doff, 0\n\
         \x20 %m0 = and i1 %in_b, %pay_ok\n\
         \x20 %m1 = and i1 %m0, %do_ok\n\
         \x20 %te = call <4 x float> @__m2v.rq.query.motion_eval_time(float %time, float %t0, float %t1, i32 %sb, i32 %eb, i32 %nkf)\n\
         \x20 %act_f = extractelement <4 x float> %te, i64 0\n\
         \x20 %act = fcmp ogt float %act_f, 5.000000e-01\n\
         \x20 %k0_f = extractelement <4 x float> %te, i64 1\n\
         \x20 %k1_f = extractelement <4 x float> %te, i64 2\n\
         \x20 %alpha = extractelement <4 x float> %te, i64 3\n\
         \x20 %k0 = bitcast float %k0_f to i32\n\
         \x20 %k1 = bitcast float %k1_f to i32\n\
         \x20 %go = and i1 %m1, %act\n\
         \x20 br i1 %go, label %test_tri, label %hdr_done\n\
         \n\
         test_tri:\n\
         \x20 %p64 = zext i32 %prim_id to i64\n\
         \x20 %nkf64 = zext i32 %nkf to i64\n\
         \x20 %base_idx = mul i64 %p64, %nkf64\n\
         \x20 %k0_64 = zext i32 %k0 to i64\n\
         \x20 %k1_64 = zext i32 %k1 to i64\n\
         \x20 %i0 = add i64 %base_idx, %k0_64\n\
         \x20 %i1 = add i64 %base_idx, %k1_64\n\
         \x20 %ps64 = zext i32 %pstr to i64\n\
         \x20 %off0 = mul i64 %i0, %ps64\n\
         \x20 %off1 = mul i64 %i1, %ps64\n\
         \x20 %data_base = add i64 %pay, %doff\n\
         \x20 %__m2v.rq.prim_data.tri0 = add i64 %data_base, %off0\n\
         \x20 %__m2v.rq.prim_data.tri1 = add i64 %data_base, %off1\n",
    );
    keyframe_lerp(&mut s, "test_tri", "__m2v.rq.prim_data.tri", 9, |i| format!("v_{i}"));
    s.push_str(
        "  %e1x = fsub float %v_3, %v_0\n\
         \x20 %e1y = fsub float %v_4, %v_1\n\
         \x20 %e1z = fsub float %v_5, %v_2\n\
         \x20 %e2x = fsub float %v_6, %v_0\n\
         \x20 %e2y = fsub float %v_7, %v_1\n\
         \x20 %e2z = fsub float %v_8, %v_2\n\
         \x20 %rox = extractelement <3 x float> %ro, i64 0\n\
         \x20 %roy = extractelement <3 x float> %ro, i64 1\n\
         \x20 %roz = extractelement <3 x float> %ro, i64 2\n\
         \x20 %rdx = extractelement <3 x float> %rd, i64 0\n\
         \x20 %rdy = extractelement <3 x float> %rd, i64 1\n\
         \x20 %rdz = extractelement <3 x float> %rd, i64 2\n\
         \x20 %n_x0 = fmul float %e1y, %e2z\n\
         \x20 %n_x1 = fmul float %e1z, %e2y\n\
         \x20 %nx = fsub float %n_x0, %n_x1\n\
         \x20 %n_y0 = fmul float %e1z, %e2x\n\
         \x20 %n_y1 = fmul float %e1x, %e2z\n\
         \x20 %ny = fsub float %n_y0, %n_y1\n\
         \x20 %n_z0 = fmul float %e1x, %e2y\n\
         \x20 %n_z1 = fmul float %e1y, %e2x\n\
         \x20 %nz = fsub float %n_z0, %n_z1\n\
         \x20 %fd0 = fmul float %nx, %rdx\n\
         \x20 %fd1 = fmul float %ny, %rdy\n\
         \x20 %fd2 = fmul float %nz, %rdz\n\
         \x20 %fd01 = fadd float %fd0, %fd1\n\
         \x20 %facing = fadd float %fd01, %fd2\n\
         \x20 %ccw_ff = fcmp olt float %facing, 0.000000e+00\n\
         \x20 %is_front = xor i1 %ccw_ff, %cw\n\
         \x20 %cull_f = icmp eq i32 %cull_mode, 1\n\
         \x20 %cull_b = icmp eq i32 %cull_mode, 2\n\
         \x20 %cf_drop = and i1 %cull_f, %is_front\n\
         \x20 %not_front = xor i1 %is_front, true\n\
         \x20 %cb_drop = and i1 %cull_b, %not_front\n\
         \x20 %cull_drop = or i1 %cf_drop, %cb_drop\n\
         \x20 %cull_keep = xor i1 %cull_drop, true\n\
         \x20 %hx0 = fmul float %rdy, %e2z\n\
         \x20 %hx1 = fmul float %rdz, %e2y\n\
         \x20 %hx = fsub float %hx0, %hx1\n\
         \x20 %hy0 = fmul float %rdz, %e2x\n\
         \x20 %hy1 = fmul float %rdx, %e2z\n\
         \x20 %hy = fsub float %hy0, %hy1\n\
         \x20 %hz0 = fmul float %rdx, %e2y\n\
         \x20 %hz1 = fmul float %rdy, %e2x\n\
         \x20 %hz = fsub float %hz0, %hz1\n\
         \x20 %da0 = fmul float %e1x, %hx\n\
         \x20 %da1 = fmul float %e1y, %hy\n\
         \x20 %da2 = fmul float %e1z, %hz\n\
         \x20 %da01 = fadd float %da0, %da1\n\
         \x20 %det = fadd float %da01, %da2\n\
         \x20 %abs_det = call float @llvm.fabs.f32(float %det)\n\
         \x20 %det_ok = fcmp oge float %abs_det, 1.000000e-10\n\
         \x20 %safe_det = select i1 %det_ok, float %det, float 1.000000e+00\n\
         \x20 %inv_det = fdiv float 1.000000e+00, %safe_det\n\
         \x20 %sx = fsub float %rox, %v_0\n\
         \x20 %sy = fsub float %roy, %v_1\n\
         \x20 %sz = fsub float %roz, %v_2\n\
         \x20 %sh0 = fmul float %sx, %hx\n\
         \x20 %sh1 = fmul float %sy, %hy\n\
         \x20 %sh2 = fmul float %sz, %hz\n\
         \x20 %sh01 = fadd float %sh0, %sh1\n\
         \x20 %sh = fadd float %sh01, %sh2\n\
         \x20 %u = fmul float %inv_det, %sh\n\
         \x20 %qx0 = fmul float %sy, %e1z\n\
         \x20 %qx1 = fmul float %sz, %e1y\n\
         \x20 %qx = fsub float %qx0, %qx1\n\
         \x20 %qy0 = fmul float %sz, %e1x\n\
         \x20 %qy1 = fmul float %sx, %e1z\n\
         \x20 %qy = fsub float %qy0, %qy1\n\
         \x20 %qz0 = fmul float %sx, %e1y\n\
         \x20 %qz1 = fmul float %sy, %e1x\n\
         \x20 %qz = fsub float %qz0, %qz1\n\
         \x20 %rq0 = fmul float %rdx, %qx\n\
         \x20 %rq1 = fmul float %rdy, %qy\n\
         \x20 %rq2 = fmul float %rdz, %qz\n\
         \x20 %rq01 = fadd float %rq0, %rq1\n\
         \x20 %rq = fadd float %rq01, %rq2\n\
         \x20 %v = fmul float %inv_det, %rq\n\
         \x20 %eq0 = fmul float %e2x, %qx\n\
         \x20 %eq1 = fmul float %e2y, %qy\n\
         \x20 %eq2 = fmul float %e2z, %qz\n\
         \x20 %eq01 = fadd float %eq0, %eq1\n\
         \x20 %eq = fadd float %eq01, %eq2\n\
         \x20 %t_hit = fmul float %inv_det, %eq\n\
         \x20 %uv = fadd float %u, %v\n\
         \x20 %u_ge = fcmp oge float %u, 0.000000e+00\n\
         \x20 %u_le = fcmp ole float %u, 1.000000e+00\n\
         \x20 %v_ge = fcmp oge float %v, 0.000000e+00\n\
         \x20 %uv_le = fcmp ole float %uv, 1.000000e+00\n\
         \x20 %t_ge = fcmp oge float %t_hit, %tmin\n\
         \x20 %t_le = fcmp ole float %t_hit, %tmax\n\
         \x20 %g0 = and i1 %cull_keep, %det_ok\n\
         \x20 %g1 = and i1 %u_ge, %u_le\n\
         \x20 %g2 = and i1 %v_ge, %uv_le\n\
         \x20 %g3 = and i1 %t_ge, %t_le\n\
         \x20 %g01 = and i1 %g0, %g1\n\
         \x20 %g23 = and i1 %g2, %g3\n\
         \x20 %hit = and i1 %g01, %g23\n\
         \x20 %hf_true = select i1 %is_front, float 2.000000e+00, float 1.000000e+00\n\
         \x20 %hf = select i1 %hit, float %hf_true, float 0.000000e+00\n\
         \x20 %r0 = insertelement <4 x float> poison, float %hf, i64 0\n\
         \x20 %r1 = insertelement <4 x float> %r0, float %t_hit, i64 1\n\
         \x20 %r2 = insertelement <4 x float> %r1, float %u, i64 2\n\
         \x20 %r3 = insertelement <4 x float> %r2, float %v, i64 3\n\
         \x20 br label %hdr_done\n\
         \n\
         hdr_done:\n\
         \x20 %h_res = phi <4 x float> [ %r3, %test_tri_ready ], [ zeroinitializer, %read_hdr ]\n\
         \x20 br label %exit\n\
         \n\
         exit:\n\
         \x20 %res = phi <4 x float> [ %h_res, %hdr_done ], [ zeroinitializer, %entry ]\n\
         \x20 ret <4 x float> %res\n\
         }\n",
    );
    out.push_str(&s);
}

fn append_motion_aabb_helper(out: &mut String) {
    if out.contains("define internal i1 @__m2v.rq.query.motion_aabb_test(") {
        return;
    }
    let mut s = String::from(
        "\ndefine internal i1 @__m2v.rq.query.motion_aabb_test(i64 %blas_slot, i64 %mhdr, i32 %prim_id, float %time, <3 x float> %ro, <3 x float> %rd, float %tmin, float %tmax) {\n\
         entry:\n\
         \x20 %b_ok = icmp ne i64 %blas_slot, 0\n\
         \x20 %h_ok = icmp ne i64 %mhdr, 0\n\
         \x20 %t_ok = fcmp oge float %tmax, %tmin\n\
         \x20 %e0 = and i1 %b_ok, %h_ok\n\
         \x20 %e_ok = and i1 %e0, %t_ok\n\
         \x20 br i1 %e_ok, label %read_hdr, label %exit\n\
         \n\
         read_hdr:\n\
         \x20 %__m2v.rq.prim_data.ma_p8 = add i64 %blas_slot, 8\n\
         \x20 %pay_p = inttoptr i64 %__m2v.rq.prim_data.ma_p8 to ptr addrspace(1)\n\
         \x20 %pay = load i64, ptr addrspace(1) %pay_p, align 8\n\
         \x20 %__m2v.rq.prim_data.ma_kf = add i64 %mhdr, 8\n\
         \x20 %nkf_p = inttoptr i64 %__m2v.rq.prim_data.ma_kf to ptr addrspace(1)\n\
         \x20 %nkf = load i32, ptr addrspace(1) %nkf_p, align 4\n\
         \x20 %__m2v.rq.prim_data.ma_pc = add i64 %mhdr, 12\n\
         \x20 %pc_p = inttoptr i64 %__m2v.rq.prim_data.ma_pc to ptr addrspace(1)\n\
         \x20 %pc = load i32, ptr addrspace(1) %pc_p, align 4\n\
         \x20 %__m2v.rq.prim_data.ma_sb = add i64 %mhdr, 16\n\
         \x20 %sb_p = inttoptr i64 %__m2v.rq.prim_data.ma_sb to ptr addrspace(1)\n\
         \x20 %sb = load i32, ptr addrspace(1) %sb_p, align 4\n\
         \x20 %__m2v.rq.prim_data.ma_eb = add i64 %mhdr, 20\n\
         \x20 %eb_p = inttoptr i64 %__m2v.rq.prim_data.ma_eb to ptr addrspace(1)\n\
         \x20 %eb = load i32, ptr addrspace(1) %eb_p, align 4\n\
         \x20 %__m2v.rq.prim_data.ma_t0 = add i64 %mhdr, 24\n\
         \x20 %t0_p = inttoptr i64 %__m2v.rq.prim_data.ma_t0 to ptr addrspace(1)\n\
         \x20 %t0 = load float, ptr addrspace(1) %t0_p, align 4\n\
         \x20 %__m2v.rq.prim_data.ma_t1 = add i64 %mhdr, 28\n\
         \x20 %t1_p = inttoptr i64 %__m2v.rq.prim_data.ma_t1 to ptr addrspace(1)\n\
         \x20 %t1 = load float, ptr addrspace(1) %t1_p, align 4\n\
         \x20 %__m2v.rq.prim_data.ma_do = add i64 %mhdr, 32\n\
         \x20 %do_p = inttoptr i64 %__m2v.rq.prim_data.ma_do to ptr addrspace(1)\n\
         \x20 %doff = load i64, ptr addrspace(1) %do_p, align 8\n\
         \x20 %__m2v.rq.prim_data.ma_ps = add i64 %mhdr, 40\n\
         \x20 %ps_p = inttoptr i64 %__m2v.rq.prim_data.ma_ps to ptr addrspace(1)\n\
         \x20 %pstr = load i32, ptr addrspace(1) %ps_p, align 4\n\
         \x20 %in_b = icmp ult i32 %prim_id, %pc\n\
         \x20 %pay_ok = icmp ne i64 %pay, 0\n\
         \x20 %do_ok = icmp ne i64 %doff, 0\n\
         \x20 %m0 = and i1 %in_b, %pay_ok\n\
         \x20 %m1 = and i1 %m0, %do_ok\n\
         \x20 %te = call <4 x float> @__m2v.rq.query.motion_eval_time(float %time, float %t0, float %t1, i32 %sb, i32 %eb, i32 %nkf)\n\
         \x20 %act_f = extractelement <4 x float> %te, i64 0\n\
         \x20 %act = fcmp ogt float %act_f, 5.000000e-01\n\
         \x20 %k0_f = extractelement <4 x float> %te, i64 1\n\
         \x20 %k1_f = extractelement <4 x float> %te, i64 2\n\
         \x20 %alpha = extractelement <4 x float> %te, i64 3\n\
         \x20 %k0 = bitcast float %k0_f to i32\n\
         \x20 %k1 = bitcast float %k1_f to i32\n\
         \x20 %go = and i1 %m1, %act\n\
         \x20 br i1 %go, label %test_box, label %hdr_done\n\
         \n\
         test_box:\n\
         \x20 %p64 = zext i32 %prim_id to i64\n\
         \x20 %nkf64 = zext i32 %nkf to i64\n\
         \x20 %base_idx = mul i64 %p64, %nkf64\n\
         \x20 %k0_64 = zext i32 %k0 to i64\n\
         \x20 %k1_64 = zext i32 %k1 to i64\n\
         \x20 %i0 = add i64 %base_idx, %k0_64\n\
         \x20 %i1 = add i64 %base_idx, %k1_64\n\
         \x20 %ps64 = zext i32 %pstr to i64\n\
         \x20 %off0 = mul i64 %i0, %ps64\n\
         \x20 %off1 = mul i64 %i1, %ps64\n\
         \x20 %data_base = add i64 %pay, %doff\n\
         \x20 %__m2v.rq.prim_data.ab0 = add i64 %data_base, %off0\n\
         \x20 %__m2v.rq.prim_data.ab1 = add i64 %data_base, %off1\n",
    );
    keyframe_lerp(&mut s, "test_box", "__m2v.rq.prim_data.ab", 6, |i| format!("box_{i}"));
    for (ax, i0, i1) in [(0, 0, 3), (1, 1, 4), (2, 2, 5)] {
        s.push_str(&format!(
            "  %ro_{ax} = extractelement <3 x float> %ro, i64 {ax}\n\
             \x20 %rd_{ax} = extractelement <3 x float> %rd, i64 {ax}\n\
             \x20 %ad_{ax} = call float @llvm.fabs.f32(float %rd_{ax})\n\
             \x20 %par_{ax} = fcmp olt float %ad_{ax}, 1.000000e-12\n\
             \x20 %ge_{ax} = fcmp oge float %ro_{ax}, %box_{i0}\n\
             \x20 %le_{ax} = fcmp ole float %ro_{ax}, %box_{i1}\n\
             \x20 %in_{ax} = and i1 %ge_{ax}, %le_{ax}\n\
             \x20 %sd_{ax} = select i1 %par_{ax}, float 1.000000e+00, float %rd_{ax}\n\
             \x20 %inv_{ax} = fdiv float 1.000000e+00, %sd_{ax}\n\
             \x20 %lo_{ax}_d = fsub float %box_{i0}, %ro_{ax}\n\
             \x20 %hi_{ax}_d = fsub float %box_{i1}, %ro_{ax}\n\
             \x20 %ta_{ax} = fmul float %lo_{ax}_d, %inv_{ax}\n\
             \x20 %tb_{ax} = fmul float %hi_{ax}_d, %inv_{ax}\n\
             \x20 %swap_{ax} = fcmp ogt float %ta_{ax}, %tb_{ax}\n\
             \x20 %t0_{ax}_r = select i1 %swap_{ax}, float %tb_{ax}, float %ta_{ax}\n\
             \x20 %t1_{ax}_r = select i1 %swap_{ax}, float %ta_{ax}, float %tb_{ax}\n\
             \x20 %t0_{ax} = select i1 %par_{ax}, float -1.000000e+30, float %t0_{ax}_r\n\
             \x20 %t1_{ax} = select i1 %par_{ax}, float 1.000000e+30, float %t1_{ax}_r\n\
             \x20 %ok_{ax}_not_par = xor i1 %par_{ax}, true\n\
             \x20 %ok_{ax} = or i1 %ok_{ax}_not_par, %in_{ax}\n"
        ));
    }
    s.push_str(
        "  %en_01 = fcmp ogt float %t0_0, %t0_1\n\
         \x20 %m_en01 = select i1 %en_01, float %t0_0, float %t0_1\n\
         \x20 %en_2 = fcmp ogt float %m_en01, %t0_2\n\
         \x20 %t_enter0 = select i1 %en_2, float %m_en01, float %t0_2\n\
         \x20 %en_tm = fcmp ogt float %t_enter0, %tmin\n\
         \x20 %t_enter = select i1 %en_tm, float %t_enter0, float %tmin\n\
         \x20 %ex_01 = fcmp olt float %t1_0, %t1_1\n\
         \x20 %m_ex01 = select i1 %ex_01, float %t1_0, float %t1_1\n\
         \x20 %ex_2 = fcmp olt float %m_ex01, %t1_2\n\
         \x20 %t_exit0 = select i1 %ex_2, float %m_ex01, float %t1_2\n\
         \x20 %ex_tm = fcmp olt float %t_exit0, %tmax\n\
         \x20 %t_exit = select i1 %ex_tm, float %t_exit0, float %tmax\n\
         \x20 %slab_ok = fcmp ole float %t_enter, %t_exit\n\
         \x20 %ax01 = and i1 %ok_0, %ok_1\n\
         \x20 %ax = and i1 %ax01, %ok_2\n\
         \x20 %box_hit = and i1 %ax, %slab_ok\n\
         \x20 br label %hdr_done\n\
         \n\
         hdr_done:\n\
         \x20 %h_res = phi i1 [ %box_hit, %test_box_ready ], [ false, %read_hdr ]\n\
         \x20 br label %exit\n\
         \n\
         exit:\n\
         \x20 %res = phi i1 [ %h_res, %hdr_done ], [ false, %entry ]\n\
         \x20 ret i1 %res\n\
         }\n",
    );
    out.push_str(&s);
}

pub(super) const MOTION_HEADER: &str = "{ i64, i64, i32, i32, i32 }";

pub(super) fn xform_type(world: bool) -> &'static str {
    if world { "{ i64, <3 x float>, <3 x float>, i32, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> }" } else { "{ i64, <3 x float>, <3 x float>, i32, i32, i32 }" }
}

pub(super) fn xform_name(world: bool) -> &'static str {
    if world { "@__m2v.rq.query.motion_tlas_xform_ray" } else { "@__m2v.rq.query.motion_tlas_xform_ray_compact" }
}

fn append_motion_tlas_helpers(out: &mut String, world: bool) {
    if !out.contains("define internal i64 @__m2v.rq.query.motion_check_tlas_slot(") {
        // Returns slot addr in g_rtPrimTable if kind == 2 (TLAS_MOTION) and header magic == 'RTMT'.
        out.push_str(
            "\ndefine internal i64 @__m2v.rq.query.motion_check_tlas_slot(i64 %s) {\n\
             entry:\n\
             \x20 %ok = icmp ne i64 %s, 0\n\
             \x20 br i1 %ok, label %chk, label %exit\n\
             chk:\n\
             \x20 %__m2v.rq.prim_data.mt_k = add i64 %s, 28\n\
             \x20 %kp = inttoptr i64 %__m2v.rq.prim_data.mt_k to ptr addrspace(1)\n\
             \x20 %knd = load i32, ptr addrspace(1) %kp, align 4\n\
             \x20 %is_mt = icmp eq i32 %knd, 2\n\
             \x20 %res_s = select i1 %is_mt, i64 %s, i64 0\n\
             \x20 br label %exit\n\
             exit:\n\
             \x20 %res = phi i64 [ %res_s, %chk ], [ 0, %entry ]\n\
             \x20 ret i64 %res\n\
             }\n",
        );
    }

    let hdr = MOTION_HEADER;
    if !out.contains(&format!("define internal {hdr} @__m2v.rq.query.motion_read_header(")) {
        out.push_str(&format!("\ndefine internal {hdr} @__m2v.rq.query.motion_read_header(i64 %tlas_slot) {{\n\
             entry:\n\
             \x20 %s_ok = icmp ne i64 %tlas_slot, 0\n\
             \x20 br i1 %s_ok, label %read_slot, label %exit\n\
             \n\
             read_slot:\n\
             \x20 %__m2v.rq.prim_data.tx_p8 = add i64 %tlas_slot, 8\n\
             \x20 %pay_p = inttoptr i64 %__m2v.rq.prim_data.tx_p8 to ptr addrspace(1)\n\
             \x20 %pay = load i64, ptr addrspace(1) %pay_p, align 8\n\
             \x20 %__m2v.rq.prim_data.tx_p16 = add i64 %tlas_slot, 16\n\
             \x20 %cnt_p = inttoptr i64 %__m2v.rq.prim_data.tx_p16 to ptr addrspace(1)\n\
             \x20 %cnt = load i32, ptr addrspace(1) %cnt_p, align 4\n\
             \x20 %__m2v.rq.prim_data.tx_p24 = add i64 %tlas_slot, 24\n\
             \x20 %ioff_p = inttoptr i64 %__m2v.rq.prim_data.tx_p24 to ptr addrspace(1)\n\
             \x20 %inst_meta_off = load i32, ptr addrspace(1) %ioff_p, align 4\n\
             \x20 %pay_ok = icmp ne i64 %pay, 0\n\
             \x20 %mo_ok = icmp uge i32 %inst_meta_off, 32\n\
             \x20 %m1 = and i1 %pay_ok, %mo_ok\n\
             \x20 br i1 %m1, label %read_hdr, label %exit\n\
             \n\
             read_hdr:\n\
             \x20 %hdr_rel = sub i32 %inst_meta_off, 32\n\
             \x20 %hdr_rel64 = zext i32 %hdr_rel to i64\n\
             \x20 %__m2v.rq.prim_data.thdr = add i64 %pay, %hdr_rel64\n\
             \x20 %mag_p = inttoptr i64 %__m2v.rq.prim_data.thdr to ptr addrspace(1)\n\
             \x20 %mag = load i32, ptr addrspace(1) %mag_p, align 4\n\
             \x20 %__m2v.rq.prim_data.th_xt = add i64 %__m2v.rq.prim_data.thdr, 8\n\
             \x20 %xt_p = inttoptr i64 %__m2v.rq.prim_data.th_xt to ptr addrspace(1)\n\
             \x20 %xtype = load i32, ptr addrspace(1) %xt_p, align 4\n\
             \x20 %__m2v.rq.prim_data.th_xc = add i64 %__m2v.rq.prim_data.thdr, 12\n\
             \x20 %xc_p = inttoptr i64 %__m2v.rq.prim_data.th_xc to ptr addrspace(1)\n\
             \x20 %xcount = load i32, ptr addrspace(1) %xc_p, align 4\n\
             \x20 %__m2v.rq.prim_data.th_xo = add i64 %__m2v.rq.prim_data.thdr, 24\n\
             \x20 %xo_p = inttoptr i64 %__m2v.rq.prim_data.th_xo to ptr addrspace(1)\n\
             \x20 %xoff = load i64, ptr addrspace(1) %xo_p, align 8\n\
             \x20 %imo64 = zext i32 %inst_meta_off to i64\n\
             \x20 %ibase = add i64 %pay, %imo64\n\
             \x20 %xbase = add i64 %pay, %xoff\n\
             \x20 %valid = icmp eq i32 %mag, 1381256532\n\
             \x20 %count = select i1 %valid, i32 %cnt, i32 0\n\
             \x20 %h0 = insertvalue {hdr} poison, i64 %ibase, 0\n\
             \x20 %h1 = insertvalue {hdr} %h0, i64 %xbase, 1\n\
             \x20 %h2 = insertvalue {hdr} %h1, i32 %count, 2\n\
             \x20 %h3 = insertvalue {hdr} %h2, i32 %xtype, 3\n\
             \x20 %h4 = insertvalue {hdr} %h3, i32 %xcount, 4\n\
             \x20 br label %exit\n\
             exit:\n\
             \x20 %result = phi {hdr} [ zeroinitializer, %entry ], [ zeroinitializer, %read_slot ], [ %h4, %read_hdr ]\n\
             \x20 ret {hdr} %result\n\
             }}\n"));
    }
    let xform_ret_ty = xform_type(world);
    let name = xform_name(world);
    if !out.contains(&format!("define internal {xform_ret_ty} {name}(")) {
        let mut s = format!(
            "\ndefine internal {xform_ret_ty} {name}(\
             {hdr} %header, i32 %inst_id, float %time, <3 x float> %w_ro, <3 x float> %w_rd) {{\n\
             entry:\n\
             \x20 %ibase0 = extractvalue {hdr} %header, 0\n\
             \x20 %xbase = extractvalue {hdr} %header, 1\n\
             \x20 %cnt = extractvalue {hdr} %header, 2\n\
             \x20 %xtype = extractvalue {hdr} %header, 3\n\
             \x20 %xcount = extractvalue {hdr} %header, 4\n\
             \x20 %inst_ok = icmp ult i32 %inst_id, %cnt\n\
             \x20 br i1 %inst_ok, label %read_inst, label %exit\n\
             read_inst:\n\
             \x20 %i64 = zext i32 %inst_id to i64\n\
             \x20 %ioff_item = mul i64 %i64, 64\n\
             \x20 %__m2v.rq.prim_data.ti = add i64 %ibase0, %ioff_item\n\
             \x20 %blas_p = inttoptr i64 %__m2v.rq.prim_data.ti to ptr addrspace(1)\n\
             \x20 %blas_bda = load i64, ptr addrspace(1) %blas_p, align 8\n\
             \x20 %__m2v.rq.prim_data.ti_xs = add i64 %__m2v.rq.prim_data.ti, 8\n\
             \x20 %xs_p = inttoptr i64 %__m2v.rq.prim_data.ti_xs to ptr addrspace(1)\n\
             \x20 %xs = load i32, ptr addrspace(1) %xs_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ti_xc = add i64 %__m2v.rq.prim_data.ti, 12\n\
             \x20 %ixc_p = inttoptr i64 %__m2v.rq.prim_data.ti_xc to ptr addrspace(1)\n\
             \x20 %ixc = load i32, ptr addrspace(1) %ixc_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ti_sb = add i64 %__m2v.rq.prim_data.ti, 16\n\
             \x20 %isb_p = inttoptr i64 %__m2v.rq.prim_data.ti_sb to ptr addrspace(1)\n\
             \x20 %isb = load i32, ptr addrspace(1) %isb_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ti_eb = add i64 %__m2v.rq.prim_data.ti, 20\n\
             \x20 %ieb_p = inttoptr i64 %__m2v.rq.prim_data.ti_eb to ptr addrspace(1)\n\
             \x20 %ieb = load i32, ptr addrspace(1) %ieb_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ti_t0 = add i64 %__m2v.rq.prim_data.ti, 24\n\
             \x20 %it0_p = inttoptr i64 %__m2v.rq.prim_data.ti_t0 to ptr addrspace(1)\n\
             \x20 %it0 = load float, ptr addrspace(1) %it0_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ti_t1 = add i64 %__m2v.rq.prim_data.ti, 28\n\
             \x20 %it1_p = inttoptr i64 %__m2v.rq.prim_data.ti_t1 to ptr addrspace(1)\n\
             \x20 %it1 = load float, ptr addrspace(1) %it1_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ti_opt = add i64 %__m2v.rq.prim_data.ti, 32\n\
             \x20 %opt_p = inttoptr i64 %__m2v.rq.prim_data.ti_opt to ptr addrspace(1)\n\
             \x20 %opts = load i32, ptr addrspace(1) %opt_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ti_ift = add i64 %__m2v.rq.prim_data.ti, 36\n\
             \x20 %ift_p = inttoptr i64 %__m2v.rq.prim_data.ti_ift to ptr addrspace(1)\n\
             \x20 %ift_off = load i32, ptr addrspace(1) %ift_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ti_uid = add i64 %__m2v.rq.prim_data.ti, 40\n\
             \x20 %uid_p = inttoptr i64 %__m2v.rq.prim_data.ti_uid to ptr addrspace(1)\n\
             \x20 %uid = load i32, ptr addrspace(1) %uid_p, align 4\n\
             \x20 %te = call <4 x float> @__m2v.rq.query.motion_eval_time(float %time, float %it0, float %it1, i32 %isb, i32 %ieb, i32 %ixc)\n\
             \x20 %act_f = extractelement <4 x float> %te, i64 0\n\
             \x20 %act = fcmp ogt float %act_f, 5.000000e-01\n\
             \x20 %k0_f = extractelement <4 x float> %te, i64 1\n\
             \x20 %k1_f = extractelement <4 x float> %te, i64 2\n\
             \x20 %alpha = extractelement <4 x float> %te, i64 3\n\
             \x20 %k0 = bitcast float %k0_f to i32\n\
             \x20 %k1 = bitcast float %k1_f to i32\n\
             \x20 %xend = add i32 %xs, %ixc\n\
             \x20 %blas_ok = icmp ugt i64 %blas_bda, 1\n\
             \x20 %xf_in = icmp ule i32 %xend, %xcount\n\
             \x20 %xc_pos = icmp ne i32 %ixc, 0\n\
             \x20 %ok_b = and i1 %xf_in, %xc_pos\n\
             \x20 %ok_c = and i1 %act, %blas_ok\n\
             \x20 %xf_ok = and i1 %ok_c, %ok_b\n\
             \x20 br i1 %xf_ok, label %eval_xf, label %hdr_done\n\
             \n\
             eval_xf:\n\
             \x20 %idx0 = add i32 %xs, %k0\n\
             \x20 %idx1 = add i32 %xs, %k1\n\
             \x20 %is_comp = icmp eq i32 %xtype, 1\n\
             \x20 br i1 %is_comp, label %xf_comp, label %xf_mat\n\
             \n\
             xf_mat:\n\
             \x20 %idx0_m = zext i32 %idx0 to i64\n\
             \x20 %idx1_m = zext i32 %idx1 to i64\n\
             \x20 %moff0 = mul i64 %idx0_m, 48\n\
             \x20 %moff1 = mul i64 %idx1_m, 48\n\
             \x20 %__m2v.rq.prim_data.m0 = add i64 %xbase, %moff0\n\
             \x20 %__m2v.rq.prim_data.m1 = add i64 %xbase, %moff1\n",
        );
        keyframe_lerp(&mut s, "xf_mat", "__m2v.rq.prim_data.m", 12, |i| format!("m_{}_{}", i % 3, i / 3));
        s.push_str("  br label %xf_merge\n\nxf_comp:\n");
        s.push_str(
            "  %idx0_c = zext i32 %idx0 to i64\n\
             \x20 %idx1_c = zext i32 %idx1 to i64\n\
             \x20 %coff0 = mul i64 %idx0_c, 64\n\
             \x20 %coff1 = mul i64 %idx1_c, 64\n\
             \x20 %__m2v.rq.prim_data.c0 = add i64 %xbase, %coff0\n\
             \x20 %__m2v.rq.prim_data.c1 = add i64 %xbase, %coff1\n",
        );
        for key in 0..2 {
            if key == 1 {
                s.push_str("  %single = icmp eq i32 %k0, %k1\n  br i1 %single, label %component_keys, label %component_blend\n\ncomponent_blend:\n");
            }
            for field in 0..16 {
                let off = field * 4;
                let val = if key == 0 { "ca" } else { "ck1" };
                s.push_str(&format!("  %__m2v.rq.prim_data.c{key}_{field} = add i64 %__m2v.rq.prim_data.c{key}, {off}\n  %cp{key}_{field} = inttoptr i64 %__m2v.rq.prim_data.c{key}_{field} to ptr addrspace(1)\n  %{val}_{field} = load float, ptr addrspace(1) %cp{key}_{field}, align 4\n"));
            }
        }
        s.push_str("  br label %component_keys\n\ncomponent_keys:\n");
        for field in 0..16 {
            s.push_str(&format!("  %cb_{field} = phi float [ %ca_{field}, %xf_comp ], [ %ck1_{field}, %component_blend ]\n"));
        }
        for field in (0..9).chain(13..16) {
            s.push_str(&format!("  %cd_{field} = fsub float %cb_{field}, %ca_{field}\n  %cm_{field} = fmul float %cd_{field}, %alpha\n  %cv_{field} = fadd float %ca_{field}, %cm_{field}\n"));
        }
        // Quaternion SLERP between ca_9..ca_12 and cb_9..cb_12.
        s.push_str(
            "  %qa2_0 = fmul float %ca_9, %ca_9\n\
             \x20 %qa2_1 = fmul float %ca_10, %ca_10\n\
             \x20 %qa2_2 = fmul float %ca_11, %ca_11\n\
             \x20 %qa2_3 = fmul float %ca_12, %ca_12\n\
             \x20 %qa2_01 = fadd float %qa2_0, %qa2_1\n\
             \x20 %qa2_23 = fadd float %qa2_2, %qa2_3\n\
             \x20 %qa_n2 = fadd float %qa2_01, %qa2_23\n\
             \x20 %qa_n = call float @air.sqrt.f32(float %qa_n2)\n\
             \x20 %qb2_0 = fmul float %cb_9, %cb_9\n\
             \x20 %qb2_1 = fmul float %cb_10, %cb_10\n\
             \x20 %qb2_2 = fmul float %cb_11, %cb_11\n\
             \x20 %qb2_3 = fmul float %cb_12, %cb_12\n\
             \x20 %qb2_01 = fadd float %qb2_0, %qb2_1\n\
             \x20 %qb2_23 = fadd float %qb2_2, %qb2_3\n\
             \x20 %qb_n2 = fadd float %qb2_01, %qb2_23\n\
             \x20 %qb_n = call float @air.sqrt.f32(float %qb_n2)\n\
             \x20 %qan_ok = fcmp ogt float %qa_n, 1.000000e-12\n\
             \x20 %qbn_ok = fcmp ogt float %qb_n, 1.000000e-12\n\
             \x20 %qa_sn = select i1 %qan_ok, float %qa_n, float 1.000000e+00\n\
             \x20 %qb_sn = select i1 %qbn_ok, float %qb_n, float 1.000000e+00\n\
             \x20 %qa0 = fdiv float %ca_9, %qa_sn\n\
             \x20 %qa1 = fdiv float %ca_10, %qa_sn\n\
             \x20 %qa2 = fdiv float %ca_11, %qa_sn\n\
             \x20 %qa3 = fdiv float %ca_12, %qa_sn\n\
             \x20 %qb0r = fdiv float %cb_9, %qb_sn\n\
             \x20 %qb1r = fdiv float %cb_10, %qb_sn\n\
             \x20 %qb2r = fdiv float %cb_11, %qb_sn\n\
             \x20 %qb3r = fdiv float %cb_12, %qb_sn\n\
             \x20 %qd0 = fmul float %qa0, %qb0r\n\
             \x20 %qd1 = fmul float %qa1, %qb1r\n\
             \x20 %qd2 = fmul float %qa2, %qb2r\n\
             \x20 %qd3 = fmul float %qa3, %qb3r\n\
             \x20 %qd01 = fadd float %qd0, %qd1\n\
             \x20 %qd23 = fadd float %qd2, %qd3\n\
             \x20 %qdot0 = fadd float %qd01, %qd23\n\
             \x20 %qneg = fcmp olt float %qdot0, 0.000000e+00\n\
             \x20 %nqb0 = fsub float -0.000000e+00, %qb0r\n\
             \x20 %nqb1 = fsub float -0.000000e+00, %qb1r\n\
             \x20 %nqb2 = fsub float -0.000000e+00, %qb2r\n\
             \x20 %nqb3 = fsub float -0.000000e+00, %qb3r\n\
             \x20 %qb0 = select i1 %qneg, float %nqb0, float %qb0r\n\
             \x20 %qb1 = select i1 %qneg, float %nqb1, float %qb1r\n\
             \x20 %qb2 = select i1 %qneg, float %nqb2, float %qb2r\n\
             \x20 %qb3 = select i1 %qneg, float %nqb3, float %qb3r\n\
             \x20 %nqdot = fsub float -0.000000e+00, %qdot0\n\
             \x20 %qdot_p = select i1 %qneg, float %nqdot, float %qdot0\n\
             \x20 %qdot_gt1 = fcmp ogt float %qdot_p, 1.000000e+00\n\
             \x20 %qdot = select i1 %qdot_gt1, float 1.000000e+00, float %qdot_p\n\
             \x20 %qnear = fcmp ogt float %qdot, 0x3FEFFBE760000000\n\
             \x20 br i1 %qnear, label %near_weights, label %slerp_weights\n\
             slerp_weights:\n\
             \x20 %theta0 = call float @air.fast_acos.f32(float %qdot)\n\
             \x20 %sin0 = call float @air.fast_sin.f32(float %theta0)\n\
             \x20 %s0_nz = fcmp ogt float %sin0, 1.000000e-06\n\
             \x20 %safe_sin0 = select i1 %s0_nz, float %sin0, float 1.000000e+00\n\
             \x20 %theta = fmul float %theta0, %alpha\n\
             \x20 %sint = call float @air.fast_sin.f32(float %theta)\n\
             \x20 %cost = call float @air.fast_cos.f32(float %theta)\n\
             \x20 %s1_sl = fdiv float %sint, %safe_sin0\n\
             \x20 %ds1 = fmul float %qdot, %s1_sl\n\
             \x20 %s0_sl = fsub float %cost, %ds1\n\
             \x20 br label %weights_ready\n\
             near_weights:\n\
             \x20 %om_al = fsub float 1.000000e+00, %alpha\n\
             \x20 br label %weights_ready\n\
             weights_ready:\n\
             \x20 %w0 = phi float [ %om_al, %near_weights ], [ %s0_sl, %slerp_weights ]\n\
             \x20 %w1 = phi float [ %alpha, %near_weights ], [ %s1_sl, %slerp_weights ]\n\
             \x20 %qr0r = fmul float %w0, %qa0\n\
             \x20 %qr0s = fmul float %w1, %qb0\n\
             \x20 %qr0u = fadd float %qr0r, %qr0s\n\
             \x20 %qr1r = fmul float %w0, %qa1\n\
             \x20 %qr1s = fmul float %w1, %qb1\n\
             \x20 %qr1u = fadd float %qr1r, %qr1s\n\
             \x20 %qr2r = fmul float %w0, %qa2\n\
             \x20 %qr2s = fmul float %w1, %qb2\n\
             \x20 %qr2u = fadd float %qr2r, %qr2s\n\
             \x20 %qr3r = fmul float %w0, %qa3\n\
             \x20 %qr3s = fmul float %w1, %qb3\n\
             \x20 %qr3u = fadd float %qr3r, %qr3s\n\
             \x20 %rn2_0 = fmul float %qr0u, %qr0u\n\
             \x20 %rn2_1 = fmul float %qr1u, %qr1u\n\
             \x20 %rn2_2 = fmul float %qr2u, %qr2u\n\
             \x20 %rn2_3 = fmul float %qr3u, %qr3u\n\
             \x20 %rn2_01 = fadd float %rn2_0, %rn2_1\n\
             \x20 %rn2_23 = fadd float %rn2_2, %rn2_3\n\
             \x20 %rn2 = fadd float %rn2_01, %rn2_23\n\
             \x20 %rn = call float @air.sqrt.f32(float %rn2)\n\
             \x20 %rn_ok = fcmp ogt float %rn, 1.000000e-12\n\
             \x20 %srn = select i1 %rn_ok, float %rn, float 1.000000e+00\n\
             \x20 %qx = fdiv float %qr0u, %srn\n\
             \x20 %qy = fdiv float %qr1u, %srn\n\
             \x20 %qz = fdiv float %qr2u, %srn\n\
             \x20 %qw = fdiv float %qr3u, %srn\n\
             \x20 %x2 = fadd float %qx, %qx\n\
             \x20 %y2 = fadd float %qy, %qy\n\
             \x20 %z2 = fadd float %qz, %qz\n\
             \x20 %xx = fmul float %qx, %x2\n\
             \x20 %xy = fmul float %qx, %y2\n\
             \x20 %xz = fmul float %qx, %z2\n\
             \x20 %yy = fmul float %qy, %y2\n\
             \x20 %yz = fmul float %qy, %z2\n\
             \x20 %zz = fmul float %qz, %z2\n\
             \x20 %wx = fmul float %qw, %x2\n\
             \x20 %wy = fmul float %qw, %y2\n\
             \x20 %wz = fmul float %qw, %z2\n\
             \x20 %yyzz = fadd float %yy, %zz\n\
             \x20 %xxzz = fadd float %xx, %zz\n\
             \x20 %xxyy = fadd float %xx, %yy\n\
             \x20 %r00 = fsub float 1.000000e+00, %yyzz\n\
             \x20 %r01 = fsub float %xy, %wz\n\
             \x20 %r02 = fadd float %xz, %wy\n\
             \x20 %r10 = fadd float %xy, %wz\n\
             \x20 %r11 = fsub float 1.000000e+00, %xxzz\n\
             \x20 %r12 = fsub float %yz, %wx\n\
             \x20 %r20 = fsub float %xz, %wy\n\
             \x20 %r21 = fadd float %yz, %wx\n\
             \x20 %r22 = fsub float 1.000000e+00, %xxyy\n\
             \x20 %c_0_0 = fmul float %r00, %cv_0\n\
             \x20 %c_0_1a = fmul float %r00, %cv_3\n\
             \x20 %c_0_1b = fmul float %r01, %cv_1\n\
             \x20 %c_0_1 = fadd float %c_0_1a, %c_0_1b\n\
             \x20 %c_0_2a = fmul float %r00, %cv_4\n\
             \x20 %c_0_2b = fmul float %r01, %cv_5\n\
             \x20 %c_0_2c = fmul float %r02, %cv_2\n\
             \x20 %c_0_2ab = fadd float %c_0_2a, %c_0_2b\n\
             \x20 %c_0_2 = fadd float %c_0_2ab, %c_0_2c\n\
             \x20 %c_1_0 = fmul float %r10, %cv_0\n\
             \x20 %c_1_1a = fmul float %r10, %cv_3\n\
             \x20 %c_1_1b = fmul float %r11, %cv_1\n\
             \x20 %c_1_1 = fadd float %c_1_1a, %c_1_1b\n\
             \x20 %c_1_2a = fmul float %r10, %cv_4\n\
             \x20 %c_1_2b = fmul float %r11, %cv_5\n\
             \x20 %c_1_2c = fmul float %r12, %cv_2\n\
             \x20 %c_1_2ab = fadd float %c_1_2a, %c_1_2b\n\
             \x20 %c_1_2 = fadd float %c_1_2ab, %c_1_2c\n\
             \x20 %c_2_0 = fmul float %r20, %cv_0\n\
             \x20 %c_2_1a = fmul float %r20, %cv_3\n\
             \x20 %c_2_1b = fmul float %r21, %cv_1\n\
             \x20 %c_2_1 = fadd float %c_2_1a, %c_2_1b\n\
             \x20 %c_2_2a = fmul float %r20, %cv_4\n\
             \x20 %c_2_2b = fmul float %r21, %cv_5\n\
             \x20 %c_2_2c = fmul float %r22, %cv_2\n\
             \x20 %c_2_2ab = fadd float %c_2_2a, %c_2_2b\n\
             \x20 %c_2_2 = fadd float %c_2_2ab, %c_2_2c\n\
             \x20 %c_0_3p0 = fmul float %r00, %cv_6\n\
             \x20 %c_0_3p1 = fmul float %r01, %cv_7\n\
             \x20 %c_0_3p2 = fmul float %r02, %cv_8\n\
             \x20 %c_0_301 = fadd float %c_0_3p0, %c_0_3p1\n\
             \x20 %c_0_3p = fadd float %c_0_301, %c_0_3p2\n\
             \x20 %c_0_3 = fadd float %c_0_3p, %cv_13\n\
             \x20 %c_1_3p0 = fmul float %r10, %cv_6\n\
             \x20 %c_1_3p1 = fmul float %r11, %cv_7\n\
             \x20 %c_1_3p2 = fmul float %r12, %cv_8\n\
             \x20 %c_1_301 = fadd float %c_1_3p0, %c_1_3p1\n\
             \x20 %c_1_3p = fadd float %c_1_301, %c_1_3p2\n\
             \x20 %c_1_3 = fadd float %c_1_3p, %cv_14\n\
             \x20 %c_2_3p0 = fmul float %r20, %cv_6\n\
             \x20 %c_2_3p1 = fmul float %r21, %cv_7\n\
             \x20 %c_2_3p2 = fmul float %r22, %cv_8\n\
             \x20 %c_2_301 = fadd float %c_2_3p0, %c_2_3p1\n\
             \x20 %c_2_3p = fadd float %c_2_301, %c_2_3p2\n\
             \x20 %c_2_3 = fadd float %c_2_3p, %cv_15\n\
             \x20 br label %xf_merge\n\
             \n\
             xf_merge:\n",
        );
        for rw in 0..3u32 {
            for cl in 0..4u32 {
                s.push_str(&format!(
                    "  %w_{rw}_{cl} = phi float [ %m_{rw}_{cl}, %xf_mat_ready ], [ %c_{rw}_{cl}, %weights_ready ]\n"
                ));
            }
        }
        // Invert 3x3 linear block w_0..2_0..2, store w2o & o2w columns, transform (w_ro, w_rd).
        s.push_str(
            "  %c00a = fmul float %w_1_1, %w_2_2\n\
             \x20 %c00b = fmul float %w_1_2, %w_2_1\n\
             \x20 %c00 = fsub float %c00a, %c00b\n\
             \x20 %c01a = fmul float %w_1_2, %w_2_0\n\
             \x20 %c01b = fmul float %w_1_0, %w_2_2\n\
             \x20 %c01 = fsub float %c01a, %c01b\n\
             \x20 %c02a = fmul float %w_1_0, %w_2_1\n\
             \x20 %c02b = fmul float %w_1_1, %w_2_0\n\
             \x20 %c02 = fsub float %c02a, %c02b\n\
             \x20 %d0 = fmul float %w_0_0, %c00\n\
             \x20 %d1 = fmul float %w_0_1, %c01\n\
             \x20 %d2 = fmul float %w_0_2, %c02\n\
             \x20 %d01 = fadd float %d0, %d1\n\
             \x20 %det = fadd float %d01, %d2\n\
             \x20 %adet = call float @llvm.fabs.f32(float %det)\n\
             \x20 %det_ok = fcmp ogt float %adet, 1.000000e-12\n\
             \x20 %sdet = select i1 %det_ok, float %det, float 1.000000e+00\n\
             \x20 %idet = fdiv float 1.000000e+00, %sdet\n\
             \x20 %i_0_0 = fmul float %c00, %idet\n\
             \x20 %i01a = fmul float %w_0_2, %w_2_1\n\
             \x20 %i01b = fmul float %w_0_1, %w_2_2\n\
             \x20 %i01n = fsub float %i01a, %i01b\n\
             \x20 %i_0_1 = fmul float %i01n, %idet\n\
             \x20 %i02a = fmul float %w_0_1, %w_1_2\n\
             \x20 %i02b = fmul float %w_0_2, %w_1_1\n\
             \x20 %i02n = fsub float %i02a, %i02b\n\
             \x20 %i_0_2 = fmul float %i02n, %idet\n\
             \x20 %i_1_0 = fmul float %c01, %idet\n\
             \x20 %i11a = fmul float %w_0_0, %w_2_2\n\
             \x20 %i11b = fmul float %w_0_2, %w_2_0\n\
             \x20 %i11n = fsub float %i11a, %i11b\n\
             \x20 %i_1_1 = fmul float %i11n, %idet\n\
             \x20 %i12a = fmul float %w_0_2, %w_1_0\n\
             \x20 %i12b = fmul float %w_0_0, %w_1_2\n\
             \x20 %i12n = fsub float %i12a, %i12b\n\
             \x20 %i_1_2 = fmul float %i12n, %idet\n\
             \x20 %i_2_0 = fmul float %c02, %idet\n\
             \x20 %i21a = fmul float %w_0_1, %w_2_0\n\
             \x20 %i21b = fmul float %w_0_0, %w_2_1\n\
             \x20 %i21n = fsub float %i21a, %i21b\n\
             \x20 %i_2_1 = fmul float %i21n, %idet\n\
             \x20 %i22a = fmul float %w_0_0, %w_1_1\n\
             \x20 %i22b = fmul float %w_0_1, %w_1_0\n\
             \x20 %i22n = fsub float %i22a, %i22b\n\
             \x20 %i_2_2 = fmul float %i22n, %idet\n",
        );
        for rw in 0..3u32 {
            s.push_str(&format!(
                "  %it{rw}_0 = fmul float %i_{rw}_0, %w_0_3\n\
                 \x20 %it{rw}_1 = fmul float %i_{rw}_1, %w_1_3\n\
                 \x20 %it{rw}_2 = fmul float %i_{rw}_2, %w_2_3\n\
                 \x20 %it{rw}_01 = fadd float %it{rw}_0, %it{rw}_1\n\
                 \x20 %it{rw}_s = fadd float %it{rw}_01, %it{rw}_2\n\
                 \x20 %i_{rw}_3 = fsub float -0.000000e+00, %it{rw}_s\n"
            ));
        }
        s.push_str(
            "  %wrx = extractelement <3 x float> %w_ro, i64 0\n\
             \x20 %wry = extractelement <3 x float> %w_ro, i64 1\n\
             \x20 %wrz = extractelement <3 x float> %w_ro, i64 2\n\
             \x20 %wdx = extractelement <3 x float> %w_rd, i64 0\n\
             \x20 %wdy = extractelement <3 x float> %w_rd, i64 1\n\
             \x20 %wdz = extractelement <3 x float> %w_rd, i64 2\n",
        );
        for (rw, c) in [(0, "x"), (1, "y"), (2, "z")] {
            s.push_str(&format!(
                "  %oro_{c}0 = fmul float %i_{rw}_0, %wrx\n\
                 \x20 %oro_{c}1 = fmul float %i_{rw}_1, %wry\n\
                 \x20 %oro_{c}2 = fmul float %i_{rw}_2, %wrz\n\
                 \x20 %oro_{c}01 = fadd float %oro_{c}0, %oro_{c}1\n\
                 \x20 %oro_{c}012 = fadd float %oro_{c}01, %oro_{c}2\n\
                 \x20 %oro_{c} = fadd float %oro_{c}012, %i_{rw}_3\n\
                 \x20 %ord_{c}0 = fmul float %i_{rw}_0, %wdx\n\
                 \x20 %ord_{c}1 = fmul float %i_{rw}_1, %wdy\n\
                 \x20 %ord_{c}2 = fmul float %i_{rw}_2, %wdz\n\
                 \x20 %ord_{c}01 = fadd float %ord_{c}0, %ord_{c}1\n\
                 \x20 %ord_{c} = fadd float %ord_{c}01, %ord_{c}2\n"
            ));
        }
        s.push_str(&format!(
            "  %orv0 = insertelement <3 x float> poison, float %oro_x, i64 0\n\
             \x20 %orv1 = insertelement <3 x float> %orv0, float %oro_y, i64 1\n\
             \x20 %orv = insertelement <3 x float> %orv1, float %oro_z, i64 2\n\
             \x20 %odv0 = insertelement <3 x float> poison, float %ord_x, i64 0\n\
             \x20 %odv1 = insertelement <3 x float> %odv0, float %ord_y, i64 1\n\
             \x20 %odv = insertelement <3 x float> %odv1, float %ord_z, i64 2\n",
        ));
        if world {
        for cl in 0..4u32 {
            s.push_str(&format!(
                "  %o2wc{cl}_0 = insertelement <3 x float> poison, float %w_0_{cl}, i64 0\n\
                 \x20 %o2wc{cl}_1 = insertelement <3 x float> %o2wc{cl}_0, float %w_1_{cl}, i64 1\n\
                 \x20 %o2wc{cl} = insertelement <3 x float> %o2wc{cl}_1, float %w_2_{cl}, i64 2\n\
                 \x20 %w2oc{cl}_0 = insertelement <3 x float> poison, float %i_0_{cl}, i64 0\n\
                 \x20 %w2oc{cl}_1 = insertelement <3 x float> %w2oc{cl}_0, float %i_1_{cl}, i64 1\n\
                 \x20 %w2oc{cl} = insertelement <3 x float> %w2oc{cl}_1, float %i_2_{cl}, i64 2\n"
            ));
        }
        }
        s.push_str(&format!(
            "  %ret_bda = select i1 %det_ok, i64 %blas_bda, i64 0\n\
             \x20 %st_0 = insertvalue {xform_ret_ty} poison, i64 %ret_bda, 0\n\
             \x20 %st_1 = insertvalue {xform_ret_ty} %st_0, <3 x float> %orv, 1\n\
             \x20 %st_2 = insertvalue {xform_ret_ty} %st_1, <3 x float> %odv, 2\n\
             \x20 %st_3 = insertvalue {xform_ret_ty} %st_2, i32 %opts, 3\n\
             \x20 %st_4 = insertvalue {xform_ret_ty} %st_3, i32 %ift_off, 4\n\
             \x20 %st_5 = insertvalue {xform_ret_ty} %st_4, i32 %uid, 5\n",
        ));
        if world {
            s.push_str(&format!(
                "\x20 %st_6 = insertvalue {xform_ret_ty} %st_5, <3 x float> %w2oc0, 6\n\
             \x20 %st_7 = insertvalue {xform_ret_ty} %st_6, <3 x float> %w2oc1, 7\n\
             \x20 %st_8 = insertvalue {xform_ret_ty} %st_7, <3 x float> %w2oc2, 8\n\
             \x20 %st_9 = insertvalue {xform_ret_ty} %st_8, <3 x float> %w2oc3, 9\n\
             \x20 %st_10 = insertvalue {xform_ret_ty} %st_9, <3 x float> %o2wc0, 10\n\
             \x20 %st_11 = insertvalue {xform_ret_ty} %st_10, <3 x float> %o2wc1, 11\n\
             \x20 %st_12 = insertvalue {xform_ret_ty} %st_11, <3 x float> %o2wc2, 12\n\
             \x20 %st_13 = insertvalue {xform_ret_ty} %st_12, <3 x float> %o2wc3, 13\n",
            ));
        }
        let last = if world { "%st_13" } else { "%st_5" };
        s.push_str(&format!(
            "\x20 br label %hdr_done\n\
             \n\
             hdr_done:\n\
             \x20 %h_res = phi {xform_ret_ty} [ {last}, %xf_merge ], [ zeroinitializer, %read_inst ]\n\
             \x20 br label %exit\n\
             exit:\n\
             \x20 %res = phi {xform_ret_ty} [ %h_res, %hdr_done ], [ zeroinitializer, %entry ]\n\
             \x20 ret {xform_ret_ty} %res\n\
             }}\n",
        ));
        out.push_str(&s);
    }
}
