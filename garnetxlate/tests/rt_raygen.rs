use std::process::Command;

const INTERSECTOR: &str = r#"
define void @primary(ptr addrspace(1) %as, ptr addrspace(1) %out, <3 x i32> %tid) {
entry:
  %index = extractelement <3 x i32> %tid, i32 0
  %hit = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float> <float 0.0, float 0.0, float -2.0>, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.001, float 100.0, ptr addrspace(1) %as, i32 255, ptr addrspace(1) null, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, i1 false, i1 false)
  %distance = extractvalue { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } %hit, 1
  %dst = getelementptr inbounds float, ptr addrspace(1) %out, i32 %index
  store float %distance, ptr addrspace(1) %dst, align 4
  ret void
}
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
!air.kernel = !{!0}
!0 = !{ptr @primary, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<instancing>"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float"}
!5 = !{i32 2, !"air.thread_position_in_grid"}
"#;

#[test]
fn raygen_retains_the_intersector_and_remaps_grid_position() {
    let shader = garnetxlate::translate_raygen_prototype(INTERSECTOR).expect("ray-generation AIR");
    let asm = metal2vulkan::disassemble(&shader).expect("valid module structure");
    assert!(asm.contains("OpEntryPoint RayGenerationKHR"), "{asm}");
    assert!(asm.contains("BuiltIn LaunchIdKHR"), "{asm}");
    assert!(asm.contains("OpRayQueryInitializeKHR"), "{asm}");
    assert!(!asm.contains("LocalSize"), "{asm}");

    let path = std::env::temp_dir().join(format!("garnet-raygen-{}.spv", std::process::id()));
    std::fs::write(&path, &shader).unwrap();
    let validation = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.2"])
        .arg(&path)
        .output();
    std::fs::remove_file(path).unwrap();
    let validation = validation.expect("spirv-val");
    assert!(
        validation.status.success(),
        "{}",
        String::from_utf8_lossy(&validation.stderr)
    );
    if let Some(output) = std::env::var_os("GARNET_RT_RAYGEN_FIXTURE") {
        std::fs::write(output, shader).unwrap();
    }
}

#[test]
fn raygen_refuses_threadgroup_position_and_explicit_queries() {
    let local = INTERSECTOR.replace(
        "air.thread_position_in_grid",
        "air.thread_position_in_threadgroup",
    );
    assert!(garnetxlate::translate_raygen_prototype(&local).is_err());
    let query = INTERSECTOR.replace("air.intersect.", "air.reset_intersection_query.");
    assert!(garnetxlate::translate_raygen_prototype(&query).is_err());
}

#[test]
fn triangle_pipeline_lowers_the_intersector_to_native_trace() {
    let air = INTERSECTOR.replace("  %hit =", "  %parity = and i32 %index, 1\n  %even = icmp eq i32 %parity, 0\n  %mask = select i1 %even, i32 255, i32 0\n  %hit =")
        .replace("%as, i32 255,", "%as, i32 %mask,");
    let shader =
        garnetxlate::translate_triangle_trace(&air).expect("eligible triangle intersector");
    let (compute, metadata) = garnetxlate::translate_text(&air, [32, 1, 1]).unwrap();
    let metadata: serde_json::Value = serde_json::from_slice(&metadata).unwrap();
    assert_eq!(metadata["triangle_trace_eligible"], true);
    unsafe {
        assert_eq!(
            garnetxlate::garnetx_triangle_trace_eligible(air.as_ptr(), air.len()),
            1
        );
        let disallowed = air.replace("@air.intersect.", "@air.reset_intersection_query.");
        assert_eq!(
            garnetxlate::garnetx_triangle_trace_eligible(disallowed.as_ptr(), disallowed.len()),
            0
        );
    }
    let mut output = std::ptr::null_mut();
    let mut output_len = 0;
    let runtime_shader = unsafe {
        assert_eq!(
            garnetxlate::garnetx_lower_triangle_trace(
                compute.as_ptr(),
                compute.len(),
                &mut output,
                &mut output_len
            ),
            0
        );
        let binary = std::slice::from_raw_parts(output, output_len).to_vec();
        garnetxlate::garnetx_free(output, output_len);
        binary
    };
    let asm = metal2vulkan::disassemble(&shader).expect("valid trace module structure");
    assert!(asm.contains("OpTraceRayKHR"), "{asm}");
    assert!(!asm.contains("OpRayQuery"), "{asm}");
    let path =
        std::env::temp_dir().join(format!("garnet-triangle-trace-{}.spv", std::process::id()));
    std::fs::write(&path, &shader).unwrap();
    let validation = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.2"])
        .arg(&path)
        .output();
    let validation = validation.expect("spirv-val");
    assert!(
        validation.status.success(),
        "{}",
        String::from_utf8_lossy(&validation.stderr)
    );
    std::fs::write(&path, &runtime_shader).unwrap();
    let validation = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.2"])
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(
        validation.status.success(),
        "{}",
        String::from_utf8_lossy(&validation.stderr)
    );
    if let Some(output) = std::env::var_os("GARNET_RT_TRACE_FIXTURE") {
        std::fs::write(output, runtime_shader).unwrap();
    }
}
