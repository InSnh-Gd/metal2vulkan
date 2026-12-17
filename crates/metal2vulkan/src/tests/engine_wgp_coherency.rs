//! RDNA 4 WGP L0 coherency via selective Vulkan memory model promotion.
//!
//! A `Workgroup`-scope (or wider) `OpControlBarrier` or `OpMemoryBarrier` naming `mem_device`
//! (`UniformMemory`) or `mem_texture` (`ImageMemory`) upgrades the module to `OpMemoryModel ...
//! Vulkan` whenever the target profile enables `vulkanMemoryModel` and
//! `vulkanMemoryModelDeviceScope`, so barriers carry `MakeAvailable | MakeVisible` and shared
//! accesses carry `NonPrivatePointer` / `NonPrivateTexel` (covering `StorageBuffer`,
//! `PhysicalStorageBuffer`, `Workgroup`, and `StorageImage`).
//!
//! Barrier-free compute shaders, pure `mem_threadgroup` (LDS-only) shaders, and pure execution
//! (`mem_none`) barriers stay on `GLSL450` with zero per-access coherency overhead.

use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::device::profile::DeviceProfile;
use crate::device::VkFeature;
use crate::lower::select::LowerInputs;
use crate::lower::sync::barrier::BarrierModel;
use crate::pipeline::sym::{SlotClass, SlotRef, Stage};
use crate::pipeline::testing::{
    compile, compile_with, link_and_validate, llvm_assemble, profile, profile_without,
    typed_module, AssembleError,
};
use crate::spirv_binary::{parse_bytes, Operand};
use crate::spv::{MemoryModel, Op, StorageClass};

const DATALAYOUT: &str = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32";

/// SPIR-V memory semantics bits.
const SEM_UNIFORM: u32 = 0x40;
const SEM_WORKGROUP: u32 = 0x100;
const SEM_IMAGE: u32 = 0x800;
const SEM_MAKE_AVAILABLE: u32 = 0x2000;
const SEM_MAKE_VISIBLE: u32 = 0x4000;
const SEM_MADE: u32 = SEM_MAKE_AVAILABLE | SEM_MAKE_VISIBLE;

/// SPIR-V memory operand bits (`OpLoad` / `OpStore`).
const MEM_MAKE_AVAILABLE_VISIBLE: u32 = 0x8 | 0x10;
const MEM_NON_PRIVATE_POINTER: u32 = 0x20;

/// SPIR-V image operand bits (`OpImageRead` / `OpImageWrite`).
const IMG_MAKE_TEXEL_AVAILABLE_VISIBLE: u32 = 0x100 | 0x200;
const IMG_NON_PRIVATE_TEXEL: u32 = 0x400;

/// SPIR-V `OpDecorate` `Coherent` decoration literal.
const DECORATION_COHERENT: u32 = 23;

fn assemble(name: &str, body: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let text = format!(
        "target datalayout = \"{DATALAYOUT}\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n{body}"
    );
    let dir = std::env::temp_dir().join(format!(
        "m2v-wgp-coh-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, &text).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED {name}: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
    }
}

fn validate_spirv_env(words: &[u32], env: &str, label: &str) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut child = Command::new("spirv-val")
        .args(["--target-env", env, "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spirv-val must be installed");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(&bytes)
        .expect("write spirv");
    let out = child.wait_with_output().expect("wait spirv-val");
    assert!(
        out.status.success(),
        "spirv-val --target-env {env} failed for {label}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

struct ModuleSummary {
    addressing_model: u32,
    memory_model: u32,
    control_barriers: Vec<(u32, u32, u32)>,
    memory_barriers: Vec<(u32, u32)>,
    /// `(opcode, storage_class, memory_access_mask)` for every shared load/store.
    shared_accesses: Vec<(Op, u32, u32)>,
    /// `(opcode, image_operands_mask)` for every `OpImageRead` / `OpImageWrite`.
    image_accesses: Vec<(Op, u32)>,
    coherent_decorations: usize,
}

fn inspect_module(words: &[u32]) -> ModuleSummary {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).expect("parse SPIR-V");
    let mut constants: BTreeMap<u32, u32> = BTreeMap::new();
    let mut ptr_classes: BTreeMap<u32, u32> = BTreeMap::new();
    let mut val_types: BTreeMap<u32, u32> = BTreeMap::new();
    let mut addressing_model = 0;
    let mut memory_model = 0;
    let mut coherent_decorations = 0;

    for i in &module.instructions {
        match (i.opcode, i.result_id, i.operands.as_slice()) {
            (Op::Constant, Some(id), [Operand::Word(v)]) => {
                constants.insert(id, *v);
            }
            (Op::TypePointer, Some(id), [Operand::Word(class), ..]) => {
                ptr_classes.insert(id, *class);
            }
            (Op::MemoryModel, None, [Operand::Word(addr), Operand::Word(mm)]) => {
                addressing_model = *addr;
                memory_model = *mm;
            }
            (Op::Decorate, None, [_, Operand::Word(dec), ..]) if *dec == DECORATION_COHERENT => {
                coherent_decorations += 1;
            }
            _ => {}
        }
        if let (Some(ty), Some(id)) = (i.result_type, i.result_id) {
            val_types.insert(id, ty);
        }
    }

    let shared_classes = [
        StorageClass::StorageBuffer as u32,
        StorageClass::PhysicalStorageBuffer as u32,
        StorageClass::Workgroup as u32,
    ];
    let mut control_barriers = Vec::new();
    let mut memory_barriers = Vec::new();
    let mut shared_accesses = Vec::new();
    let mut image_accesses = Vec::new();

    for i in &module.instructions {
        match (i.opcode, i.operands.as_slice()) {
            (
                Op::ControlBarrier,
                [Operand::IdScope(exec), Operand::IdScope(mem), Operand::IdMemorySemantics(sem)],
            ) => {
                control_barriers.push((constants[exec], constants[mem], constants[sem]));
            }
            (Op::MemoryBarrier, [Operand::IdScope(mem), Operand::IdMemorySemantics(sem)]) => {
                memory_barriers.push((constants[mem], constants[sem]));
            }
            (Op::Load | Op::Store, [Operand::IdRef(ptr), rest @ ..]) => {
                let class = ptr_classes[&val_types[ptr]];
                if !shared_classes.contains(&class) {
                    continue;
                }
                let rest = if i.opcode == Op::Store {
                    &rest[1..]
                } else {
                    rest
                };
                let mask = match rest.first() {
                    Some(Operand::Word(m)) => *m,
                    _ => 0,
                };
                shared_accesses.push((i.opcode, class, mask));
            }
            (Op::ImageRead, [_, _, rest @ ..]) => {
                let mask = match rest.first() {
                    Some(Operand::Word(m)) => *m,
                    _ => 0,
                };
                image_accesses.push((Op::ImageRead, mask));
            }
            (Op::ImageWrite, [_, _, _, rest @ ..]) => {
                let mask = match rest.first() {
                    Some(Operand::Word(m)) => *m,
                    _ => 0,
                };
                image_accesses.push((Op::ImageWrite, mask));
            }
            _ => {}
        }
    }

    ModuleSummary {
        addressing_model,
        memory_model,
        control_barriers,
        memory_barriers,
        shared_accesses,
        image_accesses,
        coherent_decorations,
    }
}

fn compile_checked(
    bc: &[u8],
    entry: &str,
    p: &DeviceProfile,
    inputs: &LowerInputs,
    label: &str,
) -> (Vec<u32>, ModuleSummary) {
    let a = compile_with(bc, entry, p, inputs).unwrap_or_else(|e| panic!("{label}: {e}"));
    let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{label} validate: {e}"));
    validate_spirv_env(&words, "vulkan1.3", label);
    validate_spirv_env(&words, "vulkan1.4", label);
    let summary = inspect_module(&words);
    (words, summary)
}

fn kernel_buffer_slot(index: u32) -> SlotRef {
    SlotRef {
        stage: Stage::Kernel,
        class: SlotClass::Buffer,
        index,
    }
}

fn without_robust_images(stem: &str) -> DeviceProfile {
    profile_without(
        stem,
        &[VkFeature::RobustImageAccess, VkFeature::RobustImageAccess2],
    )
    .expect("profile without image robustness")
}

/// Compute kernel with `threadgroup_barrier(mem_flags::mem_device)` reading and writing a device
/// buffer across neighbouring threads.
const DEVICE_BARRIER_KERNEL: &str = r#"define void @k_device_barrier(ptr addrspace(1) %buf, i32 %tid) {
  %p = getelementptr inbounds float, ptr addrspace(1) %buf, i32 %tid
  %v = sitofp i32 %tid to float
  store float %v, ptr addrspace(1) %p, align 4
  call void @air.wg.barrier(i32 1, i32 1)
  %other = xor i32 %tid, 1
  %q = getelementptr inbounds float, ptr addrspace(1) %buf, i32 %other
  %r = load float, ptr addrspace(1) %q, align 4
  %out_idx = add i32 %tid, 256
  %o = getelementptr inbounds float, ptr addrspace(1) %buf, i32 %out_idx
  store float %r, ptr addrspace(1) %o, align 4
  ret void
}
declare void @air.wg.barrier(i32, i32)
!air.kernel = !{!0}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @k_device_barrier, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"buf"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// Compute kernel with `threadgroup_barrier(mem_flags::mem_texture)` synchronizing writes and
/// reads on a `read_write` storage texture.
const TEXTURE_BARRIER_KERNEL: &str = r#"define void @k_texture_barrier(ptr addrspace(1) %tex, i32 %tid) {
  %c0 = insertelement <2 x i32> zeroinitializer, i32 %tid, i64 0
  %f = sitofp i32 %tid to float
  %w = insertelement <4 x float> zeroinitializer, float %f, i64 0
  call void @air.write_texture_2d.v4f32(ptr addrspace(1) %tex, <2 x i32> %c0, <4 x float> %w, i32 0, i32 3)
  call void @air.wg.barrier(i32 4, i32 1)
  %other = xor i32 %tid, 1
  %c1 = insertelement <2 x i32> zeroinitializer, i32 %other, i64 0
  %smp = call ptr addrspace(2) @air.get_read_sampler()
  %t = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %smp, <2 x i32> %c1, <2 x i32> zeroinitializer, i32 0, i32 3)
  %v = extractvalue { <4 x float>, i8 } %t, 0
  %c2 = insertelement <2 x i32> <i32 0, i32 1>, i32 %tid, i64 0
  call void @air.write_texture_2d.v4f32(ptr addrspace(1) %tex, <2 x i32> %c2, <4 x float> %v, i32 0, i32 3)
  ret void
}
declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)
declare void @air.wg.barrier(i32, i32)
!air.kernel = !{!0}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @k_texture_barrier, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<float, read_write>", !"air.arg_name", !"tex"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// Barrier-free compute kernel reading/writing a device buffer and a non-volatile storage texture.
const BARRIER_FREE_KERNEL: &str = r#"define void @k_no_barrier(ptr addrspace(1) %buf, ptr addrspace(1) %tex, i32 %tid) {
  %p = getelementptr inbounds float, ptr addrspace(1) %buf, i32 %tid
  %x = load float, ptr addrspace(1) %p, align 4
  %y = fadd float %x, 1.0
  store float %y, ptr addrspace(1) %p, align 4
  %c = insertelement <2 x i32> zeroinitializer, i32 %tid, i64 0
  %w = insertelement <4 x float> zeroinitializer, float %y, i64 0
  call void @air.write_texture_2d.v4f32(ptr addrspace(1) %tex, <2 x i32> %c, <4 x float> %w, i32 0, i32 3)
  ret void
}
declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)
!air.kernel = !{!0}
!air.version = !{!6}
!air.language_version = !{!7}
!0 = !{ptr @k_no_barrier, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"buf"}
!4 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"tex"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!6 = !{i32 2, i32 8, i32 0}
!7 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// LDS-only (`mem_threadgroup`) compute kernel.
const LDS_ONLY_BARRIER_KERNEL: &str = r#"@lds = internal addrspace(3) global [64 x float] undef, align 4
define void @k_lds_barrier(ptr addrspace(1) %buf, i32 %tid, i32 %lid) {
  %p = getelementptr inbounds float, ptr addrspace(1) %buf, i32 %tid
  %x = load float, ptr addrspace(1) %p, align 4
  %s0 = and i32 %lid, 63
  %e0 = getelementptr inbounds [64 x float], ptr addrspace(3) @lds, i32 0, i32 %s0
  store float %x, ptr addrspace(3) %e0, align 4
  call void @air.wg.barrier(i32 2, i32 1)
  %next = add i32 %lid, 1
  %s1 = and i32 %next, 63
  %e1 = getelementptr inbounds [64 x float], ptr addrspace(3) @lds, i32 0, i32 %s1
  %y = load float, ptr addrspace(3) %e1, align 4
  store float %y, ptr addrspace(1) %p, align 4
  ret void
}
declare void @air.wg.barrier(i32, i32)
!air.kernel = !{!0}
!air.version = !{!6}
!air.language_version = !{!7}
!0 = !{ptr @k_lds_barrier, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"buf"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!5 = !{i32 2, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lid"}
!6 = !{i32 2, i32 8, i32 0}
!7 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// Pure execution (`mem_none`) barrier kernel.
const EXEC_ONLY_BARRIER_KERNEL: &str = r#"define void @k_exec_barrier(ptr addrspace(1) %buf, i32 %tid) {
  %p = getelementptr inbounds float, ptr addrspace(1) %buf, i32 %tid
  %x = load float, ptr addrspace(1) %p, align 4
  call void @air.wg.barrier(i32 0, i32 1)
  %y = fadd float %x, 2.0
  store float %y, ptr addrspace(1) %p, align 4
  ret void
}
declare void @air.wg.barrier(i32, i32)
!air.kernel = !{!0}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @k_exec_barrier, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"buf"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// Subgroup-scope `simdgroup_barrier(mem_device, thread_scope_simdgroup)` kernel.
const SUBGROUP_DEVICE_BARRIER_KERNEL: &str = r#"define void @k_sg_device_barrier(ptr addrspace(1) %buf, i32 %tid) {
  %p = getelementptr inbounds float, ptr addrspace(1) %buf, i32 %tid
  %v = sitofp i32 %tid to float
  store float %v, ptr addrspace(1) %p, align 4
  call void @air.simdgroup.barrier(i32 1, i32 4)
  %q = getelementptr inbounds float, ptr addrspace(1) %buf, i32 %tid
  %r = load float, ptr addrspace(1) %q, align 4
  %out_idx = add i32 %tid, 256
  %o = getelementptr inbounds float, ptr addrspace(1) %buf, i32 %out_idx
  store float %r, ptr addrspace(1) %o, align 4
  ret void
}
declare void @air.simdgroup.barrier(i32, i32)
!air.kernel = !{!0}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @k_sg_device_barrier, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"buf"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// Combined compute kernel exercising StorageBuffer, BDA PhysicalStorageBuffer, StorageImage,
/// Workgroup LDS, device atomics, `air.atomic.fence` (workgroup + device seq_cst), `tex.fence()`,
/// and `air.wg.barrier(mem_device | mem_texture | mem_threadgroup)` together.
const COMBINED_SYNC_KERNEL: &str = r#"@lds = internal addrspace(3) global [64 x i32] undef, align 4
define void @k_combined_sync(ptr addrspace(1) %sb, ptr addrspace(1) %bda, ptr addrspace(1) %tex, i32 %tid, i32 %lid) {
  %p0 = getelementptr inbounds i32, ptr addrspace(1) %sb, i32 %tid
  store i32 %tid, ptr addrspace(1) %p0, align 4
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %bda, i32 %tid
  %old = atomicrmw add ptr addrspace(1) %p1, i32 1 monotonic, align 4
  %s0 = and i32 %lid, 63
  %e0 = getelementptr inbounds [64 x i32], ptr addrspace(3) @lds, i32 0, i32 %s0
  store i32 %old, ptr addrspace(3) %e0, align 4
  %c0 = insertelement <2 x i32> zeroinitializer, i32 %tid, i64 0
  %f = sitofp i32 %old to float
  %w = insertelement <4 x float> zeroinitializer, float %f, i64 0
  call void @air.write_texture_2d.v4f32(ptr addrspace(1) %tex, <2 x i32> %c0, <4 x float> %w, i32 0, i32 3)
  call void @air.fence_texture_2d(ptr addrspace(1) %tex)
  call void @air.atomic.fence(i32 5, i32 4, i32 1)
  call void @air.wg.barrier(i32 7, i32 1)
  call void @air.atomic.fence(i32 1, i32 5, i32 2)
  %other = xor i32 %tid, 1
  %q0 = getelementptr inbounds i32, ptr addrspace(1) %sb, i32 %other
  %v0 = load i32, ptr addrspace(1) %q0, align 4
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %bda, i32 %other
  %v1 = load i32, ptr addrspace(1) %q1, align 4
  %s1 = and i32 %other, 63
  %e1 = getelementptr inbounds [64 x i32], ptr addrspace(3) @lds, i32 0, i32 %s1
  %v2 = load i32, ptr addrspace(3) %e1, align 4
  %smp = call ptr addrspace(2) @air.get_read_sampler()
  %c1 = insertelement <2 x i32> zeroinitializer, i32 %other, i64 0
  %t = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %tex, ptr addrspace(2) %smp, <2 x i32> %c1, <2 x i32> zeroinitializer, i32 0, i32 3)
  %tv = extractvalue { <4 x float>, i8 } %t, 0
  %tf = extractelement <4 x float> %tv, i64 0
  %ti = fptosi float %tf to i32
  %sum0 = add i32 %v0, %v1
  %sum1 = add i32 %sum0, %v2
  %sum2 = add i32 %sum1, %ti
  %out_idx = add i32 %tid, 256
  %o = getelementptr inbounds i32, ptr addrspace(1) %sb, i32 %out_idx
  store i32 %sum2, ptr addrspace(1) %o, align 4
  ret void
}
declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)
declare void @air.fence_texture_2d(ptr addrspace(1))
declare void @air.atomic.fence(i32, i32, i32)
declare void @air.wg.barrier(i32, i32)
!air.kernel = !{!0}
!air.version = !{!8}
!air.language_version = !{!9}
!0 = !{ptr @k_combined_sync, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"sb"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"int", !"air.arg_name", !"bda"}
!5 = !{i32 2, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<float, read_write>", !"air.arg_name", !"tex"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}
!7 = !{i32 4, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lid"}
!8 = !{i32 2, i32 8, i32 0}
!9 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// `threadgroup_barrier(mem_flags::mem_device)` upgrades to `OpMemoryModel ... Vulkan`,
/// `MakeAvailable | MakeVisible`, and `NonPrivatePointer` (without per-access `MakePointer*`)
/// on BOTH `StorageBuffer` bound views and BDA `PhysicalStorageBuffer` slots.
#[test]
fn mem_device_workgroup_barrier_upgrades_storage_buffer_and_bda_to_vulkan_model() {
    let Some(bc) = assemble("k_device_barrier", DEVICE_BARRIER_KERNEL) else {
        return;
    };
    let radv = profile("amd-780m-radv").expect("amd-780m-radv");

    // 1. StorageBuffer path (default bound view on RADV).
    let (_, sb) = compile_checked(
        &bc,
        "k_device_barrier",
        &radv,
        &LowerInputs::new(),
        "mem_device/StorageBuffer",
    );
    assert_eq!(sb.memory_model, MemoryModel::Vulkan as u32);
    assert_eq!(sb.coherent_decorations, 0);
    assert_eq!(sb.control_barriers.len(), 1);
    let (exec, mem, sem) = sb.control_barriers[0];
    assert_eq!((exec, mem), (2, 2), "Workgroup execution and memory scope");
    assert_ne!(sem & SEM_UNIFORM, 0, "UniformMemory expected: {sem:#x}");
    assert_eq!(sem & SEM_MADE, SEM_MADE, "MakeAvailable|MakeVisible: {sem:#x}");
    assert!(
        sb.shared_accesses
            .iter()
            .any(|(_, c, _)| *c == StorageClass::StorageBuffer as u32),
        "expected StorageBuffer accesses: {:?}",
        sb.shared_accesses
    );
    for (op, class, mask) in &sb.shared_accesses {
        assert_ne!(
            mask & MEM_NON_PRIVATE_POINTER,
            0,
            "{op:?} class={class} missing NonPrivatePointer: {mask:#x}"
        );
        assert_eq!(
            mask & MEM_MAKE_AVAILABLE_VISIBLE,
            0,
            "{op:?} class={class} should not emit per-access MakePointer*: {mask:#x}"
        );
    }

    // 2. BDA PhysicalStorageBuffer path (via `psb_slots` override on RADV, and native PSB on M3).
    let mut psb_inputs = LowerInputs::new();
    psb_inputs.psb_slots.insert(kernel_buffer_slot(0));
    let default_inputs = LowerInputs::new();
    for (label, p, inputs) in [
        ("mem_device/PSB-radv", &radv, &psb_inputs),
        (
            "mem_device/PSB-m3",
            &profile("moltenvk-m3").expect("moltenvk-m3"),
            &default_inputs,
        ),
    ] {
        let (_, bda) = compile_checked(&bc, "k_device_barrier", p, inputs, label);
        assert_eq!(bda.memory_model, MemoryModel::Vulkan as u32, "{label}");
        assert_eq!(bda.addressing_model, 5348, "{label}: PhysicalStorageBuffer64");
        assert_eq!(bda.coherent_decorations, 0, "{label}");
        assert_eq!(bda.control_barriers.len(), 1, "{label}");
        let (exec, mem, sem) = bda.control_barriers[0];
        assert_eq!((exec, mem), (2, 2), "{label}");
        assert_ne!(sem & SEM_UNIFORM, 0, "{label}: {sem:#x}");
        assert_eq!(sem & SEM_MADE, SEM_MADE, "{label}: {sem:#x}");
        assert!(
            bda.shared_accesses
                .iter()
                .any(|(_, c, _)| *c == StorageClass::PhysicalStorageBuffer as u32),
            "{label}: expected PhysicalStorageBuffer accesses: {:?}",
            bda.shared_accesses
        );
        for (op, class, mask) in &bda.shared_accesses {
            assert_ne!(
                mask & MEM_NON_PRIVATE_POINTER,
                0,
                "{label}: {op:?} class={class} missing NonPrivatePointer: {mask:#x}"
            );
            assert_eq!(
                mask & MEM_MAKE_AVAILABLE_VISIBLE,
                0,
                "{label}: {op:?} class={class} should not emit per-access MakePointer*: {mask:#x}"
            );
        }
    }

    // 3. Profiles lacking `vulkanMemoryModel` or `vulkanMemoryModelDeviceScope` gracefully stay GLSL450.
    let scope = VkFeature::VulkanMemoryModelDeviceScope;
    for (label, p) in [
        (
            "mem_device/no-device-scope",
            profile_without("amd-780m-radv", &[scope]).expect("profile"),
        ),
        (
            "mem_device/no-vmm",
            profile_without("amd-780m-radv", &[VkFeature::VulkanMemoryModel, scope])
                .expect("profile"),
        ),
    ] {
        let (_, fallback) = compile_checked(
            &bc,
            "k_device_barrier",
            &p,
            &LowerInputs::new(),
            label,
        );
        assert_eq!(fallback.memory_model, MemoryModel::GLSL450 as u32, "{label}");
        assert_eq!(fallback.control_barriers[0].2 & SEM_MADE, 0, "{label}");
        for (_, _, mask) in &fallback.shared_accesses {
            assert_eq!(mask & MEM_NON_PRIVATE_POINTER, 0, "{label}");
        }
    }
}

/// `threadgroup_barrier(mem_flags::mem_texture)` upgrades to `OpMemoryModel ... Vulkan`,
/// `MakeAvailable | MakeVisible`, and `NonPrivateTexel` (even when `robustImageAccess2` is off so
/// the storage image is not volatile).
#[test]
fn mem_texture_workgroup_barrier_upgrades_storage_image_to_vulkan_model() {
    let Some(bc) = assemble("k_texture_barrier", TEXTURE_BARRIER_KERNEL) else {
        return;
    };
    for (label, p) in [
        ("mem_texture/radv", profile("amd-780m-radv").expect("radv")),
        (
            "mem_texture/radv-no-robust-image",
            without_robust_images("amd-780m-radv"),
        ),
    ] {
        let (plan, _) = typed_module(&bc, "k_texture_barrier", &p).expect("plan");
        assert_eq!(plan.families.memory_model.model, BarrierModel::Vulkan, "{label}");
        let (_, s) = compile_checked(
            &bc,
            "k_texture_barrier",
            &p,
            &LowerInputs::new(),
            label,
        );
        assert_eq!(s.memory_model, MemoryModel::Vulkan as u32, "{label}");
        assert_eq!(s.coherent_decorations, 0, "{label}");
        assert_eq!(s.control_barriers.len(), 1, "{label}");
        let (exec, mem, sem) = s.control_barriers[0];
        assert_eq!((exec, mem), (2, 2), "{label}");
        assert_ne!(sem & SEM_IMAGE, 0, "{label}: ImageMemory expected: {sem:#x}");
        assert_eq!(sem & SEM_MADE, SEM_MADE, "{label}: MakeAvailable|MakeVisible: {sem:#x}");
        assert!(
            s.image_accesses.iter().any(|(op, _)| *op == Op::ImageRead)
                && s.image_accesses.iter().any(|(op, _)| *op == Op::ImageWrite),
            "{label}: expected ImageRead and ImageWrite: {:?}",
            s.image_accesses
        );
        for (op, mask) in &s.image_accesses {
            assert_ne!(
                mask & IMG_NON_PRIVATE_TEXEL,
                0,
                "{label}: {op:?} missing NonPrivateTexel: {mask:#x}"
            );
            assert_eq!(
                mask & IMG_MAKE_TEXEL_AVAILABLE_VISIBLE,
                0,
                "{label}: {op:?} should not emit per-access MakeTexel*: {mask:#x}"
            );
        }
    }
}

/// Barrier-free kernels, pure `mem_threadgroup` (LDS-only) kernels, pure execution (`mem_none`)
/// barriers, and `Direct`-tier subgroup-only barriers stay on `GLSL450` (zero regression).
#[test]
fn barrier_free_and_lds_only_kernels_stay_on_glsl450() {
    let radv = profile("amd-780m-radv").expect("amd-780m-radv");
    let mut radv_psb = LowerInputs::new();
    radv_psb.psb_slots.insert(kernel_buffer_slot(0));
    let default_inputs = LowerInputs::new();

    let Some(bc_none) = assemble("k_no_barrier", BARRIER_FREE_KERNEL) else {
        return;
    };
    for (label, inputs) in [
        ("barrier-free/StorageBuffer", &default_inputs),
        ("barrier-free/PSB", &radv_psb),
    ] {
        let (_, s) = compile_checked(&bc_none, "k_no_barrier", &radv, inputs, label);
        assert_eq!(s.memory_model, MemoryModel::GLSL450 as u32, "{label}");
        assert!(s.control_barriers.is_empty(), "{label}");
        for (_, _, mask) in &s.shared_accesses {
            assert_eq!(mask & MEM_NON_PRIVATE_POINTER, 0, "{label}");
        }
        for (_, mask) in &s.image_accesses {
            assert_eq!(mask & IMG_NON_PRIVATE_TEXEL, 0, "{label}");
        }
    }

    let bc_lds = assemble("k_lds_barrier", LDS_ONLY_BARRIER_KERNEL).expect("lds");
    let (_, lds) = compile_checked(
        &bc_lds,
        "k_lds_barrier",
        &radv,
        &default_inputs,
        "lds-only",
    );
    assert_eq!(lds.memory_model, MemoryModel::GLSL450 as u32);
    assert_eq!(lds.control_barriers.len(), 1);
    let (_, _, sem) = lds.control_barriers[0];
    assert_ne!(sem & SEM_WORKGROUP, 0, "WorkgroupMemory expected: {sem:#x}");
    assert_eq!(sem & SEM_MADE, 0, "LDS-only barrier stays GLSL450: {sem:#x}");
    for (_, _, mask) in &lds.shared_accesses {
        assert_eq!(mask & MEM_NON_PRIVATE_POINTER, 0);
    }

    let bc_exec = assemble("k_exec_barrier", EXEC_ONLY_BARRIER_KERNEL).expect("exec");
    let (_, exec) = compile_checked(
        &bc_exec,
        "k_exec_barrier",
        &radv,
        &default_inputs,
        "exec-only",
    );
    assert_eq!(exec.memory_model, MemoryModel::GLSL450 as u32);
    assert_eq!(exec.control_barriers.len(), 1);
    assert_eq!(exec.control_barriers[0].2, 0, "mem_none has None semantics");

    // Subgroup-only `simdgroup_barrier(mem_device, thread_scope_simdgroup)` stays GLSL450 on
    // `Direct` tier (same SIMD/L0), but upgrades to Vulkan when `emulated_simdgroups` promotes
    // `Subgroup` scope to `Workgroup` scope.
    let bc_sg = assemble("k_sg_device_barrier", SUBGROUP_DEVICE_BARRIER_KERNEL).expect("sg");
    let (_, sg_direct) = compile_checked(
        &bc_sg,
        "k_sg_device_barrier",
        &radv,
        &default_inputs,
        "sg-direct",
    );
    assert_eq!(sg_direct.memory_model, MemoryModel::GLSL450 as u32);
    assert_eq!(sg_direct.control_barriers[0].1, 3, "Subgroup memory scope");

    let mut emulated = LowerInputs::new();
    emulated.emulated_simdgroups = true;
    let (_, sg_emulated) = compile_checked(
        &bc_sg,
        "k_sg_device_barrier",
        &radv,
        &emulated,
        "sg-emulated",
    );
    assert_eq!(sg_emulated.memory_model, MemoryModel::Vulkan as u32);
    assert_eq!(sg_emulated.control_barriers[0].1, 2, "promoted to Workgroup");
    assert_eq!(sg_emulated.control_barriers[0].2 & SEM_MADE, SEM_MADE);
}

/// Combined StorageBuffer + BDA PhysicalStorageBuffer + StorageImage + Workgroup LDS + device
/// atomic + `air.atomic.fence` + `tex.fence()` + `air.wg.barrier` kernel lowers under Vulkan
/// memory model with zero `Coherent` decorations and passes `spirv-val` (vulkan1.3 & vulkan1.4).
#[test]
fn combined_buffer_bda_image_lds_atomic_and_fence_validates_under_vulkan_model() {
    let Some(bc) = assemble("k_combined_sync", COMBINED_SYNC_KERNEL) else {
        return;
    };
    let radv = profile("amd-780m-radv").expect("amd-780m-radv");
    let mut inputs = LowerInputs::new();
    inputs.psb_slots.insert(kernel_buffer_slot(1));
    let (_, s) = compile_checked(&bc, "k_combined_sync", &radv, &inputs, "combined-sync");
    assert_eq!(s.memory_model, MemoryModel::Vulkan as u32);
    assert_eq!(s.coherent_decorations, 0);
    assert_eq!(s.control_barriers.len(), 1);
    assert_eq!(s.control_barriers[0].2 & SEM_MADE, SEM_MADE);
    assert!(
        s.memory_barriers.len() >= 3,
        "expected tex.fence + wg atomic.fence + device seq_cst atomic.fence: {:?}",
        s.memory_barriers
    );
    for (scope, sem) in &s.memory_barriers {
        assert_eq!(
            sem & SEM_MADE,
            SEM_MADE,
            "OpMemoryBarrier(scope={scope}) missing MakeAvailable|MakeVisible: {sem:#x}"
        );
    }
    for class in [
        StorageClass::StorageBuffer as u32,
        StorageClass::PhysicalStorageBuffer as u32,
        StorageClass::Workgroup as u32,
    ] {
        assert!(
            s.shared_accesses.iter().any(|(_, c, _)| *c == class),
            "expected accesses for storage class {class}: {:?}",
            s.shared_accesses
        );
    }
    for (op, class, mask) in &s.shared_accesses {
        assert_ne!(
            mask & MEM_NON_PRIVATE_POINTER,
            0,
            "{op:?} class={class} missing NonPrivatePointer: {mask:#x}"
        );
    }
    assert!(s.image_accesses.len() >= 2);
    for (op, mask) in &s.image_accesses {
        assert_ne!(
            mask & IMG_NON_PRIVATE_TEXEL,
            0,
            "{op:?} missing NonPrivateTexel: {mask:#x}"
        );
    }
}

/// Smoke check for `compile()` default helper parity on `mem_device` barrier.
#[test]
fn default_compile_helper_matches_vulkan_upgrade() {
    let Some(bc) = assemble("k_device_barrier_default", DEVICE_BARRIER_KERNEL) else {
        return;
    };
    let p = profile("nvidia-rtx50-linux").expect("nvidia-rtx50-linux");
    let a = compile(&bc, "k_device_barrier", &p).expect("compile");
    let (_, words) = link_and_validate(&a, &p).expect("link_and_validate");
    validate_spirv_env(&words, "vulkan1.4", "default-compile-nvidia");
    let s = inspect_module(&words);
    assert_eq!(s.memory_model, MemoryModel::Vulkan as u32);
    assert_eq!(s.control_barriers[0].2 & SEM_MADE, SEM_MADE);
}
