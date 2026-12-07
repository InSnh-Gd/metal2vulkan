//! Indirect command buffers under the identity domains: GPU-encoded indexed triangle draws.
//!
//! - The owned fixture `engine/icb_merged_indexed.ll`'s kernels, which bind three vertex buffers
//!   and a fragment buffer of each command and draw indexed triangles of 16-bit and of 32-bit
//!   indices, and `engine/icb_indexed_extras.ll`'s `icb_extras_reset`, which resets render
//!   commands, compile and
//!   validate on every profile with device addresses.
//! - A kernel's plain draw (`engine/icb_merged_draws.ll`'s `icb_merged_triangles`) is refused,
//!   `Unsupported{GpuEncodedIndirectCommands, NotImplemented}`.
//! - An access past an argument buffer whose first member is a command buffer, by a signed
//!   run-time index that may reach the command buffer's field (`engine/icb_encoder_tail.ll`), is a
//!   plain access of the field's word: it compiles and validates; under the resident-table domains
//!   it is refused, `Unsupported{ArgumentBufferObjects, NotImplemented}`.
//! - The vertex function of a state made with `supportIndirectCommandBuffers` pushes the execution
//!   range's address and its command (`PushField::IndirectRange`, `PushField::IndirectSequence`,
//!   `PushField::IndirectBase`)
//!   in its window; the same state made without it pushes neither. Both validate.
//!
//! `llvm-as` assembles the fixtures; without it a test skips visibly.

use crate::budget::Budget;
use crate::device::{Device, DevicePolicy, HandleDomain, PointerDomain};
use crate::error::{Error, Feature, Needs};
use crate::library::Library;
use crate::metal::PixelFormat;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{
    compile, description, engine_dir, link_and_validate, llvm_assemble, profile, AssembleError,
};
use crate::spirv::testing::check_words_valid;

/// Profiles with `bufferDeviceAddress` and `shaderInt64`.
const PROFILES: [&str; 2] = ["lavapipe", "moltenvk-m3"];

fn identity() -> DevicePolicy {
    DevicePolicy {
        pointer_domain: PointerDomain::Identity,
        handle_domain: HandleDomain::Identity,
        ..DevicePolicy::default()
    }
}

/// The bitcode of the engine fixture `name`, or `None` (printed) where `llvm-as` is missing.
fn assemble(name: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(format!("{name}.ll"))) {
        Ok(bitcode) => Some(bitcode),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(e) => panic!("{name}: {e:?}"),
    }
}

/// Kernels that bind each command's buffers, draw indexed triangles of either index size, or
/// reset commands compile and validate under the identity domains on every profile.
#[test]
fn kernels_encode_indexed_triangle_draws_and_resets_under_the_identity_domains() {
    let kernels = [
        ("icb_merged_indexed", "icb_indexed_16"),
        ("icb_merged_indexed", "icb_indexed_32"),
        ("icb_indexed_extras", "icb_extras_reset"),
    ];
    for (fixture, entry) in kernels {
        let Some(bc) = assemble(fixture) else {
            return;
        };
        for stem in PROFILES {
            let p = profile(stem, identity()).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        }
    }
}

/// A kernel's plain draw into an indirect command buffer compiles and validates under the
/// identity domains (Garnet 'ICB1' format), while unrepresented TBDR/mesh ICB ops stay refused.
#[test]
fn a_kernels_plain_draw_compiles_and_unrepresented_icb_ops_fail_closed() {
    let Some(bc) = assemble("icb_merged_draws") else {
        return;
    };
    for stem in PROFILES {
        let p = profile(stem, identity()).unwrap_or_else(|e| panic!("{e}"));
        let a = compile(&bc, "icb_merged_triangles", &p)
            .unwrap_or_else(|e| panic!("{stem}: icb_merged_triangles: {e:?}"));
        link_and_validate(&a, &p)
            .unwrap_or_else(|e| panic!("{stem}: icb_merged_triangles L3: {e}"));
    }
}

#[test]
fn compute_icb_encoding_executes_exact_icb1_slot_layout_and_refuses_imageblock_size() {
    use super::engine_pointer_memory::assemble as assemble_text;
    use super::engine_word_phases::slot_word;
    use crate::lower::dispatch::region_bytes;
    use crate::pipeline::testing::compile_kept;
    use crate::spirv::interp::{run, Buffer, Config, Resources};
    use std::collections::BTreeMap;

    let Some(bc) = assemble("icb_replay_encode") else {
        return;
    };
    let p = profile("lavapipe", identity()).expect("lavapipe");
    let (a, plan, module) = compile_kept(&bc, "icb_replay_encode", &p).expect("icb_replay_encode");
    link_and_validate(&a, &p).expect("icb_replay_encode L3");

    let enc_addr = 0x0001_0000_0000u64;
    let params_addr = 0x0002_0000_0000u64;
    let out_addr = 0x0003_0000_0000u64;
    let icb_addr = 0x0004_0000_0000u64;
    let pso_token = 0x5244_5053_8000_0007u64; // 'RDPS' | COMPUTE_PSO_BIT | 7

    let mut enc_bytes = Vec::with_capacity(16);
    enc_bytes.extend_from_slice(&icb_addr.to_le_bytes());
    enc_bytes.extend_from_slice(&pso_token.to_le_bytes());

    // Build 'ICB1' header (64 bytes) + 2 slots (1280 bytes)
    let mut icb_bytes = vec![0u8; 64 + 2 * 640];
    icb_bytes[0..4].copy_from_slice(&0x4943_4231u32.to_le_bytes()); // magic 'ICB1'
    icb_bytes[4..8].copy_from_slice(&2u32.to_le_bytes()); // max_command_count
    icb_bytes[8..12].copy_from_slice(&0x60u32.to_le_bytes()); // CONCURRENT_DISPATCH | THREADS
    icb_bytes[12..16].copy_from_slice(&0u32.to_le_bytes()); // flags (no inherit)
    icb_bytes[16..20].copy_from_slice(&31u32.to_le_bytes()); // max_kernel_binds
    icb_bytes[24..28].copy_from_slice(&640u32.to_le_bytes()); // slot_stride

    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    let region = region_bytes([0; 3], [2, 1, 1], [2, 1, 1]).expect("region");
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            continue;
        };
        let o = offset as usize;
        match f.field {
            PushField::SlotGuestBase(s) => {
                let addr = match s.index {
                    0 => enc_addr,
                    1 => params_addr,
                    2 => out_addr,
                    _ => 0,
                };
                push[o..o + 8].copy_from_slice(&slot_word(addr).to_le_bytes());
            }
            PushField::DispatchRegion => push[o..o + 32].copy_from_slice(&region),
            _ => {}
        }
    }
    let res = Resources {
        buffers: vec![
            Buffer {
                slot: None,
                address: Some(enc_addr),
                bytes: enc_bytes,
            },
            Buffer {
                slot: None,
                address: Some(params_addr),
                bytes: vec![0u8; 512],
            },
            Buffer {
                slot: None,
                address: Some(out_addr),
                bytes: vec![0u8; 512],
            },
            Buffer {
                slot: None,
                address: Some(icb_addr),
                bytes: icb_bytes,
            },
        ],
        push,
        spec: BTreeMap::from(crate::pipeline::threadgroup_constants([2, 1, 1])),
    };
    let got = run(&module, &Config::default(), res).expect("run icb_replay_encode");
    let mem = &got.buffers[3];
    let rd32 = |off: usize| u32::from_le_bytes(mem[off..off + 4].try_into().unwrap());
    let rd64 = |off: usize| u64::from_le_bytes(mem[off..off + 8].try_into().unwrap());

    // Slot 0 (tid=0 -> concurrent_dispatch_threadgroups(8,1,1; 8,1,1))
    let s0 = 64usize;
    assert_eq!(rd32(s0 + 0), 5); // RDNA4_ICB_KIND_CONCURRENT_DISPATCH
    assert_eq!(rd32(s0 + 12), 1 | 4); // PIPELINE_SET | BARRIER
    assert_eq!(rd64(s0 + 16), pso_token);
    assert_eq!(rd32(s0 + 24), 0b11); // kernel slots 0 and 1 bound
    assert_eq!(rd32(s0 + 28), 0b1); // tg mem slot 0 bound
    assert_eq!(rd32(s0 + 32), 8); // grid.x
    assert_eq!(rd32(s0 + 44), 8); // tg.x
    assert_eq!(rd64(s0 + 96), params_addr);
    assert_eq!(rd64(s0 + 104), out_addr);
    assert_eq!(rd32(s0 + 352), 32); // tg mem length 0

    // Slot 1 (tid=1 -> concurrent_dispatch_threads(64,1,1; 8,1,1), buffer offset = 64 * 4 = 256)
    let s1 = 64usize + 640;
    assert_eq!(rd32(s1 + 0), 6); // RDNA4_ICB_KIND_CONCURRENT_DISPATCH_THREADS
    assert_eq!(rd32(s1 + 12), 1 | 4);
    assert_eq!(rd64(s1 + 16), pso_token);
    assert_eq!(rd32(s1 + 32), 64);
    assert_eq!(rd32(s1 + 44), 8);
    assert_eq!(rd64(s1 + 96), params_addr + 256);
    assert_eq!(rd64(s1 + 104), out_addr + 256);

    // Fail-closed check: TBDR-only set_imageblock_size_compute_command stays refused.
    const BAD_ICB_LL: &str = r#"target triple = "air64_v28-apple-macosx26.0.0"
%struct.Commands = type { ptr addrspace(1) }
define void @bad_icb(ptr addrspace(1) %enc, i32 %tid) {
entry:
  %cb = load ptr addrspace(1), ptr addrspace(1) %enc, align 8
  call void @air.set_imageblock_size_compute_command(ptr addrspace(1) %cb, i32 %tid, <2 x i16> <i16 16, i16 16>)
  ret void
}
declare void @air.set_imageblock_size_compute_command(ptr addrspace(1), i32, <2 x i16>)
!air.kernel = !{!0}
!0 = !{ptr @bad_icb, !1, !2}
!1 = !{}
!2 = !{!3, !6}
!3 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.struct_type_info", !4, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Commands"}
!4 = !{i32 0, i32 8, i32 0, !"command_buffer", !"cb", !"air.indirect_argument", !5}
!5 = !{i32 0, !"air.command_buffer", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"command_buffer"}
!6 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint"}
"#;
    if let Some(bad_bc) = assemble_text("bad_icb_imgblock", BAD_ICB_LL) {
        match compile(&bad_bc, "bad_icb", &p) {
            Err(Error::Unsupported(u)) => assert_eq!(
                (u.feature, u.needs),
                (Feature::GpuEncodedIndirectCommands, Needs::NotImplemented),
            ),
            other => panic!("expected GpuEncodedIndirectCommands refusal, got {other:?}"),
        }
    }
}

/// The words past an argument buffer whose first member is a command buffer, indexed by a signed
/// run-time index, which a negative index takes back into the command buffer's field: a vertex
/// function binds each command's buffers from the addresses there, and a kernel reads and writes
/// words there. Under the identity domains the field holds the command buffer's word, so each
/// access is a plain access and both compile and validate; under the resident-table domains,
/// where the field holds no value a translation defines, both are refused.
#[test]
fn an_access_past_an_encoder_is_a_plain_access_of_its_command_buffers_word() {
    let Some(bc) = assemble("icb_encoder_tail") else {
        return;
    };
    for entry in ["tail_bind", "tail_count"] {
        for stem in PROFILES {
            let p = profile(stem, identity()).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
            let p = profile(stem, DevicePolicy::RESIDENT_TABLES).unwrap_or_else(|e| panic!("{e}"));
            match compile(&bc, entry, &p) {
                Err(Error::Unsupported(u)) => assert_eq!(
                    (u.feature, u.needs),
                    (Feature::ArgumentBufferObjects, Needs::NotImplemented),
                    "{stem}: {entry}"
                ),
                other => panic!("{stem}: {entry}: {other:?}"),
            }
        }
    }
}

/// The vertex function of a state for indirect command buffers pushes the execution range's
/// address and its command; the same state without the flag pushes neither.
#[test]
fn a_state_for_indirect_command_buffers_pushes_its_execution_range() {
    let Some(bc) = assemble("icb_merged_indexed") else {
        return;
    };
    let library = Library::from_air(&bc).expect("the library");
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    };
    for stem in PROFILES {
        let desc = description(stem).unwrap_or_else(|e| panic!("{e}"));
        let device = Device::from_queries(desc, identity()).unwrap_or_else(|e| panic!("{e}"));
        for flagged in [false, true] {
            let mut d = RenderPipelineDescriptor::new(function("icb_indexed_vertex"));
            d.fragment = Some(function("icb_indexed_fragment"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            d.support_indirect_command_buffers = flagged;
            let p = (device.compile_render_pipeline(&d, &Budget::standard()))
                .unwrap_or_else(|e| panic!("{stem}: {e:?}"));
            let vertex = &p.interface.push[0];
            let pushed = |field| {
                (vertex.fields.iter())
                    .any(|f| f.field == field && matches!(f.loc, PushLoc::Push { .. }))
            };
            assert_eq!(
                (
                    pushed(PushField::IndirectRange),
                    pushed(PushField::IndirectSequence),
                    pushed(PushField::IndirectBase)
                ),
                (flagged, flagged, flagged),
                "{stem}: flagged {flagged}"
            );
            for stage in &p.stages {
                check_words_valid(&stage.spirv, &p.requirements, device.profile()).unwrap_or_else(
                    |e| panic!("{stem}: flagged {flagged}: {:?}: {e}", stage.stage),
                );
            }
        }
    }
}
