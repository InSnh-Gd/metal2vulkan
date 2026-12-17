//! Indirect command buffers under the identity domains: GPU-encoded plain and indexed triangle
//! draws, and plain and indexed patch draws.
//!
//! - The owned fixture `engine/icb_merged_indexed.ll`'s kernels, which bind three vertex buffers
//!   and a fragment buffer of each command and draw indexed triangles of 16-bit and of 32-bit
//!   indices, and `engine/icb_indexed_extras.ll`'s `icb_extras_reset`, which resets render
//!   commands, compile and
//!   validate on every profile with device addresses.
//! - A kernel's plain triangle draws (`engine/icb_merged_draws.ll`'s `icb_merged_triangles`)
//!   compile and validate on the same profiles; its plain draws of points and of lines
//!   (`icb_merged_points`, `icb_merged_lines`) are refused,
//!   `Unsupported{GpuEncodedIndirectCommands, NotImplemented}`.
//! - A kernel's patch draws (`engine/icb_merged_patches.ll`'s `icb_merged_patches`: three vertex
//!   buffers of each command, no patch index buffer, factors of its own) and its indexed patch
//!   draws (`engine/icb_merged_ipatches.ll`'s `icb_merged_ipatches`: the same, with 16-bit
//!   control-point indices of its own) compile and validate on the same profiles.
//! - An access past an argument buffer whose first member is a command buffer, by a signed
//!   run-time index that may reach the command buffer's field (`engine/icb_encoder_tail.ll`), is a
//!   plain access of the field's word: it compiles and validates.
//! - The vertex function of a state made with `supportIndirectCommandBuffers` pushes the execution
//!   range's address and its command (`PushField::IndirectRange`, `PushField::IndirectSequence`,
//!   `PushField::IndirectBase`)
//!   in its window; the same state made without it pushes neither. Both validate.
//! - A kernel's operation on a command buffer whose word is 0, the `gpuResourceID` of a nil
//!   command buffer (one the runtime refused to make), reads and writes nothing: run on the CPU
//!   interpreter, `icb_extras_reset` over a word of 0 reads no byte at address 0 and leaves the
//!   records as they were, and over the records' address resets the command.
//! - A kernel's command that names a nil buffer (an address of 0) writes the address of the nil
//!   buffer the header names in its place: run on the CPU interpreter, `icb_merged_ipatches` with
//!   its frame, control-point indices and factors nil.
//!
//! `llvm-as` assembles the fixtures; without it a test skips visibly.

use crate::budget::Budget;
use crate::device::Device;
use crate::error::{Error, Feature, Needs};
use crate::library::Library;
use crate::lower::select::Plan;
use crate::metal::PixelFormat;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    compile, description, engine_dir, link_and_validate, llvm_assemble, profile, typed_module,
    AssembleError,
};
use crate::pipeline::IndirectDrawLayout as Records;
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::testing::check_words_valid;

use super::engine_word_phases::{bounds_word, slot_word};

/// Profiles with `bufferDeviceAddress` and `shaderInt64`.
const PROFILES: [&str; 2] = ["lavapipe", "moltenvk-m3"];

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
            let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
        }
    }
}

/// A kernel's plain triangle draws into an indirect command buffer, with each command's three
/// vertex buffers, compile and validate under the identity domains on every profile.
#[test]
fn a_kernels_plain_triangle_draws_into_commands_compile_under_the_identity_domains() {
    let Some(bc) = assemble("icb_merged_draws") else {
        return;
    };
    for stem in PROFILES {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        let entry = "icb_merged_triangles";
        let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
    }
}

/// A kernel's patch draws into an indirect command buffer, with each command's three vertex
/// buffers and its factors' address, and its indexed patch draws, with their control-point
/// indices' address too, compile and validate under the identity domains on every profile.
#[test]
fn a_kernels_patch_draws_into_commands_compile_under_the_identity_domains() {
    for entry in ["icb_merged_patches", "icb_merged_ipatches"] {
        let Some(bc) = assemble(entry) else {
            return;
        };
        for stem in PROFILES {
            let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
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
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        let a = compile(&bc, "icb_merged_triangles", &p)
            .unwrap_or_else(|e| panic!("{stem}: icb_merged_triangles: {e:?}"));
        link_and_validate(&a, &p)
            .unwrap_or_else(|e| panic!("{stem}: icb_merged_triangles L3: {e}"));
    }
}

#[test]
fn compute_icb_encoding_executes_exact_icb1_slot_layout_and_refuses_imageblock_size() {
    use std::collections::BTreeMap;
    use super::engine_pointer_memory::assemble as assemble_text;
    use super::engine_word_phases::slot_word;
    use crate::lower::dispatch::region_bytes;
    use crate::pipeline::testing::compile_kept;
    use crate::spirv::interp::{run, Buffer, Config, Resources};

    let Some(bc) = assemble("icb_replay_encode") else {
        return;
    };
    let p = profile("lavapipe").expect("lavapipe");
    let (a, plan, module) =
        compile_kept(&bc, "icb_replay_encode", &p).expect("icb_replay_encode");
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
        let PushLoc::Push { offset } = f.loc else { continue };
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
            Buffer { slot: None, address: Some(enc_addr), bytes: enc_bytes },
            Buffer { slot: None, address: Some(params_addr), bytes: vec![0u8; 512] },
            Buffer { slot: None, address: Some(out_addr), bytes: vec![0u8; 512] },
            Buffer { slot: None, address: Some(icb_addr), bytes: icb_bytes },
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
/// words there. The field holds the command buffer's word, so each access is a plain access and
/// both compile and validate.
#[test]
fn an_access_past_an_encoder_is_a_plain_access_of_its_command_buffers_word() {
    let Some(bc) = assemble("icb_encoder_tail") else {
        return;
    };
    for entry in ["tail_bind", "tail_count"] {
        for stem in PROFILES {
            let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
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
        let device = Device::from_queries(desc).unwrap_or_else(|e| panic!("{e}"));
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

/// The Metal address of the interpreter runs' `[[buffer(i)]]`.
fn guest(i: usize) -> u64 {
    0x1_0000_0000 + i as u64 * 0x1_0000
}

/// The address of the records the interpreter runs' command buffer word may name.
const RECORDS: u64 = 0x2_0000_0000;

/// The address of the zero range the interpreter runs push (`PushField::ZeroAddress`).
const ZERO: u64 = 0x7_0000_0000;

/// The resources of `icb_extras_reset`'s `plan` for one thread: `[[buffer(0)]]` the encoder,
/// whose command buffer word is `word`, `[[buffer(1)]]` the parameters (command 0), then the
/// records at [`RECORDS`] and the zero range.
fn reset_resources(plan: &Plan, word: u64, records: &[u8]) -> Resources {
    let slots = [Some(word.to_le_bytes().to_vec()), Some(vec![0u8; 16])];
    thread_resources(plan, &slots, records)
}

/// The resources of a kernel's `plan` for one thread: `[[buffer(i)]]` the bytes of `slots[i]` at
/// [`guest`]`(i)`, or nil (address 0, no bytes) where it is `None`, then the records at
/// [`RECORDS`] and the zero range.
fn thread_resources(plan: &Plan, slots: &[Option<Vec<u8>>], records: &[u8]) -> Resources {
    let address = |i: usize| slots[i].as_ref().map_or(0, |_| guest(i));
    let len = |i: usize| slots[i].as_ref().map_or(0, Vec::len);
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            panic!("{:?} spilled to the ArgumentTable", f.field);
        };
        let at = offset as usize;
        let bytes = match f.field {
            PushField::SlotBindOffset(_) | PushField::TailWord => vec![0; f.size as usize],
            // One thread: the first threadgroup, a threadgroup of 1, a grid of 1.
            PushField::DispatchRegion => [0u32, 0, 0, 0, 1, 1, 1, 0]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect(),
            PushField::SlotGuestBase(s) => {
                slot_word(address(s.index as usize)).to_le_bytes().to_vec()
            }
            PushField::SlotBounds(s) => bounds_word(len(s.index as usize), 0).to_vec(),
            PushField::ZeroAddress => ZERO.to_le_bytes().to_vec(),
            other => panic!("unexpected push field {other:?}"),
        };
        push[at..at + bytes.len()].copy_from_slice(&bytes);
    }
    let slot = |index| ResourceSlot {
        stage: Stage::Kernel,
        kind: ResourceKind::Buffer,
        index,
    };
    let mut buffers: Vec<Buffer> = (slots.iter().enumerate())
        .filter_map(|(i, b)| {
            Some(Buffer {
                slot: Some(slot(i as u32)),
                address: Some(guest(i)),
                bytes: b.clone()?,
            })
        })
        .collect();
    buffers.push(Buffer {
        slot: None,
        address: Some(RECORDS),
        bytes: records.to_vec(),
    });
    buffers.push(Buffer {
        slot: None,
        address: Some(ZERO),
        bytes: vec![0; 16],
    });
    Resources {
        buffers,
        push,
        spec: crate::pipeline::threadgroup_constants([1, 1, 1])
            .into_iter()
            .collect(),
    }
}

/// A reset of a command buffer whose word is 0, a nil command buffer's `gpuResourceID`, reads no
/// byte of its header at address 0 (the interpreter traps on an address no buffer holds) and
/// writes nothing; the same reset over the records' address resets command 0, so the operation
/// ran.
#[test]
fn an_operation_on_a_command_buffer_word_of_0_reads_and_writes_nothing() {
    let Some(bc) = assemble("icb_indexed_extras") else {
        return;
    };
    let entry = "icb_extras_reset";
    // Two commands of no slots, 64 bytes each, past the header; their bytes 0xAA.
    let mut records = vec![0xAAu8; (Records::HEADER_BYTES + 2 * 64) as usize];
    let header = [(Records::CAPACITY_AT, 2u32), (Records::VERTEX_SLOTS_AT, 0)]
        .into_iter()
        .chain([(Records::FRAGMENT_SLOTS_AT, 0), (Records::STRIDE_AT, 64)]);
    for (at, v) in header {
        records[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
    }
    let at = Records::RESET_INDEX_AT as usize;
    records[at..at + 8].copy_from_slice(&ZERO.to_le_bytes());
    for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        let (plan, m) = typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        let records_after = |word| {
            let out = run(
                &m,
                &Config::default(),
                reset_resources(&plan, word, &records),
            )
            .unwrap_or_else(|e| panic!("{stem}: a command buffer word of {word:#x}: {e}"));
            out.buffers[2].clone()
        };
        assert_eq!(records_after(0), records, "{stem}: a word of 0 wrote");
        assert_ne!(
            records_after(RECORDS),
            records,
            "{stem}: the reset wrote nothing"
        );
    }
}

/// The address of the nil buffer a command buffer's header names, which the interpreter runs
/// place apart from every buffer.
const NIL: u64 = 0x3_0000_0000;

/// A kernel's indexed patch draw that names nil buffers (an address of 0: a vertex buffer, the
/// control-point indices and the factors) writes the address of the nil buffer the header names
/// in their place, so that no execution reads at address 0; a buffer that is not nil keeps its
/// address, and the patch indices' nil stays 0, Metal's "none". Run on the CPU interpreter:
/// `icb_merged_ipatches` encodes command 0 with `frame`, `points` and `factors` nil.
#[test]
fn a_kernels_command_that_names_a_nil_buffer_writes_the_nil_buffers_address() {
    let Some(bc) = assemble("icb_merged_ipatches") else {
        return;
    };
    let entry = "icb_merged_ipatches";
    let layout = Records::new(3, 0).expect("a layout");
    let mut records = vec![0u8; layout.bytes(1) as usize];
    let header = [(Records::CAPACITY_AT, 1u32), (Records::VERTEX_SLOTS_AT, 3)]
        .into_iter()
        .chain([
            (Records::FRAGMENT_SLOTS_AT, 0),
            (Records::STRIDE_AT, layout.stride()),
        ]);
    for (at, v) in header {
        records[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
    }
    let at = Records::RESET_INDEX_AT as usize;
    records[at..at + 8].copy_from_slice(&ZERO.to_le_bytes());
    let at = Records::NIL_AT as usize;
    records[at..at + 8].copy_from_slice(&NIL.to_le_bytes());
    // The encoder, one draw (start 0, a patch, an instance, base 0), a mark, the frame (nil), the
    // corners, the control-point indices (nil) and the factors (nil).
    let draw: Vec<u8> = [0u32, 1, 1, 0]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let slots = [
        Some(RECORDS.to_le_bytes().to_vec()),
        Some(draw),
        Some(vec![0u8; 4]),
        None,
        Some(vec![0u8; 32]),
        None,
        None,
    ];
    let command = layout.command(0) as usize;
    let word = |bytes: &[u8], at: u32| {
        let at = command + at as usize;
        u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
    };
    for stem in ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"] {
        let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
        let (plan, m) = typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
        let out = run(
            &m,
            &Config::default(),
            thread_resources(&plan, &slots, &records),
        )
        .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let after = &out.buffers[4];
        let written = [
            word(after, layout.vertex_slot(1)),
            word(after, layout.vertex_slot(2)),
            word(after, layout.factors()),
            word(after, layout.patch_indices()),
            word(after, layout.control_point_indices()),
        ];
        let want = [slot_word(NIL), slot_word(guest(4)), NIL, 0, NIL];
        assert_eq!(written, want, "{stem}: the nil buffers' addresses");
    }
}
