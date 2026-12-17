// SPDX-License-Identifier: LGPL-3.0-or-later
//! Generator CLI emitting every supported `VulkanPush48` SPIR-V variant and `manifest.json`.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

use garnet_wmma_spv::{
    emit, Interface, KDim, KernelSpec, MmaType, Mode, ALL_TILES, VULKAN_PUSH48_BYTES, WMMA_VERSION,
};
use serde::Serialize;

#[derive(Serialize)]
struct Manifest {
    version: u32,
    push_constant_bytes: u32,
    variants: Vec<VariantEntry>,
}

#[derive(Serialize)]
struct VariantEntry {
    name: String,
    file: String,
    dtype: &'static str,
    in_type: &'static str,
    acc_type: &'static str,
    out_type: &'static str,
    tier: &'static str,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    simdgroups: u32,
    local_size: [u32; 3],
    required_subgroup_size: u32,
    lds_bytes: u32,
    transpose_a: bool,
    transpose_b: bool,
    swizzle_group_m: u32,
    mode: &'static str,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: garnet-wmma-gen <out-dir>");
        process::exit(2);
    }
    let out_dir = PathBuf::from(&args[1]);
    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("failed to create {}: {e}", out_dir.display());
        process::exit(1);
    }

    let transposes = [
        (false, false, "nn"),
        (false, true, "nt"),
        (true, false, "tn"),
        (true, true, "tt"),
    ];

    let mut variants = Vec::new();

    for ty in MmaType::HARNESS_ALL {
        let dtype = ty.manifest_dtype().expect("harness dtype tag");
        let in_type = ty.a.name();
        let acc_type = ty.spv_acc().name();
        let out_type = ty.out.name();

        for tile in ALL_TILES {
            let swizzle_group_m = if tile.bm >= 64 { 8 } else { 0 };
            let bk_tag = if tile.bk_payload_bytes == garnet_wmma_spv::tile::BK_PAYLOAD_BYTES {
                String::new()
            } else {
                format!("_k{}", tile.bk(ty.elem_bytes()))
            };
            for (ta, tb, tr_tag) in transposes {
                let name = format!(
                    "{in_type}_{acc_type}_t{}_{}x{}_sg{}{bk_tag}_{tr_tag}",
                    tile.tier.short_tag(),
                    tile.bm,
                    tile.bn,
                    tile.simdgroups
                );
                let file = format!("{name}.spv");
                let spec = KernelSpec {
                    ty,
                    tile,
                    k: KDim::Dynamic,
                    transpose: (ta, tb),
                    mode: Mode::Multiply,
                    iface: Interface::VulkanPush48,
                    swizzle_group_m,
                    epilogue: Vec::new(),
                    use_split_barrier: false,
                };
                let emitted = match emit(&spec) {
                    Ok(e) => e,
                    Err(e) => {
                        eprintln!("emit failed for {name}: {e}");
                        process::exit(1);
                    }
                };
                let path = out_dir.join(&file);
                if let Err(e) = fs::write(&path, emitted.to_bytes()) {
                    eprintln!("write failed for {}: {e}", path.display());
                    process::exit(1);
                }
                variants.push(VariantEntry {
                    name,
                    file,
                    dtype,
                    in_type,
                    acc_type,
                    out_type,
                    tier: tile.tier.as_str(),
                    tile_m: tile.bm,
                    tile_n: tile.bn,
                    tile_k: tile.bk(ty.elem_bytes()),
                    simdgroups: tile.simdgroups,
                    local_size: emitted.local_size,
                    required_subgroup_size: emitted.required_subgroup_size,
                    lds_bytes: emitted.lds_bytes,
                    transpose_a: ta,
                    transpose_b: tb,
                    swizzle_group_m,
                    mode: spec.mode.as_str(),
                });
            }
        }
    }

    let manifest = Manifest {
        version: WMMA_VERSION,
        push_constant_bytes: VULKAN_PUSH48_BYTES,
        variants,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest).expect("serialize manifest");
    let manifest_path = out_dir.join("manifest.json");
    if let Err(e) = fs::write(&manifest_path, manifest_json) {
        eprintln!("write failed for {}: {e}", manifest_path.display());
        process::exit(1);
    }
    println!(
        "Generated {} SPIR-V variants in {}",
        manifest.variants.len(),
        out_dir.display()
    );
}
