// SPDX-License-Identifier: LGPL-3.0-or-later
//! Pure-Rust AIR / metallib inspection via `metal2vulkan-air` (zero libLLVM dependency).

use metal2vulkan_air::abi::Stage as AbiStage;
use metal2vulkan_air::bitcode;
use metal2vulkan_air::budget::{Budget, Meter};
use metal2vulkan_air::container;
use metal2vulkan_air::intrinsics::{AirIntrinsic, Instancing, IntersectRole};
use metal2vulkan_air::ir::{Callee, Const, InstKind, Value};
use serde::Serialize;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct AirCapabilitySummary {
    pub uses_ray_query: bool,
    pub uses_multi_level_rt: bool,
    pub max_rt_levels: u32,
    pub uses_curves: bool,
    pub uses_motion: bool,
    pub uses_mesh: bool,
    pub uses_object: bool,
    pub uses_tessellation: bool,
}

impl AirCapabilitySummary {
    pub fn merge(&mut self, other: &AirCapabilitySummary) {
        self.uses_ray_query |= other.uses_ray_query;
        self.uses_multi_level_rt |= other.uses_multi_level_rt;
        self.max_rt_levels = self.max_rt_levels.max(other.max_rt_levels);
        self.uses_curves |= other.uses_curves;
        self.uses_motion |= other.uses_motion;
        self.uses_mesh |= other.uses_mesh;
        self.uses_object |= other.uses_object;
        self.uses_tessellation |= other.uses_tessellation;
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct AirEntryInfo {
    pub name: String,
    pub stage: &'static str,
    pub air_hash: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct AirInspection {
    pub container_kind: &'static str,
    pub entries: Vec<AirEntryInfo>,
    pub capabilities: AirCapabilitySummary,
}

fn hex_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn stage_name(stage: &AbiStage) -> &'static str {
    match stage {
        AbiStage::Vertex { .. } => "vertex",
        AbiStage::Fragment { .. } => "fragment",
        AbiStage::Kernel { .. } => "kernel",
        AbiStage::Object { .. } => "object",
        AbiStage::Mesh { .. } => "mesh",
    }
}

/// Scan capability flags from an already-decoded AIR module without re-decoding or hashing.
pub fn scan_decoded_caps(decoded: &bitcode::Decoded, caps: &mut AirCapabilitySummary) {
    let parts = decoded.module.parts();

    for entry in &decoded.abi.entries {
        match &entry.stage {
            AbiStage::Mesh { .. } => caps.uses_mesh = true,
            AbiStage::Object { .. } => caps.uses_object = true,
            AbiStage::Vertex { patch } if patch.is_some() => caps.uses_tessellation = true,
            _ => {}
        }
    }

    for (_, func) in parts.funcs.iter() {
        let Some(body) = &func.body else {
            continue;
        };
        for (_, inst) in body.insts.iter() {
            let InstKind::Call(call) = &inst.kind else {
                continue;
            };
            let Callee::Air {
                op: AirIntrinsic::Intersect(intersect),
                ..
            } = &call.callee
            else {
                continue;
            };
            caps.uses_ray_query = true;
            if intersect.tags.curve_data {
                caps.uses_curves = true;
            }
            if intersect.tags.motion() {
                caps.uses_motion = true;
            }
            if intersect.tags.instancing == Instancing::Multi {
                caps.uses_multi_level_rt = true;
                let mut level_val = 2u32;
                if let Some(idx) = intersect.index(IntersectRole::MaxLevels) {
                    if let Some(&Value::Const(cid)) = call.args.get(idx) {
                        if let Some(c) = decoded.module.consts().get(cid) {
                            if let Const::Int(v) = c.value {
                                level_val = (v as u32).max(2);
                            }
                        }
                    }
                }
                if level_val > caps.max_rt_levels {
                    caps.max_rt_levels = level_val;
                }
            }
        }
    }
}

/// Extract [`AirCapabilitySummary`] directly from an already-decoded AIR module (single-pass).
pub fn summarize_decoded(decoded: &bitcode::Decoded) -> AirCapabilitySummary {
    let mut caps = AirCapabilitySummary::default();
    scan_decoded_caps(decoded, &mut caps);
    caps
}

fn scan_module_bytes(
    bytes: &[u8],
    caps: &mut AirCapabilitySummary,
    entries: &mut Vec<AirEntryInfo>,
) -> Result<(), String> {
    let budget = Budget::standard();
    let mut meter = Meter::new(&budget);
    let decoded = bitcode::decode(bytes, &mut meter).map_err(|e| e.to_string())?;
    let hash = hex_digest(&container::sha256(bytes));
    let parts = decoded.module.parts();

    for entry in &decoded.abi.entries {
        let name = parts
            .funcs
            .get(entry.func)
            .and_then(|f| decoded.module.symbols().get(f.name))
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();
        entries.push(AirEntryInfo {
            name,
            stage: stage_name(&entry.stage),
            air_hash: hash.clone(),
        });
    }

    scan_decoded_caps(&decoded, caps);
    Ok(())
}

/// Inspect raw AIR bitcode, bitcode wrapper, or `.metallib` bytes using `metal2vulkan-air`.
pub fn inspect_air_bytes(bytes: &[u8]) -> Result<AirInspection, String> {
    let parsed = container::parse(bytes).map_err(|e| e.to_string())?;
    let mut caps = AirCapabilitySummary::default();
    let mut entries = Vec::new();
    let kind = match parsed {
        container::Library::Metallib(mtlb) => {
            for func in &mtlb.functions {
                scan_module_bytes(func.bitcode, &mut caps, &mut entries)?;
            }
            "metallib"
        }
        container::Library::Module(module) => {
            scan_module_bytes(module.bytes, &mut caps, &mut entries)?;
            "air_module"
        }
    };
    Ok(AirInspection {
        container_kind: kind,
        entries,
        capabilities: caps,
    })
}
