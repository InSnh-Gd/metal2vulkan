// SPDX-License-Identifier: LGPL-3.0-or-later
//! Pure-Rust AIR / metallib inspection via `metal2vulkan-air` (zero libLLVM dependency).

use metal2vulkan_air::abi::{AbiInt, Access, EntryPoint, ParamRole, Stage as AbiStage};
use metal2vulkan_air::bitcode;
use metal2vulkan_air::budget::{Budget, Meter};
use metal2vulkan_air::container;
use metal2vulkan_air::intrinsics::{AirIntrinsic, Instancing, IntersectRole};
use metal2vulkan_air::ir::{Callee, Const, InstKind, Md, Module, Value};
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

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AirReflectArg {
    pub name: String,
    pub kind: &'static str,
    pub index: u32,
    pub array_length: u32,
    pub access: &'static str,
    pub active: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub buffer_data_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub buffer_data_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub buffer_alignment: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub texture_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub texture_data_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_depth_texture: Option<bool>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AirEntryInfo {
    pub name: String,
    pub stage: &'static str,
    pub air_hash: String,
    pub arguments: Vec<AirReflectArg>,
}

/// Returns true when a decoded AIR module originates from Apple's OpenGL-to-AIR bridge
/// (`!gld.plugin_info` or primary `"OpenGL GLSL"` / `"OpenGL ES GLSL"` language metadata).
pub fn is_opengl_glsl_module(m: &Module) -> bool {
    for named in m.named_md() {
        let name = m.symbols().get(named.name).unwrap_or_default();
        if name == b"gld.plugin_info" {
            return true;
        }
        if name == b"air.language_version" {
            if let Some(&first_id) = named.ops.first() {
                if let Some(Md::Node { ops, .. }) = m.md(first_id) {
                    if let Some(Some(str_id)) = ops.first() {
                        if let Some(Md::String(sym)) = m.md(*str_id) {
                            let lang = m.symbols().get(*sym).unwrap_or_default();
                            if matches!(lang, b"OpenGL GLSL" | b"OpenGL ES GLSL") {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

fn access_label(access: Access) -> &'static str {
    match access {
        Access::Read | Access::Sample => "read",
        Access::Write => "write",
        Access::ReadWrite => "read_write",
    }
}

fn classify_buffer_data_type(type_name: Option<&str>, has_struct: bool) -> &'static str {
    if has_struct {
        return "struct";
    }
    match type_name.map(str::trim) {
        Some("float") => "float",
        Some("float2") => "float2",
        Some("float3") => "float3",
        Some("float4") => "float4",
        Some("half") => "half",
        Some("half2") => "half2",
        Some("half3") => "half3",
        Some("half4") => "half4",
        Some("int") => "int",
        Some("int2") => "int2",
        Some("int3") => "int3",
        Some("int4") => "int4",
        Some("uint") => "uint",
        Some("uint2") => "uint2",
        Some("uint3") => "uint3",
        Some("uint4") => "uint4",
        Some("short") => "short",
        Some("ushort") => "ushort",
        Some("char") => "char",
        Some("uchar") => "uchar",
        _ => "uchar",
    }
}

fn classify_texture_type(type_name: Option<&str>) -> (&'static str, &'static str, bool) {
    let raw = type_name.unwrap_or("").trim();
    let (prefix, rest) = match raw.split_once('<') {
        Some((p, r)) => (p.trim(), r),
        None => (raw, ""),
    };
    let is_depth = prefix.starts_with("depth");
    let tex_type = match prefix {
        "texture1d" => "1d",
        "texture1d_array" => "1d_array",
        "texture2d" | "depth2d" => "2d",
        "texture2d_array" | "depth2d_array" => "2d_array",
        "texture2d_ms" | "depth2d_ms" => "2d_ms",
        "texture2d_ms_array" | "depth2d_ms_array" => "2d_ms_array",
        "texturecube" | "depthcube" => "cube",
        "texturecube_array" | "depthcube_array" => "cube_array",
        "texture3d" => "3d",
        "texture_buffer" => "texture_buffer",
        _ => "2d",
    };
    let elem = rest
        .split([',', '>'])
        .next()
        .map(str::trim)
        .unwrap_or("");
    let data_type = match elem {
        "float" => "float",
        "half" => "half",
        "int" => "int",
        "uint" => "uint",
        "short" => "short",
        "ushort" => "ushort",
        "char" => "char",
        "uchar" => "uchar",
        _ => "float",
    };
    (tex_type, data_type, is_depth)
}

fn extract_entry_arguments(entry: &EntryPoint) -> Vec<AirReflectArg> {
    let mut out = Vec::new();
    for p in &entry.params {
        let arg_name = p
            .name
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_default();
        let type_name = p.ty.name.as_ref().map(ToString::to_string);
        let active = !p.unused;
        match &p.role {
            ParamRole::Buffer(b) | ParamRole::ArgumentBuffer(b) => {
                let AbiInt::Const(index) = b.location.index else {
                    continue;
                };
                let array_length = match b.location.count {
                    AbiInt::Const(c) if c > 0 => c,
                    _ => 1,
                };
                out.push(AirReflectArg {
                    name: arg_name,
                    kind: "buffer",
                    index,
                    array_length,
                    access: access_label(b.access),
                    active,
                    buffer_data_type: Some(classify_buffer_data_type(
                        type_name.as_deref(),
                        b.layout.is_some(),
                    )),
                    buffer_data_size: Some(b.buffer_size.or(p.ty.size).unwrap_or(0)),
                    buffer_alignment: Some(p.ty.align.unwrap_or(1)),
                    texture_type: None,
                    texture_data_type: None,
                    is_depth_texture: None,
                });
            }
            ParamRole::Texture(t) => {
                let AbiInt::Const(index) = t.location.index else {
                    continue;
                };
                let array_length = match t.location.count {
                    AbiInt::Const(c) if c > 0 => c,
                    _ => 1,
                };
                let (tex_type, data_type, is_depth) =
                    classify_texture_type(type_name.as_deref());
                out.push(AirReflectArg {
                    name: arg_name,
                    kind: "texture",
                    index,
                    array_length,
                    access: access_label(t.access),
                    active,
                    buffer_data_type: None,
                    buffer_data_size: None,
                    buffer_alignment: None,
                    texture_type: Some(tex_type),
                    texture_data_type: Some(data_type),
                    is_depth_texture: Some(is_depth),
                });
            }
            ParamRole::Sampler { location } => {
                let AbiInt::Const(index) = location.index else {
                    continue;
                };
                let array_length = match location.count {
                    AbiInt::Const(c) if c > 0 => c,
                    _ => 1,
                };
                out.push(AirReflectArg {
                    name: arg_name,
                    kind: "sampler",
                    index,
                    array_length,
                    access: "read",
                    active,
                    buffer_data_type: None,
                    buffer_data_size: None,
                    buffer_alignment: None,
                    texture_type: None,
                    texture_data_type: None,
                    is_depth_texture: None,
                });
            }
            ParamRole::Threadgroup(b) => {
                let AbiInt::Const(index) = b.location.index else {
                    continue;
                };
                let array_length = match b.location.count {
                    AbiInt::Const(c) if c > 0 => c,
                    _ => 1,
                };
                out.push(AirReflectArg {
                    name: arg_name,
                    kind: "threadgroup",
                    index,
                    array_length,
                    access: "read_write",
                    active,
                    buffer_data_type: None,
                    buffer_data_size: Some(b.buffer_size.or(p.ty.size).unwrap_or(0)),
                    buffer_alignment: Some(p.ty.align.unwrap_or(1)),
                    texture_type: None,
                    texture_data_type: None,
                    is_depth_texture: None,
                });
            }
            _ => {}
        }
    }
    out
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
            arguments: extract_entry_arguments(entry),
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
