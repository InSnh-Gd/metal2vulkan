//! Hardware `SPV_KHR_ray_query` pre-lowering for Apple AIR `air.intersect.*` intrinsics.
//!
//! Translates the complete `AirIntersectionFamily` into structured LLVM IR calling internal
//! `@__m2v.rq.*` intrinsics (lowered in `passes::ray_query` to `OpTypeRayQueryKHR` and
//! `OpRayQuery*KHR`). Supports:
//! - Both descriptor-bound top-level acceleration structures (`@__m2v.rq.init`) and
//!   argument-buffer 64-bit BDA acceleration structures (`@__m2v.rq.init.bda` ->
//!   `OpConvertUToAccelerationStructureKHR`).
//! - Compute (`Stage::Kernel`), Vertex (`Stage::Vertex`), Fragment (`Stage::Fragment`),
//!   Object (`Stage::Object`), and Mesh (`Stage::Mesh`) stages.
//! - Runtime `MTLIntersectionFunctionTable` dispatch inside the `OpRayQueryProceedKHR` loop
//!   using the shared VFT/IFT buffer ABI (`word[0] = slot_count`, `word[1 + slot] = handle_id`)
//!   with bounded `switch i32 %handle_id` for custom bounding-box and triangle any-hit callbacks
//!   plus safe handle-0 / out-of-bounds fallback.

use super::ray_query_motion::MOTION_HEADER;
use crate::linked_functions::IntersectionFunctionKind;
use crate::meta::{AirIntersectionFamily, AirIntersectionInstancing, AirIntersectionResultField};
use std::collections::{HashMap, HashSet};

/// Semantic role of one parameter of a linked bounding-box or triangle any-hit callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallbackParamRole {
    Origin,
    WorldOrigin,
    Direction,
    WorldDirection,
    MinDistance,
    MaxDistance,
    CandidateDistance,
    CurveParameter,
    Barycentrics,
    FrontFacing,
    PrimitiveId,
    GeometryId,
    InstanceId,
    UserInstanceId,
    ObjectToWorldCol(u8),
    WorldToObjectCol(u8),
    PayloadPtr,
    UserDataPtr,
    AttachedBuffer(u32),
    AttachedVft(u32),
    PrimitiveDataPtr,
    ZeroFallback,
}

/// One linked custom intersection function callable from the `OpRayQueryProceedKHR` loop.
#[derive(Clone, Debug)]
pub(crate) struct LinkedRayCallback {
    pub handle_id: u32,
    pub kind: IntersectionFunctionKind,
    pub llvm_symbol: String,
    pub return_type: String,
    pub param_types: Vec<String>,
    pub param_roles: Vec<CallbackParamRole>,
    /// Declared byte size of the callback's `[[payload]]` / `ray_data` parameter when known from
    /// AIR metadata (`air.arg_type_size`). Used to avoid emitting statically ill-typed dispatch
    /// arms at `air.intersect` call sites whose payload byte size does not match.
    pub payload_size: Option<u32>,
}

#[derive(Clone)]
struct PendingCall {
    scope: usize,
    line_idx: usize,
    result_var: String,
    family: AirIntersectionFamily,
    raw_args: Vec<(String, String)>,
    helper_name: String,
    accel_is_bda: bool,
    bda_source_load_ptr: Option<String>,
    bda_source_val: Option<String>,
    bda_dead_load_line: Option<usize>,
    descriptor_as_slot: Option<u32>,
    has_active_table: bool,
    reads_prim_data: bool,
    air_result_type: String,
    lowered_result_type: String,
    slot_id: u32,
    inner_slot_id: Option<u32>,
}

fn has_air_intersect(s: &str) -> bool {
    s.contains("@air.intersect.") || s.contains("@air.intersect(")
}

fn find_air_intersect_at(s: &str) -> Option<usize> {
    match (s.find("@air.intersect."), s.find("@air.intersect(")) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn llvm_line_scopes(ll: &str) -> Vec<(&str, usize)> {
    let mut next_function = 1usize;
    let mut scope = 0usize;
    ll.lines()
        .map(|line| {
            if line.trim_start().starts_with("define ") {
                scope = next_function;
                next_function += 1;
            }
            let scoped = (line, scope);
            if line.trim() == "}" {
                scope = 0;
            }
            scoped
        })
        .collect()
}

fn split_top_level_commas(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth_paren = 0usize;
    let mut depth_angle = 0usize;
    let mut depth_brace = 0usize;
    let mut depth_bracket = 0usize;
    let mut start = 0usize;
    for (i, ch) in text.char_indices() {
        match ch {
            '(' => depth_paren += 1,
            ')' => depth_paren = depth_paren.saturating_sub(1),
            '<' => depth_angle += 1,
            '>' => depth_angle = depth_angle.saturating_sub(1),
            '{' => depth_brace += 1,
            '}' => depth_brace = depth_brace.saturating_sub(1),
            '[' => depth_bracket += 1,
            ']' => depth_bracket = depth_bracket.saturating_sub(1),
            ',' if depth_paren == 0
                && depth_angle == 0
                && depth_brace == 0
                && depth_bracket == 0 =>
            {
                out.push(text[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

/// Split an LLVM typed argument `"<type> <value>"` into `(type, value)`.
fn split_typed_arg(arg: &str) -> Option<(String, String)> {
    let arg = arg.trim();
    if arg.is_empty() {
        return None;
    }
    // Find the last top-level whitespace separating type (with optional parameter attributes)
    // from value (`%x`, `0`, `false`, `null`, `zeroinitializer`, `<...>`, `undef`, `poison`).
    let mut depth_paren = 0usize;
    let mut depth_angle = 0usize;
    let mut depth_brace = 0usize;
    let mut depth_bracket = 0usize;
    let mut last_ws = None;
    let bytes = arg.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i] as char;
        match ch {
            '(' => depth_paren += 1,
            ')' => depth_paren = depth_paren.saturating_sub(1),
            '<' => depth_angle += 1,
            '>' => depth_angle = depth_angle.saturating_sub(1),
            '{' => depth_brace += 1,
            '}' => depth_brace = depth_brace.saturating_sub(1),
            '[' => depth_bracket += 1,
            ']' => depth_bracket = depth_bracket.saturating_sub(1),
            c if c.is_ascii_whitespace()
                && depth_paren == 0
                && depth_angle == 0
                && depth_brace == 0
                && depth_bracket == 0 =>
            {
                last_ws = Some(i);
            }
            _ => {}
        }
        i += 1;
    }
    let split = last_ws?;
    let mut ty = arg[..split].trim();
    let val = arg[split..].trim();
    // Strip trailing parameter attributes on the type if any (e.g. `noundef`, `nonnull`,
    // `nocapture`, `readonly`, `align N`, `dereferenceable(N)`, quoted `"air-..."`).
    loop {
        let trimmed = ty.trim_end();
        if let Some(without_quote) = trimmed.strip_suffix('"') {
            if let Some(open_q) = without_quote.rfind('"') {
                let before = without_quote[..open_q].trim_end();
                if !before.is_empty() {
                    ty = before;
                    continue;
                }
            }
        }
        if let Some(without_paren) = trimmed.strip_suffix(')') {
            if let Some(open_p) = without_paren.rfind('(') {
                let attr_name = without_paren[..open_p].trim_end();
                if let Some(before) = ["dereferenceable_or_null", "dereferenceable", "align"]
                    .iter()
                    .find_map(|kw| {
                        attr_name
                            .strip_suffix(kw)
                            .filter(|r| r.ends_with(char::is_whitespace))
                            .map(str::trim_end)
                    })
                {
                    ty = before;
                    continue;
                }
            }
        }
        // Strip `align N` (two tokens).
        if let Some(ws) = trimmed.rfind(char::is_whitespace) {
            let last = trimmed[ws..].trim();
            if !last.is_empty() && last.bytes().all(|b| b.is_ascii_digit()) {
                let prefix = trimmed[..ws].trim_end();
                if let Some(before) = prefix
                    .strip_suffix("align")
                    .filter(|r| r.ends_with(char::is_whitespace))
                    .map(str::trim_end)
                {
                    ty = before;
                    continue;
                }
            }
        }
        let stripped = [
            "noundef",
            "nonnull",
            "nocapture",
            "readonly",
            "writeonly",
            "noalias",
            "signext",
            "zeroext",
        ]
        .iter()
        .find_map(|attr| {
            trimmed
                .strip_suffix(attr)
                .filter(|rest| rest.ends_with(char::is_whitespace))
                .map(str::trim_end)
        });
        if let Some(next) = stripped {
            ty = next;
        } else {
            break;
        }
    }
    Some((ty.to_string(), val.to_string()))
}

fn find_matching_paren(s: &str, open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (offset, ch) in s[open..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(open + offset);
                }
            }
            _ => {}
        }
    }
    None
}

fn replace_llvm_value(line: &str, value: &str, replacement: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'$');
    while let Some(pos) = rest.find(value) {
        let before_ok = pos == 0 || !is_ident(rest.as_bytes()[pos - 1]);
        let after = pos + value.len();
        let after_ok = after >= rest.len() || !is_ident(rest.as_bytes()[after]);
        if before_ok && after_ok {
            out.push_str(&rest[..pos]);
            out.push_str(replacement);
            rest = &rest[after..];
        } else {
            out.push_str(&rest[..pos + value.len()]);
            rest = &rest[after..];
        }
    }
    out.push_str(rest);
    out
}

fn line_uses_llvm_value(line: &str, value: &str) -> bool {
    replace_llvm_value(line, value, "\u{0}").contains('\u{0}')
}

fn aggregate_preserving_instruction(instruction: &str) -> bool {
    ["phi ", "select ", "freeze ", "insertvalue "]
        .iter()
        .any(|opcode| instruction.starts_with(opcode))
}

fn parse_md_refs(body: &str) -> Vec<u32> {
    body.split(',')
        .filter_map(|part| {
            let tok = part.trim();
            let digits = tok.strip_prefix('!')?;
            let digits = digits.trim_end_matches('}').trim();
            digits.parse::<u32>().ok()
        })
        .collect()
}

fn extract_defined_global(line: &str) -> Option<&str> {
    let at = line.find('@')?;
    let rest = &line[at..];
    let end = if rest.starts_with("@\"") {
        let close = rest[2..].find('"')?;
        close + 3
    } else {
        rest.find(['(', ' ', '\t', ',', '}'])
            .unwrap_or(rest.len())
    };
    Some(&rest[..end])
}

/// Discover entry parameter names that carry top-level `instance_acceleration_structure` or
/// `primitive_acceleration_structure` metadata, mapped to their Metal buffer `air.location_index`,
/// so we know both which `accel` operands are descriptors vs argument-buffer 64-bit BDA handles
/// and which `slot_as_bda[slot]` entry in binding 676 holds their 64-bit AS BDA. Scoped strictly
/// to top-level stage entry parameter metadata (never nested `!air.indirect_argument` nodes or
/// non-entry helper functions).
fn discover_descriptor_as_params(ll: &str) -> HashMap<(usize, String), u32> {
    let mut md_nodes = HashMap::<u32, &str>::new();
    let mut stage_roots = Vec::<u32>::new();
    for line in ll.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('!') {
            continue;
        }
        let Some((lhs, rhs)) = trimmed.split_once(" = ") else {
            continue;
        };
        let lhs = lhs.trim();
        let rhs = rhs.trim();
        let Some(body) = rhs.strip_prefix("!{").and_then(|s| s.strip_suffix('}')) else {
            continue;
        };
        if let Some(id_str) = lhs.strip_prefix('!') {
            if let Ok(id) = id_str.parse::<u32>() {
                md_nodes.insert(id, body);
                continue;
            }
        }
        if matches!(
            lhs,
            "!air.kernel" | "!air.vertex" | "!air.fragment" | "!air.object" | "!air.mesh"
        ) {
            stage_roots.extend(parse_md_refs(body));
        }
    }

    let mut entry_as_indices = HashMap::<String, HashMap<u32, u32>>::new();
    for root_id in stage_roots {
        let Some(&root_body) = md_nodes.get(&root_id) else {
            continue;
        };
        let Some(entry_global) = extract_defined_global(root_body) else {
            continue;
        };
        let refs = parse_md_refs(root_body);
        // Entry root tuple is `{ ptr @entry, !outputs, !inputs, ... }`; inputs is the 2nd ref.
        let Some(&in_list_id) = refs.get(1) else {
            continue;
        };
        let Some(&in_list_body) = md_nodes.get(&in_list_id) else {
            continue;
        };
        for param_ref in parse_md_refs(in_list_body) {
            let Some(&param_body) = md_nodes.get(&param_ref) else {
                continue;
            };
            if param_body.contains("!\"air.indirect_argument\"") {
                continue;
            }
            if param_body.contains("!\"air.instance_acceleration_structure\"")
                || param_body.contains("!\"air.primitive_acceleration_structure\"")
            {
                let parts: Vec<&str> = param_body.split(',').map(str::trim).collect();
                if let Some(idx) = parts
                    .first()
                    .and_then(|first| first.strip_prefix("i32 "))
                    .and_then(|idx_str| idx_str.trim().parse::<u32>().ok())
                {
                    let location = parts
                        .iter()
                        .position(|&tok| tok == "!\"air.location_index\"")
                        .and_then(|pos| parts.get(pos + 1))
                        .and_then(|tok| tok.strip_prefix("i32 "))
                        .and_then(|s| s.trim().parse::<u32>().ok())
                        .unwrap_or(idx);
                    entry_as_indices
                        .entry(entry_global.to_string())
                        .or_default()
                        .insert(idx, location);
                }
            }
        }
    }

    let mut out = HashMap::new();
    let scoped = llvm_line_scopes(ll);
    for (line, scope) in scoped {
        let trimmed = line.trim_start();
        if !trimmed.starts_with("define ") {
            continue;
        }
        let Some(fn_global) = extract_defined_global(trimmed) else {
            continue;
        };
        let Some(as_param_indices) = entry_as_indices.get(fn_global) else {
            continue;
        };
        let Some(open) = trimmed.find('(') else {
            continue;
        };
        let Some(close) = find_matching_paren(trimmed, open) else {
            continue;
        };
        for (idx, param) in split_top_level_commas(&trimmed[open + 1..close])
            .into_iter()
            .enumerate()
        {
            if let Some(&location) = as_param_indices.get(&(idx as u32)) {
                if let Some((_, name)) = split_typed_arg(param) {
                    if name.starts_with('%') {
                        out.insert((scope, name), location);
                    }
                }
            }
        }
    }
    out
}

struct AccelClassification {
    is_bda: bool,
    bda_source_load_ptr: Option<String>,
    bda_source_val: Option<String>,
    bda_dead_load_line: Option<usize>,
    descriptor_as_slot: Option<u32>,
}

/// Inspect the definition of an `accel` operand within `scope` to determine whether it is a
/// top-level descriptor parameter (with its Metal `air.location_index`) or a 64-bit BDA
/// acceleration structure handle, chasing transparent `bitcast` / `addrspacecast` aliases.
fn classify_accel_operand(
    scoped_lines: &[(&str, usize)],
    scope: usize,
    accel_ty: &str,
    accel_val: &str,
    descriptor_as_params: &HashMap<(usize, String), u32>,
) -> AccelClassification {
    if accel_ty == "i64" {
        return AccelClassification {
            is_bda: true,
            bda_source_load_ptr: None,
            bda_source_val: Some(accel_val.to_string()),
            bda_dead_load_line: None,
            descriptor_as_slot: None,
        };
    }
    let mut cur = accel_val.trim().to_string();
    for hop in 0..8 {
        if let Some(&slot) = descriptor_as_params.get(&(scope, cur.clone())) {
            return AccelClassification {
                is_bda: false,
                bda_source_load_ptr: None,
                bda_source_val: None,
                bda_dead_load_line: None,
                descriptor_as_slot: Some(slot),
            };
        }
        // Check if `cur` is defined inside this function by `bitcast`, `addrspacecast`, `load`, or `inttoptr`.
        let mut def_line = None;
        let mut other_uses = 0usize;
        for (idx, &(line, s)) in scoped_lines.iter().enumerate() {
            if s != scope {
                continue;
            }
            let trimmed = line.trim_start();
            if let Some((lhs, rhs)) = trimmed.split_once(" = ") {
                if lhs.trim() == cur {
                    def_line = Some((idx, rhs.trim()));
                    continue;
                }
            }
            if hop == 0
                && !has_air_intersect(trimmed)
                && !trimmed.contains("@air.reset_intersection_query")
                && line_uses_llvm_value(trimmed, &cur)
            {
                other_uses += 1;
            }
        }
        let Some((idx, rhs)) = def_line else {
            break;
        };
        if let Some(rest) = rhs
            .strip_prefix("bitcast ")
            .or_else(|| rhs.strip_prefix("addrspacecast "))
        {
            if let Some((src_part, _)) = rest.split_once(" to ") {
                if let Some((_, next_val)) = split_typed_arg(src_part) {
                    cur = next_val;
                    continue;
                }
            }
        }
        // Case A: `%as = inttoptr i64 %addr to ptr addrspace(1)`
        if let Some(rest) = rhs.strip_prefix("inttoptr ") {
            if let Some((src_part, _)) = rest.split_once(" to ") {
                if let Some((src_ty, src_val)) = split_typed_arg(src_part) {
                    if src_ty == "i64" {
                        let dead = (hop == 0 && other_uses == 0).then_some(idx);
                        return AccelClassification {
                            is_bda: true,
                            bda_source_load_ptr: None,
                            bda_source_val: Some(src_val),
                            bda_dead_load_line: dead,
                            descriptor_as_slot: None,
                        };
                    }
                }
            }
        }
        // Case B: `%as = load ptr addrspace(1), ptr addrspace(1) %field_ptr[, align 8]`
        if let Some(rest) = rhs.strip_prefix("load ") {
            let parts = split_top_level_commas(rest);
            if parts.len() >= 2 && parts[0].trim().starts_with("ptr") {
                if let Some((ptr_ty, ptr_val)) = split_typed_arg(parts[1]) {
                    let dead = (hop == 0 && other_uses == 0).then_some(idx);
                    return AccelClassification {
                        is_bda: true,
                        bda_source_load_ptr: Some(format!("{ptr_ty} {ptr_val}")),
                        bda_source_val: None,
                        bda_dead_load_line: dead,
                        descriptor_as_slot: None,
                    };
                }
            }
        }
        break;
    }
    // Default: treat as descriptor AS parameter with unknown slot.
    AccelClassification {
        is_bda: false,
        bda_source_load_ptr: None,
        bda_source_val: None,
        bda_dead_load_line: None,
        descriptor_as_slot: None,
    }
}

fn table_operand_is_non_null(
    scoped_lines: &[(&str, usize)],
    scope: usize,
    table_val: &str,
) -> bool {
    let mut cur = table_val.trim().to_string();
    for _ in 0..8 {
        if matches!(cur.as_str(), "null" | "undef" | "poison" | "zeroinitializer") {
            return false;
        }
        if !cur.starts_with('%') {
            return true;
        }
        let def_rhs = scoped_lines.iter().find_map(|&(line, s)| {
            if s != scope {
                return None;
            }
            let (lhs, rhs) = line.trim_start().split_once(" = ")?;
            (lhs.trim() == cur).then_some(rhs.trim())
        });
        let Some(rhs) = def_rhs else {
            return true;
        };
        if rhs.contains("@air.get_null_intersection_function_table") {
            return false;
        }
        if let Some(rest) = rhs
            .strip_prefix("bitcast ")
            .or_else(|| rhs.strip_prefix("addrspacecast "))
        {
            if let Some((src, _)) = rest.split_once(" to ") {
                if let Some((_, next_val)) = split_typed_arg(src) {
                    cur = next_val;
                    continue;
                }
            }
        }
        return true;
    }
    true
}

fn lowered_result_type(family: &AirIntersectionFamily) -> String {
    format!(
        "{{ {} }}",
        family
            .result_fields()
            .into_iter()
            .map(|field| match field {
                AirIntersectionResultField::OpaquePointer => "i64",
                _ => field.llvm_type(),
            })
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Lower every `@air.intersect` / `@air.intersect.*`, Metal 3 `@air.*_intersection_query*`, and
/// `@air.is_null_{instance_acceleration_structure,primitive_acceleration_structure,intersection_function_table}`
/// call in `ll` to structured `@__m2v.rq.*` hardware ray queries.
///
/// Returns `Ok(None)` when `ll` contains none of those intrinsics.
#[allow(dead_code)]
pub(crate) fn lower_air_ray_queries(
    ll: &str,
    linked_callbacks: &[LinkedRayCallback],
) -> Result<Option<String>, String> {
    lower_air_ray_queries_with_options(ll, linked_callbacks, false, false)
}

#[allow(dead_code)]
pub(crate) fn lower_air_ray_queries_with_abi(
    ll: &str,
    linked_callbacks: &[LinkedRayCallback],
    ift_abi_v2: bool,
) -> Result<Option<String>, String> {
    lower_air_ray_queries_with_options(ll, linked_callbacks, ift_abi_v2, false)
}

fn has_air_rt_is_null(ll: &str) -> bool {
    ll.contains("@air.is_null_instance_acceleration_structure")
        || ll.contains("@air.is_null_primitive_acceleration_structure")
        || ll.contains("@air.is_null_intersection_function_table")
}

pub(crate) fn lower_air_ray_queries_with_options(
    ll: &str,
    linked_callbacks: &[LinkedRayCallback],
    ift_abi_v2: bool,
    prim_data_enabled: bool,
) -> Result<Option<String>, String> {
    lower_air_ray_queries_with_rt_options(
        ll,
        linked_callbacks,
        ift_abi_v2,
        prim_data_enabled,
        false,
        false,
    )
}

pub(crate) fn lower_air_ray_queries_with_rt_options(
    ll: &str,
    linked_callbacks: &[LinkedRayCallback],
    ift_abi_v2: bool,
    prim_data_enabled: bool,
    rt_curves_enabled: bool,
    rt_motion_enabled: bool,
) -> Result<Option<String>, String> {
    let has_intersect = has_air_intersect(ll);
    let has_iq = ll.contains("_intersection_query");
    let has_is_null = has_air_rt_is_null(ll);
    if !has_intersect && !has_iq && !has_is_null {
        return Ok(None);
    }

    let mut cur_ll = ll.to_string();
    let mut changed = false;
    let mut next_slot_id = 0u32;

    if has_is_null {
        if let Some(lowered) = lower_air_rt_is_null_calls(&cur_ll)? {
            cur_ll = lowered;
            changed = true;
        }
    }
    if has_air_intersect(&cur_ll) {
        if let Some((lowered, used_slots)) = lower_air_intersect_calls(
            &cur_ll,
            linked_callbacks,
            next_slot_id,
            ift_abi_v2,
            prim_data_enabled,
            rt_curves_enabled,
            rt_motion_enabled,
        )? {
            cur_ll = lowered;
            next_slot_id += used_slots;
            changed = true;
        }
    }
    if cur_ll.contains("_intersection_query") {
        if let Some(lowered) = lower_air_intersection_queries(
            &cur_ll,
            next_slot_id,
            prim_data_enabled,
            rt_curves_enabled,
            rt_motion_enabled,
        )? {
            cur_ll = lowered;
            changed = true;
        }
    }
    Ok(changed.then_some(cur_ll))
}

fn find_air_rt_is_null_callee(rhs: &str) -> Option<(usize, &'static str)> {
    const CALLEES: [&str; 3] = [
        "@air.is_null_instance_acceleration_structure(",
        "@air.is_null_primitive_acceleration_structure(",
        "@air.is_null_intersection_function_table(",
    ];
    CALLEES
        .iter()
        .filter_map(|&pat| rhs.find(pat).map(|pos| (pos, pat)))
        .min_by_key(|&(pos, _)| pos)
}

/// Lower `@air.is_null_instance_acceleration_structure`,
/// `@air.is_null_primitive_acceleration_structure`, and
/// `@air.is_null_intersection_function_table` calls and strip their declarations:
/// - null / undef / `@air.get_null_intersection_function_table` -> `true` (`or i1 true, true`)
/// - BDA-loaded handle -> `icmp eq i64 %bda, 0`
/// - direct descriptor handle -> `false` (`or i1 false, false`)
fn lower_air_rt_is_null_calls(ll: &str) -> Result<Option<String>, String> {
    if !has_air_rt_is_null(ll) {
        return Ok(None);
    }
    let scoped_lines = llvm_line_scopes(ll);
    let descriptor_as_params = discover_descriptor_as_params(ll);

    enum IsNullLowering {
        Constant(bool),
        BdaLoad(String),
        BdaVal(String),
    }

    let mut replacements: HashMap<usize, (Option<String>, IsNullLowering)> = HashMap::new();
    let mut dead_load_lines: HashSet<usize> = HashSet::new();
    let mut any_change = false;

    for (line_idx, &(line, scope)) in scoped_lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("declare ") && has_air_rt_is_null(trimmed) {
            any_change = true;
            continue;
        }
        if scope == 0 {
            continue;
        }
        let (lhs, call_part) = if let Some((l, r)) = trimmed.split_once(" = ") {
            (Some(l.trim().to_string()), r.trim())
        } else {
            (None, trimmed)
        };
        let Some((at_pos, pat)) = find_air_rt_is_null_callee(call_part) else {
            continue;
        };
        let open = at_pos + pat.len() - 1;
        let Some(close) = find_matching_paren(call_part, open) else {
            return Err(format!("malformed {pat} call: {trimmed}"));
        };
        let args = split_top_level_commas(&call_part[open + 1..close]);
        let (arg_ty, arg_val) = args
            .first()
            .and_then(|a| split_typed_arg(a))
            .ok_or_else(|| format!("malformed operand in {pat}: {trimmed}"))?;

        let lowering = if !table_operand_is_non_null(&scoped_lines, scope, &arg_val) {
            IsNullLowering::Constant(true)
        } else {
            let accel = classify_accel_operand(
                &scoped_lines,
                scope,
                &arg_ty,
                &arg_val,
                &descriptor_as_params,
            );
            if accel.is_bda {
                // Only drop the original `load ptr` if NO other instruction (including
                // `@air.intersect` / `@air.reset_intersection_query`!) still uses `arg_val`.
                if let Some(dl) = accel.bda_dead_load_line {
                    let used_elsewhere = scoped_lines.iter().enumerate().any(|(i, &(l, s))| {
                        s == scope
                            && i != line_idx
                            && i != dl
                            && line_uses_llvm_value(l.trim_start(), &arg_val)
                    });
                    if !used_elsewhere {
                        dead_load_lines.insert(dl);
                    }
                }
                if let Some(src_ptr) = accel.bda_source_load_ptr {
                    IsNullLowering::BdaLoad(src_ptr)
                } else if let Some(src_val) = accel.bda_source_val {
                    IsNullLowering::BdaVal(src_val)
                } else {
                    IsNullLowering::BdaVal(arg_val)
                }
            } else {
                IsNullLowering::Constant(false)
            }
        };
        replacements.insert(line_idx, (lhs, lowering));
        any_change = true;
    }

    if !any_change {
        return Ok(None);
    }

    let mut out = String::with_capacity(ll.len() + 256);
    for (line_idx, &(line, _)) in scoped_lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("declare ") && has_air_rt_is_null(trimmed) {
            continue;
        }
        if dead_load_lines.contains(&line_idx) {
            continue;
        }
        if let Some((lhs, lowering)) = replacements.get(&line_idx) {
            if let Some(lhs) = lhs {
                let indent = &line[..line.len() - trimmed.len()];
                match lowering {
                    IsNullLowering::Constant(true) => {
                        out.push_str(&format!("{indent}{lhs} = or i1 true, true\n"));
                    }
                    IsNullLowering::Constant(false) => {
                        out.push_str(&format!("{indent}{lhs} = or i1 false, false\n"));
                    }
                    IsNullLowering::BdaLoad(src_ptr) => {
                        let tmp = format!("%__m2v.rq.is_null_bda.{line_idx}");
                        out.push_str(&format!(
                            "{indent}{tmp} = load i64, {src_ptr}, align 8\n\
                             {indent}{lhs} = icmp eq i64 {tmp}, 0\n"
                        ));
                    }
                    IsNullLowering::BdaVal(val) => {
                        out.push_str(&format!("{indent}{lhs} = icmp eq i64 {val}, 0\n"));
                    }
                }
            }
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    Ok(Some(out))
}

fn lower_air_intersect_calls(
    ll: &str,
    linked_callbacks: &[LinkedRayCallback],
    slot_base: u32,
    ift_abi_v2: bool,
    prim_data_enabled: bool,
    rt_curves_enabled: bool,
    rt_motion_enabled: bool,
) -> Result<Option<(String, u32)>, String> {
    if !has_air_intersect(ll) {
        return Ok(None);
    }

    let scoped_lines = llvm_line_scopes(ll);
    let descriptor_as_params = discover_descriptor_as_params(ll);
    let mut pending = Vec::<PendingCall>::new();
    let mut next_slot = slot_base;

    for (line_idx, &(line, scope)) in scoped_lines.iter().enumerate() {
        if scope == 0 {
            continue;
        }
        let trimmed = line.trim_start();
        let Some((lhs, rhs)) = trimmed.split_once(" = ") else {
            continue;
        };
        let Some(at_pos) = find_air_intersect_at(rhs) else {
            continue;
        };
        let Some(open_rel) = rhs[at_pos..].find('(') else {
            continue;
        };
        let open = at_pos + open_rel;
        let Some(close) = find_matching_paren(rhs, open) else {
            return Err(format!("malformed @air.intersect call: {trimmed}"));
        };
        let callee = &rhs[at_pos + 1..open];
        let Some(family) = AirIntersectionFamily::parse(callee)? else {
            continue;
        };
        let raw_arg_strs = split_top_level_commas(&rhs[open + 1..close]);
        let mut raw_args = Vec::with_capacity(raw_arg_strs.len());
        for a in raw_arg_strs {
            let parsed = split_typed_arg(a)
                .ok_or_else(|| format!("malformed operand {a:?} in @{callee}"))?;
            raw_args.push(parsed);
        }
        let expected = family.argument_count();
        if raw_args.len() != expected {
            return Err(format!(
                "AIR intersection call @{callee} has {} operands, expected {expected}",
                raw_args.len()
            ));
        }
        let (accel_ty, accel_val) = &raw_args[4];
        let accel = classify_accel_operand(
            &scoped_lines,
            scope,
            accel_ty,
            accel_val,
            &descriptor_as_params,
        );
        let table_idx = family.intersection_table_argument_index();
        let has_active_table = family.intersection_function_buffer
            || raw_args
                .get(table_idx)
                .is_some_and(|(_, table_val)| {
                    table_operand_is_non_null(&scoped_lines, scope, table_val)
                });
        let ordinal = pending.len();
        let air_result_type = extract_call_return_type(&rhs[..at_pos])
            .unwrap_or_else(|| family.llvm_result_type());
        let slot_id = next_slot;
        let inner_slot_id = if rt_motion_enabled && family.instance_motion {
            next_slot += 2;
            Some(slot_id + 1)
        } else {
            next_slot += 1;
            None
        };
        pending.push(PendingCall {
            scope,
            line_idx,
            result_var: lhs.trim().to_string(),
            air_result_type,
            lowered_result_type: lowered_result_type(&family),
            family,
            raw_args,
            helper_name: format!("__m2v.rq.query.{ordinal}"),
            accel_is_bda: accel.is_bda,
            bda_source_load_ptr: accel.bda_source_load_ptr,
            bda_source_val: accel.bda_source_val,
            bda_dead_load_line: accel.bda_dead_load_line,
            descriptor_as_slot: accel.descriptor_as_slot,
            has_active_table,
            reads_prim_data: false,
            slot_id,
            inner_slot_id,
        });
    }

    if pending.is_empty() {
        return Ok(None);
    }

    // Track aggregates flowing from lowered calls through phi/select/freeze/insertvalue so the
    // opaque pointer field (field 4) rewrites cleanly to i64 everywhere in that component.
    let mut lowered_aggregates: Vec<(usize, String, String, String)> = pending
        .iter()
        .map(|p| {
            (
                p.scope,
                p.result_var.clone(),
                p.air_result_type.clone(),
                p.lowered_result_type.clone(),
            )
        })
        .collect();
    loop {
        let mut discovered = Vec::new();
        for &(line, scope) in &scoped_lines {
            let Some((defined, instruction)) = line.trim_start().split_once(" = ") else {
                continue;
            };
            let defined = defined.trim();
            if !aggregate_preserving_instruction(instruction)
                || lowered_aggregates
                    .iter()
                    .any(|(s, r, _, _)| *s == scope && r == defined)
            {
                continue;
            }
            if let Some((_, _, air_ty, low_ty)) = lowered_aggregates.iter().find(|(s, r, air_ty, _)| {
                *s == scope && instruction.contains(air_ty) && line_uses_llvm_value(instruction, r)
            }) {
                discovered.push((scope, defined.to_string(), air_ty.clone(), low_ty.clone()));
            }
        }
        if discovered.is_empty() {
            break;
        }
        lowered_aggregates.extend(discovered);
    }

    // Field-4 (`OpaquePointer` / primitive_data) extractions:
    // - When `prim_data_enabled == false`, fold to `null` (and drop dead null-guarded branches) so
    //   existing translations stay byte-identical and never load from `null`.
    // - When `prim_data_enabled == true`, preserve the real 64-bit lookup address in field 4 and
    //   rewrite `extractvalue ..., 4` to `extractvalue` (`i64`) + `inttoptr`.
    let mut opaque_extractions: Vec<(usize, String)> = Vec::new();
    let mut opaque_extract_lines: HashSet<usize> = HashSet::new();
    let mut prim_data_extracts: HashMap<usize, (String, String, String, String)> = HashMap::new();
    let mut prim_data_scopes: HashSet<(usize, String)> = HashSet::new();
    for (line_idx, &(line, scope)) in scoped_lines.iter().enumerate() {
        let Some((defined, instruction)) = line.trim_start().split_once(" = ") else {
            continue;
        };
        let Some(rest) = instruction.strip_prefix("extractvalue ") else {
            continue;
        };
        if !rest.trim_end().ends_with(", 4") {
            continue;
        }
        if let Some((_, _, air_ty, low_ty)) = lowered_aggregates.iter().find(|(s, r, air_ty, _)| {
            *s == scope && rest.starts_with(air_ty) && line_uses_llvm_value(rest, r)
        }) {
            if prim_data_enabled {
                if let Some(after_ty) = rest.strip_prefix(air_ty.as_str()) {
                    if let Some(agg_val) = after_ty.trim().strip_suffix(", 4") {
                        let ptr_ty = struct_field_types(air_ty)
                            .and_then(|fields| fields.get(4).cloned())
                            .unwrap_or_else(|| "ptr addrspace(1)".to_string());
                        prim_data_extracts.insert(
                            line_idx,
                            (
                                defined.trim().to_string(),
                                low_ty.clone(),
                                agg_val.trim().to_string(),
                                ptr_ty,
                            ),
                        );
                        prim_data_scopes.insert((scope, air_ty.clone()));
                    }
                }
            } else {
                opaque_extractions.push((scope, defined.trim().to_string()));
                opaque_extract_lines.insert(line_idx);
            }
        }
    }
    for p in &mut pending {
        if prim_data_scopes.contains(&(p.scope, p.air_result_type.clone())) {
            p.reads_prim_data = true;
        }
    }
    let (mut null_drop_lines, null_replacements) =
        propagate_null_ptr_eliminations(&scoped_lines, &opaque_extractions);
    null_drop_lines.extend(opaque_extract_lines);

    let pending_by_line: HashMap<usize, usize> = pending
        .iter()
        .enumerate()
        .map(|(i, p)| (p.line_idx, i))
        .collect();
    let dead_load_lines: HashSet<usize> = pending
        .iter()
        .filter_map(|p| p.bda_dead_load_line)
        .collect();

    let mut out = String::with_capacity(ll.len() + 4096);
    for (line_idx, &(line, scope)) in scoped_lines.iter().enumerate() {
        let trimmed = line.trim_start();
        // Drop old `declare ... @air.intersect[.*](...)` declarations once lowered.
        if trimmed.starts_with("declare ") && has_air_intersect(trimmed) {
            continue;
        }
        if dead_load_lines.contains(&line_idx) || null_drop_lines.contains(&line_idx) {
            continue;
        }
        if let Some((lhs, low_ty, agg_val, ptr_ty)) = prim_data_extracts.get(&line_idx) {
            let indent = &line[..line.len() - trimmed.len()];
            out.push_str(&format!(
                "{indent}%__m2v.rq.prim_data.f4.{line_idx} = extractvalue {low_ty} {agg_val}, 4\n\
                 {indent}{lhs} = inttoptr i64 %__m2v.rq.prim_data.f4.{line_idx} to {ptr_ty}\n"
            ));
            continue;
        }
        if let Some(&pidx) = pending_by_line.get(&line_idx) {
            let p = &pending[pidx];
            let indent = &line[..line.len() - trimmed.len()];
            let mut call_args = Vec::with_capacity(p.raw_args.len());
            for (ai, (ty, val)) in p.raw_args.iter().enumerate() {
                if ai == 4 && p.accel_is_bda {
                    if let Some(src_ptr) = &p.bda_source_load_ptr {
                        let tmp = format!("%__m2v.rq.as_bda.{pidx}");
                        out.push_str(&format!(
                            "{indent}{tmp} = load i64, {src_ptr}, align 8\n"
                        ));
                        call_args.push(format!("i64 {tmp}"));
                    } else if let Some(src_val) = &p.bda_source_val {
                        call_args.push(format!("i64 {src_val}"));
                    } else {
                        call_args.push(format!("i64 {val}"));
                    }
                } else {
                    call_args.push(format!("{ty} {val}"));
                }
            }
            out.push_str(&format!(
                "{indent}{} = call {} @{}({})\n",
                p.result_var,
                p.lowered_result_type,
                p.helper_name,
                call_args.join(", ")
            ));
            continue;
        }

        let mut rewritten = line.to_string();
        for (s, v, repl) in &null_replacements {
            if *s == scope {
                rewritten = replace_llvm_value(&rewritten, v, repl);
            }
        }
        for (s, r, air_ty, low_ty) in &lowered_aggregates {
            if *s == scope && line_uses_llvm_value(&rewritten, r) && rewritten.contains(air_ty) {
                rewritten = rewritten.replace(air_ty, low_ty);
            }
        }
        out.push_str(&rewritten);
        out.push('\n');
    }

    let any_curve_used = rt_curves_enabled && pending.iter().any(|p| p.family.curve_data);
    let any_motion_used = rt_motion_enabled
        && pending
            .iter()
            .any(|p| p.family.primitive_motion || p.family.instance_motion);
    let any_prim_data_used = prim_data_enabled
        && pending.iter().any(|p| {
            p.reads_prim_data
                || (p.has_active_table
                    && linked_callbacks.iter().any(|cb| {
                        cb.param_roles
                            .contains(&CallbackParamRole::PrimitiveDataPtr)
                    }))
        });

    // Emit `@__m2v.rq.*` intrinsic declarations (only if not already present in module).
    append_rq_intrinsic_declarations(&mut out, ll);
    if any_prim_data_used {
        append_prim_data_address_support(&mut out);
    }
    if any_curve_used {
        append_curve_rt_support(&mut out);
    }
    if any_motion_used {
        let mut instances = false;
        for world in [false, true] {
            if pending.iter().any(|p| p.family.instance_motion && p.family.world_space_data == world) {
                super::ray_query_motion::append_motion_rt_support(&mut out, Some(world));
                instances = true;
            }
        }
        if !instances { super::ray_query_motion::append_motion_rt_support(&mut out, None); }
    }

    // Emit each structured ray-query helper function.
    for p in &pending {
        let helper = emit_ray_query_helper(
            p,
            linked_callbacks,
            ift_abi_v2,
            prim_data_enabled,
            rt_curves_enabled,
            rt_motion_enabled,
        )?;
        out.push_str(&helper);
    }

    Ok(Some((out, next_slot - slot_base)))
}

/// Transitively fold dead `bitcast`/`addrspacecast`/`getelementptr`/`load`/`store` operations
/// derived from null-substituted pointers (e.g. `primitive_data` before Wave 4 wiring) so dead
/// null-guarded branches never attempt to emit a load from `null`.
fn propagate_null_ptr_eliminations(
    scoped_lines: &[(&str, usize)],
    initial: &[(usize, String)],
) -> (HashSet<usize>, Vec<(usize, String, String)>) {
    if initial.is_empty() {
        return (HashSet::new(), Vec::new());
    }
    let mut null_ptrs: HashSet<(usize, String)> = initial.iter().cloned().collect();
    let mut drop_lines: HashSet<usize> = HashSet::new();
    let mut replacements: Vec<(usize, String, String)> = initial
        .iter()
        .map(|(s, v)| (*s, v.clone(), "null".to_string()))
        .collect();
    let mut replaced_vars: HashSet<(usize, String)> = initial.iter().cloned().collect();

    loop {
        let mut progressed = false;
        for (line_idx, &(line, scope)) in scoped_lines.iter().enumerate() {
            if scope == 0 || drop_lines.contains(&line_idx) {
                continue;
            }
            let trimmed = line.trim_start();
            if let Some((lhs_raw, rhs_raw)) = trimmed.split_once(" = ") {
                let lhs = lhs_raw.trim();
                let rhs = rhs_raw.trim();
                if rhs.starts_with("bitcast ")
                    || rhs.starts_with("addrspacecast ")
                    || rhs.starts_with("getelementptr ")
                {
                    let uses_null = null_ptrs
                        .iter()
                        .any(|(s, v)| *s == scope && line_uses_llvm_value(rhs, v));
                    if uses_null {
                        drop_lines.insert(line_idx);
                        if null_ptrs.insert((scope, lhs.to_string())) {
                            progressed = true;
                        }
                        if replaced_vars.insert((scope, lhs.to_string())) {
                            replacements.push((scope, lhs.to_string(), "null".to_string()));
                            progressed = true;
                        }
                    }
                } else if let Some(rest) = rhs.strip_prefix("load ") {
                    let rest = rest
                        .strip_prefix("volatile ")
                        .unwrap_or(rest)
                        .trim_start();
                    let parts = split_top_level_commas(rest);
                    if parts.len() >= 2 {
                        if let Some((_, ptr_val)) = split_typed_arg(parts[1]) {
                            if null_ptrs.contains(&(scope, ptr_val)) {
                                drop_lines.insert(line_idx);
                                if replaced_vars.insert((scope, lhs.to_string())) {
                                    replacements.push((
                                        scope,
                                        lhs.to_string(),
                                        llvm_zero_literal(parts[0]).to_string(),
                                    ));
                                    progressed = true;
                                }
                            }
                        }
                    }
                }
            } else if let Some(rest) = trimmed.strip_prefix("store ") {
                let rest = rest
                    .strip_prefix("volatile ")
                    .unwrap_or(rest)
                    .trim_start();
                let parts = split_top_level_commas(rest);
                if parts.len() >= 2 {
                    if let Some((_, ptr_val)) = split_typed_arg(parts[1]) {
                        if null_ptrs.contains(&(scope, ptr_val)) {
                            drop_lines.insert(line_idx);
                            progressed = true;
                        }
                    }
                }
            }
        }
        if !progressed {
            break;
        }
    }
    (drop_lines, replacements)
}

struct IqOpCall {
    lhs: Option<String>,
    op: String,
    has_instancing: bool,
    has_prim_motion: bool,
    has_inst_motion: bool,
    raw_args: Vec<(String, String)>,
    slot_id: u32,
    accel_is_bda: bool,
    bda_source_load_ptr: Option<String>,
    bda_source_val: Option<String>,
    descriptor_as_slot: Option<u32>,
    ret_ptr_ty: Option<String>,
}

fn parse_call_ptr_return_type(call_prefix: &str) -> String {
    if let Some(pos) = call_prefix.find("ptr") {
        let tail = call_prefix[pos..].trim();
        if tail.starts_with("ptr addrspace(") {
            if let Some(end) = tail.find(')') {
                return tail[..=end].to_string();
            }
        }
        return "ptr".to_string();
    }
    "ptr addrspace(1)".to_string()
}

fn parse_iq_callee(callee: &str) -> Option<(String, bool, bool, bool, bool)> {
    let rest = callee.strip_prefix("air.")?;
    let marker = rest.find("_intersection_query")?;
    let op = &rest[..marker];
    let after = &rest[marker + "_intersection_query".len()..];
    if !after.is_empty() && !after.starts_with('.') {
        return None;
    }
    let tags = after.strip_prefix('.').unwrap_or("");
    let has_instancing = tags
        .split('.')
        .any(|t| matches!(t, "instancing" | "multi_level_instancing"));
    let has_prim_motion = tags.split('.').any(|t| t == "primitive_motion");
    let has_inst_motion = tags.split('.').any(|t| t == "instance_motion");
    let has_curve_data = tags.split('.').any(|t| t == "curve_data");
    Some((
        op.to_string(),
        has_instancing,
        has_prim_motion,
        has_inst_motion,
        has_curve_data,
    ))
}

fn resolve_iq_slot(
    scoped_lines: &[(&str, usize)],
    scope: usize,
    q_val: &str,
    alloc_slots: &HashMap<(usize, String), u32>,
) -> Option<u32> {
    let mut cur = q_val.trim().to_string();
    for _ in 0..8 {
        if let Some(&slot) = alloc_slots.get(&(scope, cur.clone())) {
            return Some(slot);
        }
        if !cur.starts_with('%') {
            return None;
        }
        let def_rhs = scoped_lines.iter().find_map(|&(line, s)| {
            if s != scope {
                return None;
            }
            let (lhs, rhs) = line.trim_start().split_once(" = ")?;
            (lhs.trim() == cur).then_some(rhs.trim())
        })?;
        if let Some(rest) = def_rhs
            .strip_prefix("bitcast ")
            .or_else(|| def_rhs.strip_prefix("addrspacecast "))
        {
            if let Some((src, _)) = rest.split_once(" to ") {
                if let Some((_, next_val)) = split_typed_arg(src) {
                    cur = next_val;
                    continue;
                }
            }
        }
        return None;
    }
    None
}

fn lower_air_intersection_queries(
    ll: &str,
    slot_base: u32,
    prim_data_enabled: bool,
    rt_curves_enabled: bool,
    rt_motion_enabled: bool,
) -> Result<Option<String>, String> {
    if !ll.contains("_intersection_query") {
        return Ok(None);
    }

    let scoped_lines = llvm_line_scopes(ll);
    let descriptor_as_params = discover_descriptor_as_params(ll);

    // Pass 1: discover every `allocate_intersection_query` -> unique slot_id per function scope.
    let mut alloc_slots: HashMap<(usize, String), u32> = HashMap::new();
    let mut scope_slots: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut next_slot = slot_base;
    let mut ops_by_line: HashMap<usize, IqOpCall> = HashMap::new();
    let mut null_ptr_vars: Vec<(usize, String)> = Vec::new();
    let mut dead_load_lines: HashSet<usize> = HashSet::new();
    let mut commit_aabb_slots: Vec<u32> = Vec::new();
    let mut commit_curve_slots: Vec<u32> = Vec::new();
    let mut prim_data_slots: HashSet<u32> = HashSet::new();
    let mut curve_slots: HashSet<u32> = HashSet::new();
    let mut motion_prim_slots: HashSet<u32> = HashSet::new();
    let mut motion_inst_slots: HashSet<u32> = HashSet::new();
    let mut iq_world_slots: HashSet<u32> = HashSet::new();
    let mut slot_has_instancing: HashMap<u32, bool> = HashMap::new();
    let mut iq_prim_helpers: Vec<(u32, bool, bool)> = Vec::new();
    let mut iq_curve_next_helpers: Vec<(u32, bool)> = Vec::new();

    for (line_idx, &(line, scope)) in scoped_lines.iter().enumerate() {
        if scope == 0 {
            continue;
        }
        let trimmed = line.trim_start();
        let (lhs, call_part) = if let Some((l, r)) = trimmed.split_once(" = ") {
            (Some(l.trim().to_string()), r.trim())
        } else {
            (None, trimmed)
        };
        let Some(at_pos) = call_part.find("@air.") else {
            continue;
        };
        let Some(open_rel) = call_part[at_pos..].find('(') else {
            continue;
        };
        let open = at_pos + open_rel;
        let callee = &call_part[at_pos + 1..open];
        let Some((op, has_instancing, has_prim_motion, has_inst_motion, has_curve_data)) =
            parse_iq_callee(callee)
        else {
            continue;
        };
        let Some(close) = find_matching_paren(call_part, open) else {
            return Err(format!("malformed @{callee} call: {trimmed}"));
        };
        let raw_arg_strs = split_top_level_commas(&call_part[open + 1..close]);
        let mut raw_args = Vec::with_capacity(raw_arg_strs.len());
        for a in raw_arg_strs {
            let parsed = split_typed_arg(a)
                .ok_or_else(|| format!("malformed operand {a:?} in @{callee}"))?;
            raw_args.push(parsed);
        }

        if op == "allocate" {
            let var = lhs
                .clone()
                .ok_or_else(|| format!("@{callee} missing result SSA value"))?;
            let slot_id = next_slot;
            next_slot += 1;
            alloc_slots.insert((scope, var), slot_id);
            scope_slots.entry(scope).or_default().push(slot_id);
            if has_instancing {
                slot_has_instancing.insert(slot_id, true);
            }
            if rt_curves_enabled && has_curve_data {
                curve_slots.insert(slot_id);
            }
            if rt_motion_enabled && has_prim_motion {
                motion_prim_slots.insert(slot_id);
            }
            if rt_motion_enabled && has_inst_motion {
                motion_inst_slots.insert(slot_id);
            }
            ops_by_line.insert(
                line_idx,
                IqOpCall {
                    lhs,
                    op,
                    has_instancing,
                    has_prim_motion,
                    has_inst_motion,
                    raw_args,
                    slot_id,
                    accel_is_bda: false,
                    bda_source_load_ptr: None,
                    bda_source_val: None,
                    descriptor_as_slot: None,
                    ret_ptr_ty: None,
                },
            );
            continue;
        }

        let q_val = raw_args
            .first()
            .map(|(_, v)| v.as_str())
            .ok_or_else(|| format!("@{callee} missing query handle operand"))?;
        let slot_id = resolve_iq_slot(&scoped_lines, scope, q_val, &alloc_slots)
            .ok_or_else(|| format!("@{callee} references untracked query handle {q_val}"))?;
        if has_instancing {
            slot_has_instancing.insert(slot_id, true);
        }
        if rt_curves_enabled && has_curve_data {
            curve_slots.insert(slot_id);
        }
        if rt_motion_enabled && has_prim_motion {
            motion_prim_slots.insert(slot_id);
        }
        if rt_motion_enabled && has_inst_motion {
            motion_inst_slots.insert(slot_id);
        }
        if matches!(
            op.as_str(),
            "get_candidate_object_to_world_transform"
                | "get_committed_object_to_world_transform"
                | "get_candidate_world_to_object_transform"
                | "get_committed_world_to_object_transform"
        ) {
            iq_world_slots.insert(slot_id);
        }

        let mut accel_is_bda = false;
        let mut bda_source_load_ptr = None;
        let mut bda_source_val = None;
        let mut descriptor_as_slot = None;
        let mut ret_ptr_ty = None;
        if op == "reset" {
            if raw_args.len() < 12 {
                return Err(format!(
                    "@{callee} has {} operands, expected >= 12",
                    raw_args.len()
                ));
            }
            let (accel_ty, accel_val) = &raw_args[5];
            let accel = classify_accel_operand(
                &scoped_lines,
                scope,
                accel_ty,
                accel_val,
                &descriptor_as_params,
            );
            accel_is_bda = accel.is_bda;
            bda_source_load_ptr = accel.bda_source_load_ptr;
            bda_source_val = accel.bda_source_val;
            descriptor_as_slot = accel.descriptor_as_slot;
            if let Some(dl) = accel.bda_dead_load_line {
                dead_load_lines.insert(dl);
            }
        } else if op == "next" {
            if rt_curves_enabled
                && (has_curve_data || curve_slots.contains(&slot_id))
                && !motion_prim_slots.contains(&slot_id)
                && !motion_inst_slots.contains(&slot_id)
            {
                curve_slots.insert(slot_id);
                let k = (slot_id, has_instancing);
                if !iq_curve_next_helpers.contains(&k) {
                    iq_curve_next_helpers.push(k);
                }
            }
        } else if op == "commit_bounding_box_intersection" {
            if !commit_aabb_slots.contains(&slot_id) {
                commit_aabb_slots.push(slot_id);
            }
        } else if op == "commit_curve_intersection" {
            if rt_curves_enabled {
                curve_slots.insert(slot_id);
                if !commit_curve_slots.contains(&slot_id) {
                    commit_curve_slots.push(slot_id);
                }
            }
        } else if matches!(
            op.as_str(),
            "get_candidate_primitive_data" | "get_committed_primitive_data"
        ) {
            if prim_data_enabled {
                let used = lhs.as_ref().is_some_and(|name| {
                    scoped_lines.iter().enumerate().any(|(index, &(line, owner))| {
                        owner == scope && index != line_idx && line.contains(name) && line_uses_llvm_value(line, name)
                    })
                });
                if used {
                    prim_data_slots.insert(slot_id);
                    ret_ptr_ty = Some(parse_call_ptr_return_type(&call_part[..at_pos]));
                    let helper_key = (slot_id, op == "get_committed_primitive_data", has_instancing);
                    if !iq_prim_helpers.contains(&helper_key) {
                        iq_prim_helpers.push(helper_key);
                    }
                }
            } else if let Some(ref var) = lhs {
                null_ptr_vars.push((scope, var.clone()));
            }
        }

        ops_by_line.insert(
            line_idx,
            IqOpCall {
                lhs,
                op,
                has_instancing,
                has_prim_motion,
                has_inst_motion,
                raw_args,
                slot_id,
                accel_is_bda,
                bda_source_load_ptr,
                bda_source_val,
                descriptor_as_slot,
                ret_ptr_ty,
            },
        );
    }

    if ops_by_line.is_empty() {
        return Ok(None);
    }

    // Assign dedicated secondary RayQueryKHR slots for `instance_motion` IQ handles.
    let mut iq_inner_slots: HashMap<u32, u32> = HashMap::new();
    for &slot in &motion_inst_slots {
        let inner = next_slot;
        next_slot += 1;
        iq_inner_slots.insert(slot, inner);
    }
    let motion_any_slots: HashSet<u32> = motion_prim_slots
        .union(&motion_inst_slots)
        .copied()
        .collect();
    iq_curve_next_helpers.retain(|(s, _)| !motion_any_slots.contains(s));

    let (null_drop_lines, null_replacements) =
        propagate_null_ptr_eliminations(&scoped_lines, &null_ptr_vars);

    let front_face_slots: HashSet<_> = ops_by_line.values()
        .filter(|call| call.lhs.is_some() && matches!(call.op.as_str(),
            "is_candidate_triangle_front_facing" | "is_committed_triangle_front_facing"))
        .map(|call| call.slot_id)
        .collect();
    // Track first basic-block entry line for each scope that needs `%__m2v.rq.cw.<slot>` allocas.
    let mut entry_inserted: HashSet<usize> = HashSet::new();
    let mut out = String::with_capacity(ll.len() + 4096);

    for (line_idx, &(line, scope)) in scoped_lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("declare ") && trimmed.contains("_intersection_query") {
            continue;
        }
        if dead_load_lines.contains(&line_idx) || null_drop_lines.contains(&line_idx) {
            continue;
        }

        // Insert per-slot allocas right after the entry label.
        if scope != 0
            && !entry_inserted.contains(&scope)
            && !trimmed.starts_with("define ")
            && trimmed.ends_with(':')
            && !trimmed.starts_with(';')
        {
            out.push_str(line);
            out.push('\n');
            if let Some(slots) = scope_slots.get(&scope) {
                for &slot in slots {
                    let has_mot = motion_any_slots.contains(&slot);
                    let has_im = motion_inst_slots.contains(&slot);
                    let has_curve = curve_slots.contains(&slot);
                    if front_face_slots.contains(&slot) || has_mot {
                        out.push_str(&format!(
                            "  %__m2v.rq.cw.{slot} = alloca i32, align 4\n\
                             \x20 store i32 1, ptr %__m2v.rq.cw.{slot}, align 4\n"
                        ));
                    }
                    if prim_data_slots.contains(&slot) || has_curve || has_mot {
                        out.push_str(&format!(
                            "  %__m2v.rq.as_root.{slot} = alloca i64, align 8\n\
                             \x20 store i64 0, ptr %__m2v.rq.as_root.{slot}, align 8\n"
                        ));
                    }
                    if has_curve {
                        out.push_str(&format!(
                            "  %__m2v.rq.iq_cand_is_curve.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_cand_is_curve.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_cand_t.{slot} = alloca float, align 4\n\
                             \x20 store float 0.000000e+00, ptr %__m2v.rq.iq_cand_t.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_cand_u.{slot} = alloca float, align 4\n\
                             \x20 store float 0.000000e+00, ptr %__m2v.rq.iq_cand_u.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_cand_seg.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_cand_seg.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_comm_is_curve.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_comm_is_curve.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_comm_u.{slot} = alloca float, align 4\n\
                             \x20 store float 0.000000e+00, ptr %__m2v.rq.iq_comm_u.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_comm_seg.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_comm_seg.{slot}, align 4\n"
                        ));
                    }
                    if has_mot {
                        out.push_str(&format!(
                            "  %__m2v.rq.iq_mtime.{slot} = alloca float, align 4\n\
                             \x20 store float 0.000000e+00, ptr %__m2v.rq.iq_mtime.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_cull.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_cull.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_cand_kind.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_cand_kind.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_cand_mt.{slot} = alloca float, align 4\n\
                             \x20 store float 0.000000e+00, ptr %__m2v.rq.iq_cand_mt.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_cand_bary.{slot} = alloca <2 x float>, align 8\n\
                             \x20 store <2 x float> zeroinitializer, ptr %__m2v.rq.iq_cand_bary.{slot}, align 8\n\
                             \x20 %__m2v.rq.iq_cand_ff.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_cand_ff.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_cand_prim.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_cand_prim.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_cand_geom.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_cand_geom.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_comm_kind.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_comm_kind.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_comm_prim.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_comm_prim.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_comm_geom.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_comm_geom.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_comm_inst.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_comm_inst.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_comm_uid.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_comm_uid.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_comm_bary.{slot} = alloca <2 x float>, align 8\n\
                             \x20 store <2 x float> zeroinitializer, ptr %__m2v.rq.iq_comm_bary.{slot}, align 8\n\
                             \x20 %__m2v.rq.iq_comm_ff.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_comm_ff.{slot}, align 4\n"
                        ));
                    }
                    if has_im {
                        out.push_str(&format!(
                            "  %__m2v.rq.iq_flags.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_flags.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_header.{slot} = alloca {MOTION_HEADER}, align 8\n\
                             \x20 store {MOTION_HEADER} zeroinitializer, ptr %__m2v.rq.iq_header.{slot}, align 8\n\
                             \x20 %__m2v.rq.iq_mtlas.{slot} = alloca i64, align 8\n\
                             \x20 store i64 0, ptr %__m2v.rq.iq_mtlas.{slot}, align 8\n\
                             \x20 %__m2v.rq.iq_in_act.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_in_act.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_in_cw.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_in_cw.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_in_cull.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_in_cull.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_in_cslot.{slot} = alloca i64, align 8\n\
                             \x20 store i64 0, ptr %__m2v.rq.iq_in_cslot.{slot}, align 8\n\
                             \x20 %__m2v.rq.iq_cand_inst.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_cand_inst.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_cand_uid.{slot} = alloca i32, align 4\n\
                             \x20 store i32 0, ptr %__m2v.rq.iq_cand_uid.{slot}, align 4\n\
                             \x20 %__m2v.rq.iq_cand_ro.{slot} = alloca <3 x float>, align 16\n\
                             \x20 store <3 x float> zeroinitializer, ptr %__m2v.rq.iq_cand_ro.{slot}, align 16\n\
                             \x20 %__m2v.rq.iq_cand_rd.{slot} = alloca <3 x float>, align 16\n\
                             \x20 store <3 x float> zeroinitializer, ptr %__m2v.rq.iq_cand_rd.{slot}, align 16\n"
                        ));
                        if iq_world_slots.contains(&slot) {
                            for c in 0..4 {
                                out.push_str(&format!(
                                    "  %__m2v.rq.iq_cand_w2o_{c}.{slot} = alloca <3 x float>, align 16\n\
                                     \x20 %__m2v.rq.iq_cand_o2w_{c}.{slot} = alloca <3 x float>, align 16\n\
                                     \x20 %__m2v.rq.iq_comm_w2o_{c}.{slot} = alloca <3 x float>, align 16\n\
                                     \x20 %__m2v.rq.iq_comm_o2w_{c}.{slot} = alloca <3 x float>, align 16\n"
                                ));
                            }
                        }
                    }
                }
            }
            entry_inserted.insert(scope);
            continue;
        }

        if let Some(call) = ops_by_line.get(&line_idx) {
            let indent = &line[..line.len() - trimmed.len()];
            let slot = call.slot_id;
            let pfx = format!("__m2v.iq.{line_idx}");
            let has_mot = motion_any_slots.contains(&slot);
            let has_im = motion_inst_slots.contains(&slot);
            match call.op.as_str() {
                "allocate" | "deallocate" => {
                    // Handled by slot allocation.
                }
                "get_candidate_primitive_data" | "get_committed_primitive_data" => {
                    if prim_data_enabled && call.ret_ptr_ty.is_some() {
                        if let Some(ref lhs) = call.lhs {
                            let is_comm = call.op == "get_committed_primitive_data";
                            let kind_tag = if is_comm { "comm" } else { "cand" };
                            let inst_tag = if call.has_instancing { 1 } else { 0 };
                            let ptr_ty = call
                                .ret_ptr_ty
                                .as_deref()
                                .unwrap_or("ptr addrspace(1)");
                            if has_mot {
                                out.push_str(&format!(
                                    "{indent}%{pfx}.root = load i64, ptr %__m2v.rq.as_root.{slot}, align 8\n"
                                ));
                                if is_comm {
                                    out.push_str(&format!(
                                        "{indent}%{pfx}.ck = load i32, ptr %__m2v.rq.iq_comm_kind.{slot}, align 4\n\
                                         {indent}%{pfx}.cp = load i32, ptr %__m2v.rq.iq_comm_prim.{slot}, align 4\n\
                                         {indent}%{pfx}.cg = load i32, ptr %__m2v.rq.iq_comm_geom.{slot}, align 4\n\
                                         {indent}%{pfx}.ci = load i32, ptr %__m2v.rq.iq_comm_inst.{slot}, align 4\n\
                                         {indent}%__m2v.rq.prim_data.iq.{line_idx} = call i64 @__m2v.rq.query.iq_prim_mot.{kind_tag}.{slot}.{inst_tag}(i64 %{pfx}.root, i32 %{pfx}.ck, i32 %{pfx}.cg, i32 %{pfx}.cp, i32 %{pfx}.ci)\n\
                                         {indent}{lhs} = inttoptr i64 %__m2v.rq.prim_data.iq.{line_idx} to {ptr_ty}\n"
                                    ));
                                } else {
                                    out.push_str(&format!(
                                        "{indent}%{pfx}.ck = load i32, ptr %__m2v.rq.iq_cand_kind.{slot}, align 4\n\
                                         {indent}%{pfx}.cp = load i32, ptr %__m2v.rq.iq_cand_prim.{slot}, align 4\n\
                                         {indent}%{pfx}.cg = load i32, ptr %__m2v.rq.iq_cand_geom.{slot}, align 4\n"
                                    ));
                                    let ci_val = if has_im {
                                        out.push_str(&format!(
                                            "{indent}%{pfx}.ci = load i32, ptr %__m2v.rq.iq_cand_inst.{slot}, align 4\n"
                                        ));
                                        format!("%{pfx}.ci")
                                    } else {
                                        "0".to_string()
                                    };
                                    out.push_str(&format!(
                                        "{indent}%__m2v.rq.prim_data.iq.{line_idx} = call i64 @__m2v.rq.query.iq_prim_mot.{kind_tag}.{slot}.{inst_tag}(i64 %{pfx}.root, i32 %{pfx}.ck, i32 %{pfx}.cg, i32 %{pfx}.cp, i32 {ci_val})\n\
                                         {indent}{lhs} = inttoptr i64 %__m2v.rq.prim_data.iq.{line_idx} to {ptr_ty}\n"
                                    ));
                                }
                            } else {
                                out.push_str(&format!(
                                    "{indent}%{pfx}.root = load i64, ptr %__m2v.rq.as_root.{slot}, align 8\n\
                                     {indent}%__m2v.rq.prim_data.iq.{line_idx} = call i64 @__m2v.rq.query.iq_prim.{kind_tag}.{slot}.{inst_tag}(i64 %{pfx}.root)\n\
                                     {indent}{lhs} = inttoptr i64 %__m2v.rq.prim_data.iq.{line_idx} to {ptr_ty}\n"
                                ));
                            }
                        }
                    }
                }
                "reset" => {
                    let orig = &call.raw_args[1].1;
                    let dir = &call.raw_args[2].1;
                    let tmin = &call.raw_args[3].1;
                    let tmax = &call.raw_args[4].1;
                    let mut cur = 6usize;
                    let mask = if call.has_instancing {
                        let m = call.raw_args[cur].1.clone();
                        cur += 1;
                        m
                    } else {
                        "255".to_string()
                    };
                    let mtime_val = if call.has_prim_motion || call.has_inst_motion {
                        let mt = call.raw_args[cur].1.clone();
                        cur += 1;
                        Some(mt)
                    } else {
                        None
                    };
                    let winding_val = &call.raw_args[cur].1;
                    let tri_cull_val = &call.raw_args[cur + 1].1;
                    let op_cull_val = &call.raw_args[cur + 3].1;
                    let force_op_val = &call.raw_args[cur + 4].1;
                    let (accept_ty, accept_val) = call
                        .raw_args
                        .last()
                        .ok_or_else(|| "reset_intersection_query missing accept_any".to_string())?;

                    if accept_ty == "i1" {
                        out.push_str(&format!(
                            "{indent}%{pfx}.accept = select i1 {accept_val}, i1 true, i1 false\n"
                        ));
                    } else {
                        out.push_str(&format!(
                            "{indent}%{pfx}.accept = icmp ne {accept_ty} {accept_val}, 0\n"
                        ));
                    }
                    // Metal winding::clockwise == 0, winding::counterclockwise == 1;
                    // Vulkan RayQuery front face is CCW, so invert when winding == CW (0).
                    out.push_str(&format!("{indent}%{pfx}.cw = icmp eq i32 {winding_val}, 0\n"));
                    if front_face_slots.contains(&slot) || has_mot {
                        out.push_str(&format!("{indent}%{pfx}.cw_i32 = zext i1 %{pfx}.cw to i32\n{indent}store i32 %{pfx}.cw_i32, ptr %__m2v.rq.cw.{slot}, align 4\n"));
                    }
                    out.push_str(&format!(
                        "{indent}%{pfx}.cf_req = icmp eq i32 {tri_cull_val}, 1\n\
                         {indent}%{pfx}.cb_req = icmp eq i32 {tri_cull_val}, 2\n\
                         {indent}%{pfx}.vk_cf = select i1 %{pfx}.cw, i1 %{pfx}.cb_req, i1 %{pfx}.cf_req\n\
                         {indent}%{pfx}.vk_cb = select i1 %{pfx}.cw, i1 %{pfx}.cf_req, i1 %{pfx}.cb_req\n\
                         {indent}%{pfx}.f_cf = select i1 %{pfx}.vk_cf, i32 32, i32 0\n\
                         {indent}%{pfx}.f_cb = select i1 %{pfx}.vk_cb, i32 16, i32 0\n\
                         {indent}%{pfx}.f0 = or i32 %{pfx}.f_cf, %{pfx}.f_cb\n\
                         {indent}%{pfx}.c_op = icmp eq i32 {op_cull_val}, 1\n\
                         {indent}%{pfx}.c_nop = icmp eq i32 {op_cull_val}, 2\n\
                         {indent}%{pfx}.f_co = select i1 %{pfx}.c_op, i32 64, i32 0\n\
                         {indent}%{pfx}.f_cn = select i1 %{pfx}.c_nop, i32 128, i32 0\n\
                         {indent}%{pfx}.f1 = or i32 %{pfx}.f0, %{pfx}.f_co\n\
                         {indent}%{pfx}.f2 = or i32 %{pfx}.f1, %{pfx}.f_cn\n\
                         {indent}%{pfx}.f_op = icmp eq i32 {force_op_val}, 1\n\
                         {indent}%{pfx}.f_nop = icmp eq i32 {force_op_val}, 2\n\
                         {indent}%{pfx}.f_fo = select i1 %{pfx}.f_op, i32 1, i32 0\n\
                         {indent}%{pfx}.f_fn = select i1 %{pfx}.f_nop, i32 2, i32 0\n\
                         {indent}%{pfx}.f3 = or i32 %{pfx}.f2, %{pfx}.f_fo\n\
                         {indent}%{pfx}.f4 = or i32 %{pfx}.f3, %{pfx}.f_fn\n\
                         {indent}%{pfx}.f_term = select i1 %{pfx}.accept, i32 4, i32 0\n\
                         {indent}%{pfx}.flags = or i32 %{pfx}.f4, %{pfx}.f_term\n"
                    ));
                    if has_mot {
                        let mt_str = mtime_val.as_deref().unwrap_or("0.000000e+00");
                        out.push_str(&format!(
                            "{indent}store float {mt_str}, ptr %__m2v.rq.iq_mtime.{slot}, align 4\n\
                             {indent}store i32 {tri_cull_val}, ptr %__m2v.rq.iq_cull.{slot}, align 4\n\
                             {indent}store i32 0, ptr %__m2v.rq.iq_cand_kind.{slot}, align 4\n\
                             {indent}store i32 0, ptr %__m2v.rq.iq_comm_kind.{slot}, align 4\n"
                        ));
                    }
                    let need_as_root = prim_data_slots.contains(&slot) || curve_slots.contains(&slot) || has_mot;
                    let root_val = if call.accel_is_bda {
                        if let Some(src_ptr) = &call.bda_source_load_ptr {
                            let tmp = format!("%{pfx}.as_bda");
                            out.push_str(&format!(
                                "{indent}{tmp} = load i64, {src_ptr}, align 8\n"
                            ));
                            tmp
                        } else if let Some(src_val) = &call.bda_source_val {
                            src_val.clone()
                        } else {
                            call.raw_args[5].1.clone()
                        }
                    } else if need_as_root {
                        if let Some(as_slot) = call.descriptor_as_slot {
                            out.push_str(&format!(
                                "{indent}%{pfx}.as_root = call i64 @__m2v.rq.slot_as_bda(i32 {as_slot})\n"
                            ));
                            format!("%{pfx}.as_root")
                        } else {
                            "0".to_string()
                        }
                    } else {
                        "0".to_string()
                    };
                    if need_as_root {
                        out.push_str(&format!(
                            "{indent}%{pfx}.root_slot = call i64 @__m2v.rq.query.root_slot(i64 {root_val})\n{indent}store i64 %{pfx}.root_slot, ptr %__m2v.rq.as_root.{slot}, align 8\n"
                        ));
                    }
                    let outer_flags_expr = if has_im {
                        out.push_str(&format!(
                            "{indent}store i32 %{pfx}.flags, ptr %__m2v.rq.iq_flags.{slot}, align 4\n\
                             {indent}store i32 0, ptr %__m2v.rq.iq_in_act.{slot}, align 4\n\
                             {indent}%{pfx}.mtlas = call i64 @__m2v.rq.query.motion_check_tlas_slot(i64 %{pfx}.root_slot)\n\
                             {indent}%{pfx}.header = call {MOTION_HEADER} @__m2v.rq.query.motion_read_header(i64 %{pfx}.mtlas)\n\
                             {indent}store {MOTION_HEADER} %{pfx}.header, ptr %__m2v.rq.iq_header.{slot}, align 8\n\
                             {indent}store i64 %{pfx}.mtlas, ptr %__m2v.rq.iq_mtlas.{slot}, align 8\n\
                             {indent}%{pfx}.is_mt = icmp ne i64 %{pfx}.mtlas, 0\n\
                             {indent}%{pfx}.out_flags = select i1 %{pfx}.is_mt, i32 0, i32 %{pfx}.flags\n"
                        ));
                        format!("%{pfx}.out_flags")
                    } else {
                        format!("%{pfx}.flags")
                    };
                    if call.accel_is_bda {
                        out.push_str(&format!(
                            "{indent}call void @__m2v.rq.init.bda(i32 {slot}, i64 {root_val}, i32 {outer_flags_expr}, i32 {mask}, <3 x float> {orig}, float {tmin}, <3 x float> {dir}, float {tmax})\n"
                        ));
                    } else {
                        let as_val = &call.raw_args[5].1;
                        out.push_str(&format!(
                            "{indent}call void @__m2v.rq.init(i32 {slot}, ptr addrspace(1) {as_val}, i32 {outer_flags_expr}, i32 {mask}, <3 x float> {orig}, float {tmin}, <3 x float> {dir}, float {tmax})\n"
                        ));
                    }
                    if curve_slots.contains(&slot) {
                        out.push_str(&format!(
                            "{indent}store i32 0, ptr %__m2v.rq.iq_cand_is_curve.{slot}, align 4\n\
                             {indent}store i32 0, ptr %__m2v.rq.iq_comm_is_curve.{slot}, align 4\n"
                        ));
                    }
                }
                "next" => {
                    if has_mot {
                        let mot_ret_ty = iq_motion_next_ret_type(has_im && iq_world_slots.contains(&slot));
                        out.push_str(&format!(
                            "{indent}%{pfx}.root = load i64, ptr %__m2v.rq.as_root.{slot}, align 8\n\
                             {indent}%{pfx}.mtime = load float, ptr %__m2v.rq.iq_mtime.{slot}, align 4\n\
                             {indent}%{pfx}.cw32 = load i32, ptr %__m2v.rq.cw.{slot}, align 4\n\
                             {indent}%{pfx}.cw = icmp ne i32 %{pfx}.cw32, 0\n\
                             {indent}%{pfx}.cull = load i32, ptr %__m2v.rq.iq_cull.{slot}, align 4\n"
                        ));
                        if has_im {
                            out.push_str(&format!(
                                "{indent}%{pfx}.fl = load i32, ptr %__m2v.rq.iq_flags.{slot}, align 4\n\
                                 {indent}%{pfx}.header = load {MOTION_HEADER}, ptr %__m2v.rq.iq_header.{slot}, align 8\n\
                                 {indent}%{pfx}.mtlas = load i64, ptr %__m2v.rq.iq_mtlas.{slot}, align 8\n\
                                 {indent}%{pfx}.in_act = load i32, ptr %__m2v.rq.iq_in_act.{slot}, align 4\n\
                                 {indent}%{pfx}.in_cw = load i32, ptr %__m2v.rq.iq_in_cw.{slot}, align 4\n\
                                 {indent}%{pfx}.in_cull = load i32, ptr %__m2v.rq.iq_in_cull.{slot}, align 4\n\
                                 {indent}%{pfx}.in_cslot = load i64, ptr %__m2v.rq.iq_in_cslot.{slot}, align 8\n\
                                 {indent}%{pfx}.ci = load i32, ptr %__m2v.rq.iq_cand_inst.{slot}, align 4\n\
                                 {indent}%{pfx}.cu = load i32, ptr %__m2v.rq.iq_cand_uid.{slot}, align 4\n\
                                 {indent}%{pfx}.mres = call {mot_ret_ty} @__m2v.rq.query.iq_next_motion.{slot}(i64 %{pfx}.root, float %{pfx}.mtime, i1 %{pfx}.cw, i32 %{pfx}.cull, i32 %{pfx}.fl, i64 %{pfx}.mtlas, {MOTION_HEADER} %{pfx}.header, i32 %{pfx}.in_act, i32 %{pfx}.in_cw, i32 %{pfx}.in_cull, i64 %{pfx}.in_cslot, i32 %{pfx}.ci, i32 %{pfx}.cu)\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}%{pfx}.mres = call {mot_ret_ty} @__m2v.rq.query.iq_next_motion.{slot}(i64 %{pfx}.root, float %{pfx}.mtime, i1 %{pfx}.cw, i32 %{pfx}.cull, i32 0, i64 0, {MOTION_HEADER} zeroinitializer, i32 0, i32 0, i32 0, i64 0, i32 0, i32 0)\n"
                            ));
                        }
                        out.push_str(&format!(
                            "{indent}%{pfx}.more = extractvalue {mot_ret_ty} %{pfx}.mres, 0\n\
                             {indent}%{pfx}.ck = extractvalue {mot_ret_ty} %{pfx}.mres, 5\n\
                             {indent}%{pfx}.ct = extractvalue {mot_ret_ty} %{pfx}.mres, 6\n\
                             {indent}%{pfx}.cb = extractvalue {mot_ret_ty} %{pfx}.mres, 7\n\
                             {indent}%{pfx}.cf = extractvalue {mot_ret_ty} %{pfx}.mres, 8\n\
                             {indent}%{pfx}.cp = extractvalue {mot_ret_ty} %{pfx}.mres, 9\n\
                             {indent}%{pfx}.cg = extractvalue {mot_ret_ty} %{pfx}.mres, 10\n\
                             {indent}store i32 %{pfx}.ck, ptr %__m2v.rq.iq_cand_kind.{slot}, align 4\n\
                             {indent}store float %{pfx}.ct, ptr %__m2v.rq.iq_cand_mt.{slot}, align 4\n\
                             {indent}store <2 x float> %{pfx}.cb, ptr %__m2v.rq.iq_cand_bary.{slot}, align 8\n\
                             {indent}store i32 %{pfx}.cf, ptr %__m2v.rq.iq_cand_ff.{slot}, align 4\n\
                             {indent}store i32 %{pfx}.cp, ptr %__m2v.rq.iq_cand_prim.{slot}, align 4\n\
                             {indent}store i32 %{pfx}.cg, ptr %__m2v.rq.iq_cand_geom.{slot}, align 4\n"
                        ));
                        if curve_slots.contains(&slot) {
                            out.push_str(&format!(
                                "{indent}%{pfx}.cu_f = extractvalue {mot_ret_ty} %{pfx}.mres, 11\n\
                                 {indent}%{pfx}.isc = icmp eq i32 %{pfx}.ck, 3\n\
                                 {indent}%{pfx}.isc32 = zext i1 %{pfx}.isc to i32\n\
                                 {indent}store i32 %{pfx}.isc32, ptr %__m2v.rq.iq_cand_is_curve.{slot}, align 4\n\
                                 {indent}store float %{pfx}.ct, ptr %__m2v.rq.iq_cand_t.{slot}, align 4\n\
                                 {indent}store float %{pfx}.cu_f, ptr %__m2v.rq.iq_cand_u.{slot}, align 4\n\
                                 {indent}store i32 %{pfx}.cp, ptr %__m2v.rq.iq_cand_seg.{slot}, align 4\n"
                            ));
                        }
                        if has_im {
                            out.push_str(&format!(
                                "{indent}%{pfx}.na = extractvalue {mot_ret_ty} %{pfx}.mres, 1\n\
                                 {indent}%{pfx}.ncw = extractvalue {mot_ret_ty} %{pfx}.mres, 2\n\
                                 {indent}%{pfx}.ncu = extractvalue {mot_ret_ty} %{pfx}.mres, 3\n\
                                 {indent}%{pfx}.ncs = extractvalue {mot_ret_ty} %{pfx}.mres, 4\n\
                                 {indent}%{pfx}.ni = extractvalue {mot_ret_ty} %{pfx}.mres, 12\n\
                                 {indent}%{pfx}.nui = extractvalue {mot_ret_ty} %{pfx}.mres, 13\n\
                                 {indent}%{pfx}.nro = extractvalue {mot_ret_ty} %{pfx}.mres, 14\n\
                                 {indent}%{pfx}.nrd = extractvalue {mot_ret_ty} %{pfx}.mres, 15\n\
                                 {indent}store i32 %{pfx}.na, ptr %__m2v.rq.iq_in_act.{slot}, align 4\n\
                                 {indent}store i32 %{pfx}.ncw, ptr %__m2v.rq.iq_in_cw.{slot}, align 4\n\
                                 {indent}store i32 %{pfx}.ncu, ptr %__m2v.rq.iq_in_cull.{slot}, align 4\n\
                                 {indent}store i64 %{pfx}.ncs, ptr %__m2v.rq.iq_in_cslot.{slot}, align 8\n\
                                 {indent}store i32 %{pfx}.ni, ptr %__m2v.rq.iq_cand_inst.{slot}, align 4\n\
                                 {indent}store i32 %{pfx}.nui, ptr %__m2v.rq.iq_cand_uid.{slot}, align 4\n\
                                 {indent}store <3 x float> %{pfx}.nro, ptr %__m2v.rq.iq_cand_ro.{slot}, align 16\n\
                                 {indent}store <3 x float> %{pfx}.nrd, ptr %__m2v.rq.iq_cand_rd.{slot}, align 16\n"
                            ));
                            if iq_world_slots.contains(&slot) {
                                for c in 0..4 {
                                    let fw = 16 + c;
                                    let fo = 20 + c;
                                    out.push_str(&format!(
                                        "{indent}%{pfx}.w2o_{c} = extractvalue {mot_ret_ty} %{pfx}.mres, {fw}\n\
                                         {indent}%{pfx}.o2w_{c} = extractvalue {mot_ret_ty} %{pfx}.mres, {fo}\n\
                                         {indent}store <3 x float> %{pfx}.w2o_{c}, ptr %__m2v.rq.iq_cand_w2o_{c}.{slot}, align 16\n\
                                         {indent}store <3 x float> %{pfx}.o2w_{c}, ptr %__m2v.rq.iq_cand_o2w_{c}.{slot}, align 16\n"
                                    ));
                                }
                            }
                        }
                        if let Some(ref lhs) = call.lhs {
                            out.push_str(&format!(
                                "{indent}{lhs} = select i1 %{pfx}.more, i1 true, i1 false\n"
                            ));
                        }
                    } else if curve_slots.contains(&slot) {
                        let inst_tag = if call.has_instancing { 1 } else { 0 };
                        out.push_str(&format!(
                            "{indent}%{pfx}.root = load i64, ptr %__m2v.rq.as_root.{slot}, align 8\n\
                             {indent}%{pfx}.cres = call <4 x float> @__m2v.rq.query.iq_next_curve.{slot}.{inst_tag}(i64 %{pfx}.root)\n\
                             {indent}%{pfx}.tag = extractelement <4 x float> %{pfx}.cres, i64 0\n\
                             {indent}%{pfx}.isc = fcmp ogt float %{pfx}.tag, 1.500000e+00\n\
                             {indent}%{pfx}.isc32 = zext i1 %{pfx}.isc to i32\n\
                             {indent}store i32 %{pfx}.isc32, ptr %__m2v.rq.iq_cand_is_curve.{slot}, align 4\n\
                             {indent}%{pfx}.ct = extractelement <4 x float> %{pfx}.cres, i64 1\n\
                             {indent}store float %{pfx}.ct, ptr %__m2v.rq.iq_cand_t.{slot}, align 4\n\
                             {indent}%{pfx}.cu = extractelement <4 x float> %{pfx}.cres, i64 2\n\
                             {indent}store float %{pfx}.cu, ptr %__m2v.rq.iq_cand_u.{slot}, align 4\n\
                             {indent}%{pfx}.csf = extractelement <4 x float> %{pfx}.cres, i64 3\n\
                             {indent}%{pfx}.cseg = bitcast float %{pfx}.csf to i32\n\
                             {indent}store i32 %{pfx}.cseg, ptr %__m2v.rq.iq_cand_seg.{slot}, align 4\n"
                        ));
                        if let Some(ref lhs) = call.lhs {
                            out.push_str(&format!(
                                "{indent}{lhs} = fcmp ogt float %{pfx}.tag, 5.000000e-01\n"
                            ));
                        }
                    } else if let Some(ref lhs) = call.lhs {
                        out.push_str(&format!(
                            "{indent}{lhs} = call i1 @__m2v.rq.proceed(i32 {slot})\n"
                        ));
                    } else {
                        out.push_str(&format!(
                            "{indent}%{pfx}.ign = call i1 @__m2v.rq.proceed(i32 {slot})\n"
                        ));
                    }
                }
                "abort" => {
                    out.push_str(&format!(
                        "{indent}call void @__m2v.rq.terminate(i32 {slot})\n"
                    ));
                    if let Some(&inner) = iq_inner_slots.get(&slot) {
                        out.push_str(&format!(
                            "{indent}call void @__m2v.rq.terminate(i32 {inner})\n\
                             {indent}store i32 0, ptr %__m2v.rq.iq_in_act.{slot}, align 4\n"
                        ));
                    }
                }
                "commit_triangle_intersection" => {
                    if has_mot {
                        out.push_str(&format!(
                            "{indent}%{pfx}.ck = load i32, ptr %__m2v.rq.iq_cand_kind.{slot}, align 4\n\
                             {indent}%{pfx}.ct = load float, ptr %__m2v.rq.iq_cand_mt.{slot}, align 4\n\
                             {indent}%{pfx}.did = call i1 @__m2v.rq.query.iq_commit_mot_tri.{slot}(i32 %{pfx}.ck, float %{pfx}.ct)\n\
                             {indent}br i1 %{pfx}.did, label %{pfx}.cm_mt, label %{pfx}.cm_done\n\
                             {pfx}.cm_mt:\n\
                             {indent}%{pfx}.cp = load i32, ptr %__m2v.rq.iq_cand_prim.{slot}, align 4\n\
                             {indent}%{pfx}.cg = load i32, ptr %__m2v.rq.iq_cand_geom.{slot}, align 4\n\
                             {indent}%{pfx}.cb = load <2 x float>, ptr %__m2v.rq.iq_cand_bary.{slot}, align 8\n\
                             {indent}%{pfx}.cf = load i32, ptr %__m2v.rq.iq_cand_ff.{slot}, align 4\n\
                             {indent}store i32 1, ptr %__m2v.rq.iq_comm_kind.{slot}, align 4\n\
                             {indent}store i32 %{pfx}.cp, ptr %__m2v.rq.iq_comm_prim.{slot}, align 4\n\
                             {indent}store i32 %{pfx}.cg, ptr %__m2v.rq.iq_comm_geom.{slot}, align 4\n\
                             {indent}store <2 x float> %{pfx}.cb, ptr %__m2v.rq.iq_comm_bary.{slot}, align 8\n\
                             {indent}store i32 %{pfx}.cf, ptr %__m2v.rq.iq_comm_ff.{slot}, align 4\n"
                        ));
                        if has_im {
                            out.push_str(&format!(
                                "{indent}%{pfx}.ci = load i32, ptr %__m2v.rq.iq_cand_inst.{slot}, align 4\n\
                                 {indent}%{pfx}.cu = load i32, ptr %__m2v.rq.iq_cand_uid.{slot}, align 4\n\
                                 {indent}store i32 %{pfx}.ci, ptr %__m2v.rq.iq_comm_inst.{slot}, align 4\n\
                                 {indent}store i32 %{pfx}.cu, ptr %__m2v.rq.iq_comm_uid.{slot}, align 4\n"
                            ));
                            if iq_world_slots.contains(&slot) {
                                for c in 0..4 {
                                    out.push_str(&format!(
                                        "{indent}%{pfx}.cw_{c} = load <3 x float>, ptr %__m2v.rq.iq_cand_w2o_{c}.{slot}, align 16\n\
                                         {indent}%{pfx}.co_{c} = load <3 x float>, ptr %__m2v.rq.iq_cand_o2w_{c}.{slot}, align 16\n\
                                         {indent}store <3 x float> %{pfx}.cw_{c}, ptr %__m2v.rq.iq_comm_w2o_{c}.{slot}, align 16\n\
                                         {indent}store <3 x float> %{pfx}.co_{c}, ptr %__m2v.rq.iq_comm_o2w_{c}.{slot}, align 16\n"
                                    ));
                                }
                            }
                        }
                        if curve_slots.contains(&slot) {
                            out.push_str(&format!(
                                "{indent}store i32 0, ptr %__m2v.rq.iq_comm_is_curve.{slot}, align 4\n"
                            ));
                        }
                        out.push_str(&format!(
                            "{indent}br label %{pfx}.cm_done\n\
                             {pfx}.cm_done:\n\
                             {indent}%{pfx}.is_hw = icmp eq i32 %{pfx}.ck, 0\n\
                             {indent}br i1 %{pfx}.is_hw, label %{pfx}.cm_hw_clr, label %{pfx}.cm_fin\n\
                             {pfx}.cm_hw_clr:\n\
                             {indent}store i32 0, ptr %__m2v.rq.iq_comm_kind.{slot}, align 4\n"
                        ));
                        if curve_slots.contains(&slot) {
                            out.push_str(&format!(
                                "{indent}store i32 0, ptr %__m2v.rq.iq_comm_is_curve.{slot}, align 4\n"
                            ));
                        }
                        out.push_str(&format!(
                            "{indent}br label %{pfx}.cm_fin\n\
                             {pfx}.cm_fin:\n"
                        ));
                    } else {
                        out.push_str(&format!(
                            "{indent}call void @__m2v.rq.confirm(i32 {slot})\n"
                        ));
                        if curve_slots.contains(&slot) {
                            out.push_str(&format!(
                                "{indent}store i32 0, ptr %__m2v.rq.iq_comm_is_curve.{slot}, align 4\n"
                            ));
                        }
                    }
                }
                "commit_bounding_box_intersection" => {
                    let t_val = call
                        .raw_args
                        .get(1)
                        .map(|(_, v)| v.as_str())
                        .ok_or_else(|| "commit_bounding_box_intersection missing distance".to_string())?;
                    if has_mot {
                        out.push_str(&format!(
                            "{indent}%{pfx}.adid = call i1 @__m2v.rq.query.iq_aabb_ok.{slot}(float {t_val})\n\
                             {indent}br i1 %{pfx}.adid, label %{pfx}.acopy, label %{pfx}.afin\n\
                             {pfx}.acopy:\n\
                             {indent}%{pfx}.ack = load i32, ptr %__m2v.rq.iq_cand_kind.{slot}, align 4\n\
                             {indent}%{pfx}.is_in = icmp eq i32 %{pfx}.ack, 2\n\
                             {indent}%{pfx}.nck = select i1 %{pfx}.is_in, i32 2, i32 0\n\
                             {indent}store i32 %{pfx}.nck, ptr %__m2v.rq.iq_comm_kind.{slot}, align 4\n\
                             {indent}%{pfx}.ap = load i32, ptr %__m2v.rq.iq_cand_prim.{slot}, align 4\n\
                             {indent}%{pfx}.ag = load i32, ptr %__m2v.rq.iq_cand_geom.{slot}, align 4\n\
                             {indent}store i32 %{pfx}.ap, ptr %__m2v.rq.iq_comm_prim.{slot}, align 4\n\
                             {indent}store i32 %{pfx}.ag, ptr %__m2v.rq.iq_comm_geom.{slot}, align 4\n"
                        ));
                        if has_im {
                            out.push_str(&format!(
                                "{indent}%{pfx}.ai = load i32, ptr %__m2v.rq.iq_cand_inst.{slot}, align 4\n\
                                 {indent}%{pfx}.au = load i32, ptr %__m2v.rq.iq_cand_uid.{slot}, align 4\n\
                                 {indent}store i32 %{pfx}.ai, ptr %__m2v.rq.iq_comm_inst.{slot}, align 4\n\
                                 {indent}store i32 %{pfx}.au, ptr %__m2v.rq.iq_comm_uid.{slot}, align 4\n"
                            ));
                            if iq_world_slots.contains(&slot) {
                                for c in 0..4 {
                                    out.push_str(&format!(
                                        "{indent}%{pfx}.aw_{c} = load <3 x float>, ptr %__m2v.rq.iq_cand_w2o_{c}.{slot}, align 16\n\
                                         {indent}%{pfx}.ao_{c} = load <3 x float>, ptr %__m2v.rq.iq_cand_o2w_{c}.{slot}, align 16\n\
                                         {indent}store <3 x float> %{pfx}.aw_{c}, ptr %__m2v.rq.iq_comm_w2o_{c}.{slot}, align 16\n\
                                         {indent}store <3 x float> %{pfx}.ao_{c}, ptr %__m2v.rq.iq_comm_o2w_{c}.{slot}, align 16\n"
                                    ));
                                }
                            }
                        }
                        if curve_slots.contains(&slot) {
                            out.push_str(&format!(
                                "{indent}store i32 0, ptr %__m2v.rq.iq_comm_is_curve.{slot}, align 4\n"
                            ));
                        }
                        out.push_str(&format!(
                            "{indent}br label %{pfx}.afin\n\
                             {pfx}.afin:\n"
                        ));
                    } else {
                        out.push_str(&format!(
                            "{indent}call void @__m2v.rq.query.iq_aabb.{slot}(float {t_val})\n"
                        ));
                        if curve_slots.contains(&slot) {
                            out.push_str(&format!(
                                "{indent}store i32 0, ptr %__m2v.rq.iq_comm_is_curve.{slot}, align 4\n"
                            ));
                        }
                    }
                }
                "commit_curve_intersection" => {
                    if curve_slots.contains(&slot) {
                        out.push_str(&format!(
                            "{indent}%{pfx}.c_ok32 = load i32, ptr %__m2v.rq.iq_cand_is_curve.{slot}, align 4\n\
                             {indent}%{pfx}.c_t = load float, ptr %__m2v.rq.iq_cand_t.{slot}, align 4\n\
                             {indent}%{pfx}.c_u = load float, ptr %__m2v.rq.iq_cand_u.{slot}, align 4\n\
                             {indent}%{pfx}.c_seg = load i32, ptr %__m2v.rq.iq_cand_seg.{slot}, align 4\n\
                             {indent}%{pfx}.c_did = call i1 @__m2v.rq.query.iq_commit_curve.{slot}(i32 %{pfx}.c_ok32, float %{pfx}.c_t)\n\
                             {indent}%{pfx}.old_ic = load i32, ptr %__m2v.rq.iq_comm_is_curve.{slot}, align 4\n\
                             {indent}%{pfx}.old_u = load float, ptr %__m2v.rq.iq_comm_u.{slot}, align 4\n\
                             {indent}%{pfx}.old_seg = load i32, ptr %__m2v.rq.iq_comm_seg.{slot}, align 4\n\
                             {indent}%{pfx}.new_ic = select i1 %{pfx}.c_did, i32 1, i32 %{pfx}.old_ic\n\
                             {indent}%{pfx}.new_u = select i1 %{pfx}.c_did, float %{pfx}.c_u, float %{pfx}.old_u\n\
                             {indent}%{pfx}.new_seg = select i1 %{pfx}.c_did, i32 %{pfx}.c_seg, i32 %{pfx}.old_seg\n\
                             {indent}store i32 %{pfx}.new_ic, ptr %__m2v.rq.iq_comm_is_curve.{slot}, align 4\n\
                             {indent}store float %{pfx}.new_u, ptr %__m2v.rq.iq_comm_u.{slot}, align 4\n\
                             {indent}store i32 %{pfx}.new_seg, ptr %__m2v.rq.iq_comm_seg.{slot}, align 4\n"
                        ));
                        if has_mot {
                            out.push_str(&format!(
                                "{indent}br i1 %{pfx}.c_did, label %{pfx}.ccopy, label %{pfx}.cfin\n\
                                 {pfx}.ccopy:\n\
                                 {indent}store i32 3, ptr %__m2v.rq.iq_comm_kind.{slot}, align 4\n\
                                 {indent}store i32 %{pfx}.c_seg, ptr %__m2v.rq.iq_comm_prim.{slot}, align 4\n\
                                 {indent}%{pfx}.ccg = load i32, ptr %__m2v.rq.iq_cand_geom.{slot}, align 4\n\
                                 {indent}store i32 %{pfx}.ccg, ptr %__m2v.rq.iq_comm_geom.{slot}, align 4\n"
                            ));
                            if has_im {
                                out.push_str(&format!(
                                    "{indent}%{pfx}.cci = load i32, ptr %__m2v.rq.iq_cand_inst.{slot}, align 4\n\
                                     {indent}%{pfx}.ccu = load i32, ptr %__m2v.rq.iq_cand_uid.{slot}, align 4\n\
                                     {indent}store i32 %{pfx}.cci, ptr %__m2v.rq.iq_comm_inst.{slot}, align 4\n\
                                     {indent}store i32 %{pfx}.ccu, ptr %__m2v.rq.iq_comm_uid.{slot}, align 4\n"
                                ));
                                if iq_world_slots.contains(&slot) {
                                    for c in 0..4 {
                                        out.push_str(&format!(
                                            "{indent}%{pfx}.cw_{c} = load <3 x float>, ptr %__m2v.rq.iq_cand_w2o_{c}.{slot}, align 16\n\
                                             {indent}%{pfx}.co_{c} = load <3 x float>, ptr %__m2v.rq.iq_cand_o2w_{c}.{slot}, align 16\n\
                                             {indent}store <3 x float> %{pfx}.cw_{c}, ptr %__m2v.rq.iq_comm_w2o_{c}.{slot}, align 16\n\
                                             {indent}store <3 x float> %{pfx}.co_{c}, ptr %__m2v.rq.iq_comm_o2w_{c}.{slot}, align 16\n"
                                        ));
                                    }
                                }
                            }
                            out.push_str(&format!(
                                "{indent}br label %{pfx}.cfin\n\
                                 {pfx}.cfin:\n"
                            ));
                        }
                    }
                }
                "get_candidate_intersection_type" => {
                    if let Some(ref lhs) = call.lhs {
                        if has_mot {
                            out.push_str(&format!(
                                "{indent}%{pfx}.raw_ct = call i32 @__m2v.rq.get_type(i32 {slot}, i32 0)\n\
                                 {indent}%{pfx}.base_ct = add i32 %{pfx}.raw_ct, 1\n\
                                 {indent}%{pfx}.ck = load i32, ptr %__m2v.rq.iq_cand_kind.{slot}, align 4\n\
                                 {indent}%{pfx}.ck_nz = icmp ne i32 %{pfx}.ck, 0\n\
                                 {indent}{lhs} = select i1 %{pfx}.ck_nz, i32 %{pfx}.ck, i32 %{pfx}.base_ct\n"
                            ));
                        } else if curve_slots.contains(&slot) {
                            out.push_str(&format!(
                                "{indent}%{pfx}.raw_ct = call i32 @__m2v.rq.get_type(i32 {slot}, i32 0)\n\
                                 {indent}%{pfx}.base_ct = add i32 %{pfx}.raw_ct, 1\n\
                                 {indent}%{pfx}.isc32 = load i32, ptr %__m2v.rq.iq_cand_is_curve.{slot}, align 4\n\
                                 {indent}%{pfx}.isc = icmp ne i32 %{pfx}.isc32, 0\n\
                                 {indent}{lhs} = select i1 %{pfx}.isc, i32 3, i32 %{pfx}.base_ct\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}%{pfx}.raw_ct = call i32 @__m2v.rq.get_type(i32 {slot}, i32 0)\n\
                                 {indent}{lhs} = add i32 %{pfx}.raw_ct, 1\n"
                            ));
                        }
                    }
                }
                "get_committed_intersection_type" => {
                    if let Some(ref lhs) = call.lhs {
                        if has_mot {
                            out.push_str(&format!(
                                "{indent}%{pfx}.raw_cm = call i32 @__m2v.rq.get_type(i32 {slot}, i32 1)\n\
                                 {indent}%{pfx}.cm_gen = icmp eq i32 %{pfx}.raw_cm, 2\n\
                                 {indent}%{pfx}.ck = load i32, ptr %__m2v.rq.iq_comm_kind.{slot}, align 4\n\
                                 {indent}%{pfx}.ck_nz = icmp ne i32 %{pfx}.ck, 0\n\
                                 {indent}%{pfx}.use_ck = and i1 %{pfx}.cm_gen, %{pfx}.ck_nz\n\
                                 {indent}{lhs} = select i1 %{pfx}.use_ck, i32 %{pfx}.ck, i32 %{pfx}.raw_cm\n"
                            ));
                        } else if curve_slots.contains(&slot) {
                            out.push_str(&format!(
                                "{indent}%{pfx}.raw_cm = call i32 @__m2v.rq.get_type(i32 {slot}, i32 1)\n\
                                 {indent}%{pfx}.isc32 = load i32, ptr %__m2v.rq.iq_comm_is_curve.{slot}, align 4\n\
                                 {indent}%{pfx}.nz = icmp ne i32 %{pfx}.raw_cm, 0\n\
                                 {indent}%{pfx}.isc = icmp ne i32 %{pfx}.isc32, 0\n\
                                 {indent}%{pfx}.ret_c = and i1 %{pfx}.nz, %{pfx}.isc\n\
                                 {indent}{lhs} = select i1 %{pfx}.ret_c, i32 3, i32 %{pfx}.raw_cm\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}{lhs} = call i32 @__m2v.rq.get_type(i32 {slot}, i32 1)\n"
                            ));
                        }
                    }
                }
                "get_candidate_curve_parameter" => {
                    if let Some(ref lhs) = call.lhs {
                        if curve_slots.contains(&slot) {
                            out.push_str(&format!(
                                "{indent}{lhs} = load float, ptr %__m2v.rq.iq_cand_u.{slot}, align 4\n"
                            ));
                        } else {
                            out.push_str(&format!("{indent}{lhs} = fadd float 0.000000e+00, 0.000000e+00\n"));
                        }
                    }
                }
                "get_committed_curve_parameter" => {
                    if let Some(ref lhs) = call.lhs {
                        if curve_slots.contains(&slot) {
                            out.push_str(&format!(
                                "{indent}%{pfx}.ct = call i32 @__m2v.rq.get_type(i32 {slot}, i32 1)\n\
                                 {indent}%{pfx}.isc32 = load i32, ptr %__m2v.rq.iq_comm_is_curve.{slot}, align 4\n\
                                 {indent}%{pfx}.nz = icmp ne i32 %{pfx}.ct, 0\n\
                                 {indent}%{pfx}.isc = icmp ne i32 %{pfx}.isc32, 0\n\
                                 {indent}%{pfx}.ok = and i1 %{pfx}.nz, %{pfx}.isc\n\
                                 {indent}%{pfx}.uval = load float, ptr %__m2v.rq.iq_comm_u.{slot}, align 4\n\
                                 {indent}{lhs} = select i1 %{pfx}.ok, float %{pfx}.uval, float 0.000000e+00\n"
                            ));
                        } else {
                            out.push_str(&format!("{indent}{lhs} = fadd float 0.000000e+00, 0.000000e+00\n"));
                        }
                    }
                }
                "get_candidate_triangle_distance" | "get_candidate_bounding_box_distance" => {
                    if let Some(ref lhs) = call.lhs {
                        if has_mot {
                            out.push_str(&format!(
                                "{indent}%{pfx}.ck = load i32, ptr %__m2v.rq.iq_cand_kind.{slot}, align 4\n\
                                 {indent}%{pfx}.nz = icmp ne i32 %{pfx}.ck, 0\n\
                                 {indent}%{pfx}.mt = load float, ptr %__m2v.rq.iq_cand_mt.{slot}, align 4\n\
                                 {indent}%{pfx}.rt = call float @__m2v.rq.get_t(i32 {slot}, i32 0)\n\
                                 {indent}{lhs} = select i1 %{pfx}.nz, float %{pfx}.mt, float %{pfx}.rt\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}{lhs} = call float @__m2v.rq.get_t(i32 {slot}, i32 0)\n"
                            ));
                        }
                    }
                }
                "get_committed_distance" => {
                    if let Some(ref lhs) = call.lhs {
                        out.push_str(&format!(
                            "{indent}{lhs} = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n"
                        ));
                    }
                }
                "get_ray_min_distance" => {
                    if let Some(ref lhs) = call.lhs {
                        out.push_str(&format!(
                            "{indent}{lhs} = call float @__m2v.rq.get_tmin(i32 {slot})\n"
                        ));
                    }
                }
                "get_candidate_triangle_barycentric_coord" => {
                    if let Some(ref lhs) = call.lhs {
                        if has_mot {
                            out.push_str(&format!(
                                "{indent}%{pfx}.ck = load i32, ptr %__m2v.rq.iq_cand_kind.{slot}, align 4\n\
                                 {indent}%{pfx}.cb = load <2 x float>, ptr %__m2v.rq.iq_cand_bary.{slot}, align 8\n\
                                 {indent}{lhs} = call <2 x float> @__m2v.rq.query.iq_cand_bary.{slot}(i32 %{pfx}.ck, <2 x float> %{pfx}.cb)\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}{lhs} = call <2 x float> @__m2v.rq.get_barycentrics(i32 {slot}, i32 0)\n"
                            ));
                        }
                    }
                }
                "get_committed_triangle_barycentric_coord" => {
                    if let Some(ref lhs) = call.lhs {
                        if has_mot {
                            out.push_str(&format!(
                                "{indent}%{pfx}.ck = load i32, ptr %__m2v.rq.iq_comm_kind.{slot}, align 4\n\
                                 {indent}%{pfx}.cb = load <2 x float>, ptr %__m2v.rq.iq_comm_bary.{slot}, align 8\n\
                                 {indent}{lhs} = call <2 x float> @__m2v.rq.query.iq_comm_bary.{slot}(i32 %{pfx}.ck, <2 x float> %{pfx}.cb)\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}{lhs} = call <2 x float> @__m2v.rq.get_barycentrics(i32 {slot}, i32 1)\n"
                            ));
                        }
                    }
                }
                "is_candidate_triangle_front_facing" | "is_committed_triangle_front_facing" => {
                    if let Some(ref lhs) = call.lhs {
                        let is_cand = call.op.starts_with("is_candidate_");
                        let isect = if is_cand { 0 } else { 1 };
                        if has_mot {
                            let tag = if is_cand { "cand" } else { "comm" };
                            out.push_str(&format!(
                                "{indent}%{pfx}.cw_i32 = load i32, ptr %__m2v.rq.cw.{slot}, align 4\n\
                                 {indent}%{pfx}.cw = icmp ne i32 %{pfx}.cw_i32, 0\n\
                                 {indent}%{pfx}.ck = load i32, ptr %__m2v.rq.iq_{tag}_kind.{slot}, align 4\n\
                                 {indent}%{pfx}.cf32 = load i32, ptr %__m2v.rq.iq_{tag}_ff.{slot}, align 4\n\
                                 {indent}%{pfx}.cf = icmp ne i32 %{pfx}.cf32, 0\n\
                                 {indent}{lhs} = call i1 @__m2v.rq.query.iq_{tag}_ff.{slot}(i32 %{pfx}.ck, i1 %{pfx}.cf, i1 %{pfx}.cw)\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}%{pfx}.ff_raw = call i1 @__m2v.rq.get_front_face(i32 {slot}, i32 {isect})\n\
                                 {indent}%{pfx}.cw_i32 = load i32, ptr %__m2v.rq.cw.{slot}, align 4\n\
                                 {indent}%{pfx}.cw = icmp ne i32 %{pfx}.cw_i32, 0\n\
                                 {indent}{lhs} = xor i1 %{pfx}.ff_raw, %{pfx}.cw\n"
                            ));
                        }
                    }
                }
                "is_candidate_non_opaque_bounding_box" => {
                    if let Some(ref lhs) = call.lhs {
                        if let Some(&inner) = iq_inner_slots.get(&slot) {
                            out.push_str(&format!(
                                "{indent}%{pfx}.ia = load i32, ptr %__m2v.rq.iq_in_act.{slot}, align 4\n\
                                 {indent}%{pfx}.inz = icmp ne i32 %{pfx}.ia, 0\n\
                                 {indent}%{pfx}.op_in = call i1 @__m2v.rq.get_candidate_aabb_opaque(i32 {inner})\n\
                                 {indent}%{pfx}.op_out = call i1 @__m2v.rq.get_candidate_aabb_opaque(i32 {slot})\n\
                                 {indent}%{pfx}.op = select i1 %{pfx}.inz, i1 %{pfx}.op_in, i1 %{pfx}.op_out\n\
                                 {indent}{lhs} = xor i1 %{pfx}.op, true\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}%{pfx}.op = call i1 @__m2v.rq.get_candidate_aabb_opaque(i32 {slot})\n\
                                 {indent}{lhs} = xor i1 %{pfx}.op, true\n"
                            ));
                        }
                    }
                }
                "get_candidate_primitive_id" | "get_committed_primitive_id" => {
                    if let Some(ref lhs) = call.lhs {
                        let is_cand = call.op.starts_with("get_candidate_");
                        let isect = if is_cand { 0 } else { 1 };
                        if has_mot {
                            let tag = if is_cand { "cand" } else { "comm" };
                            out.push_str(&format!(
                                "{indent}%{pfx}.raw_p = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 {isect})\n\
                                 {indent}%{pfx}.ck = load i32, ptr %__m2v.rq.iq_{tag}_kind.{slot}, align 4\n\
                                 {indent}%{pfx}.ck_nz = icmp ne i32 %{pfx}.ck, 0\n\
                                 {indent}%{pfx}.mp = load i32, ptr %__m2v.rq.iq_{tag}_prim.{slot}, align 4\n\
                                 {indent}{lhs} = select i1 %{pfx}.ck_nz, i32 %{pfx}.mp, i32 %{pfx}.raw_p\n"
                            ));
                        } else if curve_slots.contains(&slot) {
                            let alloca_c = if is_cand { "cand_is_curve" } else { "comm_is_curve" };
                            let alloca_seg = if is_cand { "cand_seg" } else { "comm_seg" };
                            out.push_str(&format!(
                                "{indent}%{pfx}.raw_p = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 {isect})\n\
                                 {indent}%{pfx}.isc32 = load i32, ptr %__m2v.rq.iq_{alloca_c}.{slot}, align 4\n\
                                 {indent}%{pfx}.isc = icmp ne i32 %{pfx}.isc32, 0\n\
                                 {indent}%{pfx}.cseg = load i32, ptr %__m2v.rq.iq_{alloca_seg}.{slot}, align 4\n\
                                 {indent}{lhs} = select i1 %{pfx}.isc, i32 %{pfx}.cseg, i32 %{pfx}.raw_p\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}{lhs} = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 {isect})\n"
                            ));
                        }
                    }
                }
                "get_candidate_geometry_id" | "get_committed_geometry_id" => {
                    if let Some(ref lhs) = call.lhs {
                        let is_cand = call.op.starts_with("get_candidate_");
                        let isect = if is_cand { 0 } else { 1 };
                        if has_mot {
                            let tag = if is_cand { "cand" } else { "comm" };
                            out.push_str(&format!(
                                "{indent}%{pfx}.raw_g = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 {isect})\n\
                                 {indent}%{pfx}.ck = load i32, ptr %__m2v.rq.iq_{tag}_kind.{slot}, align 4\n\
                                 {indent}%{pfx}.ck_nz = icmp ne i32 %{pfx}.ck, 0\n\
                                 {indent}%{pfx}.mg = load i32, ptr %__m2v.rq.iq_{tag}_geom.{slot}, align 4\n\
                                 {indent}{lhs} = select i1 %{pfx}.ck_nz, i32 %{pfx}.mg, i32 %{pfx}.raw_g\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}{lhs} = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 {isect})\n"
                            ));
                        }
                    }
                }
                "get_candidate_instance_id" | "get_committed_instance_id" => {
                    if let Some(ref lhs) = call.lhs {
                        let is_cand = call.op.starts_with("get_candidate_");
                        let isect = if is_cand { 0 } else { 1 };
                        if has_im {
                            let tag = if is_cand { "cand" } else { "comm" };
                            out.push_str(&format!(
                                "{indent}%{pfx}.raw_i = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 {isect})\n\
                                 {indent}%{pfx}.mtlas = load i64, ptr %__m2v.rq.iq_mtlas.{slot}, align 8\n\
                                 {indent}%{pfx}.is_mt = icmp ne i64 %{pfx}.mtlas, 0\n\
                                 {indent}%{pfx}.mi = load i32, ptr %__m2v.rq.iq_{tag}_inst.{slot}, align 4\n\
                                 {indent}{lhs} = select i1 %{pfx}.is_mt, i32 %{pfx}.mi, i32 %{pfx}.raw_i\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}{lhs} = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 {isect})\n"
                            ));
                        }
                    }
                }
                "get_candidate_user_instance_id" | "get_committed_user_instance_id" => {
                    if let Some(ref lhs) = call.lhs {
                        let is_cand = call.op.starts_with("get_candidate_");
                        let isect = if is_cand { 0 } else { 1 };
                        if has_im {
                            let tag = if is_cand { "cand" } else { "comm" };
                            out.push_str(&format!(
                                "{indent}%{pfx}.raw_ui = call i32 @__m2v.rq.get_instance_custom_index(i32 {slot}, i32 {isect})\n\
                                 {indent}%{pfx}.mtlas = load i64, ptr %__m2v.rq.iq_mtlas.{slot}, align 8\n\
                                 {indent}%{pfx}.is_mt = icmp ne i64 %{pfx}.mtlas, 0\n\
                                 {indent}%{pfx}.mui = load i32, ptr %__m2v.rq.iq_{tag}_uid.{slot}, align 4\n\
                                 {indent}{lhs} = select i1 %{pfx}.is_mt, i32 %{pfx}.mui, i32 %{pfx}.raw_ui\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}{lhs} = call i32 @__m2v.rq.get_instance_custom_index(i32 {slot}, i32 {isect})\n"
                            ));
                        }
                    }
                }
                "get_candidate_instance_count" | "get_committed_instance_count" => {
                    if let Some(ref lhs) = call.lhs {
                        let isect = if call.op.starts_with("get_candidate_") { 0 } else { 1 };
                        if isect == 0 {
                            out.push_str(&format!("{indent}{lhs} = add i32 0, 1\n"));
                        } else {
                            out.push_str(&format!(
                                "{indent}%{pfx}.ct = call i32 @__m2v.rq.get_type(i32 {slot}, i32 1)\n\
                                 {indent}%{pfx}.has = icmp ne i32 %{pfx}.ct, 0\n\
                                 {indent}{lhs} = select i1 %{pfx}.has, i32 1, i32 0\n"
                            ));
                        }
                    }
                }
                "get_world_space_ray_origin" => {
                    if let Some(ref lhs) = call.lhs {
                        out.push_str(&format!(
                            "{indent}{lhs} = call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {slot})\n"
                        ));
                    }
                }
                "get_world_space_ray_direction" => {
                    if let Some(ref lhs) = call.lhs {
                        out.push_str(&format!(
                            "{indent}{lhs} = call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {slot})\n"
                        ));
                    }
                }
                "get_candidate_ray_origin" | "get_committed_ray_origin" => {
                    if let Some(ref lhs) = call.lhs {
                        if has_im && call.op.starts_with("get_candidate_") {
                            out.push_str(&format!(
                                "{indent}%{pfx}.mtlas = load i64, ptr %__m2v.rq.iq_mtlas.{slot}, align 8\n\
                                 {indent}%{pfx}.is_mt = icmp ne i64 %{pfx}.mtlas, 0\n\
                                 {indent}%{pfx}.mro = load <3 x float>, ptr %__m2v.rq.iq_cand_ro.{slot}, align 16\n\
                                 {indent}%{pfx}.rro = call <3 x float> @__m2v.rq.get_object_ray_origin(i32 {slot}, i32 0)\n\
                                 {indent}{lhs} = select i1 %{pfx}.is_mt, <3 x float> %{pfx}.mro, <3 x float> %{pfx}.rro\n"
                            ));
                        } else if call.has_instancing {
                            let isect = if call.op.starts_with("get_candidate_") { 0 } else { 1 };
                            out.push_str(&format!(
                                "{indent}{lhs} = call <3 x float> @__m2v.rq.get_object_ray_origin(i32 {slot}, i32 {isect})\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}{lhs} = call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {slot})\n"
                            ));
                        }
                    }
                }
                "get_candidate_ray_direction" | "get_committed_ray_direction" => {
                    if let Some(ref lhs) = call.lhs {
                        if has_im && call.op.starts_with("get_candidate_") {
                            out.push_str(&format!(
                                "{indent}%{pfx}.mtlas = load i64, ptr %__m2v.rq.iq_mtlas.{slot}, align 8\n\
                                 {indent}%{pfx}.is_mt = icmp ne i64 %{pfx}.mtlas, 0\n\
                                 {indent}%{pfx}.mrd = load <3 x float>, ptr %__m2v.rq.iq_cand_rd.{slot}, align 16\n\
                                 {indent}%{pfx}.rrd = call <3 x float> @__m2v.rq.get_object_ray_direction(i32 {slot}, i32 0)\n\
                                 {indent}{lhs} = select i1 %{pfx}.is_mt, <3 x float> %{pfx}.mrd, <3 x float> %{pfx}.rrd\n"
                            ));
                        } else if call.has_instancing {
                            let isect = if call.op.starts_with("get_candidate_") { 0 } else { 1 };
                            out.push_str(&format!(
                                "{indent}{lhs} = call <3 x float> @__m2v.rq.get_object_ray_direction(i32 {slot}, i32 {isect})\n"
                            ));
                        } else {
                            out.push_str(&format!(
                                "{indent}{lhs} = call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {slot})\n"
                            ));
                        }
                    }
                }
                "get_candidate_object_to_world_transform"
                | "get_committed_object_to_world_transform"
                | "get_candidate_world_to_object_transform"
                | "get_committed_world_to_object_transform" => {
                    if let Some(ref lhs) = call.lhs {
                        let is_cand = call.op.starts_with("get_candidate_");
                        let isect = if is_cand { 0 } else { 1 };
                        let is_o2w = call.op.contains("object_to_world");
                        let col_fn = if is_o2w {
                            "@__m2v.rq.get_object_to_world_col"
                        } else {
                            "@__m2v.rq.get_world_to_object_col"
                        };
                        let mty = "{ <3 x float>, <3 x float>, <3 x float>, <3 x float> }";
                        if has_im && iq_world_slots.contains(&slot) {
                            let tag = if is_cand { "cand" } else { "comm" };
                            let mat_tag = if is_o2w { "o2w" } else { "w2o" };
                            out.push_str(&format!(
                                "{indent}%{pfx}.mtlas = load i64, ptr %__m2v.rq.iq_mtlas.{slot}, align 8\n\
                                 {indent}%{pfx}.is_mt = icmp ne i64 %{pfx}.mtlas, 0\n"
                            ));
                            for c in 0..4 {
                                out.push_str(&format!(
                                    "{indent}%{pfx}.rc{c} = call <3 x float> {col_fn}(i32 {slot}, i32 {isect}, i32 {c})\n\
                                     {indent}%{pfx}.mc{c} = load <3 x float>, ptr %__m2v.rq.iq_{tag}_{mat_tag}_{c}.{slot}, align 16\n\
                                     {indent}%{pfx}.c{c} = select i1 %{pfx}.is_mt, <3 x float> %{pfx}.mc{c}, <3 x float> %{pfx}.rc{c}\n"
                                ));
                            }
                        } else {
                            for c in 0..4 {
                                out.push_str(&format!(
                                    "{indent}%{pfx}.c{c} = call <3 x float> {col_fn}(i32 {slot}, i32 {isect}, i32 {c})\n"
                                ));
                            }
                        }
                        out.push_str(&format!(
                            "{indent}%{pfx}.m0 = insertvalue {mty} poison, <3 x float> %{pfx}.c0, 0\n\
                             {indent}%{pfx}.m1 = insertvalue {mty} %{pfx}.m0, <3 x float> %{pfx}.c1, 1\n\
                             {indent}%{pfx}.m2 = insertvalue {mty} %{pfx}.m1, <3 x float> %{pfx}.c2, 2\n\
                             {indent}{lhs} = insertvalue {mty} %{pfx}.m2, <3 x float> %{pfx}.c3, 3\n"
                        ));
                    }
                }
                other => {
                    return Err(format!(
                        "unsupported Metal intersection_query intrinsic @air.{other}_intersection_query"
                    ));
                }
            }
            continue;
        }

        let mut rewritten = line.to_string();
        for (s, v, repl) in &null_replacements {
            if *s == scope {
                rewritten = replace_llvm_value(&rewritten, v, repl);
            }
        }
        out.push_str(&rewritten);
        out.push('\n');
    }

    append_rq_intrinsic_declarations(&mut out, ll);
    if !iq_prim_helpers.is_empty() {
        append_prim_data_address_support(&mut out);
    }
    if !curve_slots.is_empty() {
        append_curve_rt_support(&mut out);
    }
    if !motion_any_slots.is_empty() {
        if motion_inst_slots.is_empty() { super::ray_query_motion::append_motion_rt_support(&mut out, None); }
        for world in [false, true] {
            if motion_inst_slots.iter().any(|slot| iq_world_slots.contains(slot) == world) {
                super::ray_query_motion::append_motion_rt_support(&mut out, Some(world));
            }
        }
    }

    // Emit curve IQ commit & next helpers.
    for slot in &commit_curve_slots {
        out.push_str(&format!(
            "\ndefine internal i1 @__m2v.rq.query.iq_commit_curve.{slot}(i32 %cand_is_curve, float %t) {{\n\
             entry:\n\
             \x20 %is_c = icmp ne i32 %cand_is_curve, 0\n\
             \x20 %tmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
             \x20 %cur_t = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
             \x20 %ge = fcmp oge float %t, %tmin\n\
             \x20 %le = fcmp ole float %t, %cur_t\n\
             \x20 %ok0 = and i1 %ge, %le\n\
             \x20 %ok = and i1 %is_c, %ok0\n\
             \x20 br i1 %ok, label %do_gen, label %done\n\
             do_gen:\n\
             \x20 call void @__m2v.rq.generate(i32 {slot}, float %t)\n\
             \x20 br label %done\n\
             done:\n\
             \x20 ret i1 %ok\n\
             }}\n"
        ));
    }
    for (slot, has_inst) in iq_curve_next_helpers {
        let inst_tag = if has_inst { 1 } else { 0 };
        let fn_name = format!("@__m2v.rq.query.iq_next_curve.{slot}.{inst_tag}");
        if out.contains(&format!("define internal <4 x float> {fn_name}(")) {
            continue;
        }
        let inst_lines = if has_inst {
            format!(
                "  %inst_id = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 0)\n\
                 \x20 %ro = call <3 x float> @__m2v.rq.get_object_ray_origin(i32 {slot}, i32 0)\n\
                 \x20 %rd = call <3 x float> @__m2v.rq.get_object_ray_direction(i32 {slot}, i32 0)\n"
            )
        } else {
            format!(
                "  %ro = call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {slot})\n\
                 \x20 %rd = call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {slot})\n"
            )
        };
        let inst_arg = if has_inst { "%inst_id" } else { "0" };
        let setup = slot_cache_entry(has_inst, "%root_slot", "blas_slot");
        let lookup = slot_cache_lookup(has_inst, "%root_slot", inst_arg, "blas_slot");
        out.push_str(&format!(
            "\ndefine internal <4 x float> {fn_name}(i64 %root_slot) {{\n\
             entry:\n\
             {setup}\
             \x20 br label %loop_hdr\n\
             \n\
             loop_hdr:\n\
             \x20 %done = phi i1 [ false, %entry ], [ %done_next, %loop_latch ]\n\
             \x20 %res = phi <4 x float> [ zeroinitializer, %entry ], [ %res_next, %loop_latch ]\n\
             \x20 %not_done = xor i1 %done, true\n\
             \x20 br i1 %not_done, label %loop_body, label %exit\n\
             \n\
             loop_body:\n\
             \x20 %more = call i1 @__m2v.rq.proceed(i32 {slot})\n\
             \x20 br i1 %more, label %check_cand, label %no_more\n\
             \n\
             no_more:\n\
             \x20 br label %loop_latch\n\
             \n\
             check_cand:\n\
             \x20 %ctype = call i32 @__m2v.rq.get_type(i32 {slot}, i32 0)\n\
             \x20 %is_tri = icmp eq i32 %ctype, 0\n\
             \x20 br i1 %is_tri, label %plain_cand, label %check_aabb\n\
             \n\
             plain_cand:\n\
             \x20 br label %loop_latch\n\
             \n\
             check_aabb:\n\
             \x20 %geom_id = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 0)\n\
             \x20 %aabb_id = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 0)\n\
             {inst_lines}\
             {lookup}\
             \x20 %curve_hdr = call i64 @__m2v.rq.query.check_curve_hdr(i64 %blas_slot, i32 %geom_id)\n\
             \x20 %is_curve = icmp ne i64 %curve_hdr, 0\n\
             \x20 br i1 %is_curve, label %do_curve, label %plain_aabb\n\
             \n\
             plain_aabb:\n\
             \x20 br label %loop_latch\n\
             \n\
             do_curve:\n\
             \x20 %tmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
             \x20 %cur_t = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
             \x20 %cres = call <4 x float> @__m2v.rq.query.curve_intersect(i64 %blas_slot, i64 %curve_hdr, i32 %aabb_id, <3 x float> %ro, <3 x float> %rd, float %tmin, float %cur_t)\n\
             \x20 %chit_f = extractelement <4 x float> %cres, i64 0\n\
             \x20 %chit = fcmp ogt float %chit_f, 5.000000e-01\n\
             \x20 %ct = extractelement <4 x float> %cres, i64 1\n\
             \x20 %cu = extractelement <4 x float> %cres, i64 2\n\
             \x20 %cs = extractelement <4 x float> %cres, i64 3\n\
             \x20 %v0 = insertelement <4 x float> poison, float 2.000000e+00, i64 0\n\
             \x20 %v1 = insertelement <4 x float> %v0, float %ct, i64 1\n\
             \x20 %v2 = insertelement <4 x float> %v1, float %cu, i64 2\n\
             \x20 %v3 = insertelement <4 x float> %v2, float %cs, i64 3\n\
             \x20 br label %loop_latch\n\
             \n\
             loop_latch:\n\
             \x20 %done_next = phi i1 [ true, %no_more ], [ true, %plain_cand ], [ true, %plain_aabb ], [ %chit, %do_curve ]\n\
             \x20 %res_next = phi <4 x float> [ zeroinitializer, %no_more ], [ <float 1.000000e+00, float 0.000000e+00, float 0.000000e+00, float 0.000000e+00>, %plain_cand ], [ <float 1.000000e+00, float 0.000000e+00, float 0.000000e+00, float 0.000000e+00>, %plain_aabb ], [ %v3, %do_curve ]\n\
             \x20 br label %loop_hdr\n\
             \n\
             exit:\n\
             \x20 ret <4 x float> %res\n\
             }}\n"
        ));
    }

    // Emit bounded AABB commit helpers.
    for slot in &commit_aabb_slots {
        if motion_any_slots.contains(slot) {
            continue;
        }
        out.push_str(&format!(
            "\ndefine internal void @__m2v.rq.query.iq_aabb.{slot}(float %t) {{\n\
             entry:\n\
             \x20 %tmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
             \x20 %cur_t = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
             \x20 %ge = fcmp oge float %t, %tmin\n\
             \x20 %le = fcmp ole float %t, %cur_t\n\
             \x20 %ok = and i1 %ge, %le\n\
             \x20 br i1 %ok, label %do_gen, label %done\n\
             do_gen:\n\
             \x20 call void @__m2v.rq.generate(i32 {slot}, float %t)\n\
             \x20 br label %done\n\
             done:\n\
             \x20 ret void\n\
             }}\n"
        ));
    }

    // Emit UB-safe intersection_query primitive_data helpers.
    for &(slot, is_comm, has_inst) in &iq_prim_helpers {
        if motion_any_slots.contains(&slot) {
            continue;
        }
        let kind_tag = if is_comm { "comm" } else { "cand" };
        let inst_tag = if has_inst { 1 } else { 0 };
        let fn_name = format!("@__m2v.rq.query.iq_prim.{kind_tag}.{slot}.{inst_tag}");
        if out.contains(&format!("define internal i64 {fn_name}(")) {
            continue;
        }
        let inst_lines = if has_inst {
            let isect = if is_comm { 1 } else { 0 };
            format!("  %inst = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 {isect})\n")
        } else {
            String::new()
        };
        let inst_arg = if has_inst { "%inst" } else { "0" };
        if is_comm {
            out.push_str(&format!(
                "\ndefine internal i64 {fn_name}(i64 %root_slot) {{\n\
                 entry:\n\
                 \x20 %ct = call i32 @__m2v.rq.get_type(i32 {slot}, i32 1)\n\
                 \x20 %hit = icmp ne i32 %ct, 0\n\
                 \x20 br i1 %hit, label %read, label %done\n\
                 read:\n\
                 \x20 %prim = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 1)\n\
                 \x20 %geom = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 1)\n\
                 {inst_lines}\
                 \x20 %addr = call i64 @__m2v.rq.query.lookup_prim_data(i64 %root_slot, i32 {inst_tag}, i32 {inst_arg}, i32 %geom, i32 %prim)\n\
                 \x20 br label %done\n\
                 done:\n\
                 \x20 %res = phi i64 [ %addr, %read ], [ 0, %entry ]\n\
                 \x20 ret i64 %res\n\
                 }}\n"
            ));
        } else {
            out.push_str(&format!(
                "\ndefine internal i64 {fn_name}(i64 %root_slot) {{\n\
                 entry:\n\
                 \x20 %prim = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 0)\n\
                 \x20 %geom = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 0)\n\
                 {inst_lines}\
                 \x20 %addr = call i64 @__m2v.rq.query.lookup_prim_data(i64 %root_slot, i32 {inst_tag}, i32 {inst_arg}, i32 %geom, i32 %prim)\n\
                 \x20 ret i64 %addr\n\
                 }}\n"
            ));
        }
    }

    // Emit motion IQ helpers (`iq_next_motion`, UB-safe bary/ff/commit/prim_data helpers).
    for &slot in &motion_any_slots {
        let has_inst = slot_has_instancing.get(&slot).copied().unwrap_or(false)
            || motion_inst_slots.contains(&slot);
        let has_prim = motion_prim_slots.contains(&slot);
        let has_im = motion_inst_slots.contains(&slot);
        let has_curve = curve_slots.contains(&slot);
        let has_world = has_im && iq_world_slots.contains(&slot);
        let inner_slot = iq_inner_slots.get(&slot).copied().unwrap_or(slot);
        append_iq_motion_helpers(
            &mut out,
            slot,
            inner_slot,
            has_inst,
            has_prim,
            has_im,
            has_curve,
            has_world,
        );
        for &(pslot, is_comm, ph_inst) in &iq_prim_helpers {
            if pslot != slot {
                continue;
            }
            let kind_tag = if is_comm { "comm" } else { "cand" };
            let inst_tag = if ph_inst { 1 } else { 0 };
            let isect = if is_comm { 1 } else { 0 };
            let fn_name = format!("@__m2v.rq.query.iq_prim_mot.{kind_tag}.{slot}.{inst_tag}");
            if out.contains(&format!("define internal i64 {fn_name}(")) {
                continue;
            }
            let inst_raw = if ph_inst {
                format!("  %ri = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 {isect})\n")
            } else {
                String::new()
            };
            let inst_sel = if ph_inst {
                if is_comm {
                    "%res_i = select i1 %use_ov, i32 %ov_i, i32 %ri".to_string()
                } else if has_im {
                    "%nz_k = icmp ne i32 %ov_k, 0\n  %res_i = select i1 %nz_k, i32 %ov_i, i32 %ri"
                        .to_string()
                } else {
                    "%res_i = add i32 %ri, 0".to_string()
                }
            } else {
                "%res_i = add i32 0, 0".to_string()
            };
            if is_comm {
                out.push_str(&format!(
                    "\ndefine internal i64 {fn_name}(i64 %root_slot, i32 %ov_k, i32 %ov_g, i32 %ov_p, i32 %ov_i) {{\n\
                     entry:\n\
                     \x20 %ct = call i32 @__m2v.rq.get_type(i32 {slot}, i32 1)\n\
                     \x20 %hit = icmp ne i32 %ct, 0\n\
                     \x20 br i1 %hit, label %read, label %done\n\
                     read:\n\
                     \x20 %rp = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 1)\n\
                     \x20 %rg = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 1)\n\
                     {inst_raw}\
                     \x20 %is_gen = icmp eq i32 %ct, 2\n\
                     \x20 %nz_k = icmp ne i32 %ov_k, 0\n\
                     \x20 %use_ov = and i1 %is_gen, %nz_k\n\
                     \x20 %res_p = select i1 %use_ov, i32 %ov_p, i32 %rp\n\
                     \x20 %res_g = select i1 %use_ov, i32 %ov_g, i32 %rg\n\
                     \x20 {inst_sel}\n\
                     \x20 %addr = call i64 @__m2v.rq.query.lookup_prim_data(i64 %root_slot, i32 {inst_tag}, i32 %res_i, i32 %res_g, i32 %res_p)\n\
                     \x20 br label %done\n\
                     done:\n\
                     \x20 %res = phi i64 [ %addr, %read ], [ 0, %entry ]\n\
                     \x20 ret i64 %res\n\
                     }}\n"
                ));
            } else {
                out.push_str(&format!(
                    "\ndefine internal i64 {fn_name}(i64 %root_slot, i32 %ov_k, i32 %ov_g, i32 %ov_p, i32 %ov_i) {{\n\
                     entry:\n\
                     \x20 %rp = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 0)\n\
                     \x20 %rg = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 0)\n\
                     {inst_raw}\
                     \x20 %nz_ok = icmp ne i32 %ov_k, 0\n\
                     \x20 %res_p = select i1 %nz_ok, i32 %ov_p, i32 %rp\n\
                     \x20 %res_g = select i1 %nz_ok, i32 %ov_g, i32 %rg\n\
                     \x20 {inst_sel}\n\
                     \x20 %addr = call i64 @__m2v.rq.query.lookup_prim_data(i64 %root_slot, i32 {inst_tag}, i32 %res_i, i32 %res_g, i32 %res_p)\n\
                     \x20 ret i64 %addr\n\
                     }}\n"
                ));
            }
        }
    }

    Ok(Some(out))
}

fn iq_motion_next_ret_type(include_world: bool) -> String {
    if include_world {
        "{ i1, i32, i32, i32, i64, i32, float, <2 x float>, i32, i32, i32, float, i32, i32, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float>, <3 x float> }".to_string()
    } else {
        "{ i1, i32, i32, i32, i64, i32, float, <2 x float>, i32, i32, i32, float, i32, i32, <3 x float>, <3 x float> }".to_string()
    }
}

fn slot_cache_entry(instanced: bool, root: &str, name: &str) -> String {
    if instanced {
        "  %last_inst = alloca i32, align 4\n  %last_slot = alloca i64, align 8\n  store i32 0, ptr %last_inst, align 4\n  store i64 1, ptr %last_slot, align 8\n".to_string()
    } else {
        format!("  %{name} = call i64 @__m2v.rq.query.lookup_blas_slot(i64 {root}, i32 0, i32 0)\n")
    }
}

fn slot_cache_lookup(instanced: bool, root: &str, instance: &str, name: &str) -> String {
    if !instanced { return String::new(); }
    format!("  %previous_inst = load i32, ptr %last_inst, align 4\n  %previous_slot = load i64, ptr %last_slot, align 8\n  %valid_slot = icmp ne i64 %previous_slot, 1\n  %same_inst = icmp eq i32 %previous_inst, {instance}\n  %reuse = and i1 %valid_slot, %same_inst\n  br i1 %reuse, label %slot_ready, label %resolve_slot\n\nresolve_slot:\n  %resolved = call i64 @__m2v.rq.query.lookup_blas_slot(i64 {root}, i32 1, i32 {instance})\n  store i64 %resolved, ptr %last_slot, align 8\n  store i32 {instance}, ptr %last_inst, align 4\n  br label %slot_ready\n\nslot_ready:\n  %{name} = load i64, ptr %last_slot, align 8\n")
}

#[allow(clippy::too_many_arguments)]
fn append_iq_motion_helpers(
    out: &mut String,
    slot: u32,
    inner_slot: u32,
    has_inst: bool,
    has_prim: bool,
    has_im: bool,
    has_curve: bool,
    has_world: bool,
) {
    if !out.contains(&format!("define internal i1 @__m2v.rq.query.iq_commit_mot_tri.{slot}(")) {
        out.push_str(&format!(
            "\ndefine internal i1 @__m2v.rq.query.iq_commit_mot_tri.{slot}(i32 %ck, float %t) {{\n\
             entry:\n\
             \x20 %is_hw = icmp eq i32 %ck, 0\n\
             \x20 br i1 %is_hw, label %do_hw, label %chk_mt\n\
             do_hw:\n\
             \x20 call void @__m2v.rq.confirm(i32 {slot})\n\
             \x20 br label %done\n\
             chk_mt:\n\
             \x20 %is_tri = icmp eq i32 %ck, 1\n\
             \x20 %tmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
             \x20 %cur_t = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
             \x20 %ge = fcmp oge float %t, %tmin\n\
             \x20 %le = fcmp ole float %t, %cur_t\n\
             \x20 %ok0 = and i1 %ge, %le\n\
             \x20 %ok = and i1 %is_tri, %ok0\n\
             \x20 br i1 %ok, label %do_gen, label %done\n\
             do_gen:\n\
             \x20 call void @__m2v.rq.generate(i32 {slot}, float %t)\n\
             \x20 br label %done\n\
             done:\n\
             \x20 %res = phi i1 [ false, %do_hw ], [ false, %chk_mt ], [ true, %do_gen ]\n\
             \x20 ret i1 %res\n\
             }}\n\
             \ndefine internal i1 @__m2v.rq.query.iq_aabb_ok.{slot}(float %t) {{\n\
             entry:\n\
             \x20 %tmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
             \x20 %cur_t = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
             \x20 %ge = fcmp oge float %t, %tmin\n\
             \x20 %le = fcmp ole float %t, %cur_t\n\
             \x20 %ok = and i1 %ge, %le\n\
             \x20 br i1 %ok, label %do_gen, label %done\n\
             do_gen:\n\
             \x20 call void @__m2v.rq.generate(i32 {slot}, float %t)\n\
             \x20 br label %done\n\
             done:\n\
             \x20 ret i1 %ok\n\
             }}\n\
             \ndefine internal <2 x float> @__m2v.rq.query.iq_cand_bary.{slot}(i32 %ck, <2 x float> %mb) {{\n\
             entry:\n\
             \x20 %is_hw = icmp eq i32 %ck, 0\n\
             \x20 br i1 %is_hw, label %hw, label %done\n\
             hw:\n\
             \x20 %hb = call <2 x float> @__m2v.rq.get_barycentrics(i32 {slot}, i32 0)\n\
             \x20 br label %done\n\
             done:\n\
             \x20 %res = phi <2 x float> [ %hb, %hw ], [ %mb, %entry ]\n\
             \x20 ret <2 x float> %res\n\
             }}\n\
             \ndefine internal <2 x float> @__m2v.rq.query.iq_comm_bary.{slot}(i32 %ck, <2 x float> %mb) {{\n\
             entry:\n\
             \x20 %ct = call i32 @__m2v.rq.get_type(i32 {slot}, i32 1)\n\
             \x20 %is_hw = icmp eq i32 %ct, 1\n\
             \x20 br i1 %is_hw, label %hw, label %chk_mt\n\
             hw:\n\
             \x20 %hb = call <2 x float> @__m2v.rq.get_barycentrics(i32 {slot}, i32 1)\n\
             \x20 br label %done\n\
             chk_mt:\n\
             \x20 %is_mt = icmp eq i32 %ck, 1\n\
             \x20 %zmb = select i1 %is_mt, <2 x float> %mb, <2 x float> zeroinitializer\n\
             \x20 br label %done\n\
             done:\n\
             \x20 %res = phi <2 x float> [ %hb, %hw ], [ %zmb, %chk_mt ]\n\
             \x20 ret <2 x float> %res\n\
             }}\n\
             \ndefine internal i1 @__m2v.rq.query.iq_cand_ff.{slot}(i32 %ck, i1 %mf, i1 %cw) {{\n\
             entry:\n\
             \x20 %is_hw = icmp eq i32 %ck, 0\n\
             \x20 br i1 %is_hw, label %hw, label %done\n\
             hw:\n\
             \x20 %hfr = call i1 @__m2v.rq.get_front_face(i32 {slot}, i32 0)\n\
             \x20 %hf = xor i1 %hfr, %cw\n\
             \x20 br label %done\n\
             done:\n\
             \x20 %res = phi i1 [ %hf, %hw ], [ %mf, %entry ]\n\
             \x20 ret i1 %res\n\
             }}\n\
             \ndefine internal i1 @__m2v.rq.query.iq_comm_ff.{slot}(i32 %ck, i1 %mf, i1 %cw) {{\n\
             entry:\n\
             \x20 %ct = call i32 @__m2v.rq.get_type(i32 {slot}, i32 1)\n\
             \x20 %is_hw = icmp eq i32 %ct, 1\n\
             \x20 br i1 %is_hw, label %hw, label %chk_mt\n\
             hw:\n\
             \x20 %hfr = call i1 @__m2v.rq.get_front_face(i32 {slot}, i32 1)\n\
             \x20 %hf = xor i1 %hfr, %cw\n\
             \x20 br label %done\n\
             chk_mt:\n\
             \x20 %is_mt = icmp eq i32 %ck, 1\n\
             \x20 %zmf = select i1 %is_mt, i1 %mf, i1 false\n\
             \x20 br label %done\n\
             done:\n\
             \x20 %res = phi i1 [ %hf, %hw ], [ %zmf, %chk_mt ]\n\
             \x20 ret i1 %res\n\
             }}\n"
        ));
    }

    let rty = iq_motion_next_ret_type(has_world);
    let fn_hdr = format!("define internal {rty} @__m2v.rq.query.iq_next_motion.{slot}(");
    if out.contains(&fn_hdr) {
        return;
    }
    let (ro_call, rd_call) = if has_inst {
        (
            format!("call <3 x float> @__m2v.rq.get_object_ray_origin(i32 {slot}, i32 0)"),
            format!("call <3 x float> @__m2v.rq.get_object_ray_direction(i32 {slot}, i32 0)"),
        )
    } else {
        (
            format!("call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {slot})"),
            format!("call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {slot})"),
        )
    };
    let outer_inst_line = if has_inst {
        format!("  %o_inst = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 0)\n")
    } else {
        String::new()
    };
    let outer_inst_arg = if has_inst { "%o_inst" } else { "0" };

    let setup = slot_cache_entry(has_inst, "%root_slot", "blas_slot");
    let lookup = slot_cache_lookup(has_inst, "%root_slot", outer_inst_arg, "blas_slot");

    // Local helper formatting a packed candidate result in %iq_next_motion.
    let pack_result = |pfx: &str,
                       more: &str,
                       in_act: &str,
                       in_cw: &str,
                       in_cull: &str,
                       in_cslot: &str,
                       ck: &str,
                       ct: &str,
                       cb: &str,
                       cff: &str,
                       cp: &str,
                       cg: &str,
                       cu: &str,
                       ci: &str,
                       cui: &str,
                       cro: &str,
                       crd: &str|
     -> String {
        let mut blk = format!(
            "  %{pfx}_0 = insertvalue {rty} poison, i1 {more}, 0\n\
             \x20 %{pfx}_1 = insertvalue {rty} %{pfx}_0, i32 {in_act}, 1\n\
             \x20 %{pfx}_2 = insertvalue {rty} %{pfx}_1, i32 {in_cw}, 2\n\
             \x20 %{pfx}_3 = insertvalue {rty} %{pfx}_2, i32 {in_cull}, 3\n\
             \x20 %{pfx}_4 = insertvalue {rty} %{pfx}_3, i64 {in_cslot}, 4\n\
             \x20 %{pfx}_5 = insertvalue {rty} %{pfx}_4, i32 {ck}, 5\n\
             \x20 %{pfx}_6 = insertvalue {rty} %{pfx}_5, float {ct}, 6\n\
             \x20 %{pfx}_7 = insertvalue {rty} %{pfx}_6, <2 x float> {cb}, 7\n\
             \x20 %{pfx}_8 = insertvalue {rty} %{pfx}_7, i32 {cff}, 8\n\
             \x20 %{pfx}_9 = insertvalue {rty} %{pfx}_8, i32 {cp}, 9\n\
             \x20 %{pfx}_10 = insertvalue {rty} %{pfx}_9, i32 {cg}, 10\n\
             \x20 %{pfx}_11 = insertvalue {rty} %{pfx}_10, float {cu}, 11\n\
             \x20 %{pfx}_12 = insertvalue {rty} %{pfx}_11, i32 {ci}, 12\n\
             \x20 %{pfx}_13 = insertvalue {rty} %{pfx}_12, i32 {cui}, 13\n\
             \x20 %{pfx}_14 = insertvalue {rty} %{pfx}_13, <3 x float> {cro}, 14\n\
             \x20 %{pfx}_15 = insertvalue {rty} %{pfx}_14, <3 x float> {crd}, 15\n"
        );
        if has_world {
            for c in 0..4 {
                let prev = 15 + c;
                let cur = 16 + c;
                blk.push_str(&format!(
                    "  %{pfx}_{cur} = insertvalue {rty} %{pfx}_{prev}, <3 x float> zeroinitializer, {cur}\n"
                ));
            }
            for c in 0..4 {
                let prev = 19 + c;
                let cur = 20 + c;
                blk.push_str(&format!(
                    "  %{pfx}_{cur} = insertvalue {rty} %{pfx}_{prev}, <3 x float> zeroinitializer, {cur}\n"
                ));
            }
        }
        blk
    };

    let mut s = format!(
        "\n{fn_hdr}i64 %root_slot, float %mtime, i1 %cw, i32 %cull, i32 %ray_flags, i64 %mtlas_slot, {MOTION_HEADER} %motion_header, i32 %init_in_act, i32 %init_in_cw, i32 %init_in_cull, i64 %init_in_cslot, i32 %init_inst, i32 %init_uid) {{\n\
         entry:\n\
         {setup}\
         \x20 %s_act = alloca i32, align 4\n\
         \x20 %s_cw = alloca i32, align 4\n\
         \x20 %s_cull = alloca i32, align 4\n\
         \x20 %s_cslot = alloca i64, align 8\n\
         \x20 %s_inst = alloca i32, align 4\n\
         \x20 %s_uid = alloca i32, align 4\n\
         \x20 store i32 %init_in_act, ptr %s_act, align 4\n\
         \x20 store i32 %init_in_cw, ptr %s_cw, align 4\n\
         \x20 store i32 %init_in_cull, ptr %s_cull, align 4\n\
         \x20 store i64 %init_in_cslot, ptr %s_cslot, align 8\n\
         \x20 store i32 %init_inst, ptr %s_inst, align 4\n\
         \x20 store i32 %init_uid, ptr %s_uid, align 4\n"
    );
    if has_world {
        for c in 0..4 {
            s.push_str(&format!(
                "  %s_w2o_{c} = alloca <3 x float>, align 16\n\
                 \x20 %s_o2w_{c} = alloca <3 x float>, align 16\n\
                 \x20 store <3 x float> zeroinitializer, ptr %s_w2o_{c}, align 16\n\
                 \x20 store <3 x float> zeroinitializer, ptr %s_o2w_{c}, align 16\n"
            ));
        }
    }
    if has_im {
        s.push_str(
            "  %e_act = load i32, ptr %s_act, align 4\n\
             \x20 %e_in = icmp ne i32 %e_act, 0\n\
             \x20 br i1 %e_in, label %in_loop_hdr, label %loop_hdr\n\n",
        );
    } else {
        s.push_str("  br label %loop_hdr\n\n");
    }

    s.push_str(&format!(
        "loop_hdr:\n\
         \x20 %done = phi i1 [ false, %entry ], [ %done_next, %loop_latch ]\n\
         \x20 %res = phi {rty} [ zeroinitializer, %entry ], [ %res_next, %loop_latch ]\n\
         \x20 %not_done = xor i1 %done, true\n\
         \x20 br i1 %not_done, label %loop_body, label %exit\n\n\
         loop_body:\n\
         \x20 %more = call i1 @__m2v.rq.proceed(i32 {slot})\n\
         \x20 br i1 %more, label %check_cand, label %no_more\n\n\
         no_more:\n\
         \x20 br label %loop_latch\n\n\
         check_cand:\n"
    ));

    if has_im {
        let name = super::ray_query_motion::xform_name(has_world);
        let xf_rty = super::ray_query_motion::xform_type(has_world);
        s.push_str(&format!(
            "  %is_mtlas = icmp ne i64 %mtlas_slot, 0\n\
             \x20 br i1 %is_mtlas, label %mtlas_cand, label %outer_std\n\n\
             mtlas_cand:\n\
             \x20 %mp_inst = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 0)\n\
             \x20 %w_ro = call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {slot})\n\
             \x20 %w_rd = call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {slot})\n\
             \x20 %mp_xf = call {xf_rty} {name}({MOTION_HEADER} %motion_header, i32 %mp_inst, float %mtime, <3 x float> %w_ro, <3 x float> %w_rd)\n\
             \x20 %mp_cbda = extractvalue {xf_rty} %mp_xf, 0\n\
             \x20 %mp_ok = icmp ne i64 %mp_cbda, 0\n\
             \x20 br i1 %mp_ok, label %mtlas_setup, label %mtlas_skip\n\n\
             mtlas_skip:\n\
             \x20 br label %loop_latch\n\n\
             mtlas_setup:\n\
             \x20 %mp_ro = extractvalue {xf_rty} %mp_xf, 1\n\
             \x20 %mp_rd = extractvalue {xf_rty} %mp_xf, 2\n\
             \x20 %mp_opts = extractvalue {xf_rty} %mp_xf, 3\n\
             \x20 %mp_uid = extractvalue {xf_rty} %mp_xf, 5\n\
             \x20 %opt_nc_v = and i32 %mp_opts, 1\n\
             \x20 %opt_nc = icmp ne i32 %opt_nc_v, 0\n\
             \x20 %opt_fl_v = and i32 %mp_opts, 2\n\
             \x20 %opt_fl = icmp ne i32 %opt_fl_v, 0\n\
             \x20 %opt_op_v = and i32 %mp_opts, 4\n\
             \x20 %opt_op = icmp ne i32 %opt_op_v, 0\n\
             \x20 %opt_no_v = and i32 %mp_opts, 8\n\
             \x20 %opt_no = icmp ne i32 %opt_no_v, 0\n\
             \x20 %in_cw_b = xor i1 %cw, %opt_fl\n\
             \x20 %in_cw_32 = zext i1 %in_cw_b to i32\n\
             \x20 %in_cull_s = select i1 %opt_nc, i32 0, i32 %cull\n\
             \x20 %rf_cf_v = and i32 %ray_flags, 32\n\
             \x20 %rf_cb_v = and i32 %ray_flags, 16\n\
             \x20 %rf_cf_b = icmp ne i32 %rf_cf_v, 0\n\
             \x20 %rf_cb_b = icmp ne i32 %rf_cb_v, 0\n\
             \x20 %rf_nc = and i32 %ray_flags, -49\n\
             \x20 %sw_cf = select i1 %opt_fl, i1 %rf_cb_b, i1 %rf_cf_b\n\
             \x20 %sw_cb = select i1 %opt_fl, i1 %rf_cf_b, i1 %rf_cb_b\n\
             \x20 %sw_cf_i = select i1 %sw_cf, i32 32, i32 0\n\
             \x20 %sw_cb_i = select i1 %sw_cb, i32 16, i32 0\n\
             \x20 %sw_cull = or i32 %sw_cf_i, %sw_cb_i\n\
             \x20 %cull_bits = select i1 %opt_nc, i32 0, i32 %sw_cull\n\
             \x20 %rf_cull = or i32 %rf_nc, %cull_bits\n\
             \x20 %rf_fb = and i32 %rf_cull, 3\n\
             \x20 %rf_nof = icmp eq i32 %rf_fb, 0\n\
             \x20 %inst_op_i = select i1 %opt_op, i32 1, i32 0\n\
             \x20 %inst_no_i = select i1 %opt_no, i32 2, i32 0\n\
             \x20 %inst_op_all = or i32 %inst_op_i, %inst_no_i\n\
             \x20 %inst_op_app = select i1 %rf_nof, i32 %inst_op_all, i32 0\n\
             \x20 %in_flags = or i32 %rf_cull, %inst_op_app\n\
             \x20 %mp_cslot = call i64 @__m2v.rq.query.root_slot(i64 %mp_cbda)\n\
             \x20 store i32 1, ptr %s_act, align 4\n\
             \x20 store i32 %in_cw_32, ptr %s_cw, align 4\n\
             \x20 store i32 %in_cull_s, ptr %s_cull, align 4\n\
             \x20 store i64 %mp_cslot, ptr %s_cslot, align 8\n\
             \x20 store i32 %mp_inst, ptr %s_inst, align 4\n\
             \x20 store i32 %mp_uid, ptr %s_uid, align 4\n\
             \x20 %mp_tmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
             \x20 %mp_tmax = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
             \x20 call void @__m2v.rq.init.bda(i32 {inner_slot}, i64 %mp_cbda, i32 %in_flags, i32 255, <3 x float> %mp_ro, float %mp_tmin, <3 x float> %mp_rd, float %mp_tmax)\n\
             \x20 br label %in_loop_hdr\n\n"
        ));
    } else {
        s.push_str("  br label %outer_std\n\n");
    }

    // Outer standard / prim-motion / curve candidate
    s.push_str(&format!(
        "outer_std:\n\
         \x20 %ctype = call i32 @__m2v.rq.get_type(i32 {slot}, i32 0)\n\
         \x20 %is_tri = icmp eq i32 %ctype, 0\n\
         \x20 br i1 %is_tri, label %plain_cand, label %check_aabb\n\n\
         plain_cand:\n\
         {}"
        ,
        pack_result(
            "pc", "true", "0", "0", "0", "0", "0", "0.000000e+00", "zeroinitializer", "0",
            "0", "0", "0.000000e+00", "0", "0", "zeroinitializer", "zeroinitializer"
        )
    ));
    s.push_str(&format!(
        "  br label %loop_latch\n\n\
         check_aabb:\n\
         \x20 %geom_id = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 0)\n\
         \x20 %aabb_id = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 0)\n\
         {outer_inst_line}\
         {lookup}"
    ));

    let post_prim_lbl = if has_curve { "check_curve" } else { "plain_aabb" };
    if has_prim {
        s.push_str(&format!(
            "  %mhdr = call i64 @__m2v.rq.query.motion_check_blas_hdr(i64 %blas_slot, i32 %geom_id)\n\
             \x20 %is_m = icmp ne i64 %mhdr, 0\n\
             \x20 br i1 %is_m, label %do_motion, label %{post_prim_lbl}\n\n\
             do_motion:\n\
             \x20 %__m2v.rq.prim_data.iqgk = add i64 %mhdr, 4\n\
             \x20 %gk_p = inttoptr i64 %__m2v.rq.prim_data.iqgk to ptr addrspace(1)\n\
             \x20 %gk = load i32, ptr addrspace(1) %gk_p, align 4\n\
             \x20 %is_mtri = icmp eq i32 %gk, 0\n\
             \x20 %mro = {ro_call}\n\
             \x20 %mrd = {rd_call}\n\
             \x20 %mtmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
             \x20 %mtmax = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
             \x20 br i1 %is_mtri, label %do_mtri, label %do_maabb\n\n\
             do_mtri:\n\
             \x20 %mtres = call <4 x float> @__m2v.rq.query.motion_tri_intersect(i64 %blas_slot, i64 %mhdr, i32 %aabb_id, float %mtime, <3 x float> %mro, <3 x float> %mrd, float %mtmin, float %mtmax, i1 %cw, i32 %cull)\n\
             \x20 %mthf = extractelement <4 x float> %mtres, i64 0\n\
             \x20 %mtt = extractelement <4 x float> %mtres, i64 1\n\
             \x20 %mtu = extractelement <4 x float> %mtres, i64 2\n\
             \x20 %mtv = extractelement <4 x float> %mtres, i64 3\n\
             \x20 %mth = fcmp ogt float %mthf, 5.000000e-01\n\
             \x20 %mtge = fcmp oge float %mtt, %mtmin\n\
             \x20 %mtle = fcmp ole float %mtt, %mtmax\n\
             \x20 %mtrng = and i1 %mtge, %mtle\n\
             \x20 %mtok = and i1 %mth, %mtrng\n\
             \x20 %mtf = fcmp ogt float %mthf, 1.500000e+00\n\
             \x20 %mtf32 = zext i1 %mtf to i32\n\
             \x20 %mtb0 = insertelement <2 x float> poison, float %mtu, i64 0\n\
             \x20 %mtb = insertelement <2 x float> %mtb0, float %mtv, i64 1\n\
             {}"
            ,
            pack_result(
                "mtr", "true", "0", "0", "0", "0", "1", "%mtt", "%mtb", "%mtf32",
                "%aabb_id", "%geom_id", "0.000000e+00", "0", "0", "zeroinitializer", "zeroinitializer"
            )
        ));
        s.push_str(&format!(
            "  br label %loop_latch\n\n\
             do_maabb:\n\
             \x20 %maok = call i1 @__m2v.rq.query.motion_aabb_test(i64 %blas_slot, i64 %mhdr, i32 %aabb_id, float %mtime, <3 x float> %mro, <3 x float> %mrd, float %mtmin, float %mtmax)\n\
             {}"
            ,
            pack_result(
                "mar", "true", "0", "0", "0", "0", "0", "0.000000e+00", "zeroinitializer", "0",
                "%aabb_id", "%geom_id", "0.000000e+00", "0", "0", "zeroinitializer", "zeroinitializer"
            )
        ));
        s.push_str("  br label %loop_latch\n\n");
    } else {
        s.push_str(&format!("  br label %{post_prim_lbl}\n\n"));
    }

    if has_curve {
        s.push_str(&format!(
            "check_curve:\n\
             \x20 %chdr = call i64 @__m2v.rq.query.check_curve_hdr(i64 %blas_slot, i32 %geom_id)\n\
             \x20 %is_c = icmp ne i64 %chdr, 0\n\
             \x20 br i1 %is_c, label %do_curve, label %plain_aabb\n\n\
             do_curve:\n\
             \x20 %cro = {ro_call}\n\
             \x20 %crd = {rd_call}\n\
             \x20 %ctmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
             \x20 %ctmax = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
             \x20 %cres = call <4 x float> @__m2v.rq.query.curve_intersect(i64 %blas_slot, i64 %chdr, i32 %aabb_id, <3 x float> %cro, <3 x float> %crd, float %ctmin, float %ctmax)\n\
             \x20 %chf = extractelement <4 x float> %cres, i64 0\n\
             \x20 %ct = extractelement <4 x float> %cres, i64 1\n\
             \x20 %cu = extractelement <4 x float> %cres, i64 2\n\
             \x20 %cs = extractelement <4 x float> %cres, i64 3\n\
             \x20 %cseg = bitcast float %cs to i32\n\
             \x20 %ch0 = fcmp ogt float %chf, 5.000000e-01\n\
             \x20 %cge = fcmp oge float %ct, %ctmin\n\
             \x20 %cle = fcmp ole float %ct, %ctmax\n\
             \x20 %crng = and i1 %cge, %cle\n\
             \x20 %chit = and i1 %ch0, %crng\n\
             {}"
            ,
            pack_result(
                "cvr", "true", "0", "0", "0", "0", "3", "%ct", "zeroinitializer", "0",
                "%cseg", "%geom_id", "%cu", "0", "0", "zeroinitializer", "zeroinitializer"
            )
        ));
        s.push_str("  br label %loop_latch\n\n");
    }

    s.push_str(&pack_result_named_blk(
        "plain_aabb",
        "pa",
        &rty,
        has_world,
        "true", "0", "0", "0", "0", "0", "0.000000e+00", "zeroinitializer", "0",
        "0", "0", "0.000000e+00", "0", "0", "zeroinitializer", "zeroinitializer",
        "loop_latch",
    ));
    s.push_str(&pack_result_named_blk(
        "nomore_pack",
        "nm",
        &rty,
        has_world,
        "false", "0", "0", "0", "0", "0", "0.000000e+00", "zeroinitializer", "0",
        "0", "0", "0.000000e+00", "0", "0", "zeroinitializer", "zeroinitializer",
        "loop_latch_nm",
    ));

    // Loop latch for outer loop
    let mut done_edges = vec![
        "[ true, %nomore_pack ]".to_string(),
        "[ true, %plain_cand ]".to_string(),
        "[ true, %plain_aabb ]".to_string(),
    ];
    let mut res_edges = vec![
        "[ %nm_fin, %nomore_pack ]".to_string(),
        "[ %pc_15, %plain_cand ]".to_string(),
        "[ %pa_fin, %plain_aabb ]".to_string(),
    ];
    let pc_last = if has_world { "%pc_23" } else { "%pc_15" };
    res_edges[1] = format!("[ {pc_last}, %plain_cand ]");
    if has_im {
        done_edges.push("[ false, %mtlas_skip ]".to_string());
        res_edges.push("[ zeroinitializer, %mtlas_skip ]".to_string());
        done_edges.push("[ false, %in_loop_done ]".to_string());
        res_edges.push("[ zeroinitializer, %in_loop_done ]".to_string());
    }
    if has_prim {
        let mt_last = if has_world { "%mtr_23" } else { "%mtr_15" };
        let ma_last = if has_world { "%mar_23" } else { "%mar_15" };
        done_edges.push("[ %mtok, %do_mtri ]".to_string());
        res_edges.push(format!("[ {mt_last}, %do_mtri ]"));
        done_edges.push("[ %maok, %do_maabb ]".to_string());
        res_edges.push(format!("[ {ma_last}, %do_maabb ]"));
    }
    if has_curve {
        let cv_last = if has_world { "%cvr_23" } else { "%cvr_15" };
        done_edges.push("[ %chit, %do_curve ]".to_string());
        res_edges.push(format!("[ {cv_last}, %do_curve ]"));
    }

    // Rewrite `no_more` to jump to `nomore_pack` cleanly
    s = s.replace(
        "no_more:\n  br label %loop_latch\n",
        "no_more:\n  br label %nomore_pack\n",
    );
    s.push_str(&format!(
        "loop_latch:\n\
         \x20 br label %loop_latch_join\n\n\
         loop_latch_nm:\n\
         \x20 br label %loop_latch_join\n\n"
    ));
    // Simplify: no_more -> loop_latch directly via %nomore_pack unnecessary; keep direct edges:
    let mut fixed_done = vec!["[ true, %no_more ]".to_string()];
    let mut fixed_res = vec!["[ zeroinitializer, %no_more ]".to_string()];
    fixed_done.extend_from_slice(&done_edges[1..]);
    fixed_res.extend_from_slice(&res_edges[1..]);
    // Pop extra nomore_pack / loop_latch_join boilerplate by emitting loop_latch cleanly:
    s.truncate(
        s.find("nomore_pack:")
            .unwrap_or(s.len()),
    );
    s = s.replace(
        "no_more:\n  br label %nomore_pack\n",
        "no_more:\n  br label %loop_latch\n",
    );
    s.push_str(&format!(
        "loop_latch:\n\
         \x20 %done_next = phi i1 {}\n\
         \x20 %res_next = phi {rty} {}\n\
         \x20 br label %loop_hdr\n\n",
        fixed_done.join(", "),
        fixed_res.join(", ")
    ));

    // Inner loop if `has_im`
    if has_im {
        let xf_rty = super::ray_query_motion::xform_type(has_world);
        if has_world {
            // Save w2o/o2w from %mp_xf into %s_w2o_*/%s_o2w_* in mtlas_setup and populate %s_w2o on %in_loop_exit!
            let mut w_ins = String::new();
            for c in 0..4 {
                let fw = 6 + c;
                let fo = 10 + c;
                w_ins.push_str(&format!(
                    "  %mp_w2o_{c} = extractvalue {xf_rty} %mp_xf, {fw}\n\
                     \x20 %mp_o2w_{c} = extractvalue {xf_rty} %mp_xf, {fo}\n\
                     \x20 store <3 x float> %mp_w2o_{c}, ptr %s_w2o_{c}, align 16\n\
                     \x20 store <3 x float> %mp_o2w_{c}, ptr %s_o2w_{c}, align 16\n"
                ));
            }
            s = s.replace(
                "store i32 %mp_uid, ptr %s_uid, align 4\n",
                &format!("store i32 %mp_uid, ptr %s_uid, align 4\n{w_ins}"),
            );
        }
        let in_post_prim = if has_curve {
            "in_check_curve"
        } else {
            "in_plain_aabb"
        };
        let pack_in = |pfx: &str, ck: &str, ct: &str, cb: &str, cff: &str, cp: &str, cg: &str, cu: &str| {
            let mut blk = format!(
                "  %{pfx}_icw = load i32, ptr %s_cw, align 4\n\
                 \x20 %{pfx}_icu = load i32, ptr %s_cull, align 4\n\
                 \x20 %{pfx}_ics = load i64, ptr %s_cslot, align 8\n\
                 \x20 %{pfx}_ii = load i32, ptr %s_inst, align 4\n\
                 \x20 %{pfx}_iui = load i32, ptr %s_uid, align 4\n\
                 \x20 %{pfx}_iro = call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {inner_slot})\n\
                 \x20 %{pfx}_ird = call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {inner_slot})\n\
                 \x20 %{pfx}_0 = insertvalue {rty} poison, i1 true, 0\n\
                 \x20 %{pfx}_1 = insertvalue {rty} %{pfx}_0, i32 1, 1\n\
                 \x20 %{pfx}_2 = insertvalue {rty} %{pfx}_1, i32 %{pfx}_icw, 2\n\
                 \x20 %{pfx}_3 = insertvalue {rty} %{pfx}_2, i32 %{pfx}_icu, 3\n\
                 \x20 %{pfx}_4 = insertvalue {rty} %{pfx}_3, i64 %{pfx}_ics, 4\n\
                 \x20 %{pfx}_5 = insertvalue {rty} %{pfx}_4, i32 {ck}, 5\n\
                 \x20 %{pfx}_6 = insertvalue {rty} %{pfx}_5, float {ct}, 6\n\
                 \x20 %{pfx}_7 = insertvalue {rty} %{pfx}_6, <2 x float> {cb}, 7\n\
                 \x20 %{pfx}_8 = insertvalue {rty} %{pfx}_7, i32 {cff}, 8\n\
                 \x20 %{pfx}_9 = insertvalue {rty} %{pfx}_8, i32 {cp}, 9\n\
                 \x20 %{pfx}_10 = insertvalue {rty} %{pfx}_9, i32 {cg}, 10\n\
                 \x20 %{pfx}_11 = insertvalue {rty} %{pfx}_10, float {cu}, 11\n\
                 \x20 %{pfx}_12 = insertvalue {rty} %{pfx}_11, i32 %{pfx}_ii, 12\n\
                 \x20 %{pfx}_13 = insertvalue {rty} %{pfx}_12, i32 %{pfx}_iui, 13\n\
                 \x20 %{pfx}_14 = insertvalue {rty} %{pfx}_13, <3 x float> %{pfx}_iro, 14\n\
                 \x20 %{pfx}_15 = insertvalue {rty} %{pfx}_14, <3 x float> %{pfx}_ird, 15\n"
            );
            if has_world {
                for c in 0..4 {
                    let prev = 15 + c;
                    let cur = 16 + c;
                    blk.push_str(&format!(
                        "  %{pfx}_w{c} = load <3 x float>, ptr %s_w2o_{c}, align 16\n\
                         \x20 %{pfx}_{cur} = insertvalue {rty} %{pfx}_{prev}, <3 x float> %{pfx}_w{c}, {cur}\n"
                    ));
                }
                for c in 0..4 {
                    let prev = 19 + c;
                    let cur = 20 + c;
                    blk.push_str(&format!(
                        "  %{pfx}_o{c} = load <3 x float>, ptr %s_o2w_{c}, align 16\n\
                         \x20 %{pfx}_{cur} = insertvalue {rty} %{pfx}_{prev}, <3 x float> %{pfx}_o{c}, {cur}\n"
                    ));
                }
            }
            blk
        };
        let in_last = |pfx: &str| if has_world { format!("%{pfx}_23") } else { format!("%{pfx}_15") };
        s.push_str(&format!(
            "in_loop_hdr:\n\
             \x20 %in_more = call i1 @__m2v.rq.proceed(i32 {inner_slot})\n\
             \x20 br i1 %in_more, label %in_cand, label %in_loop_done\n\n\
             in_loop_done:\n\
             \x20 store i32 0, ptr %s_act, align 4\n\
             \x20 br label %loop_latch\n\n\
             in_cand:\n\
             \x20 %in_ctype = call i32 @__m2v.rq.get_type(i32 {inner_slot}, i32 0)\n\
             \x20 %in_geom = call i32 @__m2v.rq.get_geometry_index(i32 {inner_slot}, i32 0)\n\
             \x20 %in_prim = call i32 @__m2v.rq.get_primitive_index(i32 {inner_slot}, i32 0)\n\
             \x20 %in_otmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
             \x20 %in_otmax = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
             \x20 %in_is_tri = icmp eq i32 %in_ctype, 0\n\
             \x20 br i1 %in_is_tri, label %in_hw_tri, label %in_non_tri\n\n\
             in_hw_tri:\n\
             \x20 %ih_t = call float @__m2v.rq.get_t(i32 {inner_slot}, i32 0)\n\
             \x20 %ih_b = call <2 x float> @__m2v.rq.get_barycentrics(i32 {inner_slot}, i32 0)\n\
             \x20 %ih_fr = call i1 @__m2v.rq.get_front_face(i32 {inner_slot}, i32 0)\n\
             \x20 %ih_cw32 = load i32, ptr %s_cw, align 4\n\
             \x20 %ih_cw = icmp ne i32 %ih_cw32, 0\n\
             \x20 %ih_f = xor i1 %ih_fr, %ih_cw\n\
             \x20 %ih_f32 = zext i1 %ih_f to i32\n\
             \x20 %ih_ge = fcmp oge float %ih_t, %in_otmin\n\
             \x20 %ih_le = fcmp ole float %ih_t, %in_otmax\n\
             \x20 %ih_ok = and i1 %ih_ge, %ih_le\n\
             {}"
            ,
            pack_in("iht", "1", "%ih_t", "%ih_b", "%ih_f32", "%in_prim", "%in_geom", "0.000000e+00")
        ));
        s.push_str(&format!(
            "  br i1 %ih_ok, label %in_ret_hw, label %in_loop_hdr\n\n\
             in_ret_hw:\n\
             \x20 br label %in_exit_sel\n\n\
             in_non_tri:\n\
             \x20 %in_cslot = load i64, ptr %s_cslot, align 8\n"
        ));
        if has_prim {
            s.push_str(&format!(
                "  %in_mhdr = call i64 @__m2v.rq.query.motion_check_blas_hdr(i64 %in_cslot, i32 %in_geom)\n\
                 \x20 %in_ism = icmp ne i64 %in_mhdr, 0\n\
                 \x20 br i1 %in_ism, label %in_do_motion, label %{in_post_prim}\n\n\
                 in_do_motion:\n\
                 \x20 %__m2v.rq.prim_data.in_iqgk = add i64 %in_mhdr, 4\n\
                 \x20 %in_gkp = inttoptr i64 %__m2v.rq.prim_data.in_iqgk to ptr addrspace(1)\n\
                 \x20 %in_gk = load i32, ptr addrspace(1) %in_gkp, align 4\n\
                 \x20 %in_imtri = icmp eq i32 %in_gk, 0\n\
                 \x20 %in_mro = call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {inner_slot})\n\
                 \x20 %in_mrd = call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {inner_slot})\n\
                 \x20 %in_mcw32 = load i32, ptr %s_cw, align 4\n\
                 \x20 %in_mcw = icmp ne i32 %in_mcw32, 0\n\
                 \x20 %in_mcull = load i32, ptr %s_cull, align 4\n\
                 \x20 br i1 %in_imtri, label %in_do_mtri, label %in_do_maabb\n\n\
                 in_do_mtri:\n\
                 \x20 %im_res = call <4 x float> @__m2v.rq.query.motion_tri_intersect(i64 %in_cslot, i64 %in_mhdr, i32 %in_prim, float %mtime, <3 x float> %in_mro, <3 x float> %in_mrd, float %in_otmin, float %in_otmax, i1 %in_mcw, i32 %in_mcull)\n\
                 \x20 %im_hf = extractelement <4 x float> %im_res, i64 0\n\
                 \x20 %im_t = extractelement <4 x float> %im_res, i64 1\n\
                 \x20 %im_u = extractelement <4 x float> %im_res, i64 2\n\
                 \x20 %im_v = extractelement <4 x float> %im_res, i64 3\n\
                 \x20 %im_h = fcmp ogt float %im_hf, 5.000000e-01\n\
                 \x20 %im_ge = fcmp oge float %im_t, %in_otmin\n\
                 \x20 %im_le = fcmp ole float %im_t, %in_otmax\n\
                 \x20 %im_rng = and i1 %im_ge, %im_le\n\
                 \x20 %im_ok = and i1 %im_h, %im_rng\n\
                 \x20 %im_f = fcmp ogt float %im_hf, 1.500000e+00\n\
                 \x20 %im_f32 = zext i1 %im_f to i32\n\
                 \x20 %im_b0 = insertelement <2 x float> poison, float %im_u, i64 0\n\
                 \x20 %im_b = insertelement <2 x float> %im_b0, float %im_v, i64 1\n\
                 {}"
                ,
                pack_in("imt", "1", "%im_t", "%im_b", "%im_f32", "%in_prim", "%in_geom", "0.000000e+00")
            ));
            s.push_str(&format!(
                "  br i1 %im_ok, label %in_ret_mtri, label %in_loop_hdr\n\n\
                 in_ret_mtri:\n\
                 \x20 br label %in_exit_sel\n\n\
                 in_do_maabb:\n\
                 \x20 %ima_ok = call i1 @__m2v.rq.query.motion_aabb_test(i64 %in_cslot, i64 %in_mhdr, i32 %in_prim, float %mtime, <3 x float> %in_mro, <3 x float> %in_mrd, float %in_otmin, float %in_otmax)\n\
                 {}"
                ,
                pack_in("ima", "2", "0.000000e+00", "zeroinitializer", "0", "%in_prim", "%in_geom", "0.000000e+00")
            ));
            s.push_str(
                "  br i1 %ima_ok, label %in_ret_maabb, label %in_loop_hdr\n\n\
                 in_ret_maabb:\n\
                 \x20 br label %in_exit_sel\n\n",
            );
        } else {
            s.push_str(&format!("  br label %{in_post_prim}\n\n"));
        }
        if has_curve {
            s.push_str(&format!(
                "in_check_curve:\n\
                 \x20 %in_chdr = call i64 @__m2v.rq.query.check_curve_hdr(i64 %in_cslot, i32 %in_geom)\n\
                 \x20 %in_isc = icmp ne i64 %in_chdr, 0\n\
                 \x20 br i1 %in_isc, label %in_do_curve, label %in_plain_aabb\n\n\
                 in_do_curve:\n\
                 \x20 %ic_ro = call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {inner_slot})\n\
                 \x20 %ic_rd = call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {inner_slot})\n\
                 \x20 %ic_res = call <4 x float> @__m2v.rq.query.curve_intersect(i64 %in_cslot, i64 %in_chdr, i32 %in_prim, <3 x float> %ic_ro, <3 x float> %ic_rd, float %in_otmin, float %in_otmax)\n\
                 \x20 %ic_hf = extractelement <4 x float> %ic_res, i64 0\n\
                 \x20 %ic_t = extractelement <4 x float> %ic_res, i64 1\n\
                 \x20 %ic_u = extractelement <4 x float> %ic_res, i64 2\n\
                 \x20 %ic_s = extractelement <4 x float> %ic_res, i64 3\n\
                 \x20 %ic_seg = bitcast float %ic_s to i32\n\
                 \x20 %ic_h0 = fcmp ogt float %ic_hf, 5.000000e-01\n\
                 \x20 %ic_ge = fcmp oge float %ic_t, %in_otmin\n\
                 \x20 %ic_le = fcmp ole float %ic_t, %in_otmax\n\
                 \x20 %ic_rng = and i1 %ic_ge, %ic_le\n\
                 \x20 %ic_ok = and i1 %ic_h0, %ic_rng\n\
                 {}"
                ,
                pack_in("icv", "3", "%ic_t", "zeroinitializer", "0", "%ic_seg", "%in_geom", "%ic_u")
            ));
            s.push_str(
                "  br i1 %ic_ok, label %in_ret_curve, label %in_loop_hdr\n\n\
                 in_ret_curve:\n\
                 \x20 br label %in_exit_sel\n\n",
            );
        }
        s.push_str(&format!(
            "in_plain_aabb:\n\
             {}"
            ,
            pack_in("ipa", "2", "0.000000e+00", "zeroinitializer", "0", "%in_prim", "%in_geom", "0.000000e+00")
        ));
        s.push_str("  br label %in_exit_sel\n\n");

        let mut in_edges = vec![
            format!("[ {}, %in_ret_hw ]", in_last("iht")),
            format!("[ {}, %in_plain_aabb ]", in_last("ipa")),
        ];
        if has_prim {
            in_edges.push(format!("[ {}, %in_ret_mtri ]", in_last("imt")));
            in_edges.push(format!("[ {}, %in_ret_maabb ]", in_last("ima")));
        }
        if has_curve {
            in_edges.push(format!("[ {}, %in_ret_curve ]", in_last("icv")));
        }
        s.push_str(&format!(
            "in_exit_sel:\n\
             \x20 %in_ret = phi {rty} {}\n\
             \x20 ret {rty} %in_ret\n\n",
            in_edges.join(", ")
        ));
    }

    s.push_str(&format!(
        "exit:\n\
         \x20 ret {rty} %res\n\
         }}\n"
    ));
    out.push_str(&s);
}

#[allow(clippy::too_many_arguments)]
fn pack_result_named_blk(
    blk_label: &str,
    pfx: &str,
    rty: &str,
    has_world: bool,
    more: &str,
    in_act: &str,
    in_cw: &str,
    in_cull: &str,
    in_cslot: &str,
    ck: &str,
    ct: &str,
    cb: &str,
    cff: &str,
    cp: &str,
    cg: &str,
    cu: &str,
    ci: &str,
    cui: &str,
    cro: &str,
    crd: &str,
    br_target: &str,
) -> String {
    let mut s = format!(
        "{blk_label}:\n\
         \x20 %{pfx}_0 = insertvalue {rty} poison, i1 {more}, 0\n\
         \x20 %{pfx}_1 = insertvalue {rty} %{pfx}_0, i32 {in_act}, 1\n\
         \x20 %{pfx}_2 = insertvalue {rty} %{pfx}_1, i32 {in_cw}, 2\n\
         \x20 %{pfx}_3 = insertvalue {rty} %{pfx}_2, i32 {in_cull}, 3\n\
         \x20 %{pfx}_4 = insertvalue {rty} %{pfx}_3, i64 {in_cslot}, 4\n\
         \x20 %{pfx}_5 = insertvalue {rty} %{pfx}_4, i32 {ck}, 5\n\
         \x20 %{pfx}_6 = insertvalue {rty} %{pfx}_5, float {ct}, 6\n\
         \x20 %{pfx}_7 = insertvalue {rty} %{pfx}_6, <2 x float> {cb}, 7\n\
         \x20 %{pfx}_8 = insertvalue {rty} %{pfx}_7, i32 {cff}, 8\n\
         \x20 %{pfx}_9 = insertvalue {rty} %{pfx}_8, i32 {cp}, 9\n\
         \x20 %{pfx}_10 = insertvalue {rty} %{pfx}_9, i32 {cg}, 10\n\
         \x20 %{pfx}_11 = insertvalue {rty} %{pfx}_10, float {cu}, 11\n\
         \x20 %{pfx}_12 = insertvalue {rty} %{pfx}_11, i32 {ci}, 12\n\
         \x20 %{pfx}_13 = insertvalue {rty} %{pfx}_12, i32 {cui}, 13\n\
         \x20 %{pfx}_14 = insertvalue {rty} %{pfx}_13, <3 x float> {cro}, 14\n\
         \x20 %{pfx}_15 = insertvalue {rty} %{pfx}_14, <3 x float> {crd}, 15\n"
    );
    let mut last_idx = 15;
    if has_world {
        for c in 0..4 {
            let cur = 16 + c;
            s.push_str(&format!(
                "  %{pfx}_{cur} = insertvalue {rty} %{pfx}_{last_idx}, <3 x float> zeroinitializer, {cur}\n"
            ));
            last_idx = cur;
        }
        for c in 0..4 {
            let cur = 20 + c;
            s.push_str(&format!(
                "  %{pfx}_{cur} = insertvalue {rty} %{pfx}_{last_idx}, <3 x float> zeroinitializer, {cur}\n"
            ));
            last_idx = cur;
        }
    }
    s.push_str(&format!(
        "  %{pfx}_fin = insertvalue {rty} %{pfx}_{last_idx}, i1 {more}, 0\n\
         \x20 br label %{br_target}\n\n"
    ));
    s
}

/// Emit `@__m2v.rq.{prim_table_bda,prim_table_mask,slot_as_bda}` declarations and the structured
/// plain-LLVM-IR `@__m2v.rq.query.{probe_prim_slot,lookup_prim_data}` helpers (deduplicated once
/// per module, only emitted when `GARNETX_CAP_RT_PRIMITIVE_DATA` is enabled and prim data is read).
pub(super) fn append_prim_data_lookup_support(out: &mut String) {
    let decls = [
        "declare i64 @__m2v.rq.prim_table_bda()",
        "declare i32 @__m2v.rq.prim_table_mask()",
        "declare i64 @__m2v.rq.slot_as_bda(i32)",
    ];
    for d in decls {
        if !out.contains(d) {
            out.push_str(d);
            out.push('\n');
        }
    }
    if !out.contains("define internal i64 @__m2v.rq.query.probe_prim_slot(") {
        out.push_str(
            "\ndefine internal i64 @__m2v.rq.query.probe_prim_slot(i64 %tbl_bda, i32 %mask, i64 %key) {\n\
             entry:\n\
             \x20 %h0 = lshr i64 %key, 8\n\
             \x20 %h1 = mul i64 %h0, 7046029254386353131\n\
             \x20 %h2 = lshr i64 %h1, 32\n\
             \x20 %h3 = xor i64 %h1, %h2\n\
             \x20 %h4 = trunc i64 %h3 to i32\n\
             \x20 %start = and i32 %h4, %mask\n\
             \x20 br label %loop_hdr\n\
             \n\
             loop_hdr:\n\
             \x20 %step = phi i32 [ 0, %entry ], [ %step_next, %loop_latch ]\n\
             \x20 %done = phi i1 [ false, %entry ], [ %done_next, %loop_latch ]\n\
             \x20 %found = phi i64 [ 0, %entry ], [ %found_next, %loop_latch ]\n\
             \x20 %not_done = xor i1 %done, true\n\
             \x20 %in_lim = icmp ult i32 %step, 32\n\
             \x20 %cont = and i1 %not_done, %in_lim\n\
             \x20 br i1 %cont, label %loop_body, label %exit\n\
             \n\
             loop_body:\n\
             \x20 %idx0 = add i32 %start, %step\n\
             \x20 %idx = and i32 %idx0, %mask\n\
             \x20 %idx64 = zext i32 %idx to i64\n\
             \x20 %off = shl i64 %idx64, 5\n\
             \x20 %__m2v.rq.prim_data.slot_addr = add i64 %tbl_bda, %off\n\
             \x20 %slot_ptr = inttoptr i64 %__m2v.rq.prim_data.slot_addr to ptr addrspace(1)\n\
             \x20 %slot_key = load i64, ptr addrspace(1) %slot_ptr, align 8\n\
             \x20 %is_hit = icmp eq i64 %slot_key, %key\n\
             \x20 %is_empty = icmp eq i64 %slot_key, 0\n\
             \x20 %done_next = or i1 %is_hit, %is_empty\n\
             \x20 %found_next = select i1 %is_hit, i64 %__m2v.rq.prim_data.slot_addr, i64 0\n\
             \x20 br label %loop_latch\n\
             \n\
             loop_latch:\n\
             \x20 %step_next = add i32 %step, 1\n\
             \x20 br label %loop_hdr\n\
             \n\
             exit:\n\
             \x20 ret i64 %found\n\
             }\n",
        );
    }
    if !out.contains("define internal i64 @__m2v.rq.query.root_slot(") {
        out.push_str(
            "\ndefine internal i64 @__m2v.rq.query.root_slot(i64 %root_bda) {\n\
             entry:\n\
             \x20 %tbl_bda = call i64 @__m2v.rq.prim_table_bda()\n\
             \x20 %mask = call i32 @__m2v.rq.prim_table_mask()\n\
             \x20 %root_ok = icmp ugt i64 %root_bda, 1\n\
             \x20 %tbl_ok = icmp ne i64 %tbl_bda, 0\n\
             \x20 %ok = and i1 %root_ok, %tbl_ok\n\
             \x20 br i1 %ok, label %probe, label %done\n\
             probe:\n\
             \x20 %slot = call i64 @__m2v.rq.query.probe_prim_slot(i64 %tbl_bda, i32 %mask, i64 %root_bda)\n\
             \x20 br label %done\n\
             done:\n\
             \x20 %result = phi i64 [ 0, %entry ], [ %slot, %probe ]\n\
             \x20 ret i64 %result\n\
             }\n",
        );
    }
    if !out.contains("define internal i64 @__m2v.rq.query.lookup_blas_slot(") {
        out.push_str(
            "\ndefine internal i64 @__m2v.rq.query.lookup_blas_slot(i64 %s1_addr, i32 %has_inst, i32 %inst_id) {\n\
             entry:\n\
             \x20 %s1_ok = icmp ne i64 %s1_addr, 0\n\
             \x20 br i1 %s1_ok, label %read_s1, label %after_probe1\n\
             \n\
             read_s1:\n\
             \x20 %__m2v.rq.prim_data.bs1_p8 = add i64 %s1_addr, 8\n\
             \x20 %s1_pay_ptr = inttoptr i64 %__m2v.rq.prim_data.bs1_p8 to ptr addrspace(1)\n\
             \x20 %s1_pay = load i64, ptr addrspace(1) %s1_pay_ptr, align 8\n\
             \x20 %__m2v.rq.prim_data.bs1_p16 = add i64 %s1_addr, 16\n\
             \x20 %s1_cnt_ptr = inttoptr i64 %__m2v.rq.prim_data.bs1_p16 to ptr addrspace(1)\n\
             \x20 %s1_cnt = load i32, ptr addrspace(1) %s1_cnt_ptr, align 4\n\
             \x20 %__m2v.rq.prim_data.bs1_p28 = add i64 %s1_addr, 28\n\
             \x20 %s1_knd_ptr = inttoptr i64 %__m2v.rq.prim_data.bs1_p28 to ptr addrspace(1)\n\
             \x20 %s1_knd = load i32, ptr addrspace(1) %s1_knd_ptr, align 4\n\
             \x20 %want_inst = icmp ne i32 %has_inst, 0\n\
             \x20 %is_tlas_s = icmp eq i32 %s1_knd, 1\n\
             \x20 %is_tlas_m = icmp eq i32 %s1_knd, 2\n\
             \x20 %is_tlas = or i1 %is_tlas_s, %is_tlas_m\n\
             \x20 %do_tlas = and i1 %want_inst, %is_tlas\n\
             \x20 br i1 %do_tlas, label %tlas_check, label %blas_check\n\
             \n\
             tlas_check:\n\
             \x20 %tlas_pay_ok = icmp ne i64 %s1_pay, 0\n\
             \x20 %inst_in_b = icmp ult i32 %inst_id, %s1_cnt\n\
             \x20 %tlas_ok = and i1 %tlas_pay_ok, %inst_in_b\n\
             \x20 br i1 %tlas_ok, label %tlas_load, label %tlas_done\n\
             \n\
             tlas_load:\n\
             \x20 %__m2v.rq.prim_data.bs1_p20 = add i64 %s1_addr, 20\n\
             \x20 %s1_str_ptr = inttoptr i64 %__m2v.rq.prim_data.bs1_p20 to ptr addrspace(1)\n\
             \x20 %s1_str = load i32, ptr addrspace(1) %s1_str_ptr, align 4\n\
             \x20 %__m2v.rq.prim_data.bs1_p24 = add i64 %s1_addr, 24\n\
             \x20 %s1_ref_ptr = inttoptr i64 %__m2v.rq.prim_data.bs1_p24 to ptr addrspace(1)\n\
             \x20 %s1_ref = load i32, ptr addrspace(1) %s1_ref_ptr, align 4\n\
             \x20 %inst64 = zext i32 %inst_id to i64\n\
             \x20 %str64 = zext i32 %s1_str to i64\n\
             \x20 %ref64 = zext i32 %s1_ref to i64\n\
             \x20 %inst_off0 = mul i64 %inst64, %str64\n\
             \x20 %inst_off = add i64 %inst_off0, %ref64\n\
             \x20 %__m2v.rq.prim_data.bblas_ref = add i64 %s1_pay, %inst_off\n\
             \x20 %blas_ref_ptr = inttoptr i64 %__m2v.rq.prim_data.bblas_ref to ptr addrspace(1)\n\
             \x20 %blas_bda = load i64, ptr addrspace(1) %blas_ref_ptr, align 8\n\
             \x20 %blas_bda_ok = icmp ugt i64 %blas_bda, 1\n\
             \x20 br i1 %blas_bda_ok, label %probe2, label %tlas_load_done\n\
             \n\
             probe2:\n\
             \x20 %tbl_bda = call i64 @__m2v.rq.prim_table_bda()\n\
             \x20 %mask = call i32 @__m2v.rq.prim_table_mask()\n\
             \x20 %s2_addr = call i64 @__m2v.rq.query.probe_prim_slot(i64 %tbl_bda, i32 %mask, i64 %blas_bda)\n\
             \x20 %s2_ok = icmp ne i64 %s2_addr, 0\n\
             \x20 br i1 %s2_ok, label %read_s2, label %probe2_done\n\
             \n\
             read_s2:\n\
             \x20 %__m2v.rq.prim_data.bs2_p28 = add i64 %s2_addr, 28\n\
             \x20 %s2_knd_ptr = inttoptr i64 %__m2v.rq.prim_data.bs2_p28 to ptr addrspace(1)\n\
             \x20 %s2_knd = load i32, ptr addrspace(1) %s2_knd_ptr, align 4\n\
             \x20 %s2_is_blas = icmp eq i32 %s2_knd, 0\n\
             \x20 %s2_res = select i1 %s2_is_blas, i64 %s2_addr, i64 0\n\
             \x20 br label %probe2_done\n\
             \n\
             probe2_done:\n\
             \x20 %p2_slot = phi i64 [ %s2_res, %read_s2 ], [ 0, %probe2 ]\n\
             \x20 br label %tlas_load_done\n\
             \n\
             tlas_load_done:\n\
             \x20 %tl_slot = phi i64 [ %p2_slot, %probe2_done ], [ 0, %tlas_load ]\n\
             \x20 br label %tlas_done\n\
             \n\
             tlas_done:\n\
             \x20 %td_slot = phi i64 [ %tl_slot, %tlas_load_done ], [ 0, %tlas_check ]\n\
             \x20 br label %blas_merge\n\
             \n\
             blas_check:\n\
             \x20 %s1_is_blas = icmp eq i32 %s1_knd, 0\n\
             \x20 %s1_res = select i1 %s1_is_blas, i64 %s1_addr, i64 0\n\
             \x20 br label %blas_merge\n\
             \n\
             blas_merge:\n\
             \x20 %slot_res = phi i64 [ %td_slot, %tlas_done ], [ %s1_res, %blas_check ]\n\
             \x20 br label %after_probe1\n\
             \n\
             after_probe1:\n\
             \x20 %res = phi i64 [ %slot_res, %blas_merge ], [ 0, %entry ]\n\
             \x20 ret i64 %res\n\
             }\n",
        );
    }
}

fn append_prim_data_address_support(out: &mut String) {
    append_prim_data_lookup_support(out);
    if !out.contains("define internal i64 @__m2v.rq.query.lookup_prim_data(") {
        out.push_str(
            "\ndefine internal i64 @__m2v.rq.query.lookup_prim_data(i64 %root_slot, i32 %has_inst, i32 %inst_id, i32 %geom_id, i32 %prim_id) {\n\
             entry:\n\
             \x20 %slot = call i64 @__m2v.rq.query.lookup_blas_slot(i64 %root_slot, i32 %has_inst, i32 %inst_id)\n\
             \x20 %ok = icmp ne i64 %slot, 0\n\
             \x20 br i1 %ok, label %blas_merge, label %after_probe1\n\
             blas_merge:\n\
             \x20 %__m2v.rq.prim_data.geom_pay = add i64 %slot, 8\n\
             \x20 %pay_ptr = inttoptr i64 %__m2v.rq.prim_data.geom_pay to ptr addrspace(1)\n\
             \x20 %geom_tbl = load i64, ptr addrspace(1) %pay_ptr, align 8\n\
             \x20 %__m2v.rq.prim_data.geom_count = add i64 %slot, 16\n\
             \x20 %count_ptr = inttoptr i64 %__m2v.rq.prim_data.geom_count to ptr addrspace(1)\n\
             \x20 %geom_cnt = load i32, ptr addrspace(1) %count_ptr, align 4\n\
             \x20 %gtbl_ok = icmp ne i64 %geom_tbl, 0\n\
             \x20 %geom_in_b = icmp ult i32 %geom_id, %geom_cnt\n\
             \x20 %geom_ok = and i1 %gtbl_ok, %geom_in_b\n\
             \x20 br i1 %geom_ok, label %read_geom, label %after_geom\n\
             \n\
             read_geom:\n\
             \x20 %geom64 = zext i32 %geom_id to i64\n\
             \x20 %geom_off = shl i64 %geom64, 4\n\
             \x20 %__m2v.rq.prim_data.g0 = add i64 %geom_tbl, %geom_off\n\
             \x20 %g_data_ptr = inttoptr i64 %__m2v.rq.prim_data.g0 to ptr addrspace(1)\n\
             \x20 %g_data = load i64, ptr addrspace(1) %g_data_ptr, align 8\n\
             \x20 %__m2v.rq.prim_data.g8 = add i64 %__m2v.rq.prim_data.g0, 8\n\
             \x20 %g_str_ptr = inttoptr i64 %__m2v.rq.prim_data.g8 to ptr addrspace(1)\n\
             \x20 %g_str = load i32, ptr addrspace(1) %g_str_ptr, align 4\n\
             \x20 %__m2v.rq.prim_data.g12 = add i64 %__m2v.rq.prim_data.g0, 12\n\
             \x20 %g_pcnt_ptr = inttoptr i64 %__m2v.rq.prim_data.g12 to ptr addrspace(1)\n\
             \x20 %g_pcnt = load i32, ptr addrspace(1) %g_pcnt_ptr, align 4\n\
             \x20 %g_data_ok = icmp ne i64 %g_data, 0\n\
             \x20 %prim_in_b = icmp ult i32 %prim_id, %g_pcnt\n\
             \x20 %prim_ok = and i1 %g_data_ok, %prim_in_b\n\
             \x20 %prim64 = zext i32 %prim_id to i64\n\
             \x20 %g_str64 = zext i32 %g_str to i64\n\
             \x20 %prim_off = mul i64 %prim64, %g_str64\n\
             \x20 %prim_addr = add i64 %g_data, %prim_off\n\
             \x20 %final_addr = select i1 %prim_ok, i64 %prim_addr, i64 0\n\
             \x20 br label %after_geom\n\
             \n\
             after_geom:\n\
             \x20 %geom_res = phi i64 [ %final_addr, %read_geom ], [ 0, %blas_merge ]\n\
             \x20 br label %after_probe1\n\
             \n\
             after_probe1:\n\
             \x20 %res = phi i64 [ %geom_res, %after_geom ], [ 0, %entry ]\n\
             \x20 ret i64 %res\n\
             }\n",
        );
    }
}

fn emit_curve_extreme(out: &mut String, name: &str, values: &[impl AsRef<str>; 4], op: &str) {
    let mut best = values[0].as_ref().to_owned();
    for (i, value) in values[1..].iter().enumerate() {
        let value = value.as_ref();
        let dst = if i == 2 { name.to_owned() } else { format!("{name}_{i}") };
        out.push_str(&format!("  %{dst}_take = fcmp {op} float %{value}, %{best}\n  %{dst} = select i1 %{dst}_take, float %{value}, float %{best}\n"));
        best = dst;
    }
}


/// Emit curve RT lookup + analytic/Phantom cubic-Bezier ray-curve intersection helpers.
/// Called when `GARNETX_CAP_RT_CURVES` is enabled and any `intersection_query` or `intersect`
/// call uses `curve_data`. All BDA pointers use `%__m2v.rq.prim_data.*` scalar reads and
/// structured diamond/single-loop CFGs without nested loops or dynamic array allocas.
fn append_curve_rt_support(out: &mut String) {
    append_prim_data_lookup_support(out);
    for decl in [
        "declare float @air.sqrt.f32(float)",
        "declare float @llvm.fabs.f32(float)",
    ] {
        let prefix = decl.split('(').next().unwrap_or(decl);
        if !out.contains(&format!("{prefix}(")) {
            out.push_str(decl);
            out.push('\n');
        }
    }

    if !out.contains("define internal i64 @__m2v.rq.query.check_curve_hdr(") {
        out.push_str(
            "\ndefine internal i64 @__m2v.rq.query.check_curve_hdr(i64 %blas_slot, i32 %geom_id) {\n\
             entry:\n\
             \x20 %slot_ok = icmp ne i64 %blas_slot, 0\n\
             \x20 br i1 %slot_ok, label %read_slot, label %exit\n\
             \n\
             read_slot:\n\
             \x20 %__m2v.rq.prim_data.ch_p8 = add i64 %blas_slot, 8\n\
             \x20 %pay_p = inttoptr i64 %__m2v.rq.prim_data.ch_p8 to ptr addrspace(1)\n\
             \x20 %pay = load i64, ptr addrspace(1) %pay_p, align 8\n\
             \x20 %__m2v.rq.prim_data.ch_p16 = add i64 %blas_slot, 16\n\
             \x20 %cnt_p = inttoptr i64 %__m2v.rq.prim_data.ch_p16 to ptr addrspace(1)\n\
             \x20 %cnt = load i32, ptr addrspace(1) %cnt_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ch_p20 = add i64 %blas_slot, 20\n\
             \x20 %aux_p = inttoptr i64 %__m2v.rq.prim_data.ch_p20 to ptr addrspace(1)\n\
             \x20 %aux_off = load i32, ptr addrspace(1) %aux_p, align 4\n\
             \x20 %pay_ok = icmp ne i64 %pay, 0\n\
             \x20 %aux_ok = icmp ne i32 %aux_off, 0\n\
             \x20 %g_ok = icmp ult i32 %geom_id, %cnt\n\
             \x20 %p_a = and i1 %pay_ok, %aux_ok\n\
             \x20 %hdr_in = and i1 %p_a, %g_ok\n\
             \x20 br i1 %hdr_in, label %read_hdr, label %slot_done\n\
             \n\
             read_hdr:\n\
             \x20 %aux64 = zext i32 %aux_off to i64\n\
             \x20 %g64 = zext i32 %geom_id to i64\n\
             \x20 %goff = mul i64 %g64, 48\n\
             \x20 %base = add i64 %pay, %aux64\n\
             \x20 %__m2v.rq.prim_data.chdr = add i64 %base, %goff\n\
             \x20 %mag_p = inttoptr i64 %__m2v.rq.prim_data.chdr to ptr addrspace(1)\n\
             \x20 %mag = load i32, ptr addrspace(1) %mag_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ch_sc = add i64 %__m2v.rq.prim_data.chdr, 20\n\
             \x20 %sc_p = inttoptr i64 %__m2v.rq.prim_data.ch_sc to ptr addrspace(1)\n\
             \x20 %sc = load i32, ptr addrspace(1) %sc_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ch_ss = add i64 %__m2v.rq.prim_data.chdr, 24\n\
             \x20 %ss_p = inttoptr i64 %__m2v.rq.prim_data.ch_ss to ptr addrspace(1)\n\
             \x20 %ss = load i32, ptr addrspace(1) %ss_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ch_so = add i64 %__m2v.rq.prim_data.chdr, 32\n\
             \x20 %so_p = inttoptr i64 %__m2v.rq.prim_data.ch_so to ptr addrspace(1)\n\
             \x20 %so = load i64, ptr addrspace(1) %so_p, align 8\n\
             \x20 %mag_ok = icmp eq i32 %mag, 1381253974\n\
             \x20 %sc_ok = icmp ne i32 %sc, 0\n\
             \x20 %ss_ok = icmp ne i32 %ss, 0\n\
             \x20 %so_ok = icmp ne i64 %so, 0\n\
             \x20 %ok0 = and i1 %mag_ok, %sc_ok\n\
             \x20 %ok1 = and i1 %ss_ok, %so_ok\n\
             \x20 %all_ok = and i1 %ok0, %ok1\n\
             \x20 %hdr_res = select i1 %all_ok, i64 %__m2v.rq.prim_data.chdr, i64 0\n\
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

    if !out.contains("define internal <4 x float> @__m2v.rq.query.curve_intersect(") {
        out.push_str(
            "\ndefine internal <4 x float> @__m2v.rq.query.curve_intersect(i64 %blas_slot, i64 %curve_hdr, i32 %aabb_id, <3 x float> %ro, <3 x float> %rd, float %tmin, float %tmax) {\n\
             entry:\n\
             \x20 %b_ok = icmp ne i64 %blas_slot, 0\n\
             \x20 %h_ok = icmp ne i64 %curve_hdr, 0\n\
             \x20 %t_ok = fcmp oge float %tmax, %tmin\n\
             \x20 %e0 = and i1 %b_ok, %h_ok\n\
             \x20 %e_ok = and i1 %e0, %t_ok\n\
             \x20 br i1 %e_ok, label %read_meta, label %exit\n\
             \n\
             read_meta:\n\
             \x20 %__m2v.rq.prim_data.ci_p8 = add i64 %blas_slot, 8\n\
             \x20 %pay_p = inttoptr i64 %__m2v.rq.prim_data.ci_p8 to ptr addrspace(1)\n\
             \x20 %pay = load i64, ptr addrspace(1) %pay_p, align 8\n\
             \x20 %__m2v.rq.prim_data.ci_ct = add i64 %curve_hdr, 4\n\
             \x20 %ct_p = inttoptr i64 %__m2v.rq.prim_data.ci_ct to ptr addrspace(1)\n\
             \x20 %ctype = load i32, ptr addrspace(1) %ct_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ci_cp = add i64 %curve_hdr, 12\n\
             \x20 %cp_p = inttoptr i64 %__m2v.rq.prim_data.ci_cp to ptr addrspace(1)\n\
             \x20 %caps = load i32, ptr addrspace(1) %cp_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ci_sc = add i64 %curve_hdr, 20\n\
             \x20 %sc_p = inttoptr i64 %__m2v.rq.prim_data.ci_sc to ptr addrspace(1)\n\
             \x20 %sc = load i32, ptr addrspace(1) %sc_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ci_ss = add i64 %curve_hdr, 24\n\
             \x20 %ss_p = inttoptr i64 %__m2v.rq.prim_data.ci_ss to ptr addrspace(1)\n\
             \x20 %ss = load i32, ptr addrspace(1) %ss_p, align 4\n\
             \x20 %__m2v.rq.prim_data.ci_so = add i64 %curve_hdr, 32\n\
             \x20 %so_p = inttoptr i64 %__m2v.rq.prim_data.ci_so to ptr addrspace(1)\n\
             \x20 %so = load i64, ptr addrspace(1) %so_p, align 8\n\
             \x20 %lim = mul i32 %sc, %ss\n\
             \x20 %in_b = icmp ult i32 %aabb_id, %lim\n\
             \x20 %pay_ok = icmp ne i64 %pay, 0\n\
             \x20 %so_ok = icmp ne i64 %so, 0\n\
             \x20 %rdx = extractelement <3 x float> %rd, i64 0\n\
             \x20 %rdy = extractelement <3 x float> %rd, i64 1\n\
             \x20 %rdz = extractelement <3 x float> %rd, i64 2\n\
             \x20 %d2x = fmul float %rdx, %rdx\n\
             \x20 %d2y = fmul float %rdy, %rdy\n\
             \x20 %d2z = fmul float %rdz, %rdz\n\
             \x20 %d2xy = fadd float %d2x, %d2y\n\
             \x20 %d2 = fadd float %d2xy, %d2z\n\
             \x20 %d2_ok = fcmp ogt float %d2, 0x3BC79CA100000000\n\
             \x20 %m0 = and i1 %in_b, %pay_ok\n\
             \x20 %m1 = and i1 %so_ok, %d2_ok\n\
             \x20 %meta_ok = and i1 %m0, %m1\n\
             \x20 br i1 %meta_ok, label %load_seg, label %meta_done\n\
             \n\
             load_seg:\n\
             \x20 %seg_base = add i64 %pay, %so\n\
             \x20 %a64 = zext i32 %aabb_id to i64\n\
             \x20 %aoff = mul i64 %a64, 80\n\
             \x20 %__m2v.rq.prim_data.seg = add i64 %seg_base, %aoff\n",
        );
        // Load all 16 floats of b[4][4] (offsets 0..60).
        for i in 0..16u32 {
            let off = i * 4;
            let row = i / 4;
            let col = i % 4;
            if off == 0 {
                out.push_str(
                    "  %b0_0_p = inttoptr i64 %__m2v.rq.prim_data.seg to ptr addrspace(1)\n\
                     \x20 %b0_0 = load float, ptr addrspace(1) %b0_0_p, align 4\n",
                );
            } else {
                out.push_str(&format!(
                    "  %__m2v.rq.prim_data.sb_{off} = add i64 %__m2v.rq.prim_data.seg, {off}\n\
                     \x20 %b{row}_{col}_p = inttoptr i64 %__m2v.rq.prim_data.sb_{off} to ptr addrspace(1)\n\
                     \x20 %b{row}_{col} = load float, ptr addrspace(1) %b{row}_{col}_p, align 4\n"
                ));
            }
        }
        out.push_str(
            "  %__m2v.rq.prim_data.st0 = add i64 %__m2v.rq.prim_data.seg, 64\n\
             \x20 %st0_p = inttoptr i64 %__m2v.rq.prim_data.st0 to ptr addrspace(1)\n\
             \x20 %seg_t0 = load float, ptr addrspace(1) %st0_p, align 4\n\
             \x20 %__m2v.rq.prim_data.st1 = add i64 %__m2v.rq.prim_data.seg, 68\n\
             \x20 %st1_p = inttoptr i64 %__m2v.rq.prim_data.st1 to ptr addrspace(1)\n\
             \x20 %seg_t1 = load float, ptr addrspace(1) %st1_p, align 4\n\
             \x20 %__m2v.rq.prim_data.sid = add i64 %__m2v.rq.prim_data.seg, 72\n\
             \x20 %sid_p = inttoptr i64 %__m2v.rq.prim_data.sid to ptr addrspace(1)\n\
             \x20 %seg_id = load i32, ptr addrspace(1) %sid_p, align 4\n\
             \x20 %seg_id_f = bitcast i32 %seg_id to float\n\
             \x20 %dlen = call float @air.sqrt.f32(float %d2)\n\
             \x20 %inv_dlen = fdiv float 1.000000e+00, %dlen\n\
             \x20 %wnx = fmul float %rdx, %inv_dlen\n\
             \x20 %wny = fmul float %rdy, %inv_dlen\n\
             \x20 %wnz = fmul float %rdz, %inv_dlen\n\
             \x20 %smin = fmul float %tmin, %dlen\n\
             \x20 %smax = fmul float %tmax, %dlen\n\
             \x20 %awx = call float @llvm.fabs.f32(float %wnx)\n\
             \x20 %gt90 = fcmp ogt float %awx, 0x3FECCCCCC0000000\n\
             \x20 %n_wnz = fsub float -0.000000e+00, %wnz\n\
             \x20 %n_wny = fsub float -0.000000e+00, %wny\n\
             \x20 %u0x = select i1 %gt90, float 0.000000e+00, float %n_wnz\n\
             \x20 %u0y = select i1 %gt90, float %wnz, float 0.000000e+00\n\
             \x20 %u0z = select i1 %gt90, float %n_wny, float %wnx\n\
             \x20 %u0x2 = fmul float %u0x, %u0x\n\
             \x20 %u0y2 = fmul float %u0y, %u0y\n\
             \x20 %u0z2 = fmul float %u0z, %u0z\n\
             \x20 %u0_xy = fadd float %u0x2, %u0y2\n\
             \x20 %u0_2 = fadd float %u0_xy, %u0z2\n\
             \x20 %ulen = call float @air.sqrt.f32(float %u0_2)\n\
             \x20 %iu = fdiv float 1.000000e+00, %ulen\n\
             \x20 %ux = fmul float %u0x, %iu\n\
             \x20 %uy = fmul float %u0y, %iu\n\
             \x20 %uz = fmul float %u0z, %iu\n\
             \x20 %wy_uz = fmul float %wny, %uz\n\
             \x20 %wz_uy = fmul float %wnz, %uy\n\
             \x20 %vx = fsub float %wy_uz, %wz_uy\n\
             \x20 %wz_ux = fmul float %wnz, %ux\n\
             \x20 %wx_uz = fmul float %wnx, %uz\n\
             \x20 %vy = fsub float %wz_ux, %wx_uz\n\
             \x20 %wx_uy = fmul float %wnx, %uy\n\
             \x20 %wy_ux = fmul float %wny, %ux\n\
             \x20 %vz = fsub float %wx_uy, %wy_ux\n\
             \x20 %rox = extractelement <3 x float> %ro, i64 0\n\
             \x20 %roy = extractelement <3 x float> %ro, i64 1\n\
             \x20 %roz = extractelement <3 x float> %ro, i64 2\n",
        );
        // Transform control points into ray-centered (u_ax, v_ax, wn) frame.
        for i in 0..4u32 {
            out.push_str(&format!(
                "  %rel{i}_x = fsub float %b{i}_0, %rox\n\
                 \x20 %rel{i}_y = fsub float %b{i}_1, %roy\n\
                 \x20 %rel{i}_z = fsub float %b{i}_2, %roz\n\
                 \x20 %br{i}_x0 = fmul float %rel{i}_x, %ux\n\
                 \x20 %br{i}_x1 = fmul float %rel{i}_y, %uy\n\
                 \x20 %br{i}_x2 = fmul float %rel{i}_z, %uz\n\
                 \x20 %br{i}_x01 = fadd float %br{i}_x0, %br{i}_x1\n\
                 \x20 %br{i}_x = fadd float %br{i}_x01, %br{i}_x2\n\
                 \x20 %br{i}_y0 = fmul float %rel{i}_x, %vx\n\
                 \x20 %br{i}_y1 = fmul float %rel{i}_y, %vy\n\
                 \x20 %br{i}_y2 = fmul float %rel{i}_z, %vz\n\
                 \x20 %br{i}_y01 = fadd float %br{i}_y0, %br{i}_y1\n\
                 \x20 %br{i}_y = fadd float %br{i}_y01, %br{i}_y2\n\
                 \x20 %br{i}_z0 = fmul float %rel{i}_x, %wnx\n\
                 \x20 %br{i}_z1 = fmul float %rel{i}_y, %wny\n\
                 \x20 %br{i}_z2 = fmul float %rel{i}_z, %wnz\n\
                 \x20 %br{i}_z01 = fadd float %br{i}_z0, %br{i}_z1\n\
                 \x20 %br{i}_z = fadd float %br{i}_z01, %br{i}_z2\n"
            ));
        }
        // A Bezier lies inside its control hull. Include the disk/flat acceptance tolerance.
        emit_curve_extreme(out, "rmax", &["b0_3", "b1_3", "b2_3", "b3_3"], "ogt");
        for axis in ["x", "y", "z"] {
            let names = [0, 1, 2, 3].map(|i| format!("br{i}_{axis}"));
            for (side, op) in [("min", "olt"), ("max", "ogt")] {
                emit_curve_extreme(out, &format!("{axis}{side}"), &names, op);
            }
        }
        out.push_str(
            "  %is_flat = icmp eq i32 %ctype, 1\n\
             \x20 %is_round = icmp eq i32 %ctype, 0\n\
             \x20 %pad = fmul float %rmax, 0x3FF0000A80000000\n\
             \x20 %neg_pad = fneg float %pad\n\
             \x20 %left = fcmp olt float %xmax, %neg_pad\n\
             \x20 %right = fcmp ogt float %xmin, %pad\n\
             \x20 %below = fcmp olt float %ymax, %neg_pad\n\
             \x20 %above = fcmp ogt float %ymin, %pad\n\
             \x20 %zlo = fsub float %zmin, %pad\n\
             \x20 %zhi = fadd float %zmax, %pad\n\
             \x20 %before = fcmp olt float %zhi, %smin\n\
             \x20 %past = fcmp ogt float %zlo, %smax\n\
             \x20 %xmiss = or i1 %left, %right\n\
             \x20 %ymiss = or i1 %below, %above\n\
             \x20 %zmiss = or i1 %before, %past\n\
             \x20 %xymiss = or i1 %xmiss, %ymiss\n\
             \x20 %boxmiss = or i1 %xymiss, %zmiss\n\
             \x20 br i1 %boxmiss, label %meta_done, label %basis_dispatch\n\
             basis_dispatch:\n\
             \x20 %__m2v.rq.prim_data.ci_basis = add i64 %curve_hdr, 8\n\
             \x20 %basis_ptr = inttoptr i64 %__m2v.rq.prim_data.ci_basis to ptr addrspace(1)\n\
             \x20 %basis = load i32, ptr addrspace(1) %basis_ptr, align 4\n\
             \x20 %linear = icmp eq i32 %basis, 2\n\
             \x20 br i1 %linear, label %line_body, label %loop_hdr\n\
             line_body:\n\
             \x20 %line_dx = fsub float %b3_0, %b0_0\n\
             \x20 %line_dy = fsub float %b3_1, %b0_1\n\
             \x20 %line_dz = fsub float %b3_2, %b0_2\n\
             \x20 %line_ocx = fsub float %rox, %b0_0\n\
             \x20 %line_ocy = fsub float %roy, %b0_1\n\
             \x20 %line_ocz = fsub float %roz, %b0_2\n\
             \x20 %line_d2x = fmul float %line_dx, %line_dx\n\
             \x20 %line_d2y = fmul float %line_dy, %line_dy\n\
             \x20 %line_d2z = fmul float %line_dz, %line_dz\n\
             \x20 %line_d2xy = fadd float %line_d2x, %line_d2y\n\
             \x20 %line_d2 = fadd float %line_d2xy, %line_d2z\n\
             \x20 %line_dr = fsub float %b3_3, %b0_3\n\
             \x20 %line_regular = fcmp ogt float %line_d2, 0x3D71979980000000\n\
             \x20 br i1 %is_flat, label %line_flat, label %line_round\n\
             line_flat:\n\
             \x20 %su = fsub float %br3_x, %br0_x\n\
             \x20 %sv = fsub float %br3_y, %br0_y\n\
             \x20 %sz = fsub float %br3_z, %br0_z\n\
             \x20 %su2 = fmul float %su, %su\n\
             \x20 %sv2 = fmul float %sv, %sv\n\
             \x20 %flat_ss = fadd float %su2, %sv2\n\
             \x20 %pus = fmul float %br0_x, %su\n\
             \x20 %pvs = fmul float %br0_y, %sv\n\
             \x20 %uv = fadd float %pus, %pvs\n\
             \x20 %flat_regular = fcmp ogt float %flat_ss, 0x3D71979980000000\n\
             \x20 %flat_neg = fneg float %uv\n\
             \x20 %flat_div = fdiv float %flat_neg, %flat_ss\n\
             \x20 %flat_raw = select i1 %flat_regular, float %flat_div, float 5.000000e-01\n\
             \x20 %flat_neg_u = fcmp olt float %flat_raw, 0.000000e+00\n\
             \x20 %flat_nonneg = select i1 %flat_neg_u, float 0.000000e+00, float %flat_raw\n\
             \x20 %flat_over = fcmp ogt float %flat_nonneg, 1.000000e+00\n\
             \x20 %flat_u = select i1 %flat_over, float 1.000000e+00, float %flat_nonneg\n\
             \x20 %flat_stepx = fmul float %flat_u, %su\n\
             \x20 %flat_x = fadd float %br0_x, %flat_stepx\n\
             \x20 %flat_stepy = fmul float %flat_u, %sv\n\
             \x20 %flat_y = fadd float %br0_y, %flat_stepy\n\
             \x20 %flat_stepr = fmul float %flat_u, %line_dr\n\
             \x20 %flat_r = fadd float %b0_3, %flat_stepr\n\
             \x20 %flat_stepz = fmul float %flat_u, %sz\n\
             \x20 %flat_z = fadd float %br0_z, %flat_stepz\n\
             \x20 %fx2 = fmul float %flat_x, %flat_x\n\
             \x20 %fy2 = fmul float %flat_y, %flat_y\n\
             \x20 %flat_dist = fadd float %fx2, %fy2\n\
             \x20 %flat_r2 = fmul float %flat_r, %flat_r\n\
             \x20 %flat_inside = fcmp ole float %flat_dist, %flat_r2\n\
             \x20 %flat_geom = and i1 %line_regular, %flat_inside\n\
             \x20 %flat_r_ok = fcmp oge float %flat_r, 0.000000e+00\n\
             \x20 %flat_rng_lo = fcmp oge float %flat_z, %smin\n\
             \x20 %flat_rng_hi = fcmp ole float %flat_z, %smax\n\
             \x20 %flat_rng = and i1 %flat_rng_lo, %flat_rng_hi\n\
             \x20 %flat_bounds = and i1 %flat_r_ok, %flat_rng\n\
             \x20 %flat_ok = and i1 %flat_geom, %flat_bounds\n\
             \x20 %flat_hit = zext i1 %flat_ok to i32\n\
             \x20 br label %after_loop\n\
             line_round:\n\
             \x20 %ldr2 = fmul float %line_dr, %line_dr\n\
             \x20 %lden = fsub float %line_d2, %ldr2\n\
             \x20 %lden_abs = call float @llvm.fabs.f32(float %lden)\n\
             \x20 %lden_ok = fcmp ogt float %lden_abs, 0x3DDB7CDFE0000000\n\
             \x20 %locdx = fmul float %line_ocx, %line_dx\n\
             \x20 %locdy = fmul float %line_ocy, %line_dy\n\
             \x20 %locdz = fmul float %line_ocz, %line_dz\n\
             \x20 %locdxy = fadd float %locdx, %locdy\n\
             \x20 %locd = fadd float %locdxy, %locdz\n\
             \x20 %lrdr = fmul float %b0_3, %line_dr\n\
             \x20 %lk_num = fadd float %locd, %lrdr\n\
             \x20 %lk0 = fdiv float %lk_num, %lden\n\
             \x20 %ldwx = fmul float %wnx, %line_dx\n\
             \x20 %ldwy = fmul float %wny, %line_dy\n\
             \x20 %ldwz = fmul float %wnz, %line_dz\n\
             \x20 %ldwxy = fadd float %ldwx, %ldwy\n\
             \x20 %ldw = fadd float %ldwxy, %ldwz\n\
             \x20 %lk1 = fdiv float %ldw, %lden\n\
             \x20 %lk0dx = fmul float %lk0, %line_dx\n\
             \x20 %lpqx = fsub float %line_ocx, %lk0dx\n\
             \x20 %lk0dy = fmul float %lk0, %line_dy\n\
             \x20 %lpqy = fsub float %line_ocy, %lk0dy\n\
             \x20 %lk0dz = fmul float %lk0, %line_dz\n\
             \x20 %lpqz = fsub float %line_ocz, %lk0dz\n\
             \x20 %lk1dx = fmul float %lk1, %line_dx\n\
             \x20 %lvqx = fsub float %wnx, %lk1dx\n\
             \x20 %lk1dy = fmul float %lk1, %line_dy\n\
             \x20 %lvqy = fsub float %wny, %lk1dy\n\
             \x20 %lk1dz = fmul float %lk1, %line_dz\n\
             \x20 %lvqz = fsub float %wnz, %lk1dz\n\
             \x20 %lkdr = fmul float %lk0, %line_dr\n\
             \x20 %lrq = fadd float %b0_3, %lkdr\n\
             \x20 %lrq1 = fmul float %lk1, %line_dr\n\
             \x20 %lvq2x = fmul float %lvqx, %lvqx\n\
             \x20 %lvq2y = fmul float %lvqy, %lvqy\n\
             \x20 %lvq2z = fmul float %lvqz, %lvqz\n\
             \x20 %lvq2xy = fadd float %lvq2x, %lvq2y\n\
             \x20 %lvq2 = fadd float %lvq2xy, %lvq2z\n\
             \x20 %lrq12 = fmul float %lrq1, %lrq1\n\
             \x20 %lqa = fsub float %lvq2, %lrq12\n\
             \x20 %lpvx = fmul float %lpqx, %lvqx\n\
             \x20 %lpvy = fmul float %lpqy, %lvqy\n\
             \x20 %lpvz = fmul float %lpqz, %lvqz\n\
             \x20 %lpvxy = fadd float %lpvx, %lpvy\n\
             \x20 %lpv = fadd float %lpvxy, %lpvz\n\
             \x20 %lrr = fmul float %lrq, %lrq1\n\
             \x20 %lqb = fsub float %lpv, %lrr\n\
             \x20 %lpq2x = fmul float %lpqx, %lpqx\n\
             \x20 %lpq2y = fmul float %lpqy, %lpqy\n\
             \x20 %lpq2z = fmul float %lpqz, %lpqz\n\
             \x20 %lpq2xy = fadd float %lpq2x, %lpq2y\n\
             \x20 %lpq2 = fadd float %lpq2xy, %lpq2z\n\
             \x20 %lrq2 = fmul float %lrq, %lrq\n\
             \x20 %lqc = fsub float %lpq2, %lrq2\n\
             \x20 %lqb2 = fmul float %lqb, %lqb\n\
             \x20 %lac = fmul float %lqa, %lqc\n\
             \x20 %ldisc = fsub float %lqb2, %lac\n\
             \x20 %lsqrt = call float @air.sqrt.f32(float %ldisc)\n\
             \x20 %lqa_abs = call float @llvm.fabs.f32(float %lqa)\n\
             \x20 %lquad = fcmp ogt float %lqa_abs, 0x3DDB7CDFE0000000\n\
             \x20 %lneg_b = fneg float %lqb\n\
             \x20 %ln0 = fsub float %lneg_b, %lsqrt\n\
             \x20 %lroot0 = fdiv float %ln0, %lqa\n\
             \x20 %lneg_c = fneg float %lqc\n\
             \x20 %l2b = fadd float %lqb, %lqb\n\
             \x20 %lsingle = fdiv float %lneg_c, %l2b\n\
             \x20 %ls0 = select i1 %lquad, float %lroot0, float %lsingle\n\
             \x20 %ln1 = fadd float %lneg_b, %lsqrt\n\
             \x20 %ls1 = fdiv float %ln1, %lqa\n\
             \x20 %ldvalid = and i1 %line_regular, %lden_ok\n\
             \x20 %lreal = fcmp oge float %ldisc, 0.000000e+00\n\
             \x20 %lvalid = and i1 %ldvalid, %lreal\n\
             \x20 %l0ks = fmul float %lk1, %ls0\n\
             \x20 %l0u = fadd float %lk0, %l0ks\n\
             \x20 %l0segment_lo = fcmp oge float %l0u, 0.000000e+00\n\
             \x20 %l0segment_hi = fcmp ole float %l0u, 1.000000e+00\n\
             \x20 %l0segment = and i1 %l0segment_lo, %l0segment_hi\n\
             \x20 %l0ray_lo = fcmp oge float %ls0, %smin\n\
             \x20 %l0ray_hi = fcmp ole float %ls0, %smax\n\
             \x20 %l0ray = and i1 %l0ray_lo, %l0ray_hi\n\
             \x20 %l0rng = and i1 %l0segment, %l0ray\n\
             \x20 %lqb_abs = call float @llvm.fabs.f32(float %lqb)\n\
             \x20 %lqb_ok = fcmp ogt float %lqb_abs, 0x3DDB7CDFE0000000\n\
             \x20 %lhas_eq = or i1 %lquad, %lqb_ok\n\
             \x20 %l0ok = and i1 %lhas_eq, %l0rng\n\
             \x20 %l1ks = fmul float %lk1, %ls1\n\
             \x20 %l1u = fadd float %lk0, %l1ks\n\
             \x20 %l1segment_lo = fcmp oge float %l1u, 0.000000e+00\n\
             \x20 %l1segment_hi = fcmp ole float %l1u, 1.000000e+00\n\
             \x20 %l1segment = and i1 %l1segment_lo, %l1segment_hi\n\
             \x20 %l1ray_lo = fcmp oge float %ls1, %smin\n\
             \x20 %l1ray_hi = fcmp ole float %ls1, %smax\n\
             \x20 %l1ray = and i1 %l1ray_lo, %l1ray_hi\n\
             \x20 %l1rng = and i1 %l1segment, %l1ray\n\
             \x20 %l1ok = and i1 %lquad, %l1rng\n\
             \x20 %lnearer = fcmp olt float %ls1, %ls0\n\
             \x20 %lno0 = xor i1 %l0ok, true\n\
             \x20 %lbetter = or i1 %lnearer, %lno0\n\
             \x20 %lchoose1 = and i1 %l1ok, %lbetter\n\
             \x20 %line_s = select i1 %lchoose1, float %ls1, float %ls0\n\
             \x20 %line_u = select i1 %lchoose1, float %l1u, float %l0u\n\
             \x20 %lany = or i1 %l0ok, %l1ok\n\
             \x20 %lbody_hit = and i1 %lvalid, %lany\n\
             \x20 %line_degen = xor i1 %line_regular, true\n\
             \x20 %line_hit = zext i1 %lbody_hit to i32\n\
             \x20 br label %after_loop\n\
             \n\
             loop_hdr:\n\
             \x20 %step = phi i32 [ 0, %basis_dispatch ], [ %step_next, %loop_latch ]\n\
             \x20 %u_cur = phi float [ 0.000000e+00, %basis_dispatch ], [ %u_next, %loop_latch ]\n\
             \x20 %hit_cur = phi i32 [ 0, %basis_dispatch ], [ %h_latch, %loop_latch ]\n\
             \x20 %s_cur = phi float [ %smax, %basis_dispatch ], [ %s_latch, %loop_latch ]\n\
             \x20 %bu_cur = phi float [ 0.000000e+00, %basis_dispatch ], [ %u_latch, %loop_latch ]\n\
             \x20 %in_lim = icmp ult i32 %step, 64\n\
             \x20 br i1 %in_lim, label %loop_body, label %after_loop\n\
             \n\
             loop_body:\n\
             \x20 %seed = udiv i32 %step, 8\n\
             \x20 %it = urem i32 %step, 8\n\
             \x20 %is_it0 = icmp eq i32 %it, 0\n\
             \x20 %seed_f = sitofp i32 %seed to float\n\
             \x20 %seed_p = fadd float %seed_f, 5.000000e-01\n\
             \x20 %u_seed = fmul float %seed_p, 1.250000e-01\n\
             \x20 %u0 = select i1 %is_it0, float %u_seed, float %u_cur\n\
             \x20 %om = fsub float 1.000000e+00, %u0\n\
             \x20 %om2 = fmul float %om, %om\n\
             \x20 %u2 = fmul float %u0, %u0\n\
             \x20 %c0 = fmul float %om2, %om\n\
             \x20 %c1_0 = fmul float 3.000000e+00, %om2\n\
             \x20 %c1 = fmul float %c1_0, %u0\n\
             \x20 %c2_0 = fmul float 3.000000e+00, %om\n\
             \x20 %c2 = fmul float %c2_0, %u2\n\
             \x20 %c3 = fmul float %u2, %u0\n\
             \x20 %dc0 = fmul float -3.000000e+00, %om2\n\
             \x20 %om_u = fmul float %om, %u0\n\
             \x20 %six_omu = fmul float 6.000000e+00, %om_u\n\
             \x20 %three_om2 = fmul float 3.000000e+00, %om2\n\
             \x20 %dc1 = fsub float %three_om2, %six_omu\n\
             \x20 %three_u2 = fmul float 3.000000e+00, %u2\n\
             \x20 %dc2 = fsub float %six_omu, %three_u2\n\
             \x20 %dc3 = fmul float 3.000000e+00, %u2\n",
        );
        // Evaluate P(u0) and dP(u0) for X, Y, Z, R (W).
        for (ch, rcol) in [("x", "x"), ("y", "y"), ("z", "z"), ("r", "3")] {
            let suffix = if ch == "r" { "_3" } else { &format!("_{rcol}") };
            let prefix = if ch == "r" { "b" } else { "br" };
            out.push_str(&format!(
                "  %p{ch}_0 = fmul float %c0, %{prefix}0{suffix}\n\
                 \x20 %p{ch}_1 = fmul float %c1, %{prefix}1{suffix}\n\
                 \x20 %p{ch}_2 = fmul float %c2, %{prefix}2{suffix}\n\
                 \x20 %p{ch}_3 = fmul float %c3, %{prefix}3{suffix}\n\
                 \x20 %p{ch}_01 = fadd float %p{ch}_0, %p{ch}_1\n\
                 \x20 %p{ch}_23 = fadd float %p{ch}_2, %p{ch}_3\n\
                 \x20 %p{ch} = fadd float %p{ch}_01, %p{ch}_23\n\
                 \x20 %d{ch}_0 = fmul float %dc0, %{prefix}0{suffix}\n\
                 \x20 %d{ch}_1 = fmul float %dc1, %{prefix}1{suffix}\n\
                 \x20 %d{ch}_2 = fmul float %dc2, %{prefix}2{suffix}\n\
                 \x20 %d{ch}_3 = fmul float %dc3, %{prefix}3{suffix}\n\
                 \x20 %d{ch}_01 = fadd float %d{ch}_0, %d{ch}_1\n\
                 \x20 %d{ch}_23 = fadd float %d{ch}_2, %d{ch}_3\n\
                 \x20 %d{ch} = fadd float %d{ch}_01, %d{ch}_23\n"
            ));
        }
        out.push_str(
            "  %not_flat = xor i1 %is_flat, true\n\
             \x20 %dx2 = fmul float %dx, %dx\n\
             \x20 %dy2 = fmul float %dy, %dy\n\
             \x20 %dz2 = fmul float %dz, %dz\n\
             \x20 %dr2 = fmul float %dr, %dr\n\
             \x20 %d_xy2 = fadd float %dx2, %dy2\n\
             \x20 %d_xyz2 = fadd float %d_xy2, %dz2\n\
             \x20 %D_val = fsub float %d_xyz2, %dr2\n\
             \x20 %abs_D = call float @llvm.fabs.f32(float %D_val)\n\
             \x20 %D_ok = fcmp ogt float %abs_D, 0x3DDB7CDFE0000000\n\
             \x20 %safe_D = select i1 %D_ok, float %D_val, float 1.000000e+00\n\
             \x20 %pxdx = fmul float %px, %dx\n\
             \x20 %pydy = fmul float %py, %dy\n\
             \x20 %pd_xy = fadd float %pxdx, %pydy\n\
             \x20 %prdr = fmul float %pr, %dr\n\
             \x20 %k0_num = fsub float %prdr, %pd_xy\n\
             \x20 %k0_raw = fdiv float %k0_num, %safe_D\n\
             \x20 %k0 = select i1 %D_ok, float %k0_raw, float 0.000000e+00\n\
             \x20 %k1_raw = fdiv float %dz, %safe_D\n\
             \x20 %k1 = select i1 %D_ok, float %k1_raw, float 0.000000e+00\n\
             \x20 %k0dx = fmul float %k0, %dx\n\
             \x20 %k0dy = fmul float %k0, %dy\n\
             \x20 %tx = fadd float %px, %k0dx\n\
             \x20 %ty = fadd float %py, %k0dy\n\
             \x20 %tz = fmul float %k0, %dz\n\
             \x20 %k0dr = fmul float %k0, %dr\n\
             \x20 %tr0 = fadd float %pr, %k0dr\n\
             \x20 %a_num = fsub float %d_xy2, %dr2\n\
             \x20 %a_raw = fdiv float %a_num, %safe_D\n\
             \x20 %a_coef = select i1 %D_ok, float %a_raw, float 0.000000e+00\n\
             \x20 %tx2 = fmul float %tx, %tx\n\
             \x20 %ty2 = fmul float %ty, %ty\n\
             \x20 %tz2 = fmul float %tz, %tz\n\
             \x20 %tr02 = fmul float %tr0, %tr0\n\
             \x20 %txy2 = fadd float %tx2, %ty2\n\
             \x20 %txyz2 = fadd float %txy2, %tz2\n\
             \x20 %c_coef = fsub float %txyz2, %tr02\n\
             \x20 %ac_prod = fmul float %a_coef, %c_coef\n\
             \x20 %disc = fsub float %tz2, %ac_prod\n\
             \x20 %abs_a = call float @llvm.fabs.f32(float %a_coef)\n\
             \x20 %a_ok = fcmp ogt float %abs_a, 0x3E45798EE0000000\n\
             \x20 %disc_ok = fcmp oge float %disc, 0.000000e+00\n\
             \x20 %cone_0 = and i1 %not_flat, %D_ok\n\
             \x20 %cone_1 = and i1 %cone_0, %a_ok\n\
             \x20 %cone_ok = and i1 %cone_1, %disc_ok\n\
             \x20 %safe_a = select i1 %a_ok, float %a_coef, float 1.000000e+00\n\
             \x20 %safe_disc = select i1 %disc_ok, float %disc, float 0.000000e+00\n\
             \x20 %sq_disc = call float @air.sqrt.f32(float %safe_disc)\n\
             \x20 %tau_num0 = fsub float %tz, %sq_disc\n\
             \x20 %tau_num1 = fadd float %tz, %sq_disc\n\
             \x20 %tau0 = fdiv float %tau_num0, %safe_a\n\
             \x20 %tau1 = fdiv float %tau_num1, %safe_a\n\
             \x20 %t_lt = fcmp olt float %tau0, %tau1\n\
             \x20 %t_lo = select i1 %t_lt, float %tau0, float %tau1\n\
             \x20 %t_hi = select i1 %t_lt, float %tau1, float %tau0\n\
             \x20 %s_lo = fadd float %pz, %t_lo\n\
             \x20 %lo_ge = fcmp oge float %s_lo, %smin\n\
             \x20 %tau_pick = select i1 %lo_ge, float %t_lo, float %t_hi\n\
             \x20 %k1t = fmul float %k1, %tau_pick\n\
             \x20 %du_c_raw = fadd float %k0, %k1t\n\
             \x20 %du_c_hi = fcmp ogt float %du_c_raw, 2.500000e-01\n\
             \x20 %du_c0 = select i1 %du_c_hi, float 2.500000e-01, float %du_c_raw\n\
             \x20 %du_c_lo = fcmp olt float %du_c0, -2.500000e-01\n\
             \x20 %du_c1 = select i1 %du_c_lo, float -2.500000e-01, float %du_c0\n\
             \x20 %r_term = select i1 %is_flat, float 0.000000e+00, float %prdr\n\
             \x20 %f_val = fsub float %pd_xy, %r_term\n\
             \x20 %dr_term = select i1 %is_flat, float 0.000000e+00, float %dr2\n\
             \x20 %df_val = fsub float %d_xy2, %dr_term\n\
             \x20 %abs_df = call float @llvm.fabs.f32(float %df_val)\n\
             \x20 %df_ok = fcmp oge float %abs_df, 0x3DDB7CDFE0000000\n\
             \x20 %safe_df = select i1 %df_ok, float %df_val, float 1.000000e+00\n\
             \x20 %raw_st = fdiv float %f_val, %safe_df\n\
             \x20 %st_if = select i1 %df_ok, float %raw_st, float 0.000000e+00\n\
             \x20 %st_hi = fcmp ogt float %st_if, 0x3FC99999A0000000\n\
             \x20 %st_c0 = select i1 %st_hi, float 0x3FC99999A0000000, float %st_if\n\
             \x20 %st_lo = fcmp olt float %st_c0, 0xBFC99999A0000000\n\
             \x20 %st_cl = select i1 %st_lo, float 0xBFC99999A0000000, float %st_c0\n\
             \x20 %du_2d = fsub float -0.000000e+00, %st_cl\n\
             \x20 %du_use = select i1 %cone_ok, float %du_c1, float %du_2d\n\
             \x20 %u_sub = fadd float %u0, %du_use\n\
             \x20 %u_neg = fcmp olt float %u_sub, 0.000000e+00\n\
             \x20 %u_c0 = select i1 %u_neg, float 0.000000e+00, float %u_sub\n\
             \x20 %u_ov = fcmp ogt float %u_c0, 1.000000e+00\n\
             \x20 %u_next = select i1 %u_ov, float 1.000000e+00, float %u_c0\n\
             \x20 %abs_du = call float @llvm.fabs.f32(float %du_use)\n\
             \x20 %tiny_step = fcmp olt float %abs_du, 0x3EB0C6F7A0000000\n\
             \x20 %outside = or i1 %u_neg, %u_ov\n\
             \x20 %inside = xor i1 %outside, true\n\
             \x20 %settled = and i1 %inside, %tiny_step\n\
             \x20 %at_limit = icmp eq i32 %it, 7\n\
             \x20 %finish_seed = or i1 %settled, %at_limit\n\
             \x20 br i1 %finish_seed, label %evaluate_hit, label %loop_latch\n\
             evaluate_hit:\n\
             \x20 %qom = fsub float 1.000000e+00, %u_next\n\
             \x20 %qom2 = fmul float %qom, %qom\n\
             \x20 %qu2 = fmul float %u_next, %u_next\n\
             \x20 %qc0 = fmul float %qom2, %qom\n\
             \x20 %qc1_0 = fmul float 3.000000e+00, %qom2\n\
             \x20 %qc1 = fmul float %qc1_0, %u_next\n\
             \x20 %qc2_0 = fmul float 3.000000e+00, %qom\n\
             \x20 %qc2 = fmul float %qc2_0, %qu2\n\
             \x20 %qc3 = fmul float %qu2, %u_next\n\
             \x20 %qdc0 = fmul float -3.000000e+00, %qom2\n\
             \x20 %qomu = fmul float %qom, %u_next\n\
             \x20 %qsix = fmul float 6.000000e+00, %qomu\n\
             \x20 %q3om2 = fmul float 3.000000e+00, %qom2\n\
             \x20 %qdc1 = fsub float %q3om2, %qsix\n\
             \x20 %q3u2 = fmul float 3.000000e+00, %qu2\n\
             \x20 %qdc2 = fsub float %qsix, %q3u2\n\
             \x20 %qdc3 = fmul float 3.000000e+00, %qu2\n",
        );
        for (ch, rcol) in [("x", "x"), ("y", "y"), ("z", "z"), ("r", "3")] {
            let suffix = if ch == "r" { "_3" } else { &format!("_{rcol}") };
            let prefix = if ch == "r" { "b" } else { "br" };
            out.push_str(&format!(
                "  %q{ch}_0 = fmul float %qc0, %{prefix}0{suffix}\n\
                 \x20 %q{ch}_1 = fmul float %qc1, %{prefix}1{suffix}\n\
                 \x20 %q{ch}_2 = fmul float %qc2, %{prefix}2{suffix}\n\
                 \x20 %q{ch}_3 = fmul float %qc3, %{prefix}3{suffix}\n\
                 \x20 %q{ch}_01 = fadd float %q{ch}_0, %q{ch}_1\n\
                 \x20 %q{ch}_23 = fadd float %q{ch}_2, %q{ch}_3\n\
                 \x20 %q{ch} = fadd float %q{ch}_01, %q{ch}_23\n\
                 \x20 %qd{ch}_0 = fmul float %qdc0, %{prefix}0{suffix}\n\
                 \x20 %qd{ch}_1 = fmul float %qdc1, %{prefix}1{suffix}\n\
                 \x20 %qd{ch}_2 = fmul float %qdc2, %{prefix}2{suffix}\n\
                 \x20 %qd{ch}_3 = fmul float %qdc3, %{prefix}3{suffix}\n\
                 \x20 %qd{ch}_01 = fadd float %qd{ch}_0, %qd{ch}_1\n\
                 \x20 %qd{ch}_23 = fadd float %qd{ch}_2, %qd{ch}_3\n\
                 \x20 %qd{ch} = fadd float %qd{ch}_01, %qd{ch}_23\n"
            ));
        }
        out.push_str(
            "  %qx2 = fmul float %qx, %qx\n\
             \x20 %qy2 = fmul float %qy, %qy\n\
             \x20 %d2_uv = fadd float %qx2, %qy2\n\
             \x20 %qr2 = fmul float %qr, %qr\n\
             \x20 %qr2_tol = fmul float %qr2, 0x3FF0000A80000000\n\
             \x20 %r_nonneg = fcmp oge float %qr, 0.000000e+00\n\
             \x20 %in_rad = fcmp ole float %d2_uv, %qr2_tol\n\
             \x20 %fl_0 = and i1 %finish_seed, %is_flat\n\
             \x20 %fl_1 = and i1 %r_nonneg, %in_rad\n\
             \x20 %fl_ge = fcmp oge float %qz, %smin\n\
             \x20 %fl_le = fcmp ole float %qz, %smax\n\
             \x20 %fl_rng = and i1 %fl_ge, %fl_le\n\
             \x20 %fl_nh = icmp eq i32 %hit_cur, 0\n\
             \x20 %fl_lt = fcmp olt float %qz, %s_cur\n\
             \x20 %fl_im = or i1 %fl_nh, %fl_lt\n\
             \x20 %fl_t0 = and i1 %fl_0, %fl_1\n\
             \x20 %fl_t1 = and i1 %fl_t0, %fl_rng\n\
             \x20 %fl_take = and i1 %fl_t1, %fl_im\n\
             \x20 %h0 = select i1 %fl_take, i32 1, i32 %hit_cur\n\
             \x20 %s0 = select i1 %fl_take, float %qz, float %s_cur\n\
             \x20 %u0_h = select i1 %fl_take, float %u_next, float %bu_cur\n\
             \x20 %qdx2 = fmul float %qdx, %qdx\n\
             \x20 %qdy2 = fmul float %qdy, %qdy\n\
             \x20 %qdz2 = fmul float %qdz, %qdz\n\
             \x20 %qdr2 = fmul float %qdr, %qdr\n\
             \x20 %qd_xy2 = fadd float %qdx2, %qdy2\n\
             \x20 %qd_xyz2 = fadd float %qd_xy2, %qdz2\n\
             \x20 %qD = fsub float %qd_xyz2, %qdr2\n\
             \x20 %qabs_D = call float @llvm.fabs.f32(float %qD)\n\
             \x20 %qD_ok = fcmp ogt float %qabs_D, 0x3DDB7CDFE0000000\n\
             \x20 %qsafe_D = select i1 %qD_ok, float %qD, float 1.000000e+00\n\
             \x20 %qxqdx = fmul float %qx, %qdx\n\
             \x20 %qyqdy = fmul float %qy, %qdy\n\
             \x20 %qd_xy = fadd float %qxqdx, %qyqdy\n\
             \x20 %qrqdr = fmul float %qr, %qdr\n\
             \x20 %qk0_num = fsub float %qrqdr, %qd_xy\n\
             \x20 %qk0_raw = fdiv float %qk0_num, %qsafe_D\n\
             \x20 %qk0 = select i1 %qD_ok, float %qk0_raw, float 0.000000e+00\n\
             \x20 %qk1_raw = fdiv float %qdz, %qsafe_D\n\
             \x20 %qk1 = select i1 %qD_ok, float %qk1_raw, float 0.000000e+00\n\
             \x20 %qk0dx = fmul float %qk0, %qdx\n\
             \x20 %qk0dy = fmul float %qk0, %qdy\n\
             \x20 %qtx = fadd float %qx, %qk0dx\n\
             \x20 %qty = fadd float %qy, %qk0dy\n\
             \x20 %qtz = fmul float %qk0, %qdz\n\
             \x20 %qk0dr = fmul float %qk0, %qdr\n\
             \x20 %qtr0 = fadd float %qr, %qk0dr\n\
             \x20 %qa_num = fsub float %qd_xy2, %qdr2\n\
             \x20 %qa_raw = fdiv float %qa_num, %qsafe_D\n\
             \x20 %qa = select i1 %qD_ok, float %qa_raw, float 0.000000e+00\n\
             \x20 %qtx2 = fmul float %qtx, %qtx\n\
             \x20 %qty2 = fmul float %qty, %qty\n\
             \x20 %qtz2 = fmul float %qtz, %qtz\n\
             \x20 %qtr02 = fmul float %qtr0, %qtr0\n\
             \x20 %qtxy2 = fadd float %qtx2, %qty2\n\
             \x20 %qtxyz2 = fadd float %qtxy2, %qtz2\n\
             \x20 %qc = fsub float %qtxyz2, %qtr02\n\
             \x20 %qac = fmul float %qa, %qc\n\
             \x20 %qdisc = fsub float %qtz2, %qac\n\
             \x20 %qabs_a = call float @llvm.fabs.f32(float %qa)\n\
             \x20 %qa_ok = fcmp ogt float %qabs_a, 0x3E45798EE0000000\n\
             \x20 %qdisc_ok = fcmp oge float %qdisc, 0.000000e+00\n\
             \x20 %qc0_ok = and i1 %finish_seed, %not_flat\n\
             \x20 %qc1_ok = and i1 %qc0_ok, %qD_ok\n\
             \x20 %qc2_ok = and i1 %qc1_ok, %qa_ok\n\
             \x20 %qcone_ok = and i1 %qc2_ok, %qdisc_ok\n\
             \x20 %qsafe_a = select i1 %qa_ok, float %qa, float 1.000000e+00\n\
             \x20 %qsafe_disc = select i1 %qdisc_ok, float %qdisc, float 0.000000e+00\n\
             \x20 %qsq = call float @air.sqrt.f32(float %qsafe_disc)\n\
             \x20 %qtn_a = fsub float %qtz, %qsq\n\
             \x20 %qtn_b = fadd float %qtz, %qsq\n\
             \x20 %qtau_a = fdiv float %qtn_a, %qsafe_a\n\
             \x20 %qtau_b = fdiv float %qtn_b, %qsafe_a\n\
             \x20 %ca = fadd float %qz, %qtau_a\n\
             \x20 %k1ta = fmul float %qk1, %qtau_a\n\
             \x20 %dua = fadd float %qk0, %k1ta\n\
             \x20 %ua_raw = fadd float %u_next, %dua\n\
             \x20 %duadr = fmul float %dua, %qdr\n\
             \x20 %ra = fadd float %qr, %duadr\n\
             \x20 %abs_dua = call float @llvm.fabs.f32(float %dua)\n\
             \x20 %ra_ok = fcmp oge float %ra, 0.000000e+00\n\
             \x20 %dua_ok = fcmp ole float %abs_dua, 0x3FA99999A0000000\n\
             \x20 %ua_lo = fcmp oge float %ua_raw, 0xBF1A36E2E0000000\n\
             \x20 %ua_hi = fcmp ole float %ua_raw, 0x3FF00068E0000000\n\
             \x20 %ua_neg = fcmp olt float %ua_raw, 0.000000e+00\n\
             \x20 %ua_cl0 = select i1 %ua_neg, float 0.000000e+00, float %ua_raw\n\
             \x20 %ua_ov = fcmp ogt float %ua_cl0, 1.000000e+00\n\
             \x20 %ua_cl = select i1 %ua_ov, float 1.000000e+00, float %ua_cl0\n\
             \x20 %ca_ge = fcmp oge float %ca, %smin\n\
             \x20 %ca_le = fcmp ole float %ca, %smax\n\
             \x20 %ca_rng = and i1 %ca_ge, %ca_le\n\
             \x20 %no_hit = icmp eq i32 %h0, 0\n\
             \x20 %ca_lt = fcmp olt float %ca, %s0\n\
             \x20 %ca_impr = or i1 %no_hit, %ca_lt\n\
             \x20 %ca_v0 = and i1 %qcone_ok, %ra_ok\n\
             \x20 %ca_v1 = and i1 %dua_ok, %ua_lo\n\
             \x20 %ca_v2 = and i1 %ua_hi, %ca_rng\n\
             \x20 %ca_v01 = and i1 %ca_v0, %ca_v1\n\
             \x20 %ca_v012 = and i1 %ca_v01, %ca_v2\n\
             \x20 %ca_take = and i1 %ca_v012, %ca_impr\n\
             \x20 %h1 = select i1 %ca_take, i32 1, i32 %h0\n\
             \x20 %s1 = select i1 %ca_take, float %ca, float %s0\n\
             \x20 %u1 = select i1 %ca_take, float %ua_cl, float %u0_h\n\
             \x20 %cb = fadd float %qz, %qtau_b\n\
             \x20 %k1tb = fmul float %qk1, %qtau_b\n\
             \x20 %dub = fadd float %qk0, %k1tb\n\
             \x20 %ub_raw = fadd float %u_next, %dub\n\
             \x20 %dubdr = fmul float %dub, %qdr\n\
             \x20 %rb = fadd float %qr, %dubdr\n\
             \x20 %abs_dub = call float @llvm.fabs.f32(float %dub)\n\
             \x20 %rb_ok = fcmp oge float %rb, 0.000000e+00\n\
             \x20 %dub_ok = fcmp ole float %abs_dub, 0x3FA99999A0000000\n\
             \x20 %ub_lo = fcmp oge float %ub_raw, 0xBF1A36E2E0000000\n\
             \x20 %ub_hi = fcmp ole float %ub_raw, 0x3FF00068E0000000\n\
             \x20 %ub_neg = fcmp olt float %ub_raw, 0.000000e+00\n\
             \x20 %ub_cl0 = select i1 %ub_neg, float 0.000000e+00, float %ub_raw\n\
             \x20 %ub_ov = fcmp ogt float %ub_cl0, 1.000000e+00\n\
             \x20 %ub_cl = select i1 %ub_ov, float 1.000000e+00, float %ub_cl0\n\
             \x20 %cb_ge = fcmp oge float %cb, %smin\n\
             \x20 %cb_le = fcmp ole float %cb, %smax\n\
             \x20 %cb_rng = and i1 %cb_ge, %cb_le\n\
             \x20 %no_hit1 = icmp eq i32 %h1, 0\n\
             \x20 %cb_lt = fcmp olt float %cb, %s1\n\
             \x20 %cb_impr = or i1 %no_hit1, %cb_lt\n\
             \x20 %cb_v0 = and i1 %qcone_ok, %rb_ok\n\
             \x20 %cb_v1 = and i1 %dub_ok, %ub_lo\n\
             \x20 %cb_v2 = and i1 %ub_hi, %cb_rng\n\
             \x20 %cb_v01 = and i1 %cb_v0, %cb_v1\n\
             \x20 %cb_v012 = and i1 %cb_v01, %cb_v2\n\
             \x20 %cb_take = and i1 %cb_v012, %cb_impr\n\
             \x20 %hit_next = select i1 %cb_take, i32 1, i32 %h1\n\
             \x20 %s_next = select i1 %cb_take, float %cb, float %s1\n\
             \x20 %bu_next = select i1 %cb_take, float %ub_cl, float %u1\n\
             \x20 br label %loop_latch\n\
             \n\
             loop_latch:\n\
             \x20 %h_latch = phi i32 [ %hit_next, %evaluate_hit ], [ %hit_cur, %loop_body ]\n\
             \x20 %s_latch = phi float [ %s_next, %evaluate_hit ], [ %s_cur, %loop_body ]\n\
             \x20 %u_latch = phi float [ %bu_next, %evaluate_hit ], [ %bu_cur, %loop_body ]\n\
             \x20 %one_step = add i32 %step, 1\n\
             \x20 %next_seed = add i32 %seed, 1\n\
             \x20 %seed_step = mul i32 %next_seed, 8\n\
             \x20 %step_next = select i1 %finish_seed, i32 %seed_step, i32 %one_step\n\
             \x20 br label %loop_hdr\n\
             \n\
             after_loop:\n\
             \x20 %ldz = phi float [ 0.000000e+00, %loop_hdr ], [ %line_dz, %line_flat ], [ %line_dz, %line_round ]\n\
             \x20 %ldy = phi float [ 0.000000e+00, %loop_hdr ], [ %line_dy, %line_flat ], [ %line_dy, %line_round ]\n\
             \x20 %ldx = phi float [ 0.000000e+00, %loop_hdr ], [ %line_dx, %line_flat ], [ %line_dx, %line_round ]\n\
             \x20 %body_hit = phi i32 [ %hit_cur, %loop_hdr ], [ %flat_hit, %line_flat ], [ %line_hit, %line_round ]\n\
             \x20 %body_s = phi float [ %s_cur, %loop_hdr ], [ %flat_z, %line_flat ], [ %line_s, %line_round ]\n\
             \x20 %body_u = phi float [ %bu_cur, %loop_hdr ], [ %flat_u, %line_flat ], [ %line_u, %line_round ]\n\
             \x20 %degenerate_line = phi i1 [ false, %loop_hdr ], [ false, %line_flat ], [ %line_degen, %line_round ]\n\
             \x20 %caps_sphere = icmp eq i32 %caps, 2\n\
             \x20 %caps_disk = icmp eq i32 %caps, 1\n\
             \x20 %do_sph = and i1 %is_round, %caps_sphere\n\
             \x20 %do_dsk = and i1 %is_round, %caps_disk\n\
             \x20 %at_start = fcmp oeq float %seg_t0, 0.000000e+00\n\
             \x20 %at_end = fcmp oeq float %seg_t1, 1.000000e+00\n\
             \x20 %sp0_en0 = and i1 %do_sph, %at_start\n\
             \x20 %larger_end = fcmp ogt float %b3_3, %b0_3\n\
             \x20 %use_end_radius = and i1 %degenerate_line, %larger_end\n\
             \x20 %start_radius = select i1 %use_end_radius, float %b3_3, float %b0_3\n\
             \x20 %sp0_rk = fcmp ogt float %start_radius, 0.000000e+00\n\
             \x20 %sp0_en = and i1 %sp0_en0, %sp0_rk\n\
             \x20 %sp0_b = fadd float %br0_z, 0.000000e+00\n\
             \x20 %oc0_x = fsub float %rox, %b0_0\n\
             \x20 %oc0_y = fsub float %roy, %b0_1\n\
             \x20 %oc0_z = fsub float %roz, %b0_2\n\
             \x20 %sp0_dot = fmul float %oc0_x, %wnx\n\
             \x20 %sp0_d1 = fmul float %oc0_y, %wny\n\
             \x20 %sp0_d2 = fmul float %oc0_z, %wnz\n\
             \x20 %sp0_b0 = fadd float %sp0_dot, %sp0_d1\n\
             \x20 %sp0_bv = fadd float %sp0_b0, %sp0_d2\n\
             \x20 %oc0_2x = fmul float %oc0_x, %oc0_x\n\
             \x20 %oc0_2y = fmul float %oc0_y, %oc0_y\n\
             \x20 %oc0_2z = fmul float %oc0_z, %oc0_z\n\
             \x20 %oc0_xy = fadd float %oc0_2x, %oc0_2y\n\
             \x20 %oc0_2 = fadd float %oc0_xy, %oc0_2z\n\
             \x20 %r0_2 = fmul float %start_radius, %start_radius\n\
             \x20 %sp0_cc = fsub float %oc0_2, %r0_2\n\
             \x20 %sp0_b2 = fmul float %sp0_bv, %sp0_bv\n\
             \x20 %sp0_disc = fsub float %sp0_b2, %sp0_cc\n\
             \x20 %sp0_dok = fcmp oge float %sp0_disc, 0.000000e+00\n\
             \x20 %sp0_dsafe = select i1 %sp0_dok, float %sp0_disc, float 0.000000e+00\n\
             \x20 %sp0_sq = call float @air.sqrt.f32(float %sp0_dsafe)\n\
             \x20 %sp0_nb = fsub float -0.000000e+00, %sp0_bv\n\
             \x20 %sp0_r0 = fsub float %sp0_nb, %sp0_sq\n\
             \x20 %sp0_r1 = fadd float %sp0_nb, %sp0_sq\n\
             \x20 %sp0_use0 = and i1 %sp0_en, %sp0_dok\n\
             \x20 %sp0_r0_ge = fcmp oge float %sp0_r0, %smin\n\
             \x20 %sp0_r0_le = fcmp ole float %sp0_r0, %smax\n\
             \x20 %sp0_r0_rng = and i1 %sp0_r0_ge, %sp0_r0_le\n\
             \x20 %sp0_nh0 = icmp eq i32 %body_hit, 0\n\
             \x20 %sp0_lt0 = fcmp olt float %sp0_r0, %body_s\n\
             \x20 %sp0_im0 = or i1 %sp0_nh0, %sp0_lt0\n\
             \x20 %sp0_tk0a = and i1 %sp0_use0, %sp0_r0_rng\n\
             \x20 %sp0_tk0 = and i1 %sp0_tk0a, %sp0_im0\n\
             \x20 %hc1 = select i1 %sp0_tk0, i32 1, i32 %body_hit\n\
             \x20 %sc1 = select i1 %sp0_tk0, float %sp0_r0, float %body_s\n\
             \x20 %uc1 = select i1 %sp0_tk0, float 0.000000e+00, float %body_u\n\
             \x20 %sp0_r1_ge = fcmp oge float %sp0_r1, %smin\n\
             \x20 %sp0_r1_le = fcmp ole float %sp0_r1, %smax\n\
             \x20 %sp0_r1_rng = and i1 %sp0_r1_ge, %sp0_r1_le\n\
             \x20 %sp0_nh1 = icmp eq i32 %hc1, 0\n\
             \x20 %sp0_lt1 = fcmp olt float %sp0_r1, %sc1\n\
             \x20 %sp0_im1 = or i1 %sp0_nh1, %sp0_lt1\n\
             \x20 %sp0_tk1a = and i1 %sp0_use0, %sp0_r1_rng\n\
             \x20 %sp0_tk1 = and i1 %sp0_tk1a, %sp0_im1\n\
             \x20 %hc2 = select i1 %sp0_tk1, i32 1, i32 %hc1\n\
             \x20 %sc2 = select i1 %sp0_tk1, float %sp0_r1, float %sc1\n\
             \x20 %uc2 = select i1 %sp0_tk1, float 0.000000e+00, float %uc1\n\
             \x20 %sph_end = and i1 %do_sph, %at_end\n\
             \x20 %not_degen = xor i1 %degenerate_line, true\n\
             \x20 %sp1_en0 = and i1 %sph_end, %not_degen\n\
             \x20 %sp1_rk = fcmp ogt float %b3_3, 0.000000e+00\n\
             \x20 %sp1_en = and i1 %sp1_en0, %sp1_rk\n\
             \x20 %oc1_x = fsub float %rox, %b3_0\n\
             \x20 %oc1_y = fsub float %roy, %b3_1\n\
             \x20 %oc1_z = fsub float %roz, %b3_2\n\
             \x20 %sp1_d0 = fmul float %oc1_x, %wnx\n\
             \x20 %sp1_d1 = fmul float %oc1_y, %wny\n\
             \x20 %sp1_d2 = fmul float %oc1_z, %wnz\n\
             \x20 %sp1_b0 = fadd float %sp1_d0, %sp1_d1\n\
             \x20 %sp1_bv = fadd float %sp1_b0, %sp1_d2\n\
             \x20 %oc1_2x = fmul float %oc1_x, %oc1_x\n\
             \x20 %oc1_2y = fmul float %oc1_y, %oc1_y\n\
             \x20 %oc1_2z = fmul float %oc1_z, %oc1_z\n\
             \x20 %oc1_xy = fadd float %oc1_2x, %oc1_2y\n\
             \x20 %oc1_2 = fadd float %oc1_xy, %oc1_2z\n\
             \x20 %r3_2 = fmul float %b3_3, %b3_3\n\
             \x20 %sp1_cc = fsub float %oc1_2, %r3_2\n\
             \x20 %sp1_b2 = fmul float %sp1_bv, %sp1_bv\n\
             \x20 %sp1_disc = fsub float %sp1_b2, %sp1_cc\n\
             \x20 %sp1_dok = fcmp oge float %sp1_disc, 0.000000e+00\n\
             \x20 %sp1_dsafe = select i1 %sp1_dok, float %sp1_disc, float 0.000000e+00\n\
             \x20 %sp1_sq = call float @air.sqrt.f32(float %sp1_dsafe)\n\
             \x20 %sp1_nb = fsub float -0.000000e+00, %sp1_bv\n\
             \x20 %sp1_r0 = fsub float %sp1_nb, %sp1_sq\n\
             \x20 %sp1_r1 = fadd float %sp1_nb, %sp1_sq\n\
             \x20 %sp1_use0 = and i1 %sp1_en, %sp1_dok\n\
             \x20 %sp1_r0_ge = fcmp oge float %sp1_r0, %smin\n\
             \x20 %sp1_r0_le = fcmp ole float %sp1_r0, %smax\n\
             \x20 %sp1_r0_rng = and i1 %sp1_r0_ge, %sp1_r0_le\n\
             \x20 %sp1_nh0 = icmp eq i32 %hc2, 0\n\
             \x20 %sp1_lt0 = fcmp olt float %sp1_r0, %sc2\n\
             \x20 %sp1_im0 = or i1 %sp1_nh0, %sp1_lt0\n\
             \x20 %sp1_tk0a = and i1 %sp1_use0, %sp1_r0_rng\n\
             \x20 %sp1_tk0 = and i1 %sp1_tk0a, %sp1_im0\n\
             \x20 %hc3 = select i1 %sp1_tk0, i32 1, i32 %hc2\n\
             \x20 %sc3 = select i1 %sp1_tk0, float %sp1_r0, float %sc2\n\
             \x20 %uc3 = select i1 %sp1_tk0, float 1.000000e+00, float %uc2\n\
             \x20 %sp1_r1_ge = fcmp oge float %sp1_r1, %smin\n\
             \x20 %sp1_r1_le = fcmp ole float %sp1_r1, %smax\n\
             \x20 %sp1_r1_rng = and i1 %sp1_r1_ge, %sp1_r1_le\n\
             \x20 %sp1_nh1 = icmp eq i32 %hc3, 0\n\
             \x20 %sp1_lt1 = fcmp olt float %sp1_r1, %sc3\n\
             \x20 %sp1_im1 = or i1 %sp1_nh1, %sp1_lt1\n\
             \x20 %sp1_tk1a = and i1 %sp1_use0, %sp1_r1_rng\n\
             \x20 %sp1_tk1 = and i1 %sp1_tk1a, %sp1_im1\n\
             \x20 %hc4 = select i1 %sp1_tk1, i32 1, i32 %hc3\n\
             \x20 %sc4 = select i1 %sp1_tk1, float %sp1_r1, float %sc3\n\
             \x20 %uc4 = select i1 %sp1_tk1, float 1.000000e+00, float %uc3\n\
             \x20 %cubic_d0x = fsub float %b1_0, %b0_0\n\
             \x20 %d0x = select i1 %linear, float %ldx, float %cubic_d0x\n\
             \x20 %cubic_d0y = fsub float %b1_1, %b0_1\n\
             \x20 %d0y = select i1 %linear, float %ldy, float %cubic_d0y\n\
             \x20 %cubic_d0z = fsub float %b1_2, %b0_2\n\
             \x20 %d0z = select i1 %linear, float %ldz, float %cubic_d0z\n\
             \x20 %d0_x2 = fmul float %d0x, %d0x\n\
             \x20 %d0_y2 = fmul float %d0y, %d0y\n\
             \x20 %d0_z2 = fmul float %d0z, %d0z\n\
             \x20 %d0_xy = fadd float %d0_x2, %d0_y2\n\
             \x20 %d0_2 = fadd float %d0_xy, %d0_z2\n\
             \x20 %dk0_ok = fcmp ogt float %d0_2, 0x3D71979980000000\n\
             \x20 %dk0_len = call float @air.sqrt.f32(float %d0_2)\n\
             \x20 %dk0_lsafe = select i1 %dk0_ok, float %dk0_len, float 1.000000e+00\n\
             \x20 %dk0_nx0 = fsub float -0.000000e+00, %d0x\n\
             \x20 %dk0_ny0 = fsub float -0.000000e+00, %d0y\n\
             \x20 %dk0_nz0 = fsub float -0.000000e+00, %d0z\n\
             \x20 %dk0_nx = fdiv float %dk0_nx0, %dk0_lsafe\n\
             \x20 %dk0_ny = fdiv float %dk0_ny0, %dk0_lsafe\n\
             \x20 %dk0_nz = fdiv float %dk0_nz0, %dk0_lsafe\n\
             \x20 %dk0_dn0 = fmul float %wnx, %dk0_nx\n\
             \x20 %dk0_dn1 = fmul float %wny, %dk0_ny\n\
             \x20 %dk0_dn2 = fmul float %wnz, %dk0_nz\n\
             \x20 %dk0_dn01 = fadd float %dk0_dn0, %dk0_dn1\n\
             \x20 %dk0_den = fadd float %dk0_dn01, %dk0_dn2\n\
             \x20 %dk0_aden = call float @llvm.fabs.f32(float %dk0_den)\n\
             \x20 %dk0_dok = fcmp oge float %dk0_aden, 0x3E45798EE0000000\n\
             \x20 %dk0_dsafe = select i1 %dk0_dok, float %dk0_den, float 1.000000e+00\n\
             \x20 %dk0_pc0 = fmul float %oc0_x, %dk0_nx\n\
             \x20 %dk0_pc1 = fmul float %oc0_y, %dk0_ny\n\
             \x20 %dk0_pc2 = fmul float %oc0_z, %dk0_nz\n\
             \x20 %dk0_pc01 = fadd float %dk0_pc0, %dk0_pc1\n\
             \x20 %dk0_pc = fadd float %dk0_pc01, %dk0_pc2\n\
             \x20 %dk0_npc = fsub float -0.000000e+00, %dk0_pc\n\
             \x20 %dk0_s = fdiv float %dk0_npc, %dk0_dsafe\n\
             \x20 %dk0_hx0 = fmul float %wnx, %dk0_s\n\
             \x20 %dk0_hy0 = fmul float %wny, %dk0_s\n\
             \x20 %dk0_hz0 = fmul float %wnz, %dk0_s\n\
             \x20 %dk0_hx = fadd float %oc0_x, %dk0_hx0\n\
             \x20 %dk0_hy = fadd float %oc0_y, %dk0_hy0\n\
             \x20 %dk0_hz = fadd float %oc0_z, %dk0_hz0\n\
             \x20 %dk0_h2x = fmul float %dk0_hx, %dk0_hx\n\
             \x20 %dk0_h2y = fmul float %dk0_hy, %dk0_hy\n\
             \x20 %dk0_h2z = fmul float %dk0_hz, %dk0_hz\n\
             \x20 %dk0_h2xy = fadd float %dk0_h2x, %dk0_h2y\n\
             \x20 %dk0_h2 = fadd float %dk0_h2xy, %dk0_h2z\n\
             \x20 %dk0_r2t = fmul float %r0_2, 0x3FF0000A80000000\n\
             \x20 %dk0_in = fcmp ole float %dk0_h2, %dk0_r2t\n\
             \x20 %dk0_en0 = and i1 %do_dsk, %at_start\n\
             \x20 %dk0_en1 = and i1 %dk0_en0, %sp0_rk\n\
             \x20 %dk0_en2 = and i1 %dk0_en1, %dk0_ok\n\
             \x20 %dk0_en3 = and i1 %dk0_en2, %dk0_dok\n\
             \x20 %dk0_en4 = and i1 %dk0_en3, %dk0_in\n\
             \x20 %dk0_ge = fcmp oge float %dk0_s, %smin\n\
             \x20 %dk0_le = fcmp ole float %dk0_s, %smax\n\
             \x20 %dk0_rng = and i1 %dk0_ge, %dk0_le\n\
             \x20 %dk0_nh = icmp eq i32 %hc4, 0\n\
             \x20 %dk0_lt = fcmp olt float %dk0_s, %sc4\n\
             \x20 %dk0_im = or i1 %dk0_nh, %dk0_lt\n\
             \x20 %dk0_tk0 = and i1 %dk0_en4, %dk0_rng\n\
             \x20 %dk0_tk = and i1 %dk0_tk0, %dk0_im\n\
             \x20 %hc5 = select i1 %dk0_tk, i32 1, i32 %hc4\n\
             \x20 %sc5 = select i1 %dk0_tk, float %dk0_s, float %sc4\n\
             \x20 %uc5 = select i1 %dk0_tk, float 0.000000e+00, float %uc4\n\
             \x20 %cubic_d1x = fsub float %b3_0, %b2_0\n\
             \x20 %d1x = select i1 %linear, float %ldx, float %cubic_d1x\n\
             \x20 %cubic_d1y = fsub float %b3_1, %b2_1\n\
             \x20 %d1y = select i1 %linear, float %ldy, float %cubic_d1y\n\
             \x20 %cubic_d1z = fsub float %b3_2, %b2_2\n\
             \x20 %d1z = select i1 %linear, float %ldz, float %cubic_d1z\n\
             \x20 %d1_x2 = fmul float %d1x, %d1x\n\
             \x20 %d1_y2 = fmul float %d1y, %d1y\n\
             \x20 %d1_z2 = fmul float %d1z, %d1z\n\
             \x20 %d1_xy = fadd float %d1_x2, %d1_y2\n\
             \x20 %d1_2 = fadd float %d1_xy, %d1_z2\n\
             \x20 %dk1_ok = fcmp ogt float %d1_2, 0x3D71979980000000\n\
             \x20 %dk1_len = call float @air.sqrt.f32(float %d1_2)\n\
             \x20 %dk1_lsafe = select i1 %dk1_ok, float %dk1_len, float 1.000000e+00\n\
             \x20 %dk1_nx = fdiv float %d1x, %dk1_lsafe\n\
             \x20 %dk1_ny = fdiv float %d1y, %dk1_lsafe\n\
             \x20 %dk1_nz = fdiv float %d1z, %dk1_lsafe\n\
             \x20 %dk1_dn0 = fmul float %wnx, %dk1_nx\n\
             \x20 %dk1_dn1 = fmul float %wny, %dk1_ny\n\
             \x20 %dk1_dn2 = fmul float %wnz, %dk1_nz\n\
             \x20 %dk1_dn01 = fadd float %dk1_dn0, %dk1_dn1\n\
             \x20 %dk1_den = fadd float %dk1_dn01, %dk1_dn2\n\
             \x20 %dk1_aden = call float @llvm.fabs.f32(float %dk1_den)\n\
             \x20 %dk1_dok = fcmp oge float %dk1_aden, 0x3E45798EE0000000\n\
             \x20 %dk1_dsafe = select i1 %dk1_dok, float %dk1_den, float 1.000000e+00\n\
             \x20 %dk1_pc0 = fmul float %oc1_x, %dk1_nx\n\
             \x20 %dk1_pc1 = fmul float %oc1_y, %dk1_ny\n\
             \x20 %dk1_pc2 = fmul float %oc1_z, %dk1_nz\n\
             \x20 %dk1_pc01 = fadd float %dk1_pc0, %dk1_pc1\n\
             \x20 %dk1_pc = fadd float %dk1_pc01, %dk1_pc2\n\
             \x20 %dk1_npc = fsub float -0.000000e+00, %dk1_pc\n\
             \x20 %dk1_s = fdiv float %dk1_npc, %dk1_dsafe\n\
             \x20 %dk1_hx0 = fmul float %wnx, %dk1_s\n\
             \x20 %dk1_hy0 = fmul float %wny, %dk1_s\n\
             \x20 %dk1_hz0 = fmul float %wnz, %dk1_s\n\
             \x20 %dk1_hx = fadd float %oc1_x, %dk1_hx0\n\
             \x20 %dk1_hy = fadd float %oc1_y, %dk1_hy0\n\
             \x20 %dk1_hz = fadd float %oc1_z, %dk1_hz0\n\
             \x20 %dk1_h2x = fmul float %dk1_hx, %dk1_hx\n\
             \x20 %dk1_h2y = fmul float %dk1_hy, %dk1_hy\n\
             \x20 %dk1_h2z = fmul float %dk1_hz, %dk1_hz\n\
             \x20 %dk1_h2xy = fadd float %dk1_h2x, %dk1_h2y\n\
             \x20 %dk1_h2 = fadd float %dk1_h2xy, %dk1_h2z\n\
             \x20 %dk1_r2t = fmul float %r3_2, 0x3FF0000A80000000\n\
             \x20 %dk1_in = fcmp ole float %dk1_h2, %dk1_r2t\n\
             \x20 %dk1_en0 = and i1 %do_dsk, %at_end\n\
             \x20 %dk1_en1 = and i1 %dk1_en0, %sp1_rk\n\
             \x20 %dk1_en2 = and i1 %dk1_en1, %dk1_ok\n\
             \x20 %dk1_en3 = and i1 %dk1_en2, %dk1_dok\n\
             \x20 %dk1_en4 = and i1 %dk1_en3, %dk1_in\n\
             \x20 %dk1_ge = fcmp oge float %dk1_s, %smin\n\
             \x20 %dk1_le = fcmp ole float %dk1_s, %smax\n\
             \x20 %dk1_rng = and i1 %dk1_ge, %dk1_le\n\
             \x20 %dk1_nh = icmp eq i32 %hc5, 0\n\
             \x20 %dk1_lt = fcmp olt float %dk1_s, %sc5\n\
             \x20 %dk1_im = or i1 %dk1_nh, %dk1_lt\n\
             \x20 %dk1_tk0 = and i1 %dk1_en4, %dk1_rng\n\
             \x20 %dk1_tk = and i1 %dk1_tk0, %dk1_im\n\
             \x20 %hc_fin = select i1 %dk1_tk, i32 1, i32 %hc5\n\
             \x20 %sc_fin = select i1 %dk1_tk, float %dk1_s, float %sc5\n\
             \x20 %uc_fin_loc = select i1 %dk1_tk, float 1.000000e+00, float %uc5\n\
             \x20 %du_sub = fsub float %seg_t1, %seg_t0\n\
             \x20 %u_scaled = fmul float %du_sub, %uc_fin_loc\n\
             \x20 %u_glob = fadd float %seg_t0, %u_scaled\n\
             \x20 %has_h = icmp ne i32 %hc_fin, 0\n\
             \x20 %hf = select i1 %has_h, float 1.000000e+00, float 0.000000e+00\n\
             \x20 %tf0 = fmul float %sc_fin, %inv_dlen\n\
             \x20 %tf = select i1 %has_h, float %tf0, float 0.000000e+00\n\
             \x20 %uf = select i1 %has_h, float %u_glob, float 0.000000e+00\n\
             \x20 %r0 = insertelement <4 x float> poison, float %hf, i64 0\n\
             \x20 %r1 = insertelement <4 x float> %r0, float %tf, i64 1\n\
             \x20 %r2 = insertelement <4 x float> %r1, float %uf, i64 2\n\
             \x20 %r3 = insertelement <4 x float> %r2, float %seg_id_f, i64 3\n\
             \x20 br label %meta_done\n\
             \n\
             meta_done:\n\
             \x20 %m_res = phi <4 x float> [ %r3, %after_loop ], [ zeroinitializer, %read_meta ], [ zeroinitializer, %load_seg ]\n\
             \x20 br label %exit\n\
             \n\
             exit:\n\
             \x20 %res = phi <4 x float> [ %m_res, %meta_done ], [ zeroinitializer, %entry ]\n\
             \x20 ret <4 x float> %res\n\
             }\n",
        );
    }
}

#[cfg(test)]
mod sidecar_perf_tests {
    use super::*;

    #[test]
    fn unused_primitive_getter_does_not_materialize_sidecar_state() {
        let ir = "define void @k(ptr %out) {\nentry:\n  %q = call ptr @air.allocate_intersection_query.triangle_data()\n  %unused = call ptr addrspace(1) @air.get_candidate_primitive_data_intersection_query.triangle_data(ptr %q)\n  ret void\n}\n";
        let lowered = lower_air_ray_queries_with_rt_options(ir, &[], false, true, true, false).unwrap().unwrap();
        assert!(!lowered.contains("alloca"));
        assert!(!lowered.contains("probe_prim_slot"));
        let used = ir.replace("ret void", "store ptr addrspace(1) %unused, ptr %out\n  ret void");
        let lowered = lower_air_ray_queries_with_rt_options(&used, &[], false, true, true, false).unwrap().unwrap();
        assert!(lowered.contains("probe_prim_slot"));
    }

    #[test]
    fn curve_query_resolves_the_root_before_proceed() {
        let ir = "define i1 @k(ptr addrspace(1) %as) {\nentry:\n  %q = call ptr @air.allocate_intersection_query.instancing.curve_data()\n  call void @air.reset_intersection_query.instancing.curve_data(ptr %q, <3 x float> zeroinitializer, <3 x float> zeroinitializer, float 0.0, float 1.0, ptr addrspace(1) %as, i32 -1, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)\n  %more = call i1 @air.next_intersection_query.instancing.curve_data(ptr %q)\n  ret i1 %more\n}\n";
        let lowered = lower_air_ray_queries_with_rt_options(ir, &[], false, false, true, false).unwrap().unwrap();
        let helper = lowered.split("define internal <4 x float> @__m2v.rq.query.iq_next_curve.").nth(1).unwrap();
        let (preheader, traversal) = helper.split_once("loop_hdr:").unwrap();
        assert!(!preheader.contains("call i64 @__m2v.rq.query.root_slot"));
        assert!(lowered[..lowered.find("define internal").unwrap()].contains("call i64 @__m2v.rq.query.root_slot"));
        assert!(!traversal.contains("call i64 @__m2v.rq.query.root_slot"));
        assert!(!lowered.contains("define internal i64 @__m2v.rq.query.lookup_prim_data"));
    }
}

fn append_rq_intrinsic_declarations(out: &mut String, existing_ll: &str) {
    let decls = [
        "declare void @__m2v.rq.init(i32, ptr addrspace(1), i32, i32, <3 x float>, float, <3 x float>, float)",
        "declare void @__m2v.rq.init.bda(i32, i64, i32, i32, <3 x float>, float, <3 x float>, float)",
        "declare i1 @__m2v.rq.proceed(i32)",
        "declare void @__m2v.rq.terminate(i32)",
        "declare void @__m2v.rq.confirm(i32)",
        "declare void @__m2v.rq.generate(i32, float)",
        "declare i32 @__m2v.rq.get_type(i32, i32)",
        "declare float @__m2v.rq.get_t(i32, i32)",
        "declare float @__m2v.rq.get_tmin(i32)",
        "declare i32 @__m2v.rq.get_primitive_index(i32, i32)",
        "declare i32 @__m2v.rq.get_geometry_index(i32, i32)",
        "declare i32 @__m2v.rq.get_instance_id(i32, i32)",
        "declare i32 @__m2v.rq.get_instance_custom_index(i32, i32)",
        "declare i32 @__m2v.rq.get_sbt_offset(i32, i32)",
        "declare <2 x float> @__m2v.rq.get_barycentrics(i32, i32)",
        "declare i1 @__m2v.rq.get_front_face(i32, i32)",
        "declare i1 @__m2v.rq.get_candidate_aabb_opaque(i32)",
        "declare <3 x float> @__m2v.rq.get_world_ray_origin(i32)",
        "declare <3 x float> @__m2v.rq.get_world_ray_direction(i32)",
        "declare <3 x float> @__m2v.rq.get_object_ray_origin(i32, i32)",
        "declare <3 x float> @__m2v.rq.get_object_ray_direction(i32, i32)",
        "declare <3 x float> @__m2v.rq.get_object_to_world_col(i32, i32, i32)",
        "declare <3 x float> @__m2v.rq.get_world_to_object_col(i32, i32, i32)",
    ];
    out.push('\n');
    for d in decls {
        if let Some(at) = d.find('@') {
            if let Some(open) = d[at..].find('(') {
                let sym = &d[at..at + open + 1];
                if !existing_ll.contains(sym) {
                    out.push_str(d);
                    out.push('\n');
                }
            }
        }
    }
}

struct ParsedParamIndices {
    instance_mask: Option<usize>,
    motion_time: Option<usize>,
    table: usize,
    user_data: Option<usize>,
    payload: usize,
    instance_ids_ptr: Option<usize>,
    user_instance_ids_ptr: Option<usize>,
    front_facing_winding: usize,
    triangle_cull_mode: usize,
    opacity_cull_mode: usize,
    force_opacity: usize,
    function_table_offset: usize,
    accept_any_intersection: usize,
}

fn param_indices(family: &AirIntersectionFamily) -> ParsedParamIndices {
    let mut cur = 5usize;
    let instance_mask = if family.instancing != AirIntersectionInstancing::None {
        let i = cur;
        cur += 1;
        Some(i)
    } else {
        None
    };
    let motion_time = if family.primitive_motion || family.instance_motion {
        let i = cur;
        cur += 1;
        Some(i)
    } else {
        None
    };
    let table = cur;
    cur += 1;
    if family.intersection_function_buffer {
        cur += 2; // table_size, function_stride
    }
    let user_data = if family.user_data {
        let i = cur;
        cur += 1;
        Some(i)
    } else {
        None
    };
    let payload = cur;
    cur += 2; // payload, payload_stride
    let (instance_ids_ptr, user_instance_ids_ptr) =
        if family.instancing == AirIntersectionInstancing::MultiLevel {
            let inst_ids = cur + 1;
            let user_inst_ids = cur + 2;
            cur += 3; // max_levels, instance_ids, user_instance_ids
            (Some(inst_ids), Some(user_inst_ids))
        } else {
            (None, None)
        };
    // Trailing Apple AIR intersection_params block (9 i32s + 1 or 2 i1s):
    //   cur+0: front_facing_winding, cur+1: triangle_cull_mode, cur+2: geometry_cull_mode,
    //   cur+3: opacity_cull_mode, cur+4: force_opacity, cur+5: geometry_type (3 = tri|aabb),
    //   cur+6..cur+7: default tri/aabb fn indices, cur+8: function_table_offset,
    //   cur+9: accept_any_intersection.
    let front_facing_winding = cur;
    let triangle_cull_mode = cur + 1;
    let opacity_cull_mode = cur + 3;
    let force_opacity = cur + 4;
    let function_table_offset = cur + 8;
    let accept_any_intersection = cur + 9;
    ParsedParamIndices {
        instance_mask,
        motion_time,
        table,
        user_data,
        payload,
        instance_ids_ptr,
        user_instance_ids_ptr,
        front_facing_winding,
        triangle_cull_mode,
        opacity_cull_mode,
        force_opacity,
        function_table_offset,
        accept_any_intersection,
    }
}

struct CbEmitCfg<'a> {
    slot: u32,
    prefix: &'a str,
    hdr_label: &'a str,
    term_label: &'a str,
    cw_val: &'a str,
    root_slot_for_prim: &'a str,
    has_inst_for_prim: bool,
    tri_cand_vals: Option<(&'a str, &'a str, &'a str, &'a str)>,
    override_world_or_inst: bool,
    comm_mt_kind_ptr: Option<&'a str>,
    comm_curve_prefix: &'a str,
}

fn emit_ift_handle_lookup(
    s: &mut String,
    _slot: u32,
    pfx: &str,
    geom_val: &str,
    sbt_val: Option<&str>,
    fto_param: &str,
    table_param: &str,
    header_words: u32,
    out_label: &str,
) -> String {
    if let Some(sbt) = sbt_val {
        s.push_str(&format!("  %{pfx}slot_0 = add i32 {sbt}, {geom_val}\n"));
    } else {
        s.push_str(&format!("  %{pfx}slot_0 = add i32 {geom_val}, 0\n"));
    }
    s.push_str(&format!(
        "  %{pfx}fto_neg = icmp slt i32 {fto_param}, 0\n\
         \x20 %{pfx}fto_safe = select i1 %{pfx}fto_neg, i32 0, i32 {fto_param}\n\
         \x20 %{pfx}ift_slot = add i32 %{pfx}slot_0, %{pfx}fto_safe\n\
         \x20 %{pfx}ift_count = load i32, ptr addrspace(1) {table_param}, align 4\n\
         \x20 %{pfx}ift_in_bounds = icmp ult i32 %{pfx}ift_slot, %{pfx}ift_count\n\
         \x20 br i1 %{pfx}ift_in_bounds, label %{pfx}ift_load, label %{pfx}ift_oob\n\n\
         {pfx}ift_load:\n\
         \x20 %{pfx}ift_word_idx = add i32 %{pfx}ift_slot, {header_words}\n\
         \x20 %{pfx}ift_ptr = getelementptr inbounds i32, ptr addrspace(1) {table_param}, i32 %{pfx}ift_word_idx\n\
         \x20 %{pfx}ift_loaded_hdl = load i32, ptr addrspace(1) %{pfx}ift_ptr, align 4\n\
         \x20 br label %{out_label}\n\n\
         {pfx}ift_oob:\n\
         \x20 br label %{out_label}\n\n\
         {out_label}:\n\
         \x20 %{pfx}ift_hdl = phi i32 [ %{pfx}ift_loaded_hdl, %{pfx}ift_load ], [ 0, %{pfx}ift_oob ]\n"
    ));
    format!("%{pfx}ift_hdl")
}

fn emit_ray_query_helper(
    p: &PendingCall,
    linked_callbacks: &[LinkedRayCallback],
    ift_abi_v2: bool,
    prim_data_enabled: bool,
    rt_curves_enabled: bool,
    rt_motion_enabled: bool,
) -> Result<String, String> {
    let family = &p.family;
    let idx = param_indices(family);
    let slot = p.slot_id;
    let ret_ty = &p.lowered_result_type;
    let has_instancing = family.instancing != AirIntersectionInstancing::None;
    let has_curves = rt_curves_enabled && family.curve_data;
    let has_prim_motion = rt_motion_enabled && family.primitive_motion;
    let has_inst_motion = rt_motion_enabled && family.instance_motion;
    let has_motion = has_prim_motion || has_inst_motion;
    let inner_slot = p.inner_slot_id.unwrap_or(slot);

    let mut params = Vec::with_capacity(p.raw_args.len());
    for (i, (ty, _)) in p.raw_args.iter().enumerate() {
        let pty = if i == 4 && p.accel_is_bda {
            "i64"
        } else {
            ty.as_str()
        };
        params.push(format!("{pty} %p{i}"));
    }

    let mut s = String::new();
    s.push_str(&format!(
        "\ndefine internal {ret_ty} @{}({}) {{\nentry:\n",
        p.helper_name,
        params.join(", ")
    ));

    // Coerce accept_any_intersection to i1 regardless of whether AIR typed it as i1 or i32.
    let accept_any_ty = p.raw_args[idx.accept_any_intersection].0.as_str();
    if accept_any_ty == "i1" {
        s.push_str(&format!(
            "  %accept_any = select i1 %p{}, i1 true, i1 false\n",
            idx.accept_any_intersection
        ));
    } else {
        s.push_str(&format!(
            "  %accept_any = icmp ne {accept_any_ty} %p{}, 0\n",
            idx.accept_any_intersection
        ));
    }

    // Build SPIR-V RayFlags dynamically from Metal's intersection_params.
    s.push_str(&format!(
        "  %cw = icmp eq i32 %p{}, 0\n\
         \x20 %cull_front_req = icmp eq i32 %p{}, 1\n\
         \x20 %cull_back_req = icmp eq i32 %p{}, 2\n\
         \x20 %cull_vk_front = select i1 %cw, i1 %cull_back_req, i1 %cull_front_req\n\
         \x20 %cull_vk_back = select i1 %cw, i1 %cull_front_req, i1 %cull_back_req\n\
         \x20 %f_cf = select i1 %cull_vk_front, i32 32, i32 0\n\
         \x20 %f_cb = select i1 %cull_vk_back, i32 16, i32 0\n\
         \x20 %f_0 = or i32 %f_cf, %f_cb\n\
         \x20 %cull_op = icmp eq i32 %p{}, 1\n\
         \x20 %cull_nop = icmp eq i32 %p{}, 2\n\
         \x20 %f_co = select i1 %cull_op, i32 64, i32 0\n\
         \x20 %f_cn = select i1 %cull_nop, i32 128, i32 0\n\
         \x20 %f_1 = or i32 %f_0, %f_co\n\
         \x20 %f_2 = or i32 %f_1, %f_cn\n\
         \x20 %force_op = icmp eq i32 %p{}, 1\n\
         \x20 %force_nop = icmp eq i32 %p{}, 2\n\
         \x20 %f_fo = select i1 %force_op, i32 1, i32 0\n\
         \x20 %f_fn = select i1 %force_nop, i32 2, i32 0\n\
         \x20 %f_3 = or i32 %f_2, %f_fo\n\
         \x20 %f_4 = or i32 %f_3, %f_fn\n\
         \x20 %f_term = select i1 %accept_any, i32 4, i32 0\n\
         \x20 %ray_flags = or i32 %f_4, %f_term\n",
        idx.front_facing_winding,
        idx.triangle_cull_mode,
        idx.triangle_cull_mode,
        idx.opacity_cull_mode,
        idx.opacity_cull_mode,
        idx.force_opacity,
        idx.force_opacity,
    ));

    let call_payload_size: Option<u32> = p
        .raw_args
        .get(idx.payload + 1)
        .and_then(|(_, val)| val.trim().parse::<u32>().ok());
    let active_callbacks: Vec<&LinkedRayCallback> = if p.has_active_table {
        linked_callbacks
            .iter()
            .filter(|cb| match (call_payload_size, cb.payload_size) {
                (Some(csz), Some(bsz)) => csz == bsz,
                _ => true,
            })
            .collect()
    } else {
        Vec::new()
    };
    let tri_callbacks: Vec<&LinkedRayCallback> = active_callbacks
        .iter()
        .copied()
        .filter(|cb| cb.kind == IntersectionFunctionKind::TriangleAnyHit)
        .collect();
    let aabb_callbacks: Vec<&LinkedRayCallback> = active_callbacks
        .iter()
        .copied()
        .filter(|cb| cb.kind == IntersectionFunctionKind::BoundingBox)
        .collect();
    let curve_callbacks: Vec<&LinkedRayCallback> = active_callbacks
        .iter()
        .copied()
        .filter(|cb| cb.kind == IntersectionFunctionKind::Curve)
        .collect();

    let cache_root = has_motion || has_curves || (prim_data_enabled && active_callbacks.iter().any(|cb|
        cb.param_roles.contains(&CallbackParamRole::PrimitiveDataPtr)));
    if cache_root {
        let root = if p.accel_is_bda {
            "%p4"
        } else if let Some(as_slot) = p.descriptor_as_slot {
            s.push_str(&format!("  %rq_root_bda = call i64 @__m2v.rq.slot_as_bda(i32 {as_slot})\n"));
            "%rq_root_bda"
        } else {
            "0"
        };
        s.push_str(&format!("  %rq_root_slot = call i64 @__m2v.rq.query.root_slot(i64 {root})\n"));
        if has_curves || has_prim_motion {
            s.push_str(&slot_cache_entry(has_instancing, "%rq_root_slot", if has_motion { "m_slot" } else { "c_slot" }));
        }
    }
    if has_inst_motion {
        s.push_str(&format!(
            "  %mtlas_slot = call i64 @__m2v.rq.query.motion_check_tlas_slot(i64 %rq_root_slot)\n\
             \x20 %motion_header = call {MOTION_HEADER} @__m2v.rq.query.motion_read_header(i64 %mtlas_slot)\n\
             \x20 %is_mtlas_hdr = icmp ne i64 %mtlas_slot, 0\n\
             \x20 %outer_ray_flags = select i1 %is_mtlas_hdr, i32 0, i32 %ray_flags\n"
        ));
    }
    let outer_flags_val = if has_inst_motion {
        "%outer_ray_flags"
    } else {
        "%ray_flags"
    };

    let cull_mask = match idx.instance_mask {
        Some(mi) => format!("%p{mi}"),
        None => "255".to_string(),
    };
    if p.accel_is_bda {
        s.push_str(&format!(
            "  call void @__m2v.rq.init.bda(i32 {slot}, i64 %p4, i32 {outer_flags_val}, i32 {cull_mask}, <3 x float> %p0, float %p2, <3 x float> %p1, float %p3)\n"
        ));
    } else {
        s.push_str(&format!(
            "  call void @__m2v.rq.init(i32 {slot}, ptr addrspace(1) %p4, i32 {outer_flags_val}, i32 {cull_mask}, <3 x float> %p0, float %p2, <3 x float> %p1, float %p3)\n"
        ));
    }

    if has_curves {
        s.push_str(
            "  %comm_is_curve = alloca i32, align 4\n\
             \x20 %comm_curve_u = alloca float, align 4\n\
             \x20 %comm_curve_seg = alloca i32, align 4\n\
             \x20 store i32 0, ptr %comm_is_curve, align 4\n\
             \x20 store float 0.000000e+00, ptr %comm_curve_u, align 4\n\
             \x20 store i32 0, ptr %comm_curve_seg, align 4\n",
        );
    }
    if has_motion {
        s.push_str(
            "  %comm_mt_kind = alloca i32, align 4\n\
             \x20 %comm_mt_prim = alloca i32, align 4\n\
             \x20 %comm_mt_geom = alloca i32, align 4\n\
             \x20 %comm_mt_inst = alloca i32, align 4\n\
             \x20 %comm_mt_uid = alloca i32, align 4\n\
             \x20 %comm_mt_bary = alloca <2 x float>, align 8\n\
             \x20 %comm_mt_ff = alloca i32, align 4\n\
             \x20 store i32 0, ptr %comm_mt_kind, align 4\n\
             \x20 store i32 0, ptr %comm_mt_prim, align 4\n\
             \x20 store i32 0, ptr %comm_mt_geom, align 4\n\
             \x20 store i32 0, ptr %comm_mt_inst, align 4\n\
             \x20 store i32 0, ptr %comm_mt_uid, align 4\n\
             \x20 store <2 x float> zeroinitializer, ptr %comm_mt_bary, align 8\n\
             \x20 store i32 0, ptr %comm_mt_ff, align 4\n",
        );
        if has_inst_motion {
            s.push_str(
                "  %in_stopped_cb = alloca i32, align 4\n\
                 \x20 %in_comm_mt_kind = alloca i32, align 4\n\
                 \x20 %in_comm_mt_prim = alloca i32, align 4\n\
                 \x20 %in_comm_mt_geom = alloca i32, align 4\n\
                 \x20 %in_comm_mt_bary = alloca <2 x float>, align 8\n\
                 \x20 %in_comm_mt_ff = alloca i32, align 4\n\
                 \x20 %in_cand_inst_v = alloca i32, align 4\n\
                 \x20 %in_cand_uid_v = alloca i32, align 4\n\
                 \x20 %in_cand_cw_v = alloca i32, align 4\n\
                 \x20 %in_cand_cull_v = alloca i32, align 4\n\
                 \x20 %in_cand_ift_v = alloca i32, align 4\n\
                 \x20 %in_cand_cbda_v = alloca i64, align 8\n\
                 \x20 %in_cand_cslot_v = alloca i64, align 8\n\
                 \x20 store i32 0, ptr %in_stopped_cb, align 4\n\
                 \x20 store i32 0, ptr %in_comm_mt_kind, align 4\n",
            );
            if has_curves {
                s.push_str(
                    "  %in_comm_is_curve = alloca i32, align 4\n\
                     \x20 %in_comm_curve_u = alloca float, align 4\n\
                     \x20 %in_comm_curve_seg = alloca i32, align 4\n\
                     \x20 store i32 0, ptr %in_comm_is_curve, align 4\n\
                     \x20 store float 0.000000e+00, ptr %in_comm_curve_u, align 4\n\
                     \x20 store i32 0, ptr %in_comm_curve_seg, align 4\n",
                );
            }
            if family.world_space_data {
                for c in 0..4 {
                    s.push_str(&format!(
                        "  %in_cand_w2o_{c} = alloca <3 x float>, align 16\n\
                         \x20 %in_cand_o2w_{c} = alloca <3 x float>, align 16\n\
                         \x20 %comm_mt_w2o_{c} = alloca <3 x float>, align 16\n\
                         \x20 %comm_mt_o2w_{c} = alloca <3 x float>, align 16\n"
                    ));
                }
            }
        }
    }

    s.push_str("  br label %proceed_hdr\n\n");
    s.push_str(&format!(
        "proceed_hdr:\n\
         \x20 %more = call i1 @__m2v.rq.proceed(i32 {slot})\n\
         \x20 br i1 %more, label %proceed_body, label %done\n\n"
    ));

    if has_motion {
        emit_motion_proceed_section(
            &mut s,
            slot,
            inner_slot,
            has_instancing,
            has_curves,
            has_prim_motion,
            has_inst_motion,
            &idx,
            p,
            ift_abi_v2,
            prim_data_enabled,
            &active_callbacks,
            &tri_callbacks,
            &aabb_callbacks,
            &curve_callbacks,
        )?;
    } else if active_callbacks.is_empty() {
        if has_curves {
            let inst_line = if has_instancing {
                format!("  %c_inst = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 0)\n{}", slot_cache_lookup(true, "%rq_root_slot", "%c_inst", "c_slot"))
            } else {
                String::new()
            };
            let (ro_call, rd_call) = if has_instancing {
                (
                    format!("call <3 x float> @__m2v.rq.get_object_ray_origin(i32 {slot}, i32 0)"),
                    format!("call <3 x float> @__m2v.rq.get_object_ray_direction(i32 {slot}, i32 0)"),
                )
            } else {
                (
                    format!("call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {slot})"),
                    format!("call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {slot})"),
                )
            };
            s.push_str(&format!(
                "proceed_body:\n\
                 \x20 %ctype = call i32 @__m2v.rq.get_type(i32 {slot}, i32 0)\n\
                 \x20 %is_tri = icmp eq i32 %ctype, 0\n\
                 \x20 br i1 %is_tri, label %confirm_tri, label %check_curve_geom\n\n\
                 confirm_tri:\n\
                 \x20 call void @__m2v.rq.confirm(i32 {slot})\n\
                 \x20 store i32 0, ptr %comm_is_curve, align 4\n\
                 \x20 br i1 %accept_any, label %term_hit, label %proceed_hdr\n\n\
                 check_curve_geom:\n\
                 \x20 %c_geom = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 0)\n\
                 \x20 %c_aabb = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 0)\n\
                 {inst_line}\
                 \x20 %c_hdr = call i64 @__m2v.rq.query.check_curve_hdr(i64 %c_slot, i32 %c_geom)\n\
                 \x20 %c_is = icmp ne i64 %c_hdr, 0\n\
                 \x20 br i1 %c_is, label %curve_cand, label %proceed_hdr\n\n\
                 curve_cand:\n\
                 \x20 %c_ro = {ro_call}\n\
                 \x20 %c_rd = {rd_call}\n\
                 \x20 %c_tmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
                 \x20 %c_tmax = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
                 \x20 %c_res = call <4 x float> @__m2v.rq.query.curve_intersect(i64 %c_slot, i64 %c_hdr, i32 %c_aabb, <3 x float> %c_ro, <3 x float> %c_rd, float %c_tmin, float %c_tmax)\n\
                 \x20 %c_hf = extractelement <4 x float> %c_res, i64 0\n\
                 \x20 %c_t = extractelement <4 x float> %c_res, i64 1\n\
                 \x20 %c_u = extractelement <4 x float> %c_res, i64 2\n\
                 \x20 %c_sf = extractelement <4 x float> %c_res, i64 3\n\
                 \x20 %c_seg = bitcast float %c_sf to i32\n\
                 \x20 %c_hit = fcmp ogt float %c_hf, 5.000000e-01\n\
                 \x20 %c_ge = fcmp oge float %c_t, %c_tmin\n\
                 \x20 %c_le = fcmp ole float %c_t, %c_tmax\n\
                 \x20 %c_rng = and i1 %c_ge, %c_le\n\
                 \x20 %c_ok = and i1 %c_hit, %c_rng\n\
                 \x20 br i1 %c_ok, label %curve_gen, label %proceed_hdr\n\n\
                 curve_gen:\n\
                 \x20 call void @__m2v.rq.generate(i32 {slot}, float %c_t)\n\
                 \x20 store i32 1, ptr %comm_is_curve, align 4\n\
                 \x20 store float %c_u, ptr %comm_curve_u, align 4\n\
                 \x20 store i32 %c_seg, ptr %comm_curve_seg, align 4\n\
                 \x20 br i1 %accept_any, label %term_hit, label %proceed_hdr\n\n\
                 term_hit:\n\
                 \x20 call void @__m2v.rq.terminate(i32 {slot})\n\
                 \x20 br label %proceed_hdr\n\n"
            ));
        } else {
            // Callback-free (or empty-table) proceed loop: confirm non-opaque triangles, skip AABBs.
            s.push_str(&format!(
                "proceed_body:\n\
                 \x20 %ctype = call i32 @__m2v.rq.get_type(i32 {slot}, i32 0)\n\
                 \x20 %is_tri = icmp eq i32 %ctype, 0\n\
                 \x20 br i1 %is_tri, label %confirm_tri, label %proceed_hdr\n\n\
                 confirm_tri:\n\
                 \x20 call void @__m2v.rq.confirm(i32 {slot})\n\
                 \x20 br i1 %accept_any, label %term_hit, label %proceed_hdr\n\n\
                 term_hit:\n\
                 \x20 call void @__m2v.rq.terminate(i32 {slot})\n\
                 \x20 br label %proceed_hdr\n\n"
            ));
        }
    } else {
        // Runtime MTLIntersectionFunctionTable dispatch inside OpRayQueryProceedKHR loop (non-motion).
        let table_param = format!("%p{}", idx.table);
        let fto_param = format!("%p{}", idx.function_table_offset);
        s.push_str(&format!(
            "proceed_body:\n\
             \x20 %ctype = call i32 @__m2v.rq.get_type(i32 {slot}, i32 0)\n\
             \x20 %cand_geom = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 0)\n"
        ));
        let sbt_val = if has_instancing {
            s.push_str(&format!(
                "  %cand_sbt = call i32 @__m2v.rq.get_sbt_offset(i32 {slot}, i32 0)\n"
            ));
            Some("%cand_sbt")
        } else {
            None
        };
        let header_words: u32 = if ift_abi_v2 { 66 } else { 1 };
        let _ = emit_ift_handle_lookup(
            &mut s,
            slot,
            "",
            "%cand_geom",
            sbt_val,
            &fto_param,
            &table_param,
            header_words,
            "ift_dispatch",
        );
        let non_tri_label = if has_curves {
            "non_tri_dispatch"
        } else {
            "aabb_dispatch"
        };
        s.push_str(&format!(
            "  %is_tri = icmp eq i32 %ctype, 0\n\
             \x20 br i1 %is_tri, label %tri_dispatch, label %{non_tri_label}\n\n"
        ));

        let cb_cfg = CbEmitCfg {
            slot,
            prefix: "",
            hdr_label: "proceed_hdr",
            term_label: "term_hit",
            cw_val: "%cw",
            root_slot_for_prim: "%rq_root_slot",
            has_inst_for_prim: has_instancing,
            tri_cand_vals: None,
            override_world_or_inst: false,
            comm_mt_kind_ptr: None,
            comm_curve_prefix: "%comm_",
        };

        // Triangle any-hit dispatch.
        s.push_str("tri_dispatch:\n");
        if tri_callbacks.is_empty() {
            s.push_str("  br label %tri_default\n\n");
        } else {
            s.push_str("  switch i32 %ift_hdl, label %tri_default [\n");
            for cb in &tri_callbacks {
                s.push_str(&format!(
                    "    i32 {}, label %tri_case_{}\n",
                    cb.handle_id, cb.handle_id
                ));
            }
            s.push_str("  ]\n\n");
            for cb in &tri_callbacks {
                emit_triangle_callback_case(
                    &mut s,
                    &cb_cfg,
                    cb,
                    has_instancing,
                    &idx,
                    p,
                    ift_abi_v2,
                    prim_data_enabled,
                    &table_param,
                    has_curves,
                )?;
            }
        }
        let tri_def_clr = if has_curves {
            "  store i32 0, ptr %comm_is_curve, align 4\n"
        } else {
            ""
        };
        s.push_str(&format!(
            "tri_default:\n\
             \x20 call void @__m2v.rq.confirm(i32 {slot})\n\
             {tri_def_clr}\
             \x20 br i1 %accept_any, label %term_hit, label %proceed_hdr\n\n"
        ));

        if has_curves {
            let inst_line = if has_instancing {
                format!("  %c_inst = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 0)\n{}", slot_cache_lookup(true, "%rq_root_slot", "%c_inst", "c_slot"))
            } else {
                String::new()
            };
            let (ro_call, rd_call) = if has_instancing {
                (
                    format!("call <3 x float> @__m2v.rq.get_object_ray_origin(i32 {slot}, i32 0)"),
                    format!("call <3 x float> @__m2v.rq.get_object_ray_direction(i32 {slot}, i32 0)"),
                )
            } else {
                (
                    format!("call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {slot})"),
                    format!("call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {slot})"),
                )
            };
            s.push_str(&format!(
                "non_tri_dispatch:\n\
                 \x20 %c_aabb = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 0)\n\
                 {inst_line}\
                 \x20 %c_hdr = call i64 @__m2v.rq.query.check_curve_hdr(i64 %c_slot, i32 %cand_geom)\n\
                 \x20 %c_is = icmp ne i64 %c_hdr, 0\n\
                 \x20 br i1 %c_is, label %curve_cand, label %aabb_dispatch\n\n\
                 curve_cand:\n\
                 \x20 %c_ro = {ro_call}\n\
                 \x20 %c_rd = {rd_call}\n\
                 \x20 %c_tmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
                 \x20 %c_tmax = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
                 \x20 %c_res = call <4 x float> @__m2v.rq.query.curve_intersect(i64 %c_slot, i64 %c_hdr, i32 %c_aabb, <3 x float> %c_ro, <3 x float> %c_rd, float %c_tmin, float %c_tmax)\n\
                 \x20 %c_hf = extractelement <4 x float> %c_res, i64 0\n\
                 \x20 %c_t = extractelement <4 x float> %c_res, i64 1\n\
                 \x20 %c_u = extractelement <4 x float> %c_res, i64 2\n\
                 \x20 %c_sf = extractelement <4 x float> %c_res, i64 3\n\
                 \x20 %c_seg = bitcast float %c_sf to i32\n\
                 \x20 %c_hit = fcmp ogt float %c_hf, 5.000000e-01\n\
                 \x20 %c_ge = fcmp oge float %c_t, %c_tmin\n\
                 \x20 %c_le = fcmp ole float %c_t, %c_tmax\n\
                 \x20 %c_rng = and i1 %c_ge, %c_le\n\
                 \x20 %c_ok = and i1 %c_hit, %c_rng\n\
                 \x20 br i1 %c_ok, label %curve_dispatch, label %proceed_hdr\n\n\
                 curve_dispatch:\n"
            ));
            if curve_callbacks.is_empty() {
                s.push_str("  br label %curve_default\n\n");
            } else {
                s.push_str("  switch i32 %ift_hdl, label %curve_default [\n");
                for cb in &curve_callbacks {
                    s.push_str(&format!(
                        "    i32 {}, label %curve_case_{}\n",
                        cb.handle_id, cb.handle_id
                    ));
                }
                s.push_str("  ]\n\n");
                for cb in &curve_callbacks {
                    emit_curve_callback_case(
                        &mut s,
                        &cb_cfg,
                        cb,
                        has_instancing,
                        &idx,
                        p,
                        ift_abi_v2,
                        prim_data_enabled,
                        &table_param,
                    )?;
                }
            }
            s.push_str(&format!(
                "curve_default:\n\
                 \x20 call void @__m2v.rq.generate(i32 {slot}, float %c_t)\n\
                 \x20 store i32 1, ptr %comm_is_curve, align 4\n\
                 \x20 store float %c_u, ptr %comm_curve_u, align 4\n\
                 \x20 store i32 %c_seg, ptr %comm_curve_seg, align 4\n\
                 \x20 br i1 %accept_any, label %term_hit, label %proceed_hdr\n\n"
            ));
        }

        // Bounding-box custom intersection dispatch.
        s.push_str("aabb_dispatch:\n");
        if aabb_callbacks.is_empty() {
            s.push_str("  br label %aabb_default\n\n");
        } else {
            s.push_str("  switch i32 %ift_hdl, label %aabb_default [\n");
            for cb in &aabb_callbacks {
                s.push_str(&format!(
                    "    i32 {}, label %aabb_case_{}\n",
                    cb.handle_id, cb.handle_id
                ));
            }
            s.push_str("  ]\n\n");
            for cb in &aabb_callbacks {
                emit_aabb_callback_case(
                    &mut s,
                    &cb_cfg,
                    cb,
                    has_instancing,
                    &idx,
                    p,
                    ift_abi_v2,
                    prim_data_enabled,
                    &table_param,
                    has_curves,
                )?;
            }
        }
        s.push_str(
            "aabb_default:\n\
             \x20 br label %proceed_hdr\n\n",
        );

        s.push_str(&format!(
            "term_hit:\n\
             \x20 call void @__m2v.rq.terminate(i32 {slot})\n\
             \x20 br label %proceed_hdr\n\n"
        ));
    }

    // Done: UB-safe committed intersection extraction.
    let is_multi_level = family.instancing == AirIntersectionInstancing::MultiLevel;
    s.push_str(&format!(
        "done:\n\
         \x20 %comm_type = call i32 @__m2v.rq.get_type(i32 {slot}, i32 1)\n\
         \x20 %comm_t = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
         \x20 %has_hit = icmp ne i32 %comm_type, 0\n\
         \x20 br i1 %has_hit, label %read_hit, label %after_hit\n\n\
         read_hit:\n\
         \x20 %hit_prim = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 1)\n\
         \x20 %hit_geom = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 1)\n"
    ));
    if has_motion {
        s.push_str(
            "  %hit_mt_k = load i32, ptr %comm_mt_kind, align 4\n\
             \x20 %hit_is_gen = icmp eq i32 %comm_type, 2\n\
             \x20 %hit_mt_nz = icmp ne i32 %hit_mt_k, 0\n\
             \x20 %hit_use_mt = and i1 %hit_is_gen, %hit_mt_nz\n\
             \x20 %hit_mt_p = load i32, ptr %comm_mt_prim, align 4\n\
             \x20 %hit_mt_g = load i32, ptr %comm_mt_geom, align 4\n",
        );
        if has_curves {
            s.push_str(
                "  %hit_ic32 = load i32, ptr %comm_is_curve, align 4\n\
                 \x20 %hit_ic = icmp ne i32 %hit_ic32, 0\n\
                 \x20 %hit_is_curve_st = and i1 %hit_ic, %hit_is_gen\n\
                 \x20 %hit_cu_raw = load float, ptr %comm_curve_u, align 4\n\
                 \x20 %hit_cseg_raw = load i32, ptr %comm_curve_seg, align 4\n\
                 \x20 %hit_is_curve_mt = icmp eq i32 %hit_mt_k, 3\n\
                 \x20 %hit_is_curve_mt_g = and i1 %hit_use_mt, %hit_is_curve_mt\n\
                 \x20 %hit_is_curve = or i1 %hit_is_curve_st, %hit_is_curve_mt_g\n\
                 \x20 %hit_prim_0 = select i1 %hit_use_mt, i32 %hit_mt_p, i32 %hit_prim\n\
                 \x20 %hit_prim_final = select i1 %hit_is_curve_st, i32 %hit_cseg_raw, i32 %hit_prim_0\n\
                 \x20 %hit_geom_final = select i1 %hit_use_mt, i32 %hit_mt_g, i32 %hit_geom\n\
                 \x20 %hit_cu_final = select i1 %hit_is_curve, float %hit_cu_raw, float 0.000000e+00\n",
            );
        } else {
            s.push_str(
                "  %hit_prim_final = select i1 %hit_use_mt, i32 %hit_mt_p, i32 %hit_prim\n\
                 \x20 %hit_geom_final = select i1 %hit_use_mt, i32 %hit_mt_g, i32 %hit_geom\n",
            );
        }
    } else if has_curves {
        s.push_str(
            "  %hit_ic32 = load i32, ptr %comm_is_curve, align 4\n\
             \x20 %hit_ic = icmp ne i32 %hit_ic32, 0\n\
             \x20 %hit_is_gen = icmp eq i32 %comm_type, 2\n\
             \x20 %hit_is_curve = and i1 %hit_ic, %hit_is_gen\n\
             \x20 %hit_cu_raw = load float, ptr %comm_curve_u, align 4\n\
             \x20 %hit_cseg_raw = load i32, ptr %comm_curve_seg, align 4\n\
             \x20 %hit_prim_final = select i1 %hit_is_curve, i32 %hit_cseg_raw, i32 %hit_prim\n\
             \x20 %hit_cu_final = select i1 %hit_is_curve, float %hit_cu_raw, float 0.000000e+00\n",
        );
    }

    if has_instancing {
        s.push_str(&format!(
            "  %hit_inst_raw = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 1)\n\
             \x20 %hit_user_inst_raw = call i32 @__m2v.rq.get_instance_custom_index(i32 {slot}, i32 1)\n"
        ));
        if has_inst_motion {
            s.push_str(
                "  %hit_use_mt_tl = and i1 %hit_use_mt, %is_mtlas_hdr\n\
                 \x20 %hit_mt_i = load i32, ptr %comm_mt_inst, align 4\n\
                 \x20 %hit_mt_ui = load i32, ptr %comm_mt_uid, align 4\n\
                 \x20 %hit_inst = select i1 %hit_use_mt_tl, i32 %hit_mt_i, i32 %hit_inst_raw\n\
                 \x20 %hit_user_inst = select i1 %hit_use_mt_tl, i32 %hit_mt_ui, i32 %hit_user_inst_raw\n",
            );
        } else {
            s.push_str(
                "  %hit_inst = add i32 %hit_inst_raw, 0\n\
                 \x20 %hit_user_inst = add i32 %hit_user_inst_raw, 0\n",
            );
        }
        if is_multi_level {
            if let (Some(iid_ptr), Some(uid_ptr)) =
                (idx.instance_ids_ptr, idx.user_instance_ids_ptr)
            {
                s.push_str(&format!(
                    "  store i32 %hit_inst, ptr %p{iid_ptr}, align 4\n\
                     \x20 store i32 %hit_user_inst, ptr %p{uid_ptr}, align 4\n"
                ));
            }
        }
    }
    if family.world_space_data {
        for c in 0..4 {
            s.push_str(&format!(
                "  %hit_w2o_r{c} = call <3 x float> @__m2v.rq.get_world_to_object_col(i32 {slot}, i32 1, i32 {c})\n"
            ));
            if has_inst_motion {
                s.push_str(&format!(
                    "  %hit_mt_w2o_{c} = load <3 x float>, ptr %comm_mt_w2o_{c}, align 16\n\
                     \x20 %hit_w2o_{c} = select i1 %hit_use_mt_tl, <3 x float> %hit_mt_w2o_{c}, <3 x float> %hit_w2o_r{c}\n"
                ));
            } else {
                s.push_str(&format!(
                    "  %hit_w2o_{c} = bitcast <3 x float> %hit_w2o_r{c} to <3 x float>\n"
                ));
            }
        }
        for c in 0..4 {
            s.push_str(&format!(
                "  %hit_o2w_r{c} = call <3 x float> @__m2v.rq.get_object_to_world_col(i32 {slot}, i32 1, i32 {c})\n"
            ));
            if has_inst_motion {
                s.push_str(&format!(
                    "  %hit_mt_o2w_{c} = load <3 x float>, ptr %comm_mt_o2w_{c}, align 16\n\
                     \x20 %hit_o2w_{c} = select i1 %hit_use_mt_tl, <3 x float> %hit_mt_o2w_{c}, <3 x float> %hit_o2w_r{c}\n"
                ));
            } else {
                s.push_str(&format!(
                    "  %hit_o2w_{c} = bitcast <3 x float> %hit_o2w_r{c} to <3 x float>\n"
                ));
            }
        }
    }
    if prim_data_enabled && p.reads_prim_data {
        let root_slot = if cache_root {
            "%rq_root_slot"
        } else {
            let bda = if p.accel_is_bda {
                "%p4"
            } else if let Some(as_slot) = p.descriptor_as_slot {
                s.push_str(&format!("  %hit_root_bda = call i64 @__m2v.rq.slot_as_bda(i32 {as_slot})\n"));
                "%hit_root_bda"
            } else {
                "0"
            };
            s.push_str(&format!("  %hit_root_slot = call i64 @__m2v.rq.query.root_slot(i64 {bda})\n"));
            "%hit_root_slot"
        };
        let (has_inst_i32, inst_val) = if has_instancing {
            (1, "%hit_inst")
        } else {
            (0, "0")
        };
        let (lookup_geom_arg, lookup_prim_arg) = if has_motion {
            ("%hit_geom_final", "%hit_prim_final")
        } else if has_curves {
            ("%hit_geom", "%hit_prim_final")
        } else {
            ("%hit_geom", "%hit_prim")
        };
        s.push_str(&format!(
            "  %hit_prim_data = call i64 @__m2v.rq.query.lookup_prim_data(i64 {root_slot}, i32 {has_inst_i32}, i32 {inst_val}, i32 {lookup_geom_arg}, i32 {lookup_prim_arg})\n"
        ));
    }
    s.push_str("  br label %after_hit\n\nafter_hit:\n");
    let prim_phi_src = if has_motion || has_curves {
        "%hit_prim_final"
    } else {
        "%hit_prim"
    };
    let geom_phi_src = if has_motion {
        "%hit_geom_final"
    } else {
        "%hit_geom"
    };
    s.push_str(&format!(
        "  %res_prim = phi i32 [ {prim_phi_src}, %read_hit ], [ 0, %done ]\n\
         \x20 %res_geom = phi i32 [ {geom_phi_src}, %read_hit ], [ 0, %done ]\n"
    ));
    if has_motion {
        s.push_str(
            "  %res_mt_k = load i32, ptr %comm_mt_kind, align 4\n\
             \x20 %res_is_gen = icmp eq i32 %comm_type, 2\n\
             \x20 %res_mt_nz = icmp ne i32 %res_mt_k, 0\n\
             \x20 %res_use_mt = and i1 %res_is_gen, %res_mt_nz\n\
             \x20 %res_itype_0 = select i1 %res_use_mt, i32 %res_mt_k, i32 %comm_type\n",
        );
        if has_curves {
            s.push_str(
                "  %res_curve_u = phi float [ %hit_cu_final, %read_hit ], [ 0.000000e+00, %done ]\n\
                 \x20 %res_ic32 = load i32, ptr %comm_is_curve, align 4\n\
                 \x20 %res_ic = icmp ne i32 %res_ic32, 0\n\
                 \x20 %res_is_curve_st = and i1 %res_ic, %res_is_gen\n\
                 \x20 %res_itype = select i1 %res_is_curve_st, i32 3, i32 %res_itype_0\n",
            );
        } else {
            s.push_str("  %res_itype = add i32 %res_itype_0, 0\n");
        }
    } else if has_curves {
        s.push_str(
            "  %res_curve_u = phi float [ %hit_cu_final, %read_hit ], [ 0.000000e+00, %done ]\n\
             \x20 %res_ic32 = load i32, ptr %comm_is_curve, align 4\n\
             \x20 %res_ic = icmp ne i32 %res_ic32, 0\n\
             \x20 %res_is_gen = icmp eq i32 %comm_type, 2\n\
             \x20 %res_is_curve = and i1 %res_ic, %res_is_gen\n\
             \x20 %res_itype = select i1 %res_is_curve, i32 3, i32 %comm_type\n",
        );
    }
    if prim_data_enabled && p.reads_prim_data {
        s.push_str("  %res_prim_data = phi i64 [ %hit_prim_data, %read_hit ], [ 0, %done ]\n");
    }
    if has_instancing {
        s.push_str(
            "  %res_inst = phi i32 [ %hit_inst, %read_hit ], [ 0, %done ]\n\
             \x20 %res_user_inst = phi i32 [ %hit_user_inst, %read_hit ], [ 0, %done ]\n",
        );
    }
    if family.world_space_data {
        let id_cols = [
            "<float 1.000000e+00, float 0.000000e+00, float 0.000000e+00>",
            "<float 0.000000e+00, float 1.000000e+00, float 0.000000e+00>",
            "<float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>",
            "zeroinitializer",
        ];
        for c in 0..4 {
            s.push_str(&format!(
                "  %res_w2o_{c} = phi <3 x float> [ %hit_w2o_{c}, %read_hit ], [ {}, %done ]\n",
                id_cols[c]
            ));
        }
        for c in 0..4 {
            s.push_str(&format!(
                "  %res_o2w_{c} = phi <3 x float> [ %hit_o2w_{c}, %read_hit ], [ {}, %done ]\n",
                id_cols[c]
            ));
        }
    }

    if family.triangle_data {
        s.push_str(&format!(
            "  %is_tri_hit = icmp eq i32 %comm_type, 1\n\
             \x20 br i1 %is_tri_hit, label %read_tri, label %pack_result\n\n\
             read_tri:\n\
             \x20 %hit_bary = call <2 x float> @__m2v.rq.get_barycentrics(i32 {slot}, i32 1)\n\
             \x20 %hit_front_raw = call i1 @__m2v.rq.get_front_face(i32 {slot}, i32 1)\n\
             \x20 %hit_front = xor i1 %hit_front_raw, %cw\n\
             \x20 br label %pack_result\n\n\
             pack_result:\n\
             \x20 %res_hw_bary = phi <2 x float> [ %hit_bary, %read_tri ], [ zeroinitializer, %after_hit ]\n\
             \x20 %res_hw_front = phi i1 [ %hit_front, %read_tri ], [ false, %after_hit ]\n"
        ));
        if has_motion {
            s.push_str(
                "  %res_mt_bary = load <2 x float>, ptr %comm_mt_bary, align 8\n\
                 \x20 %res_mt_ff32 = load i32, ptr %comm_mt_ff, align 4\n\
                 \x20 %res_mt_front = icmp ne i32 %res_mt_ff32, 0\n\
                 \x20 %res_mt_tri_k = icmp eq i32 %res_mt_k, 1\n\
                 \x20 %res_mt_tri = and i1 %res_is_gen, %res_mt_tri_k\n\
                 \x20 %res_bary = select i1 %res_mt_tri, <2 x float> %res_mt_bary, <2 x float> %res_hw_bary\n\
                 \x20 %res_front = select i1 %res_mt_tri, i1 %res_mt_front, i1 %res_hw_front\n",
            );
        } else {
            s.push_str(
                "  %res_bary = insertelement <2 x float> %res_hw_bary, float poison, i64 poison\n",
            );
            // Keep clean pass-through without poison ops:
            let pop_len = "  %res_bary = insertelement <2 x float> %res_hw_bary, float poison, i64 poison\n".len();
            s.truncate(s.len() - pop_len);
            s.push_str(
                "  %res_bary = fadd <2 x float> %res_hw_bary, zeroinitializer\n\
                 \x20 %res_front = select i1 %res_hw_front, i1 true, i1 false\n",
            );
        }
    }

    // Pack exact AirIntersectionFamily result aggregate.
    let fields = family.result_fields();
    let mut prev = "poison".to_string();
    for (fi, field) in fields.iter().enumerate() {
        let (ft, fv) = match field {
            AirIntersectionResultField::IntersectionType => {
                if has_motion || has_curves {
                    ("i32", "%res_itype".to_string())
                } else {
                    ("i32", "%comm_type".to_string())
                }
            }
            AirIntersectionResultField::Distance => ("float", "%comm_t".to_string()),
            AirIntersectionResultField::PrimitiveId => ("i32", "%res_prim".to_string()),
            AirIntersectionResultField::GeometryId => ("i32", "%res_geom".to_string()),
            AirIntersectionResultField::OpaquePointer => {
                if prim_data_enabled && p.reads_prim_data {
                    ("i64", "%res_prim_data".to_string())
                } else {
                    ("i64", "0".to_string())
                }
            }
            AirIntersectionResultField::InstanceId => ("i32", "%res_inst".to_string()),
            AirIntersectionResultField::UserInstanceId => ("i32", "%res_user_inst".to_string()),
            AirIntersectionResultField::InstanceLevel => {
                s.push_str("  %res_inst_lvl = select i1 %has_hit, i8 1, i8 0\n");
                ("i8", "%res_inst_lvl".to_string())
            }
            AirIntersectionResultField::Barycentrics => ("<2 x float>", "%res_bary".to_string()),
            AirIntersectionResultField::FrontFacing => ("i1", "%res_front".to_string()),
            AirIntersectionResultField::CurveParameter => {
                if has_curves {
                    ("float", "%res_curve_u".to_string())
                } else {
                    ("float", "0.000000e+00".to_string())
                }
            }
            AirIntersectionResultField::WorldSpaceVector(v) => {
                if *v < 4 {
                    ("<3 x float>", format!("%res_w2o_{v}"))
                } else {
                    ("<3 x float>", format!("%res_o2w_{}", v - 4))
                }
            }
        };
        let next = format!("%out_{fi}");
        s.push_str(&format!(
            "  {next} = insertvalue {ret_ty} {prev}, {ft} {fv}, {fi}\n"
        ));
        prev = next;
    }
    s.push_str(&format!("  ret {ret_ty} {prev}\n}}\n"));
    Ok(s)
}

#[allow(clippy::too_many_arguments)]
fn emit_motion_proceed_section(
    s: &mut String,
    slot: u32,
    inner_slot: u32,
    has_instancing: bool,
    has_curves: bool,
    has_prim_motion: bool,
    has_inst_motion: bool,
    idx: &ParsedParamIndices,
    p: &PendingCall,
    ift_abi_v2: bool,
    prim_data_enabled: bool,
    active_callbacks: &[&LinkedRayCallback],
    tri_callbacks: &[&LinkedRayCallback],
    aabb_callbacks: &[&LinkedRayCallback],
    curve_callbacks: &[&LinkedRayCallback],
) -> Result<(), String> {
    let time_idx = idx.motion_time.unwrap_or(5);
    let time_val = format!("%p{time_idx}");
    let cull_val = format!("%p{}", idx.triangle_cull_mode);
    let table_param = format!("%p{}", idx.table);
    let fto_param = format!("%p{}", idx.function_table_offset);
    let header_words: u32 = if ift_abi_v2 { 66 } else { 1 };
    let world_space_data = p.family.world_space_data;

    s.push_str("proceed_body:\n");
    if has_inst_motion {
        s.push_str("  br i1 %is_mtlas_hdr, label %mtlas_proxy, label %outer_std_cand\n\n");
    } else {
        s.push_str("  br label %outer_std_cand\n\n");
    }

    // -------------------------------------------------------------------------
    // Path 1: outer_std_cand (direct BLAS or static TLAS at runtime)
    // -------------------------------------------------------------------------
    s.push_str(&format!(
        "outer_std_cand:\n\
         \x20 %ctype = call i32 @__m2v.rq.get_type(i32 {slot}, i32 0)\n\
         \x20 %cand_geom = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 0)\n"
    ));
    if !active_callbacks.is_empty() {
        let sbt_val = if has_instancing {
            s.push_str(&format!(
                "  %cand_sbt = call i32 @__m2v.rq.get_sbt_offset(i32 {slot}, i32 0)\n"
            ));
            Some("%cand_sbt")
        } else {
            None
        };
        let _ = emit_ift_handle_lookup(
            s,
            slot,
            "",
            "%cand_geom",
            sbt_val,
            &fto_param,
            &table_param,
            header_words,
            "ift_dispatch",
        );
    }
    s.push_str("  %is_tri = icmp eq i32 %ctype, 0\n");
    if tri_callbacks.is_empty() {
        s.push_str("  br i1 %is_tri, label %confirm_tri, label %outer_non_tri\n\n");
        let clr_c = if has_curves {
            "  store i32 0, ptr %comm_is_curve, align 4\n"
        } else {
            ""
        };
        s.push_str(&format!(
            "confirm_tri:\n\
             \x20 call void @__m2v.rq.confirm(i32 {slot})\n\
             \x20 store i32 0, ptr %comm_mt_kind, align 4\n\
             {clr_c}\
             \x20 br i1 %accept_any, label %term_hit, label %proceed_hdr\n\n"
        ));
    } else {
        s.push_str(&format!(
            "  br i1 %is_tri, label %tri_cand_hw, label %outer_non_tri\n\n\
             tri_cand_hw:\n\
             \x20 %hw_ct = call float @__m2v.rq.get_t(i32 {slot}, i32 0)\n\
             \x20 %hw_cbary = call <2 x float> @__m2v.rq.get_barycentrics(i32 {slot}, i32 0)\n\
             \x20 %hw_cff_r = call i1 @__m2v.rq.get_front_face(i32 {slot}, i32 0)\n\
             \x20 %hw_cff = xor i1 %hw_cff_r, %cw\n\
             \x20 br label %tri_dispatch\n\n"
        ));
    }

    // Outer non-triangle candidate: motion BLAS primitives -> curves -> custom AABB.
    let (inst_line, inst_arg) = if has_instancing {
        (
            format!("  %m_inst = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 0)\n"),
            "%m_inst",
        )
    } else {
        (String::new(), "0")
    };
    let (ro_call, rd_call) = if has_instancing {
        (
            format!("call <3 x float> @__m2v.rq.get_object_ray_origin(i32 {slot}, i32 0)"),
            format!("call <3 x float> @__m2v.rq.get_object_ray_direction(i32 {slot}, i32 0)"),
        )
    } else {
        (
            format!("call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {slot})"),
            format!("call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {slot})"),
        )
    };
    let outer_post_motion_lbl = if has_curves {
        "outer_curve_check"
    } else if !aabb_callbacks.is_empty() {
        "aabb_dispatch"
    } else {
        "proceed_hdr"
    };
    s.push_str("outer_non_tri:\n");
    if has_prim_motion || has_curves {
        s.push_str(&format!(
            "  %m_aabb = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 0)\n\
             {inst_line}\
             {}", slot_cache_lookup(has_instancing, "%rq_root_slot", inst_arg, "m_slot")
        ));
    }
    if has_prim_motion {
        s.push_str(&format!(
            "  %m_hdr = call i64 @__m2v.rq.query.motion_check_blas_hdr(i64 %m_slot, i32 %cand_geom)\n\
             \x20 %m_is = icmp ne i64 %m_hdr, 0\n\
             \x20 br i1 %m_is, label %motion_cand, label %{outer_post_motion_lbl}\n\n\
             motion_cand:\n\
             \x20 %__m2v.rq.prim_data.mgk = add i64 %m_hdr, 4\n\
             \x20 %m_gk_p = inttoptr i64 %__m2v.rq.prim_data.mgk to ptr addrspace(1)\n\
             \x20 %m_gk = load i32, ptr addrspace(1) %m_gk_p, align 4\n\
             \x20 %m_is_tri = icmp eq i32 %m_gk, 0\n\
             \x20 %m_ro = {ro_call}\n\
             \x20 %m_rd = {rd_call}\n\
             \x20 %m_tmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
             \x20 %m_tmax = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
             \x20 br i1 %m_is_tri, label %mt_tri_cand, label %mt_aabb_cand\n\n\
             mt_tri_cand:\n\
             \x20 %mt_res = call <4 x float> @__m2v.rq.query.motion_tri_intersect(i64 %m_slot, i64 %m_hdr, i32 %m_aabb, float {time_val}, <3 x float> %m_ro, <3 x float> %m_rd, float %m_tmin, float %m_tmax, i1 %cw, i32 {cull_val})\n\
             \x20 %mt_hf = extractelement <4 x float> %mt_res, i64 0\n\
             \x20 %mt_t = extractelement <4 x float> %mt_res, i64 1\n\
             \x20 %mt_u = extractelement <4 x float> %mt_res, i64 2\n\
             \x20 %mt_v = extractelement <4 x float> %mt_res, i64 3\n\
             \x20 %mt_hit = fcmp ogt float %mt_hf, 5.000000e-01\n\
             \x20 %mt_ff = fcmp ogt float %mt_hf, 1.500000e+00\n\
             \x20 %mt_ge = fcmp oge float %mt_t, %m_tmin\n\
             \x20 %mt_le = fcmp ole float %mt_t, %m_tmax\n\
             \x20 %mt_rng = and i1 %mt_ge, %mt_le\n\
             \x20 %mt_ok = and i1 %mt_hit, %mt_rng\n\
             \x20 %mt_b0 = insertelement <2 x float> poison, float %mt_u, i64 0\n\
             \x20 %mt_bary = insertelement <2 x float> %mt_b0, float %mt_v, i64 1\n"
        ));
        if tri_callbacks.is_empty() {
            let clr_c = if has_curves {
                "  store i32 0, ptr %comm_is_curve, align 4\n"
            } else {
                ""
            };
            s.push_str(&format!(
                "  br i1 %mt_ok, label %mt_tri_gen, label %proceed_hdr\n\n\
                 mt_tri_gen:\n\
                 \x20 call void @__m2v.rq.generate(i32 {slot}, float %mt_t)\n\
                 \x20 %mt_ff32 = zext i1 %mt_ff to i32\n\
                 \x20 store i32 1, ptr %comm_mt_kind, align 4\n\
                 \x20 store i32 %m_aabb, ptr %comm_mt_prim, align 4\n\
                 \x20 store i32 %cand_geom, ptr %comm_mt_geom, align 4\n\
                 \x20 store <2 x float> %mt_bary, ptr %comm_mt_bary, align 8\n\
                 \x20 store i32 %mt_ff32, ptr %comm_mt_ff, align 4\n\
                 {clr_c}\
                 \x20 br i1 %accept_any, label %term_hit, label %proceed_hdr\n\n"
            ));
        } else {
            s.push_str("  br i1 %mt_ok, label %tri_cand_mt, label %proceed_hdr\n\ntri_cand_mt:\n  br label %tri_dispatch\n\n");
        }
        s.push_str("mt_aabb_cand:\n");
        if aabb_callbacks.is_empty() {
            s.push_str("  br label %proceed_hdr\n\n");
        } else {
            s.push_str(&format!(
                "  %ma_ok = call i1 @__m2v.rq.query.motion_aabb_test(i64 %m_slot, i64 %m_hdr, i32 %m_aabb, float {time_val}, <3 x float> %m_ro, <3 x float> %m_rd, float %m_tmin, float %m_tmax)\n\
                 \x20 br i1 %ma_ok, label %aabb_dispatch, label %proceed_hdr\n\n"
            ));
        }
    } else {
        s.push_str(&format!("  br label %{outer_post_motion_lbl}\n\n"));
    }

    if !tri_callbacks.is_empty() {
        s.push_str("tri_dispatch:\n");
        if has_prim_motion {
            s.push_str(
                "  %tri_cand_t = phi float [ %hw_ct, %tri_cand_hw ], [ %mt_t, %tri_cand_mt ]\n\
                 \x20 %tri_cand_bary = phi <2 x float> [ %hw_cbary, %tri_cand_hw ], [ %mt_bary, %tri_cand_mt ]\n\
                 \x20 %tri_cand_ff = phi i1 [ %hw_cff, %tri_cand_hw ], [ %mt_ff, %tri_cand_mt ]\n\
                 \x20 %tri_cand_is_mt = phi i1 [ false, %tri_cand_hw ], [ true, %tri_cand_mt ]\n",
            );
        } else {
            s.push_str(
                "  %tri_cand_t = fadd float %hw_ct, 0.000000e+00\n\
                 \x20 %tri_cand_bary = fadd <2 x float> %hw_cbary, zeroinitializer\n\
                 \x20 %tri_cand_ff = select i1 %hw_cff, i1 true, i1 false\n\
                 \x20 %tri_cand_is_mt = or i1 false, false\n",
            );
        }
        let outer_tri_cfg = CbEmitCfg {
            slot,
            prefix: "",
            hdr_label: "proceed_hdr",
            term_label: "term_hit",
            cw_val: "%cw",
            root_slot_for_prim: "%rq_root_slot",
            has_inst_for_prim: has_instancing,
            tri_cand_vals: Some(("%tri_cand_t", "%tri_cand_bary", "%tri_cand_ff", "%tri_cand_is_mt")),
            override_world_or_inst: false,
            comm_mt_kind_ptr: Some("%comm_mt_kind"),
            comm_curve_prefix: "%comm_",
        };
        s.push_str("  switch i32 %ift_hdl, label %tri_default [\n");
        for cb in tri_callbacks {
            s.push_str(&format!(
                "    i32 {}, label %tri_case_{}\n",
                cb.handle_id, cb.handle_id
            ));
        }
        s.push_str("  ]\n\n");
        for cb in tri_callbacks {
            emit_triangle_callback_case(
                s,
                &outer_tri_cfg,
                cb,
                has_instancing,
                idx,
                p,
                ift_abi_v2,
                prim_data_enabled,
                &table_param,
                has_curves,
            )?;
        }
        let clr_c = if has_curves {
            "  store i32 0, ptr %comm_is_curve, align 4\n"
        } else {
            ""
        };
        s.push_str(&format!(
            "tri_default:\n\
             \x20 br i1 %tri_cand_is_mt, label %tri_def_mt, label %tri_def_hw\n\n\
             tri_def_hw:\n\
             \x20 call void @__m2v.rq.confirm(i32 {slot})\n\
             \x20 store i32 0, ptr %comm_mt_kind, align 4\n\
             {clr_c}\
             \x20 br i1 %accept_any, label %term_hit, label %proceed_hdr\n\n\
             tri_def_mt:\n\
             \x20 call void @__m2v.rq.generate(i32 {slot}, float %tri_cand_t)\n\
             \x20 %td_prim = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 0)\n\
             \x20 %td_ff32 = zext i1 %tri_cand_ff to i32\n\
             \x20 store i32 1, ptr %comm_mt_kind, align 4\n\
             \x20 store i32 %td_prim, ptr %comm_mt_prim, align 4\n\
             \x20 store i32 %cand_geom, ptr %comm_mt_geom, align 4\n\
             \x20 store <2 x float> %tri_cand_bary, ptr %comm_mt_bary, align 8\n\
             \x20 store i32 %td_ff32, ptr %comm_mt_ff, align 4\n\
             {clr_c}\
             \x20 br i1 %accept_any, label %term_hit, label %proceed_hdr\n\n"
        ));
    }

    if has_curves {
        let curve_fallback = if !aabb_callbacks.is_empty() {
            "aabb_dispatch"
        } else {
            "proceed_hdr"
        };
        let outer_cb_cfg = CbEmitCfg {
            slot,
            prefix: "",
            hdr_label: "proceed_hdr",
            term_label: "term_hit",
            cw_val: "%cw",
            root_slot_for_prim: "%rq_root_slot",
            has_inst_for_prim: has_instancing,
            tri_cand_vals: None,
            override_world_or_inst: false,
            comm_mt_kind_ptr: Some("%comm_mt_kind"),
            comm_curve_prefix: "%comm_",
        };
        s.push_str(&format!(
            "outer_curve_check:\n\
             \x20 %c_hdr = call i64 @__m2v.rq.query.check_curve_hdr(i64 %m_slot, i32 %cand_geom)\n\
             \x20 %c_is = icmp ne i64 %c_hdr, 0\n\
             \x20 br i1 %c_is, label %curve_cand, label %{curve_fallback}\n\n\
             curve_cand:\n\
             \x20 %c_ro = {ro_call}\n\
             \x20 %c_rd = {rd_call}\n\
             \x20 %c_tmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
             \x20 %c_tmax = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
             \x20 %c_res = call <4 x float> @__m2v.rq.query.curve_intersect(i64 %m_slot, i64 %c_hdr, i32 %m_aabb, <3 x float> %c_ro, <3 x float> %c_rd, float %c_tmin, float %c_tmax)\n\
             \x20 %c_hf = extractelement <4 x float> %c_res, i64 0\n\
             \x20 %c_t = extractelement <4 x float> %c_res, i64 1\n\
             \x20 %c_u = extractelement <4 x float> %c_res, i64 2\n\
             \x20 %c_sf = extractelement <4 x float> %c_res, i64 3\n\
             \x20 %c_seg = bitcast float %c_sf to i32\n\
             \x20 %c_hit = fcmp ogt float %c_hf, 5.000000e-01\n\
             \x20 %c_ge = fcmp oge float %c_t, %c_tmin\n\
             \x20 %c_le = fcmp ole float %c_t, %c_tmax\n\
             \x20 %c_rng = and i1 %c_ge, %c_le\n\
             \x20 %c_ok = and i1 %c_hit, %c_rng\n\
             \x20 br i1 %c_ok, label %curve_dispatch, label %proceed_hdr\n\n\
             curve_dispatch:\n"
        ));
        if curve_callbacks.is_empty() {
            s.push_str("  br label %curve_default\n\n");
        } else {
            s.push_str("  switch i32 %ift_hdl, label %curve_default [\n");
            for cb in curve_callbacks {
                s.push_str(&format!(
                    "    i32 {}, label %curve_case_{}\n",
                    cb.handle_id, cb.handle_id
                ));
            }
            s.push_str("  ]\n\n");
            for cb in curve_callbacks {
                emit_curve_callback_case(
                    s,
                    &outer_cb_cfg,
                    cb,
                    has_instancing,
                    idx,
                    p,
                    ift_abi_v2,
                    prim_data_enabled,
                    &table_param,
                )?;
            }
        }
        s.push_str(&format!(
            "curve_default:\n\
             \x20 call void @__m2v.rq.generate(i32 {slot}, float %c_t)\n\
             \x20 store i32 0, ptr %comm_mt_kind, align 4\n\
             \x20 store i32 1, ptr %comm_is_curve, align 4\n\
             \x20 store float %c_u, ptr %comm_curve_u, align 4\n\
             \x20 store i32 %c_seg, ptr %comm_curve_seg, align 4\n\
             \x20 br i1 %accept_any, label %term_hit, label %proceed_hdr\n\n"
        ));
    }

    if !aabb_callbacks.is_empty() {
        let outer_aabb_cfg = CbEmitCfg {
            slot,
            prefix: "",
            hdr_label: "proceed_hdr",
            term_label: "term_hit",
            cw_val: "%cw",
            root_slot_for_prim: "%rq_root_slot",
            has_inst_for_prim: has_instancing,
            tri_cand_vals: None,
            override_world_or_inst: false,
            comm_mt_kind_ptr: Some("%comm_mt_kind"),
            comm_curve_prefix: "%comm_",
        };
        s.push_str("aabb_dispatch:\n  switch i32 %ift_hdl, label %aabb_default [\n");
        for cb in aabb_callbacks {
            s.push_str(&format!(
                "    i32 {}, label %aabb_case_{}\n",
                cb.handle_id, cb.handle_id
            ));
        }
        s.push_str("  ]\n\n");
        for cb in aabb_callbacks {
            emit_aabb_callback_case(
                s,
                &outer_aabb_cfg,
                cb,
                has_instancing,
                idx,
                p,
                ift_abi_v2,
                prim_data_enabled,
                &table_param,
                has_curves,
            )?;
        }
        s.push_str("aabb_default:\n  br label %proceed_hdr\n\n");
    }

    // -------------------------------------------------------------------------
    // Path 2: mtlas_proxy -> inner BLAS traversal (instance_motion TLAS_MOTION)
    // -------------------------------------------------------------------------
    if has_inst_motion {
        let name = super::ray_query_motion::xform_name(world_space_data);
        let xform_ret_ty = super::ray_query_motion::xform_type(world_space_data);
        s.push_str(&format!(
            "mtlas_proxy:\n\
             \x20 %mp_inst = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 0)\n\
             \x20 %mp_xf = call {xform_ret_ty} {name}({MOTION_HEADER} %motion_header, i32 %mp_inst, float {time_val}, <3 x float> %p0, <3 x float> %p1)\n\
             \x20 %mp_cbda = extractvalue {xform_ret_ty} %mp_xf, 0\n\
             \x20 %mp_ok = icmp ne i64 %mp_cbda, 0\n\
             \x20 br i1 %mp_ok, label %mtlas_setup, label %proceed_hdr\n\n\
             mtlas_setup:\n\
             \x20 %mp_ro = extractvalue {xform_ret_ty} %mp_xf, 1\n\
             \x20 %mp_rd = extractvalue {xform_ret_ty} %mp_xf, 2\n\
             \x20 %mp_opts = extractvalue {xform_ret_ty} %mp_xf, 3\n\
             \x20 %mp_ift = extractvalue {xform_ret_ty} %mp_xf, 4\n\
             \x20 %mp_uid = extractvalue {xform_ret_ty} %mp_xf, 5\n"
        ));
        if world_space_data {
            for c in 0..4 {
                let fw = 6 + c;
                let fo = 10 + c;
                s.push_str(&format!(
                    "  %mp_w2o_{c} = extractvalue {xform_ret_ty} %mp_xf, {fw}\n\
                     \x20 %mp_o2w_{c} = extractvalue {xform_ret_ty} %mp_xf, {fo}\n\
                     \x20 store <3 x float> %mp_w2o_{c}, ptr %in_cand_w2o_{c}, align 16\n\
                     \x20 store <3 x float> %mp_o2w_{c}, ptr %in_cand_o2w_{c}, align 16\n"
                ));
            }
        }
        s.push_str(&format!(
            "  %opt_nc_v = and i32 %mp_opts, 1\n\
             \x20 %opt_nc = icmp ne i32 %opt_nc_v, 0\n\
             \x20 %opt_fl_v = and i32 %mp_opts, 2\n\
             \x20 %opt_fl = icmp ne i32 %opt_fl_v, 0\n\
             \x20 %opt_op_v = and i32 %mp_opts, 4\n\
             \x20 %opt_op = icmp ne i32 %opt_op_v, 0\n\
             \x20 %opt_no_v = and i32 %mp_opts, 8\n\
             \x20 %opt_no = icmp ne i32 %opt_no_v, 0\n\
             \x20 %in_cw = xor i1 %cw, %opt_fl\n\
             \x20 %in_cw32 = zext i1 %in_cw to i32\n\
             \x20 %in_cull_sel = select i1 %opt_nc, i32 0, i32 {cull_val}\n\
             \x20 %rf_cf_v = and i32 %ray_flags, 32\n\
             \x20 %rf_cb_v = and i32 %ray_flags, 16\n\
             \x20 %rf_cf_b = icmp ne i32 %rf_cf_v, 0\n\
             \x20 %rf_cb_b = icmp ne i32 %rf_cb_v, 0\n\
             \x20 %rf_nc = and i32 %ray_flags, -49\n\
             \x20 %sw_cf = select i1 %opt_fl, i1 %rf_cb_b, i1 %rf_cf_b\n\
             \x20 %sw_cb = select i1 %opt_fl, i1 %rf_cf_b, i1 %rf_cb_b\n\
             \x20 %sw_cf_i = select i1 %sw_cf, i32 32, i32 0\n\
             \x20 %sw_cb_i = select i1 %sw_cb, i32 16, i32 0\n\
             \x20 %sw_cull = or i32 %sw_cf_i, %sw_cb_i\n\
             \x20 %cull_bits = select i1 %opt_nc, i32 0, i32 %sw_cull\n\
             \x20 %rf_cull = or i32 %rf_nc, %cull_bits\n\
             \x20 %rf_fb = and i32 %rf_cull, 3\n\
             \x20 %rf_nof = icmp eq i32 %rf_fb, 0\n\
             \x20 %inst_op_i = select i1 %opt_op, i32 1, i32 0\n\
             \x20 %inst_no_i = select i1 %opt_no, i32 2, i32 0\n\
             \x20 %inst_op_all = or i32 %inst_op_i, %inst_no_i\n\
             \x20 %inst_op_app = select i1 %rf_nof, i32 %inst_op_all, i32 0\n\
             \x20 %in_flags = or i32 %rf_cull, %inst_op_app\n\
             \x20 %mp_cslot = call i64 @__m2v.rq.query.root_slot(i64 %mp_cbda)\n\
             \x20 store i32 %mp_inst, ptr %in_cand_inst_v, align 4\n\
             \x20 store i32 %mp_uid, ptr %in_cand_uid_v, align 4\n\
             \x20 store i32 %in_cw32, ptr %in_cand_cw_v, align 4\n\
             \x20 store i32 %in_cull_sel, ptr %in_cand_cull_v, align 4\n\
             \x20 store i32 %mp_ift, ptr %in_cand_ift_v, align 4\n\
             \x20 store i64 %mp_cbda, ptr %in_cand_cbda_v, align 8\n\
             \x20 store i64 %mp_cslot, ptr %in_cand_cslot_v, align 8\n\
             \x20 store i32 0, ptr %in_stopped_cb, align 4\n\
             \x20 store i32 0, ptr %in_comm_mt_kind, align 4\n\
             \x20 %mp_tmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
             \x20 %mp_tmax = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n\
             \x20 call void @__m2v.rq.init.bda(i32 {inner_slot}, i64 %mp_cbda, i32 %in_flags, i32 255, <3 x float> %mp_ro, float %mp_tmin, <3 x float> %mp_rd, float %mp_tmax)\n\
             \x20 br label %in_proceed_hdr\n\n\
             in_proceed_hdr:\n\
             \x20 %in_more = call i1 @__m2v.rq.proceed(i32 {inner_slot})\n\
             \x20 br i1 %in_more, label %in_proceed_body, label %in_done\n\n\
             in_proceed_body:\n\
             \x20 %in_ctype = call i32 @__m2v.rq.get_type(i32 {inner_slot}, i32 0)\n\
             \x20 %in_geom = call i32 @__m2v.rq.get_geometry_index(i32 {inner_slot}, i32 0)\n"
        ));
        if !active_callbacks.is_empty() {
            s.push_str("  %in_sbt_base = load i32, ptr %in_cand_ift_v, align 4\n");
            let _ = emit_ift_handle_lookup(
                s,
                inner_slot,
                "in_",
                "%in_geom",
                Some("%in_sbt_base"),
                &fto_param,
                &table_param,
                header_words,
                "in_ift_dispatch",
            );
        }
        s.push_str("  %in_is_tri = icmp eq i32 %in_ctype, 0\n");
        if tri_callbacks.is_empty() {
            let clr_ic = if has_curves {
                "  store i32 0, ptr %in_comm_is_curve, align 4\n"
            } else {
                ""
            };
            s.push_str(&format!(
                "  br i1 %in_is_tri, label %in_confirm_tri, label %in_non_tri\n\n\
                 in_confirm_tri:\n\
                 \x20 call void @__m2v.rq.confirm(i32 {inner_slot})\n\
                 \x20 store i32 0, ptr %in_comm_mt_kind, align 4\n\
                 {clr_ic}\
                 \x20 br i1 %accept_any, label %in_term_hit, label %in_proceed_hdr\n\n"
            ));
        } else {
            s.push_str(&format!(
                "  br i1 %in_is_tri, label %in_tri_cand_hw, label %in_non_tri\n\n\
                 in_tri_cand_hw:\n\
                 \x20 %in_hw_ct = call float @__m2v.rq.get_t(i32 {inner_slot}, i32 0)\n\
                 \x20 %in_hw_cbary = call <2 x float> @__m2v.rq.get_barycentrics(i32 {inner_slot}, i32 0)\n\
                 \x20 %in_hw_cff_r = call i1 @__m2v.rq.get_front_face(i32 {inner_slot}, i32 0)\n\
                 \x20 %in_hw_cff = xor i1 %in_hw_cff_r, %in_cw\n\
                 \x20 br label %in_tri_dispatch\n\n"
            ));
        }

        let in_post_motion_lbl = if has_curves {
            "in_curve_check"
        } else if !aabb_callbacks.is_empty() {
            "in_aabb_dispatch"
        } else {
            "in_proceed_hdr"
        };
        s.push_str("in_non_tri:\n");
        if has_prim_motion || has_curves {
            s.push_str(&format!(
                "  %in_prim = call i32 @__m2v.rq.get_primitive_index(i32 {inner_slot}, i32 0)\n\
                 \x20 %in_cslot = load i64, ptr %in_cand_cslot_v, align 8\n"
            ));
        }
        if has_prim_motion {
            s.push_str(&format!(
                "  %in_mhdr = call i64 @__m2v.rq.query.motion_check_blas_hdr(i64 %in_cslot, i32 %in_geom)\n\
                 \x20 %in_m_is = icmp ne i64 %in_mhdr, 0\n\
                 \x20 br i1 %in_m_is, label %in_motion_cand, label %{in_post_motion_lbl}\n\n\
                 in_motion_cand:\n\
                 \x20 %__m2v.rq.prim_data.in_mgk = add i64 %in_mhdr, 4\n\
                 \x20 %in_mgk_p = inttoptr i64 %__m2v.rq.prim_data.in_mgk to ptr addrspace(1)\n\
                 \x20 %in_mgk = load i32, ptr addrspace(1) %in_mgk_p, align 4\n\
                 \x20 %in_m_tri = icmp eq i32 %in_mgk, 0\n\
                 \x20 %in_m_ro = call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {inner_slot})\n\
                 \x20 %in_m_rd = call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {inner_slot})\n\
                 \x20 %in_m_tmin = call float @__m2v.rq.get_tmin(i32 {inner_slot})\n\
                 \x20 %in_m_tmax = call float @__m2v.rq.get_t(i32 {inner_slot}, i32 1)\n\
                 \x20 %in_mcw_32 = load i32, ptr %in_cand_cw_v, align 4\n\
                 \x20 %in_mcw = icmp ne i32 %in_mcw_32, 0\n\
                 \x20 %in_mcull = load i32, ptr %in_cand_cull_v, align 4\n\
                 \x20 br i1 %in_m_tri, label %in_mt_tri_cand, label %in_mt_aabb_cand\n\n\
                 in_mt_tri_cand:\n\
                 \x20 %in_mt_res = call <4 x float> @__m2v.rq.query.motion_tri_intersect(i64 %in_cslot, i64 %in_mhdr, i32 %in_prim, float {time_val}, <3 x float> %in_m_ro, <3 x float> %in_m_rd, float %in_m_tmin, float %in_m_tmax, i1 %in_mcw, i32 %in_mcull)\n\
                 \x20 %in_mt_hf = extractelement <4 x float> %in_mt_res, i64 0\n\
                 \x20 %in_mt_t = extractelement <4 x float> %in_mt_res, i64 1\n\
                 \x20 %in_mt_u = extractelement <4 x float> %in_mt_res, i64 2\n\
                 \x20 %in_mt_v = extractelement <4 x float> %in_mt_res, i64 3\n\
                 \x20 %in_mt_hit = fcmp ogt float %in_mt_hf, 5.000000e-01\n\
                 \x20 %in_mt_ff = fcmp ogt float %in_mt_hf, 1.500000e+00\n\
                 \x20 %in_mt_ge = fcmp oge float %in_mt_t, %in_m_tmin\n\
                 \x20 %in_mt_le = fcmp ole float %in_mt_t, %in_m_tmax\n\
                 \x20 %in_mt_rng = and i1 %in_mt_ge, %in_mt_le\n\
                 \x20 %in_mt_ok = and i1 %in_mt_hit, %in_mt_rng\n\
                 \x20 %in_mt_b0 = insertelement <2 x float> poison, float %in_mt_u, i64 0\n\
                 \x20 %in_mt_bary = insertelement <2 x float> %in_mt_b0, float %in_mt_v, i64 1\n"
            ));
            if tri_callbacks.is_empty() {
                let clr_ic = if has_curves {
                    "  store i32 0, ptr %in_comm_is_curve, align 4\n"
                } else {
                    ""
                };
                s.push_str(&format!(
                    "  br i1 %in_mt_ok, label %in_mt_tri_gen, label %in_proceed_hdr\n\n\
                     in_mt_tri_gen:\n\
                     \x20 call void @__m2v.rq.generate(i32 {inner_slot}, float %in_mt_t)\n\
                     \x20 %in_mt_ff32 = zext i1 %in_mt_ff to i32\n\
                     \x20 store i32 1, ptr %in_comm_mt_kind, align 4\n\
                     \x20 store i32 %in_prim, ptr %in_comm_mt_prim, align 4\n\
                     \x20 store i32 %in_geom, ptr %in_comm_mt_geom, align 4\n\
                     \x20 store <2 x float> %in_mt_bary, ptr %in_comm_mt_bary, align 8\n\
                     \x20 store i32 %in_mt_ff32, ptr %in_comm_mt_ff, align 4\n\
                     {clr_ic}\
                     \x20 br i1 %accept_any, label %in_term_hit, label %in_proceed_hdr\n\n"
                ));
            } else {
                s.push_str("  br i1 %in_mt_ok, label %in_tri_cand_mt, label %in_proceed_hdr\n\nin_tri_cand_mt:\n  br label %in_tri_dispatch\n\n");
            }
            s.push_str("in_mt_aabb_cand:\n");
            if aabb_callbacks.is_empty() {
                s.push_str("  br label %in_proceed_hdr\n\n");
            } else {
                s.push_str(&format!(
                    "  %in_ma_ok = call i1 @__m2v.rq.query.motion_aabb_test(i64 %in_cslot, i64 %in_mhdr, i32 %in_prim, float {time_val}, <3 x float> %in_m_ro, <3 x float> %in_m_rd, float %in_m_tmin, float %in_m_tmax)\n\
                     \x20 br i1 %in_ma_ok, label %in_aabb_dispatch, label %in_proceed_hdr\n\n"
                ));
            }
        } else {
            s.push_str(&format!("  br label %{in_post_motion_lbl}\n\n"));
        }

        if !tri_callbacks.is_empty() {
            s.push_str("in_tri_dispatch:\n");
            if has_prim_motion {
                s.push_str(
                    "  %in_tri_cand_t = phi float [ %in_hw_ct, %in_tri_cand_hw ], [ %in_mt_t, %in_tri_cand_mt ]\n\
                     \x20 %in_tri_cand_bary = phi <2 x float> [ %in_hw_cbary, %in_tri_cand_hw ], [ %in_mt_bary, %in_tri_cand_mt ]\n\
                     \x20 %in_tri_cand_ff = phi i1 [ %in_hw_cff, %in_tri_cand_hw ], [ %in_mt_ff, %in_tri_cand_mt ]\n\
                     \x20 %in_tri_cand_is_mt = phi i1 [ false, %in_tri_cand_hw ], [ true, %in_tri_cand_mt ]\n",
                );
            } else {
                s.push_str(
                    "  %in_tri_cand_t = fadd float %in_hw_ct, 0.000000e+00\n\
                     \x20 %in_tri_cand_bary = fadd <2 x float> %in_hw_cbary, zeroinitializer\n\
                     \x20 %in_tri_cand_ff = select i1 %in_hw_cff, i1 true, i1 false\n\
                     \x20 %in_tri_cand_is_mt = or i1 false, false\n",
                );
            }
            let in_tri_cfg = CbEmitCfg {
                slot: inner_slot,
                prefix: "in_",
                hdr_label: "in_proceed_hdr",
                term_label: "in_term_hit",
                cw_val: "%in_cw",
                root_slot_for_prim: "%mp_cslot",
                has_inst_for_prim: false,
                tri_cand_vals: Some((
                    "%in_tri_cand_t",
                    "%in_tri_cand_bary",
                    "%in_tri_cand_ff",
                    "%in_tri_cand_is_mt",
                )),
                override_world_or_inst: true,
                comm_mt_kind_ptr: Some("%in_comm_mt_kind"),
                comm_curve_prefix: "%in_comm_",
            };
            s.push_str("  switch i32 %in_ift_hdl, label %in_tri_default [\n");
            for cb in tri_callbacks {
                s.push_str(&format!(
                    "    i32 {}, label %in_tri_case_{}\n",
                    cb.handle_id, cb.handle_id
                ));
            }
            s.push_str("  ]\n\n");
            for cb in tri_callbacks {
                emit_triangle_callback_case(
                    s,
                    &in_tri_cfg,
                    cb,
                    has_instancing,
                    idx,
                    p,
                    ift_abi_v2,
                    prim_data_enabled,
                    &table_param,
                    has_curves,
                )?;
            }
            let clr_ic = if has_curves {
                "  store i32 0, ptr %in_comm_is_curve, align 4\n"
            } else {
                ""
            };
            s.push_str(&format!(
                "in_tri_default:\n\
                 \x20 br i1 %in_tri_cand_is_mt, label %in_tri_def_mt, label %in_tri_def_hw\n\n\
                 in_tri_def_hw:\n\
                 \x20 call void @__m2v.rq.confirm(i32 {inner_slot})\n\
                 \x20 store i32 0, ptr %in_comm_mt_kind, align 4\n\
                 {clr_ic}\
                 \x20 br i1 %accept_any, label %in_term_hit, label %in_proceed_hdr\n\n\
                 in_tri_def_mt:\n\
                 \x20 call void @__m2v.rq.generate(i32 {inner_slot}, float %in_tri_cand_t)\n\
                 \x20 %in_td_p = call i32 @__m2v.rq.get_primitive_index(i32 {inner_slot}, i32 0)\n\
                 \x20 %in_td_ff32 = zext i1 %in_tri_cand_ff to i32\n\
                 \x20 store i32 1, ptr %in_comm_mt_kind, align 4\n\
                 \x20 store i32 %in_td_p, ptr %in_comm_mt_prim, align 4\n\
                 \x20 store i32 %in_geom, ptr %in_comm_mt_geom, align 4\n\
                 \x20 store <2 x float> %in_tri_cand_bary, ptr %in_comm_mt_bary, align 8\n\
                 \x20 store i32 %in_td_ff32, ptr %in_comm_mt_ff, align 4\n\
                 {clr_ic}\
                 \x20 br i1 %accept_any, label %in_term_hit, label %in_proceed_hdr\n\n"
            ));
        }

        if has_curves {
            let in_curve_fallback = if !aabb_callbacks.is_empty() {
                "in_aabb_dispatch"
            } else {
                "in_proceed_hdr"
            };
            let in_cb_cfg = CbEmitCfg {
                slot: inner_slot,
                prefix: "in_",
                hdr_label: "in_proceed_hdr",
                term_label: "in_term_hit",
                cw_val: "%in_cw",
                root_slot_for_prim: "%mp_cslot",
                has_inst_for_prim: false,
                tri_cand_vals: None,
                override_world_or_inst: true,
                comm_mt_kind_ptr: Some("%in_comm_mt_kind"),
                comm_curve_prefix: "%in_comm_",
            };
            s.push_str(&format!(
                "in_curve_check:\n\
                 \x20 %in_chdr = call i64 @__m2v.rq.query.check_curve_hdr(i64 %in_cslot, i32 %in_geom)\n\
                 \x20 %in_cis = icmp ne i64 %in_chdr, 0\n\
                 \x20 br i1 %in_cis, label %in_curve_cand, label %{in_curve_fallback}\n\n\
                 in_curve_cand:\n\
                 \x20 %in_cro = call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {inner_slot})\n\
                 \x20 %in_crd = call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {inner_slot})\n\
                 \x20 %in_ctmin = call float @__m2v.rq.get_tmin(i32 {inner_slot})\n\
                 \x20 %in_ctmax = call float @__m2v.rq.get_t(i32 {inner_slot}, i32 1)\n\
                 \x20 %in_cres = call <4 x float> @__m2v.rq.query.curve_intersect(i64 %in_cslot, i64 %in_chdr, i32 %in_prim, <3 x float> %in_cro, <3 x float> %in_crd, float %in_ctmin, float %in_ctmax)\n\
                 \x20 %in_chf = extractelement <4 x float> %in_cres, i64 0\n\
                 \x20 %in_ct = extractelement <4 x float> %in_cres, i64 1\n\
                 \x20 %in_cu = extractelement <4 x float> %in_cres, i64 2\n\
                 \x20 %in_csf = extractelement <4 x float> %in_cres, i64 3\n\
                 \x20 %in_cseg = bitcast float %in_csf to i32\n\
                 \x20 %in_chit = fcmp ogt float %in_chf, 5.000000e-01\n\
                 \x20 %in_cge = fcmp oge float %in_ct, %in_ctmin\n\
                 \x20 %in_cle = fcmp ole float %in_ct, %in_ctmax\n\
                 \x20 %in_crng = and i1 %in_cge, %in_cle\n\
                 \x20 %in_cok = and i1 %in_chit, %in_crng\n\
                 \x20 br i1 %in_cok, label %in_curve_dispatch, label %in_proceed_hdr\n\n\
                 in_curve_dispatch:\n"
            ));
            if curve_callbacks.is_empty() {
                s.push_str("  br label %in_curve_default\n\n");
            } else {
                s.push_str("  switch i32 %in_ift_hdl, label %in_curve_default [\n");
                for cb in curve_callbacks {
                    s.push_str(&format!(
                        "    i32 {}, label %in_curve_case_{}\n",
                        cb.handle_id, cb.handle_id
                    ));
                }
                s.push_str("  ]\n\n");
                for cb in curve_callbacks {
                    emit_curve_callback_case(
                        s,
                        &in_cb_cfg,
                        cb,
                        has_instancing,
                        idx,
                        p,
                        ift_abi_v2,
                        prim_data_enabled,
                        &table_param,
                    )?;
                }
            }
            s.push_str(&format!(
                "in_curve_default:\n\
                 \x20 call void @__m2v.rq.generate(i32 {inner_slot}, float %in_ct)\n\
                 \x20 store i32 3, ptr %in_comm_mt_kind, align 4\n\
                 \x20 store i32 %in_cseg, ptr %in_comm_mt_prim, align 4\n\
                 \x20 store i32 %in_geom, ptr %in_comm_mt_geom, align 4\n\
                 \x20 store i32 1, ptr %in_comm_is_curve, align 4\n\
                 \x20 store float %in_cu, ptr %in_comm_curve_u, align 4\n\
                 \x20 store i32 %in_cseg, ptr %in_comm_curve_seg, align 4\n\
                 \x20 br i1 %accept_any, label %in_term_hit, label %in_proceed_hdr\n\n"
            ));
        }

        if !aabb_callbacks.is_empty() {
            let in_aabb_cfg = CbEmitCfg {
                slot: inner_slot,
                prefix: "in_",
                hdr_label: "in_proceed_hdr",
                term_label: "in_term_hit",
                cw_val: "%in_cw",
                root_slot_for_prim: "%mp_cslot",
                has_inst_for_prim: false,
                tri_cand_vals: None,
                override_world_or_inst: true,
                comm_mt_kind_ptr: Some("%in_comm_mt_kind"),
                comm_curve_prefix: "%in_comm_",
            };
            s.push_str("in_aabb_dispatch:\n  switch i32 %in_ift_hdl, label %in_aabb_default [\n");
            for cb in aabb_callbacks {
                s.push_str(&format!(
                    "    i32 {}, label %in_aabb_case_{}\n",
                    cb.handle_id, cb.handle_id
                ));
            }
            s.push_str("  ]\n\n");
            for cb in aabb_callbacks {
                emit_aabb_callback_case(
                    s,
                    &in_aabb_cfg,
                    cb,
                    has_instancing,
                    idx,
                    p,
                    ift_abi_v2,
                    prim_data_enabled,
                    &table_param,
                    has_curves,
                )?;
            }
            s.push_str("in_aabb_default:\n  br label %in_proceed_hdr\n\n");
        }

        // Inner terminate + in_done merge to outer generated intersection.
        s.push_str(&format!(
            "in_term_hit:\n\
             \x20 call void @__m2v.rq.terminate(i32 {inner_slot})\n\
             \x20 br label %in_proceed_hdr\n\n\
             in_done:\n\
             \x20 %in_cm_type = call i32 @__m2v.rq.get_type(i32 {inner_slot}, i32 1)\n\
             \x20 %in_cm_t = call float @__m2v.rq.get_t(i32 {inner_slot}, i32 1)\n\
             \x20 %in_has = icmp ne i32 %in_cm_type, 0\n\
             \x20 %in_ge = fcmp oge float %in_cm_t, %mp_tmin\n\
             \x20 %in_le = fcmp ole float %in_cm_t, %mp_tmax\n\
             \x20 %in_rng = and i1 %in_ge, %in_le\n\
             \x20 %in_commit_ok = and i1 %in_has, %in_rng\n\
             \x20 br i1 %in_commit_ok, label %in_commit_read, label %proceed_hdr\n\n\
             in_commit_read:\n\
             \x20 %in_hw_t = icmp eq i32 %in_cm_type, 1\n\
             \x20 br i1 %in_hw_t, label %in_commit_hw_tri, label %in_commit_gen\n\n\
             in_commit_hw_tri:\n\
             \x20 %inh_p = call i32 @__m2v.rq.get_primitive_index(i32 {inner_slot}, i32 1)\n\
             \x20 %inh_g = call i32 @__m2v.rq.get_geometry_index(i32 {inner_slot}, i32 1)\n\
             \x20 %inh_b = call <2 x float> @__m2v.rq.get_barycentrics(i32 {inner_slot}, i32 1)\n\
             \x20 %inh_fr = call i1 @__m2v.rq.get_front_face(i32 {inner_slot}, i32 1)\n\
             \x20 %inh_f = xor i1 %inh_fr, %in_cw\n\
             \x20 %inh_f32 = zext i1 %inh_f to i32\n\
             \x20 br label %in_commit_apply\n\n\
             in_commit_gen:\n\
             \x20 %ing_k = load i32, ptr %in_comm_mt_kind, align 4\n\
             \x20 %ing_nz = icmp ne i32 %ing_k, 0\n\
             \x20 %ing_kind = select i1 %ing_nz, i32 %ing_k, i32 2\n\
             \x20 %ing_rp = call i32 @__m2v.rq.get_primitive_index(i32 {inner_slot}, i32 1)\n\
             \x20 %ing_rg = call i32 @__m2v.rq.get_geometry_index(i32 {inner_slot}, i32 1)\n\
             \x20 %ing_mp = load i32, ptr %in_comm_mt_prim, align 4\n\
             \x20 %ing_mg = load i32, ptr %in_comm_mt_geom, align 4\n\
             \x20 %ing_p = select i1 %ing_nz, i32 %ing_mp, i32 %ing_rp\n\
             \x20 %ing_g = select i1 %ing_nz, i32 %ing_mg, i32 %ing_rg\n\
             \x20 %ing_b = load <2 x float>, ptr %in_comm_mt_bary, align 8\n\
             \x20 %ing_f32 = load i32, ptr %in_comm_mt_ff, align 4\n\
             \x20 br label %in_commit_apply\n\n\
             in_commit_apply:\n\
             \x20 %win_kind = phi i32 [ 1, %in_commit_hw_tri ], [ %ing_kind, %in_commit_gen ]\n\
             \x20 %win_p = phi i32 [ %inh_p, %in_commit_hw_tri ], [ %ing_p, %in_commit_gen ]\n\
             \x20 %win_g = phi i32 [ %inh_g, %in_commit_hw_tri ], [ %ing_g, %in_commit_gen ]\n\
             \x20 %win_b = phi <2 x float> [ %inh_b, %in_commit_hw_tri ], [ %ing_b, %in_commit_gen ]\n\
             \x20 %win_f32 = phi i32 [ %inh_f32, %in_commit_hw_tri ], [ %ing_f32, %in_commit_gen ]\n\
             \x20 call void @__m2v.rq.generate(i32 {slot}, float %in_cm_t)\n\
             \x20 store i32 %win_kind, ptr %comm_mt_kind, align 4\n\
             \x20 store i32 %win_p, ptr %comm_mt_prim, align 4\n\
             \x20 store i32 %win_g, ptr %comm_mt_geom, align 4\n\
             \x20 store i32 %mp_inst, ptr %comm_mt_inst, align 4\n\
             \x20 store i32 %mp_uid, ptr %comm_mt_uid, align 4\n\
             \x20 store <2 x float> %win_b, ptr %comm_mt_bary, align 8\n\
             \x20 store i32 %win_f32, ptr %comm_mt_ff, align 4\n"
        ));
        if has_curves {
            s.push_str(
                "  %win_cu = load float, ptr %in_comm_curve_u, align 4\n\
                 \x20 %win_is_c = icmp eq i32 %win_kind, 3\n\
                 \x20 %win_is_c32 = zext i1 %win_is_c to i32\n\
                 \x20 store i32 %win_is_c32, ptr %comm_is_curve, align 4\n\
                 \x20 store float %win_cu, ptr %comm_curve_u, align 4\n\
                 \x20 store i32 %win_p, ptr %comm_curve_seg, align 4\n",
            );
        }
        if world_space_data {
            for c in 0..4 {
                s.push_str(&format!(
                    "  %w_w2o_{c} = load <3 x float>, ptr %in_cand_w2o_{c}, align 16\n\
                     \x20 %w_o2w_{c} = load <3 x float>, ptr %in_cand_o2w_{c}, align 16\n\
                     \x20 store <3 x float> %w_w2o_{c}, ptr %comm_mt_w2o_{c}, align 16\n\
                     \x20 store <3 x float> %w_o2w_{c}, ptr %comm_mt_o2w_{c}, align 16\n"
                ));
            }
        }
        s.push_str(
            "  %in_cb_st32 = load i32, ptr %in_stopped_cb, align 4\n\
             \x20 %in_cb_st = icmp ne i32 %in_cb_st32, 0\n\
             \x20 %out_stop = or i1 %accept_any, %in_cb_st\n\
             \x20 br i1 %out_stop, label %term_hit, label %proceed_hdr\n\n",
        );
    }

    s.push_str(&format!(
        "term_hit:\n\
         \x20 call void @__m2v.rq.terminate(i32 {slot})\n\
         \x20 br label %proceed_hdr\n\n"
    ));
    Ok(())
}

fn emit_callback_args(
    s: &mut String,
    cfg: &CbEmitCfg<'_>,
    prefix: &str,
    cb: &LinkedRayCallback,
    is_triangle: bool,
    has_instancing: bool,
    idx: &ParsedParamIndices,
    p: &PendingCall,
    ift_abi_v2: bool,
    prim_data_enabled: bool,
    table_param: &str,
    curve_vals: Option<(&str, &str, &str)>,
) -> Vec<String> {
    let slot = cfg.slot;
    let mut args = Vec::with_capacity(cb.param_types.len());
    for (pi, (pty, role)) in cb
        .param_types
        .iter()
        .zip(cb.param_roles.iter())
        .enumerate()
    {
        let vname = format!("%{prefix}_a{pi}");
        match *role {
            CallbackParamRole::Origin => {
                if cfg.override_world_or_inst {
                    s.push_str(&format!(
                        "  {vname} = call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {slot})\n"
                    ));
                } else if has_instancing {
                    s.push_str(&format!(
                        "  {vname} = call <3 x float> @__m2v.rq.get_object_ray_origin(i32 {slot}, i32 0)\n"
                    ));
                } else {
                    s.push_str(&format!(
                        "  {vname} = call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {slot})\n"
                    ));
                }
                args.push(format!("{pty} {vname}"));
            }
            CallbackParamRole::WorldOrigin => {
                if cfg.override_world_or_inst {
                    args.push(format!("{pty} %p0"));
                } else {
                    s.push_str(&format!(
                        "  {vname} = call <3 x float> @__m2v.rq.get_world_ray_origin(i32 {slot})\n"
                    ));
                    args.push(format!("{pty} {vname}"));
                }
            }
            CallbackParamRole::Direction => {
                if cfg.override_world_or_inst {
                    s.push_str(&format!(
                        "  {vname} = call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {slot})\n"
                    ));
                } else if has_instancing {
                    s.push_str(&format!(
                        "  {vname} = call <3 x float> @__m2v.rq.get_object_ray_direction(i32 {slot}, i32 0)\n"
                    ));
                } else {
                    s.push_str(&format!(
                        "  {vname} = call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {slot})\n"
                    ));
                }
                args.push(format!("{pty} {vname}"));
            }
            CallbackParamRole::WorldDirection => {
                if cfg.override_world_or_inst {
                    args.push(format!("{pty} %p1"));
                } else {
                    s.push_str(&format!(
                        "  {vname} = call <3 x float> @__m2v.rq.get_world_ray_direction(i32 {slot})\n"
                    ));
                    args.push(format!("{pty} {vname}"));
                }
            }
            CallbackParamRole::MinDistance => {
                s.push_str(&format!(
                    "  {vname} = call float @__m2v.rq.get_tmin(i32 {slot})\n"
                ));
                args.push(format!("{pty} {vname}"));
            }
            CallbackParamRole::MaxDistance => {
                if is_triangle {
                    if let Some((ct, _, _, _)) = cfg.tri_cand_vals {
                        args.push(format!("{pty} {ct}"));
                    } else {
                        s.push_str(&format!(
                            "  {vname} = call float @__m2v.rq.get_t(i32 {slot}, i32 0)\n"
                        ));
                        args.push(format!("{pty} {vname}"));
                    }
                } else {
                    s.push_str(&format!(
                        "  {vname} = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n"
                    ));
                    args.push(format!("{pty} {vname}"));
                }
            }
            CallbackParamRole::Barycentrics => {
                if let Some((_, cbary, _, _)) = cfg.tri_cand_vals {
                    args.push(format!("{pty} {cbary}"));
                } else {
                    s.push_str(&format!(
                        "  {vname} = call <2 x float> @__m2v.rq.get_barycentrics(i32 {slot}, i32 0)\n"
                    ));
                    args.push(format!("{pty} {vname}"));
                }
            }
            CallbackParamRole::FrontFacing => {
                if let Some((_, _, cff, _)) = cfg.tri_cand_vals {
                    args.push(format!("{pty} {cff}"));
                } else {
                    s.push_str(&format!(
                        "  {vname}_raw = call i1 @__m2v.rq.get_front_face(i32 {slot}, i32 0)\n\
                         \x20 {vname} = xor i1 {vname}_raw, {}\n",
                        cfg.cw_val
                    ));
                    args.push(format!("{pty} {vname}"));
                }
            }
            CallbackParamRole::PrimitiveId => {
                if let Some((_, _, cseg)) = curve_vals {
                    args.push(format!("{pty} {cseg}"));
                } else {
                    s.push_str(&format!(
                        "  {vname} = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 0)\n"
                    ));
                    args.push(format!("{pty} {vname}"));
                }
            }
            CallbackParamRole::CandidateDistance => {
                if let Some((ct, _, _)) = curve_vals {
                    args.push(format!("{pty} {ct}"));
                } else if is_triangle {
                    if let Some((ct, _, _, _)) = cfg.tri_cand_vals {
                        args.push(format!("{pty} {ct}"));
                    } else {
                        s.push_str(&format!(
                            "  {vname} = call float @__m2v.rq.get_t(i32 {slot}, i32 0)\n"
                        ));
                        args.push(format!("{pty} {vname}"));
                    }
                } else {
                    s.push_str(&format!(
                        "  {vname} = call float @__m2v.rq.get_t(i32 {slot}, i32 0)\n"
                    ));
                    args.push(format!("{pty} {vname}"));
                }
            }
            CallbackParamRole::CurveParameter => {
                if let Some((_, cu, _)) = curve_vals {
                    args.push(format!("{pty} {cu}"));
                } else {
                    args.push(format!("{pty} 0.000000e+00"));
                }
            }
            CallbackParamRole::GeometryId => {
                s.push_str(&format!(
                    "  {vname} = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 0)\n"
                ));
                args.push(format!("{pty} {vname}"));
            }
            CallbackParamRole::InstanceId => {
                if cfg.override_world_or_inst {
                    s.push_str(&format!(
                        "  {vname} = load i32, ptr %in_cand_inst_v, align 4\n"
                    ));
                    args.push(format!("{pty} {vname}"));
                } else if has_instancing {
                    s.push_str(&format!(
                        "  {vname} = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 0)\n"
                    ));
                    args.push(format!("{pty} {vname}"));
                } else {
                    args.push(format!("{pty} 0"));
                }
            }
            CallbackParamRole::UserInstanceId => {
                if cfg.override_world_or_inst {
                    s.push_str(&format!(
                        "  {vname} = load i32, ptr %in_cand_uid_v, align 4\n"
                    ));
                    args.push(format!("{pty} {vname}"));
                } else if has_instancing {
                    s.push_str(&format!(
                        "  {vname} = call i32 @__m2v.rq.get_instance_custom_index(i32 {slot}, i32 0)\n"
                    ));
                    args.push(format!("{pty} {vname}"));
                } else {
                    args.push(format!("{pty} 0"));
                }
            }
            CallbackParamRole::ObjectToWorldCol(c) => {
                if cfg.override_world_or_inst {
                    s.push_str(&format!(
                        "  {vname} = load <3 x float>, ptr %in_cand_o2w_{c}, align 16\n"
                    ));
                } else {
                    s.push_str(&format!(
                        "  {vname} = call <3 x float> @__m2v.rq.get_object_to_world_col(i32 {slot}, i32 0, i32 {c})\n"
                    ));
                }
                args.push(format!("{pty} {vname}"));
            }
            CallbackParamRole::WorldToObjectCol(c) => {
                if cfg.override_world_or_inst {
                    s.push_str(&format!(
                        "  {vname} = load <3 x float>, ptr %in_cand_w2o_{c}, align 16\n"
                    ));
                } else {
                    s.push_str(&format!(
                        "  {vname} = call <3 x float> @__m2v.rq.get_world_to_object_col(i32 {slot}, i32 0, i32 {c})\n"
                    ));
                }
                args.push(format!("{pty} {vname}"));
            }
            CallbackParamRole::PayloadPtr => {
                let pt = p.raw_args[idx.payload].0.as_str();
                if pt == pty {
                    args.push(format!("{pty} %p{}", idx.payload));
                } else if llvm_ptr_addrspace(pt) == Some(0) && llvm_ptr_addrspace(pty) == Some(0) {
                    s.push_str(&format!(
                        "  {vname} = bitcast {pt} %p{} to {pty}\n",
                        idx.payload
                    ));
                    args.push(format!("{pty} {vname}"));
                } else {
                    args.push(format!("{pty} null"));
                }
            }
            CallbackParamRole::UserDataPtr => {
                if let Some(ui) = idx.user_data {
                    let ut = p.raw_args[ui].0.as_str();
                    if ut == pty {
                        args.push(format!("{pty} %p{ui}"));
                    } else if let (Some(ua), Some(pa)) =
                        (llvm_ptr_addrspace(ut), llvm_ptr_addrspace(pty))
                    {
                        if ua == pa {
                            s.push_str(&format!("  {vname} = bitcast {ut} %p{ui} to {pty}\n"));
                            args.push(format!("{pty} {vname}"));
                        } else {
                            args.push(format!("{pty} null"));
                        }
                    } else {
                        args.push(format!("{pty} null"));
                    }
                } else {
                    args.push(format!("{pty} null"));
                }
            }
            CallbackParamRole::AttachedBuffer(buf_idx)
            | CallbackParamRole::AttachedVft(buf_idx) => {
                if ift_abi_v2 && buf_idx < 31 {
                    let lo_w = 4 + 2 * buf_idx;
                    let hi_w = 5 + 2 * buf_idx;
                    s.push_str(&format!(
                        "  {vname}_lo_p = getelementptr inbounds i32, ptr addrspace(1) {table_param}, i32 {lo_w}\n\
                         \x20 {vname}_lo = load i32, ptr addrspace(1) {vname}_lo_p, align 4\n\
                         \x20 {vname}_hi_p = getelementptr inbounds i32, ptr addrspace(1) {table_param}, i32 {hi_w}\n\
                         \x20 {vname}_hi = load i32, ptr addrspace(1) {vname}_hi_p, align 4\n\
                         \x20 {vname}_lo64 = zext i32 {vname}_lo to i64\n\
                         \x20 {vname}_hi64 = zext i32 {vname}_hi to i64\n\
                         \x20 {vname}_sh = shl i64 {vname}_hi64, 32\n\
                         \x20 {vname}_addr = or i64 {vname}_lo64, {vname}_sh\n\
                         \x20 {vname} = inttoptr i64 {vname}_addr to {pty}\n"
                    ));
                    args.push(format!("{pty} {vname}"));
                } else {
                    s.push_str(&format!("  {vname} = inttoptr i64 0 to {pty}\n"));
                    args.push(format!("{pty} {vname}"));
                }
            }
            CallbackParamRole::PrimitiveDataPtr => {
                if prim_data_enabled {
                    let root_slot = cfg.root_slot_for_prim;
                    let prim_expr = if let Some((_, _, cseg)) = curve_vals {
                        cseg.to_string()
                    } else {
                        s.push_str(&format!(
                            "  {vname}_prim = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 0)\n"
                        ));
                        format!("{vname}_prim")
                    };
                    s.push_str(&format!(
                        "  {vname}_geom = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 0)\n"
                    ));
                    let (has_inst_i32, inst_val) = if cfg.has_inst_for_prim {
                        s.push_str(&format!(
                            "  {vname}_inst = call i32 @__m2v.rq.get_instance_id(i32 {slot}, i32 0)\n"
                        ));
                        (1, format!("{vname}_inst"))
                    } else {
                        (0, "0".to_string())
                    };
                    let addr_var = format!("%__m2v.rq.prim_data.{prefix}_{pi}");
                    s.push_str(&format!(
                        "  {addr_var} = call i64 @__m2v.rq.query.lookup_prim_data(i64 {root_slot}, i32 {has_inst_i32}, i32 {inst_val}, i32 {vname}_geom, i32 {prim_expr})\n\
                         \x20 {vname} = inttoptr i64 {addr_var} to {pty}\n"
                    ));
                    args.push(format!("{pty} {vname}"));
                } else {
                    s.push_str(&format!("  {vname} = inttoptr i64 0 to {pty}\n"));
                    args.push(format!("{pty} {vname}"));
                }
            }
            CallbackParamRole::ZeroFallback => {
                args.push(format!("{pty} {}", llvm_zero_literal(pty)));
            }
        }
    }
    args
}

fn extract_call_return_type(before_at: &str) -> Option<String> {
    let mut s = before_at.trim();
    for kw in ["tail call ", "musttail call ", "notail call ", "call "] {
        if let Some(rest) = s.strip_prefix(kw) {
            s = rest.trim_start();
            break;
        }
    }
    loop {
        let stripped = [
            "fast ",
            "nnan ",
            "ninf ",
            "nsz ",
            "arcp ",
            "contract ",
            "afn ",
            "reassoc ",
            "noundef ",
            "zeroext ",
            "signext ",
            "inreg ",
            "spir_func ",
            "fastcc ",
            "ccc ",
        ]
        .iter()
        .find_map(|kw| s.strip_prefix(kw));
        if let Some(next) = stripped {
            s = next.trim_start();
        } else {
            break;
        }
    }
    (!s.is_empty()).then(|| s.to_string())
}

fn llvm_ptr_addrspace(ty: &str) -> Option<u32> {
    let t = ty.trim();
    if t == "ptr" {
        return Some(0);
    }
    if let Some(rest) = t.strip_prefix("ptr addrspace(") {
        return rest.strip_suffix(')')?.trim().parse::<u32>().ok();
    }
    if let Some(before_star) = t.strip_suffix('*') {
        let b = before_star.trim_end();
        if let Some(pos) = b.rfind("addrspace(") {
            let after = &b[pos + "addrspace(".len()..];
            if let Some(end) = after.find(')') {
                if after[end + 1..].trim().is_empty() {
                    return after[..end].trim().parse::<u32>().ok();
                }
            }
        }
        return Some(0);
    }
    None
}

fn llvm_zero_literal(ty: &str) -> &'static str {
    let ty = ty.trim();
    if ty == "i1" {
        "false"
    } else if ty.starts_with('i') {
        "0"
    } else if ty == "float" || ty == "half" || ty == "double" {
        "0.000000e+00"
    } else if ty.starts_with("ptr") || ty.ends_with('*') {
        "null"
    } else {
        "zeroinitializer"
    }
}

fn struct_field_types(ty: &str) -> Option<Vec<String>> {
    let t = ty.trim();
    let inner = t
        .strip_prefix("<{")
        .and_then(|r| r.strip_suffix("}>"))
        .or_else(|| t.strip_prefix('{').and_then(|r| r.strip_suffix('}')))?;
    Some(
        split_top_level_commas(inner)
            .into_iter()
            .map(|s| s.trim().to_string())
            .collect(),
    )
}

fn emit_triangle_callback_case(
    s: &mut String,
    cfg: &CbEmitCfg<'_>,
    cb: &LinkedRayCallback,
    has_instancing: bool,
    idx: &ParsedParamIndices,
    p: &PendingCall,
    ift_abi_v2: bool,
    prim_data_enabled: bool,
    table_param: &str,
    has_curves: bool,
) -> Result<(), String> {
    let slot = cfg.slot;
    let lpfx = cfg.prefix;
    let hid = cb.handle_id;
    let prefix = format!("{lpfx}tc{hid}");
    s.push_str(&format!("{lpfx}tri_case_{hid}:\n"));
    let args = emit_callback_args(
        s,
        cfg,
        &prefix,
        cb,
        true,
        has_instancing,
        idx,
        p,
        ift_abi_v2,
        prim_data_enabled,
        table_param,
        None,
    );
    let rty = cb.return_type.trim();
    s.push_str(&format!(
        "  %{prefix}_ret = call {rty} {}({})\n",
        cb.llvm_symbol,
        args.join(", ")
    ));
    let (accept_val, continue_val) = if rty == "i1" {
        (format!("%{prefix}_ret"), "true".to_string())
    } else if rty == "i8" || rty == "i32" {
        s.push_str(&format!(
            "  %{prefix}_acc = icmp ne {rty} %{prefix}_ret, 0\n"
        ));
        (format!("%{prefix}_acc"), "true".to_string())
    } else if let Some(fields) = struct_field_types(rty) {
        let mut bool_fields = Vec::new();
        for (fi, ft) in fields.iter().enumerate() {
            if ft == "i1" || ft == "i8" || ft == "i32" {
                s.push_str(&format!(
                    "  %{prefix}_f{fi} = extractvalue {rty} %{prefix}_ret, {fi}\n"
                ));
                if ft == "i1" {
                    bool_fields.push(format!("%{prefix}_f{fi}"));
                } else {
                    s.push_str(&format!(
                        "  %{prefix}_b{fi} = icmp ne {ft} %{prefix}_f{fi}, 0\n"
                    ));
                    bool_fields.push(format!("%{prefix}_b{fi}"));
                }
            }
        }
        let acc = bool_fields
            .first()
            .cloned()
            .unwrap_or_else(|| "true".to_string());
        let cont = bool_fields
            .get(1)
            .cloned()
            .unwrap_or_else(|| "true".to_string());
        (acc, cont)
    } else {
        return Err(format!(
            "unsupported triangle intersection callback return type {rty:?} on {}",
            cb.llvm_symbol
        ));
    };
    let tri_clr = if has_curves {
        format!("  store i32 0, ptr {}is_curve, align 4\n", cfg.comm_curve_prefix)
    } else {
        String::new()
    };
    let stop_rec = if cfg.override_world_or_inst {
        format!(
            "  br i1 %{prefix}_stop_cb, label %{lpfx}tri_sc_{hid}, label %{}\n\n\
             {lpfx}tri_sc_{hid}:\n\
             \x20 store i32 1, ptr %in_stopped_cb, align 4\n\
             \x20 br label %{}\n\n",
            cfg.hdr_label, cfg.term_label
        )
    } else {
        format!(
            "  br i1 %{prefix}_stop_cb, label %{}, label %{}\n\n",
            cfg.term_label, cfg.hdr_label
        )
    };
    s.push_str(&format!(
        "  %{prefix}_stop_cb = xor i1 {continue_val}, true\n\
         \x20 %{prefix}_stop = or i1 %accept_any, %{prefix}_stop_cb\n\
         \x20 br i1 {accept_val}, label %{lpfx}tri_confirm_{hid}, label %{lpfx}tri_reject_{hid}\n\n\
         {lpfx}tri_confirm_{hid}:\n"
    ));
    if let Some((ct, cbary, cff, is_mt)) = cfg.tri_cand_vals {
        let mt_p_ptr = if lpfx.is_empty() {
            "%comm_mt_prim"
        } else {
            "%in_comm_mt_prim"
        };
        let mt_g_ptr = if lpfx.is_empty() {
            "%comm_mt_geom"
        } else {
            "%in_comm_mt_geom"
        };
        let mt_b_ptr = if lpfx.is_empty() {
            "%comm_mt_bary"
        } else {
            "%in_comm_mt_bary"
        };
        let mt_f_ptr = if lpfx.is_empty() {
            "%comm_mt_ff"
        } else {
            "%in_comm_mt_ff"
        };
        let kptr = cfg.comm_mt_kind_ptr.unwrap_or("%comm_mt_kind");
        s.push_str(&format!(
            "  br i1 {is_mt}, label %{lpfx}tri_cm_mt_{hid}, label %{lpfx}tri_cm_hw_{hid}\n\n\
             {lpfx}tri_cm_hw_{hid}:\n\
             \x20 call void @__m2v.rq.confirm(i32 {slot})\n\
             \x20 store i32 0, ptr {kptr}, align 4\n\
             \x20 br label %{lpfx}tri_cm_done_{hid}\n\n\
             {lpfx}tri_cm_mt_{hid}:\n\
             \x20 call void @__m2v.rq.generate(i32 {slot}, float {ct})\n\
             \x20 %{prefix}_cp = call i32 @__m2v.rq.get_primitive_index(i32 {slot}, i32 0)\n\
             \x20 %{prefix}_cg = call i32 @__m2v.rq.get_geometry_index(i32 {slot}, i32 0)\n\
             \x20 %{prefix}_ff32 = zext i1 {cff} to i32\n\
             \x20 store i32 1, ptr {kptr}, align 4\n\
             \x20 store i32 %{prefix}_cp, ptr {mt_p_ptr}, align 4\n\
             \x20 store i32 %{prefix}_cg, ptr {mt_g_ptr}, align 4\n\
             \x20 store <2 x float> {cbary}, ptr {mt_b_ptr}, align 8\n\
             \x20 store i32 %{prefix}_ff32, ptr {mt_f_ptr}, align 4\n\
             \x20 br label %{lpfx}tri_cm_done_{hid}\n\n\
             {lpfx}tri_cm_done_{hid}:\n\
             {tri_clr}"
        ));
    } else {
        let kclr = cfg
            .comm_mt_kind_ptr
            .map(|kp| format!("  store i32 0, ptr {kp}, align 4\n"))
            .unwrap_or_default();
        s.push_str(&format!(
            "  call void @__m2v.rq.confirm(i32 {slot})\n\
             {kclr}\
             {tri_clr}"
        ));
    }
    if cfg.override_world_or_inst {
        s.push_str(&format!(
            "  br i1 %{prefix}_stop_cb, label %{lpfx}tri_sc_{hid}, label %{lpfx}tri_chk_acc_{hid}\n\n\
             {lpfx}tri_chk_acc_{hid}:\n\
             \x20 br i1 %accept_any, label %{}, label %{}\n\n\
             {lpfx}tri_reject_{hid}:\n\
             {stop_rec}",
            cfg.term_label, cfg.hdr_label
        ));
    } else {
        s.push_str(&format!(
            "  br i1 %{prefix}_stop, label %{}, label %{}\n\n\
             {lpfx}tri_reject_{hid}:\n\
             {stop_rec}",
            cfg.term_label, cfg.hdr_label
        ));
    }
    Ok(())
}

fn emit_curve_callback_case(
    s: &mut String,
    cfg: &CbEmitCfg<'_>,
    cb: &LinkedRayCallback,
    has_instancing: bool,
    idx: &ParsedParamIndices,
    p: &PendingCall,
    ift_abi_v2: bool,
    prim_data_enabled: bool,
    table_param: &str,
) -> Result<(), String> {
    let slot = cfg.slot;
    let lpfx = cfg.prefix;
    let hid = cb.handle_id;
    let prefix = format!("{lpfx}cc{hid}");
    s.push_str(&format!("{lpfx}curve_case_{hid}:\n"));
    let c_args = if lpfx.is_empty() {
        ("%c_t", "%c_u", "%c_seg")
    } else {
        ("%in_ct", "%in_cu", "%in_cseg")
    };
    let args = emit_callback_args(
        s,
        cfg,
        &prefix,
        cb,
        false,
        has_instancing,
        idx,
        p,
        ift_abi_v2,
        prim_data_enabled,
        table_param,
        Some(c_args),
    );
    let rty = cb.return_type.trim();
    s.push_str(&format!(
        "  %{prefix}_ret = call {rty} {}({})\n",
        cb.llvm_symbol,
        args.join(", ")
    ));
    let (accept_val, continue_val) = if rty == "i1" {
        (format!("%{prefix}_ret"), "true".to_string())
    } else if rty == "i8" || rty == "i32" {
        s.push_str(&format!(
            "  %{prefix}_acc = icmp ne {rty} %{prefix}_ret, 0\n"
        ));
        (format!("%{prefix}_acc"), "true".to_string())
    } else if let Some(fields) = struct_field_types(rty) {
        let mut bool_fields = Vec::new();
        for (fi, ft) in fields.iter().enumerate() {
            if ft == "i1" || ft == "i8" || ft == "i32" {
                s.push_str(&format!(
                    "  %{prefix}_f{fi} = extractvalue {rty} %{prefix}_ret, {fi}\n"
                ));
                if ft == "i1" {
                    bool_fields.push(format!("%{prefix}_f{fi}"));
                } else {
                    s.push_str(&format!(
                        "  %{prefix}_b{fi} = icmp ne {ft} %{prefix}_f{fi}, 0\n"
                    ));
                    bool_fields.push(format!("%{prefix}_b{fi}"));
                }
            }
        }
        let acc = bool_fields
            .first()
            .cloned()
            .unwrap_or_else(|| "true".to_string());
        let cont = bool_fields
            .get(1)
            .cloned()
            .unwrap_or_else(|| "true".to_string());
        (acc, cont)
    } else {
        return Err(format!(
            "unsupported curve intersection callback return type {rty:?} on {}",
            cb.llvm_symbol
        ));
    };
    let cpfx = cfg.comm_curve_prefix;
    let mt_rec = if let Some(kp) = cfg.comm_mt_kind_ptr {
        if lpfx.is_empty() {
            format!("  store i32 0, ptr {kp}, align 4\n")
        } else {
            format!(
                "  store i32 3, ptr {kp}, align 4\n\
                 \x20 store i32 {}, ptr %in_comm_mt_prim, align 4\n\
                 \x20 store i32 %in_geom, ptr %in_comm_mt_geom, align 4\n",
                c_args.2
            )
        }
    } else {
        String::new()
    };
    if cfg.override_world_or_inst {
        s.push_str(&format!(
            "  %{prefix}_stop_cb = xor i1 {continue_val}, true\n\
             \x20 br i1 {accept_val}, label %{lpfx}curve_confirm_{hid}, label %{lpfx}curve_reject_{hid}\n\n\
             {lpfx}curve_confirm_{hid}:\n\
             \x20 call void @__m2v.rq.generate(i32 {slot}, float {})\n\
             {mt_rec}\
             \x20 store i32 1, ptr {cpfx}is_curve, align 4\n\
             \x20 store float {}, ptr {cpfx}curve_u, align 4\n\
             \x20 store i32 {}, ptr {cpfx}curve_seg, align 4\n\
             \x20 br i1 %{prefix}_stop_cb, label %{lpfx}curve_sc_{hid}, label %{lpfx}curve_chk_{hid}\n\n\
             {lpfx}curve_chk_{hid}:\n\
             \x20 br i1 %accept_any, label %{}, label %{}\n\n\
             {lpfx}curve_reject_{hid}:\n\
             \x20 br i1 %{prefix}_stop_cb, label %{lpfx}curve_sc_{hid}, label %{}\n\n\
             {lpfx}curve_sc_{hid}:\n\
             \x20 store i32 1, ptr %in_stopped_cb, align 4\n\
             \x20 br label %{}\n\n",
            c_args.0, c_args.1, c_args.2, cfg.term_label, cfg.hdr_label, cfg.hdr_label, cfg.term_label
        ));
    } else {
        s.push_str(&format!(
            "  %{prefix}_stop_cb = xor i1 {continue_val}, true\n\
             \x20 %{prefix}_stop = or i1 %accept_any, %{prefix}_stop_cb\n\
             \x20 br i1 {accept_val}, label %{lpfx}curve_confirm_{hid}, label %{lpfx}curve_reject_{hid}\n\n\
             {lpfx}curve_confirm_{hid}:\n\
             \x20 call void @__m2v.rq.generate(i32 {slot}, float {})\n\
             {mt_rec}\
             \x20 store i32 1, ptr {cpfx}is_curve, align 4\n\
             \x20 store float {}, ptr {cpfx}curve_u, align 4\n\
             \x20 store i32 {}, ptr {cpfx}curve_seg, align 4\n\
             \x20 br i1 %{prefix}_stop, label %{}, label %{}\n\n\
             {lpfx}curve_reject_{hid}:\n\
             \x20 br i1 %{prefix}_stop_cb, label %{}, label %{}\n\n",
            c_args.0, c_args.1, c_args.2, cfg.term_label, cfg.hdr_label, cfg.term_label, cfg.hdr_label
        ));
    }
    Ok(())
}

fn emit_aabb_callback_case(
    s: &mut String,
    cfg: &CbEmitCfg<'_>,
    cb: &LinkedRayCallback,
    has_instancing: bool,
    idx: &ParsedParamIndices,
    p: &PendingCall,
    ift_abi_v2: bool,
    prim_data_enabled: bool,
    table_param: &str,
    has_curves: bool,
) -> Result<(), String> {
    let slot = cfg.slot;
    let lpfx = cfg.prefix;
    let hid = cb.handle_id;
    let prefix = format!("{lpfx}ac{hid}");
    s.push_str(&format!("{lpfx}aabb_case_{hid}:\n"));
    let args = emit_callback_args(
        s,
        cfg,
        &prefix,
        cb,
        false,
        has_instancing,
        idx,
        p,
        ift_abi_v2,
        prim_data_enabled,
        table_param,
        None,
    );
    let rty = cb.return_type.trim();
    s.push_str(&format!(
        "  %{prefix}_ret = call {rty} {}({})\n\
         \x20 %{prefix}_tmin = call float @__m2v.rq.get_tmin(i32 {slot})\n\
         \x20 %{prefix}_cur_t = call float @__m2v.rq.get_t(i32 {slot}, i32 1)\n",
        cb.llvm_symbol,
        args.join(", ")
    ));
    let (accept_val, dist_val, continue_val) = if rty == "i1" {
        (
            format!("%{prefix}_ret"),
            format!("%{prefix}_tmin"),
            "true".to_string(),
        )
    } else if let Some(fields) = struct_field_types(rty) {
        let mut bool_fields = Vec::new();
        let mut float_field = None;
        for (fi, ft) in fields.iter().enumerate() {
            if ft == "float" && float_field.is_none() {
                s.push_str(&format!(
                    "  %{prefix}_f{fi} = extractvalue {rty} %{prefix}_ret, {fi}\n"
                ));
                float_field = Some(format!("%{prefix}_f{fi}"));
            } else if ft == "i1" || ft == "i8" || ft == "i32" {
                s.push_str(&format!(
                    "  %{prefix}_f{fi} = extractvalue {rty} %{prefix}_ret, {fi}\n"
                ));
                if ft == "i1" {
                    bool_fields.push(format!("%{prefix}_f{fi}"));
                } else {
                    s.push_str(&format!(
                        "  %{prefix}_b{fi} = icmp ne {ft} %{prefix}_f{fi}, 0\n"
                    ));
                    bool_fields.push(format!("%{prefix}_b{fi}"));
                }
            }
        }
        let acc = bool_fields
            .first()
            .cloned()
            .unwrap_or_else(|| "false".to_string());
        let dist = float_field.unwrap_or_else(|| format!("%{prefix}_tmin"));
        let cont = bool_fields
            .get(1)
            .cloned()
            .unwrap_or_else(|| "true".to_string());
        (acc, dist, cont)
    } else {
        return Err(format!(
            "unsupported bounding-box intersection callback return type {rty:?} on {}",
            cb.llvm_symbol
        ));
    };

    let aabb_clr = if has_curves {
        format!("  store i32 0, ptr {}is_curve, align 4\n", cfg.comm_curve_prefix)
    } else {
        String::new()
    };
    let kclr = cfg
        .comm_mt_kind_ptr
        .map(|kp| format!("  store i32 0, ptr {kp}, align 4\n"))
        .unwrap_or_default();
    if cfg.override_world_or_inst {
        s.push_str(&format!(
            "  %{prefix}_ge_min = fcmp oge float {dist_val}, %{prefix}_tmin\n\
             \x20 %{prefix}_le_cur = fcmp ole float {dist_val}, %{prefix}_cur_t\n\
             \x20 %{prefix}_in_range = and i1 %{prefix}_ge_min, %{prefix}_le_cur\n\
             \x20 %{prefix}_valid = and i1 {accept_val}, %{prefix}_in_range\n\
             \x20 %{prefix}_stop_cb = xor i1 {continue_val}, true\n\
             \x20 br i1 %{prefix}_valid, label %{lpfx}aabb_gen_{hid}, label %{lpfx}aabb_miss_{hid}\n\n\
             {lpfx}aabb_gen_{hid}:\n\
             \x20 call void @__m2v.rq.generate(i32 {slot}, float {dist_val})\n\
             {kclr}\
             {aabb_clr}\
             \x20 br i1 %{prefix}_stop_cb, label %{lpfx}aabb_sc_{hid}, label %{lpfx}aabb_chk_{hid}\n\n\
             {lpfx}aabb_chk_{hid}:\n\
             \x20 br i1 %accept_any, label %{}, label %{}\n\n\
             {lpfx}aabb_miss_{hid}:\n\
             \x20 br i1 %{prefix}_stop_cb, label %{lpfx}aabb_sc_{hid}, label %{}\n\n\
             {lpfx}aabb_sc_{hid}:\n\
             \x20 store i32 1, ptr %in_stopped_cb, align 4\n\
             \x20 br label %{}\n\n",
            cfg.term_label, cfg.hdr_label, cfg.hdr_label, cfg.term_label
        ));
    } else {
        s.push_str(&format!(
            "  %{prefix}_ge_min = fcmp oge float {dist_val}, %{prefix}_tmin\n\
             \x20 %{prefix}_le_cur = fcmp ole float {dist_val}, %{prefix}_cur_t\n\
             \x20 %{prefix}_in_range = and i1 %{prefix}_ge_min, %{prefix}_le_cur\n\
             \x20 %{prefix}_valid = and i1 {accept_val}, %{prefix}_in_range\n\
             \x20 %{prefix}_stop_cb = xor i1 {continue_val}, true\n\
             \x20 %{prefix}_stop = or i1 %accept_any, %{prefix}_stop_cb\n\
             \x20 br i1 %{prefix}_valid, label %{lpfx}aabb_gen_{hid}, label %{lpfx}aabb_miss_{hid}\n\n\
             {lpfx}aabb_gen_{hid}:\n\
             \x20 call void @__m2v.rq.generate(i32 {slot}, float {dist_val})\n\
             {kclr}\
             {aabb_clr}\
             \x20 br i1 %{prefix}_stop, label %{}, label %{}\n\n\
             {lpfx}aabb_miss_{hid}:\n\
             \x20 br i1 %{prefix}_stop_cb, label %{}, label %{}\n\n",
            cfg.term_label, cfg.hdr_label, cfg.term_label, cfg.hdr_label
        ));
    }
    Ok(())
}

#[cfg(test)]
mod motion_tests {
    use super::lower_air_ray_queries_with_rt_options;

    #[test]
    fn lowers_primitive_and_instance_motion_with_dual_slots_and_outer_flag_mask() {
        let ll = r#"
define void @k(ptr addrspace(1) %tlas, ptr addrspace(1) %out) {
entry:
  %n = call ptr addrspace(1) @air.get_null_intersection_function_table()
  %r = call { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data.primitive_motion.instance_motion(<3 x float> zeroinitializer, <3 x float> <float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, float 0.000000e+00, float 1.000000e+02, ptr addrspace(1) readonly %tlas, i32 -1, float 5.000000e-01, ptr addrspace(1) readonly %n, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  ret void
}
declare ptr addrspace(1) @air.get_null_intersection_function_table()
declare { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 } @air.intersect.instancing.triangle_data.primitive_motion.instance_motion(<3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, float, ptr addrspace(1), ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)
!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 0, !"air.read"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, !"air.read_write"}
"#;
        let out = lower_air_ray_queries_with_rt_options(ll, &[], true, true, false, true)
            .expect("lower motion")
            .expect("changed");
        assert!(out.contains("@__m2v.rq.query.motion_check_tlas_slot("));
        assert!(out.contains("%outer_ray_flags = select i1 %is_mtlas_hdr, i32 0, i32 %ray_flags"));
        assert!(out.contains("call void @__m2v.rq.init.bda(i32 1,"));
        assert!(out.contains("@__m2v.rq.query.motion_tri_intersect("));
        assert!(out.contains("@__m2v.rq.query.motion_tlas_xform_ray_compact("));
        assert!(!out.contains("%o2wc0 = insertelement"));
    }

    #[test]
    fn lowers_intersection_query_motion_helpers() {
        let ll = r#"
define void @kq(ptr addrspace(1) %blas) {
entry:
  %q = call ptr @air.allocate_intersection_query.triangle_data.primitive_motion()
  call void @air.reset_intersection_query.triangle_data.primitive_motion(ptr %q, <3 x float> zeroinitializer, <3 x float> <float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>, float 0.000000e+00, float 1.000000e+02, ptr addrspace(1) %blas, float 2.500000e-01, i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 -1, i32 -1, i32 0, i1 false)
  %m = call i1 @air.next_intersection_query.triangle_data.primitive_motion(ptr %q)
  call void @air.commit_triangle_intersection_intersection_query.triangle_data.primitive_motion(ptr %q)
  %cm = call i32 @air.get_committed_intersection_type_intersection_query.triangle_data.primitive_motion(ptr %q)
  call void @air.deallocate_intersection_query.triangle_data.primitive_motion(ptr %q)
  ret void
}
declare ptr @air.allocate_intersection_query.triangle_data.primitive_motion()
declare void @air.reset_intersection_query.triangle_data.primitive_motion(ptr, <3 x float>, <3 x float>, float, float, ptr addrspace(1), float, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1)
declare i1 @air.next_intersection_query.triangle_data.primitive_motion(ptr)
declare void @air.commit_triangle_intersection_intersection_query.triangle_data.primitive_motion(ptr)
declare i32 @air.get_committed_intersection_type_intersection_query.triangle_data.primitive_motion(ptr)
declare void @air.deallocate_intersection_query.triangle_data.primitive_motion(ptr)
!air.kernel = !{!0}
!0 = !{ptr @kq, !1, !2}
!1 = !{}
!2 = !{!3}
!3 = !{i32 0, !"air.primitive_acceleration_structure", !"air.location_index", i32 0, !"air.read"}
"#;
        let out = lower_air_ray_queries_with_rt_options(ll, &[], true, true, false, true)
            .expect("lower iq motion")
            .expect("changed");
        assert!(out.contains("@__m2v.rq.query.iq_next_motion.0("));
        assert!(out.contains("@__m2v.rq.query.iq_commit_mot_tri.0("));
        assert!(out.contains("@__m2v.rq.query.motion_check_blas_hdr("));
    }
}
