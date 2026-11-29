//! Static specialization of authored Metal function tables.
//!
//! Logical SPIR-V has no portable runtime function-pointer call. A caller that knows the exact
//! Metal table population can nevertheless preserve the program by resolving each table lookup to
//! a directly linked AIR function before native parsing. The linkage contract is structural: entry
//! parameter index, table slot, exact LLVM symbol, and sanitized dependency module.

use crate::reflect::{static_sampler_metadata_globals, STATIC_SAMPLER_METADATA};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LinkedFunctionLinkage {
    /// Direct `.MTL_VISIBLE_FN_REF` dependencies named by AIR's
    /// `!air.visible_function_references` metadata.
    pub visible_references: Vec<LinkedFunctionReference>,
    pub visible_tables: Vec<LinkedFunctionTable>,
    pub intersection_tables: Vec<IntersectionFunctionTable>,
    /// Preloaded dynamic-library AIR modules (`MTLDynamicLibrary` / `preloadedLibraries`)
    /// exporting one or more external symbols resolved across compute, vertex, and fragment stages.
    pub dynamic_libraries: Vec<DynamicLibraryModule>,
    /// Pipeline-level `[[visible]]` functions linked for runtime `MTLVisibleFunctionTable`
    /// switch-table dispatch. Assigned deterministic 1-based handle IDs (`1..=N`, `0` = null).
    pub runtime_visible_functions: Vec<LinkedFunctionReference>,
    /// Explicitly enable runtime `MTLVisibleFunctionTable` buffer lowering even when
    /// `runtime_visible_functions` is empty (e.g., all-null table size/nullness queries).
    pub runtime_visible_tables: bool,
    /// Pipeline-level `[[intersection(...)]]` functions (custom bounding-box and triangle any-hit)
    /// linked for runtime `MTLIntersectionFunctionTable` switch dispatch inside `OpRayQueryProceedKHR`.
    /// Assigned deterministic 1-based handle IDs (`1..=N`, `0` = null/default).
    pub runtime_intersection_functions: Vec<LinkedIntersectionFunction>,
    /// Explicitly enable runtime `MTLIntersectionFunctionTable` buffer lowering even when
    /// `runtime_intersection_functions` is empty (safe handle-0/OOB fallback).
    pub runtime_intersection_tables: bool,
    /// Enable IFT backing buffer ABI v2 (66-word header carrying `attached_bda[31]` for
    /// `[[buffer(N)]]` / nested VFT access inside `[[intersection]]` callbacks).
    pub runtime_intersection_abi_v2: bool,
    /// Enable GPU lookup of per-primitive `primitiveDataBuffer` pointers via set-0 binding 676
    /// (`GARNETX_CAP_RT_PRIMITIVE_DATA`).
    pub runtime_rt_primitive_data: bool,
    pub runtime_rt_curves: bool,
    pub runtime_rt_motion: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IntersectionFunctionKind {
    BoundingBox,
    TriangleAnyHit,
    Curve,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkedIntersectionFunction {
    pub symbol: String,
    pub kind: IntersectionFunctionKind,
    pub module_ll: String,
}

/// Deterministic metadata describing runtime `MTLIntersectionFunctionTable` lowering for a
/// translated stage so the Metal runtime can bind table buffers and populate handle IDs.
///
/// Shares the exact same GPU buffer ABI as `RuntimeVisibleFunctionTableInfo` (`uint32_t[]`,
/// read-only `StorageBuffer` at the table's Metal buffer index):
/// - `word[0]`: `slot_count` (`0` for an empty/null table; at least 4 bytes must be bound)
/// - `word[1 + slot]`: 1-based `handle_id` (`0` = null/unbound slot -> safe confirm for triangles,
///   safe miss for bounding boxes)
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuntimeIntersectionFunctionTableInfo {
    pub abi_version: u32,
    pub header_words: u32,
    pub tables: Vec<RuntimeIntersectionFunctionTableBinding>,
    pub handles: Vec<RuntimeIntersectionFunctionHandle>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuntimeIntersectionFunctionTableBinding {
    pub param_index: u32,
    pub metal_index: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuntimeIntersectionFunctionHandle {
    pub handle_id: u32,
    pub symbol: String,
    pub kind: IntersectionFunctionKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamicLibraryModule {
    /// Diagnostic library name (e.g., install name or index label).
    pub name: String,
    /// Sanitized AIR LLVM module defining exported functions and any private helpers.
    pub module_ll: String,
}

/// Deterministic metadata describing runtime `MTLVisibleFunctionTable` lowering for a translated
/// stage so the Metal runtime can bind table buffers and populate handle IDs.
///
/// GPU buffer layout (`uint32_t[]`, read-only `StorageBuffer` at the table's Metal buffer index):
/// - `word[0]`: `slot_count` (`0` for an empty/null table; at least 4 bytes must be bound)
/// - `word[1 + slot]`: 1-based `handle_id` (`0` = null/unbound slot -> safe zero/no-op default)
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuntimeVisibleFunctionTableInfo {
    pub abi_version: u32,
    pub header_words: u32,
    pub tables: Vec<RuntimeVisibleFunctionTableBinding>,
    pub handles: Vec<RuntimeVisibleFunctionHandle>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuntimeVisibleFunctionTableBinding {
    pub param_index: u32,
    pub metal_index: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuntimeVisibleFunctionHandle {
    pub handle_id: u32,
    pub symbol: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkedFunctionReference {
    /// Logical Metal function name recorded in the AIR reference metadata.
    pub symbol: String,
    /// Sanitized AIR LLVM module that defines `symbol` and its dependencies.
    pub module_ll: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkedFunctionTable {
    /// Zero-based LLVM parameter index of the AIR function-table argument.
    pub parameter_index: u32,
    /// Total authored capacity, including null slots.
    pub size: u32,
    pub entries: Vec<LinkedFunction>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkedFunction {
    pub index: u32,
    pub symbol: String,
    /// Sanitized AIR LLVM module that defines `symbol` and its dependencies.
    pub module_ll: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntersectionFunctionTable {
    pub source: IntersectionFunctionTableSource,
    pub size: u32,
    pub entries: Vec<IntersectionFunctionEntry>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntersectionFunctionTableSource {
    Parameter {
        parameter_index: u32,
    },
    ArgumentBuffer {
        buffer_parameter_index: u32,
        field_ordinal: u32,
        field_offset: u32,
    },
}

impl IntersectionFunctionTableSource {
    fn parameter_index(self) -> u32 {
        match self {
            Self::Parameter { parameter_index } => parameter_index,
            Self::ArgumentBuffer {
                buffer_parameter_index,
                ..
            } => buffer_parameter_index,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntersectionFunctionEntry {
    Linked(LinkedFunction),
    OpaqueTriangle {
        index: u32,
        signature: Vec<IntersectionFunctionSignature>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum IntersectionFunctionSignature {
    Instancing,
    TriangleData,
    WorldSpaceData,
    InstanceMotion,
    PrimitiveMotion,
    ExtendedLimits,
    MaxLevels,
    IntersectionFunctionBuffer,
    UserData,
}

#[derive(Clone)]
struct PointerTrace<'a> {
    table: &'a LinkedFunctionTable,
    index: String,
}

#[derive(Default)]
struct LinkedFlow<'a> {
    table_parameters: HashMap<(String, usize), &'a LinkedFunctionTable>,
    pointer_parameters: HashMap<(String, usize), &'a LinkedFunctionTable>,
}

#[derive(Clone, Debug)]
struct FunctionSignature {
    parameters: Vec<String>,
}

impl LinkedFunctionLinkage {
    pub fn is_empty(&self) -> bool {
        self.visible_references.is_empty()
            && self.visible_tables.is_empty()
            && self.intersection_tables.is_empty()
            && self.dynamic_libraries.is_empty()
            && self.runtime_visible_functions.is_empty()
            && !self.runtime_visible_tables
            && self.runtime_intersection_functions.is_empty()
            && !self.runtime_intersection_tables
    }
}

/// Replace callback-bearing AIR ray queries with the corresponding callback-free ABI only when
/// the authored table is completely populated by Metal's opaque-triangle sentinel and every slot
/// declares the exact signature required by the query family. Linked callbacks and null slots are
/// deliberately left untouched.
pub fn specialize_opaque_triangle_intersection_tables(
    entry_ll: &str,
    entry_name: &str,
    linkage: &LinkedFunctionLinkage,
) -> Result<String, String> {
    if linkage.intersection_tables.is_empty() {
        return Ok(entry_ll.to_string());
    }
    let signatures = function_signatures(entry_ll)?;
    let entry_global = llvm_global(entry_name)?;
    let entry_signature = signatures.get(&entry_global).ok_or_else(|| {
        format!("intersection-table entry function {entry_name:?} is not defined")
    })?;
    let mut flow = HashMap::<(String, usize), &IntersectionFunctionTable>::new();
    let mut embedded_roots = HashMap::<String, Vec<&IntersectionFunctionTable>>::new();
    for table in &linkage.intersection_tables {
        let parameter_index = table.source.parameter_index();
        if table.size == 0 {
            return Err(format!(
                "intersection function-table parameter {} has zero size",
                parameter_index
            ));
        }
        entry_signature
            .parameters
            .get(parameter_index as usize)
            .ok_or_else(|| {
                format!(
                    "intersection function-table parameter {} exceeds entry {:?} arity {}",
                    parameter_index,
                    entry_name,
                    entry_signature.parameters.len()
                )
            })?;
        match table.source {
            IntersectionFunctionTableSource::Parameter { parameter_index } => {
                if flow
                    .insert((entry_global.clone(), parameter_index as usize), table)
                    .is_some()
                {
                    return Err(format!(
                        "duplicate intersection function-table parameter {parameter_index}"
                    ));
                }
            }
            IntersectionFunctionTableSource::ArgumentBuffer { .. } => {
                embedded_roots
                    .entry(entry_signature.parameters[parameter_index as usize].clone())
                    .or_default()
                    .push(table);
            }
        }
    }
    propagate_intersection_table_flow(
        entry_ll,
        &entry_global,
        &signatures,
        &embedded_roots,
        &mut flow,
    )?;

    let mut output = String::with_capacity(entry_ll.len());
    let mut current = None::<String>;
    let mut tables = HashMap::<String, &IntersectionFunctionTable>::new();
    let mut embedded_pointers = HashMap::<String, &IntersectionFunctionTable>::new();
    for line in entry_ll.lines() {
        let trimmed = line.trim_start();
        if let Some(global) = definition_global(trimmed) {
            current = Some(global.clone());
            tables.clear();
            embedded_pointers.clear();
            let signature = signatures
                .get(&global)
                .ok_or_else(|| format!("missing parsed signature for {global}"))?;
            for (ordinal, parameter) in signature.parameters.iter().enumerate() {
                if let Some(table) = flow.get(&(global.clone(), ordinal)) {
                    tables.insert(parameter.clone(), *table);
                }
            }
            output.push_str(line);
            output.push('\n');
            continue;
        }
        if trimmed == "}" {
            current = None;
            tables.clear();
            embedded_pointers.clear();
            output.push_str(line);
            output.push('\n');
            continue;
        }
        if current.is_some() {
            if current.as_deref() == Some(entry_global.as_str()) {
                trace_embedded_intersection_table(
                    trimmed,
                    &embedded_roots,
                    &mut embedded_pointers,
                    &mut tables,
                );
            }
            if let Some((result, instruction)) = trimmed.split_once(" = ") {
                if instruction.starts_with("bitcast ") || instruction.starts_with("addrspacecast ")
                {
                    if let Some(source) = cast_source_value(instruction) {
                        if let Some(table) = tables.get(source) {
                            tables.insert(result.trim().to_string(), *table);
                        }
                    }
                }
            }
            if let Some((callee, open, close, arguments)) = named_call(trimmed) {
                let symbol = callee.trim_start_matches('@').trim_matches('"');
                if symbol.starts_with("air.set_buffer_intersection_function_table.") {
                    if arguments.len() != 3 {
                        return Err(format!(
                            "AIR intersection function-table setter {symbol} has {} operands, expected 3",
                            arguments.len()
                        ));
                    }
                    // Logical SPIR-V has no mutable function-table object. The authored linkage is
                    // the exact table population presented to the translated shader, so a setter
                    // targeting that proven table has already been applied by construction. Do not
                    // consume an untraced destination: without authored contents, dropping the call
                    // would silently erase dynamic table semantics.
                    if tables.contains_key(value_operand(arguments[0])) {
                        continue;
                    }
                }
                if let Some(family) = crate::meta::AirIntersectionFamily::parse(symbol)? {
                    if family.intersection_function_buffer {
                        let table_ordinal = family.intersection_table_argument_index();
                        if let Some(table) = arguments
                            .get(table_ordinal)
                            .and_then(|argument| tables.get(value_operand(argument)))
                        {
                            if opaque_table_matches_family(table, &family) {
                                let removed_arguments = family
                                    .opaque_triangle_removed_argument_indices()
                                    .expect("callback family has callback operands");
                                let expected_arguments = family.argument_count();
                                if arguments.len() != expected_arguments {
                                    return Err(format!(
                                        "AIR intersection call {symbol} has {} operands, expected {expected_arguments}",
                                        arguments.len(),
                                    ));
                                }
                                let kept = arguments
                                    .iter()
                                    .enumerate()
                                    .filter(|(ordinal, _)| !removed_arguments.contains(ordinal))
                                    .map(|(_, argument)| *argument)
                                    .collect::<Vec<_>>();
                                let callback_free = symbol
                                    .split('.')
                                    .filter(|token| {
                                        !matches!(
                                            *token,
                                            "intersection_function_buffer" | "user_data"
                                        )
                                    })
                                    .collect::<Vec<_>>()
                                    .join(".");
                                let leading = line.len() - trimmed.len();
                                output.push_str(&line[..leading]);
                                output.push_str(&trimmed[..open - callee.len()]);
                                output.push('@');
                                output.push_str(&callback_free);
                                output.push('(');
                                output.push_str(&kept.join(", "));
                                output.push_str(&trimmed[close..]);
                                output.push('\n');
                                continue;
                            }
                        }
                    }
                }
            }
        }
        output.push_str(line);
        output.push('\n');
    }
    Ok(output)
}

fn opaque_table_matches_family(
    table: &IntersectionFunctionTable,
    family: &crate::meta::AirIntersectionFamily,
) -> bool {
    if table.entries.len() != table.size as usize {
        return false;
    }
    let expected = opaque_triangle_signature(family);
    let Some(expected) = expected else {
        return false;
    };
    table.entries.iter().enumerate().all(|(index, entry)| {
        let IntersectionFunctionEntry::OpaqueTriangle {
            index: entry_index,
            signature,
        } = entry
        else {
            return false;
        };
        let mut signature = signature.clone();
        signature.sort_unstable();
        *entry_index == index as u32 && signature == expected
    })
}

/// Exact sorted Metal signature flags for an authored opaque-triangle slot serving this AIR
/// callback family. `None` means the family does not consume an intersection-function table.
pub fn opaque_triangle_signature(
    family: &crate::meta::AirIntersectionFamily,
) -> Option<Vec<IntersectionFunctionSignature>> {
    if !family.intersection_function_buffer {
        return None;
    }
    let mut expected = Vec::new();
    use crate::meta::AirIntersectionInstancing;
    if family.instancing != AirIntersectionInstancing::None {
        expected.push(IntersectionFunctionSignature::Instancing);
    }
    if family.triangle_data {
        expected.push(IntersectionFunctionSignature::TriangleData);
    }
    if family.world_space_data {
        expected.push(IntersectionFunctionSignature::WorldSpaceData);
    }
    if family.instance_motion {
        expected.push(IntersectionFunctionSignature::InstanceMotion);
    }
    if family.primitive_motion {
        expected.push(IntersectionFunctionSignature::PrimitiveMotion);
    }
    if family.extended_limits {
        expected.push(IntersectionFunctionSignature::ExtendedLimits);
    }
    if family.instancing == AirIntersectionInstancing::MultiLevel {
        expected.push(IntersectionFunctionSignature::MaxLevels);
    }
    expected.push(IntersectionFunctionSignature::IntersectionFunctionBuffer);
    if family.user_data {
        expected.push(IntersectionFunctionSignature::UserData);
    }
    expected.sort_unstable();
    Some(expected)
}

fn trace_embedded_intersection_table<'a>(
    line: &str,
    roots: &HashMap<String, Vec<&'a IntersectionFunctionTable>>,
    pointers: &mut HashMap<String, &'a IntersectionFunctionTable>,
    tables: &mut HashMap<String, &'a IntersectionFunctionTable>,
) {
    let Some((result, instruction)) = line.split_once(" = ") else {
        return;
    };
    let result = result.trim();
    if instruction.starts_with("getelementptr ")
        || instruction.starts_with("getelementptr inbounds ")
    {
        let operands = split_top_level(instruction, ',');
        let Some(base) = operands.get(1).map(|operand| value_operand(operand)) else {
            return;
        };
        let Some(field_ordinal) = operands.last().and_then(|operand| integer_operand(operand))
        else {
            return;
        };
        if let Some(table) = roots.get(base).and_then(|tables| {
            tables.iter().copied().find(|table| {
                matches!(
                    table.source,
                    IntersectionFunctionTableSource::ArgumentBuffer {
                        field_ordinal: authored,
                        ..
                    } if authored == field_ordinal
                )
            })
        }) {
            pointers.insert(result.to_string(), table);
        }
        return;
    }
    if instruction.starts_with("load ") {
        let operands = split_top_level(instruction, ',');
        if let Some(pointer) = operands.get(1).map(|operand| value_operand(operand)) {
            if let Some(table) = pointers.get(pointer) {
                tables.insert(result.to_string(), *table);
            }
        }
    }
}

fn propagate_intersection_table_flow<'a>(
    ll: &str,
    entry_global: &str,
    signatures: &HashMap<String, FunctionSignature>,
    embedded_roots: &HashMap<String, Vec<&'a IntersectionFunctionTable>>,
    flow: &mut HashMap<(String, usize), &'a IntersectionFunctionTable>,
) -> Result<(), String> {
    loop {
        let mut changed = false;
        let mut current = None::<String>;
        let mut tables = HashMap::<String, &'a IntersectionFunctionTable>::new();
        let mut embedded_pointers = HashMap::<String, &'a IntersectionFunctionTable>::new();
        for line in ll.lines() {
            let trimmed = line.trim_start();
            if let Some(global) = definition_global(trimmed) {
                current = Some(global.clone());
                tables.clear();
                embedded_pointers.clear();
                let signature = signatures
                    .get(&global)
                    .ok_or_else(|| format!("missing parsed signature for {global}"))?;
                for (ordinal, parameter) in signature.parameters.iter().enumerate() {
                    if let Some(table) = flow.get(&(global.clone(), ordinal)) {
                        tables.insert(parameter.clone(), *table);
                    }
                }
                continue;
            }
            if trimmed == "}" {
                current = None;
                continue;
            }
            if current.is_none() {
                continue;
            }
            if current.as_deref() == Some(entry_global) {
                trace_embedded_intersection_table(
                    trimmed,
                    embedded_roots,
                    &mut embedded_pointers,
                    &mut tables,
                );
            }
            if let Some((result, instruction)) = trimmed.split_once(" = ") {
                if instruction.starts_with("bitcast ") || instruction.starts_with("addrspacecast ")
                {
                    if let Some(source) = cast_source_value(instruction) {
                        if let Some(table) = tables.get(source) {
                            tables.insert(result.trim().to_string(), *table);
                        }
                    }
                }
            }
            let Some((callee, _, _, arguments)) = named_call(trimmed) else {
                continue;
            };
            let Some(callee_signature) = signatures.get(callee) else {
                continue;
            };
            for (ordinal, argument) in arguments
                .iter()
                .take(callee_signature.parameters.len())
                .enumerate()
            {
                if let Some(table) = tables.get(value_operand(argument)) {
                    let key = (callee.to_string(), ordinal);
                    match flow.get(&key) {
                        Some(previous) if !std::ptr::eq(*previous, *table) => {
                            return Err(format!(
                                "function parameter {ordinal} of {callee} receives multiple intersection tables"
                            ));
                        }
                        Some(_) => {}
                        None => {
                            flow.insert(key, *table);
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            return Ok(());
        }
    }
}

/// Resolve AIR's direct Metal visible-function references to exact authored dependencies.
///
/// Metal records these as calls to module-local `.MTL_VISIBLE_FN_REF` stubs plus metadata mapping
/// each stub to its logical linked symbol. Logical SPIR-V cannot retain that dynamic linker
/// contract, so the authored dependency graph is closed here and every stub is rewritten to the
/// directly appended definition. Dependency modules may themselves contain visible references;
/// those are resolved recursively from the same exact authored set.
pub fn specialize_visible_function_references(
    entry_ll: &str,
    linkage: &LinkedFunctionLinkage,
) -> Result<String, String> {
    validate_linkage(linkage)?;
    let mut authored = HashMap::<String, &str>::new();
    for reference in &linkage.visible_references {
        authored.insert(reference.symbol.clone(), reference.module_ll.as_str());
    }
    let mut dynlib_conflicts = HashMap::<String, (String, String)>::new();
    let mut dynlib_owners = HashMap::<String, String>::new();
    for library in &linkage.dynamic_libraries {
        for symbol in exported_symbols(&library.module_ll)? {
            if let Some(&prev_ll) = authored.get(&symbol) {
                if prev_ll != library.module_ll {
                    if let Some(prev_name) = dynlib_owners.get(&symbol) {
                        dynlib_conflicts.insert(symbol, (prev_name.clone(), library.name.clone()));
                    }
                }
            } else {
                authored.insert(symbol.clone(), library.module_ll.as_str());
                dynlib_owners.insert(symbol, library.name.clone());
            }
        }
    }
    let mut used = HashSet::<String>::new();
    let mut appended_modules = HashSet::<&str>::new();
    let mut pending = Vec::<(String, &str)>::new();
    let mut output = rewrite_visible_reference_stubs(
        entry_ll,
        &authored,
        &dynlib_conflicts,
        &mut used,
        &mut pending,
    )?;

    while let Some((_symbol, module_ll)) = pending.pop() {
        if !appended_modules.insert(module_ll) {
            continue;
        }
        let rewritten = rewrite_visible_reference_stubs(
            module_ll,
            &authored,
            &dynlib_conflicts,
            &mut used,
            &mut pending,
        )?;
        append_dependency_module(&mut output, &rewritten)?;
    }
    let direct_functions = used
        .iter()
        .map(|s| llvm_global(s))
        .collect::<Result<HashSet<_>, _>>()?;
    if !direct_functions.is_empty() {
        output = strip_resolved_declarations(&output, &direct_functions);
    }
    Ok(crate::native::inline_direct_function_pointer_consumers(
        &output,
        &direct_functions,
    ))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AirVisibleFunctionReference {
    stub_global: String,
    symbol: String,
}

/// Return the logical callback symbols named by AIR's direct visible-function-reference metadata.
///
/// The order follows the metadata, with repeated mappings of the same stub reported once. This is
/// the structural key a linker needs to resolve retained dependency modules before translating to
/// Logical SPIR-V.
pub fn visible_function_reference_symbols(module: &str) -> Result<Vec<String>, String> {
    air_visible_function_references(module).map(|references| {
        references
            .into_iter()
            .map(|reference| reference.symbol)
            .collect()
    })
}

/// Enumerate all exported (non-`internal`, non-`private`, non-intrinsic) defined function symbols
/// in an AIR LLVM-IR module, in deterministic source order.
pub fn exported_symbols(module_ll: &str) -> Result<Vec<String>, String> {
    let mut symbols = Vec::new();
    let mut seen = HashSet::new();
    let mut signature = String::new();
    let mut collecting = false;
    for line in module_ll.lines() {
        let trimmed = line.trim_start();
        if !collecting && trimmed.starts_with("define ") {
            collecting = true;
            signature.clear();
        }
        if collecting {
            signature.push_str(trimmed);
            signature.push(' ');
            if trimmed.contains('{') {
                collecting = false;
                let global = definition_global(&signature).ok_or_else(|| {
                    format!("dynamic library function definition has no global: {signature}")
                })?;
                let symbol = decode_llvm_global(&global)?;
                let at = signature.find(&global).unwrap_or(0);
                let prefix_tokens: Vec<&str> = signature[..at].split_whitespace().collect();
                let is_private = prefix_tokens
                    .iter()
                    .any(|tok| matches!(*tok, "internal" | "private"));
                if !seen.insert(symbol.clone()) {
                    return Err(format!(
                        "dynamic library module contains duplicate function definition {symbol:?}"
                    ));
                }
                if !is_private && !is_compiler_intrinsic_symbol(&symbol) {
                    symbols.push(symbol);
                }
            }
        }
    }
    if collecting {
        return Err("dynamic library module has an unterminated function definition header".into());
    }
    Ok(symbols)
}

/// Enumerate external non-intrinsic function symbols declared and referenced in `module_ll`.
pub fn external_symbol_references(module_ll: &str) -> Result<Vec<String>, String> {
    let defined: HashSet<String> = function_signatures(module_ll)?
        .into_keys()
        .collect();
    let mut body_text = String::new();
    let mut in_body = false;
    let mut declared = Vec::<(String, String)>::new();
    let mut seen_decl = HashSet::new();
    for line in module_ll.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("define ") {
            in_body = !trimmed.ends_with('}');
            continue;
        }
        if trimmed == "}" {
            in_body = false;
            continue;
        }
        if in_body {
            body_text.push_str(line);
            body_text.push('\n');
            continue;
        }
        if trimmed.starts_with("declare ") {
            if let Some((global, _)) = declaration_global(trimmed) {
                let symbol = decode_llvm_global(global)?;
                if !defined.contains(global)
                    && !is_compiler_intrinsic_symbol(&symbol)
                    && !symbol.ends_with(".MTL_VISIBLE_FN_REF")
                    && !symbol.ends_with(".MTL_CONTROL_POINT_FN")
                    && seen_decl.insert(symbol.clone())
                {
                    declared.push((global.to_string(), symbol));
                }
            }
        }
    }
    let mut referenced = Vec::new();
    for (global, symbol) in declared {
        if contains_llvm_value(&body_text, &global) {
            referenced.push(symbol);
        }
    }
    Ok(referenced)
}

/// Resolve direct external symbol declarations (`MTLDynamicLibrary` / `preloadedLibraries` /
/// `binaryFunctions`) across compute, vertex, and fragment stages, validating every declaration
/// signature against its provider definition and transitively linking library dependencies.
pub fn link_dynamic_libraries(
    entry_ll: &str,
    linkage: &LinkedFunctionLinkage,
) -> Result<String, String> {
    let initial_refs = external_symbol_references(entry_ll)?;
    if initial_refs.is_empty() {
        return Ok(entry_ll.to_string());
    }
    validate_linkage(linkage)?;

    // Map exported symbol -> (provider_name, module_ll). Track conflicting definitions across libraries.
    let mut providers = HashMap::<String, (&str, &str)>::new();
    let mut conflicts = HashMap::<String, (String, String)>::new();
    for reference in &linkage.visible_references {
        providers.insert(
            reference.symbol.clone(),
            ("linked_function", reference.module_ll.as_str()),
        );
    }
    for library in &linkage.dynamic_libraries {
        for symbol in exported_symbols(&library.module_ll)? {
            if let Some(&(prev_name, prev_ll)) = providers.get(&symbol) {
                if prev_ll != library.module_ll {
                    conflicts.insert(symbol, (prev_name.to_string(), library.name.clone()));
                }
            } else {
                providers.insert(symbol, (library.name.as_str(), library.module_ll.as_str()));
            }
        }
    }

    let mut output = entry_ll.to_string();
    let mut defined_symbols: HashSet<String> = function_signatures(&output)?
        .into_keys()
        .map(|g| decode_llvm_global(&g))
        .collect::<Result<HashSet<_>, _>>()?;
    let mut appended_modules = HashSet::<&str>::new();
    let mut resolved_globals = HashSet::<String>::new();
    let mut pending_symbols: Vec<(String, Option<(crate::native::ir::LlType, Vec<crate::native::ir::LlType>)>)> = {
        let decl_sigs = parse_declaration_signatures(entry_ll)?;
        initial_refs
            .into_iter()
            .map(|sym| {
                let sig = decl_sigs.get(&sym).cloned();
                (sym, sig)
            })
            .collect()
    };

    while let Some((symbol, expected_sig)) = pending_symbols.pop() {
        if let Some((first, second)) = conflicts.get(&symbol) {
            return Err(format!(
                "dynamic library symbol {symbol:?} is exported by multiple libraries ({first:?} and {second:?})"
            ));
        }
        if defined_symbols.contains(&symbol) {
            if let Some((exp_ret, exp_params)) = expected_sig {
                let (act_ret, act_params) = parse_definition_signature(&output, &symbol)?;
                if exp_ret != act_ret || exp_params != act_params {
                    return Err(format_signature_mismatch(
                        &symbol,
                        &exp_ret,
                        &exp_params,
                        &act_ret,
                        &act_params,
                    ));
                }
            }
            resolved_globals.insert(llvm_global(&symbol)?);
            continue;
        }
        let Some(&(_provider_name, provider_ll)) = providers.get(&symbol) else {
            return Err(format!(
                "unresolved external dynamic library symbol {symbol:?}"
            ));
        };
        let (act_ret, act_params) = parse_definition_signature(provider_ll, &symbol)?;
        if let Some((exp_ret, exp_params)) = expected_sig {
            if exp_ret != act_ret || exp_params != act_params {
                return Err(format_signature_mismatch(
                    &symbol,
                    &exp_ret,
                    &exp_params,
                    &act_ret,
                    &act_params,
                ));
            }
        }
        resolved_globals.insert(llvm_global(&symbol)?);
        if appended_modules.insert(provider_ll) {
            // Resolve any `.MTL_VISIBLE_FN_REF` references inside the dynamic library first.
            let lib_ll = if provider_ll.contains(".MTL_VISIBLE_FN_REF")
                || provider_ll.contains("!air.visible_function_references")
            {
                specialize_visible_function_references(provider_ll, linkage)?
            } else {
                provider_ll.to_string()
            };
            let lib_ext = external_symbol_references(&lib_ll)?;
            let lib_decls = parse_declaration_signatures(&lib_ll)?;
            for dep_sym in lib_ext {
                let sig = lib_decls.get(&dep_sym).cloned();
                pending_symbols.push((dep_sym, sig));
            }
            for exported in exported_symbols(&lib_ll)? {
                defined_symbols.insert(exported);
            }
            defined_symbols.insert(symbol);
            append_dependency_module(&mut output, &lib_ll)?;
        }
    }

    if !resolved_globals.is_empty() {
        output = strip_resolved_declarations(&output, &resolved_globals);
        output = crate::native::inline_direct_function_pointer_consumers(&output, &resolved_globals);
    }
    Ok(output)
}

fn is_compiler_intrinsic_symbol(symbol: &str) -> bool {
    symbol.starts_with("air.") || symbol.starts_with("llvm.") || symbol.starts_with("__m2v.rq.")
}

fn decode_llvm_global(global: &str) -> Result<String, String> {
    let raw = global
        .strip_prefix('@')
        .ok_or_else(|| format!("malformed LLVM global {global:?}"))?;
    if let Some(quoted) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        decode_llvm_string(quoted)
    } else {
        Ok(raw.to_string())
    }
}

fn declaration_global(line: &str) -> Option<(&str, usize)> {
    let trimmed = line.trim_start();
    if !trimmed.starts_with("declare ") {
        return None;
    }
    let at = trimmed.find('@')?;
    global_token(trimmed, at)
}

fn parse_declaration_signatures(
    module: &str,
) -> Result<HashMap<String, (crate::native::ir::LlType, Vec<crate::native::ir::LlType>)>, String> {
    let mut sigs = HashMap::new();
    for line in module.lines() {
        let trimmed = line.trim_start();
        if !trimmed.starts_with("declare ") {
            continue;
        }
        let Some((global, open)) = declaration_global(trimmed) else {
            continue;
        };
        let Some(close) = matching_paren(trimmed, open) else {
            continue;
        };
        let symbol = decode_llvm_global(global)?;
        if is_compiler_intrinsic_symbol(&symbol) {
            continue;
        }
        let at = trimmed.find(global).unwrap_or(0);
        let ret = crate::native::parse_llvm_return_type(&trimmed["declare".len()..at])?;
        let params_text = trimmed[open + 1..close].trim();
        let params = if params_text.is_empty() {
            Vec::new()
        } else {
            split_top_level(params_text, ',')
                .into_iter()
                .map(crate::native::parse_llvm_type_prefix)
                .collect::<Result<Vec<_>, _>>()?
        };
        sigs.insert(symbol, (ret, params));
    }
    Ok(sigs)
}

fn parse_definition_signature(
    module: &str,
    symbol: &str,
) -> Result<(crate::native::ir::LlType, Vec<crate::native::ir::LlType>), String> {
    let global = llvm_global(symbol)?;
    let mut signature = String::new();
    let mut collecting = false;
    for line in module.lines() {
        let trimmed = line.trim_start();
        if !collecting && trimmed.starts_with("define ") && trimmed.contains(&format!("{global}("))
        {
            collecting = true;
        }
        if collecting {
            signature.push_str(trimmed);
            signature.push(' ');
            if trimmed.contains('{') {
                break;
            }
        }
    }
    if signature.is_empty() {
        return Err(format!(
            "linked module does not define authored function {symbol:?}"
        ));
    }
    let at = signature
        .find(&global)
        .ok_or_else(|| format!("linked function {symbol:?} has no global"))?;
    let open = signature[at + global.len()..]
        .find('(')
        .map(|offset| offset + at + global.len())
        .ok_or_else(|| format!("linked function {symbol:?} has no parameters"))?;
    let close = matching_paren(&signature, open)
        .ok_or_else(|| format!("linked function {symbol:?} has unterminated parameters"))?;
    let ret = crate::native::parse_llvm_return_type(&signature[..at])?;
    let params = if signature[open + 1..close].trim().is_empty() {
        Vec::new()
    } else {
        split_top_level(&signature[open + 1..close], ',')
            .into_iter()
            .map(crate::native::parse_llvm_type_prefix)
            .collect::<Result<Vec<_>, _>>()?
    };
    Ok((ret, params))
}

fn visible_ref_params_compatible(
    exp_params: &[crate::native::ir::LlType],
    act_params: &[crate::native::ir::LlType],
) -> bool {
    if exp_params == act_params {
        return true;
    }
    if act_params.len() > exp_params.len() {
        return false;
    }
    // Apple RenderBox / [[stitchable]] visible-function references declare a fixed superset stub
    // (including unused pointer slots) while the linked privateFunction defines only the parameters
    // it uses; `native::emitter::body::calls::function_call_args_for_params` aligns them in order.
    let mut ei = 0usize;
    for act in act_params {
        let Some(off) = exp_params[ei..].iter().position(|exp| exp == act) else {
            return false;
        };
        if !exp_params[ei..ei + off]
            .iter()
            .all(|skipped| matches!(skipped, crate::native::ir::LlType::Ptr(_)))
        {
            return false;
        }
        ei += off + 1;
    }
    // The stub may also declare trailing arguments the definition does not take. A stitched
    // reduction's `write_fn` stub carries the reduction-element count after the value, while the
    // linked definition reads that count from its state argument. A parameter absent from the
    // definition cannot be read by it, and call-site alignment already drops unmatched leading
    // values, so the leftover tail is unused in the same way as the pointer slots above.
    true
}

fn format_signature_mismatch(
    symbol: &str,
    exp_ret: &crate::native::ir::LlType,
    exp_params: &[crate::native::ir::LlType],
    act_ret: &crate::native::ir::LlType,
    act_params: &[crate::native::ir::LlType],
) -> String {
    format!(
        "signature mismatch for linked symbol {symbol:?}: expected ({exp_params:?}) -> {exp_ret:?}, defined ({act_params:?}) -> {act_ret:?}"
    )
}

fn strip_resolved_declarations(module: &str, resolved_globals: &HashSet<String>) -> String {
    let mut out = String::with_capacity(module.len());
    for line in module.lines() {
        if let Some((global, _)) = declaration_global(line) {
            if resolved_globals.contains(global) {
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn rewrite_visible_reference_stubs<'a>(
    module: &str,
    authored: &HashMap<String, &'a str>,
    dynlib_conflicts: &HashMap<String, (String, String)>,
    used: &mut HashSet<String>,
    pending: &mut Vec<(String, &'a str)>,
) -> Result<String, String> {
    let references = air_visible_function_references(module)?;
    let decl_sigs = if references.is_empty() {
        HashMap::new()
    } else {
        parse_declaration_signatures(module)?
    };
    let mut replacements = Vec::new();
    for reference in references {
        if let Some((first, second)) = dynlib_conflicts.get(&reference.symbol) {
            return Err(format!(
                "dynamic library symbol {:?} is exported by multiple libraries ({first:?} and {second:?})",
                reference.symbol
            ));
        }
        let &provider_ll = authored.get(&reference.symbol).ok_or_else(|| {
            format!(
                "AIR visible function reference {:?} has no authored linked module",
                reference.symbol
            )
        })?;
        let stub_symbol = decode_llvm_global(&reference.stub_global)?;
        if let Some((exp_ret, exp_params)) = decl_sigs.get(&stub_symbol) {
            let (act_ret, act_params) = parse_definition_signature(provider_ll, &reference.symbol)?;
            if exp_ret != &act_ret || !visible_ref_params_compatible(exp_params, &act_params) {
                return Err(format_signature_mismatch(
                    &reference.symbol,
                    exp_ret,
                    exp_params,
                    &act_ret,
                    &act_params,
                ));
            }
        }
        used.insert(reference.symbol.clone());
        pending.push((reference.symbol.clone(), provider_ll));
        replacements.push((reference.stub_global, llvm_global(&reference.symbol)?));
    }
    let mut output = String::with_capacity(module.len());
    for line in module.lines() {
        if line
            .trim_start()
            .starts_with("!air.visible_function_references =")
        {
            continue;
        }
        let mut line = line.to_string();
        for (stub, target) in &replacements {
            line = line.replace(stub, target);
        }
        output.push_str(&line);
        output.push('\n');
    }
    Ok(output)
}

fn air_visible_function_references(
    module: &str,
) -> Result<Vec<AirVisibleFunctionReference>, String> {
    const MARKER: &str = "!\"air.visible_function_reference\", ptr ";
    let mut references = Vec::new();
    let mut stubs = HashMap::<String, String>::new();
    for line in module.lines() {
        let Some(marker) = line.find(MARKER) else {
            continue;
        };
        let body = &line[marker + MARKER.len()..];
        let at = body
            .find('@')
            .ok_or_else(|| format!("AIR visible-function reference has no stub global: {line}"))?;
        let stub_end = llvm_metadata_global_end(body, at).ok_or_else(|| {
            format!("AIR visible-function reference has malformed stub global: {line}")
        })?;
        let stub_global = body[at..stub_end].to_string();
        let rest = &body[stub_end..];
        let name_start = rest.find(", !\"").ok_or_else(|| {
            format!("AIR visible-function reference has no logical symbol: {line}")
        })? + 4;
        let (encoded, _) = llvm_quoted_string(&rest[name_start..]).ok_or_else(|| {
            format!("AIR visible-function reference has malformed logical symbol: {line}")
        })?;
        let symbol = decode_llvm_string(encoded)?;
        if let Some(previous) = stubs.insert(stub_global.clone(), symbol.clone()) {
            if previous != symbol {
                return Err(format!(
                    "AIR visible-function stub {stub_global} maps to both {previous:?} and {symbol:?}"
                ));
            }
            continue;
        }
        references.push(AirVisibleFunctionReference {
            stub_global,
            symbol,
        });
    }
    // Real Apple AIR (`metalfe` for `MTLLinkedFunctions.privateFunctions` / `[[visible]]`) can
    // emit `declare ... @<name>.MTL_VISIBLE_FN_REF(...) section "air.externally_defined"` without
    // a companion `!{!"air.visible_function_reference", ...}` node; map those stubs directly to
    // `<name>` when not already mapped by metadata.
    for line in module.lines() {
        let trimmed = line.trim_start();
        if !trimmed.starts_with("declare ") {
            continue;
        }
        let Some((global, _)) = declaration_global(trimmed) else {
            continue;
        };
        let decoded = decode_llvm_global(global)?;
        let Some(logical) = decoded.strip_suffix(".MTL_VISIBLE_FN_REF") else {
            continue;
        };
        if logical.is_empty() || stubs.contains_key(global) {
            continue;
        }
        stubs.insert(global.to_string(), logical.to_string());
        references.push(AirVisibleFunctionReference {
            stub_global: global.to_string(),
            symbol: logical.to_string(),
        });
    }
    Ok(references)
}

fn llvm_metadata_global_end(text: &str, at: usize) -> Option<usize> {
    if text.as_bytes().get(at) != Some(&b'@') {
        return None;
    }
    if text.as_bytes().get(at + 1) != Some(&b'\"') {
        return text[at..]
            .find(|character: char| character == ',' || character.is_ascii_whitespace())
            .map(|relative| at + relative);
    }
    let (_, consumed) = llvm_quoted_string(&text[at + 2..])?;
    Some(at + 2 + consumed)
}

/// Return the encoded body and bytes consumed including the terminating quote.
fn llvm_quoted_string(text: &str) -> Option<(&str, usize)> {
    let mut escaped = false;
    for (index, byte) in text.bytes().enumerate() {
        if byte == b'\"' && !escaped {
            return Some((&text[..index], index + 1));
        }
        escaped = byte == b'\\' && !escaped;
        if byte != b'\\' {
            escaped = false;
        }
    }
    None
}

fn decode_llvm_string(encoded: &str) -> Result<String, String> {
    let bytes = encoded.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] == b'\\' {
            let pair = bytes
                .get(index + 1..index + 3)
                .ok_or_else(|| format!("unterminated LLVM string escape in {encoded:?}"))?;
            let hex = std::str::from_utf8(pair)
                .ok()
                .and_then(|pair| u8::from_str_radix(pair, 16).ok())
                .ok_or_else(|| format!("invalid LLVM string escape in {encoded:?}"))?;
            decoded.push(hex);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(decoded).map_err(|_| format!("non-UTF-8 LLVM symbol in {encoded:?}"))
}

/// Trace entry visible-function-table parameters through direct calls to internal helpers.
///
/// This exposes the exact table-flow contract used by [`specialize_visible_function_tables`] so
/// validation and authoring tools can decide whether a helper-local lookup has an authored entry
/// root without maintaining a second LLVM call-flow parser. A helper parameter reached from two
/// distinct table roots is rejected just as it is during specialization.
pub fn trace_visible_function_table_parameters(
    entry_ll: &str,
    entry_name: &str,
    parameter_indices: &[u32],
) -> Result<HashMap<String, HashSet<String>>, String> {
    let tables = parameter_indices
        .iter()
        .map(|parameter_index| LinkedFunctionTable {
            parameter_index: *parameter_index,
            size: 1,
            entries: Vec::new(),
        })
        .collect::<Vec<_>>();
    let (signatures, flow) = visible_table_flow(entry_ll, entry_name, &tables)?;
    let mut values = HashMap::<String, HashSet<String>>::new();
    for ((function, ordinal), _) in flow.table_parameters {
        let parameter = signatures
            .get(&function)
            .and_then(|signature| signature.parameters.get(ordinal))
            .ok_or_else(|| format!("missing parameter {ordinal} of {function}"))?;
        values
            .entry(function)
            .or_default()
            .insert(parameter.clone());
    }
    Ok(values)
}

fn visible_table_flow<'a>(
    entry_ll: &str,
    entry_name: &str,
    tables: &'a [LinkedFunctionTable],
) -> Result<(HashMap<String, FunctionSignature>, LinkedFlow<'a>), String> {
    let signatures = function_signatures(entry_ll)?;
    let entry_global = llvm_global(entry_name)?;
    let entry_signature = signatures.get(&entry_global).ok_or_else(|| {
        format!("linked function-table entry function {entry_name:?} is not defined")
    })?;
    let mut flow = LinkedFlow::default();
    for table in tables {
        let parameter = entry_signature
            .parameters
            .get(table.parameter_index as usize)
            .ok_or_else(|| {
                format!(
                    "linked function table parameter {} exceeds entry {:?} arity {}",
                    table.parameter_index,
                    entry_name,
                    entry_signature.parameters.len()
                )
            })?
            .clone();
        if flow
            .table_parameters
            .insert(
                (entry_global.clone(), table.parameter_index as usize),
                table,
            )
            .is_some()
        {
            return Err(format!(
                "multiple linked function tables target entry parameter {} ({parameter})",
                table.parameter_index
            ));
        }
    }
    propagate_linked_flow(entry_ll, &signatures, &mut flow)?;
    Ok((signatures, flow))
}

/// Resolve visible-function-table lookups and append their exact dependency modules.
///
/// Literal slots become direct calls. Dynamic slots become a direct call to a generated switch
/// dispatcher containing one arm per authored table entry. Calls not derived from an authored table
/// are left for the native emitter's ordinary indirect-call error.
pub fn specialize_visible_function_tables(
    entry_ll: &str,
    entry_name: &str,
    linkage: &LinkedFunctionLinkage,
) -> Result<String, String> {
    if linkage.visible_tables.is_empty() {
        return Ok(entry_ll.to_string());
    }
    validate_linkage(linkage)?;
    let (signatures, flow) = visible_table_flow(entry_ll, entry_name, &linkage.visible_tables)?;

    struct Dispatcher<'a> {
        name: String,
        entries: Vec<&'a LinkedFunction>,
        return_type: String,
        argument_types: Vec<String>,
    }

    let mut tables_by_value = HashMap::<String, &LinkedFunctionTable>::new();
    let mut pointers = HashMap::<String, PointerTrace<'_>>::new();
    let mut sentinel_integers = HashMap::<String, PointerTrace<'_>>::new();
    let mut output = String::with_capacity(entry_ll.len());
    let mut linked_modules = Vec::<&str>::new();
    let mut linked_module_set = HashSet::<&str>::new();
    let mut dispatchers = Vec::<Dispatcher<'_>>::new();
    let mut dispatcher_names = HashMap::<String, String>::new();
    let mut presence_counter = 0usize;
    let mut current_function = None::<String>;
    for line in entry_ll.lines() {
        let mut line = line.to_string();
        let mut trimmed = line.trim_start();
        if let Some(global) = definition_global(trimmed) {
            let closes_inline = trimmed.ends_with('}');
            current_function = Some(global.clone());
            tables_by_value.clear();
            pointers.clear();
            sentinel_integers.clear();
            seed_function_values(
                &global,
                &signatures,
                &flow,
                &mut tables_by_value,
                &mut pointers,
            )?;
            line = append_pointer_slot_parameters(&line, &global, &signatures, &flow)?;
            output.push_str(&line);
            output.push('\n');
            if closes_inline {
                current_function = None;
            }
            continue;
        }
        if trimmed == "}" {
            output.push_str(&line);
            output.push('\n');
            current_function = None;
            tables_by_value.clear();
            pointers.clear();
            sentinel_integers.clear();
            continue;
        }
        let Some(current_global) = current_function.as_deref() else {
            output.push_str(&line);
            output.push('\n');
            continue;
        };
        if let Some(rewritten) = append_pointer_slot_call_arguments(
            &line,
            current_global,
            &signatures,
            &flow,
            &pointers,
        )? {
            output.push_str(&rewritten);
            output.push('\n');
            continue;
        }
        trimmed = line.trim_start();
        let mut table_query_replacement = None;
        if let Some((result, instruction)) = trimmed.split_once(" = ") {
            let result = result.trim();
            if instruction.contains("@air.get_function_pointer_visible_function_table(") {
                let arguments = call_arguments(instruction)?;
                if arguments.len() < 2 {
                    return Err(format!(
                        "visible function-table lookup has {} arguments: {trimmed}",
                        arguments.len()
                    ));
                }
                let table_value = value_operand(arguments[0]);
                if let Some(table) = tables_by_value.get(table_value) {
                    pointers.insert(
                        result.to_string(),
                        PointerTrace {
                            table,
                            index: arguments[1].to_string(),
                        },
                    );
                }
            } else if instruction.contains("@air.get_size_visible_function_table(") {
                let arguments = call_arguments(instruction)?;
                if let Some(table) = arguments
                    .first()
                    .and_then(|argument| tables_by_value.get(value_operand(argument)))
                {
                    let size = table.size;
                    table_query_replacement = Some(format!("{result} = add i32 0, {size}"));
                }
            } else if instruction.contains("@air.is_null_visible_function_table(") {
                let arguments = call_arguments(instruction)?;
                if arguments
                    .first()
                    .is_some_and(|argument| tables_by_value.contains_key(value_operand(argument)))
                {
                    table_query_replacement = Some(format!("{result} = or i1 false, false"));
                }
            } else if let Some((pointer_value, equal_to_null)) =
                null_pointer_comparison(instruction)
            {
                if let Some(pointer) = pointers.get(pointer_value) {
                    table_query_replacement = Some(authored_null_comparison(
                        result,
                        pointer.table,
                        &pointer.index,
                        equal_to_null,
                        &mut presence_counter,
                        entry_ll,
                    )?);
                }
            } else if instruction.starts_with("ptrtoint ") {
                if let Some(source) = cast_source_value(instruction) {
                    if let Some(pointer) = pointers.get(source).cloned() {
                        sentinel_integers.insert(result.to_string(), pointer);
                    }
                }
            } else if instruction.starts_with("trunc ") {
                if let Some(source) = cast_source_value(instruction) {
                    if let Some(pointer) = sentinel_integers.get(source).cloned() {
                        sentinel_integers.insert(result.to_string(), pointer);
                    }
                }
            } else if let Some((integer, equal_to_sentinel)) =
                opaque_sentinel_comparison(instruction)
            {
                if sentinel_integers.contains_key(integer) {
                    // Authored visible tables contain only null slots or linked functions. AIR's
                    // integer value 1 is Metal's reserved opaque-intersection sentinel, which this
                    // table kind cannot author. Fold only that exact ABI probe; arbitrary pointer
                    // integer observations remain unsupported.
                    table_query_replacement =
                        Some(format!("{result} = or i1 false, {}", !equal_to_sentinel));
                }
            } else if instruction.starts_with("bitcast ")
                || instruction.starts_with("addrspacecast ")
            {
                if let Some(source) = cast_source_value(instruction) {
                    if let Some(pointer) = pointers.get(source).cloned() {
                        pointers.insert(result.to_string(), pointer);
                    }
                }
            }
        }
        if let Some(replacement) = table_query_replacement {
            let leading = line.len() - trimmed.len();
            output.push_str(&line[..leading]);
            output.push_str(&replacement);
            output.push('\n');
            continue;
        }

        let Some((callee_start, callee_end, callee)) = indirect_call_callee(trimmed) else {
            output.push_str(&line);
            output.push('\n');
            continue;
        };
        let Some(pointer) = pointers.get(callee).cloned() else {
            output.push_str(&line);
            output.push('\n');
            continue;
        };
        let call = indirect_call_shape(trimmed, callee_start, callee_end)?;
        let (global, prepend_index) = if let Some(index) = integer_operand(&pointer.index) {
            let function = pointer
                .table
                .entries
                .iter()
                .find(|entry| entry.index == index)
                .ok_or_else(|| {
                    format!(
                        "linked visible function table parameter {} has no entry at slot {index}",
                        pointer.table.parameter_index
                    )
                })?;
            if !linked_function_matches_call(function, &call)? {
                return Err(format!(
                    "linked visible function {:?} at table parameter {} slot {index} does not match indirect call type",
                    function.symbol, pointer.table.parameter_index
                ));
            }
            if linked_module_set.insert(function.module_ll.as_str()) {
                linked_modules.push(&function.module_ll);
            }
            (llvm_global(&function.symbol)?, false)
        } else {
            if !pointer.index.trim_start().starts_with("i32 ") {
                return Err(format!(
                    "linked visible function table parameter {} has a non-i32 slot operand {:?}",
                    pointer.table.parameter_index, pointer.index
                ));
            }
            let key = format!(
                "{}|{}|{}",
                pointer.table.parameter_index,
                call.return_type,
                call.argument_types.join(",")
            );
            let name = if let Some(name) = dispatcher_names.get(&key) {
                name.clone()
            } else {
                let name = format!(
                    "metal2vulkan.linked.table.p{}.dispatch.{}",
                    pointer.table.parameter_index,
                    dispatchers.len()
                );
                dispatcher_names.insert(key, name.clone());
                let mut entries = Vec::new();
                for function in &pointer.table.entries {
                    if linked_function_matches_call(function, &call)? {
                        entries.push(function);
                    }
                }
                if entries.is_empty() {
                    return Err(format!(
                        "linked visible function table parameter {} has no function matching indirect call type",
                        pointer.table.parameter_index
                    ));
                }
                dispatchers.push(Dispatcher {
                    name: name.clone(),
                    entries: entries.clone(),
                    return_type: call.return_type,
                    argument_types: call.argument_types,
                });
                for function in entries {
                    if linked_module_set.insert(function.module_ll.as_str()) {
                        linked_modules.push(&function.module_ll);
                    }
                }
                name
            };
            (llvm_global(&name)?, true)
        };
        let leading = line.len() - trimmed.len();
        output.push_str(&line[..leading + callee_start]);
        output.push_str(&global);
        output.push_str(&trimmed[callee_end..=callee_end]);
        if prepend_index {
            output.push_str(&pointer.index);
            if trimmed.as_bytes().get(callee_end + 1) != Some(&b')') {
                output.push_str(", ");
            }
        }
        output.push_str(&trimmed[callee_end + 1..]);
        output.push('\n');
    }
    for dispatcher in dispatchers {
        output.push('\n');
        output.push_str(&dispatcher_definition(
            &dispatcher.name,
            &dispatcher.entries,
            &dispatcher.return_type,
            &dispatcher.argument_types,
        )?);
    }
    for module in linked_modules {
        output.push('\n');
        let resolved = specialize_visible_function_references(module, linkage)?;
        append_dependency_module(&mut output, &resolved)?;
    }
    Ok(output)
}

/// Lower runtime `MTLVisibleFunctionTable` parameters and indirect function-pointer calls across
/// compute, vertex, and fragment stages into runtime table-buffer handle loads plus bounded
/// `OpSwitch` dispatchers with safe zero/no-op out-of-bounds and null-slot handling.
///
/// Activated when `linkage.visible_tables` is empty and either `linkage.runtime_visible_functions`
/// is non-empty or `linkage.runtime_visible_tables` is true. Returns `(rewritten_ll, Some(info))`
/// when any visible function table parameter or runtime visible function lookup was lowered, or
/// `(entry_ll, None)` when the stage has no visible function tables.
pub fn specialize_runtime_visible_function_tables(
    entry_ll: &str,
    stage: crate::passes::Stage,
    entry_name: &str,
    linkage: &LinkedFunctionLinkage,
) -> Result<(String, Option<RuntimeVisibleFunctionTableInfo>), String> {
    if !linkage.visible_tables.is_empty()
        || (linkage.runtime_visible_functions.is_empty() && !linkage.runtime_visible_tables)
    {
        return Ok((entry_ll.to_string(), None));
    }
    let tables = discover_visible_function_table_bindings(entry_ll, stage);
    if tables.is_empty()
        && !entry_ll.contains("@air.get_function_pointer_visible_function_table(")
        && !entry_ll.contains("@air.get_size_visible_function_table(")
        && !entry_ll.contains("@air.is_null_visible_function_table(")
    {
        return Ok((entry_ll.to_string(), None));
    }
    validate_linkage(linkage)?;

    // Build deterministic 1-based handle table sorted by symbol name (0 is reserved for null).
    let mut pool_map = std::collections::BTreeMap::<String, String>::new();
    for reference in &linkage.runtime_visible_functions {
        if !module_defines(&reference.module_ll, &reference.symbol) {
            return Err(format!(
                "runtime visible function {:?} is not defined by its linked module",
                reference.symbol
            ));
        }
        if let Some(prev) = pool_map.get(&reference.symbol) {
            if prev != &reference.module_ll {
                return Err(format!(
                    "runtime visible function {:?} is defined by multiple distinct modules",
                    reference.symbol
                ));
            }
        } else {
            pool_map.insert(reference.symbol.clone(), reference.module_ll.clone());
        }
    }
    let mut pool_entries = Vec::<LinkedFunction>::with_capacity(pool_map.len());
    let mut handle_info = Vec::<RuntimeVisibleFunctionHandle>::with_capacity(pool_map.len());
    let mut symbol_to_handle = HashMap::<String, u32>::with_capacity(pool_map.len());
    for (ordinal, (symbol, module_ll)) in pool_map.into_iter().enumerate() {
        let handle_id = u32::try_from(ordinal + 1)
            .map_err(|_| "runtime visible function count exceeded u32::MAX".to_string())?;
        symbol_to_handle.insert(symbol.clone(), handle_id);
        handle_info.push(RuntimeVisibleFunctionHandle {
            handle_id,
            symbol: symbol.clone(),
        });
        pool_entries.push(LinkedFunction {
            index: handle_id,
            symbol,
            module_ll,
        });
    }

    let signatures = function_signatures(entry_ll)?;
    let entry_blocks = normalized_function_blocks(entry_ll);
    let entry_global = llvm_global(entry_name)?;
    let entry_sig = signatures.get(&entry_global).ok_or_else(|| {
        format!("runtime visible function-table entry function {entry_name:?} is not defined")
    })?;
    let mut table_params = HashSet::<(String, usize)>::new();
    let mut table_param_indices = HashSet::<u32>::new();
    for binding in &tables {
        if (binding.param_index as usize) >= entry_sig.parameters.len() {
            return Err(format!(
                "visible function table parameter {} exceeds entry {:?} arity {}",
                binding.param_index,
                entry_name,
                entry_sig.parameters.len()
            ));
        }
        table_params.insert((entry_global.clone(), binding.param_index as usize));
        table_param_indices.insert(binding.param_index);
    }

    let mut ptr_params = HashSet::<(String, usize)>::new();
    propagate_runtime_vft_flow(entry_ll, &signatures, &mut table_params, &mut ptr_params)?;

    struct RuntimeDispatcher<'a> {
        name: String,
        entries: Vec<&'a LinkedFunction>,
        return_type: String,
        argument_types: Vec<String>,
    }

    let mut output = String::with_capacity(entry_ll.len() + 1024);
    let mut linked_modules = Vec::<&str>::new();
    let mut linked_module_set = HashSet::<&str>::new();
    let mut dispatchers = Vec::<RuntimeDispatcher<'_>>::new();
    let mut dispatcher_names = HashMap::<String, String>::new();
    let mut temp_counter = 0usize;
    let mut current_function = None::<String>;
    let mut current_tables = HashSet::<String>::new();
    // Map tracked function-pointer SSA -> runtime i32 handle SSA (or literal like "0"/"1").
    let mut ptr_handles = HashMap::<String, String>::new();
    let mut sentinel_integers = HashSet::<String>::new();

    for raw_line in entry_ll.lines() {
        let mut line = raw_line.to_string();
        let trimmed_start = line.trim_start();
        if current_function.is_none()
            && trimmed_start.starts_with('!')
            && trimmed_start.contains(" = !{")
            && trimmed_start.contains("!\"air.visible_function_table\"")
        {
            if let Some(rewritten_md) =
                rewrite_vft_metadata_line(&line, &table_param_indices)
            {
                output.push_str(&rewritten_md);
                output.push('\n');
                continue;
            }
        }
        if let Some(global) = definition_global(trimmed_start) {
            let closes_inline = trimmed_start.ends_with('}');
            current_function = Some(global.clone());
            current_tables.clear();
            ptr_handles.clear();
            sentinel_integers.clear();
            let sig = signatures
                .get(&global)
                .ok_or_else(|| format!("missing parsed signature for {global}"))?;
            for (ordinal, param) in sig.parameters.iter().enumerate() {
                if table_params.contains(&(global.clone(), ordinal)) {
                    current_tables.insert(param.clone());
                }
                if ptr_params.contains(&(global.clone(), ordinal)) {
                    ptr_handles.insert(
                        param.clone(),
                        runtime_ptr_handle_param(ordinal, sig),
                    );
                }
            }
            line = append_runtime_ptr_handle_params(&line, &global, &signatures, &ptr_params)?;
            output.push_str(&line);
            output.push('\n');
            if closes_inline {
                current_function = None;
            }
            continue;
        }
        if trimmed_start == "}" {
            output.push_str(&line);
            output.push('\n');
            current_function = None;
            current_tables.clear();
            ptr_handles.clear();
            sentinel_integers.clear();
            continue;
        }
        let Some(current_global) = current_function.as_deref() else {
            // Drop declarations for visible-function-table intrinsics we lower away.
            if let Some((decl_glob, _)) = declaration_global(trimmed_start) {
                if matches!(
                    decl_glob,
                    "@air.get_function_pointer_visible_function_table"
                        | "@air.get_size_visible_function_table"
                        | "@air.is_null_visible_function_table"
                ) {
                    continue;
                }
            }
            output.push_str(&line);
            output.push('\n');
            continue;
        };

        // Thread runtime i32 handle arguments into internal helpers that take tracked ptr params.
        if let Some(rewritten_call) = append_runtime_ptr_handle_args(
            &line,
            current_global,
            &signatures,
            &ptr_params,
            &ptr_handles,
        )? {
            output.push_str(&rewritten_call);
            output.push('\n');
            continue;
        }

        let trimmed = line.trim_start();
        let leading = &line[..line.len() - trimmed.len()];
        if let Some((result, instruction)) = trimmed.split_once(" = ") {
            let result = result.trim();
            if instruction.contains("@air.get_function_pointer_visible_function_table(") {
                let arguments = call_arguments(instruction)?;
                if arguments.len() < 2 {
                    return Err(format!(
                        "visible function-table lookup has {} arguments: {trimmed}",
                        arguments.len()
                    ));
                }
                let table_val = value_operand(arguments[0]);
                if current_tables.contains(table_val) || table_val.starts_with('%') {
                    if !arguments[1].trim_start().starts_with("i32 ") {
                        return Err(format!(
                            "runtime visible function-table lookup has non-i32 slot operand {:?}",
                            arguments[1]
                        ));
                    }
                    let slot_val = value_operand(arguments[1]);
                    let id = temp_counter;
                    temp_counter += 1;
                    let sz = format!("%m2v.vft.sz.{id}");
                    let ok = format!("%m2v.vft.ok.{id}");
                    let i1 = format!("%m2v.vft.i1.{id}");
                    let ix = format!("%m2v.vft.ix.{id}");
                    let z = format!("%m2v.vft.z.{id}");
                    let ptr_el = format!("%m2v.vft.p.{id}");
                    let raw = format!("%m2v.vft.raw.{id}");
                    let hdl = format!("%m2v.vft.hdl.{id}");
                    // Safe bounds-checked handle load: word[0] = slot_count, word[1 + slot] = handle.
                    // When out-of-bounds or slot_count == 0, index clamps to 0 (always in-bounds) and
                    // select forces handle = 0 (null -> safe default).
                    writeln!(output, "{leading}{sz} = load i32, ptr addrspace(1) {table_val}, align 4").unwrap();
                    writeln!(output, "{leading}{ok} = icmp ult i32 {slot_val}, {sz}").unwrap();
                    writeln!(output, "{leading}{i1} = add i32 {slot_val}, 1").unwrap();
                    writeln!(output, "{leading}{ix} = select i1 {ok}, i32 {i1}, i32 0").unwrap();
                    writeln!(output, "{leading}{z} = zext i32 {ix} to i64").unwrap();
                    writeln!(output, "{leading}{ptr_el} = getelementptr inbounds i32, ptr addrspace(1) {table_val}, i64 {z}").unwrap();
                    writeln!(output, "{leading}{raw} = load i32, ptr addrspace(1) {ptr_el}, align 4").unwrap();
                    writeln!(output, "{leading}{hdl} = select i1 {ok}, i32 {raw}, i32 0").unwrap();
                    writeln!(output, "{leading}{result} = inttoptr i64 0 to ptr").unwrap();
                    ptr_handles.insert(result.to_string(), hdl);
                    continue;
                }
            } else if instruction.contains("@air.get_size_visible_function_table(") {
                let arguments = call_arguments(instruction)?;
                if let Some(table_val) = arguments
                    .first()
                    .map(|a| value_operand(a))
                    .filter(|v| current_tables.contains(*v) || v.starts_with('%'))
                {
                    writeln!(
                        output,
                        "{leading}{result} = load i32, ptr addrspace(1) {table_val}, align 4"
                    )
                    .unwrap();
                    continue;
                }
            } else if instruction.contains("@air.is_null_visible_function_table(") {
                let arguments = call_arguments(instruction)?;
                if let Some(table_val) = arguments
                    .first()
                    .map(|a| value_operand(a))
                    .filter(|v| current_tables.contains(*v) || v.starts_with('%'))
                {
                    let id = temp_counter;
                    temp_counter += 1;
                    let sz = format!("%m2v.vft.nsz.{id}");
                    writeln!(
                        output,
                        "{leading}{sz} = load i32, ptr addrspace(1) {table_val}, align 4"
                    )
                    .unwrap();
                    writeln!(output, "{leading}{result} = icmp eq i32 {sz}, 0").unwrap();
                    continue;
                }
            } else if let Some((pointer_value, equal_to_null)) =
                null_pointer_comparison(instruction)
            {
                if let Some(hdl) = ptr_handles.get(pointer_value) {
                    let pred = if equal_to_null { "eq" } else { "ne" };
                    writeln!(output, "{leading}{result} = icmp {pred} i32 {hdl}, 0").unwrap();
                    continue;
                }
            } else if instruction.starts_with("ptrtoint ") {
                if let Some(source) = cast_source_value(instruction) {
                    if ptr_handles.contains_key(source) {
                        sentinel_integers.insert(result.to_string());
                    }
                }
            } else if instruction.starts_with("trunc ") {
                if let Some(source) = cast_source_value(instruction) {
                    if sentinel_integers.contains(source) {
                        sentinel_integers.insert(result.to_string());
                    }
                }
            } else if let Some((integer, equal_to_sentinel)) =
                opaque_sentinel_comparison(instruction)
            {
                if sentinel_integers.contains(integer) {
                    writeln!(
                        output,
                        "{leading}{result} = or i1 false, {}",
                        !equal_to_sentinel
                    )
                    .unwrap();
                    continue;
                }
            } else if instruction.starts_with("bitcast ")
                || instruction.starts_with("addrspacecast ")
            {
                if let Some(source) = cast_source_value(instruction) {
                    if let Some(hdl) = ptr_handles.get(source).cloned() {
                        ptr_handles.insert(result.to_string(), hdl);
                    }
                }
            } else if instruction.starts_with("select ") {
                if let Some((hdl_name, hdl_line)) = rewrite_runtime_vft_select(
                    instruction,
                    &ptr_handles,
                    &symbol_to_handle,
                    &mut temp_counter,
                ) {
                    writeln!(output, "{leading}{hdl_line}").unwrap();
                    ptr_handles.insert(result.to_string(), hdl_name);
                }
            } else if instruction.starts_with("phi ") {
                if let Some((hdl_name, hdl_line)) = rewrite_runtime_vft_phi(
                    instruction,
                    &ptr_handles,
                    &symbol_to_handle,
                    &mut temp_counter,
                ) {
                    writeln!(output, "{leading}{hdl_line}").unwrap();
                    ptr_handles.insert(result.to_string(), hdl_name);
                }
            }
        }

        let Some((callee_start, callee_end, callee)) = indirect_call_callee(trimmed) else {
            output.push_str(&line);
            output.push('\n');
            continue;
        };
        let Some(handle_val) = ptr_handles.get(callee).cloned() else {
            output.push_str(&line);
            output.push('\n');
            continue;
        };
        let call = indirect_call_shape(trimmed, callee_start, callee_end)?;
        let key = format!("{}|{}", call.return_type, call.argument_types.join(","));
        let disp_name = if let Some(existing) = dispatcher_names.get(&key) {
            existing.clone()
        } else {
            let name = format!("metal2vulkan.vft.dispatch.{}", dispatchers.len());
            let mut entries = Vec::new();
            for function in &pool_entries {
                if linked_function_matches_call(function, &call)? {
                    entries.push(function);
                }
            }
            if entries.is_empty() {
                return Err(format!(
                    "runtime visible function table indirect call ({}) -> {} has no matching linked visible function",
                    call.argument_types.join(", "),
                    call.return_type
                ));
            }
            for function in &entries {
                let fn_global = llvm_global(&function.symbol)?;
                if let Some(entry_body) = entry_blocks.get(&fn_global) {
                    let mod_blocks = normalized_function_blocks(&function.module_ll);
                    if let Some(mod_body) = mod_blocks.get(&fn_global) {
                        if mod_body != entry_body {
                            return Err(format!(
                                "runtime visible function {:?} conflicts with existing definition in entry module",
                                function.symbol
                            ));
                        }
                    }
                    // Already identically defined in `entry_ll` (single-MTLLibrary shader +
                    // [[visible]] function); keep it in dispatchers/handles without re-appending.
                    continue;
                }
                if linked_module_set.insert(function.module_ll.as_str()) {
                    linked_modules.push(&function.module_ll);
                }
            }
            dispatcher_names.insert(key, name.clone());
            dispatchers.push(RuntimeDispatcher {
                name: name.clone(),
                entries,
                return_type: call.return_type,
                argument_types: call.argument_types,
            });
            name
        };
        let disp_global = llvm_global(&disp_name)?;
        output.push_str(leading);
        output.push_str(&trimmed[..callee_start]);
        output.push_str(&disp_global);
        output.push('(');
        output.push_str("i32 ");
        output.push_str(&handle_val);
        if trimmed.as_bytes().get(callee_end + 1) != Some(&b')') {
            output.push_str(", ");
        }
        output.push_str(&trimmed[callee_end + 1..]);
        output.push('\n');
    }

    for dispatcher in dispatchers {
        output.push('\n');
        output.push_str(&runtime_vft_dispatcher_definition(
            &dispatcher.name,
            &dispatcher.entries,
            &dispatcher.return_type,
            &dispatcher.argument_types,
        )?);
    }
    for module in linked_modules {
        let resolved = specialize_visible_function_references(module, linkage)?;
        let trimmed_dep = strip_matching_defined_functions(&output, &resolved)?;
        let newly_defined: HashSet<String> = trimmed_dep
            .lines()
            .filter_map(|line| {
                let t = line.trim_start();
                t.starts_with("define ").then(|| definition_global(t)).flatten()
            })
            .collect();
        if !newly_defined.is_empty() {
            // Drop any redundant `declare` in `output` for symbols we are about to define.
            let mut stripped_output = String::with_capacity(output.len());
            for line in output.lines() {
                if let Some((global, _)) = declaration_global(line.trim_start()) {
                    if newly_defined.contains(global) {
                        continue;
                    }
                }
                stripped_output.push_str(line);
                stripped_output.push('\n');
            }
            output = stripped_output;
            output.push('\n');
            append_dependency_module(&mut output, &trimmed_dep)?;
        }
    }

    let info = RuntimeVisibleFunctionTableInfo {
        abi_version: 1,
        header_words: 1,
        tables,
        handles: handle_info,
    };
    Ok((output, Some(info)))
}

/// Lower runtime `MTLIntersectionFunctionTable` parameters into read-only `uint32_t[]`
/// `StorageBuffer`s (matching the 0074 VFT buffer ABI: `word[0] = slot_count`,
/// `word[1 + slot] = handle_id`), link all authored custom bounding-box and triangle any-hit
/// intersection functions with deterministic 1-based handles, and lower `@air.intersect.*`
/// calls into structured `@__m2v.rq.*` hardware ray queries with bounded `switch` dispatch.
pub fn specialize_runtime_intersection_function_tables(
    entry_ll: &str,
    stage: crate::passes::Stage,
    _entry_name: &str,
    linkage: &LinkedFunctionLinkage,
) -> Result<(String, Option<RuntimeIntersectionFunctionTableInfo>), String> {
    if !linkage.runtime_intersection_tables && linkage.runtime_intersection_functions.is_empty() {
        return Ok((entry_ll.to_string(), None));
    }

    let tables = discover_intersection_function_table_bindings(entry_ll, stage);
    if tables.is_empty()
        && !entry_ll.contains("@air.intersect.intersection_function_buffer")
        && !((entry_ll.contains("@air.intersect.") || entry_ll.contains("@air.intersect("))
            && !linkage.runtime_intersection_functions.is_empty())
    {
        return Ok((entry_ll.to_string(), None));
    }
    let table_param_indices: HashSet<u32> = tables.iter().map(|t| t.param_index).collect();

    // Sort and deduplicate runtime intersection functions deterministically by symbol name.
    let mut sorted_fns: Vec<&LinkedIntersectionFunction> =
        linkage.runtime_intersection_functions.iter().collect();
    sorted_fns.sort_by(|a, b| a.symbol.cmp(&b.symbol));
    let mut unique_fns: Vec<&LinkedIntersectionFunction> = Vec::with_capacity(sorted_fns.len());
    for f in sorted_fns {
        if let Some(prev) = unique_fns.last() {
            if prev.symbol == f.symbol {
                if prev.kind != f.kind || prev.module_ll != f.module_ll {
                    return Err(format!(
                        "runtime intersection function {:?} provided twice with conflicting definitions",
                        f.symbol
                    ));
                }
                continue;
            }
        }
        unique_fns.push(f);
    }

    // Rewrite `air.intersection_function_table` metadata entries to `air.buffer` (`uint` SSBO)
    // and normalize Metal `ray_data` (`addrspace(5)`) payload pointers to thread/Private (`addrspace(0)`).
    let mut output = String::with_capacity(entry_ll.len() + 2048);
    let mut in_func = false;
    for raw_line in entry_ll.lines() {
        let trimmed = raw_line.trim_start();
        if trimmed.starts_with("define ") {
            in_func = !trimmed.ends_with('}');
        } else if trimmed == "}" {
            in_func = false;
        }
        if !in_func
            && trimmed.starts_with('!')
            && trimmed.contains(" = !{")
            && trimmed.contains("!\"air.intersection_function_table\"")
        {
            if let Some(rewritten) = rewrite_ift_metadata_line(raw_line, &table_param_indices) {
                output.push_str(&rewritten);
                output.push('\n');
                continue;
            }
        }
        output.push_str(raw_line);
        output.push('\n');
    }
    output = normalize_ray_data_addrspace5(&output);

    let entry_blocks = normalized_function_blocks(&output);
    let mut handles = Vec::with_capacity(unique_fns.len());
    let mut callbacks = Vec::with_capacity(unique_fns.len());
    let mut linked_modules: Vec<String> = Vec::new();
    let mut linked_module_set: HashSet<String> = HashSet::new();

    for (idx, func) in unique_fns.iter().enumerate() {
        let handle_id = (idx as u32) + 1;
        let global = llvm_global(&func.symbol)?;
        let mut norm_mod = normalize_ray_data_addrspace5(&func.module_ll);
        let (mut return_type, mut param_types) = parse_callback_signature(&norm_mod, &global)?;
        let (param_roles, payload_size) =
            decode_callback_param_roles(&norm_mod, &func.symbol, func.kind, &param_types);
        let const_attached_indices: HashSet<usize> = param_roles
            .iter()
            .enumerate()
            .filter_map(|(pi, role)| {
                matches!(
                    role,
                    crate::native::ray_query_air::CallbackParamRole::AttachedBuffer(_)
                        | crate::native::ray_query_air::CallbackParamRole::AttachedVft(_)
                        | crate::native::ray_query_air::CallbackParamRole::PrimitiveDataPtr
                )
                .then_some(pi)
                .filter(|&i| {
                    param_types.get(i).is_some_and(|t| {
                        let t = t.trim();
                        t == "ptr addrspace(2)" || t.ends_with("addrspace(2)*")
                    })
                })
            })
            .collect();
        if !const_attached_indices.is_empty() {
            norm_mod = normalize_callback_const_buffer_params(
                &norm_mod,
                &global,
                &const_attached_indices,
            );
            output = normalize_callback_const_buffer_params(
                &output,
                &global,
                &const_attached_indices,
            );
            let updated = parse_callback_signature(&norm_mod, &global)?;
            return_type = updated.0;
            param_types = updated.1;
        }
        handles.push(RuntimeIntersectionFunctionHandle {
            handle_id,
            symbol: func.symbol.clone(),
            kind: func.kind,
        });
        callbacks.push(crate::native::ray_query_air::LinkedRayCallback {
            handle_id,
            kind: func.kind,
            llvm_symbol: global.clone(),
            return_type,
            param_types,
            param_roles,
            payload_size,
        });
        if let Some(entry_body) = entry_blocks.get(&global) {
            let mod_blocks = normalized_function_blocks(&norm_mod);
            if let Some(mod_body) = mod_blocks.get(&global) {
                if mod_body != entry_body {
                    return Err(format!(
                        "runtime intersection function {:?} conflicts with existing definition in entry module",
                        func.symbol
                    ));
                }
            }
            // Already identically defined in `entry_ll` (single-MTLLibrary shader +
            // [[intersection(...)]] function); keep it in callbacks/handles without re-appending.
            continue;
        }
        if linked_module_set.insert(norm_mod.clone()) {
            linked_modules.push(norm_mod);
        }
    }

    // Append linked callback definitions BEFORE `lower_air_ray_queries` so `strip_matching_defined_functions`
    // compares against the un-lowered entry function (allowing whole-library modules that also contain
    // the entry function alongside a split-library callback) while still rejecting genuine conflicts.
    for module in &linked_modules {
        let resolved = specialize_visible_function_references(module, linkage)?;
        let trimmed_dep = strip_matching_defined_functions(&output, &resolved)?;
        let newly_defined: HashSet<String> = trimmed_dep
            .lines()
            .filter_map(|line| {
                let t = line.trim_start();
                t.starts_with("define ")
                    .then(|| definition_global(t))
                    .flatten()
            })
            .collect();
        if !newly_defined.is_empty() {
            let mut stripped_output = String::with_capacity(output.len());
            for line in output.lines() {
                if let Some((global, _)) = declaration_global(line.trim_start()) {
                    if newly_defined.contains(global) {
                        continue;
                    }
                }
                stripped_output.push_str(line);
                stripped_output.push('\n');
            }
            output = stripped_output;
            output.push('\n');
            append_dependency_module(&mut output, &trimmed_dep)?;
        }
    }

    // Lower `@air.intersect.*` calls into `@__m2v.rq.*` structured ray queries referencing the
    // linked callback symbols.
    let abi_v2 = linkage.runtime_intersection_abi_v2;
    let prim_data_enabled = linkage.runtime_rt_primitive_data;
    let rt_curves_enabled = linkage.runtime_rt_curves;
    let rt_motion_enabled = linkage.runtime_rt_motion;
    if let Some(lowered) = crate::native::ray_query_air::lower_air_ray_queries_with_rt_options(
        &output,
        &callbacks,
        abi_v2,
        prim_data_enabled,
        rt_curves_enabled,
        rt_motion_enabled,
    )? {
        output = lowered;
    }

    let info = RuntimeIntersectionFunctionTableInfo {
        abi_version: if abi_v2 { 2 } else { 1 },
        header_words: if abi_v2 { 66 } else { 1 },
        tables,
        handles,
    };
    Ok((output, Some(info)))
}

fn discover_intersection_function_table_bindings(
    entry_ll: &str,
    stage: crate::passes::Stage,
) -> Vec<RuntimeIntersectionFunctionTableBinding> {
    let mut bindings: Vec<RuntimeIntersectionFunctionTableBinding> = match stage {
        crate::passes::Stage::Kernel => crate::meta::parse_air_kernel_meta(entry_ll)
            .map(|m| {
                m.roles
                    .into_iter()
                    .filter_map(|(param_index, role)| match role {
                        crate::meta::KernRole::IntersectionFunctionTable(metal_index) => {
                            Some(RuntimeIntersectionFunctionTableBinding {
                                param_index,
                                metal_index,
                            })
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        crate::passes::Stage::Object => crate::meta::parse_air_object_meta(entry_ll)
            .map(|m| {
                m.roles
                    .into_iter()
                    .filter_map(|(param_index, role)| match role {
                        crate::meta::KernRole::IntersectionFunctionTable(metal_index) => {
                            Some(RuntimeIntersectionFunctionTableBinding {
                                param_index,
                                metal_index,
                            })
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        crate::passes::Stage::Mesh => crate::meta::parse_air_mesh_meta(entry_ll)
            .map(|m| {
                m.roles
                    .into_iter()
                    .filter_map(|(param_index, role)| match role {
                        crate::meta::KernRole::IntersectionFunctionTable(metal_index) => {
                            Some(RuntimeIntersectionFunctionTableBinding {
                                param_index,
                                metal_index,
                            })
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        crate::passes::Stage::Vertex => crate::meta::parse_air_vertex_meta(entry_ll)
            .map(|m| {
                m.roles
                    .into_iter()
                    .filter_map(|(param_index, role)| match role {
                        crate::meta::VertRole::IntersectionFunctionTable(metal_index) => {
                            Some(RuntimeIntersectionFunctionTableBinding {
                                param_index,
                                metal_index,
                            })
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        crate::passes::Stage::Fragment => crate::meta::parse_air_fragment_meta(entry_ll)
            .map(|m| {
                m.roles
                    .into_iter()
                    .filter_map(|(param_index, role)| match role {
                        crate::meta::FragRole::IntersectionFunctionTable(metal_index) => {
                            Some(RuntimeIntersectionFunctionTableBinding {
                                param_index,
                                metal_index,
                            })
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default(),
    };
    bindings.sort_by_key(|b| b.param_index);
    bindings
}

fn rewrite_ift_metadata_line(line: &str, table_param_indices: &HashSet<u32>) -> Option<String> {
    let open = line.find("!{")?;
    let close = line.rfind('}')?;
    if close <= open + 2 {
        return None;
    }
    let body = &line[open + 2..close];
    let first_field = body.split(',').next()?.trim();
    let param_idx: u32 = first_field.strip_prefix("i32 ")?.trim().parse().ok()?;
    if !table_param_indices.contains(&param_idx) {
        return None;
    }
    let mut new_body = body
        .replace("!\"air.intersection_function_table\"", "!\"air.buffer\"")
        .replace("!\"intersection_function_table\"", "!\"uint\"");
    // Also rewrite parameterized Apple AIR type names such as
    // `!"intersection_function_table<instancing, triangle_data>"` -> `!"uint"`.
    while let Some(pos) = new_body.find("!\"intersection_function_table<") {
        let after = &new_body[pos + 2..];
        if let Some(end_q) = after.find('"') {
            let end = pos + 2 + end_q + 1;
            new_body.replace_range(pos..end, "!\"uint\"");
        } else {
            break;
        }
    }
    if !new_body.contains("!\"air.read\"")
        && !new_body.contains("!\"air.write\"")
        && !new_body.contains("!\"air.read_write\"")
    {
        new_body.push_str(", !\"air.read\"");
    }
    if !new_body.contains("!\"air.address_space\"") {
        new_body.push_str(", !\"air.address_space\", i32 1");
    }
    if !new_body.contains("!\"air.arg_type_size\"") {
        new_body.push_str(", !\"air.arg_type_size\", i32 4");
    }
    if !new_body.contains("!\"air.arg_type_align_size\"") {
        new_body.push_str(", !\"air.arg_type_align_size\", i32 4");
    }
    if !new_body.contains("!\"air.arg_type_name\"") {
        new_body.push_str(", !\"air.arg_type_name\", !\"uint\"");
    }
    Some(format!("{}{}{}", &line[..open + 2], new_body, &line[close..]))
}

fn find_matching_paren_lf(text: &str, open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (offset, ch) in text[open..].char_indices() {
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

fn split_type_and_value_text(param: &str) -> Option<String> {
    let param = param.trim();
    if param.is_empty() {
        return None;
    }
    let mut dp = 0usize;
    let mut da = 0usize;
    let mut db = 0usize;
    let mut dk = 0usize;
    let mut last_ws = None;
    for (i, ch) in param.char_indices() {
        match ch {
            '(' => dp += 1,
            ')' => dp = dp.saturating_sub(1),
            '<' => da += 1,
            '>' => da = da.saturating_sub(1),
            '{' => db += 1,
            '}' => db = db.saturating_sub(1),
            '[' => dk += 1,
            ']' => dk = dk.saturating_sub(1),
            c if c.is_ascii_whitespace() && dp == 0 && da == 0 && db == 0 && dk == 0 => {
                last_ws = Some(i);
            }
            _ => {}
        }
    }
    let head = match last_ws {
        Some(ws) if param[ws..].trim().starts_with('%') => param[..ws].trim(),
        _ => param,
    };
    let mut ty = head;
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
                if let Some(before) = [
                    "dereferenceable_or_null",
                    "dereferenceable",
                    "align",
                    "captures",
                    "range",
                    "nofpclass",
                    "initializes",
                ]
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
            "readnone",
            "writable",
            "noalias",
            "signext",
            "zeroext",
            "returned",
            "immarg",
            "dead_on_unwind",
            "dead_on_return",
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
    Some(ty.to_string())
}

/// Normalize Apple AIR `ray_data` (`ptr addrspace(5)` or typed `T addrspace(5)*`) pointers in
/// linked intersection callbacks to thread/Private (`ptr` / `T*`, i.e. `addrspace(0)`) so they
/// match caller `alloca` payloads directly.
fn normalize_ray_data_addrspace5(ll: &str) -> String {
    if !ll.contains("addrspace(5)") {
        return ll.to_string();
    }
    let mut out = String::with_capacity(ll.len());
    for line in ll.lines() {
        let mut s = line
            .replace("ptr addrspace(5)", "ptr")
            .replace(" addrspace(5)*", "*");
        if s.contains("addrspacecast ") && s.contains(" to ") {
            let trimmed = s.trim_start();
            if let Some((_, rhs)) = trimmed.split_once(" = ") {
                if let Some(rest) = rhs.strip_prefix("addrspacecast ") {
                    if let Some((src, dst)) = rest.split_once(" to ") {
                        let dst_ty = dst.split(',').next().unwrap_or(dst).trim();
                        let src_is_as0 = !src.contains("addrspace(");
                        let dst_is_as0 = !dst_ty.contains("addrspace(");
                        if src_is_as0 && dst_is_as0 {
                            s = s.replacen("addrspacecast ", "bitcast ", 1);
                        }
                    }
                }
            }
        }
        out.push_str(&s);
        out.push('\n');
    }
    out
}

/// Promote `constant` (`ptr addrspace(2)` or typed `T addrspace(2)*`) attached-buffer parameters of
/// a linked intersection callback to `device` (`ptr addrspace(1)` / `T addrspace(1)*`) so they
/// carry `PhysicalStorageBuffer` device addresses across the callback call boundary without
/// disturbing loaded `ptr addrspace(2)` sampler handles.
fn normalize_callback_const_buffer_params(
    ll: &str,
    target_global: &str,
    const_param_indices: &HashSet<usize>,
) -> String {
    if const_param_indices.is_empty() || !ll.contains("addrspace(2)") {
        return ll.to_string();
    }
    let defined_globals: HashSet<String> = ll
        .lines()
        .filter_map(|raw_line| {
            let trimmed = raw_line.trim_start();
            trimmed
                .starts_with("define ")
                .then(|| definition_global(trimmed))
                .flatten()
        })
        .collect();
    let mut current = ll.to_string();
    let mut promoted_map: HashMap<String, HashSet<usize>> = HashMap::new();
    let mut queue: Vec<(String, HashSet<usize>)> =
        vec![(target_global.to_string(), const_param_indices.clone())];
    while let Some((func_global, indices)) = queue.pop() {
        let entry = promoted_map.entry(func_global.clone()).or_default();
        let new_indices: HashSet<usize> = indices.difference(entry).copied().collect();
        if new_indices.is_empty() {
            continue;
        }
        entry.extend(new_indices.iter().copied());
        let (next, discovered) = normalize_callback_const_buffer_params_once(
            &current,
            &func_global,
            &new_indices,
            &defined_globals,
        );
        current = next;
        for (callee, arg_idx) in discovered {
            queue.push((callee, HashSet::from([arg_idx])));
        }
    }
    current
}

fn normalize_callback_const_buffer_params_once(
    ll: &str,
    target_global: &str,
    const_param_indices: &HashSet<usize>,
    defined_globals: &HashSet<String>,
) -> (String, Vec<(String, usize)>) {
    let mut out = String::with_capacity(ll.len());
    let mut in_target = false;
    let mut promoted = HashSet::<String>::new();
    let mut discovered_callees: Vec<(String, usize)> = Vec::new();
    for raw_line in ll.lines() {
        let trimmed = raw_line.trim_start();
        if !in_target && trimmed.starts_with("define ") {
            if definition_global(trimmed).as_deref() == Some(target_global) {
                in_target = !trimmed.ends_with('}');
                promoted.clear();
                if let Some(at) = raw_line.find(target_global) {
                    if let Some(open_rel) = raw_line[at..].find('(') {
                        let open = at + open_rel;
                        if let Some(close) = find_matching_paren_lf(raw_line, open) {
                            let params_str = &raw_line[open + 1..close];
                            let mut rewritten_params = Vec::new();
                            for (pi, p) in split_top_level(params_str, ',').into_iter().enumerate() {
                                if const_param_indices.contains(&pi) {
                                    let p_trim = p.trim();
                                    let pname = value_operand(p_trim);
                                    if pname.starts_with('%') {
                                        promoted.insert(pname.to_string());
                                    }
                                    rewritten_params.push(
                                        p_trim
                                            .replacen("ptr addrspace(2)", "ptr addrspace(1)", 1)
                                            .replacen("addrspace(2)*", "addrspace(1)*", 1),
                                    );
                                } else {
                                    rewritten_params.push(p.trim().to_string());
                                }
                            }
                            out.push_str(&raw_line[..open + 1]);
                            out.push_str(&rewritten_params.join(", "));
                            out.push_str(&raw_line[close..]);
                            out.push('\n');
                            continue;
                        }
                    }
                }
            }
            out.push_str(raw_line);
            out.push('\n');
            continue;
        }
        if in_target {
            if trimmed == "}" {
                in_target = false;
                promoted.clear();
                out.push_str(raw_line);
                out.push('\n');
                continue;
            }
            let mut line = raw_line.to_string();
            let mut result_promoted = false;
            let mut any_promoted_used = false;
            for p in promoted.clone() {
                if (line.contains("addrspace(2)*") || line.contains("ptr addrspace(2)"))
                    && line_mentions_local(&line, &p)
                {
                    // Promote both opaque (`ptr addrspace(2) [attrs...] %p`) and typed
                    // (`T addrspace(2)* [attrs...] %p`, including pointer-to-pointer
                    // `U addrspace(1)* addrspace(2)* %p`) operands to `addrspace(1)`.
                    let rewritten = promote_as2_operand(&line, &p);
                    if rewritten != line {
                        any_promoted_used = true;
                        line = rewritten;
                        if let Some((_, rhs)) = trimmed.split_once(" = ") {
                            if rhs.starts_with("getelementptr ")
                                || rhs.starts_with("bitcast ")
                                || rhs.starts_with("select ")
                                || rhs.starts_with("phi ")
                            {
                                result_promoted = true;
                            }
                            if rhs.starts_with("bitcast ") {
                                if let Some(to_pos) = line.rfind(" to ") {
                                    if let Some(as2_rel) = line[to_pos..].rfind("addrspace(2)*") {
                                        let as2_pos = to_pos + as2_rel;
                                        line.replace_range(
                                            as2_pos..as2_pos + "addrspace(2)*".len(),
                                            "addrspace(1)*",
                                        );
                                    } else if line[to_pos..].contains("ptr addrspace(2)") {
                                        let dst = line[to_pos..]
                                            .replace("ptr addrspace(2)", "ptr addrspace(1)");
                                        line.replace_range(to_pos.., &dst);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if any_promoted_used {
                // If this line calls an internal helper defined in the same module with a
                // promoted parameter, queue that helper's matching parameter for promotion too.
                let rhs = trimmed
                    .split_once(" = ")
                    .map(|(_, r)| r.trim_start())
                    .unwrap_or(trimmed);
                if rhs.starts_with("call ")
                    || rhs.starts_with("tail call ")
                    || rhs.starts_with("musttail call ")
                    || rhs.starts_with("notail call ")
                {
                    if let Some(at_pos) = rhs.find('@') {
                        if let Some(open_rel) = rhs[at_pos..].find('(') {
                            let open = at_pos + open_rel;
                            let callee = rhs[at_pos..open].trim();
                            if defined_globals.contains(callee) {
                                if let Some(close) = find_matching_paren_lf(rhs, open) {
                                    let args_str = &rhs[open + 1..close];
                                    for (ai, arg) in
                                        split_top_level(args_str, ',').into_iter().enumerate()
                                    {
                                        let aval = value_operand(arg.trim());
                                        if promoted.contains(aval) {
                                            discovered_callees.push((callee.to_string(), ai));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if result_promoted {
                if let Some((lhs, _)) = trimmed.split_once(" = ") {
                    let res = lhs.trim();
                    if res.starts_with('%') {
                        promoted.insert(res.to_string());
                    }
                }
            }
            out.push_str(&line);
            out.push('\n');
            continue;
        }
        out.push_str(raw_line);
        out.push('\n');
    }
    (out, discovered_callees)
}

fn line_mentions_local(line: &str, local: &str) -> bool {
    let bytes = line.as_bytes();
    let mut off = 0usize;
    while let Some(rel) = line[off..].find(local) {
        let pos = off + rel;
        let end = pos + local.len();
        let before_ok = pos == 0
            || !matches!(bytes[pos - 1], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'.' | b'-');
        let after_ok = end == bytes.len()
            || !matches!(bytes[end], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'.' | b'-');
        if before_ok && after_ok {
            return true;
        }
        off = pos + 1;
    }
    false
}

/// Replace the `addrspace(2)*` or opaque `ptr addrspace(2)` immediately preceding a promoted
/// pointer operand `%p` (allowing parameter attributes like `noundef align 16 dereferenceable(4864)`
/// between the type and `%p`) with `addrspace(1)*` / `ptr addrspace(1)`.
fn promote_as2_operand(line: &str, local: &str) -> String {
    let mut out = line.to_string();
    let mut search = 0usize;
    while let Some(rel) = out[search..].find(local) {
        let pos = search + rel;
        let end = pos + local.len();
        let b = out.as_bytes();
        let before_ok = pos == 0
            || !matches!(b[pos - 1], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'.' | b'-');
        let after_ok = end == b.len()
            || !matches!(b[end], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'.' | b'-');
        if !before_ok || !after_ok {
            search = pos + 1;
            continue;
        }
        // Look backward to the nearest operand delimiter (`,`, `=`, or unmatched `(` at depth 0),
        // skipping balanced `(...)` groups such as `dereferenceable(4864)` and `addrspace(2)`.
        let mut paren_depth = 0usize;
        let mut seg_start = 0usize;
        for i in (0..pos).rev() {
            match b[i] {
                b')' => paren_depth += 1,
                b'(' => {
                    if paren_depth == 0 {
                        seg_start = i + 1;
                        break;
                    }
                    paren_depth -= 1;
                }
                b',' | b'=' if paren_depth == 0 => {
                    seg_start = i + 1;
                    break;
                }
                _ => {}
            }
        }
        if let Some(as2_rel) = out[seg_start..pos].rfind("addrspace(2)*") {
            let as2_pos = seg_start + as2_rel;
            out.replace_range(as2_pos..as2_pos + "addrspace(2)*".len(), "addrspace(1)*");
            search = end;
            continue;
        }
        if let Some(as2_rel) = out[seg_start..pos].rfind("ptr addrspace(2)") {
            let as2_pos = seg_start + as2_rel;
            out.replace_range(
                as2_pos..as2_pos + "ptr addrspace(2)".len(),
                "ptr addrspace(1)",
            );
            search = end;
            continue;
        }
        search = end;
    }
    out
}

fn extract_return_type_text(before_at: &str) -> Result<String, String> {
    let mut s = before_at.trim();
    if let Some(rest) = s.strip_prefix("define ") {
        s = rest.trim_start();
    }
    let keywords = [
        "private",
        "internal",
        "available_externally",
        "linkonce",
        "weak",
        "common",
        "appending",
        "extern_weak",
        "linkonce_odr",
        "weak_odr",
        "external",
        "dso_local",
        "dso_preemptable",
        "local_unnamed_addr",
        "unnamed_addr",
        "hidden",
        "protected",
        "default",
        "ccc",
        "fastcc",
        "coldcc",
        "spir_func",
        "spir_kernel",
        "air_kernel",
        "noundef",
        "zeroext",
        "signext",
        "inreg",
        "noalias",
    ];
    loop {
        let mut advanced = false;
        for kw in keywords {
            if let Some(rest) = s.strip_prefix(kw) {
                if rest.starts_with(char::is_whitespace) {
                    s = rest.trim_start();
                    advanced = true;
                    break;
                }
            }
        }
        if !advanced {
            break;
        }
    }
    if s.is_empty() {
        return Err(format!("empty return type in header: {before_at}"));
    }
    Ok(s.to_string())
}

fn parse_callback_signature(
    module_ll: &str,
    global: &str,
) -> Result<(String, Vec<String>), String> {
    for line in module_ll.lines() {
        let trimmed = line.trim_start();
        if !trimmed.starts_with("define ") {
            continue;
        }
        if definition_global(trimmed).as_deref() != Some(global) {
            continue;
        }
        let at = trimmed
            .find(global)
            .ok_or_else(|| format!("malformed definition header for {global}"))?;
        let before = trimmed[..at].trim_end();
        let return_type = extract_return_type_text(before)?;
        let open = trimmed[at..]
            .find('(')
            .map(|o| at + o)
            .ok_or_else(|| format!("missing '(' in definition header of {global}"))?;
        let close = find_matching_paren_lf(trimmed, open)
            .ok_or_else(|| format!("missing ')' in definition header of {global}"))?;
        let params_str = trimmed[open + 1..close].trim();
        let mut param_types = Vec::new();
        if !params_str.is_empty() {
            for p in split_top_level(params_str, ',') {
                let ty = split_type_and_value_text(p)
                    .ok_or_else(|| format!("cannot parse param type {p:?} in {global}"))?;
                param_types.push(ty);
            }
        }
        return Ok((return_type, param_types));
    }
    Err(format!(
        "runtime intersection function {global} is not defined in its linked module"
    ))
}

fn decode_callback_param_roles(
    module_ll: &str,
    symbol: &str,
    kind: IntersectionFunctionKind,
    param_types: &[String],
) -> (Vec<crate::native::ray_query_air::CallbackParamRole>, Option<u32>) {
    use crate::native::ray_query_air::CallbackParamRole as Role;

    // Collect metadata nodes so we can scope role lookup strictly to the `!air.intersection`
    // entry for `symbol` (preventing cross-contamination in single-MTLLibrary modules with
    // multiple intersection functions).
    let mut md_nodes = HashMap::<u32, &str>::new();
    let mut isect_roots = Vec::<u32>::new();
    let parse_refs = |body: &str| -> Vec<u32> {
        body.split(',')
            .filter_map(|p| {
                p.trim()
                    .strip_prefix('!')
                    .and_then(|d| d.trim_end_matches('}').trim().parse::<u32>().ok())
            })
            .collect()
    };
    for line in module_ll.lines() {
        let trimmed = line.trim();
        let Some((lhs, rhs)) = trimmed.split_once(" = ") else {
            continue;
        };
        let Some(body) = rhs
            .trim()
            .strip_prefix("!{")
            .and_then(|s| s.strip_suffix('}'))
        else {
            continue;
        };
        if let Some(id) = lhs.trim().strip_prefix('!').and_then(|d| d.parse::<u32>().ok()) {
            md_nodes.insert(id, body);
        } else if lhs.trim() == "!air.intersection" {
            isect_roots.extend(parse_refs(body));
        }
    }
    let sym_global = llvm_global(symbol).ok();
    let mut scoped_param_bodies: Vec<&str> = Vec::new();
    if let Some(ref global) = sym_global {
        for root_id in isect_roots {
            let Some(&root_body) = md_nodes.get(&root_id) else {
                continue;
            };
            let matches_sym = root_body
                .find('@')
                .and_then(|at| {
                    let end = llvm_metadata_global_end(root_body, at).unwrap_or(root_body.len());
                    Some(&root_body[at..end])
                })
                .is_some_and(|tok| tok == global.as_str());
            if !matches_sym {
                continue;
            }
            let refs = parse_refs(root_body);
            // `!14 = !{ptr @fn, !outputs, !inputs, ...}` -> inputs list is the 2nd ref.
            if let Some(&in_list_id) = refs.get(1) {
                if let Some(&in_list_body) = md_nodes.get(&in_list_id) {
                    for pref in parse_refs(in_list_body) {
                        if let Some(&pbody) = md_nodes.get(&pref) {
                            scoped_param_bodies.push(pbody);
                        }
                    }
                }
            }
            break;
        }
    }

    let role_matches_param_type = |role: Role, ty: &str| -> bool {
        let t = ty.trim();
        match role {
            Role::Origin
            | Role::WorldOrigin
            | Role::Direction
            | Role::WorldDirection
            | Role::ObjectToWorldCol(_)
            | Role::WorldToObjectCol(_) => t == "<3 x float>",
            Role::MinDistance
            | Role::MaxDistance
            | Role::CandidateDistance
            | Role::CurveParameter => t == "float",
            Role::Barycentrics => t == "<2 x float>",
            Role::FrontFacing => t == "i1",
            Role::PrimitiveId | Role::GeometryId | Role::InstanceId | Role::UserInstanceId => {
                t == "i32"
            }
            Role::PayloadPtr
            | Role::UserDataPtr
            | Role::AttachedBuffer(_)
            | Role::AttachedVft(_)
            | Role::PrimitiveDataPtr => t.starts_with("ptr") || t.ends_with('*'),
            Role::ZeroFallback => true,
        }
    };

    let extract_location_index = |body: &str| -> Option<u32> {
        let marker = "!\"air.location_index\"";
        let pos = body.find(marker)?;
        let rest = body[pos + marker.len()..].trim_start();
        let rest = rest.strip_prefix(',')?.trim_start();
        let tok = rest.split(',').next()?.trim();
        tok.strip_prefix("i32 ")?.trim().parse::<u32>().ok()
    };
    let extract_arg_type_size = |body: &str| -> Option<u32> {
        let marker = "!\"air.arg_type_size\"";
        let pos = body.find(marker)?;
        let rest = body[pos + marker.len()..].trim_start();
        let rest = rest.strip_prefix(',')?.trim_start();
        let tok = rest.split(',').next()?.trim();
        tok.strip_prefix("i32 ")?.trim().parse::<u32>().ok()
    };

    // First look for AIR parameter role metadata (`!{i32 idx, !"air.<role>", ...}`).
    let mut by_idx: HashMap<usize, Role> = HashMap::new();
    let mut payload_size: Option<u32> = None;
    let candidate_bodies: Vec<&str> = if !scoped_param_bodies.is_empty() {
        scoped_param_bodies
    } else {
        md_nodes.values().copied().collect()
    };
    for body in candidate_bodies {
        let Some(first) = body.split(',').next() else {
            continue;
        };
        let Some(idx) = first
            .trim()
            .strip_prefix("i32 ")
            .and_then(|s| s.trim().parse::<usize>().ok())
        else {
            continue;
        };
        if idx >= param_types.len() {
            continue;
        }
        let role = if body.contains("!\"air.world_space_origin\"") {
            Some(Role::WorldOrigin)
        } else if body.contains("!\"air.origin\"") || body.contains("!\"air.ray_origin\"") {
            Some(Role::Origin)
        } else if body.contains("!\"air.world_space_direction\"") {
            Some(Role::WorldDirection)
        } else if body.contains("!\"air.direction\"") || body.contains("!\"air.ray_direction\"") {
            Some(Role::Direction)
        } else if body.contains("!\"air.min_distance\"") {
            Some(Role::MinDistance)
        } else if body.contains("!\"air.distance\"") {
            if kind == IntersectionFunctionKind::Curve {
                Some(Role::CandidateDistance)
            } else {
                Some(Role::MaxDistance)
            }
        } else if body.contains("!\"air.max_distance\"") {
            Some(Role::MaxDistance)
        } else if body.contains("!\"air.barycentric_coord\"")
            || body.contains("!\"air.barycentrics\"")
        {
            Some(Role::Barycentrics)
        } else if body.contains("!\"air.front_facing\"") {
            Some(Role::FrontFacing)
        } else if body.contains("!\"air.primitive_id\"") {
            Some(Role::PrimitiveId)
        } else if body.contains("!\"air.geometry_id\"")
            || body.contains("!\"air.geometry_intersection_function_table_offset\"")
        {
            Some(Role::GeometryId)
        } else if body.contains("!\"air.user_instance_id\"") {
            Some(Role::UserInstanceId)
        } else if body.contains("!\"air.instance_id\"") {
            Some(Role::InstanceId)
        } else if body.contains("!\"air.payload\"") || body.contains("!\"air.ray_data\"") {
            Some(Role::PayloadPtr)
        } else if body.contains("!\"air.primitive_data\"") {
            Some(Role::PrimitiveDataPtr)
        } else if body.contains("!\"air.visible_function_table\"") {
            extract_location_index(body).map(Role::AttachedVft)
        } else if body.contains("!\"air.indirect_buffer\"") || body.contains("!\"air.buffer\"") {
            extract_location_index(body).map(Role::AttachedBuffer)
        } else if body.contains("!\"air.user_data\"") || body.contains("!\"air.geometry_data\"") {
            Some(Role::UserDataPtr)
        } else if body.contains("!\"air.curve_parameter\"") {
            Some(Role::CurveParameter)
        } else {
            None
        };
        if let Some(r) = role {
            if role_matches_param_type(r, &param_types[idx]) {
                let inserted = by_idx.entry(idx).or_insert(r);
                if *inserted == Role::PayloadPtr && payload_size.is_none() {
                    payload_size = extract_arg_type_size(body);
                }
            }
        }
    }

    // Fill any unannotated parameters using standard Metal intersection signature conventions.
    let mut vec3_seen = 0u8;
    let mut f32_seen = 0u8;
    let mut i32_seen = 0u8;
    let mut out = Vec::with_capacity(param_types.len());
    for (idx, ty) in param_types.iter().enumerate() {
        if let Some(&r) = by_idx.get(&idx) {
            out.push(r);
            continue;
        }
        let t = ty.trim();
        let inferred = if t == "<3 x float>" {
            let r = match vec3_seen {
                0 => Role::Origin,
                1 => Role::Direction,
                2..=5 => Role::ObjectToWorldCol(vec3_seen - 2),
                6..=9 => Role::WorldToObjectCol(vec3_seen - 6),
                _ => Role::ZeroFallback,
            };
            vec3_seen = vec3_seen.saturating_add(1);
            r
        } else if t == "float" {
            let r = match f32_seen {
                0 => Role::MinDistance,
                1 => Role::MaxDistance,
                _ => Role::ZeroFallback,
            };
            f32_seen = f32_seen.saturating_add(1);
            r
        } else if t == "<2 x float>" && kind == IntersectionFunctionKind::TriangleAnyHit {
            Role::Barycentrics
        } else if t == "i1" && kind == IntersectionFunctionKind::TriangleAnyHit {
            Role::FrontFacing
        } else if t == "i32" {
            let r = match i32_seen {
                0 => Role::PrimitiveId,
                1 => Role::GeometryId,
                2 => Role::InstanceId,
                3 => Role::UserInstanceId,
                _ => Role::ZeroFallback,
            };
            i32_seen = i32_seen.saturating_add(1);
            r
        } else if t == "ptr" || t == "ptr addrspace(0)" {
            Role::PayloadPtr
        } else if t.starts_with("ptr addrspace(") {
            Role::UserDataPtr
        } else {
            Role::ZeroFallback
        };
        out.push(inferred);
    }
    (out, payload_size)
}

fn normalized_function_blocks(module_ll: &str) -> HashMap<String, String> {
    let mut blocks = HashMap::new();
    let mut current: Option<(String, Vec<String>)> = None;
    for line in module_ll.lines() {
        let trimmed = line.trim();
        if current.is_none() {
            if let Some(global) = definition_global(trimmed) {
                if trimmed.ends_with('}') {
                    blocks.insert(global, trimmed.to_string());
                } else {
                    current = Some((global, vec![trimmed.to_string()]));
                }
            }
            continue;
        }
        if let Some((global, mut lines)) = current.take() {
            if !trimmed.is_empty() {
                lines.push(trimmed.to_string());
            }
            if trimmed == "}" {
                blocks.insert(global, lines.join("\n"));
            } else {
                current = Some((global, lines));
            }
        }
    }
    blocks
}

fn strip_matching_defined_functions(
    output_ll: &str,
    dependency_ll: &str,
) -> Result<String, String> {
    let existing = normalized_function_blocks(output_ll);
    let dep_blocks = normalized_function_blocks(dependency_ll);
    let mut skip_globals = HashSet::<String>::new();
    for (global, dep_body) in &dep_blocks {
        let header = dep_body.lines().next().unwrap_or("");
        let at = header.find(global.as_str()).unwrap_or(0);
        let is_local = header[..at]
            .split_whitespace()
            .any(|tok| matches!(tok, "internal" | "private"));
        if is_local {
            continue;
        }
        if let Some(existing_body) = existing.get(global) {
            if existing_body != dep_body {
                return Err(format!(
                    "runtime visible function {global} conflicts with existing definition in entry module"
                ));
            }
            skip_globals.insert(global.clone());
        }
    }
    if skip_globals.is_empty() {
        return Ok(dependency_ll.to_string());
    }
    let mut filtered = String::with_capacity(dependency_ll.len());
    let mut skipping = false;
    for line in dependency_ll.lines() {
        let trimmed = line.trim();
        if !skipping {
            if let Some(global) = definition_global(trimmed) {
                if skip_globals.contains(&global) {
                    if !trimmed.ends_with('}') {
                        skipping = true;
                    }
                    continue;
                }
            }
            filtered.push_str(line);
            filtered.push('\n');
        } else if trimmed == "}" {
            skipping = false;
        }
    }
    Ok(filtered)
}

fn discover_visible_function_table_bindings(
    entry_ll: &str,
    stage: crate::passes::Stage,
) -> Vec<RuntimeVisibleFunctionTableBinding> {
    let mut bindings: Vec<RuntimeVisibleFunctionTableBinding> = match stage {
        crate::passes::Stage::Kernel => crate::meta::parse_air_kernel_meta(entry_ll)
            .map(|m| {
                m.roles
                    .into_iter()
                    .filter_map(|(param_index, role)| match role {
                        crate::meta::KernRole::VisibleFunctionTable(metal_index) => {
                            Some(RuntimeVisibleFunctionTableBinding {
                                param_index,
                                metal_index,
                            })
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        crate::passes::Stage::Object => crate::meta::parse_air_object_meta(entry_ll)
            .map(|m| {
                m.roles
                    .into_iter()
                    .filter_map(|(param_index, role)| match role {
                        crate::meta::KernRole::VisibleFunctionTable(metal_index) => {
                            Some(RuntimeVisibleFunctionTableBinding {
                                param_index,
                                metal_index,
                            })
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        crate::passes::Stage::Mesh => crate::meta::parse_air_mesh_meta(entry_ll)
            .map(|m| {
                m.roles
                    .into_iter()
                    .filter_map(|(param_index, role)| match role {
                        crate::meta::KernRole::VisibleFunctionTable(metal_index) => {
                            Some(RuntimeVisibleFunctionTableBinding {
                                param_index,
                                metal_index,
                            })
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        crate::passes::Stage::Vertex => crate::meta::parse_air_vertex_meta(entry_ll)
            .map(|m| {
                m.roles
                    .into_iter()
                    .filter_map(|(param_index, role)| match role {
                        crate::meta::VertRole::VisibleFunctionTable(metal_index) => {
                            Some(RuntimeVisibleFunctionTableBinding {
                                param_index,
                                metal_index,
                            })
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        crate::passes::Stage::Fragment => crate::meta::parse_air_fragment_meta(entry_ll)
            .map(|m| {
                m.roles
                    .into_iter()
                    .filter_map(|(param_index, role)| match role {
                        crate::meta::FragRole::VisibleFunctionTable(metal_index) => {
                            Some(RuntimeVisibleFunctionTableBinding {
                                param_index,
                                metal_index,
                            })
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default(),
    };
    bindings.sort_by_key(|b| b.param_index);
    bindings
}

fn rewrite_vft_metadata_line(
    line: &str,
    table_param_indices: &HashSet<u32>,
) -> Option<String> {
    let open = line.find("!{")?;
    let close = line.rfind('}')?;
    if close <= open + 2 {
        return None;
    }
    let body = &line[open + 2..close];
    let first_field = body.split(',').next()?.trim();
    let param_idx: u32 = first_field.strip_prefix("i32 ")?.trim().parse().ok()?;
    if !table_param_indices.contains(&param_idx) {
        return None;
    }
    let mut new_body = body
        .replace("!\"air.visible_function_table\"", "!\"air.buffer\"")
        .replace("!\"visible_function_table\"", "!\"uint\"");
    if !new_body.contains("!\"air.read\"")
        && !new_body.contains("!\"air.write\"")
        && !new_body.contains("!\"air.read_write\"")
    {
        new_body.push_str(", !\"air.read\"");
    }
    if !new_body.contains("!\"air.address_space\"") {
        new_body.push_str(", !\"air.address_space\", i32 1");
    }
    if !new_body.contains("!\"air.arg_type_size\"") {
        new_body.push_str(", !\"air.arg_type_size\", i32 4");
    }
    if !new_body.contains("!\"air.arg_type_align_size\"") {
        new_body.push_str(", !\"air.arg_type_align_size\", i32 4");
    }
    if !new_body.contains("!\"air.arg_type_name\"") {
        new_body.push_str(", !\"air.arg_type_name\", !\"uint\"");
    }
    Some(format!("{}{}{}", &line[..open + 2], new_body, &line[close..]))
}

fn propagate_runtime_vft_flow(
    ll: &str,
    signatures: &HashMap<String, FunctionSignature>,
    table_params: &mut HashSet<(String, usize)>,
    ptr_params: &mut HashSet<(String, usize)>,
) -> Result<(), String> {
    loop {
        let mut changed = false;
        let mut current = None::<String>;
        let mut tables = HashSet::<String>::new();
        let mut pointers = HashSet::<String>::new();
        for line in ll.lines() {
            let trimmed = line.trim_start();
            if let Some(global) = definition_global(trimmed) {
                current = Some(global.clone());
                tables.clear();
                pointers.clear();
                let sig = signatures
                    .get(&global)
                    .ok_or_else(|| format!("missing parsed signature for {global}"))?;
                for (ordinal, param) in sig.parameters.iter().enumerate() {
                    if table_params.contains(&(global.clone(), ordinal)) {
                        tables.insert(param.clone());
                    }
                    if ptr_params.contains(&(global.clone(), ordinal)) {
                        pointers.insert(param.clone());
                    }
                }
                continue;
            }
            if trimmed == "}" {
                current = None;
                continue;
            }
            if current.is_none() {
                continue;
            }
            if let Some((result, instruction)) = trimmed.split_once(" = ") {
                let result = result.trim();
                if instruction.contains("@air.get_function_pointer_visible_function_table(") {
                    let arguments = call_arguments(instruction)?;
                    if arguments.first().is_some_and(|a| {
                        let v = value_operand(a);
                        tables.contains(v) || v.starts_with('%')
                    }) {
                        pointers.insert(result.to_string());
                    }
                } else if instruction.starts_with("bitcast ")
                    || instruction.starts_with("addrspacecast ")
                {
                    if let Some(source) = cast_source_value(instruction) {
                        if pointers.contains(source) {
                            pointers.insert(result.to_string());
                        }
                    }
                } else if instruction.starts_with("phi ") || instruction.starts_with("select ") {
                    if pointers.iter().any(|p| contains_llvm_value(instruction, p)) {
                        pointers.insert(result.to_string());
                    }
                }
            }
            let Some((callee, _, _, arguments)) = named_call(trimmed) else {
                continue;
            };
            let Some(callee_sig) = signatures.get(callee) else {
                continue;
            };
            for (ordinal, argument) in arguments
                .iter()
                .take(callee_sig.parameters.len())
                .enumerate()
            {
                let value = value_operand(argument);
                if tables.contains(value)
                    && table_params.insert((callee.to_string(), ordinal))
                {
                    changed = true;
                }
                if pointers.contains(value)
                    && ptr_params.insert((callee.to_string(), ordinal))
                {
                    changed = true;
                }
            }
        }
        if !changed {
            return Ok(());
        }
    }
}

fn runtime_ptr_handle_param(ordinal: usize, signature: &FunctionSignature) -> String {
    let base = format!("%m2v.vft.param{ordinal}.hdl");
    if !signature.parameters.contains(&base) {
        return base;
    }
    for suffix in 1usize.. {
        let candidate = format!("{base}.{suffix}");
        if !signature.parameters.contains(&candidate) {
            return candidate;
        }
    }
    unreachable!()
}

fn runtime_ptr_param_ordinals(
    ptr_params: &HashSet<(String, usize)>,
    global: &str,
) -> Vec<usize> {
    let mut ordinals: Vec<usize> = ptr_params
        .iter()
        .filter_map(|(f, o)| (f == global).then_some(*o))
        .collect();
    ordinals.sort_unstable();
    ordinals
}

fn append_runtime_ptr_handle_params(
    line: &str,
    global: &str,
    signatures: &HashMap<String, FunctionSignature>,
    ptr_params: &HashSet<(String, usize)>,
) -> Result<String, String> {
    let ordinals = runtime_ptr_param_ordinals(ptr_params, global);
    if ordinals.is_empty() {
        return Ok(line.to_string());
    }
    let sig = signatures
        .get(global)
        .ok_or_else(|| format!("missing parsed signature for {global}"))?;
    let at = line
        .find(global)
        .ok_or_else(|| format!("definition line does not contain {global}"))?;
    let open = line[at + global.len()..]
        .find('(')
        .map(|o| o + at + global.len())
        .ok_or_else(|| format!("definition {global} has no parameter list"))?;
    let close = matching_paren(line, open)
        .ok_or_else(|| format!("multiline definition parameters for {global} are unsupported"))?;
    let additions = ordinals
        .into_iter()
        .map(|o| format!("i32 {}", runtime_ptr_handle_param(o, sig)))
        .collect::<Vec<_>>()
        .join(", ");
    let sep = if line[open + 1..close].trim().is_empty() {
        ""
    } else {
        ", "
    };
    Ok(format!(
        "{}{}{}{}",
        &line[..close],
        sep,
        additions,
        &line[close..]
    ))
}

fn append_runtime_ptr_handle_args(
    line: &str,
    caller: &str,
    signatures: &HashMap<String, FunctionSignature>,
    ptr_params: &HashSet<(String, usize)>,
    ptr_handles: &HashMap<String, String>,
) -> Result<Option<String>, String> {
    let Some((callee, open, close, arguments)) = named_call(line) else {
        return Ok(None);
    };
    let ordinals = runtime_ptr_param_ordinals(ptr_params, callee);
    if ordinals.is_empty() || !signatures.contains_key(callee) {
        return Ok(None);
    }
    let mut additions = Vec::new();
    for ordinal in ordinals {
        let arg = arguments.get(ordinal).ok_or_else(|| {
            format!("call from {caller} to {callee} omits runtime VFT pointer param {ordinal}")
        })?;
        let val = value_operand(arg);
        let hdl = if val == "null" {
            "0".to_string()
        } else {
            ptr_handles.get(val).cloned().ok_or_else(|| {
                format!("call from {caller} to {callee} passes untraced VFT pointer param {ordinal}: {val}")
            })?
        };
        additions.push(format!("i32 {hdl}"));
    }
    let sep = if line[open + 1..close].trim().is_empty() {
        ""
    } else {
        ", "
    };
    Ok(Some(format!(
        "{}{}{}{}",
        &line[..close],
        sep,
        additions.join(", "),
        &line[close..]
    )))
}

fn resolve_ptr_handle_operand(
    val: &str,
    ptr_handles: &HashMap<String, String>,
    symbol_to_handle: &HashMap<String, u32>,
) -> Option<(String, bool)> {
    if let Some(hdl) = ptr_handles.get(val) {
        return Some((hdl.clone(), true));
    }
    if val == "null" {
        return Some(("0".to_string(), false));
    }
    if val.starts_with('@') {
        if let Ok(sym) = decode_llvm_global(val) {
            if let Some(&id) = symbol_to_handle.get(&sym) {
                return Some((id.to_string(), true));
            }
        }
    }
    None
}

fn rewrite_runtime_vft_select(
    instruction: &str,
    ptr_handles: &HashMap<String, String>,
    symbol_to_handle: &HashMap<String, u32>,
    counter: &mut usize,
) -> Option<(String, String)> {
    let rest = instruction.strip_prefix("select ")?;
    let parts = split_top_level(rest, ',');
    if parts.len() != 3 {
        return None;
    }
    let (ht, t_tracked) =
        resolve_ptr_handle_operand(value_operand(parts[1]), ptr_handles, symbol_to_handle)?;
    let (hf, f_tracked) =
        resolve_ptr_handle_operand(value_operand(parts[2]), ptr_handles, symbol_to_handle)?;
    if !t_tracked && !f_tracked {
        return None;
    }
    let id = *counter;
    *counter += 1;
    let hdl = format!("%m2v.vft.sel.{id}");
    let line = format!("{hdl} = select {}, i32 {ht}, i32 {hf}", parts[0].trim());
    Some((hdl, line))
}

fn rewrite_runtime_vft_phi(
    instruction: &str,
    ptr_handles: &HashMap<String, String>,
    symbol_to_handle: &HashMap<String, u32>,
    counter: &mut usize,
) -> Option<(String, String)> {
    let first_bracket = instruction.find('[')?;
    let arms = split_top_level(&instruction[first_bracket..], ',');
    let mut new_arms = Vec::with_capacity(arms.len());
    let mut any_tracked = false;
    for arm in arms {
        let arm = arm.trim().strip_prefix('[')?.strip_suffix(']')?.trim();
        let (val_part, label_part) = arm.split_once(',')?;
        let (h, tracked) =
            resolve_ptr_handle_operand(val_part.trim(), ptr_handles, symbol_to_handle)?;
        any_tracked |= tracked;
        new_arms.push(format!("[ {h}, {} ]", label_part.trim()));
    }
    if !any_tracked {
        return None;
    }
    let id = *counter;
    *counter += 1;
    let hdl = format!("%m2v.vft.phi.{id}");
    let line = format!("{hdl} = phi i32 {}", new_arms.join(", "));
    Some((hdl, line))
}

fn llvm_zero_literal(ty: &str) -> &'static str {
    let ty = ty.trim();
    if ty == "i1" {
        "false"
    } else if ty.starts_with('i') && ty[1..].bytes().all(|b| b.is_ascii_digit()) {
        "0"
    } else if matches!(ty, "half" | "bfloat" | "float" | "double") {
        "0.0"
    } else if ty == "ptr" || ty.starts_with("ptr ") {
        "null"
    } else {
        "zeroinitializer"
    }
}

/// Emit a bounded `OpSwitch` dispatcher with safe zero/no-op default handling for null (0) or
/// out-of-bounds runtime handles (never emits `unreachable`).
fn runtime_vft_dispatcher_definition(
    name: &str,
    entries: &[&LinkedFunction],
    return_type: &str,
    argument_types: &[String],
) -> Result<String, String> {
    let global = llvm_global(name)?;
    let parameters = argument_types
        .iter()
        .enumerate()
        .map(|(index, ty)| format!("{ty} %arg{index}"))
        .collect::<Vec<_>>();
    let forwarded = argument_types
        .iter()
        .enumerate()
        .map(|(index, ty)| format!("{ty} %arg{index}"))
        .collect::<Vec<_>>()
        .join(", ");
    let parameter_separator = if parameters.is_empty() { "" } else { ", " };
    let mut output = format!(
        "define internal {return_type} {global}(i32 %metal2vulkan_handle{}{}) {{\nentry:\n  switch i32 %metal2vulkan_handle, label %default [",
        parameter_separator,
        parameters.join(", ")
    );
    for entry in entries {
        output.push_str(&format!(
            " i32 {}, label %case_{}",
            entry.index, entry.index
        ));
    }
    output.push_str(" ]\n\n");
    let is_void = return_type == "void";
    for entry in entries {
        output.push_str(&format!("case_{}:\n", entry.index));
        let target = llvm_global(&entry.symbol)?;
        if is_void {
            output.push_str(&format!(
                "  call void {target}({forwarded})\n  ret void\n\n"
            ));
        } else {
            output.push_str(&format!(
                "  %result_{} = call {return_type} {target}({forwarded})\n  br label %exit\n\n",
                entry.index
            ));
        }
    }
    if is_void {
        output.push_str("default:\n  ret void\n}\n");
    } else {
        let zero = llvm_zero_literal(return_type);
        output.push_str("default:\n  br label %exit\n\nexit:\n  %result = phi ");
        output.push_str(return_type);
        output.push(' ');
        for entry in entries {
            output.push_str(&format!(
                "[ %result_{}, %case_{} ], ",
                entry.index, entry.index
            ));
        }
        output.push_str(&format!("[ {zero}, %default ]\n  ret {return_type} %result\n}}\n"));
    }
    Ok(output)
}

fn null_pointer_comparison(instruction: &str) -> Option<(&str, bool)> {
    let (equal_to_null, operands) = if let Some(operands) = instruction.strip_prefix("icmp eq ") {
        (true, operands)
    } else {
        (false, instruction.strip_prefix("icmp ne ")?)
    };
    let operands = split_top_level(operands, ',');
    if operands.len() != 2 {
        return None;
    }
    let left = value_operand(operands[0]);
    let right = value_operand(operands[1]);
    match (left, right) {
        (pointer, "null") if pointer.starts_with('%') => Some((pointer, equal_to_null)),
        ("null", pointer) if pointer.starts_with('%') => Some((pointer, equal_to_null)),
        _ => None,
    }
}

fn opaque_sentinel_comparison(instruction: &str) -> Option<(&str, bool)> {
    let (equal_to_sentinel, operands) = if let Some(operands) = instruction.strip_prefix("icmp eq ")
    {
        (true, operands)
    } else {
        (false, instruction.strip_prefix("icmp ne ")?)
    };
    let operands = split_top_level(operands, ',');
    if operands.len() != 2 {
        return None;
    }
    let left = value_operand(operands[0]);
    let right = value_operand(operands[1]);
    match (left, right) {
        (integer, "1") if integer.starts_with('%') => Some((integer, equal_to_sentinel)),
        ("1", integer) if integer.starts_with('%') => Some((integer, equal_to_sentinel)),
        _ => None,
    }
}

fn authored_null_comparison(
    result: &str,
    table: &LinkedFunctionTable,
    index: &str,
    equal_to_null: bool,
    counter: &mut usize,
    module: &str,
) -> Result<String, String> {
    if let Some(index) = integer_operand(index) {
        let populated = table.entries.iter().any(|entry| entry.index == index);
        return Ok(format!(
            "{result} = or i1 false, {}",
            populated != equal_to_null
        ));
    }
    if !index.trim_start().starts_with("i32 ") {
        return Err(format!(
            "linked visible function table parameter {} has a non-i32 slot operand {index:?}",
            table.parameter_index
        ));
    }
    let slot = value_operand(index);
    let mut lines = Vec::new();
    let mut present = None::<String>;
    for entry in &table.entries {
        let comparison = fresh_presence_value(module, counter);
        lines.push(format!(
            "{comparison} = icmp eq i32 {slot}, {}",
            entry.index
        ));
        present = Some(if let Some(previous) = present {
            let combined = fresh_presence_value(module, counter);
            lines.push(format!("{combined} = or i1 {previous}, {comparison}"));
            combined
        } else {
            comparison
        });
    }
    let present = present.unwrap_or_else(|| "false".into());
    if equal_to_null {
        lines.push(format!("{result} = xor i1 {present}, true"));
    } else {
        lines.push(format!("{result} = or i1 {present}, false"));
    }
    Ok(lines.join("\n"))
}

fn fresh_presence_value(module: &str, counter: &mut usize) -> String {
    loop {
        let value = format!("%metal2vulkan.table.present.{}", *counter);
        *counter += 1;
        if !contains_llvm_value(module, &value) {
            return value;
        }
    }
}

fn contains_llvm_value(text: &str, value: &str) -> bool {
    text.match_indices(value).any(|(start, _)| {
        let end = start + value.len();
        let is_boundary = |byte: Option<&u8>| {
            byte.is_none_or(|byte| {
                !byte.is_ascii_alphanumeric() && !matches!(byte, b'_' | b'.' | b'$' | b'-')
            })
        };
        is_boundary(
            start
                .checked_sub(1)
                .and_then(|index| text.as_bytes().get(index)),
        ) && is_boundary(text.as_bytes().get(end))
    })
}

/// Append executable linkage content without importing a second module's numeric metadata arena.
///
/// LLVM metadata ids and attribute-group ids are module-local. Concatenating their definitions
/// would allow a helper's `!0`/`#0` to replace the entry module's stage metadata or attributes.
/// The sampler-state root is reconstructed from dependency globals with fresh node IDs.
fn append_dependency_module(output: &mut String, module: &str) -> Result<(), String> {
    let samplers = static_sampler_metadata_globals(module)?;
    let mut renames = HashMap::<String, String>::new();
    let mut added = Vec::new();
    let mut suffix = 0usize;
    let mut reserve_rename = |token: &str, renames: &mut HashMap<String, String>| {
        if renames.contains_key(token) || !contains_llvm_value(output, token) {
            return;
        }
        loop {
            suffix += 1;
            let candidate = if let Some(inner) =
                token.strip_prefix("@\"").and_then(|s| s.strip_suffix('"'))
            {
                format!("@\"{inner}.{suffix}\"")
            } else {
                format!("{token}.{suffix}")
            };
            if !contains_llvm_value(output, &candidate) && !contains_llvm_value(module, &candidate) {
                renames.insert(token.to_string(), candidate);
                break;
            }
        }
    };
    for sampler in samplers {
        if !crate::meta::is_static_sampler_global(sampler) {
            return Err(format!("unrecognized AIR sampler-state global {sampler}"));
        }
        if added.contains(&sampler) {
            continue;
        }
        reserve_rename(sampler, &mut renames);
        added.push(sampler);
    }
    // Rename colliding `internal` / `private` helper functions and globals in the dependency so
    // multiple dynamic libraries can safely carry private helpers with the same name.
    for line in module.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("define ") {
            if let Some(global) = definition_global(trimmed) {
                let at = trimmed.find(&global).unwrap_or(0);
                if trimmed[..at]
                    .split_whitespace()
                    .any(|tok| matches!(tok, "internal" | "private"))
                {
                    reserve_rename(&global, &mut renames);
                }
            }
        } else if trimmed.starts_with('@') {
            if let Some((lhs, rhs)) = trimmed.split_once(" = ") {
                let token = lhs.trim();
                if rhs
                    .split_whitespace()
                    .take(3)
                    .any(|tok| matches!(tok, "internal" | "private"))
                {
                    reserve_rename(token, &mut renames);
                }
            }
        }
    }
    let existing_decls_or_defs: HashSet<String> = output
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim_start();
            if trimmed.starts_with("define ") {
                definition_global(trimmed)
            } else if trimmed.starts_with("declare ") {
                declaration_global(trimmed).map(|(g, _)| g.to_string())
            } else {
                None
            }
        })
        .collect();
    let existing_type_lines: HashSet<String> = output
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with('%') && line.contains(" = type "))
        .map(str::to_string)
        .collect();
    for line in module.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("; ModuleID =")
            || trimmed.starts_with("source_filename =")
            || trimmed.starts_with("target datalayout =")
            || trimmed.starts_with("target triple =")
            || trimmed.starts_with("attributes #")
            || trimmed.starts_with('!')
        {
            continue;
        }
        if trimmed.starts_with('%')
            && trimmed.contains(" = type ")
            && existing_type_lines.contains(trimmed.trim_end())
        {
            continue;
        }
        if let Some((global, _)) = declaration_global(trimmed) {
            if existing_decls_or_defs.contains(global) {
                continue;
            }
        }
        if renames.is_empty() {
            output.push_str(line);
        } else {
            append_with_sampler_renames(output, line, &renames);
        }
        output.push('\n');
    }
    if !added.is_empty() {
        let mut id = output
            .lines()
            .filter_map(|line| {
                line.trim_start().strip_prefix('!')?.split_once(" = ")?.0.parse::<u32>().ok()
            })
            .max()
            .unwrap_or(0);
        let mut refs = Vec::with_capacity(added.len());
        for sampler in added {
            id = id.checked_add(1).ok_or("AIR metadata IDs exhausted")?;
            let name = renames.get(sampler).map_or(sampler, String::as_str);
            writeln!(output, "!{id} = !{{!\"air.sampler_state\", ptr addrspace(2) {name}}}")
                .unwrap();
            refs.push(format!("!{id}"));
        }
        let refs = refs.join(", ");
        if let Some(body) = output.lines().find_map(|line| {
            line.trim_start().strip_prefix(STATIC_SAMPLER_METADATA)
        }) {
            let end = body.find('}').ok_or("unterminated AIR sampler-state root")?;
            let separator = if body[..end].trim().is_empty() { "" } else { ", " };
            let offset = body.as_ptr() as usize - output.as_ptr() as usize;
            output.insert_str(offset + end, &format!("{separator}{refs}"));
        } else {
            writeln!(output, "{STATIC_SAMPLER_METADATA}{refs}}}").unwrap();
        }
    }
    Ok(())
}

fn append_with_sampler_renames(output: &mut String, mut line: &str, renames: &HashMap<String, String>) {
    while let Some(start) = line.find(['@', '"', ';']) {
        let tail = &line[start..];
        let end = match tail.as_bytes()[0] {
            b';' => break,
            b'"' => llvm_quoted_string(&tail[1..]).map_or(tail.len(), |(_, len)| len + 1),
            _ if tail.starts_with("@\"") => {
                llvm_quoted_string(&tail[2..]).map_or(tail.len(), |(_, len)| len + 2)
            }
            _ => tail[1..]
                .find(|ch: char| !(ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '$' | '-')))
                .map_or(tail.len(), |len| len + 1),
        };
        output.push_str(&line[..start]);
        let token = &tail[..end];
        output.push_str(renames.get(token).map_or(token, String::as_str));
        line = &tail[end..];
    }
    output.push_str(line);
}

fn validate_linkage(linkage: &LinkedFunctionLinkage) -> Result<(), String> {
    let mut parameters = HashSet::new();
    let mut symbols = HashMap::<&str, &str>::new();
    for reference in &linkage.visible_references {
        if !module_defines(&reference.module_ll, &reference.symbol) {
            return Err(format!(
                "linked module does not define authored visible function reference {:?}",
                reference.symbol
            ));
        }
        if symbols
            .insert(&reference.symbol, &reference.module_ll)
            .is_some()
        {
            return Err(format!(
                "duplicate authored visible function reference {:?}",
                reference.symbol
            ));
        }
    }
    for table in &linkage.visible_tables {
        if !parameters.insert(table.parameter_index) {
            return Err(format!(
                "duplicate linked visible function-table parameter {}",
                table.parameter_index
            ));
        }
        if table.size == 0 {
            return Err(format!(
                "linked visible function-table parameter {} has zero size",
                table.parameter_index
            ));
        }
        let mut previous = None;
        for entry in &table.entries {
            if entry.index >= table.size {
                return Err(format!(
                    "linked visible function-table parameter {} entry {} exceeds size {}",
                    table.parameter_index, entry.index, table.size
                ));
            }
            if previous.is_some_and(|index| index >= entry.index) {
                return Err(format!(
                    "linked visible function-table parameter {} entries must be sorted and unique",
                    table.parameter_index
                ));
            }
            previous = Some(entry.index);
            if !module_defines(&entry.module_ll, &entry.symbol) {
                return Err(format!(
                    "linked module does not define authored function {:?}",
                    entry.symbol
                ));
            }
            if let Some(previous_module) = symbols.insert(&entry.symbol, &entry.module_ll) {
                if previous_module != entry.module_ll {
                    return Err(format!(
                        "linked function symbol {:?} is defined by multiple modules",
                        entry.symbol
                    ));
                }
            }
        }
    }
    Ok(())
}

fn function_signatures(ll: &str) -> Result<HashMap<String, FunctionSignature>, String> {
    let mut functions = HashMap::new();
    let mut signature = String::new();
    let mut collecting = false;
    for line in ll.lines() {
        let trimmed = line.trim_start();
        if !collecting && trimmed.starts_with("define ") {
            collecting = true;
            signature.clear();
        }
        if collecting {
            signature.push_str(trimmed);
            signature.push(' ');
            if trimmed.contains('{') {
                let global = definition_global(&signature).ok_or_else(|| {
                    format!("linked function definition has no global: {signature}")
                })?;
                let open = signature
                    .find(&format!("{global}("))
                    .map(|index| index + global.len())
                    .ok_or_else(|| format!("linked function {global} has no parameter list"))?;
                let close = matching_paren(&signature, open).ok_or_else(|| {
                    format!("linked function {global} has an unterminated parameter list")
                })?;
                let parameters = parameter_values(&signature[open + 1..close], &global)?;
                if functions
                    .insert(global.clone(), FunctionSignature { parameters })
                    .is_some()
                {
                    return Err("linked module contains duplicate function definitions".into());
                }
                collecting = false;
            }
        }
    }
    if collecting {
        return Err("linked module has an unterminated function definition header".into());
    }
    Ok(functions)
}

fn parameter_values(body: &str, global: &str) -> Result<Vec<String>, String> {
    let body = body.trim();
    if body.is_empty() {
        return Ok(Vec::new());
    }
    split_top_level(body, ',')
        .into_iter()
        .map(|parameter| {
            parameter
                .split_whitespace()
                .last()
                .filter(|value| value.starts_with('%'))
                .map(str::to_string)
                .ok_or_else(|| format!("function {global} parameter has no SSA name: {parameter}"))
        })
        .collect()
}

fn definition_global(line: &str) -> Option<String> {
    let line = line.trim_start();
    line.starts_with("define ")
        .then(|| line.find('@'))
        .flatten()
        .and_then(|at| global_token(line, at).map(|(global, _)| global.to_string()))
}

fn global_token(text: &str, at: usize) -> Option<(&str, usize)> {
    if text.as_bytes().get(at) != Some(&b'@') {
        return None;
    }
    if text.as_bytes().get(at + 1) == Some(&b'"') {
        let mut escaped = false;
        for (relative, byte) in text.as_bytes()[at + 2..].iter().enumerate() {
            if *byte == b'"' && !escaped {
                let end = at + 2 + relative + 1;
                let open = text[end..].find('(')? + end;
                return Some((&text[at..end], open));
            }
            escaped = *byte == b'\\' && !escaped;
            if *byte != b'\\' {
                escaped = false;
            }
        }
        None
    } else {
        let open = text[at..].find('(')? + at;
        Some((text[at..open].trim_end(), open))
    }
}

fn named_call(line: &str) -> Option<(&str, usize, usize, Vec<&str>)> {
    let call = line.find("call ")?;
    let at = line[call + 5..].find('@')? + call + 5;
    let (global, open) = global_token(line, at)?;
    let close = matching_paren(line, open)?;
    let arguments = split_top_level(&line[open + 1..close], ',');
    Some((global, open, close, arguments))
}

fn seed_function_values<'a>(
    global: &str,
    signatures: &HashMap<String, FunctionSignature>,
    flow: &LinkedFlow<'a>,
    tables: &mut HashMap<String, &'a LinkedFunctionTable>,
    pointers: &mut HashMap<String, PointerTrace<'a>>,
) -> Result<(), String> {
    let signature = signatures
        .get(global)
        .ok_or_else(|| format!("missing parsed signature for {global}"))?;
    for (ordinal, parameter) in signature.parameters.iter().enumerate() {
        if let Some(table) = flow.table_parameters.get(&(global.to_string(), ordinal)) {
            tables.insert(parameter.clone(), *table);
        }
        if let Some(table) = flow.pointer_parameters.get(&(global.to_string(), ordinal)) {
            pointers.insert(
                parameter.clone(),
                PointerTrace {
                    table,
                    index: format!("i32 {}", pointer_slot_parameter(global, ordinal, signature)),
                },
            );
        }
    }
    Ok(())
}

fn propagate_linked_flow<'a>(
    ll: &str,
    signatures: &HashMap<String, FunctionSignature>,
    flow: &mut LinkedFlow<'a>,
) -> Result<(), String> {
    loop {
        let mut changed = false;
        let mut current = None::<String>;
        let mut tables = HashMap::<String, &'a LinkedFunctionTable>::new();
        let mut pointers = HashMap::<String, &'a LinkedFunctionTable>::new();
        for line in ll.lines() {
            let trimmed = line.trim_start();
            if let Some(global) = definition_global(trimmed) {
                current = Some(global.clone());
                tables.clear();
                pointers.clear();
                let signature = signatures
                    .get(&global)
                    .ok_or_else(|| format!("missing parsed signature for {global}"))?;
                for (ordinal, parameter) in signature.parameters.iter().enumerate() {
                    if let Some(table) = flow.table_parameters.get(&(global.clone(), ordinal)) {
                        tables.insert(parameter.clone(), *table);
                    }
                    if let Some(table) = flow.pointer_parameters.get(&(global.clone(), ordinal)) {
                        pointers.insert(parameter.clone(), *table);
                    }
                }
                continue;
            }
            if trimmed == "}" {
                current = None;
                continue;
            }
            let Some(current_global) = current.as_deref() else {
                continue;
            };
            if let Some((result, instruction)) = trimmed.split_once(" = ") {
                let result = result.trim();
                if instruction.contains("@air.get_function_pointer_visible_function_table(") {
                    let arguments = call_arguments(instruction)?;
                    if let Some(table) = arguments
                        .first()
                        .and_then(|argument| tables.get(value_operand(argument)))
                    {
                        pointers.insert(result.to_string(), *table);
                    }
                } else if instruction.starts_with("bitcast ")
                    || instruction.starts_with("addrspacecast ")
                {
                    if let Some(table) = audit_cast_pointer(instruction, &pointers) {
                        pointers.insert(result.to_string(), table);
                    }
                } else if instruction.starts_with("phi ") || instruction.starts_with("select ") {
                    let used = pointers
                        .iter()
                        .filter(|(value, _)| contains_llvm_value(instruction, value))
                        .map(|(_, table)| *table)
                        .collect::<Vec<_>>();
                    if let Some(table) = same_table(&used) {
                        pointers.insert(result.to_string(), table);
                    }
                }
            }
            let Some((callee, _, _, arguments)) = named_call(trimmed) else {
                continue;
            };
            let Some(callee_signature) = signatures.get(callee) else {
                continue;
            };
            for (ordinal, argument) in arguments
                .iter()
                .take(callee_signature.parameters.len())
                .enumerate()
            {
                let value = value_operand(argument);
                if let Some(table) = tables.get(value) {
                    changed |= insert_flow_parameter(
                        &mut flow.table_parameters,
                        (callee.to_string(), ordinal),
                        table,
                        "function table",
                    )?;
                }
                if let Some(table) = pointers.get(value) {
                    changed |= insert_flow_parameter(
                        &mut flow.pointer_parameters,
                        (callee.to_string(), ordinal),
                        table,
                        "function pointer",
                    )?;
                }
            }
            let _ = current_global;
        }
        if !changed {
            return Ok(());
        }
    }
}

fn audit_cast_pointer<'a>(
    instruction: &str,
    pointers: &HashMap<String, &'a LinkedFunctionTable>,
) -> Option<&'a LinkedFunctionTable> {
    cast_source_value(instruction).and_then(|source| pointers.get(source).copied())
}

fn same_table<'a>(tables: &[&'a LinkedFunctionTable]) -> Option<&'a LinkedFunctionTable> {
    let first = *tables.first()?;
    tables
        .iter()
        .all(|table| std::ptr::eq(*table, first))
        .then_some(first)
}

fn insert_flow_parameter<'a>(
    parameters: &mut HashMap<(String, usize), &'a LinkedFunctionTable>,
    key: (String, usize),
    table: &'a LinkedFunctionTable,
    kind: &str,
) -> Result<bool, String> {
    if let Some(previous) = parameters.get(&key) {
        if !std::ptr::eq(*previous, table) {
            return Err(format!(
                "linked {kind} parameter {} of {} receives multiple authored tables",
                key.1, key.0
            ));
        }
        Ok(false)
    } else {
        parameters.insert(key, table);
        Ok(true)
    }
}

fn pointer_slot_parameter(_global: &str, ordinal: usize, signature: &FunctionSignature) -> String {
    let base = format!("%metal2vulkan.table.param{ordinal}.slot");
    if !signature.parameters.contains(&base) {
        return base;
    }
    for suffix in 1usize.. {
        let candidate = format!("{base}.{suffix}");
        if !signature.parameters.contains(&candidate) {
            return candidate;
        }
    }
    unreachable!()
}

fn pointer_parameter_ordinals(flow: &LinkedFlow<'_>, global: &str) -> Vec<usize> {
    let mut ordinals = flow
        .pointer_parameters
        .keys()
        .filter_map(|(function, ordinal)| (function == global).then_some(*ordinal))
        .collect::<Vec<_>>();
    ordinals.sort_unstable();
    ordinals
}

fn append_pointer_slot_parameters(
    line: &str,
    global: &str,
    signatures: &HashMap<String, FunctionSignature>,
    flow: &LinkedFlow<'_>,
) -> Result<String, String> {
    let ordinals = pointer_parameter_ordinals(flow, global);
    if ordinals.is_empty() {
        return Ok(line.to_string());
    }
    let signature = signatures
        .get(global)
        .ok_or_else(|| format!("missing parsed signature for {global}"))?;
    let at = line
        .find(global)
        .ok_or_else(|| format!("definition line does not contain {global}"))?;
    let open = line[at + global.len()..]
        .find('(')
        .map(|offset| offset + at + global.len())
        .ok_or_else(|| format!("definition {global} has no parameter list"))?;
    let close = matching_paren(line, open)
        .ok_or_else(|| format!("multiline definition parameters for {global} are unsupported"))?;
    let additions = ordinals
        .into_iter()
        .map(|ordinal| format!("i32 {}", pointer_slot_parameter(global, ordinal, signature)))
        .collect::<Vec<_>>()
        .join(", ");
    let separator = if line[open + 1..close].trim().is_empty() {
        ""
    } else {
        ", "
    };
    Ok(format!(
        "{}{}{}{}",
        &line[..close],
        separator,
        additions,
        &line[close..]
    ))
}

fn append_pointer_slot_call_arguments(
    line: &str,
    caller: &str,
    signatures: &HashMap<String, FunctionSignature>,
    flow: &LinkedFlow<'_>,
    pointers: &HashMap<String, PointerTrace<'_>>,
) -> Result<Option<String>, String> {
    let Some((callee, open, close, arguments)) = named_call(line) else {
        return Ok(None);
    };
    let ordinals = pointer_parameter_ordinals(flow, callee);
    if ordinals.is_empty() || !signatures.contains_key(callee) {
        return Ok(None);
    }
    let mut additions = Vec::new();
    for ordinal in ordinals {
        let argument = arguments.get(ordinal).ok_or_else(|| {
            format!("call from {caller} to {callee} omits linked pointer parameter {ordinal}")
        })?;
        let value = value_operand(argument);
        let pointer = pointers.get(value).ok_or_else(|| {
            format!(
                "call from {caller} to {callee} passes untraced linked pointer parameter {ordinal}: {value}"
            )
        })?;
        additions.push(pointer.index.clone());
    }
    let separator = if line[open + 1..close].trim().is_empty() {
        ""
    } else {
        ", "
    };
    Ok(Some(format!(
        "{}{}{}{}",
        &line[..close],
        separator,
        additions.join(", "),
        &line[close..]
    )))
}

fn call_arguments(instruction: &str) -> Result<Vec<&str>, String> {
    let open = instruction
        .find('(')
        .ok_or_else(|| format!("call has no argument list: {instruction}"))?;
    let close = matching_paren(instruction, open)
        .ok_or_else(|| format!("call has an unterminated argument list: {instruction}"))?;
    Ok(split_top_level(&instruction[open + 1..close], ','))
}

fn value_operand(argument: &str) -> &str {
    argument.split_whitespace().last().unwrap_or_default()
}

fn integer_operand(argument: &str) -> Option<u32> {
    value_operand(argument).parse().ok()
}

fn cast_source_value(instruction: &str) -> Option<&str> {
    let (_, source_and_destination) = instruction.split_once(' ')?;
    let (source, _) = source_and_destination.rsplit_once(" to ")?;
    source
        .split_whitespace()
        .last()
        .filter(|value| value.starts_with('%'))
}

fn indirect_call_callee(line: &str) -> Option<(usize, usize, &str)> {
    let call = line.find("call ")?;
    let after_call = &line[call + 5..];
    let mut search_from = 0usize;
    while let Some(rel) = after_call[search_from..].find('(') {
        let open = call + 5 + search_from + rel;
        let head = &line[..open];
        let start = head.rfind(char::is_whitespace).map_or(0, |index| index + 1);
        let callee = &line[start..open];
        if callee.starts_with('%') {
            return Some((start, open, callee));
        }
        let close = matching_paren(line, open)?;
        search_from = close + 1 - (call + 5);
    }
    None
}

struct IndirectCallShape {
    return_type: String,
    argument_types: Vec<String>,
}

fn indirect_call_shape(
    line: &str,
    callee_start: usize,
    callee_end: usize,
) -> Result<IndirectCallShape, String> {
    let call = line[..callee_start]
        .rfind("call ")
        .ok_or_else(|| format!("indirect call has no call opcode: {line}"))?;
    let return_prefix = line[call + 5..callee_start].trim();
    if return_prefix.is_empty() {
        return Err(format!("indirect call has no return type: {line}"));
    }
    let return_type = crate::native::parse_llvm_return_type_text(return_prefix)
        .map_err(|_| format!("indirect call has no return type: {line}"))?;
    let close = matching_paren(line, callee_end)
        .ok_or_else(|| format!("indirect call has an unterminated argument list: {line}"))?;
    let arguments = &line[callee_end + 1..close];
    let argument_types = if arguments.trim().is_empty() {
        Vec::new()
    } else {
        split_top_level(arguments, ',')
            .into_iter()
            .map(argument_type)
            .collect::<Result<Vec<_>, _>>()?
    };
    Ok(IndirectCallShape {
        return_type,
        argument_types,
    })
}

fn argument_type(argument: &str) -> Result<String, String> {
    crate::native::parse_llvm_typed_value_type_text(argument)
}

fn linked_function_matches_call(
    function: &LinkedFunction,
    call: &IndirectCallShape,
) -> Result<bool, String> {
    let (return_type, argument_types) = linked_function_type(function)?;
    let call_return = crate::native::parse_llvm_type_prefix(&call.return_type)?;
    let call_arguments = call
        .argument_types
        .iter()
        .map(|argument| crate::native::parse_llvm_type_prefix(argument))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(return_type == call_return && argument_types == call_arguments)
}

fn linked_function_type(
    function: &LinkedFunction,
) -> Result<(crate::native::ir::LlType, Vec<crate::native::ir::LlType>), String> {
    let global = llvm_global(&function.symbol)?;
    let mut signature = String::new();
    let mut collecting = false;
    for line in function.module_ll.lines() {
        let trimmed = line.trim_start();
        if !collecting && trimmed.starts_with("define ") && trimmed.contains(&format!("{global}("))
        {
            collecting = true;
        }
        if collecting {
            signature.push_str(trimmed);
            signature.push(' ');
            if trimmed.contains('{') {
                break;
            }
        }
    }
    if signature.is_empty() {
        return Err(format!(
            "linked module does not define authored function {:?}",
            function.symbol
        ));
    }
    let at = signature
        .find(&global)
        .ok_or_else(|| format!("linked function {:?} has no global", function.symbol))?;
    let open = signature[at + global.len()..]
        .find('(')
        .map(|offset| offset + at + global.len())
        .ok_or_else(|| format!("linked function {:?} has no parameters", function.symbol))?;
    let close = matching_paren(&signature, open).ok_or_else(|| {
        format!(
            "linked function {:?} has unterminated parameters",
            function.symbol
        )
    })?;
    let return_type = crate::native::parse_llvm_return_type(&signature[..at])?;
    let argument_types = if signature[open + 1..close].trim().is_empty() {
        Vec::new()
    } else {
        split_top_level(&signature[open + 1..close], ',')
            .into_iter()
            .map(crate::native::parse_llvm_type_prefix)
            .collect::<Result<Vec<_>, _>>()?
    };
    Ok((return_type, argument_types))
}

fn dispatcher_definition(
    name: &str,
    entries: &[&LinkedFunction],
    return_type: &str,
    argument_types: &[String],
) -> Result<String, String> {
    let global = llvm_global(name)?;
    let parameters = argument_types
        .iter()
        .enumerate()
        .map(|(index, ty)| format!("{ty} %arg{index}"))
        .collect::<Vec<_>>();
    let forwarded = argument_types
        .iter()
        .enumerate()
        .map(|(index, ty)| format!("{ty} %arg{index}"))
        .collect::<Vec<_>>()
        .join(", ");
    let parameter_separator = if parameters.is_empty() { "" } else { ", " };
    let mut output = format!(
        "define internal {return_type} {global}(i32 %metal2vulkan_slot{}{}) {{\nentry:\n  switch i32 %metal2vulkan_slot, label %invalid [",
        parameter_separator,
        parameters.join(", ")
    );
    for entry in entries {
        output.push_str(&format!(
            " i32 {}, label %case_{}",
            entry.index, entry.index
        ));
    }
    output.push_str(" ]\n\n");
    let is_void = return_type == "void";
    for entry in entries {
        output.push_str(&format!("case_{}:\n", entry.index));
        let target = llvm_global(&entry.symbol)?;
        if is_void {
            output.push_str(&format!(
                "  call void {target}({forwarded})\n  ret void\n\n"
            ));
        } else {
            output.push_str(&format!(
                "  %result_{} = call {return_type} {target}({forwarded})\n  br label %exit\n\n",
                entry.index
            ));
        }
    }
    output.push_str("invalid:\n  unreachable\n");
    if !is_void {
        output.push_str("\nexit:\n  %result = phi ");
        output.push_str(return_type);
        output.push(' ');
        for (ordinal, entry) in entries.iter().enumerate() {
            if ordinal != 0 {
                output.push_str(", ");
            }
            output.push_str(&format!(
                "[ %result_{}, %case_{} ]",
                entry.index, entry.index
            ));
        }
        output.push_str(&format!("\n  ret {return_type} %result\n"));
    }
    output.push_str("}\n");
    Ok(output)
}

fn llvm_global(symbol: &str) -> Result<String, String> {
    if symbol.is_empty() || symbol.contains(['\n', '\r', '\0']) {
        return Err(format!("invalid linked LLVM function symbol {symbol:?}"));
    }
    if symbol
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'$' | b'-'))
    {
        Ok(format!("@{symbol}"))
    } else {
        Ok(format!(
            "@\"{}\"",
            symbol.replace('\\', "\\5C").replace('"', "\\22")
        ))
    }
}

fn module_defines(module: &str, symbol: &str) -> bool {
    llvm_global(symbol).is_ok_and(|global| {
        module.lines().any(|line| {
            let line = line.trim_start();
            line.starts_with("define ") && line.contains(&format!("{global}("))
        })
    })
}

fn matching_paren(text: &str, open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (relative, byte) in text.as_bytes()[open..].iter().enumerate() {
        match byte {
            b'(' => depth += 1,
            b')' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(open + relative);
                }
            }
            _ => {}
        }
    }
    None
}

fn split_top_level(text: &str, delimiter: char) -> Vec<&str> {
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut fields = Vec::new();
    for (index, ch) in text.char_indices() {
        match ch {
            '(' | '[' | '{' | '<' => depth += 1,
            ')' | ']' | '}' | '>' if depth > 0 => depth -= 1,
            _ if ch == delimiter && depth == 0 => {
                fields.push(text[start..index].trim());
                start = index + ch.len_utf8();
            }
            _ => {}
        }
    }
    fields.push(text[start..].trim());
    fields
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stitched_write_stub_may_trail_an_unused_scalar_argument() {
        use crate::native::ir::LlType::{Array, Float, Int};
        let state = || Array(Box::new(Int(8)), 8);
        // The kernel-side `write_fn` stub appends the reduction-element count after the value; the
        // linked definition reads that count from its state argument and declares only the two
        // parameters it takes.
        let stub = vec![state(), Float, Float];
        let defined = vec![state(), Float];
        assert!(visible_ref_params_compatible(&stub, &defined));
        // The relation is not symmetric: a definition that needs more arguments than the stub
        // declares cannot be satisfied by dropping anything.
        assert!(!visible_ref_params_compatible(&defined, &stub));
        // A skipped scalar BETWEEN two matched parameters is still a mismatch; only the trailing
        // tail of an otherwise aligned signature is unused.
        let interleaved = vec![state(), Int(32), Float];
        assert!(!visible_ref_params_compatible(&interleaved, &defined));
    }

    #[test]
    fn direct_visible_references_close_the_authored_dependency_graph() {
        let entry = r#"define void @main() {
entry:
  %value = call i32 @leaf.MTL_VISIBLE_FN_REF(i32 7)
  ret void
}
declare i32 @leaf.MTL_VISIBLE_FN_REF(i32) section "air.externally_defined"
!air.visible_function_references = !{!0}
!0 = !{!"air.visible_function_reference", ptr @leaf.MTL_VISIBLE_FN_REF, !"leaf"}
"#;
        let leaf = r#"define i32 @leaf(i32 %value) {
entry:
  %result = call i32 @base.MTL_VISIBLE_FN_REF(i32 %value)
  ret i32 %result
}
declare i32 @base.MTL_VISIBLE_FN_REF(i32) section "air.externally_defined"
!air.visible_function_references = !{!7}
!7 = !{!"air.visible_function_reference", ptr @base.MTL_VISIBLE_FN_REF, !"base"}
"#;
        let base = "define i32 @base(i32 %value) {\nentry:\n  ret i32 %value\n}\n";
        let linkage = LinkedFunctionLinkage {
            visible_references: vec![
                LinkedFunctionReference {
                    symbol: "base".into(),
                    module_ll: base.into(),
                },
                LinkedFunctionReference {
                    symbol: "leaf".into(),
                    module_ll: leaf.into(),
                },
            ],
            visible_tables: vec![],
            intersection_tables: vec![],
            ..Default::default()
        };

        let specialized = specialize_visible_function_references(entry, &linkage).unwrap();
        assert!(specialized.contains("call i32 @leaf(i32 7)"));
        assert!(specialized.contains("call i32 @base(i32 %value)"));
        assert!(specialized.contains("define i32 @leaf("));
        assert!(specialized.contains("define i32 @base("));
        assert!(!specialized.contains("MTL_VISIBLE_FN_REF"));
        assert!(!specialized.contains("!air.visible_function_references"));
    }

    #[test]
    fn direct_visible_reference_specializes_internal_function_pointer_consumer() {
        let entry = r#"define i32 @main(i32 %value) {
entry:
  %result = call i32 @apply(ptr @linked.MTL_VISIBLE_FN_REF, i32 %value)
  ret i32 %result
}
define internal i32 @apply(ptr %function, i32 %value) {
entry:
  %result = call i32 %function(i32 %value)
  ret i32 %result
}
declare i32 @linked.MTL_VISIBLE_FN_REF(i32) section "air.externally_defined"
!air.visible_function_references = !{!0}
!0 = !{!"air.visible_function_reference", ptr @linked.MTL_VISIBLE_FN_REF, !"linked"}
"#;
        let linkage = LinkedFunctionLinkage {
            visible_references: vec![LinkedFunctionReference {
                symbol: "linked".into(),
                module_ll: "define i32 @linked(i32 %value) { ret i32 %value }\n".into(),
            }],
            visible_tables: vec![],
            intersection_tables: vec![],
            ..Default::default()
        };

        let specialized = specialize_visible_function_references(entry, &linkage).unwrap();
        assert!(specialized.contains("call i32 @linked(i32 %value)"));
        assert!(!specialized.contains("call i32 %function"));
        assert!(!specialized.contains("call i32 @apply(ptr @linked"));
    }

    #[test]
    fn direct_visible_reference_requires_an_exact_authored_symbol() {
        let entry = r#"define void @main() { ret void }
!air.visible_function_references = !{!0}
!0 = !{!"air.visible_function_reference", ptr @missing.MTL_VISIBLE_FN_REF, !"missing"}
"#;
        let error = specialize_visible_function_references(
            entry,
            &LinkedFunctionLinkage {
                visible_references: vec![],
                visible_tables: vec![],
                intersection_tables: vec![],
            ..Default::default()
            },
        )
        .unwrap_err();
        assert!(error.contains("has no authored linked module"), "{error}");
    }

    const ENTRY: &str = r#"
define void @main(ptr addrspace(1) %output, ptr addrspace(1) %table) {
entry:
  %fp = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %table, i32 0)
  %cast = bitcast ptr %fp to ptr
  %value = call i32 %cast(i32 41)
  store i32 %value, ptr addrspace(1) %output, align 4
  ret void
}
"#;

    #[test]
    fn linkage_retains_intersection_tables_even_without_visible_tables() {
        let linkage = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![],
            intersection_tables: vec![IntersectionFunctionTable {
                source: IntersectionFunctionTableSource::Parameter { parameter_index: 2 },
                size: 1,
                entries: vec![IntersectionFunctionEntry::Linked(LinkedFunction {
                    index: 0,
                    symbol: "intersection".into(),
                    module_ll: "define i1 @intersection() { ret i1 true }".into(),
                })],
            }],
            ..Default::default()
        };
        assert!(!linkage.is_empty());
        assert_eq!(
            linkage.intersection_tables[0].source,
            IntersectionFunctionTableSource::Parameter { parameter_index: 2 }
        );
        // Visible specialization must not discard or try to reinterpret intersection-table
        // entries. Ray-query specialization consumes them in its own ABI-aware pass.
        assert_eq!(
            specialize_visible_function_tables(ENTRY, "main", &linkage).unwrap(),
            ENTRY
        );
    }

    #[test]
    fn authored_intersection_table_setter_is_consumed_only_for_traced_destination() {
        let entry = r#"
define void @main(ptr addrspace(1) %destination, ptr addrspace(1) %source, i32 %index) {
entry:
  call void @air.set_buffer_intersection_function_table.p1i8(ptr addrspace(1) %destination, ptr addrspace(1) %source, i32 %index)
  ret void
}
declare void @air.set_buffer_intersection_function_table.p1i8(ptr addrspace(1), ptr addrspace(1), i32)
"#;
        let table = |parameter_index| IntersectionFunctionTable {
            source: IntersectionFunctionTableSource::Parameter { parameter_index },
            size: 1,
            entries: vec![],
        };
        let linkage = |parameter_index| LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![],
            intersection_tables: vec![table(parameter_index)],
            ..Default::default()
        };

        let specialized =
            specialize_opaque_triangle_intersection_tables(entry, "main", &linkage(0)).unwrap();
        assert_eq!(
            specialized
                .lines()
                .filter(|line| line.contains("air.set_buffer_intersection_function_table"))
                .count(),
            1,
            "only the declaration remains after authored destination specialization"
        );

        let untraced =
            specialize_opaque_triangle_intersection_tables(entry, "main", &linkage(1)).unwrap();
        assert!(untraced.lines().any(|line| {
            line.contains("call void @air.set_buffer_intersection_function_table")
        }));
    }

    #[test]
    fn fully_opaque_triangle_table_specializes_callback_query() {
        let entry = r#"
define void @main(ptr addrspace(1) %output, ptr addrspace(1) %table, ptr addrspace(1) %as) {
entry:
  %hit = call { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } @air.intersect.intersection_function_buffer.triangle_data(<3 x float> zeroinitializer, <3 x float> zeroinitializer, float 0.0, float 1.0, ptr addrspace(1) %as, ptr addrspace(1) %table, i64 0, i64 1, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  ret void
}
"#;
        let linkage = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![],
            intersection_tables: vec![IntersectionFunctionTable {
                source: IntersectionFunctionTableSource::Parameter { parameter_index: 1 },
                size: 1,
                entries: vec![IntersectionFunctionEntry::OpaqueTriangle {
                    index: 0,
                    signature: vec![
                        IntersectionFunctionSignature::TriangleData,
                        IntersectionFunctionSignature::IntersectionFunctionBuffer,
                    ],
                }],
            }],
            ..Default::default()
        };
        let specialized =
            specialize_opaque_triangle_intersection_tables(entry, "main", &linkage).unwrap();
        assert!(specialized.contains("@air.intersect.triangle_data("));
        assert!(!specialized.contains("@air.intersect.intersection_function_buffer"));
        let call = specialized
            .lines()
            .find(|line| line.contains("%hit = call"))
            .unwrap();
        assert_eq!(named_call(call).unwrap().3.len(), 18);
    }

    #[test]
    fn null_or_signature_mismatched_slots_do_not_erase_callbacks() {
        let entry = r#"
define void @main(ptr addrspace(1) %table, ptr addrspace(1) %as) {
entry:
  %hit = call { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } @air.intersect.intersection_function_buffer.triangle_data(<3 x float> zeroinitializer, <3 x float> zeroinitializer, float 0.0, float 1.0, ptr addrspace(1) %as, ptr addrspace(1) %table, i64 0, i64 1, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  ret void
}
"#;
        for entries in [
            vec![],
            vec![IntersectionFunctionEntry::OpaqueTriangle {
                index: 0,
                signature: vec![IntersectionFunctionSignature::IntersectionFunctionBuffer],
            }],
        ] {
            let linkage = LinkedFunctionLinkage {
                visible_references: vec![],
                visible_tables: vec![],
                intersection_tables: vec![IntersectionFunctionTable {
                    source: IntersectionFunctionTableSource::Parameter { parameter_index: 0 },
                    size: 1,
                    entries,
                }],
                ..Default::default()
            };
            assert_eq!(
                specialize_opaque_triangle_intersection_tables(entry, "main", &linkage).unwrap(),
                entry
            );
        }
    }

    #[test]
    fn opaque_triangle_user_data_family_removes_the_fifth_callback_operand() {
        let entry = r#"
define void @main(ptr addrspace(1) %table, ptr addrspace(1) %as) {
entry:
  %hit = call { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } @air.intersect.intersection_function_buffer.triangle_data.user_data(<3 x float> zeroinitializer, <3 x float> zeroinitializer, float 0.0, float 1.0, ptr addrspace(1) %as, ptr addrspace(1) %table, i64 1, i64 8, ptr addrspace(1) null, ptr null, i64 0, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15, i32 16, i32 17, i32 18, i1 false, i32 91, i32 92)
  ret void
}
"#;
        let linkage = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![],
            intersection_tables: vec![IntersectionFunctionTable {
                source: IntersectionFunctionTableSource::Parameter { parameter_index: 0 },
                size: 1,
                entries: vec![IntersectionFunctionEntry::OpaqueTriangle {
                    index: 0,
                    signature: vec![
                        IntersectionFunctionSignature::TriangleData,
                        IntersectionFunctionSignature::IntersectionFunctionBuffer,
                        IntersectionFunctionSignature::UserData,
                    ],
                }],
            }],
            ..Default::default()
        };
        let specialized =
            specialize_opaque_triangle_intersection_tables(entry, "main", &linkage).unwrap();
        let call = specialized
            .lines()
            .find(|line| line.contains("%hit = call"))
            .unwrap();
        assert!(call.contains("@air.intersect.triangle_data("));
        assert_eq!(named_call(call).unwrap().3.len(), 18);
        assert!(call.contains("ptr null, i64 0, i32 10"), "{call}");
        assert!(!call.contains("i32 91"), "{call}");
        assert!(!call.contains("i32 92"), "{call}");
    }

    #[test]
    fn opaque_table_loaded_from_authored_argument_buffer_field_is_specialized() {
        let entry = r#"
%struct.Args = type { ptr addrspace(1), i64 }
define void @main(ptr addrspace(1) %args, ptr addrspace(1) %as) {
entry:
  %slot = getelementptr inbounds %struct.Args, ptr addrspace(1) %args, i64 0, i32 0
  %table = load ptr addrspace(1), ptr addrspace(1) %slot, align 8
  %hit = call { i32, float, i32, i32, ptr addrspace(1), <2 x float>, i1 } @air.intersect.intersection_function_buffer.triangle_data(<3 x float> zeroinitializer, <3 x float> zeroinitializer, float 0.0, float 1.0, ptr addrspace(1) %as, ptr addrspace(1) %table, i64 1, i64 8, ptr null, i64 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 -1, i32 -1, i32 0, i1 false, i1 false)
  ret void
}
"#;
        let linkage = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![],
            intersection_tables: vec![IntersectionFunctionTable {
                source: IntersectionFunctionTableSource::ArgumentBuffer {
                    buffer_parameter_index: 0,
                    field_ordinal: 0,
                    field_offset: 0,
                },
                size: 1,
                entries: vec![IntersectionFunctionEntry::OpaqueTriangle {
                    index: 0,
                    signature: vec![
                        IntersectionFunctionSignature::TriangleData,
                        IntersectionFunctionSignature::IntersectionFunctionBuffer,
                    ],
                }],
            }],
            ..Default::default()
        };
        let specialized =
            specialize_opaque_triangle_intersection_tables(entry, "main", &linkage).unwrap();
        assert!(specialized.contains("@air.intersect.triangle_data("));
        assert!(!specialized.contains("@air.intersect.intersection_function_buffer"));
    }

    #[test]
    fn constant_slot_becomes_a_direct_linked_call() {
        let linked = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![LinkedFunctionTable {
                parameter_index: 1,
                size: 1,
                entries: vec![LinkedFunction {
                    index: 0,
                    symbol: "add_one".into(),
                    module_ll: "define i32 @add_one(i32 %x) #0 {\nentry:\n  %y = add i32 %x, 1, !range !0\n  ret i32 %y\n}\nattributes #0 = { nounwind }\n!0 = !{i32 0, i32 2}\n".into(),
                }],
            }],
            intersection_tables: vec![],
            ..Default::default()
        };
        let specialized = specialize_visible_function_tables(ENTRY, "main", &linked).unwrap();
        assert!(specialized.contains("%value = call i32 @add_one(i32 41)"));
        assert!(specialized.contains("define i32 @add_one"));
        assert!(!specialized.contains("attributes #0 ="));
        assert!(!specialized.contains("!0 = !{i32 0, i32 2}"));
    }

    #[test]
    fn dynamic_slot_gets_an_authored_switch_dispatcher() {
        let entry = ENTRY
            .replace(
                "ptr addrspace(1) %table)",
                "ptr addrspace(1) %table, i32 %slot)",
            )
            .replace("i32 0)", "i32 %slot)");
        let linked = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![LinkedFunctionTable {
                parameter_index: 1,
                size: 1,
                entries: vec![LinkedFunction {
                    index: 0,
                    symbol: "add_one".into(),
                    module_ll: "define i32 @add_one(i32 %x) { ret i32 %x }".into(),
                }],
            }],
            intersection_tables: vec![],
            ..Default::default()
        };
        let specialized = specialize_visible_function_tables(&entry, "main", &linked).unwrap();
        assert!(specialized
            .contains("call i32 @metal2vulkan.linked.table.p1.dispatch.0(i32 %slot, i32 41)"));
        assert!(specialized.contains("switch i32 %metal2vulkan_slot"));
        assert!(specialized.contains("call i32 @add_one(i32 %arg0)"));
    }

    #[test]
    fn dynamic_dispatcher_contains_only_type_compatible_table_entries() {
        let entry = ENTRY
            .replace(
                "ptr addrspace(1) %table)",
                "ptr addrspace(1) %table, i32 %slot)",
            )
            .replace("i32 0)", "i32 %slot)");
        let linked = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![LinkedFunctionTable {
                parameter_index: 1,
                size: 2,
                entries: vec![
                    LinkedFunction {
                        index: 0,
                        symbol: "integer_function".into(),
                        module_ll: "define i32 @integer_function(i32 %x) { ret i32 %x }".into(),
                    },
                    LinkedFunction {
                        index: 1,
                        symbol: "float_function".into(),
                        module_ll: "define float @float_function(float %x) { ret float %x }".into(),
                    },
                ],
            }],
            intersection_tables: vec![],
            ..Default::default()
        };
        let specialized = specialize_visible_function_tables(&entry, "main", &linked).unwrap();
        assert!(specialized.contains("i32 0, label %case_0"));
        assert!(!specialized.contains("label %case_1"));
        assert!(!specialized.contains("define float @float_function"));
    }

    #[test]
    fn authored_table_size_and_nullness_are_not_placeholders() {
        let entry = ENTRY.replace(
            "%fp = call ptr",
            "%size = call i32 @air.get_size_visible_function_table(ptr addrspace(1) %table)\n  %is_null = call i1 @air.is_null_visible_function_table(ptr addrspace(1) %table)\n  %fp = call ptr",
        );
        let linked = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![LinkedFunctionTable {
                parameter_index: 1,
                size: 4,
                entries: vec![LinkedFunction {
                    index: 3,
                    symbol: "add_one".into(),
                    module_ll: "define i32 @add_one(i32 %x) { ret i32 %x }".into(),
                }],
            }],
            intersection_tables: vec![],
            ..Default::default()
        };
        let entry = entry.replace("i32 0)", "i32 3)");
        let specialized = specialize_visible_function_tables(&entry, "main", &linked).unwrap();
        assert!(specialized.contains("%size = add i32 0, 4"));
        assert!(specialized.contains("%is_null = or i1 false, false"));
    }

    #[test]
    fn all_null_table_preserves_authored_capacity_and_null_slots() {
        let entry = r#"
define void @main(ptr addrspace(1) %table, i32 %slot) {
entry:
  %size = call i32 @air.get_size_visible_function_table(ptr addrspace(1) %table)
  %fp = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %table, i32 %slot)
  %is_null = icmp eq ptr %fp, null
  ret void
}
"#;
        let linked = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![LinkedFunctionTable {
                parameter_index: 0,
                size: 6,
                entries: vec![],
            }],
            intersection_tables: vec![],
            ..Default::default()
        };
        let specialized = specialize_visible_function_tables(entry, "main", &linked).unwrap();
        assert!(specialized.contains("%size = add i32 0, 6"));
        assert!(specialized.contains("%is_null = xor i1 false, true"));
    }

    #[test]
    fn dynamic_lookup_nullness_is_authored_slot_membership() {
        let entry = ENTRY
            .replace(
                "ptr addrspace(1) %table)",
                "ptr addrspace(1) %table, i32 %slot)",
            )
            .replace("i32 0)", "i32 %slot)")
            .replace(
                "%cast = bitcast ptr %fp to ptr",
                "%is_null = icmp eq ptr %fp, null\n  %cast = bitcast ptr %fp to ptr",
            );
        let linked = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![LinkedFunctionTable {
                parameter_index: 1,
                size: 8,
                entries: vec![
                    LinkedFunction {
                        index: 2,
                        symbol: "add_one".into(),
                        module_ll: "define i32 @add_one(i32 %x) { ret i32 %x }".into(),
                    },
                    LinkedFunction {
                        index: 7,
                        symbol: "add_two".into(),
                        module_ll: "define i32 @add_two(i32 %x) { ret i32 %x }".into(),
                    },
                ],
            }],
            intersection_tables: vec![],
            ..Default::default()
        };
        let specialized = specialize_visible_function_tables(&entry, "main", &linked).unwrap();
        assert!(specialized.contains("icmp eq i32 %slot, 2"));
        assert!(specialized.contains("icmp eq i32 %slot, 7"));
        assert!(specialized.contains("%is_null = xor i1 %metal2vulkan.table.present."));
        assert!(!specialized.contains("%is_null = icmp eq ptr %fp, null"));
    }

    #[test]
    fn visible_function_pointer_opaque_sentinel_probe_is_folded() {
        let entry = ENTRY
            .replace(
                "ptr addrspace(1) %table)",
                "ptr addrspace(1) %table, i32 %slot)",
            )
            .replace("i32 0)", "i32 %slot)")
            .replace(
                "%cast = bitcast ptr %fp to ptr",
                "%wide = ptrtoint ptr %fp to i64\n  %low = trunc i64 %wide to i32\n  %is_opaque = icmp eq i32 %low, 1\n  %cast = bitcast ptr %fp to ptr",
            );
        let linked = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![LinkedFunctionTable {
                parameter_index: 1,
                size: 4,
                entries: vec![LinkedFunction {
                    index: 3,
                    symbol: "add_one".into(),
                    module_ll: "define i32 @add_one(i32 %x) { ret i32 %x }".into(),
                }],
            }],
            intersection_tables: vec![],
            ..Default::default()
        };
        let specialized = specialize_visible_function_tables(&entry, "main", &linked).unwrap();
        assert!(specialized.contains("%is_opaque = or i1 false, false"));
        assert!(!specialized.contains("%is_opaque = icmp eq i32 %low, 1"));
        assert!(specialized.contains("@metal2vulkan.linked.table.p1.dispatch.0"));
    }

    #[test]
    fn dynamic_slot_is_threaded_through_an_internal_helper_parameter() {
        let entry = r#"
define void @main(ptr addrspace(1) %output, ptr addrspace(1) %table, i32 %slot) {
entry:
  %fp = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %table, i32 %slot)
  %typed = bitcast ptr %fp to ptr
  %value = call i32 @invoke(ptr %typed, i32 41)
  store i32 %value, ptr addrspace(1) %output, align 4
  ret void
}

define internal i32 @invoke(ptr %callback, i32 %value) {
entry:
  %result = call i32 %callback(i32 %value)
  ret i32 %result
}
"#;
        let linked = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![LinkedFunctionTable {
                parameter_index: 1,
                size: 4,
                entries: vec![LinkedFunction {
                    index: 3,
                    symbol: "add_one".into(),
                    module_ll: "define i32 @add_one(i32 %x) { ret i32 %x }".into(),
                }],
            }],
            intersection_tables: vec![],
            ..Default::default()
        };
        let traced = trace_visible_function_table_parameters(entry, "main", &[1]).unwrap();
        assert_eq!(traced["@main"], HashSet::from(["%table".to_string()]));
        let specialized = specialize_visible_function_tables(entry, "main", &linked).unwrap();
        assert!(specialized.contains("call i32 @invoke(ptr %typed, i32 41, i32 %slot)"));
        assert!(specialized.contains(
            "define internal i32 @invoke(ptr %callback, i32 %value, i32 %metal2vulkan.table.param0.slot)"
        ));
        assert!(specialized.contains(
            "@metal2vulkan.linked.table.p1.dispatch.0(i32 %metal2vulkan.table.param0.slot, i32 %value)"
        ));
        assert!(!specialized.contains("call i32 %callback("));
    }

    #[test]
    fn table_parameter_trace_uses_the_specializers_internal_call_flow() {
        let entry = r#"
define void @main(ptr addrspace(1) %table) {
entry:
  %value = call i32 @invoke(ptr addrspace(1) %table)
  ret void
}
define internal i32 @invoke(ptr addrspace(1) %functions) {
entry:
  %fp = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %functions, i32 0)
  %value = call i32 %fp()
  ret i32 %value
}
"#;
        let traced = trace_visible_function_table_parameters(entry, "main", &[0]).unwrap();
        assert_eq!(traced["@main"], HashSet::from(["%table".to_string()]));
        assert_eq!(traced["@invoke"], HashSet::from(["%functions".to_string()]));
    }

    #[test]
    fn linked_translation_emits_the_direct_function_and_no_table_descriptor() {
        let entry = format!(
            r#"{ENTRY}
declare ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1), i32)
!air.kernel = !{{!0}}
!0 = !{{ptr @main, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"uint"}}
!4 = !{{i32 1, !"air.visible_function_table", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"visible_function_table"}}
"#
        );
        let linked = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![LinkedFunctionTable {
                parameter_index: 1,
                size: 1,
                entries: vec![LinkedFunction {
                    index: 0,
                    symbol: "add_one".into(),
                    module_ll: "define i32 @add_one(i32 %x) {\nentry:\n  %y = add i32 %x, 1\n  ret i32 %y\n}\n".into(),
                }],
            }],
            intersection_tables: vec![],
            ..Default::default()
        };
        struct Scratch(std::path::PathBuf);
        impl Drop for Scratch {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let scratch = Scratch(std::env::temp_dir().join(format!(
            "metal2vulkan-linked-function-{}",
            std::process::id()
        )));
        let _ = std::fs::remove_dir_all(&scratch.0);
        std::fs::create_dir(&scratch.0).unwrap();
        let spv = crate::translate_sanitized_native_linked_with_options(
            &entry,
            crate::passes::Stage::Kernel,
            &scratch.0,
            crate::passes::TransformOptions::default(),
            &linked,
        )
        .unwrap();
        let asm = crate::disassemble(&spv).unwrap();
        assert!(asm.contains("OpIAdd"), "{asm}");
        assert!(!asm.contains("visible_function_table"), "{asm}");
        assert!(!asm.contains("Binding 1"), "{asm}");
    }

    #[test]
    fn direct_reference_linked_translation_emits_the_authored_definition() {
        let entry = r#"
define void @main(ptr addrspace(1) %output) {
entry:
  %value = call i32 @add_one.MTL_VISIBLE_FN_REF(i32 41)
  store i32 %value, ptr addrspace(1) %output, align 4
  ret void
}
declare i32 @add_one.MTL_VISIBLE_FN_REF(i32) section "air.externally_defined"
!air.kernel = !{!0}
!air.visible_function_references = !{!4}
!0 = !{ptr @main, !1, !2}
!1 = !{}
!2 = !{!3}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"uint"}
!4 = !{!"air.visible_function_reference", ptr @add_one.MTL_VISIBLE_FN_REF, !"add_one"}
"#;
        let linked = LinkedFunctionLinkage {
            visible_references: vec![LinkedFunctionReference {
                symbol: "add_one".into(),
                module_ll:
                    "define i32 @add_one(i32 %x) {\nentry:\n  %y = add i32 %x, 1\n  ret i32 %y\n}\n"
                        .into(),
            }],
            visible_tables: vec![],
            intersection_tables: vec![],
            ..Default::default()
        };
        struct Scratch(std::path::PathBuf);
        impl Drop for Scratch {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let scratch = Scratch(std::env::temp_dir().join(format!(
            "metal2vulkan-direct-linked-function-{}",
            std::process::id()
        )));
        let _ = std::fs::remove_dir_all(&scratch.0);
        std::fs::create_dir(&scratch.0).unwrap();
        let spv = crate::translate_sanitized_native_linked_with_options(
            entry,
            crate::passes::Stage::Kernel,
            &scratch.0,
            crate::passes::TransformOptions::default(),
            &linked,
        )
        .unwrap();
        let asm = crate::disassemble(&spv).unwrap();
        assert!(asm.contains("OpIAdd"), "{asm}");
    }

    #[test]
    fn dynamic_linked_translation_emits_authored_slot_dispatch() {
        let entry = r#"
define void @main(ptr addrspace(1) %output, ptr addrspace(1) %table, ptr addrspace(2) %slot_buffer) {
entry:
  %slot = load i32, ptr addrspace(2) %slot_buffer, align 4
  %fp = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %table, i32 %slot)
  %value = call i32 %fp(i32 40)
  store i32 %value, ptr addrspace(1) %output, align 4
  ret void
}
declare ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1), i32)
!air.kernel = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"uint"}
!4 = !{i32 1, !"air.visible_function_table", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"visible_function_table"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_name", !"uint"}
"#;
        let linked = LinkedFunctionLinkage {
            visible_references: vec![],
            visible_tables: vec![LinkedFunctionTable {
                parameter_index: 1,
                size: 2,
                entries: vec![
                    LinkedFunction {
                        index: 0,
                        symbol: "add_one".into(),
                        module_ll: "define i32 @add_one(i32 %x) {\nentry:\n  %y = add i32 %x, 1\n  ret i32 %y\n}\n".into(),
                    },
                    LinkedFunction {
                        index: 1,
                        symbol: "add_two".into(),
                        module_ll: "define i32 @add_two(i32 %x) {\nentry:\n  %y = add i32 %x, 2\n  ret i32 %y\n}\n".into(),
                    },
                ],
            }],
            intersection_tables: vec![],
            ..Default::default()
        };
        struct Scratch(std::path::PathBuf);
        impl Drop for Scratch {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let scratch = Scratch(std::env::temp_dir().join(format!(
            "metal2vulkan-linked-function-dynamic-{}",
            std::process::id()
        )));
        let _ = std::fs::remove_dir_all(&scratch.0);
        std::fs::create_dir(&scratch.0).unwrap();
        let spv = crate::translate_sanitized_native_linked_with_options(
            entry,
            crate::passes::Stage::Kernel,
            &scratch.0,
            crate::passes::TransformOptions::default(),
            &linked,
        )
        .unwrap();
        let asm = crate::disassemble(&spv).unwrap();
        assert!(asm.contains("OpSwitch"), "{asm}");
        assert!(!asm.contains("Binding 1"), "{asm}");
    }

    #[test]
    fn exported_symbols_lists_non_internal_definitions_and_rejects_duplicates() {
        let lib = r#"
define internal i32 @priv_helper(i32 %x) {
entry:
  ret i32 %x
}
define dso_local i32 @add_bias(i32 %x) {
entry:
  %h = call i32 @priv_helper(i32 %x)
  %y = add i32 %h, 7
  ret i32 %y
}
define <4 x float> @"shade::tint"(<4 x float> %c) {
entry:
  ret <4 x float> %c
}
"#;
        assert_eq!(
            exported_symbols(lib).unwrap(),
            vec!["add_bias".to_string(), "shade::tint".to_string()]
        );

        let dup = "define i32 @f(i32 %x) {\n  ret i32 %x\n}\ndefine i32 @f(i32 %x) {\n  ret i32 %x\n}\n";
        let err = exported_symbols(dup).unwrap_err();
        assert!(err.contains("duplicate function definition"), "{err}");
    }

    #[test]
    fn dynamic_library_links_compute_vertex_and_fragment_stages_transitively() {
        let lib_a = r#"
define internal i32 @helper(i32 %x) {
entry:
  %t = mul i32 %x, 2
  ret i32 %t
}
define i32 @scale_and_bias(i32 %x) {
entry:
  %s = call i32 @helper(i32 %x)
  %r = call i32 @extra_bias(i32 %s)
  ret i32 %r
}
declare i32 @extra_bias(i32)
"#;
        let lib_b = r#"
define internal i32 @helper(i32 %x) {
entry:
  %t = add i32 %x, 5
  ret i32 %t
}
define i32 @extra_bias(i32 %x) {
entry:
  %r = call i32 @helper(i32 %x)
  ret i32 %r
}
define <4 x float> @tint_rgba(<4 x float> %c) {
entry:
  %r = fmul <4 x float> %c, <float 0.5, float 0.25, float 1.0, float 1.0>
  ret <4 x float> %r
}
"#;
        let linkage = LinkedFunctionLinkage {
            dynamic_libraries: vec![
                DynamicLibraryModule {
                    name: "libA.metallib".into(),
                    module_ll: lib_a.into(),
                },
                DynamicLibraryModule {
                    name: "libB.metallib".into(),
                    module_ll: lib_b.into(),
                },
            ],
            ..Default::default()
        };

        // Compute stage
        let comp_entry = r#"
define void @main(ptr addrspace(1) %out) {
entry:
  %v = call i32 @scale_and_bias(i32 10)
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
declare i32 @scale_and_bias(i32) section "air.externally_defined"
!air.kernel = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{}
!2 = !{!3}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"uint"}
"#;
        let comp_spec =
            crate::specialize_linked_module(comp_entry, crate::passes::Stage::Kernel, &linkage)
                .expect("specialize compute dynlib");
        assert!(comp_spec.contains("define i32 @scale_and_bias"), "{comp_spec}");
        assert!(comp_spec.contains("define i32 @extra_bias"), "{comp_spec}");
        assert!(comp_spec.contains("@helper.1"), "colliding internal helper must be renamed:\n{comp_spec}");
        let (comp_spv, _) = crate::translate_sanitized_native_reflected_unvalidated(
            &comp_spec,
            crate::passes::Stage::Kernel,
            std::path::Path::new(""),
            crate::passes::TransformOptions::default(),
            None,
        )
        .expect("translate compute dynlib");
        let comp_asm = crate::disassemble(&comp_spv).unwrap();
        assert!(comp_asm.contains("OpIMul") && comp_asm.contains("OpIAdd"), "{comp_asm}");

        // Vertex stage
        let vert_entry = r#"
define <4 x float> @vs_main(<4 x float> %pos) {
entry:
  %p = call <4 x float> @tint_rgba(<4 x float> %pos)
  ret <4 x float> %p
}
declare <4 x float> @tint_rgba(<4 x float>) section "air.externally_defined"
!air.vertex = !{!0}
!0 = !{ptr @vs_main, !1, !2}
!1 = !{!3}
!2 = !{!4}
!3 = !{!"air.position", !"air.arg_type_name", !"float4"}
!4 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float4"}
"#;
        let vert_spec =
            crate::specialize_linked_module(vert_entry, crate::passes::Stage::Vertex, &linkage)
                .expect("specialize vertex dynlib");
        let (vert_spv, _) = crate::translate_sanitized_native_reflected_unvalidated(
            &vert_spec,
            crate::passes::Stage::Vertex,
            std::path::Path::new(""),
            crate::passes::TransformOptions::default(),
            None,
        )
        .expect("translate vertex dynlib");
        let vert_asm = crate::disassemble(&vert_spv).unwrap();
        assert!(vert_asm.contains("OpEntryPoint Vertex"), "{vert_asm}");
        assert!(vert_asm.contains("OpFMul"), "{vert_asm}");

        // Fragment stage
        let frag_entry = r#"
define <4 x float> @fs_main(<4 x float> %in_col) {
entry:
  %c = call <4 x float> @tint_rgba(<4 x float> %in_col)
  ret <4 x float> %c
}
declare <4 x float> @tint_rgba(<4 x float>) section "air.externally_defined"
!air.fragment = !{!0}
!0 = !{ptr @fs_main, !1, !2}
!1 = !{!3}
!2 = !{!4}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!4 = !{i32 0, !"air.fragment_input", !"in_col", !"air.perspective", !"air.arg_type_name", !"float4"}
"#;
        let frag_spec =
            crate::specialize_linked_module(frag_entry, crate::passes::Stage::Fragment, &linkage)
                .expect("specialize fragment dynlib");
        let (frag_spv, _) = crate::translate_sanitized_native_reflected_unvalidated(
            &frag_spec,
            crate::passes::Stage::Fragment,
            std::path::Path::new(""),
            crate::passes::TransformOptions::default(),
            None,
        )
        .expect("translate fragment dynlib");
        let frag_asm = crate::disassemble(&frag_spv).unwrap();
        assert!(frag_asm.contains("OpEntryPoint Fragment"), "{frag_asm}");
        assert!(frag_asm.contains("OpFMul"), "{frag_asm}");
    }

    #[test]
    fn dynamic_library_rejects_missing_mismatched_and_conflicting_symbols() {
        let entry = r#"
define void @main(ptr addrspace(1) %out) {
entry:
  %v = call i32 @ext_op(i32 7)
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
declare i32 @ext_op(i32) section "air.externally_defined"
!air.kernel = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{}
!2 = !{!3}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"uint"}
"#;
        // Missing symbol
        let err = link_dynamic_libraries(entry, &LinkedFunctionLinkage::default()).unwrap_err();
        assert!(err.contains("unresolved external dynamic library symbol"), "{err}");
        assert!(err.contains("ext_op"), "{err}");

        // Signature mismatch (return type)
        let bad_ret = LinkedFunctionLinkage {
            dynamic_libraries: vec![DynamicLibraryModule {
                name: "bad.metallib".into(),
                module_ll: "define float @ext_op(i32 %x) {\n  ret float 1.0\n}\n".into(),
            }],
            ..Default::default()
        };
        let err = link_dynamic_libraries(entry, &bad_ret).unwrap_err();
        assert!(err.contains("signature mismatch"), "{err}");
        assert!(err.contains("ext_op"), "{err}");

        // Signature mismatch (parameter arity/type)
        let bad_arg = LinkedFunctionLinkage {
            dynamic_libraries: vec![DynamicLibraryModule {
                name: "bad.metallib".into(),
                module_ll: "define i32 @ext_op(i32 %x, i32 %y) {\n  %z = add i32 %x, %y\n  ret i32 %z\n}\n".into(),
            }],
            ..Default::default()
        };
        let err = link_dynamic_libraries(entry, &bad_arg).unwrap_err();
        assert!(err.contains("signature mismatch"), "{err}");

        // Signature mismatch on direct visible reference stub
        let vis_entry = r#"
define void @main() {
entry:
  %v = call i32 @foo.MTL_VISIBLE_FN_REF(i32 1)
  ret void
}
declare i32 @foo.MTL_VISIBLE_FN_REF(i32) section "air.externally_defined"
!air.visible_function_references = !{!0}
!0 = !{!"air.visible_function_reference", ptr @foo.MTL_VISIBLE_FN_REF, !"foo"}
"#;
        let bad_vis = LinkedFunctionLinkage {
            visible_references: vec![LinkedFunctionReference {
                symbol: "foo".into(),
                module_ll: "define float @foo(float %x) {\n  ret float %x\n}\n".into(),
            }],
            ..Default::default()
        };
        let err = specialize_visible_function_references(vis_entry, &bad_vis).unwrap_err();
        assert!(err.contains("signature mismatch"), "{err}");

        // Conflicting exports across two dynamic libraries
        let conflict = LinkedFunctionLinkage {
            dynamic_libraries: vec![
                DynamicLibraryModule {
                    name: "lib1".into(),
                    module_ll: "define i32 @ext_op(i32 %x) {\n  %y = add i32 %x, 1\n  ret i32 %y\n}\n".into(),
                },
                DynamicLibraryModule {
                    name: "lib2".into(),
                    module_ll: "define i32 @ext_op(i32 %x) {\n  %y = add i32 %x, 2\n  ret i32 %y\n}\n".into(),
                },
            ],
            ..Default::default()
        };
        let err = link_dynamic_libraries(entry, &conflict).unwrap_err();
        assert!(err.contains("exported by multiple libraries"), "{err}");
    }

    #[test]
    fn runtime_vft_compute_fragment_and_vertex_lower_to_bounded_switch_dispatch() {
        let vis_fns = vec![
            LinkedFunctionReference {
                symbol: "op_mul".into(),
                module_ll: "define i32 @op_mul(i32 %x) {\nentry:\n  %r = mul i32 %x, 3\n  ret i32 %r\n}\n".into(),
            },
            LinkedFunctionReference {
                symbol: "op_add".into(),
                module_ll: "define i32 @op_add(i32 %x) {\nentry:\n  %r = add i32 %x, 10\n  ret i32 %r\n}\n".into(),
            },
            LinkedFunctionReference {
                symbol: "shade_red".into(),
                module_ll: "define <4 x float> @shade_red(<4 x float> %c) {\nentry:\n  %r = fmul <4 x float> %c, <float 1.0, float 0.0, float 0.0, float 1.0>\n  ret <4 x float> %r\n}\n".into(),
            },
            LinkedFunctionReference {
                symbol: "shade_blue".into(),
                module_ll: "define <4 x float> @shade_blue(<4 x float> %c) {\nentry:\n  %r = fmul <4 x float> %c, <float 0.0, float 0.0, float 1.0, float 1.0>\n  ret <4 x float> %r\n}\n".into(),
            },
        ];
        let linkage = LinkedFunctionLinkage {
            runtime_visible_functions: vis_fns,
            ..Default::default()
        };

        // Compute stage with runtime slot, null check, table size query, and indirect call
        let comp_entry = r#"
define void @main(ptr addrspace(1) %output, ptr addrspace(1) %table, ptr addrspace(1) %slots, i32 %tid) {
entry:
  %idx = zext i32 %tid to i64
  %sp = getelementptr inbounds i32, ptr addrspace(1) %slots, i64 %idx
  %slot = load i32, ptr addrspace(1) %sp, align 4
  %sz = call i32 @air.get_size_visible_function_table(ptr addrspace(1) %table)
  %fp = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %table, i32 %slot)
  %is_null = icmp eq ptr %fp, null
  %val = call i32 %fp(i32 7)
  %final = select i1 %is_null, i32 %sz, i32 %val
  %op = getelementptr inbounds i32, ptr addrspace(1) %output, i64 %idx
  store i32 %final, ptr addrspace(1) %op, align 4
  ret void
}
declare i32 @air.get_size_visible_function_table(ptr addrspace(1))
declare ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1), i32)
!air.kernel = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint"}
!4 = !{i32 1, !"air.visible_function_table", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"visible_function_table"}
!5 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint"}
!6 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint"}
"#;
        let (comp_spec, vft_info) = crate::specialize_linked_module_with_vft(
            comp_entry,
            crate::passes::Stage::Kernel,
            &linkage,
        )
        .expect("specialize compute runtime VFT");
        let info = vft_info.expect("vft metadata");
        assert_eq!(info.abi_version, 1);
        assert_eq!(info.header_words, 1);
        assert_eq!(info.tables.len(), 1);
        assert_eq!(info.tables[0].param_index, 1);
        assert_eq!(info.tables[0].metal_index, 1);
        // Sorted deterministically by symbol name: op_add=1, op_mul=2, shade_blue=3, shade_red=4
        assert_eq!(info.handles[0].handle_id, 1);
        assert_eq!(info.handles[0].symbol, "op_add");
        assert_eq!(info.handles[1].handle_id, 2);
        assert_eq!(info.handles[1].symbol, "op_mul");
        assert!(!comp_spec.contains("unreachable"), "must have safe default:\n{comp_spec}");
        assert!(comp_spec.contains("i32 1, label %case_1"), "{comp_spec}");
        assert!(comp_spec.contains("i32 2, label %case_2"), "{comp_spec}");
        assert!(!comp_spec.contains("label %case_3"), "incompatible signature must be excluded:\n{comp_spec}");

        let (comp_spv, comp_refl) = crate::translate_sanitized_native_reflected_unvalidated(
            &comp_spec,
            crate::passes::Stage::Kernel,
            std::path::Path::new(""),
            crate::passes::TransformOptions::default(),
            None,
        )
        .expect("translate compute runtime VFT");
        let comp_asm = crate::disassemble(&comp_spv).unwrap();
        assert!(comp_asm.contains("OpSwitch"), "{comp_asm}");
        assert!(!comp_asm.contains("OpUnreachable"), "{comp_asm}");
        assert!(
            comp_refl.bindings.iter().any(|b| b.metal_index == 1 && b.descriptor.is_some()),
            "VFT buffer must be bound at metal_index 1: {comp_refl:?}"
        );

        // Fragment stage with runtime VFT
        let frag_entry = r#"
define <4 x float> @fs_vft(<4 x float> %col, ptr addrspace(1) %table, ptr addrspace(1) %slot_buf) {
entry:
  %slot = load i32, ptr addrspace(1) %slot_buf, align 4
  %fp = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %table, i32 %slot)
  %out = call <4 x float> %fp(<4 x float> %col)
  ret <4 x float> %out
}
declare ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1), i32)
!air.fragment = !{!0}
!0 = !{ptr @fs_vft, !1, !2}
!1 = !{!3}
!2 = !{!4, !5, !6}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!4 = !{i32 0, !"air.fragment_input", !"col", !"air.perspective", !"air.arg_type_name", !"float4"}
!5 = !{i32 1, !"air.visible_function_table", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"visible_function_table"}
!6 = !{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint"}
"#;
        let (frag_spec, frag_vft) = crate::specialize_linked_module_with_vft(
            frag_entry,
            crate::passes::Stage::Fragment,
            &linkage,
        )
        .expect("specialize fragment runtime VFT");
        assert_eq!(frag_vft.unwrap().tables[0].metal_index, 0);
        let (frag_spv, _) = crate::translate_sanitized_native_reflected_unvalidated(
            &frag_spec,
            crate::passes::Stage::Fragment,
            std::path::Path::new(""),
            crate::passes::TransformOptions::default(),
            None,
        )
        .expect("translate fragment runtime VFT");
        let frag_asm = crate::disassemble(&frag_spv).unwrap();
        assert!(frag_asm.contains("OpEntryPoint Fragment"), "{frag_asm}");
        assert!(frag_asm.contains("OpSwitch"), "{frag_asm}");
        assert!(!frag_asm.contains("OpUnreachable"), "{frag_asm}");

        // Vertex stage with runtime VFT
        let vert_entry = r#"
define <4 x float> @vs_vft(<4 x float> %pos, ptr addrspace(1) %table) {
entry:
  %fp = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %table, i32 0)
  %out = call <4 x float> %fp(<4 x float> %pos)
  ret <4 x float> %out
}
declare ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1), i32)
!air.vertex = !{!0}
!0 = !{ptr @vs_vft, !1, !2}
!1 = !{!3}
!2 = !{!4, !5}
!3 = !{!"air.position", !"air.arg_type_name", !"float4"}
!4 = !{i32 0, !"air.vertex_input", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"float4"}
!5 = !{i32 1, !"air.visible_function_table", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"visible_function_table"}
"#;
        let (vert_spec, _) = crate::specialize_linked_module_with_vft(
            vert_entry,
            crate::passes::Stage::Vertex,
            &linkage,
        )
        .expect("specialize vertex runtime VFT");
        let (vert_spv, _) = crate::translate_sanitized_native_reflected_unvalidated(
            &vert_spec,
            crate::passes::Stage::Vertex,
            std::path::Path::new(""),
            crate::passes::TransformOptions::default(),
            None,
        )
        .expect("translate vertex runtime VFT");
        let vert_asm = crate::disassemble(&vert_spv).unwrap();
        assert!(vert_asm.contains("OpEntryPoint Vertex"), "{vert_asm}");
        assert!(vert_asm.contains("OpSwitch"), "{vert_asm}");
    }

    #[test]
    fn runtime_vft_rejects_unmatched_indirect_call_signature() {
        let entry = r#"
define void @main(ptr addrspace(1) %out, ptr addrspace(1) %table) {
entry:
  %fp = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %table, i32 0)
  %v = call i32 %fp(i32 1, i32 2)
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
declare ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1), i32)
!air.kernel = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"uint"}
!4 = !{i32 1, !"air.visible_function_table", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"visible_function_table"}
"#;
        let linkage = LinkedFunctionLinkage {
            runtime_visible_functions: vec![LinkedFunctionReference {
                symbol: "only_float".into(),
                module_ll: "define float @only_float(float %x) {\n  ret float %x\n}\n".into(),
            }],
            ..Default::default()
        };
        let err = crate::specialize_linked_module_with_vft(
            entry,
            crate::passes::Stage::Kernel,
            &linkage,
        )
        .unwrap_err();
        assert!(err.contains("no matching linked visible function"), "{err}");
    }

    #[test]
    fn runtime_vft_supports_select_helper_threading_is_null_and_void_buffer_callbacks() {
        let entry = r#"
define void @main(ptr addrspace(1) %out, ptr addrspace(1) %table, i32 %tid) {
entry:
  %tbl_null = call i1 @air.is_null_visible_function_table(ptr addrspace(1) %table)
  %fp0 = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %table, i32 0)
  %fp1 = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %table, i32 1)
  %sel = select i1 %tbl_null, ptr %fp0, ptr %fp1
  call void @invoke_writer(ptr %sel, ptr addrspace(1) %out, i32 %tid)
  ret void
}
define internal void @invoke_writer(ptr %cb, ptr addrspace(1) %dst, i32 %idx) {
entry:
  call void %cb(ptr addrspace(1) %dst, i32 %idx)
  ret void
}
declare i1 @air.is_null_visible_function_table(ptr addrspace(1))
declare ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1), i32)
!air.kernel = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint"}
!4 = !{i32 1, !"air.visible_function_table", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"visible_function_table"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint"}
"#;
        let linkage = LinkedFunctionLinkage {
            runtime_visible_functions: vec![
                LinkedFunctionReference {
                    symbol: "write_a".into(),
                    module_ll: "define void @write_a(ptr addrspace(1) %dst, i32 %idx) {\nentry:\n  %z = zext i32 %idx to i64\n  %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i64 %z\n  store i32 111, ptr addrspace(1) %p, align 4\n  ret void\n}\n".into(),
                },
                LinkedFunctionReference {
                    symbol: "write_b".into(),
                    module_ll: "define void @write_b(ptr addrspace(1) %dst, i32 %idx) {\nentry:\n  %z = zext i32 %idx to i64\n  %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i64 %z\n  store i32 222, ptr addrspace(1) %p, align 4\n  ret void\n}\n".into(),
                },
            ],
            ..Default::default()
        };
        let (spec, info) = crate::specialize_linked_module_with_vft(
            entry,
            crate::passes::Stage::Kernel,
            &linkage,
        )
        .expect("specialize helper-threaded VFT");
        assert_eq!(info.unwrap().handles.len(), 2);
        let (spv, _) = crate::translate_sanitized_native_reflected_unvalidated(
            &spec,
            crate::passes::Stage::Kernel,
            std::path::Path::new(""),
            crate::passes::TransformOptions::default(),
            None,
        )
        .expect("translate helper-threaded VFT");
        let asm = crate::disassemble(&spv).unwrap();
        assert!(asm.contains("OpSwitch"), "{asm}");
        assert!(!asm.contains("OpUnreachable"), "{asm}");
    }

    #[test]
    fn runtime_vft_supports_same_library_visible_functions_and_rejects_conflicts() {
        let same_lib_entry = r#"
define i32 @vis_inc(i32 %x) {
entry:
  %y = add i32 %x, 1
  ret i32 %y
}
define i32 @vis_dbl(i32 %x) {
entry:
  %y = mul i32 %x, 2
  ret i32 %y
}
define void @main(ptr addrspace(1) %out, ptr addrspace(1) %table, i32 %tid) {
entry:
  %fp = call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %table, i32 %tid)
  %v = call i32 %fp(i32 %tid)
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
declare ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1), i32)
!air.kernel = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"uint"}
!4 = !{i32 1, !"air.visible_function_table", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"visible_function_table"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint"}
"#;
        // Case 1: whole single-MTLLibrary passed for every visible function.
        let whole_linkage = LinkedFunctionLinkage {
            runtime_visible_functions: vec![
                LinkedFunctionReference {
                    symbol: "vis_inc".into(),
                    module_ll: same_lib_entry.into(),
                },
                LinkedFunctionReference {
                    symbol: "vis_dbl".into(),
                    module_ll: same_lib_entry.into(),
                },
            ],
            ..Default::default()
        };
        let (spec_whole, info_whole) = crate::specialize_linked_module_with_vft(
            same_lib_entry,
            crate::passes::Stage::Kernel,
            &whole_linkage,
        )
        .expect("whole single-MTLLibrary VFT");
        assert_eq!(info_whole.unwrap().handles.len(), 2);
        let (spv_whole, _) = crate::translate_sanitized_native_reflected_unvalidated(
            &spec_whole,
            crate::passes::Stage::Kernel,
            std::path::Path::new(""),
            crate::passes::TransformOptions::default(),
            None,
        )
        .expect("translate whole-library VFT");
        assert!(crate::disassemble(&spv_whole).unwrap().contains("OpSwitch"));

        // Case 2: split single-function module matching entry definition + external new function.
        let split_inc = "define i32 @vis_inc(i32 %x) {\nentry:\n  %y = add i32 %x, 1\n  ret i32 %y\n}\n";
        let ext_add5 = "define i32 @vis_add5(i32 %x) {\nentry:\n  %y = add i32 %x, 5\n  ret i32 %y\n}\n";
        let split_linkage = LinkedFunctionLinkage {
            runtime_visible_functions: vec![
                LinkedFunctionReference {
                    symbol: "vis_inc".into(),
                    module_ll: split_inc.into(),
                },
                LinkedFunctionReference {
                    symbol: "vis_add5".into(),
                    module_ll: ext_add5.into(),
                },
            ],
            ..Default::default()
        };
        let (spec_split, info_split) = crate::specialize_linked_module_with_vft(
            same_lib_entry,
            crate::passes::Stage::Kernel,
            &split_linkage,
        )
        .expect("split same-library + external VFT");
        assert_eq!(info_split.unwrap().handles.len(), 2);
        let (spv_split, _) = crate::translate_sanitized_native_reflected_unvalidated(
            &spec_split,
            crate::passes::Stage::Kernel,
            std::path::Path::new(""),
            crate::passes::TransformOptions::default(),
            None,
        )
        .expect("translate split same-library VFT");
        assert!(crate::disassemble(&spv_split).unwrap().contains("OpSwitch"));

        // Case 3: conflicting body for same-named visible function must be refused.
        let conflicting_inc =
            "define i32 @vis_inc(i32 %x) {\nentry:\n  %y = add i32 %x, 99\n  ret i32 %y\n}\n";
        let conflict_linkage = LinkedFunctionLinkage {
            runtime_visible_functions: vec![LinkedFunctionReference {
                symbol: "vis_inc".into(),
                module_ll: conflicting_inc.into(),
            }],
            ..Default::default()
        };
        let err = crate::specialize_linked_module_with_vft(
            same_lib_entry,
            crate::passes::Stage::Kernel,
            &conflict_linkage,
        )
        .unwrap_err();
        assert!(err.contains("conflicts") && err.contains("vis_inc"), "{err}");
    }

    #[test]
    fn runtime_vft_fragment_constant_vector_and_attributed_args_lower_cleanly() {
        // Reproduces macOS 26.7.2 Apple AIR from `test-metal3-function-tables` (`vft_fs`):
        // indirect VFT call passing an inline `<4 x float>` constant vector literal (plus `noundef`
        // and multi-arg scalar + constant vector variants).
        let frag_lib = r#"
define <4 x float> @color_red(<4 x float> %c) {
entry:
  %a = extractelement <4 x float> %c, i32 3
  %r = insertelement <4 x float> <float 1.000000e+00, float 0.000000e+00, float 0.000000e+00, float poison>, float %a, i32 3
  ret <4 x float> %r
}
define <4 x float> @color_green(<4 x float> %c) {
entry:
  %a = extractelement <4 x float> %c, i32 3
  %r = insertelement <4 x float> <float 0.000000e+00, float 1.000000e+00, float 0.000000e+00, float poison>, float %a, i32 3
  ret <4 x float> %r
}
define <4 x float> @mix_color(float %scale, <4 x float> %base) {
entry:
  %s0 = insertelement <4 x float> poison, float %scale, i32 0
  %sv = shufflevector <4 x float> %s0, <4 x float> poison, <4 x i32> zeroinitializer
  %r = fmul <4 x float> %base, %sv
  ret <4 x float> %r
}
define <4 x float> @vft_fs(<4 x float> %pos, ptr addrspace(1) %table, ptr addrspace(2) %slot_buf) {
entry:
  %slot = load i32, ptr addrspace(2) %slot_buf, align 4
  %fp = tail call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %table, i32 %slot)
  %c0 = tail call <4 x float> %fp(<4 x float> <float 0.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>)
  %fp2 = tail call ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1) %table, i32 2)
  %c1 = tail call noundef <4 x float> %fp2(float noundef 5.000000e-01, <4 x float> noundef <float 1.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>)
  %sum = fadd <4 x float> %c0, %c1
  ret <4 x float> %sum
}
declare ptr @air.get_function_pointer_visible_function_table(ptr addrspace(1), i32)
!air.fragment = !{!0}
!0 = !{ptr @vft_fs, !1, !2}
!1 = !{!3}
!2 = !{!4, !5, !6}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4"}
!5 = !{i32 1, !"air.visible_function_table", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"visible_function_table<float4(float4)>"}
!6 = !{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint"}
"#;
        let linkage = LinkedFunctionLinkage {
            runtime_visible_functions: vec![
                LinkedFunctionReference {
                    symbol: "color_red".into(),
                    module_ll: frag_lib.into(),
                },
                LinkedFunctionReference {
                    symbol: "color_green".into(),
                    module_ll: frag_lib.into(),
                },
                LinkedFunctionReference {
                    symbol: "mix_color".into(),
                    module_ll: frag_lib.into(),
                },
            ],
            ..Default::default()
        };
        let (spec, vft_info) = crate::specialize_linked_module_with_vft(
            frag_lib,
            crate::passes::Stage::Fragment,
            &linkage,
        )
        .expect("specialize fragment VFT with constant vector args");
        assert!(vft_info.is_some());
        assert!(
            spec.contains("define internal <4 x float> @metal2vulkan.vft.dispatch.0(i32 %metal2vulkan_handle, <4 x float> %arg0)"),
            "{spec}"
        );
        assert!(
            spec.contains("define internal <4 x float> @metal2vulkan.vft.dispatch.1(i32 %metal2vulkan_handle, float %arg0, <4 x float> %arg1)"),
            "{spec}"
        );
        let (spv, _) = crate::translate_sanitized_native_reflected_unvalidated(
            &spec,
            crate::passes::Stage::Fragment,
            std::path::Path::new(""),
            crate::passes::TransformOptions::default(),
            None,
        )
        .expect("translate fragment VFT with constant vector args");
        let asm = crate::disassemble(&spv).expect("disassemble fragment VFT");
        assert!(asm.contains("OpEntryPoint Fragment"), "{asm}");
        assert!(asm.contains("OpSwitch "), "{asm}");
        assert!(!asm.contains("OpUnreachable"), "{asm}");
    }
}
