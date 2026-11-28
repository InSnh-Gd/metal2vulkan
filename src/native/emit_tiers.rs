//! Emitter entry points for the primary representation and structurally selected alternatives
//! (inline+SROA, raw buffers, address-domain lowering, and relooper feed). Each composes pre-parse
//! AIR lowering, typed parsing, and [`Emitter`] with a different buffer or CFG model. `lib.rs`
//! selects among them from emitter errors and owned structural facts before validation.

use super::ir::{LlFunction, LlType, LlValue, TypedValue};
use super::*;
use crate::meta;

pub fn emit_vulkan_spirv(san_ll: &str) -> Result<Vec<u8>, String> {
    let kern = meta::parse_air_kernel_meta(san_ll);
    let entry_name = meta::entry_name(san_ll, "kernel");
    Ok(emit_vulkan_spirv_with_sidecar(
        san_ll,
        kern.as_ref(),
        entry_name.as_deref(),
        kern.as_ref().map(|meta| &meta.buffer_layouts),
        &HashSet::new(),
    )?
    .into_bytes())
}

/// Test adapter for CFG synthesis: parse the function shell so parameters/module state follow the
/// ordinary path, replace its body with the finalized typed carriers, then run the unchanged emitter.
/// This avoids serializing a carrier through the deliberately partial debug-text renderer and proves
/// synthetic blocks are consumable by the real graph-driven emission substrate.
#[cfg(test)]
pub(in crate::native) fn emit_vulkan_spirv_from_typed_blocks(
    function_shell: &str,
    blocks: Vec<crate::native::cfg::BodyBlock>,
) -> Result<Vec<u8>, String> {
    let mut parsed = LlModule::parse(function_shell)?;
    let [function] = parsed.functions.as_mut_slice() else {
        return Err(format!(
            "native emitter: typed-block test adapter needs exactly one function, got {}",
            parsed.functions.len()
        ));
    };
    function.blocks = blocks;
    Ok(finalize_emission(Emitter::new(parsed), None, function_shell)?.into_bytes())
}

pub(crate) fn emit_vulkan_spirv_with_sidecar(
    san_ll: &str,
    kern: Option<&meta::KernMeta>,
    entry_name: Option<&str>,
    buffer_layouts: Option<&HashMap<u32, meta::AirType>>,
    direct_buffers: &HashSet<u32>,
) -> Result<crate::emit_sidecar::EmittedSpirv, String> {
    emit_vulkan_spirv_with_outcome(san_ll, kern, entry_name, buffer_layouts, direct_buffers)
        .map_err(|failure| failure.error)
}

pub(crate) fn emit_vulkan_spirv_with_outcome(
    san_ll: &str,
    kern: Option<&meta::KernMeta>,
    entry_name: Option<&str>,
    buffer_layouts: Option<&HashMap<u32, meta::AirType>>,
    direct_buffers: &HashSet<u32>,
) -> Result<crate::emit_sidecar::EmittedSpirv, crate::emit_sidecar::EmissionFailure> {
    emit_vulkan_spirv_inner(
        san_ll,
        false,
        kern,
        entry_name,
        buffer_layouts,
        direct_buffers,
    )
}

/// Re-emit with the narrowly scoped primitive metadata inference for a cross-buffer pointer phi.
/// This is a diagnostic emitter mode. Production uses owned type facts to select its representation.
pub fn emit_vulkan_spirv_with_primitive_phi_metadata(san_ll: &str) -> Result<Vec<u8>, String> {
    let kern = meta::parse_air_kernel_meta(san_ll);
    let entry_name = meta::entry_name(san_ll, "kernel");
    Ok(emit_vulkan_spirv_with_primitive_phi_metadata_sidecar(
        san_ll,
        kern.as_ref(),
        entry_name.as_deref(),
        kern.as_ref().map(|meta| &meta.buffer_layouts),
        &HashSet::new(),
    )?
    .into_bytes())
}

pub(crate) fn emit_vulkan_spirv_with_primitive_phi_metadata_sidecar(
    san_ll: &str,
    kern: Option<&meta::KernMeta>,
    entry_name: Option<&str>,
    buffer_layouts: Option<&HashMap<u32, meta::AirType>>,
    direct_buffers: &HashSet<u32>,
) -> Result<crate::emit_sidecar::EmittedSpirv, String> {
    emit_vulkan_spirv_inner(
        san_ll,
        true,
        kern,
        entry_name,
        buffer_layouts,
        direct_buffers,
    )
    .map_err(|failure| failure.error)
}

fn emit_vulkan_spirv_inner(
    san_ll: &str,
    primitive_phi_metadata: bool,
    kern: Option<&meta::KernMeta>,
    entry_name: Option<&str>,
    buffer_layouts: Option<&HashMap<u32, meta::AirType>>,
    direct_buffers: &HashSet<u32>,
) -> Result<crate::emit_sidecar::EmittedSpirv, crate::emit_sidecar::EmissionFailure> {
    // Apply the shared pre-emit AIR-text lowering before parse. Alternate constructions see it
    // because the production entry applies it before re-emission; this entry's copy is retained for
    // direct callers, and already-lowered text is a no-op guard. See `super::lower_air_text`.
    let retry_debug = crate::env_vars::retry_debug();
    if retry_debug {
        eprintln!("[retry-debug] native emit: AIR normalizations start");
    }
    let san_ll = super::lower_air_text(san_ll);
    // Scalarize any scalar/vector pointer-merge before parse (floor-safe: a no-op unless the module
    // carries a `<N x T>*`/`T*` merge the emitter rejects outright). See `vec_scalar_merge`.
    let san_ll = vec_scalar_merge::lower_vector_scalar_pointer_merge(&san_ll);
    // A pointer select over distinct buffers is deliberately deferred into value-domain load/store
    // replay. When that value reaches an internal call, inline only the consuming helper before the
    // first emission so no unrepresentable standalone pointer crosses a SPIR-V function boundary.
    let pointer_consumers = inline::inline_pointer_select_consumers(&san_ll, entry_name);
    let san_ll = pointer_consumers.source;
    if retry_debug {
        eprintln!("[retry-debug] native emit: AIR normalizations complete; typed parse start");
    }
    // A descriptor-relative byte cursor lives in emitter state, not in an SSA value, and Logical
    // addressing forbids handing the callee the derived pointer instead. The one representation
    // that keeps the callee's accesses on the buffer is the one with no call boundary: splice the
    // refused helper calls into their callers in the AIR text and emit that source instead.
    //
    // Emission raises the first refusal it reaches and stops, so one pass names one call site.
    // Splicing it and re-emitting names the next, and each pass removes at least one call from an
    // acyclic internal call graph, so the loop converges; only a module that already failed enters
    // it, and the bound keeps the failure path from re-emitting without end.
    let mut source = san_ll;
    let mut spliced_calls = 0usize;
    let mut first_failure = None;
    for _ in 0..MAX_CURSOR_CALL_SPLICES {
        let failure = match emit_lowered_air_text(
            &source,
            primitive_phi_metadata,
            kern,
            entry_name,
            buffer_layouts,
            direct_buffers,
            // Splicing a multi-block helper into its caller enlarges the entry CFG exactly as the
            // pointer-consumer inliner does; select the bounded whole-CFG constructor from that
            // fact.
            pointer_consumers.requires_relooper || spliced_calls > 0,
        ) {
            Ok(emitted) => return Ok(emitted),
            Err(failure) => failure,
        };
        let Some(spliced) = (if failure.rejected.cursor_call_sites.is_empty() {
            None
        } else {
            inline::inline_cursor_call_sites(&source, &failure.rejected.cursor_call_sites)
        }) else {
            // The first refusal is the fact worth reporting: it names the seam. A later error is a
            // property of a source shape the module never had, so it only annotates that one.
            return Err(match first_failure {
                None => failure,
                Some(error) => crate::emit_sidecar::EmissionFailure {
                    error: format!(
                        "{error}; with {spliced_calls} refused call(s) spliced: {}",
                        failure.error
                    ),
                    rejected: failure.rejected,
                },
            });
        };
        spliced_calls += failure.rejected.cursor_call_sites.len();
        first_failure.get_or_insert(failure.error);
        if retry_debug {
            eprintln!(
                "[retry-debug] native emit: retrying with {spliced_calls} cursor call site(s) spliced"
            );
        }
        source = spliced;
    }
    Err(crate::emit_sidecar::EmissionFailure::from_error(format!(
        "native emitter: more than {MAX_CURSOR_CALL_SPLICES} helper calls carry a \
         descriptor-relative byte cursor that cannot cross the call"
    )))
}

/// How many refused helper calls one module may have spliced before the retry gives up. Measured
/// over the 14579-source corpus: the deepest module needs 20, and no module reaches this bound.
const MAX_CURSOR_CALL_SPLICES: usize = 32;

/// Emit one already-lowered AIR module. Every text normalization has run; this is the parse,
/// representation-selection, and emission tail that a retry over rewritten text repeats verbatim.
fn emit_lowered_air_text(
    san_ll: &str,
    primitive_phi_metadata: bool,
    kern: Option<&meta::KernMeta>,
    entry_name: Option<&str>,
    buffer_layouts: Option<&HashMap<u32, meta::AirType>>,
    direct_buffers: &HashSet<u32>,
    requires_relooper: bool,
) -> Result<crate::emit_sidecar::EmittedSpirv, crate::emit_sidecar::EmissionFailure> {
    let retry_debug = crate::env_vars::retry_debug();
    let san_ll = san_ll.to_string();
    let mut parsed = if primitive_phi_metadata {
        LlModule::parse_with_primitive_phi_metadata_and_stage_meta(
            &san_ll,
            kern,
            entry_name,
            direct_buffers,
        )
    } else {
        LlModule::parse_with_stage_meta_and_direct_buffers(
            &san_ll,
            kern,
            entry_name,
            direct_buffers,
        )
    }
    .map_err(crate::emit_sidecar::EmissionFailure::from_error)?;
    let large_buffer_roots = large_buffer_addressing_roots(&parsed);
    let large_buffer_addressing = !large_buffer_roots.is_empty();
    let requires_device_addresses =
        large_buffer_addressing || requires_device_pointer_model(&parsed);
    if retry_debug {
        eprintln!(
            "[retry-debug] native emit: requires_device_addresses={requires_device_addresses} \
             large_buffer_addressing={large_buffer_addressing}"
        );
    }
    // A metadata-owned aggregate cannot replace a scalar/vector pointee while preserving the source
    // GEP paths. Select the raw word model from the typed source graph before the first emission.
    // Aggregate aliases stay typed so exact source ordinals and AIR offsets can reconcile them.
    let raw_layout_params = if requires_device_addresses {
        HashSet::new()
    } else {
        parsed
            .functions
            .iter()
            .find(|function| entry_name.is_some_and(|entry| function.name == entry))
            .into_iter()
            .flat_map(|function| 0..function.params.len())
            .filter_map(|index| {
                parsed
                    .entry_param_requires_raw_layout(entry_name, index as u32)
                    .then_some(index as u32)
            })
            .collect::<HashSet<_>>()
    };
    let flat_raw_interface_params = parsed
        .functions
        .iter()
        .find(|function| entry_name.is_some_and(|entry| function.name == entry))
        .into_iter()
        .flat_map(|function| function.params.iter().enumerate())
        .filter_map(|(index, (name, _))| {
            parsed
                .call_connected_raw_params
                .contains(&(entry_name?.to_owned(), name.clone()))
                .then_some(index as u32)
        })
        .chain(raw_layout_params.iter().copied())
        .collect::<HashSet<_>>();
    if !raw_layout_params.is_empty() {
        mark_entry_buffer_params_raw(&mut parsed, entry_name, &raw_layout_params);
        parsed.propagate_raw_buffer_params();
    }
    // Physical-address construction changes pointer representation module-wide and can therefore
    // fail before a live indirect call reports its missing linked-function input. Preserve that
    // structurally prior dependency diagnostic only on modules that actually select BDA; logical
    // modules retain their ordinary function-constant pruning and retry behavior.
    if requires_device_addresses {
        if let Some(error) = parsed
            .functions
            .iter()
            .flat_map(|function| function.carrier_insts())
            .filter_map(|inst| inst.value_call_error().as_deref())
            .find(|error| error.contains("unsupported indirect call through function pointer"))
        {
            return Err(crate::emit_sidecar::EmissionFailure::from_error(
                error.to_string(),
            ));
        }
    }
    if requires_device_addresses {
        mark_all_device_buffers_raw(&mut parsed, false);
    }
    if retry_debug {
        eprintln!("[retry-debug] native emit: typed parse complete; emission start");
    }
    let mut emitter = Emitter::new(parsed);
    if requires_device_addresses {
        emitter = emitter.with_bda_device_pointers();
    }
    if large_buffer_addressing {
        emitter = emitter.with_large_buffer_addressing(large_buffer_roots);
    }
    if requires_relooper {
        emitter = emitter.with_relooper_feed();
    }
    let mut emitted = finalize_emission_outcome(emitter, buffer_layouts, &san_ll)?;
    emitted
        .sidecar
        .flat_raw_buffer_params
        .extend(flat_raw_interface_params);
    Ok(emitted)
}

fn local_allocation_roots(function: &ir::LlFunction, value: &str) -> HashSet<String> {
    let mut roots = HashSet::new();
    let mut pending = vec![value.to_string()];
    let mut seen = HashSet::new();
    while let Some(name) = pending.pop() {
        if !seen.insert(name.clone()) {
            continue;
        }
        let Some(inst) = function
            .carrier_insts()
            .find(|inst| inst.result.as_deref() == Some(name.as_str()))
        else {
            continue;
        };
        if inst.alloca_ty().is_some() {
            roots.insert(name);
        } else if let Some(gep) = inst.gep().as_deref() {
            if let LlValue::Local(base) = &gep.base.value {
                pending.push(base.clone());
            }
        } else if let Some((_, base)) = inst.identity_ptr_bitcast() {
            pending.push(base.to_string());
        } else if inst.opcode == "freeze"
            || inst.phi_incoming().is_some()
            || inst.select_arms().is_some()
        {
            inst.visit_uses(|source| pending.push(source.to_string()));
        }
    }
    roots
}

fn pointer_parameter_roots(function: &ir::LlFunction, value: &str) -> HashSet<usize> {
    let params = function
        .params
        .iter()
        .enumerate()
        .filter(|(_, (_, ty))| matches!(ty, LlType::Ptr(0..=2)))
        .map(|(index, (name, _))| (name.as_str(), index))
        .collect::<HashMap<_, _>>();
    let mut roots = HashSet::new();
    let mut pending = vec![value.to_string()];
    let mut seen = HashSet::new();
    while let Some(name) = pending.pop() {
        if !seen.insert(name.clone()) {
            continue;
        }
        if let Some(index) = params.get(name.as_str()) {
            roots.insert(*index);
            continue;
        }
        let Some(inst) = function
            .carrier_insts()
            .find(|inst| inst.result.as_deref() == Some(name.as_str()))
        else {
            continue;
        };
        if let Some(gep) = inst.gep().as_deref() {
            if let LlValue::Local(base) = &gep.base.value {
                pending.push(base.clone());
            }
        } else if let Some((_, base)) = inst.identity_ptr_bitcast() {
            pending.push(base.to_string());
        } else if let Some(load) = inst.load().as_deref() {
            if let LlValue::Local(slot) = &load.ptr.value {
                let allocations = local_allocation_roots(function, slot);
                if !allocations.is_empty() {
                    for store in function
                        .carrier_insts()
                        .filter_map(|inst| inst.store().as_deref())
                    {
                        if let (LlValue::Local(value), LlValue::Local(destination)) =
                            (&store.0.value, &store.1.value)
                        {
                            if matches!(store.0.ty, LlType::Ptr(_))
                                && !local_allocation_roots(function, destination)
                                    .is_disjoint(&allocations)
                            {
                                pending.push(value.clone());
                            }
                        }
                    }
                }
            }
        } else if matches!(
            inst.opcode.as_str(),
            "freeze" | "ptrtoint" | "inttoptr" | "add" | "sub"
        ) || inst.phi_incoming().is_some()
            || inst.select_arms().is_some()
        {
            inst.visit_uses(|source| pending.push(source.to_string()));
        }
    }
    roots
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IntRange {
    min: i128,
    max: i128,
}

impl IntRange {
    const ZERO: Self = Self { min: 0, max: 0 };

    fn point(value: i128) -> Self {
        Self {
            min: value,
            max: value,
        }
    }

    fn full() -> Self {
        Self {
            min: i128::MIN,
            max: i128::MAX,
        }
    }

    fn signed(bits: u32) -> Self {
        if bits == 0 || bits >= 127 {
            return Self::full();
        }
        let half = 1i128 << (bits - 1);
        Self {
            min: -half,
            max: half - 1,
        }
    }

    fn unsigned(bits: u32) -> Self {
        if bits == 0 || bits >= 127 {
            return Self::full();
        }
        Self {
            min: 0,
            max: (1i128 << bits) - 1,
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    fn checked_add(self, other: Self) -> Self {
        self.min
            .checked_add(other.min)
            .zip(self.max.checked_add(other.max))
            .map_or_else(Self::full, |(min, max)| Self { min, max })
    }

    fn checked_sub(self, other: Self) -> Self {
        self.min
            .checked_sub(other.max)
            .zip(self.max.checked_sub(other.min))
            .map_or_else(Self::full, |(min, max)| Self { min, max })
    }

    fn checked_mul(self, other: Self) -> Self {
        let products = [
            self.min.checked_mul(other.min),
            self.min.checked_mul(other.max),
            self.max.checked_mul(other.min),
            self.max.checked_mul(other.max),
        ];
        let [Some(first), Some(second), Some(third), Some(fourth)] = products else {
            return Self::full();
        };
        Self {
            min: first.min(second).min(third).min(fourth),
            max: first.max(second).max(third).max(fourth),
        }
    }

    fn scaled(self, factor: u64) -> Self {
        self.checked_mul(Self::point(i128::from(factor)))
    }

    fn clamp(self, bounds: Self) -> Self {
        let min = self.min.max(bounds.min);
        let max = self.max.min(bounds.max);
        if min <= max {
            Self { min, max }
        } else {
            Self::full()
        }
    }

    fn needs_64bit_addressing(self) -> bool {
        self.max > i128::from(u32::MAX) || self.min < i128::from(i32::MIN)
    }
}

fn integer_bits(parsed: &LlModule, ty: &LlType) -> Option<u32> {
    match parsed.resolve_known_type(ty) {
        LlType::Int(bits) => Some(bits),
        _ => None,
    }
}

fn unsigned_constant(value: &LlValue, bits: u32) -> Option<u128> {
    if bits > 128 {
        return None;
    }
    let mask = if bits == 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let value = match value {
        LlValue::Zero => 0,
        LlValue::Int(value) | LlValue::Hex(value) => u128::from(*value),
        LlValue::SignedInt(value) => *value as i128 as u128,
        _ => return None,
    };
    Some(value & mask)
}

fn signed_constant(value: &LlValue, bits: u32) -> Option<i128> {
    let value = unsigned_constant(value, bits)?;
    if bits == 0 {
        return None;
    }
    if bits == 128 {
        return Some(value as i128);
    }
    let sign = 1u128 << (bits - 1);
    if value & sign == 0 {
        return Some(value as i128);
    }
    let extended = value | (!0u128 << bits);
    Some(extended as i128)
}

fn size_align(parsed: &LlModule, ty: &LlType) -> Option<(u64, u64)> {
    crate::layout::raw_size_align(
        ty,
        &|ty| Ok::<LlType, String>(parsed.resolve_known_type(ty)),
        parsed.air_data_layout.as_ref(),
    )
    .ok()
}

fn member_offset(parsed: &LlModule, fields: &[LlType], member: usize) -> Option<u64> {
    let field = fields.get(member)?;
    let mut offset = 0u64;
    for field in &fields[..member] {
        let (size, align) = size_align(parsed, field)?;
        if align == 0 {
            return None;
        }
        offset = offset.div_ceil(align).checked_mul(align)?;
        offset = offset.checked_add(size)?;
    }
    let (_, align) = size_align(parsed, field)?;
    if align == 0 {
        return None;
    }
    offset.div_ceil(align).checked_mul(align)
}

fn integer_range(
    parsed: &LlModule,
    defs: &HashMap<&str, &crate::native::tir::TirInst>,
    ty: &LlType,
    value: &LlValue,
    visiting: &mut HashSet<String>,
) -> IntRange {
    let Some(bits) = integer_bits(parsed, ty) else {
        return IntRange::full();
    };
    let fallback = IntRange::signed(bits);
    if let Some(value) = signed_constant(value, bits) {
        return IntRange::point(value);
    }
    let LlValue::Local(name) = value else {
        return fallback;
    };
    let Some(inst) = defs.get(name.as_str()) else {
        return fallback;
    };
    if !visiting.insert(name.clone()) {
        return fallback;
    }

    let operands = inst
        .operands
        .iter()
        .filter_map(crate::native::tir::TirOperand::as_typed_value)
        .collect::<Vec<_>>();
    let range = match inst.opcode.as_str() {
        "freeze" => operands.first().map_or(fallback, |operand| {
            integer_range(parsed, defs, &operand.ty, &operand.value, visiting)
        }),
        "select" => {
            inst.select_arms().as_ref().map_or(fallback, |arms| {
                integer_range(parsed, defs, &arms.0.ty, &arms.0.value, visiting).union(
                    integer_range(parsed, defs, &arms.1.ty, &arms.1.value, visiting),
                )
            })
        }
        "phi" => inst
            .phi_incoming()
            .as_ref()
            .map_or(fallback, |(ty, incoming)| {
                let mut values = incoming.iter();
                let Some((first, _)) = values.next() else {
                    return fallback;
                };
                values.fold(
                    integer_range(parsed, defs, ty, first, visiting),
                    |range, (value, _)| {
                        range.union(integer_range(parsed, defs, ty, value, visiting))
                    },
                )
            }),
        "and" => operands
            .iter()
            .find_map(|operand| {
                let mask = unsigned_constant(&operand.value, bits)?;
                (bits > 0 && mask < (1u128 << (bits - 1))).then(|| IntRange {
                    min: 0,
                    max: mask.min(i128::MAX as u128) as i128,
                })
            })
            .unwrap_or(fallback),
        "or" | "xor" if operands.len() == 2 => {
            let zero_lhs = unsigned_constant(&operands[0].value, bits) == Some(0);
            let zero_rhs = unsigned_constant(&operands[1].value, bits) == Some(0);
            if zero_lhs {
                integer_range(parsed, defs, &operands[1].ty, &operands[1].value, visiting)
            } else if zero_rhs {
                integer_range(parsed, defs, &operands[0].ty, &operands[0].value, visiting)
            } else {
                fallback
            }
        }
        "add" | "sub" | "mul" if operands.len() == 2 => {
            let lhs = integer_range(parsed, defs, &operands[0].ty, &operands[0].value, visiting);
            let rhs = integer_range(parsed, defs, &operands[1].ty, &operands[1].value, visiting);
            match inst.opcode.as_str() {
                "add" => lhs.checked_add(rhs),
                "sub" => lhs.checked_sub(rhs),
                _ => lhs.checked_mul(rhs),
            }
        }
        "shl" if operands.len() == 2 => {
            let shift = signed_constant(&operands[1].value, bits)
                .and_then(|shift| u32::try_from(shift).ok());
            shift
                .and_then(|shift| {
                    (shift < bits && shift < 64).then(|| {
                        integer_range(parsed, defs, &operands[0].ty, &operands[0].value, visiting)
                            .scaled(1u64 << shift)
                    })
                })
                .unwrap_or(fallback)
        }
        "zext" => operands.first().map_or(fallback, |operand| {
            integer_bits(parsed, &operand.ty)
                .map_or(fallback, IntRange::unsigned)
                .clamp(IntRange::unsigned(bits))
        }),
        "sext" => operands.first().map_or(fallback, |operand| {
            integer_range(parsed, defs, &operand.ty, &operand.value, visiting)
                .clamp(IntRange::signed(bits))
        }),
        "trunc" => fallback,
        _ => fallback,
    };
    visiting.remove(name);
    // Integer arithmetic wraps modulo the declared width. An interval that crosses the signed
    // domain therefore cannot be narrowed by intersecting it with that domain: wrapping can place
    // the result on the opposite side. Keep the whole domain whenever overflow is possible.
    if range.min < fallback.min || range.max > fallback.max {
        fallback
    } else {
        range
    }
}

fn gep_byte_offset_range(
    parsed: &LlModule,
    source_ty: &LlType,
    indices: &[TypedValue],
    mut index_range: impl FnMut(&TypedValue) -> IntRange,
) -> Option<IntRange> {
    let mut offset = IntRange::ZERO;
    let mut cur = parsed.resolve_known_type(source_ty);
    for (position, index) in indices.iter().enumerate() {
        if position == 0 {
            let (stride, _) = size_align(parsed, &cur)?;
            offset = offset.checked_add(index_range(index).scaled(stride));
            continue;
        }
        match cur {
            LlType::Struct(fields) => {
                let member = signed_constant(&index.value, integer_bits(parsed, &index.ty)?)?;
                let member = usize::try_from(member).ok()?;
                let field = fields.get(member)?.clone();
                offset = offset.checked_add(IntRange::point(i128::from(member_offset(
                    parsed, &fields, member,
                )?)));
                cur = parsed.resolve_known_type(&field);
            }
            LlType::Array(elem, _) => {
                let (size, align) = size_align(parsed, &elem)?;
                if align == 0 {
                    return None;
                }
                let stride = size.div_ceil(align).checked_mul(align)?;
                offset = offset.checked_add(index_range(index).scaled(stride));
                cur = parsed.resolve_known_type(&elem);
            }
            LlType::Vector(elem, _) => {
                let (stride, _) = size_align(parsed, &elem)?;
                offset = offset.checked_add(index_range(index).scaled(stride));
                cur = parsed.resolve_known_type(&elem);
            }
            _ => return None,
        }
    }
    Some(offset)
}

pub(super) fn constant_gep_byte_offset(
    parsed: &LlModule,
    gep: &crate::native::ir::LlGep,
) -> Option<i128> {
    let offset = gep_byte_offset_range(parsed, &gep.source_ty, &gep.indices, |index| {
        integer_bits(parsed, &index.ty)
            .and_then(|bits| signed_constant(&index.value, bits))
            .map_or_else(IntRange::full, IntRange::point)
    })?;
    (offset.min == offset.max).then_some(offset.min)
}

fn merge_root_ranges(into: &mut HashMap<usize, IntRange>, from: &HashMap<usize, IntRange>) {
    for (root, range) in from {
        into.entry(*root)
            .and_modify(|current| *current = current.union(*range))
            .or_insert(*range);
    }
}

fn pointer_root_ranges(
    parsed: &LlModule,
    function: &LlFunction,
    defs: &HashMap<&str, &crate::native::tir::TirInst>,
    value: &LlValue,
    visiting: &mut HashSet<String>,
) -> Option<HashMap<usize, IntRange>> {
    if let LlValue::Local(name) = value {
        if let Some(index) = function
            .params
            .iter()
            .position(|(param, ty)| param == name && matches!(ty, LlType::Ptr(0..=2)))
        {
            return Some(HashMap::from([(index, IntRange::ZERO)]));
        }
    }
    let LlValue::Local(name) = value else {
        return None;
    };
    let inst = defs.get(name.as_str())?;
    if !visiting.insert(name.clone()) {
        return None;
    }
    let ranges = if let Some(gep) = inst.gep().as_deref() {
        let ranges = pointer_root_ranges(parsed, function, defs, &gep.base.value, visiting)?;
        let offset = gep_byte_offset_range(parsed, &gep.source_ty, &gep.indices, |index| {
            integer_range(parsed, defs, &index.ty, &index.value, &mut HashSet::new())
        })?;
        Some(
            ranges
                .into_iter()
                .map(|(root, range)| (root, range.checked_add(offset)))
                .collect(),
        )
    } else if let Some((_, base)) = inst.identity_ptr_bitcast() {
        pointer_root_ranges(
            parsed,
            function,
            defs,
            &LlValue::Local(base.to_string()),
            visiting,
        )
    } else if inst.opcode == "freeze" {
        let operand = inst.operands.first().and_then(|op| op.as_typed_value())?;
        pointer_root_ranges(parsed, function, defs, &operand.value, visiting)
    } else if let Some(arms) = inst.select_arms().as_ref() {
        let mut ranges = pointer_root_ranges(parsed, function, defs, &arms.0.value, visiting)?;
        merge_root_ranges(
            &mut ranges,
            &pointer_root_ranges(parsed, function, defs, &arms.1.value, visiting)?,
        );
        Some(ranges)
    } else if let Some((_, incoming)) = inst.phi_incoming().as_ref() {
        let mut ranges = HashMap::new();
        for (value, _) in incoming {
            merge_root_ranges(
                &mut ranges,
                &pointer_root_ranges(parsed, function, defs, value, visiting)?,
            );
        }
        Some(ranges)
    } else {
        None
    };
    visiting.remove(name);
    ranges
}

pub(super) fn large_buffer_addressing_roots(parsed: &LlModule) -> HashSet<(String, String)> {
    let functions_by_name = parsed
        .functions
        .iter()
        .map(|function| (function.name.as_str(), function))
        .collect::<HashMap<_, _>>();
    let mut large_params = parsed
        .metadata_data_buffer_params
        .iter()
        .filter(|key| !parsed.metadata_argument_buffer_params.contains(key))
        .filter_map(|(function_name, parameter_name)| {
            let function = functions_by_name.get(function_name.as_str())?;
            function
                .params
                .iter()
                .position(|(name, ty)| name == parameter_name && matches!(ty, LlType::Ptr(0..=2)))
                .map(|index| (function_name.clone(), index))
        })
        .collect::<HashSet<_>>();
    if large_params.is_empty() {
        return HashSet::new();
    }

    // A direct entry buffer can reach a helper through another GEP/bitcast/phi. Propagate the
    // "rooted in an ordinary top-level buffer" fact across call edges before looking at indexing.
    loop {
        let mut additions = Vec::new();
        for function in &parsed.functions {
            for inst in function.carrier_insts() {
                let Some(call) = inst.call().as_deref() else {
                    continue;
                };
                let Some(callee) = functions_by_name.get(call.callee.as_str()) else {
                    continue;
                };
                for (callee_index, argument) in call.args.iter().enumerate() {
                    let LlValue::Local(argument_name) = &argument.value else {
                        continue;
                    };
                    if !pointer_parameter_roots(function, argument_name)
                        .into_iter()
                        .any(|index| large_params.contains(&(function.name.clone(), index)))
                    {
                        continue;
                    }
                    let Some((_, callee_ty)) = callee.params.get(callee_index) else {
                        continue;
                    };
                    if matches!(callee_ty, LlType::Ptr(0..=2))
                        && !large_params.contains(&(call.callee.clone(), callee_index))
                    {
                        additions.push((call.callee.clone(), callee_index));
                    }
                }
            }
        }
        if additions.is_empty() {
            break;
        }
        large_params.extend(additions);
    }

    let mut selected = HashSet::new();
    for function in &parsed.functions {
        let defs = function
            .carrier_insts()
            .filter_map(|inst| inst.result.as_deref().map(|result| (result, inst)))
            .collect::<HashMap<_, _>>();
        for inst in function.carrier_insts() {
            if inst.opcode == "ptrtoint" {
                let mut roots = HashSet::new();
                inst.visit_uses(|source| roots.extend(pointer_parameter_roots(function, source)));
                selected.extend(
                    roots
                        .into_iter()
                        .filter(|index| large_params.contains(&(function.name.clone(), *index)))
                        .filter_map(|index| function.params.get(index))
                        .map(|(name, _)| (function.name.clone(), name.clone())),
                );
            }
            let Some(gep) = inst.gep().as_deref() else {
                continue;
            };
            let LlValue::Local(base) = &gep.base.value else {
                continue;
            };
            let Some(result) = inst.result.as_deref() else {
                continue;
            };
            let declared_wide_index = gep.indices.iter().any(|index| {
                let Some(bits) = integer_bits(parsed, &index.ty) else {
                    return false;
                };
                bits > 32 && unsigned_constant(&index.value, bits).is_none()
            });
            let root_ranges = pointer_root_ranges(
                parsed,
                function,
                &defs,
                &LlValue::Local(result.to_string()),
                &mut HashSet::new(),
            );
            let mut wide_roots = root_ranges
                .as_ref()
                .into_iter()
                .flatten()
                .filter_map(|(root, range)| range.needs_64bit_addressing().then_some(*root))
                .collect::<HashSet<_>>();
            if declared_wide_index {
                wide_roots.extend(pointer_parameter_roots(function, base));
            }
            if root_ranges.is_none() {
                let local_offset =
                    gep_byte_offset_range(parsed, &gep.source_ty, &gep.indices, |index| {
                        integer_range(parsed, &defs, &index.ty, &index.value, &mut HashSet::new())
                    });
                if local_offset.is_some_and(IntRange::needs_64bit_addressing) {
                    wide_roots.extend(pointer_parameter_roots(function, base));
                }
            }
            selected.extend(
                wide_roots
                    .into_iter()
                    .filter(|index| large_params.contains(&(function.name.clone(), *index)))
                    .filter_map(|index| function.params.get(index))
                    .map(|(name, _)| (function.name.clone(), name.clone())),
            );
        }
    }

    for function in &parsed.functions {
        for inst in function.carrier_insts() {
            let Some(call) = inst.call().as_deref() else {
                continue;
            };
            if !crate::air_intrinsics::is_icb_intrinsic(&call.callee) {
                continue;
            }
            for arg in &call.args {
                let LlValue::Local(arg_name) = &arg.value else {
                    continue;
                };
                if !matches!(arg.ty, LlType::Ptr(1 | 2)) {
                    continue;
                }
                selected.extend(
                    pointer_parameter_roots(function, arg_name)
                        .into_iter()
                        .filter(|index| large_params.contains(&(function.name.clone(), *index)))
                        .filter_map(|index| function.params.get(index))
                        .map(|(name, _)| (function.name.clone(), name.clone())),
                );
            }
        }
    }
    // A qualifying GEP may live in a helper. The helper parameter is then not a table root, so
    // select the caller-side roots that reach it as well. This keeps the checked table row attached
    // across the call (the emitter later inlines that boundary) without physicalizing unrelated
    // direct buffers such as an argument buffer whose only GEPs use constants.
    loop {
        let mut additions = HashSet::new();
        for function in &parsed.functions {
            for inst in function.carrier_insts() {
                let Some(call) = inst.call().as_deref() else {
                    continue;
                };
                let Some(callee) = functions_by_name.get(call.callee.as_str()) else {
                    continue;
                };
                for (callee_index, argument) in call.args.iter().enumerate() {
                    let Some((callee_param, _)) = callee.params.get(callee_index) else {
                        continue;
                    };
                    if !selected.contains(&(call.callee.clone(), callee_param.clone())) {
                        continue;
                    }
                    let LlValue::Local(argument_name) = &argument.value else {
                        continue;
                    };
                    additions.extend(
                        pointer_parameter_roots(function, argument_name)
                            .into_iter()
                            .filter_map(|index| function.params.get(index))
                            .map(|(name, _)| (function.name.clone(), name.clone())),
                    );
                }
            }
        }
        let previous_len = selected.len();
        selected.extend(additions);
        if selected.len() == previous_len {
            break;
        }
    }
    selected
}

pub(super) fn requires_large_buffer_addressing(parsed: &LlModule) -> bool {
    !large_buffer_addressing_roots(parsed).is_empty()
}

/// Whether the typed AIR graph uses a reconstructed device pointer as a byte address, or an
/// ordinary top-level buffer through a runtime 64-bit GEP.
pub(super) fn requires_device_address_model(parsed: &LlModule) -> bool {
    requires_device_pointer_model(parsed) || requires_large_buffer_addressing(parsed)
}

/// Whether the typed AIR graph uses a reconstructed device pointer as a byte address.
///
/// Pointer-shaped values also carry opaque texture and acceleration-structure handles in AIR. Their
/// type alone must not select PhysicalStorageBuffer64. Start from runtime pointer-producing loads or
/// `inttoptr`, propagate through pointer-preserving SSA nodes, and require the address model only at a
/// memory/address consumer (or a stable ABI operation whose contract consumes a device address).
fn requires_device_pointer_model(parsed: &LlModule) -> bool {
    if parsed.functions.iter().any(|function| {
        function.carrier_insts().any(|inst| {
            inst.call().as_deref().is_some_and(|call| {
                crate::air_intrinsics::is_icb_intrinsic(&call.callee)
                    || call.callee == "__m2v.rq.prim_table_bda"
            })
        })
    }) {
        return true;
    }
    fn local_is(value: &LlValue, values: &HashSet<String>) -> bool {
        matches!(value, LlValue::Local(name) if values.contains(name))
    }

    fn is_constant_index(value: &LlValue) -> bool {
        matches!(
            value,
            LlValue::Zero | LlValue::Int(_) | LlValue::SignedInt(_) | LlValue::Hex(_)
        )
    }

    fn gep_reaches_float(source: &LlType, indices: &[TypedValue]) -> bool {
        let mut current = source.clone();
        for index in indices.iter().skip(1) {
            current = match current {
                LlType::Array(element, _) | LlType::Vector(element, _) => *element,
                LlType::Struct(fields) => {
                    let member = match index.value {
                        LlValue::Int(value) | LlValue::Hex(value) => usize::try_from(value).ok(),
                        LlValue::SignedInt(value) => usize::try_from(value).ok(),
                        LlValue::Zero => Some(0),
                        _ => None,
                    };
                    let Some(field) = member.and_then(|member| fields.get(member)).cloned() else {
                        return false;
                    };
                    field
                }
                _ => return false,
            };
        }
        current == LlType::Float
    }

    let functions_by_name = parsed
        .functions
        .iter()
        .map(|function| (function.name.as_str(), function))
        .collect::<HashMap<_, _>>();
    let has_device_buffer_array =
        parsed
            .metadata_data_buffer_params
            .iter()
            .any(|(function_name, parameter_name)| {
                parsed.functions.iter().any(|function| {
                    function.name == *function_name
                        && function.params.iter().any(|(name, ty)| {
                            name == parameter_name && matches!(ty, LlType::Ptr(0))
                        })
                })
            });

    // An integer atomic over a float-typed device slot is a bit-pattern operation. Logical SPIR-V
    // cannot form the required integer pointer view (`OpBitcast` may not consume that logical
    // pointer), while the physical-address model can express the same address with either pointee.
    // Trace through opaque-pointer identity aliases to the typed GEP/load fact before choosing the
    // representation; local/workgroup atomics are deliberately excluded.
    for function in &parsed.functions {
        let aliases = function
            .carrier_insts()
            .filter_map(|inst| inst.identity_ptr_bitcast())
            .map(|(result, base)| (result.to_string(), base.to_string()))
            .collect::<HashMap<_, _>>();
        for inst in function.carrier_insts() {
            let Some(call) = inst.call().as_deref() else {
                continue;
            };
            if !call.callee.starts_with("air.atomic.global") || !call.callee.ends_with(".i32") {
                continue;
            }
            let Some(LlValue::Local(argument)) = call.args.first().map(|arg| &arg.value) else {
                continue;
            };
            let mut root = argument;
            let mut seen = HashSet::new();
            while seen.insert(root.clone()) {
                let Some(base) = aliases.get(root) else {
                    break;
                };
                root = base;
            }
            let inferred_float = parsed
                .ptr_pointees
                .get(&(function.name.clone(), root.clone()))
                .or_else(|| {
                    parsed
                        .metadata_primitive_buffer_pointees
                        .get(&(function.name.clone(), root.clone()))
                })
                .is_some_and(|pointee| matches!(pointee, LlType::Float));
            let gep_float = function.carrier_insts().any(|inst| {
                inst.result.as_ref() == Some(root)
                    && inst
                        .gep()
                        .as_deref()
                        .is_some_and(|gep| gep_reaches_float(&gep.source_ty, &gep.indices))
            });
            if inferred_float || gep_float {
                return true;
            }
        }
    }

    let mut address_consuming_params = HashSet::<(String, usize)>::new();
    for function in &parsed.functions {
        for (index, (param, ty)) in function.params.iter().enumerate() {
            if !matches!(ty, LlType::Ptr(1 | 2)) {
                continue;
            }
            let consumed = function.carrier_insts().any(|inst| {
                inst.gep().as_deref().is_some_and(
                    |gep| matches!(&gep.base.value, LlValue::Local(name) if name == param),
                ) || inst.load().as_deref().is_some_and(
                    |load| matches!(&load.ptr.value, LlValue::Local(name) if name == param),
                ) || inst.store().as_deref().is_some_and(
                    |(_, pointer)| matches!(&pointer.value, LlValue::Local(name) if name == param),
                ) || inst.call().as_deref().is_some_and(|call| {
                    call.callee.starts_with("air.atomic.global")
                        && call
                            .args
                            .iter()
                            .any(|arg| matches!(&arg.value, LlValue::Local(name) if name == param))
                })
            });
            if consumed {
                address_consuming_params.insert((function.name.clone(), index));
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for function in &parsed.functions {
            let params = function
                .params
                .iter()
                .enumerate()
                .map(|(index, (name, _))| (name.as_str(), index))
                .collect::<HashMap<_, _>>();
            for inst in function.carrier_insts() {
                let Some(call) = inst.call().as_deref() else {
                    continue;
                };
                if !functions_by_name.contains_key(call.callee.as_str()) {
                    continue;
                }
                for (callee_index, arg) in call.args.iter().enumerate() {
                    if !address_consuming_params.contains(&(call.callee.clone(), callee_index)) {
                        continue;
                    }
                    let LlValue::Local(argument) = &arg.value else {
                        continue;
                    };
                    let Some(caller_index) = params.get(argument.as_str()).copied() else {
                        continue;
                    };
                    if address_consuming_params.insert((function.name.clone(), caller_index)) {
                        changed = true;
                    }
                }
            }
        }
    }

    // Track the narrower helper contract that specifically reaches a global atomic. Dynamic raw
    // cursors only require a physical representation when they cross such a boundary; ordinary
    // helper loads and stores are already representable by the logical raw-buffer lowering.
    let mut atomic_consuming_params = HashSet::<(String, usize)>::new();
    for function in &parsed.functions {
        for inst in function.carrier_insts() {
            let Some(call) = inst.call().as_deref() else {
                continue;
            };
            if !call.callee.starts_with("air.atomic.global") {
                continue;
            }
            for arg in &call.args {
                let LlValue::Local(argument) = &arg.value else {
                    continue;
                };
                atomic_consuming_params.extend(
                    pointer_parameter_roots(function, argument)
                        .into_iter()
                        .map(|index| (function.name.clone(), index)),
                );
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for function in &parsed.functions {
            for inst in function.carrier_insts() {
                let Some(call) = inst.call().as_deref() else {
                    continue;
                };
                if !functions_by_name.contains_key(call.callee.as_str()) {
                    continue;
                }
                for (callee_index, arg) in call.args.iter().enumerate() {
                    if !atomic_consuming_params.contains(&(call.callee.clone(), callee_index)) {
                        continue;
                    }
                    let LlValue::Local(argument) = &arg.value else {
                        continue;
                    };
                    for caller_index in pointer_parameter_roots(function, argument) {
                        if atomic_consuming_params.insert((function.name.clone(), caller_index)) {
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    // The integer atomic may live in a helper whose opaque pointer parameter has already acquired
    // the atomic's i32 use type. Trace that helper contract back to entry parameters before choosing
    // an address model: if an atomic-consuming parameter is structurally rooted in a float buffer,
    // its integer access is a same-address bit-pattern view and requires physical addressing just
    // like the direct in-function case above.
    if atomic_consuming_params
        .iter()
        .any(|(function_name, index)| {
            functions_by_name
                .get(function_name.as_str())
                .and_then(|function| function.params.get(*index))
                .is_some_and(|(name, ty)| {
                    matches!(ty, LlType::Ptr(1))
                        && parsed
                            .metadata_primitive_buffer_pointees
                            .get(&(function_name.clone(), name.clone()))
                            .is_some_and(|pointee| matches!(pointee, LlType::Float))
                })
        })
    {
        return true;
    }

    for function in &parsed.functions {
        // Visible callbacks receive device-buffer-array state through an opaque generic pointer.
        // A load from that state is nevertheless a device address when the loaded value is used as
        // the base of a GEP whose declared source element is a device pointer. Preserve that typed
        // GEP fact instead of treating the opaque `ptr` spelling as a resource handle.
        let generic_device_address_bases = function
            .carrier_insts()
            .filter_map(|inst| inst.gep().as_deref())
            .filter(|gep| matches!(gep.source_ty, LlType::Ptr(1)))
            .filter_map(|gep| match &gep.base.value {
                LlValue::Local(name) => Some(name.clone()),
                _ => None,
            })
            .collect::<HashSet<_>>();
        // Both device and constant pointers loaded from an argument buffer are addresses when
        // dereferenced or offset. Opaque resource handles used only by AIR texture calls and plain
        // null comparisons remain payloads and do not select the physical address model.
        let mut argument_buffer_addresses = function
            .carrier_insts()
            .filter(|inst| matches!(inst.result_ty.as_ref(), Some(LlType::Ptr(1 | 2))))
            .filter(|inst| {
                inst.load()
                    .as_deref()
                    .is_some_and(|load| matches!(load.ptr.ty, LlType::Ptr(2)))
            })
            .filter_map(|inst| inst.result.clone())
            .collect::<HashSet<_>>();
        let mut changed = true;
        while changed {
            changed = false;
            for inst in function.carrier_insts() {
                let Some(result) = inst.result.as_ref() else {
                    continue;
                };
                if argument_buffer_addresses.contains(result)
                    || !matches!(inst.result_ty.as_ref(), Some(LlType::Ptr(1 | 2)))
                {
                    continue;
                }
                if matches!(
                    inst.opcode.as_str(),
                    "bitcast" | "freeze" | "phi" | "select"
                ) {
                    let mut source_is_address = false;
                    inst.visit_uses(|name| {
                        source_is_address |= argument_buffer_addresses.contains(name)
                    });
                    if source_is_address {
                        argument_buffer_addresses.insert(result.clone());
                        changed = true;
                    }
                }
            }
        }
        if function.carrier_insts().any(|inst| {
            inst.gep()
                .as_deref()
                .is_some_and(|gep| local_is(&gep.base.value, &argument_buffer_addresses))
                || inst
                    .load()
                    .as_deref()
                    .is_some_and(|load| local_is(&load.ptr.value, &argument_buffer_addresses))
                || inst.store().as_deref().is_some_and(|(_, pointer)| {
                    local_is(&pointer.value, &argument_buffer_addresses)
                })
                || inst.call().as_deref().is_some_and(|call| {
                    call.args.iter().enumerate().any(|(index, arg)| {
                        local_is(&arg.value, &argument_buffer_addresses)
                            && (call.callee.starts_with("air.atomic.global")
                                || address_consuming_params.contains(&(call.callee.clone(), index)))
                    })
                })
        }) {
            return true;
        }

        // A logical raw-buffer helper parameter can carry a constant descriptor-relative cursor,
        // but a runtime cursor would require passing a pointer between incompatible logical pointer
        // types. Select the physical-address representation before emission when such a cursor
        // crosses an ordinary helper boundary. This is derived from the same raw-buffer facts and
        // typed GEP graph that emission consumes; source inlining is not needed to expose it.
        let mut raw_param_offsets = function
            .params
            .iter()
            .filter(|(name, ty)| {
                matches!(ty, LlType::Ptr(1))
                    && parsed
                        .raw_buffer_params
                        .contains(&(function.name.clone(), name.clone()))
            })
            .map(|(name, _)| (name.clone(), false))
            .collect::<HashMap<_, _>>();
        let mut changed = true;
        while changed {
            changed = false;
            for inst in function.carrier_insts() {
                let Some(result) = inst.result.as_ref() else {
                    continue;
                };
                if raw_param_offsets.contains_key(result) {
                    continue;
                }
                let derived = if let Some(gep) = inst.gep().as_deref() {
                    let LlValue::Local(base) = &gep.base.value else {
                        continue;
                    };
                    raw_param_offsets.get(base).copied().map(|dynamic| {
                        dynamic
                            || gep
                                .indices
                                .iter()
                                .any(|index| !is_constant_index(&index.value))
                    })
                } else if let Some((_, base)) = inst.identity_ptr_bitcast() {
                    raw_param_offsets.get(base).copied()
                } else {
                    None
                };
                if let Some(dynamic) = derived {
                    raw_param_offsets.insert(result.clone(), dynamic);
                    changed = true;
                }
            }
        }
        if function.carrier_insts().any(|inst| {
            inst.call().as_deref().is_some_and(|call| {
                !call.callee.starts_with("air.")
                    && !call.callee.starts_with("llvm.")
                    && call.args.iter().enumerate().any(|(index, arg)| {
                        atomic_consuming_params.contains(&(call.callee.clone(), index))
                            && matches!(
                                &arg.value,
                                LlValue::Local(name)
                                    if raw_param_offsets.get(name) == Some(&true)
                            )
                    })
            })
        }) {
            return true;
        }

        let mut addresses = function
            .carrier_insts()
            .filter(|inst| {
                matches!(inst.result_ty.as_ref(), Some(LlType::Ptr(1 | 2)))
                    || (matches!(inst.result_ty.as_ref(), Some(LlType::Ptr(0)))
                        && inst
                            .result
                            .as_ref()
                            .is_some_and(|name| generic_device_address_bases.contains(name)))
            })
            .filter(|inst| {
                if inst.opcode == "load" {
                    // AIR device-buffer arrays store addresses in a private aggregate, then load a
                    // `ptr addrspace(1)` through a generic field cursor. That generic form is a BDA
                    // seed only when the entry metadata declares the array contract; ordinary
                    // local pointer staging must remain in the logical address model.
                    return inst.load().as_deref().is_some_and(|load| {
                        matches!(load.ptr.ty, LlType::Ptr(1 | 2)) || has_device_buffer_array
                    });
                }
                if inst.opcode != "inttoptr" {
                    return false;
                }
                inst.operands
                    .first()
                    .and_then(|operand| operand.as_typed_value())
                    .is_some_and(|source| {
                        !matches!(
                            source.value,
                            LlValue::Zero
                                | LlValue::Int(0)
                                | LlValue::SignedInt(0)
                                | LlValue::Hex(0)
                        )
                    })
            })
            .filter_map(|inst| inst.result.clone())
            .collect::<HashSet<_>>();
        if addresses.is_empty() {
            continue;
        }

        let mut changed = true;
        while changed {
            changed = false;
            for inst in function.carrier_insts() {
                let Some(result) = inst.result.as_ref() else {
                    continue;
                };
                if addresses.contains(result)
                    || !matches!(inst.result_ty.as_ref(), Some(LlType::Ptr(0..=2)))
                {
                    continue;
                }
                let forwards_address = inst.opcode == "bitcast"
                    || inst.opcode == "freeze"
                    || inst.opcode == "phi"
                    || inst.opcode == "select";
                if forwards_address {
                    let mut source_is_address = false;
                    inst.visit_uses(|name| source_is_address |= addresses.contains(name));
                    if source_is_address {
                        addresses.insert(result.clone());
                        changed = true;
                    }
                }
            }
        }

        for inst in function.carrier_insts() {
            if inst
                .gep()
                .as_deref()
                .is_some_and(|gep| local_is(&gep.base.value, &addresses))
                || inst
                    .load()
                    .as_deref()
                    .is_some_and(|load| local_is(&load.ptr.value, &addresses))
                || inst.store().as_deref().is_some_and(|(value, pointer)| {
                    local_is(&value.value, &addresses) || local_is(&pointer.value, &addresses)
                })
            {
                return true;
            }

            let Some(call) = inst.call().as_deref() else {
                continue;
            };
            let consumes_address = call.callee == "mtl.force_not_checked.load.i64.p1"
                || call.callee == "air.get_data_pointer_instance_acceleration_structure"
                || call.callee.starts_with("air.atomic.global")
                || (!call.callee.starts_with("air.") && !call.callee.starts_with("llvm."));
            if consumes_address && call.args.iter().any(|arg| local_is(&arg.value, &addresses)) {
                return true;
            }
        }
    }
    false
}

fn finalize_emission(
    emitter: Emitter,
    buffer_layouts: Option<&HashMap<u32, meta::AirType>>,
    san_ll: &str,
) -> Result<crate::emit_sidecar::EmittedSpirv, String> {
    finalize_emission_outcome(emitter, buffer_layouts, san_ll).map_err(|failure| failure.error)
}

fn finalize_all_buffers_raw_emission(
    emitter: Emitter,
    buffer_layouts: Option<&HashMap<u32, meta::AirType>>,
    san_ll: &str,
) -> Result<crate::emit_sidecar::EmittedSpirv, String> {
    let mut emitted = finalize_emission(emitter, buffer_layouts, san_ll)?;
    emitted.sidecar.all_device_buffers_raw = true;
    Ok(emitted)
}

fn finalize_emission_outcome(
    emitter: Emitter,
    buffer_layouts: Option<&HashMap<u32, meta::AirType>>,
    san_ll: &str,
) -> Result<crate::emit_sidecar::EmittedSpirv, crate::emit_sidecar::EmissionFailure> {
    let air_data_layout = crate::layout::AirDataLayout::from_ir(san_ll)
        .map_err(crate::emit_sidecar::EmissionFailure::from_error)?;
    let (mut module, sidecar) =
        emitter.emit_with_sidecar(buffer_layouts, air_data_layout.as_ref())?;
    add_native_module_capabilities(&mut module);
    Ok(crate::emit_sidecar::EmittedSpirv { module, sidecar })
}

/// Emit with every device/constant (`addrspace(1)`/`addrspace(2)`) buffer pointer param modeled raw
/// (byte-offset access on a `RuntimeArray<uint>` backing, which is view-agnostic). The R4 ground-truth
/// raw retry (`translate`'s pipeline) falls back to this for a module whose default typed emission
/// produces a structurally-valid-but-mistyped buffer access — the dominant pointer-merge frontier
/// class, where the buffer's declared SPIR-V block (its Metal argument-metadata layout) is a
/// divergent type tree from the AIR `getelementptr` view (a field split across two declared members,
/// a scalar buried in a declared sub-struct, or a view that traverses past a declared scalar leaf).
pub fn emit_vulkan_spirv_all_buffers_raw(san_ll: &str) -> Result<Vec<u8>, String> {
    let kern = meta::parse_air_kernel_meta(san_ll);
    let entry_name = meta::entry_name(san_ll, "kernel");
    Ok(emit_vulkan_spirv_all_buffers_raw_with_sidecar(
        san_ll,
        kern.as_ref(),
        entry_name.as_deref(),
        kern.as_ref().map(|meta| &meta.buffer_layouts),
        &HashSet::new(),
        &HashSet::new(),
        &HashSet::new(),
    )?
    .into_bytes())
}

pub(crate) fn emit_vulkan_spirv_all_buffers_raw_with_sidecar(
    san_ll: &str,
    kern: Option<&meta::KernMeta>,
    entry_name: Option<&str>,
    buffer_layouts: Option<&HashMap<u32, meta::AirType>>,
    direct_buffers: &HashSet<u32>,
    known_ordinary_plan_rejections: &HashSet<String>,
    known_ownership_plan_rejections: &HashSet<String>,
) -> Result<crate::emit_sidecar::EmittedSpirv, String> {
    let san_ll = vec_scalar_merge::lower_vector_scalar_pointer_merge(san_ll);
    let mut parsed = LlModule::parse_with_stage_meta_and_direct_buffers(
        &san_ll,
        kern,
        entry_name,
        direct_buffers,
    )?;
    let large_buffer_roots = large_buffer_addressing_roots(&parsed);
    let large_buffer_addressing = !large_buffer_roots.is_empty();
    mark_all_device_buffers_raw(&mut parsed, false);
    let mut emitter = Emitter::new(parsed).with_known_plan_rejections(
        known_ordinary_plan_rejections,
        known_ownership_plan_rejections,
    );
    if large_buffer_addressing {
        emitter = emitter
            .with_bda_device_pointers()
            .with_large_buffer_addressing(large_buffer_roots);
    }
    finalize_all_buffers_raw_emission(emitter, buffer_layouts, &san_ll)
}

/// Like [`emit_vulkan_spirv_all_buffers_raw`], but additionally models every threadgroup
/// (`addrspace(3)`) buffer pointer param raw (`RuntimeArray`/concrete-vector byte-offset access). The
/// explicit broad form is retained for the raw-tier diagnostic probe. Production does not escalate
/// to it after a construction or validation failure: typed AIR analysis marks only Workgroup
/// parameters whose connected pointee views require raw storage before the selected raw emission.
/// Marking every Workgroup parameter raw can make otherwise representable Logical pointer traffic
/// inexpressible, so this broad diagnostic form must not become a product fallback.
pub fn emit_vulkan_spirv_all_buffers_raw_with_workgroup(san_ll: &str) -> Result<Vec<u8>, String> {
    let kern = meta::parse_air_kernel_meta(san_ll);
    let entry_name = meta::entry_name(san_ll, "kernel");
    Ok(emit_vulkan_spirv_all_buffers_raw_with_workgroup_sidecar(
        san_ll,
        kern.as_ref(),
        entry_name.as_deref(),
        kern.as_ref().map(|meta| &meta.buffer_layouts),
        &HashSet::new(),
        &HashSet::new(),
        &HashSet::new(),
    )?
    .into_bytes())
}

pub(crate) fn emit_vulkan_spirv_all_buffers_raw_with_workgroup_sidecar(
    san_ll: &str,
    kern: Option<&meta::KernMeta>,
    entry_name: Option<&str>,
    buffer_layouts: Option<&HashMap<u32, meta::AirType>>,
    direct_buffers: &HashSet<u32>,
    known_ordinary_plan_rejections: &HashSet<String>,
    known_ownership_plan_rejections: &HashSet<String>,
) -> Result<crate::emit_sidecar::EmittedSpirv, String> {
    let san_ll = vec_scalar_merge::lower_vector_scalar_pointer_merge(san_ll);
    let mut parsed = LlModule::parse_with_stage_meta_and_direct_buffers(
        &san_ll,
        kern,
        entry_name,
        direct_buffers,
    )?;
    mark_all_device_buffers_raw(&mut parsed, true);
    finalize_all_buffers_raw_emission(
        Emitter::new(parsed).with_known_plan_rejections(
            known_ordinary_plan_rejections,
            known_ownership_plan_rejections,
        ),
        buffer_layouts,
        &san_ll,
    )
}

/// Emit the all-device/constant-buffer raw view with the structured-plan attempt forced off (the
/// `relooper_feed` path) so a caller that immediately runs the relooper can rebuild the CFG directly
/// from a guaranteed-unstructured complete module. This is an intermediate-only form:
/// it intentionally omits branch/loop structured merge hints, and it must never be adopted before
/// the relooper (and any required pointer rewrite) independently validates the result.
pub fn emit_vulkan_spirv_all_buffers_raw_relooper_feed(san_ll: &str) -> Result<Vec<u8>, String> {
    let kern = meta::parse_air_kernel_meta(san_ll);
    let entry_name = meta::entry_name(san_ll, "kernel");
    Ok(
        emit_vulkan_spirv_all_buffers_raw_relooper_feed_with_sidecar(
            san_ll,
            kern.as_ref(),
            entry_name.as_deref(),
            kern.as_ref().map(|meta| &meta.buffer_layouts),
            &HashSet::new(),
        )?
        .into_bytes(),
    )
}

pub(crate) fn emit_vulkan_spirv_all_buffers_raw_relooper_feed_with_sidecar(
    san_ll: &str,
    kern: Option<&meta::KernMeta>,
    entry_name: Option<&str>,
    buffer_layouts: Option<&HashMap<u32, meta::AirType>>,
    direct_buffers: &HashSet<u32>,
) -> Result<crate::emit_sidecar::EmittedSpirv, String> {
    let san_ll = vec_scalar_merge::lower_vector_scalar_pointer_merge(san_ll);
    let mut parsed = LlModule::parse_with_stage_meta_and_direct_buffers(
        &san_ll,
        kern,
        entry_name,
        direct_buffers,
    )?;
    let large_buffer_roots = large_buffer_addressing_roots(&parsed);
    let large_buffer_addressing = !large_buffer_roots.is_empty();
    let requires_device_addresses =
        large_buffer_addressing || requires_device_pointer_model(&parsed);
    mark_all_device_buffers_raw(&mut parsed, false);
    let mut emitter = Emitter::new(parsed).with_relooper_feed();
    if requires_device_addresses {
        // CFG ownership does not erase the source's address-domain requirement. The raw-relooper
        // construction must carry the same physical pointer representation selected by the primary
        // graph, otherwise integer atomics over float slots regress to illegal Logical bitcasts.
        emitter = emitter.with_bda_device_pointers();
    }
    if large_buffer_addressing {
        emitter = emitter.with_large_buffer_addressing(large_buffer_roots);
    }
    finalize_all_buffers_raw_emission(emitter, buffer_layouts, &san_ll)
}

/// Emit with every device/constant buffer modeled raw AND device-pointer (BDA) modeling enabled: a
/// device pointer (`addrspace(1)`) LOADED from a buffer word is its real 64-bit address (an
/// `OpConvertUToPtr` PhysicalStorageBuffer64 pointer), so the kernel can STORE it (a verbatim 8-byte
/// copy) and DEREFERENCE it (`address + struct/array offset`). This is the honest lowering of the
/// "BDA" frontier class — the Apple BVH builders that load a device pointer from one buffer, store it
/// into another, and walk it as a `MTLSWBVH*` struct (the `raw store for Ptr(1) is not covered yet`
/// emit gap). Byte-correct by construction: the stored bytes are the exact loaded address, the deref
/// is `address + offset` with no tag-bit manipulation (verified across the cluster), and the address
/// is a real Vulkan device address under `buffer_device_address`. The default Logical emit is never
/// altered unless construction selects this representation. The internal emitter's
/// `with_bda_device_pointers` mode owns the address conversion.
pub fn emit_vulkan_spirv_all_buffers_raw_bda(san_ll: &str) -> Result<Vec<u8>, String> {
    let kern = meta::parse_air_kernel_meta(san_ll);
    let entry_name = meta::entry_name(san_ll, "kernel");
    Ok(emit_vulkan_spirv_all_buffers_raw_bda_with_sidecar(
        san_ll,
        kern.as_ref(),
        entry_name.as_deref(),
        kern.as_ref().map(|meta| &meta.buffer_layouts),
        &HashSet::new(),
        &HashSet::new(),
        &HashSet::new(),
    )?
    .into_bytes())
}

pub(crate) fn emit_vulkan_spirv_all_buffers_raw_bda_with_sidecar(
    san_ll: &str,
    kern: Option<&meta::KernMeta>,
    entry_name: Option<&str>,
    buffer_layouts: Option<&HashMap<u32, meta::AirType>>,
    direct_buffers: &HashSet<u32>,
    known_ordinary_plan_rejections: &HashSet<String>,
    known_ownership_plan_rejections: &HashSet<String>,
) -> Result<crate::emit_sidecar::EmittedSpirv, String> {
    let san_ll = vec_scalar_merge::lower_vector_scalar_pointer_merge(san_ll);
    let mut parsed = LlModule::parse_with_stage_meta_and_direct_buffers(
        &san_ll,
        kern,
        entry_name,
        direct_buffers,
    )?;
    mark_all_device_buffers_raw(&mut parsed, false);
    finalize_all_buffers_raw_emission(
        Emitter::new(parsed)
            .with_known_plan_rejections(
                known_ordinary_plan_rejections,
                known_ownership_plan_rejections,
            )
            .with_bda_device_pointers(),
        buffer_layouts,
        &san_ll,
    )
}

/// Mark every device/constant (`addrspace(1)`/`addrspace(2)`) buffer pointer param of every function
/// raw in `parsed.raw_buffer_params`. With `include_workgroup`, also marks threadgroup
/// (`addrspace(3)`) buffer params (the explicit diagnostic form — see
/// [`emit_vulkan_spirv_all_buffers_raw_with_workgroup`]).
fn mark_all_device_buffers_raw(parsed: &mut LlModule, include_workgroup: bool) {
    let metadata_buffers = parsed.metadata_data_buffer_params.clone();
    let mut keys = Vec::new();
    for function in &parsed.functions {
        for (name, ty) in &function.params {
            let key = (function.name.clone(), name.clone());
            let raw = matches!(ty, ir::LlType::Ptr(1 | 2))
                || metadata_buffers.contains(&key)
                || (include_workgroup && matches!(ty, ir::LlType::Ptr(3 | 6)));
            if raw {
                keys.push(key);
            }
        }
    }
    for key in keys {
        parsed.raw_buffer_params.insert(key);
    }
}

fn mark_entry_buffer_params_raw(
    parsed: &mut LlModule,
    entry_name: Option<&str>,
    params: &HashSet<u32>,
) {
    let Some(entry_name) = entry_name else {
        return;
    };
    let keys = parsed
        .functions
        .iter()
        .find(|function| function.name == entry_name)
        .into_iter()
        .flat_map(|function| {
            function
                .params
                .iter()
                .enumerate()
                .filter_map(move |(index, (name, ty))| {
                    if params.contains(&(index as u32)) && matches!(ty, ir::LlType::Ptr(1 | 2)) {
                        Some((function.name.clone(), name.clone()))
                    } else {
                        None
                    }
                })
        })
        .collect::<Vec<_>>();
    parsed.raw_buffer_params.extend(keys);
}
