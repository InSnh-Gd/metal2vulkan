//! Native LLVM-IR -> Vulkan SPIR-V emitter.
//!
//! It emits a pre-interface Logical-addressing Shader module with the AIR entry as a normal
//! function, typed parameters, and an aggregate/vector return. Retained-SPIR-V interface and
//! lowering passes consume that module.

mod air_text;
mod async_copy;
mod cfg;
// Differential test support for the control-flow constructors (test builds only).
#[cfg(test)]
mod cfg_testkit;
mod constant_reads;
mod constfold;
mod guarded_reads;
// Read-only typed-SSA soundness / carrier-comparison / reject-census diagnostics (no emission path).
mod diagnostics;
mod dynamic_memcpy;
mod emitter;
// Emitter entry points for the primary and structurally selected alternate representations.
mod emit_tiers;
mod imageblock;
// Non-recursive internal-function inliner (pre-emit AIR-text pass).
mod inline;
pub(crate) mod ir;
mod lex;
mod opaque_image_select;
mod owned_cfg;
mod parse;
mod private_vector_word;
mod psb;
mod psb_value_select;
pub(crate) mod ray_intersection;
pub(crate) mod ray_query_air;
mod ray_query_motion;
mod reloop_nest;
mod relooper;
mod render;
// Owned-module construction rewrites and compatibility byte adapters.
mod rewrites;
mod static_sampler_table;
mod storage_alias_alloca;
mod storage_pool;
mod vec_scalar_merge;
mod wg_atomic;

// Parse-once typed SSA/CFG carrier used by production analysis, restructuring, and emission.
mod tir;

use crate::spirv_module::Instruction;
use crate::spirv_module::Module;
use crate::spirv_module::Operand;
/// The shared pre-emit AIR-text lowering: every representation that derives stage metadata or
/// emits from a module must observe the SAME program, so the passes that rewrite AIR text before
/// [`ir::LlModule::parse`] are composed here rather than chained at each call site. All members
/// borrow their input when they find nothing to do, so an ordinary module allocates nothing.
pub(crate) fn lower_air_text(san_ll: &str) -> std::borrow::Cow<'_, str> {
    let step1 = async_copy::lower_simdgroup_async_copy(san_ll);
    let step2 = match step1 {
        std::borrow::Cow::Borrowed(borrowed) => {
            dynamic_memcpy::lower_dynamic_length_memcpy(borrowed)
        }
        std::borrow::Cow::Owned(owned) => {
            std::borrow::Cow::Owned(dynamic_memcpy::lower_dynamic_length_memcpy_owned(owned))
        }
    };
    let step3 = match step2 {
        std::borrow::Cow::Borrowed(borrowed) => {
            static_sampler_table::lower_static_sampler_tables(borrowed)
        }
        std::borrow::Cow::Owned(owned) => std::borrow::Cow::Owned(
            static_sampler_table::lower_static_sampler_tables_owned(owned),
        ),
    };
    let step4 = match step3 {
        std::borrow::Cow::Borrowed(borrowed) => {
            storage_alias_alloca::promote_storage_alias_allocas(borrowed)
        }
        std::borrow::Cow::Owned(owned) => std::borrow::Cow::Owned(
            storage_alias_alloca::promote_storage_alias_allocas_owned(owned),
        ),
    };
    let step5 = match step4 {
        std::borrow::Cow::Borrowed(borrowed) => {
            storage_pool::lower_polymorphic_storage_pools(borrowed)
        }
        std::borrow::Cow::Owned(owned) => {
            std::borrow::Cow::Owned(storage_pool::lower_polymorphic_storage_pools_owned(owned))
        }
    };
    match step5 {
        std::borrow::Cow::Borrowed(borrowed) => {
            inline::inline_pointer_icmp_param_consumers(borrowed)
        }
        std::borrow::Cow::Owned(owned) => {
            std::borrow::Cow::Owned(inline::inline_pointer_icmp_param_consumers_owned(owned))
        }
    }
}

/// Owned counterpart of [`lower_air_text`], for callers that can relinquish the source buffer so a
/// rewrite drops the superseded text before typed parsing begins.
pub(crate) fn lower_air_text_owned(san_ll: String) -> String {
    inline::inline_pointer_icmp_param_consumers_owned(
        storage_pool::lower_polymorphic_storage_pools_owned(
            storage_alias_alloca::promote_storage_alias_allocas_owned(
                static_sampler_table::lower_static_sampler_tables_owned(
                    dynamic_memcpy::lower_dynamic_length_memcpy_owned(
                        async_copy::lower_simdgroup_async_copy_owned(san_ll),
                    ),
                ),
            ),
        ),
    )
}
pub use diagnostics::{
    cond_other_witness_report, irreducible_region_report, param_pointee_check,
    straddle_region_report, straddle_witness_report, structured_reject_loop_classes,
    structured_reject_reasons, tir_gep_pointee_report, tir_pointee_check, tir_self_check,
    tir_storage_check, tir_structured_self_check, ParamPointeeStats, PointeeCheckStats,
    StorageCheckStats, TirCheckStats,
};
#[cfg(test)]
pub(in crate::native) use emit_tiers::emit_vulkan_spirv_from_typed_blocks;
pub use emit_tiers::{
    emit_vulkan_spirv, emit_vulkan_spirv_all_buffers_raw, emit_vulkan_spirv_all_buffers_raw_bda,
    emit_vulkan_spirv_all_buffers_raw_relooper_feed,
    emit_vulkan_spirv_all_buffers_raw_with_workgroup,
    emit_vulkan_spirv_with_primitive_phi_metadata,
};
pub(crate) use emit_tiers::{
    emit_vulkan_spirv_all_buffers_raw_bda_with_sidecar,
    emit_vulkan_spirv_all_buffers_raw_relooper_feed_with_sidecar,
    emit_vulkan_spirv_all_buffers_raw_with_sidecar,
    emit_vulkan_spirv_all_buffers_raw_with_workgroup_sidecar, emit_vulkan_spirv_with_outcome,
    emit_vulkan_spirv_with_sidecar,
};
use emitter::Emitter;
use ir::LlModule;

pub(crate) fn inline_direct_function_pointer_consumers(
    san_ll: &str,
    direct_functions: &std::collections::HashSet<String>,
) -> String {
    inline::inline_direct_function_pointer_consumers(san_ll, direct_functions)
}

pub(crate) use owned_cfg::{
    owned_module_failure, owned_module_failures, scalar_width_capability, OwnedModuleFailure,
};
pub(crate) use parse::{
    parse_return_type as parse_llvm_return_type,
    parse_return_type_text as parse_llvm_return_type_text,
    parse_type_prefix as parse_llvm_type_prefix,
    parse_typed_value_type_text as parse_llvm_typed_value_type_text,
};
pub(crate) use rewrites::close_private_vector_word_views_module;
#[cfg(test)]
pub(crate) use rewrites::{address_construction_count, reset_address_construction_counts};
pub(crate) use rewrites::{
    close_inlined_bda_pointer_tables_module, construct_cfg_functions_module,
    construct_interface_cross_binding_pointer_merges_module,
    construct_interface_cross_binding_pointer_phis_module,
    construct_interface_cross_binding_pointer_values_module, construct_opaque_image_selects_module,
    construct_physical_atomic_pointer_lvalues_module, construct_workgroup_atomic_floats_module,
    eliminate_dead_pointer_values_module, eliminate_dead_values_module,
    lower_unobserved_bda_aggregate_pointer_fields_module, prune_constant_branches_module,
    prune_constant_cfg_module_if_changed, prune_unused_null_and_undef_constants_module,
    unowned_selection_header_labels,
};
pub use rewrites::{BOUNDED_RELOOPER_MAX_BLOCKS, CFG_EMIT_RELOOPER_MAX_BLOCKS};
use spirv::{Capability, Op, StorageClass, Word};
use std::collections::{HashMap, HashSet};

fn add_native_module_capabilities(module: &mut Module) {
    crate::spirv_variable_ptr::lower_storage_buffer_pointer_phis(module);
    crate::spirv_variable_ptr::lower_zero_base_storage_buffer_ptr_access_chains(module);
    let (has_storage_buffer_pointer_merge, has_other_pointer_merge) =
        crate::spirv_variable_ptr::variable_pointer_requirement(module);
    // This helper runs after post-finish module rewrites as well as fresh native emission. Those
    // rewrites can remove the last pointer-typed OpPhi/OpSelect/OpPtrAccessChain from a module that
    // already declared VariablePointers*. Keep the capability set closed over the current module
    // shape instead of only adding requirements; stale declarations are legal SPIR-V, but they force
    // native drivers down a variable-pointer compiler path.
    module
        .capabilities
        .retain(|inst| match inst.operands.as_slice() {
            [Operand::Capability(Capability::VariablePointersStorageBuffer)] => {
                has_storage_buffer_pointer_merge
            }
            [Operand::Capability(Capability::VariablePointers)] => has_other_pointer_merge,
            _ => true,
        });
    if has_storage_buffer_pointer_merge {
        require_capability(module, Capability::VariablePointersStorageBuffer);
    }
    if has_other_pointer_merge {
        require_capability(module, Capability::VariablePointers);
    }
}

fn require_capability(module: &mut Module, capability: Capability) {
    if module.capabilities.iter().any(|inst| {
        matches!(
            inst.operands.as_slice(),
            [Operand::Capability(existing)] if *existing == capability
        )
    }) {
        return;
    }
    module.capabilities.push(Instruction::new(
        Op::Capability,
        None,
        None,
        vec![Operand::Capability(capability)],
    ));
}

#[cfg(test)]
mod tests;

/// Whether the emitter will build this module against the physical-storage-buffer address model.
///
/// [`emit_tiers::requires_device_address_model`] answers this from the parsed pointer graph and is
/// what the emitter itself consults. Metadata-only reflection has to answer the same question to
/// know whether the module will carry a buffer-address table, and it used to answer it from a
/// line-prefix scan of the AIR text -- a second derivation of one fact, and the worse of the two:
/// over 2880 corpus sources the scan disagreed with the finished module 63 times, 13 of them by
/// reporting no table for a module that declares one. Asking the emitter's own predicate leaves 8.
///
/// The pre-parse normalizations are the ones [`emit_vulkan_spirv_with_sidecar`] applies before it
/// parses, so both callers read the same graph. Source that will not parse gets `false`: it will
/// not translate either, and there is no module for the answer to be right about.
pub(crate) fn requires_device_address_model_for_source(
    san_ll: &str,
    kern: Option<&crate::meta::KernMeta>,
    entry: Option<&str>,
) -> bool {
    let san_ll = lower_air_text(san_ll);
    let san_ll = vec_scalar_merge::lower_vector_scalar_pointer_merge(&san_ll);
    let san_ll = inline::inline_pointer_select_consumers(&san_ll, entry).source;
    ir::LlModule::parse_with_stage_meta(&san_ll, kern, entry)
        .is_ok_and(|parsed| emit_tiers::requires_device_address_model(&parsed))
}
