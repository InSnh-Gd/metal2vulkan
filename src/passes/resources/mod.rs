//! Resource and buffer-address discovery over the retained typed module.

use super::*;

mod bindings;
mod buffer_addresses;
mod buffer_registry;
mod collapse;
mod discovery;
pub(in crate::passes) mod fragment_control;
mod glsl_math;
mod gpu_argument_graph;
mod gpu_arguments;
pub(in crate::passes) mod lod_query;
mod nonuniform;
mod null_sampling;
mod null_texels;
mod quad_sampling;
mod query_select;
pub(in crate::passes) mod rewrites;
mod sampler_array;
mod sampler_usage;
mod selected_load;
mod texture_array;

pub(in crate::passes) use bindings::*;
pub(in crate::passes) use buffer_addresses::*;
pub(in crate::passes) use collapse::*;
pub(in crate::passes) use discovery::*;
pub(in crate::passes) use gpu_argument_graph::lower_argument_resource_graph;
pub(in crate::passes) use gpu_arguments::table_sampler_flag_word;
pub use gpu_arguments::{
    lower_argument_resource_tables, lower_argument_resource_tables_versioned,
    lower_argument_resource_tables_versioned_with_query_lod_replay,
    lower_argument_resource_tables_with_table_version,
    lower_argument_resource_tables_with_table_version_and_uniform_control_proof,
    validate_argument_resource_tables, ArgumentResourceField, ARGUMENT_RESOURCE_FIRST_SET,
    ARGUMENT_RESOURCE_ROOT_BINDING, ARGUMENT_RESOURCE_TABLE_BINDING,
};
pub(in crate::passes) use lod_query::lower_argument_lod_queries;
pub(in crate::passes) use nonuniform::decorate_nonuniform_descriptor_accesses;
pub(in crate::passes) use null_sampling::protect_argument_sampling;
pub(in crate::passes) use null_texels::guard_argument_texel_accesses;
pub(in crate::passes) use quad_sampling::lower_argument_implicit_lod;
pub(in crate::passes) use query_select::rewrite_resource_query_selects;
pub(in crate::passes) use sampler_array::materialize_sampler_array_loads;
pub(in crate::passes) use sampler_usage::select_sampler_operation_usage;
pub(in crate::passes) use selected_load::materialize_interface_selected_loads;
pub(in crate::passes) use texture_array::{
    materialize_texture_array_loads, retire_dead_pointer_projections,
    sink_loop_header_texture_array_loads,
};
