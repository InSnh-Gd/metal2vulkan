//! Typed facts carried beside native-emitted SPIR-V across the retained emit → passes seam.
//!
//! The sidecar is the sole carrier for these facts. It exists only through `passes::transform`;
//! every consumer runs before final id canonicalization.

use spirv::Word;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EmitSidecar {
    /// The emitter intentionally modeled every device/constant buffer through the raw byte/word
    /// representation. Interface construction uses this typed fact to preserve that representation's
    /// established closure ordering rather than applying the default typed-buffer fallback early.
    pub(crate) all_device_buffers_raw: bool,
    /// At least one direct device/constant buffer has a GEP that can exceed 32-bit byte offsets.
    /// Those roots are addressed through their 64-bit Vulkan device addresses, so runtime offsets
    /// are never narrowed to a StorageBuffer access-chain index. This also selects the v2
    /// buffer-address table metadata contract (addresses, lengths, access flags).
    pub(crate) large_buffer_addressing: bool,
    /// Final interface construction must represent any remaining cross-binding StorageBuffer
    /// closure in the address domain. Both all-raw constructors set this before passes begin so the
    /// resource phase owns the complete descriptor-pointer graph.
    pub(crate) construct_cross_binding_addresses: bool,
    /// Functions whose exact source CFG was rejected by the ordinary ownership planner. Same-CFG
    /// representation retries reuse this immutable result before trying construct-tree ownership.
    pub(crate) ordinary_plan_rejected_functions: HashSet<String>,
    /// Functions whose exact source CFG was rejected by the complete source-ownership ladder.
    /// Same-CFG representation retries can proceed directly to the bounded fallback constructor.
    pub(crate) ownership_plan_rejected_functions: HashSet<String>,
    /// Surviving functions whose final owned instruction graph contains a conditional or switch
    /// header without an adjacent merge declaration after source ownership planning and lowering.
    pub(crate) post_lowering_cfg_construction_functions: HashSet<String>,
    /// Parsed source vector ABI rules, threaded through every retry candidate into final layout.
    pub(crate) air_data_layout: Option<crate::layout::AirDataLayout>,
    /// Emitted `OpTypeStruct` id -> exact AIR member offsets, including backend padding members.
    pub(crate) air_struct_offsets: HashMap<Word, Vec<u32>>,
    /// One outcome for every entry buffer carrying `air.struct_type_info`. This keeps an exact AIR
    /// layout that could not be associated with the emitted type graph from disappearing silently.
    pub(crate) air_struct_layout_mappings: Vec<AirStructLayoutMapping>,
    /// Entry buffer ordinals whose AIR aggregate layout replaced a non-aggregate source pointee.
    /// Their native raw-word access paths are flat element indices and must be routed through member
    /// 0 of the existing `{ RuntimeArray<uint> }` interface block.
    pub(crate) flat_raw_buffer_params: HashSet<u32>,
    pub(crate) buffer_address_words: Vec<BufferAddressWord>,
    /// The length and access words of the same v2 address-table rows as `buffer_address_words`.
    /// The emitter uses them to materialize per-root bounds/permission checks; interface
    /// construction replaces each marker with a load from the corresponding table row.
    pub(crate) buffer_range_words: Vec<BufferRangeWord>,
    pub(crate) buffer_registry_guards: Vec<BufferRegistryGuard>,
    /// Exact constant byte address of a GEP result relative to one buffer root. This preserves the
    /// source aggregate layout across the native-emitter → remodeled-interface seam, where an
    /// overlapping struct/union may intentionally become a raw word block.
    pub(crate) buffer_access_offsets: Vec<BufferAccessOffset>,
    /// Affine byte address of a dynamic GEP relative to one buffer root. Each term is an emitted
    /// integer index id and its exact source-layout byte stride.
    pub(crate) buffer_access_affine_offsets: Vec<BufferAccessAffineOffset>,
    /// Final descriptor variable -> original emitted parameter pointee type. Raw interface blocks
    /// deliberately discard that aggregate shape; constant late access paths still need it as the
    /// exact AIR layout oracle.
    pub(crate) buffer_root_source_types: HashMap<Word, Word>,
    /// Pointer-handle value loaded from a fixed byte offset of a buffer parameter root. The root id
    /// is remapped with helper parameters during inlining, so the fact reaches the entry parameter
    /// without retaining a callee-local ordinal.
    pub(crate) buffer_pointer_field_loads: Vec<BufferPointerFieldLoad>,
    /// Pointer handle loaded from element `index` of a buffer parameter whose AIR element is one
    /// serialized 64-bit opaque handle (for example `array_ref<texture2d<...>>`).
    pub(crate) buffer_pointer_dynamic_field_loads: Vec<BufferPointerDynamicFieldLoad>,
    /// Actual serialized token words, independent of the pointer path that reached a resource.
    pub(crate) opaque_resource_payloads: Vec<OpaqueResourcePayload>,
    /// Opaque texture/sampler values merged by typed AIR `select` or `phi`. The emitted pointer
    /// placeholder is not itself a legal resource selection in Logical SPIR-V; this fact lets the
    /// resource-graph pass materialize the selection in the two serialized-token word lanes.
    pub(crate) opaque_resource_merges: Vec<OpaqueResourceMerge>,
    pub(crate) local_pointer_field_stores: Vec<LocalPointerFieldStore>,
    pub(crate) local_pointer_field_loads: Vec<LocalPointerFieldLoad>,
    pub(crate) local_pointer_dynamic_field_loads: Vec<LocalPointerDynamicFieldLoad>,
    /// Exact logical pointer carried by an integer payload slot in a by-value AIR aggregate. The
    /// aggregate and path survive emitted helper inlining; interface binding remaps `source` to the
    /// concrete descriptor value before resource-wrapper collapse resolves matching extracts.
    pub(crate) aggregate_pointer_values: Vec<AggregatePointerValue>,
    /// The Workgroup array variable staging an explicit imageblock whose AIR carries
    /// `air.alias_implicit_imageblock`. The alias says its cells ARE render-target texels, and the
    /// emitter cannot reach the descriptor-backed planes that represent those; `aliased_imageblock`
    /// fills every cell from them on entry and writes it back on return.
    pub(crate) aliased_imageblock_staging: Option<Word>,
    /// Values a source `air.is_uniform` assertion declared equal for every thread executing the
    /// function. `function` is the function result id the assertion was lowered in; both ids are
    /// remapped by canonicalization so the fact can cross the cached GPU-argument metadata boundary.
    ///
    /// This is a source-language fact, not the weaker subgroup-scope assertion expressed by the
    /// SPIR-V `Uniform` decoration. Consumers must not infer it from decorations or names.
    pub(crate) uniform_value_facts: Vec<UniformValueFact>,
    /// Direct constant-buffer pointers or physical base addresses, identical for the entry's
    /// derivative group. Addresses loaded from buffer contents never establish this provenance.
    pub(crate) readonly_uniform_addresses: Vec<UniformValueFact>,
    /// Original spatial AIR coordinate for each remaining implicit sample. This is independent of
    /// backend normalization and array-layer composition, and is remapped with its sample result.
    pub(crate) source_sample_coordinates: Vec<crate::SourceSampleCoordinate>,
}

#[derive(Debug)]
pub(crate) struct EmissionFailure {
    pub(crate) error: String,
    /// Boxed so that every emission `Result` in the crate stays one pointer wide in its error arm.
    pub(crate) rejected: Box<EmissionRejections>,
}

/// The owned emitter facts a failed emission hands to representation selection. Each names a shape
/// the attempt proved this source cannot take, and a retry chooses its next representation from
/// them rather than from the error text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EmissionRejections {
    pub(crate) ordinary_plan_functions: HashSet<String>,
    pub(crate) ownership_plan_functions: HashSet<String>,
    /// `(callee, caller-local argument name)` for every helper call the emitter refused because a
    /// descriptor-relative byte cursor cannot cross a SPIR-V function boundary. Logical addressing
    /// forbids handing the callee a derived pointer, and the cursor lives in emitter state rather
    /// than in any SSA value, so the only representation that keeps the callee's accesses on the
    /// buffer is one with no boundary: the AIR-text retry inlines exactly these call sites.
    pub(crate) cursor_call_sites: HashSet<(String, String)>,
}

impl EmissionFailure {
    /// A failure raised before or beside emission, with no owned emitter facts to carry.
    pub(crate) fn from_error(error: String) -> Self {
        EmissionFailure {
            error,
            rejected: Box::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AirStructLayoutMapping {
    pub(crate) param_index: u32,
    pub(crate) struct_ty: Option<Word>,
    pub(crate) status: AirStructLayoutMappingStatus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AirStructLayoutMappingStatus {
    MappedNatural,
    MappedExplicit,
    ParameterMissing,
    ParameterIsNotPointer,
    MetadataIsNotStruct,
    /// The emitted parameter carries no members for the declared offsets to land on: once the
    /// storage-buffer block is stripped, the type the shader indexes is a scalar or a vector. That
    /// is the raw byte/word view a buffer takes when its accesses are byte-addressed, and it is not
    /// a disagreement with the metadata -- there is nothing to disagree with. Keeping it apart from
    /// [`AirStructLayoutMappingStatus::EmittedShapeMismatch`] matters because the two ask for
    /// different work: over the 14579 corpus sources 8044 of 8473 unmapped parameters are this, and
    /// the 378 shape mismatches are the residue worth reading.
    EmittedIsUntypedBuffer,
    /// The emitted parameter has members, and walking them against the declared member list did not
    /// line up. Not every one of these is a layout disagreement: when a buffer keeps the source
    /// struct verbatim, that type spells its padding out as `[N x i8]` members AIR never names and
    /// may nest an array AIR describes flat (`[8 x [8 x [8 x T]]]` against `T[512]`), so the walk
    /// stops even though every declared offset is present in the emitted decorations. Read the
    /// member offsets before treating one as a bug.
    EmittedShapeMismatch,
    NonIncreasingOffsets,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BufferRegistryGuard {
    pub(crate) id: Word,
    pub(crate) address: Word,
    pub(crate) size: u64,
    pub(crate) access: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BufferAddressWord {
    pub(crate) id: Word,
    pub(crate) param_index: u32,
    pub(crate) component: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BufferRangeField {
    Length,
    Access,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferRangeWord {
    pub(crate) id: Word,
    pub(crate) param_index: u32,
    pub(crate) field: BufferRangeField,
    pub(crate) component: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BufferAccessOffset {
    pub(crate) id: Word,
    pub(crate) root: Word,
    pub(crate) byte_offset: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BufferAccessAffineOffset {
    pub(crate) id: Word,
    pub(crate) root: Word,
    pub(crate) constant: u64,
    pub(crate) terms: Vec<(Word, u64)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BufferPointerFieldLoad {
    pub(crate) id: Word,
    pub(crate) root: Word,
    pub(crate) byte_offset: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BufferPointerDynamicFieldLoad {
    pub(crate) id: Word,
    pub(crate) root: Word,
    pub(crate) byte_offset: u64,
    pub(crate) index: Word,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OpaqueResourcePayload {
    pub(crate) id: Word,
    pub(crate) low: Word,
    pub(crate) high: Word,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OpaqueResourceMerge {
    pub(crate) result: Word,
    /// Emitted block containing the source select/phi. The emitter may deliberately omit the
    /// pointer-typed merge instruction, so this label preserves where its integer-word form belongs.
    pub(crate) block: Word,
    pub(crate) kind: OpaqueResourceMergeKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum OpaqueResourceMergeKind {
    Select {
        condition: Word,
        true_value: Word,
        false_value: Word,
    },
    Phi {
        incoming: Vec<(Word, Word)>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LocalPointerFieldStore {
    pub(crate) id: Word,
    pub(crate) source: Word,
    pub(crate) root: Word,
    pub(crate) indices: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LocalPointerFieldLoad {
    pub(crate) id: Word,
    pub(crate) root: Word,
    pub(crate) indices: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LocalPointerDynamicFieldLoad {
    pub(crate) id: Word,
    pub(crate) root: Word,
    pub(crate) prefix: Vec<u32>,
    pub(crate) index: Word,
    pub(crate) suffix: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AggregatePointerValue {
    pub(crate) aggregate: Word,
    pub(crate) source: Word,
    pub(crate) indices: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UniformValueFact {
    pub(crate) function: Word,
    pub(crate) value: Word,
}

impl EmitSidecar {
    /// Every SPIR-V id referenced by a typed fact crossing the emitter-to-passes seam.
    pub(crate) fn referenced_ids(&self) -> HashSet<Word> {
        let mut ids = self
            .buffer_address_words
            .iter()
            .map(|fact| fact.id)
            .collect::<HashSet<_>>();
        ids.extend(self.buffer_range_words.iter().map(|fact| fact.id));
        for fact in &self.buffer_registry_guards {
            ids.extend([fact.id, fact.address]);
        }
        for fact in &self.buffer_access_offsets {
            ids.extend([fact.id, fact.root]);
        }
        for fact in &self.buffer_access_affine_offsets {
            ids.extend([fact.id, fact.root]);
            ids.extend(fact.terms.iter().map(|(index, _)| *index));
        }
        for fact in &self.buffer_pointer_field_loads {
            ids.extend([fact.id, fact.root]);
        }
        for fact in &self.buffer_pointer_dynamic_field_loads {
            ids.extend([fact.id, fact.root, fact.index]);
        }
        for fact in &self.opaque_resource_payloads {
            ids.extend([fact.id, fact.low, fact.high]);
        }
        for fact in &self.opaque_resource_merges {
            ids.extend([fact.result, fact.block]);
            match &fact.kind {
                OpaqueResourceMergeKind::Select {
                    condition,
                    true_value,
                    false_value,
                } => ids.extend([*condition, *true_value, *false_value]),
                OpaqueResourceMergeKind::Phi { incoming } => {
                    for (value, label) in incoming {
                        ids.extend([*value, *label]);
                    }
                }
            }
        }
        for fact in &self.local_pointer_field_stores {
            ids.extend([fact.id, fact.source, fact.root]);
        }
        for fact in &self.local_pointer_field_loads {
            ids.extend([fact.id, fact.root]);
        }
        for fact in &self.local_pointer_dynamic_field_loads {
            ids.extend([fact.id, fact.root, fact.index]);
        }
        for fact in &self.aggregate_pointer_values {
            ids.extend([fact.aggregate, fact.source]);
        }
        for fact in &self.source_sample_coordinates {
            ids.extend([fact.sample, fact.coordinate]);
        }
        ids.extend(self.aliased_imageblock_staging);
        ids.extend(self.air_struct_offsets.keys().copied());
        ids.extend(
            self.air_struct_layout_mappings
                .iter()
                .filter_map(|mapping| mapping.struct_ty),
        );
        for (&root, &source_ty) in &self.buffer_root_source_types {
            ids.extend([root, source_ty]);
        }
        ids
    }

    /// Apply a whole-module value-id substitution to every typed fact.
    ///
    /// Typed helper inlining emits cloned bodies against opaque parameter ids, then replaces those
    /// ids with caller arguments. The sidecar crosses the same seam as the module and must observe
    /// the identical substitution or a field-load root can point at an id that no longer exists.
    pub(crate) fn remap_ids(&mut self, remap: &HashMap<Word, Word>) {
        let replace = |id: &mut Word| {
            if let Some(replacement) = remap.get(id) {
                *id = *replacement;
            }
        };
        for fact in &mut self.buffer_address_words {
            replace(&mut fact.id);
        }
        for fact in &mut self.buffer_range_words {
            replace(&mut fact.id);
        }
        for fact in &mut self.buffer_registry_guards {
            replace(&mut fact.id);
            replace(&mut fact.address);
        }
        for fact in &mut self.buffer_access_offsets {
            replace(&mut fact.id);
            replace(&mut fact.root);
        }
        for fact in &mut self.buffer_access_affine_offsets {
            replace(&mut fact.id);
            replace(&mut fact.root);
            for (index, _) in &mut fact.terms {
                replace(index);
            }
        }
        for fact in &mut self.buffer_pointer_field_loads {
            replace(&mut fact.id);
            replace(&mut fact.root);
        }
        for fact in &mut self.buffer_pointer_dynamic_field_loads {
            replace(&mut fact.id);
            replace(&mut fact.root);
            replace(&mut fact.index);
        }
        for fact in &mut self.opaque_resource_payloads {
            replace(&mut fact.id);
            replace(&mut fact.low);
            replace(&mut fact.high);
        }
        for fact in &mut self.opaque_resource_merges {
            replace(&mut fact.result);
            replace(&mut fact.block);
            match &mut fact.kind {
                OpaqueResourceMergeKind::Select {
                    condition,
                    true_value,
                    false_value,
                } => {
                    replace(condition);
                    replace(true_value);
                    replace(false_value);
                }
                OpaqueResourceMergeKind::Phi { incoming } => {
                    for (value, label) in incoming {
                        replace(value);
                        replace(label);
                    }
                }
            }
        }
        for fact in &mut self.local_pointer_field_stores {
            replace(&mut fact.id);
            replace(&mut fact.source);
            replace(&mut fact.root);
        }
        for fact in &mut self.local_pointer_field_loads {
            replace(&mut fact.id);
            replace(&mut fact.root);
        }
        for fact in &mut self.local_pointer_dynamic_field_loads {
            replace(&mut fact.id);
            replace(&mut fact.root);
            replace(&mut fact.index);
        }
        for fact in &mut self.aggregate_pointer_values {
            replace(&mut fact.aggregate);
            replace(&mut fact.source);
        }
        for fact in self
            .uniform_value_facts
            .iter_mut()
            .chain(&mut self.readonly_uniform_addresses)
        {
            replace(&mut fact.function);
            replace(&mut fact.value);
        }
        if let Some(id) = &mut self.aliased_imageblock_staging {
            replace(id);
        }
        for fact in &mut self.source_sample_coordinates {
            replace(&mut fact.sample);
            replace(&mut fact.coordinate);
        }
        for mapping in &mut self.air_struct_layout_mappings {
            if let Some(struct_ty) = &mut mapping.struct_ty {
                replace(struct_ty);
            }
        }
        self.air_struct_offsets = self
            .air_struct_offsets
            .iter()
            .map(|(&id, offsets)| (remap.get(&id).copied().unwrap_or(id), offsets.clone()))
            .collect();
        self.buffer_root_source_types = self
            .buffer_root_source_types
            .iter()
            .map(|(&root, &source_ty)| {
                (
                    remap.get(&root).copied().unwrap_or(root),
                    remap.get(&source_ty).copied().unwrap_or(source_ty),
                )
            })
            .collect();
    }

    pub(crate) fn clone_inlined_facts(&mut self, remap: &HashMap<Word, Word>) {
        let coordinates = self
            .source_sample_coordinates
            .iter()
            .filter_map(|fact| {
                Some(crate::SourceSampleCoordinate {
                    sample: *remap.get(&fact.sample)?,
                    coordinate: remap
                        .get(&fact.coordinate)
                        .copied()
                        .unwrap_or(fact.coordinate),
                })
            })
            .collect::<Vec<_>>();
        self.source_sample_coordinates.extend(coordinates);
        let guards = self
            .buffer_registry_guards
            .iter()
            .filter_map(|fact| {
                Some(BufferRegistryGuard {
                    id: remap.get(&fact.id).copied()?,
                    address: remap.get(&fact.address).copied().unwrap_or(fact.address),
                    size: fact.size,
                    access: fact.access,
                })
            })
            .collect::<Vec<_>>();
        self.buffer_registry_guards.extend(guards);
        let clones = self
            .buffer_access_offsets
            .iter()
            .filter_map(|fact| {
                Some(BufferAccessOffset {
                    id: remap.get(&fact.id).copied()?,
                    root: remap.get(&fact.root).copied().unwrap_or(fact.root),
                    byte_offset: fact.byte_offset,
                })
            })
            .collect::<Vec<_>>();
        self.buffer_access_offsets.extend(clones);
        let clones = self
            .buffer_access_affine_offsets
            .iter()
            .filter_map(|fact| {
                Some(BufferAccessAffineOffset {
                    id: remap.get(&fact.id).copied()?,
                    root: remap.get(&fact.root).copied().unwrap_or(fact.root),
                    constant: fact.constant,
                    terms: fact
                        .terms
                        .iter()
                        .map(|(index, stride)| {
                            (remap.get(index).copied().unwrap_or(*index), *stride)
                        })
                        .collect(),
                })
            })
            .collect::<Vec<_>>();
        self.buffer_access_affine_offsets.extend(clones);
        let clones = self
            .local_pointer_field_stores
            .iter()
            .filter_map(|fact| {
                Some(LocalPointerFieldStore {
                    id: remap.get(&fact.id).copied().unwrap_or(fact.id),
                    source: remap.get(&fact.source).copied().unwrap_or(fact.source),
                    root: remap.get(&fact.root).copied()?,
                    indices: fact.indices.clone(),
                })
            })
            .collect::<Vec<_>>();
        self.local_pointer_field_stores.extend(clones);
        let clones = self
            .buffer_pointer_field_loads
            .iter()
            .filter_map(|fact| {
                Some(BufferPointerFieldLoad {
                    id: remap.get(&fact.id).copied()?,
                    root: remap.get(&fact.root).copied().unwrap_or(fact.root),
                    byte_offset: fact.byte_offset,
                })
            })
            .collect::<Vec<_>>();
        self.buffer_pointer_field_loads.extend(clones);
        let clones = self
            .buffer_pointer_dynamic_field_loads
            .iter()
            .filter_map(|fact| {
                Some(BufferPointerDynamicFieldLoad {
                    id: remap.get(&fact.id).copied()?,
                    root: remap.get(&fact.root).copied().unwrap_or(fact.root),
                    byte_offset: fact.byte_offset,
                    index: remap.get(&fact.index).copied().unwrap_or(fact.index),
                })
            })
            .collect::<Vec<_>>();
        self.buffer_pointer_dynamic_field_loads.extend(clones);
        let clones = self
            .opaque_resource_payloads
            .iter()
            .filter_map(|fact| {
                Some(OpaqueResourcePayload {
                    id: remap.get(&fact.id).copied()?,
                    low: remap.get(&fact.low).copied().unwrap_or(fact.low),
                    high: remap.get(&fact.high).copied().unwrap_or(fact.high),
                })
            })
            .collect::<Vec<_>>();
        self.opaque_resource_payloads.extend(clones);
        let clones = self
            .opaque_resource_merges
            .iter()
            .filter_map(|fact| {
                let result = remap.get(&fact.result).copied()?;
                let kind = match &fact.kind {
                    OpaqueResourceMergeKind::Select {
                        condition,
                        true_value,
                        false_value,
                    } => OpaqueResourceMergeKind::Select {
                        condition: remap.get(condition).copied().unwrap_or(*condition),
                        true_value: remap.get(true_value).copied().unwrap_or(*true_value),
                        false_value: remap.get(false_value).copied().unwrap_or(*false_value),
                    },
                    OpaqueResourceMergeKind::Phi { incoming } => OpaqueResourceMergeKind::Phi {
                        incoming: incoming
                            .iter()
                            .map(|(value, label)| {
                                (
                                    remap.get(value).copied().unwrap_or(*value),
                                    remap.get(label).copied().unwrap_or(*label),
                                )
                            })
                            .collect(),
                    },
                };
                Some(OpaqueResourceMerge {
                    result,
                    block: remap.get(&fact.block).copied().unwrap_or(fact.block),
                    kind,
                })
            })
            .collect::<Vec<_>>();
        self.opaque_resource_merges.extend(clones);
        let clones = self
            .local_pointer_field_loads
            .iter()
            .filter_map(|fact| {
                let id = remap.get(&fact.id).copied()?;
                Some(LocalPointerFieldLoad {
                    id,
                    root: remap.get(&fact.root).copied().unwrap_or(fact.root),
                    indices: fact.indices.clone(),
                })
            })
            .collect::<Vec<_>>();
        self.local_pointer_field_loads.extend(clones);
        let clones = self
            .local_pointer_dynamic_field_loads
            .iter()
            .filter_map(|fact| {
                let id = remap.get(&fact.id).copied()?;
                Some(LocalPointerDynamicFieldLoad {
                    id,
                    root: remap.get(&fact.root).copied().unwrap_or(fact.root),
                    prefix: fact.prefix.clone(),
                    index: remap.get(&fact.index).copied().unwrap_or(fact.index),
                    suffix: fact.suffix.clone(),
                })
            })
            .collect::<Vec<_>>();
        self.local_pointer_dynamic_field_loads.extend(clones);
        let clones = self
            .aggregate_pointer_values
            .iter()
            .filter_map(|fact| {
                Some(AggregatePointerValue {
                    aggregate: remap.get(&fact.aggregate).copied()?,
                    source: remap.get(&fact.source).copied().unwrap_or(fact.source),
                    indices: fact.indices.clone(),
                })
            })
            .collect::<Vec<_>>();
        self.aggregate_pointer_values.extend(clones);
    }

    pub(crate) fn remap_local_pointer_field_store_sources(&mut self, remap: &HashMap<Word, Word>) {
        for fact in &mut self.local_pointer_field_stores {
            if let Some(source) = remap.get(&fact.source) {
                fact.source = *source;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct EmittedSpirv {
    pub(crate) module: crate::spirv_module::Module,
    pub(crate) sidecar: EmitSidecar,
}

impl EmittedSpirv {
    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.module
            .assemble()
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inlining_clones_load_facts_and_remaps_store_sources() {
        let mut sidecar = EmitSidecar {
            buffer_registry_guards: vec![BufferRegistryGuard {
                id: 80,
                address: 90,
                size: 16,
                access: 3,
            }],
            opaque_resource_payloads: vec![OpaqueResourcePayload {
                id: 80,
                low: 71,
                high: 91,
            }],
            opaque_resource_merges: vec![OpaqueResourceMerge {
                result: 84,
                block: 95,
                kind: OpaqueResourceMergeKind::Select {
                    condition: 83,
                    true_value: 80,
                    false_value: 81,
                },
            }],
            ordinary_plan_rejected_functions: HashSet::new(),
            ownership_plan_rejected_functions: HashSet::new(),
            post_lowering_cfg_construction_functions: HashSet::new(),
            buffer_access_offsets: vec![BufferAccessOffset {
                id: 82,
                root: 92,
                byte_offset: 28,
            }],
            buffer_pointer_field_loads: vec![BufferPointerFieldLoad {
                id: 80,
                root: 90,
                byte_offset: 16,
            }],
            buffer_pointer_dynamic_field_loads: vec![BufferPointerDynamicFieldLoad {
                id: 81,
                root: 91,
                byte_offset: 8,
                index: 71,
            }],
            local_pointer_field_stores: vec![LocalPointerFieldStore {
                id: 10,
                source: 20,
                root: 40,
                indices: vec![1, 2],
            }],
            local_pointer_field_loads: vec![LocalPointerFieldLoad {
                id: 30,
                root: 40,
                indices: vec![1, 2],
            }],
            local_pointer_dynamic_field_loads: vec![LocalPointerDynamicFieldLoad {
                id: 50,
                root: 60,
                prefix: vec![3],
                index: 70,
                suffix: vec![4],
            }],
            ..EmitSidecar::default()
        };
        let remap = HashMap::from([
            (20, 120),
            (30, 130),
            (40, 140),
            (50, 150),
            (60, 160),
            (80, 180),
            (90, 190),
            (81, 181),
            (91, 191),
            (83, 183),
            (84, 184),
            (95, 195),
            (82, 182),
            (92, 192),
        ]);

        sidecar.clone_inlined_facts(&remap);
        assert_eq!(
            sidecar.buffer_registry_guards,
            vec![
                BufferRegistryGuard {
                    id: 80,
                    address: 90,
                    size: 16,
                    access: 3
                },
                BufferRegistryGuard {
                    id: 180,
                    address: 190,
                    size: 16,
                    access: 3
                },
            ]
        );
        sidecar.remap_local_pointer_field_store_sources(&remap);
        assert_eq!(
            sidecar.opaque_resource_payloads,
            vec![
                OpaqueResourcePayload {
                    id: 80,
                    low: 71,
                    high: 91
                },
                OpaqueResourcePayload {
                    id: 180,
                    low: 71,
                    high: 191
                },
            ]
        );
        assert_eq!(
            sidecar.opaque_resource_merges,
            vec![
                OpaqueResourceMerge {
                    result: 84,
                    block: 95,
                    kind: OpaqueResourceMergeKind::Select {
                        condition: 83,
                        true_value: 80,
                        false_value: 81,
                    },
                },
                OpaqueResourceMerge {
                    result: 184,
                    block: 195,
                    kind: OpaqueResourceMergeKind::Select {
                        condition: 183,
                        true_value: 180,
                        false_value: 181,
                    },
                },
            ]
        );

        assert_eq!(
            sidecar.buffer_access_offsets,
            vec![
                BufferAccessOffset {
                    id: 82,
                    root: 92,
                    byte_offset: 28,
                },
                BufferAccessOffset {
                    id: 182,
                    root: 192,
                    byte_offset: 28,
                },
            ]
        );

        assert_eq!(
            sidecar.buffer_pointer_field_loads,
            vec![
                BufferPointerFieldLoad {
                    id: 80,
                    root: 90,
                    byte_offset: 16,
                },
                BufferPointerFieldLoad {
                    id: 180,
                    root: 190,
                    byte_offset: 16,
                },
            ]
        );
        assert_eq!(
            sidecar.buffer_pointer_dynamic_field_loads,
            vec![
                BufferPointerDynamicFieldLoad {
                    id: 81,
                    root: 91,
                    byte_offset: 8,
                    index: 71,
                },
                BufferPointerDynamicFieldLoad {
                    id: 181,
                    root: 191,
                    byte_offset: 8,
                    index: 71,
                },
            ]
        );

        assert_eq!(
            sidecar.local_pointer_field_stores,
            vec![
                LocalPointerFieldStore {
                    id: 10,
                    source: 120,
                    root: 40,
                    indices: vec![1, 2],
                },
                LocalPointerFieldStore {
                    id: 10,
                    source: 120,
                    root: 140,
                    indices: vec![1, 2],
                },
            ]
        );
        assert_eq!(
            sidecar.local_pointer_field_loads,
            vec![
                LocalPointerFieldLoad {
                    id: 30,
                    root: 40,
                    indices: vec![1, 2],
                },
                LocalPointerFieldLoad {
                    id: 130,
                    root: 140,
                    indices: vec![1, 2],
                },
            ]
        );
        assert_eq!(
            sidecar.local_pointer_dynamic_field_loads,
            vec![
                LocalPointerDynamicFieldLoad {
                    id: 50,
                    root: 60,
                    prefix: vec![3],
                    index: 70,
                    suffix: vec![4],
                },
                LocalPointerDynamicFieldLoad {
                    id: 150,
                    root: 160,
                    prefix: vec![3],
                    index: 70,
                    suffix: vec![4],
                },
            ]
        );
    }

    #[test]
    fn whole_module_substitution_remaps_every_sidecar_id_field() {
        let mut sidecar = EmitSidecar {
            opaque_resource_payloads: vec![OpaqueResourcePayload {
                id: 53,
                low: 54,
                high: 55,
            }],
            opaque_resource_merges: vec![
                OpaqueResourceMerge {
                    result: 56,
                    block: 61,
                    kind: OpaqueResourceMergeKind::Select {
                        condition: 57,
                        true_value: 54,
                        false_value: 55,
                    },
                },
                OpaqueResourceMerge {
                    result: 58,
                    block: 62,
                    kind: OpaqueResourceMergeKind::Phi {
                        incoming: vec![(53, 59), (58, 60)],
                    },
                },
            ],
            all_device_buffers_raw: false,
            large_buffer_addressing: true,
            construct_cross_binding_addresses: false,
            ordinary_plan_rejected_functions: HashSet::new(),
            ownership_plan_rejected_functions: HashSet::new(),
            post_lowering_cfg_construction_functions: HashSet::new(),
            air_data_layout: None,
            air_struct_offsets: HashMap::from([(5, vec![0, 16])]),
            air_struct_layout_mappings: vec![AirStructLayoutMapping {
                param_index: 2,
                struct_ty: Some(5),
                status: AirStructLayoutMappingStatus::MappedNatural,
            }],
            flat_raw_buffer_params: HashSet::from([2]),
            buffer_address_words: vec![BufferAddressWord {
                id: 10,
                param_index: 2,
                component: 1,
            }],
            buffer_registry_guards: vec![BufferRegistryGuard {
                id: 53,
                address: 54,
                size: 4,
                access: 1,
            }],
            buffer_range_words: vec![BufferRangeWord {
                id: 52,
                param_index: 2,
                field: BufferRangeField::Length,
                component: 1,
            }],
            buffer_access_offsets: vec![BufferAccessOffset {
                id: 16,
                root: 17,
                byte_offset: 28,
            }],
            buffer_access_affine_offsets: vec![BufferAccessAffineOffset {
                id: 23,
                root: 24,
                constant: 32,
                terms: vec![(25, 48)],
            }],
            buffer_root_source_types: HashMap::from([(18, 19)]),
            buffer_pointer_field_loads: vec![BufferPointerFieldLoad {
                id: 11,
                root: 12,
                byte_offset: 24,
            }],
            buffer_pointer_dynamic_field_loads: vec![BufferPointerDynamicFieldLoad {
                id: 13,
                root: 14,
                byte_offset: 16,
                index: 15,
            }],
            local_pointer_field_stores: vec![LocalPointerFieldStore {
                id: 20,
                source: 21,
                root: 22,
                indices: vec![3],
            }],
            local_pointer_field_loads: vec![LocalPointerFieldLoad {
                id: 30,
                root: 31,
                indices: vec![4],
            }],
            local_pointer_dynamic_field_loads: vec![LocalPointerDynamicFieldLoad {
                id: 40,
                root: 41,
                prefix: vec![5],
                index: 42,
                suffix: vec![6],
            }],
            aggregate_pointer_values: vec![AggregatePointerValue {
                aggregate: 43,
                source: 44,
                indices: vec![1, 0],
            }],
            uniform_value_facts: vec![UniformValueFact {
                function: 45,
                value: 46,
            }],
            readonly_uniform_addresses: vec![UniformValueFact {
                function: 45,
                value: 52,
            }],
            aliased_imageblock_staging: Some(51),
            source_sample_coordinates: vec![crate::SourceSampleCoordinate {
                sample: 45,
                coordinate: 52,
            }],
        };
        let remap = HashMap::from([
            (10, 110),
            (53, 153),
            (54, 154),
            (55, 155),
            (56, 156),
            (57, 157),
            (58, 158),
            (59, 159),
            (60, 160),
            (61, 161),
            (62, 162),
            (11, 111),
            (12, 112),
            (13, 113),
            (14, 114),
            (15, 115),
            (16, 116),
            (17, 117),
            (18, 118),
            (19, 119),
            (20, 120),
            (21, 121),
            (22, 122),
            (23, 123),
            (24, 124),
            (25, 125),
            (30, 130),
            (31, 131),
            (40, 140),
            (41, 141),
            (42, 142),
            (43, 143),
            (44, 144),
            (45, 145),
            (46, 146),
            (5, 105),
            (50, 150),
            (51, 151),
            (52, 152),
        ]);

        sidecar.remap_ids(&remap);
        assert_eq!(
            sidecar.opaque_resource_payloads,
            vec![OpaqueResourcePayload {
                id: 153,
                low: 154,
                high: 155
            }]
        );
        assert_eq!(
            sidecar.opaque_resource_merges,
            vec![
                OpaqueResourceMerge {
                    result: 156,
                    block: 161,
                    kind: OpaqueResourceMergeKind::Select {
                        condition: 157,
                        true_value: 154,
                        false_value: 155,
                    },
                },
                OpaqueResourceMerge {
                    result: 158,
                    block: 162,
                    kind: OpaqueResourceMergeKind::Phi {
                        incoming: vec![(153, 159), (158, 160)],
                    },
                },
            ]
        );
        assert_eq!(
            sidecar.aggregate_pointer_values,
            vec![AggregatePointerValue {
                aggregate: 143,
                source: 144,
                indices: vec![1, 0],
            }]
        );
        assert_eq!(
            sidecar.uniform_value_facts,
            vec![UniformValueFact {
                function: 145,
                value: 146,
            }]
        );
        assert_eq!(
            sidecar.buffer_root_source_types,
            HashMap::from([(118, 119)])
        );

        assert_eq!(sidecar.air_struct_offsets.get(&105), Some(&vec![0, 16]));
        assert!(!sidecar.air_struct_offsets.contains_key(&5));
        assert_eq!(sidecar.air_struct_layout_mappings[0].struct_ty, Some(105));
        assert_eq!(sidecar.buffer_address_words[0].id, 110);
        assert_eq!(sidecar.buffer_range_words[0].id, 152);
        assert_eq!(sidecar.buffer_access_offsets[0].id, 116);
        assert_eq!(sidecar.buffer_access_offsets[0].root, 117);
        assert_eq!(sidecar.buffer_access_affine_offsets[0].id, 123);
        assert_eq!(sidecar.buffer_access_affine_offsets[0].root, 124);
        assert_eq!(
            sidecar.buffer_access_affine_offsets[0].terms,
            vec![(125, 48)]
        );
        assert_eq!(sidecar.buffer_pointer_field_loads[0].id, 111);
        assert_eq!(sidecar.buffer_pointer_field_loads[0].root, 112);
        assert_eq!(sidecar.buffer_pointer_dynamic_field_loads[0].id, 113);
        assert_eq!(sidecar.buffer_pointer_dynamic_field_loads[0].root, 114);
        assert_eq!(sidecar.buffer_pointer_dynamic_field_loads[0].index, 115);
        assert_eq!(sidecar.local_pointer_field_stores[0].id, 120);
        assert_eq!(sidecar.local_pointer_field_stores[0].source, 121);
        assert_eq!(sidecar.local_pointer_field_stores[0].root, 122);
        assert_eq!(sidecar.local_pointer_field_loads[0].id, 130);
        assert_eq!(sidecar.local_pointer_field_loads[0].root, 131);
        assert_eq!(sidecar.local_pointer_dynamic_field_loads[0].id, 140);
        assert_eq!(sidecar.local_pointer_dynamic_field_loads[0].root, 141);
        assert_eq!(sidecar.local_pointer_dynamic_field_loads[0].index, 142);
        assert_eq!(sidecar.readonly_uniform_addresses[0].function, 145);
        assert_eq!(sidecar.readonly_uniform_addresses[0].value, 152);
        assert_eq!(sidecar.buffer_registry_guards[0].id, 153);
        assert_eq!(sidecar.buffer_registry_guards[0].address, 154);
        assert_eq!(sidecar.buffer_registry_guards[0].size, 4);
        assert_eq!(sidecar.aliased_imageblock_staging, Some(151));
        assert_eq!(
            sidecar.source_sample_coordinates,
            vec![crate::SourceSampleCoordinate {
                sample: 145,
                coordinate: 152
            }]
        );
    }
}
