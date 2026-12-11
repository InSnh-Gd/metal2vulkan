/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* garnetxlate C ABI header (ABI version 4: pure-Rust AIR/metallib v0.2.0). */

#ifndef GARNETXLATE_H
#define GARNETXLATE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GARNETX_ABI_VERSION 4u

#define GARNETX_RC_OK       0
#define GARNETX_RC_REFUSED  1
#define GARNETX_RC_PANIC    2
#define GARNETX_RC_BAD_ARGS 3

#define GARNETX_V4_STAGE_VERTEX   0u
#define GARNETX_V4_STAGE_FRAGMENT 1u
#define GARNETX_V4_STAGE_KERNEL   2u
#define GARNETX_V4_STAGE_OBJECT   3u
#define GARNETX_V4_STAGE_MESH     4u

/* GarnetxV4DeviceProfile::feature_flags bits */
#define GARNETX_V4_FEAT_BUFFER_DEVICE_ADDRESS    (1ull << 0)
#define GARNETX_V4_FEAT_SHADER_INT64             (1ull << 1)
#define GARNETX_V4_FEAT_SHADER_FLOAT16           (1ull << 2)
#define GARNETX_V4_FEAT_SHADER_INT16             (1ull << 3)
#define GARNETX_V4_FEAT_SHADER_INT8              (1ull << 4)
#define GARNETX_V4_FEAT_NULL_DESCRIPTOR          (1ull << 5)
#define GARNETX_V4_FEAT_SCALAR_BLOCK_LAYOUT      (1ull << 6)
#define GARNETX_V4_FEAT_SUBGROUP_SIZE_CONTROL    (1ull << 7)
#define GARNETX_V4_FEAT_COMPUTE_FULL_SUBGROUPS   (1ull << 8)
#define GARNETX_V4_FEAT_ZERO_INIT_WORKGROUP_MEM  (1ull << 9)
#define GARNETX_V4_FEAT_PIPELINE_ROBUSTNESS      (1ull << 10)
#define GARNETX_V4_FEAT_ROBUST_BUFFER_ACCESS2    (1ull << 11)
#define GARNETX_V4_FEAT_ROBUST_BUFFER_UAB        (1ull << 12)
#define GARNETX_V4_FEAT_ROBUST_IMAGE_ACCESS2     (1ull << 13)
#define GARNETX_V4_FEAT_RAY_QUERY                (1ull << 14)
#define GARNETX_V4_FEAT_ACCEL_STRUCT             (1ull << 15)
#define GARNETX_V4_FEAT_MULTI_LEVEL_RT           (1ull << 16)
#define GARNETX_V4_FEAT_MESH_SHADER              (1ull << 17)
#define GARNETX_V4_FEAT_TESSELLATION             (1ull << 18)
#define GARNETX_V4_FEAT_STORAGE_IMAGE_READ_WO    (1ull << 19)
#define GARNETX_V4_FEAT_STORAGE_IMAGE_WRITE_WO   (1ull << 20)
#define GARNETX_V4_FEAT_SHADER_RESOURCE_MIN_LOD  (1ull << 21)
#define GARNETX_V4_FEAT_FRAGMENT_STORES_ATOMICS  (1ull << 22)
#define GARNETX_V4_FEAT_VERTEX_STORES_ATOMICS    (1ull << 23)
#define GARNETX_V4_FEAT_DESCRIPTOR_INDEXING      (1ull << 24)
#define GARNETX_V4_FEAT_MAINTENANCE4             (1ull << 25)
#define GARNETX_V4_FEAT_SYNCHRONIZATION2         (1ull << 26)
#define GARNETX_V4_FEAT_VULKAN_MEMORY_MODEL      (1ull << 27)
#define GARNETX_V4_FEAT_STORAGE_16BIT            (1ull << 28)
#define GARNETX_V4_FEAT_STORAGE_8BIT             (1ull << 29)
#define GARNETX_V4_FEAT_INT64_ATOMICS            (1ull << 30)
#define GARNETX_V4_FEAT_COOPERATIVE_MATRIX           (1ull << 31)
#define GARNETX_V4_FEAT_SHADER_BFLOAT16              (1ull << 32)
#define GARNETX_V4_FEAT_SHADER_FLOAT8                (1ull << 33)
#define GARNETX_V4_FEAT_FRAGMENT_SHADER_BARYCENTRIC  (1ull << 34)
#define GARNETX_V4_FEAT_SHADER_RESOURCE_RESIDENCY    (1ull << 35)
#define GARNETX_V4_FEAT_FRAGMENT_SHADER_PIXEL_INTERLOCK (1ull << 36)
#define GARNETX_V4_FEAT_SHADER_SPLIT_BARRIER            (1ull << 37)
#define GARNETX_V4_FEAT_GARNET_SWMMAC                   (1ull << 38)
#define GARNETX_V4_FEAT_INT_DOT_PRODUCT                 (1ull << 39)
#define GARNETX_V4_FEAT_NO_STORAGE_IMAGE_MULTISAMPLE    (1ull << 40)
#define GARNETX_V4_FEAT_DYNAMIC_RENDERING_LOCAL_READ    (1ull << 41)
#define GARNETX_V4_FEAT_ATOMIC_FLOAT32                  (1ull << 42)
#define GARNETX_V4_FEAT_ATOMIC_FLOAT32_MINMAX           (1ull << 43)
#define GARNETX_V4_FEAT_COMPUTE_DERIVATIVES             (1ull << 44)
#define GARNETX_V4_FEAT_MAINTENANCE8                    (1ull << 45)
#define GARNETX_V4_FEAT_MAXIMAL_RECONVERGENCE           (1ull << 46)
#define GARNETX_V4_FEAT_SUBGROUP_UNIFORM_CF             (1ull << 47)
#define GARNETX_V4_FEAT_SHADER_FMA                      (1ull << 48)
#define GARNETX_V4_FEAT_SUBGROUP_ROTATE                 (1ull << 49)
#define GARNETX_V4_FEAT_WORKGROUP_EXPLICIT_LAYOUT       (1ull << 50)
#define GARNETX_V4_FEAT_SHADER_QUAD_CONTROL             (1ull << 51)
#define GARNETX_V4_FEAT_ROAA_COLOR                      (1ull << 52)
#define GARNETX_V4_FEAT_ATTACHMENT_FEEDBACK_LOOP        (1ull << 53)
#define GARNETX_V4_FEAT_SHADER_STENCIL_EXPORT           (1ull << 54)
#define GARNETX_V4_FEAT_PROVOKING_VERTEX_LAST           (1ull << 55)
#define GARNETX_V4_FEAT_BORDER_COLOR_SWIZZLE            (1ull << 56)
#define GARNETX_V4_FEAT_DEPTH_CLAMP_CLIP                (1ull << 57)
#define GARNETX_V4_FEAT_SHADER_FLOAT64                  (1ull << 58)
#define GARNETX_V4_FEAT_STORAGE_IO16_PC                 (1ull << 59)
#define GARNETX_V4_FEAT_ATOMIC_FLOAT16                  (1ull << 60)
#define GARNETX_V4_FEAT_IMAGE_INT64_ATOMICS             (1ull << 61)

/* GarnetxV4CompileOptions::flags bits */
#define GARNETX_V4_OPT_OPENCL_MODE       (1u << 0)
#define GARNETX_V4_OPT_STANDALONE_STAGE  (1u << 1)
#define GARNETX_V4_OPT_WIDE_BUFFERS      (1u << 2)
#define GARNETX_V4_OPT_RT_CURVES         (1u << 3)
#define GARNETX_V4_OPT_RT_MOTION         (1u << 4)
#define GARNETX_V4_OPT_RT_IFT            (1u << 5)
#define GARNETX_V4_OPT_NO_FOLD_MATMUL2D  (1u << 6)
/* Reserved host option bit; ignored by translator. */
#define GARNETX_V4_OPT_NATIVE_FASTPATH        (1u << 7)
/* Disables rasterization on render pipelines (matches MTLRenderPipelineDescriptor.rasterizationEnabled = NO). */
#define GARNETX_V4_OPT_RASTERIZATION_DISABLED (1u << 8)
/* Lowers compute kernels for partial threadgroups (DispatchRegion NONUNIFORM=1 / GridTiles). */
#define GARNETX_V4_OPT_PARTIAL_THREADGROUPS   (1u << 9)

/* RT pipeline profile bits (garnetx_v4_rt_pipeline_profile) */
#define GARNETX_V4_RT_PROFILE_TRIANGLE_SINGLE    (1u << 0)
#define GARNETX_V4_RT_PROFILE_TRIANGLE_MULTI     (1u << 1)
#define GARNETX_V4_RT_PROFILE_PROCEDURAL_ANY_HIT (1u << 2)

/* RT raygen lowering flags (garnetx_v4_lower_rt_raygen) */
#define GARNETX_V4_RT_RAYGEN_ALLOW_PROCEDURAL    (1u << 0)
#define GARNETX_V4_RT_RAYGEN_PER_GEOM_SBT        (1u << 1)
#define GARNETX_V4_RT_RAYGEN_ALLOW_ANY_HIT       (1u << 2)

/* RT stage kinds (garnetx_v4_lower_rt_stage) */
#define GARNETX_V4_RT_STAGE_INTERSECTION         0u
#define GARNETX_V4_RT_STAGE_ANY_HIT              1u
#define GARNETX_V4_RT_STAGE_CALLABLE             2u

/* Vertex / compute stage-input descriptor limits & dynamic stride sentinel */
#define GARNETX_V4_MAX_VERTEX_LAYOUTS            31u
#define GARNETX_V4_MAX_VERTEX_ATTRIBUTES         31u
#define GARNETX_V4_STRIDE_DYNAMIC                0xFFFFFFFFu

/* MTLStepFunction raw values (0..4 match MTLVertexStepFunction; 5..8 are compute stage-in). */
#define GARNETX_V4_STEP_CONSTANT                 0u
#define GARNETX_V4_STEP_PER_VERTEX               1u
#define GARNETX_V4_STEP_PER_INSTANCE             2u
#define GARNETX_V4_STEP_PER_PATCH                3u
#define GARNETX_V4_STEP_PER_PATCH_CONTROL_POINT  4u
#define GARNETX_V4_STEP_THREAD_POS_IN_GRID_X     5u
#define GARNETX_V4_STEP_THREAD_POS_IN_GRID_Y     6u
#define GARNETX_V4_STEP_THREAD_POS_IN_GRID_X_IDX 7u
#define GARNETX_V4_STEP_THREAD_POS_IN_GRID_Y_IDX 8u

/* Compute stageInputDescriptor index metadata packed into GarnetxV4VertexDescriptor::reserved:
 *   bits [0..4] = indexBufferIndex (0..30)
 *   bit  [8]    = indexType (0 = MTLIndexTypeUInt16, 1 = MTLIndexTypeUInt32). */
#define GARNETX_V4_STAGE_IN_INDEX_BUF_MASK       0x1Fu
#define GARNETX_V4_STAGE_IN_INDEX_TYPE_SHIFT     8u
#define GARNETX_V4_STAGE_IN_INDEX_TYPE_MASK      0x1u
#define GARNETX_V4_STAGE_IN_RESERVED_VALID_MASK  0x11Fu

typedef struct GarnetxV4VertexBufferLayout {
    uint32_t buffer_index;
    uint32_t stride;         /* GARNETX_V4_STRIDE_DYNAMIC for MTLBufferLayoutStrideDynamic */
    uint32_t step_function;  /* raw MTLVertexStepFunction */
    uint32_t step_rate;
} GarnetxV4VertexBufferLayout;

typedef struct GarnetxV4VertexAttribute {
    uint32_t attribute_index;
    uint32_t format;         /* raw MTLVertexFormat */
    uint32_t offset;
    uint32_t buffer_index;
} GarnetxV4VertexAttribute;

typedef struct GarnetxV4VertexDescriptor {
    uint32_t struct_size;
    uint32_t layout_count;
    uint32_t attribute_count;
    uint32_t reserved;
    const GarnetxV4VertexBufferLayout *layouts;
    const GarnetxV4VertexAttribute *attributes;
} GarnetxV4VertexDescriptor;

typedef struct GarnetxV4LinkedModule {
    const uint8_t *symbol;
    size_t symbol_len;
    const uint8_t *air;
    size_t air_len;
} GarnetxV4LinkedModule;

/* Opaque, immutable, thread-safe cached parsed/decoded AIR or .metallib module handle. */
typedef struct GarnetxV4Module GarnetxV4Module;

typedef struct GarnetxV4LinkedHandle {
    const uint8_t *symbol;
    size_t symbol_len;
    const GarnetxV4Module *module;
} GarnetxV4LinkedHandle;

typedef struct GarnetxV4DeviceProfile {
    uint32_t struct_size;
    uint32_t version;
    uint32_t api_version;
    uint32_t max_push_constants_size;
    uint32_t subgroup_size;
    uint32_t min_subgroup_size;
    uint32_t max_subgroup_size;
    uint32_t max_compute_shared_memory_size;
    uint32_t max_compute_workgroup_invocations;
    uint32_t max_compute_workgroup_size_x;
    uint32_t max_compute_workgroup_size_y;
    uint32_t max_compute_workgroup_size_z;
    uint32_t min_storage_buffer_offset_alignment;
    uint32_t max_storage_buffer_range;
    uint64_t feature_flags;
    uint64_t reserved;
} GarnetxV4DeviceProfile;

typedef struct GarnetxV4CompileOptions {
    uint32_t struct_size;
    uint32_t version;
    uint32_t flags;
    uint32_t raster_samples;
    uint32_t timeout_ms;
    uint32_t color_format_count;
    uint32_t color_formats[8];
    uint32_t depth_format;
    uint32_t stencil_format;
    const GarnetxV4VertexDescriptor *vertex_descriptor;
} GarnetxV4CompileOptions;

uint32_t garnetx_abi_version(void);
void garnetx_free(uint8_t *ptr, size_t len);

int garnetx_v4_profile_fingerprint(
    const GarnetxV4DeviceProfile *profile,
    uint8_t *out_sha256,
    char *err,
    size_t err_len);

int garnetx_v4_inspect_air(
    const uint8_t *air,
    size_t air_len,
    uint8_t **out_json,
    size_t *out_json_len,
    char *err,
    size_t err_len);

int garnetx_v4_translate_stage(
    const uint8_t *air,
    size_t air_len,
    const uint8_t *entry_name,
    size_t entry_name_len,
    const GarnetxV4LinkedModule *linked,
    size_t nlinked,
    const GarnetxV4DeviceProfile *profile,
    const GarnetxV4CompileOptions *opts,
    uint8_t **out_spv,
    size_t *out_spv_len,
    uint8_t **out_meta,
    size_t *out_meta_len,
    char *err,
    size_t err_len);

int garnetx_v4_translate_matmul2d(
    const uint8_t *air,
    size_t air_len,
    const uint8_t *entry_name,
    size_t entry_name_len,
    const GarnetxV4DeviceProfile *profile,
    uint8_t **out_spv,
    size_t *out_spv_len,
    uint8_t **out_meta,
    size_t *out_meta_len,
    char *err,
    size_t err_len);

int garnetx_v4_translate_render(
    const uint8_t *vert_air,
    size_t vert_air_len,
    const uint8_t *vert_name,
    size_t vert_name_len,
    const uint8_t *frag_air,
    size_t frag_air_len,
    const uint8_t *frag_name,
    size_t frag_name_len,
    const GarnetxV4DeviceProfile *profile,
    const GarnetxV4CompileOptions *opts,
    uint8_t **out_vert_spv,
    size_t *out_vert_spv_len,
    uint8_t **out_frag_spv,
    size_t *out_frag_spv_len,
    uint8_t **out_meta,
    size_t *out_meta_len,
    char *err,
    size_t err_len);

int garnetx_v4_translate_render_linked(
    const uint8_t *vert_air,
    size_t vert_air_len,
    const uint8_t *vert_name,
    size_t vert_name_len,
    const GarnetxV4LinkedModule *vert_linked,
    size_t nvert_linked,
    const uint8_t *frag_air,
    size_t frag_air_len,
    const uint8_t *frag_name,
    size_t frag_name_len,
    const GarnetxV4LinkedModule *frag_linked,
    size_t nfrag_linked,
    const GarnetxV4DeviceProfile *profile,
    const GarnetxV4CompileOptions *opts,
    uint8_t **out_vert_spv,
    size_t *out_vert_spv_len,
    uint8_t **out_frag_spv,
    size_t *out_frag_spv_len,
    uint8_t **out_meta,
    size_t *out_meta_len,
    char *err,
    size_t err_len);

int garnetx_v4_specialize_spirv(
    const uint8_t *spv,
    size_t spv_len,
    const uint32_t *spec_ids,
    const uint32_t *spec_vals,
    size_t count,
    uint8_t **out_spv,
    size_t *out_spv_len,
    char *err,
    size_t err_len);

int garnetx_v4_texture_word(
    uint32_t pixel_format,
    uint32_t swz_r,
    uint32_t swz_g,
    uint32_t swz_b,
    uint32_t swz_a,
    uint32_t *out_word);

/* Optional read-only format helpers (GARNETX_ABI_VERSION remains 4).
 * swizzle_packed packs MTLTextureSwizzleChannels as 4 bytes:
 *   bits  0..7 : red   (0=Zero, 1=One, 2=Red, 3=Green, 4=Blue, 5=Alpha)
 *   bits  8..15: green
 *   bits 16..23: blue
 *   bits 24..31: alpha
 * Identity swizzle (R, G, B, A) is 0x05040302u.
 * Returns BICUBIC_TEXELS_UNBOUND when mtl_pixel_format == 0 (unbound),
 * and 0 when mtl_pixel_format is unsupported/unknown or any swizzle byte > 5. */
uint32_t garnetx_v4_bicubic_texels(
    uint32_t mtl_pixel_format,
    uint32_t swizzle_packed);

/* Returns PushField::TextureIntegerChannels word for <32-bit integer formats,
 * or 0 for float, 32-bit integer, unbound (0), or unknown formats. */
uint32_t garnetx_v4_int_channels(
    uint32_t mtl_pixel_format);

int garnetx_v4_sampler_word(
    uint32_t min_filter,
    uint32_t mag_filter,
    uint32_t mip_filter,
    uint32_t s_addr,
    uint32_t t_addr,
    uint32_t r_addr,
    uint32_t border_color,
    uint32_t normalized_coords,
    float lod_min_clamp,
    float lod_max_clamp,
    uint32_t max_anisotropy,
    uint32_t compare_func,
    uint32_t reduction_mode,
    uint32_t *out_word);

uint32_t garnetx_v4_rt_pipeline_profile(
    const uint8_t *air,
    size_t air_len);

int garnetx_v4_lower_rt_raygen(
    const uint8_t *spv,
    size_t spv_len,
    uint32_t flags,
    uint8_t **out_spv,
    size_t *out_spv_len,
    char *err,
    size_t err_len);

int garnetx_v4_lower_rt_stage(
    const uint8_t *air,
    size_t air_len,
    const uint8_t *symbol,
    size_t symbol_len,
    uint32_t stage_kind,
    const GarnetxV4DeviceProfile *profile,
    uint8_t **out_spv,
    size_t *out_spv_len,
    char *err,
    size_t err_len);

/* Additive ABI v4 opaque cached module handle API (thread-safe across concurrent translates). */
int garnetx_v4_module_create(
    const uint8_t *air,
    size_t air_len,
    GarnetxV4Module **out_module,
    char *err,
    size_t err_len);

void garnetx_v4_module_destroy(GarnetxV4Module *module);

int garnetx_v4_translate_stage_modules(
    const GarnetxV4Module *module,
    const uint8_t *entry_name,
    size_t entry_name_len,
    const GarnetxV4LinkedHandle *linked,
    size_t nlinked,
    const GarnetxV4DeviceProfile *profile,
    const GarnetxV4CompileOptions *opts,
    uint8_t **out_spv,
    size_t *out_spv_len,
    uint8_t **out_meta,
    size_t *out_meta_len,
    char *err,
    size_t err_len);

int garnetx_v4_translate_render_modules(
    const GarnetxV4Module *vert_module,
    const uint8_t *vert_name,
    size_t vert_name_len,
    const GarnetxV4LinkedHandle *vert_linked,
    size_t nvert_linked,
    const GarnetxV4Module *frag_module,
    const uint8_t *frag_name,
    size_t frag_name_len,
    const GarnetxV4LinkedHandle *frag_linked,
    size_t nfrag_linked,
    const GarnetxV4DeviceProfile *profile,
    const GarnetxV4CompileOptions *opts,
    uint8_t **out_vert_spv,
    size_t *out_vert_spv_len,
    uint8_t **out_frag_spv,
    size_t *out_frag_spv_len,
    uint8_t **out_meta,
    size_t *out_meta_len,
    char *err,
    size_t err_len);

/* ============================================================================
 * ABI v5: Full metal2vulkan descriptor + canonical VariantKey JSON bridge
 * Coexists with ABI v4 (garnetx_abi_version() stays 4; garnetx_v5_abi_version() returns 5).
 * Struct layouts MUST match Garnet src/garnet-metal/garnet_xlate_v5.h byte-for-byte.
 * ============================================================================ */

#define GARNETX_V5_ABI_VERSION              5u
#define GARNETX_V5_MAX_COLORS               8u
#define GARNETX_V5_MAX_FACT_SLOTS           64u
#define GARNETX_V5_MAX_VARIANT_JSON         4096u
#define GARNETX_V5_COLOR_WRITE_MASK_ALL     0xFu
#define GARNETX_V5_NO_EXPLICIT_VIS_GROUP    0xFFFFFFFFu

/* Compile option bit extending GARNETX_V4_OPT_* (bits 0..9 stay identical). */
#define GARNETX_V5_OPT_TRY_MATMUL2D         (1u << 10)

/* RuntimeFact bitmask indices (mirrors crates/metal2vulkan/src/pipeline/facts.rs). */
#define GARNETX_V5_FACT_SRGB_TEXTURE               (UINT64_C(1) << 0)
#define GARNETX_V5_FACT_SRGB_STORAGE               (UINT64_C(1) << 1)
#define GARNETX_V5_FACT_STORAGE_TEX_FORMAT         (UINT64_C(1) << 2)
#define GARNETX_V5_FACT_CONSTEXPR_SAMPLED          (UINT64_C(1) << 3)
#define GARNETX_V5_FACT_CUBIC_SAMPLER              (UINT64_C(1) << 4)
#define GARNETX_V5_FACT_ANISOTROPIC_SAMPLER        (UINT64_C(1) << 5)
#define GARNETX_V5_FACT_TEXEL_BUFFER_PARTS         (UINT64_C(1) << 6)
#define GARNETX_V5_FACT_TEXTURE_SWIZZLE            (UINT64_C(1) << 7)
#define GARNETX_V5_FACT_CROSS_CLASS_READS          (UINT64_C(1) << 8)
#define GARNETX_V5_FACT_OPENCL_LINE_TEXTURE        (UINT64_C(1) << 9)
#define GARNETX_V5_FACT_SIMDGROUP_EMULATION        (UINT64_C(1) << 10)
#define GARNETX_V5_FACT_FUNCTION_TABLE_RANGE       (UINT64_C(1) << 11)
#define GARNETX_V5_FACT_DEPTH_CLAMP_RANGE          (UINT64_C(1) << 12)
#define GARNETX_V5_FACT_ROTATED_WEIGHTS            (UINT64_C(1) << 13)
#define GARNETX_V5_FACT_AMPLIFICATION_DRAWS        (UINT64_C(1) << 14)
#define GARNETX_V5_FACT_PARTIAL_THREADGROUPS       (UINT64_C(1) << 15)
#define GARNETX_V5_FACT_GRID_TILES                 (UINT64_C(1) << 16)
#define GARNETX_V5_FACT_FLAT_GRID                  (UINT64_C(1) << 17)
#define GARNETX_V5_FACT_FOLDED_GROUPS              (UINT64_C(1) << 18)
#define GARNETX_V5_FACT_REPLAY_BINDINGS            (UINT64_C(1) << 19)
#define GARNETX_V5_FACT_STENCIL_BIT_DRAWS          (UINT64_C(1) << 20)
#define GARNETX_V5_FACT_ROBUST_STORAGE_BUFFERS     (UINT64_C(1) << 21)
#define GARNETX_V5_FACT_TILE_FUNCTION              (UINT64_C(1) << 22)
#define GARNETX_V5_FACT_IMAGEBLOCK_EXPLICIT        (UINT64_C(1) << 23)
#define GARNETX_V5_FACT_ZEROED_DROPPED_COLORS      (UINT64_C(1) << 24)
#define GARNETX_V5_FACT_QUAD_PRIMITIVE_IDS         (UINT64_C(1) << 25)
#define GARNETX_V5_FACT_PRIVATE_LIST               (UINT64_C(1) << 26)
#define GARNETX_V5_FACT_REGION_VIEWPORTS           (UINT64_C(1) << 27)
#define GARNETX_V5_FACT_ALL_MASK                   ((UINT64_C(1) << 28) - 1ull)

typedef struct GarnetxV5DeviceProfile {
    uint32_t struct_size;
    uint32_t version;
    uint32_t api_version;
    uint32_t max_push_constants_size;
    uint32_t subgroup_size;
    uint32_t min_subgroup_size;
    uint32_t max_subgroup_size;
    uint32_t max_compute_shared_memory_size;
    uint32_t max_compute_workgroup_invocations;
    uint32_t max_compute_workgroup_size_x;
    uint32_t max_compute_workgroup_size_y;
    uint32_t max_compute_workgroup_size_z;
    uint32_t min_storage_buffer_offset_alignment;
    uint32_t max_storage_buffer_range;
    uint64_t feature_flags_lo;
    uint64_t feature_flags_hi;
    uint32_t vk_property_flags;
    uint32_t reserved;
} GarnetxV5DeviceProfile;

typedef struct GarnetxV5ColorAttachment {
    uint32_t pixel_format;
    uint32_t blending_enabled;
    uint32_t src_rgb;
    uint32_t dst_rgb;
    uint32_t rgb_op;
    uint32_t src_alpha;
    uint32_t dst_alpha;
    uint32_t alpha_op;
    uint32_t write_mask;
} GarnetxV5ColorAttachment;

typedef struct GarnetxV5TessellationDesc {
    uint32_t partition_mode;
    uint32_t output_winding_order;
    uint32_t control_point_index_type;
    uint32_t step_function;
    uint32_t max_tessellation_factor;
    uint32_t factor_scale_enabled;
    uint32_t tessellation_factor_format;
    uint32_t reserved;
} GarnetxV5TessellationDesc;

typedef struct GarnetxV5PrivateRenderState {
    uint32_t struct_size;
    uint32_t reserved;
    uint64_t sample_mask;
    uint64_t alpha_test_function;
    uint64_t logic_operation;
    uint64_t vertex_amplification_mode;
    uint32_t sample_coverage_bits;
    uint32_t sample_coverage_invert;
    uint32_t alpha_test_enabled;
    uint32_t logic_operation_enabled;
    uint32_t clip_distance_enable_mask;
    uint32_t point_smooth_enabled;
    uint32_t point_coord_lower_left;
    uint32_t point_size_output_vs;
    uint32_t two_side_enabled;
    uint32_t vertex_depth_compare_clamp_mask;
    uint32_t fragment_depth_compare_clamp_mask;
    uint32_t depth_stencil_write_disabled;
    uint32_t needs_custom_border_color_samplers;
    uint32_t explicit_visibility_group_id;
    uint32_t open_gl_mode_enabled;
    uint32_t padding;
} GarnetxV5PrivateRenderState;

typedef struct GarnetxV5StageSpec {
    const GarnetxV4Module *module;
    const uint8_t *air;
    size_t air_len;
    const uint8_t *entry_name;
    size_t entry_name_len;
    const GarnetxV4LinkedHandle *linked;
    size_t nlinked;
} GarnetxV5StageSpec;

typedef struct GarnetxV5ComputePipelineDesc {
    uint32_t struct_size;
    uint32_t version;
    uint32_t flags;
    uint32_t timeout_ms;
    GarnetxV5StageSpec kernel;
    const GarnetxV4VertexDescriptor *stage_input;
    uint32_t max_total_threads_per_threadgroup;
    uint32_t tg_size_is_multiple_of_exec_width;
    uint32_t support_icb;
    uint32_t max_call_stack_depth;
    uint32_t open_cl_mode;
    uint32_t reserved;
} GarnetxV5ComputePipelineDesc;

typedef struct GarnetxV5TilePipelineDesc {
    uint32_t struct_size;
    uint32_t version;
    uint32_t flags;
    uint32_t timeout_ms;
    GarnetxV5StageSpec tile;
    uint32_t color_formats[8];
    uint32_t raster_sample_count;
    uint32_t threadgroup_size_matches_tile_size;
    uint32_t max_total_threads_per_threadgroup;
    uint32_t max_call_stack_depth;
} GarnetxV5TilePipelineDesc;

typedef struct GarnetxV5RenderPipelineDesc {
    uint32_t struct_size;
    uint32_t version;
    uint32_t flags;
    uint32_t timeout_ms;
    GarnetxV5StageSpec vertex;
    GarnetxV5StageSpec fragment;
    GarnetxV5ColorAttachment color_attachments[8];
    uint32_t depth_format;
    uint32_t stencil_format;
    uint32_t raster_sample_count;
    uint32_t alpha_to_coverage;
    uint32_t alpha_to_one;
    uint32_t rasterization_enabled;
    uint32_t input_primitive_topology;
    uint32_t max_vertex_amplification_count;
    uint32_t support_icb;
    uint32_t max_vertex_call_stack_depth;
    uint32_t max_fragment_call_stack_depth;
    uint32_t texture_write_rounding_mode;
    uint32_t reserved;
    const GarnetxV4VertexDescriptor *vertex_descriptor;
    const GarnetxV5TessellationDesc *tessellation;
    const GarnetxV5PrivateRenderState *private_state;
} GarnetxV5RenderPipelineDesc;

typedef struct GarnetxV5MeshPipelineDesc {
    uint32_t struct_size;
    uint32_t version;
    uint32_t flags;
    uint32_t timeout_ms;
    GarnetxV5StageSpec object;
    GarnetxV5StageSpec mesh;
    GarnetxV5StageSpec fragment;
    GarnetxV5ColorAttachment color_attachments[8];
    uint32_t depth_format;
    uint32_t stencil_format;
    uint32_t raster_sample_count;
    uint32_t rasterization_enabled;
    uint32_t alpha_to_coverage;
    uint32_t alpha_to_one;
    uint32_t support_icb;
    uint32_t texture_write_rounding_mode;
    uint32_t max_total_threads_per_object_tg;
    uint32_t max_total_threads_per_mesh_tg;
    uint32_t max_total_threadgroups_per_mesh_grid;
    uint32_t obj_tg_multiple_of_exec_width;
    uint32_t mesh_tg_multiple_of_exec_width;
    uint32_t payload_memory_length;
    uint32_t max_vertex_amplification_count;
    uint32_t reserved;
} GarnetxV5MeshPipelineDesc;

uint32_t garnetx_v5_abi_version(void);

int garnetx_v5_profile_fingerprint(
    const GarnetxV5DeviceProfile *profile,
    uint8_t *out_sha256,
    char *err,
    size_t err_len);

int garnetx_v5_compile_compute(
    const GarnetxV5ComputePipelineDesc *desc,
    const GarnetxV5DeviceProfile *profile,
    const uint8_t *variant_json,
    size_t variant_json_len,
    uint8_t **out_spv,
    size_t *out_spv_len,
    uint8_t **out_meta,
    size_t *out_meta_len,
    char *err,
    size_t err_len);

int garnetx_v5_compile_tile(
    const GarnetxV5TilePipelineDesc *desc,
    const GarnetxV5DeviceProfile *profile,
    const uint8_t *variant_json,
    size_t variant_json_len,
    uint8_t **out_spv,
    size_t *out_spv_len,
    uint8_t **out_meta,
    size_t *out_meta_len,
    char *err,
    size_t err_len);

int garnetx_v5_compile_render(
    const GarnetxV5RenderPipelineDesc *desc,
    const GarnetxV5DeviceProfile *profile,
    const uint8_t *variant_json,
    size_t variant_json_len,
    uint8_t **out_vert_spv,
    size_t *out_vert_spv_len,
    uint8_t **out_frag_spv,
    size_t *out_frag_spv_len,
    uint8_t **out_meta,
    size_t *out_meta_len,
    char *err,
    size_t err_len);

int garnetx_v5_compile_mesh(
    const GarnetxV5MeshPipelineDesc *desc,
    const GarnetxV5DeviceProfile *profile,
    const uint8_t *variant_json,
    size_t variant_json_len,
    uint8_t **out_obj_spv,
    size_t *out_obj_spv_len,
    uint8_t **out_mesh_spv,
    size_t *out_mesh_spv_len,
    uint8_t **out_frag_spv,
    size_t *out_frag_spv_len,
    uint8_t **out_meta,
    size_t *out_meta_len,
    char *err,
    size_t err_len);

int garnetx_v5_variant_digest(
    const uint8_t *variant_json,
    size_t variant_json_len,
    uint8_t *out_sha256,
    char *err,
    size_t err_len);

#ifdef __cplusplus
}
#endif

#endif /* GARNETXLATE_H */
