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

#ifdef __cplusplus
}
#endif

#endif /* GARNETXLATE_H */
