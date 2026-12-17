/*
 * garnet_m2vrt.h - Thread-safe C11 ABI over metal2vulkan-runtime
 *
 * Covers:
 *   - Core runtime (Instance, Device, Blocks, Buffers, Textures, Samplers, Events, SharedEvents,
 *     Fences, Libraries, Compute/Render PSOs, VFTs, Command Queues, Command Buffers, Encoders)
 *   - Ray Tracing (VK_KHR_acceleration_structure, VK_KHR_ray_query, SBT, IFT, indirect count clamp,
 *     deferred BDA retirement)
 *   - Mesh / Object Shaders (VK_EXT_mesh_shader, limit clamping, mesh PSOs & draws)
 *   - Metal 4 (MTL4CommandQueue/Allocator/CommandBuffer Suspending/Resuming pass chains,
 *     placement-sparse mappings, MTL4Compiler + VK_EXT_graphics_pipeline_library GPL,
 *     "GRBA" v2 binary archive & serializer, MTLTensor 1-16D incl. Int4/UInt4 + copy_from_tensor
 *     + Private indirect dispatch, Wave32 cooperative-matrix WMMA capabilities)
 *   - External Import & DisplayPipe sync (DRM-format-modifier VkImage import, external timeline
 *     semaphore PUBLISH_WRITE sync, GL render-state parity)
 *   - Structured Error & Refusal propagation (thread-local gm2vrt_last_error)
 */
#ifndef GARNET_M2VRT_H
#define GARNET_M2VRT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GM2VRT_ABI_VERSION          2u
#define GM2VRT_GRBA_VERSION         2u
#define GM2VRT_MAX_TENSOR_RANK      16u
#define GM2VRT_MAX_ERROR_MSG        512u
#define GM2VRT_MAX_DRM_PLANES       4u

/* Status codes returned by all fallible gm2vrt_* entry points. */
typedef enum gm2vrt_status {
    GM2VRT_OK                   = 0,
    GM2VRT_ERR_INVALID_ARG      = -1,
    GM2VRT_ERR_NULL_HANDLE      = -2,
    GM2VRT_ERR_BELOW_FLOOR      = -3,
    GM2VRT_ERR_VULKAN           = -4,
    GM2VRT_ERR_REFUSED          = -5,
    GM2VRT_ERR_LIMIT            = -6,
    GM2VRT_ERR_UNSUPPORTED_GAP  = -7,
    GM2VRT_ERR_TRANSLATION      = -8,
    GM2VRT_ERR_QUIESCED         = -9,
    GM2VRT_ERR_NO_SUCH_BLOCK    = -10,
    GM2VRT_ERR_FEATURE_MISSING  = -11,
    GM2VRT_ERR_LOADER           = -12,
    GM2VRT_ERR_IO               = -13,
    GM2VRT_ERR_INTERNAL_PANIC   = -99
} gm2vrt_status_t;

/* Refusal basis matching metal2vulkan::error::RefusalBasis. */
typedef enum gm2vrt_refusal_basis {
    GM2VRT_BASIS_NONE             = 0,
    GM2VRT_BASIS_METAL_MEASURED   = 1,
    GM2VRT_BASIS_METAL_DOCUMENTED = 2,
    GM2VRT_BASIS_METAL_TAKES      = 3,
    GM2VRT_BASIS_DEVICE           = 4,
    GM2VRT_BASIS_OURS             = 5,
    GM2VRT_BASIS_UNKNOWN          = 6
} gm2vrt_refusal_basis_t;

/* Thread-local structured error detail. */
typedef struct gm2vrt_error_info {
    int32_t status;
    uint32_t basis;
    int32_t vk_result;
    uint32_t reserved;
    char message[GM2VRT_MAX_ERROR_MSG];
} gm2vrt_error_info_t;

/* Opaque handle types. */
typedef struct gm2vrt_instance        gm2vrt_instance_t;
typedef struct gm2vrt_device          gm2vrt_device_t;
typedef struct gm2vrt_block           gm2vrt_block_t;
typedef struct gm2vrt_buffer          gm2vrt_buffer_t;
typedef struct gm2vrt_texture         gm2vrt_texture_t;
typedef struct gm2vrt_sampler         gm2vrt_sampler_t;
typedef struct gm2vrt_event           gm2vrt_event_t;
typedef struct gm2vrt_shared_event    gm2vrt_shared_event_t;
typedef struct gm2vrt_fence           gm2vrt_fence_t;
typedef struct gm2vrt_library         gm2vrt_library_t;
typedef struct gm2vrt_compute_pso     gm2vrt_compute_pso_t;
typedef struct gm2vrt_render_pso      gm2vrt_render_pso_t;
typedef struct gm2vrt_mesh_pso        gm2vrt_mesh_pso_t;
typedef struct gm2vrt_vft             gm2vrt_vft_t;
typedef struct gm2vrt_ift             gm2vrt_ift_t;
typedef struct gm2vrt_queue           gm2vrt_queue_t;
typedef struct gm2vrt_command_buffer  gm2vrt_command_buffer_t;
typedef struct gm2vrt_compute_encoder gm2vrt_compute_encoder_t;
typedef struct gm2vrt_blit_encoder    gm2vrt_blit_encoder_t;
typedef struct gm2vrt_accel_struct    gm2vrt_accel_struct_t;
typedef struct gm2vrt_accel_encoder   gm2vrt_accel_encoder_t;
typedef struct gm2vrt_mtl4_queue      gm2vrt_mtl4_queue_t;
typedef struct gm2vrt_mtl4_allocator  gm2vrt_mtl4_allocator_t;
typedef struct gm2vrt_mtl4_cb         gm2vrt_mtl4_cb_t;
typedef struct gm2vrt_mtl4_compiler   gm2vrt_mtl4_compiler_t;
typedef struct gm2vrt_grba_archive    gm2vrt_grba_archive_t;
typedef struct gm2vrt_mtl4_serializer gm2vrt_mtl4_serializer_t;
typedef struct gm2vrt_tensor          gm2vrt_tensor_t;
typedef struct gm2vrt_ext_semaphore   gm2vrt_ext_semaphore_t;
typedef struct gm2vrt_drm_image       gm2vrt_drm_image_t;

/* Memory class matching metal2vulkan_runtime::MemoryClass. */
typedef enum gm2vrt_memory_class {
    GM2VRT_MEM_PRIVATE = 0,
    GM2VRT_MEM_SHARED  = 1
} gm2vrt_memory_class_t;

/* Command buffer status matching MTLCommandBufferStatus. */
typedef enum gm2vrt_cb_status {
    GM2VRT_CB_NOT_ENQUEUED = 0,
    GM2VRT_CB_ENQUEUED     = 1,
    GM2VRT_CB_COMMITTED    = 2,
    GM2VRT_CB_SCHEDULED    = 3,
    GM2VRT_CB_COMPLETED    = 4,
    GM2VRT_CB_ERROR        = 5
} gm2vrt_cb_status_t;

/* Metal 4 Suspending/Resuming pass chain flag. */
typedef enum gm2vrt_pass_chain_flag {
    GM2VRT_PASS_NONE                   = 0,
    GM2VRT_PASS_SUSPENDING             = 1,
    GM2VRT_PASS_RESUMING               = 2,
    GM2VRT_PASS_SUSPENDING_AND_RESUMING = 3
} gm2vrt_pass_chain_flag_t;

/* GRBA v2 entry kind. */
typedef enum gm2vrt_grba_entry_kind {
    GM2VRT_GRBA_COMPUTE_PIPELINE    = 1,
    GM2VRT_GRBA_RENDER_PIPELINE     = 2,
    GM2VRT_GRBA_MESH_PIPELINE       = 3,
    GM2VRT_GRBA_BINARY_FUNCTION     = 4,
    GM2VRT_GRBA_GPL_PART            = 5,
    GM2VRT_GRBA_PIPELINE_CACHE_BLOB = 6
} gm2vrt_grba_entry_kind_t;

/* MTLTensorDataType values (matches Apple Metal 4 headers & metal4.rs). */
typedef enum gm2vrt_tensor_dtype {
    GM2VRT_TENSOR_FLOAT32    = 3,
    GM2VRT_TENSOR_FLOAT16    = 16,
    GM2VRT_TENSOR_INT32      = 29,
    GM2VRT_TENSOR_UINT32     = 33,
    GM2VRT_TENSOR_INT16      = 37,
    GM2VRT_TENSOR_UINT16     = 41,
    GM2VRT_TENSOR_INT8       = 45,
    GM2VRT_TENSOR_UINT8      = 49,
    GM2VRT_TENSOR_BFLOAT16   = 121,
    GM2VRT_TENSOR_INT64      = 123,
    GM2VRT_TENSOR_UINT64     = 124,
    GM2VRT_TENSOR_INT4       = 125,
    GM2VRT_TENSOR_UINT4      = 126,
    GM2VRT_TENSOR_FLOAT8E4M3 = 127,
    GM2VRT_TENSOR_FLOAT8E5M2 = 128
} gm2vrt_tensor_dtype_t;

/* Device creation options. */
typedef struct gm2vrt_device_options {
    uint32_t struct_size;
    uint32_t physical_device_index;
    const char *pipeline_cache_dir;
    uint64_t pipeline_cache_cap;
    uint64_t stage_memory_ceiling;
} gm2vrt_device_options_t;

/* Query-driven device capabilities summary (Core + RT + Mesh + Metal 4 + GPL + WMMA + GL + Ext). */
typedef struct gm2vrt_device_caps {
    uint32_t struct_size;
    uint32_t abi_version;
    uint8_t has_unified_memory;
    uint8_t supports_function_pointers;
    uint8_t supports_raytracing;
    uint8_t supports_rt_pipeline;
    uint8_t supports_rt_maintenance1;
    uint8_t supports_multi_level_rt;
    uint8_t supports_mesh_shaders;
    uint8_t supports_object_shaders;
    uint8_t supports_gpl;
    uint8_t supports_gpl_fast_linking;
    uint8_t supports_cooperative_matrix;
    uint8_t supports_wave32_wmma;
    uint8_t supports_wmma_fp16;
    uint8_t supports_wmma_bf16;
    uint8_t supports_wmma_fp8;
    uint8_t supports_wmma_int8;
    uint8_t supports_sparse_binding;
    uint8_t supports_sparse_buffer;
    uint8_t supports_sparse_image_2d;
    uint8_t supports_sparse_image_3d;
    uint8_t supports_external_semaphore_fd;
    uint8_t supports_opaque_fd_timeline;
    uint8_t supports_attachment_feedback_loop;
    uint8_t supports_gl_render_parity;
    uint32_t max_threadgroup_memory_length;
    uint32_t min_rt_scratch_alignment;
    uint32_t rt_shader_group_handle_size;
    uint32_t rt_shader_group_handle_alignment;
    uint32_t rt_shader_group_base_alignment;
    uint32_t max_ray_recursion_depth;
    uint64_t max_rt_geometry_count;
    uint64_t max_rt_instance_count;
    uint64_t max_rt_primitive_count;
    uint32_t max_task_workgroup_count[3];
    uint32_t max_task_workgroup_total_count;
    uint32_t max_mesh_workgroup_count[3];
    uint32_t max_mesh_workgroup_total_count;
    uint32_t max_mesh_output_vertices;
    uint32_t max_mesh_output_primitives;
    uint32_t max_task_payload_size;
    uint32_t reserved;
} gm2vrt_device_caps_t;

/* Ray-tracing SBT region and layout. */
typedef struct gm2vrt_sbt_region {
    uint64_t offset;
    uint64_t stride;
    uint64_t size;
} gm2vrt_sbt_region_t;

typedef struct gm2vrt_sbt_layout {
    gm2vrt_sbt_region_t raygen;
    gm2vrt_sbt_region_t miss;
    gm2vrt_sbt_region_t hit;
    gm2vrt_sbt_region_t callable;
    uint64_t total_size;
} gm2vrt_sbt_layout_t;

/* Acceleration structure sizes (MTLAccelerationStructureSizes). */
typedef struct gm2vrt_as_sizes {
    uint64_t acceleration_structure_size;
    uint64_t build_scratch_buffer_size;
    uint64_t refit_scratch_buffer_size;
} gm2vrt_as_sizes_t;

/* Mesh dispatch plan result. */
typedef struct gm2vrt_mesh_dispatch_plan {
    uint32_t group_count[3];
    uint8_t clamped;
    uint8_t reserved[3];
} gm2vrt_mesh_dispatch_plan_t;

/* Compute partial-threadgroup / grid-tile dispatch plan (retires legacy 8-region decomposition). */
typedef struct gm2vrt_compute_dispatch_plan {
    uint32_t workgroup_size[3];
    uint32_t group_count[3];
    uint32_t grid_tile[3];
    uint8_t is_ragged;
    uint8_t uses_grid_tile;
    uint8_t reserved[2];
} gm2vrt_compute_dispatch_plan_t;

/* Tensor layout descriptor & validated result (1..=16D incl. Int4/UInt4). */
typedef struct gm2vrt_tensor_desc {
    uint32_t data_type;
    uint32_t rank;
    uint8_t has_explicit_strides;
    uint8_t reserved[7];
    uint64_t extents[GM2VRT_MAX_TENSOR_RANK];
    uint64_t strides[GM2VRT_MAX_TENSOR_RANK];
} gm2vrt_tensor_desc_t;

typedef struct gm2vrt_tensor_layout {
    uint32_t data_type;
    uint32_t rank;
    uint8_t is_contiguous;
    uint8_t is_sub_byte;
    uint8_t reserved[6];
    uint64_t element_span;
    uint64_t byte_size;
    uint64_t extents[GM2VRT_MAX_TENSOR_RANK];
    uint64_t strides[GM2VRT_MAX_TENSOR_RANK];
} gm2vrt_tensor_layout_t;

typedef struct gm2vrt_tensor_copy_span {
    uint64_t src_offset;
    uint64_t dst_offset;
    uint64_t size;
} gm2vrt_tensor_copy_span_t;

/* External DRM-format-modifier plane & image import descriptor. */
typedef struct gm2vrt_drm_plane {
    uint64_t offset;
    uint64_t row_pitch;
    uint64_t array_pitch;
    uint64_t depth_pitch;
} gm2vrt_drm_plane_t;

typedef struct gm2vrt_drm_image_spec {
    uint32_t vk_format;
    uint32_t width;
    uint32_t height;
    uint32_t vk_usage;
    uint64_t drm_format_modifier;
    uint64_t allocation_size;
    uint32_t vk_handle_type;
    uint32_t plane_count;
    gm2vrt_drm_plane_t planes[GM2VRT_MAX_DRM_PLANES];
} gm2vrt_drm_image_spec_t;

/* ============================================================================
 * ABI & Error Propagation
 * ============================================================================ */

uint32_t gm2vrt_abi_version(void);
void gm2vrt_last_error(gm2vrt_error_info_t *out_info);
void gm2vrt_clear_last_error(void);
void gm2vrt_bytes_free(uint8_t *ptr, size_t len);

/* ============================================================================
 * Instance & Device Lifecycle
 * ============================================================================ */

int32_t gm2vrt_instance_create(const char *const *extensions,
                               size_t extension_count,
                               gm2vrt_instance_t **out_instance);
void gm2vrt_instance_destroy(gm2vrt_instance_t *instance);

int32_t gm2vrt_device_create(gm2vrt_instance_t *instance,
                             const gm2vrt_device_options_t *options,
                             gm2vrt_device_t **out_device);
int32_t gm2vrt_device_query_caps(const gm2vrt_device_t *device,
                                 gm2vrt_device_caps_t *out_caps);
int32_t gm2vrt_device_quiesce(const gm2vrt_device_t *device, uint64_t timeout_ms);
void gm2vrt_device_destroy(gm2vrt_device_t *device);

/* ============================================================================
 * Blocks, Buffers, Events, SharedEvents, Fences, Queues, Command Buffers
 * ============================================================================ */

int32_t gm2vrt_block_take(const gm2vrt_device_t *device,
                          uint32_t memory_class,
                          uint64_t length,
                          gm2vrt_block_t **out_block);
void gm2vrt_block_release(gm2vrt_block_t *block);

int32_t gm2vrt_buffer_create(const gm2vrt_device_t *device,
                             const gm2vrt_block_t *block,
                             uint64_t offset,
                             uint64_t length,
                             uint8_t zeroed,
                             gm2vrt_buffer_t **out_buffer);
uint64_t gm2vrt_buffer_gpu_address(const gm2vrt_buffer_t *buffer);
uint64_t gm2vrt_buffer_length(const gm2vrt_buffer_t *buffer);
void *gm2vrt_buffer_contents(const gm2vrt_buffer_t *buffer);
int32_t gm2vrt_buffer_did_modify_range(const gm2vrt_buffer_t *buffer,
                                       uint64_t start,
                                       uint64_t length);
void gm2vrt_buffer_destroy(gm2vrt_buffer_t *buffer);

int32_t gm2vrt_event_create(const gm2vrt_device_t *device, gm2vrt_event_t **out_event);
void gm2vrt_event_destroy(gm2vrt_event_t *event);

int32_t gm2vrt_shared_event_create(const gm2vrt_device_t *device,
                                   gm2vrt_shared_event_t **out_event);
uint64_t gm2vrt_shared_event_signaled_value(const gm2vrt_shared_event_t *event);
void gm2vrt_shared_event_set_signaled_value(const gm2vrt_shared_event_t *event, uint64_t value);
int32_t gm2vrt_shared_event_wait(const gm2vrt_shared_event_t *event,
                                 uint64_t value,
                                 uint64_t timeout_ms,
                                 uint8_t *out_reached);
void gm2vrt_shared_event_destroy(gm2vrt_shared_event_t *event);

int32_t gm2vrt_fence_create(const gm2vrt_device_t *device, gm2vrt_fence_t **out_fence);
void gm2vrt_fence_destroy(gm2vrt_fence_t *fence);

int32_t gm2vrt_queue_create(const gm2vrt_device_t *device,
                            uint32_t max_command_buffers,
                            gm2vrt_queue_t **out_queue);
void gm2vrt_queue_destroy(gm2vrt_queue_t *queue);

int32_t gm2vrt_cb_create(const gm2vrt_queue_t *queue, gm2vrt_command_buffer_t **out_cb);
int32_t gm2vrt_cb_commit(const gm2vrt_command_buffer_t *cb);
int32_t gm2vrt_cb_wait_until_scheduled(const gm2vrt_command_buffer_t *cb);
int32_t gm2vrt_cb_wait_until_completed(const gm2vrt_command_buffer_t *cb);
uint32_t gm2vrt_cb_status(const gm2vrt_command_buffer_t *cb);
int32_t gm2vrt_cb_encode_signal_event(const gm2vrt_command_buffer_t *cb,
                                      const gm2vrt_event_t *event,
                                      uint64_t value);
int32_t gm2vrt_cb_encode_wait_event(const gm2vrt_command_buffer_t *cb,
                                    const gm2vrt_event_t *event,
                                    uint64_t value);
void gm2vrt_cb_destroy(gm2vrt_command_buffer_t *cb);

/* ============================================================================
 * Libraries & Pipelines
 * ============================================================================ */

int32_t gm2vrt_library_parse(const uint8_t *bytes,
                             size_t len,
                             gm2vrt_library_t **out_library);
size_t gm2vrt_library_function_count(const gm2vrt_library_t *library);
void gm2vrt_library_destroy(gm2vrt_library_t *library);

/* Compute dispatchThreads lowering via metal2vulkan-runtime's native grid_tile / partial-TG plan. */
int32_t gm2vrt_compute_plan_threads(const uint32_t threads_per_grid[3],
                                    const uint32_t threads_per_group[3],
                                    uint8_t observes_partition,
                                    gm2vrt_compute_dispatch_plan_t *out_plan);

/* ============================================================================
 * Ray Tracing (Offline Planning + Live Device Operations)
 * ============================================================================ */

uint32_t gm2vrt_rt_clamp_indirect_count(uint32_t raw_count,
                                        uint32_t declared_max,
                                        uint64_t device_max);
int32_t gm2vrt_rt_compute_sbt_layout(const gm2vrt_device_caps_t *caps,
                                     uint32_t miss_count,
                                     uint32_t hit_count,
                                     uint32_t callable_count,
                                     uint32_t record_payload_bytes,
                                     gm2vrt_sbt_layout_t *out_layout);
int32_t gm2vrt_rt_as_create(const gm2vrt_device_t *device,
                            uint64_t size,
                            uint8_t is_top_level,
                            gm2vrt_accel_struct_t **out_as);
uint64_t gm2vrt_rt_as_gpu_address(const gm2vrt_accel_struct_t *accel);
uint64_t gm2vrt_rt_as_size(const gm2vrt_accel_struct_t *accel);
void gm2vrt_rt_as_destroy(gm2vrt_accel_struct_t *accel);

int32_t gm2vrt_rt_ift_create(const gm2vrt_device_t *device,
                             uint64_t function_count,
                             gm2vrt_ift_t **out_ift);
uint64_t gm2vrt_rt_ift_gpu_resource_id(const gm2vrt_ift_t *ift);
int32_t gm2vrt_rt_ift_set_opaque_triangle(const gm2vrt_ift_t *ift, uint32_t index);
void gm2vrt_rt_ift_destroy(gm2vrt_ift_t *ift);

int32_t gm2vrt_rt_retire_bda(const gm2vrt_device_t *device,
                             uint64_t device_address,
                             uint64_t size,
                             uint64_t retire_after_progress);
int32_t gm2vrt_rt_reclaim_bda(const gm2vrt_device_t *device,
                              uint64_t completed_progress,
                              uint32_t *out_reclaimed_count);

/* ============================================================================
 * Mesh / Object Shaders
 * ============================================================================ */

int32_t gm2vrt_mesh_clamp_threadgroups(const gm2vrt_device_caps_t *caps,
                                       const uint32_t groups[3],
                                       uint8_t has_object_stage,
                                       gm2vrt_mesh_dispatch_plan_t *out_plan);
int32_t gm2vrt_mesh_clamp_threads(const gm2vrt_device_caps_t *caps,
                                  const uint32_t threads_per_grid[3],
                                  const uint32_t threads_per_group[3],
                                  uint8_t has_object_stage,
                                  gm2vrt_mesh_dispatch_plan_t *out_plan);

/* ============================================================================
 * Metal 4: Pass Chains, Allocator/CB/Queue, GPL Compiler, GRBA v2, MTLTensor
 * ============================================================================ */

int32_t gm2vrt_mtl4_lower_pass_chain(const uint32_t *flags,
                                     size_t count,
                                     uint32_t *out_vk_rendering_flags);

int32_t gm2vrt_mtl4_queue_create(const gm2vrt_device_t *device,
                                 uint32_t max_command_buffers,
                                 gm2vrt_mtl4_queue_t **out_queue);
int32_t gm2vrt_mtl4_queue_command_buffer(const gm2vrt_mtl4_queue_t *queue,
                                         gm2vrt_command_buffer_t **out_cb);
void gm2vrt_mtl4_queue_destroy(gm2vrt_mtl4_queue_t *queue);

int32_t gm2vrt_mtl4_allocator_create(const gm2vrt_device_t *device,
                                     gm2vrt_mtl4_allocator_t **out_allocator);
uint64_t gm2vrt_mtl4_allocator_allocated_size(const gm2vrt_mtl4_allocator_t *allocator);
void gm2vrt_mtl4_allocator_reset(const gm2vrt_mtl4_allocator_t *allocator);
void gm2vrt_mtl4_allocator_destroy(gm2vrt_mtl4_allocator_t *allocator);

int32_t gm2vrt_mtl4_compiler_create(const gm2vrt_device_t *device,
                                    const char *label,
                                    gm2vrt_mtl4_compiler_t **out_compiler);
uint8_t gm2vrt_mtl4_compiler_supports_gpl(const gm2vrt_mtl4_compiler_t *compiler);
void gm2vrt_mtl4_compiler_destroy(gm2vrt_mtl4_compiler_t *compiler);

/* GRBA v2 Binary Archive & Dataset Serializer (usable offline and online). */
gm2vrt_grba_archive_t *gm2vrt_grba_create(void);
int32_t gm2vrt_grba_insert(gm2vrt_grba_archive_t *archive,
                           uint32_t kind,
                           const uint8_t key[32],
                           const uint8_t *payload,
                           size_t payload_len);
int32_t gm2vrt_grba_get(const gm2vrt_grba_archive_t *archive,
                        uint32_t kind,
                        const uint8_t key[32],
                        uint8_t **out_payload,
                        size_t *out_len);
int32_t gm2vrt_grba_merge(gm2vrt_grba_archive_t *dst, const gm2vrt_grba_archive_t *src);
int32_t gm2vrt_grba_encode(const gm2vrt_grba_archive_t *archive,
                           uint8_t **out_bytes,
                           size_t *out_len);
int32_t gm2vrt_grba_decode(const uint8_t *bytes,
                           size_t len,
                           gm2vrt_grba_archive_t **out_archive);
size_t gm2vrt_grba_entry_count(const gm2vrt_grba_archive_t *archive);
void gm2vrt_grba_destroy(gm2vrt_grba_archive_t *archive);

gm2vrt_mtl4_serializer_t *gm2vrt_mtl4_serializer_create(void);
int32_t gm2vrt_mtl4_serializer_record(const gm2vrt_mtl4_serializer_t *serializer,
                                      uint32_t kind,
                                      const uint8_t key[32],
                                      const uint8_t *payload,
                                      size_t payload_len);
int32_t gm2vrt_mtl4_serializer_encode(const gm2vrt_mtl4_serializer_t *serializer,
                                      uint8_t **out_bytes,
                                      size_t *out_len);
size_t gm2vrt_mtl4_serializer_entry_count(const gm2vrt_mtl4_serializer_t *serializer);
void gm2vrt_mtl4_serializer_destroy(gm2vrt_mtl4_serializer_t *serializer);

/* MTLTensor 1-16D layout validation, copy planning, and live buffer-backed tensors. */
int32_t gm2vrt_tensor_validate_layout(const gm2vrt_tensor_desc_t *desc,
                                      gm2vrt_tensor_layout_t *out_layout);
int32_t gm2vrt_tensor_plan_copy(const gm2vrt_tensor_desc_t *src_desc,
                                const gm2vrt_tensor_desc_t *dst_desc,
                                gm2vrt_tensor_copy_span_t *out_spans,
                                size_t spans_cap,
                                size_t *out_span_count);
int32_t gm2vrt_tensor_create(const gm2vrt_buffer_t *buffer,
                             uint64_t offset,
                             const gm2vrt_tensor_desc_t *desc,
                             gm2vrt_tensor_t **out_tensor);
uint64_t gm2vrt_tensor_gpu_address(const gm2vrt_tensor_t *tensor);
uint64_t gm2vrt_tensor_byte_size(const gm2vrt_tensor_t *tensor);
void gm2vrt_tensor_destroy(gm2vrt_tensor_t *tensor);

/* ============================================================================
 * External Import & DisplayPipe PUBLISH_WRITE Timeline Sync
 * ============================================================================ */

int32_t gm2vrt_ext_import_drm_image(const gm2vrt_device_t *device,
                                    int32_t fd,
                                    const gm2vrt_drm_image_spec_t *spec,
                                    gm2vrt_drm_image_t **out_image);
uint64_t gm2vrt_ext_drm_image_vk_image(const gm2vrt_drm_image_t *image);
void gm2vrt_ext_drm_image_destroy(gm2vrt_drm_image_t *image);

int32_t gm2vrt_ext_import_timeline_semaphore(const gm2vrt_device_t *device,
                                             int32_t fd,
                                             uint64_t initial_value,
                                             gm2vrt_ext_semaphore_t **out_sem);
int32_t gm2vrt_ext_semaphore_counter_value(const gm2vrt_ext_semaphore_t *sem,
                                           uint64_t *out_value);
int32_t gm2vrt_ext_semaphore_signal_host(const gm2vrt_ext_semaphore_t *sem, uint64_t value);
int32_t gm2vrt_ext_semaphore_wait_host(const gm2vrt_ext_semaphore_t *sem,
                                       uint64_t value,
                                       uint64_t timeout_ns,
                                       uint8_t *out_reached);
int32_t gm2vrt_ext_semaphore_publish_write(const gm2vrt_ext_semaphore_t *sem, uint64_t value);
void gm2vrt_ext_semaphore_destroy(gm2vrt_ext_semaphore_t *sem);

/* ============================================================================
 * Unified Shader Compiler, AIR Module Cache, Descriptor Encoders, RT Lowering
 * & Pipeline Compiler (ABI v2; all returned byte buffers freed via gm2vrt_bytes_free)
 * ============================================================================ */

typedef struct gm2vrt_air_module gm2vrt_air_module_t;

int32_t gm2vrt_shader_profile_fingerprint(const void *profile,
                                          uint8_t *out_sha256,
                                          char *err,
                                          size_t err_len);
int32_t gm2vrt_shader_inspect_air(const uint8_t *air,
                                  size_t air_len,
                                  uint8_t **out_json,
                                  size_t *out_json_len,
                                  char *err,
                                  size_t err_len);
int32_t gm2vrt_air_module_create(const uint8_t *air,
                                 size_t air_len,
                                 gm2vrt_air_module_t **out_module,
                                 char *err,
                                 size_t err_len);
void gm2vrt_air_module_destroy(gm2vrt_air_module_t *module);
int32_t gm2vrt_shader_translate_stage(const uint8_t *air,
                                      size_t air_len,
                                      const uint8_t *entry_name,
                                      size_t entry_name_len,
                                      const void *linked,
                                      size_t nlinked,
                                      const void *profile,
                                      const void *opts,
                                      uint8_t **out_spv,
                                      size_t *out_spv_len,
                                      uint8_t **out_meta,
                                      size_t *out_meta_len,
                                      char *err,
                                      size_t err_len);
int32_t gm2vrt_shader_translate_stage_modules(const gm2vrt_air_module_t *module,
                                              const uint8_t *entry_name,
                                              size_t entry_name_len,
                                              const void *linked,
                                              size_t nlinked,
                                              const void *profile,
                                              const void *opts,
                                              uint8_t **out_spv,
                                              size_t *out_spv_len,
                                              uint8_t **out_meta,
                                              size_t *out_meta_len,
                                              char *err,
                                              size_t err_len);
int32_t gm2vrt_shader_translate_matmul2d(const uint8_t *air,
                                         size_t air_len,
                                         const uint8_t *entry_name,
                                         size_t entry_name_len,
                                         const void *profile,
                                         uint8_t **out_spv,
                                         size_t *out_spv_len,
                                         uint8_t **out_meta,
                                         size_t *out_meta_len,
                                         char *err,
                                         size_t err_len);
int32_t gm2vrt_shader_translate_render(const uint8_t *vert_air,
                                       size_t vert_air_len,
                                       const uint8_t *vert_name,
                                       size_t vert_name_len,
                                       const uint8_t *frag_air,
                                       size_t frag_air_len,
                                       const uint8_t *frag_name,
                                       size_t frag_name_len,
                                       const void *profile,
                                       const void *opts,
                                       uint8_t **out_vert_spv,
                                       size_t *out_vert_spv_len,
                                       uint8_t **out_frag_spv,
                                       size_t *out_frag_spv_len,
                                       uint8_t **out_meta,
                                       size_t *out_meta_len,
                                       char *err,
                                       size_t err_len);
int32_t gm2vrt_shader_translate_render_linked(const uint8_t *vert_air,
                                              size_t vert_air_len,
                                              const uint8_t *vert_name,
                                              size_t vert_name_len,
                                              const void *vert_linked,
                                              size_t nvert_linked,
                                              const uint8_t *frag_air,
                                              size_t frag_air_len,
                                              const uint8_t *frag_name,
                                              size_t frag_name_len,
                                              const void *frag_linked,
                                              size_t nfrag_linked,
                                              const void *profile,
                                              const void *opts,
                                              uint8_t **out_vert_spv,
                                              size_t *out_vert_spv_len,
                                              uint8_t **out_frag_spv,
                                              size_t *out_frag_spv_len,
                                              uint8_t **out_meta,
                                              size_t *out_meta_len,
                                              char *err,
                                              size_t err_len);
int32_t gm2vrt_shader_translate_render_modules(const gm2vrt_air_module_t *vert_module,
                                               const uint8_t *vert_name,
                                               size_t vert_name_len,
                                               const void *vert_linked,
                                               size_t nvert_linked,
                                               const gm2vrt_air_module_t *frag_module,
                                               const uint8_t *frag_name,
                                               size_t frag_name_len,
                                               const void *frag_linked,
                                               size_t nfrag_linked,
                                               const void *profile,
                                               const void *opts,
                                               uint8_t **out_vert_spv,
                                               size_t *out_vert_spv_len,
                                               uint8_t **out_frag_spv,
                                               size_t *out_frag_spv_len,
                                               uint8_t **out_meta,
                                               size_t *out_meta_len,
                                               char *err,
                                               size_t err_len);
int32_t gm2vrt_shader_specialize_spirv(const uint8_t *spv,
                                       size_t spv_len,
                                       const uint32_t *spec_ids,
                                       const uint32_t *spec_vals,
                                       size_t count,
                                       uint8_t **out_spv,
                                       size_t *out_spv_len,
                                       char *err,
                                       size_t err_len);
int32_t gm2vrt_desc_texture_word(uint32_t pixel_format,
                                 uint32_t swz_r,
                                 uint32_t swz_g,
                                 uint32_t swz_b,
                                 uint32_t swz_a,
                                 uint32_t *out_word);
uint32_t gm2vrt_desc_bicubic_texels(uint32_t mtl_pixel_format, uint32_t swizzle_packed);
uint32_t gm2vrt_desc_int_channels(uint32_t mtl_pixel_format);
int32_t gm2vrt_desc_sampler_word(uint32_t min_filter,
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
uint32_t gm2vrt_rt_pipeline_profile(const uint8_t *air, size_t air_len);
int32_t gm2vrt_rt_lower_raygen(const uint8_t *spv,
                               size_t spv_len,
                               uint32_t flags,
                               uint8_t **out_spv,
                               size_t *out_spv_len,
                               char *err,
                               size_t err_len);
int32_t gm2vrt_rt_lower_stage(const uint8_t *air,
                              size_t air_len,
                              const uint8_t *symbol,
                              size_t symbol_len,
                              uint32_t stage_kind,
                              const void *profile,
                              uint8_t **out_spv,
                              size_t *out_spv_len,
                              char *err,
                              size_t err_len);
int32_t gm2vrt_pipeline_profile_fingerprint(const void *profile,
                                            uint8_t *out_sha256,
                                            char *err,
                                            size_t err_len);
int32_t gm2vrt_pipeline_variant_digest(const uint8_t *variant_json,
                                       size_t variant_json_len,
                                       uint8_t *out_sha256,
                                       char *err,
                                       size_t err_len);
int32_t gm2vrt_pipeline_compile_compute(const void *desc,
                                        const void *profile,
                                        const uint8_t *variant_json,
                                        size_t variant_json_len,
                                        uint8_t **out_spv,
                                        size_t *out_spv_len,
                                        uint8_t **out_meta,
                                        size_t *out_meta_len,
                                        char *err,
                                        size_t err_len);
int32_t gm2vrt_pipeline_compile_tile(const void *desc,
                                     const void *profile,
                                     const uint8_t *variant_json,
                                     size_t variant_json_len,
                                     uint8_t **out_spv,
                                     size_t *out_spv_len,
                                     uint8_t **out_meta,
                                     size_t *out_meta_len,
                                     char *err,
                                     size_t err_len);
int32_t gm2vrt_pipeline_compile_render(const void *desc,
                                       const void *profile,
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
int32_t gm2vrt_pipeline_compile_mesh(const void *desc,
                                     const void *profile,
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

#ifdef __cplusplus
}
#endif

#endif /* GARNET_M2VRT_H */
