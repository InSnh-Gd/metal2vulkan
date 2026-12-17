/*
 * C11 ASan + UBSan FFI roundtrip test for garnet-m2vrt (gm2vrt_*).
 */
#include "garnet_m2vrt.h"

#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_abi_and_error_propagation(void) {
    assert(gm2vrt_abi_version() == GM2VRT_ABI_VERSION);
    gm2vrt_clear_last_error();

    gm2vrt_error_info_t err;
    memset(&err, 0xA5, sizeof(err));
    gm2vrt_last_error(&err);
    assert(err.status == GM2VRT_OK);

    /* Null handle must fail closed cleanly with structured error. */
    gm2vrt_device_caps_t caps;
    memset(&caps, 0, sizeof(caps));
    assert(gm2vrt_device_query_caps(NULL, &caps) == GM2VRT_ERR_NULL_HANDLE);
    gm2vrt_last_error(&err);
    assert(err.status == GM2VRT_ERR_NULL_HANDLE);
    assert(err.basis == GM2VRT_BASIS_OURS);
    assert(err.message[0] != '\0');

    /* Invalid AIR/metallib bytes must propagate structured translation error. */
    const uint8_t bogus[16] = { 'N', 'O', 'T', '_', 'A', 'I', 'R', 0 };
    gm2vrt_library_t *lib = NULL;
    assert(gm2vrt_library_parse(bogus, sizeof(bogus), &lib) == GM2VRT_ERR_TRANSLATION);
    assert(lib == NULL);
    gm2vrt_last_error(&err);
    assert(err.status == GM2VRT_ERR_TRANSLATION);
    assert(err.message[0] != '\0');
}

static void test_rt_sbt_and_indirect_clamp(void) {
    assert(gm2vrt_rt_clamp_indirect_count(500, 256, 1000) == 256);
    assert(gm2vrt_rt_clamp_indirect_count(1500, 2000, 1000) == 1000);
    assert(gm2vrt_rt_clamp_indirect_count(32, 256, 1000) == 32);

    gm2vrt_device_caps_t caps;
    memset(&caps, 0, sizeof(caps));
    caps.struct_size = sizeof(caps);

    /* Fail closed without RT pipeline capability. */
    gm2vrt_sbt_layout_t sbt;
    memset(&sbt, 0, sizeof(sbt));
    assert(gm2vrt_rt_compute_sbt_layout(&caps, 1, 1, 0, 0, &sbt) == GM2VRT_ERR_FEATURE_MISSING);

    caps.supports_rt_pipeline = 1;
    caps.rt_shader_group_handle_size = 32;
    caps.rt_shader_group_handle_alignment = 32;
    caps.rt_shader_group_base_alignment = 64;
    assert(gm2vrt_rt_compute_sbt_layout(&caps, 2, 3, 1, 16, &sbt) == GM2VRT_OK);
    assert(sbt.raygen.offset == 0);
    assert((sbt.miss.offset % 64) == 0);
    assert(sbt.miss.stride == 64);
    assert((sbt.hit.offset % 64) == 0);
    assert(sbt.hit.size == 192);
    assert((sbt.callable.offset % 64) == 0);
    assert(sbt.total_size == sbt.callable.offset + sbt.callable.size);
}

static void test_mesh_clamping(void) {
    gm2vrt_device_caps_t caps;
    memset(&caps, 0, sizeof(caps));
    caps.supports_mesh_shaders = 1;
    caps.supports_object_shaders = 1;
    caps.max_task_workgroup_count[0] = 512;
    caps.max_task_workgroup_count[1] = 256;
    caps.max_task_workgroup_count[2] = 64;
    caps.max_task_workgroup_total_count = 1000;
    caps.max_mesh_workgroup_count[0] = 1024;
    caps.max_mesh_workgroup_count[1] = 1024;
    caps.max_mesh_workgroup_count[2] = 1024;
    caps.max_mesh_workgroup_total_count = 65535;

    uint32_t req[3] = { 1024, 16, 4 };
    gm2vrt_mesh_dispatch_plan_t plan;
    assert(gm2vrt_mesh_clamp_threadgroups(&caps, req, 1, &plan) == GM2VRT_OK);
    assert(plan.clamped == 1);
    uint64_t total = (uint64_t)plan.group_count[0] * plan.group_count[1] * plan.group_count[2];
    assert(total <= 1000);

    uint32_t grid[3] = { 65, 33, 1 };
    uint32_t bad_tg[3] = { 32, 0, 1 };
    assert(gm2vrt_mesh_clamp_threads(&caps, grid, bad_tg, 0, &plan) == GM2VRT_ERR_REFUSED);

    uint32_t good_tg[3] = { 32, 32, 1 };
    assert(gm2vrt_mesh_clamp_threads(&caps, grid, good_tg, 0, &plan) == GM2VRT_OK);
    assert(plan.group_count[0] == 3);
    assert(plan.group_count[1] == 2);
    assert(plan.group_count[2] == 1);
    assert(plan.clamped == 0);
}

static void test_mtl4_pass_chains_and_grba_v2(void) {
    uint32_t good_chain[4] = {
        GM2VRT_PASS_NONE,
        GM2VRT_PASS_SUSPENDING,
        GM2VRT_PASS_SUSPENDING_AND_RESUMING,
        GM2VRT_PASS_RESUMING
    };
    uint32_t vk_flags[4] = { 0 };
    assert(gm2vrt_mtl4_lower_pass_chain(good_chain, 4, vk_flags) == GM2VRT_OK);
    assert(vk_flags[0] == 0);
    assert(vk_flags[1] == 0x2u); /* VK_RENDERING_SUSPENDING_BIT */
    assert(vk_flags[2] == 0x6u); /* SUSPENDING | RESUMING */
    assert(vk_flags[3] == 0x4u); /* VK_RENDERING_RESUMING_BIT */

    uint32_t bad_chain[1] = { GM2VRT_PASS_SUSPENDING };
    assert(gm2vrt_mtl4_lower_pass_chain(bad_chain, 1, vk_flags) == GM2VRT_ERR_REFUSED);

    /* GRBA v2 archive roundtrip & corruption rejection. */
    gm2vrt_grba_archive_t *a1 = gm2vrt_grba_create();
    gm2vrt_grba_archive_t *a2 = gm2vrt_grba_create();
    assert(a1 != NULL && a2 != NULL);

    uint8_t k1[32], k2[32];
    memset(k1, 0x11, 32);
    memset(k2, 0x22, 32);
    const uint8_t p1[5] = { 10, 20, 30, 40, 50 };
    const uint8_t p2[3] = { 7, 8, 9 };

    assert(gm2vrt_grba_insert(a1, GM2VRT_GRBA_COMPUTE_PIPELINE, k1, p1, sizeof(p1)) == GM2VRT_OK);
    assert(gm2vrt_grba_insert(a2, GM2VRT_GRBA_GPL_PART, k2, p2, sizeof(p2)) == GM2VRT_OK);
    assert(gm2vrt_grba_merge(a1, a2) == GM2VRT_OK);
    assert(gm2vrt_grba_entry_count(a1) == 2);

    uint8_t *encoded = NULL;
    size_t enc_len = 0;
    assert(gm2vrt_grba_encode(a1, &encoded, &enc_len) == GM2VRT_OK);
    assert(encoded != NULL && enc_len > 20);
    assert(memcmp(encoded, "GRBA", 4) == 0);

    gm2vrt_grba_archive_t *decoded = NULL;
    assert(gm2vrt_grba_decode(encoded, enc_len, &decoded) == GM2VRT_OK);
    assert(decoded != NULL);
    assert(gm2vrt_grba_entry_count(decoded) == 2);

    uint8_t *got = NULL;
    size_t got_len = 0;
    assert(gm2vrt_grba_get(decoded, GM2VRT_GRBA_COMPUTE_PIPELINE, k1, &got, &got_len) == GM2VRT_OK);
    assert(got_len == sizeof(p1));
    assert(memcmp(got, p1, sizeof(p1)) == 0);
    gm2vrt_bytes_free(got, got_len);

    /* Flip byte -> CRC must reject. */
    encoded[18] ^= 0xFF;
    gm2vrt_grba_archive_t *corrupt = NULL;
    assert(gm2vrt_grba_decode(encoded, enc_len, &corrupt) == GM2VRT_ERR_REFUSED);
    assert(corrupt == NULL);
    gm2vrt_bytes_free(encoded, enc_len);

    gm2vrt_grba_destroy(decoded);
    gm2vrt_grba_destroy(a2);
    gm2vrt_grba_destroy(a1);

    /* Dataset serializer roundtrip. */
    gm2vrt_mtl4_serializer_t *ser = gm2vrt_mtl4_serializer_create();
    assert(ser != NULL);
    assert(gm2vrt_mtl4_serializer_record(ser, GM2VRT_GRBA_BINARY_FUNCTION, k1, p1, sizeof(p1)) == GM2VRT_OK);
    assert(gm2vrt_mtl4_serializer_entry_count(ser) == 1);
    uint8_t *sbytes = NULL;
    size_t slen = 0;
    assert(gm2vrt_mtl4_serializer_encode(ser, &sbytes, &slen) == GM2VRT_OK);
    assert(memcmp(sbytes, "GRBA", 4) == 0);
    gm2vrt_bytes_free(sbytes, slen);
    gm2vrt_mtl4_serializer_destroy(ser);
}

static void test_tensor_16d_int4_and_copy_plan(void) {
    gm2vrt_tensor_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.data_type = GM2VRT_TENSOR_INT4;
    desc.rank = 16;
    for (uint32_t i = 0; i < 16; i++) {
        desc.extents[i] = 1;
    }
    desc.extents[0] = 4;
    desc.extents[1] = 2;
    desc.extents[15] = 2;

    gm2vrt_tensor_layout_t layout;
    assert(gm2vrt_tensor_validate_layout(&desc, &layout) == GM2VRT_OK);
    assert(layout.rank == 16);
    assert(layout.is_contiguous == 1);
    assert(layout.is_sub_byte == 1);
    assert(layout.element_span == 16);
    assert(layout.byte_size == 8);

    /* Strided UInt4 -> packed UInt4 copy plan. */
    gm2vrt_tensor_desc_t src, dst;
    memset(&src, 0, sizeof(src));
    memset(&dst, 0, sizeof(dst));
    src.data_type = GM2VRT_TENSOR_UINT4;
    src.rank = 2;
    src.extents[0] = 4;
    src.extents[1] = 3;
    src.has_explicit_strides = 1;
    src.strides[0] = 1;
    src.strides[1] = 8;

    dst.data_type = GM2VRT_TENSOR_UINT4;
    dst.rank = 2;
    dst.extents[0] = 4;
    dst.extents[1] = 3;

    gm2vrt_tensor_copy_span_t spans[4];
    size_t count = 0;
    assert(gm2vrt_tensor_plan_copy(&src, &dst, spans, 4, &count) == GM2VRT_OK);
    assert(count == 3);
    assert(spans[0].src_offset == 0 && spans[0].dst_offset == 0 && spans[0].size == 2);
    assert(spans[1].src_offset == 4 && spans[1].dst_offset == 2 && spans[1].size == 2);
    assert(spans[2].src_offset == 8 && spans[2].dst_offset == 4 && spans[2].size == 2);

    /* Rank 17 must be refused. */
    src.rank = 17;
    assert(gm2vrt_tensor_validate_layout(&src, &layout) == GM2VRT_ERR_REFUSED);
}

static void test_compute_partial_tg_dispatch_plan(void) {
    uint32_t grid[3] = { 100, 50, 3 };
    uint32_t tg[3] = { 16, 16, 1 };
    gm2vrt_compute_dispatch_plan_t plan;

    /* Non-partition-observing kernel uses runtime grid_tile (256x1x1 workgroups). */
    assert(gm2vrt_compute_plan_threads(grid, tg, 0, &plan) == GM2VRT_OK);
    assert(plan.is_ragged == 1);
    assert(plan.uses_grid_tile == 1);
    assert(plan.workgroup_size[0] == 256 && plan.workgroup_size[1] == 1 && plan.workgroup_size[2] == 1);
    assert(plan.grid_tile[0] > 0 && plan.grid_tile[1] > 0 && plan.grid_tile[2] > 0);
    assert(plan.group_count[0] * plan.grid_tile[0] >= grid[0]);
    assert(plan.group_count[1] * plan.grid_tile[1] >= grid[1]);
    assert(plan.group_count[2] * plan.grid_tile[2] >= grid[2]);

    /* Partition-observing kernel uses exact partial-TG workgroup size (16x16x1) in 1 dispatch. */
    assert(gm2vrt_compute_plan_threads(grid, tg, 1, &plan) == GM2VRT_OK);
    assert(plan.is_ragged == 1);
    assert(plan.uses_grid_tile == 0);
    assert(plan.workgroup_size[0] == 16 && plan.workgroup_size[1] == 16 && plan.workgroup_size[2] == 1);
    assert(plan.group_count[0] == 7 && plan.group_count[1] == 4 && plan.group_count[2] == 3);

    /* Zero threadgroup dimension fails closed. */
    uint32_t bad_tg[3] = { 0, 16, 1 };
    assert(gm2vrt_compute_plan_threads(grid, bad_tg, 1, &plan) == GM2VRT_ERR_INVALID_ARG);
}

static void test_unified_shader_and_pipeline_abi(void) {
    uint8_t fp_shader[32] = { 0 };
    uint8_t fp_pipe[32] = { 0 };
    uint8_t digest[32] = { 0 };
    char err[256] = { 0 };

    assert(gm2vrt_shader_profile_fingerprint(NULL, fp_shader, err, sizeof(err)) == 0);
    assert(gm2vrt_pipeline_profile_fingerprint(NULL, fp_pipe, err, sizeof(err)) == 0);
    const uint8_t empty_var[] = "{}";
    assert(gm2vrt_pipeline_variant_digest(empty_var, sizeof(empty_var) - 1, digest, err, sizeof(err)) == 0);

    uint32_t tex_word = 0;
    assert(gm2vrt_desc_texture_word(70 /* RGBA8Unorm */, 2, 3, 4, 5, &tex_word) == 0);
    assert(gm2vrt_desc_bicubic_texels(0, 0x05040302u) != 0);
    assert(gm2vrt_desc_int_channels(70) == 0);

    uint32_t samp_word = 0;
    assert(gm2vrt_desc_sampler_word(0, 0, 0, 0, 0, 0, 0, 1, 0.0f, 1000.0f, 1, 0, 0, &samp_word) == 0);
    assert(gm2vrt_rt_pipeline_profile(NULL, 0) == 0);

    /* Null-safe free and destroy */
    gm2vrt_bytes_free(NULL, 0);
    gm2vrt_air_module_destroy(NULL);
}

static void *worker_thread(void *arg) {
    (void)arg;
    for (int i = 0; i < 64; i++) {
        test_abi_and_error_propagation();
        test_rt_sbt_and_indirect_clamp();
        test_mesh_clamping();
        test_mtl4_pass_chains_and_grba_v2();
        test_tensor_16d_int4_and_copy_plan();
        test_compute_partial_tg_dispatch_plan();
        test_unified_shader_and_pipeline_abi();
    }
    return NULL;
}

int main(void) {
    test_abi_and_error_propagation();
    test_rt_sbt_and_indirect_clamp();
    test_mesh_clamping();
    test_mtl4_pass_chains_and_grba_v2();
    test_tensor_16d_int4_and_copy_plan();
    test_compute_partial_tg_dispatch_plan();
    test_unified_shader_and_pipeline_abi();

    pthread_t threads[4];
    for (int i = 0; i < 4; i++) {
        assert(pthread_create(&threads[i], NULL, worker_thread, NULL) == 0);
    }
    for (int i = 0; i < 4; i++) {
        assert(pthread_join(threads[i], NULL) == 0);
    }
    printf("garnet-m2vrt C11 ASan+UBSan FFI roundtrip: ALL PASS\n");
    return 0;
}
