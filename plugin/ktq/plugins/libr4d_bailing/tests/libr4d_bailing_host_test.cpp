// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (no KFD sysfs: the non-gfx12 case allows the load).
/* libr4d_bailing_host_test.cpp -- host unit tests for libr4d_bailing schemas, kernel rows,
 * shape hooks, and KFD topology check (builds and runs without ROCm). */
#include "r4d_plugin.h"
#include "rad_abi_layout.h"
#include "rad_test.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

/* ABI exports from r4d_rows.cpp (no ROCm dependency). */
extern "C" {
uint32_t             rad_plugin_abi_version(void);
uint64_t             rad_plugin_abi_layout(void);
const RadPluginInfo* rad_plugin_info(void);
int                  rad_plugin_open(void);
int                  rad_kernel_schema_count(void);
const RadOpSchema*   rad_kernel_schema_at(int);
int                  rad_kernel_count(void);
const RadKernelInfo* rad_kernel_at(int);
int                  rad_kernel_concurrent(int);
int                  rad_kernel_chain(int);
int                  rad_kernel_collective(int);
}

/* Minimal host link stubs for the HIP launch symbols referenced by r4d_rows.cpp. */
extern "C" {
int r4d_rad_router_sigmoid_group_topk_scatter(const RadArgs*, RadStream) {
    return RAD_E_UNSUPPORTED;
}
int r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter_init(const RadParam*, int, int, int,
                                                                void**) {
    return RAD_E_UNSUPPORTED;
}
void r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter_fini(void*) {}
int r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter(const RadArgs*, RadStream) {
    return RAD_E_UNSUPPORTED;
}
}

namespace {

const RadOpSchema* find_schema(const char* op) {
    const int n = rad_kernel_schema_count();
    for (int i = 0; i < n; ++i) {
        const RadOpSchema* s = rad_kernel_schema_at(i);
        if (s && s->op && std::strcmp(s->op, op) == 0) return s;
    }
    return nullptr;
}

const RadKernelInfo* find_kernel(const char* name) {
    const int n = rad_kernel_count();
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = rad_kernel_at(i);
        if (k && k->name && std::strcmp(k->name, name) == 0) return k;
    }
    return nullptr;
}

RadParam p_int(const char* k, long long v) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

RadParam p_f64(const char* k, double v) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_F64;
    p.dval = v;
    return p;
}

RadParam p_str(const char* k, const char* s) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_STR;
    p.sval = s;
    return p;
}

} /* namespace */

TEST(exports_match_abi_and_plugin_info) {
    CHECK_EQ(rad_plugin_abi_version(), (uint32_t)RAD_ABI_VERSION);
    CHECK_EQ(rad_plugin_abi_layout(), rad_abi_layout());
    const RadPluginInfo* info = rad_plugin_info();
    REQUIRE(info != nullptr);
    CHECK_EQ(info->kind, (uint32_t)RAD_PLUGIN_KERNEL);
    CHECK(std::strcmp(info->name, "libr4d_bailing") == 0);
    // This schema probe compiles the rows without the HIP plugin target.
    CHECK(std::strcmp(info->build_target, "host") == 0);
    CHECK(rad_kernel_schema_at(-1) == nullptr);
    CHECK(rad_kernel_schema_at(rad_kernel_schema_count()) == nullptr);
    CHECK(rad_kernel_at(-1) == nullptr);
    CHECK(rad_kernel_at(rad_kernel_count()) == nullptr);
}

TEST(kfd_topology_line_parser_handles_cpu_gfx12_and_non_gfx12) {
    namespace fs = std::filesystem;

#if defined(_WIN32)
    CHECK(radtest::program().find_first_of("/\\:") == std::string::npos);
#endif
    /* Missing directory stays loaded (host tools and build checks). */
    CHECK_EQ(r4d_bailing_check_kfd_topology(radtest::tmp_path("no-such-kfd-dir").c_str()), RAD_OK);

    /* CPU-only node with non-numeric tokens must not desync fgets+sscanf. */
    const std::string cpu_dir = radtest::make_tmp_dir("kfd-cpu");
    fs::create_directories(cpu_dir + "/0");
    write_file(cpu_dir + "/0/properties",
               "cpu_cores_count 32\n"
               "vendor_name AuthenticAMD extra_token\n"
               "gfx_target_version 0\n");
    CHECK_EQ(r4d_bailing_check_kfd_topology(cpu_dir.c_str()), RAD_OK);

    /* Non-gfx12 GPU node (e.g. gfx1100 = 110000) is refused. */
    const std::string gfx11_dir = radtest::make_tmp_dir("kfd-gfx11");
    fs::create_directories(gfx11_dir + "/0");
    fs::create_directories(gfx11_dir + "/1");
    write_file(gfx11_dir + "/0/properties", "gfx_target_version 0\n");
    write_file(gfx11_dir + "/1/properties", "gfx_target_version 110000\n");
#ifdef _WIN32
    /* Brilliance: Windows has no KFD sysfs, so the check always allows the load. */
    CHECK_EQ(r4d_bailing_check_kfd_topology(gfx11_dir.c_str()), RAD_OK);
#else
    CHECK_EQ(r4d_bailing_check_kfd_topology(gfx11_dir.c_str()), RAD_E_UNSUPPORTED);
#endif

    /* Mixed gfx11 + gfx12 stays loaded. */
    const std::string gfx12_dir = radtest::make_tmp_dir("kfd-gfx12");
    fs::create_directories(gfx12_dir + "/0");
    fs::create_directories(gfx12_dir + "/1");
    write_file(gfx12_dir + "/0/properties", "gfx_target_version 110000\n");
    write_file(gfx12_dir + "/1/properties", "gfx_target_version 120001\n");
    CHECK_EQ(r4d_bailing_check_kfd_topology(gfx12_dir.c_str()), RAD_OK);

    fs::remove_all(cpu_dir);
    fs::remove_all(gfx11_dir);
    fs::remove_all(gfx12_dir);
}

TEST(retires_stock_mla_expand_and_exports_group_router_scatter) {
    CHECK_EQ(rad_kernel_schema_count(), 2);
    CHECK_EQ(rad_kernel_count(), 2);

    /* Stock Radiance (v2.9.0+) MLA expand rows must stay unshadowed. */
    CHECK(find_schema("mla_expand_paged") == nullptr);
    CHECK(find_schema("mla_expand_rows") == nullptr);
    CHECK(find_kernel("mla_expand_paged_wmma_bf16") == nullptr);
    CHECK(find_kernel("mla_expand_rows_wmma_bf16") == nullptr);

    const RadOpSchema* sc = find_schema("router_sigmoid_group_topk_scatter");
    REQUIRE(sc != nullptr);
    CHECK_EQ(sc->n_params, 11);
    CHECK_EQ(sc->n_operands, 9);
    CHECK(sc->operands[7].optional == 1);
    CHECK(sc->operands[8].optional == 1);

    const RadKernelInfo* k = find_kernel("router_sigmoid_group_topk_scatter_f32");
    REQUIRE(k != nullptr);
    CHECK(std::strcmp(k->op, "router_sigmoid_group_topk_scatter") == 0);
    CHECK_EQ(k->priority, (int)R4D_PRIO_BAILING_ROUTER);
    CHECK(k->launch != nullptr);
    CHECK(k->opd_shape != nullptr);

    const RadOpSchema* sc1 = find_schema("bailing_router_sigmoid_gemm_group_topk_scatter");
    REQUIRE(sc1 != nullptr);
    CHECK_EQ(sc1->n_params, 12);
    CHECK_EQ(sc1->n_operands, 11);
    CHECK(sc1->operands[2].optional == 1);
    CHECK(sc1->operands[9].optional == 1);
    CHECK(sc1->operands[10].optional == 1);

    const RadKernelInfo* k1 = find_kernel("bailing_router_sigmoid_gemm_group_topk_scatter_bf16");
    REQUIRE(k1 != nullptr);
    CHECK(std::strcmp(k1->op, "bailing_router_sigmoid_gemm_group_topk_scatter") == 0);
    CHECK_EQ(k1->priority, (int)R4D_PRIO_BAILING_ROUTER);
    CHECK(k1->init != nullptr);
    CHECK(k1->fini != nullptr);
    CHECK(k1->launch != nullptr);
    CHECK(k1->opd_shape != nullptr);

    CHECK_EQ(rad_kernel_concurrent(0), 1);
    CHECK_EQ(rad_kernel_concurrent(1), 1);
    CHECK_EQ(rad_kernel_concurrent(2), 0);
    CHECK_EQ(rad_kernel_chain(0), 2);
    CHECK_EQ(rad_kernel_chain(1), 2);
    CHECK_EQ(rad_kernel_chain(2), 0);
    CHECK_EQ(rad_kernel_chain(-1), 0);
    CHECK_EQ(rad_kernel_collective(0), 0);
    CHECK_EQ(rad_kernel_collective(1), 0);
}

TEST(shape_hook_validates_group_router_scatter_geometry) {
    const RadParam ok_p[] = {
        p_int("M", 16), p_int("n_expert", 512), p_int("n_local", 256), p_int("top_k", 8),
        p_int("n_group", 8), p_int("topk_group", 4), p_int("norm", 1),
        p_f64("route_scale", 2.5), p_str("dtype", "f32"), p_int("expert_base", 256),
    };
    const int n_ok = (int)(sizeof(ok_p) / sizeof(ok_p[0]));
    RadOpdDesc d{};
    CHECK_EQ(r4d_shape_router_sigmoid_group_topk_scatter(ok_p, n_ok, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[0], 16);
    CHECK_EQ(d.shape[1], 512);

    CHECK_EQ(r4d_shape_router_sigmoid_group_topk_scatter(ok_p, n_ok, 4, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_I32);
    CHECK_EQ(d.shape[0], 128);

    CHECK_EQ(r4d_shape_router_sigmoid_group_topk_scatter(ok_p, n_ok, 5, &d), RAD_OK);
    CHECK_EQ(d.shape[0], 257);

    CHECK_EQ(r4d_shape_router_sigmoid_group_topk_scatter(ok_p, n_ok, 7, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 16);
    CHECK_EQ(d.shape[1], 1);

    CHECK_EQ(r4d_shape_router_sigmoid_group_topk_scatter(ok_p, n_ok, 8, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_I32);
    CHECK_EQ(d.shape[0], 128);

    CHECK_EQ(r4d_shape_router_sigmoid_group_topk_scatter(ok_p, n_ok, 9, &d), RAD_E_SHAPE);

    /* Reject M * top_k > 1024 and invalid group splits. */
    const RadParam too_tall[] = {
        p_int("M", 129), p_int("n_expert", 512), p_int("top_k", 8),
        p_int("n_group", 8), p_int("topk_group", 4),
    };
    CHECK_EQ(r4d_shape_router_sigmoid_group_topk_scatter(too_tall, 5, 0, &d), RAD_E_UNSUPPORTED);

    const RadParam bad_group[] = {
        p_int("M", 4), p_int("n_expert", 100), p_int("top_k", 8),
        p_int("n_group", 8), p_int("topk_group", 4),
    };
    CHECK_EQ(r4d_shape_router_sigmoid_group_topk_scatter(bad_group, 5, 0, &d), RAD_E_UNSUPPORTED);
}

TEST(shape_hook_validates_fused_gemm_group_router_scatter_geometry) {
    const RadParam ok_p[] = {
        p_int("M", 32), p_int("K", 2560), p_int("n_expert", 512), p_int("n_local", 256),
        p_int("top_k", 8), p_int("n_group", 8), p_int("topk_group", 4), p_int("norm", 1),
        p_f64("route_scale", 2.5), p_str("dtype", "bf16"), p_int("expert_base", 256),
    };
    const int n_ok = (int)(sizeof(ok_p) / sizeof(ok_p[0]));
    RadOpdDesc d{};

    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(ok_p, n_ok, 0, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 32);
    CHECK_EQ(d.shape[1], 2560);

    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(ok_p, n_ok, 1, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 512);
    CHECK_EQ(d.shape[1], 2560);

    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(ok_p, n_ok, 2, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[0], 512);

    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(ok_p, n_ok, 3, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_F32);
    CHECK_EQ(d.shape[0], 32);
    CHECK_EQ(d.shape[1], 512);

    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(ok_p, n_ok, 6, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_I32);
    CHECK_EQ(d.shape[0], 256);

    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(ok_p, n_ok, 7, &d), RAD_OK);
    CHECK_EQ(d.shape[0], 257);

    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(ok_p, n_ok, 9, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(d.shape[0], 32);
    CHECK_EQ(d.shape[1], 1);

    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(ok_p, n_ok, 10, &d), RAD_OK);
    CHECK_EQ(d.dtype, (uint32_t)RAD_I32);
    CHECK_EQ(d.shape[0], 256);

    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(ok_p, n_ok, 11, &d),
             RAD_E_SHAPE);

    /* E=256, K=2048, M=64 passes. */
    const RadParam e256_p[] = {
        p_int("M", 64), p_int("K", 2048), p_int("n_expert", 256), p_int("top_k", 8),
        p_int("n_group", 8), p_int("topk_group", 4),
    };
    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(e256_p, 6, 3, &d), RAD_OK);
    CHECK_EQ(d.shape[0], 64);
    CHECK_EQ(d.shape[1], 256);

    /* Reject M > 64, K % 16 != 0, M * top_k > 1024, and bad group split. */
    const RadParam m65[] = {
        p_int("M", 65), p_int("K", 2560), p_int("n_expert", 512), p_int("top_k", 8),
        p_int("n_group", 8), p_int("topk_group", 4),
    };
    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(m65, 6, 0, &d),
             RAD_E_UNSUPPORTED);

    const RadParam bad_k[] = {
        p_int("M", 8), p_int("K", 2564), p_int("n_expert", 512), p_int("top_k", 8),
        p_int("n_group", 8), p_int("topk_group", 4),
    };
    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(bad_k, 6, 0, &d),
             RAD_E_UNSUPPORTED);

    const RadParam too_many_slots[] = {
        p_int("M", 64), p_int("K", 2560), p_int("n_expert", 512), p_int("top_k", 24),
        p_int("n_group", 8), p_int("topk_group", 4),
    };
    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(too_many_slots, 6, 0, &d),
             RAD_E_UNSUPPORTED);

    const RadParam bad_grp[] = {
        p_int("M", 8), p_int("K", 2560), p_int("n_expert", 100), p_int("top_k", 8),
        p_int("n_group", 8), p_int("topk_group", 4),
    };
    CHECK_EQ(r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter(bad_grp, 6, 0, &d),
             RAD_E_UNSUPPORTED);
}

int main(int argc, char** argv) { return radtest::run_all(argc, argv); }
