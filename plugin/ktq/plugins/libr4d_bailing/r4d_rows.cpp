// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_rows.cpp -- op schemas, kernel rows, and ABI 53 exports for libr4d_bailing.
 *
 * Pure host C++ (no <hip/hip_runtime.h>), so host unit tests and schema checks build without ROCm.
 * Stock Radiance v2.13.0 libr4d.so serves BF16 WMMA mla_expand_paged and mla_expand_rows natively.
 * This delta plugin exports only ops absent from stock v2.13.0:
 *   - router_sigmoid_group_topk_scatter_f32: chained group-limited sigmoid routing plus stable
 *     single-workgroup scatter (with optional shared gate fill and inverse gather map).
 *   - bailing_router_sigmoid_gemm_group_topk_scatter_bf16: chained fused BF16/F32 router GEMM,
 *     group-limited sigmoid routing, and stable counting scatter for M <= 64.
 *
 * Modified for Brilliance on Windows: no KFD sysfs check (the loader's gfx12 target check stands).
 */

#include "r4d_plugin.h"
#include "rad_abi_layout.h"

#ifndef _WIN32
#include <dirent.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define ROW(a) (a), (int)(sizeof(a) / sizeof((a)[0]))
#define SCHEMA(op, p, o, doc) { (op), ROW(p), ROW(o), (doc) }
#define NOTUNE nullptr, 0, nullptr

#define P_INT(k)  { (k), RAD_P_INT, RAD_REQUIRED, 0 }
#define P_INTO(k) { (k), RAD_P_INT, RAD_OPTIONAL, 0 }
#define P_F64(k)  { (k), RAD_P_F64, RAD_REQUIRED, 0 }
#define P_STR(k)  { (k), RAD_P_STR, RAD_REQUIRED, 0 }
#define P_STRO(k) { (k), RAD_P_STR, RAD_OPTIONAL, 0 }

#define C_GE(k, v)  { (k), RAD_C_GE,  (long long)(v), nullptr }
#define C_LE(k, v)  { (k), RAD_C_LE,  (long long)(v), nullptr }
#define C_DIV(k, v) { (k), RAD_C_DIV, (long long)(v), nullptr }
#define C_IN(k, s)  { (k), RAD_C_IN,  0, (s) }

/* ==================================================================================== schemas */

static const RadParamSpec pRouterSigmoidGroupScatter[] = {
    P_INT("M"),
    P_INT("n_expert"),
    P_INTO("n_local"),
    P_INT("top_k"),
    P_INT("n_group"),
    P_INT("topk_group"),
    P_INT("norm"),
    P_F64("route_scale"),
    P_STR("dtype"),
    P_INTO("expert_base"),
    P_STRO("protect"),
};
static const RadOperandSpec oRouterSigmoidGroupScatter[] = {
    { "logits",        RAD_OPD_IN,     0 },
    { "bias",          RAD_OPD_WEIGHT, 0 },
    { "ids",           RAD_OPD_OUT,    0 },
    { "weights",       RAD_OPD_OUT,    0 },
    { "sorted_tok",    RAD_OPD_OUT,    0 },
    { "expert_offset", RAD_OPD_OUT,    0 },
    { "expert_count",  RAD_OPD_OUT,    0 },
    { "gate",          RAD_OPD_OUT,    1 },
    { "inverse",       RAD_OPD_OUT,    1 },
};

static const RadParamSpec pBailingRouterSigmoidGemmGroupScatter[] = {
    P_INT("M"),
    P_INT("K"),
    P_INT("n_expert"),
    P_INTO("n_local"),
    P_INT("top_k"),
    P_INT("n_group"),
    P_INT("topk_group"),
    P_INT("norm"),
    P_F64("route_scale"),
    P_STR("dtype"),
    P_INTO("expert_base"),
    P_STRO("protect"),
};
static const RadOperandSpec oBailingRouterSigmoidGemmGroupScatter[] = {
    { "a",             RAD_OPD_IN,     0 },
    { "b",             RAD_OPD_WEIGHT, 0 },
    { "bias",          RAD_OPD_WEIGHT, 1 },
    { "logits",        RAD_OPD_OUT,    0 },
    { "ids",           RAD_OPD_OUT,    0 },
    { "weights",       RAD_OPD_OUT,    0 },
    { "sorted_tok",    RAD_OPD_OUT,    0 },
    { "expert_offset", RAD_OPD_OUT,    0 },
    { "expert_count",  RAD_OPD_OUT,    0 },
    { "gate",          RAD_OPD_OUT,    1 },
    { "inverse",       RAD_OPD_OUT,    1 },
};

static const RadOpSchema kSchemas[] = {
    SCHEMA("router_sigmoid_group_topk_scatter", pRouterSigmoidGroupScatter,
           oRouterSigmoidGroupScatter,
           "Group-limited sigmoid correction-bias routing (router_sigmoid_group_topk) fused with "
           "stable single-workgroup scatter (moe_scatter / moe_scatter_inv) and optional ungated "
           "shared-arm gate fill (1.0 bf16) in one chained launch; bounded by M * top_k <= 1024."),
    SCHEMA("bailing_router_sigmoid_gemm_group_topk_scatter",
           pBailingRouterSigmoidGemmGroupScatter,
           oBailingRouterSigmoidGemmGroupScatter,
           "Fused BF16/F32 router GEMM, group-limited sigmoid correction-bias routing, stable "
           "single-workgroup scatter, and optional gate fill and inverse slot map in one chained "
           "launch; bounded by M <= 64 and M * top_k <= 1024."),
};

/* ==================================================================================== kernels */

static const RadConstraint cRouterSigmoidGroupScatter[] = {
    C_GE("M", 1),
    C_LE("M", 1024),
    C_GE("n_expert", 2),
    C_LE("n_expert", 512),
    C_GE("top_k", 1),
    C_LE("top_k", 32),
    C_GE("n_group", 1),
    C_LE("n_group", 32),
    C_GE("topk_group", 1),
    C_LE("topk_group", 32),
    C_IN("dtype", "f32"),
};

static const RadConstraint cBailingRouterSigmoidGemmGroupScatter[] = {
    C_GE("M", 1),
    C_LE("M", 64),
    C_GE("K", 16),
    C_DIV("K", 16),
    C_GE("n_expert", 2),
    C_LE("n_expert", 512),
    C_GE("top_k", 1),
    C_LE("top_k", 32),
    C_GE("n_group", 1),
    C_LE("n_group", 32),
    C_GE("topk_group", 1),
    C_LE("topk_group", 32),
    C_IN("dtype", "bf16"),
};

static const RadKernelInfo kKernels[] = {
    { "router_sigmoid_group_topk_scatter_f32", "router_sigmoid_group_topk_scatter", "moe",
      "Chained group-limited sigmoid routing, stable counting sort, optional gate fill and inverse map",
      "n_expert <= 512, n_group <= 32, top_k <= 32, M * top_k <= 1024",
      "f32 logits, bias and weights; i32 ids, sorted slots, offsets, counts and inverse; bf16 gate",
      RAD_DOMAIN_DEVICE, R4D_PRIO_BAILING_ROUTER,
      ROW(cRouterSigmoidGroupScatter), NOTUNE,
      nullptr, nullptr, r4d_rad_router_sigmoid_group_topk_scatter, nullptr, nullptr, nullptr,
      r4d_shape_router_sigmoid_group_topk_scatter, nullptr, nullptr, 0 },
    { "bailing_router_sigmoid_gemm_group_topk_scatter_bf16",
      "bailing_router_sigmoid_gemm_group_topk_scatter", "moe",
      "Chained BF16/F32 router GEMM + group-limited sigmoid routing + stable scatter (M <= 64)",
      "M <= 64, K % 16 == 0, n_expert <= 512, n_group <= 32, top_k <= 32, M * top_k <= 1024",
      "bf16 activations; bf16/f32 weights; optional f32/bf16 bias; f32 logits/weights; i32 scatter",
      RAD_DOMAIN_DEVICE, R4D_PRIO_BAILING_ROUTER,
      ROW(cBailingRouterSigmoidGemmGroupScatter), NOTUNE,
      r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter_init,
      r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter_fini,
      r4d_rad_bailing_router_sigmoid_gemm_group_topk_scatter, nullptr, nullptr, nullptr,
      r4d_shape_bailing_router_sigmoid_gemm_group_topk_scatter, nullptr, nullptr, 0 },
};

/* Dispatch log globals referenced by common/r4d/r4d_emit.h. */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;

/* ==================================================================================== exports */

#ifndef KTQ_BUILD_TARGET
#define KTQ_BUILD_TARGET "host"  // schema probe
#endif
static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d_bailing",
    "0.2.0",
    "RDNA4 OOT delta kernel library for Bailing / Ling models",
    KTQ_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }

/* Check KFD topology under `root` using line-oriented fgets + sscanf.
 * Stay loaded when no KFD GPU node exists (host tools and build checks) or when at least one
 * gfx12 GPU node is present; refuse only when KFD lists GPUs and none is gfx12. */
extern "C" int r4d_bailing_check_kfd_topology(const char* root) {
    if (!root || !*root) return RAD_OK;
#ifdef _WIN32
    /* Brilliance: Windows has no KFD sysfs topology; the loader's gfx12 target check stands. */
    return RAD_OK;
#else
    DIR* d = opendir(root);
    if (!d) return RAD_OK;
    int card = 0;
    int gfx12 = 0;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        char path[512];
        const int n = std::snprintf(path, sizeof path, "%s/%s/properties", root, e->d_name);
        if (n <= 0 || (size_t)n >= sizeof path) continue;
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        char line[512];
        while (std::fgets(line, sizeof line, f) != nullptr) {
            char key[64];
            unsigned long long v = 0;
            if (std::sscanf(line, "%63s %llu", key, &v) != 2) continue;
            if (std::strcmp(key, "gfx_target_version") != 0 || v == 0) continue; /* 0: CPU node */
            card = 1;
            if (v >= 120000ull && v < 130000ull) gfx12 = 1;
        }
        std::fclose(f);
    }
    closedir(d);
    return card && !gfx12 ? RAD_E_UNSUPPORTED : RAD_OK;
#endif
}

extern "C" int rad_plugin_open(void) {
    return r4d_bailing_check_kfd_topology("/sys/class/kfd/kfd/topology/nodes");
}

extern "C" int rad_kernel_schema_count(void) {
    return (int)(sizeof(kSchemas) / sizeof(kSchemas[0]));
}

extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    if (i < 0 || i >= rad_kernel_schema_count()) return nullptr;
    return &kSchemas[i];
}

extern "C" int rad_kernel_count(void) {
    return (int)(sizeof(kKernels) / sizeof(kKernels[0]));
}

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    return &kKernels[i];
}

extern "C" int rad_kernel_concurrent(int i) {
    return (i >= 0 && i < rad_kernel_count()) ? 1 : 0;
}

/* Level-2 kernel chaining (r4dchain_ wrappers + scalar dcache invalidate in r4d_chain_wait). */
extern "C" int rad_kernel_chain(int i) {
    return (i >= 0 && i < rad_kernel_count()) ? 2 : 0;
}

extern "C" int rad_kernel_collective(int) {
    return 0;
}
