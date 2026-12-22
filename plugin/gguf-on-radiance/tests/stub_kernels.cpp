// Brilliance: conversion-only declarations, never in a serving home.
/* stub_kernels.cpp -- TEST ONLY. Host rows for the ops the architecture asks that no stock gfx1201
 * library serves, so that `rad-convert --plan-only --cpu` can declare the whole graph before the
 * real kernels exist. Nothing here computes: every launch fails. Never install it beside a server.
 *
 * Its rows are also the list of kernels still to write (op and GGUF type). */
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"

#include <cstring>

#define Q4G_HOOK(ret) extern "C" int ret
Q4G_HOOK(q4g_ggml_layout)(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
Q4G_HOOK(q4g_ggml_relayout)(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
Q4G_HOOK(q4g_ggml_unrelayout)(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);

namespace {
int refuse(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }

const RadConstraint kGemm[] = { RAD_CIN("type", "q4_K iq4_xs iq2_s iq3_s q2_0 q3_K q4_0 q5_0") };
const RadConstraint kMoe[] = { RAD_CIN("type", "iq2_s iq3_s iq4_xs q2_0 iq2_xs iq1_m") };
const RadConstraint kEmbed[] = { RAD_CIN("type", "iq4_xs iq3_s q3_K") };
const RadConstraint kLogits[] = { RAD_CIN("type", "iq4_xs") };

#define STUB(nm, opname, c, nc)                                                              \
    { .name = nm, .op = opname, .family = "stub", .computes = "nothing", .shape = "any",     \
      .dtypes = "bf16", .domain = RAD_DOMAIN_HOST, .priority = 0, .constraints = c,          \
      .n_constraints = nc, .launch = refuse, .layout = q4g_ggml_layout,                         \
      .relayout = q4g_ggml_relayout, .unrelayout = q4g_ggml_unrelayout }

const RadKernelInfo kStandard[] = {
    STUB("stub_gemm_nt_ggml", "gemm_nt_ggml", kGemm, 1),
    STUB("stub_moe_gemm_ggml", "moe_gemm_ggml", kMoe, 1),
    STUB("stub_embed_lookup_ggml", "embed_lookup_ggml", kEmbed, 1),
    STUB("stub_logits_gemm_ggml", "logits_gemm_ggml", kLogits, 1),
};
constexpr int kNS = (int)(sizeof kStandard / sizeof kStandard[0]);
const RadKernelInfo kRegroup = STUB("stub_q4g_ssm_regroup", "q4g_ssm_regroup", nullptr, 0);

/* The one op core's vocabulary does not have. */
const RadParamSpec kRegroupP[] = {
    { "M", RAD_P_INT, RAD_REQUIRED, 0 },       { "head_v", RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_head_v", RAD_P_INT, RAD_REQUIRED, 0 }, { "n_group", RAD_P_INT, RAD_REQUIRED, 0 },
    { "dtype", RAD_P_STR, RAD_REQUIRED, 0 },
};
const RadOperandSpec kRegroupO[] = { { "x", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 } };
const RadOpSchema kRegroupS = {
    "q4g_ssm_regroup", kRegroupP, 5, kRegroupO, 2,
    "y[M, n_head_v * head_v]: head p = r * n_group + k takes x's head k * (n_head_v / n_group) + r",
};
const RadPluginInfo kInfo = { RAD_PLUGIN_KERNEL, "q4g_stub", "0", "test-only stub rows", "host" };
}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_kernel_count(void) { return kNS + 1; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i < 0 || i > kNS ? nullptr : i < kNS ? &kStandard[i] : &kRegroup;
}
extern "C" int rad_kernel_schema_count(void) { return kNS + 1; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    static const RadKernelSchemaSubset sub = rad_build_kernel_schema_subset(kStandard, kNS);
    return i < 0 || i > kNS ? nullptr : i < kNS ? sub.items[i] : &kRegroupS;
}
