// MODIFIED for Brilliance: SDK 2, optional OpenMP and validation before division.
/* q4g_ref -- TEST ONLY host reference for rad-kbench (`--ref q4g_ref`): Q2_0, which libref has no
 * name for, the other new types alongside, and q4g_ssm_regroup. It multiplies the float logical
 * form, which the engine decodes from the weight's planes, so it shares no code with the device
 * decoders or with the block packing. The arithmetic follows libref's ref_ggml.cpp. */
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"

#include "q4g_schema.h"
#include "q4g_shapes.h"

#include <cstring>

// Match the upstream exact build. Keep -ffp-contract=off on the target too.
#if defined(__FAST_MATH__) || defined(Q4G_FMA) || defined(Q4G_I8)
#error "q4g requires exact arithmetic without fast math, Q4G_FMA or Q4G_I8"
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace {

float bf16(const uint16_t v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t to_bf16(float f) {          /* round to nearest even */
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
/* Element (i, j) of a matrix whose rows are `stride[rank - 2]` elements apart. */
const uint16_t* xrow(const RadTensor& t, int64_t i) { return (const uint16_t*)t.data + i * t.stride[0]; }
uint16_t* yrow(const RadTensor& t, int64_t i) { return (uint16_t*)t.data + i * t.stride[0]; }

int ref_gemm(const RadArgs* a, RadStream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &w = a->t[1], &y = a->t[2];
    const int64_t N = q4g::pint(a->p, a->n_p, "N"), K = q4g::pint(a->p, a->n_p, "K"), M = x.shape[0];
    if (x.dtype != RAD_BF16 || y.dtype != RAD_BF16 || w.dtype != RAD_F32 || w.rank != 2 ||
        w.shape[0] != N || w.shape[1] != K)
        return RAD_E_SHAPE;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t n = 0; n < N; ++n) {
        const float* wr = (const float*)w.data + n * w.stride[0];
        for (int64_t m = 0; m < M; ++m) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) acc += bf16(xrow(x, m)[k]) * wr[k];
            yrow(y, m)[n] = to_bf16(acc);
        }
    }
    return RAD_OK;
}

int ref_moe(const RadArgs* a, RadStream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &w = a->t[1], &so = a->t[2], &of = a->t[3], &y = a->t[4];
    const int64_t N = q4g::pint(a->p, a->n_p, "N"), K = q4g::pint(a->p, a->n_p, "K");
    const int64_t ne = q4g::pint(a->p, a->n_p, "n_expert"), tk = q4g::pint(a->p, a->n_p, "top_k");
    if (ne <= 0 || tk <= 0) return RAD_E_SHAPE;
    const char* ord = q4g::pstr(a->p, a->n_p, "a_order");
    const bool sorted_a = ord && !std::strcmp(ord, "sorted");
    if (w.dtype != RAD_F32 || w.rank != 3 || w.stride[0] == 0) return RAD_E_SHAPE;
    const int32_t* sorted = (const int32_t*)so.data;
    const int32_t* off = (const int32_t*)of.data;
    const int64_t T = y.shape[0], AR = x.shape[0];
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int64_t i = 0; i < T; ++i) {
        int64_t e = 0;
        while (e + 1 < ne && off[e + 1] <= i) ++e;
        const int64_t flat = sorted[i];
        int64_t row = flat < 0 ? -1 : (sorted_a ? i : flat / tk);
        if (row >= AR) row = -1;
        for (int64_t n = 0; n < N; ++n) {
            const float* wr = (const float*)w.data + e * w.stride[0] + n * w.stride[1];
            float acc = 0.0f;
            if (row >= 0)
                for (int64_t k = 0; k < K; ++k) acc += bf16(xrow(x, row)[k]) * wr[k];
            yrow(y, i)[n] = to_bf16(acc);
        }
    }
    return RAD_OK;
}

int ref_embed(const RadArgs* a, RadStream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor &tok = a->t[0], &w = a->t[1], &x = a->t[2];
    const int64_t E = q4g::pint(a->p, a->n_p, "n_embd"), V = q4g::pint(a->p, a->n_p, "n_vocab");
    const int64_t vo = q4g::pint(a->p, a->n_p, "vocab_offset");
    const RadParam* mp = rad_param_find(a->p, a->n_p, "mult");
    const float mult = mp && mp->kind == RAD_P_F64 ? (float)mp->dval : 1.0f;
    if (w.dtype != RAD_F32 || x.dtype != RAD_BF16) return RAD_E_SHAPE;
    const int64_t M = x.shape[0];
    for (int64_t m = 0; m < M; ++m) {
        const int64_t id = (int64_t)((const int32_t*)tok.data)[m] - vo;
        for (int64_t k = 0; k < E; ++k)
            yrow(x, m)[k] = id < 0 || id >= V
                                ? 0
                                : to_bf16(((const float*)w.data)[id * w.stride[0] + k] * mult);
    }
    return RAD_OK;
}

int ref_regroup(const RadArgs* a, RadStream) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &y = a->t[1];
    const int64_t hv = q4g::pint(a->p, a->n_p, "head_v"), nh = q4g::pint(a->p, a->n_p, "n_head_v");
    const int64_t ng = q4g::pint(a->p, a->n_p, "n_group");
    if (hv <= 0 || nh <= 0 || ng <= 0 || nh % ng) return RAD_E_SHAPE;
    const int64_t per = nh / ng;
    for (int64_t m = 0; m < y.shape[0]; ++m)
        for (int64_t r = 0; r < per; ++r)
            for (int64_t k = 0; k < ng; ++k)
                std::memcpy(yrow(y, m) + (r * ng + k) * hv, xrow(x, m) + (k * per + r) * hv,
                            (size_t)hv * 2);
    return RAD_OK;
}

#define ROW(nm, opname, fn, shp)                                                                 \
    { .name = nm, .op = opname, .family = "ref", .computes = "the plain definition",             \
      .shape = "any", .dtypes = "bf16", .domain = RAD_DOMAIN_HOST, .priority = 0, .launch = fn,  \
      .opd_shape = shp }
const RadKernelInfo kStandard[] = {
    ROW("q4g_ref_gemm", "gemm_nt_ggml", ref_gemm, q4g::shape_gemm),
    ROW("q4g_ref_moe", "moe_gemm_ggml", ref_moe, q4g::shape_moe),
    ROW("q4g_ref_embed", "embed_lookup_ggml", ref_embed, q4g::shape_embed),
};
const RadKernelInfo kRegroup = ROW("q4g_ref_regroup", "q4g_ssm_regroup", ref_regroup, q4g::shape_regroup);
const RadPluginInfo kInfo = { RAD_PLUGIN_KERNEL, "q4g_ref", "0.1.1", "test-only reference rows", "host" };
const RadKernelSchemaSubset& subset() {
    static const RadKernelSchemaSubset s = rad_build_kernel_schema_subset(kStandard, 3);
    return s;
}
}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
#ifdef _WIN32
static_assert(BRL_PLUGIN_ABI_VERSION == 2u, "q4g requires Brilliance plugin SDK 2");
#endif
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_reference(void) { return 1; }
extern "C" int rad_kernel_count(void) { return 4; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i < 0 || i > 3 ? nullptr : i < 3 ? &kStandard[i] : &kRegroup;
}
extern "C" int rad_kernel_schema_count(void) { return subset().count + 1; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const int n = subset().count;
    return i < 0 || i > n ? nullptr : i < n ? subset().items[i] : &kQ4gRegroupSchema;
}
