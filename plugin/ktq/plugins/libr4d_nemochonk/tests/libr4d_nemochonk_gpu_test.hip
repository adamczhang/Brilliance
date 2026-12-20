// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LoadLibraryA, no one-GPU 2-rank loopback tests).
/* libr4d_nemochonk_gpu_test.hip -- RDNA 4 device parity and chain=0/1 tests for libr4d_nemochonk.so.
 *
 * Usage: libr4d_nemochonk_gpu_test /path/to/libr4d_nemochonk.so
 *
 * Tests CPU reference parity and chain=0 vs chain=1 bit-exactness across:
 *   1. gemm_nt_f32 (BF16 WMMA and Ozaki F32 WMMA, M=96, N=64, K=128)
 *   2. gdp_post_had_quant_i8g (group=256 and 128, head_v=64, chain=0/1)
 *   3. relu2_clamped_had_quant_i8g (group=256 and 128, limit=16.0, chain=0/1)
 *   4. relu2_clamped_quant_fp8 (group=32, ue8m0=1, limit=16.0, chain=0/1)
 *   5. wres_read_norm_had_quant_i8g (n=3072, streams=3, group=256, chain=0/1)
 *   6. wres_read2_norm_had_quant_i8g (n=3072, streams=3, group=256, chain=0/1)
 *   7. router_sigmoid_gemm_topk_scatter (M=3 direct FMA GEMV + M=16 Ozaki WMMA, chain=0/1)
 *   8. gdp_update (row-split k128, M=3, heads=4, head_v=64, householder=3, chain=0/1)
 */
#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <rad_plugin.h>
#include <rad_spechub.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
/* Brilliance: the Windows loader in place of dlfcn (as libr4d_museglimmer's Windows tests use). */
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define RTLD_NOW 0
#define RTLD_LOCAL 0
static void* dlopen(const char* p, int) { return (void*)LoadLibraryA(p); }
static void* dlsym(void* h, const char* s) { return (void*)GetProcAddress((HMODULE)h, s); }
static int dlclose(void* h) { return FreeLibrary((HMODULE)h) ? 0 : 1; }
static const char* dlerror(void) { return "LoadLibraryA failed"; }
#else
#include <dlfcn.h>
#endif
#include <numeric>
#include <thread>
#include <vector>

#define HIPCHECK(x) do { \
    hipError_t e_ = (x); \
    if (e_ != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

uint64_t g_rng = 0x517CC1B727220A95ull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}
float rndf(float lo, float hi) {
    return lo + (hi - lo) * ((float)(rnd() & 0xffffu) / 65535.0f);
}

float bf2f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
float sigmoidf_(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float siluf_(float x)    { return x / (1.0f + std::exp(-x)); }
float softplus20_(float x) {
    if (x > 20.0f) return x;
    return x > 0.0f ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
}

void fwht128(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

void ref_had_quant_i8g(const std::vector<float>& x, int M, int n, int group,
                       std::vector<int8_t>& q, std::vector<float>& s) {
    q.resize((size_t)M * n);
    s.resize((size_t)M * (n / group));
    std::vector<float> h(n);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < n; b += 128) {
            for (int j = 0; j < 128; ++j) h[b + j] = x[(size_t)m * n + b + j];
            fwht128(h.data() + b);
        }
        for (int g = 0; g < n / group; ++g) {
            float amax = 0.0f;
            for (int j = 0; j < group; ++j) amax = std::max(amax, std::fabs(h[g * group + j]));
            float sc = amax > 0.0f ? (amax / 127.0f) : 1.0f;
            s[(size_t)m * (n / group) + g] = sc;
            float inv = 1.0f / sc;
            for (int j = 0; j < group; ++j) {
                int v = (int)std::lrintf(h[g * group + j] * inv);
                q[(size_t)m * n + g * group + j] = (int8_t)std::clamp(v, -127, 127);
            }
        }
    }
}

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(n) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T) + 64));
        HIPCHECK(hipMemset(ptr, 0, std::max<size_t>(n, 1) * sizeof(T)));
    }
    explicit DevBuf(const std::vector<T>& h) : count(h.size()) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(h.size(), 1) * sizeof(T) + 64));
        if (!h.empty()) HIPCHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    ~DevBuf() { if (ptr) (void)hipFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void from_host(const std::vector<T>& h) {
        if (!h.empty()) HIPCHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> to_host() const {
        std::vector<T> out(count);
        if (count) HIPCHECK(hipMemcpy(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost));
        return out;
    }
};

RadTensor mk_t(void* data, uint32_t dt, std::initializer_list<int64_t> shp) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = (uint32_t)shp.size();
    int i = 0;
    for (int64_t s : shp) t.shape[i++] = s;
    int64_t acc = 1;
    for (int k = (int)t.rank - 1; k >= 0; --k) {
        t.stride[k] = acc;
        acc *= t.shape[k];
    }
    return t;
}
RadTensor mk_none() { return RadTensor{}; }

const RadKernelInfo* find_kernel(int n, const RadKernelInfo* (*ka)(int), const char* name) {
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = ka(i);
        if (k && k->name && std::strcmp(k->name, name) == 0) return k;
    }
    std::fprintf(stderr, "FAIL: kernel '%s' not found\n", name);
    ++g_fails;
    return nullptr;
}

/* 1. gemm_nt_f32 (BF16 WMMA and F32 Ozaki WMMA) */
void test_gemm_nt_f32(const RadKernelInfo* ki) {
    const int M = 96, N = 64, K = 128;
    std::vector<uint16_t> ha((size_t)M * K), hb_bf((size_t)N * K);
    std::vector<float> hb_f32((size_t)N * K);
    for (auto& x : ha) x = f2bf(rndf(-1.5f, 1.5f));
    for (size_t i = 0; i < hb_f32.size(); ++i) {
        float v = rndf(-1.5f, 1.5f);
        hb_f32[i] = v;
        hb_bf[i] = f2bf(v);
    }
    DevBuf<uint16_t> da(ha), db_bf(hb_bf);
    DevBuf<float> db_f32(hb_f32), dy((size_t)M * N);

    // BF16 weight path
    {
        RadTensor ts[] = { mk_t(da.ptr, RAD_BF16, {M, K}), mk_t(db_bf.ptr, RAD_BF16, {N, K}),
                           mk_t(dy.ptr, RAD_F32, {M, N}) };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                          RAD_STR("dtype", "bf16") };
        RadArgs args{ ts, 3, ps, 4, nullptr, 0 };
        check(ki->launch(&args, nullptr) == RAD_OK, "gemm_nt_f32 bf16 launch");
        HIPCHECK(hipDeviceSynchronize());
        auto got = dy.to_host();
        float max_d = 0.0f;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += bf2f(ha[(size_t)m * K + k]) * bf2f(hb_bf[(size_t)n * K + k]);
                max_d = std::max(max_d, std::fabs(got[(size_t)m * N + n] - acc));
            }
        check(max_d < 5e-3f, "gemm_nt_f32 bf16 parity");
        std::printf("  ok gemm_nt_f32 (bf16)                 max_diff=%.6f\n", max_d);
    }
    // F32 weight path (Ozaki 2-term BF16 WMMA)
    {
        RadTensor ts[] = { mk_t(da.ptr, RAD_BF16, {M, K}), mk_t(db_f32.ptr, RAD_F32, {N, K}),
                           mk_t(dy.ptr, RAD_F32, {M, N}) };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                          RAD_STR("dtype", "bf16"), RAD_STR("w_dtype", "f32") };
        RadArgs args{ ts, 3, ps, 5, nullptr, 0 };
        check(ki->launch(&args, nullptr) == RAD_OK, "gemm_nt_f32 f32 launch");
        HIPCHECK(hipDeviceSynchronize());
        auto got = dy.to_host();
        float max_d = 0.0f;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += (double)bf2f(ha[(size_t)m * K + k]) * (double)hb_f32[(size_t)n * K + k];
                max_d = std::max(max_d, std::fabs(got[(size_t)m * N + n] - (float)acc));
            }
        check(max_d < 5e-3f, "gemm_nt_f32 f32 Ozaki parity");
        std::printf("  ok gemm_nt_f32 (f32 Ozaki)            max_diff=%.6f\n", max_d);
    }
}

/* 2. gdp_post_had_quant_i8g (group=256, head_v=64, chain=0/1) */
void test_gdp_post_i8g(const RadKernelInfo* ki) {
    const int M = 4, n = 512, hv = 64, group = 256;
    const float eps = 1e-5f;
    std::vector<uint16_t> hz((size_t)M * n), hc((size_t)M * n);
    std::vector<float> hg(n);
    for (auto& x : hz) x = f2bf(rndf(-2.0f, 2.0f));
    for (auto& x : hc) x = f2bf(rndf(-2.0f, 2.0f));
    for (auto& x : hg) x = rndf(0.5f, 1.5f);

    std::vector<float> ref_x((size_t)M * n);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < n / hv; ++h) {
            float ss = 0.0f;
            float tmp[64];
            for (int j = 0; j < hv; ++j) {
                float v = siluf_(bf2f(hz[(size_t)m * n + h * hv + j])) * bf2f(hc[(size_t)m * n + h * hv + j]);
                tmp[j] = v;
                ss += v * v;
            }
            float inv = 1.0f / std::sqrt(ss / hv + eps);
            for (int j = 0; j < hv; ++j) {
                float nm = bf2f(f2bf(tmp[j] * inv));
                ref_x[(size_t)m * n + h * hv + j] = bf2f(f2bf(nm * hg[h * hv + j]));
            }
        }
    }
    std::vector<int8_t> rq; std::vector<float> rs;
    ref_had_quant_i8g(ref_x, M, n, group, rq, rs);

    DevBuf<uint16_t> dz(hz), dc(hc);
    DevBuf<float> dg(hg);
    DevBuf<int8_t> dq0((size_t)M * n), dq1((size_t)M * n);
    DevBuf<float> ds0((size_t)M * (n / group)), ds1((size_t)M * (n / group));

    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dz.ptr, RAD_BF16, {M, n}), mk_t(dc.ptr, RAD_BF16, {M, n}),
            mk_t(dg.ptr, RAD_F32, {n}),
            mk_t(ch ? dq1.ptr : dq0.ptr, RAD_I8, {M, n}),
            mk_t(ch ? ds1.ptr : ds0.ptr, RAD_F32, {M, n / group}),
            mk_none(),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("head_v", hv),
                          RAD_INT("group", group), RAD_F64("eps", eps),
                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
        RadArgs args{ ts, 6, ps, 7, nullptr, 0 };
        check(ki->launch(&args, nullptr) == RAD_OK, "gdp_post_i8g launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
    auto gs0 = ds0.to_host(), gs1 = ds1.to_host();
    check(gq0 == gq1 && gs0 == gs1, "gdp_post_i8g chain=0 == chain=1");
    int max_qdiff = 0;
    for (size_t i = 0; i < rq.size(); ++i) max_qdiff = std::max(max_qdiff, std::abs((int)gq0[i] - (int)rq[i]));
    check(max_qdiff <= 1, "gdp_post_i8g q8 parity <= 1");
    std::printf("  ok gdp_post_had_quant_i8g (g=256)     max_qdiff=%d chain_exact=%d\n",
                max_qdiff, (int)(gq0 == gq1 && gs0 == gs1));
}

/* 3. relu2_clamped_had_quant_i8g and relu2_clamped_quant_fp8 (chain=0/1) */
void test_relu2_fused(const RadKernelInfo* ki_i8, const RadKernelInfo* ki_fp8) {
    const int M = 4, n = 512, group = 256;
    const float limit = 16.0f;
    std::vector<uint16_t> hx((size_t)M * n);
    std::vector<float> ref_x((size_t)M * n);
    for (size_t i = 0; i < hx.size(); ++i) {
        float v = rndf(-3.0f, 5.0f);
        hx[i] = f2bf(v);
        float vf = bf2f(hx[i]);
        float t = limit * std::tanh(vf / limit);
        if (t < 0.0f) t = 0.0f;
        ref_x[i] = bf2f(f2bf(t * t));
    }
    std::vector<int8_t> rq; std::vector<float> rs;
    ref_had_quant_i8g(ref_x, M, n, group, rq, rs);

    DevBuf<uint16_t> dx(hx);
    DevBuf<int8_t> dq0((size_t)M * n), dq1((size_t)M * n);
    DevBuf<float> ds0((size_t)M * (n / group)), ds1((size_t)M * (n / group));
    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dx.ptr, RAD_BF16, {M, n}),
            mk_t(ch ? dq1.ptr : dq0.ptr, RAD_I8, {M, n}),
            mk_t(ch ? ds1.ptr : ds0.ptr, RAD_F32, {M, n / group}),
            mk_none(),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", group),
                          RAD_F64("limit", limit), RAD_INT("round", 0),
                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
        RadArgs args{ ts, 4, ps, 7, nullptr, 0 };
        check(ki_i8->launch(&args, nullptr) == RAD_OK, "relu2_i8g launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
    auto gs0 = ds0.to_host(), gs1 = ds1.to_host();
    check(gq0 == gq1 && gs0 == gs1, "relu2_i8g chain=0 == chain=1");
    int max_qd = 0;
    for (size_t i = 0; i < rq.size(); ++i) max_qd = std::max(max_qd, std::abs((int)gq0[i] - (int)rq[i]));
    check(max_qd <= 1, "relu2_i8g q8 parity <= 1");
    std::printf("  ok relu2_clamped_had_quant_i8g        max_qdiff=%d chain_exact=%d\n",
                max_qd, (int)(gq0 == gq1 && gs0 == gs1));

    // FP8 g=32 UE8M0 (+ live row cap test verifying rows >= live remain untouched)
    DevBuf<uint8_t> df0((size_t)M * n), df1((size_t)M * n);
    DevBuf<float> dfs0((size_t)M * (n / 32)), dfs1((size_t)M * (n / 32));
    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dx.ptr, RAD_BF16, {M, n}),
            mk_t(ch ? df1.ptr : df0.ptr, RAD_F8E4M3, {M, n}),
            mk_t(ch ? dfs1.ptr : dfs0.ptr, RAD_F32, {M, n / 32}),
            mk_none(),
            mk_none(),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", 32),
                          RAD_INT("ue8m0", 1), RAD_F64("limit", limit), RAD_INT("round", 0),
                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
        RadArgs args{ ts, 5, ps, 8, nullptr, 0 };
        check(ki_fp8->launch(&args, nullptr) == RAD_OK, "relu2_fp8 launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gf0 = df0.to_host(), gf1 = df1.to_host();
    auto gfs0 = dfs0.to_host(), gfs1 = dfs1.to_host();
    check(gf0 == gf1 && gfs0 == gfs1, "relu2_fp8 chain=0 == chain=1");

    // Live row cap = 2 (1-element active_rows slice matching stock v2.11.0 schema)
    std::vector<uint8_t> sentinel((size_t)M * n, 0x5Au);
    DevBuf<uint8_t> dfl(sentinel);
    DevBuf<float> dfsl((size_t)M * (n / 32));
    std::vector<int32_t> hlive = { 0, 1, 2, 2 };
    DevBuf<int32_t> dlive(hlive);
    {
        RadTensor ts[] = {
            mk_t(dx.ptr, RAD_BF16, {M, n}),
            mk_t(dfl.ptr, RAD_F8E4M3, {M, n}),
            mk_t(dfsl.ptr, RAD_F32, {M, n / 32}),
            mk_none(),
            mk_t(dlive.ptr + 3, RAD_I32, {1}),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_F64("limit", limit),
                          RAD_INT("round", 0), RAD_INT("group", 32), RAD_INT("ue8m0", 1),
                          RAD_STR("dtype", "bf16"), RAD_INT("chain", 1) };
        RadArgs args{ ts, 5, ps, 8, nullptr, 0 };
        check(ki_fp8->launch(&args, nullptr) == RAD_OK, "relu2_fp8 live launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gfl = dfl.to_host();
    bool live_ok = true;
    for (int i = 0; i < 2 * n; ++i) if (gfl[(size_t)i] != gf0[(size_t)i]) live_ok = false;
    for (int i = 2 * n; i < M * n; ++i) if (gfl[(size_t)i] != 0x5Au) live_ok = false;
    check(live_ok, "relu2_fp8 live row cap preserves tail rows");
    std::printf("  ok relu2_clamped_quant_fp8 (g=32)     chain_exact=%d live_cap_ok=%d\n",
                (int)(gf0 == gf1 && gfs0 == gfs1), (int)live_ok);
}

/* 4. wres_read_norm_had_quant_i8g & wres_read2_norm_had_quant_i8g (n=3072, streams=3, chain=0/1) */
void test_wres_fused(const RadKernelInfo* ki1, const RadKernelInfo* ki2) {
    const int M = 3, n = 3072, S = 3, group = 256;
    const float eps = 1e-5f;
    std::vector<uint16_t> hS((size_t)M * S * n);
    std::vector<float> r1(S), r2(S), w1(n), w2(n);
    for (auto& x : hS) x = f2bf(rndf(-1.0f, 1.0f));
    for (int k = 0; k < S; ++k) { r1[k] = rndf(-1.0f, 1.0f); r2[k] = rndf(-1.0f, 1.0f); }
    for (int j = 0; j < n; ++j) { w1[j] = rndf(0.5f, 1.5f); w2[j] = rndf(0.5f, 1.5f); }

    auto cpu_wres = [&](const std::vector<float>& r, const std::vector<float>& g,
                        std::vector<int8_t>& rq, std::vector<float>& rs) {
        std::vector<float> out((size_t)M * n);
        float rw[8];
        for (int k = 0; k < S; ++k) rw[k] = sigmoidf_(r[k]);
        for (int m = 0; m < M; ++m) {
            float ss = 0.0f;
            for (int j = 0; j < n; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < S; ++k) acc += rw[k] * bf2f(hS[((size_t)m * S + k) * n + j]);
                acc = bf2f(f2bf(acc));
                out[(size_t)m * n + j] = acc;
                ss += acc * acc;
            }
            float inv = 1.0f / std::sqrt(ss / n + eps);
            for (int j = 0; j < n; ++j) out[(size_t)m * n + j] = out[(size_t)m * n + j] * inv * g[j];
        }
        ref_had_quant_i8g(out, M, n, group, rq, rs);
    };
    std::vector<int8_t> rq1, rq2; std::vector<float> rs1, rs2;
    cpu_wres(r1, w1, rq1, rs1);
    cpu_wres(r2, w2, rq2, rs2);

    DevBuf<uint16_t> dS(hS);
    DevBuf<float> dr1(r1), dr2(r2), dw1(w1), dw2(w2);
    DevBuf<int8_t> dq0((size_t)M * n), dq1((size_t)M * n), dq2a((size_t)M * n), dq2b((size_t)M * n);
    DevBuf<float> ds0((size_t)M * (n / group)), ds1((size_t)M * (n / group)),
                  ds2a((size_t)M * (n / group)), ds2b((size_t)M * (n / group));

    // Single read
    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dS.ptr, RAD_BF16, {M, S * n}), mk_t(dr1.ptr, RAD_F32, {S}),
            mk_t(dw1.ptr, RAD_F32, {n}),
            mk_t(ch ? dq1.ptr : dq0.ptr, RAD_I8, {M, n}),
            mk_t(ch ? ds1.ptr : ds0.ptr, RAD_F32, {M, n / group}), mk_none(),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", S),
                          RAD_INT("group", group), RAD_F64("eps", eps),
                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
        RadArgs args{ ts, 6, ps, 7, nullptr, 0 };
        check(ki1->launch(&args, nullptr) == RAD_OK, "wres_read_i8g launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
    auto gs0 = ds0.to_host(), gs1 = ds1.to_host();
    check(gq0 == gq1 && gs0 == gs1, "wres_read_i8g chain=0 == chain=1");
    int md1 = 0;
    for (size_t i = 0; i < rq1.size(); ++i) md1 = std::max(md1, std::abs((int)gq0[i] - (int)rq1[i]));
    check(md1 <= 1, "wres_read_i8g parity <= 1");

    // Dual read2 (chain=1) must match both single reads bit-exactly!
    {
        RadTensor ts[] = {
            mk_t(dS.ptr, RAD_BF16, {M, S * n}),
            mk_t(dr1.ptr, RAD_F32, {S}), mk_t(dw1.ptr, RAD_F32, {n}),
            mk_t(dr2.ptr, RAD_F32, {S}), mk_t(dw2.ptr, RAD_F32, {n}),
            mk_t(dq2a.ptr, RAD_I8, {M, n}), mk_t(ds2a.ptr, RAD_F32, {M, n / group}), mk_none(),
            mk_t(dq2b.ptr, RAD_I8, {M, n}), mk_t(ds2b.ptr, RAD_F32, {M, n / group}), mk_none(),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", S),
                          RAD_INT("group", group), RAD_F64("eps", eps),
                          RAD_STR("dtype", "bf16"), RAD_INT("chain", 1) };
        RadArgs args{ ts, 11, ps, 7, nullptr, 0 };
        check(ki2->launch(&args, nullptr) == RAD_OK, "wres_read2_i8g launch");
        HIPCHECK(hipDeviceSynchronize());
    }
    auto g2a = dq2a.to_host(), g2b = dq2b.to_host();
    int md2 = 0;
    for (size_t i = 0; i < rq2.size(); ++i) md2 = std::max(md2, std::abs((int)g2b[i] - (int)rq2[i]));
    check(g2a == gq0 && md2 <= 1, "wres_read2_i8g matches read1 bit-exact and read2 parity <= 1");
    std::printf("  ok wres_read & wres_read2 (n=3072)    md1=%d md2=%d read2_eq_read1=%d\n",
                md1, md2, (int)(g2a == gq0));
}

/* 5. router_sigmoid_gemm_topk_scatter (F32 & BF16 direct GEMV M=3/4/5 + WMMA M=16, chain=0/1) */
void test_router_fused(const RadKernelInfo* ki) {
    for (int w_bf16 : {0, 1}) {
        for (int M : {3, 4, 5, 16}) {
            const int K = w_bf16 ? 3072 : 256;
            const int E = w_bf16 ? 512 : 64;
            const int top_k = w_bf16 ? 10 : 4;
            const float route_scale = 3.16f;
            std::vector<uint16_t> hx((size_t)M * K);
            std::vector<float> hwr_f32((size_t)E * K), hbias(E);
            std::vector<uint16_t> hwr_bf16((size_t)E * K);
            for (auto& v : hx) v = f2bf(rndf(-1.0f, 1.0f));
            for (size_t i = 0; i < hwr_f32.size(); ++i) {
                float rv = rndf(-0.25f, 0.25f);
                hwr_bf16[i] = f2bf(rv);
                hwr_f32[i] = w_bf16 ? bf2f(hwr_bf16[i]) : rv;
            }
            for (auto& v : hbias) v = rndf(-0.2f, 0.2f);

            std::vector<int32_t> ref_ids((size_t)M * top_k);
            std::vector<float> ref_ew((size_t)M * top_k);
            for (int m = 0; m < M; ++m) {
                std::vector<std::pair<float, int>> sc(E);
                std::vector<float> sig(E);
                for (int e = 0; e < E; ++e) {
                    double dot = 0.0;
                    for (int k = 0; k < K; ++k)
                        dot += (double)bf2f(hx[(size_t)m * K + k]) * (double)hwr_f32[(size_t)e * K + k];
                    float sg = sigmoidf_((float)dot);
                    sig[e] = sg;
                    sc[e] = { sg + hbias[e], e };
                }
                std::sort(sc.begin(), sc.end(), [](auto a, auto b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
                float wsum = 0.0f;
                for (int j = 0; j < top_k; ++j) wsum += sig[sc[j].second];
                for (int j = 0; j < top_k; ++j) {
                    ref_ids[(size_t)m * top_k + j] = sc[j].second;
                    ref_ew[(size_t)m * top_k + j] = (sig[sc[j].second] / wsum) * route_scale;
                }
            }

            DevBuf<uint16_t> dx(hx), dwr_bf16(hwr_bf16);
            DevBuf<float> dwr_f32(hwr_f32), dbias(hbias);
            DevBuf<float> dlg0((size_t)M * E), dlg1((size_t)M * E);
            DevBuf<int32_t> did0((size_t)M * top_k), did1((size_t)M * top_k);
            DevBuf<float> dew0((size_t)M * top_k), dew1((size_t)M * top_k);
            DevBuf<int32_t> dsort0((size_t)M * top_k), dsort1((size_t)M * top_k);
            DevBuf<int32_t> doff0(E + 1), doff1(E + 1), dcnt0(E), dcnt1(E);

            void* ws = nullptr;
            RadParam init_ps[] = { RAD_INT("M", M), RAD_INT("K", K), RAD_INT("n_expert", E),
                                   RAD_INT("n_local", E), RAD_INT("top_k", top_k), RAD_INT("norm", 1),
                                   RAD_INT("expert_base", 0), RAD_F64("route_scale", route_scale),
                                   RAD_STR("dtype", "bf16") };
            if (ki->init) check(ki->init(init_ps, 9, 0, 1, &ws) == RAD_OK, "router init");

            for (int ch = 0; ch < 2; ++ch) {
                RadTensor ts[] = {
                    mk_t(dx.ptr, RAD_BF16, {M, K}),
                    w_bf16 ? mk_t(dwr_bf16.ptr, RAD_BF16, {E, K})
                           : mk_t(dwr_f32.ptr, RAD_F32, {E, K}),
                    mk_t(dbias.ptr, RAD_F32, {E}),
                    mk_t(ch ? dlg1.ptr : dlg0.ptr, RAD_F32, {M, E}),
                    mk_t(ch ? did1.ptr : did0.ptr, RAD_I32, {M, top_k}),
                    mk_t(ch ? dew1.ptr : dew0.ptr, RAD_F32, {M, top_k}),
                    mk_t(ch ? dsort1.ptr : dsort0.ptr, RAD_I32, {M * top_k}),
                    mk_t(ch ? doff1.ptr : doff0.ptr, RAD_I32, {E + 1}),
                    mk_t(ch ? dcnt1.ptr : dcnt0.ptr, RAD_I32, {E}),
                };
                RadParam ps[] = { RAD_INT("M", M), RAD_INT("K", K), RAD_INT("n_expert", E),
                                  RAD_INT("n_local", E), RAD_INT("top_k", top_k), RAD_INT("norm", 1),
                                  RAD_INT("expert_base", 0), RAD_F64("route_scale", route_scale),
                                  RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                RadArgs args{};
                args.t = ts; args.n_t = 9;
                args.p = ps; args.n_p = 10;
                args.instance = ws;
                check(ki->launch(&args, nullptr) == RAD_OK, "router launch");
            }
            HIPCHECK(hipDeviceSynchronize());
            if (ki->fini && ws) ki->fini(ws);

            auto gid0 = did0.to_host(), gid1 = did1.to_host();
            auto gew0 = dew0.to_host(), gew1 = dew1.to_host();
            auto gcnt0 = dcnt0.to_host(), gcnt1 = dcnt1.to_host();
            check(gid0 == gid1 && gew0 == gew1 && gcnt0 == gcnt1, "router chain=0 == chain=1");
            check(gid0 == ref_ids, "router top-k ids exact match");
            float max_ew = 0.0f;
            for (size_t i = 0; i < ref_ew.size(); ++i)
                max_ew = std::max(max_ew, std::fabs(gew0[i] - ref_ew[i]));
            check(max_ew < 2e-3f, "router weights parity");
            std::printf("  ok router_sigmoid (%s M=%2d E=%3d)    ids_exact=%d max_ew=%.6f chain_exact=%d\n",
                        w_bf16 ? "bf16" : " f32", M, E, (int)(gid0 == ref_ids), max_ew,
                        (int)(gid0 == gid1 && gew0 == gew1));
        }
    }
}

/* 6. gdp_update row-split (M=3, heads=4, head_k=128, head_v=64, householder=3, chain=0/1) */
void test_gdp_update_rsplit(const RadKernelInfo* ki) {
    const int M = 3, H = 4, K = 128, V = 64, N = 3;
    const float scale = 1.0f / std::sqrt((float)K), eps = 1e-6f;
    std::vector<uint16_t> hq((size_t)M * H * K), hk((size_t)M * H * N * K), hv((size_t)M * H * N * V);
    std::vector<uint16_t> ha((size_t)M * H), hb((size_t)M * H * N);
    std::vector<float> halog(H), hdtb(H), hstate((size_t)2 * H * V * K);
    for (auto& x : hq) x = f2bf(rndf(-1.0f, 1.0f));
    for (auto& x : hk) x = f2bf(rndf(-1.0f, 1.0f));
    for (auto& x : hv) x = f2bf(rndf(-1.0f, 1.0f));
    for (auto& x : ha) x = f2bf(rndf(-1.0f, 1.0f));
    for (auto& x : hb) x = f2bf(rndf(-1.0f, 1.0f));
    for (auto& x : halog) x = rndf(-2.0f, 0.0f);
    for (auto& x : hdtb) x = rndf(-1.0f, 1.0f);
    for (auto& x : hstate) x = rndf(-0.2f, 0.2f);
    std::vector<int32_t> hsidx = { 0, 1 };
    std::vector<int32_t> hcu = { 0, M };
    std::vector<int32_t> hinit = { 1 };

    // CPU reference
    std::vector<float> ref_st = hstate;
    std::vector<uint16_t> ref_o((size_t)M * H * V);
    for (int h = 0; h < H; ++h) {
        std::vector<float> S(V * K);
        for (int i = 0; i < V * K; ++i) S[i] = ref_st[(size_t)h * V * K + i];
        for (int t = 0; t < M; ++t) {
            float decay = std::exp(-std::exp(halog[h]) * softplus20_(bf2f(ha[(size_t)t * H + h]) + hdtb[h]));
            for (int i = 0; i < V * K; ++i) S[i] *= decay;
            for (int j = 0; j < N; ++j) {
                float kn[128], nrm = 0.0f;
                for (int d = 0; d < K; ++d) {
                    kn[d] = bf2f(hk[((size_t)t * H * N + h * N + j) * K + d]);
                    nrm += kn[d] * kn[d];
                }
                float inv = 1.0f / std::sqrt(nrm + eps);
                for (int d = 0; d < K; ++d) kn[d] *= inv;
                float beta = sigmoidf_(bf2f(hb[(size_t)t * H * N + h * N + j]));
                for (int e = 0; e < V; ++e) {
                    float proj = 0.0f;
                    for (int d = 0; d < K; ++d) proj += S[e * K + d] * kn[d];
                    float delta = beta * (bf2f(hv[((size_t)t * H * N + h * N + j) * V + e]) - proj);
                    for (int d = 0; d < K; ++d) S[e * K + d] += delta * kn[d];
                }
            }
            float qn[128], qnrm = 0.0f;
            for (int d = 0; d < K; ++d) {
                qn[d] = bf2f(hq[((size_t)t * H + h) * K + d]);
                qnrm += qn[d] * qn[d];
            }
            float qinv = scale / std::sqrt(qnrm + eps);
            for (int d = 0; d < K; ++d) qn[d] *= qinv;
            for (int e = 0; e < V; ++e) {
                float acc = 0.0f;
                for (int d = 0; d < K; ++d) acc += S[e * K + d] * qn[d];
                ref_o[((size_t)t * H + h) * V + e] = f2bf(acc);
            }
        }
        for (int i = 0; i < V * K; ++i) ref_st[(size_t)h * V * K + i] = S[i];
    }

    DevBuf<uint16_t> dq(hq), dk(hk), dv(hv), da(ha), db(hb), do0((size_t)M * H * V), do1((size_t)M * H * V);
    DevBuf<float> dalog(halog), ddtb(hdtb), dst0(hstate), dst1(hstate);
    DevBuf<int32_t> dsidx(hsidx), dcu(hcu), dinit(hinit);

    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dq.ptr, RAD_BF16, {M, H * K}), mk_t(dk.ptr, RAD_BF16, {M, H * N * K}),
            mk_t(dv.ptr, RAD_BF16, {M, H * N * V}), mk_t(da.ptr, RAD_BF16, {M, H}),
            mk_t(db.ptr, RAD_BF16, {M, H * N}), mk_t(dalog.ptr, RAD_F32, {H}),
            mk_t(ddtb.ptr, RAD_F32, {H}),
            mk_t(ch ? dst1.ptr : dst0.ptr, RAD_F32, {2, H, V, K}),
            mk_t(dsidx.ptr, RAD_I32, {1, 2}), mk_t(dcu.ptr, RAD_I32, {2}),
            mk_none(), mk_t(dinit.ptr, RAD_I32, {1}),
            mk_t(ch ? do1.ptr : do0.ptr, RAD_BF16, {M, H * V}),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("head_k", K), RAD_INT("head_v", V),
            RAD_INT("householder", N), RAD_F64("scale", scale), RAD_F64("l2_eps", eps),
            RAD_STR("mode", "prefill"), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
        };
        RadArgs args{};
        args.t = ts; args.n_t = 13;
        args.p = ps; args.n_p = 10;
        check(ki->launch(&args, nullptr) == RAD_OK, "gdp_update_rsplit launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto go0 = do0.to_host(), go1 = do1.to_host();
    auto gst0 = dst0.to_host(), gst1 = dst1.to_host();
    check(go0 == go1 && gst0 == gst1, "gdp_update_rsplit chain=0 == chain=1");
    float max_od = 0.0f, max_sd = 0.0f;
    for (size_t i = 0; i < ref_o.size(); ++i) max_od = std::max(max_od, std::fabs(bf2f(go0[i]) - bf2f(ref_o[i])));
    for (size_t i = 0; i < (size_t)H * V * K; ++i)
        max_sd = std::max(max_sd, std::fabs(gst0[i] - ref_st[i]));
    check(max_od < 1e-2f && max_sd < 1e-4f, "gdp_update_rsplit output & state parity");
    std::printf("  ok gdp_update_rsplit (M=3 H=4 N=3)    max_od=%.6f max_sd=%.6f chain_exact=%d\n",
                max_od, max_sd, (int)(go0 == go1 && gst0 == gst1));

    /* Verify fused anchor mode (1-launch replay + L2 barrier + update) vs 2-launch unfused. */
    void* inst = nullptr;
    if (ki->init) check(ki->init(nullptr, 0, 0, 1, &inst) == RAD_OK && inst != nullptr, "gdp_update init");
    const int n_slots = 4;
    std::vector<float> hst_a((size_t)n_slots * H * V * K);
    for (auto& x : hst_a) x = rndf(-0.15f, 0.15f);
    /* Populate valid factor records in slot 3 (fac) for 2 accepted steps. */
    const int R = 1 + N * (K + V + 1);
    for (int h = 0; h < H; ++h) {
        float* fb = hst_a.data() + (size_t)3 * H * V * K + (size_t)h * V * K;
        for (int i = 0; i < 2; ++i) {
            float* rb = fb + (size_t)i * R;
            rb[0] = rndf(-0.3f, -0.02f);
            for (int j = 0; j < N; ++j) {
                float* kb = rb + 1 + j * (K + V + 1);
                float ss = 0.0f;
                for (int d = 0; d < K; ++d) { kb[d] = rndf(-1.0f, 1.0f); ss += kb[d] * kb[d]; }
                float inv = 1.0f / std::sqrt(ss + eps);
                for (int d = 0; d < K; ++d) kb[d] *= inv;
                for (int e = 0; e < V; ++e) kb[K + e] = rndf(-0.5f, 0.5f);
                kb[K + V] = rndf(0.1f, 0.9f);
            }
        }
    }
    std::vector<int32_t> hsidx_a = { 0, 1, 2, 3 };
    std::vector<int32_t> hacc_a = { 2 };
    DevBuf<int32_t> dsidx_a(hsidx_a), dacc_a(hacc_a);
    DevBuf<float> dst_ref(hst_a), dst_f0(hst_a), dst_f1(hst_a);
    DevBuf<uint16_t> do_ref((size_t)M * H * V), do_f0((size_t)M * H * V), do_f1((size_t)M * H * V);
    for (int pass = 0; pass < 3; ++pass) {
        /* pass 0: unfused (instance=nullptr), pass 1: fused chain=0, pass 2: fused chain=1 */
        float* dst_p = (pass == 0) ? dst_ref.ptr : (pass == 1 ? dst_f0.ptr : dst_f1.ptr);
        uint16_t* do_p = (pass == 0) ? do_ref.ptr : (pass == 1 ? do_f0.ptr : do_f1.ptr);
        RadTensor ts[] = {
            mk_t(dq.ptr, RAD_BF16, {M, H * K}), mk_t(dk.ptr, RAD_BF16, {M, H * N * K}),
            mk_t(dv.ptr, RAD_BF16, {M, H * N * V}), mk_t(da.ptr, RAD_BF16, {M, H}),
            mk_t(db.ptr, RAD_BF16, {M, H * N}), mk_t(dalog.ptr, RAD_F32, {H}),
            mk_t(ddtb.ptr, RAD_F32, {H}),
            mk_t(dst_p, RAD_F32, {n_slots, H, V, K}),
            mk_t(dsidx_a.ptr, RAD_I32, {1, 4}), mk_t(dcu.ptr, RAD_I32, {2}),
            mk_t(dacc_a.ptr, RAD_I32, {1}), mk_t(dinit.ptr, RAD_I32, {1}),
            mk_t(do_p, RAD_BF16, {M, H * V}),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("head_k", K), RAD_INT("head_v", V),
            RAD_INT("householder", N), RAD_F64("scale", scale), RAD_F64("l2_eps", eps),
            RAD_STR("mode", "verify"), RAD_STR("state_form", "anchor"),
            RAD_STR("dtype", "bf16"), RAD_INT("chain", pass == 2 ? 1 : 0),
        };
        RadArgs args{};
        args.t = ts; args.n_t = 13;
        args.p = ps; args.n_p = 11;
        args.instance = (pass == 0) ? nullptr : inst;
        check(ki->launch(&args, nullptr) == RAD_OK, "gdp_update_rsplit anchor launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto oa_ref = do_ref.to_host(), oa_f0 = do_f0.to_host(), oa_f1 = do_f1.to_host();
    auto sa_ref = dst_ref.to_host(), sa_f0 = dst_f0.to_host(), sa_f1 = dst_f1.to_host();
    check(oa_f0 == oa_ref && oa_f0 == oa_f1, "gdp_update_rsplit anchor fused output exact");
    check(sa_f0 == sa_ref && sa_f0 == sa_f1, "gdp_update_rsplit anchor fused state exact");
    std::printf("  ok gdp_update_rsplit anchor fused     o_exact=%d s_exact=%d chain_exact=%d\n",
                (int)(oa_f0 == oa_ref), (int)(sa_f0 == sa_ref),
                (int)(oa_f0 == oa_f1 && sa_f0 == sa_f1));

    /* Verify multi-seq (c=2, M=8 = 2 seqs x 4 verify tokens) fused anchor mode (kGvs=8). */
    {
        const int M2 = 8, S2 = 2, n_sl2 = 8;
        std::vector<uint16_t> hq2((size_t)M2 * H * K), hk2((size_t)M2 * H * N * K),
                              hv2((size_t)M2 * H * N * V), ha2((size_t)M2 * H), hb2((size_t)M2 * H * N);
        for (auto& x : hq2) x = f2bf(rndf(-1.0f, 1.0f));
        for (auto& x : hk2) x = f2bf(rndf(-1.0f, 1.0f));
        for (auto& x : hv2) x = f2bf(rndf(-1.0f, 1.0f));
        for (auto& x : ha2) x = f2bf(rndf(-1.5f, 1.5f));
        for (auto& x : hb2) x = f2bf(rndf(-1.5f, 1.5f));
        std::vector<float> hst2((size_t)n_sl2 * H * V * K);
        for (auto& x : hst2) x = rndf(-0.15f, 0.15f);
        for (int sq = 0; sq < S2; ++sq) {
            const int fslot = sq * 4 + 3;
            for (int h = 0; h < H; ++h) {
                float* fb = hst2.data() + (size_t)fslot * H * V * K + (size_t)h * V * K;
                for (int i = 0; i < 2; ++i) {
                    float* rb = fb + (size_t)i * R;
                    rb[0] = rndf(-0.3f, -0.02f);
                    for (int j = 0; j < N; ++j) {
                        float* kb = rb + 1 + j * (K + V + 1);
                        float ss = 0.0f;
                        for (int d = 0; d < K; ++d) { kb[d] = rndf(-1.0f, 1.0f); ss += kb[d] * kb[d]; }
                        float inv = 1.0f / std::sqrt(ss + eps);
                        for (int d = 0; d < K; ++d) kb[d] *= inv;
                        for (int e = 0; e < V; ++e) kb[K + e] = rndf(-0.5f, 0.5f);
                        kb[K + V] = rndf(0.1f, 0.9f);
                    }
                }
            }
        }
        std::vector<int32_t> hsidx2 = { 0, 1, 2, 3, 4, 5, 6, 7 };
        std::vector<int32_t> hcu2   = { 0, 4, 8 };
        std::vector<int32_t> hacc2  = { 2, 1 };
        std::vector<int32_t> hini2  = { 1, 1 };
        DevBuf<uint16_t> dq2(hq2), dk2(hk2), dv2(hv2), da2(ha2), db2(hb2);
        DevBuf<int32_t> dsidx2(hsidx2), dcu2(hcu2), dacc2(hacc2), dini2(hini2);
        DevBuf<float> dst2_ref(hst2), dst2_f0(hst2), dst2_f1(hst2);
        DevBuf<uint16_t> do2_ref((size_t)M2 * H * V), do2_f0((size_t)M2 * H * V), do2_f1((size_t)M2 * H * V);
        for (int pass = 0; pass < 3; ++pass) {
            float* dst_p = (pass == 0) ? dst2_ref.ptr : (pass == 1 ? dst2_f0.ptr : dst2_f1.ptr);
            uint16_t* do_p = (pass == 0) ? do2_ref.ptr : (pass == 1 ? do2_f0.ptr : do2_f1.ptr);
            RadTensor ts[] = {
                mk_t(dq2.ptr, RAD_BF16, {M2, H * K}), mk_t(dk2.ptr, RAD_BF16, {M2, H * N * K}),
                mk_t(dv2.ptr, RAD_BF16, {M2, H * N * V}), mk_t(da2.ptr, RAD_BF16, {M2, H}),
                mk_t(db2.ptr, RAD_BF16, {M2, H * N}), mk_t(dalog.ptr, RAD_F32, {H}),
                mk_t(ddtb.ptr, RAD_F32, {H}),
                mk_t(dst_p, RAD_F32, {n_sl2, H, V, K}),
                mk_t(dsidx2.ptr, RAD_I32, {S2, 4}), mk_t(dcu2.ptr, RAD_I32, {S2 + 1}),
                mk_t(dacc2.ptr, RAD_I32, {S2}), mk_t(dini2.ptr, RAD_I32, {S2}),
                mk_t(do_p, RAD_BF16, {M2, H * V}),
            };
            RadParam ps[] = {
                RAD_INT("M", M2), RAD_INT("heads", H), RAD_INT("head_k", K), RAD_INT("head_v", V),
                RAD_INT("householder", N), RAD_F64("scale", scale), RAD_F64("l2_eps", eps),
                RAD_STR("mode", "verify"), RAD_STR("state_form", "anchor"),
                RAD_STR("dtype", "bf16"), RAD_INT("chain", pass == 2 ? 1 : 0),
            };
            RadArgs args{};
            args.t = ts; args.n_t = 13;
            args.p = ps; args.n_p = 11;
            args.instance = (pass == 0) ? nullptr : inst;
            check(ki->launch(&args, nullptr) == RAD_OK, "gdp_update_rsplit c=2 anchor launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto o2_ref = do2_ref.to_host(), o2_f0 = do2_f0.to_host(), o2_f1 = do2_f1.to_host();
        auto s2_ref = dst2_ref.to_host(), s2_f0 = dst2_f0.to_host(), s2_f1 = dst2_f1.to_host();
        check(o2_f0 == o2_ref && o2_f0 == o2_f1, "gdp_update_rsplit c=2 anchor fused output exact");
        check(s2_f0 == s2_ref && s2_f0 == s2_f1, "gdp_update_rsplit c=2 anchor fused state exact");
        std::printf("  ok gdp_update_rsplit c=2 anchor fused o_exact=%d s_exact=%d chain_exact=%d\n",
                    (int)(o2_f0 == o2_ref), (int)(s2_f0 == s2_ref),
                    (int)(o2_f0 == o2_f1 && s2_f0 == s2_f1));
    }
    if (ki->fini && inst) ki->fini(inst);
}

/* 7. layernorm_bf16 (n=128 1-wave fast path + n=256 general path, chain=0/1) */
void test_layernorm_bf16(const RadKernelInfo* ki) {
    for (int n : {128, 256}) {
        const int M = 4;
        const float eps = 1e-6f;
        std::vector<uint16_t> hx((size_t)M * n);
        std::vector<float> hw(n), hb(n);
        for (auto& v : hx) v = f2bf(rndf(-2.0f, 2.0f));
        for (auto& v : hw) v = rndf(0.5f, 1.5f);
        for (auto& v : hb) v = rndf(-0.5f, 0.5f);

        std::vector<uint16_t> ref_y((size_t)M * n);
        for (int m = 0; m < M; ++m) {
            float s = 0.0f;
            for (int j = 0; j < n; ++j) s += bf2f(hx[(size_t)m * n + j]);
            float mean = s / (float)n;
            float var = 0.0f;
            for (int j = 0; j < n; ++j) {
                float d = bf2f(hx[(size_t)m * n + j]) - mean;
                var += d * d;
            }
            float inv = 1.0f / std::sqrt(var / (float)n + eps);
            for (int j = 0; j < n; ++j)
                ref_y[(size_t)m * n + j] = f2bf((bf2f(hx[(size_t)m * n + j]) - mean) * inv * hw[j] + hb[j]);
        }

        DevBuf<uint16_t> dx(hx), dy0((size_t)M * n), dy1((size_t)M * n);
        DevBuf<float> dw(hw), db(hb);
        for (int ch = 0; ch < 2; ++ch) {
            RadTensor ts[] = {
                mk_t(dx.ptr, RAD_BF16, {M, n}), mk_t(dw.ptr, RAD_F32, {n}),
                mk_t(db.ptr, RAD_F32, {n}), mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {M, n}),
            };
            RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_F64("eps", eps),
                              RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
            RadArgs args{ ts, 4, ps, 5, nullptr, 0 };
            check(ki->launch(&args, nullptr) == RAD_OK, "layernorm_bf16 launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
        check(gy0 == gy1, "layernorm_bf16 chain=0 == chain=1");
        float md = 0.0f;
        for (size_t i = 0; i < ref_y.size(); ++i) md = std::max(md, std::fabs(bf2f(gy0[i]) - bf2f(ref_y[i])));
        check(md < 2e-2f, "layernorm_bf16 parity");
        std::printf("  ok layernorm_bf16 (n=%3d)             max_diff=%.6f chain_exact=%d\n",
                    n, md, (int)(gy0 == gy1));
    }
}

/* 8. draft_ids_remap (M=4, R=8, N=64, chain=0/1) */
void test_draft_ids_remap(const RadKernelInfo* ki) {
    const int M = 4, R = 8, N = 64;
    std::vector<int32_t> tab(N), hidx((size_t)M * R);
    std::vector<float> hval((size_t)M * R);
    for (int i = 0; i < N; ++i) tab[i] = 1000 + i * 17;
    for (int i = 0; i < M * R; ++i) {
        hidx[i] = (i * 11) % N;
        hval[i] = rndf(-5.0f, 5.0f);
    }
    DevBuf<int32_t> dtab(tab), di0(hidx), di1(hidx);
    DevBuf<float> dval(hval), dp0((size_t)M * R * 2), dp1((size_t)M * R * 2);
    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dtab.ptr, RAD_I32, {N}),
            mk_t(ch ? di1.ptr : di0.ptr, RAD_I32, {M, R}),
            mk_t(dval.ptr, RAD_F32, {M, R}),
            mk_t(ch ? dp1.ptr : dp0.ptr, RAD_F32, {M, R, 2}),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("R", R), RAD_INT("N", N), RAD_INT("chain", ch) };
        RadArgs args{ ts, 4, ps, 4, nullptr, 0 };
        check(ki->launch(&args, nullptr) == RAD_OK, "draft_ids_remap launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gi0 = di0.to_host(), gi1 = di1.to_host();
    auto gp0 = dp0.to_host(), gp1 = dp1.to_host();
    bool ok = (gi0 == gi1 && gp0 == gp1);
    for (int i = 0; i < M * R; ++i) {
        int exp_g = tab[hidx[i]];
        int got_p = 0;
        std::memcpy(&got_p, &gp0[2 * i + 1], 4);
        if (gi0[i] != exp_g || gp0[2 * i] != hval[i] || got_p != exp_g) ok = false;
    }
    check(ok, "draft_ids_remap parity & chain=0 == chain=1");
    std::printf("  ok draft_ids_remap (M=4 R=8)          exact=%d\n", (int)ok);
}

/* 9. sdsa_dense_slots (2 sequences, mixed positions, chain=0/1) */
void test_sdsa_dense_slots(const RadKernelInfo* ki) {
    const int M = 5, seqs = 2, nb = 8, bs = 16, topk = 128;
    std::vector<int32_t> hbt((size_t)seqs * nb);
    for (int s = 0; s < seqs; ++s)
        for (int b = 0; b < nb; ++b)
            hbt[(size_t)s * nb + b] = 10 + s * 20 + b * 2;
    std::vector<int32_t> hcu = { 0, 3, 5 };
    std::vector<int32_t> hpos = { 0, 17, 63, 15, 119 };

    DevBuf<int32_t> dbt(hbt), dpos(hpos), dcu(hcu);
    DevBuf<int32_t> dsl0((size_t)M * topk), dsl1((size_t)M * topk);
    DevBuf<int32_t> dln0(M), dln1(M);
    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dbt.ptr, RAD_I32, {seqs, nb}),
            mk_t(dpos.ptr, RAD_I32, {M}),
            mk_t(dcu.ptr, RAD_I32, {seqs + 1}),
            mk_t(ch ? dsl1.ptr : dsl0.ptr, RAD_I32, {M, topk}),
            mk_t(ch ? dln1.ptr : dln0.ptr, RAD_I32, {M}),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("topk", topk), RAD_INT("block_size", bs),
                          RAD_INT("seqs", seqs), RAD_INT("chain", ch) };
        RadArgs args{ ts, 5, ps, 5, nullptr, 0 };
        check(ki->launch(&args, nullptr) == RAD_OK, "sdsa_dense_slots launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto sl0 = dsl0.to_host(), sl1 = dsl1.to_host();
    auto ln0 = dln0.to_host(), ln1 = dln1.to_host();
    bool ok = (sl0 == sl1 && ln0 == ln1);
    for (int m = 0; m < M; ++m) {
        int seq = (m < 3) ? 0 : 1;
        int want_len = hpos[m] + 1;
        if (ln0[m] != want_len) ok = false;
        for (int i = 0; i < topk; ++i) {
            int want = (i < want_len) ? (hbt[(size_t)seq * nb + i / bs] * bs + (i % bs)) : -1;
            if (sl0[(size_t)m * topk + i] != want) ok = false;
        }
    }
    check(ok, "sdsa_dense_slots exact parity & chain=0 == chain=1");
    std::printf("  ok sdsa_dense_slots (M=5 S=2)         exact=%d\n", (int)ok);
}

/* 10. sdsa_idx_k_store_gate (M=5, n=128, heads=4, bs=16, chain=0/1) */
void test_sdsa_idx_k_store_gate(const RadKernelInfo* ki) {
    const int M = 5, n = 128, heads = 4, bs = 16, pages = 8;
    const float eps = 1e-6f;
    std::vector<uint16_t> hkw((size_t)M * (n + heads));
    std::vector<float> hw(n), hb(n);
    std::vector<int32_t> hsm = { 0, 15, 16, 47, 111 };
    for (auto& v : hkw) v = f2bf(rndf(-2.0f, 2.0f));
    for (auto& v : hw) v = rndf(0.5f, 1.5f);
    for (auto& v : hb) v = rndf(-0.2f, 0.2f);

    std::vector<uint8_t> hkv0((size_t)pages * 1 * bs * 132, 0);
    DevBuf<uint16_t> dkw(hkw);
    DevBuf<float> dw(hw), db(hb), dg0((size_t)M * heads), dg1((size_t)M * heads);
    DevBuf<int32_t> dsm(hsm);
    DevBuf<uint8_t> dkv0(hkv0), dkv1(hkv0);
    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dkw.ptr, RAD_BF16, {M, n + heads}),
            mk_t(dw.ptr, RAD_F32, {n}),
            mk_t(db.ptr, RAD_F32, {n}),
            mk_t(dsm.ptr, RAD_I32, {M}),
            mk_t(ch ? dkv1.ptr : dkv0.ptr, RAD_U8, {pages, 1, bs, 132}),
            mk_t(ch ? dg1.ptr : dg0.ptr, RAD_F32, {M, heads}),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("heads", heads),
                          RAD_INT("block_size", bs), RAD_F64("eps", eps),
                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
        RadArgs args{ ts, 6, ps, 7, nullptr, 0 };
        check(ki->launch(&args, nullptr) == RAD_OK, "sdsa_idx_k_store_gate launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto kv0 = dkv0.to_host(), kv1 = dkv1.to_host();
    auto g0 = dg0.to_host(), g1 = dg1.to_host();
    bool ok = (kv0 == kv1 && g0 == g1);
    float max_sc_diff = 0.0f;
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < heads; ++h) {
            if (g0[(size_t)m * heads + h] != bf2f(hkw[(size_t)m * (n + heads) + n + h])) ok = false;
        }
        double mean = 0.0;
        for (int c = 0; c < n; ++c) mean += bf2f(hkw[(size_t)m * (n + heads) + c]);
        mean /= n;
        double var = 0.0;
        for (int c = 0; c < n; ++c) {
            double d = bf2f(hkw[(size_t)m * (n + heads) + c]) - mean;
            var += d * d;
        }
        float inv = 1.0f / std::sqrt((float)(var / n) + eps);
        float amax = 0.0f;
        for (int c = 0; c < n; ++c) {
            float y = (bf2f(hkw[(size_t)m * (n + heads) + c]) - (float)mean) * inv * hw[c] + hb[c];
            amax = std::max(amax, std::fabs(bf2f(f2bf(y))));
        }
        float q = amax / 448.0f;
        uint32_t u = 0;
        std::memcpy(&u, &q, 4);
        u = (u + 0x7FFFFFu) & 0x7F800000u;
        float ref_sc = 0.0f;
        std::memcpy(&ref_sc, &u, 4);
        int sl = hsm[m];
        float got_sc = 0.0f;
        std::memcpy(&got_sc, &kv0[(size_t)(sl / bs) * bs * 132 + (size_t)(sl % bs) * 132 + 128], 4);
        max_sc_diff = std::max(max_sc_diff, std::fabs(got_sc - ref_sc));
    }
    check(ok && max_sc_diff == 0.0f, "sdsa_idx_k_store_gate parity & chain=0 == chain=1");
    std::printf("  ok sdsa_idx_k_store_gate (M=5 n=128)  sc_diff=%.6f chain_exact=%d\n",
                max_sc_diff, (int)(kv0 == kv1 && g0 == g1));
}

/* 11. layernorm_had_quant_i8g (M=4, n=3072, group=256, chain=0/1) */
void test_layernorm_had_quant_i8g(const RadKernelInfo* ki) {
    const int M = 4, n = 3072, grp = 256;
    const float eps = 1e-6f;
    std::vector<uint16_t> hx((size_t)M * n);
    std::vector<float> hw(n), hb(n);
    for (auto& v : hx) v = f2bf(rndf(-1.5f, 1.5f));
    for (auto& v : hw) v = rndf(0.5f, 1.5f);
    for (auto& v : hb) v = rndf(-0.2f, 0.2f);

    std::vector<int8_t> ref_q((size_t)M * n);
    std::vector<float> ref_s((size_t)M * (n / grp));
    for (int m = 0; m < M; ++m) {
        double mean = 0.0;
        for (int c = 0; c < n; ++c) mean += bf2f(hx[(size_t)m * n + c]);
        mean /= n;
        double var = 0.0;
        for (int c = 0; c < n; ++c) {
            double d = bf2f(hx[(size_t)m * n + c]) - mean;
            var += d * d;
        }
        float inv = 1.0f / std::sqrt((float)(var / n) + eps);
        std::vector<float> y(n);
        for (int c = 0; c < n; ++c) {
            float v = (bf2f(hx[(size_t)m * n + c]) - (float)mean) * inv * hw[c] + hb[c];
            y[c] = bf2f(f2bf(v));
        }
        for (int g0 = 0; g0 < n; g0 += 128) fwht128(&y[g0]);
        for (int g = 0; g < n / grp; ++g) {
            float mx = 0.0f;
            for (int c = 0; c < grp; ++c) mx = std::max(mx, std::fabs(y[g * grp + c]));
            float sc = mx > 0.0f ? (mx / 127.0f) : 1.0f;
            ref_s[(size_t)m * (n / grp) + g] = sc;
            for (int c = 0; c < grp; ++c) {
                int q = (int)std::lrintf(y[g * grp + c] / sc);
                ref_q[(size_t)m * n + g * grp + c] = (int8_t)std::max(-127, std::min(127, q));
            }
        }
    }

    DevBuf<uint16_t> dx(hx);
    DevBuf<float> dw(hw), db(hb), ds0((size_t)M * (n / grp)), ds1((size_t)M * (n / grp));
    DevBuf<int8_t> dq0((size_t)M * n), dq1((size_t)M * n);
    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dx.ptr, RAD_BF16, {M, n}),
            mk_t(dw.ptr, RAD_F32, {n}),
            mk_t(db.ptr, RAD_F32, {n}),
            mk_t(ch ? dq1.ptr : dq0.ptr, RAD_I8, {M, n}),
            mk_t(ch ? ds1.ptr : ds0.ptr, RAD_F32, {M, n / grp}),
            RadTensor{},
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", grp),
                          RAD_F64("eps", eps), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
        RadArgs args{ ts, 6, ps, 6, nullptr, 0 };
        check(ki->launch(&args, nullptr) == RAD_OK, "layernorm_had_quant_i8g launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
    auto gs0 = ds0.to_host(), gs1 = ds1.to_host();
    check(gq0 == gq1 && gs0 == gs1, "layernorm_had_quant_i8g chain=0 == chain=1");
    int md = 0;
    for (size_t i = 0; i < ref_q.size(); ++i) md = std::max(md, std::abs((int)gq0[i] - (int)ref_q[i]));
    check(md <= 1, "layernorm_had_quant_i8g int8 parity <= 1");
    std::printf("  ok layernorm_had_quant_i8g (n=3072)   max_q_diff=%d chain_exact=%d\n",
                md, (int)(gq0 == gq1 && gs0 == gs1));
}

/* 12. moe_mxfp4_up_relu2_fp8 & moe_mxfp4_down_decode (M=4, ne=16, top_k=4, K_up=256, N_up=256, chain=0/1) */
void test_moe_mxfp4_decode(const RadKernelInfo* k_up, const RadKernelInfo* k_dn) {
    static const float kE2M1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    auto e8m0_f = [](uint8_t e) -> float {
        uint32_t u = (e == 255u) ? 0x7fc00000u : (e ? ((uint32_t)e << 23) : 0x00400000u);
        float f = 0.0f; std::memcpy(&f, &u, 4); return f;
    };
    auto ue8m0_c = [](float raw) -> float {
        if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
        uint32_t bits = 0; std::memcpy(&bits, &raw, 4);
        uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
        if (e > 0x7f000000u) e = 0x7f000000u;
        float f = 0.0f; std::memcpy(&f, &e, 4); return f;
    };
    auto fp8_to_f = [](uint8_t b) -> float {
        float sgn = (b & 0x80u) ? -1.0f : 1.0f;
        int exp = (b >> 3) & 0xf;
        int man = b & 0x7;
        if (exp == 0) return sgn * std::ldexp((float)man / 8.0f, -6);
        if (exp == 15 && man == 7) return NAN;
        return sgn * std::ldexp(1.0f + (float)man / 8.0f, exp - 7);
    };
    auto f_to_fp8_e4m3 = [](float v) -> uint8_t {
        if (std::isnan(v)) return 0x7fu;
        uint8_t sgn = std::signbit(v) ? 0x80u : 0u;
        float av = std::min(std::fabs(v), 448.0f);
        /* Exhaustive nearest-even over the 127 non-negative finite E4M3 codes (exact). */
        uint8_t best = 0;
        float best_d = 1e30f;
        for (int c = 0; c < 127; ++c) {
            int exp = (c >> 3) & 0xf, man = c & 7;
            float cv = (exp == 0) ? std::ldexp((float)man / 8.0f, -6)
                                  : std::ldexp(1.0f + (float)man / 8.0f, exp - 7);
            float d = std::fabs(av - cv);
            if (d < best_d || (d == best_d && ((c & 1) == 0))) {
                best_d = d;
                best = (uint8_t)c;
            }
        }
        return (uint8_t)(sgn | best);
    };

    const int M = 4, ne = 16, top_k = 4, T = M * top_k;
    const int K = 256, N = 256; /* up: [N, K], down: [K, N] */
    const int n0 = (ne + 1) / 2, n1 = ne / 2;
    const float limit = 16.0f;

    std::vector<uint16_t> hx((size_t)M * K);
    for (auto& v : hx) v = f2bf(rndf(-1.5f, 1.5f));

    /* Build routing: mix of 1-token and 2-token experts + dropped slots (-1). */
    std::vector<int32_t> hoff(ne + 1, 0), hsor(T, -1);
    int cur = 0;
    const int counts[16] = { 0, 1, 2, 0, 1, 3, 0, 1, 0, 2, 0, 0, 1, 0, 1, 0 }; /* sum = 12 live */
    for (int e = 0; e < ne; ++e) {
        hoff[e] = cur;
        for (int c = 0; c < counts[e]; ++c) {
            hsor[cur] = ((cur * 3) % M) * top_k + (cur % top_k);
            ++cur;
        }
    }
    hoff[ne] = cur;

    std::vector<uint8_t> hw0((size_t)n0 * N * (K / 2)), hw1((size_t)n1 * N * (K / 2));
    std::vector<uint8_t> hs0((size_t)n0 * N * (K / 32)), hs1((size_t)n1 * N * (K / 32));
    for (auto& v : hw0) v = (uint8_t)(rnd() & 0xffu);
    for (auto& v : hw1) v = (uint8_t)(rnd() & 0xffu);
    for (auto& v : hs0) v = (uint8_t)(123 + (rnd() % 6));
    for (auto& v : hs1) v = (uint8_t)(123 + (rnd() % 6));

    DevBuf<uint16_t> dx(hx);
    DevBuf<uint8_t> dw0(hw0), dw1(hw1), ds0(hs0), ds1(hs1);
    DevBuf<int32_t> dsor(hsor), doff(hoff);
    DevBuf<uint8_t> dq0((size_t)T * N), dq1((size_t)T * N);
    DevBuf<float>   dsc0((size_t)T * (N / 32)), dsc1((size_t)T * (N / 32));
    DevBuf<uint16_t> dy0((size_t)T * K), dy1((size_t)T * K);

    for (int ch = 0; ch < 2; ++ch) {
        RadTensor tup[] = {
            mk_t(dx.ptr, RAD_BF16, {M, K}),
            mk_t(dw0.ptr, RAD_FP4E2M1, {n0, N, K}),
            mk_t(ds0.ptr, RAD_E8M0, {n0, N, K / 32}),
            mk_t(dsor.ptr, RAD_I32, {T}),
            mk_t(doff.ptr, RAD_I32, {ne + 1}),
            mk_t(dw1.ptr, RAD_FP4E2M1, {n1, N, K}),
            mk_t(ds1.ptr, RAD_E8M0, {n1, N, K / 32}),
            mk_t(ch ? dq1.ptr : dq0.ptr, RAD_F8E4M3, {T, N}),
            mk_t(ch ? dsc1.ptr : dsc0.ptr, RAD_F32, {T, N / 32}),
        };
        RadParam pup[] = {
            RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
            RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
            RAD_F64("limit", limit), RAD_INT("round", 1),
            RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", ch),
        };
        RadArgs aup{ tup, 9, pup, 9, nullptr, 0 };
        check(k_up->launch(&aup, nullptr) == RAD_OK, "moe_mxfp4_up_relu2_fp8 launch");

        RadTensor tdn[] = {
            mk_t(ch ? dq1.ptr : dq0.ptr, RAD_F8E4M3, {T, N}),
            mk_t(ch ? dsc1.ptr : dsc0.ptr, RAD_F32, {T, N / 32}),
            mk_t(dw0.ptr, RAD_FP4E2M1, {n0, K, N}),
            mk_t(ds0.ptr, RAD_E8M0, {n0, K, N / 32}),
            mk_t(dsor.ptr, RAD_I32, {T}),
            mk_t(doff.ptr, RAD_I32, {ne + 1}),
            mk_t(dw1.ptr, RAD_FP4E2M1, {n1, K, N}),
            mk_t(ds1.ptr, RAD_E8M0, {n1, K, N / 32}),
            mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {T, K}),
        };
        RadParam pdn[] = {
            RAD_INT("M", M), RAD_INT("N", K), RAD_INT("K", N),
            RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
            RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", ch),
        };
        RadArgs adn{ tdn, 9, pdn, 7, nullptr, 0 };
        check(k_dn->launch(&adn, nullptr) == RAD_OK, "moe_mxfp4_down_decode launch");
    }
    HIPCHECK(hipDeviceSynchronize());

    auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
    auto gsc0 = dsc0.to_host(), gsc1 = dsc1.to_host();
    auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
    check(gq0 == gq1 && gsc0 == gsc1, "moe_mxfp4_up chain=0 == chain=1");
    check(gy0 == gy1, "moe_mxfp4_down chain=0 == chain=1");

    /* CPU reference for up (exact per-32 UE8M0 E4M3 quant of x) and down from GPU q0/sc0. */
    float max_dn_rel = 0.0f, max_up_err = 0.0f;
    int printed_err = 0;
    for (int e = 0; e < ne; ++e) {
        const auto& hw = (e & 1) ? hw1 : hw0;
        const auto& hs = (e & 1) ? hs1 : hs0;
        const int ei = e >> 1;
        for (int r = hoff[e]; r < hoff[e + 1]; ++r) {
            const int tok = hsor[r] / top_k;
            for (int col = 0; col < N; col += 32) {
                float vals[32];
                float vmax = 0.0f;
                for (int c = 0; c < 32; ++c) {
                    int n = col + c;
                    double acc = 0.0;
                    for (int g = 0; g < K / 32; ++g) {
                        float mx = 0.0f;
                        for (int j = 0; j < 32; ++j)
                            mx = std::max(mx, std::fabs(bf2f(hx[(size_t)tok * K + g * 32 + j])));
                        float as = (mx > 0.0f) ? ue8m0_c(mx * (1.0f / 448.0f)) : 1.0f;
                        float inv_a = 1.0f / as;
                        float ws = e8m0_f(hs[((size_t)ei * N + n) * (K / 32) + g]);
                        double gs = 0.0;
                        for (int j = 0; j < 32; ++j) {
                            uint8_t pb = hw[((size_t)ei * N + n) * (K / 2) + g * 16 + j / 2];
                            int nib = (j & 1) ? (pb >> 4) : (pb & 0xf);
                            float xv = bf2f(hx[(size_t)tok * K + g * 32 + j]);
                            uint8_t xq = f_to_fp8_e4m3(xv * inv_a);
                            float xqd = fp8_to_f(xq);
                            gs += (double)xqd * (double)kE2M1[nib];
                        }
                        acc += gs * (double)(ws * as);
                    }
                    float y = bf2f(f2bf((float)acc));
                    float t = bf2f(f2bf(limit * std::tanh(y / limit)));
                    if (t < 0.0f) t = 0.0f;
                    vals[c] = bf2f(f2bf(t * t));
                    vmax = std::max(vmax, std::fabs(vals[c]));
                }
                float ref_sc = (vmax > 0.0f) ? ue8m0_c(vmax * (1.0f / 448.0f)) : 1.0f;
                float ref_inv = 1.0f / ref_sc;
                for (int c = 0; c < 32; ++c) {
                    float ref_q = fp8_to_f(f_to_fp8_e4m3(vals[c] * ref_inv)) * ref_sc;
                    float got = fp8_to_f(gq0[(size_t)r * N + col + c]) * gsc0[(size_t)r * (N / 32) + col / 32];
                    float denom = std::max(1.0f, std::fabs(ref_q));
                    float err = std::fabs(got - ref_q) / denom;
                    if (err > 1e-2f && printed_err < 5) {
                        std::fprintf(stderr,
                            "  up mismatch e=%d r=%d (cnt=%d) tok=%d n=%d got=%.4f (q=%u sc=%.4g) ref=%.4f (val=%.4f rsc=%.4g)\n",
                            e, r, hoff[e + 1] - hoff[e], tok, col + c, got,
                            (unsigned)gq0[(size_t)r * N + col + c], gsc0[(size_t)r * (N / 32) + col / 32],
                            ref_q, vals[c], ref_sc);
                        ++printed_err;
                    }
                    max_up_err = std::max(max_up_err, err);
                }
            }
            /* Check down output directly from GPU q0/sc0 (bit-level E2M1 x E4M3 parity). */
            for (int n = 0; n < K; ++n) {
                double acc = 0.0;
                for (int g = 0; g < N / 32; ++g) {
                    float as = gsc0[(size_t)r * (N / 32) + g];
                    float ws = e8m0_f(hs[((size_t)ei * K + n) * (N / 32) + g]);
                    double gs = 0.0;
                    for (int j = 0; j < 32; ++j) {
                        uint8_t pb = hw[((size_t)ei * K + n) * (N / 2) + g * 16 + j / 2];
                        int nib = (j & 1) ? (pb >> 4) : (pb & 0xf);
                        float av = fp8_to_f(gq0[(size_t)r * N + g * 32 + j]);
                        gs += (double)av * (double)kE2M1[nib];
                    }
                    acc += gs * (double)(ws * as);
                }
                float ref = bf2f(f2bf((float)acc));
                float got = bf2f(gy0[(size_t)r * K + n]);
                float denom = std::max(1.0f, std::fabs(ref));
                max_dn_rel = std::max(max_dn_rel, std::fabs(got - ref) / denom);
            }
        }
    }
    check(max_up_err < 0.12f, "moe_mxfp4_up_relu2_fp8 E4M3 parity");
    check(max_dn_rel < 2e-2f, "moe_mxfp4_down_decode BF16 parity");
    std::printf("  ok moe_mxfp4_decode (M=4 E=16)        up_rel=%.5f dn_rel=%.5f chain_exact=%d\n",
                max_up_err, max_dn_rel, (int)(gq0 == gq1 && gsc0 == gsc1 && gy0 == gy1));

    /* Also verify M=16 (FP16 LDS K=768) and M=32 (packed E4M3 LDS K=768, T=320) width-split shapes. */
    for (int M_hi : {16, 32}) {
        const int ne_h = 32, tk_h = 10, T_h = M_hi * tk_h;
        const int K_h = 768, N_h = 128; /* up: [N_h, K_h], down: [K_h, N_h] */
        const int nh0 = ne_h / 2, nh1 = ne_h / 2;
        std::vector<uint16_t> hx_h((size_t)M_hi * K_h);
        for (auto& v : hx_h) v = f2bf(rndf(-1.5f, 1.5f));
        std::vector<int32_t> hoff_h(ne_h + 1, 0), hsor_h(T_h, -1);
        int pos = 0;
        for (int e = 0; e < ne_h; ++e) {
            hoff_h[e] = pos;
            const int cnt = (e % 3 == 0) ? 0 : (pos < T_h ? std::min(T_h - pos, (e % 5) + 1) : 0);
            for (int c = 0; c < cnt; ++c) {
                hsor_h[pos] = ((pos * 7) % M_hi) * tk_h + (pos % tk_h);
                ++pos;
            }
        }
        hoff_h[ne_h] = pos;
        std::vector<uint8_t> hw0_h((size_t)nh0 * N_h * (K_h / 2)), hw1_h((size_t)nh1 * N_h * (K_h / 2));
        std::vector<uint8_t> hs0_h((size_t)nh0 * N_h * (K_h / 32)), hs1_h((size_t)nh1 * N_h * (K_h / 32));
        for (auto& v : hw0_h) v = (uint8_t)(rnd() & 0xffu);
        for (auto& v : hw1_h) v = (uint8_t)(rnd() & 0xffu);
        for (auto& v : hs0_h) v = (uint8_t)(123 + (rnd() % 6));
        for (auto& v : hs1_h) v = (uint8_t)(123 + (rnd() % 6));
        DevBuf<uint16_t> dx_h(hx_h);
        DevBuf<uint8_t> dw0_h(hw0_h), dw1_h(hw1_h), ds0_h(hs0_h), ds1_h(hs1_h);
        DevBuf<int32_t> dsor_h(hsor_h), doff_h(hoff_h);
        DevBuf<uint8_t> dq0_h((size_t)T_h * N_h), dq1_h((size_t)T_h * N_h);
        DevBuf<float> dsc0_h((size_t)T_h * (N_h / 32)), dsc1_h((size_t)T_h * (N_h / 32));
        DevBuf<uint16_t> dy0_h((size_t)T_h * K_h), dy1_h((size_t)T_h * K_h);
        for (int ch = 0; ch < 2; ++ch) {
            RadTensor tup[] = {
                mk_t(dx_h.ptr, RAD_BF16, {M_hi, K_h}),
                mk_t(dw0_h.ptr, RAD_FP4E2M1, {nh0, N_h, K_h}),
                mk_t(ds0_h.ptr, RAD_E8M0, {nh0, N_h, K_h / 32}),
                mk_t(dsor_h.ptr, RAD_I32, {T_h}),
                mk_t(doff_h.ptr, RAD_I32, {ne_h + 1}),
                mk_t(dw1_h.ptr, RAD_FP4E2M1, {nh1, N_h, K_h}),
                mk_t(ds1_h.ptr, RAD_E8M0, {nh1, N_h, K_h / 32}),
                mk_t(ch ? dq1_h.ptr : dq0_h.ptr, RAD_F8E4M3, {T_h, N_h}),
                mk_t(ch ? dsc1_h.ptr : dsc0_h.ptr, RAD_F32, {T_h, N_h / 32}),
            };
            RadParam pup[] = {
                RAD_INT("M", M_hi), RAD_INT("N", N_h), RAD_INT("K", K_h),
                RAD_INT("n_expert", ne_h), RAD_INT("top_k", tk_h),
                RAD_F64("limit", limit), RAD_INT("round", 1),
                RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", ch),
            };
            RadArgs aup{ tup, 9, pup, 9, nullptr, 0 };
            check(k_up->launch(&aup, nullptr) == RAD_OK, "moe_mxfp4_up M=16/32 launch");

            RadTensor tdn[] = {
                mk_t(ch ? dq1_h.ptr : dq0_h.ptr, RAD_F8E4M3, {T_h, N_h}),
                mk_t(ch ? dsc1_h.ptr : dsc0_h.ptr, RAD_F32, {T_h, N_h / 32}),
                mk_t(dw0_h.ptr, RAD_FP4E2M1, {nh0, K_h, N_h}),
                mk_t(ds0_h.ptr, RAD_E8M0, {nh0, K_h, N_h / 32}),
                mk_t(dsor_h.ptr, RAD_I32, {T_h}),
                mk_t(doff_h.ptr, RAD_I32, {ne_h + 1}),
                mk_t(dw1_h.ptr, RAD_FP4E2M1, {nh1, K_h, N_h}),
                mk_t(ds1_h.ptr, RAD_E8M0, {nh1, K_h, N_h / 32}),
                mk_t(ch ? dy1_h.ptr : dy0_h.ptr, RAD_BF16, {T_h, K_h}),
            };
            RadParam pdn[] = {
                RAD_INT("M", M_hi), RAD_INT("N", K_h), RAD_INT("K", N_h),
                RAD_INT("n_expert", ne_h), RAD_INT("top_k", tk_h),
                RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", ch),
            };
            RadArgs adn{ tdn, 9, pdn, 7, nullptr, 0 };
            check(k_dn->launch(&adn, nullptr) == RAD_OK, "moe_mxfp4_down M=16/32 launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto gqh0 = dq0_h.to_host(), gqh1 = dq1_h.to_host();
        auto gsch0 = dsc0_h.to_host(), gsch1 = dsc1_h.to_host();
        auto gyh0 = dy0_h.to_host(), gyh1 = dy1_h.to_host();
        check(gqh0 == gqh1 && gsch0 == gsch1 && gyh0 == gyh1, "moe_mxfp4 M=16/32 chain=0 == chain=1");
        float m_up = 0.0f, m_dn = 0.0f;
        for (int e = 0; e < ne_h; ++e) {
            const auto& hw = (e & 1) ? hw1_h : hw0_h;
            const auto& hs = (e & 1) ? hs1_h : hs0_h;
            const int ei = e >> 1;
            for (int r = hoff_h[e]; r < hoff_h[e + 1]; ++r) {
                const int tok = hsor_h[r] / tk_h;
                /* Sample first 32 cols of up and first 64 cols of down for fast thorough parity. */
                float vals[32], vmax = 0.0f;
                for (int c = 0; c < 32; ++c) {
                    double acc = 0.0;
                    for (int g = 0; g < K_h / 32; ++g) {
                        float mx = 0.0f;
                        for (int j = 0; j < 32; ++j)
                            mx = std::max(mx, std::fabs(bf2f(hx_h[(size_t)tok * K_h + g * 32 + j])));
                        float as = (mx > 0.0f) ? ue8m0_c(mx * (1.0f / 448.0f)) : 1.0f;
                        float inv_a = 1.0f / as;
                        float ws = e8m0_f(hs[((size_t)ei * N_h + c) * (K_h / 32) + g]);
                        double gs = 0.0;
                        for (int j = 0; j < 32; ++j) {
                            uint8_t pb = hw[((size_t)ei * N_h + c) * (K_h / 2) + g * 16 + j / 2];
                            int nib = (j & 1) ? (pb >> 4) : (pb & 0xf);
                            float xqd = fp8_to_f(f_to_fp8_e4m3(bf2f(hx_h[(size_t)tok * K_h + g * 32 + j]) * inv_a));
                            gs += (double)xqd * (double)kE2M1[nib];
                        }
                        acc += gs * (double)(ws * as);
                    }
                    float y = bf2f(f2bf((float)acc));
                    float t = bf2f(f2bf(limit * std::tanh(y / limit)));
                    if (t < 0.0f) t = 0.0f;
                    vals[c] = bf2f(f2bf(t * t));
                    vmax = std::max(vmax, std::fabs(vals[c]));
                }
                float ref_sc = (vmax > 0.0f) ? ue8m0_c(vmax * (1.0f / 448.0f)) : 1.0f;
                float ref_inv = 1.0f / ref_sc;
                for (int c = 0; c < 32; ++c) {
                    float ref_q = fp8_to_f(f_to_fp8_e4m3(vals[c] * ref_inv)) * ref_sc;
                    float got = fp8_to_f(gqh0[(size_t)r * N_h + c]) * gsch0[(size_t)r * (N_h / 32)];
                    m_up = std::max(m_up, std::fabs(got - ref_q) / std::max(1.0f, std::fabs(ref_q)));
                }
                for (int n = 0; n < 64; ++n) {
                    double acc = 0.0;
                    for (int g = 0; g < N_h / 32; ++g) {
                        float as = gsch0[(size_t)r * (N_h / 32) + g];
                        float ws = e8m0_f(hs[((size_t)ei * K_h + n) * (N_h / 32) + g]);
                        double gs = 0.0;
                        for (int j = 0; j < 32; ++j) {
                            uint8_t pb = hw[((size_t)ei * K_h + n) * (N_h / 2) + g * 16 + j / 2];
                            int nib = (j & 1) ? (pb >> 4) : (pb & 0xf);
                            gs += (double)fp8_to_f(gqh0[(size_t)r * N_h + g * 32 + j]) * (double)kE2M1[nib];
                        }
                        acc += gs * (double)(ws * as);
                    }
                    float ref = bf2f(f2bf((float)acc));
                    float got = bf2f(gyh0[(size_t)r * K_h + n]);
                    m_dn = std::max(m_dn, std::fabs(got - ref) / std::max(1.0f, std::fabs(ref)));
                }
            }
        }
        check(m_up < 0.12f, "moe_mxfp4_up M=16/32 E4M3 parity");
        check(m_dn < 2e-2f, "moe_mxfp4_down M=16/32 BF16 parity");
        std::printf("  ok moe_mxfp4_decode (M=%2d K=768 T=%3d) up_rel=%.5f dn_rel=%.5f chain_exact=%d\n",
                    M_hi, T_h, m_up, m_dn, (int)(gqh0 == gqh1 && gsch0 == gsch1 && gyh0 == gyh1));
    }
}

/* 13. ple_conv_w4_bf16 (verify nacc rollback + commit mode, chain=0/1) */
void test_ple_conv_w4(const RadKernelInfo* ki) {
    const int n = 256, wid = 4, state_len = 8, slots = 2, slen = 4;
    std::vector<uint16_t> hx((size_t)slen * n), hw((size_t)n * wid);
    std::vector<uint16_t> hcs((size_t)slots * n * state_len);
    for (auto& v : hx)  v = f2bf(rndf(-1.5f, 1.5f));
    for (auto& v : hw)  v = f2bf(rndf(-0.8f, 0.8f));
    for (auto& v : hcs) v = f2bf(rndf(-1.0f, 1.0f));
    std::vector<int32_t> hcu = { 0, slen }, hsidx = { 1 }, hhini = { 1 }, hnacc = { 2 };

    for (int use_nacc : {0, 1}) {
        const int off = use_nacc ? (hnacc[0] - 1) : 0;
        std::vector<uint16_t> ref_y((size_t)slen * n), ref_cs = hcs;
        for (int c = 0; c < n; ++c) {
            const uint16_t* hc = &hcs[(size_t)hsidx[0] * n * state_len + (size_t)c * state_len + off];
            for (int t = 0; t < slen; ++t) {
                float acc = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    int src = t - 3 + j;
                    float v = src >= 0 ? bf2f(hx[(size_t)src * n + c]) : bf2f(hc[src + 3]);
                    acc += v * bf2f(hw[(size_t)c * 4 + j]);
                }
                ref_y[(size_t)t * n + c] = f2bf(siluf_(acc));
            }
            uint16_t* dst = &ref_cs[(size_t)hsidx[0] * n * state_len + (size_t)c * state_len];
            if (use_nacc) {
                uint16_t k0 = hc[1], k1 = hc[2];
                dst[0] = k0; dst[1] = k1;
                for (int t = 0; t < slen && 2 + t < state_len; ++t) dst[2 + t] = hx[(size_t)t * n + c];
            } else {
                uint16_t k[3];
                for (int i = 0; i < 3; ++i) {
                    int src = slen - 3 + i;
                    k[i] = src >= 0 ? hx[(size_t)src * n + c] : hc[src + 3];
                }
                for (int i = 0; i < 3; ++i) dst[i] = k[i];
            }
        }
        DevBuf<uint16_t> dx(hx), dw(hw), dcs0(hcs), dcs1(hcs), dy0((size_t)slen * n), dy1((size_t)slen * n);
        DevBuf<int32_t> dcu(hcu), dsidx(hsidx), dhini(hhini), dnacc(hnacc);
        for (int ch = 0; ch < 2; ++ch) {
            RadTensor ts[] = {
                mk_t(dx.ptr, RAD_BF16, {slen, n}),
                mk_t(dw.ptr, RAD_BF16, {n, wid}),
                mk_t(ch ? dcs1.ptr : dcs0.ptr, RAD_BF16, {slots, n, state_len}),
                mk_t(dcu.ptr, RAD_I32, {2}),
                mk_none(),
                mk_t(dsidx.ptr, RAD_I32, {1}),
                mk_t(dhini.ptr, RAD_I32, {1}),
                use_nacc ? mk_t(dnacc.ptr, RAD_I32, {1}) : mk_none(),
                mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {slen, n}),
            };
            RadParam ps[] = {
                RAD_INT("M", slen), RAD_INT("n", n), RAD_INT("width", 4),
                RAD_INT("dilation", 1), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs args{ ts, 9, ps, 6, nullptr, 0 };
            check(ki->launch(&args, nullptr) == RAD_OK, "ple_conv_w4_bf16 launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
        auto gcs0 = dcs0.to_host(), gcs1 = dcs1.to_host();
        check(gy0 == gy1 && gcs0 == gcs1, "ple_conv_w4 chain=0 == chain=1");
        check(gcs0 == ref_cs, "ple_conv_w4 conv state exact");
        float md = 0.0f;
        for (size_t i = 0; i < ref_y.size(); ++i)
            md = std::max(md, std::fabs(bf2f(gy0[i]) - bf2f(ref_y[i])));
        check(md < 2e-2f, "ple_conv_w4 output parity");
        std::printf("  ok ple_conv_w4 (n=256 nacc=%d)        max_diff=%.6f cs_exact=%d chain_exact=%d\n",
                    use_nacc, md, (int)(gcs0 == ref_cs), (int)(gy0 == gy1 && gcs0 == gcs1));
    }
}

/* 14. mtp_enorm_hnorm_had_quant_i8g & mtp_join_dual_norm_had_quant_i8g (n=3072, g=256, chain=0/1) */
void test_mtp_fused(const RadKernelInfo* k_eh, const RadKernelInfo* k_jn) {
    const int T = 4, L = 2, n = 3072, grp = 256;
    const float eps = 1e-5f;
    std::vector<uint16_t> hemb((size_t)T * n), hhid((size_t)T * n), hx0((size_t)T * n), hbr((size_t)T * n);
    std::vector<float> hen(n), hhn(n), hfn(n), hsn(n);
    for (auto& v : hemb) v = f2bf(rndf(-1.5f, 1.5f));
    for (auto& v : hhid) v = f2bf(rndf(-1.5f, 1.5f));
    for (auto& v : hx0)  v = f2bf(rndf(-1.5f, 1.5f));
    for (auto& v : hbr)  v = f2bf(rndf(-1.5f, 1.5f));
    for (auto& v : hen)  v = rndf(0.5f, 1.5f);
    for (auto& v : hhn)  v = rndf(0.5f, 1.5f);
    for (auto& v : hfn)  v = rndf(0.5f, 1.5f);
    for (auto& v : hsn)  v = rndf(0.5f, 1.5f);
    std::vector<int32_t> hids = { 1, 3 };

    auto rms_row = [&](const std::vector<uint16_t>& src, int r, const std::vector<float>& g,
                       std::vector<float>& out) {
        double ss = 0.0;
        for (int c = 0; c < n; ++c) { float v = bf2f(src[(size_t)r * n + c]); ss += (double)v * v; }
        float inv = 1.0f / std::sqrt((float)(ss / n) + eps);
        out.resize(n);
        for (int c = 0; c < n; ++c) out[c] = bf2f(f2bf((bf2f(src[(size_t)r * n + c]) * inv) * g[c]));
    };

    /* 14a: mtp_enorm_hnorm_had_quant_i8g */
    std::vector<float> ref_cat((size_t)T * 2 * n);
    for (int m = 0; m < T; ++m) {
        std::vector<float> a, b;
        rms_row(hemb, m, hen, a);
        rms_row(hhid, m, hhn, b);
        for (int c = 0; c < n; ++c) {
            ref_cat[(size_t)m * 2 * n + c]     = a[c];
            ref_cat[(size_t)m * 2 * n + n + c] = b[c];
        }
    }
    std::vector<int8_t> rq_eh; std::vector<float> rs_eh;
    ref_had_quant_i8g(ref_cat, T, 2 * n, grp, rq_eh, rs_eh);
    DevBuf<uint16_t> demb(hemb), dhid(hhid);
    DevBuf<float> den(hen), dhn(hhn), dse0((size_t)T * (2 * n / grp)), dse1((size_t)T * (2 * n / grp));
    DevBuf<int8_t> dqe0((size_t)T * 2 * n), dqe1((size_t)T * 2 * n);
    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(demb.ptr, RAD_BF16, {T, n}), mk_t(dhid.ptr, RAD_BF16, {T, n}),
            mk_t(den.ptr, RAD_F32, {n}), mk_t(dhn.ptr, RAD_F32, {n}),
            mk_t(ch ? dqe1.ptr : dqe0.ptr, RAD_I8, {T, 2 * n}),
            mk_t(ch ? dse1.ptr : dse0.ptr, RAD_F32, {T, (2 * n) / grp}),
        };
        RadParam ps[] = { RAD_INT("M", T), RAD_INT("n", n), RAD_INT("group", grp),
                          RAD_F64("eps", eps), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
        RadArgs args{ ts, 6, ps, 6, nullptr, 0 };
        check(k_eh->launch(&args, nullptr) == RAD_OK, "mtp_enorm_hnorm launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gqe0 = dqe0.to_host(), gqe1 = dqe1.to_host();
    auto gse0 = dse0.to_host(), gse1 = dse1.to_host();
    check(gqe0 == gqe1 && gse0 == gse1, "mtp_enorm_hnorm chain=0 == chain=1");
    int md_eh = 0;
    for (size_t i = 0; i < rq_eh.size(); ++i) md_eh = std::max(md_eh, std::abs((int)gqe0[i] - (int)rq_eh[i]));
    check(md_eh <= 1, "mtp_enorm_hnorm i8 parity <= 1");

    /* 14b: mtp_join_dual_norm_had_quant_i8g (with proposal gather ids) */
    std::vector<uint16_t> ref_r1((size_t)L * n);
    std::vector<float> ref_f((size_t)L * n), ref_r((size_t)L * n);
    for (int m = 0; m < L; ++m) {
        int s = hids[m];
        for (int c = 0; c < n; ++c)
            ref_r1[(size_t)m * n + c] = f2bf(bf2f(hx0[(size_t)s * n + c]) + bf2f(hbr[(size_t)s * n + c]));
        std::vector<float> a, b;
        rms_row(ref_r1, m, hfn, a);
        rms_row(hx0, s, hsn, b);
        for (int c = 0; c < n; ++c) { ref_f[(size_t)m * n + c] = a[c]; ref_r[(size_t)m * n + c] = b[c]; }
    }
    std::vector<int8_t> rqf, rqr; std::vector<float> rsf, rsr;
    ref_had_quant_i8g(ref_f, L, n, grp, rqf, rsf);
    ref_had_quant_i8g(ref_r, L, n, grp, rqr, rsr);
    DevBuf<uint16_t> dx0(hx0), dbr(hbr), dr10((size_t)L * n), dr11((size_t)L * n),
                     dfx0((size_t)L * n), dfx1((size_t)L * n), drx0((size_t)L * n), drx1((size_t)L * n);
    DevBuf<int32_t> dids(hids);
    DevBuf<float> dfn(hfn), dsn(hsn), dfs0((size_t)L * (n / grp)), dfs1((size_t)L * (n / grp)),
                  drs0((size_t)L * (n / grp)), drs1((size_t)L * (n / grp));
    DevBuf<int8_t> dfq0((size_t)L * n), dfq1((size_t)L * n), drq0((size_t)L * n), drq1((size_t)L * n);
    for (int ch = 0; ch < 2; ++ch) {
        RadTensor ts[] = {
            mk_t(dx0.ptr, RAD_BF16, {T, n}), mk_t(dbr.ptr, RAD_BF16, {T, n}),
            mk_t(dids.ptr, RAD_I32, {L}), mk_t(dfn.ptr, RAD_F32, {n}), mk_t(dsn.ptr, RAD_F32, {n}),
            mk_t(ch ? dr11.ptr : dr10.ptr, RAD_BF16, {L, n}),
            mk_t(ch ? dfq1.ptr : dfq0.ptr, RAD_I8, {L, n}),
            mk_t(ch ? dfs1.ptr : dfs0.ptr, RAD_F32, {L, n / grp}),
            mk_t(ch ? dfx1.ptr : dfx0.ptr, RAD_BF16, {L, n}),
            mk_t(ch ? drq1.ptr : drq0.ptr, RAD_I8, {L, n}),
            mk_t(ch ? drs1.ptr : drs0.ptr, RAD_F32, {L, n / grp}),
            mk_t(ch ? drx1.ptr : drx0.ptr, RAD_BF16, {L, n}),
        };
        RadParam ps[] = { RAD_INT("M", L), RAD_INT("n", n), RAD_INT("group", grp),
                          RAD_F64("eps", eps), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
        RadArgs args{ ts, 12, ps, 6, nullptr, 0 };
        check(k_jn->launch(&args, nullptr) == RAD_OK, "mtp_join_dual_norm launch");
    }
    HIPCHECK(hipDeviceSynchronize());
    auto gr10 = dr10.to_host(), gr11 = dr11.to_host();
    auto gfq0 = dfq0.to_host(), gfq1 = dfq1.to_host();
    auto grq0 = drq0.to_host(), grq1 = drq1.to_host();
    check(gr10 == gr11 && gfq0 == gfq1 && grq0 == grq1, "mtp_join_dual_norm chain=0 == chain=1");
    check(gr10 == ref_r1, "mtp_join_dual_norm r1 bit-exact");
    int md_f = 0, md_r = 0;
    for (size_t i = 0; i < rqf.size(); ++i) {
        md_f = std::max(md_f, std::abs((int)gfq0[i] - (int)rqf[i]));
        md_r = std::max(md_r, std::abs((int)grq0[i] - (int)rqr[i]));
    }
    check(md_f <= 1 && md_r <= 1, "mtp_join_dual_norm i8 parity <= 1");
    std::printf("  ok mtp_fused (eh & join n=3072)       md_eh=%d md_f=%d md_r=%d r1_exact=%d chain_exact=%d\n",
                md_eh, md_f, md_r, (int)(gr10 == ref_r1),
                (int)(gqe0 == gqe1 && gr10 == gr11 && gfq0 == gfq1 && grq0 == grq1));
}

void test_mtp_ar_fused(const RadKernelInfo* k_eh, const RadKernelInfo* k_jn,
                       const RadKernelInfo* k_hd) {
    const int T = 4, L = 2, n = 3072, grp = 256, spad = 16;
    const float eps = 1e-5f;
    auto rbf = [&](int cnt) {
        std::vector<uint16_t> v((size_t)cnt);
        for (int i = 0; i < cnt; ++i) v[i] = f2bf(rndf(-1.0f, 1.0f));
        return v;
    };
    auto rf32 = [&](int cnt) {
        std::vector<float> v((size_t)cnt);
        for (int i = 0; i < cnt; ++i) v[i] = rndf(0.5f, 1.5f);
        return v;
    };
    auto hemb0 = rbf(T * n), hemb1 = rbf(T * n), hhid = rbf(T * n);
    auto hx0 = rbf(T * n), hbr0 = rbf(T * n), hbr1 = rbf(T * n);
    auto hsout0 = rbf(L * n), hsout1 = rbf(L * n), hrout = rbf(L * n), hr1in = rbf(L * n);
    auto hen = rf32(n), hhn = rf32(n), hfn = rf32(n), hsn = rf32(n), hnorm = rf32(n);
    std::vector<int32_t> hids = { 3, 1 };

    auto rms_row = [&](const std::vector<uint16_t>& src, int row, const std::vector<float>& g,
                       std::vector<float>& out_f, std::vector<uint16_t>* out_bf = nullptr) {
        double ss = 0.0;
        for (int c = 0; c < n; ++c) { float v = bf2f(src[(size_t)row * n + c]); ss += (double)v * v; }
        float rs = 1.0f / std::sqrt((float)(ss / n) + eps);
        out_f.resize((size_t)n);
        if (out_bf) out_bf->resize((size_t)n);
        for (int c = 0; c < n; ++c) {
            uint16_t hb = f2bf((bf2f(src[(size_t)row * n + c]) * rs) * g[(size_t)c]);
            out_f[(size_t)c] = bf2f(hb);
            if (out_bf) (*out_bf)[(size_t)c] = hb;
        }
    };

    /* CPU refs */
    std::vector<uint16_t> hemb_sum((size_t)T * n);
    for (size_t i = 0; i < hemb_sum.size(); ++i) hemb_sum[i] = f2bf(bf2f(hemb0[i]) + bf2f(hemb1[i]));
    std::vector<float> ref_eh((size_t)T * 2 * n);
    for (int m = 0; m < T; ++m) {
        std::vector<float> a, b;
        rms_row(hemb_sum, m, hen, a);
        rms_row(hhid, m, hhn, b);
        for (int c = 0; c < n; ++c) {
            ref_eh[(size_t)m * 2 * n + c] = a[c];
            ref_eh[(size_t)m * 2 * n + n + c] = b[c];
        }
    }
    std::vector<int8_t> rq_eh; std::vector<float> rs_eh;
    ref_had_quant_i8g(ref_eh, T, 2 * n, grp, rq_eh, rs_eh);

    std::vector<uint16_t> ref_r1((size_t)L * n);
    std::vector<float> ref_f((size_t)L * n), ref_r((size_t)L * n);
    for (int m = 0; m < L; ++m) {
        int s = hids[m];
        for (int c = 0; c < n; ++c) {
            uint16_t brs = f2bf(bf2f(hbr0[(size_t)s * n + c]) + bf2f(hbr1[(size_t)s * n + c]));
            ref_r1[(size_t)m * n + c] = f2bf(bf2f(hx0[(size_t)s * n + c]) + bf2f(brs));
        }
        std::vector<float> a, b;
        rms_row(ref_r1, m, hfn, a);
        rms_row(hx0, s, hsn, b);
        for (int c = 0; c < n; ++c) { ref_f[(size_t)m * n + c] = a[c]; ref_r[(size_t)m * n + c] = b[c]; }
    }
    std::vector<int8_t> rqf, rqr; std::vector<float> rsf, rsr;
    ref_had_quant_i8g(ref_f, L, n, grp, rqf, rsf);
    ref_had_quant_i8g(ref_r, L, n, grp, rqr, rsr);

    std::vector<uint16_t> ref_hid((size_t)L * n);
    std::vector<int8_t> ref_dq((size_t)L * n);
    std::vector<float> ref_ds((size_t)L), ref_dsum((size_t)(n / 128) * spad, 0.0f);
    for (int m = 0; m < L; ++m) {
        std::vector<uint16_t> hin((size_t)n);
        for (int c = 0; c < n; ++c) {
            uint16_t sh = f2bf(bf2f(hsout0[(size_t)m * n + c]) + bf2f(hsout1[(size_t)m * n + c]));
            uint16_t br = f2bf(bf2f(hrout[(size_t)m * n + c]) + bf2f(sh));
            hin[(size_t)c] = f2bf(bf2f(hr1in[(size_t)m * n + c]) + bf2f(br));
        }
        std::vector<float> hf; std::vector<uint16_t> hbf;
        rms_row(hin, 0, hnorm, hf, &hbf);
        float amax = 0.0f;
        for (int c = 0; c < n; ++c) {
            ref_hid[(size_t)m * n + c] = hbf[(size_t)c];
            amax = std::max(amax, std::fabs(hf[(size_t)c]));
        }
        float sc = std::max(amax, 1e-8f) / 127.0f;
        ref_ds[(size_t)m] = sc;
        for (int c = 0; c < n; ++c) {
            float qf = std::nearbyint(std::max(-127.0f, std::min(127.0f, hf[(size_t)c] / sc)));
            int8_t qi = (int8_t)(int)qf;
            int step_c = (c & ~12) | ((c & 4) << 1) | ((c & 8) >> 1);
            ref_dq[(size_t)m * n + step_c] = qi;
            ref_dsum[(size_t)(c / 128) * spad + m] += (float)qi;
        }
    }

    /* 2-rank concurrent loopback on 1 GPU via two non-blocking streams. */
    void* inst[2] = { nullptr, nullptr };
    RadParam init_ps[] = { RAD_INT("world_size", 2), RAD_INT("M", 8), RAD_INT("n", n),
                           RAD_INT("tp_group", 77742), RAD_INT("p2p", 1) };
    std::thread ti0([&] { check(k_eh->init(init_ps, 5, 0, 2, &inst[0]) == RAD_OK, "mtp_ar init r0"); });
    std::thread ti1([&] { check(k_eh->init(init_ps, 5, 1, 2, &inst[1]) == RAD_OK, "mtp_ar init r1"); });
    ti0.join(); ti1.join();

    hipStream_t st[2];
    HIPCHECK(hipStreamCreateWithFlags(&st[0], hipStreamNonBlocking));
    HIPCHECK(hipStreamCreateWithFlags(&st[1], hipStreamNonBlocking));

    DevBuf<uint16_t> demb0(hemb0), demb1(hemb1), dhid_in(hhid), dx0(hx0), dbr0(hbr0), dbr1(hbr1);
    DevBuf<uint16_t> dsout0(hsout0), dsout1(hsout1), drout(hrout), dr1in(hr1in);
    DevBuf<int32_t> dids(hids);
    DevBuf<float> den(hen), dhn(hhn), dfn(hfn), dsn(hsn), dnorm(hnorm);
    DevBuf<int8_t> dqe0((size_t)T * 2 * n), dqe1((size_t)T * 2 * n);
    DevBuf<float> dse0((size_t)T * (2 * n) / grp), dse1((size_t)T * (2 * n) / grp);
    DevBuf<uint16_t> dr10((size_t)L * n), dr11((size_t)L * n);
    DevBuf<int8_t> dfq0((size_t)L * n), dfq1((size_t)L * n), drq0((size_t)L * n), drq1((size_t)L * n);
    DevBuf<float> dfs0((size_t)L * (n / grp)), dfs1((size_t)L * (n / grp));
    DevBuf<float> drs0((size_t)L * (n / grp)), drs1((size_t)L * (n / grp));
    DevBuf<uint16_t> dho0((size_t)L * n), dho1((size_t)L * n);
    DevBuf<int8_t> ddq0((size_t)L * n), ddq1((size_t)L * n);
    DevBuf<float> dds0((size_t)L), dds1((size_t)L);
    DevBuf<float> ddsum0((size_t)(n / 128) * spad), ddsum1((size_t)(n / 128) * spad);

    int md_eh = 0, md_f = 0, md_r = 0, md_dq = 0;
    float max_ds = 0.0f, max_dsum = 0.0f;
    bool hid_exact = true, r1_exact = true, rank_eq = true;
    for (int ch = 0; ch < 2; ++ch) {
        auto run_rank = [&](int r) {
            RadTensor t_eh[] = {
                mk_t(r ? demb1.ptr : demb0.ptr, RAD_BF16, {T, n}),
                mk_t(dhid_in.ptr, RAD_BF16, {T, n}),
                mk_t(den.ptr, RAD_F32, {n}), mk_t(dhn.ptr, RAD_F32, {n}),
                mk_t(r ? dqe1.ptr : dqe0.ptr, RAD_I8, {T, 2 * n}),
                mk_t(r ? dse1.ptr : dse0.ptr, RAD_F32, {T, (2 * n) / grp}),
            };
            RadParam p_eh[] = { RAD_INT("world_size", 2), RAD_INT("M", T), RAD_INT("n", n),
                                RAD_INT("group", grp), RAD_F64("eps", eps),
                                RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
            RadArgs a_eh{ t_eh, 6, p_eh, 7, nullptr, 0, inst[r] };
            check(k_eh->launch(&a_eh, (RadStream)st[r]) == RAD_OK, "mtp_ar_eh launch");

            RadTensor t_jn[] = {
                mk_t(dx0.ptr, RAD_BF16, {T, n}),
                mk_t(r ? dbr1.ptr : dbr0.ptr, RAD_BF16, {T, n}),
                mk_t(dids.ptr, RAD_I32, {L}),
                mk_t(dfn.ptr, RAD_F32, {n}), mk_t(dsn.ptr, RAD_F32, {n}),
                mk_t(r ? dr11.ptr : dr10.ptr, RAD_BF16, {L, n}),
                mk_t(r ? dfq1.ptr : dfq0.ptr, RAD_I8, {L, n}),
                mk_t(r ? dfs1.ptr : dfs0.ptr, RAD_F32, {L, n / grp}),
                mk_t(nullptr, RAD_BF16, {0}),
                mk_t(r ? drq1.ptr : drq0.ptr, RAD_I8, {L, n}),
                mk_t(r ? drs1.ptr : drs0.ptr, RAD_F32, {L, n / grp}),
                mk_t(nullptr, RAD_BF16, {0}),
            };
            RadParam p_jn[] = { RAD_INT("world_size", 2), RAD_INT("M", L), RAD_INT("n", n),
                                RAD_INT("group", grp), RAD_F64("eps", eps),
                                RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
            RadArgs a_jn{ t_jn, 12, p_jn, 7, nullptr, 0, inst[r] };
            check(k_jn->launch(&a_jn, (RadStream)st[r]) == RAD_OK, "mtp_ar_join launch");

            RadTensor t_hd[] = {
                mk_t(r ? dsout1.ptr : dsout0.ptr, RAD_BF16, {L, n}),
                mk_t(drout.ptr, RAD_BF16, {L, n}),
                mk_t(dr1in.ptr, RAD_BF16, {L, n}),
                mk_t(dnorm.ptr, RAD_F32, {n}),
                mk_t(r ? dho1.ptr : dho0.ptr, RAD_BF16, {L, n}),
                mk_t(r ? ddq1.ptr : ddq0.ptr, RAD_I8, {L, n}),
                mk_t(r ? dds1.ptr : dds0.ptr, RAD_F32, {L, 1}),
                mk_t(r ? ddsum1.ptr : ddsum0.ptr, RAD_F32, {n / 128, spad}),
            };
            RadParam p_hd[] = { RAD_INT("world_size", 2), RAD_INT("M", L), RAD_INT("n", n),
                                RAD_INT("group", 128), RAD_F64("eps", eps),
                                RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
            RadArgs a_hd{ t_hd, 8, p_hd, 7, nullptr, 0, inst[r] };
            check(k_hd->launch(&a_hd, (RadStream)st[r]) == RAD_OK, "mtp_ar_head launch");
        };
        std::thread t0(run_rank, 0), t1(run_rank, 1);
        t0.join(); t1.join();
        HIPCHECK(hipStreamSynchronize(st[0]));
        HIPCHECK(hipStreamSynchronize(st[1]));

        auto gqe0 = dqe0.to_host(), gqe1 = dqe1.to_host();
        auto gr10 = dr10.to_host(), gr11 = dr11.to_host();
        auto gfq0 = dfq0.to_host(), gfq1 = dfq1.to_host();
        auto grq0 = drq0.to_host(), grq1 = drq1.to_host();
        auto gho0 = dho0.to_host(), gho1 = dho1.to_host();
        auto gdq0 = ddq0.to_host(), gdq1 = ddq1.to_host();
        auto gds0 = dds0.to_host(), gds1 = dds1.to_host();
        auto gdsum0 = ddsum0.to_host(), gdsum1 = ddsum1.to_host();

        rank_eq = rank_eq && (gqe0 == gqe1 && gr10 == gr11 && gfq0 == gfq1 &&
                              grq0 == grq1 && gho0 == gho1 && gdq0 == gdq1 && gds0 == gds1);
        r1_exact = r1_exact && (gr10 == ref_r1);
        hid_exact = hid_exact && (gho0 == ref_hid);
        for (size_t i = 0; i < rq_eh.size(); ++i) md_eh = std::max(md_eh, std::abs((int)gqe0[i] - (int)rq_eh[i]));
        for (size_t i = 0; i < rqf.size(); ++i) {
            md_f = std::max(md_f, std::abs((int)gfq0[i] - (int)rqf[i]));
            md_r = std::max(md_r, std::abs((int)grq0[i] - (int)rqr[i]));
            md_dq = std::max(md_dq, std::abs((int)gdq0[i] - (int)ref_dq[i]));
        }
        for (int m = 0; m < L; ++m) max_ds = std::max(max_ds, std::fabs(gds0[m] - ref_ds[m]));
        for (int g = 0; g < n / 128; ++g)
            for (int m = 0; m < L; ++m)
                max_dsum = std::max(max_dsum, std::fabs(gdsum0[(size_t)g * spad + m] - ref_dsum[(size_t)g * spad + m]));
    }
    HIPCHECK(hipStreamDestroy(st[0]));
    HIPCHECK(hipStreamDestroy(st[1]));
    k_eh->fini(inst[0]);
    k_eh->fini(inst[1]);

    check(rank_eq, "mtp_ar_fused rank0 == rank1");
    check(r1_exact && hid_exact, "mtp_ar_fused r1 & hidden bit-exact");
    check(md_eh <= 1 && md_f <= 1 && md_r <= 1 && md_dq <= 1, "mtp_ar_fused i8 parity <= 1");
    check(max_ds < 1e-6f && max_dsum <= (float)n, "mtp_ar_fused ds & dsum parity");
    std::printf("  ok mtp_ar_fused (eh/join/head n=3072) md_eh=%d md_f=%d md_r=%d md_dq=%d ds=%.1e dsum=%.1f eq=%d\n",
                md_eh, md_f, md_r, md_dq, max_ds, max_dsum, (int)(rank_eq && r1_exact && hid_exact));
}

/* 16. ar_wres_write_readout_rmsnorm (reduce_u2=0/1) & mtp_ar sharded eh + x0_rmsnorm (2-rank loopback) */
void test_r5_ar_fusions(const RadKernelInfo* k_ro, const RadKernelInfo* k_eh,
                        const RadKernelInfo* k_x0) {
    const int M = 4, n = 3072, ns = 3, grp = 256;
    const float mf = 0.1f, eps = 1e-5f;
    auto rbf = [&](int cnt) {
        std::vector<uint16_t> v((size_t)cnt);
        for (int i = 0; i < cnt; ++i) v[i] = f2bf(rndf(-1.0f, 1.0f));
        return v;
    };
    auto rf32 = [&](int cnt, float lo = 0.5f, float hi = 1.5f) {
        std::vector<float> v((size_t)cnt);
        for (int i = 0; i < cnt; ++i) v[i] = rndf(lo, hi);
        return v;
    };

    void* inst[2] = { nullptr, nullptr };
    RadParam init_ps[] = { RAD_INT("world_size", 2), RAD_INT("M", 8), RAD_INT("n", n),
                           RAD_INT("tp_group", 77743), RAD_INT("p2p", 1) };
    std::thread ti0([&] { check(k_ro->init(init_ps, 5, 0, 2, &inst[0]) == RAD_OK, "r5_ar init r0"); });
    std::thread ti1([&] { check(k_ro->init(init_ps, 5, 1, 2, &inst[1]) == RAD_OK, "r5_ar init r1"); });
    ti0.join(); ti1.join();

    hipStream_t st[2];
    HIPCHECK(hipStreamCreateWithFlags(&st[0], hipStreamNonBlocking));
    HIPCHECK(hipStreamCreateWithFlags(&st[1], hipStreamNonBlocking));

    /* 16a: ar_wres_write_readout_rmsnorm (reduce_u2 = 0 and 1) */
    for (int red_u2 : {0, 1}) {
        auto hu0 = rbf(M * n), hu1 = rbf(M * n), hu2_0 = rbf(M * n), hu2_1 = red_u2 ? rbf(M * n) : hu2_0;
        auto hS = rbf(M * ns * n);
        auto hwl = rf32(ns, -1.0f, 1.0f), hrl = rf32(ns, -1.0f, 1.0f), hro = rf32(ns, -1.0f, 1.0f);
        auto hwo = rf32(n);
        std::vector<uint16_t> ref_S = hS, ref_y((size_t)M * n);
        float beta[3], gamma[3], ro[3];
        for (int s = 0; s < ns; ++s) {
            beta[s]  = bf2f(f2bf(2.0f * sigmoidf_(hwl[s])));
            gamma[s] = bf2f(f2bf(1.0f - mf * sigmoidf_(-hrl[s])));
            ro[s]    = bf2f(f2bf(sigmoidf_(hro[s])));
        }
        for (int m = 0; m < M; ++m) {
            std::vector<float> rd(n, 0.0f);
            double ss = 0.0;
            for (int c = 0; c < n; ++c) {
                float u0 = bf2f(hu0[(size_t)m * n + c]), u1 = bf2f(hu1[(size_t)m * n + c]);
                float b0 = bf2f(hu2_0[(size_t)m * n + c]), b1 = bf2f(hu2_1[(size_t)m * n + c]);
                float uv;
                if (red_u2) {
                    float v0 = bf2f(f2bf(u0 + b0));
                    float v1 = bf2f(f2bf(u1 + b1));
                    uv = bf2f(f2bf(v0 + v1));
                } else {
                    float us = bf2f(f2bf(u0 + u1));
                    uv = bf2f(f2bf(us + b0));
                }
                float acc = 0.0f;
                for (int s = 0; s < ns; ++s) {
                    size_t idx = ((size_t)m * ns + s) * n + c;
                    float ks = bf2f(f2bf(bf2f(hS[idx]) * gamma[s]));
                    uint16_t hs = f2bf(ks + uv * beta[s]);
                    ref_S[idx] = hs;
                    acc += ro[s] * bf2f(hs);
                }
                acc = bf2f(f2bf(acc));
                rd[c] = acc;
                ss += (double)acc * acc;
            }
            float rs = 1.0f / std::sqrt((float)(ss / n) + eps);
            for (int c = 0; c < n; ++c) ref_y[(size_t)m * n + c] = f2bf((rd[c] * rs) * hwo[c]);
        }
        DevBuf<uint16_t> du0(hu0), du1(hu1), du20(hu2_0), du21(hu2_1), dS0(hS), dS1(hS);
        DevBuf<uint16_t> dy0((size_t)M * n), dy1((size_t)M * n), dy_c1((size_t)M * n);
        DevBuf<float> dwl(hwl), drl(hrl), dro(hro), dwo(hwo);
        for (int ch = 0; ch < 2; ++ch) {
            if (ch == 1) {
                HIPCHECK(hipMemcpy(dS0.ptr, hS.data(), hS.size() * 2, hipMemcpyHostToDevice));
                HIPCHECK(hipMemcpy(dS1.ptr, hS.data(), hS.size() * 2, hipMemcpyHostToDevice));
            }
            auto run_r = [&](int r) {
                RadTensor ts[] = {
                    mk_t(r ? du1.ptr : du0.ptr, RAD_BF16, {M, n}),
                    mk_t(r ? du21.ptr : du20.ptr, RAD_BF16, {M, n}),
                    mk_t(dwl.ptr, RAD_F32, {ns}), mk_t(drl.ptr, RAD_F32, {ns}),
                    mk_t(r ? dS1.ptr : dS0.ptr, RAD_BF16, {M, ns * n}),
                    mk_t(dro.ptr, RAD_F32, {ns}), mk_t(dwo.ptr, RAD_F32, {n}),
                    mk_t(ch ? (r ? dy1.ptr : dy_c1.ptr) : (r ? dy1.ptr : dy0.ptr), RAD_BF16, {M, n}),
                };
                RadParam ps[] = {
                    RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                    RAD_INT("streams", ns), RAD_F64("max_forget", mf), RAD_F64("eps", eps),
                    RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2), RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 8, ps, 9, nullptr, 0, inst[r] };
                check(k_ro->launch(&a, (RadStream)st[r]) == RAD_OK, "ar_wres_readout launch");
            };
            std::thread t0(run_r, 0), t1(run_r, 1);
            t0.join(); t1.join();
            HIPCHECK(hipStreamSynchronize(st[0]));
            HIPCHECK(hipStreamSynchronize(st[1]));
        }
        auto gS0 = dS0.to_host(), gS1 = dS1.to_host();
        auto gy0 = dy0.to_host(), gy1 = dy1.to_host(), gyc1 = dy_c1.to_host();
        float md_y = 0.0f;
        for (size_t i = 0; i < ref_y.size(); ++i)
            md_y = std::max(md_y, std::fabs(bf2f(gy0[i]) - bf2f(ref_y[i])));
        check(gS0 == gS1 && gS0 == ref_S, "ar_wres_readout S bit-exact");
        check(gy0 == gyc1 && gyc1 == gy1 && md_y < 2e-2f, "ar_wres_readout y parity & chain");
        std::printf("  ok ar_wres_readout_rmsnorm (red=%d)   max_y=%.6f s_exact=%d chain_exact=%d\n",
                    red_u2, md_y, (int)(gS0 == ref_S), (int)(gy0 == gyc1 && gyc1 == gy1));
    }

    /* 16b: mtp_ar_enorm_hnorm (shard_rank=0/1) + mtp_ar_x0_rmsnorm (in-place AR + norm/i8g/xo) */
    {
        auto hemb0 = rbf(M * n), hemb1 = rbf(M * n), hhid = rbf(M * n);
        auto hx0_0 = rbf(M * n), hx0_1 = rbf(M * n);
        auto hen = rf32(n), hhn = rf32(n), han = rf32(n);
        std::vector<uint16_t> hemb_sum((size_t)M * n), hx0_sum((size_t)M * n);
        for (size_t i = 0; i < hemb_sum.size(); ++i) {
            hemb_sum[i] = f2bf(bf2f(hemb0[i]) + bf2f(hemb1[i]));
            hx0_sum[i]  = f2bf(bf2f(hx0_0[i]) + bf2f(hx0_1[i]));
        }
        auto rms_f = [&](const std::vector<uint16_t>& src, int row, const std::vector<float>& g,
                         std::vector<float>& out_f, std::vector<uint16_t>* out_bf = nullptr) {
            double ss = 0.0;
            for (int c = 0; c < n; ++c) { float v = bf2f(src[(size_t)row * n + c]); ss += (double)v * v; }
            float rs = 1.0f / std::sqrt((float)(ss / n) + eps);
            out_f.resize((size_t)n);
            if (out_bf) out_bf->resize((size_t)n);
            for (int c = 0; c < n; ++c) {
                uint16_t hb = f2bf((bf2f(src[(size_t)row * n + c]) * rs) * g[(size_t)c]);
                out_f[(size_t)c] = bf2f(hb);
                if (out_bf) (*out_bf)[(size_t)c] = hb;
            }
        };
        std::vector<float> ref_eh((size_t)M * 2 * n), ref_an((size_t)M * n);
        std::vector<uint16_t> ref_xo((size_t)M * n);
        for (int m = 0; m < M; ++m) {
            std::vector<float> a, b, c_an;
            std::vector<uint16_t> bf_an;
            rms_f(hemb_sum, m, hen, a);
            rms_f(hhid, m, hhn, b);
            rms_f(hx0_sum, m, han, c_an, &bf_an);
            for (int c = 0; c < n; ++c) {
                ref_eh[(size_t)m * 2 * n + c]     = a[c];
                ref_eh[(size_t)m * 2 * n + n + c] = b[c];
                ref_an[(size_t)m * n + c]         = c_an[c];
                ref_xo[(size_t)m * n + c]         = bf_an[c];
            }
        }
        std::vector<int8_t> rq_eh, rq_x0; std::vector<float> rs_eh, rs_x0;
        ref_had_quant_i8g(ref_eh, M, 2 * n, grp, rq_eh, rs_eh);
        ref_had_quant_i8g(ref_an, M, n, grp, rq_x0, rs_x0);

        DevBuf<uint16_t> demb0(hemb0), demb1(hemb1), dhid(hhid);
        DevBuf<uint16_t> dx00(hx0_0), dx01(hx0_1), dxo0((size_t)M * n), dxo1((size_t)M * n);
        DevBuf<float> den(hen), dhn(hhn), dan(han);
        DevBuf<int8_t> dqe0((size_t)M * 2 * n), dqe1((size_t)M * 2 * n);
        DevBuf<float> dse0((size_t)M * (2 * n / grp)), dse1((size_t)M * (2 * n / grp));
        DevBuf<int8_t> dqx0((size_t)M * n), dqx1((size_t)M * n);
        DevBuf<float> dsx0((size_t)M * (n / grp)), dsx1((size_t)M * (n / grp));

        int md_l = 0, md_r = 0, md_x = 0;
        bool x0_exact = true, xo_exact = true;
        for (int ch = 0; ch < 2; ++ch) {
            HIPCHECK(hipMemcpy(dx00.ptr, hx0_0.data(), hx0_0.size() * 2, hipMemcpyHostToDevice));
            HIPCHECK(hipMemcpy(dx01.ptr, hx0_1.data(), hx0_1.size() * 2, hipMemcpyHostToDevice));
            auto run_r = [&](int r) {
                RadTensor t_eh[] = {
                    mk_t(r ? demb1.ptr : demb0.ptr, RAD_BF16, {M, n}),
                    mk_t(dhid.ptr, RAD_BF16, {M, n}),
                    mk_t(den.ptr, RAD_F32, {n}), mk_t(dhn.ptr, RAD_F32, {n}),
                    mk_t(r ? dqe1.ptr : dqe0.ptr, RAD_I8, {M, 2 * n}),
                    mk_t(r ? dse1.ptr : dse0.ptr, RAD_F32, {M, (2 * n) / grp}),
                };
                RadParam p_eh[] = {
                    RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                    RAD_INT("group", grp), RAD_F64("eps", eps),
                    RAD_STR("dtype", "bf16"), RAD_INT("shard_rank", r), RAD_INT("chain", ch),
                };
                RadArgs a_eh{ t_eh, 6, p_eh, 8, nullptr, 0, inst[r] };
                check(k_eh->launch(&a_eh, (RadStream)st[r]) == RAD_OK, "mtp_ar_eh sharded launch");

                RadTensor t_x0[] = {
                    mk_t(r ? dx01.ptr : dx00.ptr, RAD_BF16, {M, n}),
                    mk_t(dan.ptr, RAD_F32, {n}),
                    mk_t(r ? dqx1.ptr : dqx0.ptr, RAD_I8, {M, n}),
                    mk_t(r ? dsx1.ptr : dsx0.ptr, RAD_F32, {M, n / grp}),
                    mk_t(r ? dxo1.ptr : dxo0.ptr, RAD_BF16, {M, n}),
                };
                RadParam p_x0[] = {
                    RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                    RAD_INT("group", grp), RAD_F64("eps", eps),
                    RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
                };
                RadArgs a_x0{ t_x0, 5, p_x0, 7, nullptr, 0, inst[r] };
                check(k_x0->launch(&a_x0, (RadStream)st[r]) == RAD_OK, "mtp_ar_x0 launch");
            };
            std::thread t0(run_r, 0), t1(run_r, 1);
            t0.join(); t1.join();
            HIPCHECK(hipStreamSynchronize(st[0]));
            HIPCHECK(hipStreamSynchronize(st[1]));

            auto gqe0 = dqe0.to_host(), gqe1 = dqe1.to_host();
            auto gx00 = dx00.to_host(), gx01 = dx01.to_host();
            auto gxo0 = dxo0.to_host(), gxo1 = dxo1.to_host();
            auto gqx0 = dqx0.to_host(), gqx1 = dqx1.to_host();
            for (int m = 0; m < M; ++m) {
                for (int c = 0; c < n; ++c) {
                    md_l = std::max(md_l, std::abs((int)gqe0[(size_t)m * 2 * n + c] - (int)rq_eh[(size_t)m * 2 * n + c]));
                    md_r = std::max(md_r, std::abs((int)gqe1[(size_t)m * 2 * n + n + c] - (int)rq_eh[(size_t)m * 2 * n + n + c]));
                    md_x = std::max(md_x, std::abs((int)gqx0[(size_t)m * n + c] - (int)rq_x0[(size_t)m * n + c]));
                }
            }
            x0_exact = x0_exact && (gx00 == gx01 && gx00 == hx0_sum && gqx0 == gqx1);
            xo_exact = xo_exact && (gxo0 == gxo1 && gxo0 == ref_xo);
        }
        check(md_l <= 1 && md_r <= 1 && md_x <= 1, "mtp_ar sharded eh & x0 i8 parity <= 1");
        check(x0_exact && xo_exact, "mtp_ar_x0 in-place sum & xo bit-exact");
        std::printf("  ok mtp_ar_sharded_eh & x0 (n=3072)    md_l=%d md_r=%d md_x=%d x0_eq=%d xo_eq=%d\n",
                    md_l, md_r, md_x, (int)x0_exact, (int)xo_exact);
    }

    HIPCHECK(hipStreamDestroy(st[0]));
    HIPCHECK(hipStreamDestroy(st[1]));
    k_ro->fini(inst[0]);
    k_ro->fini(inst[1]);
}

void test_r6_kernels(const RadKernelInfo* k_had128, const RadKernelInfo* k_had256,
                     const RadKernelInfo* k_dsp8,   const RadKernelInfo* k_prop,
                     const RadKernelInfo* k_sdp,
                     const RadKernelInfo* k_rms128, const RadKernelInfo* k_rms256) {
    /* 1. verify_had_quant_i8g (g=128 and g=256, M=4, n=2048, chain=0/1). */
    for (int grp : {128, 256}) {
        const RadKernelInfo* k = (grp == 128) ? k_had128 : k_had256;
        const int M = 4, n = 2048;
        std::vector<uint16_t> hx((size_t)M * n);
        std::vector<float> hxf((size_t)M * n);
        for (size_t i = 0; i < hx.size(); ++i) {
            hx[i] = f2bf(rndf(-3.0f, 3.0f));
            hxf[i] = bf2f(hx[i]);
        }
        std::vector<int8_t> rq;
        std::vector<float> rs;
        ref_had_quant_i8g(hxf, M, n, grp, rq, rs);

        DevBuf<uint16_t> dx((size_t)M * n);
        DevBuf<int8_t>   dq((size_t)M * n);
        DevBuf<float>    ds((size_t)M * (n / grp));
        dx.from_host(hx);

        std::vector<int8_t> q0, q1;
        std::vector<float>  s0, s1;
        for (int ch : {0, 1}) {
            RadTensor ts[3] = {
                mk_t(dx.ptr, RAD_BF16, {M, n}),
                mk_t(dq.ptr, RAD_I8,   {M, n}),
                mk_t(ds.ptr, RAD_F32,  {M, n / grp}),
            };
            RadParam ps[5] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", grp),
                RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 3, ps, 5, nullptr, 0, nullptr };
            check(k->launch(&a, nullptr) == RAD_OK, "verify_had_quant_i8g launch");
            HIPCHECK(hipDeviceSynchronize());
            if (ch == 0) { q0 = dq.to_host(); s0 = ds.to_host(); }
            else         { q1 = dq.to_host(); s1 = ds.to_host(); }
        }
        int md = 0;
        for (size_t i = 0; i < rq.size(); ++i) md = std::max(md, std::abs((int)q0[i] - (int)rq[i]));
        float ms = 0.0f;
        for (size_t i = 0; i < rs.size(); ++i) ms = std::max(ms, std::fabs(s0[i] - rs[i]));
        check(md <= 1 && ms < 1e-4f, "verify_had_quant_i8g parity");
        check(q0 == q1 && s0 == s1, "verify_had_quant_i8g chain=0/1 exact");
        std::printf("  ok verify_had_quant_i8g (g=%d)       md=%d ms=%.2e chain_eq=1\n", grp, md, ms);
    }

    /* 2. dsp8_merge (M=1, R=8, W=2 and W=4, chain=0/1). */
    for (int W : {2, 4}) {
        const int R = 8;
        std::vector<float> hg((size_t)W * R * 2);
        std::vector<std::pair<float, int>> ref;
        for (int i = 0; i < W * R; ++i) {
            int id = (i == 3) ? -1 : (1000 + i * 73);
            float v = rndf(-10.0f, 10.0f);
            std::memcpy(&hg[2 * i], &id, sizeof(int));
            hg[2 * i + 1] = v;
            if (id >= 0) ref.push_back({v, id});
        }
        std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });

        DevBuf<float>   dg(hg.size());
        DevBuf<int32_t> di(R);
        DevBuf<float>   dv(R);
        dg.from_host(hg);
        std::vector<int32_t> i0, i1;
        std::vector<float>   v0, v1;
        for (int ch : {0, 1}) {
            RadTensor ts[3] = {
                mk_t(dg.ptr, RAD_F32, {1, W * R, 2}),
                mk_t(di.ptr, RAD_I32, {1, R}),
                mk_t(dv.ptr, RAD_F32, {1, R}),
            };
            RadParam ps[5] = {
                RAD_INT("M", 1), RAD_INT("R", R), RAD_INT("world_size", W),
                RAD_STR("dtype", "f32"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 3, ps, 5, nullptr, 0, nullptr };
            check(k_dsp8->launch(&a, nullptr) == RAD_OK, "dsp8_merge launch");
            HIPCHECK(hipDeviceSynchronize());
            if (ch == 0) { i0 = di.to_host(); v0 = dv.to_host(); }
            else         { i1 = di.to_host(); v1 = dv.to_host(); }
        }
        bool ok = (i0 == i1 && v0 == v1);
        for (int r = 0; r < R; ++r) {
            ok = ok && (i0[r] == ref[r].second) && (v0[r] == ref[r].first);
        }
        check(ok, "dsp8_merge exact parity & chain");
        std::printf("  ok dsp8_rowtopk_merge (W=%d)          exact=%d\n", W, (int)ok);
    }

    /* 3. mtp_couple_proposal_wave (M=1, sampled mode=1, chain=0/1). */
    {
        const int64_t vocab = 262144;
        const int round = 2, max_rounds = 5;
        std::vector<int32_t> hidx = { 42, 100, 7, 999, 1234, 55, 888, 2 };
        std::vector<float>   hval = { 5.2f, 4.8f, 4.1f, 3.5f, 2.0f, 1.1f, 0.5f, -0.2f };
        std::vector<int32_t> hcard = { 3 };
        RadMtpCoupleDraw dr{};
        dr.seed = 0x123456789abcdef0ull;
        dr.base = 17;
        dr.seq  = 1;
        dr.card = 3;
        dr.mode = rad_mtp_couple_pack_mode(1, 1.0f);
        std::vector<uint32_t> hdraw(RAD_MTP_COUPLE_DRAW_WORDS);
        std::memcpy(hdraw.data(), &dr, sizeof(dr));

        /* Host reference via rad_spechub.h */
        RadMtpCoupleState ref_st{};
        ref_st.draw = dr; ref_st.round = round; ref_st.x = hidx[0]; ref_st.status = -1;
        for (int j = 0; j < 8; ++j) { ref_st.ids[j] = -1; ref_st.q[j] = 0.0; }
        double top = hval[0];
        for (int j = 1; j < 8; ++j) if (hval[j] > top) top = hval[j];
        double wt[8], sum = 0.0;
        for (int j = 0; j < 8; ++j) { wt[j] = std::exp((double)hval[j] - (double)(float)top); sum += wt[j]; }
        for (int j = 0; j < 8; ++j) { ref_st.ids[j] = hidx[j]; ref_st.q[j] = wt[j] / sum; }
        ref_st.count = 8;
        const double u = rad_spechub_uniform(dr.seed, dr.base, RAD_MTP_COUPLE_KEY_DRAFT + (uint64_t)round);
        ref_st.x = ref_st.ids[rad_mtp_couple_pick(ref_st, u)];
        ref_st.status = 1;

        DevBuf<int32_t>  didx(8), dcard(1), dtok(1), dprev(1);
        DevBuf<float>    dval(8);
        DevBuf<uint32_t> ddraw(RAD_MTP_COUPLE_DRAW_WORDS);
        DevBuf<uint32_t> dst((size_t)max_rounds * RAD_MTP_COUPLE_STATE_WORDS);
        dval.from_host(hval); dcard.from_host(hcard); ddraw.from_host(hdraw);

        std::vector<uint32_t> s0, s1;
        int32_t tok0 = -1, tok1 = -1;
        for (int ch : {0, 1}) {
            didx.from_host(hidx);
            std::vector<uint32_t> zst((size_t)max_rounds * RAD_MTP_COUPLE_STATE_WORDS, 0u);
            dst.from_host(zst);
            RadTensor ts[7] = {
                mk_t(didx.ptr,  RAD_I32, {1, 8}),
                mk_t(dval.ptr,  RAD_F32, {1, 8}),
                mk_t(dcard.ptr, RAD_I32, {1}),
                mk_t(ddraw.ptr, RAD_U32, {1, (int64_t)RAD_MTP_COUPLE_DRAW_WORDS}),
                mk_t(dst.ptr,   RAD_U32, {max_rounds, 1, (int64_t)RAD_MTP_COUPLE_STATE_WORDS}),
                mk_t(dtok.ptr,  RAD_I32, {1}),
                mk_t(dprev.ptr, RAD_I32, {1}),
            };
            RadParam ps[6] = {
                RAD_INT("M", 1), RAD_INT("n_vocab", vocab), RAD_INT("round", round),
                RAD_INT("max_rounds", max_rounds), RAD_F64("q_temp", 1.0), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 7, ps, 6, nullptr, 0, nullptr };
            check(k_prop->launch(&a, nullptr) == RAD_OK, "proposal_wave launch");
            HIPCHECK(hipDeviceSynchronize());
            if (ch == 0) { s0 = dst.to_host(); tok0 = dtok.to_host()[0]; }
            else         { s1 = dst.to_host(); tok1 = dtok.to_host()[0]; }
        }
        RadMtpCoupleState got{};
        std::memcpy(&got, s0.data() + (round - 1) * RAD_MTP_COUPLE_STATE_WORDS, sizeof(got));
        const bool ok = (s0 == s1) && (tok0 == tok1) && (tok0 == ref_st.x) &&
                        (got.status == 1) && (got.x == ref_st.x) && (got.count == 8);
        check(ok, "proposal_wave exact parity & chain");
        std::printf("  ok mtp_couple_proposal_wave           x=%d ok=%d\n", got.x, (int)ok);
    }

    /* 4. sdsa_dense_prep (M=4, idx_k=3072, topk=64, chain=0/1). */
    {
        const int M = 4, hd = 256, idx_n = 128, idx_k = 3072, topk = 64, bs = 16, pages = 8;
        void* inst = nullptr;
        check(k_sdp->init(nullptr, 0, 0, 1, &inst) == RAD_OK && inst != nullptr, "sdsa_dense_prep init");
        std::vector<uint16_t> hkvin((size_t)M * 512), hx((size_t)M * idx_k), hwkw((size_t)idx_n * idx_k);
        std::vector<float> hknw(idx_n), hknb(idx_n);
        for (auto& v : hkvin) v = f2bf(rndf(-2.0f, 2.0f));
        for (auto& v : hx)    v = f2bf(rndf(-1.0f, 1.0f));
        for (auto& v : hwkw)  v = f2bf(rndf(-0.3f, 0.3f));
        for (int i = 0; i < idx_n; ++i) { hknw[i] = rndf(0.5f, 1.5f); hknb[i] = rndf(-0.2f, 0.2f); }
        std::vector<int32_t> hcsm = {16, 17, 18, 19}, hism = {16, 17, 18, 19};
        std::vector<int32_t> hbt = {2, 1, 5, 3}, hpos = {20, 21, 22, 23}, hcu = {0, M};

        DevBuf<uint16_t> dkvin(hkvin.size()), dx(hx.size()), dwkw(hwkw.size()), dkwt((size_t)M * idx_n);
        DevBuf<float>    dknw(idx_n), dknb(idx_n);
        DevBuf<int32_t>  dcsm(M), dism(M), dbt(4), dpos(M), dcu(2), dsl((size_t)M * topk), dlen(M);
        DevBuf<uint8_t>  dckv((size_t)pages * bs * 528), dikv((size_t)pages * bs * 132);
        dkvin.from_host(hkvin); dx.from_host(hx); dwkw.from_host(hwkw);
        dknw.from_host(hknw); dknb.from_host(hknb);
        dcsm.from_host(hcsm); dism.from_host(hism); dbt.from_host(hbt);
        dpos.from_host(hpos); dcu.from_host(hcu);

        std::vector<uint8_t> ck0, ck1, ik0, ik1;
        std::vector<int32_t> sl0, sl1, ln0, ln1;
        for (int ch : {0, 1}) {
            std::vector<uint8_t> zc(dckv.count, 0), zi(dikv.count, 0);
            dckv.from_host(zc); dikv.from_host(zi);
            RadTensor ts[15] = {
                mk_t(dkvin.ptr, RAD_BF16, {M, 512}),
                mk_t(dcsm.ptr,  RAD_I32,  {M}),
                mk_t(dckv.ptr,  RAD_U8,   {pages, 1, bs, 528}),
                mk_t(dx.ptr,    RAD_BF16, {M, idx_k}),
                mk_t(dwkw.ptr,  RAD_BF16, {idx_n, idx_k}),
                mk_t(dknw.ptr,  RAD_F32,  {idx_n}),
                mk_t(dknb.ptr,  RAD_F32,  {idx_n}),
                mk_t(dism.ptr,  RAD_I32,  {M}),
                mk_t(dikv.ptr,  RAD_U8,   {pages, 1, bs, 132}),
                mk_t(dkwt.ptr,  RAD_BF16, {M, idx_n}),
                mk_t(dbt.ptr,   RAD_I32,  {1, 4}),
                mk_t(dpos.ptr,  RAD_I32,  {M}),
                mk_t(dcu.ptr,   RAD_I32,  {2}),
                mk_t(dsl.ptr,   RAD_I32,  {M, topk}),
                mk_t(dlen.ptr,  RAD_I32,  {M}),
            };
            RadParam ps[10] = {
                RAD_INT("M", M), RAD_INT("head_dim", hd), RAD_INT("idx_n", idx_n),
                RAD_INT("idx_k", idx_k), RAD_INT("topk", topk), RAD_INT("block_size", bs),
                RAD_INT("seqs", 1), RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16"),
                RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 15, ps, 10, nullptr, 0, inst };
            check(k_sdp->launch(&a, nullptr) == RAD_OK, "sdsa_dense_prep launch");
            HIPCHECK(hipDeviceSynchronize());
            if (ch == 0) { ck0 = dckv.to_host(); ik0 = dikv.to_host(); sl0 = dsl.to_host(); ln0 = dlen.to_host(); }
            else         { ck1 = dckv.to_host(); ik1 = dikv.to_host(); sl1 = dsl.to_host(); ln1 = dlen.to_host(); }
        }
        bool slots_ok = (ck0 == ck1 && ik0 == ik1 && sl0 == sl1 && ln0 == ln1);
        for (int m = 0; m < M; ++m) {
            slots_ok = slots_ok && (ln0[m] == hpos[m] + 1);
            for (int i = 0; i < topk; ++i) {
                const int expect = (i <= hpos[m]) ? (hbt[i / bs] * bs + (i % bs)) : -1;
                slots_ok = slots_ok && (sl0[(size_t)m * topk + i] == expect);
            }
            /* Verify nonzero FP8 core & index scales were written to slot 16+m (page 1, off m). */
            float csc = 0.0f, isc = 0.0f;
            std::memcpy(&csc, ck0.data() + ((size_t)1 * bs + m) * 528 + 512, 4);
            std::memcpy(&isc, ik0.data() + ((size_t)1 * bs + m) * 132 + 128, 4);
            slots_ok = slots_ok && (csc > 0.0f && isc > 0.0f);
        }
        check(slots_ok, "sdsa_dense_prep slots/kv/index/chain exact");
        k_sdp->fini(inst);
        std::printf("  ok sdsa_dense_prep (M=4,idx_k=3072)  exact=%d\n", (int)slots_ok);
    }

    /* 6. rmsnorm_had_quant_i8g (n=3072, g=128 & g=256, chain=0/1). */
    for (int grp : {128, 256}) {
        const RadKernelInfo* k = (grp == 128) ? k_rms128 : k_rms256;
        const int M = 4, n = 3072;
        const float eps = 1e-5f;
        std::vector<uint16_t> hx((size_t)M * n);
        std::vector<float> hw(n), rxf((size_t)M * n);
        std::vector<uint16_t> rxo((size_t)M * n);
        for (int i = 0; i < n; ++i) hw[i] = rndf(0.5f, 1.5f);
        for (int m = 0; m < M; ++m) {
            float ss = 0.0f;
            for (int c = 0; c < n; ++c) {
                hx[(size_t)m * n + c] = f2bf(rndf(-2.0f, 2.0f));
                const float f = bf2f(hx[(size_t)m * n + c]);
                ss += f * f;
            }
            const float rs = 1.0f / std::sqrt(ss / (float)n + eps);
            for (int c = 0; c < n; ++c) {
                const uint16_t hb = f2bf(bf2f(hx[(size_t)m * n + c]) * rs * hw[c]);
                rxo[(size_t)m * n + c] = hb;
                rxf[(size_t)m * n + c] = bf2f(hb);
            }
        }
        std::vector<int8_t> rq;
        std::vector<float> rs_ref;
        ref_had_quant_i8g(rxf, M, n, grp, rq, rs_ref);

        DevBuf<uint16_t> dx((size_t)M * n), dxo((size_t)M * n);
        DevBuf<float>    dw(n), ds((size_t)M * (n / grp));
        DevBuf<int8_t>   dq((size_t)M * n);
        dx.from_host(hx); dw.from_host(hw);

        std::vector<int8_t> q0, q1;
        std::vector<uint16_t> xo0, xo1;
        for (int ch : {0, 1}) {
            RadTensor none{};
            RadTensor ts[6] = {
                mk_t(dx.ptr,  RAD_BF16, {M, n}),
                none,
                mk_t(dw.ptr,  RAD_F32,  {n}),
                mk_t(dq.ptr,  RAD_I8,   {M, n}),
                mk_t(ds.ptr,  RAD_F32,  {M, n / grp}),
                mk_t(dxo.ptr, RAD_BF16, {M, n}),
            };
            RadParam ps[7] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_F64("eps", eps),
                RAD_INT("group", grp), RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0),
                RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 6, ps, 7, nullptr, 0, nullptr };
            check(k->launch(&a, nullptr) == RAD_OK, "rmsnorm_had_quant_i8g launch");
            HIPCHECK(hipDeviceSynchronize());
            if (ch == 0) { q0 = dq.to_host(); xo0 = dxo.to_host(); }
            else         { q1 = dq.to_host(); xo1 = dxo.to_host(); }
        }
        int md = 0;
        for (size_t i = 0; i < rq.size(); ++i) md = std::max(md, std::abs((int)q0[i] - (int)rq[i]));
        check(md <= 1 && q0 == q1 && xo0 == xo1, "rmsnorm_had_quant_i8g parity & chain");
        std::printf("  ok rmsnorm_had_quant_i8g (g=%d)      md=%d chain_eq=1\n", grp, md);
    }
}

/* 17. Host-mailbox (_host twin) tests with no "p2p" init param (matches Radiance core dispatch). */
void test_ar_host_twins(const RadKernelInfo* k_wr, const RadKernelInfo* k_wrr,
                        const RadKernelInfo* k_lat, const RadKernelInfo* k_eh) {
    const int M = 4, n = 3072, n_lat = 768, ns = 3, top_k = 4, grp = 256;
    const float mf = 0.1f, eps = 1e-5f;
    auto rbf = [&](int cnt) {
        std::vector<uint16_t> v((size_t)cnt);
        for (int i = 0; i < cnt; ++i) v[i] = f2bf(rndf(-1.0f, 1.0f));
        return v;
    };
    auto rf32 = [&](int cnt, float lo = 0.5f, float hi = 1.5f) {
        std::vector<float> v((size_t)cnt);
        for (int i = 0; i < cnt; ++i) v[i] = rndf(lo, hi);
        return v;
    };
    auto rms_row = [&](const std::vector<uint16_t>& src, int row, int width,
                       const std::vector<float>& g, std::vector<float>& out_f,
                       std::vector<uint16_t>* out_bf = nullptr) {
        double ss = 0.0;
        for (int c = 0; c < width; ++c) {
            const float v = bf2f(src[(size_t)row * width + c]);
            ss += (double)v * v;
        }
        const float rs = 1.0f / std::sqrt((float)(ss / width) + eps);
        out_f.resize((size_t)width);
        if (out_bf) out_bf->resize((size_t)width);
        for (int c = 0; c < width; ++c) {
            const uint16_t hb = f2bf((bf2f(src[(size_t)row * width + c]) * rs) * g[(size_t)c]);
            out_f[(size_t)c] = bf2f(hb);
            if (out_bf) (*out_bf)[(size_t)c] = hb;
        }
    };

    /* Omit "p2p" deliberately so only *_host_init forcing host=1 prevents peer-access calls. */
    void* inst_n[2] = { nullptr, nullptr };
    RadParam ip_n[] = { RAD_INT("world_size", 2), RAD_INT("M", 8), RAD_INT("n", n),
                        RAD_INT("tp_group", 77750) };
    std::thread tn0([&] { check(k_wr->init(ip_n, 4, 0, 2, &inst_n[0]) == RAD_OK, "ar_host init r0"); });
    std::thread tn1([&] { check(k_wr->init(ip_n, 4, 1, 2, &inst_n[1]) == RAD_OK, "ar_host init r1"); });
    tn0.join(); tn1.join();

    void* inst_l[2] = { nullptr, nullptr };
    RadParam ip_l[] = { RAD_INT("world_size", 2), RAD_INT("M", 8), RAD_INT("n", n_lat),
                        RAD_INT("tp_group", 77751) };
    std::thread tl0([&] { check(k_lat->init(ip_l, 4, 0, 2, &inst_l[0]) == RAD_OK, "lat_host init r0"); });
    std::thread tl1([&] { check(k_lat->init(ip_l, 4, 1, 2, &inst_l[1]) == RAD_OK, "lat_host init r1"); });
    tl0.join(); tl1.join();

    hipStream_t st[2];
    HIPCHECK(hipStreamCreateWithFlags(&st[0], hipStreamNonBlocking));
    HIPCHECK(hipStreamCreateWithFlags(&st[1], hipStreamNonBlocking));

    /* 17a: nemo_ar_wres_write_2rank_bf16_host (stock v2.11.0 local u+u2 before 2-rank AR) */
    {
        auto hu0 = rbf(M * n), hu1 = rbf(M * n), hu2 = rbf(M * n), hS = rbf(M * ns * n);
        auto hwl = rf32(ns, -1.0f, 1.0f), hrl = rf32(ns, -1.0f, 1.0f);
        std::vector<uint16_t> ref_S = hS;
        float beta[3], gamma[3];
        for (int s = 0; s < ns; ++s) {
            beta[s]  = bf2f(f2bf(2.0f * sigmoidf_(hwl[s])));
            gamma[s] = bf2f(f2bf(1.0f - mf * sigmoidf_(-hrl[s])));
        }
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < n; ++c) {
                const float v0 = bf2f(f2bf(bf2f(hu0[(size_t)m * n + c]) + bf2f(hu2[(size_t)m * n + c])));
                const float v1 = bf2f(f2bf(bf2f(hu1[(size_t)m * n + c]) + bf2f(hu2[(size_t)m * n + c])));
                const float uv = bf2f(f2bf(v0 + v1));
                for (int s = 0; s < ns; ++s) {
                    const size_t idx = ((size_t)m * ns + s) * n + c;
                    const float ks = bf2f(f2bf(bf2f(hS[idx]) * gamma[s]));
                    ref_S[idx] = f2bf(ks + uv * beta[s]);
                }
            }
        }
        DevBuf<uint16_t> du0(hu0), du1(hu1), du2(hu2), dS0(hS), dS1(hS);
        DevBuf<float> dwl(hwl), drl(hrl);
        bool ok = true;
        for (int ch = 0; ch < 2; ++ch) {
            HIPCHECK(hipMemcpy(dS0.ptr, hS.data(), hS.size() * 2, hipMemcpyHostToDevice));
            HIPCHECK(hipMemcpy(dS1.ptr, hS.data(), hS.size() * 2, hipMemcpyHostToDevice));
            auto run_r = [&](int r) {
                RadTensor ts[] = {
                    mk_t(r ? du1.ptr : du0.ptr, RAD_BF16, {M, n}),
                    mk_t(du2.ptr, RAD_BF16, {M, n}),
                    mk_t(dwl.ptr, RAD_F32, {ns}),
                    mk_t(drl.ptr, RAD_F32, {ns}),
                    mk_t(r ? dS1.ptr : dS0.ptr, RAD_BF16, {M, ns * n}),
                };
                RadParam ps[] = {
                    RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                    RAD_INT("streams", ns), RAD_F64("max_forget", mf),
                    RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 5, ps, 7, nullptr, 0, inst_n[r] };
                check(k_wr->launch(&a, (RadStream)st[r]) == RAD_OK, "ar_wres_write_host launch");
            };
            std::thread t0(run_r, 0), t1(run_r, 1);
            t0.join(); t1.join();
            HIPCHECK(hipStreamSynchronize(st[0]));
            HIPCHECK(hipStreamSynchronize(st[1]));
            auto gS0 = dS0.to_host(), gS1 = dS1.to_host();
            ok = ok && (gS0 == gS1 && gS0 == ref_S);
        }
        check(ok, "ar_wres_write_2rank_bf16_host S bit-exact");
        std::printf("  ok nemo_ar_wres_write_2rank_bf16_host   exact=%d\n", (int)ok);
    }

    /* 17b: nemo_ar_wres_write_read_i8g256_host (exact op from non-P2P startup bug report) */
    {
        auto hu0 = rbf(M * n), hu1 = rbf(M * n), hS = rbf(M * ns * n);
        auto hwl = rf32(ns, -1.0f, 1.0f), hrl = rf32(ns, -1.0f, 1.0f), hr1 = rf32(ns, -1.0f, 1.0f);
        auto hw1 = rf32(n);
        std::vector<uint16_t> ref_S = hS, ref_rd((size_t)M * n), ref_x1((size_t)M * n);
        std::vector<float> ref_f((size_t)M * n);
        float beta[3], gamma[3], f1[3];
        for (int s = 0; s < ns; ++s) {
            beta[s]  = bf2f(f2bf(2.0f * sigmoidf_(hwl[s])));
            gamma[s] = bf2f(f2bf(1.0f - mf * sigmoidf_(-hrl[s])));
            f1[s]    = bf2f(f2bf(sigmoidf_(hr1[s])));
        }
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < n; ++c) {
                const float uv = bf2f(f2bf(bf2f(hu0[(size_t)m * n + c]) + bf2f(hu1[(size_t)m * n + c])));
                float acc = 0.0f;
                for (int s = 0; s < ns; ++s) {
                    const size_t idx = ((size_t)m * ns + s) * n + c;
                    const float ks = bf2f(f2bf(bf2f(hS[idx]) * gamma[s]));
                    const uint16_t hs = f2bf(ks + uv * beta[s]);
                    ref_S[idx] = hs;
                    acc += f1[s] * bf2f(hs);
                }
                ref_rd[(size_t)m * n + c] = f2bf(acc);
            }
            std::vector<float> rf;
            std::vector<uint16_t> rbf_row;
            rms_row(ref_rd, m, n, hw1, rf, &rbf_row);
            for (int c = 0; c < n; ++c) {
                ref_f[(size_t)m * n + c] = rf[(size_t)c];
                ref_x1[(size_t)m * n + c] = rbf_row[(size_t)c];
            }
        }
        std::vector<int8_t> rq;
        std::vector<float> rs;
        ref_had_quant_i8g(ref_f, M, n, grp, rq, rs);

        DevBuf<uint16_t> du0(hu0), du1(hu1), dS0(hS), dS1(hS);
        DevBuf<uint16_t> dx0((size_t)M * n), dx1((size_t)M * n);
        DevBuf<float> dwl(hwl), drl(hrl), dr1(hr1), dw1(hw1);
        DevBuf<int8_t> dq0((size_t)M * n), dq1((size_t)M * n);
        DevBuf<float> ds0((size_t)M * (n / grp)), ds1((size_t)M * (n / grp));
        bool s_ok = true, eq_ok = true;
        int md_q = 0;
        float md_x = 0.0f;
        std::vector<int8_t> q_prev;
        for (int ch = 0; ch < 2; ++ch) {
            HIPCHECK(hipMemcpy(dS0.ptr, hS.data(), hS.size() * 2, hipMemcpyHostToDevice));
            HIPCHECK(hipMemcpy(dS1.ptr, hS.data(), hS.size() * 2, hipMemcpyHostToDevice));
            auto run_r = [&](int r) {
                RadTensor ts[] = {
                    mk_t(r ? du1.ptr : du0.ptr, RAD_BF16, {M, n}),
                    mk_none(),
                    mk_t(dwl.ptr, RAD_F32, {ns}),
                    mk_t(drl.ptr, RAD_F32, {ns}),
                    mk_t(r ? dS1.ptr : dS0.ptr, RAD_BF16, {M, ns * n}),
                    mk_t(dr1.ptr, RAD_F32, {ns}),
                    mk_t(dw1.ptr, RAD_F32, {n}),
                    mk_t(r ? dq1.ptr : dq0.ptr, RAD_I8, {M, n}),
                    mk_t(r ? ds1.ptr : ds0.ptr, RAD_F32, {M, n / grp}),
                    mk_t(r ? dx1.ptr : dx0.ptr, RAD_BF16, {M, n}),
                };
                RadParam ps[] = {
                    RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                    RAD_INT("streams", ns), RAD_INT("group", grp),
                    RAD_F64("max_forget", mf), RAD_F64("eps", eps),
                    RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", 0), RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 10, ps, 10, nullptr, 0, inst_n[r] };
                check(k_wrr->launch(&a, (RadStream)st[r]) == RAD_OK, "ar_wres_write_read_host launch");
            };
            std::thread t0(run_r, 0), t1(run_r, 1);
            t0.join(); t1.join();
            HIPCHECK(hipStreamSynchronize(st[0]));
            HIPCHECK(hipStreamSynchronize(st[1]));
            auto gS0 = dS0.to_host(), gS1 = dS1.to_host();
            auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
            auto gx0 = dx0.to_host(), gx1 = dx1.to_host();
            s_ok = s_ok && (gS0 == gS1 && gS0 == ref_S);
            eq_ok = eq_ok && (gq0 == gq1 && gx0 == gx1);
            if (ch == 1) eq_ok = eq_ok && (gq0 == q_prev);
            q_prev = gq0;
            for (size_t i = 0; i < rq.size(); ++i) {
                md_q = std::max(md_q, std::abs((int)gq0[i] - (int)rq[i]));
                md_x = std::max(md_x, std::fabs(bf2f(gx0[i]) - bf2f(ref_x1[i])));
            }
        }
        check(s_ok && eq_ok && md_q <= 1 && md_x < 2e-2f, "ar_wres_write_read_i8g256_host parity");
        std::printf("  ok nemo_ar_wres_write_read_i8g256_host  s_exact=%d eq=%d md_q=%d md_x=%.5f\n",
                    (int)s_ok, (int)eq_ok, md_q, md_x);
    }

    /* 17c: nemo_ar_moe_gather_rmsnorm_i8g256_host */
    {
        const int total = M * top_k;
        auto hedn0 = rbf(total * n_lat), hedn1 = rbf(total * n_lat);
        auto hew = rf32(total, 0.1f, 0.8f);
        auto hgain = rf32(n_lat);
        std::vector<int32_t> hsorted((size_t)total);
        for (int i = 0; i < total; ++i) hsorted[(size_t)i] = (i * 5 + 3) % total;
        std::vector<int32_t> inv_slot((size_t)total, -1);
        for (int s = 0; s < total; ++s) inv_slot[(size_t)hsorted[(size_t)s]] = s;

        std::vector<uint16_t> ref_sum((size_t)M * n_lat);
        std::vector<float> ref_f((size_t)M * n_lat);
        std::vector<uint16_t> ref_xo((size_t)M * n_lat);
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < n_lat; ++c) {
                float a0 = 0.0f, a1 = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const int sl = inv_slot[(size_t)m * top_k + k];
                    const float wt = hew[(size_t)m * top_k + k];
                    a0 = std::fma(bf2f(hedn0[(size_t)sl * n_lat + c]), wt, a0);
                    a1 = std::fma(bf2f(hedn1[(size_t)sl * n_lat + c]), wt, a1);
                }
                ref_sum[(size_t)m * n_lat + c] = f2bf(bf2f(f2bf(a0)) + bf2f(f2bf(a1)));
            }
            std::vector<float> rf;
            std::vector<uint16_t> rxo;
            rms_row(ref_sum, m, n_lat, hgain, rf, &rxo);
            for (int c = 0; c < n_lat; ++c) {
                ref_f[(size_t)m * n_lat + c] = rf[(size_t)c];
                ref_xo[(size_t)m * n_lat + c] = rxo[(size_t)c];
            }
        }
        std::vector<int8_t> rq;
        std::vector<float> rs;
        ref_had_quant_i8g(ref_f, M, n_lat, grp, rq, rs);

        DevBuf<uint16_t> dedn0(hedn0), dedn1(hedn1), dxo0((size_t)M * n_lat), dxo1((size_t)M * n_lat);
        DevBuf<float> dew(hew), dgain(hgain);
        DevBuf<int32_t> dsor(hsorted);
        DevBuf<int8_t> dq0((size_t)M * n_lat), dq1((size_t)M * n_lat);
        DevBuf<float> ds0((size_t)M * (n_lat / grp)), ds1((size_t)M * (n_lat / grp));
        bool eq_ok = true;
        int md_q = 0;
        float md_x = 0.0f;
        std::vector<int8_t> q_prev;
        for (int ch = 0; ch < 2; ++ch) {
            auto run_r = [&](int r) {
                RadTensor ts[] = {
                    mk_t(r ? dedn1.ptr : dedn0.ptr, RAD_BF16, {total, n_lat}),
                    mk_t(dew.ptr, RAD_F32, {M, top_k}),
                    mk_t(dsor.ptr, RAD_I32, {total}),
                    mk_t(dgain.ptr, RAD_F32, {n_lat}),
                    mk_t(r ? dq1.ptr : dq0.ptr, RAD_I8, {M, n_lat}),
                    mk_t(r ? ds1.ptr : ds0.ptr, RAD_F32, {M, n_lat / grp}),
                    mk_t(r ? dxo1.ptr : dxo0.ptr, RAD_BF16, {M, n_lat}),
                };
                RadParam ps[] = {
                    RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n_lat),
                    RAD_INT("top_k", top_k), RAD_INT("group", grp),
                    RAD_F64("eps", eps), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 7, ps, 8, nullptr, 0, inst_l[r] };
                check(k_lat->launch(&a, (RadStream)st[r]) == RAD_OK, "ar_moe_gather_host launch");
            };
            std::thread t0(run_r, 0), t1(run_r, 1);
            t0.join(); t1.join();
            HIPCHECK(hipStreamSynchronize(st[0]));
            HIPCHECK(hipStreamSynchronize(st[1]));
            auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
            auto gx0 = dxo0.to_host(), gx1 = dxo1.to_host();
            eq_ok = eq_ok && (gq0 == gq1 && gx0 == gx1);
            if (ch == 1) eq_ok = eq_ok && (gq0 == q_prev);
            q_prev = gq0;
            for (size_t i = 0; i < rq.size(); ++i) {
                md_q = std::max(md_q, std::abs((int)gq0[i] - (int)rq[i]));
                md_x = std::max(md_x, std::fabs(bf2f(gx0[i]) - bf2f(ref_xo[i])));
            }
        }
        check(eq_ok && md_q <= 1 && md_x < 2e-2f, "ar_moe_gather_rmsnorm_i8g256_host parity");
        std::printf("  ok nemo_ar_moe_gather_rmsnorm_i8g256_host eq=%d md_q=%d md_x=%.5f\n",
                    (int)eq_ok, md_q, md_x);
    }

    /* 17d: nemo_mtp_ar_enorm_hnorm_i8g256_host */
    {
        auto hemb0 = rbf(M * n), hemb1 = rbf(M * n), hhid = rbf(M * n);
        auto hen = rf32(n), hhn = rf32(n);
        std::vector<uint16_t> hemb_sum((size_t)M * n);
        for (size_t i = 0; i < hemb_sum.size(); ++i)
            hemb_sum[i] = f2bf(bf2f(hemb0[i]) + bf2f(hemb1[i]));
        std::vector<float> ref_eh((size_t)M * 2 * n);
        for (int m = 0; m < M; ++m) {
            std::vector<float> a, b;
            rms_row(hemb_sum, m, n, hen, a);
            rms_row(hhid, m, n, hhn, b);
            for (int c = 0; c < n; ++c) {
                ref_eh[(size_t)m * 2 * n + c]     = a[(size_t)c];
                ref_eh[(size_t)m * 2 * n + n + c] = b[(size_t)c];
            }
        }
        std::vector<int8_t> rq;
        std::vector<float> rs;
        ref_had_quant_i8g(ref_eh, M, 2 * n, grp, rq, rs);

        DevBuf<uint16_t> demb0(hemb0), demb1(hemb1), dhid(hhid);
        DevBuf<float> den(hen), dhn(hhn);
        DevBuf<int8_t> dq0((size_t)M * 2 * n), dq1((size_t)M * 2 * n);
        DevBuf<float> ds0((size_t)M * (2 * n / grp)), ds1((size_t)M * (2 * n / grp));
        bool eq_ok = true;
        int md_q = 0;
        std::vector<int8_t> q_prev;
        for (int ch = 0; ch < 2; ++ch) {
            auto run_r = [&](int r) {
                RadTensor ts[] = {
                    mk_t(r ? demb1.ptr : demb0.ptr, RAD_BF16, {M, n}),
                    mk_t(dhid.ptr, RAD_BF16, {M, n}),
                    mk_t(den.ptr, RAD_F32, {n}),
                    mk_t(dhn.ptr, RAD_F32, {n}),
                    mk_t(r ? dq1.ptr : dq0.ptr, RAD_I8, {M, 2 * n}),
                    mk_t(r ? ds1.ptr : ds0.ptr, RAD_F32, {M, 2 * n / grp}),
                };
                RadParam ps[] = {
                    RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                    RAD_INT("group", grp), RAD_F64("eps", eps),
                    RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 6, ps, 7, nullptr, 0, inst_n[r] };
                check(k_eh->launch(&a, (RadStream)st[r]) == RAD_OK, "mtp_ar_eh_host launch");
            };
            std::thread t0(run_r, 0), t1(run_r, 1);
            t0.join(); t1.join();
            HIPCHECK(hipStreamSynchronize(st[0]));
            HIPCHECK(hipStreamSynchronize(st[1]));
            auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
            eq_ok = eq_ok && (gq0 == gq1);
            if (ch == 1) eq_ok = eq_ok && (gq0 == q_prev);
            q_prev = gq0;
            for (size_t i = 0; i < rq.size(); ++i)
                md_q = std::max(md_q, std::abs((int)gq0[i] - (int)rq[i]));
        }
        check(eq_ok && md_q <= 1, "mtp_ar_enorm_hnorm_i8g256_host parity");
        std::printf("  ok nemo_mtp_ar_enorm_hnorm_i8g256_host  eq=%d md_q=%d\n",
                    (int)eq_ok, md_q);
    }

    HIPCHECK(hipStreamDestroy(st[0]));
    HIPCHECK(hipStreamDestroy(st[1]));
    k_wr->fini(inst_n[0]);
    k_wr->fini(inst_n[1]);
    k_lat->fini(inst_l[0]);
    k_lat->fini(inst_l[1]);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_nemochonk.so\n", argv[0]);
        return 2;
    }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "dlopen %s: %s\n", argv[1], dlerror());
        return 2;
    }
    const auto kc = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_count"));
    const auto ka = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
    const auto open_fn = reinterpret_cast<int (*)()>(dlsym(h, "rad_plugin_open"));
    check(kc && ka && open_fn && open_fn() == RAD_OK, "plugin open & exports");
    const int n = kc ? kc() : 0;

    if (auto* k = find_kernel(n, ka, "nemo_gemm_nt_f32_bf16_wmma")) test_gemm_nt_f32(k);
    if (auto* k = find_kernel(n, ka, "nemo_gdp_post_had_quant_i8g256")) test_gdp_post_i8g(k);
    if (auto* k1 = find_kernel(n, ka, "nemo_relu2_clamped_had_quant_i8g256"))
        if (auto* k2 = find_kernel(n, ka, "nemo_relu2_clamped_quant_fp8_g32"))
            test_relu2_fused(k1, k2);
    if (auto* k1 = find_kernel(n, ka, "nemo_wres_read_norm_had_quant_i8g256"))
        if (auto* k2 = find_kernel(n, ka, "nemo_wres_read2_norm_had_quant_i8g256"))
            test_wres_fused(k1, k2);
    if (auto* k = find_kernel(n, ka, "nemo_router_sigmoid_gemm_topk_scatter_f32")) test_router_fused(k);
    if (auto* k = find_kernel(n, ka, "nemo_gdp_update_rsplit_k128")) test_gdp_update_rsplit(k);
    if (auto* k = find_kernel(n, ka, "nemo_layernorm_bf16")) test_layernorm_bf16(k);
    if (auto* k = find_kernel(n, ka, "nemo_draft_ids_remap_i32")) test_draft_ids_remap(k);
    if (auto* k = find_kernel(n, ka, "nemo_sdsa_dense_slots")) test_sdsa_dense_slots(k);
    if (auto* k = find_kernel(n, ka, "nemo_sdsa_idx_k_store_gate")) test_sdsa_idx_k_store_gate(k);
    if (auto* k = find_kernel(n, ka, "nemo_layernorm_had_quant_i8g256")) test_layernorm_had_quant_i8g(k);
    if (auto* ku = find_kernel(n, ka, "nemo_moe_mxfp4_up_relu2_fp8"))
        if (auto* kd = find_kernel(n, ka, "nemo_moe_mxfp4_down_decode"))
            test_moe_mxfp4_decode(ku, kd);
    if (auto* k = find_kernel(n, ka, "nemo_ple_conv_w4_bf16")) test_ple_conv_w4(k);
    if (auto* k1 = find_kernel(n, ka, "nemo_mtp_enorm_hnorm_i8g256"))
        if (auto* k2 = find_kernel(n, ka, "nemo_mtp_join_dual_norm_i8g256"))
            test_mtp_fused(k1, k2);
#ifndef _WIN32
    if (auto* k1 = find_kernel(n, ka, "nemo_mtp_ar_enorm_hnorm_i8g256"))
        if (auto* k2 = find_kernel(n, ka, "nemo_mtp_ar_join_dual_norm_i8g256"))
            if (auto* k3 = find_kernel(n, ka, "nemo_mtp_ar_add2_rmsnorm_quant_i8"))
                test_mtp_ar_fused(k1, k2, k3);
    if (auto* kro = find_kernel(n, ka, "nemo_ar_wres_write_readout_rmsnorm"))
        if (auto* keh = find_kernel(n, ka, "nemo_mtp_ar_enorm_hnorm_i8g256"))
            if (auto* kx0 = find_kernel(n, ka, "nemo_mtp_ar_x0_rmsnorm_i8g256"))
                test_r5_ar_fusions(kro, keh, kx0);
#else
    /* Brilliance: the 2-rank loopback tests (15, 16 and 17) run both ranks' all-reduce kernels on
     * one GPU from two non-blocking streams and need the two to be resident at once. Windows does
     * not guarantee that, and a rank then waits for its peer for ever (seen 2026-12-19: the test
     * held a card spinning in hipStreamSynchronize). Brilliance runs each rank on its own card. */
    std::printf("SKIP mtp_ar_fused, r5_ar_fusions, ar_host_twins: 2-rank loopback on one GPU (Windows)\n");
    (void)&test_mtp_ar_fused; (void)&test_r5_ar_fusions; (void)&test_ar_host_twins;
#endif
    if (auto* kh128 = find_kernel(n, ka, "nemo_verify_had_quant_i8g128"))
        if (auto* kh256 = find_kernel(n, ka, "nemo_verify_had_quant_i8g256"))
            if (auto* kdsp = find_kernel(n, ka, "nemo_dsp8_rowtopk_merge"))
                if (auto* kpr = find_kernel(n, ka, "nemo_mtp_couple_proposal_wave"))
                    if (auto* ksdp = find_kernel(n, ka, "nemo_sdsa_dense_prep"))
                        if (auto* kr128 = find_kernel(n, ka, "nemo_rmsnorm_had_quant_i8g128_n3072"))
                            if (auto* kr256 = find_kernel(n, ka, "nemo_rmsnorm_had_quant_i8g256_n3072"))
                                test_r6_kernels(kh128, kh256, kdsp, kpr, ksdp, kr128, kr256);
#ifndef _WIN32
    if (auto* kwr = find_kernel(n, ka, "nemo_ar_wres_write_2rank_bf16_host"))
        if (auto* kwrr = find_kernel(n, ka, "nemo_ar_wres_write_read_i8g256_host"))
            if (auto* klat = find_kernel(n, ka, "nemo_ar_moe_gather_rmsnorm_i8g256_host"))
                if (auto* kehh = find_kernel(n, ka, "nemo_mtp_ar_enorm_hnorm_i8g256_host"))
                    test_ar_host_twins(kwr, kwrr, klat, kehh);
#endif

    dlclose(h);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_nemochonk_gpu_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("libr4d_nemochonk_gpu_test: ALL PASS\n");
    return 0;
}
