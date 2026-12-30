// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// test_aq.hip -- AQ (ktqi_abi.h version 3) on the card: ktqi_actq's planes against the host reference quantiser
// (ktqi_ref_actq: the A8 path's own a8g128 arithmetic) byte for byte, and the dense op's A8 output with aq (its planes
// at aq_plane of aq_planes) against its output quantising itself, byte for byte. Usage: test_aq KTQI.so
// Cases: gate_up (stacked, planes 1-2 of 3), gdn_qkv (plane 0 of 2), attn_k (plane 2 of 3), down (K 17408, 1 plane),
// at 512 / 600 / 2048 rows, a bf16 and f16. With radiance's libr4d.so (second argument) also the producer stages: pre
// rmsnorm / silu_mul / mul against libr4d's own unfused row (rmsnorm_bf16, silu_mul_bf16, mul_bf16) followed by the
// plain actq -- the planes and h byte for byte (the oracle r4d_fuse.cpp uses for libr4d's own fusions).
// Form xb (version 4, mad's decode GEMV): the same cases at 1 / 3 / 8 rows on a mad weight: ktqi_actq form xb's rows
// (xb = q 0x01010101, the scales, the -126 x bias sums) against the reference's q byte for byte, and the dense op's
// output reading them against the GEMV quantising itself, byte for byte.
// Residual (version 5): libr4d's add_rmsnorm row then the plain actq against actq pre rmsnorm with res (test_res).
// Usage: test_aq KTQI.so [LIBR4D.so]. Last line PASS / FAIL.
#include <hip/hip_runtime.h>
#include "ktqi.h"
#include "ktqi_decode.h"
#include "ktqi_twopass_ref.h"
#include "ktqi_abi.h"
#include "ktqi_pin.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#define HIPCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

static void (*PIN)(int, int64_t) = nullptr;   // the plugin's ktqi_test_pin (ktqi_pin.h)
static void test_pin(int k, int64_t v) { PIN(k, v); }
static uint64_t RNG = 0xA5A5A5A55A5A5A5Aull;
static uint32_t rnd() { RNG ^= RNG << 13; RNG ^= RNG >> 7; RNG ^= RNG << 17; return (uint32_t)(RNG >> 16); }
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; std::memcpy(&u, &h, 2); return u; }
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

static const RadKernelInfo *RA = nullptr, *RF = nullptr, *RQ = nullptr, *RP = nullptr;
static int FAILS = 0;

static RadTensor tensor(void* d, uint32_t dt, int64_t r0, int64_t r1) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r0; t.shape[1] = r1; t.stride[0] = r1; t.stride[1] = 1;
    return t;
}
static void* dput(const void* h, size_t n) { void* d; HIPCHECK(hipMalloc(&d, n)); HIPCHECK(hipMemcpy(d, h, n, hipMemcpyHostToDevice)); return d; }

static __device__ __forceinline__ float ref_bf2f(uint16_t u) {
    uint32_t v = (uint32_t)u << 16;
    return __uint_as_float(v);
}
static __device__ __forceinline__ uint16_t ref_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static RadParam f64p(const char* k, double v) { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }

__global__ static void ref_pre_v6_kernel(int mode, const uint16_t* x, const uint16_t* x2, uint16_t* y,
                                         int T, int K, float limit) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= T * K) return;
    const int row = idx / K, col = idx % K;
    if (mode == 0) {   // gelu_mul: x [T, 2K] -> y [T, K]
        const float gf = ref_bf2f(x[(size_t)row * (2 * K) + col]);
        const float uf = ref_bf2f(x[(size_t)row * (2 * K) + K + col]);
        const float av = 0.5f * gf * (1.0f + tanhf(0.7978845608028654f * (gf + 0.044715f * gf * gf * gf)));
        y[idx] = ref_f2bf(av * uf);
    } else if (mode == 2) {   // swiglu_clamped: x [T, 2K] -> y [T, K]
        const float gf = ref_bf2f(x[(size_t)row * (2 * K) + col]);
        const float uf = ref_bf2f(x[(size_t)row * (2 * K) + K + col]);
        const float gc = fminf(gf, limit);
        const float uc = fminf(fmaxf(uf, -limit), limit);
        y[idx] = ref_f2bf((gc / (1.0f + expf(-gc))) * uc);
    } else {           // sigmoid_mul: x [T, K], x2 [T, K] -> y [T, K]
        const float gf = ref_bf2f(x[idx]);
        const float uf = ref_bf2f(x2[idx]);
        const uint16_t sb = ref_f2bf(1.0f / (1.0f + expf(-uf)));
        y[idx] = ref_f2bf(gf * ref_bf2f(sb));
    }
}

__global__ static void ref_scale_bf16_kernel(uint16_t* x, const uint16_t* scl, int n) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx < n) x[idx] = ref_f2bf(ref_bf2f(x[idx]) * ref_bf2f(scl[0]));
}

// Standalone GPU parity for pre-ops (gelu_mul, sigmoid_mul, swiglu_clamped) across i8 and xb forms, no libr4d.so needed.
static int test_pre_v6() {
    struct Case { const char* pre; int mode; int K, planes; bool hout; double limit; };
    const Case cases[] = {
        { "gelu_mul",       0, 2560, 1, false,  0.0 },
        { "gelu_mul",       0, 2560, 2, true,   0.0 },
        { "sigmoid_mul",    1, 2560, 1, false,  0.0 },
        { "sigmoid_mul",    1, 2560, 5, true,   0.0 },
        { "swiglu_clamped", 2, 2560, 1, false, 20.0 },
        { "swiglu_clamped", 2, 2560, 2, true,   1.5 },
    };
    int n = 0;
    for (const Case& c : cases)
        for (int T : { 1, 3, 8, 129, 255, 512 })
            for (int form : { KTQI_AQ_FORM_I8, KTQI_AQ_FORM_XB }) {
                if (T > 8 && form == KTQI_AQ_FORM_XB) continue;
                const int K = c.K, np = c.planes, xw = (c.mode == 0 || c.mode == 2) ? 2 * K : K;
                const int64_t rb = form == KTQI_AQ_FORM_XB ? ktqi_aq_xb_row_bytes(K, np) : ktqi_aq_row_bytes(K, np);
                std::vector<uint16_t> xh((size_t)T * xw), x2h((size_t)T * K);
                for (auto& q : xh) {
                    float f = ((int)(rnd() & 0xFFFF) - 32768) / 16384.0f;
                    if (c.mode == 2 && (rnd() & 15) == 0) f *= 16.0f;   // exercise both positive and negative clamps
                    q = f2bf(f);
                }
                for (auto& q : x2h) q = f2bf(((int)(rnd() & 0xFFFF) - 32768) / 16384.0f);
                std::vector<std::vector<uint16_t>> sv(np, std::vector<uint16_t>(K));
                for (auto& v : sv) for (auto& q : v) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
                void *dx = dput(xh.data(), xh.size() * 2), *dx2 = dput(x2h.data(), x2h.size() * 2);
                std::vector<void*> ds(np);
                for (int i = 0; i < np; ++i) ds[i] = dput(sv[i].data(), (size_t)K * 2);
                void *dy, *dh, *dq0, *dq1;
                HIPCHECK(hipMalloc(&dy, (size_t)T * K * 2));
                HIPCHECK(hipMalloc(&dh, (size_t)T * K * 2));
                HIPCHECK(hipMalloc(&dq0, (size_t)T * rb));
                HIPCHECK(hipMalloc(&dq1, (size_t)T * rb));
                HIPCHECK(hipMemset(dq0, 0, (size_t)T * rb));   // form xb planes end in alignment padding
                HIPCHECK(hipMemset(dq1, 0, (size_t)T * rb));
                HIPCHECK(hipMemset(dh, 0xA5, (size_t)T * K * 2));
                hipLaunchKernelGGL(ref_pre_v6_kernel, dim3((unsigned)((T * K + 255) / 256)), dim3(256), 0, nullptr,
                                   c.mode, (const uint16_t*)dx, (const uint16_t*)dx2, (uint16_t*)dy, T, K,
                                   (float)c.limit);
                auto actq = [&](const char* pre, void* x, int w, void* out, bool hout) {
                    RadParam p[6] = { RAD_INT("M", 512), RAD_INT("K", K), RAD_INT("planes", np),
                                      RAD_STR("pre", pre), RAD_STR("form", form == KTQI_AQ_FORM_XB ? "xb" : "int8"),
                                      f64p("limit", c.limit) };
                    const int np_p = !std::strcmp(pre, "swiglu_clamped") ? 6 : 5;
                    RadTensor t[KTQI_AQ_N_OPD]{};
                    t[KTQI_AQ_X] = tensor(x, RAD_BF16, T, w);
                    for (int i = 0; i < np; ++i) t[KTQI_AQ_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                    t[KTQI_AQ_OUT] = tensor(out, RAD_U8, T, rb);
                    t[KTQI_AQ_X2] = tensor(!std::strcmp(pre, "sigmoid_mul") ? dx2 : nullptr, RAD_BF16, T, K);
                    t[KTQI_AQ_H] = tensor(hout ? dh : nullptr, RAD_BF16, T, K);
                    RadArgs a{};
                    a.p = p; a.n_p = np_p; a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
                    return RQ->launch(&a, nullptr);
                };
                const int r0 = actq("none", dy, K, dq0, false), r1 = actq(c.pre, dx, xw, dq1, c.hout);
                HIPCHECK(hipDeviceSynchronize());
                std::vector<uint8_t> q0((size_t)T * rb), q1((size_t)T * rb);
                std::vector<uint16_t> y((size_t)T * K), hh((size_t)T * K);
                HIPCHECK(hipMemcpy(q0.data(), dq0, q0.size(), hipMemcpyDeviceToHost));
                HIPCHECK(hipMemcpy(q1.data(), dq1, q1.size(), hipMemcpyDeviceToHost));
                HIPCHECK(hipMemcpy(y.data(), dy, y.size() * 2, hipMemcpyDeviceToHost));
                HIPCHECK(hipMemcpy(hh.data(), dh, hh.size() * 2, hipMemcpyDeviceToHost));
                long dq = 0, dhv = 0;
                for (size_t i = 0; i < q0.size(); ++i) dq += q0[i] != q1[i];
                if (c.hout) for (size_t i = 0; i < y.size(); ++i) dhv += y[i] != hh[i];
                else for (size_t i = 0; i < hh.size(); ++i) dhv += hh[i] != 0xA5A5;
                const bool bad = r0 != RAD_OK || r1 != RAD_OK || dq || dhv;
                std::printf("pre_v6 %-11s %-2s K %4d T %3d planes %d h %d: %ld/%zu bytes differ, h %ld%s\n",
                            c.pre, form == KTQI_AQ_FORM_XB ? "xb" : "i8", K, T, np, (int)c.hout,
                            dq, q0.size(), dhv, bad ? "  FAIL" : "");
                FAILS += bad; ++n;
                HIPCHECK(hipFree(dx)); HIPCHECK(hipFree(dx2)); HIPCHECK(hipFree(dy));
                HIPCHECK(hipFree(dh)); HIPCHECK(hipFree(dq0)); HIPCHECK(hipFree(dq1));
                for (void* d : ds) HIPCHECK(hipFree(d));
            }
    return n;
}

// ---- the producer stages against libr4d's unfused rows

static int test_pre(const char* r4d) {
    if (!r4d) { std::printf("pre stages: SKIP (no libr4d.so given)\n"); return 0; }
    void* h = dlopen(r4d, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::printf("dlopen %s: %s  FAIL\n", r4d, dlerror()); ++FAILS; return 1; }
    auto cnt = (int (*)())dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    const RadKernelInfo *rn = nullptr, *rs = nullptr, *rm = nullptr;
    for (int i = 0; cnt && i < cnt(); ++i) {
        if (!std::strcmp(at(i)->name, "rmsnorm_bf16")) rn = at(i);
        if (!std::strcmp(at(i)->name, "silu_mul_bf16")) rs = at(i);
        if (!std::strcmp(at(i)->name, "mul_bf16")) rm = at(i);
    }
    if (!rn || !rs || !rm) { std::printf("libr4d rows rmsnorm_bf16 / silu_mul_bf16 / mul_bf16 not found  FAIL\n"); ++FAILS; return 1; }
    struct Case { const char* pre; int K, planes; bool hout; };
    const Case cases[] = { { "rmsnorm", 5120, 3, false }, { "rmsnorm", 5120, 2, true }, { "rmsnorm", 5120, 2, false },
                           { "silu_mul", 17408, 1, false }, { "mul", 6144, 1, false }, { "mul", 6144, 1, true } };
    int n = 0;
    for (const Case& c : cases)
        for (int T : { 1, 3, 8, 17, 128, 129, 253, 255, 512, 600, 2048 }) {   // 1..128: rmsnorm's row over several workgroups
            const int K = c.K, np = c.planes, xw = !std::strcmp(c.pre, "silu_mul") ? 2 * K : K;
            const int64_t rb = ktqi_aq_row_bytes(K, np);
            // x: N(0, 1)-ish bf16 with a few large features (the residual stream's), x2 a gate in (0, 1)
            std::vector<uint16_t> xh((size_t)T * xw), x2h((size_t)T * K);
            for (size_t i = 0; i < xh.size(); ++i) {
                float f = ((int)(rnd() & 0xFFFF) - 32768) / 16384.0f;
                if ((rnd() & 1023) == 0) f *= 64.0f;
                xh[i] = f2bf(f);
            }
            for (auto& q : x2h) q = f2bf((rnd() & 0xFFFF) / 65536.0f);
            if (T == 600 || T == 8) for (int k = 0; k < xw; ++k) xh[(size_t)7 * xw + k] = 0;   // a zero row (rsqrt(eps))
            std::vector<float> gain(K);
            for (auto& g : gain) g = ((int)(rnd() & 0xFFFF) - 32768) / 65536.0f;   // zero-centred, wadd 1
            std::vector<std::vector<uint16_t>> sv(np, std::vector<uint16_t>(K));
            for (auto& v : sv) for (auto& q : v) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
            void *dx = dput(xh.data(), xh.size() * 2), *dx2 = dput(x2h.data(), x2h.size() * 2), *dg = dput(gain.data(), K * 4);
            std::vector<void*> ds(np);
            for (int i = 0; i < np; ++i) ds[i] = dput(sv[i].data(), K * 2);
            void *dy, *dh, *dq0, *dq1;
            HIPCHECK(hipMalloc(&dy, (size_t)T * K * 2));
            HIPCHECK(hipMalloc(&dh, (size_t)T * K * 2));
            HIPCHECK(hipMalloc(&dq0, (size_t)T * rb));
            HIPCHECK(hipMalloc(&dq1, (size_t)T * rb));
            HIPCHECK(hipMemset(dh, 0xA5, (size_t)T * K * 2));
            // 1. libr4d's row -> y
            int rc;
            {
                RadArgs a{};
                a.world_size = 1;
                if (!std::strcmp(c.pre, "rmsnorm")) {
                    RadParam p[5] = { RAD_INT("M", T), RAD_INT("n", K), f64p("eps", 1e-6), RAD_STR("dtype", "bf16"), f64p("wadd", 1.0) };
                    RadTensor t[3] = { tensor(dx, RAD_BF16, T, K), tensor(dg, RAD_F32, 1, K), tensor(dy, RAD_BF16, T, K) };
                    t[1].rank = 1; t[1].shape[0] = K; t[1].stride[0] = 1;
                    a.p = p; a.n_p = 5; a.t = t; a.n_t = 3;
                    rc = rn->launch(&a, nullptr);
                } else if (!std::strcmp(c.pre, "silu_mul")) {
                    RadParam p[3] = { RAD_INT("M", T), RAD_INT("n", K), RAD_STR("dtype", "bf16") };
                    RadTensor t[2] = { tensor(dx, RAD_BF16, T, 2 * K), tensor(dy, RAD_BF16, T, K) };
                    a.p = p; a.n_p = 3; a.t = t; a.n_t = 2;
                    rc = rs->launch(&a, nullptr);
                } else {
                    RadParam p[3] = { RAD_INT("M", T), RAD_INT("n", K), RAD_STR("dtype", "bf16") };
                    RadTensor t[3] = { tensor(dx, RAD_BF16, T, K), tensor(dx2, RAD_BF16, T, K), tensor(dy, RAD_BF16, T, K) };
                    a.p = p; a.n_p = 3; a.t = t; a.n_t = 3;
                    rc = rm->launch(&a, nullptr);
                }
            }
            // 2. the plain actq of y; 3. the fused actq of x
            auto actq = [&](const char* pre, void* x, int w, void* out, bool hout) {
                RadParam p[6] = { RAD_INT("M", 2048), RAD_INT("K", K), RAD_INT("planes", np), RAD_STR("pre", pre),
                                  f64p("eps", 1e-6), f64p("wadd", 1.0) };
                RadTensor t[KTQI_AQ_N_OPD]{};
                t[KTQI_AQ_X] = tensor(x, RAD_BF16, T, w);
                for (int i = 0; i < np; ++i) t[KTQI_AQ_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                t[KTQI_AQ_OUT] = tensor(out, RAD_U8, T, rb);
                t[KTQI_AQ_X2] = tensor(!std::strcmp(pre, "mul") ? dx2 : nullptr, RAD_BF16, T, K);
                t[KTQI_AQ_G] = tensor(!std::strcmp(pre, "rmsnorm") ? dg : nullptr, RAD_F32, 1, K);
                t[KTQI_AQ_H] = tensor(hout ? dh : nullptr, RAD_BF16, T, K);
                RadArgs a{};
                a.p = p; a.n_p = 6; a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
                return RQ->launch(&a, nullptr);
            };
            const int r0 = actq("none", dy, K, dq0, false), r1 = actq(c.pre, dx, xw, dq1, c.hout);
            HIPCHECK(hipDeviceSynchronize());
            std::vector<uint8_t> q0((size_t)T * rb), q1((size_t)T * rb);
            std::vector<uint16_t> y((size_t)T * K), hh((size_t)T * K);
            HIPCHECK(hipMemcpy(q0.data(), dq0, q0.size(), hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(q1.data(), dq1, q1.size(), hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(y.data(), dy, y.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(hh.data(), dh, hh.size() * 2, hipMemcpyDeviceToHost));
            long dq = 0, dhv = 0;
            for (size_t i = 0; i < q0.size(); ++i) dq += q0[i] != q1[i];
            if (c.hout) for (size_t i = 0; i < y.size(); ++i) dhv += y[i] != hh[i];
            else for (size_t i = 0; i < hh.size(); ++i) dhv += hh[i] != 0xA5A5;   // h absent: untouched
            const bool bad = rc != RAD_OK || r0 != RAD_OK || r1 != RAD_OK || dq || dhv;
            std::printf("pre %-8s K %5d T %4d planes %d h %d: libr4d row + actq vs fused: %ld of %zu plane bytes differ, "
                        "h %ld differ%s\n", c.pre, K, T, np, (int)c.hout, dq, q0.size(), dhv, bad ? "  FAIL" : "");
            FAILS += bad; ++n;
            HIPCHECK(hipFree(dx)); HIPCHECK(hipFree(dx2)); HIPCHECK(hipFree(dg)); HIPCHECK(hipFree(dy)); HIPCHECK(hipFree(dh));
            HIPCHECK(hipFree(dq0)); HIPCHECK(hipFree(dq1));
            for (void* d : ds) HIPCHECK(hipFree(d));
        }
    return n;
}

// ---- the residual add (version 5): libr4d's add_rmsnorm row then the plain actq, against actq pre rmsnorm with res
// (xo = x in place, h separate or over res itself), byte for byte: the planes, the residual stream and h. Every row count
// of test_pre; at 1..128 rows the split form (the row's last workgroup writes xo / h) and, with the AQ_RES_SPLIT_OFF
// pin, one workgroup a row; at 1..8 also form xb.
static int test_res(const char* r4d) {
    if (!r4d) { std::printf("residual: SKIP (no libr4d.so given)\n"); return 0; }
    void* hl = dlopen(r4d, RTLD_NOW | RTLD_LOCAL);
    if (!hl) { std::printf("dlopen %s: %s  FAIL\n", r4d, dlerror()); ++FAILS; return 1; }
    auto cnt = (int (*)())dlsym(hl, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(hl, "rad_kernel_at");
    const RadKernelInfo* ra = nullptr;
    for (int i = 0; cnt && i < cnt(); ++i)
        if (!std::strcmp(at(i)->name, "add_rmsnorm_bf16")) ra = at(i);
    if (!ra) { std::printf("libr4d row add_rmsnorm_bf16 not found  FAIL\n"); ++FAILS; return 1; }
    const int K = 5120;
    struct Case { int planes; int h; };   // h: 0 none, 1 its own buffer, 2 over res (the GDN site: the norm over h)
    const Case cases[] = { { 3, 0 }, { 2, 1 }, { 2, 2 } };
    int n = 0;
    for (const Case& c : cases)
        for (int T : { 1, 3, 8, 17, 128, 512, 600, 2048 })
            for (int form : { KTQI_AQ_FORM_I8, KTQI_AQ_FORM_XB })
                for (int split : { 1, 0 }) {
                    if ((T > 8 && form == KTQI_AQ_FORM_XB) || (T > 128 && !split)) continue;
                    const int np = c.planes;
                    const int64_t rb = form == KTQI_AQ_FORM_XB ? ktqi_aq_xb_row_bytes(K, np) : ktqi_aq_row_bytes(K, np);
                    std::vector<uint16_t> xh((size_t)T * K), rh((size_t)T * K);
                    for (auto& q : xh) {
                        float f = ((int)(rnd() & 0xFFFF) - 32768) / 16384.0f;
                        if ((rnd() & 1023) == 0) f *= 64.0f;
                        q = f2bf(f);
                    }
                    for (auto& q : rh) q = f2bf(((int)(rnd() & 0xFFFF) - 32768) / 8192.0f);
                    if (T == 600 || T == 8)   // a row whose sum is zero (rsqrt(eps)): res = -x
                        for (int k = 0; k < K; ++k) rh[(size_t)7 * K + k] = xh[(size_t)7 * K + k] ^ 0x8000;
                    std::vector<float> gain(K);
                    for (auto& g : gain) g = ((int)(rnd() & 0xFFFF) - 32768) / 65536.0f;
                    std::vector<std::vector<uint16_t>> sv(np, std::vector<uint16_t>(K));
                    for (auto& v : sv) for (auto& q : v) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
                    void *x0 = dput(xh.data(), xh.size() * 2), *r0 = dput(rh.data(), rh.size() * 2);   // libr4d's
                    void *x1 = dput(xh.data(), xh.size() * 2), *r1 = dput(rh.data(), rh.size() * 2);   // fused
                    void* dg = dput(gain.data(), (size_t)K * 4);
                    std::vector<void*> ds(np);
                    for (int i = 0; i < np; ++i) ds[i] = dput(sv[i].data(), (size_t)K * 2);
                    void *dy, *dh, *dq0, *dq1;
                    HIPCHECK(hipMalloc(&dy, (size_t)T * K * 2));
                    HIPCHECK(hipMalloc(&dh, (size_t)T * K * 2));
                    HIPCHECK(hipMalloc(&dq0, (size_t)T * rb));
                    HIPCHECK(hipMalloc(&dq1, (size_t)T * rb));
                    HIPCHECK(hipMemset(dq0, 0, (size_t)T * rb));   // form xb's planes end in padding neither launch writes
                    HIPCHECK(hipMemset(dq1, 0, (size_t)T * rb));
                    HIPCHECK(hipMemset(dh, 0xA5, (size_t)T * K * 2));
                    int rc;
                    {   // 1. libr4d's add_rmsnorm: x0 += r0, y = rmsnorm(x0)
                        RadParam p[5] = { RAD_INT("M", T), RAD_INT("n", K), f64p("eps", 1e-6), RAD_STR("dtype", "bf16"),
                                          f64p("wadd", 1.0) };
                        RadTensor t[4] = { tensor(x0, RAD_BF16, T, K), tensor(r0, RAD_BF16, T, K), tensor(dg, RAD_F32, 1, K),
                                           tensor(dy, RAD_BF16, T, K) };
                        t[2].rank = 1; t[2].shape[0] = K; t[2].stride[0] = 1;
                        RadArgs a{};
                        a.world_size = 1; a.p = p; a.n_p = 5; a.t = t; a.n_t = 4;
                        rc = ra->launch(&a, nullptr);
                    }
                    auto actq = [&](bool fused, void* out) {
                        RadParam p[8] = { RAD_INT("M", form == KTQI_AQ_FORM_XB ? 8 : 2048), RAD_INT("K", K), RAD_INT("planes", np),
                                          RAD_STR("pre", fused ? "rmsnorm" : "none"), f64p("eps", 1e-6), f64p("wadd", 1.0),
                                          RAD_STR("form", form == KTQI_AQ_FORM_XB ? "xb" : "int8"), RAD_INT("res", 1) };
                        RadTensor t[KTQI_AQ_N_OPD]{};
                        t[KTQI_AQ_X] = tensor(fused ? x1 : dy, RAD_BF16, T, K);
                        for (int i = 0; i < np; ++i) t[KTQI_AQ_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                        t[KTQI_AQ_OUT] = tensor(out, RAD_U8, T, rb);
                        if (fused) {
                            t[KTQI_AQ_G] = tensor(dg, RAD_F32, 1, K);
                            t[KTQI_AQ_H] = tensor(c.h == 1 ? dh : c.h == 2 ? r1 : nullptr, RAD_BF16, T, K);
                            t[KTQI_AQ_RES] = tensor(r1, RAD_BF16, T, K);
                            t[KTQI_AQ_XO] = tensor(x1, RAD_BF16, T, K);
                        }
                        RadArgs a{};
                        a.p = p; a.n_p = fused ? 8 : 7; a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
                        return RQ->launch(&a, nullptr);
                    };
                    if (!split) test_pin(KTQI_PIN_AQ_RES_SPLIT_OFF, 1);
                    const int e0 = actq(false, dq0), e1 = actq(true, dq1);
                    test_pin(KTQI_PIN_AQ_RES_SPLIT_OFF, 0);
                    HIPCHECK(hipDeviceSynchronize());
                    std::vector<uint8_t> q0((size_t)T * rb), q1((size_t)T * rb);
                    std::vector<uint16_t> y((size_t)T * K), xa((size_t)T * K), xb((size_t)T * K), hh((size_t)T * K);
                    HIPCHECK(hipMemcpy(q0.data(), dq0, q0.size(), hipMemcpyDeviceToHost));
                    HIPCHECK(hipMemcpy(q1.data(), dq1, q1.size(), hipMemcpyDeviceToHost));
                    HIPCHECK(hipMemcpy(y.data(), dy, y.size() * 2, hipMemcpyDeviceToHost));
                    HIPCHECK(hipMemcpy(xa.data(), x0, xa.size() * 2, hipMemcpyDeviceToHost));
                    HIPCHECK(hipMemcpy(xb.data(), x1, xb.size() * 2, hipMemcpyDeviceToHost));
                    HIPCHECK(hipMemcpy(hh.data(), c.h == 2 ? r1 : dh, hh.size() * 2, hipMemcpyDeviceToHost));
                    long dq = 0, dx = 0, dhv = 0;
                    for (size_t i = 0; i < q0.size(); ++i) dq += q0[i] != q1[i];
                    for (size_t i = 0; i < xa.size(); ++i) dx += xa[i] != xb[i];
                    if (c.h) for (size_t i = 0; i < y.size(); ++i) dhv += y[i] != hh[i];
                    else for (size_t i = 0; i < hh.size(); ++i) dhv += hh[i] != 0xA5A5;
                    const bool bad = rc != RAD_OK || e0 != RAD_OK || e1 != RAD_OK || dq || dx || dhv;
                    std::printf("res K %d T %4d planes %d h %s form %-4s %s: add_rmsnorm + actq vs fused: %ld of %zu plane bytes, "
                                "x %ld, h %ld differ%s\n", K, T, np, c.h == 2 ? "=res" : c.h ? "own " : "none",
                                form == KTQI_AQ_FORM_XB ? "xb" : "int8", split ? "split" : "1 wg ", dq, q0.size(), dx, dhv,
                                bad ? "  FAIL" : "");
                    FAILS += bad; ++n;
                    for (void* d : { x0, r0, x1, r1, dg, dy, dh, dq0, dq1 }) HIPCHECK(hipFree(d));
                    for (void* d : ds) HIPCHECK(hipFree(d));
                }
    return n;
}

// ---- version 9 sandwich norm: rmsnorm(res; w_post) -> add(x) -> [scale] -> rmsnorm(w) -> ktqi_actq
// Byte-identical to libr4d's unfused rmsnorm + add + [scale] + rmsnorm + ktqi_actq(pre=none).
static int test_sandwich(const char* libr4d) {
    if (!libr4d || !*libr4d) { std::printf("sandwich: SKIP (no libr4d.so given)\n"); return 0; }
    void* h = dlopen(libr4d, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "test_aq: dlopen %s: %s\n", libr4d, dlerror()); ++FAILS; return 1; }
    auto cnt = (int (*)())dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    const RadKernelInfo *rn = nullptr, *ad = nullptr;
    for (int i = 0; cnt && i < cnt(); ++i) {
        if (!std::strcmp(at(i)->name, "rmsnorm_bf16")) rn = at(i);
        if (!std::strcmp(at(i)->name, "add_bf16")) ad = at(i);
    }
    if (!rn || !ad) { std::fprintf(stderr, "test_aq: missing rmsnorm_bf16/add_bf16 in %s\n", libr4d); ++FAILS; return 1; }

    struct Case { int K, T, planes, form, use_scl, hmode; double eps, post_eps, wadd; float rscale; };
    const Case cases[] = {
        { 5376,   1, 2, KTQI_AQ_FORM_XB,  0, 0, 1e-6, 0.0,  0.0, 1.0f },
        { 5376,   1, 3, KTQI_AQ_FORM_XB,  1, 0, 1e-6, 0.0,  0.0, 1.0f },
        { 5376,   4, 2, KTQI_AQ_FORM_XB,  1, 1, 1e-6, 0.0,  0.0, 1.0f },
        { 5376,   7, 3, KTQI_AQ_FORM_F16, 0, 0, 1e-6, 0.0,  0.0, 1.0f },
        { 5376,  14, 2, KTQI_AQ_FORM_F16, 1, 1, 1e-6, 0.0,  0.0, 1.0f },
        { 5376,  56, 3, KTQI_AQ_FORM_F16, 1, 2, 1e-6, 0.0,  0.0, 1.0f },
        { 5376,  17, 2, KTQI_AQ_FORM_I8,  0, 0, 1e-6, 0.0,  0.0, 1.0f },
        { 5376,  17, 3, KTQI_AQ_FORM_I8,  1, 2, 1e-6, 0.0,  0.0, 1.0f },
        { 5376, 128, 2, KTQI_AQ_FORM_I8,  0, 0, 1e-6, 0.0,  0.0, 1.0f },
        { 5376, 256, 3, KTQI_AQ_FORM_I8,  1, 0, 1e-6, 0.0,  0.0, 1.0f },
        /* Muse-Glimmer dual-eps sandwich (K=6656 <= kSwCacheMaxK=8192 LDS-cached path): post_eps=1e-8 != eps=1e-5. */
        { 6656,   1, 2, KTQI_AQ_FORM_XB,  0, 0, 1e-5, 1e-8, 1.0, 2e-3f },
        { 6656,   4, 2, KTQI_AQ_FORM_XB,  0, 1, 1e-5, 1e-8, 1.0, 2e-3f },
        { 6656,   8, 3, KTQI_AQ_FORM_F16, 0, 2, 1e-5, 1e-8, 1.0, 2e-3f },
        { 6656,  14, 2, KTQI_AQ_FORM_F16, 0, 1, 1e-5, 1e-8, 1.0, 2e-3f },
        { 6656,  17, 2, KTQI_AQ_FORM_I8,  0, 2, 1e-5, 1e-8, 1.0, 2e-3f },
        { 6656, 129, 2, KTQI_AQ_FORM_I8,  0, 1, 1e-5, 1e-8, 1.0, 2e-3f },
        { 6656, 256, 2, KTQI_AQ_FORM_I8,  0, 0, 1e-5, 1e-8, 1.0, 2e-3f },
        /* K > kSwCacheMaxK=8192 uncached fallback coverage. */
        { 8320,  17, 2, KTQI_AQ_FORM_I8,  0, 1, 1e-5, 1e-8, 1.0, 2e-3f },
    };
    auto randf = []() -> float { return ((int)(rnd() & 0xFFFF) - 32768) / 16384.0f; };
    int n = 0;
    for (const Case& c : cases)
        for (bool split : { false, true }) {
            if (split && c.T > 128) continue;
            const int K = c.K, T = c.T, np = c.planes, form = c.form;
            const double ref_post_eps = c.post_eps > 0.0 ? c.post_eps : c.eps;
            const bool is_f16 = (form == KTQI_AQ_FORM_F16);
            const char* form_str = form == KTQI_AQ_FORM_XB ? "xb" : is_f16 ? "f16" : "int8";
            const int64_t rb = form == KTQI_AQ_FORM_XB ? ktqi_aq_xb_row_bytes(K, np)
                             : is_f16                  ? ktqi_aq_f16_row_bytes(K, np)
                                                       : ktqi_aq_row_bytes(K, np);
            const int64_t out_cols = is_f16 ? ktqi_aq_f16_row_elems(K, np) : rb;
            const uint32_t out_dt = is_f16 ? RAD_F16 : RAD_U8;
            std::vector<uint16_t> hx((size_t)T * K), hr((size_t)T * K), hg((size_t)K), hwp((size_t)K), hscl(1);
            for (auto& v : hx) v = f2bf(randf());
            for (auto& v : hr) v = f2bf(randf() * c.rscale);
            for (auto& v : hg) v = f2bf(1.f + 0.25f * randf());
            for (auto& v : hwp) v = f2bf(1.f + 0.25f * randf());
            hscl[0] = f2bf(0.375f);
            void *x0 = dput(hx.data(), hx.size() * 2), *r0 = dput(hr.data(), hr.size() * 2);
            void *x1 = dput(hx.data(), hx.size() * 2), *r1 = dput(hr.data(), hr.size() * 2);
            void *dg = dput(hg.data(), hg.size() * 2), *dwp = dput(hwp.data(), hwp.size() * 2);
            void *dscl = dput(hscl.data(), hscl.size() * 2);
            std::vector<void*> ds((size_t)np);
            for (int i = 0; i < np; ++i) {
                std::vector<uint16_t> s((size_t)K);
                for (auto& v : s) v = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
                ds[i] = dput(s.data(), s.size() * 2);
            }
            void *dy = nullptr, *dh = nullptr, *dq0 = nullptr, *dq1 = nullptr;
            HIPCHECK(hipMalloc(&dy, (size_t)T * K * 2));
            HIPCHECK(hipMalloc(&dh, (size_t)T * K * 2));
            HIPCHECK(hipMalloc(&dq0, (size_t)T * rb));
            HIPCHECK(hipMalloc(&dq1, (size_t)T * rb));
            HIPCHECK(hipMemset(dq0, 0, (size_t)T * rb));
            HIPCHECK(hipMemset(dq1, 0, (size_t)T * rb));
            HIPCHECK(hipMemset(dh, 0xA5, (size_t)T * K * 2));

            /* Reference chain: rmsnorm(r0; w_post) -> add(x0, r0) -> [scale(x0)] -> rmsnorm(x0; g) -> actq(none). */
            int rc = RAD_OK;
            {
                RadParam p[5] = { RAD_INT("M", T), RAD_INT("n", K), f64p("eps", ref_post_eps), RAD_STR("dtype", "bf16"),
                                  f64p("wadd", c.wadd) };
                RadTensor t[3] = { tensor(r0, RAD_BF16, T, K), tensor(dwp, RAD_BF16, 1, K), tensor(r0, RAD_BF16, T, K) };
                t[1].rank = 1; t[1].shape[0] = K; t[1].stride[0] = 1;
                RadArgs a{}; a.world_size = 1; a.p = p; a.n_p = 5; a.t = t; a.n_t = 3;
                rc = rn->launch(&a, nullptr);
            }
            if (rc == RAD_OK) {
                RadParam p[3] = { RAD_INT("M", T), RAD_INT("n", K), RAD_STR("dtype", "bf16") };
                RadTensor t[3] = { tensor(x0, RAD_BF16, T, K), tensor(r0, RAD_BF16, T, K), tensor(x0, RAD_BF16, T, K) };
                RadArgs a{}; a.world_size = 1; a.p = p; a.n_p = 3; a.t = t; a.n_t = 3;
                rc = ad->launch(&a, nullptr);
            }
            if (rc == RAD_OK && c.use_scl) {
                hipLaunchKernelGGL(ref_scale_bf16_kernel, dim3((unsigned)((T * K + 255) / 256)), dim3(256), 0, nullptr,
                                   (uint16_t*)x0, (const uint16_t*)dscl, T * K);
            }
            if (rc == RAD_OK) {
                RadParam p[5] = { RAD_INT("M", T), RAD_INT("n", K), f64p("eps", c.eps), RAD_STR("dtype", "bf16"),
                                  f64p("wadd", c.wadd) };
                RadTensor t[3] = { tensor(x0, RAD_BF16, T, K), tensor(dg, RAD_BF16, 1, K), tensor(dy, RAD_BF16, T, K) };
                t[1].rank = 1; t[1].shape[0] = K; t[1].stride[0] = 1;
                RadArgs a{}; a.world_size = 1; a.p = p; a.n_p = 5; a.t = t; a.n_t = 3;
                rc = rn->launch(&a, nullptr);
            }
            int e0 = RAD_OK, e1 = RAD_OK;
            {
                RadParam p[5] = { RAD_INT("M", form == KTQI_AQ_FORM_XB ? 8 : 2048), RAD_INT("K", K), RAD_INT("planes", np),
                                  RAD_STR("pre", "none"), RAD_STR("form", form_str) };
                RadTensor t[KTQI_AQ_N_OPD]{};
                t[KTQI_AQ_X] = tensor(dy, RAD_BF16, T, K);
                for (int i = 0; i < np; ++i) t[KTQI_AQ_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                t[KTQI_AQ_OUT] = tensor(dq0, out_dt, T, out_cols);
                RadArgs a{}; a.p = p; a.n_p = 5; a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
                e0 = RQ->launch(&a, nullptr);
            }
            if (!split) test_pin(KTQI_PIN_AQ_RES_SPLIT_OFF, 1);
            {
                RadParam p[11] = { RAD_INT("M", form == KTQI_AQ_FORM_XB ? 8 : 2048), RAD_INT("K", K), RAD_INT("planes", np),
                                   RAD_STR("pre", "rmsnorm"), f64p("eps", c.eps), f64p("wadd", c.wadd),
                                   RAD_STR("form", form_str),
                                   RAD_INT("res", 1), RAD_INT("post", 1), RAD_INT("scale", c.use_scl),
                                   f64p("post_eps", c.post_eps) };
                int np_arg = c.post_eps > 0.0 ? 11 : 10;
                RadTensor t[KTQI_AQ_N_OPD]{};
                t[KTQI_AQ_X] = tensor(x1, RAD_BF16, T, K);
                for (int i = 0; i < np; ++i) t[KTQI_AQ_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                t[KTQI_AQ_OUT] = tensor(dq1, out_dt, T, out_cols);
                t[KTQI_AQ_G] = tensor(dg, RAD_BF16, 1, K);
                t[KTQI_AQ_H] = tensor(c.hmode == 1 ? dh : c.hmode == 2 ? r1 : nullptr, RAD_BF16, T, K);
                t[KTQI_AQ_RES] = tensor(r1, RAD_BF16, T, K);
                t[KTQI_AQ_XO] = tensor(x1, RAD_BF16, T, K);
                t[KTQI_AQ_WPOST] = tensor(dwp, RAD_BF16, 1, K);
                if (c.use_scl) t[KTQI_AQ_SCALAR] = tensor(dscl, RAD_BF16, 1, 1);
                RadArgs a{}; a.p = p; a.n_p = np_arg; a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
                e1 = RQ->launch(&a, nullptr);
            }
            test_pin(KTQI_PIN_AQ_RES_SPLIT_OFF, 0);
            HIPCHECK(hipDeviceSynchronize());
            std::vector<uint8_t> q0((size_t)T * rb), q1((size_t)T * rb);
            std::vector<uint16_t> y((size_t)T * K), xa((size_t)T * K), xb((size_t)T * K), hh((size_t)T * K);
            HIPCHECK(hipMemcpy(q0.data(), dq0, q0.size(), hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(q1.data(), dq1, q1.size(), hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(y.data(), dy, y.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(xa.data(), x0, xa.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(xb.data(), x1, xb.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(hh.data(), c.hmode == 2 ? r1 : dh, hh.size() * 2, hipMemcpyDeviceToHost));
            long dq = 0, dx = 0, dhv = 0;
            for (size_t i = 0; i < q0.size(); ++i) dq += q0[i] != q1[i];
            for (size_t i = 0; i < xa.size(); ++i) dx += xa[i] != xb[i];
            if (c.hmode) for (size_t i = 0; i < y.size(); ++i) dhv += y[i] != hh[i];
            else for (size_t i = 0; i < hh.size(); ++i) dhv += hh[i] != 0xA5A5;
            const bool bad = rc != RAD_OK || e0 != RAD_OK || e1 != RAD_OK || dq || dx || dhv;
            std::printf("sandwich K %d T %4d p %d scl %d h %s %-4s %s: %ld plane, %ld x, %ld h differ%s\n",
                        K, T, np, c.use_scl, c.hmode == 2 ? "=res" : c.hmode ? "own " : "none",
                        form_str, split ? "split" : "1 wg ",
                        dq, dx, dhv, bad ? "  FAIL" : "");
            FAILS += bad; ++n;
            for (void* d : { x0, r0, x1, r1, dg, dwp, dscl, dy, dh, dq0, dq1 }) HIPCHECK(hipFree(d));
            for (void* d : ds) HIPCHECK(hipFree(d));
        }
    return n;
}

// ---- form xb: mad's decode GEMV reading the producer's rows
static int test_xb() {
    test_pin(KTQI_PIN_MAD_GEMV_T, 8);   // without aq too, the GEMV at every row count (by itself it stops at 1 / 2)
    struct Case { const char* name; int N, K; bool stacked; int plane, planes; };
    const Case cases[] = { { "gate_up", 34816, 5120, true, 1, 3 }, { "gdn_qkv", 10240, 5120, false, 0, 2 },
                           { "attn_k", 1024, 5120, false, 2, 3 }, { "down", 5120, 17408, false, 0, 1 },
                           { "kda_5p", 4096, 2560, false, 4, 5 }, { "kda_6p", 4096, 2560, true, 4, 6 } };
    int n = 0;
    for (const Case& c : cases)
        for (int T : { 1, 3, 8 })
            for (int xbf : { 1, 0 }) {
                const int m = T == 3 ? 66 : 42, K = c.K, N = c.N, np = c.planes;
                const int64_t pb = ktqi_aq_xb_plane_bytes(K), rb = ktqi_aq_xb_row_bytes(K, np), nkb = K / 128;
                const int64_t ld = T == 3 ? rb + 4096 : rb;   // padded rows (a buffer shared by several sites)
                RadEncoding e;
                ktqi_encoding_make(m, KTQI_CB_MAD, c.stacked, N, K, &e);
                const int W = ktqi_row_words(K, m);
                std::vector<uint32_t> rec((size_t)(N / 16) * W);
                for (auto& x : rec) x = rnd() ^ (rnd() << 16);
                char rt[16];
                ktqi_rate_str(m, rt);
                auto params = [&](bool with_aq) {
                    std::vector<RadParam> p = { RAD_INT("M", 8), RAD_INT("N", N), RAD_INT("K", K), RAD_STR("rate", rt),
                                                RAD_STR("codebook", "mad"), RAD_STR("act", "a8g128") };
                    if (with_aq) { p.push_back(RAD_INT("aq_plane", c.plane)); p.push_back(RAD_INT("aq_planes", np)); }
                    return p;
                };
                auto p0 = params(false);
                RadTensor pl = tensor(rec.data(), RAD_U32, N / 16, W);
                RadLayout L;
                int sel = KTQI_PLANE_RECORD;
                if (RA->layout(p0.data(), 6, KTQI_OPD_RECORD, &e, &sel, &pl, 1, &L) != RAD_OK) { std::printf("layout refused\n"); return ++FAILS, n; }
                std::vector<char> rl((size_t)L.bytes);
                RA->relayout(p0.data(), 6, KTQI_OPD_RECORD, &e, &sel, &pl, 1, rl.data(), L.bytes);
                std::vector<std::vector<uint16_t>> sv(np, std::vector<uint16_t>(K));
                for (auto& v : sv) for (auto& q : v) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
                std::vector<uint16_t> svh(N);
                for (auto& q : svh) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
                std::vector<uint16_t> xh((size_t)T * K);
                for (auto& q : xh) { float f = ((int)(rnd() & 0xFFFF) - 32768) / 8192.0f; q = xbf ? f2bf(f) : f2h(f); }
                void *drec = dput(rl.data(), rl.size()), *dx = dput(xh.data(), xh.size() * 2), *dsvh = dput(svh.data(), N * 2);
                std::vector<void*> ds(np);
                for (int i = 0; i < np; ++i) ds[i] = dput(sv[i].data(), K * 2);
                void *daq, *dy0, *dy1;
                HIPCHECK(hipMalloc(&daq, (size_t)T * ld));
                HIPCHECK(hipMalloc(&dy0, (size_t)T * N * 4));
                HIPCHECK(hipMalloc(&dy1, (size_t)T * N * 4));
                {   // ktqi_actq form xb against the reference
                    RadParam pq[4] = { RAD_INT("M", 8), RAD_INT("K", K), RAD_INT("planes", np), RAD_STR("form", "xb") };
                    RadTensor t[KTQI_AQ_N_OPD]{};
                    t[KTQI_AQ_X] = tensor(dx, xbf ? RAD_BF16 : RAD_F16, T, K);
                    for (int i = 0; i < np; ++i) t[KTQI_AQ_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                    t[KTQI_AQ_OUT] = tensor(daq, RAD_U8, T, ld);
                    RadArgs a{};
                    a.p = pq; a.n_p = 4; a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
                    if (RQ->launch(&a, nullptr) != RAD_OK) { std::printf("actq xb launch failed\n"); ++FAILS; }
                    HIPCHECK(hipDeviceSynchronize());
                    std::vector<uint8_t> got((size_t)T * ld);
                    HIPCHECK(hipMemcpy(got.data(), daq, got.size(), hipMemcpyDeviceToHost));
                    long bad = 0;
                    std::vector<int8_t> rq((size_t)T * K);
                    std::vector<float> rs((size_t)T * nkb);
                    for (int i = 0; i < np; ++i) {
                        ktqi_ref_actq(xh.data(), K, xbf, sv[i].data(), sv[i].data(), 1, T, K, 128, rq.data(), rs.data());
                        for (int r = 0; r < T; ++r) {
                            const uint8_t* g = got.data() + (size_t)r * ld + (size_t)i * pb;
                            const int8_t* q = &rq[(size_t)r * K];
                            for (int k = 0; k < K; ++k) { uint32_t v; std::memcpy(&v, g + 4 * k, 4); bad += v != (uint32_t)(uint8_t)q[k] * 0x01010101u; }
                            bad += std::memcmp(g + 4 * K, &rs[(size_t)r * nkb], nkb * 4) != 0;
                            for (int kb = 0; kb < nkb; ++kb)
                                for (int hh = 0; hh < 2; ++hh) {
                                    int sum = 0;
                                    for (int k = kb * 128; k < kb * 128 + 128; ++k) sum += ((k % 16) / 4) % 2 == hh ? q[k] : 0;
                                    int32_t b; std::memcpy(&b, g + 4 * K + 4 * nkb + 4 * (2 * kb + hh), 4);
                                    bad += b != 126 * sum;
                                }
                        }
                    }
                    std::printf("%-8s T %d x %-4s planes %d: actq xb rows differing from the reference %ld%s\n", c.name, T, xbf ? "bf16" : "f16",
                                np, bad, bad ? "  FAIL" : "");
                    FAILS += bad != 0; ++n;
                }
                auto dense = [&](bool with_aq, void* y) {
                    auto p = params(with_aq);
                    RadTensor t[7]{};
                    t[0] = tensor(dx, xbf ? RAD_BF16 : RAD_F16, T, K);
                    t[1] = tensor(drec, KTQI_DT_TILES, N / 16, W);
                    t[2] = tensor(ds[c.plane], RAD_F16, 1, K);
                    t[3] = tensor(dsvh, RAD_F16, N, 1);
                    t[4] = tensor(c.stacked ? ds[c.plane + 1] : nullptr, RAD_F16, 1, K);
                    t[5] = tensor(y, RAD_F32, T, N);
                    t[6] = tensor(with_aq ? daq : nullptr, RAD_U8, T, ld);
                    RadArgs a{};
                    a.p = p.data(); a.n_p = (int)p.size(); a.t = t; a.n_t = 7; a.world_size = 1;
                    const int64_t sb = RA->scratch(&a);
                    void* sc = nullptr;
                    if (sb > 0) HIPCHECK(hipMalloc(&sc, (size_t)sb));
                    HIPCHECK(hipMemset(sc, 0xA5, (size_t)sb));   // an aq launch must not read the scratch's rows
                    a.scratch = sc; a.scratch_bytes = sb;
                    const int rc = RA->launch(&a, nullptr);
                    HIPCHECK(hipDeviceSynchronize());
                    if (sc) HIPCHECK(hipFree(sc));
                    return rc;
                };
                const int r0 = dense(false, dy0), r1 = dense(true, dy1);
                std::vector<uint32_t> y0((size_t)T * N), y1((size_t)T * N);
                HIPCHECK(hipMemcpy(y0.data(), dy0, y0.size() * 4, hipMemcpyDeviceToHost));
                HIPCHECK(hipMemcpy(y1.data(), dy1, y1.size() * 4, hipMemcpyDeviceToHost));
                long diff = 0;
                for (size_t i = 0; i < y0.size(); ++i) diff += y0[i] != y1[i];
                std::printf("%-8s T %d x %-4s plane %d of %d: mad GEMV with aq (xb) vs quantising itself: %ld of %zu f32 outputs differ%s\n",
                            c.name, T, xbf ? "bf16" : "f16", c.plane, np, diff, y0.size(), (r0 || r1 || diff) ? "  FAIL" : "");
                FAILS += r0 != RAD_OK || r1 != RAD_OK || diff != 0; ++n;
                HIPCHECK(hipFree(drec)); HIPCHECK(hipFree(dx)); HIPCHECK(hipFree(dsvh)); HIPCHECK(hipFree(daq));
                HIPCHECK(hipFree(dy0)); HIPCHECK(hipFree(dy1));
                for (void* d : ds) HIPCHECK(hipFree(d));
            }
    test_pin(KTQI_PIN_MAD_GEMV_T, 0);
    return n;
}


// ---- --bench (w295): the decode band's producer sites timed back to back (us a launch over `reps` launches, null stream),
// beside an empty kernel's launch (the floor): pre rmsnorm + res at K 5120 with 3 / 2 planes (the GDN / attention and
// MLP norms), silu_mul at K 17408 (down's), form xb at 1 row; the same at 2048 rows (a prefill chunk, int8 planes) with the
// bytes moved once (x, res and xo, the planes) over the time.
__global__ static void bench_empty_kernel() {}
static void bench_sites(int reps) {
    struct C { const char* name; const char* pre; int K, planes, res, M; };
    const C cs[] = { { "rms3res", "rmsnorm", 5120, 3, 1, 1 }, { "rms2res", "rmsnorm", 5120, 2, 1, 1 },
                     { "rms3", "rmsnorm", 5120, 3, 0, 1 }, { "silu1", "silu_mul", 17408, 1, 0, 1 },
                     { "rms3res", "rmsnorm", 5120, 3, 1, 2048 }, { "rms2res", "rmsnorm", 5120, 2, 1, 2048 },
                     { "silu1", "silu_mul", 17408, 1, 0, 2048 } };
    hipEvent_t e0, e1;
    HIPCHECK(hipEventCreate(&e0)); HIPCHECK(hipEventCreate(&e1));
    {
        for (int i = 0; i < 100; ++i) bench_empty_kernel<<<1, 64>>>();
        HIPCHECK(hipEventRecord(e0, nullptr));
        for (int i = 0; i < reps; ++i) bench_empty_kernel<<<1, 64>>>();
        HIPCHECK(hipEventRecord(e1, nullptr)); HIPCHECK(hipEventSynchronize(e1));
        float ms = 0; HIPCHECK(hipEventElapsedTime(&ms, e0, e1));
        std::printf("bench empty: %.3f us a launch\n", 1e3 * ms / reps);
    }
    for (const C& c : cs) {
        const int K = c.K, np = c.planes, T = c.M, xw = std::strcmp(c.pre, "silu_mul") ? K : 2 * K;
        std::vector<uint16_t> xh((size_t)T * xw), rh((size_t)T * K);
        for (auto& q : xh) q = f2bf(((int)(rnd() & 0xFFFF) - 32768) / 16384.0f);
        for (auto& q : rh) q = f2bf(((int)(rnd() & 0xFFFF) - 32768) / 1e9f);   // tiny: x stays bounded over the reps
        std::vector<float> gain(K);
        for (auto& g : gain) g = ((int)(rnd() & 0xFFFF) - 32768) / 65536.0f;
        std::vector<uint16_t> sv(K);
        for (auto& q : sv) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
        void *dx = dput(xh.data(), xh.size() * 2), *dr = dput(rh.data(), rh.size() * 2), *dg = dput(gain.data(), (size_t)K * 4);
        void* ds = dput(sv.data(), (size_t)K * 2);
        const bool xb = T <= 8;   // the decode band's form xb, else the int8 planes (prefill)
        const int64_t rb = xb ? ktqi_aq_xb_row_bytes(K, np) : ktqi_aq_row_bytes(K, np);
        void* dq;
        HIPCHECK(hipMalloc(&dq, (size_t)T * rb));
        RadParam p[8] = { RAD_INT("M", xb ? 8 : 2048), RAD_INT("K", K), RAD_INT("planes", np), RAD_STR("pre", c.pre),
                          f64p("eps", 1e-6), f64p("wadd", 1.0), RAD_STR("form", xb ? "xb" : "int8"), RAD_INT("res", 1) };
        RadTensor t[KTQI_AQ_N_OPD]{};
        t[KTQI_AQ_X] = tensor(dx, RAD_BF16, T, xw);
        for (int i = 0; i < np; ++i) t[KTQI_AQ_S0 + i] = tensor(ds, RAD_F16, 1, K);
        t[KTQI_AQ_OUT] = tensor(dq, RAD_U8, T, rb);
        if (!std::strcmp(c.pre, "rmsnorm")) t[KTQI_AQ_G] = tensor(dg, RAD_F32, 1, K);
        if (c.res) { t[KTQI_AQ_RES] = tensor(dr, RAD_BF16, T, K); t[KTQI_AQ_XO] = tensor(dx, RAD_BF16, T, K); }
        RadArgs a{};
        a.p = p; a.n_p = c.res ? 8 : 7; a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
        int rc = 0;
        const int nr = T > 8 ? std::max(reps / 20, 20) : reps;
        for (int i = 0; i < (T > 8 ? 10 : 100); ++i) rc |= RQ->launch(&a, nullptr);
        HIPCHECK(hipEventRecord(e0, nullptr));
        for (int i = 0; i < nr; ++i) rc |= RQ->launch(&a, nullptr);
        HIPCHECK(hipEventRecord(e1, nullptr)); HIPCHECK(hipEventSynchronize(e1));
        float ms = 0; HIPCHECK(hipEventElapsedTime(&ms, e0, e1));
        const double us = 1e3 * ms / nr;
        const double bytes = (double)T * (2.0 * xw + (c.res ? 4.0 * K : 0.0) + (double)rb);   // x (+ res, xo) read / written once, the planes
        std::printf("bench %-8s K %5d planes %d res %d M %4d: %.3f us a launch, %.0f GB/s (x%s, planes)%s\n", c.name, K, np, c.res, T, us,
                    bytes / us * 1e-3, c.res ? " + res + xo" : "", rc ? "  (launch failed)" : "");
        HIPCHECK(hipFree(dx)); HIPCHECK(hipFree(dr)); HIPCHECK(hipFree(dg)); HIPCHECK(hipFree(ds)); HIPCHECK(hipFree(dq));
    }
}

// ---- ktqi_nt_prep: single-read multi-suh f16 rotation vs unfused ktqi_dense, byte for byte
// Tests Muse-Glimmer (q/gate 2048x6656, k 128x6656, v 256x6656) and stacked (4096x2560) across
// T in {1, 4, 16, 17, 64, 512}, bf16/f16 input, act=f16 and act=a8g128 (T=4,16), chain=0/1.
static int test_nt_prep() {
    if (!RF || !RP) { std::printf("nt_prep: SKIP (rows ktqi_gemm_nt / ktqi_nt_prep absent)\n"); return 0; }
    struct Case { const char* name; int N, K; bool stacked; int plane, planes; };
    const Case cases[] = {
        { "muse_q",   2048, 6656, false, 0, 4 },
        { "muse_k",    128, 6656, false, 2, 4 },
        { "muse_v",    256, 6656, false, 3, 4 },
        { "stk_6p",   4096, 2560, true,  4, 6 },
    };
    int n = 0;
    for (const Case& c : cases)
        for (int T : { 1, 4, 16, 17, 64, 512 })
            for (int xbf : { 1, 0 }) {
                if (T == 512 && !xbf) continue;   // keep runtime brisk while covering T2 prefill
                const int m = 48, K = c.K, N = c.N, np = c.planes;
                const int64_t ld = (T == 17) ? (int64_t)np * K + 128 : (int64_t)np * K;
                RadEncoding e;
                ktqi_encoding_make(m, KTQI_CB_MAD, c.stacked, N, K, &e);
                const int W = ktqi_row_words(K, m);
                std::vector<uint32_t> rec((size_t)(N / 16) * W);
                for (auto& x : rec) x = rnd() ^ (rnd() << 16);
                char rt[16];
                ktqi_rate_str(m, rt);
                RadParam p_lay[6] = { RAD_INT("M", 512), RAD_INT("N", N), RAD_INT("K", K),
                                      RAD_STR("rate", rt), RAD_STR("codebook", "mad"), RAD_STR("act", "f16") };
                RadTensor pl = tensor(rec.data(), RAD_U32, N / 16, W);
                RadLayout L;
                int sel = KTQI_PLANE_RECORD;
                if (RF->layout(p_lay, 6, KTQI_OPD_RECORD, &e, &sel, &pl, 1, &L) != RAD_OK) { ++FAILS; return n; }
                std::vector<char> rl((size_t)L.bytes);
                RF->relayout(p_lay, 6, KTQI_OPD_RECORD, &e, &sel, &pl, 1, rl.data(), L.bytes);
                std::vector<std::vector<uint16_t>> sv(np, std::vector<uint16_t>(K));
                for (auto& v : sv) for (auto& q : v) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
                std::vector<uint16_t> svh(N);
                for (auto& q : svh) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
                std::vector<uint16_t> xh((size_t)T * K);
                for (auto& q : xh) { float f = ((int)(rnd() & 0xFFFF) - 32768) / 8192.0f; q = xbf ? f2bf(f) : f2h(f); }
                void *drec = dput(rl.data(), rl.size()), *dx = dput(xh.data(), xh.size() * 2), *dsvh = dput(svh.data(), N * 2);
                std::vector<void*> ds(np);
                for (int i = 0; i < np; ++i) ds[i] = dput(sv[i].data(), K * 2);
                void *dpbuf, *dy0, *dy1;
                HIPCHECK(hipMalloc(&dpbuf, (size_t)T * ld * 2));
                HIPCHECK(hipMalloc(&dy0, (size_t)T * N * 2));
                HIPCHECK(hipMalloc(&dy1, (size_t)T * N * 2));
                HIPCHECK(hipMemset(dpbuf, 0xA5, (size_t)T * ld * 2));

                RadParam pp[4] = { RAD_INT("M", T), RAD_INT("K", K), RAD_INT("planes", np),
                                   RAD_INT("chain", T <= 64 ? 1 : 0) };
                RadTensor tp[KTQI_PREP_N_OPD]{};
                tp[KTQI_PREP_X] = tensor(dx, xbf ? RAD_BF16 : RAD_F16, T, K);
                for (int i = 0; i < np; ++i) tp[KTQI_PREP_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                tp[KTQI_PREP_OUT] = tensor(dpbuf, RAD_F16, T, ld);
                RadArgs ap{};
                ap.p = pp; ap.n_p = 4; ap.t = tp; ap.n_t = KTQI_PREP_N_OPD; ap.world_size = 1;
                const int rp_rc = RP->launch(&ap, nullptr);

                auto run_dense = [&](const RadKernelInfo* row, const char* act, bool use_prep, void* y) {
                    std::vector<RadParam> p = { RAD_INT("M", 512), RAD_INT("N", N), RAD_INT("K", K),
                                                RAD_STR("rate", rt), RAD_STR("codebook", "mad"), RAD_STR("act", act) };
                    if (use_prep) {
                        p.push_back(RAD_INT("aq_plane", c.plane));
                        p.push_back(RAD_INT("aq_planes", np));
                    }
                    RadTensor t[7]{};
                    t[0] = tensor(dx, xbf ? RAD_BF16 : RAD_F16, T, K);
                    t[1] = tensor(drec, KTQI_DT_TILES, N / 16, W);
                    t[2] = tensor(ds[c.plane], RAD_F16, 1, K);
                    t[3] = tensor(dsvh, RAD_F16, N, 1);
                    t[4] = tensor(c.stacked ? ds[c.plane + 1] : nullptr, RAD_F16, 1, K);
                    t[5] = tensor(y, RAD_BF16, T, N);
                    t[6] = tensor(use_prep ? dpbuf : nullptr, RAD_F16, T, ld);
                    RadArgs a{};
                    a.p = p.data(); a.n_p = (int)p.size(); a.t = t; a.n_t = 7; a.world_size = 1;
                    const int64_t sb = row->scratch(&a);
                    void* sc = nullptr;
                    if (sb > 0) HIPCHECK(hipMalloc(&sc, (size_t)sb));
                    if (sb > 0) HIPCHECK(hipMemset(sc, 0x5A, (size_t)sb));
                    a.scratch = sc; a.scratch_bytes = sb;
                    const int rc = row->launch(&a, nullptr);
                    HIPCHECK(hipDeviceSynchronize());
                    if (sc) HIPCHECK(hipFree(sc));
                    return rc;
                };

                const int r0 = run_dense(RF, "f16", false, dy0);
                const int r1 = run_dense(RF, "f16", true,  dy1);
                std::vector<uint16_t> y0((size_t)T * N), y1((size_t)T * N);
                HIPCHECK(hipMemcpy(y0.data(), dy0, y0.size() * 2, hipMemcpyDeviceToHost));
                HIPCHECK(hipMemcpy(y1.data(), dy1, y1.size() * 2, hipMemcpyDeviceToHost));
                long diff = 0;
                for (size_t i = 0; i < y0.size(); ++i) diff += y0[i] != y1[i];
                bool bad = rp_rc != RAD_OK || r0 != RAD_OK || r1 != RAD_OK || diff != 0;
                std::printf("nt_prep %-8s T %3d x %-4s p %d/%d f16: %ld/%zu differ%s\n",
                            c.name, T, xbf ? "bf16" : "f16", c.plane, np, diff, y0.size(), bad ? "  FAIL" : "");
                FAILS += bad; ++n;

                if ((T == 4 || T == 16) && xbf) {
                    const int a0 = run_dense(RA, "a8g128", false, dy0);
                    const int a1 = run_dense(RA, "a8g128", true,  dy1);
                    HIPCHECK(hipMemcpy(y0.data(), dy0, y0.size() * 2, hipMemcpyDeviceToHost));
                    HIPCHECK(hipMemcpy(y1.data(), dy1, y1.size() * 2, hipMemcpyDeviceToHost));
                    long adiff = 0;
                    for (size_t i = 0; i < y0.size(); ++i) adiff += y0[i] != y1[i];
                    bool abad = a0 != RAD_OK || a1 != RAD_OK || adiff != 0;
                    std::printf("nt_prep %-8s T %3d x bf16 p %d/%d a8g: %ld/%zu differ%s\n",
                                c.name, T, c.plane, np, adiff, y0.size(), abad ? "  FAIL" : "");
                    FAILS += abad; ++n;
                }

                HIPCHECK(hipFree(drec)); HIPCHECK(hipFree(dx)); HIPCHECK(hipFree(dsvh));
                HIPCHECK(hipFree(dpbuf)); HIPCHECK(hipFree(dy0)); HIPCHECK(hipFree(dy1));
                for (void* d : ds) HIPCHECK(hipFree(d));
            }
    return n;
}

// ---- form f16: ktqi_actq(form="f16") across none / rmsnorm / gelu_mul / silu_mul / swiglu_clamped / sigmoid_mul / sandwich
// at M in {2, 7, 14, 56}: byte-identical to ktqi_nt_prep on the pre stage's bf16 output and end-to-end ktqi_dense parity.
static int test_f16_form() {
    if (!RP || !RA) { std::printf("f16_form: SKIP (missing ktqi_nt_prep/ktqi_gemm_nt_a8)\n"); return 0; }
    struct FCase { const char* pre; int K, N, planes, plane; bool stacked, is_sw; };
    const FCase cases[] = {
        { "none",           3840, 2048, 3, 1, true,  false },
        { "rmsnorm",        3840, 2048, 3, 2, false, false },
        { "gelu_mul",       3840, 1024, 1, 0, false, false },
        { "silu_mul",       2048, 1024, 1, 0, false, false },
        { "swiglu_clamped", 2048, 1024, 1, 0, false, false },
        { "sigmoid_mul",    2048, 1024, 2, 0, true,  false },
        { "rmsnorm",        5376, 1024, 3, 1, true,  true  },
        { "rmsnorm",        6656, 1024, 2, 0, false, true  },
    };
    auto randf = []() -> float { return ((int)(rnd() & 0xFFFF) - 32768) / 16384.0f; };
    int n = 0;
    for (const FCase& c : cases)
        for (int T : { 2, 7, 14, 56 }) {
            const int K = c.K, N = c.N, np = c.planes, m = 48;
            const bool pair_x = !std::strcmp(c.pre, "gelu_mul") || !std::strcmp(c.pre, "silu_mul") ||
                                !std::strcmp(c.pre, "swiglu_clamped");
            const bool need_x2 = !std::strcmp(c.pre, "sigmoid_mul");
            const bool is_rms = !std::strcmp(c.pre, "rmsnorm");
            const int xw = pair_x ? 2 * K : K;
            const int64_t ld = ktqi_aq_f16_row_elems(K, np) + (T == 14 ? 16 : 0);
            std::vector<uint16_t> hx((size_t)T * xw), hx2((size_t)T * K), hres((size_t)T * K), hg(K), hwp(K), hscl(1);
            for (auto& v : hx) v = f2bf(randf());
            for (auto& v : hx2) v = f2bf(randf());
            for (auto& v : hres) v = f2bf(randf());
            for (auto& v : hg) v = f2bf(1.f + 0.2f * randf());
            for (auto& v : hwp) v = f2bf(1.f + 0.2f * randf());
            hscl[0] = f2bf(0.5f);
            std::vector<std::vector<uint16_t>> sv(np, std::vector<uint16_t>(K));
            for (auto& v : sv) for (auto& q : v) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
            std::vector<uint16_t> svh(N);
            for (auto& q : svh) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
            RadEncoding e;
            ktqi_encoding_make(m, KTQI_CB_MAD, c.stacked, N, K, &e);
            const int W = ktqi_row_words(K, m);
            std::vector<uint32_t> rec((size_t)(N / 16) * W);
            for (auto& x : rec) x = rnd() ^ (rnd() << 16);
            std::vector<RadParam> pd0 = { RAD_INT("M", 127), RAD_INT("N", N), RAD_INT("K", K), RAD_STR("rate", "3"),
                                          RAD_STR("codebook", "mad"), RAD_STR("act", "a8g128"), RAD_INT("int8_verify", 0) };
            RadTensor pl = tensor(rec.data(), RAD_U32, N / 16, W);
            RadLayout L;
            int sel = KTQI_PLANE_RECORD;
            if (RA->layout(pd0.data(), (int)pd0.size(), KTQI_OPD_RECORD, &e, &sel, &pl, 1, &L) != RAD_OK) {
                std::printf("f16_form layout refused\n"); ++FAILS; continue;
            }
            std::vector<char> rl((size_t)L.bytes);
            RA->relayout(pd0.data(), (int)pd0.size(), KTQI_OPD_RECORD, &e, &sel, &pl, 1, rl.data(), L.bytes);
            void *drec = dput(rl.data(), rl.size()), *dx = dput(hx.data(), hx.size() * 2), *dsvh = dput(svh.data(), N * 2);
            void *dx2 = dput(hx2.data(), hx2.size() * 2), *dres = dput(hres.data(), hres.size() * 2);
            void *dg = dput(hg.data(), hg.size() * 2), *dwp = dput(hwp.data(), hwp.size() * 2), *dscl = dput(hscl.data(), 2);
            std::vector<void*> ds(np);
            for (int i = 0; i < np; ++i) ds[i] = dput(sv[i].data(), K * 2);
            void *dh, *dxo, *df16_0, *df16_1, *dref, *dy0, *dy1;
            HIPCHECK(hipMalloc(&dh, (size_t)T * K * 2));
            HIPCHECK(hipMalloc(&dxo, (size_t)T * K * 2));
            HIPCHECK(hipMalloc(&df16_0, (size_t)T * ld * 2));
            HIPCHECK(hipMalloc(&df16_1, (size_t)T * ld * 2));
            HIPCHECK(hipMalloc(&dref, (size_t)T * ld * 2));
            HIPCHECK(hipMalloc(&dy0, (size_t)T * N * 2));
            HIPCHECK(hipMalloc(&dy1, (size_t)T * N * 2));
            HIPCHECK(hipMemset(df16_0, 0, (size_t)T * ld * 2));
            HIPCHECK(hipMemset(df16_1, 0, (size_t)T * ld * 2));
            HIPCHECK(hipMemset(dref, 0, (size_t)T * ld * 2));

            auto run_aq_f16 = [&](void* out_p, int chain) {
                std::vector<RadParam> pq = { RAD_INT("M", 127), RAD_INT("K", K), RAD_INT("planes", np),
                                             RAD_STR("pre", c.pre), RAD_STR("form", "f16"), RAD_INT("chain", chain) };
                if (is_rms) { pq.push_back(f64p("eps", 1e-6)); pq.push_back(f64p("wadd", 0.0)); }
                if (!std::strcmp(c.pre, "swiglu_clamped")) pq.push_back(f64p("limit", 20.0));
                if (c.is_sw) { pq.push_back(RAD_INT("res", 1)); pq.push_back(RAD_INT("post", 1)); pq.push_back(RAD_INT("scale", 1)); }
                RadTensor t[KTQI_AQ_N_OPD]{};
                t[KTQI_AQ_X] = tensor(dx, RAD_BF16, T, xw);
                for (int i = 0; i < np; ++i) t[KTQI_AQ_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                t[KTQI_AQ_OUT] = tensor(out_p, RAD_F16, T, ld);
                if (need_x2) t[KTQI_AQ_X2] = tensor(dx2, RAD_BF16, T, K);
                if (is_rms) t[KTQI_AQ_G] = tensor(dg, RAD_BF16, 1, K);
                if (std::strcmp(c.pre, "none") != 0) t[KTQI_AQ_H] = tensor(dh, RAD_BF16, T, K);
                if (c.is_sw) {
                    t[KTQI_AQ_RES] = tensor(dres, RAD_BF16, T, K);
                    t[KTQI_AQ_XO] = tensor(dxo, RAD_BF16, T, K);
                    t[KTQI_AQ_WPOST] = tensor(dwp, RAD_BF16, 1, K);
                    t[KTQI_AQ_SCALAR] = tensor(dscl, RAD_BF16, 1, 1);
                }
                RadArgs a{}; a.p = pq.data(); a.n_p = (int)pq.size(); a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
                return RQ->launch(&a, nullptr);
            };
            const int rc0 = run_aq_f16(df16_0, 0);
            const int rc1 = run_aq_f16(df16_1, 1);
            int rcp = RAD_OK;
            {
                RadParam pp[3] = { RAD_INT("M", 127), RAD_INT("K", K), RAD_INT("planes", np) };
                RadTensor t[KTQI_PREP_N_OPD]{};
                t[KTQI_PREP_X] = tensor(std::strcmp(c.pre, "none") ? dh : dx, RAD_BF16, T, K);
                for (int i = 0; i < np; ++i) t[KTQI_PREP_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                t[KTQI_PREP_OUT] = tensor(dref, RAD_F16, T, ld);
                RadArgs a{}; a.p = pp; a.n_p = 3; a.t = t; a.n_t = KTQI_PREP_N_OPD; a.world_size = 1;
                rcp = RP->launch(&a, nullptr);
            }
            HIPCHECK(hipDeviceSynchronize());
            std::vector<uint16_t> g0((size_t)T * ld), g1((size_t)T * ld), gr((size_t)T * ld);
            HIPCHECK(hipMemcpy(g0.data(), df16_0, g0.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(g1.data(), df16_1, g1.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(gr.data(), dref, gr.size() * 2, hipMemcpyDeviceToHost));
            long pdiff = 0, cdiff = 0;
            for (int r = 0; r < T; ++r)
                for (int col = 0; col < np * K; ++col) {
                    const size_t idx = (size_t)r * ld + col;
                    pdiff += g0[idx] != gr[idx];
                    cdiff += g0[idx] != g1[idx];
                }
            auto run_dense = [&](bool with_aq, void* y_out, int chain) {
                std::vector<RadParam> p = pd0;
                p.push_back(RAD_INT("chain", chain));
                if (with_aq) { p.push_back(RAD_INT("aq_plane", c.plane)); p.push_back(RAD_INT("aq_planes", np)); }
                RadTensor t[7]{};
                t[0] = tensor(std::strcmp(c.pre, "none") ? dh : dx, RAD_BF16, T, K);
                t[1] = tensor(drec, KTQI_DT_TILES, N / 16, W);
                t[2] = tensor(ds[c.plane], RAD_F16, 1, K);
                t[3] = tensor(dsvh, RAD_F16, N, 1);
                t[4] = tensor(c.stacked ? ds[c.plane + 1] : nullptr, RAD_F16, 1, K);
                t[5] = tensor(y_out, RAD_BF16, T, N);
                t[6] = tensor(with_aq ? df16_0 : nullptr, RAD_F16, T, ld);
                RadArgs a{}; a.p = p.data(); a.n_p = (int)p.size(); a.t = t; a.n_t = 7; a.world_size = 1;
                const int64_t sb = RA->scratch(&a);
                void* sc = nullptr;
                if (sb > 0) HIPCHECK(hipMalloc(&sc, (size_t)sb));
                a.scratch = sc; a.scratch_bytes = sb;
                const int rc = RA->launch(&a, nullptr);
                HIPCHECK(hipDeviceSynchronize());
                if (sc) HIPCHECK(hipFree(sc));
                return rc;
            };
            const int rd0 = run_dense(false, dy0, 0);
            const int rd1 = run_dense(true, dy1, 1);
            std::vector<uint16_t> y0((size_t)T * N), y1((size_t)T * N);
            HIPCHECK(hipMemcpy(y0.data(), dy0, y0.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(y1.data(), dy1, y1.size() * 2, hipMemcpyDeviceToHost));
            long ydiff = 0;
            for (size_t i = 0; i < y0.size(); ++i) ydiff += y0[i] != y1[i];
            const bool bad = rc0 != RAD_OK || rc1 != RAD_OK || rcp != RAD_OK || rd0 != RAD_OK || rd1 != RAD_OK ||
                             pdiff != 0 || cdiff != 0 || ydiff != 0;
            std::printf("f16_form %-14s%s K %4d T %2d p %d: prep_diff %ld chain_diff %ld dense_diff %ld%s\n",
                        c.pre, c.is_sw ? "+sw" : "   ", K, T, np, pdiff, cdiff, ydiff, bad ? "  FAIL" : "");
            FAILS += bad; ++n;
            for (void* d : { drec, dx, dsvh, dx2, dres, dg, dwp, dscl, dh, dxo, df16_0, df16_1, dref, dy0, dy1 })
                HIPCHECK(hipFree(d));
            for (void* d : ds) HIPCHECK(hipFree(d));
        }
    return n;
}

// ---- wave-ballot SSUH dedup (all_same, single-block diff + sv_prev reuse, all_diff) across ktqi_actq
// (f16/i8/xb, pre=none/rmsnorm) and ktqi_nt_prep, plus standalone K=6656 kSwCacheMaxK=8192 sandwich parity.
static int test_ssuh_dedup_and_k6656() {
    auto randf = []() -> float { return ((int)(rnd() & 0xFFFF) - 32768) / 16384.0f; };
    int n = 0;
    const int K = 6656, np = 4, nkb = K / 128;

    // 1. Wave-ballot SSUH dedup across all 3 patterns in ktqi_actq (f16, i8, xb; pre=none & rmsnorm) and ktqi_nt_prep.
    for (int pat = 0; pat < 3; ++pat) {
        std::vector<std::vector<uint16_t>> sv(np, std::vector<uint16_t>(K));
        for (int i = 0; i < np; ++i)
            for (auto& q : sv[i]) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
        if (pat == 0) {
            for (int i = 1; i < np; ++i) sv[i] = sv[0];
        } else if (pat == 1) {
            sv[1] = sv[0];
            sv[2] = sv[0];
            sv[2][17 * 128 + 37] ^= 0x8000u;   // flip sign on one lane in block 17 -> ballot != 0 only in block 17
            sv[3] = sv[2];                     // matches plane 2 everywhere -> exercises sv_prev reuse after mismatch
        }
        std::vector<void*> ds(np);
        for (int i = 0; i < np; ++i) ds[i] = dput(sv[i].data(), K * 2);
        std::vector<uint16_t> hg(K);
        for (auto& q : hg) q = f2bf(1.f + 0.2f * randf());
        void* dg = dput(hg.data(), K * 2);

        for (int T : { 1, 17, 64 }) {
            std::vector<uint16_t> hx((size_t)T * K);
            for (auto& q : hx) q = f2bf(randf());
            void* dx = dput(hx.data(), hx.size() * 2);

            for (int pre_rms : { 0, 1 })
                for (int form : { KTQI_AQ_FORM_I8, KTQI_AQ_FORM_XB, KTQI_AQ_FORM_F16 }) {
                    if (form == KTQI_AQ_FORM_XB && T > 8) continue;
                    const bool is_f16 = (form == KTQI_AQ_FORM_F16);
                    const char* fstr = form == KTQI_AQ_FORM_XB ? "xb" : is_f16 ? "f16" : "int8";
                    const int64_t rb = form == KTQI_AQ_FORM_XB ? ktqi_aq_xb_row_bytes(K, np)
                                     : is_f16                  ? ktqi_aq_f16_row_bytes(K, np)
                                                               : ktqi_aq_row_bytes(K, np);
                    const int64_t out_cols = is_f16 ? ktqi_aq_f16_row_elems(K, np) : rb;
                    const uint32_t out_dt = is_f16 ? RAD_F16 : RAD_U8;
                    void *dout = nullptr, *dh = nullptr;
                    HIPCHECK(hipMalloc(&dout, (size_t)T * rb));
                    HIPCHECK(hipMemset(dout, 0x5A, (size_t)T * rb));
                    if (pre_rms) {
                        HIPCHECK(hipMalloc(&dh, (size_t)T * K * 2));
                        HIPCHECK(hipMemset(dh, 0, (size_t)T * K * 2));
                    }
                    std::vector<RadParam> pq = { RAD_INT("M", T), RAD_INT("K", K), RAD_INT("planes", np),
                                                 RAD_STR("pre", pre_rms ? "rmsnorm" : "none"), RAD_STR("form", fstr) };
                    if (pre_rms) { pq.push_back(f64p("eps", 1e-6)); pq.push_back(f64p("wadd", 0.0)); }
                    RadTensor t[KTQI_AQ_N_OPD]{};
                    t[KTQI_AQ_X] = tensor(dx, RAD_BF16, T, K);
                    for (int i = 0; i < np; ++i) t[KTQI_AQ_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                    t[KTQI_AQ_OUT] = tensor(dout, out_dt, T, out_cols);
                    if (pre_rms) { t[KTQI_AQ_G] = tensor(dg, RAD_BF16, 1, K); t[KTQI_AQ_H] = tensor(dh, RAD_BF16, T, K); }
                    RadArgs a{}; a.p = pq.data(); a.n_p = (int)pq.size(); a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
                    const int rc = RQ->launch(&a, nullptr);
                    HIPCHECK(hipDeviceSynchronize());
                    std::vector<uint8_t> got((size_t)T * rb);
                    HIPCHECK(hipMemcpy(got.data(), dout, got.size(), hipMemcpyDeviceToHost));
                    std::vector<uint16_t> href = hx;
                    if (pre_rms) HIPCHECK(hipMemcpy(href.data(), dh, href.size() * 2, hipMemcpyDeviceToHost));
                    long diff = 0;
                    if (is_f16) {
                        std::vector<uint16_t> rot(128);
                        for (int r = 0; r < T; ++r)
                            for (int i = 0; i < np; ++i)
                                for (int kb = 0; kb < nkb; ++kb) {
                                    ktqi_ref_rotate128(&href[(size_t)r * K + kb * 128], 1, &sv[i][kb * 128], rot.data());
                                    diff += std::memcmp(got.data() + ((size_t)r * np * K + (size_t)i * K + kb * 128) * 2,
                                                        rot.data(), 256) != 0;
                                }
                    } else {
                        std::vector<int8_t> rq((size_t)T * K);
                        std::vector<float> rs((size_t)T * nkb);
                        const int64_t pb = ktqi_aq_xb_plane_bytes(K);
                        for (int i = 0; i < np; ++i) {
                            ktqi_ref_actq(href.data(), K, 1, sv[i].data(), sv[i].data(), 1, T, K, 128, rq.data(), rs.data());
                            for (int r = 0; r < T; ++r) {
                                if (form == KTQI_AQ_FORM_I8) {
                                    diff += std::memcmp(got.data() + (size_t)r * rb + (size_t)i * K, rq.data() + (size_t)r * K, K) != 0;
                                    diff += std::memcmp(got.data() + (size_t)r * rb + (size_t)np * K + (size_t)i * nkb * 4,
                                                        rs.data() + (size_t)r * nkb, nkb * 4) != 0;
                                } else {
                                    const uint8_t* g = got.data() + (size_t)r * rb + (size_t)i * pb;
                                    const int8_t* q = &rq[(size_t)r * K];
                                    for (int k = 0; k < K; ++k) {
                                        uint32_t v; std::memcpy(&v, g + 4 * k, 4);
                                        diff += v != (uint32_t)(uint8_t)q[k] * 0x01010101u;
                                    }
                                    diff += std::memcmp(g + 4 * K, &rs[(size_t)r * nkb], nkb * 4) != 0;
                                    for (int kb = 0; kb < nkb; ++kb)
                                        for (int hh = 0; hh < 2; ++hh) {
                                            int sum = 0;
                                            for (int k = kb * 128; k < kb * 128 + 128; ++k) sum += ((k % 16) / 4) % 2 == hh ? q[k] : 0;
                                            int32_t b; std::memcpy(&b, g + 4 * K + 4 * nkb + 4 * (2 * kb + hh), 4);
                                            diff += b != 126 * sum;
                                        }
                                }
                            }
                        }
                    }
                    const bool bad = rc != RAD_OK || diff != 0;
                    std::printf("ssuh_dedup pat %d %-7s %-4s T %2d: %ld differ%s\n", pat, pre_rms ? "rmsnorm" : "none",
                                fstr, T, diff, bad ? "  FAIL" : "");
                    FAILS += bad; ++n;
                    HIPCHECK(hipFree(dout));
                    if (dh) HIPCHECK(hipFree(dh));
                }

            // ktqi_nt_prep (chain=0 and chain=1) vs host rotate128
            if (RP) {
                void *dp0 = nullptr, *dp1 = nullptr;
                const size_t bytes = (size_t)T * np * K * 2;
                HIPCHECK(hipMalloc(&dp0, bytes));
                HIPCHECK(hipMalloc(&dp1, bytes));
                auto run_prep = [&](void* out_p, int ch) {
                    RadParam pp[4] = { RAD_INT("M", T), RAD_INT("K", K), RAD_INT("planes", np), RAD_INT("chain", ch) };
                    RadTensor tp[KTQI_PREP_N_OPD]{};
                    tp[KTQI_PREP_X] = tensor(dx, RAD_BF16, T, K);
                    for (int i = 0; i < np; ++i) tp[KTQI_PREP_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                    tp[KTQI_PREP_OUT] = tensor(out_p, RAD_F16, T, np * K);
                    RadArgs ap{}; ap.p = pp; ap.n_p = 4; ap.t = tp; ap.n_t = KTQI_PREP_N_OPD; ap.world_size = 1;
                    return RP->launch(&ap, nullptr);
                };
                const int rc0 = run_prep(dp0, 0), rc1 = run_prep(dp1, 1);
                HIPCHECK(hipDeviceSynchronize());
                std::vector<uint8_t> g0(bytes), g1(bytes);
                HIPCHECK(hipMemcpy(g0.data(), dp0, bytes, hipMemcpyDeviceToHost));
                HIPCHECK(hipMemcpy(g1.data(), dp1, bytes, hipMemcpyDeviceToHost));
                long diff = (g0 != g1) ? 1 : 0;
                std::vector<uint16_t> rot(128);
                for (int r = 0; r < T; ++r)
                    for (int i = 0; i < np; ++i)
                        for (int kb = 0; kb < nkb; ++kb) {
                            ktqi_ref_rotate128(&hx[(size_t)r * K + kb * 128], 1, &sv[i][kb * 128], rot.data());
                            diff += std::memcmp(g0.data() + ((size_t)r * np * K + (size_t)i * K + kb * 128) * 2,
                                                rot.data(), 256) != 0;
                        }
                const bool bad = rc0 != RAD_OK || rc1 != RAD_OK || diff != 0;
                std::printf("ssuh_dedup pat %d nt_prep T %2d: %ld differ%s\n", pat, T, diff, bad ? "  FAIL" : "");
                FAILS += bad; ++n;
                HIPCHECK(hipFree(dp0)); HIPCHECK(hipFree(dp1));
            }
            HIPCHECK(hipFree(dx));
        }
        HIPCHECK(hipFree(dg));
        for (void* d : ds) HIPCHECK(hipFree(d));
    }

    // 2. Standalone K=6656 sandwich norm (kSwCacheMaxK=8192 LDS-cached path): split vs unsplit and chain=0 vs chain=1.
    for (int T : { 1, 4, 8, 16, 129 }) {
        const int form = T <= 4 ? KTQI_AQ_FORM_XB : (T <= 16 ? KTQI_AQ_FORM_F16 : KTQI_AQ_FORM_I8);
        const bool is_f16 = (form == KTQI_AQ_FORM_F16);
        const char* fstr = form == KTQI_AQ_FORM_XB ? "xb" : is_f16 ? "f16" : "int8";
        const int pcnt = 3;
        const int64_t rb = form == KTQI_AQ_FORM_XB ? ktqi_aq_xb_row_bytes(K, pcnt)
                         : is_f16                  ? ktqi_aq_f16_row_bytes(K, pcnt)
                                                   : ktqi_aq_row_bytes(K, pcnt);
        const int64_t out_cols = is_f16 ? ktqi_aq_f16_row_elems(K, pcnt) : rb;
        const uint32_t out_dt = is_f16 ? RAD_F16 : RAD_U8;
        std::vector<uint16_t> hx((size_t)T * K), hr((size_t)T * K), hg(K), hwp(K);
        for (auto& v : hx) v = f2bf(randf());
        for (auto& v : hr) v = f2bf(randf() * 0.25f);
        for (auto& v : hg) v = f2bf(1.f + 0.2f * randf());
        for (auto& v : hwp) v = f2bf(1.f + 0.2f * randf());
        std::vector<std::vector<uint16_t>> sv(pcnt, std::vector<uint16_t>(K));
        for (auto& q : sv[0]) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
        sv[1] = sv[0];
        for (auto& q : sv[2]) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
        void *dg = dput(hg.data(), K * 2), *dwp = dput(hwp.data(), K * 2);
        std::vector<void*> ds(pcnt);
        for (int i = 0; i < pcnt; ++i) ds[i] = dput(sv[i].data(), K * 2);
        auto run_sw = [&](bool split_off, int chain, std::vector<uint8_t>& q_out, std::vector<uint16_t>& xo_out,
                          std::vector<uint16_t>& h_out) {
            void *dx = dput(hx.data(), hx.size() * 2), *dr = dput(hr.data(), hr.size() * 2);
            void *dh = nullptr, *dq = nullptr;
            HIPCHECK(hipMalloc(&dh, (size_t)T * K * 2));
            HIPCHECK(hipMalloc(&dq, (size_t)T * rb));
            HIPCHECK(hipMemset(dh, 0, (size_t)T * K * 2));
            HIPCHECK(hipMemset(dq, 0, (size_t)T * rb));
            test_pin(KTQI_PIN_AQ_RES_SPLIT_OFF, split_off ? 1 : 0);
            RadParam p[11] = { RAD_INT("M", T), RAD_INT("K", K), RAD_INT("planes", pcnt),
                               RAD_STR("pre", "rmsnorm"), f64p("eps", 1e-5), f64p("wadd", 1.0),
                               RAD_STR("form", fstr), RAD_INT("res", 1), RAD_INT("post", 1),
                               f64p("post_eps", 1e-8), RAD_INT("chain", chain) };
            RadTensor t[KTQI_AQ_N_OPD]{};
            t[KTQI_AQ_X] = tensor(dx, RAD_BF16, T, K);
            for (int i = 0; i < pcnt; ++i) t[KTQI_AQ_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
            t[KTQI_AQ_OUT] = tensor(dq, out_dt, T, out_cols);
            t[KTQI_AQ_G] = tensor(dg, RAD_BF16, 1, K);
            t[KTQI_AQ_H] = tensor(dh, RAD_BF16, T, K);
            t[KTQI_AQ_RES] = tensor(dr, RAD_BF16, T, K);
            t[KTQI_AQ_XO] = tensor(dx, RAD_BF16, T, K);
            t[KTQI_AQ_WPOST] = tensor(dwp, RAD_BF16, 1, K);
            RadArgs a{}; a.p = p; a.n_p = 11; a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
            const int rc = RQ->launch(&a, nullptr);
            test_pin(KTQI_PIN_AQ_RES_SPLIT_OFF, 0);
            HIPCHECK(hipDeviceSynchronize());
            q_out.resize((size_t)T * rb);
            xo_out.resize((size_t)T * K);
            h_out.resize((size_t)T * K);
            HIPCHECK(hipMemcpy(q_out.data(), dq, q_out.size(), hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(xo_out.data(), dx, xo_out.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(h_out.data(), dh, h_out.size() * 2, hipMemcpyDeviceToHost));
            for (void* d : { dx, dr, dh, dq }) HIPCHECK(hipFree(d));
            return rc;
        };
        std::vector<uint8_t> qs, qu, qc;
        std::vector<uint16_t> xos, xou, xoc, hs, hu, hc;
        const int rcs = run_sw(false, 0, qs, xos, hs);
        const int rcu = run_sw(true,  0, qu, xou, hu);
        const int rcc = run_sw(false, T <= 128 ? 1 : 0, qc, xoc, hc);
        const bool bad = rcs != RAD_OK || rcu != RAD_OK || rcc != RAD_OK ||
                         qs != qu || xos != xou || hs != hu ||
                         qs != qc || xos != xoc || hs != hc;
        std::printf("sandwich_k6656 T %3d %-4s (kSwCacheMaxK=8192): %s\n", T, fstr, bad ? "FAIL" : "ok");
        FAILS += bad; ++n;
        HIPCHECK(hipFree(dg)); HIPCHECK(hipFree(dwp));
        for (void* d : ds) HIPCHECK(hipFree(d));
    }
    return n;
}

// ---- ktqi_nt_prep fused pre-stages (none/rmsnorm/res/sandwich/gelu_mul/silu_mul/swiglu_clamped/sigmoid_mul)
// across 1..6 planes, M in {1, 4, 16, 17, 64, 512}, chain=0/1 (M<=64), padded stride, optional h,
// and end-to-end 3-sibling ktqi_dense(act="f16") byte-exact parity.
static int test_nt_prep_fused() {
    if (!RF || !RP || !RQ) { std::printf("nt_prep_fused: SKIP (missing ktqi rows)\n"); return 0; }
    struct FCase { const char* pre; int K, planes; bool stacked, res, post, scale, hout; double limit; };
    const FCase cases[] = {
        { "rmsnorm",        3840, 3, false, false, false, false, false, 0.0 },
        { "rmsnorm",        3840, 3, false, false, false, false, true,  0.0 },
        { "rmsnorm",        5376, 3, false, true,  false, false, true,  0.0 },
        { "rmsnorm",        5376, 3, false, true,  true,  true,  false, 0.0 },
        { "rmsnorm",        6656, 4, false, true,  true,  false, true,  0.0 },
        { "rmsnorm",        6656, 2, true,  true,  true,  false, false, 0.0 },
        { "gelu_mul",       2560, 1, false, false, false, false, true,  0.0 },
        { "silu_mul",       2560, 2, true,  false, false, false, false, 0.0 },
        { "swiglu_clamped", 2048, 1, false, false, false, false, true,  7.5 },
        { "sigmoid_mul",    2048, 6, true,  false, false, false, true,  0.0 },
    };
    auto randf = []() -> float { return ((int)(rnd() & 0xFFFF) - 32768) / 16384.0f; };
    int n = 0;
    for (const FCase& c : cases) {
        const int K = c.K, np = c.planes;
        const bool pair_x = !std::strcmp(c.pre, "gelu_mul") || !std::strcmp(c.pre, "silu_mul") ||
                            !std::strcmp(c.pre, "swiglu_clamped");
        const bool need_x2 = !std::strcmp(c.pre, "sigmoid_mul");
        const bool is_rms = !std::strcmp(c.pre, "rmsnorm");
        const int xw = pair_x ? 2 * K : K;

        for (int T : { 1, 4, 16, 17, 64, 512 }) {
            if (T == 512 && (c.pre[0] == 'g' || c.pre[0] == 's') && c.planes > 2) continue;
            const int64_t ld = ktqi_prep_row_elems(K, np) + (T == 17 ? 128 : 0);
            std::vector<uint16_t> hx((size_t)T * xw), hx2((size_t)T * K), hres((size_t)T * K), hg(K), hwp(K), hscl(1);
            for (auto& v : hx) v = f2bf(randf());
            for (auto& v : hx2) v = f2bf(randf());
            for (auto& v : hres) v = f2bf(randf() * 0.5f);
            for (auto& v : hg) v = f2bf(1.0f + 0.2f * randf());
            for (auto& v : hwp) v = f2bf(1.0f + 0.2f * randf());
            hscl[0] = f2bf(0.5f);
            std::vector<std::vector<uint16_t>> sv(np, std::vector<uint16_t>(K));
            for (auto& v : sv) for (auto& q : v) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));

            void *dx0 = dput(hx.data(), hx.size() * 2), *dx1 = dput(hx.data(), hx.size() * 2);
            void *dx_ref = dput(hx.data(), hx.size() * 2);
            void *dx2 = dput(hx2.data(), hx2.size() * 2), *dres = dput(hres.data(), hres.size() * 2);
            void *dg = dput(hg.data(), hg.size() * 2), *dwp = dput(hwp.data(), hwp.size() * 2);
            void *dscl = dput(hscl.data(), 2);
            std::vector<void*> ds(np);
            for (int i = 0; i < np; ++i) ds[i] = dput(sv[i].data(), K * 2);

            void *dh0, *dh1, *dh_ref, *dq_ref, *dp0, *dp1, *dp_ref;
            HIPCHECK(hipMalloc(&dh0, (size_t)T * K * 2));
            HIPCHECK(hipMalloc(&dh1, (size_t)T * K * 2));
            HIPCHECK(hipMalloc(&dh_ref, (size_t)T * K * 2));
            HIPCHECK(hipMalloc(&dq_ref, (size_t)T * ktqi_aq_row_bytes(K, 1)));
            HIPCHECK(hipMalloc(&dp0, (size_t)T * ld * 2));
            HIPCHECK(hipMalloc(&dp1, (size_t)T * ld * 2));
            HIPCHECK(hipMalloc(&dp_ref, (size_t)T * ld * 2));
            HIPCHECK(hipMemset(dh0, 0xA5, (size_t)T * K * 2));
            HIPCHECK(hipMemset(dh1, 0xA5, (size_t)T * K * 2));
            HIPCHECK(hipMemset(dh_ref, 0, (size_t)T * K * 2));
            HIPCHECK(hipMemset(dp0, 0, (size_t)T * ld * 2));
            HIPCHECK(hipMemset(dp1, 0, (size_t)T * ld * 2));
            HIPCHECK(hipMemset(dp_ref, 0, (size_t)T * ld * 2));

            auto run_prep_fused = [&](void* x_p, void* h_p, void* out_p, int chain) {
                std::vector<RadParam> p = { RAD_INT("M", T), RAD_INT("K", K), RAD_INT("planes", np),
                                            RAD_STR("pre", c.pre), RAD_INT("chain", chain) };
                if (is_rms) { p.push_back(f64p("eps", 1e-6)); p.push_back(f64p("wadd", 0.0)); }
                if (!std::strcmp(c.pre, "swiglu_clamped")) p.push_back(f64p("limit", c.limit));
                if (c.res) p.push_back(RAD_INT("res", 1));
                if (c.post) { p.push_back(RAD_INT("post", 1)); p.push_back(f64p("post_eps", 1e-8)); }
                if (c.scale) p.push_back(RAD_INT("scale", 1));
                RadTensor t[KTQI_PREP_N_OPD]{};
                t[KTQI_PREP_X] = tensor(x_p, RAD_BF16, T, xw);
                for (int i = 0; i < np; ++i) t[KTQI_PREP_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                t[KTQI_PREP_OUT] = tensor(out_p, RAD_F16, T, ld);
                if (need_x2) t[KTQI_PREP_X2] = tensor(dx2, RAD_BF16, T, K);
                if (is_rms) t[KTQI_PREP_G] = tensor(dg, RAD_BF16, 1, K);
                if (c.hout) t[KTQI_PREP_H] = tensor(h_p, RAD_BF16, T, K);
                if (c.res) { t[KTQI_PREP_RES] = tensor(dres, RAD_BF16, T, K); t[KTQI_PREP_XO] = tensor(x_p, RAD_BF16, T, K); }
                if (c.post) t[KTQI_PREP_WPOST] = tensor(dwp, RAD_BF16, 1, K);
                if (c.scale) t[KTQI_PREP_SCALAR] = tensor(dscl, RAD_BF16, 1, 1);
                RadArgs a{}; a.p = p.data(); a.n_p = (int)p.size(); a.t = t; a.n_t = KTQI_PREP_N_OPD; a.world_size = 1;
                return RP->launch(&a, nullptr);
            };
            const int rc0 = run_prep_fused(dx0, dh0, dp0, 0);
            const int rc1 = (T <= 64) ? run_prep_fused(dx1, dh1, dp1, 1) : RAD_OK;

            /* Two-step reference: ktqi_actq produces bf16 dh_ref (+ dx_ref when res=1), then plain ktqi_nt_prep on dh_ref. */
            int rcr0 = RAD_OK, rcr1 = RAD_OK;
            {
                std::vector<RadParam> p = { RAD_INT("M", T), RAD_INT("K", K), RAD_INT("planes", 1),
                                            RAD_STR("pre", c.pre), RAD_STR("form", "int8") };
                if (is_rms) { p.push_back(f64p("eps", 1e-6)); p.push_back(f64p("wadd", 0.0)); }
                if (!std::strcmp(c.pre, "swiglu_clamped")) p.push_back(f64p("limit", c.limit));
                if (c.res) p.push_back(RAD_INT("res", 1));
                if (c.post) { p.push_back(RAD_INT("post", 1)); p.push_back(f64p("post_eps", 1e-8)); }
                if (c.scale) p.push_back(RAD_INT("scale", 1));
                RadTensor t[KTQI_AQ_N_OPD]{};
                t[KTQI_AQ_X] = tensor(dx_ref, RAD_BF16, T, xw);
                t[KTQI_AQ_S0] = tensor(ds[0], RAD_F16, 1, K);
                t[KTQI_AQ_OUT] = tensor(dq_ref, RAD_U8, T, ktqi_aq_row_bytes(K, 1));
                if (need_x2) t[KTQI_AQ_X2] = tensor(dx2, RAD_BF16, T, K);
                if (is_rms) t[KTQI_AQ_G] = tensor(dg, RAD_BF16, 1, K);
                t[KTQI_AQ_H] = tensor(dh_ref, RAD_BF16, T, K);
                if (c.res) { t[KTQI_AQ_RES] = tensor(dres, RAD_BF16, T, K); t[KTQI_AQ_XO] = tensor(dx_ref, RAD_BF16, T, K); }
                if (c.post) t[KTQI_AQ_WPOST] = tensor(dwp, RAD_BF16, 1, K);
                if (c.scale) t[KTQI_AQ_SCALAR] = tensor(dscl, RAD_BF16, 1, 1);
                RadArgs a{}; a.p = p.data(); a.n_p = (int)p.size(); a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
                rcr0 = RQ->launch(&a, nullptr);
                RadParam pp[3] = { RAD_INT("M", T), RAD_INT("K", K), RAD_INT("planes", np) };
                RadTensor tp[KTQI_PREP_N_OPD]{};
                tp[KTQI_PREP_X] = tensor(dh_ref, RAD_BF16, T, K);
                for (int i = 0; i < np; ++i) tp[KTQI_PREP_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                tp[KTQI_PREP_OUT] = tensor(dp_ref, RAD_F16, T, ld);
                RadArgs ap{}; ap.p = pp; ap.n_p = 3; ap.t = tp; ap.n_t = KTQI_PREP_N_OPD; ap.world_size = 1;
                rcr1 = RP->launch(&ap, nullptr);
            }
            HIPCHECK(hipDeviceSynchronize());

            std::vector<uint16_t> g0((size_t)T * ld), g1((size_t)T * ld), gr((size_t)T * ld);
            std::vector<uint16_t> h0((size_t)T * K), hr((size_t)T * K), xo0((size_t)T * K), xor_((size_t)T * K);
            HIPCHECK(hipMemcpy(g0.data(), dp0, g0.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(g1.data(), dp1, g1.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(gr.data(), dp_ref, gr.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(h0.data(), dh0, h0.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(hr.data(), dh_ref, hr.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(xo0.data(), dx0, xo0.size() * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(xor_.data(), dx_ref, xor_.size() * 2, hipMemcpyDeviceToHost));

            long pdiff = 0, cdiff = 0, hdiff = 0, xdiff = 0;
            for (int r = 0; r < T; ++r)
                for (int col = 0; col < np * K; ++col) {
                    const size_t idx = (size_t)r * ld + col;
                    pdiff += g0[idx] != gr[idx];
                    if (T <= 64) cdiff += g0[idx] != g1[idx];
                }
            if (c.hout) for (size_t i = 0; i < h0.size(); ++i) hdiff += h0[i] != hr[i];
            else        for (size_t i = 0; i < h0.size(); ++i) hdiff += h0[i] != 0xA5A5;
            if (c.res)  for (size_t i = 0; i < xo0.size(); ++i) xdiff += xo0[i] != xor_[i];

            long ddiff = 0;
            if (!c.hout && is_rms && c.res && c.post && (T == 1 || T == 16 || T == 512)) {
                /* End-to-end multi-sibling ktqi_dense parity across all planes of dp0 vs unshared on dh_ref. */
                for (int pi = 0; pi < (c.stacked ? np - 1 : np); pi += (c.stacked ? 2 : 1)) {
                    const int N = 256, m = 48;
                    RadEncoding e;
                    ktqi_encoding_make(m, KTQI_CB_MAD, c.stacked ? 1 : 0, N, K, &e);
                    const int W = ktqi_row_words(K, m);
                    std::vector<uint32_t> rec((size_t)(N / 16) * W);
                    for (auto& x : rec) x = rnd() ^ (rnd() << 16);
                    RadParam p_lay[6] = { RAD_INT("M", 512), RAD_INT("N", N), RAD_INT("K", K),
                                          RAD_STR("rate", "3"), RAD_STR("codebook", "mad"), RAD_STR("act", "f16") };
                    RadTensor pl = tensor(rec.data(), RAD_U32, N / 16, W);
                    RadLayout L; int sel = KTQI_PLANE_RECORD;
                    RF->layout(p_lay, 6, KTQI_OPD_RECORD, &e, &sel, &pl, 1, &L);
                    std::vector<char> rl((size_t)L.bytes);
                    RF->relayout(p_lay, 6, KTQI_OPD_RECORD, &e, &sel, &pl, 1, rl.data(), L.bytes);
                    std::vector<uint16_t> svh(N);
                    for (auto& q : svh) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
                    void *drec = dput(rl.data(), rl.size()), *dsvh = dput(svh.data(), N * 2);
                    void *dy0, *dy1;
                    HIPCHECK(hipMalloc(&dy0, (size_t)T * N * 2));
                    HIPCHECK(hipMalloc(&dy1, (size_t)T * N * 2));
                    auto run_d = [&](bool shared, void* y) {
                        std::vector<RadParam> p = { RAD_INT("M", 512), RAD_INT("N", N), RAD_INT("K", K),
                                                    RAD_STR("rate", "3"), RAD_STR("codebook", "mad"), RAD_STR("act", "f16") };
                        if (shared) { p.push_back(RAD_INT("aq_plane", pi)); p.push_back(RAD_INT("aq_planes", np)); }
                        RadTensor t[7]{};
                        t[0] = tensor(dh_ref, RAD_BF16, T, K);
                        t[1] = tensor(drec, KTQI_DT_TILES, N / 16, W);
                        t[2] = tensor(ds[pi], RAD_F16, 1, K);
                        t[3] = tensor(dsvh, RAD_F16, N, 1);
                        t[4] = tensor(c.stacked ? ds[pi + 1] : nullptr, RAD_F16, 1, K);
                        t[5] = tensor(y, RAD_BF16, T, N);
                        t[6] = tensor(shared ? dp0 : nullptr, RAD_F16, T, ld);
                        RadArgs a{}; a.p = p.data(); a.n_p = (int)p.size(); a.t = t; a.n_t = 7; a.world_size = 1;
                        const int64_t sb = RF->scratch(&a);
                        void* sc = nullptr;
                        if (sb > 0) HIPCHECK(hipMalloc(&sc, (size_t)sb));
                        a.scratch = sc; a.scratch_bytes = sb;
                        const int rc = RF->launch(&a, nullptr);
                        HIPCHECK(hipDeviceSynchronize());
                        if (sc) HIPCHECK(hipFree(sc));
                        return rc;
                    };
                    if (run_d(false, dy0) != RAD_OK || run_d(true, dy1) != RAD_OK) ++ddiff;
                    std::vector<uint16_t> y0((size_t)T * N), y1((size_t)T * N);
                    HIPCHECK(hipMemcpy(y0.data(), dy0, y0.size() * 2, hipMemcpyDeviceToHost));
                    HIPCHECK(hipMemcpy(y1.data(), dy1, y1.size() * 2, hipMemcpyDeviceToHost));
                    for (size_t i = 0; i < y0.size(); ++i) ddiff += y0[i] != y1[i];
                    HIPCHECK(hipFree(drec)); HIPCHECK(hipFree(dsvh)); HIPCHECK(hipFree(dy0)); HIPCHECK(hipFree(dy1));
                }
            }

            const bool bad = rc0 != RAD_OK || rc1 != RAD_OK || rcr0 != RAD_OK || rcr1 != RAD_OK ||
                             pdiff != 0 || cdiff != 0 || hdiff != 0 || xdiff != 0 || ddiff != 0;
            std::printf("nt_prep_fused %-14s r%d p%d s%d h%d stk%d K%4d T%3d np%d: "
                        "prep=%ld chain=%ld h=%ld xo=%ld dense=%ld%s\n",
                        c.pre, (int)c.res, (int)c.post, (int)c.scale, (int)c.hout, (int)c.stacked, K, T, np,
                        pdiff, cdiff, hdiff, xdiff, ddiff, bad ? "  FAIL" : "");
            FAILS += bad; ++n;
            for (void* d : { dx0, dx1, dx_ref, dx2, dres, dg, dwp, dscl, dh0, dh1, dh_ref, dq_ref, dp0, dp1, dp_ref })
                HIPCHECK(hipFree(d));
            for (void* d : ds) HIPCHECK(hipFree(d));
        }
    }
    return n;
}

__global__ static void bench_sandwich_bf16_kernel(uint16_t* x, const uint16_t* res, const uint16_t* g,
                                                const uint16_t* wp, uint16_t* h, int T, int K) {
    const int row = (int)blockIdx.x;
    if (row >= T) return;
    const int tid = (int)threadIdx.x;
    const int base = row * K;
    __shared__ float s_sum[1024];
    float sq0 = 0.0f;
    for (int k = tid; k < K; k += (int)blockDim.x) {
        const float v = ref_bf2f(res[base + k]);
        sq0 += v * v;
    }
    s_sum[tid] = sq0;
    __syncthreads();
    for (int st = (int)blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) s_sum[tid] += s_sum[tid + st];
        __syncthreads();
    }
    const float inv0 = rsqrtf(s_sum[0] / (float)K + 1e-8f);
    float sq1 = 0.0f;
    for (int k = tid; k < K; k += (int)blockDim.x) {
        const float xr = ref_bf2f(x[base + k]) + ref_bf2f(res[base + k]) * inv0 * (1.0f + ref_bf2f(wp[k]));
        const uint16_t xb = ref_f2bf(xr);
        x[base + k] = xb;
        const float xf = ref_bf2f(xb);
        sq1 += xf * xf;
    }
    s_sum[tid] = sq1;
    __syncthreads();
    for (int st = (int)blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) s_sum[tid] += s_sum[tid + st];
        __syncthreads();
    }
    const float inv1 = rsqrtf(s_sum[0] / (float)K + 1e-6f);
    for (int k = tid; k < K; k += (int)blockDim.x) {
        const float v = ref_bf2f(x[base + k]) * inv1 * (1.0f + ref_bf2f(g[k]));
        h[base + k] = ref_f2bf(v);
    }
}

// ---- --bench-prep: compare fused shared ktqi_nt_prep + 3/4 ktqi_dense projections vs unfused
// BF16 sandwich norm + unshared ktqi_dense across M in {1, 4, 16, 64, 128, 512} on RDNA 4.
static void bench_nt_prep_fused(int reps) {
    if (!RF || !RP || !RQ) { std::printf("bench-prep: SKIP (missing ktqi rows)\n"); return; }
    struct Shape { const char* name; int K, planes; int N[4]; };
    const Shape shapes[] = {
        { "gemma4_qkv",   5376, 3, { 2048, 256, 256, 0 } },
        { "muse_qgkv",    6656, 4, { 2048, 2048, 256, 256 } },
    };
    hipEvent_t e0, e1;
    HIPCHECK(hipEventCreate(&e0)); HIPCHECK(hipEventCreate(&e1));

    for (const Shape& sh : shapes) {
        const int K = sh.K, np = sh.planes, m = 48;
        std::vector<void*> drec(np), dsvh(np), ds(np);
        std::vector<int> Ns(np), Ws(np);
        for (int p = 0; p < np; ++p) {
            const int N = sh.N[p];
            Ns[p] = N;
            RadEncoding e;
            ktqi_encoding_make(m, KTQI_CB_MAD, 0, N, K, &e);
            const int W = ktqi_row_words(K, m);
            Ws[p] = W;
            std::vector<uint32_t> rec((size_t)(N / 16) * W);
            for (auto& x : rec) x = rnd() ^ (rnd() << 16);
            RadParam p_lay[6] = { RAD_INT("M", 512), RAD_INT("N", N), RAD_INT("K", K),
                                  RAD_STR("rate", "3"), RAD_STR("codebook", "mad"), RAD_STR("act", "f16") };
            RadTensor pl = tensor(rec.data(), RAD_U32, N / 16, W);
            RadLayout L; int sel = KTQI_PLANE_RECORD;
            RF->layout(p_lay, 6, KTQI_OPD_RECORD, &e, &sel, &pl, 1, &L);
            std::vector<char> rl((size_t)L.bytes);
            RF->relayout(p_lay, 6, KTQI_OPD_RECORD, &e, &sel, &pl, 1, rl.data(), L.bytes);
            drec[p] = dput(rl.data(), rl.size());
            std::vector<uint16_t> sv(K), svh(N);
            for (auto& q : sv) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
            for (auto& q : svh) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
            ds[p] = dput(sv.data(), K * 2);
            dsvh[p] = dput(svh.data(), N * 2);
        }

        for (int T : { 1, 4, 16, 64, 128, 512 }) {
            /* Standalone hipLaunchKernel passes no AQL chain record at RAD_CHAIN_KARG_OFF; r4dchain is covered in tests. */
            const int ch = 0;
            const int nr = T <= 16 ? reps : std::max(reps / (T >= 512 ? 10 : 4), 20);
            const int nw = std::max(nr / 10, 5);
            std::vector<uint16_t> hx((size_t)T * K), hres((size_t)T * K), hg(K), hwp(K);
            for (auto& q : hx) q = f2bf(((int)(rnd() & 0xFFFF) - 32768) / 16384.0f);
            for (auto& q : hres) q = f2bf(((int)(rnd() & 0xFFFF) - 32768) / 1e9f);
            for (auto& q : hg) q = f2bf(1.0f);
            for (auto& q : hwp) q = f2bf(1.0f);
            void *dx = dput(hx.data(), hx.size() * 2), *dres = dput(hres.data(), hres.size() * 2);
            void *dg = dput(hg.data(), K * 2), *dwp = dput(hwp.data(), K * 2);
            void *dh, *dp, *dq;
            HIPCHECK(hipMalloc(&dh, (size_t)T * K * 2));
            HIPCHECK(hipMalloc(&dp, (size_t)T * np * K * 2));
            HIPCHECK(hipMalloc(&dq, (size_t)T * ktqi_aq_row_bytes(K, 1)));
            std::vector<void*> dy(np), dsc(np);
            std::vector<int64_t> sb(np);
            for (int p = 0; p < np; ++p) {
                HIPCHECK(hipMalloc(&dy[p], (size_t)T * Ns[p] * 2));
                RadParam p_sc[6] = { RAD_INT("M", T), RAD_INT("N", Ns[p]), RAD_INT("K", K),
                                     RAD_STR("rate", "3"), RAD_STR("codebook", "mad"), RAD_STR("act", "f16") };
                RadArgs as{}; as.p = p_sc; as.n_p = 6; as.world_size = 1;
                sb[p] = RF->scratch(&as);
                dsc[p] = nullptr;
                if (sb[p] > 0) HIPCHECK(hipMalloc(&dsc[p], (size_t)sb[p]));
            }

            /* 1. Fused sandwich + shared ktqi_nt_prep -> np x ktqi_dense (shared) */
            auto run_fused_prep = [&]() {
                RadParam pp[10] = { RAD_INT("M", T), RAD_INT("K", K), RAD_INT("planes", np),
                                    RAD_STR("pre", "rmsnorm"), f64p("eps", 1e-6), f64p("wadd", 1.0),
                                    RAD_INT("res", 1), RAD_INT("post", 1), f64p("post_eps", 1e-8),
                                    RAD_INT("chain", ch) };
                RadTensor t[KTQI_PREP_N_OPD]{};
                t[KTQI_PREP_X] = tensor(dx, RAD_BF16, T, K);
                for (int i = 0; i < np; ++i) t[KTQI_PREP_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                t[KTQI_PREP_OUT] = tensor(dp, RAD_F16, T, np * K);
                t[KTQI_PREP_G] = tensor(dg, RAD_BF16, 1, K);
                t[KTQI_PREP_RES] = tensor(dres, RAD_BF16, T, K);
                t[KTQI_PREP_XO] = tensor(dx, RAD_BF16, T, K);
                t[KTQI_PREP_WPOST] = tensor(dwp, RAD_BF16, 1, K);
                RadArgs a{}; a.p = pp; a.n_p = 10; a.t = t; a.n_t = KTQI_PREP_N_OPD; a.world_size = 1;
                RP->launch(&a, nullptr);
            };
            auto run_dense_vec = [&](bool shared) {
                for (int p = 0; p < np; ++p) {
                    RadParam dp_arg[9] = { RAD_INT("M", T), RAD_INT("N", Ns[p]), RAD_INT("K", K),
                                           RAD_STR("rate", "3"), RAD_STR("codebook", "mad"), RAD_STR("act", "f16"),
                                           RAD_INT("chain", ch),
                                           RAD_INT("aq_plane", p), RAD_INT("aq_planes", np) };
                    RadTensor t[7]{};
                    t[0] = tensor(dh, RAD_BF16, T, K);
                    t[1] = tensor(drec[p], KTQI_DT_TILES, Ns[p] / 16, Ws[p]);
                    t[2] = tensor(ds[p], RAD_F16, 1, K);
                    t[3] = tensor(dsvh[p], RAD_F16, Ns[p], 1);
                    t[5] = tensor(dy[p], RAD_BF16, T, Ns[p]);
                    t[6] = tensor(shared ? dp : nullptr, RAD_F16, T, np * K);
                    RadArgs a{}; a.p = dp_arg; a.n_p = shared ? 9 : 7; a.t = t; a.n_t = 7;
                    a.world_size = 1; a.scratch = dsc[p]; a.scratch_bytes = sb[p];
                    RF->launch(&a, nullptr);
                }
            };
            auto run_unfused_pre = [&]() {
                hipLaunchKernelGGL(bench_sandwich_bf16_kernel, dim3((unsigned)T), dim3(256), 0, nullptr,
                                   (uint16_t*)dx, (const uint16_t*)dres, (const uint16_t*)dg,
                                   (const uint16_t*)dwp, (uint16_t*)dh, T, K);
            };
            auto time_fn = [&](auto fn) -> double {
                for (int i = 0; i < nw; ++i) fn();
                HIPCHECK(hipDeviceSynchronize());
                HIPCHECK(hipEventRecord(e0, nullptr));
                for (int i = 0; i < nr; ++i) fn();
                HIPCHECK(hipEventRecord(e1, nullptr));
                HIPCHECK(hipEventSynchronize(e1));
                float ms = 0.0f;
                HIPCHECK(hipEventElapsedTime(&ms, e0, e1));
                return 1e3 * (double)ms / nr;
            };

            const double us_prep_only = time_fn([&]() { run_fused_prep(); });
            const double us_fused     = time_fn([&]() { run_fused_prep(); run_dense_vec(true); });
            const double us_unshared  = time_fn([&]() { run_unfused_pre(); run_dense_vec(false); });
            const double speedup      = us_fused > 0.0 ? us_unshared / us_fused : 0.0;
            std::printf("bench_prep %-10s K%4d np%d M%4d (ch%d): prep=%.2f us  fused(%d launches)=%.2f us  "
                        "unfused_unshared=%.2f us  speedup=%.3fx\n",
                        sh.name, K, np, T, ch, us_prep_only, 1 + np, us_fused, us_unshared, speedup);

            for (void* d : { dx, dres, dg, dwp, dh, dp, dq }) HIPCHECK(hipFree(d));
            for (int p = 0; p < np; ++p) { HIPCHECK(hipFree(dy[p])); if (dsc[p]) HIPCHECK(hipFree(dsc[p])); }
        }
        for (int p = 0; p < np; ++p) { HIPCHECK(hipFree(drec[p])); HIPCHECK(hipFree(dsvh[p])); HIPCHECK(hipFree(ds[p])); }
    }
    HIPCHECK(hipEventDestroy(e0)); HIPCHECK(hipEventDestroy(e1));
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_aq KTQI.so [LIBR4D.so] | test_aq KTQI.so --bench [REPS]\n"); return 2; }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    auto inf = (const RadPluginInfo* (*)())dlsym(h, "rad_plugin_info");
    auto cnt = (int (*)())dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    for (int i = 0; i < cnt(); ++i) {
        if (!std::strcmp(at(i)->name, "ktqi_gemm_nt")) RF = at(i);
        if (!std::strcmp(at(i)->name, "ktqi_gemm_nt_a8")) RA = at(i);
        if (!std::strcmp(at(i)->name, "ktqi_actq")) RQ = at(i);
        if (!std::strcmp(at(i)->name, "ktqi_nt_prep")) RP = at(i);
    }
    if (!RA || !RQ) { std::fprintf(stderr, "rows ktqi_gemm_nt_a8 and ktqi_actq wanted\n"); return 2; }
    PIN = (void (*)(int, int64_t))dlsym(h, "ktqi_test_pin");
    if (!PIN) { std::fprintf(stderr, "no ktqi_test_pin\n"); return 2; }
    std::printf("ktqi %s -- test_aq\n", inf()->version);
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench")) { bench_sites(i + 1 < argc ? std::atoi(argv[i + 1]) : 2000); return 0; }
        if (!std::strcmp(argv[i], "--bench-prep")) { bench_nt_prep_fused(i + 1 < argc ? std::atoi(argv[i + 1]) : 1000); return 0; }
    }
    struct Case { const char* name; int N, K; bool stacked; int plane, planes; };
    const Case cases[] = { { "gate_up", 34816, 5120, true, 1, 3 }, { "gdn_qkv", 10240, 5120, false, 0, 2 },
                           { "attn_k", 1024, 5120, false, 2, 3 }, { "down", 5120, 17408, false, 0, 1 },
                           { "kda_5p", 4096, 2560, false, 4, 5 }, { "kda_6p", 4096, 2560, true, 4, 6 } };
    int n = 0;
    for (const Case& c : cases)
        for (int T : { 129, 253, 255, 384, 512, 600, 2048 })
            for (int xbf : { 1, 0 }) {
                const int m = 40, K = c.K, N = c.N, np = c.planes;
                const int64_t rb = ktqi_aq_row_bytes(K, np), nkb = K / 128;
                const int64_t ld = T == 600 ? rb + 2048 : rb;   // T 600: rows padded (a buffer shared by several sites)
                // the weight (random trellis, mad, K2.5) through the hooks
                RadEncoding e;
                ktqi_encoding_make(m, KTQI_CB_MAD, c.stacked, N, K, &e);
                const int W = ktqi_row_words(K, m);
                std::vector<uint32_t> rec((size_t)(N / 16) * W);
                for (auto& x : rec) x = rnd() ^ (rnd() << 16);
                char rt[16];
                ktqi_rate_str(m, rt);
                auto params = [&](bool with_aq) {
                    std::vector<RadParam> p = { RAD_INT("M", 2048), RAD_INT("N", N), RAD_INT("K", K), RAD_STR("rate", rt),
                                                RAD_STR("codebook", "mad"), RAD_STR("act", "a8g128") };
                    if (with_aq) { p.push_back(RAD_INT("aq_plane", c.plane)); p.push_back(RAD_INT("aq_planes", np)); }
                    return p;
                };
                auto p0 = params(false);
                RadTensor pl = tensor(rec.data(), RAD_U32, N / 16, W);
                RadLayout L;
                int sel = KTQI_PLANE_RECORD;
                if (RA->layout(p0.data(), 6, KTQI_OPD_RECORD, &e, &sel, &pl, 1, &L) != RAD_OK) { std::printf("layout refused\n"); return 1; }
                std::vector<char> rl((size_t)L.bytes);
                RA->relayout(p0.data(), 6, KTQI_OPD_RECORD, &e, &sel, &pl, 1, rl.data(), L.bytes);
                // np scale vectors (the consumer's at plane, plane + 1 when stacked), x
                std::vector<std::vector<uint16_t>> sv(np, std::vector<uint16_t>(K));
                for (auto& v : sv) for (auto& q : v) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
                std::vector<uint16_t> svh(N);
                for (auto& q : svh) q = f2h((rnd() & 1 ? -1.f : 1.f) * (0.5f + (rnd() & 1023) / 1024.f));
                std::vector<uint16_t> xh((size_t)T * K);
                for (auto& q : xh) { float f = ((int)(rnd() & 0xFFFF) - 32768) / 8192.0f; q = xbf ? f2bf(f) : f2h(f); }
                void *drec = dput(rl.data(), rl.size()), *dx = dput(xh.data(), xh.size() * 2), *dsvh = dput(svh.data(), N * 2);
                std::vector<void*> ds(np);
                for (int i = 0; i < np; ++i) ds[i] = dput(sv[i].data(), K * 2);
                void *daq, *dy0, *dy1;
                HIPCHECK(hipMalloc(&daq, (size_t)T * ld));
                HIPCHECK(hipMalloc(&dy0, (size_t)T * N * 2));
                HIPCHECK(hipMalloc(&dy1, (size_t)T * N * 2));
                // 1. ktqi_actq -> daq; against the host reference, plane by plane
                {
                    RadParam pq[3] = { RAD_INT("M", 2048), RAD_INT("K", K), RAD_INT("planes", np) };
                    RadTensor t[KTQI_AQ_N_OPD]{};
                    t[KTQI_AQ_X] = tensor(dx, xbf ? RAD_BF16 : RAD_F16, T, K);
                    for (int i = 0; i < np; ++i) t[KTQI_AQ_S0 + i] = tensor(ds[i], RAD_F16, 1, K);
                    t[KTQI_AQ_OUT] = tensor(daq, RAD_U8, T, ld);
                    RadArgs a{};
                    a.p = pq; a.n_p = 3; a.t = t; a.n_t = KTQI_AQ_N_OPD; a.world_size = 1;
                    if (RQ->launch(&a, nullptr) != RAD_OK) { std::printf("actq launch failed\n"); ++FAILS; }
                    HIPCHECK(hipDeviceSynchronize());
                    std::vector<uint8_t> got((size_t)T * ld);
                    HIPCHECK(hipMemcpy(got.data(), daq, got.size(), hipMemcpyDeviceToHost));
                    long bad = 0;
                    std::vector<int8_t> rq((size_t)T * K);
                    std::vector<float> rs((size_t)T * nkb);
                    for (int i = 0; i < np; ++i) {
                        ktqi_ref_actq(xh.data(), K, xbf, sv[i].data(), sv[i].data(), 1, T, K, 128, rq.data(), rs.data());
                        for (int r = 0; r < T; ++r) {
                            bad += std::memcmp(got.data() + (size_t)r * ld + (size_t)i * K, rq.data() + (size_t)r * K, K) != 0;
                            bad += std::memcmp(got.data() + (size_t)r * ld + (size_t)np * K + (size_t)i * nkb * 4, rs.data() + (size_t)r * nkb, nkb * 4) != 0;
                        }
                    }
                    std::printf("%-8s T %4d x %-4s planes %d: actq rows differing from the reference %ld%s\n", c.name, T, xbf ? "bf16" : "f16",
                                np, bad, bad ? "  FAIL" : "");
                    FAILS += bad != 0; ++n;
                }
                // 2. the dense op without and with aq: y byte for byte
                auto dense = [&](bool with_aq, void* y) {
                    auto p = params(with_aq);
                    RadTensor t[7]{};
                    t[0] = tensor(dx, xbf ? RAD_BF16 : RAD_F16, T, K);
                    t[1] = tensor(drec, KTQI_DT_TILES, N / 16, W);
                    t[2] = tensor(ds[c.plane], RAD_F16, 1, K);
                    t[3] = tensor(dsvh, RAD_F16, N, 1);
                    t[4] = tensor(c.stacked ? ds[c.plane + 1] : nullptr, RAD_F16, 1, K);
                    t[5] = tensor(y, RAD_BF16, T, N);
                    t[6] = tensor(with_aq ? daq : nullptr, RAD_U8, T, ld);
                    RadArgs a{};
                    a.p = p.data(); a.n_p = (int)p.size(); a.t = t; a.n_t = 7; a.world_size = 1;
                    const int64_t sb = RA->scratch(&a);
                    void* sc = nullptr;
                    if (sb > 0) HIPCHECK(hipMalloc(&sc, (size_t)sb));
                    HIPCHECK(hipMemset(sc, 0xA5, (size_t)sb));   // stale arena bytes: an aq launch must not read them
                    a.scratch = sc; a.scratch_bytes = sb;
                    const int rc = RA->launch(&a, nullptr);
                    HIPCHECK(hipDeviceSynchronize());
                    if (sc) HIPCHECK(hipFree(sc));
                    return rc;
                };
                const int r0 = dense(false, dy0), r1 = dense(true, dy1);
                std::vector<uint16_t> y0((size_t)T * N), y1((size_t)T * N);
                HIPCHECK(hipMemcpy(y0.data(), dy0, y0.size() * 2, hipMemcpyDeviceToHost));
                HIPCHECK(hipMemcpy(y1.data(), dy1, y1.size() * 2, hipMemcpyDeviceToHost));
                long diff = 0;
                for (size_t i = 0; i < y0.size(); ++i) diff += y0[i] != y1[i];
                std::printf("%-8s T %4d x %-4s plane %d of %d: dense with aq vs quantising itself: %ld of %zu outputs differ%s\n",
                            c.name, T, xbf ? "bf16" : "f16", c.plane, np, diff, y0.size(), (r0 || r1 || diff) ? "  FAIL" : "");
                FAILS += r0 != RAD_OK || r1 != RAD_OK || diff != 0; ++n;
                HIPCHECK(hipFree(drec)); HIPCHECK(hipFree(dx)); HIPCHECK(hipFree(dsvh)); HIPCHECK(hipFree(daq));
                HIPCHECK(hipFree(dy0)); HIPCHECK(hipFree(dy1));
                for (void* d : ds) HIPCHECK(hipFree(d));
            }
    n += test_xb();
    n += test_nt_prep();
    n += test_nt_prep_fused();
    n += test_f16_form();
    n += test_ssuh_dedup_and_k6656();
    n += test_pre_v6();
    n += test_pre(argc > 2 ? argv[2] : nullptr);
    n += test_res(argc > 2 ? argv[2] : nullptr);
    n += test_sandwich(argc > 2 ? argv[2] : nullptr);
    std::printf("%d checks\n%s (%d failures)\n", n, FAILS ? "TEST_AQ FAIL" : "TEST_AQ PASS", FAILS);
    return FAILS ? 1 : 0;
}
