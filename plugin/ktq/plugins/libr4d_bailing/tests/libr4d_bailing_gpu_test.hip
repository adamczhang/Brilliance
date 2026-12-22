// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LoadLibrary in place of dlopen).
/* libr4d_bailing_gpu_test.hip -- RDNA 4 device tests and A/B timing for libr4d_bailing.so.
 *
 * Usage: libr4d_bailing_gpu_test /path/to/libr4d_bailing.so
 *
 * Verifies:
 *   1. router_sigmoid_group_topk_scatter_f32 across Ling-3.0/3.1-VL/3.2-Air (E=512) and tiny
 *      (E=128) geometries, EP slicing, protected experts, optional gate fill, inverse map, and
 *      chained vs unchained parity.
 *   2. bailing_router_sigmoid_gemm_group_topk_scatter_bf16 parity against host FP32 reference
 *      GEMM + group top-k scatter across M in {1, 2, 4, 8, 16, 32, 64}, K in {2048, 2560, 4096},
 *      E in {128, 256, 512}, n_group=8, topk_group=4, top_k=8, BF16 and F32 router weights,
 *      F32/BF16/absent bias, EP slicing, protect, optional gate, optional inverse, and chained
 *      vs unchained bit-exactness.
 *   3. A/B GPU kernel timing comparing unfused (GEMM + router_sigmoid_group_topk_scatter_f32)
 *      against fused bailing_router_sigmoid_gemm_group_topk_scatter_bf16.
 */

#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <rad_plugin.h>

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
#include <string>
#include <vector>

#define HIPCHECK(x)                                                                          \
    do {                                                                                     \
        hipError_t e_ = (x);                                                                 \
        if (e_ != hipSuccess) {                                                              \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, \
                         __LINE__);                                                          \
            std::exit(2);                                                                    \
        }                                                                                    \
    } while (0)

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}

float rndf(float lo, float hi) {
    return lo + (hi - lo) * ((float)(rnd() & 0xffffu) / 65535.0f);
}

uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

float bf16_to_f32_host(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class T>
struct DevBuf {
    T* ptr       = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(n) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T) + 64));
    }
    explicit DevBuf(const std::vector<T>& h) : count(h.size()) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(h.size(), 1) * sizeof(T) + 64));
        if (!h.empty()) {
            HIPCHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
        }
    }
    ~DevBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    DevBuf(const DevBuf&)            = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    std::vector<T> to_host() const {
        std::vector<T> out(count);
        if (count) {
            HIPCHECK(hipMemcpy(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost));
        }
        return out;
    }
};

RadTensor mk_t(void* data, uint32_t dt, std::initializer_list<int64_t> shp) {
    RadTensor t{};
    t.data  = data;
    t.dtype = dt;
    t.rank  = (uint32_t)shp.size();
    int i   = 0;
    for (int64_t s : shp) t.shape[i++] = s;
    int64_t st = 1;
    for (int d = (int)t.rank - 1; d >= 0; --d) {
        t.stride[d] = st;
        st *= t.shape[d];
    }
    return t;
}

RadParam pi(const char* k, long long v) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

RadParam pf(const char* k, double v) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_F64;
    p.dval = v;
    return p;
}

RadParam ps(const char* k, const char* v) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_STR;
    p.sval = v;
    return p;
}

const RadKernelInfo* find_kernel(int n, const RadKernelInfo* (*ka)(int), const char* name) {
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = ka(i);
        if (k && k->name && std::strcmp(k->name, name) == 0) return k;
    }
    return nullptr;
}

/* Simple unfused GPU GEMM reference (1 wave per output (m, e)) for A/B timing baseline. */
template <bool W_F32>
__global__ void ref_gemm_nt_f32_kernel(const uint16_t* __restrict__ A,
                                       const void* __restrict__ W,
                                       float* __restrict__ Y,
                                       uint32_t M, uint32_t E, uint32_t K) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t e    = blockIdx.x * 4u + wave;
    const uint32_t m    = blockIdx.y;
    if (e >= E || m >= M) return;
    const uint16_t* const arow = A + (size_t)m * (size_t)K;
    float acc = 0.0f;
    if constexpr (W_F32) {
        const float* const wrow = static_cast<const float*>(W) + (size_t)e * (size_t)K;
        for (uint32_t k = lane; k < K; k += 32u) {
            const float a = __uint_as_float((uint32_t)arow[k] << 16);
            acc = fmaf(a, wrow[k], acc);
        }
    } else {
        const uint16_t* const wrow = static_cast<const uint16_t*>(W) + (size_t)e * (size_t)K;
        for (uint32_t k = lane; k < K; k += 32u) {
            const float a = __uint_as_float((uint32_t)arow[k] << 16);
            const float w = __uint_as_float((uint32_t)wrow[k] << 16);
            acc = fmaf(a, w, acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0u) Y[(size_t)m * (size_t)E + (size_t)e] = acc;
}

void ref_group_scatter(const std::vector<float>& logits, const std::vector<float>& bias,
                       int M, int ne, int nl, int base, int k, int ng, int kg, int norm,
                       float factor, const std::vector<int>& prot,
                       std::vector<int32_t>& ids, std::vector<float>& w,
                       std::vector<int32_t>& sorted, std::vector<int32_t>& off,
                       std::vector<int32_t>& cnt, std::vector<int32_t>& inv) {
    const int gs = ne / ng;
    ids.assign((size_t)(M * k), 0);
    w.assign((size_t)(M * k), 0.0f);
    std::vector<int32_t> slot_e((size_t)(M * k), -1);

    auto place = [&](int e) -> int {
        int below = 0;
        for (size_t j = 0; j < prot.size(); ++j) {
            if (prot[j] == e) return nl - (int)prot.size() + (int)j;
            below += prot[j] < e;
        }
        return e - below;
    };

    for (int r = 0; r < M; ++r) {
        std::vector<float> p((size_t)ne), rank((size_t)ne);
        for (int e = 0; e < ne; ++e) {
            p[(size_t)e]    = 1.0f / (1.0f + std::exp(-logits[(size_t)r * ne + e]));
            rank[(size_t)e] = p[(size_t)e] + (bias.empty() ? 0.0f : bias[(size_t)e]);
        }
        std::vector<std::pair<float, int>> gscores;
        for (int g = 0; g < ng; ++g) {
            float t0 = -INFINITY, t1 = -INFINITY;
            for (int e = g * gs; e < (g + 1) * gs; ++e) {
                const float v = rank[(size_t)e];
                if (v > t0) { t1 = t0; t0 = v; }
                else if (v > t1) { t1 = v; }
            }
            gscores.push_back({ t0 + t1, g });
        }
        std::sort(gscores.begin(), gscores.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::vector<bool> kept((size_t)ng, false);
        for (int j = 0; j < kg; ++j) kept[(size_t)gscores[(size_t)j].second] = true;

        std::vector<std::pair<float, int>> cands;
        for (int e = 0; e < ne; ++e) {
            if (kept[(size_t)(e / gs)]) cands.push_back({ rank[(size_t)e], e });
        }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        float tot = 0.0f;
        for (int j = 0; j < k; ++j) tot += p[(size_t)cands[(size_t)j].second];
        const float mult = norm ? factor / (tot + 1e-20f) : factor;
        for (int j = 0; j < k; ++j) {
            const int e = cands[(size_t)j].second;
            ids[(size_t)r * k + j] = e;
            w[(size_t)r * k + j]   = p[(size_t)e] * mult;
            const int le = e - base;
            slot_e[(size_t)r * k + j] = (le >= 0 && le < nl) ? place(le) : -1;
        }
    }

    cnt.assign((size_t)nl, 0);
    for (int32_t e : slot_e) if (e >= 0) ++cnt[(size_t)e];
    off.assign((size_t)(nl + 1), 0);
    for (int e = 0; e < nl; ++e) off[(size_t)(e + 1)] = off[(size_t)e] + cnt[(size_t)e];
    sorted.assign((size_t)(M * k), -1);
    inv.assign((size_t)(M * k), -1);
    std::vector<int32_t> cur = off;
    for (int i = 0; i < M * k; ++i) {
        const int32_t e = slot_e[(size_t)i];
        if (e >= 0) {
            const int32_t pos = cur[(size_t)e]++;
            sorted[(size_t)pos] = i;
            inv[(size_t)i]      = pos;
        }
    }
}

void run_case(RadLaunchFn fn, const char* tag, int M, int ne, int nl, int base, int k, int ng,
              int kg, bool with_gate, bool with_inv, const std::vector<int>& prot, bool chained) {
    std::vector<float> h_lg((size_t)(M * ne)), h_bias((size_t)ne);
    for (float& x : h_lg) x = rndf(-3.0f, 3.0f);
    for (float& x : h_bias) x = rndf(-0.5f, 0.5f);

    std::vector<int32_t> r_ids, r_sorted, r_off, r_cnt, r_inv;
    std::vector<float> r_w;
    ref_group_scatter(h_lg, h_bias, M, ne, nl, base, k, ng, kg, 1, 2.5f, prot,
                      r_ids, r_w, r_sorted, r_off, r_cnt, r_inv);

    DevBuf<float> d_lg(h_lg), d_bias(h_bias), d_w((size_t)(M * k));
    DevBuf<int32_t> d_ids((size_t)(M * k)), d_sorted((size_t)(M * k)),
        d_off((size_t)(nl + 1)), d_cnt((size_t)nl), d_inv((size_t)(M * k));
    DevBuf<uint16_t> d_gate((size_t)M);

    std::string prot_s;
    for (size_t i = 0; i < prot.size(); ++i) {
        if (i) prot_s += ",";
        prot_s += std::to_string(prot[i]);
    }
    std::vector<RadParam> params = {
        pi("M", M), pi("n_expert", ne), pi("n_local", nl), pi("top_k", k),
        pi("n_group", ng), pi("topk_group", kg), pi("norm", 1),
        pf("route_scale", 2.5), ps("dtype", "f32"), pi("expert_base", base),
    };
    if (!prot_s.empty()) params.push_back(ps("protect", prot_s.c_str()));
    if (chained) params.push_back(pi("chain", 1));

    RadTensor ts[9] = {};
    ts[0] = mk_t(d_lg.ptr, RAD_F32, { M, ne });
    ts[1] = mk_t(d_bias.ptr, RAD_F32, { ne });
    ts[2] = mk_t(d_ids.ptr, RAD_I32, { M, k });
    ts[3] = mk_t(d_w.ptr, RAD_F32, { M, k });
    ts[4] = mk_t(d_sorted.ptr, RAD_I32, { M * k });
    ts[5] = mk_t(d_off.ptr, RAD_I32, { nl + 1 });
    ts[6] = mk_t(d_cnt.ptr, RAD_I32, { nl });
    if (with_gate) ts[7] = mk_t(d_gate.ptr, RAD_BF16, { M, 1 });
    if (with_inv)  ts[8] = mk_t(d_inv.ptr, RAD_I32, { M * k });

    RadArgs a{};
    a.t   = ts;
    a.n_t = 9;
    a.p   = params.data();
    a.n_p = (int)params.size();

    const int rc = fn(&a, nullptr);
    HIPCHECK(hipDeviceSynchronize());
    check(rc == RAD_OK, tag);
    if (rc != RAD_OK) return;

    const auto o_ids    = d_ids.to_host();
    const auto o_w      = d_w.to_host();
    const auto o_sorted = d_sorted.to_host();
    const auto o_off    = d_off.to_host();
    const auto o_cnt    = d_cnt.to_host();
    check(o_ids == r_ids, tag);
    check(o_sorted == r_sorted, tag);
    check(o_off == r_off, tag);
    check(o_cnt == r_cnt, tag);
    float max_dw = 0.0f;
    for (size_t i = 0; i < o_w.size(); ++i) max_dw = std::max(max_dw, std::fabs(o_w[i] - r_w[i]));
    check(max_dw < 1e-5f, tag);
    if (with_gate) {
        const auto o_gate = d_gate.to_host();
        bool gate_ok = true;
        for (uint16_t v : o_gate) gate_ok = gate_ok && (v == 0x3f80u);
        check(gate_ok, tag);
    }
    if (with_inv) {
        const auto o_inv = d_inv.to_host();
        check(o_inv == r_inv, tag);
    }
}

/* bias_mode: 0 = F32 bias, 1 = BF16 bias, 2 = absent (nullptr) */
void run_fused_case(const RadKernelInfo* ki, const char* tag, int M, int K, int ne, int nl,
                    int base, int k, int ng, int kg, bool w_f32, int bias_mode,
                    bool with_gate, bool with_inv, const std::vector<int>& prot) {
    const float w_scale = 0.125f / std::sqrt((float)K / 256.0f);
    std::vector<uint16_t> h_a((size_t)M * (size_t)K);
    std::vector<float>    h_af((size_t)M * (size_t)K);
    for (size_t i = 0; i < h_a.size(); ++i) {
        h_a[i]  = f32_to_bf16_host(rndf(-1.0f, 1.0f));
        h_af[i] = bf16_to_f32_host(h_a[i]);
    }
    std::vector<uint16_t> h_wbf((size_t)ne * (size_t)K);
    std::vector<float>    h_wf((size_t)ne * (size_t)K);
    for (size_t i = 0; i < h_wf.size(); ++i) {
        const float v = rndf(-w_scale, w_scale);
        h_wbf[i] = f32_to_bf16_host(v);
        h_wf[i]  = w_f32 ? v : bf16_to_f32_host(h_wbf[i]);
    }
    std::vector<float>    h_bias_f32;
    std::vector<uint16_t> h_bias_bf16;
    if (bias_mode == 0) {
        h_bias_f32.resize((size_t)ne);
        for (int e = 0; e < ne; ++e) h_bias_f32[(size_t)e] = rndf(-0.4f, 0.4f);
    } else if (bias_mode == 1) {
        h_bias_f32.resize((size_t)ne);
        h_bias_bf16.resize((size_t)ne);
        for (int e = 0; e < ne; ++e) {
            h_bias_bf16[(size_t)e] = f32_to_bf16_host(rndf(-0.4f, 0.4f));
            h_bias_f32[(size_t)e]  = bf16_to_f32_host(h_bias_bf16[(size_t)e]);
        }
    }

    std::vector<float> r_lg((size_t)M * (size_t)ne, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int e = 0; e < ne; ++e) {
            double acc = 0.0;
            const float* ar = &h_af[(size_t)m * (size_t)K];
            const float* wr = &h_wf[(size_t)e * (size_t)K];
            for (int c = 0; c < K; ++c) acc += (double)ar[c] * (double)wr[c];
            r_lg[(size_t)m * (size_t)ne + (size_t)e] = (float)acc;
        }
    }

    std::vector<int32_t> r_ids_f64, r_sorted_f64, r_off_f64, r_cnt_f64, r_inv_f64;
    std::vector<float>   r_w_f64;
    ref_group_scatter(r_lg, h_bias_f32, M, ne, nl, base, k, ng, kg, 1, 2.5f, prot,
                      r_ids_f64, r_w_f64, r_sorted_f64, r_off_f64, r_cnt_f64, r_inv_f64);

    DevBuf<uint16_t> d_a(h_a);
    DevBuf<uint16_t> d_wbf(w_f32 ? std::vector<uint16_t>(1, 0) : h_wbf);
    DevBuf<float>    d_wf(w_f32 ? h_wf : std::vector<float>(1, 0.0f));
    DevBuf<float>    d_bf32(bias_mode == 0 ? h_bias_f32 : std::vector<float>(1, 0.0f));
    DevBuf<uint16_t> d_bbf(bias_mode == 1 ? h_bias_bf16 : std::vector<uint16_t>(1, 0));

    DevBuf<float>    d_lg0((size_t)M * (size_t)ne), d_lg1((size_t)M * (size_t)ne);
    DevBuf<float>    d_w0((size_t)M * (size_t)k),   d_w1((size_t)M * (size_t)k);
    DevBuf<int32_t>  d_ids0((size_t)M * (size_t)k), d_ids1((size_t)M * (size_t)k);
    DevBuf<int32_t>  d_s0((size_t)M * (size_t)k),   d_s1((size_t)M * (size_t)k);
    DevBuf<int32_t>  d_o0((size_t)(nl + 1)),        d_o1((size_t)(nl + 1));
    DevBuf<int32_t>  d_c0((size_t)nl),              d_c1((size_t)nl);
    DevBuf<uint16_t> d_g0((size_t)M),               d_g1((size_t)M);
    DevBuf<int32_t>  d_i0((size_t)M * (size_t)k),   d_i1((size_t)M * (size_t)k);

    std::string prot_s;
    for (size_t i = 0; i < prot.size(); ++i) {
        if (i) prot_s += ",";
        prot_s += std::to_string(prot[i]);
    }

    void* inst = nullptr;
    check(ki->init != nullptr && ki->init(nullptr, 0, 0, 1, &inst) == RAD_OK && inst != nullptr,
          tag);
    if (!inst) return;

    for (int ch = 0; ch < 2; ++ch) {
        std::vector<RadParam> params = {
            pi("M", M), pi("K", K), pi("n_expert", ne), pi("n_local", nl), pi("top_k", k),
            pi("n_group", ng), pi("topk_group", kg), pi("norm", 1),
            pf("route_scale", 2.5), ps("dtype", "bf16"), pi("expert_base", base),
        };
        if (!prot_s.empty()) params.push_back(ps("protect", prot_s.c_str()));
        if (ch) params.push_back(pi("chain", 1));

        RadTensor ts[11] = {};
        ts[0] = mk_t(d_a.ptr, RAD_BF16, { M, K });
        ts[1] = w_f32 ? mk_t(d_wf.ptr, RAD_F32, { ne, K })
                      : mk_t(d_wbf.ptr, RAD_BF16, { ne, K });
        if (bias_mode == 0)      ts[2] = mk_t(d_bf32.ptr, RAD_F32,  { ne });
        else if (bias_mode == 1) ts[2] = mk_t(d_bbf.ptr,  RAD_BF16, { ne });
        ts[3] = mk_t(ch ? d_lg1.ptr  : d_lg0.ptr,  RAD_F32, { M, ne });
        ts[4] = mk_t(ch ? d_ids1.ptr : d_ids0.ptr, RAD_I32, { M, k });
        ts[5] = mk_t(ch ? d_w1.ptr   : d_w0.ptr,   RAD_F32, { M, k });
        ts[6] = mk_t(ch ? d_s1.ptr   : d_s0.ptr,   RAD_I32, { M * k });
        ts[7] = mk_t(ch ? d_o1.ptr   : d_o0.ptr,   RAD_I32, { nl + 1 });
        ts[8] = mk_t(ch ? d_c1.ptr   : d_c0.ptr,   RAD_I32, { nl });
        if (with_gate) ts[9]  = mk_t(ch ? d_g1.ptr : d_g0.ptr, RAD_BF16, { M, 1 });
        if (with_inv)  ts[10] = mk_t(ch ? d_i1.ptr : d_i0.ptr, RAD_I32,  { M * k });

        RadArgs args{};
        args.t        = ts;
        args.n_t      = 11;
        args.p        = params.data();
        args.n_p      = (int)params.size();
        args.instance = inst;

        const int rc = ki->launch(&args, nullptr);
        HIPCHECK(hipDeviceSynchronize());
        check(rc == RAD_OK, tag);
    }
    if (ki->fini) ki->fini(inst);

    const auto lg0 = d_lg0.to_host(), lg1 = d_lg1.to_host();
    const auto id0 = d_ids0.to_host(), id1 = d_ids1.to_host();
    const auto w0  = d_w0.to_host(),   w1  = d_w1.to_host();
    const auto s0  = d_s0.to_host(),   s1  = d_s1.to_host();
    const auto o0  = d_o0.to_host(),   o1  = d_o1.to_host();
    const auto c0  = d_c0.to_host(),   c1  = d_c1.to_host();

    /* Chain parity (unchained vs chained must be bit-identical). */
    const bool chain_ok = (lg0 == lg1) && (id0 == id1) && (w0 == w1) &&
                          (s0 == s1) && (o0 == o1) && (c0 == c1);
    check(chain_ok, tag);

    /* Exact reference group top-k + scatter on the kernel's own logits verifies selection and
     * scatter bit-for-bit without flaky random near-tie flips from F32 GEMM rounding. */
    std::vector<int32_t> r_ids, r_sorted, r_off, r_cnt, r_inv;
    std::vector<float>   r_w;
    ref_group_scatter(lg0, h_bias_f32, M, ne, nl, base, k, ng, kg, 1, 2.5f, prot,
                      r_ids, r_w, r_sorted, r_off, r_cnt, r_inv);

    float max_dl = 0.0f, max_dw = 0.0f, max_dw_f64 = 0.0f;
    for (size_t i = 0; i < r_lg.size(); ++i)
        max_dl = std::max(max_dl, std::fabs(lg0[i] - r_lg[i]));
    for (size_t i = 0; i < r_w.size(); ++i)
        max_dw = std::max(max_dw, std::fabs(w0[i] - r_w[i]));
    int f64_id_diff = 0;
    for (int r = 0; r < M; ++r) {
        bool row_same = true;
        for (int j = 0; j < k; ++j) {
            const size_t s = (size_t)r * (size_t)k + (size_t)j;
            if (id0[s] != r_ids_f64[s]) row_same = false;
        }
        if (row_same) {
            for (int j = 0; j < k; ++j) {
                const size_t s = (size_t)r * (size_t)k + (size_t)j;
                max_dw_f64 = std::max(max_dw_f64, std::fabs(w0[s] - r_w_f64[s]));
            }
        } else {
            ++f64_id_diff;
        }
    }

    const float dl_tol = (w_f32 && M > 8) ? 5e-5f : 2e-5f;
    const bool ids_ok = (id0 == r_ids) && (s0 == r_sorted) && (o0 == r_off) && (c0 == r_cnt);
    check(ids_ok, tag);
    check(max_dl < dl_tol, tag);
    check(max_dw < 1e-6f, tag);
    check(max_dw_f64 < 1e-5f, tag);
    check(f64_id_diff <= 1, tag);

    if (with_gate) {
        const auto g0 = d_g0.to_host(), g1 = d_g1.to_host();
        bool gate_ok = (g0 == g1);
        for (uint16_t v : g0) gate_ok = gate_ok && (v == 0x3f80u);
        check(gate_ok, tag);
    }
    if (with_inv) {
        const auto i0 = d_i0.to_host(), i1 = d_i1.to_host();
        check(i0 == i1 && i0 == r_inv, tag);
    }
    std::printf("  %-26s w=%s M=%2d K=%4d E=%3d  max_dl=%.2e max_dw=%.2e dw64=%.2e ids=%d ch=%d\n",
                tag, w_f32 ? "f32 " : "bf16", M, K, ne, max_dl, max_dw, max_dw_f64,
                (int)ids_ok, (int)chain_ok);
}

void bench_ab(const RadKernelInfo* k_scatter, const RadKernelInfo* k_fused,
              int K, int ne, bool w_f32) {
    std::printf("\nA/B timing (K=%d E=%d w=%s, n_group=8 topk_group=4 top_k=8):\n",
                K, ne, w_f32 ? "f32" : "bf16");
    std::printf("  %4s  %12s  %12s  %12s  %8s\n", "M", "unfused_us", "fused_c0_us", "fused_c1_us",
                "speedup");

    const int k = 8, ng = 8, kg = 4;
    const int kWarmup = 20, kIters = 200;
    const float w_scale = 0.125f / std::sqrt((float)K / 256.0f);

    std::vector<uint16_t> h_a((size_t)64 * (size_t)K);
    std::vector<uint16_t> h_wbf((size_t)ne * (size_t)K);
    std::vector<float>    h_wf((size_t)ne * (size_t)K);
    std::vector<float>    h_bias((size_t)ne);
    for (auto& v : h_a) v = f32_to_bf16_host(rndf(-1.0f, 1.0f));
    for (size_t i = 0; i < h_wf.size(); ++i) {
        const float v = rndf(-w_scale, w_scale);
        h_wbf[i] = f32_to_bf16_host(v);
        h_wf[i]  = v;
    }
    for (auto& v : h_bias) v = rndf(-0.4f, 0.4f);

    DevBuf<uint16_t> d_a(h_a), d_wbf(h_wbf);
    DevBuf<float>    d_wf(h_wf), d_bias(h_bias);
    DevBuf<float>    d_lg((size_t)64 * (size_t)ne), d_ew((size_t)64 * (size_t)k);
    DevBuf<int32_t>  d_ids((size_t)64 * (size_t)k), d_s((size_t)64 * (size_t)k),
        d_o((size_t)(ne + 1)), d_c((size_t)ne), d_inv((size_t)64 * (size_t)k);

    void* inst = nullptr;
    if (k_fused->init(nullptr, 0, 0, 1, &inst) != RAD_OK || !inst) {
        check(false, "bench init");
        return;
    }

    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    HIPCHECK(hipEventCreate(&ev0));
    HIPCHECK(hipEventCreate(&ev1));

    for (int M : { 1, 2, 4, 8, 16, 32, 64 }) {
        std::vector<RadParam> p_sc = {
            pi("M", M), pi("n_expert", ne), pi("n_local", ne), pi("top_k", k),
            pi("n_group", ng), pi("topk_group", kg), pi("norm", 1),
            pf("route_scale", 2.5), ps("dtype", "f32"), pi("expert_base", 0),
        };
        RadTensor ts_sc[9] = {};
        ts_sc[0] = mk_t(d_lg.ptr,  RAD_F32, { M, ne });
        ts_sc[1] = mk_t(d_bias.ptr, RAD_F32, { ne });
        ts_sc[2] = mk_t(d_ids.ptr, RAD_I32, { M, k });
        ts_sc[3] = mk_t(d_ew.ptr,  RAD_F32, { M, k });
        ts_sc[4] = mk_t(d_s.ptr,   RAD_I32, { M * k });
        ts_sc[5] = mk_t(d_o.ptr,   RAD_I32, { ne + 1 });
        ts_sc[6] = mk_t(d_c.ptr,   RAD_I32, { ne });
        ts_sc[8] = mk_t(d_inv.ptr, RAD_I32, { M * k });
        RadArgs a_sc{};
        a_sc.t   = ts_sc;
        a_sc.n_t = 9;
        a_sc.p   = p_sc.data();
        a_sc.n_p = (int)p_sc.size();

        const dim3 g_gemm((unsigned)((ne + 3) / 4), (unsigned)M, 1u);
        auto run_unfused = [&]() {
            if (w_f32) {
                hipLaunchKernelGGL((ref_gemm_nt_f32_kernel<true>), g_gemm, dim3(128u), 0, nullptr,
                                   d_a.ptr, (const void*)d_wf.ptr, d_lg.ptr,
                                   (uint32_t)M, (uint32_t)ne, (uint32_t)K);
            } else {
                hipLaunchKernelGGL((ref_gemm_nt_f32_kernel<false>), g_gemm, dim3(128u), 0, nullptr,
                                   d_a.ptr, (const void*)d_wbf.ptr, d_lg.ptr,
                                   (uint32_t)M, (uint32_t)ne, (uint32_t)K);
            }
            (void)k_scatter->launch(&a_sc, nullptr);
        };

        auto time_fn = [&](auto&& fn) -> float {
            for (int i = 0; i < kWarmup; ++i) fn();
            HIPCHECK(hipDeviceSynchronize());
            HIPCHECK(hipEventRecord(ev0, nullptr));
            for (int i = 0; i < kIters; ++i) fn();
            HIPCHECK(hipEventRecord(ev1, nullptr));
            HIPCHECK(hipEventSynchronize(ev1));
            float ms = 0.0f;
            HIPCHECK(hipEventElapsedTime(&ms, ev0, ev1));
            return (ms * 1000.0f) / (float)kIters;
        };

        const float us_unfused = time_fn(run_unfused);

        float us_fused[2] = { 0.0f, 0.0f };
        for (int ch = 0; ch < 2; ++ch) {
            std::vector<RadParam> p_f = {
                pi("M", M), pi("K", K), pi("n_expert", ne), pi("n_local", ne), pi("top_k", k),
                pi("n_group", ng), pi("topk_group", kg), pi("norm", 1),
                pf("route_scale", 2.5), ps("dtype", "bf16"), pi("expert_base", 0),
            };
            if (ch) p_f.push_back(pi("chain", 1));
            RadTensor ts_f[11] = {};
            ts_f[0]  = mk_t(d_a.ptr, RAD_BF16, { M, K });
            ts_f[1]  = w_f32 ? mk_t(d_wf.ptr, RAD_F32, { ne, K })
                             : mk_t(d_wbf.ptr, RAD_BF16, { ne, K });
            ts_f[2]  = mk_t(d_bias.ptr, RAD_F32, { ne });
            ts_f[3]  = mk_t(d_lg.ptr,   RAD_F32, { M, ne });
            ts_f[4]  = mk_t(d_ids.ptr,  RAD_I32, { M, k });
            ts_f[5]  = mk_t(d_ew.ptr,   RAD_F32, { M, k });
            ts_f[6]  = mk_t(d_s.ptr,    RAD_I32, { M * k });
            ts_f[7]  = mk_t(d_o.ptr,    RAD_I32, { ne + 1 });
            ts_f[8]  = mk_t(d_c.ptr,    RAD_I32, { ne });
            ts_f[10] = mk_t(d_inv.ptr,  RAD_I32, { M * k });
            RadArgs a_f{};
            a_f.t        = ts_f;
            a_f.n_t      = 11;
            a_f.p        = p_f.data();
            a_f.n_p      = (int)p_f.size();
            a_f.instance = inst;
            us_fused[ch] = time_fn([&]() { (void)k_fused->launch(&a_f, nullptr); });
        }

        std::printf("  %4d  %12.2f  %12.2f  %12.2f  %7.2fx\n",
                    M, us_unfused, us_fused[0], us_fused[1],
                    us_fused[0] > 0.0f ? (us_unfused / us_fused[0]) : 0.0f);
    }

    HIPCHECK(hipEventDestroy(ev0));
    HIPCHECK(hipEventDestroy(ev1));
    if (k_fused->fini) k_fused->fini(inst);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s libr4d_bailing.so\n", argv[0]);
        return 2;
    }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "dlopen(%s): %s\n", argv[1], dlerror());
        return 2;
    }
    const auto kc = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_count"));
    const auto ka = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
    if (!kc || !ka || kc() < 2) {
        std::fprintf(stderr, "missing kernel exports in %s\n", argv[1]);
        dlclose(h);
        return 2;
    }
    const int nk = kc();
    const RadKernelInfo* k_sc = find_kernel(nk, ka, "router_sigmoid_group_topk_scatter_f32");
    const RadKernelInfo* k_fg =
        find_kernel(nk, ka, "bailing_router_sigmoid_gemm_group_topk_scatter_bf16");
    if (!k_sc || !k_sc->launch || !k_fg || !k_fg->launch || !k_fg->init || !k_fg->fini) {
        std::fprintf(stderr, "missing expected kernel rows in %s\n", argv[1]);
        dlclose(h);
        return 2;
    }

    /* 1. Existing router_sigmoid_group_topk_scatter_f32 cases. */
    run_case(k_sc->launch, "ling30_m1_inv_gate",    1,   512, 512,   0, 8, 8, 4, true,  true,  {},       false);
    run_case(k_sc->launch, "ling30_m4_chained",     4,   512, 512,   0, 8, 8, 4, true,  true,  {},       true);
    run_case(k_sc->launch, "ling30_m16_ep_rank1",   16,  512, 256, 256, 8, 8, 4, false, true,  {},       false);
    run_case(k_sc->launch, "ling30_m32_prot",       32,  512, 512,   0, 8, 8, 4, true,  true,  {3, 127}, true);
    run_case(k_sc->launch, "ling30_m128_max",       128, 512, 512,   0, 8, 8, 4, true,  false, {},       false);
    run_case(k_sc->launch, "tiny_m12_inv",          12,  128, 128,   0, 8, 8, 4, false, true,  {0, 63},  true);
    run_case(k_sc->launch, "tiny_m64_ep",           64,  128,  64,  64, 8, 8, 4, true,  true,  {},       false);

    /* 2. Fused bailing_router_sigmoid_gemm_group_topk_scatter_bf16 parity matrix. */
    std::printf("Fused router GEMM + group top-k + scatter parity:\n");
    for (int M : { 1, 2, 4, 8, 16, 32, 64 }) {
        /* E=256, K=2048 and K=4096 (BF16 weights, F32 bias, inv + gate). */
        run_fused_case(k_fg, "e256_k2048_bf16", M, 2048, 256, 256, 0, 8, 8, 4,
                       false, 0, true, true, {});
        run_fused_case(k_fg, "e256_k4096_bf16", M, 4096, 256, 256, 0, 8, 8, 4,
                       false, 0, false, true, {});
        /* Ling-3.0 / 3.1-VL / 3.2-Air: E=512, K=2560 (BF16 and F32 weights). */
        run_fused_case(k_fg, "ling_e512_k2560_bf16", M, 2560, 512, 512, 0, 8, 8, 4,
                       false, 0, false, true, {});
        run_fused_case(k_fg, "ling_e512_k2560_f32",  M, 2560, 512, 512, 0, 8, 8, 4,
                       true,  0, false, true, {});
    }
    /* Edge cases: EP slice, protected experts, BF16 bias, absent bias, non-pow2 M (3, 5, 17). */
    run_fused_case(k_fg, "edge_m3_ep_bf16bias",  3,  2560, 512, 128, 256, 8, 8, 4,
                   false, 1, true,  true,  {});
    run_fused_case(k_fg, "edge_m5_nobias_f32",   5,  2048, 256, 256,   0, 8, 8, 4,
                   true,  2, false, true,  { 3, 127 });
    run_fused_case(k_fg, "edge_m17_ep_prot",     17, 2560, 512, 256, 256, 8, 8, 4,
                   false, 0, true,  true,  { 0, 63, 255 });
    run_fused_case(k_fg, "edge_tiny_e128_k2048", 32, 2048, 128, 128,   0, 8, 8, 4,
                   true,  1, false, false, {});

    /* 3. A/B GPU timing comparison. */
    bench_ab(k_sc, k_fg, 2560, 512, false);
    bench_ab(k_sc, k_fg, 2560, 512, true);
    bench_ab(k_sc, k_fg, 2048, 256, false);
    bench_ab(k_sc, k_fg, 4096, 256, false);

    dlclose(h);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_bailing_gpu_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("\nlibr4d_bailing_gpu_test: all cases passed\n");
    return 0;
}
