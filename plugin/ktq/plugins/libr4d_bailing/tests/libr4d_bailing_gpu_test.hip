// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LoadLibrary in place of dlopen).
/* libr4d_bailing_gpu_test.hip -- RDNA 4 device tests for libr4d_bailing.so.
 *
 * Usage: libr4d_bailing_gpu_test /path/to/libr4d_bailing.so
 *
 * Verifies router_sigmoid_group_topk_scatter_f32 across:
 *   - Ling-3.0 / LingSante-3.1-air-VL / Ling-3.2-air geometry (512 experts, 8 groups, topk_group=4,
 *     top_k=8, route_scale=2.5, M in {1, 4, 16, 32, 128})
 *   - Ling-3.0-tiny geometry (128 experts, 8 groups, topk_group=4, top_k=8, M in {1, 12, 64})
 *   - EP slicing (expert_base + n_local < n_expert), protected experts (`protect`), optional
 *     bf16 gate fill, optional inverse scatter map (`inv`), and chained vs unchained parity.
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
            rank[(size_t)e] = p[(size_t)e] + bias[(size_t)e];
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
    if (!kc || !ka || kc() < 1) {
        std::fprintf(stderr, "missing kernel exports in %s\n", argv[1]);
        dlclose(h);
        return 2;
    }
    const RadKernelInfo* k = ka(0);
    if (!k || !k->launch) {
        dlclose(h);
        return 2;
    }

    run_case(k->launch, "ling30_m1_inv_gate",    1,   512, 512,   0, 8, 8, 4, true,  true,  {},       false);
    run_case(k->launch, "ling30_m4_chained",     4,   512, 512,   0, 8, 8, 4, true,  true,  {},       true);
    run_case(k->launch, "ling30_m16_ep_rank1",   16,  512, 256, 256, 8, 8, 4, false, true,  {},       false);
    run_case(k->launch, "ling30_m32_prot",       32,  512, 512,   0, 8, 8, 4, true,  true,  {3, 127}, true);
    run_case(k->launch, "ling30_m128_max",       128, 512, 512,   0, 8, 8, 4, true,  false, {},       false);
    run_case(k->launch, "tiny_m12_inv",          12,  128, 128,   0, 8, 8, 4, false, true,  {0, 63},  true);
    run_case(k->launch, "tiny_m64_ep",           64,  128,  64,  64, 8, 8, 4, true,  true,  {},       false);

    dlclose(h);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_bailing_gpu_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("libr4d_bailing_gpu_test: all cases passed\n");
    return 0;
}
