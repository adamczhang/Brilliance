// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LoadLibraryA, no one-GPU multi-rank loopback tests).
/* libr4d_nemochonk_gpu_test.hip: RDNA 4 device parity and chain=0/1 tests for libr4d_nemochonk.so.
 *
 * Usage: libr4d_nemochonk_gpu_test /path/to/libr4d_nemochonk.so
 *          [--bench-gemm-f32] [--stock <path.so> | --stock-dir <dir>]
 *
 * Verifies CPU reference parity and chain=0 vs chain=1 exactness across prefill, decode, SDSA,
 * GDP, MXFP4 MoE, MTP junction, upstream PR #1455/#1456 ports, and TP2 P2P/host-mailbox kernels.
 */
#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <rad_plugin.h>
#include "../r4d_gfx12_occupancy.h"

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
#include <memory>
#include <numeric>
#include <string>
#include <sys/stat.h>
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
            float sc = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 1.0f;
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
RadTensor mk_ts(void* data, uint32_t dt, std::initializer_list<int64_t> shp,
                std::initializer_list<int64_t> str) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = (uint32_t)shp.size();
    int i = 0;
    for (int64_t s : shp) t.shape[i++] = s;
    i = 0;
    for (int64_t st : str) t.stride[i++] = st;
    return t;
}
RadTensor mk_none() { return RadTensor{}; }

struct ScopedEnv {
    std::string key;
    bool had = false;
    std::string old_val;
    explicit ScopedEnv(const char* k) : key(k) {
        if (const char* v = std::getenv(k)) {
            had = true;
            old_val = v;
        }
    }
    void set(const char* v) const { setenv(key.c_str(), v, 1); }
    void unset() const { unsetenv(key.c_str()); }
    ~ScopedEnv() {
        if (had) setenv(key.c_str(), old_val.c_str(), 1);
        else     unsetenv(key.c_str());
    }
};

template <class Fn>
float time_gpu_us(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    HIPCHECK(hipDeviceSynchronize());
    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    HIPCHECK(hipEventCreate(&ev0));
    HIPCHECK(hipEventCreate(&ev1));
    HIPCHECK(hipEventRecord(ev0, nullptr));
    for (int i = 0; i < iters; ++i) fn();
    HIPCHECK(hipEventRecord(ev1, nullptr));
    HIPCHECK(hipEventSynchronize(ev1));
    float ms = 0.0f;
    HIPCHECK(hipEventElapsedTime(&ms, ev0, ev1));
    HIPCHECK(hipEventDestroy(ev0));
    HIPCHECK(hipEventDestroy(ev1));
    return (ms * 1000.0f) / (float)iters;
}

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

/* Opt-in A/B benchmark and full-matrix parity for nemo_gemm_nt_f32_bf16_wmma vs stock
 * libr4d.so / libgeneric.so gemm_nt_f32 on Nano and Flash router and gdp_ab shapes (M >= 65). */
bool gemm_f32_in_word_set(const char* set, const char* v) {
    if (!set || !v) return false;
    const size_t nv = std::strlen(v);
    const char* p = set;
    while (*p) {
        const char* e = std::strchr(p, ' ');
        const size_t l = e ? (size_t)(e - p) : std::strlen(p);
        if (l == nv && std::strncmp(p, v, nv) == 0) return true;
        p += l + (e ? 1 : 0);
    }
    return false;
}

bool gemm_f32_kernel_matches(const RadKernelInfo* k, const RadParam* params, int n_p) {
    if (!k || !k->op || std::strcmp(k->op, "gemm_nt_f32") != 0 ||
        k->domain != RAD_DOMAIN_DEVICE || !k->launch || k->layout != nullptr)
        return false;
    for (int i = 0; i < k->n_constraints; ++i) {
        const RadConstraint& c = k->constraints[i];
        if (!c.key) continue;
        if (std::strcmp(c.key, RAD_FACT_P2P) == 0) {
            if (c.op != RAD_C_EQ || c.ival != 1) return false;
            continue;
        }
        const RadParam* found = nullptr;
        for (int j = 0; j < n_p; ++j) {
            if (params[j].key && std::strcmp(params[j].key, c.key) == 0) {
                found = &params[j];
                break;
            }
        }
        if (!found) return false;
        if (c.op == RAD_C_IN) {
            if (found->kind != RAD_P_STR || !gemm_f32_in_word_set(c.sval, found->sval))
                return false;
        } else {
            if (found->kind != RAD_P_INT) return false;
            const long long v = found->ival;
            if (c.op == RAD_C_EQ  && !(v == c.ival)) return false;
            if (c.op == RAD_C_LE  && !(v <= c.ival)) return false;
            if (c.op == RAD_C_GE  && !(v >= c.ival)) return false;
            if (c.op == RAD_C_DIV && !(c.ival != 0 && (v % c.ival) == 0)) return false;
        }
    }
    return true;
}

struct StockGemmPlugin {
    void* handle = nullptr;
    std::string tag;
    std::vector<const RadKernelInfo*> kernels;
    ~StockGemmPlugin() { if (handle) dlclose(handle); }
    StockGemmPlugin() = default;
    StockGemmPlugin(const StockGemmPlugin&) = delete;
    StockGemmPlugin& operator=(const StockGemmPlugin&) = delete;
    StockGemmPlugin(StockGemmPlugin&& o) noexcept
        : handle(o.handle), tag(std::move(o.tag)), kernels(std::move(o.kernels)) {
        o.handle = nullptr;
    }
};

std::string plugin_tag_from_path(const std::string& p) {
    const size_t sl = p.find_last_of('/');
    std::string base = (sl == std::string::npos) ? p : p.substr(sl + 1);
    if (base.size() > 3 && base.compare(base.size() - 3, 3, ".so") == 0)
        base.resize(base.size() - 3);
    return base;
}

void collect_stock_paths_from_entry(const std::string& entry, std::vector<std::string>& out) {
    if (entry.empty()) return;
    struct stat st{};
    if (stat(entry.c_str(), &st) != 0) return;
    auto push_uniq = [&](const std::string& p) {
        if (std::find(out.begin(), out.end(), p) == out.end()) out.push_back(p);
    };
    if (S_ISDIR(st.st_mode)) {
        for (const char* name : { "libr4d.so", "libgeneric.so" }) {
            const std::string cand = entry + "/" + name;
            struct stat fst{};
            if (stat(cand.c_str(), &fst) == 0 && S_ISREG(fst.st_mode)) push_uniq(cand);
        }
    } else if (S_ISREG(st.st_mode)) {
        push_uniq(entry);
    }
}

std::vector<std::string> discover_stock_kernel_paths(const std::vector<std::string>& cli_paths,
                                                     const char* nemo_so_path) {
    std::vector<std::string> paths;
    if (!cli_paths.empty()) {
        for (const std::string& e : cli_paths) collect_stock_paths_from_entry(e, paths);
        return paths;
    }
    if (const char* env = std::getenv("RADIANCE_STOCK_KERNELS"); env && *env) {
        const char* p = env;
        while (*p) {
            const char* c = std::strchr(p, ':');
            const std::string item = c ? std::string(p, (size_t)(c - p)) : std::string(p);
            collect_stock_paths_from_entry(item, paths);
            if (!c) break;
            p = c + 1;
        }
        if (!paths.empty()) return paths;
    }
    std::vector<std::string> defaults = {
        "/opt/radiance/share/radiance/kernels",
        "/usr/local/share/radiance/kernels",
    };
    if (nemo_so_path) {
        const std::string sp(nemo_so_path);
        const size_t sl = sp.find_last_of('/');
        if (sl != std::string::npos) defaults.push_back(sp.substr(0, sl));
    }
    for (const std::string& d : defaults) {
        collect_stock_paths_from_entry(d, paths);
        if (!paths.empty()) break;
    }
    return paths;
}

void bench_gemm_nt_f32_ab(const RadKernelInfo* k_nemo,
                          const std::vector<std::string>& cli_stock,
                          const char* nemo_so_path) {
    if (!k_nemo) return;
    const std::vector<std::string> stock_paths = discover_stock_kernel_paths(cli_stock, nemo_so_path);
    std::vector<StockGemmPlugin> plugins;
    for (const std::string& sp : stock_paths) {
        void* sh = dlopen(sp.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!sh) {
            std::fprintf(stderr, "WARN: dlopen(%s) failed: %s\n", sp.c_str(), dlerror());
            if (!cli_stock.empty()) check(false, "explicit stock plugin dlopen");
            continue;
        }
        const auto skc = reinterpret_cast<int (*)()>(dlsym(sh, "rad_kernel_count"));
        const auto ska = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(sh, "rad_kernel_at"));
        const auto sop = reinterpret_cast<int (*)()>(dlsym(sh, "rad_plugin_open"));
        if (!skc || !ska || (sop && sop() != RAD_OK)) {
            std::fprintf(stderr, "WARN: stock plugin %s missing exports or open failed\n", sp.c_str());
            dlclose(sh);
            if (!cli_stock.empty()) check(false, "explicit stock plugin exports/open");
            continue;
        }
        StockGemmPlugin pl;
        pl.handle = sh;
        pl.tag = plugin_tag_from_path(sp);
        const int n = skc();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = ska(i);
            if (k && k->op && std::strcmp(k->op, "gemm_nt_f32") == 0 &&
                k->domain == RAD_DOMAIN_DEVICE && k->launch) {
                pl.kernels.push_back(k);
                std::printf("BENCH gemm_f32 stock_row=%s:%s prio=%d layout=%d\n",
                            pl.tag.c_str(), k->name ? k->name : "?", k->priority,
                            k->layout != nullptr ? 1 : 0);
            }
        }
        plugins.push_back(std::move(pl));
    }
    if (plugins.empty()) {
        std::printf("WARN: no stock libr4d.so / libgeneric.so found; pass --stock-dir <dir> or "
                    "RADIANCE_STOCK_KERNELS=<dir> for A/B timing\n");
    }

    struct GemmF32Shape {
        const char* tag;
        int N;
        int K;
        bool w_f32;
    };
    const GemmF32Shape shapes[] = {
        { "nano_router_bf16",  512, 3072, false },
        { "nano_router_f32",   512, 3072, true  },
        { "flash_router_bf16", 512, 5632, false },
        { "flash_router_f32",  512, 5632, true  },
        { "nano_gdp_ab_tp2",    48, 3072, false },
        { "nano_gdp_ab_tp1",    96, 3072, false },
        { "flash_gdp_ab_tp2",   80, 5632, false },
        { "flash_gdp_ab_tp1",  160, 5632, false },
    };
    const int ms[] = { 65, 128, 256, 512, 1024, 2048, 4096 };
    constexpr int kMaxM = 4096;

    struct StockCand {
        int plugin_idx;
        const char* tag;
        const RadKernelInfo* k;
    };

    int n_ab = 0, n_wins = 0, n_bf16 = 0, n_f32 = 0;
    double log_sum_all = 0.0, log_sum_bf16 = 0.0, log_sum_f32 = 0.0;

    for (const GemmF32Shape& sh : shapes) {
        std::vector<uint16_t> ha((size_t)kMaxM * sh.K);
        for (auto& x : ha) x = f2bf(rndf(-1.0f, 1.0f));
        std::vector<uint16_t> hb_bf;
        std::vector<float> hb_f32;
        if (sh.w_f32) {
            hb_f32.resize((size_t)sh.N * sh.K);
            for (auto& x : hb_f32) x = rndf(-1.0f, 1.0f);
        } else {
            hb_bf.resize((size_t)sh.N * sh.K);
            for (auto& x : hb_bf) x = f2bf(rndf(-1.0f, 1.0f));
        }
        DevBuf<uint16_t> da(ha);
        DevBuf<uint16_t> db_bf(sh.w_f32 ? std::vector<uint16_t>(1, 0u) : hb_bf);
        DevBuf<float>    db_f32(sh.w_f32 ? hb_f32 : std::vector<float>(1, 0.0f));
        DevBuf<float>    dy_nemo((size_t)kMaxM * sh.N);
        DevBuf<float>    dy_stock((size_t)kMaxM * sh.N);

        for (int M : ms) {
            const size_t y_cnt = (size_t)M * sh.N;
            RadTensor ts_nemo[3] = {
                mk_t(da.ptr, RAD_BF16, {M, sh.K}),
                sh.w_f32 ? mk_t(db_f32.ptr, RAD_F32, {sh.N, sh.K})
                         : mk_t(db_bf.ptr, RAD_BF16, {sh.N, sh.K}),
                mk_t(dy_nemo.ptr, RAD_F32, {M, sh.N}),
            };
            RadParam ps[5] = {
                RAD_INT("M", M), RAD_INT("N", sh.N), RAD_INT("K", sh.K),
                RAD_STR("dtype", "bf16"),
                RAD_STR("w_dtype", sh.w_f32 ? "f32" : "bf16"),
            };
            RadArgs a_nemo{ ts_nemo, 3, ps, 5, nullptr, 0, nullptr };

            HIPCHECK(hipMemset(dy_nemo.ptr, 0, y_cnt * sizeof(float)));
            check(k_nemo->launch(&a_nemo, nullptr) == RAD_OK, "bench gemm_f32 nemo launch");
            HIPCHECK(hipDeviceSynchronize());
            std::vector<float> got_nemo(y_cnt);
            HIPCHECK(hipMemcpy(got_nemo.data(), dy_nemo.ptr, y_cnt * sizeof(float),
                               hipMemcpyDeviceToHost));

            /* Verify sampled rows (edges, cliff boundary, middle) against CPU FP64 reference. */
            const int sample_rows[] = { 0, 1, 63, 64, M / 2, M - 1 };
            float max_rel_cpu = 0.0f;
            double cpu_num = 0.0, cpu_den = 0.0;
            for (int ri = 0; ri < 6; ++ri) {
                const int m = sample_rows[ri];
                if (m < 0 || m >= M) continue;
                bool dup = false;
                for (int pj = 0; pj < ri; ++pj) if (sample_rows[pj] == m) dup = true;
                if (dup) continue;
                for (int n = 0; n < sh.N; ++n) {
                    double acc = 0.0;
                    if (sh.w_f32) {
                        for (int k = 0; k < sh.K; ++k)
                            acc += (double)bf2f(ha[(size_t)m * sh.K + k]) *
                                   (double)hb_f32[(size_t)n * sh.K + k];
                    } else {
                        for (int k = 0; k < sh.K; ++k)
                            acc += (double)bf2f(ha[(size_t)m * sh.K + k]) *
                                   (double)bf2f(hb_bf[(size_t)n * sh.K + k]);
                    }
                    const float ref = (float)acc;
                    const float d = got_nemo[(size_t)m * sh.N + n] - ref;
                    max_rel_cpu = std::max(max_rel_cpu,
                                           std::fabs(d) / std::max(1.0f, std::fabs(ref)));
                    cpu_num += (double)d * (double)d;
                    cpu_den += (double)ref * (double)ref;
                }
            }
            const double rel_l2_cpu = std::sqrt(cpu_num / std::max(1e-12, cpu_den));
            check(max_rel_cpu < 5e-3f && rel_l2_cpu < 1e-3,
                  "bench gemm_f32 nemo vs CPU FP64 parity");

            const float nemo_us = time_gpu_us([&] {
                check(k_nemo->launch(&a_nemo, nullptr) == RAD_OK, "bench gemm_f32 nemo time");
            }, 5, 30);

            /* Select highest-priority matching stock kernel across libr4d / libgeneric. */
            std::vector<StockCand> cands;
            for (int pi = 0; pi < (int)plugins.size(); ++pi) {
                for (const RadKernelInfo* k : plugins[(size_t)pi].kernels) {
                    if (gemm_f32_kernel_matches(k, ps, 5))
                        cands.push_back(StockCand{ pi, plugins[(size_t)pi].tag.c_str(), k });
                }
            }
            std::sort(cands.begin(), cands.end(), [](const StockCand& a, const StockCand& b) {
                if (a.k->priority != b.k->priority) return a.k->priority > b.k->priority;
                return a.plugin_idx < b.plugin_idx;
            });

            RadTensor ts_stock[3] = { ts_nemo[0], ts_nemo[1],
                                      mk_t(dy_stock.ptr, RAD_F32, {M, sh.N}) };
            const StockCand* win = nullptr;
            void* st_inst = nullptr;
            std::unique_ptr<DevBuf<uint8_t>> st_scr;
            int64_t st_scr_bytes = 0;

            for (const StockCand& cd : cands) {
                void* inst = nullptr;
                if (cd.k->init) {
                    if (cd.k->init(ps, 5, 0, 1, &inst) != RAD_OK) continue;
                }
                RadArgs sa{ ts_stock, 3, ps, 5, nullptr, 0, inst };
                const int64_t sb = cd.k->scratch ? cd.k->scratch(&sa) : 0;
                if (sb < 0) {
                    if (cd.k->fini && inst) cd.k->fini(inst);
                    continue;
                }
                std::unique_ptr<DevBuf<uint8_t>> scr;
                if (sb > 0) {
                    scr.reset(new DevBuf<uint8_t>((size_t)sb));
                    sa.scratch = scr->ptr;
                    sa.scratch_bytes = sb;
                }
                HIPCHECK(hipMemset(dy_stock.ptr, 0, y_cnt * sizeof(float)));
                if (cd.k->launch(&sa, nullptr) == RAD_OK) {
                    HIPCHECK(hipDeviceSynchronize());
                    win = &cd;
                    st_inst = inst;
                    st_scr = std::move(scr);
                    st_scr_bytes = sb;
                    break;
                }
                if (cd.k->fini && inst) cd.k->fini(inst);
            }

            if (win) {
                std::vector<float> got_stock(y_cnt);
                HIPCHECK(hipMemcpy(got_stock.data(), dy_stock.ptr, y_cnt * sizeof(float),
                                   hipMemcpyDeviceToHost));
                float max_rel = 0.0f;
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < y_cnt; ++i) {
                    const float d = got_nemo[i] - got_stock[i];
                    max_rel = std::max(max_rel,
                                       std::fabs(d) / std::max(1.0f, std::fabs(got_stock[i])));
                    num += (double)d * (double)d;
                    den += (double)got_stock[i] * (double)got_stock[i];
                }
                const double rel_l2 = std::sqrt(num / std::max(1e-12, den));
                check(max_rel < 5e-3f && rel_l2 < 1e-3,
                      "bench gemm_f32 nemo vs stock parity");

                RadArgs a_stock{ ts_stock, 3, ps, 5,
                                 st_scr ? (void*)st_scr->ptr : nullptr, st_scr_bytes, st_inst };
                const float stock_us = time_gpu_us([&] {
                    check(win->k->launch(&a_stock, nullptr) == RAD_OK, "bench gemm_f32 stock time");
                }, 5, 30);
                if (win->k->fini && st_inst) win->k->fini(st_inst);

                const double speedup = (nemo_us > 0.0f) ? ((double)stock_us / (double)nemo_us) : 0.0;
                ++n_ab;
                if (speedup > 1.0) ++n_wins;
                if (speedup > 0.0) {
                    const double lg = std::log(speedup);
                    log_sum_all += lg;
                    if (sh.w_f32) { log_sum_f32 += lg; ++n_f32; }
                    else          { log_sum_bf16 += lg; ++n_bf16; }
                }
                std::printf("BENCH gemm_f32 shape=%-17s w=%-4s M=%4d N=%3d K=%4d | "
                            "nemo_us=%7.2f | stock_us=%7.2f | speedup=%5.2fx | "
                            "max_rel=%.2e rel_l2=%.2e | stock=%s:%s\n",
                            sh.tag, sh.w_f32 ? "f32" : "bf16", M, sh.N, sh.K,
                            nemo_us, stock_us, speedup, max_rel, rel_l2,
                            win->tag, win->k->name ? win->k->name : "?");
            } else {
                std::printf("BENCH gemm_f32 shape=%-17s w=%-4s M=%4d N=%3d K=%4d | "
                            "nemo_us=%7.2f | stock_us=    n/a | speedup=  n/a | "
                            "cpu_rel=%.2e cpu_l2=%.2e | stock=none\n",
                            sh.tag, sh.w_f32 ? "f32" : "bf16", M, sh.N, sh.K,
                            nemo_us, max_rel_cpu, rel_l2_cpu);
            }
        }
    }

    if (n_ab > 0) {
        const double geo_all  = std::exp(log_sum_all / (double)n_ab);
        const double geo_bf16 = (n_bf16 > 0) ? std::exp(log_sum_bf16 / (double)n_bf16) : 0.0;
        const double geo_f32  = (n_f32 > 0)  ? std::exp(log_sum_f32 / (double)n_f32)  : 0.0;
        std::printf("BENCH gemm_f32 SUMMARY points=%d nemo_wins=%d stock_wins=%d | "
                    "geomean_all=%.2fx geomean_bf16=%.2fx geomean_f32=%.2fx\n",
                    n_ab, n_wins, n_ab - n_wins, geo_all, geo_bf16, geo_f32);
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

/* 3. relu2_clamped_had_quant_i8g (chain=0/1) */
void test_relu2_fused(const RadKernelInfo* ki_i8) {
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

/* 4b. Local fused wres_write_read_norm_had_quant_i8g, wres_write_read2_norm_had_quant_i8g,
 *     and wres_write_readout_rmsnorm (n=3072, streams=3, u+u2, chain=0/1). */
void test_wres_write_read_local(const RadKernelInfo* kw1, const RadKernelInfo* kw2,
                                const RadKernelInfo* kwro) {
    const int M = 4, n = 3072, S = 3, group = 256;
    const float mf = 0.2f, eps = 1e-5f;
    std::vector<uint16_t> hS0((size_t)M * S * n), hu((size_t)M * n), hu2((size_t)M * n);
    std::vector<float> wl(S), rl(S), r1(S), r2(S), ro(S), w1(n), w2(n), wo(n);
    for (auto& x : hS0) x = f2bf(rndf(-1.0f, 1.0f));
    for (auto& x : hu)  x = f2bf(rndf(-1.0f, 1.0f));
    for (auto& x : hu2) x = f2bf(rndf(-1.0f, 1.0f));
    for (int k = 0; k < S; ++k) {
        wl[k] = rndf(-1.0f, 1.0f); rl[k] = rndf(-1.0f, 1.0f);
        r1[k] = rndf(-1.0f, 1.0f); r2[k] = rndf(-1.0f, 1.0f); ro[k] = rndf(-1.0f, 1.0f);
    }
    for (int j = 0; j < n; ++j) {
        w1[j] = rndf(0.5f, 1.5f); w2[j] = rndf(0.5f, 1.5f); wo[j] = rndf(0.5f, 1.5f);
    }

    std::vector<uint16_t> hS_ref = hS0;
    float beta[3], gamma[3];
    for (int k = 0; k < S; ++k) {
        beta[k]  = bf2f(f2bf(2.0f * sigmoidf_(wl[k])));
        gamma[k] = bf2f(f2bf(1.0f - mf * sigmoidf_(-rl[k])));
    }
    for (int m = 0; m < M; ++m) {
        for (int j = 0; j < n; ++j) {
            float uv = bf2f(f2bf(bf2f(hu[(size_t)m * n + j]) + bf2f(hu2[(size_t)m * n + j])));
            for (int k = 0; k < S; ++k) {
                size_t idx = ((size_t)m * S + k) * n + j;
                float keep = bf2f(f2bf(bf2f(hS_ref[idx]) * gamma[k]));
                hS_ref[idx] = f2bf(keep + uv * beta[k]);
            }
        }
    }

    auto cpu_port = [&](const std::vector<float>& r, const std::vector<float>& g,
                        std::vector<uint16_t>& rx, std::vector<int8_t>& rq, std::vector<float>& rs) {
        rx.resize((size_t)M * n);
        std::vector<float> out((size_t)M * n);
        float rw[3];
        for (int k = 0; k < S; ++k) rw[k] = bf2f(f2bf(sigmoidf_(r[k])));
        for (int m = 0; m < M; ++m) {
            float ss = 0.0f;
            for (int j = 0; j < n; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < S; ++k) acc += rw[k] * bf2f(hS_ref[((size_t)m * S + k) * n + j]);
                acc = bf2f(f2bf(acc));
                out[(size_t)m * n + j] = acc;
                ss += acc * acc;
            }
            float inv = 1.0f / std::sqrt(ss / n + eps);
            for (int j = 0; j < n; ++j) {
                uint16_t hb = f2bf((out[(size_t)m * n + j] * inv) * g[j]);
                rx[(size_t)m * n + j] = hb;
                out[(size_t)m * n + j] = bf2f(hb);
            }
        }
        ref_had_quant_i8g(out, M, n, group, rq, rs);
    };
    std::vector<uint16_t> rx1, rx2, ryo;
    std::vector<int8_t> rq1, rq2, rqo_unused;
    std::vector<float> rs1, rs2, rso_unused;
    cpu_port(r1, w1, rx1, rq1, rs1);
    cpu_port(r2, w2, rx2, rq2, rs2);
    cpu_port(ro, wo, ryo, rqo_unused, rso_unused);

    DevBuf<uint16_t> du(hu), du2(hu2);
    DevBuf<float> dwl(wl), drl(rl), dr1(r1), dr2(r2), dro(ro), dw1(w1), dw2(w2), dwo(wo);
    DevBuf<int8_t> dq10((size_t)M * n), dq11((size_t)M * n);
    DevBuf<float>  ds10((size_t)M * (n / group)), ds11((size_t)M * (n / group));
    DevBuf<uint16_t> dx10((size_t)M * n), dx11((size_t)M * n);

    for (int ch = 0; ch < 2; ++ch) {
        DevBuf<uint16_t> dS(hS0);
        RadTensor ts[] = {
            mk_t(du.ptr, RAD_BF16, {M, n}), mk_t(du2.ptr, RAD_BF16, {M, n}),
            mk_t(dwl.ptr, RAD_F32, {S}), mk_t(drl.ptr, RAD_F32, {S}),
            mk_t(dS.ptr, RAD_BF16, {M, S * n}),
            mk_t(dr1.ptr, RAD_F32, {S}), mk_t(dw1.ptr, RAD_F32, {n}),
            mk_t(ch ? dq11.ptr : dq10.ptr, RAD_I8, {M, n}),
            mk_t(ch ? ds11.ptr : ds10.ptr, RAD_F32, {M, n / group}),
            mk_t(ch ? dx11.ptr : dx10.ptr, RAD_BF16, {M, n}),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", S), RAD_INT("group", group),
            RAD_F64("max_forget", mf), RAD_F64("eps", eps),
            RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
        };
        RadArgs args{ ts, 10, ps, 8, nullptr, 0 };
        check(kw1->launch(&args, nullptr) == RAD_OK, "wres_write_read_i8g launch");
        HIPCHECK(hipDeviceSynchronize());
        if (ch == 0) check(dS.to_host() == hS_ref, "wres_write_read_i8g S bit-exact");
    }
    auto gq10 = dq10.to_host(), gq11 = dq11.to_host();
    auto gs10 = ds10.to_host(), gs11 = ds11.to_host();
    auto gx10 = dx10.to_host(), gx11 = dx11.to_host();
    check(gq10 == gq11 && gs10 == gs11 && gx10 == gx11, "wres_write_read_i8g chain=0 == chain=1");
    int md1 = 0;
    for (size_t i = 0; i < rq1.size(); ++i) md1 = std::max(md1, std::abs((int)gq10[i] - (int)rq1[i]));
    check(md1 <= 1, "wres_write_read_i8g q8 parity <= 1");

    DevBuf<int8_t> dq2a((size_t)M * n), dq2b((size_t)M * n);
    DevBuf<float>  ds2a((size_t)M * (n / group)), ds2b((size_t)M * (n / group));
    DevBuf<uint16_t> dx2a((size_t)M * n), dx2b((size_t)M * n);
    {
        DevBuf<uint16_t> dS(hS0);
        RadTensor ts[] = {
            mk_t(du.ptr, RAD_BF16, {M, n}), mk_t(du2.ptr, RAD_BF16, {M, n}),
            mk_t(dwl.ptr, RAD_F32, {S}), mk_t(drl.ptr, RAD_F32, {S}),
            mk_t(dS.ptr, RAD_BF16, {M, S * n}),
            mk_t(dr1.ptr, RAD_F32, {S}), mk_t(dw1.ptr, RAD_F32, {n}),
            mk_t(dr2.ptr, RAD_F32, {S}), mk_t(dw2.ptr, RAD_F32, {n}),
            mk_t(dq2a.ptr, RAD_I8, {M, n}), mk_t(ds2a.ptr, RAD_F32, {M, n / group}),
            mk_t(dx2a.ptr, RAD_BF16, {M, n}),
            mk_t(dq2b.ptr, RAD_I8, {M, n}), mk_t(ds2b.ptr, RAD_F32, {M, n / group}),
            mk_t(dx2b.ptr, RAD_BF16, {M, n}),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", S), RAD_INT("group", group),
            RAD_F64("max_forget", mf), RAD_F64("eps", eps),
            RAD_STR("dtype", "bf16"), RAD_INT("chain", 1),
        };
        RadArgs args{ ts, 15, ps, 8, nullptr, 0 };
        check(kw2->launch(&args, nullptr) == RAD_OK, "wres_write_read2_i8g launch");
        HIPCHECK(hipDeviceSynchronize());
        check(dS.to_host() == hS_ref, "wres_write_read2_i8g S bit-exact");
    }
    auto gq2a = dq2a.to_host(), gq2b = dq2b.to_host();
    int md2 = 0;
    for (size_t i = 0; i < rq2.size(); ++i) md2 = std::max(md2, std::abs((int)gq2b[i] - (int)rq2[i]));
    check(gq2a == gq10 && md2 <= 1, "wres_write_read2_i8g matches read1 bit-exact and read2 <= 1");

    DevBuf<uint16_t> dy0((size_t)M * n), dy1((size_t)M * n);
    for (int ch = 0; ch < 2; ++ch) {
        DevBuf<uint16_t> dS(hS0);
        RadTensor ts[] = {
            mk_t(du.ptr, RAD_BF16, {M, n}), mk_t(du2.ptr, RAD_BF16, {M, n}),
            mk_t(dwl.ptr, RAD_F32, {S}), mk_t(drl.ptr, RAD_F32, {S}),
            mk_t(dS.ptr, RAD_BF16, {M, S * n}),
            mk_t(dro.ptr, RAD_F32, {S}), mk_t(dwo.ptr, RAD_F32, {n}),
            mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {M, n}),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", S),
            RAD_F64("max_forget", mf), RAD_F64("eps", eps),
            RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
        };
        RadArgs args{ ts, 8, ps, 7, nullptr, 0 };
        check(kwro->launch(&args, nullptr) == RAD_OK, "wres_write_readout_rmsnorm launch");
        HIPCHECK(hipDeviceSynchronize());
        if (ch == 0) check(dS.to_host() == hS_ref, "wres_write_readout_rmsnorm S bit-exact");
    }
    auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
    int ulp_ro = 0;
    for (size_t i = 0; i < ryo.size(); ++i)
        ulp_ro = std::max(ulp_ro, std::abs((int)gy0[i] - (int)ryo[i]));
    check(gy0 == gy1 && ulp_ro <= 1, "wres_write_readout_rmsnorm parity <= 1 ULP");
    std::printf("  ok wres_write_read(1|2|out) (n=3072)  md1=%d md2=%d ulp_ro=%d\n",
                md1, md2, ulp_ro);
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

/* 5b. The fused router's experts, their order and their weights against nemo_router_sigmoid_topk_f32 on the logits it
 *     wrote, bit for bit, at every number of rows: plain logits, saturated ones (the sigmoid of many is 1 and the bias
 *     decides), and ones with exact and near ties. `sorted` / `off` / `cnt` against a stable sort by expert. */
void test_router_fused_order(const RadKernelInfo* ki, const RadKernelInfo* k_topk) {
    const int K = 3072, E = 512, top_k = 10;
    const float route_scale = 2.0f;
    long rows = 0, off_ids = 0, off_ew = 0, off_table = 0;
    for (int kind = 0; kind < 3; ++kind) {
        std::vector<uint16_t> hw((size_t)E * K);
        std::vector<float> hbias(E);
        const float amp = kind == 1 ? 1.5f : 0.1f;
        for (auto& v : hw) v = f2bf(rndf(-amp, amp));
        for (int e = 0; e < E; ++e) hbias[e] = kind == 1 ? rndf(-1e-6f, 1e-6f) : kind == 2 ? 0.0f : rndf(-0.2f, 0.2f);
        if (kind == 2)   /* groups of four experts: two alike, two a last place of one value apart */
            for (int e = 0; e < E; ++e)
                for (int k = 0; k < K; ++k) {
                    uint16_t v = hw[(size_t)(e & ~3) * K + k];
                    if ((e & 3) > 1 && k == (e & 3)) v ^= 1;
                    hw[(size_t)e * K + k] = v;
                }
        DevBuf<uint16_t> dw(hw);
        DevBuf<float> dbias(hbias);
        for (int M = 1; M <= 64; ++M) {
            std::vector<uint16_t> hx((size_t)M * K);
            for (auto& v : hx) v = f2bf(rndf(-1.0f, 1.0f));
            DevBuf<uint16_t> dx(hx);
            DevBuf<float> dlg((size_t)M * E), dew((size_t)M * top_k), rew((size_t)M * top_k);
            DevBuf<int32_t> did((size_t)M * top_k), rid((size_t)M * top_k), dsort((size_t)M * top_k), doff(E + 1), dcnt(E);
            RadParam ps[] = { RAD_INT("M", M), RAD_INT("K", K), RAD_INT("n_expert", E), RAD_INT("n_local", E),
                              RAD_INT("top_k", top_k), RAD_INT("norm", 1), RAD_INT("expert_base", 0),
                              RAD_F64("route_scale", route_scale), RAD_STR("dtype", "bf16"), RAD_INT("chain", 0) };
            void* ws = nullptr;
            if (ki->init) check(ki->init(ps, 9, 0, 1, &ws) == RAD_OK, "router init");
            RadTensor ts[] = { mk_t(dx.ptr, RAD_BF16, {M, K}), mk_t(dw.ptr, RAD_BF16, {E, K}), mk_t(dbias.ptr, RAD_F32, {E}),
                               mk_t(dlg.ptr, RAD_F32, {M, E}), mk_t(did.ptr, RAD_I32, {M, top_k}), mk_t(dew.ptr, RAD_F32, {M, top_k}),
                               mk_t(dsort.ptr, RAD_I32, {M * top_k}), mk_t(doff.ptr, RAD_I32, {E + 1}), mk_t(dcnt.ptr, RAD_I32, {E}) };
            RadArgs a{};
            a.t = ts; a.n_t = 9; a.p = ps; a.n_p = 10; a.instance = ws;
            check(ki->launch(&a, nullptr) == RAD_OK, "router launch");
            RadTensor tr[] = { mk_t(dlg.ptr, RAD_F32, {M, E}), mk_t(dbias.ptr, RAD_F32, {E}),
                               mk_t(rid.ptr, RAD_I32, {M, top_k}), mk_t(rew.ptr, RAD_F32, {M, top_k}) };
            RadParam pr[] = { RAD_INT("M", M), RAD_INT("n_expert", E), RAD_INT("top_k", top_k), RAD_INT("norm", 1),
                              RAD_INT("bias_logit", 0), RAD_F64("route_scale", route_scale), RAD_STR("dtype", "f32"), RAD_INT("chain", 0) };
            RadArgs ar{ tr, 4, pr, 8, nullptr, 0 };
            check(k_topk->launch(&ar, nullptr) == RAD_OK, "router_topk launch");
            HIPCHECK(hipDeviceSynchronize());
            if (ki->fini && ws) ki->fini(ws);
            const auto gi = did.to_host(), ri = rid.to_host(), so = dsort.to_host(), of = doff.to_host(), cn = dcnt.to_host();
            const auto gw = dew.to_host(), rw = rew.to_host();
            for (int m = 0; m < M; ++m) {
                ++rows;
                off_ids += std::memcmp(&gi[(size_t)m * top_k], &ri[(size_t)m * top_k], top_k * 4) != 0;
                off_ew += std::memcmp(&gw[(size_t)m * top_k], &rw[(size_t)m * top_k], top_k * 4) != 0;
            }
            std::vector<int32_t> want(M * top_k);
            for (int i = 0; i < M * top_k; ++i) want[i] = i;
            std::stable_sort(want.begin(), want.end(), [&](int l, int r) { return ri[l] < ri[r]; });
            std::vector<int32_t> n(E, 0);
            for (int32_t e : ri) ++n[e];
            int32_t at = 0;
            bool fine = so == want && cn == n;
            for (int e = 0; e < E; ++e) { fine = fine && of[e] == at; at += n[e]; }
            off_table += !(fine && of[E] == at);
        }
    }
    std::printf("  %s router_sigmoid order: %ld rows, other experts or order %ld, other weights %ld, wrong tables %ld\n",
                off_ids || off_ew || off_table ? "FAIL" : "ok", rows, off_ids, off_ew, off_table);
    check(!off_ids && !off_ew && !off_table, "fused router against router_topk_f32");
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

    /* Verify TP2 flat-row CU-multiple path (H=12, V=64, N=1, default 64 WGs x 192 thr). */
    {
        const int M3 = 4, H3 = 12, n_sl3 = 4;
        std::vector<uint16_t> hq3((size_t)M3 * H3 * K), hk3((size_t)M3 * H3 * N * K),
                              hv3((size_t)M3 * H3 * N * V), ha3((size_t)M3 * H3), hb3((size_t)M3 * H3 * N);
        std::vector<float> hal3(H3), hdt3(H3), hst3((size_t)n_sl3 * H3 * V * K);
        for (auto& x : hq3) x = f2bf(rndf(-1.0f, 1.0f));
        for (auto& x : hk3) x = f2bf(rndf(-1.0f, 1.0f));
        for (auto& x : hv3) x = f2bf(rndf(-1.0f, 1.0f));
        for (auto& x : ha3) x = f2bf(rndf(-1.5f, 1.5f));
        for (auto& x : hb3) x = f2bf(rndf(-1.5f, 1.5f));
        for (auto& x : hal3) x = rndf(-2.0f, 0.0f);
        for (auto& x : hdt3) x = rndf(-1.0f, 1.0f);
        for (auto& x : hst3) x = rndf(-0.15f, 0.15f);
        for (int h = 0; h < H3; ++h) {
            float* fb = hst3.data() + (size_t)3 * H3 * V * K + (size_t)h * V * K;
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
        std::vector<int32_t> hsidx3 = { 0, 1, 2, 3 };
        std::vector<int32_t> hcu3   = { 0, M3 };
        std::vector<int32_t> hacc3  = { 2 };
        std::vector<int32_t> hini3  = { 1 };
        DevBuf<uint16_t> dq3(hq3), dk3(hk3), dv3(hv3), da3(ha3), db3(hb3);
        DevBuf<float> dal3(hal3), ddt3(hdt3);
        DevBuf<int32_t> dsidx3(hsidx3), dcu3(hcu3), dacc3(hacc3), dini3(hini3);
        DevBuf<float> dst3_u(hst3), dst3_f0(hst3), dst3_f1(hst3);
        DevBuf<uint16_t> do3_u((size_t)M3 * H3 * V), do3_f0((size_t)M3 * H3 * V),
                         do3_f1((size_t)M3 * H3 * V);
        for (int pass = 0; pass < 3; ++pass) {
            float* dst_p = (pass == 0) ? dst3_u.ptr : (pass == 1 ? dst3_f0.ptr : dst3_f1.ptr);
            uint16_t* do_p = (pass == 0) ? do3_u.ptr : (pass == 1 ? do3_f0.ptr : do3_f1.ptr);
            RadTensor ts[] = {
                mk_t(dq3.ptr, RAD_BF16, {M3, H3 * K}), mk_t(dk3.ptr, RAD_BF16, {M3, H3 * N * K}),
                mk_t(dv3.ptr, RAD_BF16, {M3, H3 * N * V}), mk_t(da3.ptr, RAD_BF16, {M3, H3}),
                mk_t(db3.ptr, RAD_BF16, {M3, H3 * N}), mk_t(dal3.ptr, RAD_F32, {H3}),
                mk_t(ddt3.ptr, RAD_F32, {H3}),
                mk_t(dst_p, RAD_F32, {n_sl3, H3, V, K}),
                mk_t(dsidx3.ptr, RAD_I32, {1, 4}), mk_t(dcu3.ptr, RAD_I32, {2}),
                mk_t(dacc3.ptr, RAD_I32, {1}), mk_t(dini3.ptr, RAD_I32, {1}),
                mk_t(do_p, RAD_BF16, {M3, H3 * V}),
            };
            RadParam ps[] = {
                RAD_INT("M", M3), RAD_INT("heads", H3), RAD_INT("head_k", K), RAD_INT("head_v", V),
                RAD_INT("householder", N), RAD_F64("scale", scale), RAD_F64("l2_eps", eps),
                RAD_STR("mode", "verify"), RAD_STR("state_form", "anchor"),
                RAD_STR("dtype", "bf16"), RAD_INT("chain", pass == 2 ? 1 : 0),
            };
            RadArgs args{};
            args.t = ts; args.n_t = 13;
            args.p = ps; args.n_p = 11;
            args.instance = (pass == 0) ? nullptr : inst;
            check(ki->launch(&args, nullptr) == RAD_OK, "gdp_update flat H=12 anchor launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto o3_u = do3_u.to_host(), o3_f0 = do3_f0.to_host(), o3_f1 = do3_f1.to_host();
        auto s3_u = dst3_u.to_host(), s3_f0 = dst3_f0.to_host(), s3_f1 = dst3_f1.to_host();
        check(o3_f0 == o3_u && o3_f0 == o3_f1, "gdp_update flat H=12 output exact");
        check(s3_f0 == s3_u && s3_f0 == s3_f1, "gdp_update flat H=12 state exact");
        /* Spot-check head 0, 1, 5, 11 against CPU replay + update. */
        float max_od = 0.0f;
        for (int h : {0, 1, 5, 11}) {
            std::vector<float> S(V * K);
            for (int i = 0; i < V * K; ++i) S[i] = hst3[(size_t)h * V * K + i];
            const float* fb = hst3.data() + (size_t)3 * H3 * V * K + (size_t)h * V * K;
            for (int i = 0; i < 2; ++i) {
                const float* rb = fb + (size_t)i * R;
                const float alpha = std::exp(rb[0]);
                for (int d = 0; d < V * K; ++d) S[d] *= alpha;
                for (int j = 0; j < N; ++j) {
                    const float* kb = rb + 1 + j * (K + V + 1);
                    const float bt = kb[K + V];
                    for (int e = 0; e < V; ++e) {
                        float pred = 0.0f;
                        for (int d = 0; d < K; ++d) pred += S[e * K + d] * kb[d];
                        const float u = bt * (kb[K + e] - pred);
                        for (int d = 0; d < K; ++d) S[e * K + d] += u * kb[d];
                    }
                }
            }
            for (int t = 0; t < M3; ++t) {
                const float dec = std::exp(-std::exp(hal3[h]) *
                                           softplus20_(bf2f(ha3[(size_t)t * H3 + h]) + hdt3[h]));
                for (int d = 0; d < V * K; ++d) S[d] *= dec;
                for (int j = 0; j < N; ++j) {
                    float kn[128], nrm = 0.0f;
                    for (int d = 0; d < K; ++d) {
                        kn[d] = bf2f(hk3[((size_t)t * H3 * N + h * N + j) * K + d]);
                        nrm += kn[d] * kn[d];
                    }
                    const float inv = 1.0f / std::sqrt(nrm + eps);
                    for (int d = 0; d < K; ++d) kn[d] *= inv;
                    const float bt = sigmoidf_(bf2f(hb3[(size_t)t * H3 * N + h * N + j]));
                    for (int e = 0; e < V; ++e) {
                        float pred = 0.0f;
                        for (int d = 0; d < K; ++d) pred += S[e * K + d] * kn[d];
                        const float u = bt * (bf2f(hv3[((size_t)t * H3 * N + h * N + j) * V + e]) - pred);
                        for (int d = 0; d < K; ++d) S[e * K + d] += u * kn[d];
                    }
                }
                float qn[128], qnrm = 0.0f;
                for (int d = 0; d < K; ++d) {
                    qn[d] = bf2f(hq3[((size_t)t * H3 + h) * K + d]);
                    qnrm += qn[d] * qn[d];
                }
                const float qinv = scale / std::sqrt(qnrm + eps);
                for (int d = 0; d < K; ++d) qn[d] *= qinv;
                for (int e = 0; e < V; ++e) {
                    float acc = 0.0f;
                    for (int d = 0; d < K; ++d) acc += S[e * K + d] * qn[d];
                    max_od = std::max(max_od,
                                      std::fabs(bf2f(o3_f0[((size_t)t * H3 + h) * V + e]) - bf2f(f2bf(acc))));
                }
            }
        }
        check(max_od < 1e-2f, "gdp_update flat H=12 CPU parity");
        std::printf("  ok gdp_update flat H=12 V=64 N=1     max_od=%.6f exact=%d chain_exact=%d\n",
                    max_od, (int)(o3_f0 == o3_u && s3_f0 == s3_u),
                    (int)(o3_f0 == o3_f1 && s3_f0 == s3_f1));
    }
    if (ki->fini && inst) ki->fini(inst);
}

/* 7. layernorm_bf16 (n=128 1-wave + n=256 general, M=4 chain=0/1 + M=4096 LDS race regression) */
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
        std::printf("  ok layernorm_bf16 (n=%3d,M=4)         max_diff=%.6f chain_exact=%d\n",
                    n, md, (int)(gy0 == gy1));
    }

    /* Full prefill grid M=4096 regression test for multi-wave LDS race in layernorm_gen_kernel. */
    {
        const int M = 4096, uM = 16, n = 256;
        const float eps = 1e-6f;
        std::vector<uint16_t> hxu((size_t)uM * n), hx((size_t)M * n);
        std::vector<float> hw(n), hb(n);
        for (auto& v : hxu) v = f2bf(rndf(-2.0f, 2.0f));
        for (auto& v : hw) v = rndf(0.5f, 1.5f);
        for (auto& v : hb) v = rndf(-0.5f, 0.5f);
        std::vector<uint16_t> ref_u((size_t)uM * n);
        for (int m = 0; m < uM; ++m) {
            float s = 0.0f;
            for (int j = 0; j < n; ++j) s += bf2f(hxu[(size_t)m * n + j]);
            const float mean = s / (float)n;
            float var = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float d = bf2f(hxu[(size_t)m * n + j]) - mean;
                var += d * d;
            }
            const float inv = 1.0f / std::sqrt(var / (float)n + eps);
            for (int j = 0; j < n; ++j)
                ref_u[(size_t)m * n + j] = f2bf((bf2f(hxu[(size_t)m * n + j]) - mean) * inv * hw[j] + hb[j]);
        }
        for (int m = 0; m < M; ++m)
            std::copy_n(hxu.data() + (size_t)(m % uM) * n, n, hx.data() + (size_t)m * n);

        DevBuf<uint16_t> dx(hx), dy((size_t)M * n);
        DevBuf<float> dw(hw), db(hb);
        RadTensor ts[] = {
            mk_t(dx.ptr, RAD_BF16, {M, n}), mk_t(dw.ptr, RAD_F32, {n}),
            mk_t(db.ptr, RAD_F32, {n}), mk_t(dy.ptr, RAD_BF16, {M, n}),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_F64("eps", eps),
                          RAD_STR("dtype", "bf16"), RAD_INT("chain", 0) };
        RadArgs args{ ts, 4, ps, 5, nullptr, 0 };
        check(ki->launch(&args, nullptr) == RAD_OK, "layernorm_bf16 M=4096 launch");
        HIPCHECK(hipDeviceSynchronize());
        auto gy = dy.to_host();
        float md = 0.0f;
        for (int m = 0; m < M; ++m) {
            const size_t ro = (size_t)(m % uM) * n;
            const size_t go = (size_t)m * n;
            for (int j = 0; j < n; ++j)
                md = std::max(md, std::fabs(bf2f(gy[go + j]) - bf2f(ref_u[ro + j])));
        }
        check(md < 2e-2f, "layernorm_bf16 M=4096 LDS race parity");
        std::printf("  ok layernorm_bf16 (n=256,M=4096)      max_diff=%.6f\n", md);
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
        std::memcpy(&got_p, &gp0[2 * i + 0], 4);
        if (gi0[i] != exp_g || got_p != exp_g || gp0[2 * i + 1] != hval[i]) ok = false;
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

/* 11. layernorm_had_quant_i8g (n=3072 & n=5632, M=4 & M=4096 LDS race regression, chain=0/1) */
void test_layernorm_had_quant_i8g(const RadKernelInfo* ki) {
    const int grp = 256;
    const float eps = 1e-6f;
    for (int n : {3072, 5632}) {
        std::vector<float> hw(n), hb(n);
        for (auto& v : hw) v = rndf(0.5f, 1.5f);
        for (auto& v : hb) v = rndf(-0.2f, 0.2f);
        DevBuf<float> dw(hw), db(hb);

        for (int M : {4, 4096}) {
            const int uM = std::min(M, 16);
            std::vector<uint16_t> hxu((size_t)uM * n), hx((size_t)M * n);
            for (auto& v : hxu) v = f2bf(rndf(-1.5f, 1.5f));
            for (int m = 0; m < M; ++m)
                std::copy_n(hxu.data() + (size_t)(m % uM) * n, n, hx.data() + (size_t)m * n);

            std::vector<int8_t> ref_qu((size_t)uM * n);
            std::vector<float> ref_su((size_t)uM * (n / grp));
            for (int m = 0; m < uM; ++m) {
                double mean = 0.0;
                for (int c = 0; c < n; ++c) mean += bf2f(hxu[(size_t)m * n + c]);
                mean /= n;
                double var = 0.0;
                for (int c = 0; c < n; ++c) {
                    double d = bf2f(hxu[(size_t)m * n + c]) - mean;
                    var += d * d;
                }
                float inv = 1.0f / std::sqrt((float)(var / n) + eps);
                std::vector<float> y(n);
                for (int c = 0; c < n; ++c) {
                    float v = (bf2f(hxu[(size_t)m * n + c]) - (float)mean) * inv * hw[c] + hb[c];
                    y[c] = bf2f(f2bf(v));
                }
                for (int g0 = 0; g0 < n; g0 += 128) fwht128(&y[g0]);
                for (int g = 0; g < n / grp; ++g) {
                    float mx = 0.0f;
                    for (int c = 0; c < grp; ++c) mx = std::max(mx, std::fabs(y[g * grp + c]));
                    float sc = mx > 0.0f ? (mx / 127.0f) : 1.0f;
                    ref_su[(size_t)m * (n / grp) + g] = sc;
                    for (int c = 0; c < grp; ++c) {
                        int q = (int)std::lrintf(y[g * grp + c] / sc);
                        ref_qu[(size_t)m * n + g * grp + c] = (int8_t)std::max(-127, std::min(127, q));
                    }
                }
            }

            DevBuf<uint16_t> dx(hx);
            DevBuf<float> ds0((size_t)M * (n / grp)), ds1((size_t)M * (n / grp));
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
            for (int m = 0; m < M; ++m) {
                const size_t ro = (size_t)(m % uM) * n;
                const size_t go = (size_t)m * n;
                for (int c = 0; c < n; ++c)
                    md = std::max(md, std::abs((int)gq0[go + c] - (int)ref_qu[ro + c]));
            }
            check(md <= 1, "layernorm_had_quant_i8g int8 parity <= 1");
            std::printf("  ok layernorm_had_quant_i8g (n=%d,M=%4d) max_q_diff=%d chain_exact=%d\n",
                        n, M, md, (int)(gq0 == gq1 && gs0 == gs1));
        }
    }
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

    const int ne = 16, top_k = 4;
    const int K = 256, N = 256; /* up: [N, K], down: [K, N] */
    const int n0 = (ne + 1) / 2, n1 = ne / 2;
    const float limit = 16.0f;

    /* Test both M=1 (default WGS=64 chained path, 256<=384 waves) and M=4 (WGS=256). */
    for (int M : {1, 4}) {
        const int T = M * top_k;
        std::vector<uint16_t> hx((size_t)M * K);
        for (auto& v : hx) v = f2bf(rndf(-1.5f, 1.5f));

        /* Build routing: single-token experts at M=1, mix of 1/2/3-token + dropped slots at M=4. */
        std::vector<int32_t> hoff(ne + 1, 0), hsor(T, -1);
        int cur = 0;
        const int counts1[16] = { 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0 }; /* sum = 4 */
        const int counts4[16] = { 0, 1, 2, 0, 1, 3, 0, 1, 0, 2, 0, 0, 1, 0, 1, 0 }; /* sum = 12 */
        const int* counts = (M == 1) ? counts1 : counts4;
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
        std::printf("  ok moe_mxfp4_decode (M=%d E=16)        up_rel=%.5f dn_rel=%.5f chain_exact=%d\n",
                    M, max_up_err, max_dn_rel, (int)(gq0 == gq1 && gsc0 == gsc1 && gy0 == gy1));
    }

    /* Also verify M=16 (FP16 LDS K=768) and M=24,32 (L2-staged 4-WG/CU + LDS fallback K=768). */
    for (int M_hi : {16, 24, 32}) {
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
        DevBuf<uint8_t> dq0_h((size_t)T_h * N_h), dq1_h((size_t)T_h * N_h), dq_fb((size_t)T_h * N_h);
        DevBuf<float> dsc0_h((size_t)T_h * (N_h / 32)), dsc1_h((size_t)T_h * (N_h / 32)),
                      dsc_fb((size_t)T_h * (N_h / 32));
        DevBuf<uint16_t> dy0_h((size_t)T_h * K_h), dy1_h((size_t)T_h * K_h);
        int64_t up_sb = 0;
        {
            RadParam p_probe[] = {
                RAD_INT("M", M_hi), RAD_INT("N", N_h), RAD_INT("K", K_h),
                RAD_INT("n_expert", ne_h), RAD_INT("top_k", tk_h),
                RAD_F64("limit", limit), RAD_INT("round", 1),
                RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", 0),
            };
            RadArgs a_probe{ nullptr, 0, p_probe, 9, nullptr, 0 };
            if (k_up->scratch) up_sb = k_up->scratch(&a_probe);
        }
        DevBuf<uint8_t> dup_scr((size_t)std::max<int64_t>(up_sb, 1));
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
            RadArgs aup{ tup, 9, pup, 9, up_sb > 0 ? (void*)dup_scr.ptr : nullptr, up_sb };
            check(k_up->launch(&aup, nullptr) == RAD_OK, "moe_mxfp4_up M=16/24/32 launch");

            if (ch == 0 && up_sb > 0) {
                /* Verify bit-exact parity between L2-staged scratch path and null-scratch LDS fallback. */
                tup[7] = mk_t(dq_fb.ptr, RAD_F8E4M3, {T_h, N_h});
                tup[8] = mk_t(dsc_fb.ptr, RAD_F32, {T_h, N_h / 32});
                RadArgs aup_fb{ tup, 9, pup, 9, nullptr, 0 };
                check(k_up->launch(&aup_fb, nullptr) == RAD_OK, "moe_mxfp4_up LDS fallback launch");
            }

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
            check(k_dn->launch(&adn, nullptr) == RAD_OK, "moe_mxfp4_down M=16/24/32 launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto gqh0 = dq0_h.to_host(), gqh1 = dq1_h.to_host();
        auto gsch0 = dsc0_h.to_host(), gsch1 = dsc1_h.to_host();
        auto gyh0 = dy0_h.to_host(), gyh1 = dy1_h.to_host();
        check(gqh0 == gqh1 && gsch0 == gsch1 && gyh0 == gyh1, "moe_mxfp4 M=16/24/32 chain=0 == chain=1");
        if (up_sb > 0) {
            auto gqfb = dq_fb.to_host();
            auto gscfb = dsc_fb.to_host();
            check(gqh0 == gqfb && gsch0 == gscfb, "moe_mxfp4_up L2-staged == LDS fallback bit-exact");
        }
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

    /* Exercise 64-WG persistent loop at n = 8448 (66 logical channel blocks -> 64 WGs). */
    {
        const int n8 = 8448, slen8 = 4, st8 = 8;
        std::vector<uint16_t> hx8((size_t)slen8 * n8), hw8((size_t)n8 * wid),
                              hcs8((size_t)n8 * st8);
        for (auto& v : hx8)  v = f2bf(rndf(-1.2f, 1.2f));
        for (auto& v : hw8)  v = f2bf(rndf(-0.7f, 0.7f));
        for (auto& v : hcs8) v = f2bf(rndf(-0.8f, 0.8f));
        std::vector<int32_t> hcu8 = { 0, slen8 }, hsidx8 = { 0 }, hhini8 = { 1 };
        DevBuf<uint16_t> dx8(hx8), dw8(hw8), dcs0(hcs8), dcs1(hcs8),
                         dy0((size_t)slen8 * n8), dy1((size_t)slen8 * n8);
        DevBuf<int32_t> dcu8(hcu8), dsidx8(hsidx8), dhini8(hhini8);
        for (int ch = 0; ch < 2; ++ch) {
            RadTensor ts[] = {
                mk_t(dx8.ptr, RAD_BF16, {slen8, n8}),
                mk_t(dw8.ptr, RAD_BF16, {n8, wid}),
                mk_t(ch ? dcs1.ptr : dcs0.ptr, RAD_BF16, {1, n8, st8}),
                mk_t(dcu8.ptr, RAD_I32, {2}),
                mk_none(),
                mk_t(dsidx8.ptr, RAD_I32, {1}),
                mk_t(dhini8.ptr, RAD_I32, {1}),
                mk_none(),
                mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {slen8, n8}),
            };
            RadParam ps[] = {
                RAD_INT("M", slen8), RAD_INT("n", n8), RAD_INT("width", 4),
                RAD_INT("dilation", 1), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs args{ ts, 9, ps, 6, nullptr, 0 };
            check(ki->launch(&args, nullptr) == RAD_OK, "ple_conv_w4 n=8448 launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
        auto gcs0 = dcs0.to_host(), gcs1 = dcs1.to_host();
        check(gy0 == gy1 && gcs0 == gcs1, "ple_conv_w4 n=8448 chain=0 == chain=1");
        float md = 0.0f;
        for (int c : {0, 127, 4096, 8191, 8192, 8320, 8447}) {
            const uint16_t* hc = &hcs8[(size_t)c * st8];
            for (int t = 0; t < slen8; ++t) {
                float acc = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const int src = t - 3 + j;
                    const float v = src >= 0 ? bf2f(hx8[(size_t)src * n8 + c]) : bf2f(hc[src + 3]);
                    acc += v * bf2f(hw8[(size_t)c * 4 + j]);
                }
                md = std::max(md, std::fabs(bf2f(gy0[(size_t)t * n8 + c]) - bf2f(f2bf(siluf_(acc)))));
            }
            for (int i = 0; i < 3; ++i) {
                const int src = slen8 - 3 + i;
                check(gcs0[(size_t)c * st8 + i] == hx8[(size_t)src * n8 + c],
                      "ple_conv_w4 n=8448 tail state exact");
            }
        }
        check(md < 2e-2f, "ple_conv_w4 n=8448 output parity");
        std::printf("  ok ple_conv_w4 (n=8448 64-WG)         max_diff=%.6f chain_exact=%d\n",
                    md, (int)(gy0 == gy1 && gcs0 == gcs1));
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

static bool gpu_test_allow_ranks(int need_ranks, int ndev, const char* what) {
    if (ndev >= need_ranks) return true;
    std::printf("  [SKIP] %s (needs %d GPUs, visible=%d)\n", what, need_ranks, ndev);
    return false;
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

/* 16. ar_wres_write_readout_rmsnorm (reduce_u2=0/1) & mtp_ar sharded eh (2-rank loopback) */
void test_r5_ar_fusions(const RadKernelInfo* k_ro, const RadKernelInfo* k_eh) {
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

    /* 16b: mtp_ar_enorm_hnorm (shard_rank=0/1) */
    {
        auto hemb0 = rbf(M * n), hemb1 = rbf(M * n), hhid = rbf(M * n);
        auto hen = rf32(n), hhn = rf32(n);
        std::vector<uint16_t> hemb_sum((size_t)M * n);
        for (size_t i = 0; i < hemb_sum.size(); ++i)
            hemb_sum[i] = f2bf(bf2f(hemb0[i]) + bf2f(hemb1[i]));
        auto rms_f = [&](const std::vector<uint16_t>& src, int row, const std::vector<float>& g,
                         std::vector<float>& out_f) {
            double ss = 0.0;
            for (int c = 0; c < n; ++c) { float v = bf2f(src[(size_t)row * n + c]); ss += (double)v * v; }
            float rs = 1.0f / std::sqrt((float)(ss / n) + eps);
            out_f.resize((size_t)n);
            for (int c = 0; c < n; ++c) {
                uint16_t hb = f2bf((bf2f(src[(size_t)row * n + c]) * rs) * g[(size_t)c]);
                out_f[(size_t)c] = bf2f(hb);
            }
        };
        std::vector<float> ref_eh((size_t)M * 2 * n);
        for (int m = 0; m < M; ++m) {
            std::vector<float> a, b;
            rms_f(hemb_sum, m, hen, a);
            rms_f(hhid, m, hhn, b);
            for (int c = 0; c < n; ++c) {
                ref_eh[(size_t)m * 2 * n + c]     = a[c];
                ref_eh[(size_t)m * 2 * n + n + c] = b[c];
            }
        }
        std::vector<int8_t> rq_eh; std::vector<float> rs_eh;
        ref_had_quant_i8g(ref_eh, M, 2 * n, grp, rq_eh, rs_eh);

        DevBuf<uint16_t> demb0(hemb0), demb1(hemb1), dhid(hhid);
        DevBuf<float> den(hen), dhn(hhn);
        DevBuf<int8_t> dqe0((size_t)M * 2 * n), dqe1((size_t)M * 2 * n);
        DevBuf<float> dse0((size_t)M * (2 * n / grp)), dse1((size_t)M * (2 * n / grp));

        int md_l = 0, md_r = 0;
        for (int ch = 0; ch < 2; ++ch) {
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
            };
            std::thread t0(run_r, 0), t1(run_r, 1);
            t0.join(); t1.join();
            HIPCHECK(hipStreamSynchronize(st[0]));
            HIPCHECK(hipStreamSynchronize(st[1]));

            auto gqe0 = dqe0.to_host(), gqe1 = dqe1.to_host();
            for (int m = 0; m < M; ++m) {
                for (int c = 0; c < n; ++c) {
                    md_l = std::max(md_l, std::abs((int)gqe0[(size_t)m * 2 * n + c] - (int)rq_eh[(size_t)m * 2 * n + c]));
                    md_r = std::max(md_r, std::abs((int)gqe1[(size_t)m * 2 * n + n + c] - (int)rq_eh[(size_t)m * 2 * n + n + c]));
                }
            }
        }
        check(md_l <= 1 && md_r <= 1, "mtp_ar sharded eh i8 parity <= 1");
        std::printf("  ok mtp_ar_sharded_eh (n=3072)         md_l=%d md_r=%d\n", md_l, md_r);
    }

    HIPCHECK(hipStreamDestroy(st[0]));
    HIPCHECK(hipStreamDestroy(st[1]));
    k_ro->fini(inst[0]);
    k_ro->fini(inst[1]);
}

void test_r6_kernels(const RadKernelInfo* k_had128, const RadKernelInfo* k_had256,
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

    /* 1b. Issue #404 regression: 3D bf16[64, 24, 128] -> i8[64, 3072], f32[64, 24] (n=3072). */
    for (int grp : {128, 256}) {
        const RadKernelInfo* k = (grp == 128) ? k_had128 : k_had256;
        const int M = 64, H = 24, D = 128, n = H * D;
        std::vector<uint16_t> hx((size_t)M * n);
        std::vector<float> hxf((size_t)M * n);
        for (size_t i = 0; i < hx.size(); ++i) {
            hx[i] = f2bf(rndf(-2.5f, 2.5f));
            hxf[i] = bf2f(hx[i]);
        }
        std::vector<int8_t> rq;
        std::vector<float> rs;
        ref_had_quant_i8g(hxf, M, n, grp, rq, rs);

        DevBuf<uint16_t> dx((size_t)M * n);
        DevBuf<int8_t>   dq((size_t)M * n);
        DevBuf<float>    ds((size_t)M * (n / grp));
        dx.from_host(hx);

        RadTensor ts[3] = {
            mk_t(dx.ptr, RAD_BF16, {M, H, D}),
            mk_t(dq.ptr, RAD_I8,   {M, n}),
            mk_t(ds.ptr, RAD_F32,  {M, n / grp}),
        };
        RadParam ps[5] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", grp),
            RAD_STR("dtype", "bf16"), RAD_INT("chain", 1),
        };
        RadArgs a{ ts, 3, ps, 5, nullptr, 0, nullptr };
        check(k->launch(&a, nullptr) == RAD_OK, "verify_had_quant_i8g 3D [64,24,128] launch");
        HIPCHECK(hipDeviceSynchronize());
        auto qh = dq.to_host();
        auto sh = ds.to_host();
        int md = 0;
        for (size_t i = 0; i < rq.size(); ++i) md = std::max(md, std::abs((int)qh[i] - (int)rq[i]));
        float ms = 0.0f;
        for (size_t i = 0; i < rs.size(); ++i) ms = std::max(ms, std::fabs(sh[i] - rs[i]));
        check(md <= 1 && ms < 1e-4f, "verify_had_quant_i8g 3D [64,24,128] parity");
        std::printf("  ok verify_had_quant_i8g 3D (g=%d)    md=%d ms=%.2e\n", grp, md, ms);
    }

    /* 2. sdsa_dense_prep (M=4, idx_k=3072, topk=64, chain=0/1). */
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

    /* 17a: nemo_ar_wres_write_2rank_bf16_host (local u+u2 before 2-rank AR) */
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

/* 18. Chained 96x3 paired kpar2 int8 WMMA decode GEMM (K=384 fc2 & K=768 gdp_out, M=4 & M=20). */
void test_gemm_i8a8_kpar2(const RadKernelInfo* k) {
    check(k && k->layout && k->relayout && k->unrelayout, "gemm_i8a8_kpar2 layout hooks present");
    if (!k || !k->layout || !k->relayout || !k->unrelayout) return;

    RadEncoding enc;
    rad_enc_clear(&enc);
    rad_enc_copy_str(enc.scheme, "affine");
    rad_enc_copy_str(enc.transform, "fwht128");
    rad_enc_add_plane(&enc, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&enc, "scale", RAD_BF16, 1, 128);

    const char* env_blk = std::getenv("RADIANCE_NEMO_KPAR2_BLOCKS");
    const int blk_pref = (env_blk && std::atoi(env_blk) == 64) ? 64 : 128;
    const int N = 3072, grp = 128;
    for (int K : {384, 768}) {
        const int nkb = K / grp;
        const int kw = (blk_pref == 64 && (nkb % 6) == 0) ? 6 : 3;
        std::vector<int8_t> hw((size_t)N * K);
        std::vector<uint16_t> hws((size_t)N * nkb);
        for (size_t i = 0; i < hw.size(); ++i)
            hw[i] = (int8_t)std::clamp((int)std::lrintf(rndf(-100.0f, 100.0f)), -127, 127);
        for (size_t i = 0; i < hws.size(); ++i)
            hws[i] = f2bf(rndf(0.002f, 0.02f));

        RadParam lp[] = {
            RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", grp), RAD_STR("dtype", "i8a8h"),
        };
        const int sel_w = 0, sel_s = 1;
        RadTensor pl_w = mk_t(hw.data(), RAD_I8, {N, K});
        RadTensor pl_s = mk_t(hws.data(), RAD_BF16, {N, nkb});
        RadLayout lw{}, ls{};
        check(k->layout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, &lw) == RAD_OK, "kpar2 layout w");
        check(k->layout(lp, 4, 3, &enc, &sel_s, &pl_s, 1, &ls) == RAD_OK, "kpar2 layout s");
        check(lw.tag && std::strcmp(lw.tag, "r4d.i8h.w.frag64") == 0, "kpar2 w tag matches libr4d");
        check(ls.tag && std::strcmp(ls.tag, "r4d.i8.s.t16") == 0, "kpar2 s tag matches libr4d");

        std::vector<uint8_t> pw((size_t)lw.bytes);
        std::vector<uint16_t> ps((size_t)(ls.bytes / 2));
        check(k->relayout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, pw.data(), lw.bytes) == RAD_OK,
              "kpar2 relayout w");
        check(k->relayout(lp, 4, 3, &enc, &sel_s, &pl_s, 1, ps.data(), ls.bytes) == RAD_OK,
              "kpar2 relayout s");

        std::vector<int8_t> un_w(hw.size());
        std::vector<uint16_t> un_s(hws.size());
        RadTensor upl_w = mk_t(un_w.data(), RAD_I8, {N, K});
        RadTensor upl_s = mk_t(un_s.data(), RAD_BF16, {N, nkb});
        check(k->unrelayout(lp, 4, 2, &enc, &sel_w, pw.data(), lw.bytes, &upl_w, 1) == RAD_OK &&
              un_w == hw, "kpar2 unrelayout w roundtrip");
        check(k->unrelayout(lp, 4, 3, &enc, &sel_s, ps.data(), ls.bytes, &upl_s, 1) == RAD_OK &&
              un_s == hws, "kpar2 unrelayout s roundtrip");

        DevBuf<uint8_t> dw(pw);
        DevBuf<uint16_t> dws(ps);

        for (int M : {4, 20}) {
            std::vector<int8_t> ha((size_t)M * K);
            std::vector<float> has((size_t)M * nkb);
            for (size_t i = 0; i < ha.size(); ++i)
                ha[i] = (int8_t)std::clamp((int)std::lrintf(rndf(-100.0f, 100.0f)), -127, 127);
            for (size_t i = 0; i < has.size(); ++i)
                has[i] = rndf(0.005f, 0.03f);

            std::vector<uint16_t> ref_y((size_t)M * N);
            std::vector<float> ref_f64((size_t)M * N);
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < N; ++r) {
                    double acc64 = 0.0;
                    float wpart[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                    for (int g = 0; g < nkb; ++g) {
                        int32_t isum = 0;
                        for (int j = 0; j < grp; ++j) {
                            isum += (int32_t)hw[(size_t)r * K + g * grp + j] *
                                    (int32_t)ha[(size_t)m * K + g * grp + j];
                        }
                        const float sc32 = bf2f(hws[(size_t)r * nkb + g]) * has[(size_t)m * nkb + g];
                        wpart[g % kw] = std::fma((float)isum, sc32, wpart[g % kw]);
                        acc64 += (double)isum * (double)bf2f(hws[(size_t)r * nkb + g]) *
                                 (double)has[(size_t)m * nkb + g];
                    }
                    float acc32 = 0.0f;
                    for (int w = 0; w < kw; ++w) acc32 += wpart[w];
                    ref_y[(size_t)m * N + r]   = f2bf(acc32);
                    ref_f64[(size_t)m * N + r] = (float)acc64;
                }
            }

            DevBuf<int8_t> da(ha);
            DevBuf<float> das(has);
            DevBuf<uint16_t> dy0((size_t)M * N), dy1((size_t)M * N);
            for (int ch : {0, 1}) {
                RadTensor ts[] = {
                    mk_t(da.ptr,  RAD_I8,   {M, K}),
                    mk_t(das.ptr, RAD_F32,  {M, nkb}),
                    mk_t(dw.ptr,  RAD_I8,   {N, K}),
                    mk_t(dws.ptr, RAD_BF16, {N, nkb}),
                    mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {M, N}),
                };
                RadParam ps_run[] = {
                    RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                    RAD_INT("group", grp), RAD_STR("dtype", "i8a8h"), RAD_INT("chain", ch),
                };
                RadArgs args{ ts, 5, ps_run, 6, nullptr, 0, nullptr };
                check(k->launch(&args, nullptr) == RAD_OK, "kpar2 launch");
            }
            HIPCHECK(hipDeviceSynchronize());
            auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
            auto bf_ord = [](uint16_t u) -> int {
                return (u & 0x8000u) ? -(int)(u & 0x7FFFu) : (int)u;
            };
            int max_ulp = 0;
            float max_rel = 0.0f;
            for (size_t i = 0; i < ref_y.size(); ++i) {
                max_ulp = std::max(max_ulp, std::abs(bf_ord(gy0[i]) - bf_ord(ref_y[i])));
                const float denom = std::max(1.0f, std::fabs(ref_f64[i]));
                max_rel = std::max(max_rel, std::fabs(bf2f(gy0[i]) - ref_f64[i]) / denom);
            }
            check(gy0 == gy1, "kpar2 chain=0 == chain=1");
            check(max_ulp <= 1 && max_rel < 2e-2f, "kpar2 bf16 parity <= 1 ULP");
            std::printf("  ok nemo_gemm_i8a8_kpar2 (K=%d,M=%d)   max_ulp=%d max_rel=%.2e chain_eq=%d\n",
                        K, M, max_ulp, max_rel, (int)(gy0 == gy1));
        }
    }

    /* Verify ROCm gfx1201 177..184-VGPR occupancy hole repair math (WGP & CU reporting). */
    check(r4d_gfx12_repair_occ_math(1, 180, 16384, 0, 512, 2048, 65536) == 2,
          "gfx12 180-VGPR 512-thr WGP 1->2 repair");
    check(r4d_gfx12_repair_occ_math(7, 179, 2560, 0, 128, 2048, 65536) == 8,
          "gfx12 179-VGPR 128-thr WGP 7->8 repair");
    check(r4d_gfx12_repair_occ_math(3, 184, 2560, 0, 128, 1024, 65536) == 4,
          "gfx12 184-VGPR 128-thr CU 3->4 repair");
    check(r4d_gfx12_repair_occ_math(1, 180, 49152, 0, 512, 2048, 65536) == 1,
          "gfx12 >32KiB LDS untouched");
    check(r4d_gfx12_repair_occ_math(1, 192, 16384, 0, 512, 2048, 65536) == 1,
          "gfx12 outside 177..184 untouched");
}

void test_gemm_i8a8_kpar2_ext(int n_k, const RadKernelInfo* (*ka)(int)) {
    struct Case {
        const char* name;
        int N, K, kw;
        bool check_roundtrip;
    };
    const Case cases[] = {
        { "nemo_gemm_i8a8_kpar2_ext_p1",  2048, 3072, 4, true  },
        { "nemo_gemm_i8a8_kpar2_ext_p1",  2560, 3072, 4, false },
        { "nemo_gemm_i8a8_kpar2_ext_p1",  3072, 2048, 3, false },
        { "nemo_gemm_i8a8_kpar2_ext_p1",  3072, 3072, 3, false },
        { "nemo_gemm_i8a8_kpar2_ext_p1",  3072, 6144, 3, false },
        { "nemo_gemm_i8a8_kpar2_ext_p2",  4608, 3072, 4, false },
        { "nemo_gemm_i8a8_kpar2_ext_p2",  6144, 3072, 3, false },
        { "nemo_gemm_i8a8_kpar2_ext_p3",  9216, 3072, 3, true  },
        { "nemo_gemm_i8a8_kpar2_ext_p4", 12288, 3072, 3, false },
    };

    RadEncoding enc;
    rad_enc_clear(&enc);
    rad_enc_copy_str(enc.scheme, "affine");
    rad_enc_copy_str(enc.transform, "fwht128");
    rad_enc_add_plane(&enc, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&enc, "scale", RAD_BF16, 1, 128);

    auto bf_ord = [](uint16_t u) -> int {
        return (u & 0x8000u) ? -(int)(u & 0x7FFFu) : (int)u;
    };

    const char* env_blk = std::getenv("RADIANCE_NEMO_KPAR2_BLOCKS");
    const int blk_pref = (env_blk && std::atoi(env_blk) == 64) ? 64 : 128;
    const int grp = 128;
    for (const Case& cs : cases) {
        const RadKernelInfo* k = find_kernel(n_k, ka, cs.name);
        check(k && k->layout && k->relayout && k->unrelayout, "kpar2_ext row present");
        if (!k || !k->layout || !k->relayout || !k->unrelayout) continue;

        const int N = cs.N, K = cs.K, nkb = K / grp;
        const int kw = (blk_pref == 128)
            ? 3
            : (((nkb % 6) == 0) ? 6 : (((nkb % 4) == 0) ? 4 : 3));
        std::vector<int8_t> hw((size_t)N * K);
        std::vector<uint16_t> hws((size_t)N * nkb);
        for (size_t i = 0; i < hw.size(); ++i)
            hw[i] = (int8_t)std::clamp((int)std::lrintf(rndf(-100.0f, 100.0f)), -127, 127);
        for (size_t i = 0; i < hws.size(); ++i)
            hws[i] = f2bf(rndf(0.002f, 0.02f));

        RadParam lp[] = {
            RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", grp), RAD_STR("dtype", "i8a8h"),
        };
        const int sel_w = 0, sel_s = 1;
        RadTensor pl_w = mk_t(hw.data(), RAD_I8, {N, K});
        RadTensor pl_s = mk_t(hws.data(), RAD_BF16, {N, nkb});
        RadLayout lw{}, ls{};
        check(k->layout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, &lw) == RAD_OK, "kpar2_ext layout w");
        check(k->layout(lp, 4, 3, &enc, &sel_s, &pl_s, 1, &ls) == RAD_OK, "kpar2_ext layout s");
        check(lw.tag && std::strcmp(lw.tag, "r4d.i8h.w.frag64") == 0, "kpar2_ext w tag");
        check(ls.tag && std::strcmp(ls.tag, "r4d.i8.s.t16") == 0, "kpar2_ext s tag");

        std::vector<uint8_t> pw((size_t)lw.bytes);
        std::vector<uint16_t> ps((size_t)(ls.bytes / 2));
        check(k->relayout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, pw.data(), lw.bytes) == RAD_OK,
              "kpar2_ext relayout w");
        check(k->relayout(lp, 4, 3, &enc, &sel_s, &pl_s, 1, ps.data(), ls.bytes) == RAD_OK,
              "kpar2_ext relayout s");
        if (cs.check_roundtrip) {
            std::vector<int8_t> un_w(hw.size());
            std::vector<uint16_t> un_s(hws.size());
            RadTensor upl_w = mk_t(un_w.data(), RAD_I8, {N, K});
            RadTensor upl_s = mk_t(un_s.data(), RAD_BF16, {N, nkb});
            check(k->unrelayout(lp, 4, 2, &enc, &sel_w, pw.data(), lw.bytes, &upl_w, 1) == RAD_OK &&
                  un_w == hw, "kpar2_ext unrelayout w roundtrip");
            check(k->unrelayout(lp, 4, 3, &enc, &sel_s, ps.data(), ls.bytes, &upl_s, 1) == RAD_OK &&
                  un_s == hws, "kpar2_ext unrelayout s roundtrip");
        }

        DevBuf<uint8_t> dw(pw);
        DevBuf<uint16_t> dws(ps);
        for (int M : {4, 8}) {
            std::vector<int8_t> ha((size_t)M * K);
            std::vector<float> has((size_t)M * nkb);
            for (size_t i = 0; i < ha.size(); ++i)
                ha[i] = (int8_t)std::clamp((int)std::lrintf(rndf(-100.0f, 100.0f)), -127, 127);
            for (size_t i = 0; i < has.size(); ++i)
                has[i] = rndf(0.005f, 0.03f);

            DevBuf<int8_t> da(ha);
            DevBuf<float> das(has);
            DevBuf<uint16_t> dy0((size_t)M * N), dy1((size_t)M * N);
            for (int ch : {0, 1}) {
                RadTensor ts[] = {
                    mk_t(da.ptr,  RAD_I8,   {M, K}),
                    mk_t(das.ptr, RAD_F32,  {M, nkb}),
                    mk_t(dw.ptr,  RAD_I8,   {N, K}),
                    mk_t(dws.ptr, RAD_BF16, {N, nkb}),
                    mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {M, N}),
                };
                RadParam ps_run[] = {
                    RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                    RAD_INT("group", grp), RAD_STR("dtype", "i8a8h"), RAD_INT("chain", ch),
                };
                RadArgs args{ ts, 5, ps_run, 6, nullptr, 0, nullptr };
                check(k->launch(&args, nullptr) == RAD_OK, "kpar2_ext launch");
            }
            HIPCHECK(hipDeviceSynchronize());
            auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
            check(gy0 == gy1, "kpar2_ext chain=0 == chain=1");

            /* Sample rows across every 32-row pair boundary so large N stays fast in debug builds. */
            const int row_step = (N <= 3072) ? 16 : 32;
            const int row_offs[] = {0, 1, 15, 16, 31};
            int max_ulp = 0;
            float max_rel = 0.0f;
            for (int m : {0, 3, M - 1}) {
                for (int r0 = 0; r0 < N; r0 += row_step) {
                    for (int off : row_offs) {
                        const int r = r0 + off;
                        if (r >= N || (row_step == 16 && off >= 16)) continue;
                        double acc64 = 0.0;
                        float wpart[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                        for (int g = 0; g < nkb; ++g) {
                            int32_t isum = 0;
                            for (int j = 0; j < grp; ++j) {
                                isum += (int32_t)hw[(size_t)r * K + g * grp + j] *
                                        (int32_t)ha[(size_t)m * K + g * grp + j];
                            }
                            const float sc32 = bf2f(hws[(size_t)r * nkb + g]) * has[(size_t)m * nkb + g];
                            wpart[g % kw] = std::fma((float)isum, sc32, wpart[g % kw]);
                            acc64 += (double)isum * (double)bf2f(hws[(size_t)r * nkb + g]) *
                                     (double)has[(size_t)m * nkb + g];
                        }
                        float acc32 = 0.0f;
                        for (int w = 0; w < kw; ++w) acc32 += wpart[w];
                        const uint16_t ref_b = f2bf(acc32);
                        const uint16_t got_b = gy0[(size_t)m * N + r];
                        if (std::fabs(acc32) >= 1e-2f)
                            max_ulp = std::max(max_ulp, std::abs(bf_ord(got_b) - bf_ord(ref_b)));
                        const float denom = std::max(1.0f, std::fabs((float)acc64));
                        max_rel = std::max(max_rel, std::fabs(bf2f(got_b) - (float)acc64) / denom);
                    }
                }
            }
            check(max_ulp <= 1 && max_rel < 2e-2f, "kpar2_ext bf16 parity <= 1 ULP");
            std::printf("  ok %-28s (%5dx%4d,M=%2d,kw=%d) max_ulp=%d max_rel=%.2e chain_eq=%d\n",
                        cs.name, N, K, M, kw, max_ulp, max_rel, (int)(gy0 == gy1));
        }
    }
}

/* 18b. Chained IQ8R (group=256) kpar2 int8 WMMA decode GEMM (w_rb=1, padded output stride). */
void test_gemm_relu2_had_i8g(int n_k, const RadKernelInfo* (*ka)(int)) {
    struct Case { const char* name; int N, grp; };
    const Case cases[] = {
        { "nemo_gemm_i8a8_relu2_had_i8g_n2048", 2048, 128 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n2048", 2048, 256 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n6144", 6144, 128 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n6144", 6144, 256 },
    };
    const int K = 3072;
    const double limit = 16.0;
    auto relu2c_ref = [&](float v, int rc) -> float {
        if (v <= 0.0f) return 0.0f;
        float t = (float)limit * std::tanh(v / (float)limit);
        if (rc) t = bf2f(f2bf(t));
        if (t <= 0.0f) t = 0.0f;
        return bf2f(f2bf(t * t));
    };

    for (const Case& cs : cases) {
        const RadKernelInfo* k = find_kernel(n_k, ka, cs.name);
        check(k && k->init && k->fini && k->scratch && k->layout && k->relayout,
              "relu2_had_i8g row complete");
        if (!k || !k->init || !k->fini || !k->scratch || !k->layout || !k->relayout) continue;

        void* inst = nullptr;
        check(k->init(nullptr, 0, 0, 1, &inst) == RAD_OK && inst != nullptr, "relu2_had init");
        const int N = cs.N, grp = cs.grp, nkb = K / grp, ngb = N / grp;

        RadEncoding enc;
        rad_enc_clear(&enc);
        rad_enc_copy_str(enc.scheme, "affine");
        rad_enc_copy_str(enc.transform, "fwht128");
        rad_enc_add_plane(&enc, "codes", RAD_I8, 1, 1);
        if (grp == 256) {
            rad_enc_add_plane(&enc, "scale", RAD_U8, 1, 256);
            rad_enc_add_plane(&enc, "scale.1", RAD_BF16, 1, 0);
        } else {
            rad_enc_add_plane(&enc, "scale", RAD_BF16, 1, 128);
        }

        std::vector<int8_t> hw((size_t)N * K);
        std::vector<uint8_t> hs_u8((size_t)N * nkb);
        std::vector<uint16_t> hs_bf((size_t)N * (grp == 256 ? 1 : nkb));
        std::vector<float> ws_eff((size_t)N * nkb);
        for (size_t i = 0; i < hw.size(); ++i)
            hw[i] = (int8_t)std::clamp((int)std::lrintf(rndf(-80.0f, 80.0f)), -127, 127);
        if (grp == 256) {
            for (size_t i = 0; i < hs_u8.size(); ++i) hs_u8[i] = (uint8_t)(1 + (int)(i % 63));
            for (size_t i = 0; i < hs_bf.size(); ++i) hs_bf[i] = f2bf(rndf(0.0002f, 0.0008f));
            for (int r = 0; r < N; ++r)
                for (int g = 0; g < nkb; ++g)
                    ws_eff[(size_t)r * nkb + g] =
                        bf2f(f2bf((float)hs_u8[(size_t)r * nkb + g] * bf2f(hs_bf[(size_t)r])));
        } else {
            for (size_t i = 0; i < hs_bf.size(); ++i) {
                hs_bf[i] = f2bf(rndf(0.002f, 0.015f));
                ws_eff[i] = bf2f(hs_bf[i]);
            }
        }

        RadParam lp[] = {
            RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", grp), RAD_STR("dtype", "i8a8h"),
        };
        const int sel_w = 0;
        const int sel_s[2] = { 1, 2 };
        RadTensor pl_w = mk_t(hw.data(), RAD_I8, {N, K});
        RadTensor pl_s[2] = {
            mk_t(grp == 256 ? (void*)hs_u8.data() : (void*)hs_bf.data(),
                 grp == 256 ? RAD_U8 : RAD_BF16, {N, nkb}),
            mk_t(hs_bf.data(), RAD_BF16, {N, 1}),
        };
        RadLayout lw{}, ls{};
        check(k->layout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, &lw) == RAD_OK, "relu2_had layout w");
        check(k->layout(lp, 4, 3, &enc, sel_s, pl_s, grp == 256 ? 2 : 1, &ls) == RAD_OK,
              "relu2_had layout s");
        std::vector<uint8_t> pw((size_t)lw.bytes);
        std::vector<uint16_t> ps((size_t)(ls.bytes / 2));
        check(k->relayout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, pw.data(), lw.bytes) == RAD_OK,
              "relu2_had relayout w");
        check(k->relayout(lp, 4, 3, &enc, sel_s, pl_s, grp == 256 ? 2 : 1, ps.data(), ls.bytes) ==
              RAD_OK, "relu2_had relayout s");
        DevBuf<uint8_t> dw(pw);
        DevBuf<uint16_t> dws(ps);

        for (int M : {1, 4, 8}) {
            const int rc = (M == 4) ? 1 : 0;
            std::vector<int8_t> ha((size_t)M * K);
            std::vector<float> has((size_t)M * nkb);
            for (size_t i = 0; i < ha.size(); ++i)
                ha[i] = (int8_t)std::clamp((int)std::lrintf(rndf(-80.0f, 80.0f)), -127, 127);
            for (size_t i = 0; i < has.size(); ++i)
                has[i] = rndf(0.005f, 0.02f);

            DevBuf<int8_t> da(ha), dq0((size_t)M * N), dq1((size_t)M * N);
            DevBuf<float> das(has), ds0((size_t)M * ngb), ds1((size_t)M * ngb);
            DevBuf<uint16_t> dy0((size_t)M * N), dy1((size_t)M * N);

            RadParam ps_scr[] = {
                RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                RAD_INT("group", grp), RAD_F64("limit", limit),
                RAD_INT("round", rc), RAD_STR("dtype", "i8a8h"), RAD_INT("chain", 0),
            };
            RadArgs scr_args{ nullptr, 0, ps_scr, 8, nullptr, 0, inst };
            const int64_t scr_bytes = k->scratch(&scr_args);
            if (N == 6144 && grp == 128) check(scr_bytes == 0, "n6144 g128 zero scratch");
            DevBuf<uint8_t> dscr((size_t)(scr_bytes > 0 ? scr_bytes : 16));

            for (int ch : {0, 1}) {
                ps_scr[7] = RAD_INT("chain", ch);
                RadTensor ts[] = {
                    mk_t(da.ptr,  RAD_I8,   {M, K}),
                    mk_t(das.ptr, RAD_F32,  {M, nkb}),
                    mk_t(dw.ptr,  RAD_I8,   {N, K}),
                    mk_t(dws.ptr, RAD_BF16, {N, nkb}),
                    mk_t(ch ? dq1.ptr : dq0.ptr, RAD_I8,   {M, N}),
                    mk_t(ch ? ds1.ptr : ds0.ptr, RAD_F32,  {M, ngb}),
                    mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {M, N}),
                };
                RadArgs args{ ts, 7, ps_scr, 8,
                              scr_bytes > 0 ? (void*)dscr.ptr : nullptr,
                              scr_bytes, inst };
                check(k->launch(&args, nullptr) == RAD_OK, "relu2_had launch");
            }
            HIPCHECK(hipDeviceSynchronize());
            auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
            auto gs0 = ds0.to_host(), gs1 = ds1.to_host();
            auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
            check(gq0 == gq1 && gs0 == gs1 && gy0 == gy1, "relu2_had chain=0 == chain=1");

            /* Verify groups 0 and ngb-1 against CPU reference (out_bf16, scale, q). */
            float max_yrel = 0.0f, max_srel = 0.0f;
            int max_qd = 0;
            for (int m : {0, M - 1}) {
                for (int gi : {0, ngb - 1}) {
                    std::vector<float> h((size_t)grp);
                    for (int j = 0; j < grp; ++j) {
                        const int r = gi * grp + j;
                        double acc = 0.0;
                        for (int g = 0; g < nkb; ++g) {
                            int32_t isum = 0;
                            for (int kk = 0; kk < grp; ++kk)
                                isum += (int32_t)hw[(size_t)r * K + g * grp + kk] *
                                        (int32_t)ha[(size_t)m * K + g * grp + kk];
                            acc += (double)isum * (double)ws_eff[(size_t)r * nkb + g] *
                                   (double)has[(size_t)m * nkb + g];
                        }
                        const float yref = relu2c_ref(bf2f(f2bf((float)acc)), rc);
                        const float ygot = bf2f(gy0[(size_t)m * N + r]);
                        max_yrel = std::max(max_yrel,
                                            std::fabs(ygot - yref) / std::max(1.0f, std::fabs(yref)));
                        h[(size_t)j] = yref;
                    }
                    for (int b = 0; b < grp; b += 128) fwht128(h.data() + b);
                    float mx = 0.0f;
                    for (float v : h) mx = std::max(mx, std::fabs(v));
                    const float sc_ref = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
                    const float sc_got = gs0[(size_t)m * ngb + gi];
                    max_srel = std::max(max_srel,
                                        std::fabs(sc_got - sc_ref) / std::max(1e-6f, sc_ref));
                    for (int j = 0; j < grp; ++j) {
                        const int qr = std::clamp((int)std::lrintf(h[(size_t)j] / sc_ref), -127, 127);
                        max_qd = std::max(max_qd, std::abs((int)gq0[(size_t)m * N + gi * grp + j] - qr));
                    }
                }
            }
            check(max_yrel < 2e-2f && max_srel < 2e-2f && max_qd <= 3, "relu2_had CPU parity");
            std::printf("  ok %-34s (g=%3d,M=%d,rc=%d) y=%.2e s=%.2e qd=%d chain_eq=%d\n",
                        cs.name, grp, M, rc, max_yrel, max_srel, max_qd,
                        (int)(gq0 == gq1 && gs0 == gs1 && gy0 == gy1));
        }
        k->fini(inst);
    }
}

/* 19. Stufe 2A(ii) Packed 3840 AR, Stufe 2B TP2 SDSA Q/O Exchange (P2P + _host), & Stufe 2C Zero-Skip. */
void test_stufe2_collectives_and_zskip(const RadKernelInfo* k_pk, const RadKernelInfo* k_pkh,
                                       const RadKernelInfo* k_qx, const RadKernelInfo* k_qxh,
                                       const RadKernelInfo* k_ox, const RadKernelInfo* k_oxh,
                                       const RadKernelInfo* k_dn) {
    check(k_pk && k_pkh && k_qx && k_qxh && k_ox && k_oxh && k_dn,
          "stufe2 kernel rows and _host twins present");
    if (!k_pk || !k_pkh || !k_qx || !k_qxh || !k_ox || !k_oxh || !k_dn) return;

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

    hipStream_t st[2];
    HIPCHECK(hipStreamCreateWithFlags(&st[0], hipStreamNonBlocking));
    HIPCHECK(hipStreamCreateWithFlags(&st[1], hipStreamNonBlocking));

    /* 19a: Packed 3840 AR (P2P and _host twin, mixed g=256 / lat_g=128) */
    for (int host_mode : {0, 1}) {
        const RadKernelInfo* kp = host_mode ? k_pkh : k_pk;
        const int M = 4, n = 3072, n_lat = 768, ns = 3, top_k = 4, grp = 256, lgrp = 128;
        const float mf = 0.1f, eps = 1e-5f, leps = 1e-6f;
        void* inst[2] = { nullptr, nullptr };
        RadParam ip[] = {
            RAD_INT("world_size", 2), RAD_INT("M", 8), RAD_INT("n", n),
            RAD_INT("n_lat", n_lat), RAD_INT("tp_group", 77810 + host_mode),
        };
        std::thread ti0([&] { check(kp->init(ip, 5, 0, 2, &inst[0]) == RAD_OK, "pack3840 init r0"); });
        std::thread ti1([&] { check(kp->init(ip, 5, 1, 2, &inst[1]) == RAD_OK, "pack3840 init r1"); });
        ti0.join(); ti1.join();

        auto hu0 = rbf(M * n), hu1 = rbf(M * n), hS = rbf(M * ns * n);
        auto hwl = rf32(ns, -1.0f, 1.0f), hrl = rf32(ns, -1.0f, 1.0f), hr1 = rf32(ns, -1.0f, 1.0f);
        auto hw1 = rf32(n), hwln = rf32(n_lat);
        const int total = M * top_k;
        auto hedn0 = rbf(total * n_lat), hedn1 = rbf(total * n_lat);
        auto hew = rf32(total, 0.1f, 0.8f);
        std::vector<int32_t> hsor((size_t)total), inv_slot((size_t)total, -1);
        for (int i = 0; i < total; ++i) {
            hsor[(size_t)i] = (i * 5 + 3) % total;
            inv_slot[(size_t)hsor[(size_t)i]] = i;
        }

        std::vector<uint16_t> ref_S = hS, ref_x1((size_t)M * n);
        std::vector<float> ref_f1((size_t)M * n), ref_fln((size_t)M * n_lat);
        float beta[3], gamma[3], f1[3];
        for (int s = 0; s < ns; ++s) {
            beta[s]  = bf2f(f2bf(2.0f * sigmoidf_(hwl[s])));
            gamma[s] = bf2f(f2bf(1.0f - mf * sigmoidf_(-hrl[s])));
            f1[s]    = bf2f(f2bf(sigmoidf_(hr1[s])));
        }
        for (int m = 0; m < M; ++m) {
            double ss1 = 0.0;
            std::vector<float> rd1((size_t)n);
            for (int c = 0; c < n; ++c) {
                const float uv = bf2f(f2bf(bf2f(hu0[(size_t)m * n + c]) + bf2f(hu1[(size_t)m * n + c])));
                float acc = 0.0f;
                for (int s = 0; s < ns; ++s) {
                    const size_t idx = ((size_t)m * ns + s) * n + c;
                    const uint16_t hs = f2bf(bf2f(f2bf(bf2f(hS[idx]) * gamma[s])) + uv * beta[s]);
                    ref_S[idx] = hs;
                    acc += f1[s] * bf2f(hs);
                }
                const float rv = bf2f(f2bf(acc));
                rd1[(size_t)c] = rv;
                ss1 += (double)rv * rv;
            }
            const float rs1 = 1.0f / std::sqrt((float)(ss1 / n) + eps);
            for (int c = 0; c < n; ++c) {
                const uint16_t hb = f2bf((rd1[(size_t)c] * rs1) * hw1[(size_t)c]);
                ref_x1[(size_t)m * n + c] = hb;
                ref_f1[(size_t)m * n + c] = bf2f(hb);
            }

            double ssl = 0.0;
            std::vector<float> rdl((size_t)n_lat);
            for (int c = 0; c < n_lat; ++c) {
                float a0 = 0.0f, a1 = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const int sl = inv_slot[(size_t)m * top_k + k];
                    const float wt = hew[(size_t)m * top_k + k];
                    a0 = std::fma(bf2f(hedn0[(size_t)sl * n_lat + c]), wt, a0);
                    a1 = std::fma(bf2f(hedn1[(size_t)sl * n_lat + c]), wt, a1);
                }
                const float lv = bf2f(f2bf(bf2f(f2bf(a0)) + bf2f(f2bf(a1))));
                rdl[(size_t)c] = lv;
                ssl += (double)lv * lv;
            }
            const float rsl = 1.0f / std::sqrt((float)(ssl / n_lat) + leps);
            for (int c = 0; c < n_lat; ++c) {
                const uint16_t hb = f2bf((rdl[(size_t)c] * rsl) * hwln[(size_t)c]);
                ref_fln[(size_t)m * n_lat + c] = bf2f(hb);
            }
        }
        std::vector<int8_t> rq1, rqln;
        std::vector<float> rs1_ref, rsln_ref;
        ref_had_quant_i8g(ref_f1, M, n, grp, rq1, rs1_ref);
        ref_had_quant_i8g(ref_fln, M, n_lat, lgrp, rqln, rsln_ref);

        DevBuf<uint16_t> du0(hu0), du1(hu1), dS0(hS), dS1(hS), dx0((size_t)M * n), dx1((size_t)M * n);
        DevBuf<uint16_t> dedn0(hedn0), dedn1(hedn1);
        DevBuf<float> dwl(hwl), drl(hrl), dr1(hr1), dw1(hw1), dew(hew), dwln(hwln);
        DevBuf<int32_t> dsor(hsor);
        DevBuf<int8_t> dq0((size_t)M * n), dq1((size_t)M * n);
        DevBuf<float> dc0((size_t)M * (n / grp)), dc1((size_t)M * (n / grp));
        DevBuf<int8_t> dlq0((size_t)M * n_lat), dlq1((size_t)M * n_lat);
        DevBuf<float> dls0((size_t)M * (n_lat / lgrp)), dls1((size_t)M * (n_lat / lgrp));

        bool s_ok = true, eq_ok = true;
        int md_q1 = 0, md_ln = 0, md_x1_ulp = 0;
        std::vector<int8_t> prev_q1, prev_ln;
        for (int ch : {0, 1}) {
            dS0.from_host(hS);
            dS1.from_host(hS);
            auto run_r = [&](int r) {
                RadTensor ts[] = {
                    mk_t(r ? du1.ptr : du0.ptr, RAD_BF16, {M, n}),
                    mk_t(dwl.ptr, RAD_F32, {ns}),
                    mk_t(drl.ptr, RAD_F32, {ns}),
                    mk_t(r ? dS1.ptr : dS0.ptr, RAD_BF16, {M, ns * n}),
                    mk_t(dr1.ptr, RAD_F32, {ns}),
                    mk_t(dw1.ptr, RAD_F32, {n}),
                    mk_t(r ? dq1.ptr : dq0.ptr, RAD_I8, {M, n}),
                    mk_t(r ? dc1.ptr : dc0.ptr, RAD_F32, {M, n / grp}),
                    mk_t(r ? dx1.ptr : dx0.ptr, RAD_BF16, {M, n}),
                    mk_t(r ? dedn1.ptr : dedn0.ptr, RAD_BF16, {total, n_lat}),
                    mk_t(dew.ptr, RAD_F32, {M, top_k}),
                    mk_t(dsor.ptr, RAD_I32, {total}),
                    mk_t(dwln.ptr, RAD_F32, {n_lat}),
                    mk_t(r ? dlq1.ptr : dlq0.ptr, RAD_I8, {M, n_lat}),
                    mk_t(r ? dls1.ptr : dls0.ptr, RAD_F32, {M, n_lat / lgrp}),
                };
                RadParam ps[] = {
                    RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                    RAD_INT("n_lat", n_lat), RAD_INT("top_k", top_k), RAD_INT("streams", ns),
                    RAD_INT("group", grp), RAD_INT("lat_group", lgrp),
                    RAD_F64("max_forget", mf), RAD_F64("eps", eps), RAD_F64("lat_eps", leps),
                    RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 15, ps, 13, nullptr, 0, inst[r] };
                check(kp->launch(&a, (RadStream)st[r]) == RAD_OK, "pack3840 launch");
            };
            std::thread t0(run_r, 0), t1(run_r, 1);
            t0.join(); t1.join();
            HIPCHECK(hipStreamSynchronize(st[0]));
            HIPCHECK(hipStreamSynchronize(st[1]));
            auto gS0 = dS0.to_host(), gS1 = dS1.to_host();
            auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
            auto gx0 = dx0.to_host(), gx1 = dx1.to_host();
            auto glq0 = dlq0.to_host(), glq1 = dlq1.to_host();
            s_ok = s_ok && (gS0 == gS1 && gS0 == ref_S && gx0 == gx1);
            for (size_t i = 0; i < ref_x1.size(); ++i)
                md_x1_ulp = std::max(md_x1_ulp, std::abs((int)gx0[i] - (int)ref_x1[i]));
            eq_ok = eq_ok && (gq0 == gq1 && glq0 == glq1);
            if (ch == 1) eq_ok = eq_ok && (gq0 == prev_q1 && glq0 == prev_ln);
            prev_q1 = gq0;
            prev_ln = glq0;
            for (size_t i = 0; i < rq1.size(); ++i)
                md_q1 = std::max(md_q1, std::abs((int)gq0[i] - (int)rq1[i]));
            for (size_t i = 0; i < rqln.size(); ++i)
                md_ln = std::max(md_ln, std::abs((int)glq0[i] - (int)rqln[i]));
        }
        kp->fini(inst[0]);
        kp->fini(inst[1]);
        check(s_ok && eq_ok && md_x1_ulp <= 1 && md_q1 <= 1 && md_ln <= 1,
              "pack3840 S exact, x1 <= 1 ULP, i8 parity <= 1");
        std::printf("  ok ar_wres_read_moe_gather_3840 (h=%d) s_exact=%d x1_ulp=%d eq=%d md_q1=%d md_ln=%d\n",
                    host_mode, (int)s_ok, md_x1_ulp, (int)eq_ok, md_q1, md_ln);
    }

    /* 19b: TP2 SDSA Query/Output Row Exchange (odd M=5, pitched q_in stride=2560, P2P & _host) */
    for (int host_mode : {0, 1}) {
        const RadKernelInfo* kq = host_mode ? k_qxh : k_qx;
        const RadKernelInfo* ko = host_mode ? k_oxh : k_ox;
        const int M = 5, lq = 2048, qkv_ld = 2560, grp = 128, ng = lq / grp;
        const int mid = M / 2, rn0 = mid, rn1 = M - mid;
        void *iq[2] = { nullptr, nullptr }, *io[2] = { nullptr, nullptr };
        RadParam ip[] = {
            RAD_INT("world_size", 2), RAD_INT("M", 8), RAD_INT("local_q", lq),
            RAD_INT("tp_group", 77820 + host_mode),
        };
        std::thread tq0([&] { check(kq->init(ip, 4, 0, 2, &iq[0]) == RAD_OK, "sdsa_qex init r0"); });
        std::thread tq1([&] { check(kq->init(ip, 4, 1, 2, &iq[1]) == RAD_OK, "sdsa_qex init r1"); });
        tq0.join(); tq1.join();
        std::thread to0([&] { check(ko->init(ip, 4, 0, 2, &io[0]) == RAD_OK, "sdsa_oex init r0"); });
        std::thread to1([&] { check(ko->init(ip, 4, 1, 2, &io[1]) == RAD_OK, "sdsa_oex init r1"); });
        to0.join(); to1.join();

        auto hqkv0 = rbf(M * qkv_ld), hqkv1 = rbf(M * qkv_ld);
        std::vector<int8_t> hoq0((size_t)rn0 * 2 * lq), hoq1((size_t)rn1 * 2 * lq);
        std::vector<float> hos0((size_t)rn0 * 2 * ng), hos1((size_t)rn1 * 2 * ng);
        for (size_t i = 0; i < hoq0.size(); ++i) hoq0[i] = (int8_t)((int)(i % 251) - 125);
        for (size_t i = 0; i < hoq1.size(); ++i) hoq1[i] = (int8_t)((int)((i * 3) % 251) - 125);
        for (size_t i = 0; i < hos0.size(); ++i) hos0[i] = 0.01f * (float)(i + 1);
        for (size_t i = 0; i < hos1.size(); ++i) hos1[i] = 0.02f * (float)(i + 1);

        DevBuf<uint16_t> dqkv0(hqkv0), dqkv1(hqkv1);
        DevBuf<uint16_t> dqsh0((size_t)rn0 * 2 * lq), dqsh1((size_t)rn1 * 2 * lq);
        DevBuf<int8_t> doq0(hoq0), doq1(hoq1), daq0((size_t)M * lq), daq1((size_t)M * lq);
        DevBuf<float> dos0(hos0), dos1(hos1), das0((size_t)M * ng), das1((size_t)M * ng);

        bool q_exact = true, o_exact = true;
        for (int ch : {0, 1}) {
            auto run_r = [&](int r) {
                const int rn = r ? rn1 : rn0;
                RadTensor t_qin = mk_t(r ? dqkv1.ptr : dqkv0.ptr, RAD_BF16, {M, lq});
                t_qin.stride[0] = qkv_ld; /* pitched Sdsa::qkv view */
                RadTensor tq[] = {
                    t_qin,
                    mk_t(r ? dqsh1.ptr : dqsh0.ptr, RAD_BF16, {rn, 2 * lq}),
                };
                RadParam pq[] = {
                    RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("local_q", lq),
                    RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
                };
                RadArgs aq{ tq, 2, pq, 5, nullptr, 0, iq[r] };
                check(kq->launch(&aq, (RadStream)st[r]) == RAD_OK, "sdsa_qex launch");

                RadTensor to[] = {
                    mk_t(r ? doq1.ptr : doq0.ptr, RAD_I8,  {rn, 2 * lq}),
                    mk_t(r ? dos1.ptr : dos0.ptr, RAD_F32, {rn, 2 * ng}),
                    mk_t(r ? daq1.ptr : daq0.ptr, RAD_I8,  {M, lq}),
                    mk_t(r ? das1.ptr : das0.ptr, RAD_F32, {M, ng}),
                };
                RadParam po[] = {
                    RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("local_q", lq),
                    RAD_INT("group", grp), RAD_INT("chain", ch),
                };
                RadArgs ao{ to, 4, po, 5, nullptr, 0, io[r] };
                check(ko->launch(&ao, (RadStream)st[r]) == RAD_OK, "sdsa_oex launch");
            };
            std::thread t0(run_r, 0), t1(run_r, 1);
            t0.join(); t1.join();
            HIPCHECK(hipStreamSynchronize(st[0]));
            HIPCHECK(hipStreamSynchronize(st[1]));

            auto gq0 = dqsh0.to_host(), gq1 = dqsh1.to_host();
            for (int r = 0; r < rn0; ++r) {
                for (int c = 0; c < lq; ++c) {
                    q_exact = q_exact && (gq0[(size_t)r * 2 * lq + c] == hqkv0[(size_t)r * qkv_ld + c]);
                    q_exact = q_exact && (gq0[(size_t)r * 2 * lq + lq + c] == hqkv1[(size_t)r * qkv_ld + c]);
                }
            }
            for (int r = 0; r < rn1; ++r) {
                for (int c = 0; c < lq; ++c) {
                    q_exact = q_exact && (gq1[(size_t)r * 2 * lq + c] == hqkv0[(size_t)(mid + r) * qkv_ld + c]);
                    q_exact = q_exact && (gq1[(size_t)r * 2 * lq + lq + c] == hqkv1[(size_t)(mid + r) * qkv_ld + c]);
                }
            }

            auto gaq0 = daq0.to_host(), gaq1 = daq1.to_host();
            auto gas0 = das0.to_host(), gas1 = das1.to_host();
            for (int m = 0; m < M; ++m) {
                const bool in_r0 = (m < mid);
                const int lr = in_r0 ? m : (m - mid);
                const auto& sq = in_r0 ? hoq0 : hoq1;
                const auto& ss = in_r0 ? hos0 : hos1;
                for (int c = 0; c < lq; ++c) {
                    o_exact = o_exact && (gaq0[(size_t)m * lq + c] == sq[(size_t)lr * 2 * lq + c]);
                    o_exact = o_exact && (gaq1[(size_t)m * lq + c] == sq[(size_t)lr * 2 * lq + lq + c]);
                }
                for (int g = 0; g < ng; ++g) {
                    o_exact = o_exact && (gas0[(size_t)m * ng + g] == ss[(size_t)lr * 2 * ng + g]);
                    o_exact = o_exact && (gas1[(size_t)m * ng + g] == ss[(size_t)lr * 2 * ng + ng + g]);
                }
            }
        }
        kq->fini(iq[0]); kq->fini(iq[1]);
        ko->fini(io[0]); ko->fini(io[1]);
        check(q_exact && o_exact, "sdsa_tp2_q_exchange & o_exchange_i8g bit-exact");
        std::printf("  ok sdsa_tp2_q_o_exchange (M=5,h=%d)    q_exact=%d o_exact=%d\n",
                    host_mode, (int)q_exact, (int)o_exact);
    }

    HIPCHECK(hipStreamDestroy(st[0]));
    HIPCHECK(hipStreamDestroy(st[1]));

    /* 19c: moe_mxfp4_down_decode dynamic ReLU^2 zero-group skip (~85% zero 32-blocks, K=2048). */
    {
        static const float kE2M1[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
           -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
        };
        auto fp8_to_f = [](uint8_t c) -> float {
            const float sign = (c & 0x80u) ? -1.0f : 1.0f;
            const int e = (c >> 3) & 0xf, m = c & 0x7;
            if (e == 0) return sign * std::ldexp((float)m / 8.0f, -6);
            if (e == 15 && m == 7) return 0.0f;
            return sign * std::ldexp(1.0f + (float)m / 8.0f, e - 7);
        };
        auto e8m0_f = [](uint8_t e) -> float {
            uint32_t u = (uint32_t)e << 23;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };

        const int M = 2, tk = 3, T = M * tk, ne = 4, nh = 2, N = 64, K = 2048, ngrp = K / 32;
        std::vector<int32_t> hoff = { 0, 1, 4, 4, 6 }, hsor = { 0, 1, 2, 3, 4, 5 };
        std::vector<uint8_t> haq((size_t)T * K, 0u);
        std::vector<float> has((size_t)T * ngrp, 1.0f);
        for (int r = 0; r < T; ++r) {
            for (int g = 0; g < ngrp; ++g) {
                /* Keep ~15% of 32-blocks nonzero; also test explicit sa=0 on g%11==0. */
                if ((r * 7 + g) % 7 == 0) {
                    has[(size_t)r * ngrp + g] = 0.125f;
                    for (int j = 0; j < 32; ++j)
                        haq[(size_t)r * K + g * 32 + j] = (uint8_t)(0x30u + ((r + j) & 7u));
                } else if (g % 11 == 0) {
                    has[(size_t)r * ngrp + g] = 0.0f;
                    haq[(size_t)r * K + g * 32] = 0x38u; /* nonzero code masked by sa == 0 */
                }
            }
        }
        std::vector<uint8_t> hw0((size_t)nh * N * (K / 2)), hw1((size_t)nh * N * (K / 2));
        std::vector<uint8_t> hs0((size_t)nh * N * ngrp), hs1((size_t)nh * N * ngrp);
        for (auto& v : hw0) v = (uint8_t)(rnd() & 0xffu);
        for (auto& v : hw1) v = (uint8_t)(rnd() & 0xffu);
        for (auto& v : hs0) v = (uint8_t)(124 + (rnd() % 5));
        for (auto& v : hs1) v = (uint8_t)(124 + (rnd() % 5));

        DevBuf<uint8_t> daq(haq), dw0(hw0), dw1(hw1), ds0(hs0), ds1(hs1);
        DevBuf<float> das(has);
        DevBuf<int32_t> dsor(hsor), doff(hoff);
        DevBuf<uint16_t> dy0((size_t)T * N), dy1((size_t)T * N);
        for (int ch : {0, 1}) {
            RadTensor tdn[] = {
                mk_t(daq.ptr, RAD_F8E4M3, {T, K}),
                mk_t(das.ptr, RAD_F32, {T, ngrp}),
                mk_t(dw0.ptr, RAD_FP4E2M1, {nh, N, K}),
                mk_t(ds0.ptr, RAD_E8M0, {nh, N, ngrp}),
                mk_t(dsor.ptr, RAD_I32, {T}),
                mk_t(doff.ptr, RAD_I32, {ne + 1}),
                mk_t(dw1.ptr, RAD_FP4E2M1, {nh, N, K}),
                mk_t(ds1.ptr, RAD_E8M0, {nh, N, ngrp}),
                mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {T, N}),
            };
            RadParam pdn[] = {
                RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                RAD_INT("n_expert", ne), RAD_INT("top_k", tk),
                RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", ch),
            };
            RadArgs adn{ tdn, 9, pdn, 7, nullptr, 0 };
            check(k_dn->launch(&adn, nullptr) == RAD_OK, "mxfp4_down zskip launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
        float max_rel = 0.0f;
        for (int e = 0; e < ne; ++e) {
            const auto& hw = (e & 1) ? hw1 : hw0;
            const auto& hs = (e & 1) ? hs1 : hs0;
            const int ei = e >> 1;
            for (int r = hoff[e]; r < hoff[e + 1]; ++r) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int g = 0; g < ngrp; ++g) {
                        const float as = has[(size_t)r * ngrp + g];
                        if (as == 0.0f) continue;
                        const float ws = e8m0_f(hs[((size_t)ei * N + n) * ngrp + g]);
                        double gs = 0.0;
                        for (int j = 0; j < 32; ++j) {
                            const uint8_t pb = hw[((size_t)ei * N + n) * (K / 2) + g * 16 + j / 2];
                            const int nib = (j & 1) ? (pb >> 4) : (pb & 0xf);
                            gs += (double)fp8_to_f(haq[(size_t)r * K + g * 32 + j]) * (double)kE2M1[nib];
                        }
                        acc += gs * (double)(ws * as);
                    }
                    const float ref = bf2f(f2bf((float)acc));
                    const float got = bf2f(gy0[(size_t)r * N + n]);
                    max_rel = std::max(max_rel, std::fabs(got - ref) / std::max(1.0f, std::fabs(ref)));
                }
            }
        }
        check(gy0 == gy1 && max_rel < 1e-2f, "mxfp4_down zskip parity & chain");
        std::printf("  ok moe_mxfp4_down_zskip (85%% zero)    max_rel=%.2e chain_eq=%d\n",
                    max_rel, (int)(gy0 == gy1));
    }
}

void test_r10_ar_wht6(const RadKernelInfo* k1_256, const RadKernelInfo* k1_256h,
                      const RadKernelInfo* k1_128, const RadKernelInfo* k1_128h,
                      const RadKernelInfo* k2_256, const RadKernelInfo* k2_256h,
                      const RadKernelInfo* k2_128, const RadKernelInfo* k2_128h,
                      const RadKernelInfo* kro,    const RadKernelInfo* kroh) {
    check(k1_256 && k1_256h && k1_128 && k1_128h && k2_256 && k2_256h &&
          k2_128 && k2_128h && kro && kroh, "r10 WHT6 AR rows & twins present");
    if (!k1_256 || !k1_256h || !k1_128 || !k1_128h || !k2_256 || !k2_256h ||
        !k2_128 || !k2_128h || !kro || !kroh)
        return;

    const int M = 65, n = 3072, ns = 3;
    const float mf = 0.1f, eps = 1e-5f;
    auto rbf = [&](int cnt) {
        std::vector<uint16_t> v((size_t)cnt);
        for (int i = 0; i < cnt; ++i) v[i] = f2bf(rndf(-0.75f, 0.75f));
        return v;
    };
    auto rf32 = [&](int cnt, float lo = -1.0f, float hi = 1.0f) {
        std::vector<float> v((size_t)cnt);
        for (int i = 0; i < cnt; ++i) v[i] = rndf(lo, hi);
        return v;
    };
    auto rel_rmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double)a[i] - (double)b[i];
            num += d * d;
            den += (double)b[i] * (double)b[i];
        }
        return (den > 0.0) ? (float)std::sqrt(num / den) : (float)std::sqrt(num);
    };

    hipStream_t st[2];
    HIPCHECK(hipStreamCreateWithFlags(&st[0], hipStreamNonBlocking));
    HIPCHECK(hipStreamCreateWithFlags(&st[1], hipStreamNonBlocking));

    for (int host_mode : {0, 1}) {
        auto hu0 = rbf(M * n), hu1 = rbf(M * n), hu2 = rbf(M * n), hS = rbf(M * ns * n);
        auto hwl = rf32(ns), hrl = rf32(ns), hr1 = rf32(ns), hr2 = rf32(ns), hro = rf32(ns);
        auto hw1 = rf32(n, 0.5f, 1.5f), hw2 = rf32(n, 0.5f, 1.5f), hwo = rf32(n, 0.5f, 1.5f);

        float beta[3], gamma[3], f1[3], f2[3], fo[3];
        for (int s = 0; s < ns; ++s) {
            beta[s]  = bf2f(f2bf(2.0f * sigmoidf_(hwl[s])));
            gamma[s] = bf2f(f2bf(1.0f - mf * sigmoidf_(-hrl[s])));
            f1[s]    = bf2f(f2bf(sigmoidf_(hr1[s])));
            f2[s]    = bf2f(f2bf(sigmoidf_(hr2[s])));
            fo[s]    = bf2f(f2bf(sigmoidf_(hro[s])));
        }

        auto make_ref = [&](int red_u2, int mode, int grp,
                            std::vector<uint16_t>& rS, std::vector<float>& rx1,
                            std::vector<float>& rx2, std::vector<float>& ry) {
            rS = hS;
            rx1.assign((size_t)M * n, 0.0f);
            rx2.assign((size_t)M * n, 0.0f);
            ry.assign((size_t)M * n, 0.0f);
            (void)grp;
            for (int m = 0; m < M; ++m) {
                double ss1 = 0.0, ss2 = 0.0, sso = 0.0;
                for (int c = 0; c < n; ++c) {
                    const float u2v = bf2f(hu2[(size_t)m * n + c]);
                    float uv = bf2f(hu0[(size_t)m * n + c]) + bf2f(hu1[(size_t)m * n + c]);
                    if (red_u2) uv += 2.0f * u2v;
                    else        uv += u2v;
                    uv = bf2f(f2bf(uv));
                    float a1 = 0.0f, a2 = 0.0f, ao = 0.0f;
                    for (int s = 0; s < ns; ++s) {
                        const size_t idx = ((size_t)m * ns + s) * n + c;
                        const uint16_t hs = f2bf(bf2f(f2bf(bf2f(hS[idx]) * gamma[s])) + uv * beta[s]);
                        rS[idx] = hs;
                        const float sv = bf2f(hs);
                        a1 += f1[s] * sv;
                        a2 += f2[s] * sv;
                        ao += fo[s] * sv;
                    }
                    const float v1 = bf2f(f2bf(a1)), v2 = bf2f(f2bf(a2)), vo = bf2f(f2bf(ao));
                    rx1[(size_t)m * n + c] = v1;
                    rx2[(size_t)m * n + c] = v2;
                    ry[(size_t)m * n + c]  = vo;
                    ss1 += (double)v1 * v1;
                    ss2 += (double)v2 * v2;
                    sso += (double)vo * vo;
                }
                const float r1 = 1.0f / std::sqrt((float)(ss1 / n) + eps);
                const float r2 = 1.0f / std::sqrt((float)(ss2 / n) + eps);
                const float ro = 1.0f / std::sqrt((float)(sso / n) + eps);
                for (int c = 0; c < n; ++c) {
                    if (mode == 0 || mode == 1)
                        rx1[(size_t)m * n + c] = bf2f(f2bf(rx1[(size_t)m * n + c] * r1 * hw1[c]));
                    if (mode == 1)
                        rx2[(size_t)m * n + c] = bf2f(f2bf(rx2[(size_t)m * n + c] * r2 * hw2[c]));
                    if (mode == 2)
                        ry[(size_t)m * n + c]  = bf2f(f2bf(ry[(size_t)m * n + c] * ro * hwo[c]));
                }
            }
        };

        auto run_case = [&](const RadKernelInfo* kp, int mode, int grp, int red_u2, int tp_id) {
            void* inst[2] = { nullptr, nullptr };
            RadParam ip[] = {
                RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                RAD_INT("tp_group", tp_id),
            };
            std::thread ti0([&] { check(kp->init(ip, 4, 0, 2, &inst[0]) == RAD_OK, "wht6 init r0"); });
            std::thread ti1([&] { check(kp->init(ip, 4, 1, 2, &inst[1]) == RAD_OK, "wht6 init r1"); });
            ti0.join(); ti1.join();

            DevBuf<uint16_t> du0(hu0), du1(hu1), du2(hu2), dS0(hS), dS1(hS);
            DevBuf<float> dwl(hwl), drl(hrl), dr1(hr1), dr2(hr2), dro(hro);
            DevBuf<float> dw1(hw1), dw2(hw2), dwo(hwo);
            DevBuf<int8_t> dq10((size_t)M * n), dq11((size_t)M * n);
            DevBuf<float>  ds10((size_t)M * (n / grp)), ds11((size_t)M * (n / grp));
            DevBuf<uint16_t> dx10((size_t)M * n), dx11((size_t)M * n);
            DevBuf<int8_t> dq20((size_t)M * n), dq21((size_t)M * n);
            DevBuf<float>  ds20((size_t)M * (n / grp)), ds21((size_t)M * (n / grp));
            DevBuf<uint16_t> dx20((size_t)M * n), dx21((size_t)M * n);
            DevBuf<uint16_t> dy0((size_t)M * n), dy1((size_t)M * n);
            int rc[2] = { -1, -1 };

            auto launch_rank = [&](int r) {
                uint16_t* up  = r ? du1.ptr : du0.ptr;
                uint16_t* Sp  = r ? dS1.ptr : dS0.ptr;
                int8_t*   q1p = r ? dq11.ptr : dq10.ptr;
                float*    s1p = r ? ds11.ptr : ds10.ptr;
                uint16_t* x1p = r ? dx11.ptr : dx10.ptr;
                int8_t*   q2p = r ? dq21.ptr : dq20.ptr;
                float*    s2p = r ? ds21.ptr : ds20.ptr;
                uint16_t* x2p = r ? dx21.ptr : dx20.ptr;
                uint16_t* yp  = r ? dy1.ptr : dy0.ptr;
                if (mode == 0) {
                    RadTensor ts[] = {
                        mk_t(up, RAD_BF16, {M, n}), mk_t(du2.ptr, RAD_BF16, {M, n}),
                        mk_t(dwl.ptr, RAD_F32, {ns}), mk_t(drl.ptr, RAD_F32, {ns}),
                        mk_t(Sp, RAD_BF16, {M, ns * n}),
                        mk_t(dr1.ptr, RAD_F32, {ns}), mk_t(dw1.ptr, RAD_F32, {n}),
                        mk_t(q1p, RAD_I8, {M, n}), mk_t(s1p, RAD_F32, {M, n / grp}),
                        mk_t(x1p, RAD_BF16, {M, n}),
                    };
                    RadParam ps[] = {
                        RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                        RAD_INT("streams", ns), RAD_INT("group", grp),
                        RAD_F64("max_forget", mf), RAD_F64("eps", eps),
                        RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2),
                        RAD_INT("chain", 0),
                    };
                    RadArgs a{ ts, 10, ps, 10, nullptr, 0, inst[r] };
                    rc[r] = kp->launch(&a, st[r]);
                } else if (mode == 1) {
                    RadTensor ts[] = {
                        mk_t(up, RAD_BF16, {M, n}), mk_t(du2.ptr, RAD_BF16, {M, n}),
                        mk_t(dwl.ptr, RAD_F32, {ns}), mk_t(drl.ptr, RAD_F32, {ns}),
                        mk_t(Sp, RAD_BF16, {M, ns * n}),
                        mk_t(dr1.ptr, RAD_F32, {ns}), mk_t(dw1.ptr, RAD_F32, {n}),
                        mk_t(dr2.ptr, RAD_F32, {ns}), mk_t(dw2.ptr, RAD_F32, {n}),
                        mk_t(q1p, RAD_I8, {M, n}), mk_t(s1p, RAD_F32, {M, n / grp}),
                        mk_t(x1p, RAD_BF16, {M, n}),
                        mk_t(q2p, RAD_I8, {M, n}), mk_t(s2p, RAD_F32, {M, n / grp}),
                        mk_t(x2p, RAD_BF16, {M, n}),
                    };
                    RadParam ps[] = {
                        RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                        RAD_INT("streams", ns), RAD_INT("group", grp),
                        RAD_F64("max_forget", mf), RAD_F64("eps", eps),
                        RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2),
                        RAD_INT("chain", 0),
                    };
                    RadArgs a{ ts, 15, ps, 10, nullptr, 0, inst[r] };
                    rc[r] = kp->launch(&a, st[r]);
                } else {
                    RadTensor ts[] = {
                        mk_t(up, RAD_BF16, {M, n}), mk_t(du2.ptr, RAD_BF16, {M, n}),
                        mk_t(dwl.ptr, RAD_F32, {ns}), mk_t(drl.ptr, RAD_F32, {ns}),
                        mk_t(Sp, RAD_BF16, {M, ns * n}),
                        mk_t(dro.ptr, RAD_F32, {ns}), mk_t(dwo.ptr, RAD_F32, {n}),
                        mk_t(yp, RAD_BF16, {M, n}),
                    };
                    RadParam ps[] = {
                        RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                        RAD_INT("streams", ns), RAD_F64("max_forget", mf),
                        RAD_F64("eps", eps), RAD_STR("dtype", "bf16"),
                        RAD_INT("reduce_u2", red_u2), RAD_INT("chain", 0),
                    };
                    RadArgs a{ ts, 8, ps, 9, nullptr, 0, inst[r] };
                    rc[r] = kp->launch(&a, st[r]);
                }
            };
            std::thread t0(launch_rank, 0), t1(launch_rank, 1);
            t0.join(); t1.join();
            HIPCHECK(hipStreamSynchronize(st[0]));
            HIPCHECK(hipStreamSynchronize(st[1]));
            check(rc[0] == RAD_OK && rc[1] == RAD_OK, "wht6 launch ok");

            std::vector<uint16_t> rS;
            std::vector<float> rx1, rx2, ry;
            make_ref(red_u2, mode, grp, rS, rx1, rx2, ry);
            auto gS0 = dS0.to_host(), gS1 = dS1.to_host();
            check(gS0 == gS1, "wht6 ranks identical S");
            std::vector<float> gfS0(gS0.size()), gfS1(rS.size());
            for (size_t i = 0; i < gS0.size(); ++i) { gfS0[i] = bf2f(gS0[i]); gfS1[i] = bf2f(rS[i]); }
            const float s_err = rel_rmse(gfS0, gfS1);
            float out_err = 0.0f;
            if (mode == 0 || mode == 1) {
                auto gx10 = dx10.to_host(), gx11 = dx11.to_host();
                auto gq10 = dq10.to_host(), gq11 = dq11.to_host();
                auto gs10 = ds10.to_host(), gs11 = ds11.to_host();
                check(gx10 == gx11 && gq10 == gq11 && gs10 == gs11, "wht6 ranks identical port1");
                std::vector<float> gx(gx10.size());
                for (size_t i = 0; i < gx10.size(); ++i) gx[i] = bf2f(gx10[i]);
                out_err = std::max(out_err, rel_rmse(gx, rx1));
                std::vector<int8_t> rq; std::vector<float> rs;
                ref_had_quant_i8g(gx, M, n, grp, rq, rs);
                int md_q = 0; float ms_r = 0.0f;
                for (size_t i = 0; i < gq10.size(); ++i) md_q = std::max(md_q, std::abs((int)gq10[i] - (int)rq[i]));
                for (size_t i = 0; i < gs10.size(); ++i) ms_r = std::max(ms_r, std::fabs(gs10[i] - rs[i]) / std::max(1e-6f, std::fabs(rs[i])));
                if (md_q > 1 || ms_r > 1e-5f) std::fprintf(stderr, "  wht6 p1 diff: md_q=%d ms_r=%.2e\n", md_q, ms_r);
                check(md_q <= 1 && ms_r < 1e-5f, "wht6 port1 i8g matches emitted x1");
            }
            if (mode == 1) {
                auto gx20 = dx20.to_host(), gx21 = dx21.to_host();
                auto gq20 = dq20.to_host(), gq21 = dq21.to_host();
                auto gs20 = ds20.to_host(), gs21 = ds21.to_host();
                check(gx20 == gx21 && gq20 == gq21 && gs20 == gs21, "wht6 ranks identical port2");
                std::vector<float> gx(gx20.size());
                for (size_t i = 0; i < gx20.size(); ++i) gx[i] = bf2f(gx20[i]);
                out_err = std::max(out_err, rel_rmse(gx, rx2));
                std::vector<int8_t> rq; std::vector<float> rs;
                ref_had_quant_i8g(gx, M, n, grp, rq, rs);
                int md_q = 0; float ms_r = 0.0f;
                for (size_t i = 0; i < gq20.size(); ++i) md_q = std::max(md_q, std::abs((int)gq20[i] - (int)rq[i]));
                for (size_t i = 0; i < gs20.size(); ++i) ms_r = std::max(ms_r, std::fabs(gs20[i] - rs[i]) / std::max(1e-6f, std::fabs(rs[i])));
                if (md_q > 1 || ms_r > 1e-5f) std::fprintf(stderr, "  wht6 p2 diff: md_q=%d ms_r=%.2e\n", md_q, ms_r);
                check(md_q <= 1 && ms_r < 1e-5f, "wht6 port2 i8g matches emitted x2");
            }
            if (mode == 2) {
                auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
                check(gy0 == gy1, "wht6 ranks identical readout");
                std::vector<float> gy(gy0.size());
                for (size_t i = 0; i < gy0.size(); ++i) gy[i] = bf2f(gy0[i]);
                out_err = rel_rmse(gy, ry);
            }
            kp->fini(inst[0]); kp->fini(inst[1]);
            check(s_err < 0.05f && out_err < 0.05f, "wht6 AR+wres accuracy within 6-bit tolerance");
            std::printf("  ok ar_wres_wht6 (m=%d,g=%d,u2=%d,h=%d) s_rmse=%.2e out_rmse=%.2e\n",
                        mode, grp, red_u2, host_mode, s_err, out_err);
        };

        const int base = 78100 + host_mode * 10;
        run_case(host_mode ? k1_256h : k1_256, 0, 256, 0, base + 0);
        run_case(host_mode ? k1_128h : k1_128, 0, 128, 1, base + 1);
        run_case(host_mode ? k2_256h : k2_256, 1, 256, 1, base + 2);
        run_case(host_mode ? k2_128h : k2_128, 1, 128, 0, base + 3);
        run_case(host_mode ? kroh    : kro,    2, 256, 1, base + 4);
    }

    HIPCHECK(hipStreamDestroy(st[0]));
    HIPCHECK(hipStreamDestroy(st[1]));
}

void test_r10_mqa_sparse_oq(const RadKernelInfo* k_bq2) {
    check(k_bq2 != nullptr, "mqa_attn_sparse stock bq2 row present");
    if (!k_bq2) return;
    auto fp8_to_f = [](uint8_t c) -> float {
        const float sign = (c & 0x80u) ? -1.0f : 1.0f;
        const int e = (c >> 3) & 0xf, m = c & 0x7;
        if (e == 0) return sign * std::ldexp((float)m / 8.0f, -6);
        if (e == 15 && m == 7) return 0.0f;
        return sign * std::ldexp(1.0f + (float)m / 8.0f, e - 7);
    };
    auto rand_e4m3 = [&]() -> uint8_t {
        const uint8_t e = (uint8_t)(3u + (rnd() % 7u));
        const uint8_t m = (uint8_t)(rnd() & 7u);
        return (uint8_t)(((rnd() & 1u) << 7) | (e << 3) | m);
    };

    const int M = 65, H = 8, D = 256, BS = 16, pages = 8, max_sel = 36, row_b = 528;
    const float scale = 1.0f / std::sqrt((float)D);
    std::vector<uint16_t> hq((size_t)M * H * D);
    for (auto& x : hq) x = f2bf(rndf(-0.5f, 0.5f));
    std::vector<uint8_t> hkv((size_t)pages * BS * row_b, 0u);
    for (int t = 0; t < pages * BS; ++t) {
        uint8_t* rp = hkv.data() + (size_t)t * row_b;
        for (int d = 0; d < 2 * D; ++d) rp[d] = rand_e4m3();
        float sc[4] = { rndf(0.05f, 0.2f), rndf(0.05f, 0.2f), rndf(0.05f, 0.2f), rndf(0.05f, 0.2f) };
        std::memcpy(rp + 512, sc, 16);
    }
    std::vector<int32_t> hsl((size_t)M * max_sel, -1), hlen((size_t)M);
    for (int r = 0; r < M; ++r) {
        const int L = 1 + (int)(rnd() % (uint32_t)max_sel);
        hlen[r] = L;
        for (int j = 0; j < L; ++j) hsl[(size_t)r * max_sel + j] = (int32_t)(rnd() % (uint32_t)(pages * BS));
    }

    std::vector<float> ref_out((size_t)M * H * D, 0.0f);
    for (int r = 0; r < M; ++r) {
        const int L = hlen[r];
        for (int h = 0; h < H; ++h) {
            std::vector<double> sc(L, 0.0);
            double mx = -1e30;
            for (int j = 0; j < L; ++j) {
                const uint8_t* rp = hkv.data() + (size_t)hsl[(size_t)r * max_sel + j] * row_b;
                float kvs[4]; std::memcpy(kvs, rp + 512, 16);
                double s0 = 0.0, s1 = 0.0;
                for (int d = 0; d < 128; ++d)
                    s0 += (double)bf2f(hq[((size_t)r * H + h) * D + d]) * (double)fp8_to_f(rp[d]);
                for (int d = 128; d < 256; ++d)
                    s1 += (double)bf2f(hq[((size_t)r * H + h) * D + d]) * (double)fp8_to_f(rp[d]);
                sc[j] = (s0 * kvs[0] + s1 * kvs[1]) * (double)scale;
                mx = std::max(mx, sc[j]);
            }
            double den = 0.0;
            for (int j = 0; j < L; ++j) { sc[j] = std::exp(sc[j] - mx); den += sc[j]; }
            std::vector<double> acc(D, 0.0);
            for (int j = 0; j < L; ++j) {
                const double p = sc[j] / den;
                const uint8_t* rp = hkv.data() + (size_t)hsl[(size_t)r * max_sel + j] * row_b;
                float kvs[4]; std::memcpy(kvs, rp + 512, 16);
                for (int d = 0; d < 128; ++d) acc[d] += p * (double)fp8_to_f(rp[256 + d]) * kvs[2];
                for (int d = 128; d < 256; ++d) acc[d] += p * (double)fp8_to_f(rp[256 + d]) * kvs[3];
            }
            for (int d = 0; d < D; ++d) ref_out[((size_t)r * H + h) * D + d] = (float)acc[d];
        }
    }

    DevBuf<uint16_t> dq(hq), dout((size_t)M * H * D);
    DevBuf<uint8_t> dkv(hkv);
    DevBuf<int32_t> dsl(hsl), dlen(hlen);
    for (int grp : {0, 256, 128}) {
        const int sg = grp ? grp : 256;
        DevBuf<int8_t> doq((size_t)M * H * D);
        DevBuf<float>  dos((size_t)M * (H * D / sg));
        RadTensor ts[] = {
            mk_t(dq.ptr, RAD_BF16, {M, H, D}),
            mk_t(dkv.ptr, RAD_U8, {pages, 1, BS, row_b}),
            mk_t(dsl.ptr, RAD_I32, {M, max_sel}),
            mk_t(dlen.ptr, RAD_I32, {M}),
            mk_t(dout.ptr, RAD_BF16, {M, H, D}),
            mk_t(doq.ptr, RAD_I8, {M, H * D}),
            mk_t(dos.ptr, RAD_F32, {M, H * D / sg}),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("head_dim", D),
            RAD_INT("block_size", BS), RAD_F64("scale", scale),
            RAD_STR("dtype", "bf16"), RAD_STR("kv_dtype", "fp8_ds"),
        };
        RadArgs a{ ts, grp ? 7 : 5, ps, 7, nullptr, 0 };
        check(k_bq2->launch(&a, nullptr) == RAD_OK, "mqa_attn_sparse launch ok");
        HIPCHECK(hipDeviceSynchronize());
        auto go = dout.to_host();
        float max_e = 0.0f;
        std::vector<float> gof(go.size());
        for (size_t i = 0; i < go.size(); ++i) {
            gof[i] = bf2f(go[i]);
            max_e = std::max(max_e, std::fabs(gof[i] - ref_out[i]) / std::max(1.0f, std::fabs(ref_out[i])));
        }
        bool oq_ok = true;
        if (grp) {
            std::vector<int8_t> rq; std::vector<float> rs;
            ref_had_quant_i8g(gof, M, H * D, grp, rq, rs);
            auto goq = doq.to_host();
            auto gos = dos.to_host();
            int md_q = 0; float ms_r = 0.0f;
            for (size_t i = 0; i < goq.size(); ++i) md_q = std::max(md_q, std::abs((int)goq[i] - (int)rq[i]));
            for (size_t i = 0; i < gos.size(); ++i) ms_r = std::max(ms_r, std::fabs(gos[i] - rs[i]) / std::max(1e-6f, std::fabs(rs[i])));
            if (md_q > 1 || ms_r > 1e-5f) std::fprintf(stderr, "  mqa oq diff (g=%d): md_q=%d ms_r=%.2e\n", grp, md_q, ms_r);
            oq_ok = (md_q <= 1 && ms_r < 1e-5f);
        }
        check(max_e < 2e-2f && oq_ok, "mqa_attn_sparse out & fused o_q parity");
        std::printf("  ok mqa_attn_sparse (M=65,oq_g=%3d)   max_e=%.2e oq_exact=%d\n",
                    grp, max_e, (int)oq_ok);
    }
}

void test_r10_dsa_score_fast(const RadKernelInfo* k_dsa) {
    check(k_dsa != nullptr, "dsa_token_score fast row present");
    if (!k_dsa) return;
    auto fp8_to_f = [](uint8_t c) -> float {
        const float sign = (c & 0x80u) ? -1.0f : 1.0f;
        const int e = (c >> 3) & 0xf, m = c & 0x7;
        if (e == 0) return sign * std::ldexp((float)m / 8.0f, -6);
        if (e == 15 && m == 7) return 0.0f;
        return sign * std::ldexp(1.0f + (float)m / 8.0f, e - 7);
    };
    auto rand_e4m3 = [&]() -> uint8_t {
        const uint8_t e = (uint8_t)(3u + (rnd() % 7u));
        const uint8_t m = (uint8_t)(rnd() & 7u);
        return (uint8_t)(((rnd() & 1u) << 7) | (e << 3) | m);
    };

    const int H = 4, N = 128, BS = 16, seqs = 2, nb = 6, cols = nb * BS, pages = 12;
    const int total_m = 130, win = 4;
    const float norm = 1.0f / std::sqrt((float)(H * N));
    std::vector<uint8_t> hq((size_t)total_m * H * N), hcache((size_t)pages * BS * 132, 0u);
    std::vector<float> hqs((size_t)total_m * H), hg((size_t)total_m * H);
    for (auto& x : hq) x = rand_e4m3();
    for (auto& x : hqs) x = rndf(0.1f, 0.5f);
    for (auto& x : hg) x = rndf(0.1f, 1.0f);
    for (int t = 0; t < pages * BS; ++t) {
        uint8_t* rp = hcache.data() + (size_t)t * 132;
        for (int d = 0; d < N; ++d) rp[d] = rand_e4m3();
        const float ks = rndf(0.1f, 0.5f);
        std::memcpy(rp + 128, &ks, 4);
    }
    std::vector<int32_t> hbt((size_t)seqs * nb), hcu = { 0, 70, 130 }, hpos((size_t)total_m);
    for (int s = 0; s < seqs; ++s)
        for (int b = 0; b < nb; ++b) hbt[(size_t)s * nb + b] = (s * nb + b) % pages;
    for (int r = 0; r < total_m; ++r) hpos[r] = (r < 70) ? r : (r - 70);

    DevBuf<uint8_t> dq(hq), dc(hcache);
    DevBuf<float> dqs(hqs), dg(hg);
    DevBuf<int32_t> dbt(hbt), dpos(hpos), dcu(hcu);

    for (int part : {-1, 1}) {
        const int rows = 65;
        const int row0 = (part > 0) ? part * rows : 0;
        DevBuf<float> dout((size_t)rows * cols);
        DevBuf<int32_t> dcup((size_t)hcu.size());
        RadTensor ts[] = {
            mk_t(dq.ptr, RAD_F8E4M3, {total_m, H, N}),
            mk_t(dqs.ptr, RAD_F32, {total_m, H}),
            mk_t(dg.ptr, RAD_F32, {total_m, H}),
            mk_t(dc.ptr, RAD_U8, {pages, 1, BS, 132}),
            mk_t(dbt.ptr, RAD_I32, {seqs, nb}),
            mk_t(dpos.ptr, RAD_I32, {total_m}),
            mk_t(dcu.ptr, RAD_I32, {seqs + 1}),
            mk_t(dout.ptr, RAD_F32, {rows, cols}),
            mk_t(dcup.ptr, RAD_I32, {seqs + 1}),
        };
        RadParam ps[] = {
            RAD_INT("M", rows), RAD_INT("n", N), RAD_INT("heads", H),
            RAD_INT("window", win), RAD_INT("block_size", BS),
            RAD_INT("seqs", seqs), RAD_STR("dtype", "fp8_e4m3"),
            RAD_INT("row_part", part),
        };
        RadArgs a{ ts, part >= 0 ? 9 : 8, ps, part >= 0 ? 8 : 7, nullptr, 0 };
        check(k_dsa->launch(&a, nullptr) == RAD_OK, "dsa_token_score launch ok");
        HIPCHECK(hipDeviceSynchronize());

        auto go = dout.to_host();
        bool cup_ok = true;
        if (part >= 0) {
            auto gcup = dcup.to_host();
            for (size_t i = 0; i < hcu.size(); ++i) cup_ok = cup_ok && (gcup[i] == hcu[i] - row0);
        }
        float max_e = 0.0f;
        bool inf_ok = true;
        for (int lr = 0; lr < rows; ++lr) {
            const int sr = row0 + lr;
            const int seq = (sr < 70) ? 0 : 1;
            const int p = hpos[sr];
            for (int col = 0; col < cols; ++col) {
                const float got = go[(size_t)lr * cols + col];
                if (col > p - win) {
                    if (!std::isinf(got) || !(got < 0.0f)) inf_ok = false;
                    continue;
                }
                const int blk = hbt[(size_t)seq * nb + (col / BS)];
                const uint8_t* kp = hcache.data() + ((size_t)blk * BS + (col % BS)) * 132;
                float ks = 0.0f; std::memcpy(&ks, kp + 128, 4);
                double sum = 0.0;
                for (int h = 0; h < H; ++h) {
                    double dot = 0.0;
                    for (int d = 0; d < N; ++d)
                        dot += (double)fp8_to_f(hq[((size_t)sr * H + h) * N + d]) * (double)fp8_to_f(kp[d]);
                    const double val = dot * (double)hqs[(size_t)sr * H + h] * (double)ks * (double)norm;
                    sum += std::max(0.0, val) * (double)hg[(size_t)sr * H + h];
                }
                const float ref = (float)sum;
                max_e = std::max(max_e, std::fabs(got - ref) / std::max(1.0f, std::fabs(ref)));
            }
        }
        check(inf_ok && cup_ok && max_e < 1e-4f, "dsa_token_score parity & masks");
        std::printf("  ok dsa_token_score (M=65,part=%2d)    max_e=%.2e inf=%d cup=%d\n",
                    part, max_e, (int)inf_ok, (int)cup_ok);
    }
}

/* ============================================================ Flash-422B GPU verification suite */

static int flash_bf_ord(uint16_t u) {
    return (u & 0x8000u) ? -(int)(u & 0x7fffu) : (int)u;
}

static std::vector<uint16_t> flash_rbf(size_t cnt, float lo = -1.0f, float hi = 1.0f) {
    std::vector<uint16_t> v(cnt);
    for (size_t i = 0; i < cnt; ++i) v[i] = f2bf(rndf(lo, hi));
    return v;
}

static std::vector<float> flash_rf32(size_t cnt, float lo = -1.0f, float hi = 1.0f) {
    std::vector<float> v(cnt);
    for (size_t i = 0; i < cnt; ++i) v[i] = rndf(lo, hi);
    return v;
}

static void flash_rms_row(const std::vector<uint16_t>& src, int row, int width,
                          const std::vector<float>& g, float eps,
                          std::vector<float>& out_f, std::vector<uint16_t>* out_bf = nullptr) {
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
}

static void flash_check_q8(const std::vector<int8_t>& gq, const std::vector<float>& gs,
                           const std::vector<int8_t>& rq, const std::vector<float>& rs,
                           int& md_q, float& ms_r) {
    md_q = 0;
    ms_r = 0.0f;
    for (size_t i = 0; i < gq.size(); ++i)
        md_q = std::max(md_q, std::abs((int)gq[i] - (int)rq[i]));
    for (size_t i = 0; i < gs.size(); ++i)
        ms_r = std::max(ms_r, std::fabs(gs[i] - rs[i]) / std::max(1e-6f, std::fabs(rs[i])));
}

/* F1. PR #1501 MQA sparse odd-row parity: H=8 (bq2) and H=4 (bq4) at M=67 across both
 * nemo_mqa_attn_sparse (5-opd bf16) and stock mqa_attn_sparse (5-opd bf16 + 7-opd i8g). */
void test_flash422b_mqa_sparse_odd(const RadKernelInfo* k_bq2_nemo,
                                   const RadKernelInfo* k_bq2_stock,
                                   const RadKernelInfo* k_bq4_nemo,
                                   const RadKernelInfo* k_bq4_stock) {
    check(k_bq2_nemo && k_bq2_stock && k_bq4_nemo && k_bq4_stock,
          "flash mqa_attn_sparse bq2/bq4 nemo and stock rows present");
    if (!k_bq2_nemo || !k_bq2_stock || !k_bq4_nemo || !k_bq4_stock) return;
    auto fp8_to_f = [](uint8_t c) -> float {
        const float sign = (c & 0x80u) ? -1.0f : 1.0f;
        const int e = (c >> 3) & 0xf, m = c & 0x7;
        if (e == 0) return sign * std::ldexp((float)m / 8.0f, -6);
        if (e == 15 && m == 7) return 0.0f;
        return sign * std::ldexp(1.0f + (float)m / 8.0f, e - 7);
    };
    auto rand_e4m3 = [&]() -> uint8_t {
        const uint8_t e = (uint8_t)(3u + (rnd() % 7u));
        const uint8_t m = (uint8_t)(rnd() & 7u);
        return (uint8_t)(((rnd() & 1u) << 7) | (e << 3) | m);
    };

    const int M = 67, D = 256, BS = 16, pages = 8, max_sel = 36, row_b = 528;
    const float scale = 1.0f / std::sqrt((float)D);
    struct Case { const RadKernelInfo* k_nemo; const RadKernelInfo* k_stock; int H; const char* tag; };
    const Case cases[] = {
        { k_bq2_nemo, k_bq2_stock, 8, "bq2_h8" },
        { k_bq4_nemo, k_bq4_stock, 4, "bq4_h4" },
    };
    for (const Case& cs : cases) {
        const int H = cs.H;
        auto hq = flash_rbf((size_t)M * H * D, -0.5f, 0.5f);
        std::vector<uint8_t> hkv((size_t)pages * BS * row_b, 0u);
        for (int t = 0; t < pages * BS; ++t) {
            uint8_t* rp = hkv.data() + (size_t)t * row_b;
            for (int d = 0; d < 2 * D; ++d) rp[d] = rand_e4m3();
            float sc[4] = { rndf(0.05f, 0.2f), rndf(0.05f, 0.2f),
                            rndf(0.05f, 0.2f), rndf(0.05f, 0.2f) };
            std::memcpy(rp + 512, sc, 16);
        }
        std::vector<int32_t> hsl((size_t)M * max_sel, -1), hlen((size_t)M);
        for (int r = 0; r < M; ++r) {
            const int L = 1 + (int)(rnd() % (uint32_t)max_sel);
            hlen[r] = L;
            for (int j = 0; j < L; ++j)
                hsl[(size_t)r * max_sel + j] = (int32_t)(rnd() % (uint32_t)(pages * BS));
        }

        std::vector<float> ref_out((size_t)M * H * D, 0.0f);
        for (int r = 0; r < M; ++r) {
            const int L = hlen[r];
            for (int h = 0; h < H; ++h) {
                std::vector<double> sc(L, 0.0);
                double mx = -1e30;
                for (int j = 0; j < L; ++j) {
                    const uint8_t* rp = hkv.data() + (size_t)hsl[(size_t)r * max_sel + j] * row_b;
                    float kvs[4]; std::memcpy(kvs, rp + 512, 16);
                    double s0 = 0.0, s1 = 0.0;
                    for (int d = 0; d < 128; ++d)
                        s0 += (double)bf2f(hq[((size_t)r * H + h) * D + d]) * (double)fp8_to_f(rp[d]);
                    for (int d = 128; d < 256; ++d)
                        s1 += (double)bf2f(hq[((size_t)r * H + h) * D + d]) * (double)fp8_to_f(rp[d]);
                    sc[j] = (s0 * kvs[0] + s1 * kvs[1]) * (double)scale;
                    mx = std::max(mx, sc[j]);
                }
                double den = 0.0;
                for (int j = 0; j < L; ++j) { sc[j] = std::exp(sc[j] - mx); den += sc[j]; }
                std::vector<double> acc(D, 0.0);
                for (int j = 0; j < L; ++j) {
                    const double p = sc[j] / den;
                    const uint8_t* rp = hkv.data() + (size_t)hsl[(size_t)r * max_sel + j] * row_b;
                    float kvs[4]; std::memcpy(kvs, rp + 512, 16);
                    for (int d = 0; d < 128; ++d) acc[d] += p * (double)fp8_to_f(rp[256 + d]) * kvs[2];
                    for (int d = 128; d < 256; ++d) acc[d] += p * (double)fp8_to_f(rp[256 + d]) * kvs[3];
                }
                for (int d = 0; d < D; ++d) ref_out[((size_t)r * H + h) * D + d] = (float)acc[d];
            }
        }

        DevBuf<uint16_t> dq(hq), dout((size_t)M * H * D);
        DevBuf<uint8_t> dkv(hkv);
        DevBuf<int32_t> dsl(hsl), dlen(hlen);
        struct Run { const RadKernelInfo* k; int grp; const char* kind; };
        const Run runs[] = {
            { cs.k_nemo,  0,   "nemo"  },
            { cs.k_stock, 0,   "stock" },
            { cs.k_stock, 256, "stock" },
            { cs.k_stock, 128, "stock" },
        };
        for (const Run& rn : runs) {
            const int grp = rn.grp;
            const int sg = grp ? grp : 256;
            DevBuf<int8_t> doq((size_t)M * H * D);
            DevBuf<float>  dos((size_t)M * (H * D / sg));
            HIPCHECK(hipMemset(dout.ptr, 0, (size_t)M * H * D * sizeof(uint16_t)));
            RadTensor ts[] = {
                mk_t(dq.ptr, RAD_BF16, {M, H, D}),
                mk_t(dkv.ptr, RAD_U8, {pages, 1, BS, row_b}),
                mk_t(dsl.ptr, RAD_I32, {M, max_sel}),
                mk_t(dlen.ptr, RAD_I32, {M}),
                mk_t(dout.ptr, RAD_BF16, {M, H, D}),
                mk_t(doq.ptr, RAD_I8, {M, H * D}),
                mk_t(dos.ptr, RAD_F32, {M, H * D / sg}),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("head_dim", D),
                RAD_INT("block_size", BS), RAD_F64("scale", scale),
                RAD_STR("dtype", "bf16"), RAD_STR("kv_dtype", "fp8_ds"),
            };
            RadArgs a{ ts, grp ? 7 : 5, ps, 7, nullptr, 0 };
            check(rn.k->launch(&a, nullptr) == RAD_OK, "flash mqa odd launch ok");
            HIPCHECK(hipDeviceSynchronize());
            auto go = dout.to_host();
            float max_e = 0.0f;
            std::vector<float> gof(go.size());
            for (size_t i = 0; i < go.size(); ++i) {
                gof[i] = bf2f(go[i]);
                max_e = std::max(max_e, std::fabs(gof[i] - ref_out[i]) / std::max(1.0f, std::fabs(ref_out[i])));
            }
            bool oq_ok = true;
            int md_q = 0;
            float ms_r = 0.0f;
            if (grp) {
                std::vector<int8_t> rq; std::vector<float> rs;
                ref_had_quant_i8g(gof, M, H * D, grp, rq, rs);
                flash_check_q8(doq.to_host(), dos.to_host(), rq, rs, md_q, ms_r);
                oq_ok = (md_q <= 1 && ms_r < 1e-5f);
            }
            check(max_e < 2e-2f && oq_ok, "flash mqa odd out & fused o_q parity");
            std::printf("  ok flash_mqa_%s_%-5s (M=67,oq_g=%3d) max_e=%.2e oq_md=%d ms_r=%.2e\n",
                        cs.tag, rn.kind, grp, max_e, md_q, ms_r);
        }
    }
}

/* F2. Flash GDP decay_lower_bound=-20.0, H=10 (flat<10>), and H=5 (flat_r32<5>). */
void test_flash422b_gdp(const RadKernelInfo* k_gdp) {
    check(k_gdp != nullptr, "flash gdp_update_rsplit row present");
    if (!k_gdp) return;
    const float dlb = -20.0f;

    /* F2: nemo_gdp_update_rsplit_k128 at H=10 (TP4 flat<10>) and H=5 (TP8 flat_r32<5>) */
    for (int H : {10, 5}) {
        const int M = 1, K = 128, V = 64, N = 3;
        const float scale = 1.0f / std::sqrt((float)K), eps = 1e-6f;
        auto hq = flash_rbf((size_t)M * H * K);
        auto hk = flash_rbf((size_t)M * H * N * K);
        auto hv = flash_rbf((size_t)M * H * N * V);
        auto hb = flash_rbf((size_t)M * H * N);
        auto halog = flash_rf32(H, 0.5f, 2.0f);
        auto hdtb  = flash_rf32(H, 0.0f, 2.0f);
        auto hstate = flash_rf32((size_t)2 * H * V * K, -0.2f, 0.2f);
        std::vector<uint16_t> ha((size_t)M * H);
        int floored = 0;
        for (int h = 0; h < H; ++h) {
            /* Alternate extreme decay (triggers -20.0 floor) and mild decay. */
            const float v = (h & 1) ? 16.0f : -2.5f;
            ha[h] = f2bf(v);
            if (-std::exp(halog[h]) * softplus20_(bf2f(ha[h]) + hdtb[h]) < dlb) ++floored;
        }
        std::vector<int32_t> hsidx = { 0, 1 }, hcu = { 0, M }, hinit = { 1 };

        std::vector<float> ref_st = hstate;
        std::vector<uint16_t> ref_o((size_t)M * H * V);
        for (int h = 0; h < H; ++h) {
            std::vector<float> S(V * K);
            for (int i = 0; i < V * K; ++i) S[i] = ref_st[(size_t)h * V * K + i];
            float gdec = -std::exp(halog[h]) * softplus20_(bf2f(ha[h]) + hdtb[h]);
            gdec = std::fmax(gdec, dlb);
            const float decay = std::exp(gdec);
            for (int i = 0; i < V * K; ++i) S[i] *= decay;
            for (int j = 0; j < N; ++j) {
                float kn[128], nrm = 0.0f;
                for (int d = 0; d < K; ++d) {
                    kn[d] = bf2f(hk[(size_t)(h * N + j) * K + d]);
                    nrm += kn[d] * kn[d];
                }
                const float inv = 1.0f / std::sqrt(nrm + eps);
                for (int d = 0; d < K; ++d) kn[d] *= inv;
                const float beta = sigmoidf_(bf2f(hb[h * N + j]));
                for (int e = 0; e < V; ++e) {
                    float proj = 0.0f;
                    for (int d = 0; d < K; ++d) proj += S[e * K + d] * kn[d];
                    const float delta = beta * (bf2f(hv[(size_t)(h * N + j) * V + e]) - proj);
                    for (int d = 0; d < K; ++d) S[e * K + d] += delta * kn[d];
                }
            }
            float qn[128], qnrm = 0.0f;
            for (int d = 0; d < K; ++d) {
                qn[d] = bf2f(hq[h * K + d]);
                qnrm += qn[d] * qn[d];
            }
            const float qinv = scale / std::sqrt(qnrm + eps);
            for (int d = 0; d < K; ++d) qn[d] *= qinv;
            for (int e = 0; e < V; ++e) {
                float acc = 0.0f;
                for (int d = 0; d < K; ++d) acc += S[e * K + d] * qn[d];
                ref_o[h * V + e] = f2bf(acc);
            }
            for (int i = 0; i < V * K; ++i) ref_st[(size_t)h * V * K + i] = S[i];
        }

        DevBuf<uint16_t> dq(hq), dk(hk), dv(hv), da(ha), db(hb),
                         do0((size_t)M * H * V), do1((size_t)M * H * V);
        DevBuf<float> dalog(halog), ddtb(hdtb), dst0(hstate), dst1(hstate);
        DevBuf<int32_t> dsidx(hsidx), dcu(hcu), dinit(hinit);
        for (int ch : {0, 1}) {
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
                RAD_STR("mode", "prefill"), RAD_STR("dtype", "bf16"),
                RAD_F64("decay_lower_bound", dlb), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 13, ps, 11, nullptr, 0 };
            check(k_gdp->launch(&a, nullptr) == RAD_OK, "flash gdp_update_rsplit launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto go0 = do0.to_host(), go1 = do1.to_host();
        auto gst0 = dst0.to_host(), gst1 = dst1.to_host();
        const bool ch_eq = (go0 == go1 && gst0 == gst1);
        float max_od = 0.0f, max_sd = 0.0f;
        for (size_t i = 0; i < ref_o.size(); ++i)
            max_od = std::max(max_od, std::fabs(bf2f(go0[i]) - bf2f(ref_o[i])));
        for (size_t i = 0; i < (size_t)H * V * K; ++i)
            max_sd = std::max(max_sd, std::fabs(gst0[i] - ref_st[i]));
        check(floored > 0 && ch_eq && max_od < 1e-2f && max_sd < 1e-4f,
              "flash gdp_update_rsplit floor/parity/chain");
        std::printf("  ok flash_gdp_update (H=%2d,V=64,dlb=-20) flr=%d od=%.2e sd=%.2e ch_eq=%d\n",
                    H, floored, max_od, max_sd, (int)ch_eq);
    }
}

/* F3. Flash logit-space router (topk, topk_scatter w/ & w/o sgate+inv, gemm_topk_scatter K=5632). */
void test_flash422b_router(const RadKernelInfo* k_topk, const RadKernelInfo* k_sc,
                           const RadKernelInfo* k_gemm) {
    check(k_topk && k_sc && k_gemm, "flash router kernels present");
    if (!k_topk || !k_sc || !k_gemm) return;

    const int M = 4, E = 512, top_k = 10;
    const float route_scale = 3.16f;
    auto cpu_route = [&](const std::vector<float>& lg, const std::vector<float>& bias,
                         int bias_logit, int n_local, int base,
                         std::vector<int32_t>& ids, std::vector<float>& ew,
                         std::vector<int32_t>& sorted, std::vector<int32_t>& off,
                         std::vector<int32_t>& cnt, std::vector<int32_t>& inv) {
        const int Mc = (int)(lg.size() / (size_t)E);
        const int T = Mc * top_k;
        ids.assign(T, 0); ew.assign(T, 0.0f);
        sorted.assign(T, -1); off.assign(n_local + 1, 0);
        cnt.assign(n_local, 0); inv.assign(T, -1);
        std::vector<std::vector<int32_t>> buckets(n_local);
        for (int m = 0; m < Mc; ++m) {
            std::vector<std::pair<float, int>> sc(E);
            std::vector<float> sig(E);
            for (int e = 0; e < E; ++e) {
                const float x = lg[(size_t)m * E + e];
                const float sg = sigmoidf_(x);
                sig[e] = sg;
                sc[e] = { (bias_logit ? x : sg) + bias[e], e };
            }
            std::sort(sc.begin(), sc.end(), [](auto a, auto b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            float wsum = 0.0f;
            for (int j = 0; j < top_k; ++j) wsum += sig[sc[j].second];
            const float mult = route_scale / (wsum + 1e-20f);
            for (int j = 0; j < top_k; ++j) {
                const int e = sc[j].second;
                const int slot = m * top_k + j;
                ids[slot] = e;
                ew[slot]  = sig[e] * mult;
                const int le = e - base;
                if (le >= 0 && le < n_local) buckets[le].push_back(slot);
            }
        }
        int cur = 0;
        for (int le = 0; le < n_local; ++le) {
            off[le] = cur;
            cnt[le] = (int)buckets[le].size();
            std::sort(buckets[le].begin(), buckets[le].end());
            for (int slot : buckets[le]) {
                sorted[cur] = slot;
                inv[slot] = cur;
                ++cur;
            }
        }
        off[n_local] = cur;
    };

    auto hlg = flash_rf32((size_t)M * E, -4.0f, 4.0f);
    auto hbias = flash_rf32(E, -1.5f, 1.5f);
    DevBuf<float> dlg(hlg), dbias(hbias);

    /* F3a: nemo_router_sigmoid_topk_f32 (bias_logit=0 and 1) */
    for (int bl : {0, 1}) {
        std::vector<int32_t> rids, rsor, roff, rcnt, rinv;
        std::vector<float> rew;
        cpu_route(hlg, hbias, bl, E, 0, rids, rew, rsor, roff, rcnt, rinv);
        DevBuf<int32_t> did0((size_t)M * top_k), did1((size_t)M * top_k);
        DevBuf<float> dew0((size_t)M * top_k), dew1((size_t)M * top_k);
        for (int ch : {0, 1}) {
            RadTensor ts[] = {
                mk_t(dlg.ptr, RAD_F32, {M, E}), mk_t(dbias.ptr, RAD_F32, {E}),
                mk_t(ch ? did1.ptr : did0.ptr, RAD_I32, {M, top_k}),
                mk_t(ch ? dew1.ptr : dew0.ptr, RAD_F32, {M, top_k}),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n_expert", E), RAD_INT("top_k", top_k),
                RAD_INT("norm", 1), RAD_INT("bias_logit", bl),
                RAD_F64("route_scale", route_scale), RAD_STR("dtype", "f32"),
                RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 4, ps, 8, nullptr, 0 };
            check(k_topk->launch(&a, nullptr) == RAD_OK, "flash router_topk launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto gi0 = did0.to_host(), gi1 = did1.to_host();
        auto gw0 = dew0.to_host(), gw1 = dew1.to_host();
        const bool ch_eq = (gi0 == gi1 && gw0 == gw1);
        float max_ew = 0.0f;
        for (size_t i = 0; i < rew.size(); ++i) max_ew = std::max(max_ew, std::fabs(gw0[i] - rew[i]));
        check(ch_eq && gi0 == rids && max_ew < 1e-5f, "flash router_topk parity & chain");
        std::printf("  ok flash_router_topk (bl=%d,E=512,k=10) ids_eq=%d max_ew=%.2e ch_eq=%d\n",
                    bl, (int)(gi0 == rids), max_ew, (int)ch_eq);
    }

    /* F3b: nemo_router_sigmoid_topk_scatter_f32 (bias_logit=1, w/o & w/ sgate+inv, plus sharded) */
    for (int mode = 0; mode < 3; ++mode) {
        const bool use_opt = (mode >= 1);
        const int n_local = (mode == 2) ? 256 : E;
        const int base    = (mode == 2) ? 128 : 0;
        std::vector<int32_t> rids, rsor, roff, rcnt, rinv;
        std::vector<float> rew;
        cpu_route(hlg, hbias, 1, n_local, base, rids, rew, rsor, roff, rcnt, rinv);

        DevBuf<int32_t> did0((size_t)M * top_k), did1((size_t)M * top_k);
        DevBuf<float> dew0((size_t)M * top_k), dew1((size_t)M * top_k);
        DevBuf<int32_t> dsor0((size_t)M * top_k), dsor1((size_t)M * top_k);
        DevBuf<int32_t> doff0(n_local + 1), doff1(n_local + 1), dcnt0(n_local), dcnt1(n_local);
        DevBuf<uint16_t> dsg0(M), dsg1(M);
        DevBuf<int32_t> dinv0((size_t)M * top_k), dinv1((size_t)M * top_k);
        for (int ch : {0, 1}) {
            RadTensor ts[] = {
                mk_t(dlg.ptr, RAD_F32, {M, E}), mk_t(dbias.ptr, RAD_F32, {E}),
                mk_t(ch ? did1.ptr : did0.ptr, RAD_I32, {M, top_k}),
                mk_t(ch ? dew1.ptr : dew0.ptr, RAD_F32, {M, top_k}),
                mk_t(ch ? dsor1.ptr : dsor0.ptr, RAD_I32, {M * top_k}),
                mk_t(ch ? doff1.ptr : doff0.ptr, RAD_I32, {n_local + 1}),
                mk_t(ch ? dcnt1.ptr : dcnt0.ptr, RAD_I32, {n_local}),
                mk_t(ch ? dsg1.ptr : dsg0.ptr, RAD_BF16, {M, 1}),
                mk_t(ch ? dinv1.ptr : dinv0.ptr, RAD_I32, {M * top_k}),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n_expert", E), RAD_INT("n_local", n_local),
                RAD_INT("top_k", top_k), RAD_INT("norm", 1),
                RAD_F64("route_scale", route_scale), RAD_STR("dtype", "f32"),
                RAD_INT("expert_base", base), RAD_INT("bias_logit", 1),
                RAD_INT("chain", ch),
            };
            RadArgs a{ ts, use_opt ? 9 : 7, ps, 10, nullptr, 0 };
            check(k_sc->launch(&a, nullptr) == RAD_OK, "flash router_topk_scatter launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto gi0 = did0.to_host(), gi1 = did1.to_host();
        auto gw0 = dew0.to_host(), gw1 = dew1.to_host();
        auto gs0 = dsor0.to_host(), gs1 = dsor1.to_host();
        auto go0 = doff0.to_host(), go1 = doff1.to_host();
        auto gc0 = dcnt0.to_host(), gc1 = dcnt1.to_host();
        bool ch_eq = (gi0 == gi1 && gw0 == gw1 && gs0 == gs1 && go0 == go1 && gc0 == gc1);
        bool opt_ok = true;
        if (use_opt) {
            auto gsg0 = dsg0.to_host(), gsg1 = dsg1.to_host();
            auto ginv0 = dinv0.to_host(), ginv1 = dinv1.to_host();
            ch_eq = ch_eq && (gsg0 == gsg1 && ginv0 == ginv1);
            std::vector<uint16_t> ones(M, (uint16_t)0x3F80u);
            opt_ok = (gsg0 == ones && ginv0 == rinv);
        }
        float max_ew = 0.0f;
        for (size_t i = 0; i < rew.size(); ++i) max_ew = std::max(max_ew, std::fabs(gw0[i] - rew[i]));
        const bool ref_ok = (gi0 == rids && gs0 == rsor && go0 == roff && gc0 == rcnt &&
                             max_ew < 1e-5f && opt_ok);
        check(ch_eq && ref_ok, "flash router_topk_scatter parity & chain");
        std::printf("  ok flash_router_scatter (m=%d,opt=%d)    ref_ok=%d max_ew=%.2e ch_eq=%d\n",
                    mode, (int)use_opt, (int)ref_ok, max_ew, (int)ch_eq);
    }

    /* F3c: nemo_router_sigmoid_gemm_topk_scatter_f32 (K=5632, E=512, k=10, M=1/4/8 BF16 + M=4 F32,
     * chained 64x4=256<=384 waves path). */
    struct RGCase { int rm; bool w_f32; };
    const RGCase rg_cases[] = { {1, false}, {4, false}, {8, false}, {4, true} };
    for (const RGCase& rgc : rg_cases) {
        const int rm = rgc.rm;
        const int K = 5632;
        auto hx = flash_rbf((size_t)rm * K, -0.5f, 0.5f);
        auto hwr_bf = flash_rbf((size_t)E * K, -0.15f, 0.15f);
        std::vector<float> hwr_f32;
        if (rgc.w_f32) {
            hwr_f32.resize((size_t)E * K);
            for (size_t i = 0; i < hwr_f32.size(); ++i) hwr_f32[i] = bf2f(hwr_bf[i]);
        }
        std::vector<float> rlg((size_t)rm * E);
        for (int m = 0; m < rm; ++m)
            for (int e = 0; e < E; ++e) {
                double dot = 0.0;
                for (int k = 0; k < K; ++k)
                    dot += (double)bf2f(hx[(size_t)m * K + k]) * (double)bf2f(hwr_bf[(size_t)e * K + k]);
                rlg[(size_t)m * E + e] = (float)dot;
            }
        std::vector<int32_t> rids, rsor, roff, rcnt, rinv;
        std::vector<float> rew;
        cpu_route(rlg, hbias, 1, E, 0, rids, rew, rsor, roff, rcnt, rinv);

        DevBuf<uint16_t> dx(hx), dwr_bf(hwr_bf);
        DevBuf<float> dwr_f32(rgc.w_f32 ? hwr_f32 : std::vector<float>(1, 0.0f));
        DevBuf<float> dlg0((size_t)rm * E), dlg1((size_t)rm * E);
        DevBuf<int32_t> did0((size_t)rm * top_k), did1((size_t)rm * top_k);
        DevBuf<float> dew0((size_t)rm * top_k), dew1((size_t)rm * top_k);
        DevBuf<int32_t> dsor0((size_t)rm * top_k), dsor1((size_t)rm * top_k);
        DevBuf<int32_t> doff0(E + 1), doff1(E + 1), dcnt0(E), dcnt1(E);

        void* ws = nullptr;
        RadParam init_ps[] = {
            RAD_INT("M", rm), RAD_INT("K", K), RAD_INT("n_expert", E),
            RAD_INT("n_local", E), RAD_INT("top_k", top_k), RAD_INT("norm", 1),
            RAD_INT("expert_base", 0), RAD_INT("bias_logit", 1),
            RAD_F64("route_scale", route_scale), RAD_STR("dtype", "bf16"),
        };
        if (k_gemm->init) check(k_gemm->init(init_ps, 10, 0, 1, &ws) == RAD_OK, "flash router gemm init");
        for (int ch : {0, 1}) {
            RadTensor tw = rgc.w_f32 ? mk_t(dwr_f32.ptr, RAD_F32, {E, K})
                                     : mk_t(dwr_bf.ptr, RAD_BF16, {E, K});
            RadTensor ts[] = {
                mk_t(dx.ptr, RAD_BF16, {rm, K}), tw,
                mk_t(dbias.ptr, RAD_F32, {E}),
                mk_t(ch ? dlg1.ptr : dlg0.ptr, RAD_F32, {rm, E}),
                mk_t(ch ? did1.ptr : did0.ptr, RAD_I32, {rm, top_k}),
                mk_t(ch ? dew1.ptr : dew0.ptr, RAD_F32, {rm, top_k}),
                mk_t(ch ? dsor1.ptr : dsor0.ptr, RAD_I32, {rm * top_k}),
                mk_t(ch ? doff1.ptr : doff0.ptr, RAD_I32, {E + 1}),
                mk_t(ch ? dcnt1.ptr : dcnt0.ptr, RAD_I32, {E}),
            };
            RadParam ps[] = {
                RAD_INT("M", rm), RAD_INT("K", K), RAD_INT("n_expert", E),
                RAD_INT("n_local", E), RAD_INT("top_k", top_k), RAD_INT("norm", 1),
                RAD_INT("expert_base", 0), RAD_INT("bias_logit", 1),
                RAD_F64("route_scale", route_scale), RAD_STR("dtype", "bf16"),
                RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 9, ps, 11, nullptr, 0, ws };
            check(k_gemm->launch(&a, nullptr) == RAD_OK, "flash router gemm launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        if (k_gemm->fini && ws) k_gemm->fini(ws);

        auto gi0 = did0.to_host(), gi1 = did1.to_host();
        auto gw0 = dew0.to_host(), gw1 = dew1.to_host();
        auto gs0 = dsor0.to_host(), gs1 = dsor1.to_host();
        auto go0 = doff0.to_host(), go1 = doff1.to_host();
        auto gc0 = dcnt0.to_host(), gc1 = dcnt1.to_host();
        const bool ch_eq = (gi0 == gi1 && gw0 == gw1 && gs0 == gs1 && go0 == go1 && gc0 == gc1);
        float max_ew = 0.0f;
        for (size_t i = 0; i < rew.size(); ++i) max_ew = std::max(max_ew, std::fabs(gw0[i] - rew[i]));
        check(ch_eq && gi0 == rids && gs0 == rsor && go0 == roff && gc0 == rcnt && max_ew < 2e-3f,
              "flash router gemm K=5632 chained parity");
        std::printf("  ok flash_router_gemm (M=%d,wf32=%d,K=5632) ids_eq=%d max_ew=%.2e ch_eq=%d\n",
                    rm, (int)rgc.w_f32, (int)(gi0 == rids), max_ew, (int)ch_eq);
    }
}

/* F4. Flash dsa_token_score heads=8 (M=65, part=-1 and part=1). */
void test_flash422b_dsa_score_h8(const RadKernelInfo* k_dsa8) {
    check(k_dsa8 != nullptr, "flash dsa_token_score h8 row present");
    if (!k_dsa8) return;
    auto fp8_to_f = [](uint8_t c) -> float {
        const float sign = (c & 0x80u) ? -1.0f : 1.0f;
        const int e = (c >> 3) & 0xf, m = c & 0x7;
        if (e == 0) return sign * std::ldexp((float)m / 8.0f, -6);
        if (e == 15 && m == 7) return 0.0f;
        return sign * std::ldexp(1.0f + (float)m / 8.0f, e - 7);
    };
    auto rand_e4m3 = [&]() -> uint8_t {
        const uint8_t e = (uint8_t)(3u + (rnd() % 7u));
        const uint8_t m = (uint8_t)(rnd() & 7u);
        return (uint8_t)(((rnd() & 1u) << 7) | (e << 3) | m);
    };

    const int H = 8, N = 128, BS = 16, seqs = 2, nb = 6, cols = nb * BS, pages = 12;
    const int total_m = 130, win = 4;
    const float norm = 1.0f / std::sqrt((float)(H * N));
    std::vector<uint8_t> hq((size_t)total_m * H * N), hcache((size_t)pages * BS * 132, 0u);
    auto hqs = flash_rf32((size_t)total_m * H, 0.1f, 0.5f);
    auto hg  = flash_rf32((size_t)total_m * H, 0.1f, 1.0f);
    for (auto& x : hq) x = rand_e4m3();
    for (int t = 0; t < pages * BS; ++t) {
        uint8_t* rp = hcache.data() + (size_t)t * 132;
        for (int d = 0; d < N; ++d) rp[d] = rand_e4m3();
        const float ks = rndf(0.1f, 0.5f);
        std::memcpy(rp + 128, &ks, 4);
    }
    std::vector<int32_t> hbt((size_t)seqs * nb), hcu = { 0, 70, 130 }, hpos((size_t)total_m);
    for (int s = 0; s < seqs; ++s)
        for (int b = 0; b < nb; ++b) hbt[(size_t)s * nb + b] = (s * nb + b) % pages;
    for (int r = 0; r < total_m; ++r) hpos[r] = (r < 70) ? r : (r - 70);

    DevBuf<uint8_t> dq(hq), dc(hcache);
    DevBuf<float> dqs(hqs), dg(hg);
    DevBuf<int32_t> dbt(hbt), dpos(hpos), dcu(hcu);

    for (int part : {-1, 1}) {
        const int rows = 65;
        const int row0 = (part > 0) ? part * rows : 0;
        DevBuf<float> dout((size_t)rows * cols);
        DevBuf<int32_t> dcup((size_t)hcu.size());
        RadTensor ts[] = {
            mk_t(dq.ptr, RAD_F8E4M3, {total_m, H, N}),
            mk_t(dqs.ptr, RAD_F32, {total_m, H}),
            mk_t(dg.ptr, RAD_F32, {total_m, H}),
            mk_t(dc.ptr, RAD_U8, {pages, 1, BS, 132}),
            mk_t(dbt.ptr, RAD_I32, {seqs, nb}),
            mk_t(dpos.ptr, RAD_I32, {total_m}),
            mk_t(dcu.ptr, RAD_I32, {seqs + 1}),
            mk_t(dout.ptr, RAD_F32, {rows, cols}),
            mk_t(dcup.ptr, RAD_I32, {seqs + 1}),
        };
        RadParam ps[] = {
            RAD_INT("M", rows), RAD_INT("n", N), RAD_INT("heads", H),
            RAD_INT("window", win), RAD_INT("block_size", BS),
            RAD_INT("seqs", seqs), RAD_STR("dtype", "fp8_e4m3"),
            RAD_INT("row_part", part),
        };
        RadArgs a{ ts, part >= 0 ? 9 : 8, ps, part >= 0 ? 8 : 7, nullptr, 0 };
        check(k_dsa8->launch(&a, nullptr) == RAD_OK, "flash dsa_token_score h8 launch");
        HIPCHECK(hipDeviceSynchronize());
        auto go = dout.to_host();
        bool cup_ok = true;
        if (part >= 0) {
            auto gcup = dcup.to_host();
            for (size_t i = 0; i < hcu.size(); ++i) cup_ok = cup_ok && (gcup[i] == hcu[i] - row0);
        }
        float max_e = 0.0f;
        bool inf_ok = true;
        for (int lr = 0; lr < rows; ++lr) {
            const int sr = row0 + lr;
            const int seq = (sr < 70) ? 0 : 1;
            const int p = hpos[sr];
            for (int col = 0; col < cols; ++col) {
                const float got = go[(size_t)lr * cols + col];
                if (col > p - win) {
                    if (!std::isinf(got) || !(got < 0.0f)) inf_ok = false;
                    continue;
                }
                const int blk = hbt[(size_t)seq * nb + (col / BS)];
                const uint8_t* kp = hcache.data() + ((size_t)blk * BS + (col % BS)) * 132;
                float ks = 0.0f; std::memcpy(&ks, kp + 128, 4);
                double sum = 0.0;
                for (int h = 0; h < H; ++h) {
                    double dot = 0.0;
                    for (int d = 0; d < N; ++d)
                        dot += (double)fp8_to_f(hq[((size_t)sr * H + h) * N + d]) * (double)fp8_to_f(kp[d]);
                    const double val = dot * (double)hqs[(size_t)sr * H + h] * (double)ks * (double)norm;
                    sum += std::max(0.0, val) * (double)hg[(size_t)sr * H + h];
                }
                const float ref = (float)sum;
                max_e = std::max(max_e, std::fabs(got - ref) / std::max(1.0f, std::fabs(ref)));
            }
        }
        check(inf_ok && cup_ok && max_e < 1e-4f, "flash dsa_token_score h8 parity & masks");
        std::printf("  ok flash_dsa_score_h8 (M=65,part=%2d)   max_e=%.2e inf=%d cup=%d\n",
                    part, max_e, (int)inf_ok, (int)cup_ok);
    }
}

/* F5. Flash MXFP4 K=1536 decode (moe_mxfp4_up_relu2_fp8, N=256, E=8, top_k=2, M=1,4,8). */
void test_flash422b_mxfp4_k1536(const RadKernelInfo* k_up) {
    check(k_up != nullptr, "flash moe_mxfp4_up_relu2_fp8 row present");
    if (!k_up) return;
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
        const float sgn = (b & 0x80u) ? -1.0f : 1.0f;
        const int exp = (b >> 3) & 0xf, man = b & 0x7;
        if (exp == 0) return sgn * std::ldexp((float)man / 8.0f, -6);
        if (exp == 15 && man == 7) return NAN;
        return sgn * std::ldexp(1.0f + (float)man / 8.0f, exp - 7);
    };
    auto f_to_fp8_e4m3 = [](float v) -> uint8_t {
        if (std::isnan(v)) return 0x7fu;
        const uint8_t sgn = std::signbit(v) ? 0x80u : 0u;
        const float av = std::min(std::fabs(v), 448.0f);
        uint8_t best = 0;
        float best_d = 1e30f;
        for (int c = 0; c < 127; ++c) {
            const int exp = (c >> 3) & 0xf, man = c & 7;
            const float cv = (exp == 0) ? std::ldexp((float)man / 8.0f, -6)
                                        : std::ldexp(1.0f + (float)man / 8.0f, exp - 7);
            const float d = std::fabs(av - cv);
            if (d < best_d || (d == best_d && ((c & 1) == 0))) { best_d = d; best = (uint8_t)c; }
        }
        return (uint8_t)(sgn | best);
    };

    const int K = 1536, N = 256, ne = 8, top_k = 2, n0 = 4, n1 = 4;
    const float limit = 16.0f;
    std::vector<uint8_t> hw0((size_t)n0 * N * (K / 2)), hw1((size_t)n1 * N * (K / 2));
    std::vector<uint8_t> hs0((size_t)n0 * N * (K / 32)), hs1((size_t)n1 * N * (K / 32));
    for (auto& v : hw0) v = (uint8_t)(rnd() & 0xffu);
    for (auto& v : hw1) v = (uint8_t)(rnd() & 0xffu);
    for (auto& v : hs0) v = (uint8_t)(123 + (rnd() % 5));
    for (auto& v : hs1) v = (uint8_t)(123 + (rnd() % 5));
    DevBuf<uint8_t> dw0(hw0), dw1(hw1), ds0(hs0), ds1(hs1);

    for (int M : {1, 4, 8}) {
        const int T = M * top_k;
        auto hx = flash_rbf((size_t)M * K, -0.75f, 0.75f);
        std::vector<int32_t> hoff(ne + 1, 0), hsor(T, -1);
        int cur = 0;
        for (int e = 0; e < ne; ++e) {
            hoff[e] = cur;
            const int take = (e < T) ? 1 : 0;
            for (int c = 0; c < take && cur < T; ++c) {
                hsor[cur] = ((cur * 3) % M) * top_k + (cur % top_k);
                ++cur;
            }
        }
        while (cur < T) { hsor[cur] = cur; ++cur; }
        hoff[ne] = cur;

        DevBuf<uint16_t> dx(hx);
        DevBuf<int32_t> dsor(hsor), doff(hoff);
        DevBuf<uint8_t> dq0((size_t)T * N), dq1((size_t)T * N);
        DevBuf<float> dsc0((size_t)T * (N / 32)), dsc1((size_t)T * (N / 32));
        for (int ch : {0, 1}) {
            RadTensor ts[] = {
                mk_t(dx.ptr, RAD_BF16, {M, K}),
                mk_t(dw0.ptr, RAD_FP4E2M1, {n0, N, K}), mk_t(ds0.ptr, RAD_E8M0, {n0, N, K / 32}),
                mk_t(dsor.ptr, RAD_I32, {T}), mk_t(doff.ptr, RAD_I32, {ne + 1}),
                mk_t(dw1.ptr, RAD_FP4E2M1, {n1, N, K}), mk_t(ds1.ptr, RAD_E8M0, {n1, N, K / 32}),
                mk_t(ch ? dq1.ptr : dq0.ptr, RAD_F8E4M3, {T, N}),
                mk_t(ch ? dsc1.ptr : dsc0.ptr, RAD_F32, {T, N / 32}),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
                RAD_F64("limit", limit), RAD_INT("round", 1),
                RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 9, ps, 9, nullptr, 0 };
            check(k_up->launch(&a, nullptr) == RAD_OK, "flash mxfp4 K=1536 launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
        auto gsc0 = dsc0.to_host(), gsc1 = dsc1.to_host();
        const bool ch_eq = (gq0 == gq1 && gsc0 == gsc1);

        float max_err = 0.0f;
        for (int e = 0; e < ne; ++e) {
            const auto& hw = (e & 1) ? hw1 : hw0;
            const auto& hs = (e & 1) ? hs1 : hs0;
            const int ei = e >> 1;
            for (int r = hoff[e]; r < hoff[e + 1]; ++r) {
                const int tok = hsor[r] / top_k;
                for (int col = 0; col < N; col += 32) {
                    float vals[32], vmax = 0.0f;
                    for (int c = 0; c < 32; ++c) {
                        const int n = col + c;
                        double acc = 0.0;
                        for (int g = 0; g < K / 32; ++g) {
                            float mx = 0.0f;
                            for (int j = 0; j < 32; ++j)
                                mx = std::max(mx, std::fabs(bf2f(hx[(size_t)tok * K + g * 32 + j])));
                            const float as = (mx > 0.0f) ? ue8m0_c(mx * (1.0f / 448.0f)) : 1.0f;
                            const float inv_a = 1.0f / as;
                            const float ws = e8m0_f(hs[((size_t)ei * N + n) * (K / 32) + g]);
                            double gs = 0.0;
                            for (int j = 0; j < 32; ++j) {
                                const uint8_t pb = hw[((size_t)ei * N + n) * (K / 2) + g * 16 + j / 2];
                                const int nib = (j & 1) ? (pb >> 4) : (pb & 0xf);
                                const float xqd = fp8_to_f(f_to_fp8_e4m3(bf2f(hx[(size_t)tok * K + g * 32 + j]) * inv_a));
                                gs += (double)xqd * (double)kE2M1[nib];
                            }
                            acc += gs * (double)(ws * as);
                        }
                        const float y = bf2f(f2bf((float)acc));
                        float t = bf2f(f2bf(limit * std::tanh(y / limit)));
                        if (t < 0.0f) t = 0.0f;
                        vals[c] = bf2f(f2bf(t * t));
                        vmax = std::max(vmax, std::fabs(vals[c]));
                    }
                    const float rsc = (vmax > 0.0f) ? ue8m0_c(vmax * (1.0f / 448.0f)) : 1.0f;
                    const float rinv = 1.0f / rsc;
                    for (int c = 0; c < 32; ++c) {
                        const float ref_v = fp8_to_f(f_to_fp8_e4m3(vals[c] * rinv)) * rsc;
                        const float got_v = fp8_to_f(gq0[(size_t)r * N + col + c]) * gsc0[(size_t)r * (N / 32) + col / 32];
                        max_err = std::max(max_err, std::fabs(got_v - ref_v) / std::max(1.0f, std::fabs(ref_v)));
                    }
                }
            }
        }
        check(ch_eq && max_err < 2e-2f, "flash mxfp4 K=1536 parity & chain");
        std::printf("  ok flash_mxfp4_up_k1536 (M=%d,E=8,k=2) max_e=%.2e ch_eq=%d\n",
                    M, max_err, (int)ch_eq);
    }
}

/* F5b. Flash MXFP4 down_stream partial K=1792 (56 groups) and full K=2048 (64 groups) parity. */
void test_flash422b_mxfp4_down_k1792(const RadKernelInfo* k_dn) {
    check(k_dn != nullptr, "flash moe_mxfp4_down_decode row present");
    if (!k_dn) return;
    static const float kE2M1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    auto e8m0_f = [](uint8_t e) -> float {
        uint32_t u = (e == 255u) ? 0x7fc00000u : (e ? ((uint32_t)e << 23) : 0x00400000u);
        float f = 0.0f; std::memcpy(&f, &u, 4); return f;
    };
    auto fp8_to_f = [](uint8_t b) -> float {
        const float sgn = (b & 0x80u) ? -1.0f : 1.0f;
        const int exp = (b >> 3) & 0xf, man = b & 0x7;
        if (exp == 0) return sgn * std::ldexp((float)man / 8.0f, -6);
        if (exp == 15 && man == 7) return NAN;
        return sgn * std::ldexp(1.0f + (float)man / 8.0f, exp - 7);
    };
    const int N = 256, ne = 8, top_k = 2, n0 = 4, n1 = 4;
    for (int K : {1792, 2048}) {
        const int n_grp = K / 32;
        std::vector<uint8_t> hw0((size_t)n0 * N * (K / 2)), hw1((size_t)n1 * N * (K / 2));
        std::vector<uint8_t> hs0((size_t)n0 * N * n_grp),   hs1((size_t)n1 * N * n_grp);
        for (auto& v : hw0) v = (uint8_t)(rnd() & 0xffu);
        for (auto& v : hw1) v = (uint8_t)(rnd() & 0xffu);
        for (auto& v : hs0) v = (uint8_t)(123 + (rnd() % 5));
        for (auto& v : hs1) v = (uint8_t)(123 + (rnd() % 5));
        DevBuf<uint8_t> dw0(hw0), dw1(hw1), ds0(hs0), ds1(hs1);

        for (int M : {1, 4, 8}) {
            const int T = M * top_k;
            std::vector<uint8_t> ha((size_t)T * K);
            for (auto& v : ha) {
                uint8_t c = (uint8_t)(rnd() & 0xffu);
                if ((c & 0x7fu) == 0x7fu) c = 0x38u;
                v = c;
            }
            auto has = flash_rf32((size_t)T * n_grp, 0.004f, 0.03f);
            std::vector<int32_t> hoff(ne + 1, 0), hsor(T, -1);
            int cur = 0;
            for (int e = 0; e < ne; ++e) {
                hoff[e] = cur;
                const int take = (e < T) ? 1 : 0;
                for (int c = 0; c < take && cur < T; ++c) {
                    hsor[cur] = ((cur * 3) % M) * top_k + (cur % top_k);
                    ++cur;
                }
            }
            while (cur < T) { hsor[cur] = cur; ++cur; }
            hoff[ne] = cur;

            DevBuf<uint8_t> da(ha);
            DevBuf<float> das(has);
            DevBuf<int32_t> dsor(hsor), doff(hoff);
            DevBuf<uint16_t> dy0((size_t)T * N), dy1((size_t)T * N);
            for (int ch : {0, 1}) {
                RadTensor ts[] = {
                    mk_t(da.ptr, RAD_F8E4M3, {T, K}), mk_t(das.ptr, RAD_F32, {T, n_grp}),
                    mk_t(dw0.ptr, RAD_FP4E2M1, {n0, N, K}), mk_t(ds0.ptr, RAD_E8M0, {n0, N, n_grp}),
                    mk_t(dsor.ptr, RAD_I32, {T}), mk_t(doff.ptr, RAD_I32, {ne + 1}),
                    mk_t(dw1.ptr, RAD_FP4E2M1, {n1, N, K}), mk_t(ds1.ptr, RAD_E8M0, {n1, N, n_grp}),
                    mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {T, N}),
                };
                RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                    RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
                    RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 9, ps, 7, nullptr, 0, nullptr };
                check(k_dn->launch(&a, nullptr) == RAD_OK, "flash mxfp4 down stream launch");
            }
            HIPCHECK(hipDeviceSynchronize());
            auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
            const bool ch_eq = (gy0 == gy1);
            float max_rel = 0.0f;
            for (int e = 0; e < ne; ++e) {
                const auto& hw = (e & 1) ? hw1 : hw0;
                const auto& hs = (e & 1) ? hs1 : hs0;
                const int ei = e >> 1;
                for (int r = hoff[e]; r < hoff[e + 1]; ++r) {
                    for (int n = 0; n < N; n += 16) {
                        double acc = 0.0;
                        for (int g = 0; g < n_grp; ++g) {
                            const float sa = has[(size_t)r * n_grp + g];
                            const float ws = e8m0_f(hs[((size_t)ei * N + n) * n_grp + g]);
                            double gs = 0.0;
                            for (int j = 0; j < 32; ++j) {
                                const uint8_t pb = hw[((size_t)ei * N + n) * (K / 2) + g * 16 + j / 2];
                                const int nib = (j & 1) ? (pb >> 4) : (pb & 0xf);
                                gs += (double)fp8_to_f(ha[(size_t)r * K + g * 32 + j]) * (double)kE2M1[nib];
                            }
                            acc += gs * (double)(ws * sa);
                        }
                        const float got = bf2f(gy0[(size_t)r * N + n]);
                        max_rel = std::max(max_rel, std::fabs(got - (float)acc) / std::max(1.0f, std::fabs((float)acc)));
                    }
                }
            }
            check(ch_eq && max_rel < 2e-2f, "flash mxfp4 down stream K=1792/2048 parity & chain");
            std::printf("  ok flash_mxfp4_down_k%d (M=%d,E=8,k=2) max_e=%.2e ch_eq=%d\n",
                        K, M, max_rel, (int)ch_eq);
        }
    }
}

/* F6. Flash local n=5632 fusions (wres read/read2/write_read/write_read2/readout, ln, rms, mtp). */
void test_flash422b_local_n5632(int n_k, const RadKernelInfo* (*ka)(int)) {
    const int n = 5632, S = 3;
    const float mf = 0.2f, eps = 1e-5f;

    /* F6a: wres_read, wres_read2, wres_write_read, wres_write_read2, wres_write_readout */
    for (int grp : {256, 128}) {
        const char* rn1 = (grp == 256) ? "nemo_wres_read_norm_had_quant_i8g256_n5632"
                                       : "nemo_wres_read_norm_had_quant_i8g128_n5632";
        const char* rn2 = (grp == 256) ? "nemo_wres_read2_norm_had_quant_i8g256_n5632"
                                       : "nemo_wres_read2_norm_had_quant_i8g128_n5632";
        const char* wn1 = (grp == 256) ? "nemo_wres_write_read_i8g256_n5632"
                                       : "nemo_wres_write_read_i8g128_n5632";
        const char* wn2 = (grp == 256) ? "nemo_wres_write_read2_i8g256_n5632"
                                       : "nemo_wres_write_read2_i8g128_n5632";
        const RadKernelInfo* kr1 = find_kernel(n_k, ka, rn1);
        const RadKernelInfo* kr2 = find_kernel(n_k, ka, rn2);
        const RadKernelInfo* kw1 = find_kernel(n_k, ka, wn1);
        const RadKernelInfo* kw2 = find_kernel(n_k, ka, wn2);
        const RadKernelInfo* kwro = (grp == 256)
            ? find_kernel(n_k, ka, "nemo_wres_write_readout_rmsnorm_n5632") : nullptr;
        if (!kr1 || !kr2 || !kw1 || !kw2) continue;

        auto run_wres_m = [&](int M, bool do_nt_only) {
            auto hS0 = flash_rbf((size_t)M * S * n);
            auto hu  = flash_rbf((size_t)M * n);
            auto hu2 = flash_rbf((size_t)M * n);
            auto wl = flash_rf32(S), rl = flash_rf32(S);
            auto r1 = flash_rf32(S), r2 = flash_rf32(S), ro = flash_rf32(S);
            auto w1 = flash_rf32(n, 0.5f, 1.5f), w2 = flash_rf32(n, 0.5f, 1.5f);
            auto wo = flash_rf32(n, 0.5f, 1.5f);

            std::vector<uint16_t> hS_ref = hS0;
            float beta[3], gamma[3];
            for (int k = 0; k < S; ++k) {
                beta[k]  = bf2f(f2bf(2.0f * sigmoidf_(wl[k])));
                gamma[k] = bf2f(f2bf(1.0f - mf * sigmoidf_(-rl[k])));
            }
            for (int m = 0; m < M; ++m)
                for (int j = 0; j < n; ++j) {
                    const float uv = bf2f(f2bf(bf2f(hu[(size_t)m * n + j]) + bf2f(hu2[(size_t)m * n + j])));
                    for (int k = 0; k < S; ++k) {
                        const size_t idx = ((size_t)m * S + k) * n + j;
                        const float keep = bf2f(f2bf(bf2f(hS_ref[idx]) * gamma[k]));
                        hS_ref[idx] = f2bf(keep + uv * beta[k]);
                    }
                }

            auto cpu_port = [&](const std::vector<uint16_t>& Sm, const std::vector<float>& r,
                                const std::vector<float>& g, std::vector<uint16_t>& rx,
                                std::vector<int8_t>& rq, std::vector<float>& rs, bool need_q) {
                rx.resize((size_t)M * n);
                std::vector<float> out((size_t)M * n);
                float rw[3];
                for (int k = 0; k < S; ++k) rw[k] = bf2f(f2bf(sigmoidf_(r[k])));
                for (int m = 0; m < M; ++m) {
                    float ss = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        float acc = 0.0f;
                        for (int k = 0; k < S; ++k) acc += rw[k] * bf2f(Sm[((size_t)m * S + k) * n + j]);
                        acc = bf2f(f2bf(acc));
                        out[(size_t)m * n + j] = acc;
                        ss += acc * acc;
                    }
                    const float inv = 1.0f / std::sqrt(ss / n + eps);
                    for (int j = 0; j < n; ++j) {
                        const uint16_t hb = f2bf((out[(size_t)m * n + j] * inv) * g[j]);
                        rx[(size_t)m * n + j] = hb;
                        out[(size_t)m * n + j] = bf2f(hb);
                    }
                }
                if (need_q) ref_had_quant_i8g(out, M, n, grp, rq, rs);
            };

            DevBuf<uint16_t> du(hu), du2(hu2);
            DevBuf<float> dwl(wl), drl(rl), dr1(r1), dr2(r2), dro(ro), dw1(w1), dw2(w2), dwo(wo);
            DevBuf<int8_t> dq10((size_t)M * n), dq11((size_t)M * n), dq20((size_t)M * n), dq21((size_t)M * n);
            DevBuf<float> ds10((size_t)M * (n / grp)), ds11((size_t)M * (n / grp));
            DevBuf<float> ds20((size_t)M * (n / grp)), ds21((size_t)M * (n / grp));
            DevBuf<uint16_t> dx10((size_t)M * n), dx11((size_t)M * n), dx20((size_t)M * n), dx21((size_t)M * n);
            DevBuf<uint16_t> dy0((size_t)M * n), dy1((size_t)M * n);

            if (!do_nt_only) {
                std::vector<uint16_t> rx1, rx2;
                std::vector<int8_t> rq1, rq2;
                std::vector<float> rs1, rs2;
                cpu_port(hS0, r1, w1, rx1, rq1, rs1, true);
                cpu_port(hS0, r2, w2, rx2, rq2, rs2, true);
                DevBuf<uint16_t> dS0(hS0);
                for (int ch : {0, 1}) {
                    RadTensor t1[] = {
                        mk_t(dS0.ptr, RAD_BF16, {M, S * n}), mk_t(dr1.ptr, RAD_F32, {S}),
                        mk_t(dw1.ptr, RAD_F32, {n}),
                        mk_t(ch ? dq11.ptr : dq10.ptr, RAD_I8, {M, n}),
                        mk_t(ch ? ds11.ptr : ds10.ptr, RAD_F32, {M, n / grp}),
                        mk_t(ch ? dx11.ptr : dx10.ptr, RAD_BF16, {M, n}),
                    };
                    RadParam p1[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", S),
                                      RAD_INT("group", grp), RAD_F64("eps", eps),
                                      RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                    RadArgs a1{ t1, 6, p1, 7, nullptr, 0 };
                    check(kr1->launch(&a1, nullptr) == RAD_OK, "flash wres_read launch");

                    RadTensor t2[] = {
                        mk_t(dS0.ptr, RAD_BF16, {M, S * n}),
                        mk_t(dr1.ptr, RAD_F32, {S}), mk_t(dw1.ptr, RAD_F32, {n}),
                        mk_t(dr2.ptr, RAD_F32, {S}), mk_t(dw2.ptr, RAD_F32, {n}),
                        mk_t(ch ? dq11.ptr : dq10.ptr, RAD_I8, {M, n}),
                        mk_t(ch ? ds11.ptr : ds10.ptr, RAD_F32, {M, n / grp}),
                        mk_t(ch ? dx11.ptr : dx10.ptr, RAD_BF16, {M, n}),
                        mk_t(ch ? dq21.ptr : dq20.ptr, RAD_I8, {M, n}),
                        mk_t(ch ? ds21.ptr : ds20.ptr, RAD_F32, {M, n / grp}),
                        mk_t(ch ? dx21.ptr : dx20.ptr, RAD_BF16, {M, n}),
                    };
                    RadArgs a2{ t2, 11, p1, 7, nullptr, 0 };
                    check(kr2->launch(&a2, nullptr) == RAD_OK, "flash wres_read2 launch");
                }
                HIPCHECK(hipDeviceSynchronize());
                int md1 = 0, md2 = 0; float ms1 = 0.0f, ms2 = 0.0f;
                flash_check_q8(dq10.to_host(), ds10.to_host(), rq1, rs1, md1, ms1);
                flash_check_q8(dq20.to_host(), ds20.to_host(), rq2, rs2, md2, ms2);
                const bool ceq = (dq10.to_host() == dq11.to_host() && ds10.to_host() == ds11.to_host() &&
                                  dq20.to_host() == dq21.to_host() && ds20.to_host() == ds21.to_host());
                check(ceq && md1 <= 1 && md2 <= 1 && ms1 < 1e-3f && ms2 < 1e-3f,
                      "flash wres_read/read2 n=5632 parity & chain");
                std::printf("  ok flash_wres_read1/2 (n=5632,g=%3d)  md1=%d md2=%d ch_eq=%d\n",
                            grp, md1, md2, (int)ceq);
            }

            std::vector<uint16_t> rx1, rx2, ryo;
            std::vector<int8_t> rq1, rq2;
            std::vector<float> rs1, rs2;
            cpu_port(hS_ref, r1, w1, rx1, rq1, rs1, true);
            cpu_port(hS_ref, r2, w2, rx2, rq2, rs2, true);
            if (kwro) cpu_port(hS_ref, ro, wo, ryo, rq2, rs2, false);

            const int ch_end = do_nt_only ? 1 : 2;
            bool s_ok = true, ceq = true;
            int md1 = 0, md2 = 0; float ms1 = 0.0f, ms2 = 0.0f;
            for (int ch = 0; ch < ch_end; ++ch) {
                DevBuf<uint16_t> dS1(hS0);
                RadTensor t1[] = {
                    mk_t(du.ptr, RAD_BF16, {M, n}), mk_t(du2.ptr, RAD_BF16, {M, n}),
                    mk_t(dwl.ptr, RAD_F32, {S}), mk_t(drl.ptr, RAD_F32, {S}),
                    mk_t(dS1.ptr, RAD_BF16, {M, S * n}),
                    mk_t(dr1.ptr, RAD_F32, {S}), mk_t(dw1.ptr, RAD_F32, {n}),
                    mk_t(ch ? dq11.ptr : dq10.ptr, RAD_I8, {M, n}),
                    mk_t(ch ? ds11.ptr : ds10.ptr, RAD_F32, {M, n / grp}),
                    mk_t(ch ? dx11.ptr : dx10.ptr, RAD_BF16, {M, n}),
                };
                RadParam pw[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", S),
                                  RAD_INT("group", grp), RAD_F64("max_forget", mf),
                                  RAD_F64("eps", eps), RAD_STR("dtype", "bf16"),
                                  RAD_INT("chain", ch) };
                RadArgs a1{ t1, 10, pw, 8, nullptr, 0 };
                check(kw1->launch(&a1, nullptr) == RAD_OK, "flash wres_write_read launch");
                HIPCHECK(hipDeviceSynchronize());
                if (ch == 0) s_ok = s_ok && (dS1.to_host() == hS_ref);

                DevBuf<uint16_t> dS2(hS0);
                RadTensor t2[] = {
                    mk_t(du.ptr, RAD_BF16, {M, n}), mk_t(du2.ptr, RAD_BF16, {M, n}),
                    mk_t(dwl.ptr, RAD_F32, {S}), mk_t(drl.ptr, RAD_F32, {S}),
                    mk_t(dS2.ptr, RAD_BF16, {M, S * n}),
                    mk_t(dr1.ptr, RAD_F32, {S}), mk_t(dw1.ptr, RAD_F32, {n}),
                    mk_t(dr2.ptr, RAD_F32, {S}), mk_t(dw2.ptr, RAD_F32, {n}),
                    mk_t(ch ? dq11.ptr : dq10.ptr, RAD_I8, {M, n}),
                    mk_t(ch ? ds11.ptr : ds10.ptr, RAD_F32, {M, n / grp}),
                    mk_t(ch ? dx11.ptr : dx10.ptr, RAD_BF16, {M, n}),
                    mk_t(ch ? dq21.ptr : dq20.ptr, RAD_I8, {M, n}),
                    mk_t(ch ? ds21.ptr : ds20.ptr, RAD_F32, {M, n / grp}),
                    mk_t(ch ? dx21.ptr : dx20.ptr, RAD_BF16, {M, n}),
                };
                RadArgs a2{ t2, 15, pw, 8, nullptr, 0 };
                check(kw2->launch(&a2, nullptr) == RAD_OK, "flash wres_write_read2 launch");
                HIPCHECK(hipDeviceSynchronize());
                if (ch == 0) s_ok = s_ok && (dS2.to_host() == hS_ref);

                if (kwro) {
                    DevBuf<uint16_t> dSo(hS0);
                    RadTensor to[] = {
                        mk_t(du.ptr, RAD_BF16, {M, n}), mk_t(du2.ptr, RAD_BF16, {M, n}),
                        mk_t(dwl.ptr, RAD_F32, {S}), mk_t(drl.ptr, RAD_F32, {S}),
                        mk_t(dSo.ptr, RAD_BF16, {M, S * n}),
                        mk_t(dro.ptr, RAD_F32, {S}), mk_t(dwo.ptr, RAD_F32, {n}),
                        mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {M, n}),
                    };
                    RadParam po[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", S),
                                      RAD_F64("max_forget", mf), RAD_F64("eps", eps),
                                      RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                    RadArgs ao{ to, 8, po, 7, nullptr, 0 };
                    check(kwro->launch(&ao, nullptr) == RAD_OK, "flash wres_write_readout launch");
                    HIPCHECK(hipDeviceSynchronize());
                    if (ch == 0) s_ok = s_ok && (dSo.to_host() == hS_ref);
                }
            }
            flash_check_q8(dq10.to_host(), ds10.to_host(), rq1, rs1, md1, ms1);
            flash_check_q8(dq20.to_host(), ds20.to_host(), rq2, rs2, md2, ms2);
            if (!do_nt_only) {
                ceq = (dq10.to_host() == dq11.to_host() && ds10.to_host() == ds11.to_host() &&
                       dq20.to_host() == dq21.to_host() && ds20.to_host() == ds21.to_host());
                if (kwro) ceq = ceq && (dy0.to_host() == dy1.to_host());
            }
            int ro_ulp = 0;
            if (kwro) {
                auto gy0 = dy0.to_host();
                for (size_t i = 0; i < ryo.size(); ++i)
                    ro_ulp = std::max(ro_ulp, std::abs(flash_bf_ord(gy0[i]) - flash_bf_ord(ryo[i])));
            }
            check(s_ok && ceq && md1 <= 1 && md2 <= 1 && ms1 < 1e-3f && ms2 < 1e-3f && ro_ulp <= 1,
                  "flash wres_write_read/2/readout n=5632 parity");
            std::printf("  ok flash_wres_wr (M=%3d,g=%3d,nt=%d)   s_eq=%d md1=%d md2=%d ro_ulp=%d ch_eq=%d\n",
                        M, grp, (int)do_nt_only, (int)s_ok, md1, md2, ro_ulp, (int)ceq);
        };

        run_wres_m(4, false);
        if (grp == 256) run_wres_m(760, true); /* >= 24 MiB triggers NT-streaming S path */
    }

    /* F6b: layernorm_had_quant_i8g{256,128}_n5632 */
    for (int grp : {256, 128}) {
        const char* name = (grp == 256) ? "nemo_layernorm_had_quant_i8g256_n5632"
                                        : "nemo_layernorm_had_quant_i8g128_n5632";
        const RadKernelInfo* k = find_kernel(n_k, ka, name);
        if (!k) continue;
        const int M = 4;
        const float lneps = 1e-6f;
        auto hx = flash_rbf((size_t)M * n, -1.5f, 1.5f);
        auto hw = flash_rf32(n, 0.5f, 1.5f), hb = flash_rf32(n, -0.2f, 0.2f);
        std::vector<float> ry((size_t)M * n);
        for (int m = 0; m < M; ++m) {
            double mean = 0.0;
            for (int c = 0; c < n; ++c) mean += bf2f(hx[(size_t)m * n + c]);
            mean /= n;
            double var = 0.0;
            for (int c = 0; c < n; ++c) { const double d = bf2f(hx[(size_t)m * n + c]) - mean; var += d * d; }
            const float inv = 1.0f / std::sqrt((float)(var / n) + lneps);
            for (int c = 0; c < n; ++c)
                ry[(size_t)m * n + c] = bf2f(f2bf((bf2f(hx[(size_t)m * n + c]) - (float)mean) * inv * hw[c] + hb[c]));
        }
        std::vector<int8_t> rq; std::vector<float> rs;
        ref_had_quant_i8g(ry, M, n, grp, rq, rs);
        DevBuf<uint16_t> dx(hx);
        DevBuf<float> dw(hw), db(hb), ds0((size_t)M * (n / grp)), ds1((size_t)M * (n / grp));
        DevBuf<int8_t> dq0((size_t)M * n), dq1((size_t)M * n);
        for (int ch : {0, 1}) {
            RadTensor ts[] = {
                mk_t(dx.ptr, RAD_BF16, {M, n}), mk_t(dw.ptr, RAD_F32, {n}), mk_t(db.ptr, RAD_F32, {n}),
                mk_t(ch ? dq1.ptr : dq0.ptr, RAD_I8, {M, n}),
                mk_t(ch ? ds1.ptr : ds0.ptr, RAD_F32, {M, n / grp}), mk_none(),
            };
            RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", grp),
                              RAD_F64("eps", lneps), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
            RadArgs a{ ts, 6, ps, 6, nullptr, 0 };
            check(k->launch(&a, nullptr) == RAD_OK, "flash layernorm_hq_n5632 launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        int md = 0; float ms = 0.0f;
        flash_check_q8(dq0.to_host(), ds0.to_host(), rq, rs, md, ms);
        const bool ceq = (dq0.to_host() == dq1.to_host() && ds0.to_host() == ds1.to_host());
        check(ceq && md <= 1 && ms < 1e-3f, "flash layernorm_hq_n5632 parity & chain");
        std::printf("  ok flash_ln_hq_n5632 (g=%3d)          md=%d ms=%.2e ch_eq=%d\n", grp, md, ms, (int)ceq);
    }

    /* F6c: rmsnorm_had_quant_i8g{256,128}_n5632 */
    for (int grp : {256, 128}) {
        const char* name = (grp == 256) ? "nemo_rmsnorm_had_quant_i8g256_n5632"
                                        : "nemo_rmsnorm_had_quant_i8g128_n5632";
        const RadKernelInfo* k = find_kernel(n_k, ka, name);
        if (!k) continue;
        const int M = 4;
        const bool use_res = (grp == 128);
        auto hx = flash_rbf((size_t)M * n, -1.5f, 1.5f);
        auto hr = flash_rbf((size_t)M * n, -0.5f, 0.5f);
        auto hw = flash_rf32(n, 0.5f, 1.5f);
        std::vector<uint16_t> hsum = hx, rxo((size_t)M * n);
        std::vector<float> ry((size_t)M * n);
        for (int m = 0; m < M; ++m) {
            if (use_res)
                for (int c = 0; c < n; ++c)
                    hsum[(size_t)m * n + c] = f2bf(bf2f(hx[(size_t)m * n + c]) + bf2f(hr[(size_t)m * n + c]));
            std::vector<float> rowf; std::vector<uint16_t> rowb;
            flash_rms_row(hsum, m, n, hw, eps, rowf, &rowb);
            for (int c = 0; c < n; ++c) {
                ry[(size_t)m * n + c] = rowf[c];
                rxo[(size_t)m * n + c] = rowb[c];
            }
        }
        std::vector<int8_t> rq; std::vector<float> rs;
        ref_had_quant_i8g(ry, M, n, grp, rq, rs);
        DevBuf<uint16_t> dx(hx), dr0(hr), dr1(hr), dxo0((size_t)M * n), dxo1((size_t)M * n);
        DevBuf<float> dw(hw), ds0((size_t)M * (n / grp)), ds1((size_t)M * (n / grp));
        DevBuf<int8_t> dq0((size_t)M * n), dq1((size_t)M * n);
        for (int ch : {0, 1}) {
            RadTensor ts[] = {
                mk_t(dx.ptr, RAD_BF16, {M, n}),
                use_res ? mk_t(ch ? dr1.ptr : dr0.ptr, RAD_BF16, {M, n}) : mk_none(),
                mk_t(dw.ptr, RAD_F32, {n}),
                mk_t(ch ? dq1.ptr : dq0.ptr, RAD_I8, {M, n}),
                mk_t(ch ? ds1.ptr : ds0.ptr, RAD_F32, {M, n / grp}),
                use_res ? mk_t(ch ? dxo1.ptr : dxo0.ptr, RAD_BF16, {M, n}) : mk_none(),
            };
            RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("group", grp),
                              RAD_F64("eps", eps), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
            RadArgs a{ ts, 6, ps, 6, nullptr, 0 };
            check(k->launch(&a, nullptr) == RAD_OK, "flash rmsnorm_hq_n5632 launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        int md = 0; float ms = 0.0f;
        flash_check_q8(dq0.to_host(), ds0.to_host(), rq, rs, md, ms);
        bool ceq = (dq0.to_host() == dq1.to_host() && ds0.to_host() == ds1.to_host());
        bool res_ok = true;
        if (use_res) {
            ceq = ceq && (dr0.to_host() == dr1.to_host() && dxo0.to_host() == dxo1.to_host());
            res_ok = (dr0.to_host() == hsum);
            auto gxo = dxo0.to_host();
            for (size_t i = 0; i < rxo.size(); ++i)
                if (std::abs(flash_bf_ord(gxo[i]) - flash_bf_ord(rxo[i])) > 1) res_ok = false;
        }
        check(ceq && res_ok && md <= 1 && ms < 1e-3f, "flash rmsnorm_hq_n5632 parity & chain");
        std::printf("  ok flash_rms_hq_n5632 (g=%3d,res=%d)   md=%d res_ok=%d ch_eq=%d\n",
                    grp, (int)use_res, md, (int)res_ok, (int)ceq);
    }

    /* F6d: mtp_enorm_hnorm_i8g{256,128}_n5632 and mtp_join_norm_i8g{256,128}_n5632 */
    for (int grp : {256, 128}) {
        const char* eh_name = (grp == 256) ? "nemo_mtp_enorm_hnorm_i8g256_n5632"
                                           : "nemo_mtp_enorm_hnorm_i8g128_n5632";
        const char* jn_name = (grp == 256) ? "nemo_mtp_join_norm_i8g256_n5632"
                                           : "nemo_mtp_join_norm_i8g128_n5632";
        const RadKernelInfo* k_eh = find_kernel(n_k, ka, eh_name);
        const RadKernelInfo* k_jn = find_kernel(n_k, ka, jn_name);
        if (!k_eh || !k_jn) continue;

        const int T = 4;
        auto hemb = flash_rbf((size_t)T * n, -1.5f, 1.5f);
        auto hhid = flash_rbf((size_t)T * n, -1.5f, 1.5f);
        auto hen = flash_rf32(n, 0.5f, 1.5f), hhn = flash_rf32(n, 0.5f, 1.5f);
        std::vector<float> ref_cat((size_t)T * 2 * n);
        for (int m = 0; m < T; ++m) {
            std::vector<float> a, b;
            flash_rms_row(hemb, m, n, hen, eps, a);
            flash_rms_row(hhid, m, n, hhn, eps, b);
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
        for (int ch : {0, 1}) {
            RadTensor ts[] = {
                mk_t(demb.ptr, RAD_BF16, {T, n}), mk_t(dhid.ptr, RAD_BF16, {T, n}),
                mk_t(den.ptr, RAD_F32, {n}), mk_t(dhn.ptr, RAD_F32, {n}),
                mk_t(ch ? dqe1.ptr : dqe0.ptr, RAD_I8, {T, 2 * n}),
                mk_t(ch ? dse1.ptr : dse0.ptr, RAD_F32, {T, (2 * n) / grp}),
            };
            RadParam ps[] = { RAD_INT("M", T), RAD_INT("n", n), RAD_INT("group", grp),
                              RAD_F64("eps", eps), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
            RadArgs a{ ts, 6, ps, 6, nullptr, 0 };
            check(k_eh->launch(&a, nullptr) == RAD_OK, "flash mtp_eh_n5632 launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        int md_eh = 0; float ms_eh = 0.0f;
        flash_check_q8(dqe0.to_host(), dse0.to_host(), rq_eh, rs_eh, md_eh, ms_eh);
        const bool eh_ceq = (dqe0.to_host() == dqe1.to_host() && dse0.to_host() == dse1.to_host());
        check(eh_ceq && md_eh <= 1 && ms_eh < 1e-3f, "flash mtp_eh_n5632 parity & chain");
        std::printf("  ok flash_mtp_eh_n5632 (g=%3d)         md=%d ms=%.2e ch_eq=%d\n", grp, md_eh, ms_eh, (int)eh_ceq);

        for (int use_ids : {0, 1}) {
            const int L = use_ids ? 2 : T;
            std::vector<int32_t> hids = { 1, 3 };
            auto hx0 = flash_rbf((size_t)T * n, -1.5f, 1.5f);
            auto hbr = flash_rbf((size_t)T * n, -1.5f, 1.5f);
            auto hfn = flash_rf32(n, 0.5f, 1.5f);
            std::vector<uint16_t> rr1((size_t)L * n);
            std::vector<float> rf((size_t)L * n);
            for (int m = 0; m < L; ++m) {
                const int s = use_ids ? hids[m] : m;
                for (int c = 0; c < n; ++c)
                    rr1[(size_t)m * n + c] = f2bf(bf2f(hx0[(size_t)s * n + c]) + bf2f(hbr[(size_t)s * n + c]));
                std::vector<float> a;
                flash_rms_row(rr1, m, n, hfn, eps, a);
                for (int c = 0; c < n; ++c) rf[(size_t)m * n + c] = a[c];
            }
            std::vector<int8_t> rqf; std::vector<float> rsf;
            ref_had_quant_i8g(rf, L, n, grp, rqf, rsf);
            DevBuf<uint16_t> dx0(hx0), dbr(hbr), dr10((size_t)L * n), dr11((size_t)L * n);
            DevBuf<uint16_t> dfx0((size_t)L * n), dfx1((size_t)L * n);
            DevBuf<int32_t> dids(hids);
            DevBuf<float> dfn(hfn), dfs0((size_t)L * (n / grp)), dfs1((size_t)L * (n / grp));
            DevBuf<int8_t> dfq0((size_t)L * n), dfq1((size_t)L * n);
            for (int ch : {0, 1}) {
                RadTensor ts[] = {
                    mk_t(dx0.ptr, RAD_BF16, {T, n}), mk_t(dbr.ptr, RAD_BF16, {T, n}),
                    use_ids ? mk_t(dids.ptr, RAD_I32, {L}) : mk_none(),
                    mk_t(dfn.ptr, RAD_F32, {n}),
                    mk_t(ch ? dr11.ptr : dr10.ptr, RAD_BF16, {L, n}),
                    mk_t(ch ? dfq1.ptr : dfq0.ptr, RAD_I8, {L, n}),
                    mk_t(ch ? dfs1.ptr : dfs0.ptr, RAD_F32, {L, n / grp}),
                    mk_t(ch ? dfx1.ptr : dfx0.ptr, RAD_BF16, {L, n}),
                };
                RadParam ps[] = { RAD_INT("M", L), RAD_INT("n", n), RAD_INT("group", grp),
                                  RAD_F64("eps", eps), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                RadArgs a{ ts, 8, ps, 6, nullptr, 0 };
                check(k_jn->launch(&a, nullptr) == RAD_OK, "flash mtp_join_norm_n5632 launch");
            }
            HIPCHECK(hipDeviceSynchronize());
            auto gr10 = dr10.to_host(), gr11 = dr11.to_host();
            auto gfq0 = dfq0.to_host(), gfq1 = dfq1.to_host();
            auto gfs0 = dfs0.to_host(), gfs1 = dfs1.to_host();
            int md_j = 0; float ms_j = 0.0f;
            flash_check_q8(gfq0, gfs0, rqf, rsf, md_j, ms_j);
            const bool j_ceq = (gr10 == gr11 && gfq0 == gfq1 && gfs0 == gfs1 && dfx0.to_host() == dfx1.to_host());
            check(j_ceq && gr10 == rr1 && md_j <= 1 && ms_j < 1e-3f,
                  "flash mtp_join_norm_n5632 parity & chain");
            std::printf("  ok flash_mtp_join_n5632 (g=%3d,ids=%d) md=%d r1_eq=%d ch_eq=%d\n",
                        grp, use_ids, md_j, (int)(gr10 == rr1), (int)j_ceq);
        }
    }
}

/* F7. Flash kpar2 (N=5632 K=384/640/896, ext_n896/1536/1792, ext_p1 N=3200, ext_p3 N=6400) & relu2 K=5632. */
void test_flash422b_kpar2_and_relu2(int n_k, const RadKernelInfo* (*ka)(int)) {
    auto flash_kw = [](int N, int K, int blk_pref) -> int {
        const int ngrp = K / 128;
        if (N == 5632 && (K == 384 || K == 640 || K == 896))
            return (blk_pref == 64 && (ngrp % 6) == 0) ? 6 : 3;
        if (N == 896 || N == 1024 || N == 1536 || N == 1792)
            return ((ngrp % 6) == 0) ? 6 : (((ngrp % 4) == 0) ? 4 : 3);
        return (blk_pref == 128) ? 3 : (((ngrp % 6) == 0) ? 6 : (((ngrp % 4) == 0) ? 4 : 3));
    };
    const char* env_blk = std::getenv("RADIANCE_NEMO_KPAR2_BLOCKS");
    const int blk_pref = (env_blk && std::atoi(env_blk) == 64) ? 64 : 128;

    RadEncoding enc128;
    rad_enc_clear(&enc128);
    rad_enc_copy_str(enc128.scheme, "affine");
    rad_enc_copy_str(enc128.transform, "fwht128");
    rad_enc_add_plane(&enc128, "codes", RAD_I8, 1, 1);
    rad_enc_add_plane(&enc128, "scale", RAD_BF16, 1, 128);

    struct KCase { const char* name; int N, K, M; };
    const KCase kcases[] = {
        { "nemo_gemm_i8a8_kpar2_n5632_k384", 5632,  384,  4 },
        { "nemo_gemm_i8a8_kpar2_n5632_k384", 5632,  384, 16 },
        { "nemo_gemm_i8a8_kpar2_n5632_k640", 5632,  640,  4 },
        { "nemo_gemm_i8a8_kpar2_n5632_k896", 5632,  896,  4 },
        { "nemo_gemm_i8a8_kpar2_ext_n896",    896, 5632,  4 },
        { "nemo_gemm_i8a8_kpar2_ext_n1536",  1536, 5632,  4 },
        { "nemo_gemm_i8a8_kpar2_ext_n1792",  1792, 5632,  4 },
        { "nemo_gemm_i8a8_kpar2_ext_p1",     3200, 1536,  4 },
        { "nemo_gemm_i8a8_kpar2_ext_p3",     6400, 1536,  4 },
    };
    for (const KCase& cs : kcases) {
        const RadKernelInfo* k = find_kernel(n_k, ka, cs.name);
        if (!k || !k->layout || !k->relayout) continue;
        const int N = cs.N, K = cs.K, M = cs.M, grp = 128, nkb = K / grp;
        const int kw = flash_kw(N, K, blk_pref);
        std::vector<int8_t> hw((size_t)N * K), ha((size_t)M * K);
        std::vector<uint16_t> hws((size_t)N * nkb);
        auto has = flash_rf32((size_t)M * nkb, 0.005f, 0.03f);
        for (auto& v : hw) v = (int8_t)std::clamp((int)std::lrintf(rndf(-100.0f, 100.0f)), -127, 127);
        for (auto& v : ha) v = (int8_t)std::clamp((int)std::lrintf(rndf(-100.0f, 100.0f)), -127, 127);
        for (auto& v : hws) v = f2bf(rndf(0.002f, 0.02f));

        RadParam lp[] = { RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", grp), RAD_STR("dtype", "i8a8h") };
        const int sel_w = 0, sel_s = 1;
        RadTensor pl_w = mk_t(hw.data(), RAD_I8, {N, K}), pl_s = mk_t(hws.data(), RAD_BF16, {N, nkb});
        RadLayout lw{}, ls{};
        check(k->layout(lp, 4, 2, &enc128, &sel_w, &pl_w, 1, &lw) == RAD_OK, "flash kpar2 layout w");
        check(k->layout(lp, 4, 3, &enc128, &sel_s, &pl_s, 1, &ls) == RAD_OK, "flash kpar2 layout s");
        std::vector<uint8_t> pw((size_t)lw.bytes);
        std::vector<uint16_t> ps((size_t)(ls.bytes / 2));
        check(k->relayout(lp, 4, 2, &enc128, &sel_w, &pl_w, 1, pw.data(), lw.bytes) == RAD_OK, "flash kpar2 rel w");
        check(k->relayout(lp, 4, 3, &enc128, &sel_s, &pl_s, 1, ps.data(), ls.bytes) == RAD_OK, "flash kpar2 rel s");
        DevBuf<uint8_t> dw(pw);
        DevBuf<uint16_t> dws(ps), dy0((size_t)M * N), dy1((size_t)M * N);
        DevBuf<int8_t> da(ha);
        DevBuf<float> das(has);
        for (int ch : {0, 1}) {
            RadTensor ts[] = {
                mk_t(da.ptr, RAD_I8, {M, K}), mk_t(das.ptr, RAD_F32, {M, nkb}),
                mk_t(dw.ptr, RAD_I8, {N, K}), mk_t(dws.ptr, RAD_BF16, {N, nkb}),
                mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {M, N}),
            };
            RadParam pr[] = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                              RAD_INT("group", grp), RAD_STR("dtype", "i8a8h"), RAD_INT("chain", ch) };
            RadArgs a{ ts, 5, pr, 6, nullptr, 0, nullptr };
            check(k->launch(&a, nullptr) == RAD_OK, "flash kpar2 launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
        const bool ch_eq = (gy0 == gy1);
        int max_ulp = 0; float max_rel = 0.0f;
        const int row_offs[] = {0, 1, 15, 16, 31};
        for (int m : {0, std::min(3, M - 1), M - 1}) {
            for (int r0 = 0; r0 < N; r0 += 32) {
                for (int off : row_offs) {
                    const int r = r0 + off;
                    if (r >= N) continue;
                    double acc64 = 0.0;
                    float wpart[6] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
                    for (int g = 0; g < nkb; ++g) {
                        int32_t isum = 0;
                        for (int j = 0; j < grp; ++j)
                            isum += (int32_t)hw[(size_t)r * K + g * grp + j] * (int32_t)ha[(size_t)m * K + g * grp + j];
                        const float sc32 = bf2f(hws[(size_t)r * nkb + g]) * has[(size_t)m * nkb + g];
                        wpart[g % kw] = std::fma((float)isum, sc32, wpart[g % kw]);
                        acc64 += (double)isum * (double)sc32;
                    }
                    float acc32 = 0.0f;
                    for (int w = 0; w < kw; ++w) acc32 += wpart[w];
                    const uint16_t ref_b = f2bf(acc32), got_b = gy0[(size_t)m * N + r];
                    max_ulp = std::max(max_ulp, std::abs(flash_bf_ord(got_b) - flash_bf_ord(ref_b)));
                    max_rel = std::max(max_rel, std::fabs(bf2f(got_b) - (float)acc64) / std::max(1.0f, std::fabs((float)acc64)));
                }
            }
        }
        check(ch_eq && max_ulp <= 1 && max_rel < 2e-2f, "flash kpar2 parity & chain");
        std::printf("  ok %-31s (M=%2d,kw=%d) ulp=%d rel=%.2e ch_eq=%d\n",
                    cs.name, M, kw, max_ulp, max_rel, (int)ch_eq);
    }

    /* F7b: gemm_nt_q_relu2_had_i8g K=5632 (IQ8R group=256 in + decoupled out_group 128/256, M=1/4/8) */
    struct RCase { const char* name; int N, in_grp, out_grp, M; };
    const RCase rcases[] = {
        { "nemo_gemm_i8a8_relu2_had_i8g_n896_k5632",   896, 128, 128, 4 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n896_k5632",   896, 256, 128, 4 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n1792_k5632", 1792, 128, 128, 4 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n1792_k5632", 1792, 256, 128, 1 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n1792_k5632", 1792, 256, 128, 4 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n1792_k5632", 1792, 256, 128, 8 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n1792_k5632", 1792, 256, 256, 4 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n2816_k5632", 2816, 128, 128, 4 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n2816_k5632", 2816, 256, 128, 4 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n2816_k5632", 2816, 256, 256, 4 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n5632_k5632", 5632, 128, 128, 4 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n5632_k5632", 5632, 256, 128, 4 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n5632_k5632", 5632, 256, 256, 1 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n5632_k5632", 5632, 256, 256, 4 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n5632_k5632", 5632, 256, 256, 8 },
    };
    const int K = 5632;
    const double limit = 16.0;
    auto relu2c_ref = [&](float v, int rc) -> float {
        if (v <= 0.0f) return 0.0f;
        float t = (float)limit * std::tanh(v / (float)limit);
        if (rc) t = bf2f(f2bf(t));
        if (t <= 0.0f) t = 0.0f;
        return bf2f(f2bf(t * t));
    };
    for (const RCase& cs : rcases) {
        const RadKernelInfo* k = find_kernel(n_k, ka, cs.name);
        if (!k || !k->init || !k->fini || !k->scratch || !k->layout || !k->relayout) continue;
        void* inst = nullptr;
        check(k->init(nullptr, 0, 0, 1, &inst) == RAD_OK && inst != nullptr, "flash relu2 init");
        const int N = cs.N, in_grp = cs.in_grp, out_grp = cs.out_grp, M = cs.M;
        const int nkb = K / in_grp, ngb = N / out_grp, rc = 1;

        RadEncoding enc;
        rad_enc_clear(&enc);
        rad_enc_copy_str(enc.scheme, "affine");
        rad_enc_copy_str(enc.transform, "fwht128");
        rad_enc_add_plane(&enc, "codes", RAD_I8, 1, 1);
        if (in_grp == 256) {
            rad_enc_add_plane(&enc, "scale", RAD_U8, 1, 256);
            rad_enc_add_plane(&enc, "scale.1", RAD_BF16, 1, 0);
        } else {
            rad_enc_add_plane(&enc, "scale", RAD_BF16, 1, 128);
        }

        std::vector<int8_t> hw((size_t)N * K), ha((size_t)M * K);
        std::vector<uint8_t> hs_u8((size_t)N * nkb);
        std::vector<uint16_t> hs_bf((size_t)N * (in_grp == 256 ? 1 : nkb));
        std::vector<float> ws_eff((size_t)N * nkb);
        auto has = flash_rf32((size_t)M * nkb, 0.005f, 0.02f);
        for (auto& v : hw) v = (int8_t)std::clamp((int)std::lrintf(rndf(-80.0f, 80.0f)), -127, 127);
        for (auto& v : ha) v = (int8_t)std::clamp((int)std::lrintf(rndf(-80.0f, 80.0f)), -127, 127);
        if (in_grp == 256) {
            for (size_t i = 0; i < hs_u8.size(); ++i) hs_u8[i] = (uint8_t)(1 + (int)(i % 63));
            for (size_t i = 0; i < hs_bf.size(); ++i) hs_bf[i] = f2bf(rndf(0.0002f, 0.0008f));
            for (int r = 0; r < N; ++r)
                for (int g = 0; g < nkb; ++g)
                    ws_eff[(size_t)r * nkb + g] = bf2f(f2bf((float)hs_u8[(size_t)r * nkb + g] * bf2f(hs_bf[r])));
        } else {
            for (size_t i = 0; i < hs_bf.size(); ++i) {
                hs_bf[i] = f2bf(rndf(0.002f, 0.015f));
                ws_eff[i] = bf2f(hs_bf[i]);
            }
        }

        RadParam lp[] = { RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", in_grp), RAD_STR("dtype", "i8a8h") };
        const int sel_w = 0, sel_s[2] = { 1, 2 };
        RadTensor pl_w = mk_t(hw.data(), RAD_I8, {N, K});
        RadTensor pl_s[2] = {
            mk_t(in_grp == 256 ? (void*)hs_u8.data() : (void*)hs_bf.data(),
                 in_grp == 256 ? RAD_U8 : RAD_BF16, {N, nkb}),
            mk_t(hs_bf.data(), RAD_BF16, {N, 1}),
        };
        RadLayout lw{}, ls{};
        check(k->layout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, &lw) == RAD_OK, "flash relu2 layout w");
        check(k->layout(lp, 4, 3, &enc, sel_s, pl_s, in_grp == 256 ? 2 : 1, &ls) == RAD_OK, "flash relu2 layout s");
        std::vector<uint8_t> pw((size_t)lw.bytes);
        std::vector<uint16_t> ps((size_t)(ls.bytes / 2));
        check(k->relayout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, pw.data(), lw.bytes) == RAD_OK, "flash relu2 rel w");
        check(k->relayout(lp, 4, 3, &enc, sel_s, pl_s, in_grp == 256 ? 2 : 1, ps.data(), ls.bytes) == RAD_OK, "flash relu2 rel s");
        DevBuf<uint8_t> dw(pw);
        DevBuf<uint16_t> dws(ps), dy0((size_t)M * N), dy1((size_t)M * N);
        DevBuf<int8_t> da(ha), dq0((size_t)M * N), dq1((size_t)M * N);
        DevBuf<float> das(has), ds0((size_t)M * ngb), ds1((size_t)M * ngb);

        /* Pass exact stock 7-param schema (no out_group) so qs->shape[1] auto-inference is tested. */
        RadParam pr[] = {
            RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
            RAD_INT("group", in_grp), RAD_F64("limit", limit),
            RAD_INT("round", rc), RAD_STR("dtype", "i8a8h"), RAD_INT("chain", 0),
        };
        RadTensor scr_ts[] = {
            mk_t(da.ptr, RAD_I8, {M, K}), mk_t(das.ptr, RAD_F32, {M, nkb}),
            mk_t(dw.ptr, RAD_I8, {N, K}), mk_t(dws.ptr, RAD_BF16, {N, nkb}),
            mk_t(dq0.ptr, RAD_I8, {M, N}), mk_t(ds0.ptr, RAD_F32, {M, ngb}),
            mk_t(dy0.ptr, RAD_BF16, {M, N}),
        };
        RadArgs scr_a{ scr_ts, 7, pr, 8, nullptr, 0, inst };
        const int64_t scr_bytes = k->scratch(&scr_a);
        if (N == 5632 && out_grp == 128) check(scr_bytes == 0, "flash n5632 out_g128 zero scratch");
        DevBuf<uint8_t> dscr((size_t)(scr_bytes > 0 ? scr_bytes : 16));
        for (int ch : {0, 1}) {
            pr[7] = RAD_INT("chain", ch);
            RadTensor ts[] = {
                mk_t(da.ptr, RAD_I8, {M, K}), mk_t(das.ptr, RAD_F32, {M, nkb}),
                mk_t(dw.ptr, RAD_I8, {N, K}), mk_t(dws.ptr, RAD_BF16, {N, nkb}),
                mk_t(ch ? dq1.ptr : dq0.ptr, RAD_I8, {M, N}),
                mk_t(ch ? ds1.ptr : ds0.ptr, RAD_F32, {M, ngb}),
                mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {M, N}),
            };
            RadArgs a{ ts, 7, pr, 8, scr_bytes > 0 ? (void*)dscr.ptr : nullptr, scr_bytes, inst };
            check(k->launch(&a, nullptr) == RAD_OK, "flash relu2 launch");
        }
        HIPCHECK(hipDeviceSynchronize());
        auto gq0 = dq0.to_host(), gq1 = dq1.to_host();
        auto gs0 = ds0.to_host(), gs1 = ds1.to_host();
        auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
        const bool ch_eq = (gq0 == gq1 && gs0 == gs1 && gy0 == gy1);
        float max_yrel = 0.0f, max_srel = 0.0f;
        int max_qd = 0;
        const int m_chk[2] = { 0, M - 1 };
        const int n_mchk = (M > 1) ? 2 : 1;
        for (int mi = 0; mi < n_mchk; ++mi) {
            const int m = m_chk[mi];
            for (int gi : {0, ngb - 1}) {
                std::vector<float> h((size_t)out_grp);
                for (int j = 0; j < out_grp; ++j) {
                    const int r = gi * out_grp + j;
                    double acc = 0.0;
                    for (int g = 0; g < nkb; ++g) {
                        int32_t isum = 0;
                        for (int kk = 0; kk < in_grp; ++kk)
                            isum += (int32_t)hw[(size_t)r * K + g * in_grp + kk] *
                                    (int32_t)ha[(size_t)m * K + g * in_grp + kk];
                        acc += (double)isum * (double)ws_eff[(size_t)r * nkb + g] * (double)has[(size_t)m * nkb + g];
                    }
                    const float yref = relu2c_ref(bf2f(f2bf((float)acc)), rc);
                    const float ygot = bf2f(gy0[(size_t)m * N + r]);
                    max_yrel = std::max(max_yrel, std::fabs(ygot - yref) / std::max(1.0f, std::fabs(yref)));
                    h[j] = yref;
                }
                for (int b = 0; b < out_grp; b += 128) fwht128(h.data() + b);
                float mx = 0.0f;
                for (float v : h) mx = std::max(mx, std::fabs(v));
                const float sc_ref = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
                max_srel = std::max(max_srel, std::fabs(gs0[(size_t)m * ngb + gi] - sc_ref) / std::max(1e-6f, sc_ref));
                for (int j = 0; j < out_grp; ++j) {
                    const int qr = std::clamp((int)std::lrintf(h[j] / sc_ref), -127, 127);
                    max_qd = std::max(max_qd, std::abs((int)gq0[(size_t)m * N + gi * out_grp + j] - qr));
                }
            }
        }
        k->fini(inst);
        check(ch_eq && max_yrel < 2e-2f && max_srel < 2e-2f && max_qd <= 3, "flash relu2 K=5632 parity");
        std::printf("  ok %-38s (M=%d,ig=%3d,og=%3d,scr=%lld) y=%.2e qd=%d ch_eq=%d\n",
                    cs.name, M, in_grp, out_grp, (long long)scr_bytes, max_yrel, max_qd, (int)ch_eq);
    }
}

/* F8. Live TP4 (world=4) and TP8 (world=8) _host twin collective GPU verification. */
void test_flash422b_nrank_host_twins(int n_k, const RadKernelInfo* (*ka)(int)) {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
        std::printf("  skip flash_nrank_host_twins (ndev=%d)\n", ndev);
        return;
    }

    auto rel_rmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double)a[i] - (double)b[i];
            num += d * d;
            den += (double)b[i] * (double)b[i];
        }
        return (den > 0.0) ? (float)std::sqrt(num / den) : (float)std::sqrt(num);
    };
    auto nrank_slice = [](int M, int W, int r, int& r0, int& rn) {
        const int base = M / W, rem = M % W;
        r0 = r * base + (r < rem ? r : rem);
        rn = base + (r < rem ? 1 : 0);
    };
    auto sum_ranks_bf16 = [](const std::vector<std::vector<uint16_t>>& u, int W, size_t idx) -> uint16_t {
        float acc = 0.0f;
        for (int r = 0; r < W; ++r) acc += bf2f(u[r][idx]);
        return f2bf(acc);
    };

    const RadKernelInfo* k_ww     = find_kernel(n_k, ka, "nemo_ar_wres_write_nrank_bf16_host");
    const RadKernelInfo* k_wr256  = find_kernel(n_k, ka, "nemo_ar_wres_write_read_nrank_i8g256_host");
    const RadKernelInfo* k_wr128  = find_kernel(n_k, ka, "nemo_ar_wres_write_read_nrank_i8g128_host");
    const RadKernelInfo* k_wr2    = find_kernel(n_k, ka, "nemo_ar_wres_write_read2_nrank_i8g256_host");
    const RadKernelInfo* k_wro    = find_kernel(n_k, ka, "nemo_ar_wres_write_readout_nrank_rmsnorm_host");
    const RadKernelInfo* k_lat    = find_kernel(n_k, ka, "nemo_ar_moe_gather_rmsnorm_nrank_i8g256_host");
    const RadKernelInfo* k_pk     = find_kernel(n_k, ka, "nemo_ar_wres_write_read_moe_gather_nrank_i8g_host");
    const RadKernelInfo* k_qx     = find_kernel(n_k, ka, "nemo_sdsa_tp_q_exchange_nrank_bf16_host");
    const RadKernelInfo* k_ox     = find_kernel(n_k, ka, "nemo_sdsa_tp_o_exchange_nrank_i8g_host");
    const RadKernelInfo* k_meh    = find_kernel(n_k, ka, "nemo_mtp_ar_enorm_hnorm_nrank_i8g256_host");
    const RadKernelInfo* k_mjn    = find_kernel(n_k, ka, "nemo_mtp_ar_join_norm_nrank_i8g256_host");
    const RadKernelInfo* k_mhd    = find_kernel(n_k, ka, "nemo_mtp_ar_add2_rmsnorm_nrank_quant_i8_host");
    const RadKernelInfo* k_w6_1     = find_kernel(n_k, ka, "nemo_ar_wres_write_read_wht6_nrank_i8g256_host");
    const RadKernelInfo* k_w6_2     = find_kernel(n_k, ka, "nemo_ar_wres_write_read2_wht6_nrank_i8g256_host");
    const RadKernelInfo* k_w6_ro    = find_kernel(n_k, ka, "nemo_ar_wres_write_readout_wht6_nrank_rmsnorm_host");
    const RadKernelInfo* k_w6_1_ov  = find_kernel(n_k, ka, "nemo_ar_wres_write_read_wht6_nrank_i8g256_ov_host");
    const RadKernelInfo* k_w6_2_ov  = find_kernel(n_k, ka, "nemo_ar_wres_write_read2_wht6_nrank_i8g256_ov_host");
    const RadKernelInfo* k_w6_ro_ov = find_kernel(n_k, ka, "nemo_ar_wres_write_readout_wht6_nrank_rmsnorm_ov_host");
    const RadKernelInfo* k_arn4_w0    = find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g128_4rank_n1536_host");
    const RadKernelInfo* k_arn4_w0_ov = find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g128_4rank_n1536_ov_host");
    const RadKernelInfo* k_arn4_w6    = find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_wht6_4rank_n1536_host");
    const RadKernelInfo* k_arn4_w6_ov = find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_wht6_4rank_n1536_ov_host");

    int tp_seq = 88000;
    for (int W : {4, 8}) {
#ifdef _WIN32
        /* Brilliance: ranks sharing a card are a one-GPU loopback, which Windows skips (see main). */
        if (ndev < W) { std::printf("SKIP flash_nrank_host_twins: W=%d on %d GPU(s) (Windows: one rank per card)\n", W, ndev); continue; }
#endif
        std::vector<hipStream_t> st(W, nullptr);
        for (int r = 0; r < W; ++r) {
            HIPCHECK(hipSetDevice(r % ndev));
            HIPCHECK(hipStreamCreateWithFlags(&st[r], hipStreamNonBlocking));
        }
        auto run_init = [&](const RadKernelInfo* kp, RadParam* ip, int np, std::vector<void*>& inst) {
            inst.assign(W, nullptr);
            std::vector<std::thread> th;
            th.reserve(W);
            for (int r = 0; r < W; ++r) {
                th.emplace_back([&, r] {
                    HIPCHECK(hipSetDevice(r % ndev));
                    check(kp->init(ip, np, r, W, &inst[r]) == RAD_OK, "flash nrank init");
                });
            }
            for (auto& t : th) t.join();
        };
        auto run_fini = [&](const RadKernelInfo* kp, std::vector<void*>& inst) {
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                if (inst[r]) kp->fini(inst[r]);
            }
        };
        auto run_sync = [&]() {
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                HIPCHECK(hipStreamSynchronize(st[r]));
            }
        };

        const int n = 5632, n_lat = 1536, ns = 3, top_k = 4;
        const float mf = 0.1f, eps = 1e-5f;

        /* F8a: ar_wres_write_nrank_bf16_host (M=4, n=5632) */
        if (k_ww) {
            const int M = 4;
            std::vector<std::vector<uint16_t>> hu(W), hu2(W);
            for (int r = 0; r < W; ++r) {
                hu[r]  = flash_rbf((size_t)M * n, -0.5f, 0.5f);
                hu2[r] = flash_rbf((size_t)M * n, -0.5f, 0.5f);
            }
            auto hS0 = flash_rbf((size_t)M * ns * n, -0.75f, 0.75f);
            auto hwl = flash_rf32(ns), hrl = flash_rf32(ns);
            std::vector<uint16_t> ref_S = hS0;
            float beta[3], gamma[3];
            for (int s = 0; s < ns; ++s) {
                beta[s]  = bf2f(f2bf(2.0f * sigmoidf_(hwl[s])));
                gamma[s] = bf2f(f2bf(1.0f - mf * sigmoidf_(-hrl[s])));
            }
            for (int m = 0; m < M; ++m)
                for (int c = 0; c < n; ++c) {
                    const size_t idx_u = (size_t)m * n + c;
                    float acc = 0.0f;
                    for (int r = 0; r < W; ++r) acc += bf2f(f2bf(bf2f(hu[r][idx_u]) + bf2f(hu2[r][idx_u])));
                    const float uv = bf2f(f2bf(acc));
                    for (int s = 0; s < ns; ++s) {
                        const size_t si = ((size_t)m * ns + s) * n + c;
                        ref_S[si] = f2bf(bf2f(f2bf(bf2f(hS0[si]) * gamma[s])) + uv * beta[s]);
                    }
                }
            std::vector<void*> inst;
            RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                              RAD_INT("tp_group", tp_seq++) };
            run_init(k_ww, ip, 4, inst);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> du(W), du2(W), dS0(W), dS1(W);
            std::vector<std::unique_ptr<DevBuf<float>>> dwl(W), drl(W);
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                du[r].reset(new DevBuf<uint16_t>(hu[r]));
                du2[r].reset(new DevBuf<uint16_t>(hu2[r]));
                dS0[r].reset(new DevBuf<uint16_t>(hS0));
                dS1[r].reset(new DevBuf<uint16_t>(hS0));
                dwl[r].reset(new DevBuf<float>(hwl));
                drl[r].reset(new DevBuf<float>(hrl));
            }
            for (int ch : {0, 1}) {
                std::vector<std::thread> th;
                for (int r = 0; r < W; ++r) {
                    th.emplace_back([&, r, ch] {
                        HIPCHECK(hipSetDevice(r % ndev));
                        RadTensor ts[] = {
                            mk_t(du[r]->ptr, RAD_BF16, {M, n}), mk_t(du2[r]->ptr, RAD_BF16, {M, n}),
                            mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                            mk_t((ch ? dS1[r] : dS0[r])->ptr, RAD_BF16, {M, ns * n}),
                        };
                        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("streams", ns),
                                          RAD_F64("max_forget", mf), RAD_INT("world_size", W),
                                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                        RadArgs a{ ts, 5, ps, 7, nullptr, 0, inst[r] };
                        check(k_ww->launch(&a, st[r]) == RAD_OK, "flash ar_wres_write launch");
                    });
                }
                for (auto& t : th) t.join();
                run_sync();
            }
            bool rank_eq = true, chain_eq = true, ref_eq = true;
            auto s00 = dS0[0]->to_host(), s01 = dS1[0]->to_host();
            ref_eq = (s00 == ref_S);
            chain_eq = (s00 == s01);
            for (int r = 1; r < W; ++r) {
                auto sr0 = dS0[r]->to_host(), sr1 = dS1[r]->to_host();
                rank_eq = rank_eq && (sr0 == s00);
                chain_eq = chain_eq && (sr0 == sr1);
            }
            run_fini(k_ww, inst);
            check(rank_eq && chain_eq && ref_eq, "flash ar_wres_write_nrank parity");
            std::printf("  ok flash_ar_ww (W=%d,M=4)              ref=%d rank_eq=%d chain_eq=%d\n",
                        W, (int)ref_eq, (int)rank_eq, (int)chain_eq);
        }

        /* F8b: ar_wres_write_read{,2,out}_nrank (M=4, n=5632, g=256/128, reduce_u2=0/1) */
        auto run_wres_junc = [&](const RadKernelInfo* kp, int mode, int grp, int red_u2, const char* label) {
            if (!kp) return;
            const int M = 4;
            std::vector<std::vector<uint16_t>> hu(W), hu2(W);
            for (int r = 0; r < W; ++r) {
                hu[r]  = flash_rbf((size_t)M * n, -0.5f, 0.5f);
                hu2[r] = flash_rbf((size_t)M * n, -0.5f, 0.5f);
            }
            auto hS0 = flash_rbf((size_t)M * ns * n, -0.75f, 0.75f);
            auto hwl = flash_rf32(ns), hrl = flash_rf32(ns);
            auto hr1 = flash_rf32(ns), hr2 = flash_rf32(ns), hro = flash_rf32(ns);
            auto hw1 = flash_rf32(n, 0.5f, 1.5f), hw2 = flash_rf32(n, 0.5f, 1.5f), hwo = flash_rf32(n, 0.5f, 1.5f);
            float beta[3], gamma[3], f1[3], f2[3], fo[3];
            for (int s = 0; s < ns; ++s) {
                beta[s]  = bf2f(f2bf(2.0f * sigmoidf_(hwl[s])));
                gamma[s] = bf2f(f2bf(1.0f - mf * sigmoidf_(-hrl[s])));
                f1[s]    = bf2f(f2bf(sigmoidf_(hr1[s])));
                f2[s]    = bf2f(f2bf(sigmoidf_(hr2[s])));
                fo[s]    = bf2f(f2bf(sigmoidf_(hro[s])));
            }
            std::vector<uint16_t> ref_S = hS0, ref_x1((size_t)M * n), ref_x2((size_t)M * n), ref_y((size_t)M * n);
            std::vector<float> rf1((size_t)M * n), rf2((size_t)M * n);
            for (int m = 0; m < M; ++m) {
                std::vector<float> a1(n), a2(n), ao(n);
                double ss1 = 0.0, ss2 = 0.0, sso = 0.0;
                for (int c = 0; c < n; ++c) {
                    const size_t iu = (size_t)m * n + c;
                    float acc = 0.0f;
                    for (int r = 0; r < W; ++r) {
                        if (red_u2) acc += bf2f(f2bf(bf2f(hu[r][iu]) + bf2f(hu2[r][iu])));
                        else        acc += bf2f(hu[r][iu]);
                    }
                    float uv = bf2f(f2bf(acc));
                    if (!red_u2) uv = bf2f(f2bf(uv + bf2f(hu2[0][iu])));
                    float v1 = 0.0f, v2 = 0.0f, vo = 0.0f;
                    for (int s = 0; s < ns; ++s) {
                        const size_t si = ((size_t)m * ns + s) * n + c;
                        const uint16_t hs = f2bf(bf2f(f2bf(bf2f(hS0[si]) * gamma[s])) + uv * beta[s]);
                        ref_S[si] = hs;
                        const float sv = bf2f(hs);
                        v1 += f1[s] * sv; v2 += f2[s] * sv; vo += fo[s] * sv;
                    }
                    a1[c] = bf2f(f2bf(v1)); a2[c] = bf2f(f2bf(v2)); ao[c] = bf2f(f2bf(vo));
                    ss1 += (double)a1[c] * a1[c]; ss2 += (double)a2[c] * a2[c]; sso += (double)ao[c] * ao[c];
                }
                const float rs1 = 1.0f / std::sqrt((float)(ss1 / n) + eps);
                const float rs2 = 1.0f / std::sqrt((float)(ss2 / n) + eps);
                const float rso = 1.0f / std::sqrt((float)(sso / n) + eps);
                for (int c = 0; c < n; ++c) {
                    ref_x1[(size_t)m * n + c] = f2bf((a1[c] * rs1) * hw1[c]);
                    ref_x2[(size_t)m * n + c] = f2bf((a2[c] * rs2) * hw2[c]);
                    ref_y[(size_t)m * n + c]  = f2bf((ao[c] * rso) * hwo[c]);
                    rf1[(size_t)m * n + c] = bf2f(ref_x1[(size_t)m * n + c]);
                    rf2[(size_t)m * n + c] = bf2f(ref_x2[(size_t)m * n + c]);
                }
            }
            std::vector<int8_t> rq1, rq2; std::vector<float> rs1, rs2;
            ref_had_quant_i8g(rf1, M, n, grp, rq1, rs1);
            ref_had_quant_i8g(rf2, M, n, grp, rq2, rs2);

            std::vector<void*> inst;
            RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                              RAD_INT("tp_group", tp_seq++) };
            run_init(kp, ip, 4, inst);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> du(W), du2(W), dS0(W), dS1(W);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> dx10(W), dx11(W), dx20(W), dx21(W), dy0(W), dy1(W);
            std::vector<std::unique_ptr<DevBuf<int8_t>>> dq10(W), dq11(W), dq20(W), dq21(W);
            std::vector<std::unique_ptr<DevBuf<float>>> ds10(W), ds11(W), ds20(W), ds21(W);
            std::vector<std::unique_ptr<DevBuf<float>>> dwl(W), drl(W), dr1(W), dr2(W), dro(W), dw1(W), dw2(W), dwo(W);
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                du[r].reset(new DevBuf<uint16_t>(hu[r]));
                du2[r].reset(new DevBuf<uint16_t>(red_u2 ? hu2[r] : hu2[0]));
                dS0[r].reset(new DevBuf<uint16_t>(hS0)); dS1[r].reset(new DevBuf<uint16_t>(hS0));
                dwl[r].reset(new DevBuf<float>(hwl)); drl[r].reset(new DevBuf<float>(hrl));
                dr1[r].reset(new DevBuf<float>(hr1)); dr2[r].reset(new DevBuf<float>(hr2)); dro[r].reset(new DevBuf<float>(hro));
                dw1[r].reset(new DevBuf<float>(hw1)); dw2[r].reset(new DevBuf<float>(hw2)); dwo[r].reset(new DevBuf<float>(hwo));
                dx10[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dx11[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                dx20[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dx21[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                dy0[r].reset(new DevBuf<uint16_t>((size_t)M * n));  dy1[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                dq10[r].reset(new DevBuf<int8_t>((size_t)M * n));   dq11[r].reset(new DevBuf<int8_t>((size_t)M * n));
                dq20[r].reset(new DevBuf<int8_t>((size_t)M * n));   dq21[r].reset(new DevBuf<int8_t>((size_t)M * n));
                ds10[r].reset(new DevBuf<float>((size_t)M * (n / grp))); ds11[r].reset(new DevBuf<float>((size_t)M * (n / grp)));
                ds20[r].reset(new DevBuf<float>((size_t)M * (n / grp))); ds21[r].reset(new DevBuf<float>((size_t)M * (n / grp)));
            }
            for (int ch : {0, 1}) {
                std::vector<std::thread> th;
                for (int r = 0; r < W; ++r) {
                    th.emplace_back([&, r, ch] {
                        HIPCHECK(hipSetDevice(r % ndev));
                        uint16_t* Sp = (ch ? dS1[r] : dS0[r])->ptr;
                        if (mode == 0) {
                            RadTensor ts[] = {
                                mk_t(du[r]->ptr, RAD_BF16, {M, n}), mk_t(du2[r]->ptr, RAD_BF16, {M, n}),
                                mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                                mk_t(Sp, RAD_BF16, {M, ns * n}),
                                mk_t(dr1[r]->ptr, RAD_F32, {ns}), mk_t(dw1[r]->ptr, RAD_F32, {n}),
                                mk_t((ch ? dq11[r] : dq10[r])->ptr, RAD_I8, {M, n}),
                                mk_t((ch ? ds11[r] : ds10[r])->ptr, RAD_F32, {M, n / grp}),
                                mk_t((ch ? dx11[r] : dx10[r])->ptr, RAD_BF16, {M, n}),
                            };
                            RadParam ps[] = {
                                RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                RAD_INT("streams", ns), RAD_INT("group", grp),
                                RAD_F64("max_forget", mf), RAD_F64("eps", eps),
                                RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2), RAD_INT("chain", ch),
                            };
                            RadArgs a{ ts, 10, ps, 10, nullptr, 0, inst[r] };
                            check(kp->launch(&a, st[r]) == RAD_OK, "flash ar_wres_r1 launch");
                        } else if (mode == 1) {
                            RadTensor ts[] = {
                                mk_t(du[r]->ptr, RAD_BF16, {M, n}), mk_t(du2[r]->ptr, RAD_BF16, {M, n}),
                                mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                                mk_t(Sp, RAD_BF16, {M, ns * n}),
                                mk_t(dr1[r]->ptr, RAD_F32, {ns}), mk_t(dw1[r]->ptr, RAD_F32, {n}),
                                mk_t(dr2[r]->ptr, RAD_F32, {ns}), mk_t(dw2[r]->ptr, RAD_F32, {n}),
                                mk_t((ch ? dq11[r] : dq10[r])->ptr, RAD_I8, {M, n}),
                                mk_t((ch ? ds11[r] : ds10[r])->ptr, RAD_F32, {M, n / grp}),
                                mk_t((ch ? dx11[r] : dx10[r])->ptr, RAD_BF16, {M, n}),
                                mk_t((ch ? dq21[r] : dq20[r])->ptr, RAD_I8, {M, n}),
                                mk_t((ch ? ds21[r] : ds20[r])->ptr, RAD_F32, {M, n / grp}),
                                mk_t((ch ? dx21[r] : dx20[r])->ptr, RAD_BF16, {M, n}),
                            };
                            RadParam ps[] = {
                                RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                RAD_INT("streams", ns), RAD_INT("group", grp),
                                RAD_F64("max_forget", mf), RAD_F64("eps", eps),
                                RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2), RAD_INT("chain", ch),
                            };
                            RadArgs a{ ts, 15, ps, 10, nullptr, 0, inst[r] };
                            check(kp->launch(&a, st[r]) == RAD_OK, "flash ar_wres_r2 launch");
                        } else {
                            RadTensor ts[] = {
                                mk_t(du[r]->ptr, RAD_BF16, {M, n}), mk_t(du2[r]->ptr, RAD_BF16, {M, n}),
                                mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                                mk_t(Sp, RAD_BF16, {M, ns * n}),
                                mk_t(dro[r]->ptr, RAD_F32, {ns}), mk_t(dwo[r]->ptr, RAD_F32, {n}),
                                mk_t((ch ? dy1[r] : dy0[r])->ptr, RAD_BF16, {M, n}),
                            };
                            RadParam ps[] = {
                                RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                RAD_INT("streams", ns), RAD_F64("max_forget", mf),
                                RAD_F64("eps", eps), RAD_STR("dtype", "bf16"),
                                RAD_INT("reduce_u2", red_u2), RAD_INT("chain", ch),
                            };
                            RadArgs a{ ts, 8, ps, 9, nullptr, 0, inst[r] };
                            check(kp->launch(&a, st[r]) == RAD_OK, "flash ar_wres_ro launch");
                        }
                    });
                }
                for (auto& t : th) t.join();
                run_sync();
            }
            bool chain_eq = true, rank_eq = true, s_eq = true;
            int md = 0; float ms = 0.0f;
            auto s00 = dS0[0]->to_host(), s01 = dS1[0]->to_host();
            s_eq = (s00 == ref_S);
            chain_eq = (s00 == s01);
            for (int r = 1; r < W; ++r) {
                auto sr0 = dS0[r]->to_host(), sr1 = dS1[r]->to_host();
                rank_eq = rank_eq && (sr0 == s00);
                chain_eq = chain_eq && (sr0 == sr1);
            }
            if (mode == 0 || mode == 1) {
                auto q10 = dq10[0]->to_host(), q11 = dq11[0]->to_host();
                auto c10 = ds10[0]->to_host(), c11 = ds11[0]->to_host();
                auto x10 = dx10[0]->to_host(), x11 = dx11[0]->to_host();
                chain_eq = chain_eq && (q10 == q11 && c10 == c11 && x10 == x11);
                for (int r = 1; r < W; ++r)
                    rank_eq = rank_eq && (dq10[r]->to_host() == q10 && ds10[r]->to_host() == c10 && dx10[r]->to_host() == x10);
                flash_check_q8(q10, c10, rq1, rs1, md, ms);
                if (mode == 1) {
                    auto q20 = dq20[0]->to_host(), q21 = dq21[0]->to_host();
                    auto c20 = ds20[0]->to_host(), c21 = ds21[0]->to_host();
                    auto x20 = dx20[0]->to_host(), x21 = dx21[0]->to_host();
                    chain_eq = chain_eq && (q20 == q21 && c20 == c21 && x20 == x21);
                    for (int r = 1; r < W; ++r)
                        rank_eq = rank_eq && (dq20[r]->to_host() == q20 && ds20[r]->to_host() == c20 && dx20[r]->to_host() == x20);
                    int md2 = 0; float ms2 = 0.0f;
                    flash_check_q8(q20, c20, rq2, rs2, md2, ms2);
                    md = std::max(md, md2); ms = std::max(ms, ms2);
                }
            } else {
                auto y0 = dy0[0]->to_host(), y1 = dy1[0]->to_host();
                chain_eq = chain_eq && (y0 == y1);
                for (int r = 1; r < W; ++r) rank_eq = rank_eq && (dy0[r]->to_host() == y0);
                for (size_t i = 0; i < ref_y.size(); ++i)
                    md = std::max(md, std::abs(flash_bf_ord(y0[i]) - flash_bf_ord(ref_y[i])));
            }
            run_fini(kp, inst);
            check(s_eq && rank_eq && chain_eq && md <= 1 && ms < 1e-3f, "flash ar_wres_junc parity");
            std::printf("  ok %-26s (W=%d,u2=%d) s=%d md=%d rank_eq=%d chain_eq=%d\n",
                        label, W, red_u2, (int)s_eq, md, (int)rank_eq, (int)chain_eq);
        };
        run_wres_junc(k_wr256, 0, 256, 0, "flash_ar_wres_r1_g256");
        run_wres_junc(k_wr256, 0, 256, 1, "flash_ar_wres_r1_g256");
        run_wres_junc(k_wr128, 0, 128, 0, "flash_ar_wres_r1_g128");
        run_wres_junc(k_wr128, 0, 128, 1, "flash_ar_wres_r1_g128");
        run_wres_junc(k_wr2,   1, 256, 1, "flash_ar_wres_r2_g256");
        run_wres_junc(k_wro,   2, 256, 0, "flash_ar_wres_readout");

        /* F8c: ar_moe_gather_rmsnorm_nrank_i8g256_host (M=4, n=1536, top_k=4) */
        if (k_lat) {
            const int M = 4, grp = 256, total = M * top_k;
            std::vector<std::vector<uint16_t>> hedn(W);
            for (int r = 0; r < W; ++r) hedn[r] = flash_rbf((size_t)total * n_lat, -0.5f, 0.5f);
            auto hew = flash_rf32(total, 0.1f, 0.8f), hwln = flash_rf32(n_lat, 0.5f, 1.5f);
            std::vector<int32_t> hsor(total), inv_slot(total, -1);
            for (int i = 0; i < total; ++i) { hsor[i] = (i * 5 + 3) % total; inv_slot[hsor[i]] = i; }
            std::vector<float> rfl((size_t)M * n_lat);
            for (int m = 0; m < M; ++m) {
                std::vector<float> rdl(n_lat); double ssl = 0.0;
                for (int c = 0; c < n_lat; ++c) {
                    float acc = 0.0f;
                    for (int r = 0; r < W; ++r) {
                        float ar = 0.0f;
                        for (int k = 0; k < top_k; ++k) {
                            const int sl = inv_slot[m * top_k + k];
                            ar = std::fma(bf2f(hedn[r][(size_t)sl * n_lat + c]), hew[m * top_k + k], ar);
                        }
                        acc += bf2f(f2bf(ar));
                    }
                    rdl[c] = bf2f(f2bf(acc));
                    ssl += (double)rdl[c] * rdl[c];
                }
                const float rsl = 1.0f / std::sqrt((float)(ssl / n_lat) + eps);
                for (int c = 0; c < n_lat; ++c) rfl[(size_t)m * n_lat + c] = bf2f(f2bf((rdl[c] * rsl) * hwln[c]));
            }
            std::vector<int8_t> rq; std::vector<float> rs;
            ref_had_quant_i8g(rfl, M, n_lat, grp, rq, rs);
            std::vector<void*> inst;
            RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n_lat),
                              RAD_INT("tp_group", tp_seq++) };
            run_init(k_lat, ip, 4, inst);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> dedn(W);
            std::vector<std::unique_ptr<DevBuf<float>>> dew(W), dwln(W), ds0(W), ds1(W);
            std::vector<std::unique_ptr<DevBuf<int32_t>>> dsor(W);
            std::vector<std::unique_ptr<DevBuf<int8_t>>> dq0(W), dq1(W);
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                dedn[r].reset(new DevBuf<uint16_t>(hedn[r]));
                dew[r].reset(new DevBuf<float>(hew)); dwln[r].reset(new DevBuf<float>(hwln));
                dsor[r].reset(new DevBuf<int32_t>(hsor));
                dq0[r].reset(new DevBuf<int8_t>((size_t)M * n_lat)); dq1[r].reset(new DevBuf<int8_t>((size_t)M * n_lat));
                ds0[r].reset(new DevBuf<float>((size_t)M * (n_lat / grp))); ds1[r].reset(new DevBuf<float>((size_t)M * (n_lat / grp)));
            }
            for (int ch : {0, 1}) {
                std::vector<std::thread> th;
                for (int r = 0; r < W; ++r) {
                    th.emplace_back([&, r, ch] {
                        HIPCHECK(hipSetDevice(r % ndev));
                        RadTensor ts[] = {
                            mk_t(dedn[r]->ptr, RAD_BF16, {total, n_lat}),
                            mk_t(dew[r]->ptr, RAD_F32, {M, top_k}),
                            mk_t(dsor[r]->ptr, RAD_I32, {total}),
                            mk_t(dwln[r]->ptr, RAD_F32, {n_lat}),
                            mk_t((ch ? dq1[r] : dq0[r])->ptr, RAD_I8, {M, n_lat}),
                            mk_t((ch ? ds1[r] : ds0[r])->ptr, RAD_F32, {M, n_lat / grp}),
                            mk_none(),
                        };
                        RadParam ps[] = {
                            RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n_lat),
                            RAD_INT("top_k", top_k), RAD_INT("group", grp),
                            RAD_F64("eps", eps), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
                        };
                        RadArgs a{ ts, 7, ps, 8, nullptr, 0, inst[r] };
                        check(k_lat->launch(&a, st[r]) == RAD_OK, "flash ar_moe_gather launch");
                    });
                }
                for (auto& t : th) t.join();
                run_sync();
            }
            auto q0 = dq0[0]->to_host(), q1 = dq1[0]->to_host();
            auto c0 = ds0[0]->to_host(), c1 = ds1[0]->to_host();
            bool chain_eq = (q0 == q1 && c0 == c1), rank_eq = true;
            for (int r = 1; r < W; ++r) {
                rank_eq = rank_eq && (dq0[r]->to_host() == q0 && ds0[r]->to_host() == c0);
                chain_eq = chain_eq && (dq0[r]->to_host() == dq1[r]->to_host());
            }
            int md = 0; float ms = 0.0f;
            flash_check_q8(q0, c0, rq, rs, md, ms);
            run_fini(k_lat, inst);
            check(rank_eq && chain_eq && md <= 1 && ms < 1e-3f, "flash ar_moe_gather parity");
            std::printf("  ok flash_ar_moe_gather (W=%d,n=1536)    md=%d rank_eq=%d chain_eq=%d\n",
                        W, md, (int)rank_eq, (int)chain_eq);
        }

        /* F8d: ar_wres_write_read_moe_gather_nrank_i8g_host (M=4, n=5632, n_lat=1536, top_k=4) */
        if (k_pk) {
            const int M = 4, grp = 256, lgrp = 128, total = M * top_k;
            const float leps = 1e-6f;
            std::vector<std::vector<uint16_t>> hu(W), hedn(W);
            for (int r = 0; r < W; ++r) {
                hu[r]   = flash_rbf((size_t)M * n, -0.5f, 0.5f);
                hedn[r] = flash_rbf((size_t)total * n_lat, -0.5f, 0.5f);
            }
            auto hS0 = flash_rbf((size_t)M * ns * n, -0.75f, 0.75f);
            auto hwl = flash_rf32(ns), hrl = flash_rf32(ns), hr1 = flash_rf32(ns);
            auto hw1 = flash_rf32(n, 0.5f, 1.5f), hwln = flash_rf32(n_lat, 0.5f, 1.5f);
            auto hew = flash_rf32(total, 0.1f, 0.8f);
            std::vector<int32_t> hsor(total), inv_slot(total, -1);
            for (int i = 0; i < total; ++i) { hsor[i] = (i * 5 + 3) % total; inv_slot[hsor[i]] = i; }
            float beta[3], gamma[3], f1[3];
            for (int s = 0; s < ns; ++s) {
                beta[s]  = bf2f(f2bf(2.0f * sigmoidf_(hwl[s])));
                gamma[s] = bf2f(f2bf(1.0f - mf * sigmoidf_(-hrl[s])));
                f1[s]    = bf2f(f2bf(sigmoidf_(hr1[s])));
            }
            std::vector<uint16_t> ref_S = hS0, ref_x1((size_t)M * n);
            std::vector<float> rf1((size_t)M * n), rfl((size_t)M * n_lat);
            for (int m = 0; m < M; ++m) {
                std::vector<float> rd1(n); double ss1 = 0.0;
                for (int c = 0; c < n; ++c) {
                    const float uv = bf2f(sum_ranks_bf16(hu, W, (size_t)m * n + c));
                    float acc = 0.0f;
                    for (int s = 0; s < ns; ++s) {
                        const size_t si = ((size_t)m * ns + s) * n + c;
                        const uint16_t hs = f2bf(bf2f(f2bf(bf2f(hS0[si]) * gamma[s])) + uv * beta[s]);
                        ref_S[si] = hs;
                        acc += f1[s] * bf2f(hs);
                    }
                    rd1[c] = bf2f(f2bf(acc)); ss1 += (double)rd1[c] * rd1[c];
                }
                const float rs1 = 1.0f / std::sqrt((float)(ss1 / n) + eps);
                for (int c = 0; c < n; ++c) {
                    ref_x1[(size_t)m * n + c] = f2bf((rd1[c] * rs1) * hw1[c]);
                    rf1[(size_t)m * n + c] = bf2f(ref_x1[(size_t)m * n + c]);
                }
                std::vector<float> rdl(n_lat); double ssl = 0.0;
                for (int c = 0; c < n_lat; ++c) {
                    float acc = 0.0f;
                    for (int r = 0; r < W; ++r) {
                        float ar = 0.0f;
                        for (int k = 0; k < top_k; ++k) {
                            const int sl = inv_slot[m * top_k + k];
                            ar = std::fma(bf2f(hedn[r][(size_t)sl * n_lat + c]), hew[m * top_k + k], ar);
                        }
                        acc += bf2f(f2bf(ar));
                    }
                    rdl[c] = bf2f(f2bf(acc)); ssl += (double)rdl[c] * rdl[c];
                }
                const float rsl = 1.0f / std::sqrt((float)(ssl / n_lat) + leps);
                for (int c = 0; c < n_lat; ++c) rfl[(size_t)m * n_lat + c] = bf2f(f2bf((rdl[c] * rsl) * hwln[c]));
            }
            std::vector<int8_t> rq1, rql; std::vector<float> rs1, rsl;
            ref_had_quant_i8g(rf1, M, n, grp, rq1, rs1);
            ref_had_quant_i8g(rfl, M, n_lat, lgrp, rql, rsl);

            std::vector<void*> inst;
            RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                              RAD_INT("n_lat", n_lat), RAD_INT("tp_group", tp_seq++) };
            run_init(k_pk, ip, 5, inst);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> du(W), dS0(W), dS1(W), dx0(W), dx1(W), dedn(W);
            std::vector<std::unique_ptr<DevBuf<float>>> dwl(W), drl(W), dr1(W), dw1(W), dew(W), dwln(W);
            std::vector<std::unique_ptr<DevBuf<float>>> dc0(W), dc1(W), dls0(W), dls1(W);
            std::vector<std::unique_ptr<DevBuf<int32_t>>> dsor(W);
            std::vector<std::unique_ptr<DevBuf<int8_t>>> dq0(W), dq1(W), dlq0(W), dlq1(W);
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                du[r].reset(new DevBuf<uint16_t>(hu[r]));
                dS0[r].reset(new DevBuf<uint16_t>(hS0)); dS1[r].reset(new DevBuf<uint16_t>(hS0));
                dx0[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dx1[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                dedn[r].reset(new DevBuf<uint16_t>(hedn[r]));
                dwl[r].reset(new DevBuf<float>(hwl)); drl[r].reset(new DevBuf<float>(hrl));
                dr1[r].reset(new DevBuf<float>(hr1)); dw1[r].reset(new DevBuf<float>(hw1));
                dew[r].reset(new DevBuf<float>(hew)); dwln[r].reset(new DevBuf<float>(hwln));
                dsor[r].reset(new DevBuf<int32_t>(hsor));
                dq0[r].reset(new DevBuf<int8_t>((size_t)M * n)); dq1[r].reset(new DevBuf<int8_t>((size_t)M * n));
                dc0[r].reset(new DevBuf<float>((size_t)M * (n / grp))); dc1[r].reset(new DevBuf<float>((size_t)M * (n / grp)));
                dlq0[r].reset(new DevBuf<int8_t>((size_t)M * n_lat)); dlq1[r].reset(new DevBuf<int8_t>((size_t)M * n_lat));
                dls0[r].reset(new DevBuf<float>((size_t)M * (n_lat / lgrp))); dls1[r].reset(new DevBuf<float>((size_t)M * (n_lat / lgrp)));
            }
            for (int ch : {0, 1}) {
                std::vector<std::thread> th;
                for (int r = 0; r < W; ++r) {
                    th.emplace_back([&, r, ch] {
                        HIPCHECK(hipSetDevice(r % ndev));
                        RadTensor ts[] = {
                            mk_t(du[r]->ptr, RAD_BF16, {M, n}),
                            mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                            mk_t((ch ? dS1[r] : dS0[r])->ptr, RAD_BF16, {M, ns * n}),
                            mk_t(dr1[r]->ptr, RAD_F32, {ns}), mk_t(dw1[r]->ptr, RAD_F32, {n}),
                            mk_t((ch ? dq1[r] : dq0[r])->ptr, RAD_I8, {M, n}),
                            mk_t((ch ? dc1[r] : dc0[r])->ptr, RAD_F32, {M, n / grp}),
                            mk_t((ch ? dx1[r] : dx0[r])->ptr, RAD_BF16, {M, n}),
                            mk_t(dedn[r]->ptr, RAD_BF16, {total, n_lat}),
                            mk_t(dew[r]->ptr, RAD_F32, {M, top_k}), mk_t(dsor[r]->ptr, RAD_I32, {total}),
                            mk_t(dwln[r]->ptr, RAD_F32, {n_lat}),
                            mk_t((ch ? dlq1[r] : dlq0[r])->ptr, RAD_I8, {M, n_lat}),
                            mk_t((ch ? dls1[r] : dls0[r])->ptr, RAD_F32, {M, n_lat / lgrp}),
                        };
                        RadParam ps[] = {
                            RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                            RAD_INT("n_lat", n_lat), RAD_INT("top_k", top_k), RAD_INT("streams", ns),
                            RAD_INT("group", grp), RAD_INT("lat_group", lgrp),
                            RAD_F64("max_forget", mf), RAD_F64("eps", eps), RAD_F64("lat_eps", leps),
                            RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
                        };
                        RadArgs a{ ts, 15, ps, 13, nullptr, 0, inst[r] };
                        check(k_pk->launch(&a, st[r]) == RAD_OK, "flash pack7168 launch");
                    });
                }
                for (auto& t : th) t.join();
                run_sync();
            }
            auto s00 = dS0[0]->to_host(), x00 = dx0[0]->to_host();
            auto q00 = dq0[0]->to_host(), lq00 = dlq0[0]->to_host();
            auto c00 = dc0[0]->to_host(), ls00 = dls0[0]->to_host();
            bool s_eq = (s00 == ref_S);
            int x1_ulp = 0;
            for (size_t i = 0; i < ref_x1.size(); ++i)
                x1_ulp = std::max(x1_ulp, std::abs(flash_bf_ord(x00[i]) - flash_bf_ord(ref_x1[i])));
            s_eq = s_eq && (x1_ulp <= 1);
            bool chain_eq = (s00 == dS1[0]->to_host() && q00 == dq1[0]->to_host() && lq00 == dlq1[0]->to_host());
            bool rank_eq = true;
            for (int r = 1; r < W; ++r) {
                rank_eq = rank_eq && (dS0[r]->to_host() == s00 && dq0[r]->to_host() == q00 && dlq0[r]->to_host() == lq00);
                chain_eq = chain_eq && (dq0[r]->to_host() == dq1[r]->to_host() && dlq0[r]->to_host() == dlq1[r]->to_host());
            }
            int md1 = 0, mdl = 0; float ms1 = 0.0f, msl = 0.0f;
            flash_check_q8(q00, c00, rq1, rs1, md1, ms1);
            flash_check_q8(lq00, ls00, rql, rsl, mdl, msl);
            run_fini(k_pk, inst);
            check(s_eq && rank_eq && chain_eq && md1 <= 1 && mdl <= 1 && ms1 < 1e-3f && msl < 1e-3f,
                  "flash pack7168 parity");
            std::printf("  ok flash_ar_pack7168 (W=%d)             s=%d md1=%d mdl=%d rank_eq=%d chain_eq=%d\n",
                        W, (int)s_eq, md1, mdl, (int)rank_eq, (int)chain_eq);
        }

        /* F8e: sdsa_tp_q_exchange & o_exchange_i8g (M=5 non-divisible and M=8, local_q=1024) */
        if (k_qx && k_ox) {
            for (int M : {5, 8}) {
                const int lq = 1024, grp = 128, ng = lq / grp;
                std::vector<int> r0v(W), rnv(W);
                for (int r = 0; r < W; ++r) nrank_slice(M, W, r, r0v[r], rnv[r]);
                std::vector<void*> iq, io;
                RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("local_q", lq),
                                  RAD_INT("tp_group", tp_seq++) };
                run_init(k_qx, ip, 4, iq);
                run_init(k_ox, ip, 4, io);

                std::vector<std::vector<uint16_t>> hqin(W);
                std::vector<std::vector<int8_t>> hoq(W);
                std::vector<std::vector<float>> hos(W);
                std::vector<std::unique_ptr<DevBuf<uint16_t>>> dqin(W), dqsh(W);
                std::vector<std::unique_ptr<DevBuf<int8_t>>> doq(W), daq(W);
                std::vector<std::unique_ptr<DevBuf<float>>> dos(W), das(W);
                for (int r = 0; r < W; ++r) {
                    hqin[r] = flash_rbf((size_t)M * lq, -1.0f, 1.0f);
                    hoq[r].resize((size_t)rnv[r] * W * lq);
                    hos[r].resize((size_t)rnv[r] * W * ng);
                    for (size_t i = 0; i < hoq[r].size(); ++i) hoq[r][i] = (int8_t)((int)((i * (r + 3)) % 251) - 125);
                    for (size_t i = 0; i < hos[r].size(); ++i) hos[r][i] = 0.01f * (float)(r + 1) * (float)(i + 1);
                    HIPCHECK(hipSetDevice(r % ndev));
                    dqin[r].reset(new DevBuf<uint16_t>(hqin[r]));
                    dqsh[r].reset(new DevBuf<uint16_t>((size_t)rnv[r] * W * lq));
                    doq[r].reset(new DevBuf<int8_t>(hoq[r]));
                    dos[r].reset(new DevBuf<float>(hos[r]));
                    daq[r].reset(new DevBuf<int8_t>((size_t)M * lq));
                    das[r].reset(new DevBuf<float>((size_t)M * ng));
                }
                bool q_ok = true, o_ok = true;
                for (int ch : {0, 1}) {
                    std::vector<std::thread> th;
                    for (int r = 0; r < W; ++r) {
                        th.emplace_back([&, r, ch] {
                            HIPCHECK(hipSetDevice(r % ndev));
                            RadTensor tq[] = {
                                mk_t(dqin[r]->ptr, RAD_BF16, {M, lq}),
                                mk_t(dqsh[r]->ptr, RAD_BF16, {rnv[r], W * lq}),
                            };
                            RadParam pq[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("local_q", lq),
                                              RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                            RadArgs aq{ tq, 2, pq, 5, nullptr, 0, iq[r] };
                            check(k_qx->launch(&aq, st[r]) == RAD_OK, "flash sdsa_qex launch");

                            RadTensor to[] = {
                                mk_t(doq[r]->ptr, RAD_I8, {rnv[r], W * lq}),
                                mk_t(dos[r]->ptr, RAD_F32, {rnv[r], W * ng}),
                                mk_t(daq[r]->ptr, RAD_I8, {M, lq}),
                                mk_t(das[r]->ptr, RAD_F32, {M, ng}),
                            };
                            RadParam po[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("local_q", lq),
                                              RAD_INT("group", grp), RAD_INT("chain", ch) };
                            RadArgs ao{ to, 4, po, 5, nullptr, 0, io[r] };
                            check(k_ox->launch(&ao, st[r]) == RAD_OK, "flash sdsa_oex launch");
                        });
                    }
                    for (auto& t : th) t.join();
                    run_sync();
                    for (int r = 0; r < W; ++r) {
                        auto gq = dqsh[r]->to_host();
                        for (int lr = 0; lr < rnv[r]; ++lr)
                            for (int src = 0; src < W; ++src)
                                for (int c = 0; c < lq; ++c)
                                    q_ok = q_ok && (gq[(size_t)lr * W * lq + src * lq + c] ==
                                                    hqin[src][(size_t)(r0v[r] + lr) * lq + c]);
                        auto gaq = daq[r]->to_host();
                        auto gas = das[r]->to_host();
                        for (int owner = 0; owner < W; ++owner)
                            for (int lr = 0; lr < rnv[owner]; ++lr) {
                                const int m = r0v[owner] + lr;
                                for (int c = 0; c < lq; ++c)
                                    o_ok = o_ok && (gaq[(size_t)m * lq + c] ==
                                                    hoq[owner][(size_t)lr * W * lq + r * lq + c]);
                                for (int g = 0; g < ng; ++g)
                                    o_ok = o_ok && (gas[(size_t)m * ng + g] ==
                                                    hos[owner][(size_t)lr * W * ng + r * ng + g]);
                            }
                    }
                }
                run_fini(k_qx, iq);
                run_fini(k_ox, io);
                check(q_ok && o_ok, "flash sdsa_tp q/o exchange bit-exact");
                std::printf("  ok flash_sdsa_q_o_ex (W=%d,M=%d)         q_eq=%d o_eq=%d\n",
                            W, M, (int)q_ok, (int)o_ok);
            }
        }

        /* F8f: mtp_ar_enorm_hnorm, mtp_ar_join_norm, mtp_ar_add2_rmsnorm_quant_i8 (M=2, n=5632) */
        if (k_meh) {
            const int M = 2, grp = 256;
            std::vector<std::vector<uint16_t>> hemb(W);
            for (int r = 0; r < W; ++r) hemb[r] = flash_rbf((size_t)M * n, -0.5f, 0.5f);
            auto hhid = flash_rbf((size_t)M * n, -1.0f, 1.0f);
            auto hen = flash_rf32(n, 0.5f, 1.5f), hhn = flash_rf32(n, 0.5f, 1.5f);
            std::vector<uint16_t> hsum((size_t)M * n);
            for (size_t i = 0; i < hsum.size(); ++i) hsum[i] = sum_ranks_bf16(hemb, W, i);
            std::vector<float> rcat((size_t)M * 2 * n);
            for (int m = 0; m < M; ++m) {
                std::vector<float> a, b;
                flash_rms_row(hsum, m, n, hen, eps, a);
                flash_rms_row(hhid, m, n, hhn, eps, b);
                for (int c = 0; c < n; ++c) { rcat[(size_t)m * 2 * n + c] = a[c]; rcat[(size_t)m * 2 * n + n + c] = b[c]; }
            }
            std::vector<int8_t> rq; std::vector<float> rs;
            ref_had_quant_i8g(rcat, M, 2 * n, grp, rq, rs);
            std::vector<void*> inst;
            RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                              RAD_INT("tp_group", tp_seq++) };
            run_init(k_meh, ip, 4, inst);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> demb(W), dhid(W);
            std::vector<std::unique_ptr<DevBuf<float>>> den(W), dhn(W), ds0(W), ds1(W);
            std::vector<std::unique_ptr<DevBuf<int8_t>>> dq0(W), dq1(W);
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                demb[r].reset(new DevBuf<uint16_t>(hemb[r])); dhid[r].reset(new DevBuf<uint16_t>(hhid));
                den[r].reset(new DevBuf<float>(hen)); dhn[r].reset(new DevBuf<float>(hhn));
                dq0[r].reset(new DevBuf<int8_t>((size_t)M * 2 * n)); dq1[r].reset(new DevBuf<int8_t>((size_t)M * 2 * n));
                ds0[r].reset(new DevBuf<float>((size_t)M * (2 * n / grp))); ds1[r].reset(new DevBuf<float>((size_t)M * (2 * n / grp)));
            }
            for (int ch : {0, 1}) {
                std::vector<std::thread> th;
                for (int r = 0; r < W; ++r) {
                    th.emplace_back([&, r, ch] {
                        HIPCHECK(hipSetDevice(r % ndev));
                        RadTensor ts[] = {
                            mk_t(demb[r]->ptr, RAD_BF16, {M, n}), mk_t(dhid[r]->ptr, RAD_BF16, {M, n}),
                            mk_t(den[r]->ptr, RAD_F32, {n}), mk_t(dhn[r]->ptr, RAD_F32, {n}),
                            mk_t((ch ? dq1[r] : dq0[r])->ptr, RAD_I8, {M, 2 * n}),
                            mk_t((ch ? ds1[r] : ds0[r])->ptr, RAD_F32, {M, (2 * n) / grp}),
                        };
                        RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                          RAD_INT("group", grp), RAD_F64("eps", eps),
                                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                        RadArgs a{ ts, 6, ps, 7, nullptr, 0, inst[r] };
                        check(k_meh->launch(&a, st[r]) == RAD_OK, "flash mtp_ar_eh launch");
                    });
                }
                for (auto& t : th) t.join();
                run_sync();
            }
            auto q0 = dq0[0]->to_host();
            auto c0 = ds0[0]->to_host();
            bool chain_eq = (q0 == dq1[0]->to_host() && c0 == ds1[0]->to_host()), rank_eq = true;
            for (int r = 1; r < W; ++r) {
                rank_eq = rank_eq && (dq0[r]->to_host() == q0 && ds0[r]->to_host() == c0);
                chain_eq = chain_eq && (dq0[r]->to_host() == dq1[r]->to_host());
            }
            int md = 0; float ms = 0.0f;
            flash_check_q8(q0, c0, rq, rs, md, ms);
            run_fini(k_meh, inst);
            check(rank_eq && chain_eq && md <= 1 && ms < 1e-3f, "flash mtp_ar_eh parity");
            std::printf("  ok flash_mtp_ar_eh (W=%d,M=2)           md=%d rank_eq=%d chain_eq=%d\n",
                        W, md, (int)rank_eq, (int)chain_eq);
        }

        if (k_mjn) {
            const int T = 4, M = 2, grp = 256;
            std::vector<int32_t> hids = { 1, 3 };
            std::vector<std::vector<uint16_t>> hbr(W);
            for (int r = 0; r < W; ++r) hbr[r] = flash_rbf((size_t)T * n, -0.5f, 0.5f);
            auto hx0 = flash_rbf((size_t)T * n, -1.0f, 1.0f);
            auto hfn = flash_rf32(n, 0.5f, 1.5f);
            std::vector<uint16_t> rr1((size_t)M * n);
            std::vector<float> rf((size_t)M * n);
            for (int m = 0; m < M; ++m) {
                const int s = hids[m];
                for (int c = 0; c < n; ++c) {
                    const uint16_t bsum = sum_ranks_bf16(hbr, W, (size_t)s * n + c);
                    rr1[(size_t)m * n + c] = f2bf(bf2f(hx0[(size_t)s * n + c]) + bf2f(bsum));
                }
                std::vector<float> a;
                flash_rms_row(rr1, m, n, hfn, eps, a);
                for (int c = 0; c < n; ++c) rf[(size_t)m * n + c] = a[c];
            }
            std::vector<int8_t> rq; std::vector<float> rs;
            ref_had_quant_i8g(rf, M, n, grp, rq, rs);
            std::vector<void*> inst;
            RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                              RAD_INT("tp_group", tp_seq++) };
            run_init(k_mjn, ip, 4, inst);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> dx0(W), dbr(W), dr10(W), dr11(W), dfx0(W), dfx1(W);
            std::vector<std::unique_ptr<DevBuf<int32_t>>> dids(W);
            std::vector<std::unique_ptr<DevBuf<float>>> dfn(W), ds0(W), ds1(W);
            std::vector<std::unique_ptr<DevBuf<int8_t>>> dq0(W), dq1(W);
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                dx0[r].reset(new DevBuf<uint16_t>(hx0)); dbr[r].reset(new DevBuf<uint16_t>(hbr[r]));
                dids[r].reset(new DevBuf<int32_t>(hids)); dfn[r].reset(new DevBuf<float>(hfn));
                dr10[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dr11[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                dfx0[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dfx1[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                dq0[r].reset(new DevBuf<int8_t>((size_t)M * n)); dq1[r].reset(new DevBuf<int8_t>((size_t)M * n));
                ds0[r].reset(new DevBuf<float>((size_t)M * (n / grp))); ds1[r].reset(new DevBuf<float>((size_t)M * (n / grp)));
            }
            for (int ch : {0, 1}) {
                std::vector<std::thread> th;
                for (int r = 0; r < W; ++r) {
                    th.emplace_back([&, r, ch] {
                        HIPCHECK(hipSetDevice(r % ndev));
                        RadTensor ts[] = {
                            mk_t(dx0[r]->ptr, RAD_BF16, {T, n}), mk_t(dbr[r]->ptr, RAD_BF16, {T, n}),
                            mk_t(dids[r]->ptr, RAD_I32, {M}), mk_t(dfn[r]->ptr, RAD_F32, {n}),
                            mk_t((ch ? dr11[r] : dr10[r])->ptr, RAD_BF16, {M, n}),
                            mk_t((ch ? dq1[r] : dq0[r])->ptr, RAD_I8, {M, n}),
                            mk_t((ch ? ds1[r] : ds0[r])->ptr, RAD_F32, {M, n / grp}),
                            mk_t((ch ? dfx1[r] : dfx0[r])->ptr, RAD_BF16, {M, n}),
                        };
                        RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                          RAD_INT("group", grp), RAD_F64("eps", eps),
                                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                        RadArgs a{ ts, 8, ps, 7, nullptr, 0, inst[r] };
                        check(k_mjn->launch(&a, st[r]) == RAD_OK, "flash mtp_ar_join launch");
                    });
                }
                for (auto& t : th) t.join();
                run_sync();
            }
            auto r10 = dr10[0]->to_host();
            auto q0 = dq0[0]->to_host();
            auto c0 = ds0[0]->to_host();
            bool r1_eq = (r10 == rr1);
            bool chain_eq = (r10 == dr11[0]->to_host() && q0 == dq1[0]->to_host() && c0 == ds1[0]->to_host());
            bool rank_eq = true;
            for (int r = 1; r < W; ++r) {
                rank_eq = rank_eq && (dr10[r]->to_host() == r10 && dq0[r]->to_host() == q0 && ds0[r]->to_host() == c0);
                chain_eq = chain_eq && (dq0[r]->to_host() == dq1[r]->to_host());
            }
            int md = 0; float ms = 0.0f;
            flash_check_q8(q0, c0, rq, rs, md, ms);
            run_fini(k_mjn, inst);
            check(r1_eq && rank_eq && chain_eq && md <= 1 && ms < 1e-3f, "flash mtp_ar_join parity");
            std::printf("  ok flash_mtp_ar_join (W=%d,M=2)         r1=%d md=%d rank_eq=%d chain_eq=%d\n",
                        W, (int)r1_eq, md, (int)rank_eq, (int)chain_eq);
        }

        if (k_mhd) {
            const int M = 2, grp = 128, spad = 16;
            for (int red_u2 : {0, 1}) {
                std::vector<std::vector<uint16_t>> hsout(W), hrout(W);
                for (int r = 0; r < W; ++r) {
                    hsout[r] = flash_rbf((size_t)M * n, -0.5f, 0.5f);
                    hrout[r] = flash_rbf((size_t)M * n, -0.5f, 0.5f);
                }
                auto hr1 = flash_rbf((size_t)M * n, -0.5f, 0.5f);
                auto hnorm = flash_rf32(n, 0.5f, 1.5f);
                std::vector<uint16_t> rhid((size_t)M * n);
                std::vector<int8_t> rdq((size_t)M * n);
                std::vector<float> rds(M), rdsum((size_t)(n / grp) * spad, 0.0f);
                for (int m = 0; m < M; ++m) {
                    std::vector<float> xv(n); double ss = 0.0;
                    for (int c = 0; c < n; ++c) {
                        const size_t i = (size_t)m * n + c;
                        float acc = 0.0f;
                        for (int r = 0; r < W; ++r)
                            acc += red_u2 ? bf2f(f2bf(bf2f(hsout[r][i]) + bf2f(hrout[r][i]))) : bf2f(hsout[r][i]);
                        float br = bf2f(f2bf(acc));
                        if (!red_u2) br = bf2f(f2bf(bf2f(hrout[0][i]) + br));
                        xv[c] = bf2f(f2bf(bf2f(hr1[i]) + br));
                        ss += (double)xv[c] * xv[c];
                    }
                    const float rs = 1.0f / std::sqrt((float)(ss / n) + eps);
                    float mx = 0.0f;
                    for (int c = 0; c < n; ++c) {
                        const uint16_t hb = f2bf((xv[c] * rs) * hnorm[c]);
                        rhid[(size_t)m * n + c] = hb;
                        mx = std::max(mx, std::fabs(bf2f(hb)));
                    }
                    const float sc = std::fmax(mx, 1e-8f) * (1.0f / 127.0f);
                    rds[m] = sc;
                    for (int g = 0; g < n / grp; ++g) {
                        int32_t s8 = 0;
                        for (int j = 0; j < grp; ++j) {
                            const int c = g * grp + j;
                            const int q = std::clamp((int)std::lrintf(bf2f(rhid[(size_t)m * n + c]) / sc), -127, 127);
                            const int step_c = (c & ~12) | ((c & 4) << 1) | ((c & 8) >> 1);
                            rdq[(size_t)m * n + step_c] = (int8_t)q;
                            s8 += q;
                        }
                        rdsum[(size_t)g * spad + m] = (float)s8;
                    }
                }
                std::vector<void*> inst;
                RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                  RAD_INT("tp_group", tp_seq++) };
                run_init(k_mhd, ip, 4, inst);
                std::vector<std::unique_ptr<DevBuf<uint16_t>>> dsout(W), drout(W), dr1(W), dhid0(W), dhid1(W);
                std::vector<std::unique_ptr<DevBuf<float>>> dnorm(W), dds0(W), dds1(W), ddsum0(W), ddsum1(W);
                std::vector<std::unique_ptr<DevBuf<int8_t>>> ddq0(W), ddq1(W);
                for (int r = 0; r < W; ++r) {
                    HIPCHECK(hipSetDevice(r % ndev));
                    dsout[r].reset(new DevBuf<uint16_t>(hsout[r]));
                    drout[r].reset(new DevBuf<uint16_t>(red_u2 ? hrout[r] : hrout[0]));
                    dr1[r].reset(new DevBuf<uint16_t>(hr1)); dnorm[r].reset(new DevBuf<float>(hnorm));
                    dhid0[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dhid1[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                    ddq0[r].reset(new DevBuf<int8_t>((size_t)M * n)); ddq1[r].reset(new DevBuf<int8_t>((size_t)M * n));
                    dds0[r].reset(new DevBuf<float>(M)); dds1[r].reset(new DevBuf<float>(M));
                    ddsum0[r].reset(new DevBuf<float>((size_t)(n / grp) * spad));
                    ddsum1[r].reset(new DevBuf<float>((size_t)(n / grp) * spad));
                }
                for (int ch : {0, 1}) {
                    std::vector<std::thread> th;
                    for (int r = 0; r < W; ++r) {
                        th.emplace_back([&, r, ch] {
                            HIPCHECK(hipSetDevice(r % ndev));
                            RadTensor ts[] = {
                                mk_t(dsout[r]->ptr, RAD_BF16, {M, n}), mk_t(drout[r]->ptr, RAD_BF16, {M, n}),
                                mk_t(dr1[r]->ptr, RAD_BF16, {M, n}), mk_t(dnorm[r]->ptr, RAD_F32, {n}),
                                mk_t((ch ? dhid1[r] : dhid0[r])->ptr, RAD_BF16, {M, n}),
                                mk_t((ch ? ddq1[r] : ddq0[r])->ptr, RAD_I8, {M, n}),
                                mk_t((ch ? dds1[r] : dds0[r])->ptr, RAD_F32, {M, 1}),
                                mk_t((ch ? ddsum1[r] : ddsum0[r])->ptr, RAD_F32, {n / grp, spad}),
                            };
                            RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                              RAD_INT("group", grp), RAD_F64("eps", eps),
                                              RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2),
                                              RAD_INT("chain", ch) };
                            RadArgs a{ ts, 8, ps, 8, nullptr, 0, inst[r] };
                            check(k_mhd->launch(&a, st[r]) == RAD_OK, "flash mtp_ar_add2 launch");
                        });
                    }
                    for (auto& t : th) t.join();
                    run_sync();
                }
                auto h0 = dhid0[0]->to_host();
                auto q0 = ddq0[0]->to_host();
                auto s0 = dds0[0]->to_host();
                auto sm0 = ddsum0[0]->to_host();
                bool chain_eq = (h0 == dhid1[0]->to_host() && q0 == ddq1[0]->to_host() && s0 == dds1[0]->to_host() && sm0 == ddsum1[0]->to_host());
                bool rank_eq = true;
                for (int r = 1; r < W; ++r) {
                    rank_eq = rank_eq && (dhid0[r]->to_host() == h0 && ddq0[r]->to_host() == q0 && ddsum0[r]->to_host() == sm0);
                    chain_eq = chain_eq && (ddq0[r]->to_host() == ddq1[r]->to_host());
                }
                int md_q = 0, md_h = 0; float ms_r = 0.0f, md_sum = 0.0f;
                for (size_t i = 0; i < rhid.size(); ++i) md_h = std::max(md_h, std::abs(flash_bf_ord(h0[i]) - flash_bf_ord(rhid[i])));
                flash_check_q8(q0, s0, rdq, rds, md_q, ms_r);
                for (int g = 0; g < n / grp; ++g)
                    for (int m = 0; m < M; ++m)
                        md_sum = std::max(md_sum, std::fabs(sm0[(size_t)g * spad + m] - rdsum[(size_t)g * spad + m]));
                run_fini(k_mhd, inst);
                check(rank_eq && chain_eq && md_h <= 1 && md_q <= 1 && ms_r < 1e-2f && md_sum <= (float)grp,
                      "flash mtp_ar_add2 parity");
                std::printf("  ok flash_mtp_ar_add2 (W=%d,u2=%d)       hd=%d qd=%d dsm=%.0f rank_eq=%d chain_eq=%d\n",
                            W, red_u2, md_h, md_q, md_sum, (int)rank_eq, (int)chain_eq);
            }
        }

        /* F8g: WHT6 prefill nrank collectives (M=7, 16, 65, 1024; 11-wave, ring order, piecing, chain). */
        if (k_w6_1 && k_w6_2 && k_w6_ro) {
            const int ranks_per_gpu = (W + ndev - 1) / ndev;
            auto run_w6 = [&](const RadKernelInfo* kp, int M, int mode, int red_u2, int ov, const char* label) {
                const int first_np = (((M + W - 1) / W) + 1) / 2;
                const int nb_cap = ov ? 8 : 64;
                const int nb = std::min(nb_cap, std::max(1, first_np));
                if (ndev < 4 && (ranks_per_gpu * nb * 11 > 512 || ranks_per_gpu * nb > 24)) {
                    std::printf("  skip %-26s (W=%d,ndev=%d,nb=%d,waves/gpu=%d)\n",
                                label, W, ndev, nb, ranks_per_gpu * nb * 11);
                    return;
                }
                const int grp = 256;
                std::vector<std::vector<uint16_t>> hu(W), hu2(W);
                for (int r = 0; r < W; ++r) {
                    hu[r]  = flash_rbf((size_t)M * n, -0.5f, 0.5f);
                    hu2[r] = flash_rbf((size_t)M * n, -0.5f, 0.5f);
                }
                auto hS0 = flash_rbf((size_t)M * ns * n, -0.75f, 0.75f);
                auto hwl = flash_rf32(ns), hrl = flash_rf32(ns);
                auto hr1 = flash_rf32(ns), hr2 = flash_rf32(ns), hro = flash_rf32(ns);
                auto hw1 = flash_rf32(n, 0.5f, 1.5f), hw2 = flash_rf32(n, 0.5f, 1.5f), hwo = flash_rf32(n, 0.5f, 1.5f);
                float beta[3], gamma[3], f1[3], f2[3], fo[3];
                for (int s = 0; s < ns; ++s) {
                    beta[s]  = bf2f(f2bf(2.0f * sigmoidf_(hwl[s])));
                    gamma[s] = bf2f(f2bf(1.0f - mf * sigmoidf_(-hrl[s])));
                    f1[s] = bf2f(f2bf(sigmoidf_(hr1[s]))); f2[s] = bf2f(f2bf(sigmoidf_(hr2[s]))); fo[s] = bf2f(f2bf(sigmoidf_(hro[s])));
                }
                std::vector<float> ref_S((size_t)M * ns * n), rx1((size_t)M * n), rx2((size_t)M * n), ry((size_t)M * n);
                for (int m = 0; m < M; ++m) {
                    double ss1 = 0.0, ss2 = 0.0, sso = 0.0;
                    for (int c = 0; c < n; ++c) {
                        const size_t iu = (size_t)m * n + c;
                        float acc = 0.0f;
                        for (int r = 0; r < W; ++r)
                            acc += red_u2 ? (bf2f(hu[r][iu]) + bf2f(hu2[r][iu])) : bf2f(hu[r][iu]);
                        if (!red_u2) acc += bf2f(hu2[0][iu]);
                        const float uv = bf2f(f2bf(acc));
                        float a1 = 0.0f, a2 = 0.0f, ao = 0.0f;
                        for (int s = 0; s < ns; ++s) {
                            const size_t si = ((size_t)m * ns + s) * n + c;
                            const float sv = bf2f(f2bf(bf2f(f2bf(bf2f(hS0[si]) * gamma[s])) + uv * beta[s]));
                            ref_S[si] = sv;
                            a1 += f1[s] * sv; a2 += f2[s] * sv; ao += fo[s] * sv;
                        }
                        rx1[iu] = bf2f(f2bf(a1)); rx2[iu] = bf2f(f2bf(a2)); ry[iu] = bf2f(f2bf(ao));
                        ss1 += (double)rx1[iu] * rx1[iu]; ss2 += (double)rx2[iu] * rx2[iu]; sso += (double)ry[iu] * ry[iu];
                    }
                    const float r1 = 1.0f / std::sqrt((float)(ss1 / n) + eps);
                    const float r2 = 1.0f / std::sqrt((float)(ss2 / n) + eps);
                    const float ro = 1.0f / std::sqrt((float)(sso / n) + eps);
                    for (int c = 0; c < n; ++c) {
                        const size_t iu = (size_t)m * n + c;
                        rx1[iu] = bf2f(f2bf(rx1[iu] * r1 * hw1[c]));
                        rx2[iu] = bf2f(f2bf(rx2[iu] * r2 * hw2[c]));
                        ry[iu]  = bf2f(f2bf(ry[iu] * ro * hwo[c]));
                    }
                }

                std::vector<void*> inst;
                RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                  RAD_INT("tp_group", tp_seq++) };
                run_init(kp, ip, 4, inst);
                std::vector<std::unique_ptr<DevBuf<uint16_t>>> du(W), du2(W), dS(W), dS1(W), dx1(W), dx1_c(W), dx2(W), dx2_c(W), dy(W), dy_c(W);
                std::vector<std::unique_ptr<DevBuf<int8_t>>> dq1(W), dq1_c(W), dq2(W), dq2_c(W);
                std::vector<std::unique_ptr<DevBuf<float>>> ds1(W), ds1_c(W), ds2(W), ds2_c(W), dwl(W), drl(W), dr1(W), dr2(W), dro(W), dw1(W), dw2(W), dwo(W);
                const bool test_ch = (ov == 0);
                for (int r = 0; r < W; ++r) {
                    HIPCHECK(hipSetDevice(r % ndev));
                    du[r].reset(new DevBuf<uint16_t>(hu[r]));
                    du2[r].reset(new DevBuf<uint16_t>(red_u2 ? hu2[r] : hu2[0]));
                    dS[r].reset(new DevBuf<uint16_t>(hS0));
                    if (test_ch) dS1[r].reset(new DevBuf<uint16_t>(hS0));
                    dwl[r].reset(new DevBuf<float>(hwl)); drl[r].reset(new DevBuf<float>(hrl));
                    dr1[r].reset(new DevBuf<float>(hr1)); dr2[r].reset(new DevBuf<float>(hr2)); dro[r].reset(new DevBuf<float>(hro));
                    dw1[r].reset(new DevBuf<float>(hw1)); dw2[r].reset(new DevBuf<float>(hw2)); dwo[r].reset(new DevBuf<float>(hwo));
                    dx1[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dx2[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                    dy[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                    dq1[r].reset(new DevBuf<int8_t>((size_t)M * n)); dq2[r].reset(new DevBuf<int8_t>((size_t)M * n));
                    ds1[r].reset(new DevBuf<float>((size_t)M * (n / grp))); ds2[r].reset(new DevBuf<float>((size_t)M * (n / grp)));
                    if (test_ch) {
                        dx1_c[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dx2_c[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                        dy_c[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                        dq1_c[r].reset(new DevBuf<int8_t>((size_t)M * n)); dq2_c[r].reset(new DevBuf<int8_t>((size_t)M * n));
                        ds1_c[r].reset(new DevBuf<float>((size_t)M * (n / grp))); ds2_c[r].reset(new DevBuf<float>((size_t)M * (n / grp)));
                    }
                }
                const int n_ch = test_ch ? 2 : 1;
                for (int ch = 0; ch < n_ch; ++ch) {
                    std::vector<std::thread> th;
                    for (int r = 0; r < W; ++r) {
                        th.emplace_back([&, r, ch] {
                            HIPCHECK(hipSetDevice(r % ndev));
                            auto* s_p  = ch ? dS1[r].get()   : dS[r].get();
                            auto* x1_p = ch ? dx1_c[r].get() : dx1[r].get();
                            auto* q1_p = ch ? dq1_c[r].get() : dq1[r].get();
                            auto* c1_p = ch ? ds1_c[r].get() : ds1[r].get();
                            auto* x2_p = ch ? dx2_c[r].get() : dx2[r].get();
                            auto* q2_p = ch ? dq2_c[r].get() : dq2[r].get();
                            auto* c2_p = ch ? ds2_c[r].get() : ds2[r].get();
                            auto* y_p  = ch ? dy_c[r].get()  : dy[r].get();
                            if (mode == 0) {
                                RadTensor ts[] = {
                                    mk_t(du[r]->ptr, RAD_BF16, {M, n}), mk_t(du2[r]->ptr, RAD_BF16, {M, n}),
                                    mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                                    mk_t(s_p->ptr, RAD_BF16, {M, ns * n}),
                                    mk_t(dr1[r]->ptr, RAD_F32, {ns}), mk_t(dw1[r]->ptr, RAD_F32, {n}),
                                    mk_t(q1_p->ptr, RAD_I8, {M, n}), mk_t(c1_p->ptr, RAD_F32, {M, n / grp}),
                                    mk_t(x1_p->ptr, RAD_BF16, {M, n}),
                                };
                                RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                                  RAD_INT("streams", ns), RAD_INT("group", grp),
                                                  RAD_F64("max_forget", mf), RAD_F64("eps", eps),
                                                  RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2),
                                                  RAD_INT("overlap", ov), RAD_INT("chain", ch) };
                                RadArgs a{ ts, 10, ps, 11, nullptr, 0, inst[r] };
                                check(kp->launch(&a, st[r]) == RAD_OK, "flash wht6 r1 launch");
                            } else if (mode == 1) {
                                RadTensor ts[] = {
                                    mk_t(du[r]->ptr, RAD_BF16, {M, n}), mk_t(du2[r]->ptr, RAD_BF16, {M, n}),
                                    mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                                    mk_t(s_p->ptr, RAD_BF16, {M, ns * n}),
                                    mk_t(dr1[r]->ptr, RAD_F32, {ns}), mk_t(dw1[r]->ptr, RAD_F32, {n}),
                                    mk_t(dr2[r]->ptr, RAD_F32, {ns}), mk_t(dw2[r]->ptr, RAD_F32, {n}),
                                    mk_t(q1_p->ptr, RAD_I8, {M, n}), mk_t(c1_p->ptr, RAD_F32, {M, n / grp}),
                                    mk_t(x1_p->ptr, RAD_BF16, {M, n}),
                                    mk_t(q2_p->ptr, RAD_I8, {M, n}), mk_t(c2_p->ptr, RAD_F32, {M, n / grp}),
                                    mk_t(x2_p->ptr, RAD_BF16, {M, n}),
                                };
                                RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                                  RAD_INT("streams", ns), RAD_INT("group", grp),
                                                  RAD_F64("max_forget", mf), RAD_F64("eps", eps),
                                                  RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2),
                                                  RAD_INT("overlap", ov), RAD_INT("chain", ch) };
                                RadArgs a{ ts, 15, ps, 11, nullptr, 0, inst[r] };
                                check(kp->launch(&a, st[r]) == RAD_OK, "flash wht6 r2 launch");
                            } else {
                                RadTensor ts[] = {
                                    mk_t(du[r]->ptr, RAD_BF16, {M, n}), mk_t(du2[r]->ptr, RAD_BF16, {M, n}),
                                    mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                                    mk_t(s_p->ptr, RAD_BF16, {M, ns * n}),
                                    mk_t(dro[r]->ptr, RAD_F32, {ns}), mk_t(dwo[r]->ptr, RAD_F32, {n}),
                                    mk_t(y_p->ptr, RAD_BF16, {M, n}),
                                };
                                RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                                  RAD_INT("streams", ns), RAD_F64("max_forget", mf),
                                                  RAD_F64("eps", eps), RAD_STR("dtype", "bf16"),
                                                  RAD_INT("reduce_u2", red_u2), RAD_INT("overlap", ov),
                                                  RAD_INT("chain", ch) };
                                RadArgs a{ ts, 8, ps, 10, nullptr, 0, inst[r] };
                                check(kp->launch(&a, st[r]) == RAD_OK, "flash wht6 ro launch");
                            }
                        });
                    }
                    for (auto& t : th) t.join();
                    run_sync();
                }
                auto s0 = dS[0]->to_host();
                bool rank_eq = true;
                bool ch_eq = !test_ch || (dS1[0]->to_host() == s0);
                for (int r = 1; r < W; ++r) rank_eq = rank_eq && (dS[r]->to_host() == s0);
                std::vector<float> gfS(s0.size());
                for (size_t i = 0; i < s0.size(); ++i) gfS[i] = bf2f(s0[i]);
                const float s_err = rel_rmse(gfS, ref_S);
                float out_err = 0.0f;
                int md_q = 0;
                if (mode == 0 || mode == 1) {
                    auto x10 = dx1[0]->to_host();
                    auto q10 = dq1[0]->to_host();
                    auto c10 = ds1[0]->to_host();
                    if (test_ch) ch_eq = ch_eq && (dx1_c[0]->to_host() == x10 && dq1_c[0]->to_host() == q10 && ds1_c[0]->to_host() == c10);
                    for (int r = 1; r < W; ++r)
                        rank_eq = rank_eq && (dx1[r]->to_host() == x10 && dq1[r]->to_host() == q10 && ds1[r]->to_host() == c10);
                    std::vector<float> gx(x10.size());
                    for (size_t i = 0; i < x10.size(); ++i) gx[i] = bf2f(x10[i]);
                    out_err = std::max(out_err, rel_rmse(gx, rx1));
                    std::vector<int8_t> rq; std::vector<float> rs;
                    ref_had_quant_i8g(gx, M, n, grp, rq, rs);
                    float ms = 0.0f;
                    flash_check_q8(q10, c10, rq, rs, md_q, ms);
                    check(ms < 1e-5f, "flash wht6 p1 scale match");
                }
                if (mode == 1) {
                    auto x20 = dx2[0]->to_host();
                    auto q20 = dq2[0]->to_host();
                    auto c20 = ds2[0]->to_host();
                    if (test_ch) ch_eq = ch_eq && (dx2_c[0]->to_host() == x20 && dq2_c[0]->to_host() == q20 && ds2_c[0]->to_host() == c20);
                    for (int r = 1; r < W; ++r)
                        rank_eq = rank_eq && (dx2[r]->to_host() == x20 && dq2[r]->to_host() == q20 && ds2[r]->to_host() == c20);
                    std::vector<float> gx(x20.size());
                    for (size_t i = 0; i < x20.size(); ++i) gx[i] = bf2f(x20[i]);
                    out_err = std::max(out_err, rel_rmse(gx, rx2));
                    std::vector<int8_t> rq; std::vector<float> rs;
                    ref_had_quant_i8g(gx, M, n, grp, rq, rs);
                    int md2 = 0; float ms2 = 0.0f;
                    flash_check_q8(q20, c20, rq, rs, md2, ms2);
                    md_q = std::max(md_q, md2);
                    check(ms2 < 1e-5f, "flash wht6 p2 scale match");
                }
                if (mode == 2) {
                    auto y0 = dy[0]->to_host();
                    if (test_ch) ch_eq = ch_eq && (dy_c[0]->to_host() == y0);
                    for (int r = 1; r < W; ++r) rank_eq = rank_eq && (dy[r]->to_host() == y0);
                    std::vector<float> gy(y0.size());
                    for (size_t i = 0; i < y0.size(); ++i) gy[i] = bf2f(y0[i]);
                    out_err = rel_rmse(gy, ry);
                }
                run_fini(kp, inst);
                check(rank_eq && ch_eq && s_err < 0.05f && out_err < 0.05f && md_q <= 1, "flash wht6 nrank parity & chain");
                std::printf("  ok %-26s (W=%d,M=%4d,ov=%d,nb=%d) s=%.2e o=%.2e qd=%d rk=%d ch=%d\n",
                            label, W, M, ov, nb, s_err, out_err, md_q, (int)rank_eq, (int)ch_eq);
            };
            for (int w6_m : { 7, 16, 65 }) {
                run_w6(k_w6_1,  w6_m, 0, 0, 0, "flash_ar_wht6_r1");
                run_w6(k_w6_2,  w6_m, 1, 1, 0, "flash_ar_wht6_r2");
                run_w6(k_w6_ro, w6_m, 2, 1, 0, "flash_ar_wht6_readout");
            }
            /* Pipelined 2-piece (TP4) / 4-piece (TP8) split check at M=1024 (ov=0). */
            run_w6(k_w6_1,  1024, 0, 0, 0, "flash_ar_wht6_r1_pipe");
            run_w6(k_w6_ro, 1024, 2, 1, 0, "flash_ar_wht6_ro_pipe");
            if (k_w6_1_ov && k_w6_2_ov && k_w6_ro_ov) {
                run_w6(k_w6_1_ov,  16, 0, 0, 1, "flash_ar_wht6_r1_ov");
                run_w6(k_w6_1_ov,  65, 0, 0, 1, "flash_ar_wht6_r1_ov");
                run_w6(k_w6_2_ov,  65, 1, 1, 1, "flash_ar_wht6_r2_ov");
                run_w6(k_w6_ro_ov, 65, 2, 1, 1, "flash_ar_wht6_ro_ov");
            }
        }

        /* F8h: TP4 fused ar_rmsnorm_had_quant_i8g (n=1536, g=128/256, wire=0/6, overlap=0/1, chain=0/1). */
        if (W == 4 && k_arn4_w0 && k_arn4_w0_ov && k_arn4_w6 && k_arn4_w6_ov) {
            struct ArLatCase {
                const RadKernelInfo* kp;
                int wire, ov, grp, M;
                const char* label;
            };
            const ArLatCase lcases[] = {
                { k_arn4_w0,    0, 0, 128,  4, "flash_ar_rmshq_w0_g128" },
                { k_arn4_w0,    0, 0, 256,  4, "flash_ar_rmshq_w0_g256" },
                { k_arn4_w0_ov, 0, 1, 128, 16, "flash_ar_rmshq_w0_ov"   },
                { k_arn4_w6,    6, 0, 128,  4, "flash_ar_rmshq_w6_g128" },
                { k_arn4_w6,    6, 0, 256,  4, "flash_ar_rmshq_w6_g256" },
                { k_arn4_w6_ov, 6, 1, 128, 16, "flash_ar_rmshq_w6_ov"   },
            };
            const float wadd = 0.25f;
            for (const ArLatCase& lc : lcases) {
                const int M = lc.M, grp = lc.grp;
                std::vector<std::vector<uint16_t>> hx(W);
                for (int r = 0; r < W; ++r) hx[r] = flash_rbf((size_t)M * n_lat, -0.5f, 0.5f);
                auto hres = flash_rbf((size_t)M * n_lat, -0.6f, 0.6f);
                auto hw   = flash_rf32(n_lat, 0.5f, 1.5f);

                std::vector<float> ref_x((size_t)M * n_lat), ref_res((size_t)M * n_lat), ref_ob((size_t)M * n_lat);
                for (int m = 0; m < M; ++m) {
                    double ss = 0.0;
                    for (int c = 0; c < n_lat; ++c) {
                        const size_t idx = (size_t)m * n_lat + c;
                        const uint16_t xs = sum_ranks_bf16(hx, W, idx);
                        ref_x[idx] = bf2f(xs);
                        const uint16_t rs_u = f2bf(bf2f(hres[idx]) + ref_x[idx]);
                        ref_res[idx] = bf2f(rs_u);
                        ss += (double)ref_res[idx] * ref_res[idx];
                    }
                    const float inv = 1.0f / std::sqrt((float)(ss / n_lat) + eps);
                    for (int c = 0; c < n_lat; ++c) {
                        const size_t idx = (size_t)m * n_lat + c;
                        ref_ob[idx] = bf2f(f2bf((ref_res[idx] * inv) * (hw[c] + wadd)));
                    }
                }

                std::vector<void*> inst;
                RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n_lat),
                                  RAD_INT("wire", lc.wire), RAD_INT("tp_group", tp_seq++) };
                run_init(lc.kp, ip, 5, inst);

                std::vector<std::unique_ptr<DevBuf<uint16_t>>> dx0(W), dx1(W), drs0(W), drs1(W), dob0(W), dob1(W);
                std::vector<std::unique_ptr<DevBuf<int8_t>>> dq0(W), dq1(W);
                std::vector<std::unique_ptr<DevBuf<float>>> dw(W), ds0(W), ds1(W);
                for (int r = 0; r < W; ++r) {
                    HIPCHECK(hipSetDevice(r % ndev));
                    dx0[r].reset(new DevBuf<uint16_t>(hx[r]));
                    dx1[r].reset(new DevBuf<uint16_t>(hx[r]));
                    drs0[r].reset(new DevBuf<uint16_t>(hres));
                    drs1[r].reset(new DevBuf<uint16_t>(hres));
                    dob0[r].reset(new DevBuf<uint16_t>((size_t)M * n_lat));
                    dob1[r].reset(new DevBuf<uint16_t>((size_t)M * n_lat));
                    dw[r].reset(new DevBuf<float>(hw));
                    dq0[r].reset(new DevBuf<int8_t>((size_t)M * n_lat));
                    dq1[r].reset(new DevBuf<int8_t>((size_t)M * n_lat));
                    ds0[r].reset(new DevBuf<float>((size_t)M * (n_lat / grp)));
                    ds1[r].reset(new DevBuf<float>((size_t)M * (n_lat / grp)));
                }
                for (int ch : {0, 1}) {
                    std::vector<std::thread> th;
                    for (int r = 0; r < W; ++r) {
                        th.emplace_back([&, r, ch] {
                            HIPCHECK(hipSetDevice(r % ndev));
                            RadTensor ts[] = {
                                mk_t(ch ? dx1[r]->ptr  : dx0[r]->ptr,  RAD_BF16, {M, n_lat}),
                                mk_t(ch ? drs1[r]->ptr : drs0[r]->ptr, RAD_BF16, {M, n_lat}),
                                mk_t(dw[r]->ptr,                       RAD_F32,  {n_lat}),
                                mk_t(ch ? dq1[r]->ptr  : dq0[r]->ptr,  RAD_I8,   {M, n_lat}),
                                mk_t(ch ? ds1[r]->ptr  : ds0[r]->ptr,  RAD_F32,  {M, n_lat / grp}),
                                mk_t(ch ? dob1[r]->ptr : dob0[r]->ptr, RAD_BF16, {M, n_lat}),
                            };
                            RadParam ps[] = {
                                RAD_INT("M", M), RAD_INT("n", n_lat), RAD_F64("eps", eps),
                                RAD_INT("group", grp), RAD_INT("world_size", W),
                                RAD_STR("dtype", "bf16"), RAD_F64("wadd", wadd),
                                RAD_INT("wire", lc.wire), RAD_INT("overlap", lc.ov),
                                RAD_INT("chain", ch),
                            };
                            RadArgs a{ ts, 6, ps, 10, nullptr, 0, inst[r] };
                            check(lc.kp->launch(&a, st[r]) == RAD_OK, "flash ar_rmshq launch");
                        });
                    }
                    for (auto& t : th) t.join();
                    run_sync();
                }

                auto x0 = dx0[0]->to_host(),  x1 = dx1[0]->to_host();
                auto r0 = drs0[0]->to_host(), r1 = drs1[0]->to_host();
                auto o0 = dob0[0]->to_host(), o1 = dob1[0]->to_host();
                auto q0 = dq0[0]->to_host(),  q1 = dq1[0]->to_host();
                auto s0 = ds0[0]->to_host(),  s1 = ds1[0]->to_host();
                bool ch_eq = (x0 == x1 && r0 == r1 && o0 == o1 && q0 == q1 && s0 == s1);
                bool rank_eq = true;
                for (int r = 1; r < W; ++r) {
                    rank_eq = rank_eq &&
                        (dx0[r]->to_host() == x0 && drs0[r]->to_host() == r0 &&
                         dob0[r]->to_host() == o0 && dq0[r]->to_host() == q0 &&
                         ds0[r]->to_host() == s0);
                }
                std::vector<float> gx(x0.size()), gr(r0.size()), go(o0.size());
                for (size_t i = 0; i < x0.size(); ++i) {
                    gx[i] = bf2f(x0[i]);
                    gr[i] = bf2f(r0[i]);
                    go[i] = bf2f(o0[i]);
                }
                const float x_err = rel_rmse(gx, ref_x);
                const float r_err = rel_rmse(gr, ref_res);
                const float o_err = rel_rmse(go, ref_ob);
                std::vector<int8_t> rq;
                std::vector<float> rs;
                ref_had_quant_i8g(go, M, n_lat, grp, rq, rs);
                int md_q = 0;
                float ms = 0.0f;
                flash_check_q8(q0, s0, rq, rs, md_q, ms);
                run_fini(lc.kp, inst);

                const float tol = (lc.wire == 6) ? 0.05f : 1e-3f;
                check(ch_eq && rank_eq && x_err < tol && r_err < tol && o_err < tol &&
                      md_q <= 1 && ms < 1e-5f, "flash ar_rmshq parity & chain");
                std::printf("  ok %-26s (W=%d,w=%d,ov=%d,M=%2d) x=%.2e o=%.2e qd=%d rk=%d ch=%d\n",
                            lc.label, W, lc.wire, lc.ov, M, x_err, o_err, md_q, (int)rank_eq, (int)ch_eq);
            }
        }

        for (int r = 0; r < W; ++r) {
            HIPCHECK(hipSetDevice(r % ndev));
            HIPCHECK(hipStreamDestroy(st[r]));
        }
    }
    HIPCHECK(hipSetDevice(0));
}

/* F9. Flash-422B MQA H=32 sparse prefill parity (rows 64/65/128, oq_g 0/128/256, len0 != len1)
 * plus env-gated RADIANCE_NEMO_BENCH_MQA32=1 microbench. */
void test_flash422b_mqa_sparse_h32(const RadKernelInfo* k_h32, const RadKernelInfo* k_h32_stock) {
    check(k_h32 && k_h32_stock, "flash mqa_attn_sparse h32 rows present");
    if (!k_h32 || !k_h32_stock) return;
    auto fp8_to_f = [](uint8_t c) -> float {
        const float sign = (c & 0x80u) ? -1.0f : 1.0f;
        const int e = (c >> 3) & 0xf, m = c & 0x7;
        if (e == 0) return sign * std::ldexp((float)m / 8.0f, -6);
        if (e == 15 && m == 7) return 0.0f;
        return sign * std::ldexp(1.0f + (float)m / 8.0f, e - 7);
    };
    auto rand_e4m3 = [&]() -> uint8_t {
        const uint8_t e = (uint8_t)(3u + (rnd() % 7u));
        const uint8_t m = (uint8_t)(rnd() & 7u);
        return (uint8_t)(((rnd() & 1u) << 7) | (e << 3) | m);
    };

    const int H = 32, D = 256, BS = 16, pages = 12, max_sel = 40, row_b = 528;
    const float scale = 1.0f / std::sqrt((float)D);
    std::vector<uint8_t> hkv((size_t)pages * BS * row_b, 0u);
    for (int t = 0; t < pages * BS; ++t) {
        uint8_t* rp = hkv.data() + (size_t)t * row_b;
        for (int d = 0; d < 2 * D; ++d) rp[d] = rand_e4m3();
        float sc[4] = { rndf(0.05f, 0.2f), rndf(0.05f, 0.2f),
                        rndf(0.05f, 0.2f), rndf(0.05f, 0.2f) };
        std::memcpy(rp + 512, sc, 16);
    }
    DevBuf<uint8_t> dkv(hkv);

    for (int rows : {33, 64, 65, 128}) {
        auto hq = flash_rbf((size_t)rows * H * D, -0.5f, 0.5f);
        std::vector<int32_t> hsl((size_t)rows * max_sel, -1), hlen((size_t)rows);
        for (int r = 0; r < rows; ++r) {
            /* Force len0 != len1 on paired rows; include shared-prefix and disjoint pairs. */
            const int L = ((r & 1) == 0) ? (19 + (int)(rnd() % 21u))
                                         : (3 + (int)(rnd() % 14u));
            hlen[r] = L;
            for (int j = 0; j < L; ++j) {
                if ((r & 3) == 1 && j < 16 && j < hlen[r - 1])
                    hsl[(size_t)r * max_sel + j] = hsl[(size_t)(r - 1) * max_sel + j];
                else
                    hsl[(size_t)r * max_sel + j] = (int32_t)(rnd() % (uint32_t)(pages * BS));
            }
        }
        /* Exercise aligned_fast on pair 0 (both >= 20, first 16 slots match, unequal lengths). */
        hlen[0] = 28;
        hlen[1] = 21;
        for (int j = 0; j < 16; ++j) {
            const int32_t sl = (j * 5 + 3) % (pages * BS);
            hsl[j] = sl;
            hsl[(size_t)max_sel + j] = sl;
        }
        for (int j = 16; j < hlen[0]; ++j)
            hsl[j] = (int32_t)(rnd() % (uint32_t)(pages * BS));
        for (int j = 16; j < hlen[1]; ++j)
            hsl[(size_t)max_sel + j] = (int32_t)(rnd() % (uint32_t)(pages * BS));
        /* Exercise asymmetric empty-selection row (my_mask == 0 on pair 1 while pair 0 runs). */
        if (rows == 65) hlen[rows - 2] = 0;

        std::vector<float> ref_out((size_t)rows * H * D, 0.0f);
        for (int r = 0; r < rows; ++r) {
            const int L = hlen[r];
            if (L == 0) continue;
            for (int h = 0; h < H; ++h) {
                std::vector<double> sc(L, 0.0);
                double mx = -1e30;
                for (int j = 0; j < L; ++j) {
                    const uint8_t* rp = hkv.data() + (size_t)hsl[(size_t)r * max_sel + j] * row_b;
                    float kvs[4]; std::memcpy(kvs, rp + 512, 16);
                    double s0 = 0.0, s1 = 0.0;
                    for (int d = 0; d < 128; ++d)
                        s0 += (double)bf2f(hq[((size_t)r * H + h) * D + d]) * (double)fp8_to_f(rp[d]);
                    for (int d = 128; d < 256; ++d)
                        s1 += (double)bf2f(hq[((size_t)r * H + h) * D + d]) * (double)fp8_to_f(rp[d]);
                    sc[j] = (s0 * kvs[0] + s1 * kvs[1]) * (double)scale;
                    mx = std::max(mx, sc[j]);
                }
                double den = 0.0;
                for (int j = 0; j < L; ++j) { sc[j] = std::exp(sc[j] - mx); den += sc[j]; }
                std::vector<double> acc(D, 0.0);
                for (int j = 0; j < L; ++j) {
                    const double p = sc[j] / den;
                    const uint8_t* rp = hkv.data() + (size_t)hsl[(size_t)r * max_sel + j] * row_b;
                    float kvs[4]; std::memcpy(kvs, rp + 512, 16);
                    for (int d = 0; d < 128; ++d) acc[d] += p * (double)fp8_to_f(rp[256 + d]) * kvs[2];
                    for (int d = 128; d < 256; ++d) acc[d] += p * (double)fp8_to_f(rp[256 + d]) * kvs[3];
                }
                for (int d = 0; d < D; ++d) ref_out[((size_t)r * H + h) * D + d] = (float)acc[d];
            }
        }

        DevBuf<uint16_t> dq(hq), dout((size_t)rows * H * D);
        DevBuf<int32_t> dsl(hsl), dlen(hlen);
        ScopedEnv env_bq1("RADIANCE_NEMO_MQA_H32_BQ1");
        struct Run { const RadKernelInfo* k; int grp; const char* kind; };
        const Run runs[] = {
            { k_h32,       0,   "nemo"  },
            { k_h32_stock, 0,   "stock" },
            { k_h32_stock, 128, "stock" },
            { k_h32_stock, 256, "stock" },
        };
        for (const Run& rn : runs) {
            const int grp = rn.grp;
            const int sg = grp ? grp : 256;
            DevBuf<int8_t> doq((size_t)rows * H * D);
            DevBuf<float>  dos((size_t)rows * (H * D / sg));
            std::vector<float> gof_bq1;
            for (int bq1 : {1, 0}) {
                env_bq1.set(bq1 ? "1" : "0");
                HIPCHECK(hipMemset(dout.ptr, 0, (size_t)rows * H * D * sizeof(uint16_t)));
                if (grp) {
                    HIPCHECK(hipMemset(doq.ptr, 0, (size_t)rows * H * D * sizeof(int8_t)));
                    HIPCHECK(hipMemset(dos.ptr, 0, (size_t)rows * (H * D / sg) * sizeof(float)));
                }
                RadTensor ts[] = {
                    mk_t(dq.ptr, RAD_BF16, {rows, H, D}),
                    mk_t(dkv.ptr, RAD_U8, {pages, 1, BS, row_b}),
                    mk_t(dsl.ptr, RAD_I32, {rows, max_sel}),
                    mk_t(dlen.ptr, RAD_I32, {rows}),
                    mk_t(dout.ptr, RAD_BF16, {rows, H, D}),
                    mk_t(doq.ptr, RAD_I8, {rows, H * D}),
                    mk_t(dos.ptr, RAD_F32, {rows, H * D / sg}),
                };
                RadParam ps[] = {
                    RAD_INT("M", rows), RAD_INT("heads", H), RAD_INT("head_dim", D),
                    RAD_INT("block_size", BS), RAD_F64("scale", scale),
                    RAD_STR("dtype", "bf16"), RAD_STR("kv_dtype", "fp8_ds"),
                };
                RadArgs a{ ts, grp ? 7 : 5, ps, 7, nullptr, 0 };
                check(rn.k->launch(&a, nullptr) == RAD_OK, "flash mqa h32 launch ok");
                HIPCHECK(hipDeviceSynchronize());
                auto go = dout.to_host();
                float max_e = 0.0f;
                std::vector<float> gof(go.size());
                for (size_t i = 0; i < go.size(); ++i) {
                    gof[i] = bf2f(go[i]);
                    max_e = std::max(max_e, std::fabs(gof[i] - ref_out[i]) / std::max(1.0f, std::fabs(ref_out[i])));
                }
                bool oq_ok = true;
                int md_q = 0;
                float ms_r = 0.0f;
                if (grp) {
                    std::vector<int8_t> rq; std::vector<float> rs;
                    ref_had_quant_i8g(gof, rows, H * D, grp, rq, rs);
                    flash_check_q8(doq.to_host(), dos.to_host(), rq, rs, md_q, ms_r);
                    oq_ok = (md_q <= 1 && ms_r < 1e-5f);
                }
                float max_ab = 0.0f;
                if (bq1 == 1) {
                    gof_bq1 = gof;
                } else {
                    for (size_t i = 0; i < gof.size(); ++i)
                        max_ab = std::max(max_ab, std::fabs(gof_bq1[i] - gof[i]) /
                                                      std::max(1.0f, std::fabs(gof[i])));
                }
                check(max_e < 2e-2f && oq_ok && max_ab < 2e-2f,
                      "flash mqa h32 parity (BQ=1 vs BQ=2 & fused o_q)");
                std::printf("  ok flash_mqa_h32_%-5s (M=%3d,oq_g=%3d,bq1=%d) max_e=%.2e ab=%.2e oq_md=%d ms_r=%.2e\n",
                            rn.kind, rows, grp, bq1, max_e, max_ab, md_q, ms_r);
            }
        }
    }

    const char* bench = std::getenv("RADIANCE_NEMO_BENCH_MQA32");
    if (bench && bench[0] == '1' && !bench[1]) {
        ScopedEnv env_bq1("RADIANCE_NEMO_MQA_H32_BQ1");
        const int b_pages = 256, b_sel = 2048, b_slots = b_pages * BS;
        std::vector<uint8_t> bkv((size_t)b_slots * row_b, 0u);
        for (int t = 0; t < b_slots; ++t) {
            uint8_t* rp = bkv.data() + (size_t)t * row_b;
            for (int d = 0; d < 2 * D; ++d) rp[d] = rand_e4m3();
            float sc[4] = { 0.1f, 0.1f, 0.1f, 0.1f };
            std::memcpy(rp + 512, sc, 16);
        }
        DevBuf<uint8_t> dbkv(bkv);
        for (int rows : {128, 512, 1024}) {
            auto bq = flash_rbf((size_t)rows * H * D, -0.5f, 0.5f);
            std::vector<int32_t> bsl((size_t)rows * b_sel), blen((size_t)rows, b_sel);
            for (int r = 0; r < rows; ++r) {
                const int base = (r & ~1) % (b_slots - b_sel);
                for (int j = 0; j < b_sel; ++j) {
                    const bool diff = ((r & 1) != 0) && ((j & 3) == 3);
                    bsl[(size_t)r * b_sel + j] = (base + j + (diff ? 16 : 0)) % b_slots;
                }
            }
            DevBuf<uint16_t> dq(bq), dout((size_t)rows * H * D);
            DevBuf<int32_t> dsl(bsl), dlen(blen);
            DevBuf<int8_t> doq((size_t)rows * H * D);
            DevBuf<float>  dos((size_t)rows * (H * D / 256));
            RadTensor ts[] = {
                mk_t(dq.ptr, RAD_BF16, {rows, H, D}),
                mk_t(dbkv.ptr, RAD_U8, {b_pages, 1, BS, row_b}),
                mk_t(dsl.ptr, RAD_I32, {rows, b_sel}),
                mk_t(dlen.ptr, RAD_I32, {rows}),
                mk_t(dout.ptr, RAD_BF16, {rows, H, D}),
                mk_t(doq.ptr, RAD_I8, {rows, H * D}),
                mk_t(dos.ptr, RAD_F32, {rows, H * D / 256}),
            };
            RadParam ps[] = {
                RAD_INT("M", rows), RAD_INT("heads", H), RAD_INT("head_dim", D),
                RAD_INT("block_size", BS), RAD_F64("scale", scale),
                RAD_STR("dtype", "bf16"), RAD_STR("kv_dtype", "fp8_ds"),
            };
            for (int oq_g : {0, 256}) {
                RadArgs a{ ts, oq_g ? 7 : 5, ps, 7, nullptr, 0 };
                for (int bq1 : {1, 0}) {
                    env_bq1.set(bq1 ? "1" : "0");
                    const float us = time_gpu_us([&] {
                        check(k_h32_stock->launch(&a, nullptr) == RAD_OK, "bench mqa32 launch");
                    }, 5, 30);
                    std::printf("BENCH mqa32 rows=%d H=32 max_sel=2048 oq_g=%d bq1=%d | us=%.2f\n",
                                rows, oq_g, bq1, us);
                }
            }
        }
    }
}

/* F10. Flash-422B GDP 22-operand fused path (with decay_lower_bound=-20.0) and OOT nemo_gdp_chunk
 * (GVS=16 vs GVS=8 parity) plus env-gated RADIANCE_NEMO_BENCH_GDP_CHUNK=1 microbench. */
void test_flash422b_gdp_fused22_and_chunk(const RadKernelInfo* k_upd, const RadKernelInfo* k_chk) {
    check(k_upd && k_chk, "flash gdp_update_rsplit and nemo_gdp_chunk rows present");
    if (!k_upd || !k_chk) return;

    auto rel_l2_bf = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double fa = bf2f(a[i]), fb = bf2f(b[i]), d = fa - fb;
            num += d * d; den += fb * fb;
        }
        return std::sqrt(num / std::max(1e-12, den));
    };
    auto rel_l2_f = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double)a[i] - (double)b[i];
            num += d * d; den += (double)b[i] * (double)b[i];
        }
        return std::sqrt(num / std::max(1e-12, den));
    };

    const float dlb = -20.0f;
    const int K = 128, V = 64, HN = 3;
    const float scale = 1.0f / std::sqrt((float)K), l2_eps = 1e-6f, norm_eps = 1e-5f;

    /* Part A: 22-operand fused nemo_gdp_update_rsplit against the CPU reference. H = 10: Flash-422B at TP4, split into slices of V by default. H = 12: Nano at TP2, whole heads by default, with a form of
     * its own for one user's few rows (two memory trips) and one for several users; 3072 is its real width. */
    for (const auto& shape : { std::pair<int, int>{ 10, 256 }, std::pair<int, int>{ 12, 256 }, std::pair<int, int>{ 12, 3072 } }) {
        const int H = shape.first, K_in = shape.second, cslen = 8, width = 6;
        const int qd = H * K, kd = H * HN * K, vd = H * HN * V, conv_dim = qd + kd + vd;
        const int zd = H * V, in_w = conv_dim + zd, ng = zd / 128;
        const int R = 1 + HN * (K + V + 1);

        void* inst = nullptr;
        if (k_upd->init) check(k_upd->init(nullptr, 0, 0, 1, &inst) == RAD_OK, "gdp fused22 init");

        /* Part A: 22-operand fused nemo_gdp_update_rsplit at H=10, M in {1,4}, N in {1,2,4}, dlb=-20.
         * Verifies both unsplit (RADIANCE_NEMO_GDP_FUSED22_VSPLIT=0) and V-split (default=1 -> VS=4
         * at N=1, plus explicit VS=8 at N=1) for chained/unchained parity and bit-exact conv_state. */
        ScopedEnv env_vs("RADIANCE_NEMO_GDP_VS");
        ScopedEnv env_vsp("RADIANCE_NEMO_GDP_FUSED22_VSPLIT");
        env_vs.unset();

        for (int M_seq : {1, 2, 3, 4, 5}) {
            for (int N : {1, 2, 4, 8}) {
                if (H == 10 && (M_seq == 2 || M_seq == 3 || M_seq == 5 || N == 8)) continue;
                const int T = N * M_seq;
                const int slots = 2 * N + 2, cslots = N + 2;
                auto hin_raw = flash_rbf((size_t)T * in_w, -0.7f, 0.7f);
                auto hin_x   = flash_rbf((size_t)T * K_in, -0.2f, 0.2f);
                auto hab_w   = flash_rbf((size_t)(H + H * HN) * K_in, -0.2f, 0.2f);
                auto hcw     = flash_rbf((size_t)conv_dim * 4, -0.4f, 0.4f);
                auto hcs     = flash_rbf((size_t)cslots * conv_dim * cslen, -0.4f, 0.4f);
                auto halog   = flash_rf32(H, 0.5f, 1.8f);
                auto hdtb    = flash_rf32(H, 0.0f, 2.0f);
                auto hgain   = flash_rf32(zd, 0.5f, 1.5f);
                auto hstate  = flash_rf32((size_t)slots * H * V * K, -0.15f, 0.15f);

                /* Drive strong positive decay logits on odd heads so decay_lower_bound=-20 triggers,
                 * and mild logits on even heads so both clamped and unclamped branches execute. */
                for (int t = 0; t < T; ++t)
                    for (int d = 0; d < 16; ++d) hin_x[(size_t)t * K_in + d] = f2bf(1.0f);
                for (int h = 0; h < H; ++h)
                    for (int d = 0; d < 16; ++d)
                        hab_w[(size_t)h * K_in + d] = f2bf((h & 1) ? 2.0f : -0.35f);

                std::vector<int32_t> hcu(N + 1, 0), hidx((size_t)N * width, 0);
                std::vector<int32_t> hacc(N, 1), hinit(N, 1), hcidx(N, 0);
                for (int s = 0; s < N; ++s) {
                    hcu[s + 1] = (s + 1) * M_seq;
                    hidx[(size_t)s * width + 0] = 2 * s;
                    hidx[(size_t)s * width + 3] = 2 * s + 1;
                    hacc[s]  = (M_seq == 1) ? 1 : (1 + (s % 4));
                    hinit[s] = (N > 1 && s == 1) ? 0 : 1;
                    hcidx[s] = cslots - 1 - s;
                    /* Zero factor slots; seed seq 0's first record so anchor replay runs non-trivially. */
                    std::fill(hstate.begin() + (size_t)(2 * s + 1) * H * V * K,
                              hstate.begin() + (size_t)(2 * s + 2) * H * V * K, 0.0f);
                    if (s == 0) {
                        for (int h = 0; h < H; ++h) {
                            float* rb = hstate.data() + ((size_t)(2 * s + 1) * H + h) * V * K;
                            rb[0] = -0.25f;
                            for (int j = 0; j < HN; ++j) {
                                float* kb = rb + 1 + j * (K + V + 1);
                                for (int d = 0; d < K; ++d) kb[d] = (d == j) ? 0.5f : 0.0f;
                                for (int e = 0; e < V; ++e) kb[K + e] = 0.1f * (float)((e + j) % 5 - 2);
                                kb[K + V] = 0.4f;
                            }
                        }
                    }
                }

                /* CPU reference matching libref ref_gdp.cpp with decay_lower_bound clamp. */
                std::vector<float> ref_st = hstate;
                std::vector<uint16_t> ref_cs = hcs;
                std::vector<uint16_t> ref_o((size_t)T * zd, 0);
                int floored = 0, unfloored = 0;
                for (int s = 0; s < N; ++s) {
                    const int b0 = hcu[s], e0 = hcu[s + 1], slen = e0 - b0;
                    const int anc = hidx[(size_t)s * width + 0];
                    const int fac = hidx[(size_t)s * width + 3];
                    const int csl = hcidx[s];
                    const bool warm = (hinit[s] != 0);
                    const int coff = hacc[s] - 1;

                    std::vector<float> conv_out((size_t)slen * conv_dim, 0.0f);
                    for (int ch = 0; ch < conv_dim; ++ch) {
                        const size_t cbase = ((size_t)csl * conv_dim + ch) * cslen;
                        const uint16_t h1_u = warm ? ref_cs[cbase + coff + 1] : 0u;
                        const uint16_t h2_u = warm ? ref_cs[cbase + coff + 2] : 0u;
                        float h0 = warm ? bf2f(ref_cs[cbase + coff + 0]) : 0.0f;
                        float h1 = bf2f(h1_u);
                        float h2 = bf2f(h2_u);
                        const float w0 = bf2f(hcw[(size_t)ch * 4 + 0]);
                        const float w1 = bf2f(hcw[(size_t)ch * 4 + 1]);
                        const float w2 = bf2f(hcw[(size_t)ch * 4 + 2]);
                        const float w3 = bf2f(hcw[(size_t)ch * 4 + 3]);
                        for (int ti = 0; ti < slen; ++ti) {
                            const float x3 = bf2f(hin_raw[(size_t)(b0 + ti) * in_w + ch]);
                            const float acc_c = h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3;
                            conv_out[(size_t)ti * conv_dim + ch] = bf2f(f2bf(siluf_(acc_c)));
                            h0 = h1; h1 = h2; h2 = x3;
                        }
                        ref_cs[cbase + 0] = h1_u;
                        ref_cs[cbase + 1] = h2_u;
                        for (int ti = 0; ti < slen && 2 + ti < cslen; ++ti)
                            ref_cs[cbase + 2 + ti] = hin_raw[(size_t)(b0 + ti) * in_w + ch];
                    }

                    auto dot_ab = [&](int t, int row) -> float {
                        float acc_d = 0.0f;
                        for (int d = 0; d < K_in; ++d)
                            acc_d += bf2f(hin_x[(size_t)t * K_in + d]) * bf2f(hab_w[(size_t)row * K_in + d]);
                        return bf2f(f2bf(acc_d));
                    };

                    for (int h = 0; h < H; ++h) {
                        std::vector<float> S((size_t)V * K, 0.0f);
                        float* anc_p = ref_st.data() + ((size_t)anc * H + h) * V * K;
                        float* fac_p = ref_st.data() + ((size_t)fac * H + h) * V * K;
                        if (warm) {
                            std::memcpy(S.data(), anc_p, (size_t)V * K * sizeof(float));
                            for (int i = 0; i < hacc[s]; ++i) {
                                const float* rb = fac_p + (size_t)i * R;
                                const float alpha = std::exp(rb[0]);
                                for (float& v : S) v *= alpha;
                                for (int j = 0; j < HN; ++j) {
                                    const float* kb = rb + 1 + j * (K + V + 1);
                                    const float bt = kb[K + V];
                                    for (int e = 0; e < V; ++e) {
                                        float pred = 0.0f;
                                        for (int d = 0; d < K; ++d) pred += S[(size_t)e * K + d] * kb[d];
                                        const float u = bt * (kb[K + e] - pred);
                                        for (int d = 0; d < K; ++d) S[(size_t)e * K + d] += u * kb[d];
                                    }
                                }
                            }
                        }
                        std::memcpy(anc_p, S.data(), (size_t)V * K * sizeof(float));
                        for (int ti = 0; ti < slen; ++ti) {
                            const int t = b0 + ti;
                            float* rb = fac_p + (size_t)ti * R;
                            const float av = dot_ab(t, h);
                            const float raw_g = -std::exp(halog[h]) * softplus20_(av + hdtb[h]);
                            if (raw_g < dlb) ++floored;
                            else             ++unfloored;
                            const float gdec = std::fmax(raw_g, dlb);
                            rb[0] = gdec;
                            const float alpha = std::exp(gdec);
                            for (float& v : S) v *= alpha;
                            for (int j = 0; j < HN; ++j) {
                                float kn[128], nrm = 0.0f;
                                const float* kc = conv_out.data() + (size_t)ti * conv_dim + qd + (h * HN + j) * K;
                                const float* vc = conv_out.data() + (size_t)ti * conv_dim + qd + kd + (h * HN + j) * V;
                                for (int d = 0; d < K; ++d) { kn[d] = kc[d]; nrm += kn[d] * kn[d]; }
                                const float inv = 1.0f / std::sqrt(nrm + l2_eps);
                                for (int d = 0; d < K; ++d) kn[d] *= inv;
                                const float bt = sigmoidf_(dot_ab(t, H + h * HN + j));
                                float* kb = rb + 1 + j * (K + V + 1);
                                for (int d = 0; d < K; ++d) kb[d] = kn[d];
                                for (int e = 0; e < V; ++e) kb[K + e] = vc[e];
                                kb[K + V] = bt;
                                for (int e = 0; e < V; ++e) {
                                    float pred = 0.0f;
                                    for (int d = 0; d < K; ++d) pred += S[(size_t)e * K + d] * kn[d];
                                    const float u = bt * (vc[e] - pred);
                                    for (int d = 0; d < K; ++d) S[(size_t)e * K + d] += u * kn[d];
                                }
                            }
                            float qn[128], qnrm = 0.0f;
                            const float* qc = conv_out.data() + (size_t)ti * conv_dim + h * K;
                            for (int d = 0; d < K; ++d) { qn[d] = qc[d]; qnrm += qn[d] * qn[d]; }
                            const float qinv = scale / std::sqrt(qnrm + l2_eps);
                            for (int d = 0; d < K; ++d) qn[d] *= qinv;
                            float u_gate[64], ss2 = 0.0f;
                            for (int e = 0; e < V; ++e) {
                                float acc_o = 0.0f;
                                for (int d = 0; d < K; ++d) acc_o += S[(size_t)e * K + d] * qn[d];
                                const float ov = bf2f(f2bf(acc_o));
                                const float zv = bf2f(hin_raw[(size_t)t * in_w + conv_dim + h * V + e]);
                                u_gate[e] = (zv * sigmoidf_(zv)) * ov;
                                ss2 += u_gate[e] * u_gate[e];
                            }
                            const float rs = 1.0f / std::sqrt(ss2 / (float)V + norm_eps);
                            for (int e = 0; e < V; ++e)
                                ref_o[(size_t)t * zd + h * V + e] = f2bf(u_gate[e] * rs * hgain[h * V + e]);
                        }
                    }
                }
                std::vector<float> ref_of((size_t)T * zd);
                for (size_t i = 0; i < ref_o.size(); ++i) ref_of[i] = bf2f(ref_o[i]);
                std::vector<int8_t> ref_oq;
                std::vector<float> ref_os;
                ref_had_quant_i8g(ref_of, T, zd, 128, ref_oq, ref_os);

                DevBuf<uint16_t> din(hin_raw), dinx(hin_x), dabw(hab_w), dcw(hcw);
                DevBuf<float> dalog(halog), ddtb(hdtb), dgw(hgain);
                DevBuf<int32_t> didx(hidx), dcu(hcu), dacc(hacc), dinit(hinit), dcidx(hcidx);

                struct F22Snap {
                    std::vector<uint16_t> o, cs;
                    std::vector<float> st, os;
                    std::vector<int8_t> oq;
                };
                F22Snap base_snap;
                /* H = 12: the default, then slices of V asked for with RADIANCE_NEMO_GDP_VS */
                const std::vector<const char*> vsp_modes =
                    H == 12 ? (N <= 2 ? std::vector<const char*>{ "1", "vs1", "vs8" } : std::vector<const char*>{ "1", "vs1" })
                    : (N == 1) ? std::vector<const char*>{ "1", "0", "8" }
                               : std::vector<const char*>{ "1", "0" };

                for (size_t mi = 0; mi < vsp_modes.size(); ++mi) {
                    const bool by_vs = vsp_modes[mi][0] == 'v';
                    if (by_vs) env_vs.set(vsp_modes[mi] + 2);
                    else       env_vs.unset();
                    env_vsp.set(by_vs ? "1" : vsp_modes[mi]);
                    DevBuf<uint16_t> dcs0(hcs), dcs1(hcs), do0((size_t)T * zd), do1((size_t)T * zd);
                    DevBuf<float> dst0(hstate), dst1(hstate), dos0((size_t)T * ng), dos1((size_t)T * ng);
                    DevBuf<int8_t> doq0((size_t)T * zd), doq1((size_t)T * zd);

                    for (int ch : {0, 1}) {
                        RadTensor ts[22] = {
                            mk_ts(din.ptr,              RAD_BF16, {T, H, K},     {in_w, K, 1}),
                            mk_ts(din.ptr + qd,         RAD_BF16, {T, H, HN, K}, {in_w, HN * K, K, 1}),
                            mk_ts(din.ptr + qd + kd,    RAD_BF16, {T, H, HN, V}, {in_w, HN * V, V, 1}),
                            mk_none(),
                            mk_none(),
                            mk_t(dalog.ptr, RAD_F32, {H}),
                            mk_t(ddtb.ptr,  RAD_F32, {H}),
                            mk_t(ch ? dst1.ptr : dst0.ptr, RAD_F32, {slots, H, V, K}),
                            mk_t(didx.ptr,  RAD_I32, {N, width}),
                            mk_t(dcu.ptr,   RAD_I32, {N + 1}),
                            mk_t(dacc.ptr,  RAD_I32, {N}),
                            mk_t(dinit.ptr, RAD_I32, {N}),
                            mk_t(ch ? do1.ptr : do0.ptr, RAD_BF16, {T, zd}),
                            mk_t(dcw.ptr,   RAD_BF16, {conv_dim, 4}),
                            mk_t(ch ? dcs1.ptr : dcs0.ptr, RAD_BF16, {cslots, conv_dim, cslen}),
                            mk_t(dcidx.ptr, RAD_I32, {N}),
                            mk_t(dinx.ptr,  RAD_BF16, {T, K_in}),
                            mk_t(dabw.ptr,  RAD_BF16, {H + H * HN, K_in}),
                            mk_ts(din.ptr + conv_dim, RAD_BF16, {T, zd}, {in_w, 1}),
                            mk_t(dgw.ptr,   RAD_F32, {zd}),
                            mk_t(ch ? doq1.ptr : doq0.ptr, RAD_I8,  {T, zd}),
                            mk_t(ch ? dos1.ptr : dos0.ptr, RAD_F32, {T, ng}),
                        };
                        RadParam ps[] = {
                            RAD_INT("M", T), RAD_INT("heads", H), RAD_INT("head_k", K),
                            RAD_INT("head_v", V), RAD_INT("householder", HN),
                            RAD_F64("scale", scale), RAD_F64("l2_eps", l2_eps),
                            RAD_STR("mode", "verify"), RAD_STR("dtype", "bf16"),
                            RAD_STR("state_form", "anchor"),
                            RAD_F64("decay_lower_bound", dlb), RAD_F64("norm_eps", norm_eps),
                            RAD_INT("chain", ch),
                        };
                        RadArgs a{ ts, 22, ps, 13, nullptr, 0, inst };
                        check(k_upd->launch(&a, nullptr) == RAD_OK, "flash gdp fused22 launch");
                    }
                    HIPCHECK(hipDeviceSynchronize());

                    auto go0 = do0.to_host(),   go1 = do1.to_host();
                    auto gst0 = dst0.to_host(), gst1 = dst1.to_host();
                    auto gcs0 = dcs0.to_host(), gcs1 = dcs1.to_host();
                    auto goq0 = doq0.to_host(), goq1 = doq1.to_host();
                    auto gos0 = dos0.to_host(), gos1 = dos1.to_host();
                    const bool ch_eq = (go0 == go1 && gst0 == gst1 && gcs0 == gcs1 &&
                                        goq0 == goq1 && gos0 == gos1);
                    const bool cs_eq = (gcs0 == ref_cs);
                    const double eo = rel_l2_bf(go0, ref_o);
                    const double es = rel_l2_f(gst0, ref_st);
                    int md_q = 0; float ms_r = 0.0f;
                    flash_check_q8(goq0, gos0, ref_oq, ref_os, md_q, ms_r);
                    bool vs_match = true;
                    if (mi == 0) {
                        base_snap = { go0, gcs0, gst0, gos0, goq0 };
                    } else {
                        int md_vs = 0; float ms_vs = 0.0f;
                        flash_check_q8(goq0, gos0, base_snap.oq, base_snap.os, md_vs, ms_vs);
                        const double evo = rel_l2_bf(go0, base_snap.o);
                        const double evs = rel_l2_f(gst0, base_snap.st);
                        /* 1 BF16 ULP (~7.8e-3) spread across FWHT128 (/ sqrt(128)) shifts a 128-group
                         * amax scale by up to ~6.9e-4; bound cross-mode (VS=1 THR=512 vs VS=4/8 THR=128)
                         * parity to 1 BF16 ULP (evo < 5e-4, md_vs <= 1, ms_vs < 1.5e-3f). */
                        vs_match = (gcs0 == base_snap.cs && evo < 5e-4 && evs < 1e-5 &&
                                    md_vs <= 1 && ms_vs < 1.5e-3f);
                        if (vsp_modes[mi][0] == 'v' && vsp_modes[mi][2] == '1')      /* whole heads are what H = 12 runs by default */
                            vs_match = vs_match && go0 == base_snap.o && gst0 == base_snap.st && goq0 == base_snap.oq && gos0 == base_snap.os;
                        std::printf("     against the default: o %.2e state %.2e q8 %d scales %.2e\n", evo, evs, md_vs, ms_vs);
                    }
                    check(floored > 0 && unfloored > 0 && ch_eq && cs_eq && vs_match &&
                          eo < 6e-3 && es < 2e-3 && md_q <= 3 && ms_r < 5e-3f,
                          "flash gdp fused22 parity, vsplit & chain");
                    std::printf("  ok gdp_f22 (H=%d,K_in=%d,M=%d,N=%d,vsp=%s,flr=%2d) eo=%.2e es=%.2e cs=%d vs=%d qd=%d ch=%d\n",
                                H, K_in, M_seq, N, vsp_modes[mi], floored, eo, es, (int)cs_eq, (int)vs_match, md_q, (int)ch_eq);
                }
            }
        }
        /* Env-gated RADIANCE_NEMO_BENCH_GDP_VS=1 L2-cold Flash-422B (H=10, K_in=5632, dlb=-20) A/B. */
        const char* bench_vs = std::getenv("RADIANCE_NEMO_BENCH_GDP_VS");
        if (bench_vs && bench_vs[0] == '1' && !bench_vs[1]) {
            const int bK_in = 5632, bN = 1;
            const int slots_per = 4, cslots_per = 2;
            const size_t st_elems = (size_t)slots_per * H * V * K;
            const size_t cs_elems = (size_t)cslots_per * conv_dim * cslen;
            const size_t slot_b   = st_elems * sizeof(float) + cs_elems * sizeof(uint16_t);
            const size_t cold_b   = 72ull * 1024ull * 1024ull;
            const int n_ring      = std::max(4, (int)((cold_b + slot_b - 1) / slot_b));

            DevBuf<float>    dst_ring((size_t)n_ring * st_elems);
            DevBuf<uint16_t> dcs_ring((size_t)n_ring * cs_elems);
            HIPCHECK(hipMemset(dst_ring.ptr, 0, (size_t)n_ring * st_elems * sizeof(float)));
            HIPCHECK(hipMemset(dcs_ring.ptr, 0, (size_t)n_ring * cs_elems * sizeof(uint16_t)));

            const int max_m = 4;
            DevBuf<uint16_t> bdin(flash_rbf((size_t)max_m * in_w, -0.5f, 0.5f));
            DevBuf<uint16_t> bdinx(flash_rbf((size_t)max_m * bK_in, -0.2f, 0.2f));
            DevBuf<uint16_t> bdabw(flash_rbf((size_t)(H + H * HN) * bK_in, -0.2f, 0.2f));
            DevBuf<uint16_t> bdcw(flash_rbf((size_t)conv_dim * 4, -0.3f, 0.3f));
            DevBuf<uint16_t> bdout((size_t)max_m * zd);
            DevBuf<float>    bdalog(flash_rf32(H, 0.4f, 1.2f)), bddtb(flash_rf32(H, 0.0f, 1.0f));
            DevBuf<float>    bdgw(flash_rf32(zd, 0.5f, 1.5f)), bdos((size_t)max_m * ng);
            DevBuf<int8_t>   bdoq((size_t)max_m * zd);
            std::vector<int32_t> bhidx = { 0, 1, 2, 3, 0, 0 }, bhacc = { 1 }, bhini = { 1 }, bhcidx = { 0 };
            DevBuf<int32_t>  bdidx(bhidx), bdacc(bhacc), bdinit(bhini), bdcidx(bhcidx);

            for (int M : {1, 4}) {
                std::vector<int32_t> bhcu = { 0, M };
                DevBuf<int32_t> bdcu(bhcu);
                RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("head_k", K),
                    RAD_INT("head_v", V), RAD_INT("householder", HN),
                    RAD_F64("scale", scale), RAD_F64("l2_eps", l2_eps),
                    RAD_STR("mode", "verify"), RAD_STR("dtype", "bf16"),
                    RAD_STR("state_form", "anchor"),
                    RAD_F64("decay_lower_bound", dlb), RAD_F64("norm_eps", norm_eps),
                    RAD_INT("chain", 1),
                };
                const int iters = std::max(60, n_ring * 2);
                for (int vs : {1, 4, 8}) {
                    env_vs.set(vs == 1 ? "1" : (vs == 4 ? "4" : "8"));
                    int slot = 0;
                    auto step = [&] {
                        const int s = slot;
                        slot = (slot + 1 == n_ring) ? 0 : (slot + 1);
                        RadTensor ts[22] = {
                            mk_ts(bdin.ptr,              RAD_BF16, {M, H, K},     {in_w, K, 1}),
                            mk_ts(bdin.ptr + qd,         RAD_BF16, {M, H, HN, K}, {in_w, HN * K, K, 1}),
                            mk_ts(bdin.ptr + qd + kd,    RAD_BF16, {M, H, HN, V}, {in_w, HN * V, V, 1}),
                            mk_none(), mk_none(),
                            mk_t(bdalog.ptr, RAD_F32, {H}), mk_t(bddtb.ptr, RAD_F32, {H}),
                            mk_t(dst_ring.ptr + (size_t)s * st_elems, RAD_F32, {slots_per, H, V, K}),
                            mk_t(bdidx.ptr, RAD_I32, {bN, width}), mk_t(bdcu.ptr, RAD_I32, {bN + 1}),
                            mk_t(bdacc.ptr, RAD_I32, {bN}), mk_t(bdinit.ptr, RAD_I32, {bN}),
                            mk_t(bdout.ptr, RAD_BF16, {M, zd}),
                            mk_t(bdcw.ptr, RAD_BF16, {conv_dim, 4}),
                            mk_t(dcs_ring.ptr + (size_t)s * cs_elems, RAD_BF16, {cslots_per, conv_dim, cslen}),
                            mk_t(bdcidx.ptr, RAD_I32, {bN}),
                            mk_t(bdinx.ptr, RAD_BF16, {M, bK_in}),
                            mk_t(bdabw.ptr, RAD_BF16, {H + H * HN, bK_in}),
                            mk_ts(bdin.ptr + conv_dim, RAD_BF16, {M, zd}, {in_w, 1}),
                            mk_t(bdgw.ptr, RAD_F32, {zd}),
                            mk_t(bdoq.ptr, RAD_I8, {M, zd}),
                            mk_t(bdos.ptr, RAD_F32, {M, ng}),
                        };
                        RadArgs a{ ts, 22, ps, 13, nullptr, 0, inst };
                        check(k_upd->launch(&a, nullptr) == RAD_OK, "bench flash gdp_vs launch");
                    };
                    const float us = time_gpu_us(step, n_ring, iters);
                    std::printf("BENCH flash_gdp_vs H=10 K_in=5632 N=1 M=%d g=128 dlb=-20 ch=1 VS=%d ring=%d | us=%.2f\n",
                                M, vs, n_ring, us);
                }
            }
        }
        if (k_upd->fini && inst) k_upd->fini(inst);
    }

    /* Part A2: Flash TP8 odd-H (H=5, zd=320, K_in=5632, dlb=-20) BF16-out fused GDP
     * (22-op with RAD_NONE oq/os and 20-op form, auto VS=8 at N=1 and VS=4 at N=2, chain 0/1). */
    {
        const int H5 = 5, K_in5 = 5632, cslen = 8, width = 6;
        const int qd5 = H5 * K, kd5 = H5 * HN * K, vd5 = H5 * HN * V, conv_dim5 = qd5 + kd5 + vd5;
        const int zd5 = H5 * V, in_w5 = conv_dim5 + zd5;
        const int R5 = 1 + HN * (K + V + 1);
        void* inst5 = nullptr;
        if (k_upd->init) check(k_upd->init(nullptr, 0, 0, 1, &inst5) == RAD_OK && inst5 != nullptr,
                               "flash gdp h5 init");
        for (int N : {1, 2}) {
            const int M_seq = 4, T = N * M_seq;
            const int slots = 2 * N + 2, cslots = N + 2;
            auto hin_raw = flash_rbf((size_t)T * in_w5, -0.7f, 0.7f);
            auto hin_x   = flash_rbf((size_t)T * K_in5, -0.1f, 0.1f);
            auto hab_w   = flash_rbf((size_t)(H5 + H5 * HN) * K_in5, -0.1f, 0.1f);
            auto hcw     = flash_rbf((size_t)conv_dim5 * 4, -0.4f, 0.4f);
            auto hcs     = flash_rbf((size_t)cslots * conv_dim5 * cslen, -0.4f, 0.4f);
            auto halog   = flash_rf32(H5, 0.4f, 1.6f);
            auto hdtb    = flash_rf32(H5, 0.0f, 1.5f);
            auto hgain   = flash_rf32(zd5, 0.5f, 1.5f);
            auto hstate  = flash_rf32((size_t)slots * H5 * V * K, -0.15f, 0.15f);
            for (int t = 0; t < T; ++t)
                for (int d = 0; d < 16; ++d) hin_x[(size_t)t * K_in5 + d] = f2bf(1.0f);
            for (int h = 0; h < H5; ++h)
                for (int d = 0; d < 16; ++d)
                    hab_w[(size_t)h * K_in5 + d] = f2bf((h & 1) ? 2.0f : -0.35f);

            std::vector<int32_t> hcu(N + 1, 0), hidx((size_t)N * width, 0);
            std::vector<int32_t> hacc(N, 1), hinit(N, 1), hcidx(N, 0);
            for (int s = 0; s < N; ++s) {
                hcu[s + 1] = (s + 1) * M_seq;
                hidx[(size_t)s * width + 0] = 2 * s;
                hidx[(size_t)s * width + 3] = 2 * s + 1;
                hacc[s]  = 1 + (s % 4);
                hinit[s] = (N > 1 && s == 1) ? 0 : 1;
                hcidx[s] = cslots - 1 - s;
                std::fill(hstate.begin() + (size_t)(2 * s + 1) * H5 * V * K,
                          hstate.begin() + (size_t)(2 * s + 2) * H5 * V * K, 0.0f);
            }

            std::vector<float> ref_st = hstate;
            std::vector<uint16_t> ref_cs = hcs;
            std::vector<uint16_t> ref_o((size_t)T * zd5, 0);
            for (int s = 0; s < N; ++s) {
                const int b0 = hcu[s], e0 = hcu[s + 1], slen = e0 - b0;
                const int anc = hidx[(size_t)s * width + 0];
                const int fac = hidx[(size_t)s * width + 3];
                const int csl = hcidx[s];
                const bool warm = (hinit[s] != 0);
                const int coff = hacc[s] - 1;
                std::vector<float> conv_out((size_t)slen * conv_dim5, 0.0f);
                for (int ch = 0; ch < conv_dim5; ++ch) {
                    const size_t cbase = ((size_t)csl * conv_dim5 + ch) * cslen;
                    const uint16_t h1_u = warm ? ref_cs[cbase + coff + 1] : 0u;
                    const uint16_t h2_u = warm ? ref_cs[cbase + coff + 2] : 0u;
                    float h0 = warm ? bf2f(ref_cs[cbase + coff + 0]) : 0.0f;
                    float h1 = bf2f(h1_u), h2 = bf2f(h2_u);
                    const float w0 = bf2f(hcw[(size_t)ch * 4 + 0]), w1 = bf2f(hcw[(size_t)ch * 4 + 1]);
                    const float w2 = bf2f(hcw[(size_t)ch * 4 + 2]), w3 = bf2f(hcw[(size_t)ch * 4 + 3]);
                    for (int ti = 0; ti < slen; ++ti) {
                        const float x3 = bf2f(hin_raw[(size_t)(b0 + ti) * in_w5 + ch]);
                        conv_out[(size_t)ti * conv_dim5 + ch] = bf2f(f2bf(siluf_(h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3)));
                        h0 = h1; h1 = h2; h2 = x3;
                    }
                    ref_cs[cbase + 0] = h1_u;
                    ref_cs[cbase + 1] = h2_u;
                    for (int ti = 0; ti < slen && 2 + ti < cslen; ++ti)
                        ref_cs[cbase + 2 + ti] = hin_raw[(size_t)(b0 + ti) * in_w5 + ch];
                }
                auto dot_ab = [&](int t, int row) -> float {
                    float acc_d = 0.0f;
                    for (int d = 0; d < K_in5; ++d)
                        acc_d += bf2f(hin_x[(size_t)t * K_in5 + d]) * bf2f(hab_w[(size_t)row * K_in5 + d]);
                    return bf2f(f2bf(acc_d));
                };
                for (int h = 0; h < H5; ++h) {
                    std::vector<float> S((size_t)V * K, 0.0f);
                    float* anc_p = ref_st.data() + ((size_t)anc * H5 + h) * V * K;
                    float* fac_p = ref_st.data() + ((size_t)fac * H5 + h) * V * K;
                    if (warm) {
                        std::memcpy(S.data(), anc_p, (size_t)V * K * sizeof(float));
                        for (int i = 0; i < hacc[s]; ++i) {
                            const float* rb = fac_p + (size_t)i * R5;
                            const float alpha = std::exp(rb[0]);
                            for (float& v : S) v *= alpha;
                            for (int j = 0; j < HN; ++j) {
                                const float* kb = rb + 1 + j * (K + V + 1);
                                const float bt = kb[K + V];
                                for (int e = 0; e < V; ++e) {
                                    float pred = 0.0f;
                                    for (int d = 0; d < K; ++d) pred += S[(size_t)e * K + d] * kb[d];
                                    const float u = bt * (kb[K + e] - pred);
                                    for (int d = 0; d < K; ++d) S[(size_t)e * K + d] += u * kb[d];
                                }
                            }
                        }
                    }
                    std::memcpy(anc_p, S.data(), (size_t)V * K * sizeof(float));
                    for (int ti = 0; ti < slen; ++ti) {
                        const int t = b0 + ti;
                        float* rb = fac_p + (size_t)ti * R5;
                        const float raw_g = -std::exp(halog[h]) * softplus20_(dot_ab(t, h) + hdtb[h]);
                        const float gdec = std::fmax(raw_g, dlb);
                        rb[0] = gdec;
                        const float alpha = std::exp(gdec);
                        for (float& v : S) v *= alpha;
                        for (int j = 0; j < HN; ++j) {
                            float kn[128], nrm = 0.0f;
                            const float* kc = conv_out.data() + (size_t)ti * conv_dim5 + qd5 + (h * HN + j) * K;
                            const float* vc = conv_out.data() + (size_t)ti * conv_dim5 + qd5 + kd5 + (h * HN + j) * V;
                            for (int d = 0; d < K; ++d) { kn[d] = kc[d]; nrm += kn[d] * kn[d]; }
                            const float inv = 1.0f / std::sqrt(nrm + l2_eps);
                            for (int d = 0; d < K; ++d) kn[d] *= inv;
                            const float bt = sigmoidf_(dot_ab(t, H5 + h * HN + j));
                            float* kb = rb + 1 + j * (K + V + 1);
                            for (int d = 0; d < K; ++d) kb[d] = kn[d];
                            for (int e = 0; e < V; ++e) kb[K + e] = vc[e];
                            kb[K + V] = bt;
                            for (int e = 0; e < V; ++e) {
                                float pred = 0.0f;
                                for (int d = 0; d < K; ++d) pred += S[(size_t)e * K + d] * kn[d];
                                const float u = bt * (vc[e] - pred);
                                for (int d = 0; d < K; ++d) S[(size_t)e * K + d] += u * kn[d];
                            }
                        }
                        float qn[128], qnrm = 0.0f;
                        const float* qc = conv_out.data() + (size_t)ti * conv_dim5 + h * K;
                        for (int d = 0; d < K; ++d) { qn[d] = qc[d]; qnrm += qn[d] * qn[d]; }
                        const float qinv = scale / std::sqrt(qnrm + l2_eps);
                        for (int d = 0; d < K; ++d) qn[d] *= qinv;
                        float u_gate[64], ss2 = 0.0f;
                        for (int e = 0; e < V; ++e) {
                            float acc_o = 0.0f;
                            for (int d = 0; d < K; ++d) acc_o += S[(size_t)e * K + d] * qn[d];
                            const float ov = bf2f(f2bf(acc_o));
                            const float zv = bf2f(hin_raw[(size_t)t * in_w5 + conv_dim5 + h * V + e]);
                            u_gate[e] = (zv * sigmoidf_(zv)) * ov;
                            ss2 += u_gate[e] * u_gate[e];
                        }
                        const float rs = 1.0f / std::sqrt(ss2 / (float)V + norm_eps);
                        for (int e = 0; e < V; ++e)
                            ref_o[(size_t)t * zd5 + h * V + e] = f2bf(u_gate[e] * rs * hgain[h * V + e]);
                    }
                }
            }

            DevBuf<uint16_t> din(hin_raw), dinx(hin_x), dabw(hab_w), dcw(hcw);
            DevBuf<float> dalog(halog), ddtb(hdtb), dgw(hgain);
            DevBuf<int32_t> didx(hidx), dcu(hcu), dacc(hacc), dinit(hinit), dcidx(hcidx);
            for (int nt : {22, 20}) {
                DevBuf<uint16_t> dcs0(hcs), dcs1(hcs), do0((size_t)T * zd5), do1((size_t)T * zd5);
                DevBuf<float> dst0(hstate), dst1(hstate);
                for (int ch : {0, 1}) {
                    RadTensor ts[22] = {
                        mk_ts(din.ptr,               RAD_BF16, {T, H5, K},     {in_w5, K, 1}),
                        mk_ts(din.ptr + qd5,         RAD_BF16, {T, H5, HN, K}, {in_w5, HN * K, K, 1}),
                        mk_ts(din.ptr + qd5 + kd5,   RAD_BF16, {T, H5, HN, V}, {in_w5, HN * V, V, 1}),
                        mk_none(), mk_none(),
                        mk_t(dalog.ptr, RAD_F32, {H5}), mk_t(ddtb.ptr, RAD_F32, {H5}),
                        mk_t(ch ? dst1.ptr : dst0.ptr, RAD_F32, {slots, H5, V, K}),
                        mk_t(didx.ptr, RAD_I32, {N, width}), mk_t(dcu.ptr, RAD_I32, {N + 1}),
                        mk_t(dacc.ptr, RAD_I32, {N}), mk_t(dinit.ptr, RAD_I32, {N}),
                        mk_t(ch ? do1.ptr : do0.ptr, RAD_BF16, {T, zd5}),
                        mk_t(dcw.ptr, RAD_BF16, {conv_dim5, 4}),
                        mk_t(ch ? dcs1.ptr : dcs0.ptr, RAD_BF16, {cslots, conv_dim5, cslen}),
                        mk_t(dcidx.ptr, RAD_I32, {N}),
                        mk_t(dinx.ptr, RAD_BF16, {T, K_in5}),
                        mk_t(dabw.ptr, RAD_BF16, {H5 + H5 * HN, K_in5}),
                        mk_ts(din.ptr + conv_dim5, RAD_BF16, {T, zd5}, {in_w5, 1}),
                        mk_t(dgw.ptr, RAD_F32, {zd5}),
                        mk_none(), mk_none(),
                    };
                    RadParam ps[] = {
                        RAD_INT("M", T), RAD_INT("heads", H5), RAD_INT("head_k", K),
                        RAD_INT("head_v", V), RAD_INT("householder", HN),
                        RAD_F64("scale", scale), RAD_F64("l2_eps", l2_eps),
                        RAD_STR("mode", "verify"), RAD_STR("dtype", "bf16"),
                        RAD_STR("state_form", "anchor"),
                        RAD_F64("decay_lower_bound", dlb), RAD_F64("norm_eps", norm_eps),
                        RAD_INT("chain", ch),
                    };
                    RadArgs a{ ts, nt, ps, 13, nullptr, 0, inst5 };
                    check(k_upd->launch(&a, nullptr) == RAD_OK, "flash gdp h5 bf16-out launch");
                }
                HIPCHECK(hipDeviceSynchronize());
                auto go0 = do0.to_host(), go1 = do1.to_host();
                auto gst0 = dst0.to_host(), gst1 = dst1.to_host();
                auto gcs0 = dcs0.to_host(), gcs1 = dcs1.to_host();
                const bool ch_eq = (go0 == go1 && gst0 == gst1 && gcs0 == gcs1);
                const bool cs_eq = (gcs0 == ref_cs);
                const double eo = rel_l2_bf(go0, ref_o);
                const double es = rel_l2_f(gst0, ref_st);
                check(ch_eq && cs_eq && eo < 6e-3 && es < 2e-3, "flash gdp h5 bf16-out parity & chain");
                std::printf("  ok flash_gdp_h5_bf16 (N=%d,nt=%d) eo=%.2e es=%.2e cs=%d ch=%d\n",
                            N, nt, eo, es, (int)cs_eq, (int)ch_eq);
            }
        }
        if (k_upd->fini && inst5) k_upd->fini(inst5);
    }

    /* Part B: OOT nemo_gdp_chunk_k128_c64_bf16 parity (H=10, V=64, K=128, HN=3, M=256, dlb=-20)
     * across RADIANCE_NEMO_GDP_CHUNK_GVS=16 and GVS=8. */
    {
        ScopedEnv env_gvs("RADIANCE_NEMO_GDP_CHUNK_GVS");
        const int H = 10, M = 256;
        auto hq     = flash_rbf((size_t)M * H * K, -0.5f, 0.5f);
        auto hk     = flash_rbf((size_t)M * H * HN * K, -0.5f, 0.5f);
        auto hv     = flash_rbf((size_t)M * H * HN * V, -0.5f, 0.5f);
        auto hb     = flash_rbf((size_t)M * H * HN, -1.0f, 1.0f);
        auto halog  = flash_rf32(H, 0.5f, 1.8f);
        auto hdtb   = flash_rf32(H, 0.0f, 2.0f);
        auto hstate = flash_rf32((size_t)2 * H * V * K, -0.15f, 0.15f);
        std::vector<uint16_t> ha((size_t)M * H);
        int floored = 0, unfloored = 0;
        for (int t = 0; t < M; ++t) {
            for (int h = 0; h < H; ++h) {
                const bool trig = ((t + h) & 1) != 0;
                const uint16_t bv = f2bf(trig ? 16.0f : rndf(-3.0f, 0.2f));
                ha[(size_t)t * H + h] = bv;
                const float raw_g = -std::exp(halog[h]) * softplus20_(bf2f(bv) + hdtb[h]);
                if (raw_g < dlb) ++floored;
                else             ++unfloored;
            }
        }
        std::vector<int32_t> hsidx = { 0 }, hcu = { 0, M }, hinit = { 1 };

        /* CPU exact F32 sequential recurrence reference with decay_lower_bound=-20.0. */
        std::vector<float> ref_st = hstate;
        std::vector<uint16_t> ref_o((size_t)M * H * V, 0);
        for (int h = 0; h < H; ++h) {
            std::vector<float> S(V * K);
            std::memcpy(S.data(), ref_st.data() + (size_t)h * V * K, (size_t)V * K * sizeof(float));
            for (int t = 0; t < M; ++t) {
                const float gdec = std::fmax(-std::exp(halog[h]) * softplus20_(bf2f(ha[(size_t)t * H + h]) + hdtb[h]),
                                             dlb);
                const float alpha = std::exp(gdec);
                for (float& v : S) v *= alpha;
                for (int j = 0; j < HN; ++j) {
                    float kn[128], nrm = 0.0f;
                    for (int d = 0; d < K; ++d) {
                        kn[d] = bf2f(hk[((size_t)t * H * HN + h * HN + j) * K + d]);
                        nrm += kn[d] * kn[d];
                    }
                    const float inv = 1.0f / std::sqrt(nrm + l2_eps);
                    for (int d = 0; d < K; ++d) kn[d] *= inv;
                    const float bt = sigmoidf_(bf2f(hb[(size_t)t * H * HN + h * HN + j]));
                    for (int e = 0; e < V; ++e) {
                        float proj = 0.0f;
                        for (int d = 0; d < K; ++d) proj += S[(size_t)e * K + d] * kn[d];
                        const float u = bt * (bf2f(hv[((size_t)t * H * HN + h * HN + j) * V + e]) - proj);
                        for (int d = 0; d < K; ++d) S[(size_t)e * K + d] += u * kn[d];
                    }
                }
                float qn[128], qnrm = 0.0f;
                for (int d = 0; d < K; ++d) {
                    qn[d] = bf2f(hq[((size_t)t * H + h) * K + d]);
                    qnrm += qn[d] * qn[d];
                }
                const float qinv = scale / std::sqrt(qnrm + l2_eps);
                for (int d = 0; d < K; ++d) qn[d] *= qinv;
                for (int e = 0; e < V; ++e) {
                    float acc = 0.0f;
                    for (int d = 0; d < K; ++d) acc += S[(size_t)e * K + d] * qn[d];
                    ref_o[(size_t)t * H * V + h * V + e] = f2bf(acc);
                }
            }
            std::memcpy(ref_st.data() + (size_t)h * V * K, S.data(), (size_t)V * K * sizeof(float));
        }

        DevBuf<uint16_t> dq(hq), dk(hk), dv(hv), da(ha), db(hb);
        DevBuf<uint16_t> do16((size_t)M * H * V), do8((size_t)M * H * V), doa((size_t)M * H * V);
        DevBuf<float> dalog(halog), ddtb(hdtb), dst16(hstate), dst8(hstate), dsta(hstate);
        DevBuf<int32_t> dsidx(hsidx), dcu(hcu), dinit(hinit);
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("head_k", K), RAD_INT("head_v", V),
            RAD_INT("householder", HN), RAD_INT("chunk", 64),
            RAD_F64("scale", scale), RAD_F64("l2_eps", l2_eps),
            RAD_STR("dtype", "bf16"), RAD_F64("decay_lower_bound", dlb),
        };
        RadTensor ts_base[12] = {
            mk_t(dq.ptr, RAD_BF16, {M, H, K}), mk_t(dk.ptr, RAD_BF16, {M, H, HN, K}),
            mk_t(dv.ptr, RAD_BF16, {M, H, HN, V}), mk_t(da.ptr, RAD_BF16, {M, H}),
            mk_t(db.ptr, RAD_BF16, {M, H, HN}), mk_t(dalog.ptr, RAD_F32, {H}),
            mk_t(ddtb.ptr, RAD_F32, {H}), mk_t(dst16.ptr, RAD_F32, {2, H, V, K}),
            mk_t(dsidx.ptr, RAD_I32, {1, 1}), mk_t(dcu.ptr, RAD_I32, {2}),
            mk_t(dinit.ptr, RAD_I32, {1}), mk_t(do16.ptr, RAD_BF16, {M, H * V}),
        };
        RadArgs scr_a{ ts_base, 12, ps, 10, nullptr, 0, nullptr };
        const int64_t scr_bytes = k_chk->scratch ? k_chk->scratch(&scr_a) : 0;
        check(scr_bytes > 0, "nemo_gdp_chunk scratch > 0");
        DevBuf<uint8_t> dscr((size_t)(scr_bytes > 0 ? scr_bytes : 256));

        const char* gvs_modes[3] = { "16", "8", "auto" };
        for (int gi = 0; gi < 3; ++gi) {
            env_gvs.set(gvs_modes[gi]);
            RadTensor ts[12];
            std::memcpy(ts, ts_base, sizeof(ts));
            ts[7]  = mk_t(gi == 0 ? dst16.ptr : (gi == 1 ? dst8.ptr : dsta.ptr), RAD_F32, {2, H, V, K});
            ts[11] = mk_t(gi == 0 ? do16.ptr  : (gi == 1 ? do8.ptr  : doa.ptr),  RAD_BF16, {M, H * V});
            RadArgs a{ ts, 12, ps, 10, scr_bytes > 0 ? (void*)dscr.ptr : nullptr, scr_bytes, nullptr };
            check(k_chk->launch(&a, nullptr) == RAD_OK, "nemo_gdp_chunk launch");
        }
        HIPCHECK(hipDeviceSynchronize());

        auto go16 = do16.to_host(), go8 = do8.to_host(), goa = doa.to_host();
        auto gst16 = dst16.to_host(), gst8 = dst8.to_host(), gsta = dsta.to_host();
        const double eo16 = rel_l2_bf(go16, ref_o), eo8 = rel_l2_bf(go8, ref_o);
        const double es16 = rel_l2_f(gst16, ref_st), es8 = rel_l2_f(gst8, ref_st);
        const double gvs_eo = rel_l2_bf(go16, go8);
        const double gvs_es = rel_l2_f(gst16, gst8);
        const bool auto_eq = (goa == go8 && gsta == gst8);
        int gvs_ulp = 0;
        for (size_t i = 0; i < go16.size(); ++i)
            gvs_ulp = std::max(gvs_ulp, std::abs(flash_bf_ord(go16[i]) - flash_bf_ord(go8[i])));
        check(floored > 0 && unfloored > 0 && eo16 < 6e-3 && eo8 < 6e-3 &&
              es16 < 6e-3 && es8 < 6e-3 && gvs_eo < 2e-3 && gvs_ulp <= 1 && gvs_es < 1e-4 &&
              auto_eq,
              "flash nemo_gdp_chunk GVS=16/8/auto parity");
        std::printf("  ok flash_gdp_chunk (H=10,M=256,dlb=-20) eo16=%.2e eo8=%.2e gvs_eo=%.2e ulp=%d auto=%d\n",
                    eo16, eo8, gvs_eo, gvs_ulp, (int)auto_eq);
    }

    /* Part B2 (Issue #637): poisoned-scratch (0xFF / BF16 -NaN) tail-length parity across all 64
     * mod-64 residues (covering Lc = 1..64, specifically M % 64 == 43 -> Lc == 1) plus HALVES=1
     * (H=6) and multi-part nemo_gdp_scan3_prep_kernel (H=12, M=1323 = 43 mod 64). */
    {
        ScopedEnv env_gvs("RADIANCE_NEMO_GDP_CHUNK_GVS");
        struct TailCase { int H, M; };
        std::vector<TailCase> tcases;
        for (int m = 1; m <= 64; ++m) tcases.push_back({ 10, m });  /* all Lc=1..64 on HALVES=2 */
        tcases.push_back({  6,   43 });                            /* Lc=1 on HALVES=1 */
        tcases.push_back({ 12,   43 });                            /* Nano TP2 Lc=1 single-part */
        tcases.push_back({ 12, 1323 });                            /* Nano TP2 Lc=1 multi-part */

        double max_eo = 0.0, max_es = 0.0;
        for (const TailCase& tc : tcases) {
            const int H = tc.H, M = tc.M;
            auto hq     = flash_rbf((size_t)M * H * K, -0.5f, 0.5f);
            auto hk     = flash_rbf((size_t)M * H * HN * K, -0.5f, 0.5f);
            auto hv     = flash_rbf((size_t)M * H * HN * V, -0.5f, 0.5f);
            auto ha     = flash_rbf((size_t)M * H, -2.5f, 0.5f);
            auto hb     = flash_rbf((size_t)M * H * HN, -1.0f, 1.0f);
            auto halog  = flash_rf32(H, 0.5f, 1.5f);
            auto hdtb   = flash_rf32(H, 0.0f, 1.5f);
            auto hstate = flash_rf32((size_t)2 * H * V * K, -0.15f, 0.15f);
            std::vector<int32_t> hsidx = { 0 }, hcu = { 0, M }, hinit = { 1 };

            DevBuf<uint16_t> dq(hq), dk(hk), dv(hv), da(ha), db(hb);
            DevBuf<uint16_t> do16((size_t)M * H * V), do8((size_t)M * H * V);
            DevBuf<float> dalog(halog), ddtb(hdtb), dst16(hstate), dst8(hstate);
            DevBuf<int32_t> dsidx(hsidx), dcu(hcu), dinit(hinit);
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("head_k", K), RAD_INT("head_v", V),
                RAD_INT("householder", HN), RAD_INT("chunk", 64),
                RAD_F64("scale", scale), RAD_F64("l2_eps", l2_eps),
                RAD_STR("dtype", "bf16"), RAD_F64("decay_lower_bound", dlb),
            };
            RadTensor ts16[12] = {
                mk_t(dq.ptr, RAD_BF16, {M, H, K}), mk_t(dk.ptr, RAD_BF16, {M, H, HN, K}),
                mk_t(dv.ptr, RAD_BF16, {M, H, HN, V}), mk_t(da.ptr, RAD_BF16, {M, H}),
                mk_t(db.ptr, RAD_BF16, {M, H, HN}), mk_t(dalog.ptr, RAD_F32, {H}),
                mk_t(ddtb.ptr, RAD_F32, {H}), mk_t(dst16.ptr, RAD_F32, {2, H, V, K}),
                mk_t(dsidx.ptr, RAD_I32, {1, 1}), mk_t(dcu.ptr, RAD_I32, {2}),
                mk_t(dinit.ptr, RAD_I32, {1}), mk_t(do16.ptr, RAD_BF16, {M, H * V}),
            };
            RadArgs scr_a{ ts16, 12, ps, 10, nullptr, 0, nullptr };
            const int64_t scr_bytes = k_chk->scratch(&scr_a);
            check(scr_bytes > 0, "nemo_gdp_chunk tail scratch > 0");
            DevBuf<uint8_t> dscr((size_t)scr_bytes);

            /* Poison scratch with 0xFF (BF16/FP32 -NaN) ahead of both GVS=16 (scan3) and GVS=8. */
            HIPCHECK(hipMemset(dscr.ptr, 0xFF, (size_t)scr_bytes));
            env_gvs.set("16");
            RadArgs a16{ ts16, 12, ps, 10, (void*)dscr.ptr, scr_bytes, nullptr };
            check(k_chk->launch(&a16, nullptr) == RAD_OK, "nemo_gdp_chunk tail GVS=16 launch");

            RadTensor ts8[12];
            std::memcpy(ts8, ts16, sizeof(ts8));
            ts8[7]  = mk_t(dst8.ptr, RAD_F32, {2, H, V, K});
            ts8[11] = mk_t(do8.ptr,  RAD_BF16, {M, H * V});
            HIPCHECK(hipMemset(dscr.ptr, 0xFF, (size_t)scr_bytes));
            env_gvs.set("8");
            RadArgs a8{ ts8, 12, ps, 10, (void*)dscr.ptr, scr_bytes, nullptr };
            check(k_chk->launch(&a8, nullptr) == RAD_OK, "nemo_gdp_chunk tail GVS=8 launch");
            HIPCHECK(hipDeviceSynchronize());

            auto go16 = do16.to_host(), go8 = do8.to_host();
            auto gst16 = dst16.to_host(), gst8 = dst8.to_host();
            bool finite_ok = true;
            for (float v : gst16) if (!std::isfinite(v)) { finite_ok = false; break; }
            for (uint16_t w : go16) if (!std::isfinite(bf2f(w))) { finite_ok = false; break; }
            const double eo = rel_l2_bf(go16, go8);
            const double es = rel_l2_f(gst16, gst8);
            max_eo = std::max(max_eo, eo);
            max_es = std::max(max_es, es);
            check(finite_ok && eo < 3e-3 && es < 5e-4,
                  "nemo_gdp_chunk poisoned-scratch tail parity (issue #637)");
        }
        std::printf("  ok flash_gdp_chunk_tails (67 cases: M=1..64 + H=6/12 M=43,1323, 0xFF scratch) max_eo=%.2e max_es=%.2e\n",
                    max_eo, max_es);
    }

    /* Part C: Env-gated RADIANCE_NEMO_BENCH_GDP_CHUNK=1 timing sweep (GVS=16 vs GVS=8). */
    const char* bench = std::getenv("RADIANCE_NEMO_BENCH_GDP_CHUNK");
    if (bench && bench[0] == '1' && !bench[1]) {
        ScopedEnv env_gvs("RADIANCE_NEMO_GDP_CHUNK_GVS");
        struct BCase { int H, M; };
        const BCase bcases[] = {
            { 10, 2048 }, { 10, 4096 }, { 10, 8192 },
            {  5, 2048 }, {  5, 4096 },
        };
        for (const BCase& bc : bcases) {
            const int H = bc.H, M = bc.M;
            auto hq     = flash_rbf((size_t)M * H * K, -0.5f, 0.5f);
            auto hk     = flash_rbf((size_t)M * H * HN * K, -0.5f, 0.5f);
            auto hv     = flash_rbf((size_t)M * H * HN * V, -0.5f, 0.5f);
            auto ha     = flash_rbf((size_t)M * H, -2.0f, 4.0f);
            auto hb     = flash_rbf((size_t)M * H * HN, -1.0f, 1.0f);
            auto halog  = flash_rf32(H, 0.5f, 1.8f);
            auto hdtb   = flash_rf32(H, 0.0f, 2.0f);
            std::vector<float> hst((size_t)2 * H * V * K, 0.0f);
            std::vector<int32_t> hsidx = { 0 }, hcu = { 0, M }, hinit = { 0 };
            DevBuf<uint16_t> dq(hq), dk(hk), dv(hv), da(ha), db(hb), dout((size_t)M * H * V);
            DevBuf<float> dalog(halog), ddtb(hdtb), dst(hst);
            DevBuf<int32_t> dsidx(hsidx), dcu(hcu), dinit(hinit);
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("head_k", K), RAD_INT("head_v", V),
                RAD_INT("householder", HN), RAD_INT("chunk", 64),
                RAD_F64("scale", scale), RAD_F64("l2_eps", l2_eps),
                RAD_STR("dtype", "bf16"), RAD_F64("decay_lower_bound", dlb),
            };
            RadTensor ts[12] = {
                mk_t(dq.ptr, RAD_BF16, {M, H, K}), mk_t(dk.ptr, RAD_BF16, {M, H, HN, K}),
                mk_t(dv.ptr, RAD_BF16, {M, H, HN, V}), mk_t(da.ptr, RAD_BF16, {M, H}),
                mk_t(db.ptr, RAD_BF16, {M, H, HN}), mk_t(dalog.ptr, RAD_F32, {H}),
                mk_t(ddtb.ptr, RAD_F32, {H}), mk_t(dst.ptr, RAD_F32, {2, H, V, K}),
                mk_t(dsidx.ptr, RAD_I32, {1, 1}), mk_t(dcu.ptr, RAD_I32, {2}),
                mk_t(dinit.ptr, RAD_I32, {1}), mk_t(dout.ptr, RAD_BF16, {M, H * V}),
            };
            RadArgs scr_a{ ts, 12, ps, 10, nullptr, 0, nullptr };
            const int64_t scr_bytes = k_chk->scratch ? k_chk->scratch(&scr_a) : 0;
            DevBuf<uint8_t> dscr((size_t)(scr_bytes > 0 ? scr_bytes : 256));
            RadArgs a{ ts, 12, ps, 10, scr_bytes > 0 ? (void*)dscr.ptr : nullptr, scr_bytes, nullptr };
            for (int gvs : {16, 8}) {
                env_gvs.set(gvs == 16 ? "16" : "8");
                const float us = time_gpu_us([&] {
                    check(k_chk->launch(&a, nullptr) == RAD_OK, "bench gdp_chunk launch");
                }, 3, 20);
                std::printf("BENCH gdp_chunk H=%2d V=64 HN=3 M=%4d gvs=%2d | us=%.2f | us_per_tok=%.4f | scr_MB=%.1f\n",
                            H, M, gvs, us, us / (float)M, (double)scr_bytes / 1e6);
            }
        }
    }
}

/* F11. Flash-422B kpar2 pre-wait weight preload & KW=2/3 parity (g=128 + K=5632 g=256 + IQ8R). */
void test_gemm_i8a8_kpar2_iq8r_parity(int n_k, const RadKernelInfo* (*ka)(int)) {
    ScopedEnv env_blk("RADIANCE_NEMO_KPAR2_BLOCKS");
    ScopedEnv env_pre("RADIANCE_NEMO_I8KPAR2_PRELOAD");
    ScopedEnv env_kw("RADIANCE_NEMO_KPAR2_KW");
    const char* env_iq = std::getenv("RADIANCE_NEMO_I8KPAR2_IQ8R");
    const bool test_iq8r = !(env_iq && env_iq[0] == '0' && !env_iq[1]);
    const bool allow_iq8r_launch = test_iq8r;

    auto run_shape = [&](const RadKernelInfo* k, int N, int K, int grp, int M, int blk,
                         const char* tag, int kw_alt = 0) {
        if (!k || !k->layout || !k->relayout) return;
        if (blk == 0) env_blk.unset();
        else          env_blk.set(blk == 64 ? "64" : "128");
        env_kw.unset();
        const int nkb = K / grp;

        RadEncoding enc;
        rad_enc_clear(&enc);
        rad_enc_copy_str(enc.scheme, "affine");
        rad_enc_copy_str(enc.transform, "fwht128");
        rad_enc_add_plane(&enc, "codes", RAD_I8, 1, 1);
        if (grp == 256) {
            rad_enc_add_plane(&enc, "scale", RAD_U8, 1, 256);
            rad_enc_add_plane(&enc, "scale.1", RAD_BF16, 1, 0);
        } else {
            rad_enc_add_plane(&enc, "scale", RAD_BF16, 1, 128);
        }

        std::vector<int8_t> hw((size_t)N * K), ha((size_t)M * K);
        std::vector<uint8_t> hs_u8((size_t)N * nkb);
        std::vector<uint16_t> hs_bf((size_t)N * (grp == 256 ? 1 : nkb));
        std::vector<float> ws_eff((size_t)N * nkb);
        auto has = flash_rf32((size_t)M * nkb, 0.005f, 0.025f);
        for (auto& v : hw) v = (int8_t)std::clamp((int)std::lrintf(rndf(-90.0f, 90.0f)), -127, 127);
        for (auto& v : ha) v = (int8_t)std::clamp((int)std::lrintf(rndf(-90.0f, 90.0f)), -127, 127);
        if (grp == 256) {
            for (size_t i = 0; i < hs_u8.size(); ++i) hs_u8[i] = (uint8_t)(1 + (int)(i % 63));
            for (size_t i = 0; i < hs_bf.size(); ++i) hs_bf[i] = f2bf(rndf(0.0002f, 0.0008f));
            for (int r = 0; r < N; ++r)
                for (int g = 0; g < nkb; ++g)
                    ws_eff[(size_t)r * nkb + g] = bf2f(f2bf((float)hs_u8[(size_t)r * nkb + g] * bf2f(hs_bf[r])));
        } else {
            for (size_t i = 0; i < hs_bf.size(); ++i) {
                hs_bf[i] = f2bf(rndf(0.002f, 0.015f));
                ws_eff[i] = bf2f(hs_bf[i]);
            }
        }

        RadParam lp[] = { RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", grp), RAD_STR("dtype", "i8a8h") };
        const int sel_w = 0, sel_s[2] = { 1, 2 };
        RadTensor pl_w = mk_t(hw.data(), RAD_I8, {N, K});
        RadTensor pl_s[2] = {
            mk_t(grp == 256 ? (void*)hs_u8.data() : (void*)hs_bf.data(),
                 grp == 256 ? RAD_U8 : RAD_BF16, {N, nkb}),
            mk_t(hs_bf.data(), RAD_BF16, {N, 1}),
        };
        RadLayout lw{}, ls{};
        check(k->layout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, &lw) == RAD_OK, "kpar2 preload layout w");
        check(k->layout(lp, 4, 3, &enc, sel_s, pl_s, grp == 256 ? 2 : 1, &ls) == RAD_OK, "kpar2 preload layout s");
        std::vector<uint8_t> pw((size_t)lw.bytes);
        std::vector<uint16_t> ps((size_t)(ls.bytes / 2));
        check(k->relayout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, pw.data(), lw.bytes) == RAD_OK, "kpar2 preload rel w");
        check(k->relayout(lp, 4, 3, &enc, sel_s, pl_s, grp == 256 ? 2 : 1, ps.data(), ls.bytes) == RAD_OK, "kpar2 preload rel s");

        DevBuf<uint8_t> dw(pw);
        DevBuf<uint16_t> dws(ps), dy_c0((size_t)M * N), dy_c1p0((size_t)M * N), dy_c1p1((size_t)M * N);
        DevBuf<int8_t> da(ha);
        DevBuf<float> das(has);

        auto launch_one = [&](int ch, int pre, uint16_t* dst) {
            env_pre.set(pre ? "1" : "0");
            RadTensor ts[] = {
                mk_t(da.ptr, RAD_I8, {M, K}), mk_t(das.ptr, RAD_F32, {M, nkb}),
                mk_t(dw.ptr, RAD_I8, {N, K}), mk_t(dws.ptr, RAD_BF16, {N, nkb}),
                mk_t(dst, RAD_BF16, {M, N}),
            };
            RadParam pr[] = {
                RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                RAD_INT("group", grp), RAD_STR("dtype", "i8a8h"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 5, pr, 6, nullptr, 0, nullptr };
            check(k->launch(&a, nullptr) == RAD_OK, "kpar2 preload launch");
        };
        launch_one(0, 0, dy_c0.ptr);
        launch_one(1, 0, dy_c1p0.ptr);
        launch_one(1, 1, dy_c1p1.ptr);
        HIPCHECK(hipDeviceSynchronize());

        auto g0 = dy_c0.to_host(), g10 = dy_c1p0.to_host(), g11 = dy_c1p1.to_host();
        const bool ch_eq = (g0 == g10);
        const bool pre_eq = (g10 == g11);
        float max_rel = 0.0f;
        const int row_offs[] = { 0, 1, 15, 16, 31 };
        const int m_chk[2] = { 0, M - 1 };
        const int nm = (M > 1) ? 2 : 1;
        for (int mi = 0; mi < nm; ++mi) {
            const int m = m_chk[mi];
            for (int r0 = 0; r0 < N; r0 += 64) {
                for (int off : row_offs) {
                    const int r = r0 + off;
                    if (r >= N) continue;
                    double acc64 = 0.0;
                    for (int g = 0; g < nkb; ++g) {
                        int32_t isum = 0;
                        for (int j = 0; j < grp; ++j)
                            isum += (int32_t)hw[(size_t)r * K + g * grp + j] *
                                    (int32_t)ha[(size_t)m * K + g * grp + j];
                        acc64 += (double)isum * (double)ws_eff[(size_t)r * nkb + g] *
                                 (double)has[(size_t)m * nkb + g];
                    }
                    const float got = bf2f(g11[(size_t)m * N + r]);
                    max_rel = std::max(max_rel, std::fabs(got - (float)acc64) / std::max(1.0f, std::fabs((float)acc64)));
                }
            }
        }
        bool alt_ok = true;
        float kw_rel = 0.0f;
        if (kw_alt > 0) {
            char kw_buf[8];
            std::snprintf(kw_buf, sizeof(kw_buf), "%d", kw_alt);
            env_kw.set(kw_buf);
            launch_one(0, 0, dy_c0.ptr);
            launch_one(1, 0, dy_c1p0.ptr);
            launch_one(1, 1, dy_c1p1.ptr);
            HIPCHECK(hipDeviceSynchronize());
            auto a0 = dy_c0.to_host(), a10 = dy_c1p0.to_host(), a11 = dy_c1p1.to_host();
            const bool alt_ch = (a0 == a10);
            const bool alt_pre = (a10 == a11);
            for (size_t i = 0; i < g11.size(); ++i) {
                const float fa = bf2f(a11[i]), fb = bf2f(g11[i]);
                kw_rel = std::max(kw_rel, std::fabs(fa - fb) / std::max(1.0f, std::fabs(fb)));
            }
            alt_ok = alt_ch && alt_pre && kw_rel < 2e-2f;
            env_kw.unset();
        }
        check(ch_eq && pre_eq && max_rel < 2e-2f && alt_ok, "kpar2 preload, KW & chain parity");
        std::printf("  ok %-26s (M=%d,g=%3d,blk=%3d,kw_alt=%d) rel=%.2e kw_rel=%.2e ch_eq=%d pre_eq=%d\n",
                    tag, M, grp, blk, kw_alt, max_rel, kw_rel, (int)ch_eq, (int)pre_eq);
    };

    /* Default parity: N=5632 K=640 g=128 (M=1,4,8; blk=64 & 128), plus N=896 (idle-block path),
     * N=1536 (q_pairs=0, rem>grid path, KW=2 override), and K=5632 g=256 (ngrp=22 auto KW=2 vs KW=3). */
    const RadKernelInfo* k5632 = find_kernel(n_k, ka, "nemo_gemm_i8a8_kpar2_n5632_k640");
    if (k5632) {
        for (int M : {1, 4, 8}) {
            run_shape(k5632, 5632, 640, 128, M, 128, "kpar2_n5632_k640");
            if (M == 4) run_shape(k5632, 5632, 640, 128, M, 64, "kpar2_n5632_k640");
        }
        if (allow_iq8r_launch) {
            for (int M : {1, 4, 8}) {
                run_shape(k5632, 5632, 5632, 256, M, 128, "kpar2_kw2_5632x5632", 3);
                if (M == 4) run_shape(k5632, 5632, 5632, 256, M, 64, "kpar2_kw2_5632x5632", 3);
            }
            for (int M : {1, 4})
                run_shape(k5632, 1536, 5632, 256, M, 64, "kpar2_kw2_1536x5632", 3);
        }
    }
    if (auto* k896 = find_kernel(n_k, ka, "nemo_gemm_i8a8_kpar2_ext_n896"))
        run_shape(k896, 896, 5632, 128, 4, 64, "kpar2_idle_n896_k5632", 2);
    if (auto* k1536 = find_kernel(n_k, ka, "nemo_gemm_i8a8_kpar2_ext_n1536"))
        run_shape(k1536, 1536, 5632, 128, 4, 64, "kpar2_rem_n1536_k5632", 2);

    /* Default-ON IQ8R parity (includes ngrp=22 KW=4 and clean grid=N/32 for N=1536/1792). */
    if (test_iq8r) {
        struct IqCase { const char* row; int N, K, kw_alt; const char* tag; };
        const IqCase iq_cases[] = {
            { "nemo_gemm_i8a8_kpar2_iq8r_p2",    5632, 5632, 2, "kpar2_iq8r_5632x5632" },
            { "nemo_gemm_i8a8_kpar2_iq8r_n1536", 1536, 5632, 3, "kpar2_iq8r_1536x5632" },
            { "nemo_gemm_i8a8_kpar2_iq8r_n1792", 1792, 5632, 2, "kpar2_iq8r_1792x5632" },
            { "nemo_gemm_i8a8_kpar2_iq8r_p2",    5632, 2048, 0, "kpar2_iq8r_5632x2048" },
            { "nemo_gemm_i8a8_kpar2_iq8r_p2",    5632, 1792, 0, "kpar2_iq8r_5632x1792" },
        };
        for (const IqCase& c : iq_cases) {
            const RadKernelInfo* k = find_kernel(n_k, ka, c.row);
            if (!k) continue;
            for (int M : {1, 4, 8}) {
                run_shape(k, c.N, c.K, 256, M, 0, c.tag, c.kw_alt);
                if (M == 4 && c.N >= 2048) run_shape(k, c.N, c.K, 256, M, 64, c.tag, c.kw_alt);
            }
        }
    }
}

/* F12. Env-gated RADIANCE_NEMO_BENCH_KPAR2=1 L2-cold (> 64 MiB rotating buffers) A/B sweep. */
void test_kpar2_bench(int n_k, const RadKernelInfo* (*ka)(int)) {
    const char* bench = std::getenv("RADIANCE_NEMO_BENCH_KPAR2");
    if (!bench || bench[0] != '1' || bench[1] != '\0') return;

    const RadKernelInfo* k = find_kernel(n_k, ka, "nemo_gemm_i8a8_kpar2_n5632_k640");
    if (!k) return;

    ScopedEnv env_blk("RADIANCE_NEMO_KPAR2_BLOCKS");
    ScopedEnv env_pre("RADIANCE_NEMO_I8KPAR2_PRELOAD");
    ScopedEnv env_kw("RADIANCE_NEMO_KPAR2_KW");

    struct Shape { int N, K, grp; };
    const Shape shapes[] = {
        { 5632,  640, 128 },
        { 5632, 5632, 256 },
        { 1536, 5632, 256 },
        { 5632, 2048, 256 },
        { 5632, 1792, 256 },
    };

    for (const Shape& sh : shapes) {
        const int N = sh.N, K = sh.K, grp = sh.grp, nkb = K / grp;
        const size_t w_bytes   = (size_t)N * (size_t)K;
        const size_t ws_elems  = (size_t)N * (size_t)nkb;
        const size_t w_stride  = (w_bytes + 255u) & ~size_t(255u);
        const size_t ws_stride = (ws_elems + 127u) & ~size_t(127u);
        const size_t slot_b    = w_stride + ws_stride * sizeof(uint16_t);
        const size_t cold_b    = 72ull * 1024ull * 1024ull; /* > 64 MiB L2/Infinity Cache */
        const int n_slots      = std::max(3, (int)((cold_b + slot_b - 1) / slot_b));

        DevBuf<uint8_t>  dw_ring((size_t)n_slots * w_stride);
        DevBuf<uint16_t> dws_ring((size_t)n_slots * ws_stride);
        HIPCHECK(hipMemset(dw_ring.ptr,  0x2a, (size_t)n_slots * w_stride));
        HIPCHECK(hipMemset(dws_ring.ptr, 0x3c, (size_t)n_slots * ws_stride * sizeof(uint16_t)));

        const int max_m = 8;
        DevBuf<int8_t>   da((size_t)max_m * K);
        DevBuf<float>    das((size_t)max_m * nkb);
        DevBuf<uint16_t> dy((size_t)max_m * N);
        HIPCHECK(hipMemset(da.ptr, 0x11, (size_t)max_m * K));
        std::vector<float> has((size_t)max_m * nkb, 0.01f);
        das.from_host(has);

        const int iters = std::max(40, n_slots * 4);
        const int kw_list[2] = { (nkb == 22) ? 2 : 0, (nkb == 22) ? 3 : -1 };
        for (int M : {1, 4, 8}) {
            const double bytes = (double)w_bytes + (double)ws_elems * 2.0 +
                                 (double)M * K + (double)M * nkb * 4.0 + (double)M * N * 2.0;
            for (int blk : {64, 128}) {
                env_blk.set(blk == 64 ? "64" : "128");
                for (int kw_val : kw_list) {
                    if (kw_val < 0) continue;
                    if (kw_val == 0) env_kw.unset();
                    else             env_kw.set(kw_val == 2 ? "2" : "3");
                    for (int pre : {0, 1}) {
                        env_pre.set(pre ? "1" : "0");
                        for (int ch : {0, 1}) {
                            RadParam pr[] = {
                                RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                                RAD_INT("group", grp), RAD_STR("dtype", "i8a8h"), RAD_INT("chain", ch),
                            };
                            int slot = 0;
                            auto step = [&] {
                                const int s = slot;
                                slot = (slot + 1 == n_slots) ? 0 : (slot + 1);
                                RadTensor ts[] = {
                                    mk_t(da.ptr, RAD_I8, {M, K}),
                                    mk_t(das.ptr, RAD_F32, {M, nkb}),
                                    mk_t(dw_ring.ptr + (size_t)s * w_stride, RAD_I8, {N, K}),
                                    mk_t(dws_ring.ptr + (size_t)s * ws_stride, RAD_BF16, {N, nkb}),
                                    mk_t(dy.ptr, RAD_BF16, {M, N}),
                                };
                                RadArgs a{ ts, 5, pr, 6, nullptr, 0, nullptr };
                                check(k->launch(&a, nullptr) == RAD_OK, "bench kpar2 launch");
                            };
                            const float us = time_gpu_us(step, n_slots, iters);
                            const double eff_gbs = (us > 0.0f) ? (bytes / ((double)us * 1e3)) : 0.0;
                            std::printf("BENCH kpar2 N=%d K=%d g=%d M=%d blk=%d kw=%d pre=%d ch=%d | us=%.2f | eff_GBs=%.1f\n",
                                        N, K, grp, M, blk, kw_val, pre, ch, us, eff_gbs);
                        }
                    }
                }
            }
        }
    }
}

/* ====================================================== Nano-95B Parity & Microbench */

/* N1. GDP Split-V (VS in {1,4,8}, H=12 TP2 & H=6 TP4, g=128/256, bounded & unbounded)
 * plus env-gated RADIANCE_NEMO_BENCH_GDP_VS=1 L2-cold rotating-state A/B microbench. */
void test_nano_gdp_splitv(const RadKernelInfo* k_upd) {
    check(k_upd != nullptr, "nano gdp_update_rsplit row present");
    if (!k_upd) return;

    auto rel_l2_bf = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double fa = bf2f(a[i]), fb = bf2f(b[i]), d = fa - fb;
            num += d * d; den += fb * fb;
        }
        return std::sqrt(num / std::max(1e-12, den));
    };
    auto rel_l2_f = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double)a[i] - (double)b[i];
            num += d * d; den += (double)b[i] * (double)b[i];
        }
        return std::sqrt(num / std::max(1e-12, den));
    };

    ScopedEnv env_vs("RADIANCE_NEMO_GDP_VS");
    void* inst = nullptr;
    if (k_upd->init) check(k_upd->init(nullptr, 0, 0, 1, &inst) == RAD_OK && inst != nullptr,
                           "nano gdp_splitv init");

    const int K = 128, V = 64, HN = 3, K_in = 256, cslen = 8, width = 6;
    const float scale = 1.0f / std::sqrt((float)K), l2_eps = 1e-6f, norm_eps = 1e-5f;
    const float dlb = -20.0f;
    const int R = 1 + HN * (K + V + 1);

    struct GdpCase { int H, grp, M_seq, N; bool bounded; };
    const GdpCase cases[] = {
        { 12, 128, 1, 1, false },
        { 12, 128, 4, 1, false },
        { 12, 128, 4, 2, true  },
        { 12, 256, 4, 1, false },
        { 12, 256, 1, 2, true  },
        { 10, 128, 1, 1, false },
        { 10, 128, 4, 1, false },
        { 10, 128, 8, 1, true  },
        {  6, 128, 1, 1, false },
        {  6, 128, 4, 1, false },
        {  6, 128, 4, 2, true  },
    };

    for (const GdpCase& cs : cases) {
        const int H = cs.H, grp = cs.grp, M_seq = cs.M_seq, N = cs.N;
        const int T = N * M_seq;
        const int qd = H * K, kd = H * HN * K, vd = H * HN * V, conv_dim = qd + kd + vd;
        const int zd = H * V, in_w = conv_dim + zd, ng = zd / grp;
        const int slots = 2 * N + 2, cslots = N + 2;

        auto hin_raw = flash_rbf((size_t)T * in_w, -0.7f, 0.7f);
        auto hin_x   = flash_rbf((size_t)T * K_in, -0.2f, 0.2f);
        auto hab_w   = flash_rbf((size_t)(H + H * HN) * K_in, -0.2f, 0.2f);
        auto hcw     = flash_rbf((size_t)conv_dim * 4, -0.4f, 0.4f);
        auto hcs     = flash_rbf((size_t)cslots * conv_dim * cslen, -0.4f, 0.4f);
        auto halog   = flash_rf32(H, 0.4f, 1.6f);
        auto hdtb    = flash_rf32(H, 0.0f, 1.5f);
        auto hgain   = flash_rf32(zd, 0.5f, 1.5f);
        auto hstate  = flash_rf32((size_t)slots * H * V * K, -0.15f, 0.15f);

        if (cs.bounded) {
            for (int t = 0; t < T; ++t)
                for (int d = 0; d < 16; ++d) hin_x[(size_t)t * K_in + d] = f2bf(1.0f);
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < 16; ++d)
                    hab_w[(size_t)h * K_in + d] = f2bf((h & 1) ? 2.0f : -0.35f);
        }

        std::vector<int32_t> hcu(N + 1, 0), hidx((size_t)N * width, 0);
        std::vector<int32_t> hacc(N, 1), hinit(N, 1), hcidx(N, 0);
        for (int s = 0; s < N; ++s) {
            hcu[s + 1] = (s + 1) * M_seq;
            hidx[(size_t)s * width + 0] = 2 * s;
            hidx[(size_t)s * width + 3] = 2 * s + 1;
            hacc[s]  = (M_seq == 1) ? 1 : (1 + (s % 4));
            hinit[s] = (N > 1 && s == 1) ? 0 : 1;
            hcidx[s] = cslots - 1 - s;
            std::fill(hstate.begin() + (size_t)(2 * s + 1) * H * V * K,
                      hstate.begin() + (size_t)(2 * s + 2) * H * V * K, 0.0f);
            if (s == 0) {
                for (int h = 0; h < H; ++h) {
                    float* rb = hstate.data() + ((size_t)(2 * s + 1) * H + h) * V * K;
                    rb[0] = -0.22f;
                    for (int j = 0; j < HN; ++j) {
                        float* kb = rb + 1 + j * (K + V + 1);
                        for (int d = 0; d < K; ++d) kb[d] = (d == j) ? 0.5f : 0.0f;
                        for (int e = 0; e < V; ++e) kb[K + e] = 0.1f * (float)((e + j) % 5 - 2);
                        kb[K + V] = 0.4f;
                    }
                }
            }
        }

        /* CPU reference matching fused 22-operand GDP with optional decay_lower_bound. */
        std::vector<float> ref_st = hstate;
        std::vector<uint16_t> ref_cs = hcs;
        std::vector<uint16_t> ref_o((size_t)T * zd, 0);
        for (int s = 0; s < N; ++s) {
            const int b0 = hcu[s], e0 = hcu[s + 1], slen = e0 - b0;
            const int anc = hidx[(size_t)s * width + 0];
            const int fac = hidx[(size_t)s * width + 3];
            const int csl = hcidx[s];
            const bool warm = (hinit[s] != 0);
            const int coff = hacc[s] - 1;

            std::vector<float> conv_out((size_t)slen * conv_dim, 0.0f);
            for (int c = 0; c < conv_dim; ++c) {
                const size_t cbase = ((size_t)csl * conv_dim + c) * cslen;
                const uint16_t h1_u = warm ? ref_cs[cbase + coff + 1] : 0u;
                const uint16_t h2_u = warm ? ref_cs[cbase + coff + 2] : 0u;
                float h0 = warm ? bf2f(ref_cs[cbase + coff + 0]) : 0.0f;
                float h1 = bf2f(h1_u), h2 = bf2f(h2_u);
                const float w0 = bf2f(hcw[(size_t)c * 4 + 0]);
                const float w1 = bf2f(hcw[(size_t)c * 4 + 1]);
                const float w2 = bf2f(hcw[(size_t)c * 4 + 2]);
                const float w3 = bf2f(hcw[(size_t)c * 4 + 3]);
                for (int ti = 0; ti < slen; ++ti) {
                    const float x3 = bf2f(hin_raw[(size_t)(b0 + ti) * in_w + c]);
                    conv_out[(size_t)ti * conv_dim + c] = bf2f(f2bf(siluf_(h0 * w0 + h1 * w1 + h2 * w2 + x3 * w3)));
                    h0 = h1; h1 = h2; h2 = x3;
                }
                ref_cs[cbase + 0] = h1_u;
                ref_cs[cbase + 1] = h2_u;
                for (int ti = 0; ti < slen && 2 + ti < cslen; ++ti)
                    ref_cs[cbase + 2 + ti] = hin_raw[(size_t)(b0 + ti) * in_w + c];
            }

            auto dot_ab = [&](int t, int row) -> float {
                float acc_d = 0.0f;
                for (int d = 0; d < K_in; ++d)
                    acc_d += bf2f(hin_x[(size_t)t * K_in + d]) * bf2f(hab_w[(size_t)row * K_in + d]);
                return bf2f(f2bf(acc_d));
            };

            for (int h = 0; h < H; ++h) {
                std::vector<float> S((size_t)V * K, 0.0f);
                float* anc_p = ref_st.data() + ((size_t)anc * H + h) * V * K;
                float* fac_p = ref_st.data() + ((size_t)fac * H + h) * V * K;
                if (warm) {
                    std::memcpy(S.data(), anc_p, (size_t)V * K * sizeof(float));
                    for (int i = 0; i < hacc[s]; ++i) {
                        const float* rb = fac_p + (size_t)i * R;
                        const float alpha = std::exp(rb[0]);
                        for (float& v : S) v *= alpha;
                        for (int j = 0; j < HN; ++j) {
                            const float* kb = rb + 1 + j * (K + V + 1);
                            const float bt = kb[K + V];
                            for (int e = 0; e < V; ++e) {
                                float pred = 0.0f;
                                for (int d = 0; d < K; ++d) pred += S[(size_t)e * K + d] * kb[d];
                                const float u = bt * (kb[K + e] - pred);
                                for (int d = 0; d < K; ++d) S[(size_t)e * K + d] += u * kb[d];
                            }
                        }
                    }
                }
                std::memcpy(anc_p, S.data(), (size_t)V * K * sizeof(float));
                for (int ti = 0; ti < slen; ++ti) {
                    const int t = b0 + ti;
                    float* rb = fac_p + (size_t)ti * R;
                    const float av = dot_ab(t, h);
                    const float raw_g = -std::exp(halog[h]) * softplus20_(av + hdtb[h]);
                    const float gdec = cs.bounded ? std::fmax(raw_g, dlb) : raw_g;
                    rb[0] = gdec;
                    const float alpha = std::exp(gdec);
                    for (float& v : S) v *= alpha;
                    for (int j = 0; j < HN; ++j) {
                        float kn[128], nrm = 0.0f;
                        const float* kc = conv_out.data() + (size_t)ti * conv_dim + qd + (h * HN + j) * K;
                        const float* vc = conv_out.data() + (size_t)ti * conv_dim + qd + kd + (h * HN + j) * V;
                        for (int d = 0; d < K; ++d) { kn[d] = kc[d]; nrm += kn[d] * kn[d]; }
                        const float inv = 1.0f / std::sqrt(nrm + l2_eps);
                        for (int d = 0; d < K; ++d) kn[d] *= inv;
                        const float bt = sigmoidf_(dot_ab(t, H + h * HN + j));
                        float* kb = rb + 1 + j * (K + V + 1);
                        for (int d = 0; d < K; ++d) kb[d] = kn[d];
                        for (int e = 0; e < V; ++e) kb[K + e] = vc[e];
                        kb[K + V] = bt;
                        for (int e = 0; e < V; ++e) {
                            float pred = 0.0f;
                            for (int d = 0; d < K; ++d) pred += S[(size_t)e * K + d] * kn[d];
                            const float u = bt * (vc[e] - pred);
                            for (int d = 0; d < K; ++d) S[(size_t)e * K + d] += u * kn[d];
                        }
                    }
                    float qn[128], qnrm = 0.0f;
                    const float* qc = conv_out.data() + (size_t)ti * conv_dim + h * K;
                    for (int d = 0; d < K; ++d) { qn[d] = qc[d]; qnrm += qn[d] * qn[d]; }
                    const float qinv = scale / std::sqrt(qnrm + l2_eps);
                    for (int d = 0; d < K; ++d) qn[d] *= qinv;
                    float u_gate[64], ss2 = 0.0f;
                    for (int e = 0; e < V; ++e) {
                        float acc_o = 0.0f;
                        for (int d = 0; d < K; ++d) acc_o += S[(size_t)e * K + d] * qn[d];
                        const float ov = bf2f(f2bf(acc_o));
                        const float zv = bf2f(hin_raw[(size_t)t * in_w + conv_dim + h * V + e]);
                        u_gate[e] = (zv * sigmoidf_(zv)) * ov;
                        ss2 += u_gate[e] * u_gate[e];
                    }
                    const float rs = 1.0f / std::sqrt(ss2 / (float)V + norm_eps);
                    for (int e = 0; e < V; ++e)
                        ref_o[(size_t)t * zd + h * V + e] = f2bf(u_gate[e] * rs * hgain[h * V + e]);
                }
            }
        }
        std::vector<float> ref_of((size_t)T * zd);
        for (size_t i = 0; i < ref_o.size(); ++i) ref_of[i] = bf2f(ref_o[i]);
        std::vector<int8_t> ref_oq;
        std::vector<float> ref_os;
        ref_had_quant_i8g(ref_of, T, zd, grp, ref_oq, ref_os);

        DevBuf<uint16_t> din(hin_raw), dinx(hin_x), dabw(hab_w), dcw(hcw);
        DevBuf<float> dalog(halog), ddtb(hdtb), dgw(hgain);
        DevBuf<int32_t> didx(hidx), dcu(hcu), dacc(hacc), dinit(hinit), dcidx(hcidx);

        struct VsOut {
            std::vector<uint16_t> o, cs;
            std::vector<float> st, os;
            std::vector<int8_t> oq;
        };
        VsOut vs1_out;
        for (int vs : {1, 4, 8, 0}) {
            if (vs == 0) env_vs.unset();
            else         env_vs.set(vs == 1 ? "1" : (vs == 4 ? "4" : "8"));
            DevBuf<uint16_t> dcs0(hcs), dcs1(hcs), do0((size_t)T * zd), do1((size_t)T * zd);
            DevBuf<float> dst0(hstate), dst1(hstate), dos0((size_t)T * ng), dos1((size_t)T * ng);
            DevBuf<int8_t> doq0((size_t)T * zd), doq1((size_t)T * zd);

            for (int ch : {0, 1}) {
                RadTensor ts[22] = {
                    mk_ts(din.ptr,              RAD_BF16, {T, H, K},     {in_w, K, 1}),
                    mk_ts(din.ptr + qd,         RAD_BF16, {T, H, HN, K}, {in_w, HN * K, K, 1}),
                    mk_ts(din.ptr + qd + kd,    RAD_BF16, {T, H, HN, V}, {in_w, HN * V, V, 1}),
                    mk_none(), mk_none(),
                    mk_t(dalog.ptr, RAD_F32, {H}), mk_t(ddtb.ptr, RAD_F32, {H}),
                    mk_t(ch ? dst1.ptr : dst0.ptr, RAD_F32, {slots, H, V, K}),
                    mk_t(didx.ptr, RAD_I32, {N, width}), mk_t(dcu.ptr, RAD_I32, {N + 1}),
                    mk_t(dacc.ptr, RAD_I32, {N}), mk_t(dinit.ptr, RAD_I32, {N}),
                    mk_t(ch ? do1.ptr : do0.ptr, RAD_BF16, {T, zd}),
                    mk_t(dcw.ptr, RAD_BF16, {conv_dim, 4}),
                    mk_t(ch ? dcs1.ptr : dcs0.ptr, RAD_BF16, {cslots, conv_dim, cslen}),
                    mk_t(dcidx.ptr, RAD_I32, {N}),
                    mk_t(dinx.ptr, RAD_BF16, {T, K_in}),
                    mk_t(dabw.ptr, RAD_BF16, {H + H * HN, K_in}),
                    mk_ts(din.ptr + conv_dim, RAD_BF16, {T, zd}, {in_w, 1}),
                    mk_t(dgw.ptr, RAD_F32, {zd}),
                    mk_t(ch ? doq1.ptr : doq0.ptr, RAD_I8, {T, zd}),
                    mk_t(ch ? dos1.ptr : dos0.ptr, RAD_F32, {T, ng}),
                };
                std::vector<RadParam> ps = {
                    RAD_INT("M", T), RAD_INT("heads", H), RAD_INT("head_k", K),
                    RAD_INT("head_v", V), RAD_INT("householder", HN),
                    RAD_F64("scale", scale), RAD_F64("l2_eps", l2_eps),
                    RAD_STR("mode", "verify"), RAD_STR("dtype", "bf16"),
                    RAD_STR("state_form", "anchor"), RAD_F64("norm_eps", norm_eps),
                    RAD_INT("chain", ch),
                };
                if (cs.bounded) ps.push_back(RAD_F64("decay_lower_bound", dlb));
                RadArgs a{ ts, 22, ps.data(), (int)ps.size(), nullptr, 0, inst };
                check(k_upd->launch(&a, nullptr) == RAD_OK, "nano gdp splitv launch");
            }
            HIPCHECK(hipDeviceSynchronize());
            auto go0 = do0.to_host(),   go1 = do1.to_host();
            auto gst0 = dst0.to_host(), gst1 = dst1.to_host();
            auto gcs0 = dcs0.to_host(), gcs1 = dcs1.to_host();
            auto goq0 = doq0.to_host(), goq1 = doq1.to_host();
            auto gos0 = dos0.to_host(), gos1 = dos1.to_host();
            const bool ch_eq = (go0 == go1 && gst0 == gst1 && gcs0 == gcs1 &&
                                goq0 == goq1 && gos0 == gos1);
            const bool cs_eq = (gcs0 == ref_cs);
            const double eo = rel_l2_bf(go0, ref_o);
            const double es = rel_l2_f(gst0, ref_st);
            int md_q = 0; float ms_r = 0.0f;
            flash_check_q8(goq0, gos0, ref_oq, ref_os, md_q, ms_r);
            bool vs_match = true;
            if (vs == 1) {
                vs1_out = { go0, gcs0, gst0, gos0, goq0 };
            } else {
                int md_vs = 0; float ms_vs = 0.0f;
                flash_check_q8(goq0, gos0, vs1_out.oq, vs1_out.os, md_vs, ms_vs);
                const double evo = rel_l2_bf(go0, vs1_out.o);
                const double evs = rel_l2_f(gst0, vs1_out.st);
                /* Allow 1-ULP BF16 rounding tolerance from sharded FUSE_AB FP32 reassociation. */
                vs_match = (gcs0 == vs1_out.cs && evo < 5e-4 && evs < 5e-4 &&
                            md_vs <= 2 && ms_vs < 5e-4f);
            }
            check(ch_eq && cs_eq && vs_match && eo < 6e-3 && es < 2e-3 && md_q <= 3 && ms_r < 5e-3f,
                  "nano gdp splitv parity & chain");
            std::printf("  ok nano_gdp_vs (H=%2d,g=%3d,M=%d,N=%d,b=%d,VS=%d) eo=%.2e es=%.2e qd=%d vs=%d ch=%d\n",
                        H, grp, M_seq, N, (int)cs.bounded, vs, eo, es, md_q, (int)vs_match, (int)ch_eq);
        }
    }

    /* Env-gated RADIANCE_NEMO_BENCH_GDP_VS=1 L2-cold rotating-state A/B bench. */
    const char* bench = std::getenv("RADIANCE_NEMO_BENCH_GDP_VS");
    if (bench && bench[0] == '1' && !bench[1]) {
        for (int H : {12, 6}) {
            const int N = 1, grp = 128;
            const int qd = H * K, kd = H * HN * K, vd = H * HN * V, conv_dim = qd + kd + vd;
            const int zd = H * V, in_w = conv_dim + zd, ng = zd / grp;
            const int slots_per = 4, cslots_per = 2;
            const size_t st_elems  = (size_t)slots_per * H * V * K;
            const size_t cs_elems  = (size_t)cslots_per * conv_dim * cslen;
            const size_t slot_b    = st_elems * sizeof(float) + cs_elems * sizeof(uint16_t);
            const size_t cold_b    = 72ull * 1024ull * 1024ull;
            const int n_ring       = std::max(4, (int)((cold_b + slot_b - 1) / slot_b));

            DevBuf<float>    dst_ring((size_t)n_ring * st_elems);
            DevBuf<uint16_t> dcs_ring((size_t)n_ring * cs_elems);
            HIPCHECK(hipMemset(dst_ring.ptr, 0, (size_t)n_ring * st_elems * sizeof(float)));
            HIPCHECK(hipMemset(dcs_ring.ptr, 0, (size_t)n_ring * cs_elems * sizeof(uint16_t)));

            const int max_m = 4;
            DevBuf<uint16_t> din(flash_rbf((size_t)max_m * in_w, -0.5f, 0.5f));
            DevBuf<uint16_t> dinx(flash_rbf((size_t)max_m * K_in, -0.2f, 0.2f));
            DevBuf<uint16_t> dabw(flash_rbf((size_t)(H + H * HN) * K_in, -0.2f, 0.2f));
            DevBuf<uint16_t> dcw(flash_rbf((size_t)conv_dim * 4, -0.3f, 0.3f));
            DevBuf<uint16_t> dout((size_t)max_m * zd);
            DevBuf<float>    dalog(flash_rf32(H, 0.4f, 1.2f)), ddtb(flash_rf32(H, 0.0f, 1.0f));
            DevBuf<float>    dgw(flash_rf32(zd, 0.5f, 1.5f)), dos((size_t)max_m * ng);
            DevBuf<int8_t>   doq((size_t)max_m * zd);
            std::vector<int32_t> hidx = { 0, 1, 2, 3, 0, 0 }, hacc = { 1 }, hini = { 1 }, hcidx = { 0 };
            DevBuf<int32_t>  didx(hidx), dacc(hacc), dinit(hini), dcidx(hcidx);

            for (int M : {1, 3, 4}) {
                std::vector<int32_t> hcu = { 0, M };
                DevBuf<int32_t> dcu(hcu);
                RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("heads", H), RAD_INT("head_k", K),
                    RAD_INT("head_v", V), RAD_INT("householder", HN),
                    RAD_F64("scale", scale), RAD_F64("l2_eps", l2_eps),
                    RAD_STR("mode", "verify"), RAD_STR("dtype", "bf16"),
                    RAD_STR("state_form", "anchor"), RAD_F64("norm_eps", norm_eps),
                    RAD_INT("chain", 1),
                };
                const int iters = std::max(60, n_ring * 2);
                for (int vs : {1, 4, 8}) {
                    env_vs.set(vs == 1 ? "1" : (vs == 4 ? "4" : "8"));
                    int slot = 0;
                    auto step = [&] {
                        const int s = slot;
                        slot = (slot + 1 == n_ring) ? 0 : (slot + 1);
                        RadTensor ts[22] = {
                            mk_ts(din.ptr,              RAD_BF16, {M, H, K},     {in_w, K, 1}),
                            mk_ts(din.ptr + qd,         RAD_BF16, {M, H, HN, K}, {in_w, HN * K, K, 1}),
                            mk_ts(din.ptr + qd + kd,    RAD_BF16, {M, H, HN, V}, {in_w, HN * V, V, 1}),
                            mk_none(), mk_none(),
                            mk_t(dalog.ptr, RAD_F32, {H}), mk_t(ddtb.ptr, RAD_F32, {H}),
                            mk_t(dst_ring.ptr + (size_t)s * st_elems, RAD_F32, {slots_per, H, V, K}),
                            mk_t(didx.ptr, RAD_I32, {N, width}), mk_t(dcu.ptr, RAD_I32, {N + 1}),
                            mk_t(dacc.ptr, RAD_I32, {N}), mk_t(dinit.ptr, RAD_I32, {N}),
                            mk_t(dout.ptr, RAD_BF16, {M, zd}),
                            mk_t(dcw.ptr, RAD_BF16, {conv_dim, 4}),
                            mk_t(dcs_ring.ptr + (size_t)s * cs_elems, RAD_BF16, {cslots_per, conv_dim, cslen}),
                            mk_t(dcidx.ptr, RAD_I32, {N}),
                            mk_t(dinx.ptr, RAD_BF16, {M, K_in}),
                            mk_t(dabw.ptr, RAD_BF16, {H + H * HN, K_in}),
                            mk_ts(din.ptr + conv_dim, RAD_BF16, {M, zd}, {in_w, 1}),
                            mk_t(dgw.ptr, RAD_F32, {zd}),
                            mk_t(doq.ptr, RAD_I8, {M, zd}),
                            mk_t(dos.ptr, RAD_F32, {M, ng}),
                        };
                        RadArgs a{ ts, 22, ps, 12, nullptr, 0, inst };
                        check(k_upd->launch(&a, nullptr) == RAD_OK, "bench gdp_vs launch");
                    };
                    const float us = time_gpu_us(step, n_ring, iters);
                    std::printf("BENCH gdp_vs H=%2d N=1 M=%d g=128 ch=1 VS=%d ring=%d | us=%.2f\n",
                                H, M, vs, n_ring, us);
                }
            }
        }
    }

    if (k_upd->fini && inst) k_upd->fini(inst);
}

/* N2. Nano kpar2 N=768/512 + relu2_had_i8g N in {1024,2048,3072,4096,6144,12288} M=1/4/16
 * PRELOAD=0 vs 1 parity plus env-gated RADIANCE_NEMO_BENCH_NANO_GEMM=1 L2-cold A/B microbench. */
void test_nano_gemm_and_relu2(int n_k, const RadKernelInfo* (*ka)(int)) {
    ScopedEnv env_pre("RADIANCE_NEMO_I8KPAR2_PRELOAD");
    const char* env_iq = std::getenv("RADIANCE_NEMO_I8KPAR2_IQ8R");
    const bool iq_enabled = !(env_iq && env_iq[0] == '0' && !env_iq[1]);
    const int K = 3072;

    /* Part A: kpar2 N=768 (fc1) and N=512 (idx_wq_b), M in {1, 4, 16}, g=128 (and g=256). */
    auto run_kpar2_case = [&](const RadKernelInfo* k, int N, int grp, const char* tag) {
        if (!k || !k->layout || !k->relayout) return;
        const int nkb = K / grp;
        RadEncoding enc;
        rad_enc_clear(&enc);
        rad_enc_copy_str(enc.scheme, "affine");
        rad_enc_copy_str(enc.transform, "fwht128");
        rad_enc_add_plane(&enc, "codes", RAD_I8, 1, 1);
        if (grp == 256) {
            rad_enc_add_plane(&enc, "scale", RAD_U8, 1, 256);
            rad_enc_add_plane(&enc, "scale.1", RAD_BF16, 1, 0);
        } else {
            rad_enc_add_plane(&enc, "scale", RAD_BF16, 1, 128);
        }

        std::vector<int8_t> hw((size_t)N * K);
        std::vector<uint8_t> hs_u8((size_t)N * nkb);
        std::vector<uint16_t> hs_bf((size_t)N * (grp == 256 ? 1 : nkb));
        std::vector<float> ws_eff((size_t)N * nkb);
        for (auto& v : hw) v = (int8_t)std::clamp((int)std::lrintf(rndf(-85.0f, 85.0f)), -127, 127);
        if (grp == 256) {
            for (size_t i = 0; i < hs_u8.size(); ++i) hs_u8[i] = (uint8_t)(1 + (int)(i % 63));
            for (size_t i = 0; i < hs_bf.size(); ++i) hs_bf[i] = f2bf(rndf(0.0002f, 0.0008f));
            for (int r = 0; r < N; ++r)
                for (int g = 0; g < nkb; ++g)
                    ws_eff[(size_t)r * nkb + g] = bf2f(f2bf((float)hs_u8[(size_t)r * nkb + g] * bf2f(hs_bf[r])));
        } else {
            for (size_t i = 0; i < hs_bf.size(); ++i) {
                hs_bf[i] = f2bf(rndf(0.002f, 0.015f));
                ws_eff[i] = bf2f(hs_bf[i]);
            }
        }

        RadParam lp[] = { RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", grp), RAD_STR("dtype", "i8a8h") };
        const int sel_w = 0, sel_s[2] = { 1, 2 };
        RadTensor pl_w = mk_t(hw.data(), RAD_I8, {N, K});
        RadTensor pl_s[2] = {
            mk_t(grp == 256 ? (void*)hs_u8.data() : (void*)hs_bf.data(),
                 grp == 256 ? RAD_U8 : RAD_BF16, {N, nkb}),
            mk_t(hs_bf.data(), RAD_BF16, {N, 1}),
        };
        RadLayout lw{}, ls{};
        check(k->layout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, &lw) == RAD_OK, "nano kpar2 layout w");
        check(k->layout(lp, 4, 3, &enc, sel_s, pl_s, grp == 256 ? 2 : 1, &ls) == RAD_OK, "nano kpar2 layout s");
        std::vector<uint8_t> pw((size_t)lw.bytes);
        std::vector<uint16_t> ps((size_t)(ls.bytes / 2));
        check(k->relayout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, pw.data(), lw.bytes) == RAD_OK, "nano kpar2 rel w");
        check(k->relayout(lp, 4, 3, &enc, sel_s, pl_s, grp == 256 ? 2 : 1, ps.data(), ls.bytes) == RAD_OK,
              "nano kpar2 rel s");
        DevBuf<uint8_t> dw(pw);
        DevBuf<uint16_t> dws(ps);

        for (int M : {1, 4, 16}) {
            std::vector<int8_t> ha((size_t)M * K);
            for (auto& v : ha) v = (int8_t)std::clamp((int)std::lrintf(rndf(-85.0f, 85.0f)), -127, 127);
            auto has = flash_rf32((size_t)M * nkb, 0.005f, 0.025f);
            DevBuf<int8_t> da(ha);
            DevBuf<float> das(has);
            DevBuf<uint16_t> dy00((size_t)M * N), dy10((size_t)M * N), dy11((size_t)M * N);
            auto launch_one = [&](int ch, int pre, uint16_t* dst) {
                env_pre.set(pre ? "1" : "0");
                RadTensor ts[] = {
                    mk_t(da.ptr, RAD_I8, {M, K}), mk_t(das.ptr, RAD_F32, {M, nkb}),
                    mk_t(dw.ptr, RAD_I8, {N, K}), mk_t(dws.ptr, RAD_BF16, {N, nkb}),
                    mk_t(dst, RAD_BF16, {M, N}),
                };
                RadParam pr[] = {
                    RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                    RAD_INT("group", grp), RAD_STR("dtype", "i8a8h"), RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 5, pr, 6, nullptr, 0, nullptr };
                check(k->launch(&a, nullptr) == RAD_OK, "nano kpar2 launch");
            };
            launch_one(0, 0, dy00.ptr);
            launch_one(1, 0, dy10.ptr);
            launch_one(1, 1, dy11.ptr);
            HIPCHECK(hipDeviceSynchronize());
            auto g00 = dy00.to_host(), g10 = dy10.to_host(), g11 = dy11.to_host();
            const bool ch_eq = (g00 == g10);
            const bool pre_eq = (g10 == g11);
            float max_rel = 0.0f;
            for (int m : {0, M - 1}) {
                for (int r = 0; r < N; r += 32) {
                    for (int off : {0, 1, 15, 31}) {
                        const int rr = r + off;
                        if (rr >= N) continue;
                        double acc64 = 0.0;
                        for (int g = 0; g < nkb; ++g) {
                            int32_t isum = 0;
                            for (int j = 0; j < grp; ++j)
                                isum += (int32_t)hw[(size_t)rr * K + g * grp + j] *
                                        (int32_t)ha[(size_t)m * K + g * grp + j];
                            acc64 += (double)isum * (double)ws_eff[(size_t)rr * nkb + g] *
                                     (double)has[(size_t)m * nkb + g];
                        }
                        const float got = bf2f(g11[(size_t)m * N + rr]);
                        max_rel = std::max(max_rel, std::fabs(got - (float)acc64) /
                                                    std::max(1.0f, std::fabs((float)acc64)));
                    }
                }
            }
            check(ch_eq && pre_eq && max_rel < 2e-2f, "nano kpar2 parity");
            std::printf("  ok %-26s (N=%4d,g=%3d,M=%2d) rel=%.2e ch=%d pre=%d\n",
                        tag, N, grp, M, max_rel, (int)ch_eq, (int)pre_eq);
        }
    };

    const RadKernelInfo* k768 = find_kernel(n_k, ka, "nemo_gemm_i8a8_kpar2_ext_n768");
    const RadKernelInfo* k512 = find_kernel(n_k, ka, "nemo_gemm_i8a8_kpar2_ext_n512");
    if (k768) {
        run_kpar2_case(k768, 768, 128, "nano_kpar2_n768");
        if (iq_enabled) {
            const RadKernelInfo* k768q = find_kernel(n_k, ka, "nemo_gemm_i8a8_kpar2_iq8r_n768");
            run_kpar2_case(k768q ? k768q : k768, 768, 256, "nano_kpar2_n768_iq8r");
        }
    }
    if (k512) {
        run_kpar2_case(k512, 512, 128, "nano_kpar2_n512");
        if (iq_enabled) {
            const RadKernelInfo* k512q = find_kernel(n_k, ka, "nemo_gemm_i8a8_kpar2_iq8r_n512");
            run_kpar2_case(k512q ? k512q : k512, 512, 256, "nano_kpar2_n512_iq8r");
        }
    }

    /* Part B: Nano relu2_had_i8g across N in {1024, 2048, 3072, 4096, 6144, 12288}, M in {1, 4, 16}. */
    const double limit = 16.0;
    auto relu2c_ref = [&](float v, int rc) -> float {
        if (v <= 0.0f) return 0.0f;
        float t = (float)limit * std::tanh(v / (float)limit);
        if (rc) t = bf2f(f2bf(t));
        if (t <= 0.0f) t = 0.0f;
        return bf2f(f2bf(t * t));
    };
    struct ReluCase { const char* row; int N; };
    const ReluCase rcases[] = {
        { "nemo_gemm_i8a8_relu2_had_i8g_n1024",   1024 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n2048",   2048 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n3072",   3072 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n4096",   4096 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n6144",   6144 },
        { "nemo_gemm_i8a8_relu2_had_i8g_n12288", 12288 },
    };
    for (const ReluCase& rc_s : rcases) {
        const RadKernelInfo* k = find_kernel(n_k, ka, rc_s.row);
        if (!k || !k->init || !k->fini || !k->scratch || !k->layout || !k->relayout) continue;
        void* inst = nullptr;
        check(k->init(nullptr, 0, 0, 1, &inst) == RAD_OK && inst != nullptr, "nano relu2 init");
        const int N = rc_s.N;
        for (int grp : {128, 256}) {
            const int nkb = K / grp, ngb = N / grp;
            RadEncoding enc;
            rad_enc_clear(&enc);
            rad_enc_copy_str(enc.scheme, "affine");
            rad_enc_copy_str(enc.transform, "fwht128");
            rad_enc_add_plane(&enc, "codes", RAD_I8, 1, 1);
            if (grp == 256) {
                rad_enc_add_plane(&enc, "scale", RAD_U8, 1, 256);
                rad_enc_add_plane(&enc, "scale.1", RAD_BF16, 1, 0);
            } else {
                rad_enc_add_plane(&enc, "scale", RAD_BF16, 1, 128);
            }
            std::vector<int8_t> hw((size_t)N * K);
            std::vector<uint8_t> hs_u8((size_t)N * nkb);
            std::vector<uint16_t> hs_bf((size_t)N * (grp == 256 ? 1 : nkb));
            std::vector<float> ws_eff((size_t)N * nkb);
            for (auto& v : hw) v = (int8_t)std::clamp((int)std::lrintf(rndf(-80.0f, 80.0f)), -127, 127);
            if (grp == 256) {
                for (size_t i = 0; i < hs_u8.size(); ++i) hs_u8[i] = (uint8_t)(1 + (int)(i % 63));
                for (size_t i = 0; i < hs_bf.size(); ++i) hs_bf[i] = f2bf(rndf(0.0002f, 0.0008f));
                for (int r = 0; r < N; ++r)
                    for (int g = 0; g < nkb; ++g)
                        ws_eff[(size_t)r * nkb + g] =
                            bf2f(f2bf((float)hs_u8[(size_t)r * nkb + g] * bf2f(hs_bf[r])));
            } else {
                for (size_t i = 0; i < hs_bf.size(); ++i) {
                    hs_bf[i] = f2bf(rndf(0.002f, 0.015f));
                    ws_eff[i] = bf2f(hs_bf[i]);
                }
            }
            RadParam lp[] = { RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", grp), RAD_STR("dtype", "i8a8h") };
            const int sel_w = 0, sel_s[2] = { 1, 2 };
            RadTensor pl_w = mk_t(hw.data(), RAD_I8, {N, K});
            RadTensor pl_s[2] = {
                mk_t(grp == 256 ? (void*)hs_u8.data() : (void*)hs_bf.data(),
                     grp == 256 ? RAD_U8 : RAD_BF16, {N, nkb}),
                mk_t(hs_bf.data(), RAD_BF16, {N, 1}),
            };
            RadLayout lw{}, ls{};
            check(k->layout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, &lw) == RAD_OK, "nano relu2 layout w");
            check(k->layout(lp, 4, 3, &enc, sel_s, pl_s, grp == 256 ? 2 : 1, &ls) == RAD_OK, "nano relu2 layout s");
            std::vector<uint8_t> pw((size_t)lw.bytes);
            std::vector<uint16_t> ps((size_t)(ls.bytes / 2));
            check(k->relayout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, pw.data(), lw.bytes) == RAD_OK, "nano relu2 rel w");
            check(k->relayout(lp, 4, 3, &enc, sel_s, pl_s, grp == 256 ? 2 : 1, ps.data(), ls.bytes) == RAD_OK,
                  "nano relu2 rel s");
            DevBuf<uint8_t> dw(pw);
            DevBuf<uint16_t> dws(ps);

            for (int M : {1, 4, 16}) {
                const int rc = (M == 4) ? 1 : 0;
                std::vector<int8_t> ha((size_t)M * K);
                for (auto& v : ha) v = (int8_t)std::clamp((int)std::lrintf(rndf(-80.0f, 80.0f)), -127, 127);
                auto has = flash_rf32((size_t)M * nkb, 0.005f, 0.02f);
                DevBuf<int8_t> da(ha), dq00((size_t)M * N), dq10((size_t)M * N), dq11((size_t)M * N);
                DevBuf<float> das(has), ds00((size_t)M * ngb), ds10((size_t)M * ngb), ds11((size_t)M * ngb);
                DevBuf<uint16_t> dy00((size_t)M * N), dy10((size_t)M * N), dy11((size_t)M * N);

                RadParam ps_scr[] = {
                    RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                    RAD_INT("group", grp), RAD_F64("limit", limit),
                    RAD_INT("round", rc), RAD_STR("dtype", "i8a8h"), RAD_INT("chain", 0),
                };
                RadArgs scr_args{ nullptr, 0, ps_scr, 8, nullptr, 0, inst };
                const int64_t scr_bytes = k->scratch(&scr_args);
                if ((N == 6144 || N == 12288) && grp == 128)
                    check(scr_bytes == 0, "nano relu2 zero scratch for N=6144/12288 g=128");
                DevBuf<uint8_t> dscr((size_t)(scr_bytes > 0 ? scr_bytes : 16));

                auto run_r = [&](int ch, int pre, int8_t* qp, float* sp, uint16_t* yp) {
                    env_pre.set(pre ? "1" : "0");
                    ps_scr[7] = RAD_INT("chain", ch);
                    RadTensor ts[] = {
                        mk_t(da.ptr, RAD_I8, {M, K}), mk_t(das.ptr, RAD_F32, {M, nkb}),
                        mk_t(dw.ptr, RAD_I8, {N, K}), mk_t(dws.ptr, RAD_BF16, {N, nkb}),
                        mk_t(qp, RAD_I8, {M, N}), mk_t(sp, RAD_F32, {M, ngb}),
                        mk_t(yp, RAD_BF16, {M, N}),
                    };
                    RadArgs a{ ts, 7, ps_scr, 8, scr_bytes > 0 ? (void*)dscr.ptr : nullptr, scr_bytes, inst };
                    check(k->launch(&a, nullptr) == RAD_OK, "nano relu2 launch");
                };
                run_r(0, 0, dq00.ptr, ds00.ptr, dy00.ptr);
                run_r(1, 0, dq10.ptr, ds10.ptr, dy10.ptr);
                run_r(1, 1, dq11.ptr, ds11.ptr, dy11.ptr);
                HIPCHECK(hipDeviceSynchronize());

                auto gq00 = dq00.to_host(), gq10 = dq10.to_host(), gq11 = dq11.to_host();
                auto gs00 = ds00.to_host(), gs10 = ds10.to_host(), gs11 = ds11.to_host();
                auto gy00 = dy00.to_host(), gy10 = dy10.to_host(), gy11 = dy11.to_host();
                const bool ch_eq  = (gq00 == gq10 && gs00 == gs10 && gy00 == gy10);
                const bool pre_eq = (gq10 == gq11 && gs10 == gs11 && gy10 == gy11);

                float max_yrel = 0.0f, max_srel = 0.0f;
                int max_qd = 0;
                for (int m : {0, M - 1}) {
                    for (int gi : {0, ngb - 1}) {
                        std::vector<float> h((size_t)grp);
                        for (int j = 0; j < grp; ++j) {
                            const int r = gi * grp + j;
                            double acc = 0.0;
                            for (int g = 0; g < nkb; ++g) {
                                int32_t isum = 0;
                                for (int kk = 0; kk < grp; ++kk)
                                    isum += (int32_t)hw[(size_t)r * K + g * grp + kk] *
                                            (int32_t)ha[(size_t)m * K + g * grp + kk];
                                acc += (double)isum * (double)ws_eff[(size_t)r * nkb + g] *
                                       (double)has[(size_t)m * nkb + g];
                            }
                            const float yref = relu2c_ref(bf2f(f2bf((float)acc)), rc);
                            const float ygot = bf2f(gy11[(size_t)m * N + r]);
                            max_yrel = std::max(max_yrel, std::fabs(ygot - yref) / std::max(1.0f, std::fabs(yref)));
                            h[(size_t)j] = yref;
                        }
                        for (int b = 0; b < grp; b += 128) fwht128(h.data() + b);
                        float mx = 0.0f;
                        for (float v : h) mx = std::max(mx, std::fabs(v));
                        const float sc_ref = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
                        const float sc_got = gs11[(size_t)m * ngb + gi];
                        max_srel = std::max(max_srel, std::fabs(sc_got - sc_ref) / std::max(1e-6f, sc_ref));
                        for (int j = 0; j < grp; ++j) {
                            const int qr = std::clamp((int)std::lrintf(h[(size_t)j] / sc_ref), -127, 127);
                            max_qd = std::max(max_qd, std::abs((int)gq11[(size_t)m * N + gi * grp + j] - qr));
                        }
                    }
                }
                check(ch_eq && pre_eq && max_yrel < 2e-2f && max_srel < 2e-2f && max_qd <= 3,
                      "nano relu2_had parity & preload");
                std::printf("  ok nano_relu2 (N=%5d,g=%3d,M=%2d)    y=%.2e qd=%d ch=%d pre=%d\n",
                            N, grp, M, max_yrel, max_qd, (int)ch_eq, (int)pre_eq);
            }
        }
        k->fini(inst);
    }

    /* Part C: Env-gated RADIANCE_NEMO_BENCH_NANO_GEMM=1 L2-cold (> 72 MiB) A/B microbench. */
    const char* bench = std::getenv("RADIANCE_NEMO_BENCH_NANO_GEMM");
    if (bench && bench[0] == '1' && !bench[1]) {
        const size_t cold_b = 72ull * 1024ull * 1024ull;
        const int M = 4;
        /* 1) relu2_had_i8g N in {2048, 6144}, K=3072, g in {128, 256}, M=4, ch=1, pre=0 vs 1. */
        struct BRelu { const char* row; int N; };
        const BRelu brelus[] = {
            { "nemo_gemm_i8a8_relu2_had_i8g_n2048", 2048 },
            { "nemo_gemm_i8a8_relu2_had_i8g_n6144", 6144 },
        };
        for (const BRelu& br : brelus) {
            const RadKernelInfo* k = find_kernel(n_k, ka, br.row);
            if (!k || !k->init || !k->fini || !k->scratch) continue;
            void* inst = nullptr;
            check(k->init(nullptr, 0, 0, 1, &inst) == RAD_OK, "bench relu2 init");
            const int N = br.N;
            for (int grp : {128, 256}) {
                const int nkb = K / grp, ngb = N / grp;
                const size_t w_bytes   = (size_t)N * K;
                const size_t ws_elems  = (size_t)N * nkb;
                const size_t w_stride  = (w_bytes + 255u) & ~size_t(255u);
                const size_t ws_stride = (ws_elems + 127u) & ~size_t(127u);
                const size_t slot_b    = w_stride + ws_stride * sizeof(uint16_t);
                const int n_slots      = std::max(3, (int)((cold_b + slot_b - 1) / slot_b));

                DevBuf<uint8_t>  dw_ring((size_t)n_slots * w_stride);
                DevBuf<uint16_t> dws_ring((size_t)n_slots * ws_stride);
                HIPCHECK(hipMemset(dw_ring.ptr,  0x2a, (size_t)n_slots * w_stride));
                HIPCHECK(hipMemset(dws_ring.ptr, 0x3c, (size_t)n_slots * ws_stride * sizeof(uint16_t)));

                DevBuf<int8_t>   da((size_t)M * K), dq((size_t)M * N);
                DevBuf<float>    das(std::vector<float>((size_t)M * nkb, 0.01f)), ds((size_t)M * ngb);
                DevBuf<uint16_t> dy((size_t)M * N);
                HIPCHECK(hipMemset(da.ptr, 0x11, (size_t)M * K));

                RadParam pr[] = {
                    RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                    RAD_INT("group", grp), RAD_F64("limit", limit),
                    RAD_INT("round", 1), RAD_STR("dtype", "i8a8h"), RAD_INT("chain", 1),
                };
                RadArgs sa{ nullptr, 0, pr, 8, nullptr, 0, inst };
                const int64_t scr_b = k->scratch(&sa);
                DevBuf<uint8_t> dscr((size_t)(scr_b > 0 ? scr_b : 16));
                const double bytes = (double)w_bytes + (double)ws_elems * 2.0 +
                                     (double)M * K + (double)M * nkb * 4.0 +
                                     (double)M * N * 3.0 + (double)M * ngb * 4.0;
                const int iters = std::max(40, n_slots * 4);
                for (int pre : {0, 1}) {
                    env_pre.set(pre ? "1" : "0");
                    int slot = 0;
                    auto step = [&] {
                        const int s = slot;
                        slot = (slot + 1 == n_slots) ? 0 : (slot + 1);
                        RadTensor ts[] = {
                            mk_t(da.ptr, RAD_I8, {M, K}), mk_t(das.ptr, RAD_F32, {M, nkb}),
                            mk_t(dw_ring.ptr + (size_t)s * w_stride, RAD_I8, {N, K}),
                            mk_t(dws_ring.ptr + (size_t)s * ws_stride, RAD_BF16, {N, nkb}),
                            mk_t(dq.ptr, RAD_I8, {M, N}), mk_t(ds.ptr, RAD_F32, {M, ngb}),
                            mk_t(dy.ptr, RAD_BF16, {M, N}),
                        };
                        RadArgs a{ ts, 7, pr, 8, scr_b > 0 ? (void*)dscr.ptr : nullptr, scr_b, inst };
                        check(k->launch(&a, nullptr) == RAD_OK, "bench nano_relu2 launch");
                    };
                    const float us = time_gpu_us(step, n_slots, iters);
                    const double eff_gbs = (us > 0.0f) ? (bytes / ((double)us * 1e3)) : 0.0;
                    std::printf("BENCH nano_relu2 N=%d K=%d g=%d M=%d ch=1 pre=%d | us=%.2f | eff_GBs=%.1f\n",
                                N, K, grp, M, pre, us, eff_gbs);
                }
            }
            k->fini(inst);
        }

        /* 2) kpar2 N=768, K=3072, g in {128, 256}, M=4, ch=1, pre=0 vs 1. */
        if (k768) {
            const int N = 768;
            for (int grp : {128, 256}) {
                if (grp == 256 && !iq_enabled) continue;
                const int nkb = K / grp;
                const size_t w_bytes   = (size_t)N * K;
                const size_t ws_elems  = (size_t)N * nkb;
                const size_t w_stride  = (w_bytes + 255u) & ~size_t(255u);
                const size_t ws_stride = (ws_elems + 127u) & ~size_t(127u);
                const size_t slot_b    = w_stride + ws_stride * sizeof(uint16_t);
                const int n_slots      = std::max(3, (int)((cold_b + slot_b - 1) / slot_b));

                DevBuf<uint8_t>  dw_ring((size_t)n_slots * w_stride);
                DevBuf<uint16_t> dws_ring((size_t)n_slots * ws_stride);
                HIPCHECK(hipMemset(dw_ring.ptr,  0x2a, (size_t)n_slots * w_stride));
                HIPCHECK(hipMemset(dws_ring.ptr, 0x3c, (size_t)n_slots * ws_stride * sizeof(uint16_t)));

                DevBuf<int8_t>   da((size_t)M * K);
                DevBuf<float>    das(std::vector<float>((size_t)M * nkb, 0.01f));
                DevBuf<uint16_t> dy((size_t)M * N);
                HIPCHECK(hipMemset(da.ptr, 0x11, (size_t)M * K));

                RadParam pr[] = {
                    RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                    RAD_INT("group", grp), RAD_STR("dtype", "i8a8h"), RAD_INT("chain", 1),
                };
                const double bytes = (double)w_bytes + (double)ws_elems * 2.0 +
                                     (double)M * K + (double)M * nkb * 4.0 + (double)M * N * 2.0;
                const int iters = std::max(60, n_slots * 4);
                for (int pre : {0, 1}) {
                    env_pre.set(pre ? "1" : "0");
                    int slot = 0;
                    auto step = [&] {
                        const int s = slot;
                        slot = (slot + 1 == n_slots) ? 0 : (slot + 1);
                        RadTensor ts[] = {
                            mk_t(da.ptr, RAD_I8, {M, K}), mk_t(das.ptr, RAD_F32, {M, nkb}),
                            mk_t(dw_ring.ptr + (size_t)s * w_stride, RAD_I8, {N, K}),
                            mk_t(dws_ring.ptr + (size_t)s * ws_stride, RAD_BF16, {N, nkb}),
                            mk_t(dy.ptr, RAD_BF16, {M, N}),
                        };
                        RadArgs a{ ts, 5, pr, 6, nullptr, 0, nullptr };
                        check(k768->launch(&a, nullptr) == RAD_OK, "bench nano_kpar2 launch");
                    };
                    const float us = time_gpu_us(step, n_slots, iters);
                    const double eff_gbs = (us > 0.0f) ? (bytes / ((double)us * 1e3)) : 0.0;
                    std::printf("BENCH nano_kpar2 N=768 K=3072 g=%d M=%d ch=1 pre=%d | us=%.2f | eff_GBs=%.1f\n",
                                grp, M, pre, us, eff_gbs);
                }
            }
        }
    }
}

/* N3. MXFP4 M=1..5 chained wgs=96 vs wgs=256 (K=768) parity + RADIANCE_NEMO_BENCH_MXFP4=1 A/B bench. */
void test_nano_mxfp4_ch96(const RadKernelInfo* k_up, const RadKernelInfo* k_dn) {
    check(k_up && k_dn, "nano mxfp4 up/down rows present");
    if (!k_up || !k_dn) return;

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
        int exp = (b >> 3) & 0xf, man = b & 0x7;
        if (exp == 0) return sgn * std::ldexp((float)man / 8.0f, -6);
        if (exp == 15 && man == 7) return NAN;
        return sgn * std::ldexp(1.0f + (float)man / 8.0f, exp - 7);
    };
    auto f_to_fp8_e4m3 = [](float v) -> uint8_t {
        if (std::isnan(v)) return 0x7fu;
        uint8_t sgn = std::signbit(v) ? 0x80u : 0u;
        float av = std::min(std::fabs(v), 448.0f);
        uint8_t best = 0; float best_d = 1e30f;
        for (int c = 0; c < 127; ++c) {
            int exp = (c >> 3) & 0xf, man = c & 7;
            float cv = (exp == 0) ? std::ldexp((float)man / 8.0f, -6)
                                  : std::ldexp(1.0f + (float)man / 8.0f, exp - 7);
            float d = std::fabs(av - cv);
            if (d < best_d || (d == best_d && ((c & 1) == 0))) { best_d = d; best = (uint8_t)c; }
        }
        return (uint8_t)(sgn | best);
    };

    ScopedEnv env_wgs("RADIANCE_NEMO_MXFP4_WGS");
    ScopedEnv env_ch_wgs("RADIANCE_NEMO_MX_CH_WGS");
    ScopedEnv env_unb("RADIANCE_CHAIN_UNBOUNDED");
    env_wgs.unset();

    const int ne = 16, top_k = 4, K = 768, N = 256;
    const int n0 = (ne + 1) / 2, n1 = ne / 2;
    const float limit = 16.0f;

    std::vector<uint8_t> hwu0((size_t)n0 * N * (K / 2)), hwu1((size_t)n1 * N * (K / 2));
    std::vector<uint8_t> hsu0((size_t)n0 * N * (K / 32)), hsu1((size_t)n1 * N * (K / 32));
    std::vector<uint8_t> hwd0((size_t)n0 * K * (N / 2)), hwd1((size_t)n1 * K * (N / 2));
    std::vector<uint8_t> hsd0((size_t)n0 * K * (N / 32)), hsd1((size_t)n1 * K * (N / 32));
    for (auto& v : hwu0) v = (uint8_t)(rnd() & 0xffu);
    for (auto& v : hwu1) v = (uint8_t)(rnd() & 0xffu);
    for (auto& v : hsu0) v = (uint8_t)(123 + (rnd() % 6));
    for (auto& v : hsu1) v = (uint8_t)(123 + (rnd() % 6));
    for (auto& v : hwd0) v = (uint8_t)(rnd() & 0xffu);
    for (auto& v : hwd1) v = (uint8_t)(rnd() & 0xffu);
    for (auto& v : hsd0) v = (uint8_t)(123 + (rnd() % 6));
    for (auto& v : hsd1) v = (uint8_t)(123 + (rnd() % 6));

    DevBuf<uint8_t> dwu0(hwu0), dwu1(hwu1), dsu0(hsu0), dsu1(hsu1);
    DevBuf<uint8_t> dwd0(hwd0), dwd1(hwd1), dsd0(hsd0), dsd1(hsd1);

    for (int M : {1, 4, 5}) {
        const int T = M * top_k;
        auto hx = flash_rbf((size_t)M * K, -1.2f, 1.2f);
        std::vector<int32_t> hoff(ne + 1, 0), hsor(T, -1);
        const int c1[16] = { 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0 };
        const int c4[16] = { 0, 1, 2, 0, 1, 3, 0, 1, 0, 2, 0, 0, 1, 0, 1, 0 };
        const int c5[16] = { 0, 2, 1, 0, 3, 1, 2, 0, 1, 2, 0, 1, 3, 0, 1, 1 };
        const int* cnt = (M == 1) ? c1 : ((M == 4) ? c4 : c5);
        int cur = 0;
        for (int e = 0; e < ne; ++e) {
            hoff[e] = cur;
            for (int c = 0; c < cnt[e]; ++c) {
                hsor[cur] = (cur * 7 + 3) % T;
                ++cur;
            }
        }
        hoff[ne] = cur;

        DevBuf<uint16_t> dx(hx), dy_c0((size_t)T * K), dy_96((size_t)T * K), dy_256((size_t)T * K);
        DevBuf<int32_t>  dsor(hsor), doff(hoff);
        DevBuf<uint8_t>  dq_c0((size_t)T * N), dq_96((size_t)T * N), dq_256((size_t)T * N);
        DevBuf<float>    dsc_c0((size_t)T * (N / 32)), dsc_96((size_t)T * (N / 32)),
                         dsc_256((size_t)T * (N / 32));

        auto run_pair = [&](int ch, const char* ch_wgs, const char* unb,
                            uint8_t* qp, float* scp, uint16_t* yp) {
            if (ch_wgs) env_ch_wgs.set(ch_wgs); else env_ch_wgs.unset();
            if (unb)    env_unb.set(unb);       else env_unb.unset();
            RadTensor tup[] = {
                mk_t(dx.ptr, RAD_BF16, {M, K}),
                mk_t(dwu0.ptr, RAD_FP4E2M1, {n0, N, K}), mk_t(dsu0.ptr, RAD_E8M0, {n0, N, K / 32}),
                mk_t(dsor.ptr, RAD_I32, {T}), mk_t(doff.ptr, RAD_I32, {ne + 1}),
                mk_t(dwu1.ptr, RAD_FP4E2M1, {n1, N, K}), mk_t(dsu1.ptr, RAD_E8M0, {n1, N, K / 32}),
                mk_t(qp, RAD_F8E4M3, {T, N}), mk_t(scp, RAD_F32, {T, N / 32}),
            };
            RadParam pup[] = {
                RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
                RAD_F64("limit", limit), RAD_INT("round", 1),
                RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", ch),
            };
            RadArgs aup{ tup, 9, pup, 9, nullptr, 0, nullptr };
            check(k_up->launch(&aup, nullptr) == RAD_OK, "nano mxfp4 up launch");

            RadTensor tdn[] = {
                mk_t(qp, RAD_F8E4M3, {T, N}), mk_t(scp, RAD_F32, {T, N / 32}),
                mk_t(dwd0.ptr, RAD_FP4E2M1, {n0, K, N}), mk_t(dsd0.ptr, RAD_E8M0, {n0, K, N / 32}),
                mk_t(dsor.ptr, RAD_I32, {T}), mk_t(doff.ptr, RAD_I32, {ne + 1}),
                mk_t(dwd1.ptr, RAD_FP4E2M1, {n1, K, N}), mk_t(dsd1.ptr, RAD_E8M0, {n1, K, N / 32}),
                mk_t(yp, RAD_BF16, {T, K}),
            };
            RadParam pdn[] = {
                RAD_INT("M", M), RAD_INT("N", K), RAD_INT("K", N),
                RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
                RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", ch),
            };
            RadArgs adn{ tdn, 9, pdn, 7, nullptr, 0, nullptr };
            check(k_dn->launch(&adn, nullptr) == RAD_OK, "nano mxfp4 down launch");
        };

        run_pair(0, nullptr, nullptr, dq_c0.ptr,  dsc_c0.ptr,  dy_c0.ptr);
        run_pair(1, "96",    nullptr, dq_96.ptr,  dsc_96.ptr,  dy_96.ptr);
        run_pair(1, nullptr, "1",     dq_256.ptr, dsc_256.ptr, dy_256.ptr);
        HIPCHECK(hipDeviceSynchronize());

        auto gq0 = dq_c0.to_host(),  gq96 = dq_96.to_host(),  gq256 = dq_256.to_host();
        auto gs0 = dsc_c0.to_host(), gs96 = dsc_96.to_host(), gs256 = dsc_256.to_host();
        auto gy0 = dy_c0.to_host(),  gy96 = dy_96.to_host(),  gy256 = dy_256.to_host();
        const bool ch_eq = (gq0 == gq96 && gq0 == gq256 && gs0 == gs96 && gs0 == gs256 &&
                            gy0 == gy96 && gy0 == gy256);

        /* Spot-check CPU ref on first and last active expert for both up and down. */
        float max_up_err = 0.0f, max_dn_rel = 0.0f;
        for (int e : {1, 4, 12}) {
            if (hoff[e] == hoff[e + 1]) continue;
            const auto& wu = (e & 1) ? hwu1 : hwu0;
            const auto& su = (e & 1) ? hsu1 : hsu0;
            const auto& wd = (e & 1) ? hwd1 : hwd0;
            const auto& sd = (e & 1) ? hsd1 : hsd0;
            const int ei = e >> 1;
            for (int r = hoff[e]; r < hoff[e + 1]; ++r) {
                const int tok = hsor[r] / top_k;
                for (int col = 0; col < N; col += 32) {
                    float vals[32], vmax = 0.0f;
                    for (int c = 0; c < 32; ++c) {
                        const int n = col + c;
                        double acc = 0.0;
                        for (int g = 0; g < K / 32; ++g) {
                            float mx = 0.0f;
                            for (int j = 0; j < 32; ++j)
                                mx = std::max(mx, std::fabs(bf2f(hx[(size_t)tok * K + g * 32 + j])));
                            const float as = (mx > 0.0f) ? ue8m0_c(mx * (1.0f / 448.0f)) : 1.0f;
                            const float ws = e8m0_f(su[((size_t)ei * N + n) * (K / 32) + g]);
                            double gs = 0.0;
                            for (int j = 0; j < 32; ++j) {
                                const uint8_t pb = wu[((size_t)ei * N + n) * (K / 2) + g * 16 + j / 2];
                                const int nib = (j & 1) ? (pb >> 4) : (pb & 0xf);
                                const float xqd = fp8_to_f(f_to_fp8_e4m3(bf2f(hx[(size_t)tok * K + g * 32 + j]) / as));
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
                    const float rsc = (vmax > 0.0f) ? ue8m0_c(vmax * (1.0f / 448.0f)) : 1.0f;
                    for (int c = 0; c < 32; ++c) {
                        const float rq = fp8_to_f(f_to_fp8_e4m3(vals[c] / rsc)) * rsc;
                        const float got = fp8_to_f(gq96[(size_t)r * N + col + c]) * gs96[(size_t)r * (N / 32) + col / 32];
                        max_up_err = std::max(max_up_err, std::fabs(got - rq) / std::max(1.0f, std::fabs(rq)));
                    }
                }
                for (int k_out = 0; k_out < K; k_out += 32) {
                    double acc = 0.0;
                    for (int g = 0; g < N / 32; ++g) {
                        const float as = gs96[(size_t)r * (N / 32) + g];
                        const float ws = e8m0_f(sd[((size_t)ei * K + k_out) * (N / 32) + g]);
                        double gs = 0.0;
                        for (int j = 0; j < 32; ++j) {
                            const uint8_t pb = wd[((size_t)ei * K + k_out) * (N / 2) + g * 16 + j / 2];
                            const int nib = (j & 1) ? (pb >> 4) : (pb & 0xf);
                            gs += (double)fp8_to_f(gq96[(size_t)r * N + g * 32 + j]) * (double)kE2M1[nib];
                        }
                        acc += gs * (double)(ws * as);
                    }
                    const float ref_y = bf2f(f2bf((float)acc));
                    const float got_y = bf2f(gy96[(size_t)r * K + k_out]);
                    max_dn_rel = std::max(max_dn_rel, std::fabs(got_y - ref_y) / std::max(1.0f, std::fabs(ref_y)));
                }
            }
        }
        check(ch_eq && max_up_err < 2e-2f && max_dn_rel < 2e-2f, "nano mxfp4 ch96 parity");
        std::printf("  ok nano_mxfp4_ch96 (M=%d,K=768)        up=%.2e dn=%.2e ch_eq=%d\n",
                    M, max_up_err, max_dn_rel, (int)ch_eq);
    }

    /* Env-gated RADIANCE_NEMO_BENCH_MXFP4=1 A/B bench (wgs=96 ch=1 vs wgs=256 ch=0 vs wgs=256 ch=1). */
    const char* bench = std::getenv("RADIANCE_NEMO_BENCH_MXFP4");
    if (bench && bench[0] == '1' && !bench[1]) {
        const int b_ne = 128, b_tk = 10, b_K = 768, b_N = 2048;
        const int bn0 = (b_ne + 1) / 2, bn1 = b_ne / 2;
        DevBuf<uint8_t> bwu0((size_t)bn0 * b_N * (b_K / 2)), bwu1((size_t)bn1 * b_N * (b_K / 2));
        DevBuf<uint8_t> bsu0((size_t)bn0 * b_N * (b_K / 32)), bsu1((size_t)bn1 * b_N * (b_K / 32));
        DevBuf<uint8_t> bwd0((size_t)bn0 * b_K * (b_N / 2)), bwd1((size_t)bn1 * b_K * (b_N / 2));
        DevBuf<uint8_t> bsd0((size_t)bn0 * b_K * (b_N / 32)), bsd1((size_t)bn1 * b_K * (b_N / 32));
        HIPCHECK(hipMemset(bwu0.ptr, 0x35, bwu0.count)); HIPCHECK(hipMemset(bwu1.ptr, 0x35, bwu1.count));
        HIPCHECK(hipMemset(bsu0.ptr, 0x7e, bsu0.count)); HIPCHECK(hipMemset(bsu1.ptr, 0x7e, bsu1.count));
        HIPCHECK(hipMemset(bwd0.ptr, 0x35, bwd0.count)); HIPCHECK(hipMemset(bwd1.ptr, 0x35, bwd1.count));
        HIPCHECK(hipMemset(bsd0.ptr, 0x7e, bsd0.count)); HIPCHECK(hipMemset(bsd1.ptr, 0x7e, bsd1.count));

        struct MxMode { const char* name; int ch; const char* ch_wgs; const char* unb; };
        const MxMode modes[] = {
            { "wgs64_ch1",      1, "64",    nullptr },
            { "wgs96_ch1",      1, "96",    nullptr },
            { "wgs256_ch0",     0, nullptr, nullptr },
            { "wgs256_ch1_unb", 1, nullptr, "1"     },
        };
        for (int M : {1, 3, 4, 5}) {
            const int T = M * b_tk;
            std::vector<std::vector<int32_t>> by_e(b_ne);
            for (int m = 0; m < M; ++m)
                for (int k = 0; k < b_tk; ++k)
                    by_e[(m * 17 + k * 11 + 5) % b_ne].push_back(m * b_tk + k);
            std::vector<int32_t> hoff(b_ne + 1, 0), hsor(T, 0);
            int cur = 0;
            for (int e = 0; e < b_ne; ++e) {
                hoff[e] = cur;
                for (int sl : by_e[e]) hsor[cur++] = sl;
            }
            hoff[b_ne] = cur;

            DevBuf<uint16_t> dx(flash_rbf((size_t)M * b_K, -1.0f, 1.0f)), dy((size_t)T * b_K);
            DevBuf<int32_t>  dsor(hsor), doff(hoff);
            DevBuf<uint8_t>  dq((size_t)T * b_N);
            DevBuf<float>    dsc((size_t)T * (b_N / 32));

            for (const MxMode& md : modes) {
                if (md.ch_wgs) env_ch_wgs.set(md.ch_wgs); else env_ch_wgs.unset();
                if (md.unb)    env_unb.set(md.unb);       else env_unb.unset();
                RadTensor tup[] = {
                    mk_t(dx.ptr, RAD_BF16, {M, b_K}),
                    mk_t(bwu0.ptr, RAD_FP4E2M1, {bn0, b_N, b_K}), mk_t(bsu0.ptr, RAD_E8M0, {bn0, b_N, b_K / 32}),
                    mk_t(dsor.ptr, RAD_I32, {T}), mk_t(doff.ptr, RAD_I32, {b_ne + 1}),
                    mk_t(bwu1.ptr, RAD_FP4E2M1, {bn1, b_N, b_K}), mk_t(bsu1.ptr, RAD_E8M0, {bn1, b_N, b_K / 32}),
                    mk_t(dq.ptr, RAD_F8E4M3, {T, b_N}), mk_t(dsc.ptr, RAD_F32, {T, b_N / 32}),
                };
                RadParam pup[] = {
                    RAD_INT("M", M), RAD_INT("N", b_N), RAD_INT("K", b_K),
                    RAD_INT("n_expert", b_ne), RAD_INT("top_k", b_tk),
                    RAD_F64("limit", limit), RAD_INT("round", 1),
                    RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", md.ch),
                };
                RadArgs aup{ tup, 9, pup, 9, nullptr, 0, nullptr };
                RadTensor tdn[] = {
                    mk_t(dq.ptr, RAD_F8E4M3, {T, b_N}), mk_t(dsc.ptr, RAD_F32, {T, b_N / 32}),
                    mk_t(bwd0.ptr, RAD_FP4E2M1, {bn0, b_K, b_N}), mk_t(bsd0.ptr, RAD_E8M0, {bn0, b_K, b_N / 32}),
                    mk_t(dsor.ptr, RAD_I32, {T}), mk_t(doff.ptr, RAD_I32, {b_ne + 1}),
                    mk_t(bwd1.ptr, RAD_FP4E2M1, {bn1, b_K, b_N}), mk_t(bsd1.ptr, RAD_E8M0, {bn1, b_K, b_N / 32}),
                    mk_t(dy.ptr, RAD_BF16, {T, b_K}),
                };
                RadParam pdn[] = {
                    RAD_INT("M", M), RAD_INT("N", b_K), RAD_INT("K", b_N),
                    RAD_INT("n_expert", b_ne), RAD_INT("top_k", b_tk),
                    RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", md.ch),
                };
                RadArgs adn{ tdn, 9, pdn, 7, nullptr, 0, nullptr };
                const float up_us = time_gpu_us([&] {
                    check(k_up->launch(&aup, nullptr) == RAD_OK, "bench mxfp4 up");
                }, 10, 60);
                const float dn_us = time_gpu_us([&] {
                    check(k_dn->launch(&adn, nullptr) == RAD_OK, "bench mxfp4 dn");
                }, 10, 60);
                std::printf("BENCH mxfp4 M=%d K=768 N=2048 ne=128 tk=10 mode=%-14s | up_us=%.2f | dn_us=%.2f | tot_us=%.2f\n",
                            M, md.name, up_us, dn_us, up_us + dn_us);
            }
        }
    }
}

/* N4. DSA Score Prefill 128-bit (kt=132, H=4, M=128, ctx=2048) parity + RADIANCE_NEMO_BENCH_DSA128=1. */
void test_nano_dsa128(const RadKernelInfo* k_dsa) {
    check(k_dsa != nullptr, "nano dsa_token_score h4 row present");
    if (!k_dsa) return;
    auto fp8_to_f = [](uint8_t c) -> float {
        const float sign = (c & 0x80u) ? -1.0f : 1.0f;
        const int e = (c >> 3) & 0xf, m = c & 0x7;
        if (e == 0) return sign * std::ldexp((float)m / 8.0f, -6);
        if (e == 15 && m == 7) return 0.0f;
        return sign * std::ldexp(1.0f + (float)m / 8.0f, e - 7);
    };
    auto rand_e4m3 = [&]() -> uint8_t {
        const uint8_t e = (uint8_t)(3u + (rnd() % 7u));
        const uint8_t m = (uint8_t)(rnd() & 7u);
        return (uint8_t)(((rnd() & 1u) << 7) | (e << 3) | m);
    };

    const int H = 4, N = 128, BS = 16, kt = 132, M = 128, ctx = 2048;
    const int nb = ctx / BS, pages = nb, seqs = 1, win = 4;
    const float norm = 1.0f / std::sqrt((float)(H * N));

    std::vector<uint8_t> hq((size_t)M * H * N), hcache((size_t)pages * BS * kt, 0u);
    auto hqs = flash_rf32((size_t)M * H, 0.1f, 0.5f);
    auto hg  = flash_rf32((size_t)M * H, 0.1f, 1.0f);
    for (auto& x : hq) x = rand_e4m3();
    for (int t = 0; t < pages * BS; ++t) {
        uint8_t* rp = hcache.data() + (size_t)t * kt;
        for (int d = 0; d < N; ++d) rp[d] = rand_e4m3();
        const float ks = rndf(0.1f, 0.5f);
        std::memcpy(rp + 128, &ks, 4);
    }
    std::vector<int32_t> hbt(nb), hcu = { 0, M }, hpos(M);
    for (int b = 0; b < nb; ++b) hbt[b] = (b * 13 + 7) % pages;
    for (int r = 0; r < M; ++r) hpos[r] = ctx - M + r;

    DevBuf<uint8_t> dq(hq), dc(hcache);
    DevBuf<float>   dqs(hqs), dg(hg), dout((size_t)M * ctx);
    DevBuf<int32_t> dbt(hbt), dpos(hpos), dcu(hcu);

    RadTensor ts[] = {
        mk_t(dq.ptr, RAD_F8E4M3, {M, H, N}),
        mk_t(dqs.ptr, RAD_F32, {M, H}),
        mk_t(dg.ptr, RAD_F32, {M, H}),
        mk_t(dc.ptr, RAD_U8, {pages, 1, BS, kt}),
        mk_t(dbt.ptr, RAD_I32, {seqs, nb}),
        mk_t(dpos.ptr, RAD_I32, {M}),
        mk_t(dcu.ptr, RAD_I32, {seqs + 1}),
        mk_t(dout.ptr, RAD_F32, {M, ctx}),
    };
    RadParam ps[] = {
        RAD_INT("M", M), RAD_INT("n", N), RAD_INT("heads", H),
        RAD_INT("window", win), RAD_INT("block_size", BS),
        RAD_INT("seqs", seqs), RAD_STR("dtype", "fp8_e4m3"),
    };
    RadArgs a{ ts, 8, ps, 7, nullptr, 0, nullptr };
    check(k_dsa->launch(&a, nullptr) == RAD_OK, "nano dsa128 launch");
    HIPCHECK(hipDeviceSynchronize());

    auto go = dout.to_host();
    float max_e = 0.0f;
    bool inf_ok = true;
    for (int r = 0; r < M; ++r) {
        const int p = hpos[r];
        const bool chk_num = (r < 4 || r == 63 || r == 64 || r >= M - 4);
        for (int col = 0; col < ctx; ++col) {
            const float got = go[(size_t)r * ctx + col];
            if (col > p - win) {
                if (!std::isinf(got) || !(got < 0.0f)) inf_ok = false;
                continue;
            }
            if (!chk_num) continue;
            const int blk = hbt[col / BS];
            const uint8_t* kp = hcache.data() + ((size_t)blk * BS + (col % BS)) * kt;
            float ks = 0.0f; std::memcpy(&ks, kp + 128, 4);
            double sum = 0.0;
            for (int h = 0; h < H; ++h) {
                double dot = 0.0;
                for (int d = 0; d < N; ++d)
                    dot += (double)fp8_to_f(hq[((size_t)r * H + h) * N + d]) * (double)fp8_to_f(kp[d]);
                sum += std::max(0.0, dot * (double)hqs[(size_t)r * H + h] * (double)ks * (double)norm) *
                       (double)hg[(size_t)r * H + h];
            }
            const float ref = (float)sum;
            max_e = std::max(max_e, std::fabs(got - ref) / std::max(1.0f, std::fabs(ref)));
        }
    }
    check(inf_ok && max_e < 1e-4f, "nano dsa128 parity & causal mask");
    std::printf("  ok nano_dsa128 (H=4,kt=132,M=128,ctx=2048) max_e=%.2e inf=%d\n",
                max_e, (int)inf_ok);

    const char* bench = std::getenv("RADIANCE_NEMO_BENCH_DSA128");
    if (bench && bench[0] == '1' && !bench[1]) {
        const int max_ctx = 8192, max_nb = max_ctx / BS, max_m = 1024;
        DevBuf<uint8_t> bq((size_t)max_m * H * N), bc((size_t)max_nb * BS * kt);
        HIPCHECK(hipMemset(bq.ptr, 0x38, bq.count));
        HIPCHECK(hipMemset(bc.ptr, 0x38, bc.count));
        DevBuf<float> bqs(std::vector<float>((size_t)max_m * H, 0.25f));
        DevBuf<float> bg(std::vector<float>((size_t)max_m * H, 0.5f));
        DevBuf<float> bo((size_t)max_m * max_ctx);
        for (int bctx : {2048, 8192}) {
            const int bnb = bctx / BS;
            std::vector<int32_t> bbt(bnb);
            for (int b = 0; b < bnb; ++b) bbt[b] = b;
            DevBuf<int32_t> dbbt(bbt);
            for (int bm : {128, 512, 1024}) {
                std::vector<int32_t> bcu = { 0, bm }, bpos(bm);
                for (int r = 0; r < bm; ++r) bpos[r] = bctx - bm + r;
                DevBuf<int32_t> dbcu(bcu), dbpos(bpos);
                RadTensor bts[] = {
                    mk_t(bq.ptr, RAD_F8E4M3, {bm, H, N}),
                    mk_t(bqs.ptr, RAD_F32, {bm, H}),
                    mk_t(bg.ptr, RAD_F32, {bm, H}),
                    mk_t(bc.ptr, RAD_U8, {bnb, 1, BS, kt}),
                    mk_t(dbbt.ptr, RAD_I32, {1, bnb}),
                    mk_t(dbpos.ptr, RAD_I32, {bm}),
                    mk_t(dbcu.ptr, RAD_I32, {2}),
                    mk_t(bo.ptr, RAD_F32, {bm, bctx}),
                };
                RadParam bps[] = {
                    RAD_INT("M", bm), RAD_INT("n", N), RAD_INT("heads", H),
                    RAD_INT("window", win), RAD_INT("block_size", BS),
                    RAD_INT("seqs", 1), RAD_STR("dtype", "fp8_e4m3"),
                };
                RadArgs ba{ bts, 8, bps, 7, nullptr, 0, nullptr };
                const float us = time_gpu_us([&] {
                    check(k_dsa->launch(&ba, nullptr) == RAD_OK, "bench dsa128 launch");
                }, 5, 30);
                std::printf("BENCH dsa128 H=4 kt=132 M=%4d ctx=%4d | us=%.2f\n", bm, bctx, us);
            }
        }
    }
}

/* N5. MQA H=16 BQ=1 (default) + BQ=2 (opt-in) parity (M in {64,65,128}, oq_g in {0,128,256})
 * + RADIANCE_NEMO_BENCH_MQA16=1 A/B bench. */
void test_nano_mqa_h16(const RadKernelInfo* k_h16, const RadKernelInfo* k_h16_stock) {
    check(k_h16 && k_h16_stock, "nano mqa_attn_sparse h16 rows present");
    if (!k_h16 || !k_h16_stock) return;
    const char* ebq = std::getenv("RADIANCE_NEMO_MQA_H16_BQ2");
    const int bq2_on = (ebq && ebq[0] == '1' && !ebq[1]) ? 1 : 0;

    auto fp8_to_f = [](uint8_t c) -> float {
        const float sign = (c & 0x80u) ? -1.0f : 1.0f;
        const int e = (c >> 3) & 0xf, m = c & 0x7;
        if (e == 0) return sign * std::ldexp((float)m / 8.0f, -6);
        if (e == 15 && m == 7) return 0.0f;
        return sign * std::ldexp(1.0f + (float)m / 8.0f, e - 7);
    };
    auto rand_e4m3 = [&]() -> uint8_t {
        const uint8_t e = (uint8_t)(3u + (rnd() % 7u));
        const uint8_t m = (uint8_t)(rnd() & 7u);
        return (uint8_t)(((rnd() & 1u) << 7) | (e << 3) | m);
    };

    const int H = 16, D = 256, BS = 16, pages = 12, max_sel = 40, row_b = 528;
    const float scale = 1.0f / std::sqrt((float)D);
    std::vector<uint8_t> hkv((size_t)pages * BS * row_b, 0u);
    for (int t = 0; t < pages * BS; ++t) {
        uint8_t* rp = hkv.data() + (size_t)t * row_b;
        for (int d = 0; d < 2 * D; ++d) rp[d] = rand_e4m3();
        float sc[4] = { rndf(0.05f, 0.2f), rndf(0.05f, 0.2f), rndf(0.05f, 0.2f), rndf(0.05f, 0.2f) };
        std::memcpy(rp + 512, sc, 16);
    }
    DevBuf<uint8_t> dkv(hkv);

    for (int rows : {64, 65, 128}) {
        auto hq = flash_rbf((size_t)rows * H * D, -0.5f, 0.5f);
        std::vector<int32_t> hsl((size_t)rows * max_sel, -1), hlen((size_t)rows);
        for (int r = 0; r < rows; ++r) {
            const int L = ((r & 1) == 0) ? (19 + (int)(rnd() % 21u)) : (3 + (int)(rnd() % 14u));
            hlen[r] = L;
            for (int j = 0; j < L; ++j) {
                if ((r & 3) == 1 && j < 16 && j < hlen[r - 1])
                    hsl[(size_t)r * max_sel + j] = hsl[(size_t)(r - 1) * max_sel + j];
                else
                    hsl[(size_t)r * max_sel + j] = (int32_t)(rnd() % (uint32_t)(pages * BS));
            }
        }
        /* Pair 0: aligned-fast prefix (first 16 matching, unequal lengths 28 vs 21, all valid >= 0). */
        hlen[0] = 28;
        hlen[1] = 21;
        for (int j = 0; j < 16; ++j) {
            const int32_t sl = (j * 5 + 3) % (pages * BS);
            hsl[j] = sl;
            hsl[(size_t)max_sel + j] = sl;
        }
        for (int j = 16; j < hlen[0]; ++j) hsl[j] = (int32_t)(rnd() % (uint32_t)(pages * BS));
        for (int j = 16; j < hlen[1]; ++j) hsl[(size_t)max_sel + j] = (int32_t)(rnd() % (uint32_t)(pages * BS));
        /* Exercise asymmetric empty-selection row (my_mask == 0 on pair 1 while pair 0 runs). */
        if (rows == 65) hlen[rows - 2] = 0;

        std::vector<float> ref_out((size_t)rows * H * D, 0.0f);
        for (int r = 0; r < rows; ++r) {
            const int L = hlen[r];
            if (L == 0) continue;
            for (int h = 0; h < H; ++h) {
                std::vector<double> sc(L, 0.0);
                double mx = -1e30;
                for (int j = 0; j < L; ++j) {
                    const uint8_t* rp = hkv.data() + (size_t)hsl[(size_t)r * max_sel + j] * row_b;
                    float kvs[4]; std::memcpy(kvs, rp + 512, 16);
                    double s0 = 0.0, s1 = 0.0;
                    for (int d = 0; d < 128; ++d)
                        s0 += (double)bf2f(hq[((size_t)r * H + h) * D + d]) * (double)fp8_to_f(rp[d]);
                    for (int d = 128; d < 256; ++d)
                        s1 += (double)bf2f(hq[((size_t)r * H + h) * D + d]) * (double)fp8_to_f(rp[d]);
                    sc[j] = (s0 * kvs[0] + s1 * kvs[1]) * (double)scale;
                    mx = std::max(mx, sc[j]);
                }
                double den = 0.0;
                for (int j = 0; j < L; ++j) { sc[j] = std::exp(sc[j] - mx); den += sc[j]; }
                std::vector<double> acc(D, 0.0);
                for (int j = 0; j < L; ++j) {
                    const double p = sc[j] / den;
                    const uint8_t* rp = hkv.data() + (size_t)hsl[(size_t)r * max_sel + j] * row_b;
                    float kvs[4]; std::memcpy(kvs, rp + 512, 16);
                    for (int d = 0; d < 128; ++d) acc[d] += p * (double)fp8_to_f(rp[256 + d]) * kvs[2];
                    for (int d = 128; d < 256; ++d) acc[d] += p * (double)fp8_to_f(rp[256 + d]) * kvs[3];
                }
                for (int d = 0; d < D; ++d) ref_out[((size_t)r * H + h) * D + d] = (float)acc[d];
            }
        }

        DevBuf<uint16_t> dq(hq), dout((size_t)rows * H * D);
        DevBuf<int32_t> dsl(hsl), dlen(hlen);
        struct Run { const RadKernelInfo* k; int grp; const char* kind; };
        const Run runs[] = {
            { k_h16,       0,   "nemo"  },
            { k_h16_stock, 0,   "stock" },
            { k_h16_stock, 128, "stock" },
            { k_h16_stock, 256, "stock" },
        };
        {
            /* Cover BOTH BQ=1 (default) and BQ=2 (opt-in split-D) on every active H=16 row. */
            ScopedEnv env_bq2("RADIANCE_NEMO_MQA_H16_BQ2");
            for (int bq2_mode : {0, 1}) {
                env_bq2.set(bq2_mode ? "1" : "0");
                for (const Run& rn : runs) {
                    const int grp = rn.grp;
                    const int sg = grp ? grp : 256;
                    DevBuf<int8_t> doq((size_t)rows * H * D);
                    DevBuf<float>  dos((size_t)rows * (H * D / sg));
                    HIPCHECK(hipMemset(dout.ptr, 0, (size_t)rows * H * D * sizeof(uint16_t)));
                    RadTensor ts[] = {
                        mk_t(dq.ptr, RAD_BF16, {rows, H, D}),
                        mk_t(dkv.ptr, RAD_U8, {pages, 1, BS, row_b}),
                        mk_t(dsl.ptr, RAD_I32, {rows, max_sel}),
                        mk_t(dlen.ptr, RAD_I32, {rows}),
                        mk_t(dout.ptr, RAD_BF16, {rows, H, D}),
                        mk_t(doq.ptr, RAD_I8, {rows, H * D}),
                        mk_t(dos.ptr, RAD_F32, {rows, H * D / sg}),
                    };
                    RadParam ps[] = {
                        RAD_INT("M", rows), RAD_INT("heads", H), RAD_INT("head_dim", D),
                        RAD_INT("block_size", BS), RAD_F64("scale", scale),
                        RAD_STR("dtype", "bf16"), RAD_STR("kv_dtype", "fp8_ds"),
                    };
                    RadArgs a{ ts, grp ? 7 : 5, ps, 7, nullptr, 0, nullptr };
                    check(rn.k->launch(&a, nullptr) == RAD_OK, "nano mqa h16 launch");
                    HIPCHECK(hipDeviceSynchronize());
                    auto go = dout.to_host();
                    float max_e = 0.0f;
                    std::vector<float> gof(go.size());
                    for (size_t i = 0; i < go.size(); ++i) {
                        gof[i] = bf2f(go[i]);
                        max_e = std::max(max_e, std::fabs(gof[i] - ref_out[i]) / std::max(1.0f, std::fabs(ref_out[i])));
                    }
                    bool oq_ok = true; int md_q = 0; float ms_r = 0.0f;
                    if (grp) {
                        std::vector<int8_t> rq; std::vector<float> rs;
                        ref_had_quant_i8g(gof, rows, H * D, grp, rq, rs);
                        flash_check_q8(doq.to_host(), dos.to_host(), rq, rs, md_q, ms_r);
                        oq_ok = (md_q <= 1 && ms_r < 1e-5f);
                    }
                    check(max_e < 2e-2f && oq_ok, "nano mqa h16 parity & fused o_q");
                    std::printf("  ok nano_mqa_h16_%-5s (M=%3d,oq_g=%3d,bq2=%d) max_e=%.2e oq_md=%d ms_r=%.2e\n",
                                rn.kind, rows, grp, bq2_mode, max_e, md_q, ms_r);
                }
            }
        }
    }

    const char* bench = std::getenv("RADIANCE_NEMO_BENCH_MQA16");
    if (bench && bench[0] == '1' && !bench[1]) {
        const int b_pages = 256, b_sel = 2048, b_slots = b_pages * BS;
        std::vector<uint8_t> bkv((size_t)b_slots * row_b, 0u);
        for (int t = 0; t < b_slots; ++t) {
            uint8_t* rp = bkv.data() + (size_t)t * row_b;
            for (int d = 0; d < 2 * D; ++d) rp[d] = rand_e4m3();
            float sc[4] = { 0.1f, 0.1f, 0.1f, 0.1f };
            std::memcpy(rp + 512, sc, 16);
        }
        DevBuf<uint8_t> dbkv(bkv);
        for (int rows : {128, 512, 1024}) {
            auto bq = flash_rbf((size_t)rows * H * D, -0.5f, 0.5f);
            std::vector<int32_t> bsl((size_t)rows * b_sel), blen((size_t)rows, b_sel);
            for (int r = 0; r < rows; ++r) {
                const int base = (r & ~1) % (b_slots - b_sel);
                for (int j = 0; j < b_sel; ++j) {
                    const bool diff = ((r & 1) != 0) && ((j & 3) == 3);
                    bsl[(size_t)r * b_sel + j] = (base + j + (diff ? 16 : 0)) % b_slots;
                }
            }
            DevBuf<uint16_t> dq(bq), dout((size_t)rows * H * D);
            DevBuf<int32_t> dsl(bsl), dlen(blen);
            DevBuf<int8_t> doq((size_t)rows * H * D);
            DevBuf<float>  dos((size_t)rows * (H * D / 256));
            RadTensor ts[] = {
                mk_t(dq.ptr, RAD_BF16, {rows, H, D}),
                mk_t(dbkv.ptr, RAD_U8, {b_pages, 1, BS, row_b}),
                mk_t(dsl.ptr, RAD_I32, {rows, b_sel}),
                mk_t(dlen.ptr, RAD_I32, {rows}),
                mk_t(dout.ptr, RAD_BF16, {rows, H, D}),
                mk_t(doq.ptr, RAD_I8, {rows, H * D}),
                mk_t(dos.ptr, RAD_F32, {rows, H * D / 256}),
            };
            RadParam ps[] = {
                RAD_INT("M", rows), RAD_INT("heads", H), RAD_INT("head_dim", D),
                RAD_INT("block_size", BS), RAD_F64("scale", scale),
                RAD_STR("dtype", "bf16"), RAD_STR("kv_dtype", "fp8_ds"),
            };
            RadArgs a{ ts, 7, ps, 7, nullptr, 0, nullptr };
            const float us = time_gpu_us([&] {
                check(k_h16_stock->launch(&a, nullptr) == RAD_OK, "bench mqa16 launch");
            }, 5, 30);
            std::printf("BENCH mqa16 rows=%4d H=16 max_sel=2048 oq_g=256 bq2=%d | us=%.2f\n",
                        rows, bq2_on, us);
        }
    }
}

/* N6. Nano TP4 (W=4, n=3072, n_lat=768, pack=3840) & TP2 (W=2, n=768, n=3072, overlap=1)
 * Collective Loopback Parity via _host twins (runs safely on 1..4 GPUs). */
void test_nano_collectives_tp4_tp2(int n_k, const RadKernelInfo* (*ka)(int)) {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
        std::printf("  skip nano_collectives_tp4_tp2 (ndev=%d)\n", ndev);
        return;
    }

    auto rel_rmse = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = (double)a[i] - (double)b[i];
            num += d * d; den += (double)b[i] * (double)b[i];
        }
        return (den > 0.0) ? (float)std::sqrt(num / den) : (float)std::sqrt(num);
    };
    auto sum_ranks_bf16 = [](const std::vector<std::vector<uint16_t>>& u, int W, size_t idx) -> uint16_t {
        float acc = 0.0f;
        for (int r = 0; r < W; ++r) acc += bf2f(u[r][idx]);
        return f2bf(acc);
    };

    int tp_seq = 95000;
    const int n = 3072, n_lat = 768, ns = 3, top_k = 4;
    const float mf = 0.1f, eps = 1e-5f;

    /* Helper to run ar_rmsnorm_had_quant_i8g (W=4 or W=2, n=768, wire=0/6, ov=0/1, g=128/256). */
    auto run_ar_rmshq = [&](const RadKernelInfo* kp, int W, int wire, int ov, int grp, int M,
                            const char* label) {
        if (!kp) return;
#ifdef _WIN32
        /* Brilliance: ranks sharing a card are a one-GPU loopback, which Windows skips (see main). */
        if (ndev < W) { std::printf("SKIP %s: W=%d on %d GPU(s) (Windows: one rank per card)\n", label, W, ndev); return; }
#endif
        std::vector<hipStream_t> st(W, nullptr);
        for (int r = 0; r < W; ++r) {
            HIPCHECK(hipSetDevice(r % ndev));
            HIPCHECK(hipStreamCreateWithFlags(&st[r], hipStreamNonBlocking));
        }
        const float wadd = 0.25f;
        std::vector<std::vector<uint16_t>> hx(W);
        for (int r = 0; r < W; ++r) hx[r] = flash_rbf((size_t)M * n_lat, -0.5f, 0.5f);
        auto hres = flash_rbf((size_t)M * n_lat, -0.6f, 0.6f);
        auto hw   = flash_rf32(n_lat, 0.5f, 1.5f);
        std::vector<float> ref_x((size_t)M * n_lat), ref_res((size_t)M * n_lat), ref_ob((size_t)M * n_lat);
        for (int m = 0; m < M; ++m) {
            double ss = 0.0;
            for (int c = 0; c < n_lat; ++c) {
                const size_t idx = (size_t)m * n_lat + c;
                ref_x[idx] = bf2f(sum_ranks_bf16(hx, W, idx));
                ref_res[idx] = bf2f(f2bf(bf2f(hres[idx]) + ref_x[idx]));
                ss += (double)ref_res[idx] * ref_res[idx];
            }
            const float inv = 1.0f / std::sqrt((float)(ss / n_lat) + eps);
            for (int c = 0; c < n_lat; ++c) {
                const size_t idx = (size_t)m * n_lat + c;
                ref_ob[idx] = bf2f(f2bf((ref_res[idx] * inv) * (hw[c] + wadd)));
            }
        }
        std::vector<void*> inst(W, nullptr);
        RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n_lat),
                          RAD_INT("wire", wire), RAD_INT("tp_group", tp_seq++) };
        {
            std::vector<std::thread> th;
            for (int r = 0; r < W; ++r) {
                th.emplace_back([&, r] {
                    HIPCHECK(hipSetDevice(r % ndev));
                    check(kp->init(ip, 5, r, W, &inst[r]) == RAD_OK, "nano ar_rmshq init");
                });
            }
            for (auto& t : th) t.join();
        }
        std::vector<std::unique_ptr<DevBuf<uint16_t>>> dx0(W), dx1(W), drs0(W), drs1(W), dob0(W), dob1(W);
        std::vector<std::unique_ptr<DevBuf<int8_t>>> dq0(W), dq1(W);
        std::vector<std::unique_ptr<DevBuf<float>>> dw(W), ds0(W), ds1(W);
        for (int r = 0; r < W; ++r) {
            HIPCHECK(hipSetDevice(r % ndev));
            dx0[r].reset(new DevBuf<uint16_t>(hx[r])); dx1[r].reset(new DevBuf<uint16_t>(hx[r]));
            drs0[r].reset(new DevBuf<uint16_t>(hres)); drs1[r].reset(new DevBuf<uint16_t>(hres));
            dob0[r].reset(new DevBuf<uint16_t>((size_t)M * n_lat)); dob1[r].reset(new DevBuf<uint16_t>((size_t)M * n_lat));
            dw[r].reset(new DevBuf<float>(hw));
            dq0[r].reset(new DevBuf<int8_t>((size_t)M * n_lat)); dq1[r].reset(new DevBuf<int8_t>((size_t)M * n_lat));
            ds0[r].reset(new DevBuf<float>((size_t)M * (n_lat / grp))); ds1[r].reset(new DevBuf<float>((size_t)M * (n_lat / grp)));
        }
        for (int ch : {0, 1}) {
            std::vector<std::thread> th;
            for (int r = 0; r < W; ++r) {
                th.emplace_back([&, r, ch] {
                    HIPCHECK(hipSetDevice(r % ndev));
                    RadTensor ts[] = {
                        mk_t(ch ? dx1[r]->ptr  : dx0[r]->ptr,  RAD_BF16, {M, n_lat}),
                        mk_t(ch ? drs1[r]->ptr : drs0[r]->ptr, RAD_BF16, {M, n_lat}),
                        mk_t(dw[r]->ptr,                       RAD_F32,  {n_lat}),
                        mk_t(ch ? dq1[r]->ptr  : dq0[r]->ptr,  RAD_I8,   {M, n_lat}),
                        mk_t(ch ? ds1[r]->ptr  : ds0[r]->ptr,  RAD_F32,  {M, n_lat / grp}),
                        mk_t(ch ? dob1[r]->ptr : dob0[r]->ptr, RAD_BF16, {M, n_lat}),
                    };
                    RadParam ps[] = {
                        RAD_INT("M", M), RAD_INT("n", n_lat), RAD_F64("eps", eps),
                        RAD_INT("group", grp), RAD_INT("world_size", W),
                        RAD_STR("dtype", "bf16"), RAD_F64("wadd", wadd),
                        RAD_INT("wire", wire), RAD_INT("overlap", ov), RAD_INT("chain", ch),
                    };
                    RadArgs a{ ts, 6, ps, 10, nullptr, 0, inst[r] };
                    check(kp->launch(&a, st[r]) == RAD_OK, "nano ar_rmshq launch");
                });
            }
            for (auto& t : th) t.join();
            for (int r = 0; r < W; ++r) { HIPCHECK(hipSetDevice(r % ndev)); HIPCHECK(hipStreamSynchronize(st[r])); }
        }
        auto x0 = dx0[0]->to_host(), r0 = drs0[0]->to_host(), o0 = dob0[0]->to_host();
        auto q0 = dq0[0]->to_host();
        auto s0 = ds0[0]->to_host();
        bool ch_eq = (x0 == dx1[0]->to_host() && r0 == drs1[0]->to_host() &&
                      o0 == dob1[0]->to_host() && q0 == dq1[0]->to_host() && s0 == ds1[0]->to_host());
        bool rank_eq = true;
        for (int r = 1; r < W; ++r)
            rank_eq = rank_eq && (dx0[r]->to_host() == x0 && drs0[r]->to_host() == r0 &&
                                  dob0[r]->to_host() == o0 && dq0[r]->to_host() == q0 && ds0[r]->to_host() == s0);
        std::vector<float> gx(x0.size()), gr(r0.size()), go(o0.size());
        for (size_t i = 0; i < x0.size(); ++i) { gx[i] = bf2f(x0[i]); gr[i] = bf2f(r0[i]); go[i] = bf2f(o0[i]); }
        const float x_err = rel_rmse(gx, ref_x), r_err = rel_rmse(gr, ref_res), o_err = rel_rmse(go, ref_ob);
        std::vector<int8_t> rq; std::vector<float> rs;
        ref_had_quant_i8g(go, M, n_lat, grp, rq, rs);
        int md_q = 0; float ms = 0.0f;
        flash_check_q8(q0, s0, rq, rs, md_q, ms);
        for (int r = 0; r < W; ++r) {
            HIPCHECK(hipSetDevice(r % ndev));
            if (inst[r]) kp->fini(inst[r]);
            HIPCHECK(hipStreamDestroy(st[r]));
        }
        const float tol = (wire == 6) ? 0.05f : 1e-3f;
        check(ch_eq && rank_eq && x_err < tol && r_err < tol && o_err < tol && md_q <= 1 && ms < 1e-5f,
              "nano ar_rmshq parity");
        std::printf("  ok %-28s (W=%d,w=%d,ov=%d,g=%3d,M=%2d) o=%.2e qd=%d rk=%d ch=%d\n",
                    label, W, wire, ov, grp, M, o_err, md_q, (int)rank_eq, (int)ch_eq);
    };

    /* Helper to run WHT6 wres collectives (W=4 or W=2, n=3072, ov=0/1, mode 0=r1/1=r2/2=ro). */
    auto run_wht6_n3072 = [&](const RadKernelInfo* kp, int W, int mode, int red_u2, int ov, int M,
                              const char* label) {
        if (!kp) return;
#ifdef _WIN32
        /* Brilliance: ranks sharing a card are a one-GPU loopback, which Windows skips (see main). */
        if (ndev < W) { std::printf("SKIP %s: W=%d on %d GPU(s) (Windows: one rank per card)\n", label, W, ndev); return; }
#endif
        const int grp = 256;
        std::vector<hipStream_t> st(W, nullptr);
        for (int r = 0; r < W; ++r) {
            HIPCHECK(hipSetDevice(r % ndev));
            HIPCHECK(hipStreamCreateWithFlags(&st[r], hipStreamNonBlocking));
        }
        std::vector<std::vector<uint16_t>> hu(W), hu2(W);
        for (int r = 0; r < W; ++r) {
            hu[r]  = flash_rbf((size_t)M * n, -0.5f, 0.5f);
            hu2[r] = flash_rbf((size_t)M * n, -0.5f, 0.5f);
        }
        auto hS0 = flash_rbf((size_t)M * ns * n, -0.75f, 0.75f);
        auto hwl = flash_rf32(ns), hrl = flash_rf32(ns), hr1 = flash_rf32(ns), hr2 = flash_rf32(ns), hro = flash_rf32(ns);
        auto hw1 = flash_rf32(n, 0.5f, 1.5f), hw2 = flash_rf32(n, 0.5f, 1.5f), hwo = flash_rf32(n, 0.5f, 1.5f);
        float beta[3], gamma[3], f1[3], f2[3], fo[3];
        for (int s = 0; s < ns; ++s) {
            beta[s]  = bf2f(f2bf(2.0f * sigmoidf_(hwl[s])));
            gamma[s] = bf2f(f2bf(1.0f - mf * sigmoidf_(-hrl[s])));
            f1[s] = bf2f(f2bf(sigmoidf_(hr1[s])));
            f2[s] = bf2f(f2bf(sigmoidf_(hr2[s])));
            fo[s] = bf2f(f2bf(sigmoidf_(hro[s])));
        }
        std::vector<float> ref_S((size_t)M * ns * n), rx1((size_t)M * n), rx2((size_t)M * n), ry((size_t)M * n);
        for (int m = 0; m < M; ++m) {
            double ss1 = 0.0, ss2 = 0.0, sso = 0.0;
            for (int c = 0; c < n; ++c) {
                const size_t iu = (size_t)m * n + c;
                float acc = 0.0f;
                for (int r = 0; r < W; ++r)
                    acc += red_u2 ? (bf2f(hu[r][iu]) + bf2f(hu2[r][iu])) : bf2f(hu[r][iu]);
                if (!red_u2) acc += bf2f(hu2[0][iu]);
                const float uv = bf2f(f2bf(acc));
                float a1 = 0.0f, a2 = 0.0f, ao = 0.0f;
                for (int s = 0; s < ns; ++s) {
                    const size_t si = ((size_t)m * ns + s) * n + c;
                    const float sv = bf2f(f2bf(bf2f(f2bf(bf2f(hS0[si]) * gamma[s])) + uv * beta[s]));
                    ref_S[si] = sv;
                    a1 += f1[s] * sv; a2 += f2[s] * sv; ao += fo[s] * sv;
                }
                rx1[iu] = bf2f(f2bf(a1)); rx2[iu] = bf2f(f2bf(a2)); ry[iu] = bf2f(f2bf(ao));
                ss1 += (double)rx1[iu] * rx1[iu]; ss2 += (double)rx2[iu] * rx2[iu]; sso += (double)ry[iu] * ry[iu];
            }
            const float r1 = 1.0f / std::sqrt((float)(ss1 / n) + eps);
            const float r2 = 1.0f / std::sqrt((float)(ss2 / n) + eps);
            const float ro = 1.0f / std::sqrt((float)(sso / n) + eps);
            for (int c = 0; c < n; ++c) {
                const size_t iu = (size_t)m * n + c;
                rx1[iu] = bf2f(f2bf(rx1[iu] * r1 * hw1[c]));
                rx2[iu] = bf2f(f2bf(rx2[iu] * r2 * hw2[c]));
                ry[iu]  = bf2f(f2bf(ry[iu] * ro * hwo[c]));
            }
        }
        std::vector<void*> inst(W, nullptr);
        RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                          RAD_INT("tp_group", tp_seq++) };
        {
            std::vector<std::thread> th;
            for (int r = 0; r < W; ++r) {
                th.emplace_back([&, r] {
                    HIPCHECK(hipSetDevice(r % ndev));
                    check(kp->init(ip, 4, r, W, &inst[r]) == RAD_OK, "nano wht6 init");
                });
            }
            for (auto& t : th) t.join();
        }
        std::vector<std::unique_ptr<DevBuf<uint16_t>>> du(W), du2(W), dS(W), dx1(W), dx2(W), dy(W);
        std::vector<std::unique_ptr<DevBuf<int8_t>>> dq1(W), dq2(W);
        std::vector<std::unique_ptr<DevBuf<float>>> ds1(W), ds2(W), dwl(W), drl(W), dr1(W), dr2(W), dro(W), dw1(W), dw2(W), dwo(W);
        for (int r = 0; r < W; ++r) {
            HIPCHECK(hipSetDevice(r % ndev));
            du[r].reset(new DevBuf<uint16_t>(hu[r]));
            du2[r].reset(new DevBuf<uint16_t>(red_u2 ? hu2[r] : hu2[0]));
            dS[r].reset(new DevBuf<uint16_t>(hS0));
            dwl[r].reset(new DevBuf<float>(hwl)); drl[r].reset(new DevBuf<float>(hrl));
            dr1[r].reset(new DevBuf<float>(hr1)); dr2[r].reset(new DevBuf<float>(hr2)); dro[r].reset(new DevBuf<float>(hro));
            dw1[r].reset(new DevBuf<float>(hw1)); dw2[r].reset(new DevBuf<float>(hw2)); dwo[r].reset(new DevBuf<float>(hwo));
            dx1[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dx2[r].reset(new DevBuf<uint16_t>((size_t)M * n));
            dy[r].reset(new DevBuf<uint16_t>((size_t)M * n));
            dq1[r].reset(new DevBuf<int8_t>((size_t)M * n)); dq2[r].reset(new DevBuf<int8_t>((size_t)M * n));
            ds1[r].reset(new DevBuf<float>((size_t)M * (n / grp))); ds2[r].reset(new DevBuf<float>((size_t)M * (n / grp)));
        }
        {
            std::vector<std::thread> th;
            for (int r = 0; r < W; ++r) {
                th.emplace_back([&, r] {
                    HIPCHECK(hipSetDevice(r % ndev));
                    if (mode == 0) {
                        RadTensor ts[] = {
                            mk_t(du[r]->ptr, RAD_BF16, {M, n}), mk_t(du2[r]->ptr, RAD_BF16, {M, n}),
                            mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                            mk_t(dS[r]->ptr, RAD_BF16, {M, ns * n}),
                            mk_t(dr1[r]->ptr, RAD_F32, {ns}), mk_t(dw1[r]->ptr, RAD_F32, {n}),
                            mk_t(dq1[r]->ptr, RAD_I8, {M, n}), mk_t(ds1[r]->ptr, RAD_F32, {M, n / grp}),
                            mk_t(dx1[r]->ptr, RAD_BF16, {M, n}),
                        };
                        RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                          RAD_INT("streams", ns), RAD_INT("group", grp),
                                          RAD_F64("max_forget", mf), RAD_F64("eps", eps),
                                          RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2),
                                          RAD_INT("overlap", ov), RAD_INT("chain", 0) };
                        RadArgs a{ ts, 10, ps, 11, nullptr, 0, inst[r] };
                        check(kp->launch(&a, st[r]) == RAD_OK, "nano wht6 r1 launch");
                    } else if (mode == 1) {
                        RadTensor ts[] = {
                            mk_t(du[r]->ptr, RAD_BF16, {M, n}), mk_t(du2[r]->ptr, RAD_BF16, {M, n}),
                            mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                            mk_t(dS[r]->ptr, RAD_BF16, {M, ns * n}),
                            mk_t(dr1[r]->ptr, RAD_F32, {ns}), mk_t(dw1[r]->ptr, RAD_F32, {n}),
                            mk_t(dr2[r]->ptr, RAD_F32, {ns}), mk_t(dw2[r]->ptr, RAD_F32, {n}),
                            mk_t(dq1[r]->ptr, RAD_I8, {M, n}), mk_t(ds1[r]->ptr, RAD_F32, {M, n / grp}),
                            mk_t(dx1[r]->ptr, RAD_BF16, {M, n}),
                            mk_t(dq2[r]->ptr, RAD_I8, {M, n}), mk_t(ds2[r]->ptr, RAD_F32, {M, n / grp}),
                            mk_t(dx2[r]->ptr, RAD_BF16, {M, n}),
                        };
                        RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                          RAD_INT("streams", ns), RAD_INT("group", grp),
                                          RAD_F64("max_forget", mf), RAD_F64("eps", eps),
                                          RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2),
                                          RAD_INT("overlap", ov), RAD_INT("chain", 0) };
                        RadArgs a{ ts, 15, ps, 11, nullptr, 0, inst[r] };
                        check(kp->launch(&a, st[r]) == RAD_OK, "nano wht6 r2 launch");
                    } else {
                        RadTensor ts[] = {
                            mk_t(du[r]->ptr, RAD_BF16, {M, n}), mk_t(du2[r]->ptr, RAD_BF16, {M, n}),
                            mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                            mk_t(dS[r]->ptr, RAD_BF16, {M, ns * n}),
                            mk_t(dro[r]->ptr, RAD_F32, {ns}), mk_t(dwo[r]->ptr, RAD_F32, {n}),
                            mk_t(dy[r]->ptr, RAD_BF16, {M, n}),
                        };
                        RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                          RAD_INT("streams", ns), RAD_F64("max_forget", mf),
                                          RAD_F64("eps", eps), RAD_STR("dtype", "bf16"),
                                          RAD_INT("reduce_u2", red_u2), RAD_INT("overlap", ov),
                                          RAD_INT("chain", 0) };
                        RadArgs a{ ts, 8, ps, 10, nullptr, 0, inst[r] };
                        check(kp->launch(&a, st[r]) == RAD_OK, "nano wht6 ro launch");
                    }
                });
            }
            for (auto& t : th) t.join();
            for (int r = 0; r < W; ++r) { HIPCHECK(hipSetDevice(r % ndev)); HIPCHECK(hipStreamSynchronize(st[r])); }
        }
        auto s0 = dS[0]->to_host();
        bool rank_eq = true;
        for (int r = 1; r < W; ++r) rank_eq = rank_eq && (dS[r]->to_host() == s0);
        std::vector<float> gfS(s0.size());
        for (size_t i = 0; i < s0.size(); ++i) gfS[i] = bf2f(s0[i]);
        const float s_err = rel_rmse(gfS, ref_S);
        float out_err = 0.0f; int md_q = 0;
        if (mode == 0 || mode == 1) {
            auto x10 = dx1[0]->to_host();
            auto q10 = dq1[0]->to_host();
            auto c10 = ds1[0]->to_host();
            for (int r = 1; r < W; ++r)
                rank_eq = rank_eq && (dx1[r]->to_host() == x10 && dq1[r]->to_host() == q10 && ds1[r]->to_host() == c10);
            std::vector<float> gx(x10.size());
            for (size_t i = 0; i < x10.size(); ++i) gx[i] = bf2f(x10[i]);
            out_err = std::max(out_err, rel_rmse(gx, rx1));
            std::vector<int8_t> rq; std::vector<float> rs;
            ref_had_quant_i8g(gx, M, n, grp, rq, rs);
            float ms = 0.0f; flash_check_q8(q10, c10, rq, rs, md_q, ms);
            check(ms < 1e-5f, "nano wht6 p1 scale");
        }
        if (mode == 1) {
            auto x20 = dx2[0]->to_host();
            auto q20 = dq2[0]->to_host();
            auto c20 = ds2[0]->to_host();
            for (int r = 1; r < W; ++r)
                rank_eq = rank_eq && (dx2[r]->to_host() == x20 && dq2[r]->to_host() == q20 && ds2[r]->to_host() == c20);
            std::vector<float> gx(x20.size());
            for (size_t i = 0; i < x20.size(); ++i) gx[i] = bf2f(x20[i]);
            out_err = std::max(out_err, rel_rmse(gx, rx2));
            std::vector<int8_t> rq; std::vector<float> rs;
            ref_had_quant_i8g(gx, M, n, grp, rq, rs);
            int md2 = 0; float ms2 = 0.0f; flash_check_q8(q20, c20, rq, rs, md2, ms2);
            md_q = std::max(md_q, md2); check(ms2 < 1e-5f, "nano wht6 p2 scale");
        }
        if (mode == 2) {
            auto y0 = dy[0]->to_host();
            for (int r = 1; r < W; ++r) rank_eq = rank_eq && (dy[r]->to_host() == y0);
            std::vector<float> gy(y0.size());
            for (size_t i = 0; i < y0.size(); ++i) gy[i] = bf2f(y0[i]);
            out_err = rel_rmse(gy, ry);
        }
        for (int r = 0; r < W; ++r) {
            HIPCHECK(hipSetDevice(r % ndev));
            if (inst[r]) kp->fini(inst[r]);
            HIPCHECK(hipStreamDestroy(st[r]));
        }
        check(rank_eq && s_err < 0.05f && out_err < 0.05f && md_q <= 1, "nano wht6 parity");
        std::printf("  ok %-28s (W=%d,ov=%d,M=%2d) s=%.2e o=%.2e qd=%d rk=%d\n",
                    label, W, ov, M, s_err, out_err, md_q, (int)rank_eq);
    };

    /* Part 6A: Nano TP4 (W=4) full decode + pack=3840 + WHT6 + ar_rmsnorm + MTP (incl. join_dual). */
#ifdef _WIN32
    /* Brilliance: four ranks on fewer than four cards are a one-GPU loopback (see main). */
    if (gpu_test_allow_ranks(4, ndev, "nano_tp4_collectives"))
#endif
    {
        const int W = 4;
        std::vector<hipStream_t> st(W, nullptr);
        for (int r = 0; r < W; ++r) {
            HIPCHECK(hipSetDevice(r % ndev));
            HIPCHECK(hipStreamCreateWithFlags(&st[r], hipStreamNonBlocking));
        }
        auto run_init = [&](const RadKernelInfo* kp, RadParam* ip, int np, std::vector<void*>& inst) {
            inst.assign(W, nullptr);
            std::vector<std::thread> th;
            for (int r = 0; r < W; ++r) {
                th.emplace_back([&, r] {
                    HIPCHECK(hipSetDevice(r % ndev));
                    check(kp->init(ip, np, r, W, &inst[r]) == RAD_OK, "nano tp4 init");
                });
            }
            for (auto& t : th) t.join();
        };
        auto run_fini = [&](const RadKernelInfo* kp, std::vector<void*>& inst) {
            for (int r = 0; r < W; ++r) { HIPCHECK(hipSetDevice(r % ndev)); if (inst[r]) kp->fini(inst[r]); }
        };
        auto run_sync = [&]() {
            for (int r = 0; r < W; ++r) { HIPCHECK(hipSetDevice(r % ndev)); HIPCHECK(hipStreamSynchronize(st[r])); }
        };

        /* 6A.1: ar_wres_write_read{,2,out}_nrank_n3072 */
        auto run_wres4 = [&](const RadKernelInfo* kp, int mode, int grp, int red_u2, const char* label) {
            if (!kp) return;
            const int M = 4;
            std::vector<std::vector<uint16_t>> hu(W), hu2(W);
            for (int r = 0; r < W; ++r) {
                hu[r]  = flash_rbf((size_t)M * n, -0.5f, 0.5f);
                hu2[r] = flash_rbf((size_t)M * n, -0.5f, 0.5f);
            }
            auto hS0 = flash_rbf((size_t)M * ns * n, -0.75f, 0.75f);
            auto hwl = flash_rf32(ns), hrl = flash_rf32(ns), hr1 = flash_rf32(ns), hr2 = flash_rf32(ns), hro = flash_rf32(ns);
            auto hw1 = flash_rf32(n, 0.5f, 1.5f), hw2 = flash_rf32(n, 0.5f, 1.5f), hwo = flash_rf32(n, 0.5f, 1.5f);
            float beta[3], gamma[3], f1[3], f2[3], fo[3];
            for (int s = 0; s < ns; ++s) {
                beta[s]  = bf2f(f2bf(2.0f * sigmoidf_(hwl[s])));
                gamma[s] = bf2f(f2bf(1.0f - mf * sigmoidf_(-hrl[s])));
                f1[s] = bf2f(f2bf(sigmoidf_(hr1[s]))); f2[s] = bf2f(f2bf(sigmoidf_(hr2[s]))); fo[s] = bf2f(f2bf(sigmoidf_(hro[s])));
            }
            std::vector<uint16_t> ref_S = hS0, ref_x1((size_t)M * n), ref_x2((size_t)M * n), ref_y((size_t)M * n);
            std::vector<float> rf1((size_t)M * n), rf2((size_t)M * n);
            for (int m = 0; m < M; ++m) {
                std::vector<float> a1(n), a2(n), ao(n);
                double ss1 = 0.0, ss2 = 0.0, sso = 0.0;
                for (int c = 0; c < n; ++c) {
                    const size_t iu = (size_t)m * n + c;
                    float acc = 0.0f;
                    for (int r = 0; r < W; ++r)
                        acc += red_u2 ? bf2f(f2bf(bf2f(hu[r][iu]) + bf2f(hu2[r][iu]))) : bf2f(hu[r][iu]);
                    float uv = bf2f(f2bf(acc));
                    if (!red_u2) uv = bf2f(f2bf(uv + bf2f(hu2[0][iu])));
                    float v1 = 0.0f, v2 = 0.0f, vo = 0.0f;
                    for (int s = 0; s < ns; ++s) {
                        const size_t si = ((size_t)m * ns + s) * n + c;
                        const uint16_t hs = f2bf(bf2f(f2bf(bf2f(hS0[si]) * gamma[s])) + uv * beta[s]);
                        ref_S[si] = hs;
                        const float sv = bf2f(hs);
                        v1 += f1[s] * sv; v2 += f2[s] * sv; vo += fo[s] * sv;
                    }
                    a1[c] = bf2f(f2bf(v1)); a2[c] = bf2f(f2bf(v2)); ao[c] = bf2f(f2bf(vo));
                    ss1 += (double)a1[c] * a1[c]; ss2 += (double)a2[c] * a2[c]; sso += (double)ao[c] * ao[c];
                }
                const float r1 = 1.0f / std::sqrt((float)(ss1 / n) + eps);
                const float r2 = 1.0f / std::sqrt((float)(ss2 / n) + eps);
                const float ro = 1.0f / std::sqrt((float)(sso / n) + eps);
                for (int c = 0; c < n; ++c) {
                    ref_x1[(size_t)m * n + c] = f2bf((a1[c] * r1) * hw1[c]);
                    ref_x2[(size_t)m * n + c] = f2bf((a2[c] * r2) * hw2[c]);
                    ref_y[(size_t)m * n + c]  = f2bf((ao[c] * ro) * hwo[c]);
                    rf1[(size_t)m * n + c] = bf2f(ref_x1[(size_t)m * n + c]);
                    rf2[(size_t)m * n + c] = bf2f(ref_x2[(size_t)m * n + c]);
                }
            }
            std::vector<int8_t> rq1, rq2; std::vector<float> rs1, rs2;
            ref_had_quant_i8g(rf1, M, n, grp, rq1, rs1);
            ref_had_quant_i8g(rf2, M, n, grp, rq2, rs2);

            std::vector<void*> inst;
            RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                              RAD_INT("tp_group", tp_seq++) };
            run_init(kp, ip, 4, inst);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> du(W), du2(W), dS0(W), dS1(W);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> dx10(W), dx11(W), dx20(W), dx21(W), dy0(W), dy1(W);
            std::vector<std::unique_ptr<DevBuf<int8_t>>> dq10(W), dq11(W), dq20(W), dq21(W);
            std::vector<std::unique_ptr<DevBuf<float>>> ds10(W), ds11(W), ds20(W), ds21(W);
            std::vector<std::unique_ptr<DevBuf<float>>> dwl(W), drl(W), dr1(W), dr2(W), dro(W), dw1(W), dw2(W), dwo(W);
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                du[r].reset(new DevBuf<uint16_t>(hu[r]));
                du2[r].reset(new DevBuf<uint16_t>(red_u2 ? hu2[r] : hu2[0]));
                dS0[r].reset(new DevBuf<uint16_t>(hS0)); dS1[r].reset(new DevBuf<uint16_t>(hS0));
                dwl[r].reset(new DevBuf<float>(hwl)); drl[r].reset(new DevBuf<float>(hrl));
                dr1[r].reset(new DevBuf<float>(hr1)); dr2[r].reset(new DevBuf<float>(hr2)); dro[r].reset(new DevBuf<float>(hro));
                dw1[r].reset(new DevBuf<float>(hw1)); dw2[r].reset(new DevBuf<float>(hw2)); dwo[r].reset(new DevBuf<float>(hwo));
                dx10[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dx11[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                dx20[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dx21[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                dy0[r].reset(new DevBuf<uint16_t>((size_t)M * n));  dy1[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                dq10[r].reset(new DevBuf<int8_t>((size_t)M * n));   dq11[r].reset(new DevBuf<int8_t>((size_t)M * n));
                dq20[r].reset(new DevBuf<int8_t>((size_t)M * n));   dq21[r].reset(new DevBuf<int8_t>((size_t)M * n));
                ds10[r].reset(new DevBuf<float>((size_t)M * (n / grp))); ds11[r].reset(new DevBuf<float>((size_t)M * (n / grp)));
                ds20[r].reset(new DevBuf<float>((size_t)M * (n / grp))); ds21[r].reset(new DevBuf<float>((size_t)M * (n / grp)));
            }
            for (int ch : {0, 1}) {
                std::vector<std::thread> th;
                for (int r = 0; r < W; ++r) {
                    th.emplace_back([&, r, ch] {
                        HIPCHECK(hipSetDevice(r % ndev));
                        uint16_t* Sp = (ch ? dS1[r] : dS0[r])->ptr;
                        if (mode == 0) {
                            RadTensor ts[] = {
                                mk_t(du[r]->ptr, RAD_BF16, {M, n}), mk_t(du2[r]->ptr, RAD_BF16, {M, n}),
                                mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                                mk_t(Sp, RAD_BF16, {M, ns * n}),
                                mk_t(dr1[r]->ptr, RAD_F32, {ns}), mk_t(dw1[r]->ptr, RAD_F32, {n}),
                                mk_t((ch ? dq11[r] : dq10[r])->ptr, RAD_I8, {M, n}),
                                mk_t((ch ? ds11[r] : ds10[r])->ptr, RAD_F32, {M, n / grp}),
                                mk_t((ch ? dx11[r] : dx10[r])->ptr, RAD_BF16, {M, n}),
                            };
                            RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                              RAD_INT("streams", ns), RAD_INT("group", grp),
                                              RAD_F64("max_forget", mf), RAD_F64("eps", eps),
                                              RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2), RAD_INT("chain", ch) };
                            RadArgs a{ ts, 10, ps, 10, nullptr, 0, inst[r] };
                            check(kp->launch(&a, st[r]) == RAD_OK, "nano tp4 wres r1");
                        } else if (mode == 1) {
                            RadTensor ts[] = {
                                mk_t(du[r]->ptr, RAD_BF16, {M, n}), mk_t(du2[r]->ptr, RAD_BF16, {M, n}),
                                mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                                mk_t(Sp, RAD_BF16, {M, ns * n}),
                                mk_t(dr1[r]->ptr, RAD_F32, {ns}), mk_t(dw1[r]->ptr, RAD_F32, {n}),
                                mk_t(dr2[r]->ptr, RAD_F32, {ns}), mk_t(dw2[r]->ptr, RAD_F32, {n}),
                                mk_t((ch ? dq11[r] : dq10[r])->ptr, RAD_I8, {M, n}),
                                mk_t((ch ? ds11[r] : ds10[r])->ptr, RAD_F32, {M, n / grp}),
                                mk_t((ch ? dx11[r] : dx10[r])->ptr, RAD_BF16, {M, n}),
                                mk_t((ch ? dq21[r] : dq20[r])->ptr, RAD_I8, {M, n}),
                                mk_t((ch ? ds21[r] : ds20[r])->ptr, RAD_F32, {M, n / grp}),
                                mk_t((ch ? dx21[r] : dx20[r])->ptr, RAD_BF16, {M, n}),
                            };
                            RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                              RAD_INT("streams", ns), RAD_INT("group", grp),
                                              RAD_F64("max_forget", mf), RAD_F64("eps", eps),
                                              RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2), RAD_INT("chain", ch) };
                            RadArgs a{ ts, 15, ps, 10, nullptr, 0, inst[r] };
                            check(kp->launch(&a, st[r]) == RAD_OK, "nano tp4 wres r2");
                        } else {
                            RadTensor ts[] = {
                                mk_t(du[r]->ptr, RAD_BF16, {M, n}), mk_t(du2[r]->ptr, RAD_BF16, {M, n}),
                                mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                                mk_t(Sp, RAD_BF16, {M, ns * n}),
                                mk_t(dro[r]->ptr, RAD_F32, {ns}), mk_t(dwo[r]->ptr, RAD_F32, {n}),
                                mk_t((ch ? dy1[r] : dy0[r])->ptr, RAD_BF16, {M, n}),
                            };
                            RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                              RAD_INT("streams", ns), RAD_F64("max_forget", mf),
                                              RAD_F64("eps", eps), RAD_STR("dtype", "bf16"),
                                              RAD_INT("reduce_u2", red_u2), RAD_INT("chain", ch) };
                            RadArgs a{ ts, 8, ps, 9, nullptr, 0, inst[r] };
                            check(kp->launch(&a, st[r]) == RAD_OK, "nano tp4 wres ro");
                        }
                    });
                }
                for (auto& t : th) t.join();
                run_sync();
            }
            auto s00 = dS0[0]->to_host();
            bool s_eq = (s00 == ref_S), ch_eq = (s00 == dS1[0]->to_host()), rk_eq = true;
            for (int r = 1; r < W; ++r) rk_eq = rk_eq && (dS0[r]->to_host() == s00);
            int md = 0; float ms = 0.0f;
            if (mode == 0 || mode == 1) {
                auto q10 = dq10[0]->to_host(); auto c10 = ds10[0]->to_host();
                ch_eq = ch_eq && (q10 == dq11[0]->to_host() && c10 == ds11[0]->to_host());
                for (int r = 1; r < W; ++r) rk_eq = rk_eq && (dq10[r]->to_host() == q10 && ds10[r]->to_host() == c10);
                flash_check_q8(q10, c10, rq1, rs1, md, ms);
                if (mode == 1) {
                    auto q20 = dq20[0]->to_host(); auto c20 = ds20[0]->to_host();
                    ch_eq = ch_eq && (q20 == dq21[0]->to_host() && c20 == ds21[0]->to_host());
                    for (int r = 1; r < W; ++r) rk_eq = rk_eq && (dq20[r]->to_host() == q20 && ds20[r]->to_host() == c20);
                    int md2 = 0; float ms2 = 0.0f; flash_check_q8(q20, c20, rq2, rs2, md2, ms2);
                    md = std::max(md, md2); ms = std::max(ms, ms2);
                }
            } else {
                auto y0 = dy0[0]->to_host();
                ch_eq = ch_eq && (y0 == dy1[0]->to_host());
                for (int r = 1; r < W; ++r) rk_eq = rk_eq && (dy0[r]->to_host() == y0);
                for (size_t i = 0; i < ref_y.size(); ++i)
                    md = std::max(md, std::abs(flash_bf_ord(y0[i]) - flash_bf_ord(ref_y[i])));
            }
            run_fini(kp, inst);
            check(s_eq && rk_eq && ch_eq && md <= 1 && ms < 1e-3f, "nano tp4 wres parity");
            std::printf("  ok %-28s (W=4,u2=%d) s=%d md=%d rk=%d ch=%d\n",
                        label, red_u2, (int)s_eq, md, (int)rk_eq, (int)ch_eq);
        };
        run_wres4(find_kernel(n_k, ka, "nemo_ar_wres_write_read_nrank_n3072_i8g256_host"),  0, 256, 0, "nano_tp4_wres_r1_g256");
        run_wres4(find_kernel(n_k, ka, "nemo_ar_wres_write_read_nrank_n3072_i8g128_host"),  0, 128, 1, "nano_tp4_wres_r1_g128");
        run_wres4(find_kernel(n_k, ka, "nemo_ar_wres_write_read2_nrank_n3072_i8g256_host"), 1, 256, 1, "nano_tp4_wres_r2_g256");
        run_wres4(find_kernel(n_k, ka, "nemo_ar_wres_write_readout_nrank_n3072_rmsnorm_host"), 2, 256, 0, "nano_tp4_wres_readout");

        /* 6A.2: pack=3840 (n=3072 + n_lat=768) ar_wres_write_read_moe_gather_nrank_n3072 */
        if (auto* k_pk = find_kernel(n_k, ka, "nemo_ar_wres_write_read_moe_gather_nrank_n3072_i8g_host")) {
            const int M = 4, grp = 256, lgrp = 128, total = M * top_k;
            const float leps = 1e-6f;
            std::vector<std::vector<uint16_t>> hu(W), hedn(W);
            for (int r = 0; r < W; ++r) {
                hu[r]   = flash_rbf((size_t)M * n, -0.5f, 0.5f);
                hedn[r] = flash_rbf((size_t)total * n_lat, -0.5f, 0.5f);
            }
            auto hS0 = flash_rbf((size_t)M * ns * n, -0.75f, 0.75f);
            auto hwl = flash_rf32(ns), hrl = flash_rf32(ns), hr1 = flash_rf32(ns);
            auto hw1 = flash_rf32(n, 0.5f, 1.5f), hwln = flash_rf32(n_lat, 0.5f, 1.5f);
            auto hew = flash_rf32(total, 0.1f, 0.8f);
            std::vector<int32_t> hsor(total), inv_slot(total, -1);
            for (int i = 0; i < total; ++i) { hsor[i] = (i * 5 + 3) % total; inv_slot[hsor[i]] = i; }
            float beta[3], gamma[3], f1[3];
            for (int s = 0; s < ns; ++s) {
                beta[s] = bf2f(f2bf(2.0f * sigmoidf_(hwl[s])));
                gamma[s] = bf2f(f2bf(1.0f - mf * sigmoidf_(-hrl[s])));
                f1[s] = bf2f(f2bf(sigmoidf_(hr1[s])));
            }
            std::vector<uint16_t> ref_S = hS0;
            std::vector<float> rf1((size_t)M * n), rfl((size_t)M * n_lat);
            for (int m = 0; m < M; ++m) {
                std::vector<float> rd1(n); double ss1 = 0.0;
                for (int c = 0; c < n; ++c) {
                    const float uv = bf2f(sum_ranks_bf16(hu, W, (size_t)m * n + c));
                    float acc = 0.0f;
                    for (int s = 0; s < ns; ++s) {
                        const size_t si = ((size_t)m * ns + s) * n + c;
                        const uint16_t hs = f2bf(bf2f(f2bf(bf2f(hS0[si]) * gamma[s])) + uv * beta[s]);
                        ref_S[si] = hs; acc += f1[s] * bf2f(hs);
                    }
                    rd1[c] = bf2f(f2bf(acc)); ss1 += (double)rd1[c] * rd1[c];
                }
                const float rs1 = 1.0f / std::sqrt((float)(ss1 / n) + eps);
                for (int c = 0; c < n; ++c) rf1[(size_t)m * n + c] = bf2f(f2bf((rd1[c] * rs1) * hw1[c]));
                std::vector<float> rdl(n_lat); double ssl = 0.0;
                for (int c = 0; c < n_lat; ++c) {
                    float acc = 0.0f;
                    for (int r = 0; r < W; ++r) {
                        float ar = 0.0f;
                        for (int k = 0; k < top_k; ++k) {
                            const int sl = inv_slot[m * top_k + k];
                            ar = std::fma(bf2f(hedn[r][(size_t)sl * n_lat + c]), hew[m * top_k + k], ar);
                        }
                        acc += bf2f(f2bf(ar));
                    }
                    rdl[c] = bf2f(f2bf(acc)); ssl += (double)rdl[c] * rdl[c];
                }
                const float rsl = 1.0f / std::sqrt((float)(ssl / n_lat) + leps);
                for (int c = 0; c < n_lat; ++c) rfl[(size_t)m * n_lat + c] = bf2f(f2bf((rdl[c] * rsl) * hwln[c]));
            }
            std::vector<int8_t> rq1, rql; std::vector<float> rs1, rsl;
            ref_had_quant_i8g(rf1, M, n, grp, rq1, rs1);
            ref_had_quant_i8g(rfl, M, n_lat, lgrp, rql, rsl);

            std::vector<void*> inst;
            RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                              RAD_INT("n_lat", n_lat), RAD_INT("tp_group", tp_seq++) };
            run_init(k_pk, ip, 5, inst);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> du(W), dS0(W), dS1(W), dx0(W), dx1(W), dedn(W);
            std::vector<std::unique_ptr<DevBuf<float>>> dwl(W), drl(W), dr1(W), dw1(W), dew(W), dwln(W),
                                                        dc0(W), dc1(W), dls0(W), dls1(W);
            std::vector<std::unique_ptr<DevBuf<int32_t>>> dsor(W);
            std::vector<std::unique_ptr<DevBuf<int8_t>>> dq0(W), dq1(W), dlq0(W), dlq1(W);
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                du[r].reset(new DevBuf<uint16_t>(hu[r]));
                dS0[r].reset(new DevBuf<uint16_t>(hS0)); dS1[r].reset(new DevBuf<uint16_t>(hS0));
                dx0[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dx1[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                dedn[r].reset(new DevBuf<uint16_t>(hedn[r]));
                dwl[r].reset(new DevBuf<float>(hwl)); drl[r].reset(new DevBuf<float>(hrl));
                dr1[r].reset(new DevBuf<float>(hr1)); dw1[r].reset(new DevBuf<float>(hw1));
                dew[r].reset(new DevBuf<float>(hew)); dwln[r].reset(new DevBuf<float>(hwln));
                dsor[r].reset(new DevBuf<int32_t>(hsor));
                dq0[r].reset(new DevBuf<int8_t>((size_t)M * n)); dq1[r].reset(new DevBuf<int8_t>((size_t)M * n));
                dc0[r].reset(new DevBuf<float>((size_t)M * (n / grp))); dc1[r].reset(new DevBuf<float>((size_t)M * (n / grp)));
                dlq0[r].reset(new DevBuf<int8_t>((size_t)M * n_lat)); dlq1[r].reset(new DevBuf<int8_t>((size_t)M * n_lat));
                dls0[r].reset(new DevBuf<float>((size_t)M * (n_lat / lgrp))); dls1[r].reset(new DevBuf<float>((size_t)M * (n_lat / lgrp)));
            }
            for (int ch : {0, 1}) {
                std::vector<std::thread> th;
                for (int r = 0; r < W; ++r) {
                    th.emplace_back([&, r, ch] {
                        HIPCHECK(hipSetDevice(r % ndev));
                        RadTensor ts[] = {
                            mk_t(du[r]->ptr, RAD_BF16, {M, n}),
                            mk_t(dwl[r]->ptr, RAD_F32, {ns}), mk_t(drl[r]->ptr, RAD_F32, {ns}),
                            mk_t((ch ? dS1[r] : dS0[r])->ptr, RAD_BF16, {M, ns * n}),
                            mk_t(dr1[r]->ptr, RAD_F32, {ns}), mk_t(dw1[r]->ptr, RAD_F32, {n}),
                            mk_t((ch ? dq1[r] : dq0[r])->ptr, RAD_I8, {M, n}),
                            mk_t((ch ? dc1[r] : dc0[r])->ptr, RAD_F32, {M, n / grp}),
                            mk_t((ch ? dx1[r] : dx0[r])->ptr, RAD_BF16, {M, n}),
                            mk_t(dedn[r]->ptr, RAD_BF16, {total, n_lat}),
                            mk_t(dew[r]->ptr, RAD_F32, {M, top_k}), mk_t(dsor[r]->ptr, RAD_I32, {total}),
                            mk_t(dwln[r]->ptr, RAD_F32, {n_lat}),
                            mk_t((ch ? dlq1[r] : dlq0[r])->ptr, RAD_I8, {M, n_lat}),
                            mk_t((ch ? dls1[r] : dls0[r])->ptr, RAD_F32, {M, n_lat / lgrp}),
                        };
                        RadParam ps[] = {
                            RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                            RAD_INT("n_lat", n_lat), RAD_INT("top_k", top_k), RAD_INT("streams", ns),
                            RAD_INT("group", grp), RAD_INT("lat_group", lgrp),
                            RAD_F64("max_forget", mf), RAD_F64("eps", eps), RAD_F64("lat_eps", leps),
                            RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
                        };
                        RadArgs a{ ts, 15, ps, 13, nullptr, 0, inst[r] };
                        check(k_pk->launch(&a, st[r]) == RAD_OK, "nano tp4 pack3840 launch");
                    });
                }
                for (auto& t : th) t.join();
                run_sync();
            }
            auto s00 = dS0[0]->to_host();
            auto q00 = dq0[0]->to_host();
            auto lq00 = dlq0[0]->to_host(); auto c00 = dc0[0]->to_host(), ls00 = dls0[0]->to_host();
            bool s_eq = (s00 == ref_S);
            bool ch_eq = (s00 == dS1[0]->to_host() && q00 == dq1[0]->to_host() && lq00 == dlq1[0]->to_host());
            bool rk_eq = true;
            for (int r = 1; r < W; ++r)
                rk_eq = rk_eq && (dS0[r]->to_host() == s00 && dq0[r]->to_host() == q00 && dlq0[r]->to_host() == lq00);
            int md1 = 0, mdl = 0; float ms1 = 0.0f, msl = 0.0f;
            flash_check_q8(q00, c00, rq1, rs1, md1, ms1);
            flash_check_q8(lq00, ls00, rql, rsl, mdl, msl);
            run_fini(k_pk, inst);
            check(s_eq && rk_eq && ch_eq && md1 <= 1 && mdl <= 1 && ms1 < 1e-3f && msl < 1e-3f,
                  "nano tp4 pack3840 parity");
            std::printf("  ok nano_tp4_pack3840 (W=4)            s=%d md1=%d mdl=%d rk=%d ch=%d\n",
                        (int)s_eq, md1, mdl, (int)rk_eq, (int)ch_eq);
        }

        /* 6A.3: ar_moe_gather_rmsnorm_nrank_n768 (g=256 & g=128) */
        for (int grp : {256, 128}) {
            const RadKernelInfo* k_lat = find_kernel(
                n_k, ka, grp == 256 ? "nemo_ar_moe_gather_rmsnorm_nrank_n768_i8g256_host"
                                    : "nemo_ar_moe_gather_rmsnorm_nrank_n768_i8g128_host");
            if (!k_lat) continue;
            const int M = 4, total = M * top_k;
            std::vector<std::vector<uint16_t>> hedn(W);
            for (int r = 0; r < W; ++r) hedn[r] = flash_rbf((size_t)total * n_lat, -0.5f, 0.5f);
            auto hew = flash_rf32(total, 0.1f, 0.8f), hwln = flash_rf32(n_lat, 0.5f, 1.5f);
            std::vector<int32_t> hsor(total), inv_slot(total, -1);
            for (int i = 0; i < total; ++i) { hsor[i] = (i * 5 + 3) % total; inv_slot[hsor[i]] = i; }
            std::vector<float> rfl((size_t)M * n_lat);
            for (int m = 0; m < M; ++m) {
                std::vector<float> rdl(n_lat); double ssl = 0.0;
                for (int c = 0; c < n_lat; ++c) {
                    float acc = 0.0f;
                    for (int r = 0; r < W; ++r) {
                        float ar = 0.0f;
                        for (int k = 0; k < top_k; ++k) {
                            const int sl = inv_slot[m * top_k + k];
                            ar = std::fma(bf2f(hedn[r][(size_t)sl * n_lat + c]), hew[m * top_k + k], ar);
                        }
                        acc += bf2f(f2bf(ar));
                    }
                    rdl[c] = bf2f(f2bf(acc)); ssl += (double)rdl[c] * rdl[c];
                }
                const float rsl = 1.0f / std::sqrt((float)(ssl / n_lat) + eps);
                for (int c = 0; c < n_lat; ++c) rfl[(size_t)m * n_lat + c] = bf2f(f2bf((rdl[c] * rsl) * hwln[c]));
            }
            std::vector<int8_t> rq; std::vector<float> rs;
            ref_had_quant_i8g(rfl, M, n_lat, grp, rq, rs);
            std::vector<void*> inst;
            RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n_lat),
                              RAD_INT("tp_group", tp_seq++) };
            run_init(k_lat, ip, 4, inst);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> dedn(W);
            std::vector<std::unique_ptr<DevBuf<float>>> dew(W), dwln(W), ds0(W), ds1(W);
            std::vector<std::unique_ptr<DevBuf<int32_t>>> dsor(W);
            std::vector<std::unique_ptr<DevBuf<int8_t>>> dq0(W), dq1(W);
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                dedn[r].reset(new DevBuf<uint16_t>(hedn[r]));
                dew[r].reset(new DevBuf<float>(hew)); dwln[r].reset(new DevBuf<float>(hwln));
                dsor[r].reset(new DevBuf<int32_t>(hsor));
                dq0[r].reset(new DevBuf<int8_t>((size_t)M * n_lat)); dq1[r].reset(new DevBuf<int8_t>((size_t)M * n_lat));
                ds0[r].reset(new DevBuf<float>((size_t)M * (n_lat / grp))); ds1[r].reset(new DevBuf<float>((size_t)M * (n_lat / grp)));
            }
            for (int ch : {0, 1}) {
                std::vector<std::thread> th;
                for (int r = 0; r < W; ++r) {
                    th.emplace_back([&, r, ch] {
                        HIPCHECK(hipSetDevice(r % ndev));
                        RadTensor ts[] = {
                            mk_t(dedn[r]->ptr, RAD_BF16, {total, n_lat}),
                            mk_t(dew[r]->ptr, RAD_F32, {M, top_k}), mk_t(dsor[r]->ptr, RAD_I32, {total}),
                            mk_t(dwln[r]->ptr, RAD_F32, {n_lat}),
                            mk_t((ch ? dq1[r] : dq0[r])->ptr, RAD_I8, {M, n_lat}),
                            mk_t((ch ? ds1[r] : ds0[r])->ptr, RAD_F32, {M, n_lat / grp}),
                            mk_none(),
                        };
                        RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n_lat),
                                          RAD_INT("top_k", top_k), RAD_INT("group", grp),
                                          RAD_F64("eps", eps), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                        RadArgs a{ ts, 7, ps, 8, nullptr, 0, inst[r] };
                        check(k_lat->launch(&a, st[r]) == RAD_OK, "nano tp4 moe_gather launch");
                    });
                }
                for (auto& t : th) t.join();
                run_sync();
            }
            auto q0 = dq0[0]->to_host(); auto c0 = ds0[0]->to_host();
            bool ch_eq = (q0 == dq1[0]->to_host() && c0 == ds1[0]->to_host()), rk_eq = true;
            for (int r = 1; r < W; ++r) rk_eq = rk_eq && (dq0[r]->to_host() == q0 && ds0[r]->to_host() == c0);
            int md = 0; float ms = 0.0f; flash_check_q8(q0, c0, rq, rs, md, ms);
            run_fini(k_lat, inst);
            check(rk_eq && ch_eq && md <= 1 && ms < 1e-3f, "nano tp4 moe_gather parity");
            std::printf("  ok nano_tp4_moe_gather (W=4,g=%3d)     md=%d rk=%d ch=%d\n",
                        grp, md, (int)rk_eq, (int)ch_eq);
        }

        /* 6A.4: MTP N-rank (enorm_hnorm, join_norm, join_dual n=3072 & n=5632, add2_rmsnorm). */
        if (auto* k_meh = find_kernel(n_k, ka, "nemo_mtp_ar_enorm_hnorm_nrank_n3072_i8g256_host")) {
            const int M = 2, grp = 256;
            std::vector<std::vector<uint16_t>> hemb(W);
            for (int r = 0; r < W; ++r) hemb[r] = flash_rbf((size_t)M * n, -0.5f, 0.5f);
            auto hhid = flash_rbf((size_t)M * n, -1.0f, 1.0f);
            auto hen = flash_rf32(n, 0.5f, 1.5f), hhn = flash_rf32(n, 0.5f, 1.5f);
            std::vector<uint16_t> hsum((size_t)M * n);
            for (size_t i = 0; i < hsum.size(); ++i) hsum[i] = sum_ranks_bf16(hemb, W, i);
            std::vector<float> rcat((size_t)M * 2 * n);
            for (int m = 0; m < M; ++m) {
                std::vector<float> a, b;
                flash_rms_row(hsum, m, n, hen, eps, a);
                flash_rms_row(hhid, m, n, hhn, eps, b);
                for (int c = 0; c < n; ++c) { rcat[(size_t)m * 2 * n + c] = a[c]; rcat[(size_t)m * 2 * n + n + c] = b[c]; }
            }
            std::vector<int8_t> rq; std::vector<float> rs;
            ref_had_quant_i8g(rcat, M, 2 * n, grp, rq, rs);
            std::vector<void*> inst;
            RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                              RAD_INT("tp_group", tp_seq++) };
            run_init(k_meh, ip, 4, inst);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> demb(W), dhid(W);
            std::vector<std::unique_ptr<DevBuf<float>>> den(W), dhn(W), ds0(W), ds1(W);
            std::vector<std::unique_ptr<DevBuf<int8_t>>> dq0(W), dq1(W);
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                demb[r].reset(new DevBuf<uint16_t>(hemb[r])); dhid[r].reset(new DevBuf<uint16_t>(hhid));
                den[r].reset(new DevBuf<float>(hen)); dhn[r].reset(new DevBuf<float>(hhn));
                dq0[r].reset(new DevBuf<int8_t>((size_t)M * 2 * n)); dq1[r].reset(new DevBuf<int8_t>((size_t)M * 2 * n));
                ds0[r].reset(new DevBuf<float>((size_t)M * (2 * n / grp))); ds1[r].reset(new DevBuf<float>((size_t)M * (2 * n / grp)));
            }
            for (int ch : {0, 1}) {
                std::vector<std::thread> th;
                for (int r = 0; r < W; ++r) {
                    th.emplace_back([&, r, ch] {
                        HIPCHECK(hipSetDevice(r % ndev));
                        RadTensor ts[] = {
                            mk_t(demb[r]->ptr, RAD_BF16, {M, n}), mk_t(dhid[r]->ptr, RAD_BF16, {M, n}),
                            mk_t(den[r]->ptr, RAD_F32, {n}), mk_t(dhn[r]->ptr, RAD_F32, {n}),
                            mk_t((ch ? dq1[r] : dq0[r])->ptr, RAD_I8, {M, 2 * n}),
                            mk_t((ch ? ds1[r] : ds0[r])->ptr, RAD_F32, {M, (2 * n) / grp}),
                        };
                        RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                          RAD_INT("group", grp), RAD_F64("eps", eps),
                                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                        RadArgs a{ ts, 6, ps, 7, nullptr, 0, inst[r] };
                        check(k_meh->launch(&a, st[r]) == RAD_OK, "nano tp4 mtp_eh launch");
                    });
                }
                for (auto& t : th) t.join();
                run_sync();
            }
            auto q0 = dq0[0]->to_host(); auto c0 = ds0[0]->to_host();
            bool ch_eq = (q0 == dq1[0]->to_host() && c0 == ds1[0]->to_host()), rk_eq = true;
            for (int r = 1; r < W; ++r) rk_eq = rk_eq && (dq0[r]->to_host() == q0 && ds0[r]->to_host() == c0);
            int md = 0; float ms = 0.0f; flash_check_q8(q0, c0, rq, rs, md, ms);
            run_fini(k_meh, inst);
            check(rk_eq && ch_eq && md <= 1 && ms < 1e-3f, "nano tp4 mtp_eh parity");
            std::printf("  ok nano_tp4_mtp_eh (W=4,n=3072)        md=%d rk=%d ch=%d\n", md, (int)rk_eq, (int)ch_eq);
        }

        if (auto* k_mjn = find_kernel(n_k, ka, "nemo_mtp_ar_join_norm_nrank_n3072_i8g256_host")) {
            const int T = 4, M = 2, grp = 256;
            std::vector<int32_t> hids = { 1, 3 };
            std::vector<std::vector<uint16_t>> hbr(W);
            for (int r = 0; r < W; ++r) hbr[r] = flash_rbf((size_t)T * n, -0.5f, 0.5f);
            auto hx0 = flash_rbf((size_t)T * n, -1.0f, 1.0f);
            auto hfn = flash_rf32(n, 0.5f, 1.5f);
            std::vector<uint16_t> rr1((size_t)M * n); std::vector<float> rf((size_t)M * n);
            for (int m = 0; m < M; ++m) {
                const int s = hids[m];
                for (int c = 0; c < n; ++c)
                    rr1[(size_t)m * n + c] = f2bf(bf2f(hx0[(size_t)s * n + c]) + bf2f(sum_ranks_bf16(hbr, W, (size_t)s * n + c)));
                std::vector<float> a; flash_rms_row(rr1, m, n, hfn, eps, a);
                for (int c = 0; c < n; ++c) rf[(size_t)m * n + c] = a[c];
            }
            std::vector<int8_t> rq; std::vector<float> rs;
            ref_had_quant_i8g(rf, M, n, grp, rq, rs);
            std::vector<void*> inst;
            RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                              RAD_INT("tp_group", tp_seq++) };
            run_init(k_mjn, ip, 4, inst);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> dx0(W), dbr(W), dr10(W), dr11(W), dfx0(W), dfx1(W);
            std::vector<std::unique_ptr<DevBuf<int32_t>>> dids(W);
            std::vector<std::unique_ptr<DevBuf<float>>> dfn(W), ds0(W), ds1(W);
            std::vector<std::unique_ptr<DevBuf<int8_t>>> dq0(W), dq1(W);
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                dx0[r].reset(new DevBuf<uint16_t>(hx0)); dbr[r].reset(new DevBuf<uint16_t>(hbr[r]));
                dids[r].reset(new DevBuf<int32_t>(hids)); dfn[r].reset(new DevBuf<float>(hfn));
                dr10[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dr11[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                dfx0[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dfx1[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                dq0[r].reset(new DevBuf<int8_t>((size_t)M * n)); dq1[r].reset(new DevBuf<int8_t>((size_t)M * n));
                ds0[r].reset(new DevBuf<float>((size_t)M * (n / grp))); ds1[r].reset(new DevBuf<float>((size_t)M * (n / grp)));
            }
            for (int ch : {0, 1}) {
                std::vector<std::thread> th;
                for (int r = 0; r < W; ++r) {
                    th.emplace_back([&, r, ch] {
                        HIPCHECK(hipSetDevice(r % ndev));
                        RadTensor ts[] = {
                            mk_t(dx0[r]->ptr, RAD_BF16, {T, n}), mk_t(dbr[r]->ptr, RAD_BF16, {T, n}),
                            mk_t(dids[r]->ptr, RAD_I32, {M}), mk_t(dfn[r]->ptr, RAD_F32, {n}),
                            mk_t((ch ? dr11[r] : dr10[r])->ptr, RAD_BF16, {M, n}),
                            mk_t((ch ? dq1[r] : dq0[r])->ptr, RAD_I8, {M, n}),
                            mk_t((ch ? ds1[r] : ds0[r])->ptr, RAD_F32, {M, n / grp}),
                            mk_t((ch ? dfx1[r] : dfx0[r])->ptr, RAD_BF16, {M, n}),
                        };
                        RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                          RAD_INT("group", grp), RAD_F64("eps", eps),
                                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                        RadArgs a{ ts, 8, ps, 7, nullptr, 0, inst[r] };
                        check(k_mjn->launch(&a, st[r]) == RAD_OK, "nano tp4 mtp_join launch");
                    });
                }
                for (auto& t : th) t.join();
                run_sync();
            }
            auto r10 = dr10[0]->to_host(); auto q0 = dq0[0]->to_host(); auto c0 = ds0[0]->to_host();
            bool r1_eq = (r10 == rr1), ch_eq = (r10 == dr11[0]->to_host() && q0 == dq1[0]->to_host()), rk_eq = true;
            for (int r = 1; r < W; ++r) rk_eq = rk_eq && (dr10[r]->to_host() == r10 && dq0[r]->to_host() == q0);
            int md = 0; float ms = 0.0f; flash_check_q8(q0, c0, rq, rs, md, ms);
            run_fini(k_mjn, inst);
            check(r1_eq && rk_eq && ch_eq && md <= 1 && ms < 1e-3f, "nano tp4 mtp_join parity");
            std::printf("  ok nano_tp4_mtp_join (W=4,n=3072)      r1=%d md=%d rk=%d ch=%d\n",
                        (int)r1_eq, md, (int)rk_eq, (int)ch_eq);
        }

        /* New N-rank mtp_ar_join_dual_norm_had_quant_i8g for BOTH n=3072 (Nano) and n=5632 (Flash). */
        for (int dn : {3072, 5632}) {
            const RadKernelInfo* k_jd = find_kernel(
                n_k, ka, dn == 3072 ? "nemo_mtp_ar_join_dual_norm_nrank_n3072_i8g256_host"
                                    : "nemo_mtp_ar_join_dual_norm_nrank_n5632_i8g256_host");
            if (!k_jd) continue;
            const int T = 4, M = 2, grp = 256;
            std::vector<int32_t> hids = { 0, 2 };
            std::vector<std::vector<uint16_t>> hbr(W);
            for (int r = 0; r < W; ++r) hbr[r] = flash_rbf((size_t)T * dn, -0.5f, 0.5f);
            auto hx0 = flash_rbf((size_t)T * dn, -1.0f, 1.0f);
            auto hfn = flash_rf32(dn, 0.5f, 1.5f), hsn = flash_rf32(dn, 0.5f, 1.5f);
            std::vector<uint16_t> rr1((size_t)M * dn);
            std::vector<float> rff((size_t)M * dn), rfr((size_t)M * dn);
            for (int m = 0; m < M; ++m) {
                const int s = hids[m];
                for (int c = 0; c < dn; ++c)
                    rr1[(size_t)m * dn + c] = f2bf(bf2f(hx0[(size_t)s * dn + c]) + bf2f(sum_ranks_bf16(hbr, W, (size_t)s * dn + c)));
                std::vector<float> a, b;
                flash_rms_row(rr1, m, dn, hfn, eps, a);
                flash_rms_row(hx0, s, dn, hsn, eps, b);
                for (int c = 0; c < dn; ++c) { rff[(size_t)m * dn + c] = a[c]; rfr[(size_t)m * dn + c] = b[c]; }
            }
            std::vector<int8_t> rqf, rqr; std::vector<float> rsf, rsr;
            ref_had_quant_i8g(rff, M, dn, grp, rqf, rsf);
            ref_had_quant_i8g(rfr, M, dn, grp, rqr, rsr);
            std::vector<void*> inst;
            RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", dn),
                              RAD_INT("tp_group", tp_seq++) };
            run_init(k_jd, ip, 4, inst);
            std::vector<std::unique_ptr<DevBuf<uint16_t>>> dx0(W), dbr(W), dr10(W), dr11(W),
                                                           dfx0(W), dfx1(W), drx0(W), drx1(W);
            std::vector<std::unique_ptr<DevBuf<int32_t>>> dids(W);
            std::vector<std::unique_ptr<DevBuf<float>>> dfn(W), dsn(W), dfs0(W), dfs1(W), drs0(W), drs1(W);
            std::vector<std::unique_ptr<DevBuf<int8_t>>> dfq0(W), dfq1(W), drq0(W), drq1(W);
            for (int r = 0; r < W; ++r) {
                HIPCHECK(hipSetDevice(r % ndev));
                dx0[r].reset(new DevBuf<uint16_t>(hx0)); dbr[r].reset(new DevBuf<uint16_t>(hbr[r]));
                dids[r].reset(new DevBuf<int32_t>(hids));
                dfn[r].reset(new DevBuf<float>(hfn)); dsn[r].reset(new DevBuf<float>(hsn));
                dr10[r].reset(new DevBuf<uint16_t>((size_t)M * dn)); dr11[r].reset(new DevBuf<uint16_t>((size_t)M * dn));
                dfx0[r].reset(new DevBuf<uint16_t>((size_t)M * dn)); dfx1[r].reset(new DevBuf<uint16_t>((size_t)M * dn));
                drx0[r].reset(new DevBuf<uint16_t>((size_t)M * dn)); drx1[r].reset(new DevBuf<uint16_t>((size_t)M * dn));
                dfq0[r].reset(new DevBuf<int8_t>((size_t)M * dn)); dfq1[r].reset(new DevBuf<int8_t>((size_t)M * dn));
                drq0[r].reset(new DevBuf<int8_t>((size_t)M * dn)); drq1[r].reset(new DevBuf<int8_t>((size_t)M * dn));
                dfs0[r].reset(new DevBuf<float>((size_t)M * (dn / grp))); dfs1[r].reset(new DevBuf<float>((size_t)M * (dn / grp)));
                drs0[r].reset(new DevBuf<float>((size_t)M * (dn / grp))); drs1[r].reset(new DevBuf<float>((size_t)M * (dn / grp)));
            }
            for (int ch : {0, 1}) {
                std::vector<std::thread> th;
                for (int r = 0; r < W; ++r) {
                    th.emplace_back([&, r, ch] {
                        HIPCHECK(hipSetDevice(r % ndev));
                        RadTensor ts[] = {
                            mk_t(dx0[r]->ptr, RAD_BF16, {T, dn}), mk_t(dbr[r]->ptr, RAD_BF16, {T, dn}),
                            mk_t(dids[r]->ptr, RAD_I32, {M}),
                            mk_t(dfn[r]->ptr, RAD_F32, {dn}), mk_t(dsn[r]->ptr, RAD_F32, {dn}),
                            mk_t((ch ? dr11[r] : dr10[r])->ptr, RAD_BF16, {M, dn}),
                            mk_t((ch ? dfq1[r] : dfq0[r])->ptr, RAD_I8,   {M, dn}),
                            mk_t((ch ? dfs1[r] : dfs0[r])->ptr, RAD_F32,  {M, dn / grp}),
                            mk_t((ch ? dfx1[r] : dfx0[r])->ptr, RAD_BF16, {M, dn}),
                            mk_t((ch ? drq1[r] : drq0[r])->ptr, RAD_I8,   {M, dn}),
                            mk_t((ch ? drs1[r] : drs0[r])->ptr, RAD_F32,  {M, dn / grp}),
                            mk_t((ch ? drx1[r] : drx0[r])->ptr, RAD_BF16, {M, dn}),
                        };
                        RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", dn),
                                          RAD_INT("group", grp), RAD_F64("eps", eps),
                                          RAD_STR("dtype", "bf16"), RAD_INT("chain", ch) };
                        RadArgs a{ ts, 12, ps, 7, nullptr, 0, inst[r] };
                        check(k_jd->launch(&a, st[r]) == RAD_OK, "nano tp4 mtp_join_dual launch");
                    });
                }
                for (auto& t : th) t.join();
                run_sync();
            }
            auto r10 = dr10[0]->to_host();
            auto fq0 = dfq0[0]->to_host(), rq0 = drq0[0]->to_host();
            auto fs0 = dfs0[0]->to_host(), rs0 = drs0[0]->to_host();
            bool r1_eq = (r10 == rr1);
            bool ch_eq = (r10 == dr11[0]->to_host() && fq0 == dfq1[0]->to_host() && rq0 == drq1[0]->to_host() &&
                          fs0 == dfs1[0]->to_host() && rs0 == drs1[0]->to_host());
            bool rk_eq = true;
            for (int r = 1; r < W; ++r)
                rk_eq = rk_eq && (dr10[r]->to_host() == r10 && dfq0[r]->to_host() == fq0 && drq0[r]->to_host() == rq0);
            int mdf = 0, mdr = 0; float msf = 0.0f, msr = 0.0f;
            flash_check_q8(fq0, fs0, rqf, rsf, mdf, msf);
            flash_check_q8(rq0, rs0, rqr, rsr, mdr, msr);
            run_fini(k_jd, inst);
            check(r1_eq && rk_eq && ch_eq && mdf <= 1 && mdr <= 1 && msf < 1e-3f && msr < 1e-3f,
                  "nano tp4 mtp_join_dual parity");
            std::printf("  ok nano_tp4_mtp_join_dual (W=4,n=%4d) r1=%d mdf=%d mdr=%d rk=%d ch=%d\n",
                        dn, (int)r1_eq, mdf, mdr, (int)rk_eq, (int)ch_eq);
        }

        if (auto* k_mhd = find_kernel(n_k, ka, "nemo_mtp_ar_add2_rmsnorm_nrank_n3072_quant_i8_host")) {
            const int M = 2, grp = 128, spad = 16;
            for (int red_u2 : {0, 1}) {
                std::vector<std::vector<uint16_t>> hsout(W), hrout(W);
                for (int r = 0; r < W; ++r) {
                    hsout[r] = flash_rbf((size_t)M * n, -0.5f, 0.5f);
                    hrout[r] = flash_rbf((size_t)M * n, -0.5f, 0.5f);
                }
                auto hr1 = flash_rbf((size_t)M * n, -0.5f, 0.5f);
                auto hnorm = flash_rf32(n, 0.5f, 1.5f);
                std::vector<uint16_t> rhid((size_t)M * n);
                std::vector<int8_t> rdq((size_t)M * n);
                std::vector<float> rds(M), rdsum((size_t)(n / grp) * spad, 0.0f);
                for (int m = 0; m < M; ++m) {
                    std::vector<float> xv(n); double ss = 0.0;
                    for (int c = 0; c < n; ++c) {
                        const size_t i = (size_t)m * n + c;
                        float acc = 0.0f;
                        for (int r = 0; r < W; ++r)
                            acc += red_u2 ? bf2f(f2bf(bf2f(hsout[r][i]) + bf2f(hrout[r][i]))) : bf2f(hsout[r][i]);
                        float br = bf2f(f2bf(acc));
                        if (!red_u2) br = bf2f(f2bf(bf2f(hrout[0][i]) + br));
                        xv[c] = bf2f(f2bf(bf2f(hr1[i]) + br));
                        ss += (double)xv[c] * xv[c];
                    }
                    const float rs = 1.0f / std::sqrt((float)(ss / n) + eps);
                    float mx = 0.0f;
                    for (int c = 0; c < n; ++c) {
                        const uint16_t hb = f2bf((xv[c] * rs) * hnorm[c]);
                        rhid[(size_t)m * n + c] = hb;
                        mx = std::max(mx, std::fabs(bf2f(hb)));
                    }
                    const float sc = std::fmax(mx, 1e-8f) * (1.0f / 127.0f);
                    rds[m] = sc;
                    for (int g = 0; g < n / grp; ++g) {
                        int32_t s8 = 0;
                        for (int j = 0; j < grp; ++j) {
                            const int c = g * grp + j;
                            const int q = std::clamp((int)std::lrintf(bf2f(rhid[(size_t)m * n + c]) / sc), -127, 127);
                            const int step_c = (c & ~12) | ((c & 4) << 1) | ((c & 8) >> 1);
                            rdq[(size_t)m * n + step_c] = (int8_t)q;
                            s8 += q;
                        }
                        rdsum[(size_t)g * spad + m] = (float)s8;
                    }
                }
                std::vector<void*> inst;
                RadParam ip[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                  RAD_INT("tp_group", tp_seq++) };
                run_init(k_mhd, ip, 4, inst);
                std::vector<std::unique_ptr<DevBuf<uint16_t>>> dsout(W), drout(W), dr1(W), dhid0(W), dhid1(W);
                std::vector<std::unique_ptr<DevBuf<float>>> dnorm(W), dds0(W), dds1(W), ddsum0(W), ddsum1(W);
                std::vector<std::unique_ptr<DevBuf<int8_t>>> ddq0(W), ddq1(W);
                for (int r = 0; r < W; ++r) {
                    HIPCHECK(hipSetDevice(r % ndev));
                    dsout[r].reset(new DevBuf<uint16_t>(hsout[r]));
                    drout[r].reset(new DevBuf<uint16_t>(red_u2 ? hrout[r] : hrout[0]));
                    dr1[r].reset(new DevBuf<uint16_t>(hr1)); dnorm[r].reset(new DevBuf<float>(hnorm));
                    dhid0[r].reset(new DevBuf<uint16_t>((size_t)M * n)); dhid1[r].reset(new DevBuf<uint16_t>((size_t)M * n));
                    ddq0[r].reset(new DevBuf<int8_t>((size_t)M * n)); ddq1[r].reset(new DevBuf<int8_t>((size_t)M * n));
                    dds0[r].reset(new DevBuf<float>(M)); dds1[r].reset(new DevBuf<float>(M));
                    ddsum0[r].reset(new DevBuf<float>((size_t)(n / grp) * spad));
                    ddsum1[r].reset(new DevBuf<float>((size_t)(n / grp) * spad));
                }
                for (int ch : {0, 1}) {
                    std::vector<std::thread> th;
                    for (int r = 0; r < W; ++r) {
                        th.emplace_back([&, r, ch] {
                            HIPCHECK(hipSetDevice(r % ndev));
                            RadTensor ts[] = {
                                mk_t(dsout[r]->ptr, RAD_BF16, {M, n}), mk_t(drout[r]->ptr, RAD_BF16, {M, n}),
                                mk_t(dr1[r]->ptr, RAD_BF16, {M, n}), mk_t(dnorm[r]->ptr, RAD_F32, {n}),
                                mk_t((ch ? dhid1[r] : dhid0[r])->ptr, RAD_BF16, {M, n}),
                                mk_t((ch ? ddq1[r] : ddq0[r])->ptr, RAD_I8, {M, n}),
                                mk_t((ch ? dds1[r] : dds0[r])->ptr, RAD_F32, {M, 1}),
                                mk_t((ch ? ddsum1[r] : ddsum0[r])->ptr, RAD_F32, {n / grp, spad}),
                            };
                            RadParam ps[] = { RAD_INT("world_size", W), RAD_INT("M", M), RAD_INT("n", n),
                                              RAD_INT("group", grp), RAD_F64("eps", eps),
                                              RAD_STR("dtype", "bf16"), RAD_INT("reduce_u2", red_u2),
                                              RAD_INT("chain", ch) };
                            RadArgs a{ ts, 8, ps, 8, nullptr, 0, inst[r] };
                            check(k_mhd->launch(&a, st[r]) == RAD_OK, "nano tp4 mtp_add2 launch");
                        });
                    }
                    for (auto& t : th) t.join();
                    run_sync();
                }
                auto h0 = dhid0[0]->to_host(); auto q0 = ddq0[0]->to_host();
                auto s0 = dds0[0]->to_host(), sm0 = ddsum0[0]->to_host();
                bool ch_eq = (h0 == dhid1[0]->to_host() && q0 == ddq1[0]->to_host() && s0 == dds1[0]->to_host());
                bool rk_eq = true;
                for (int r = 1; r < W; ++r) rk_eq = rk_eq && (dhid0[r]->to_host() == h0 && ddq0[r]->to_host() == q0);
                int md_q = 0, md_h = 0; float ms_r = 0.0f, md_sum = 0.0f;
                for (size_t i = 0; i < rhid.size(); ++i)
                    md_h = std::max(md_h, std::abs(flash_bf_ord(h0[i]) - flash_bf_ord(rhid[i])));
                flash_check_q8(q0, s0, rdq, rds, md_q, ms_r);
                for (int g = 0; g < n / grp; ++g)
                    for (int m = 0; m < M; ++m)
                        md_sum = std::max(md_sum, std::fabs(sm0[(size_t)g * spad + m] - rdsum[(size_t)g * spad + m]));
                run_fini(k_mhd, inst);
                check(rk_eq && ch_eq && md_h <= 1 && md_q <= 1 && ms_r < 1e-2f && md_sum <= (float)grp,
                      "nano tp4 mtp_add2 parity");
                std::printf("  ok nano_tp4_mtp_add2 (W=4,u2=%d)        hd=%d qd=%d rk=%d ch=%d\n",
                            red_u2, md_h, md_q, (int)rk_eq, (int)ch_eq);
            }
        }

        for (int r = 0; r < W; ++r) { HIPCHECK(hipSetDevice(r % ndev)); HIPCHECK(hipStreamDestroy(st[r])); }

        /* 6A.5: TP4 WHT6 n=3072 (ov=0 and ov=1, M=33) + TP4 ar_rmsnorm n=768 (wire=0/6, ov=0/1). */
        run_wht6_n3072(find_kernel(n_k, ka, "nemo_ar_wres_write_read_wht6_nrank_n3072_i8g256_host"),     4, 0, 0, 0, 33, "nano_tp4_wht6_r1");
        run_wht6_n3072(find_kernel(n_k, ka, "nemo_ar_wres_write_read2_wht6_nrank_n3072_i8g256_host"),    4, 1, 1, 0, 33, "nano_tp4_wht6_r2");
        run_wht6_n3072(find_kernel(n_k, ka, "nemo_ar_wres_write_readout_wht6_nrank_n3072_rmsnorm_host"), 4, 2, 1, 0, 33, "nano_tp4_wht6_ro");
        run_wht6_n3072(find_kernel(n_k, ka, "nemo_ar_wres_write_read_wht6_nrank_n3072_i8g256_ov_host"),  4, 0, 0, 1, 33, "nano_tp4_wht6_r1_ov");
        run_wht6_n3072(find_kernel(n_k, ka, "nemo_ar_wres_write_read2_wht6_nrank_n3072_i8g256_ov_host"), 4, 1, 1, 1, 33, "nano_tp4_wht6_r2_ov");
        run_wht6_n3072(find_kernel(n_k, ka, "nemo_ar_wres_write_readout_wht6_nrank_n3072_rmsnorm_ov_host"), 4, 2, 1, 1, 33, "nano_tp4_wht6_ro_ov");

        run_ar_rmshq(find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_nrank_n768_host"),         4, 0, 0, 128,  4, "nano_tp4_rmshq_w0_g128");
        run_ar_rmshq(find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_nrank_n768_host"),         4, 0, 0, 256,  4, "nano_tp4_rmshq_w0_g256");
        run_ar_rmshq(find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_nrank_n768_ov_host"),      4, 0, 1, 128, 16, "nano_tp4_rmshq_w0_ov");
        run_ar_rmshq(find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_wht6_nrank_n768_host"),    4, 6, 0, 128,  4, "nano_tp4_rmshq_w6_g128");
        run_ar_rmshq(find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_wht6_nrank_n768_host"),    4, 6, 0, 256,  4, "nano_tp4_rmshq_w6_g256");
        run_ar_rmshq(find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_wht6_nrank_n768_ov_host"), 4, 6, 1, 128, 16, "nano_tp4_rmshq_w6_ov");
    }

    /* Part 6B: Nano TP2 (W=2) overlap=1 WHT6 (n=3072, M=17) & ar_rmsnorm_had_quant_i8g (n=768, wire=0/6, ov=0/1). */
    if (gpu_test_allow_ranks(2, ndev, "nano_tp2_collectives")) {
        run_wht6_n3072(find_kernel(n_k, ka, "nemo_ar_wres_write_read_wht6_i8g256_ov_host"),     2, 0, 0, 1, 17, "nano_tp2_wht6_r1_ov");
        run_wht6_n3072(find_kernel(n_k, ka, "nemo_ar_wres_write_read2_wht6_i8g256_ov_host"),    2, 1, 1, 1, 17, "nano_tp2_wht6_r2_ov");
        run_wht6_n3072(find_kernel(n_k, ka, "nemo_ar_wres_write_readout_wht6_rmsnorm_ov_host"), 2, 2, 1, 1, 17, "nano_tp2_wht6_ro_ov");

        run_ar_rmshq(find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_2rank_n768_host"),         2, 0, 0, 128,  4, "nano_tp2_rmshq_w0_g128");
        run_ar_rmshq(find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_2rank_n768_host"),         2, 0, 0, 256,  4, "nano_tp2_rmshq_w0_g256");
        run_ar_rmshq(find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_2rank_n768_ov_host"),      2, 0, 1, 128, 17, "nano_tp2_rmshq_w0_ov");
        run_ar_rmshq(find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_wht6_2rank_n768_host"),    2, 6, 0, 128,  4, "nano_tp2_rmshq_w6_g128");
        run_ar_rmshq(find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_wht6_2rank_n768_host"),    2, 6, 0, 256,  4, "nano_tp2_rmshq_w6_g256");
        run_ar_rmshq(find_kernel(n_k, ka, "nemo_ar_rmsnorm_had_quant_i8g_wht6_2rank_n768_ov_host"), 2, 6, 1, 128, 17, "nano_tp2_rmshq_w6_ov");
    }

    HIPCHECK(hipSetDevice(0));
}

void test_nano_wave_n1_n2(int n_k, const RadKernelInfo* (*ka)(int)) {
    test_nano_gdp_splitv(find_kernel(n_k, ka, "nemo_gdp_update_rsplit_k128"));
    test_nano_gemm_and_relu2(n_k, ka);
    test_nano_mxfp4_ch96(find_kernel(n_k, ka, "nemo_moe_mxfp4_up_relu2_fp8"),
                         find_kernel(n_k, ka, "nemo_moe_mxfp4_down_decode"));
    test_nano_dsa128(find_kernel(n_k, ka, "nemo_dsa_token_score_fp8_h4_fast"));
    test_nano_mqa_h16(find_kernel(n_k, ka, "nemo_mqa_attn_sparse_bq1_h256_fp8ds"),
                      find_kernel(n_k, ka, "nemo_mqa_attn_sparse_stock_bq1_h256_fp8ds"));
    test_nano_collectives_tp4_tp2(n_k, ka);
}

/* Additional GPU parity suite:
 *   1. MXFP4 down_stream K=1024 (GPL=1, Nano TP4) and K=4096 (GPL=4, Nano TP1) at M={1,4,8}.
 *   2. sdsa_sparse_prep (Nano idx_k=3072/heads=4, Flash idx_k=5632/heads=8, odd heads=3),
 *      with gate bound and gate omitted, chain=0/1 bit-exact + CPU reference parity.
 *   3. 2-rank AR + WHT6 pre-wait link_wake / PREWAIT_FLUSH parity (P2P + host twin, ch=0/1). */
void test_r2_pr4a(int n_k, const RadKernelInfo* (*ka)(int)) {
    /* 1. MXFP4 down_stream K=1024 (GPL=1) & K=4096 (GPL=4). */
    if (const RadKernelInfo* k_dn = find_kernel(n_k, ka, "nemo_moe_mxfp4_down_decode")) {
        static const float kE2M1[16] = {
             0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        auto e8m0_f = [](uint8_t e) -> float {
            const uint32_t u = (e == 255u) ? 0x7fc00000u : (e ? ((uint32_t)e << 23) : 0x00400000u);
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        auto fp8_to_f = [](uint8_t b) -> float {
            const float sgn = (b & 0x80u) ? -1.0f : 1.0f;
            const int exp = (b >> 3) & 0xf, man = b & 0x7;
            if (exp == 0) return sgn * std::ldexp((float)man / 8.0f, -6);
            if (exp == 15 && man == 7) return NAN;
            return sgn * std::ldexp(1.0f + (float)man / 8.0f, exp - 7);
        };
        const int N = 256, ne = 8, top_k = 2, n0 = 4, n1 = 4;
        for (int K : {896, 1024, 4096}) {
            const int n_grp = K / 32;
            std::vector<uint8_t> hw0((size_t)n0 * N * (K / 2)), hw1((size_t)n1 * N * (K / 2));
            std::vector<uint8_t> hs0((size_t)n0 * N * n_grp),   hs1((size_t)n1 * N * n_grp);
            for (auto& v : hw0) v = (uint8_t)(rnd() & 0xffu);
            for (auto& v : hw1) v = (uint8_t)(rnd() & 0xffu);
            for (auto& v : hs0) v = (uint8_t)(123 + (rnd() % 5));
            for (auto& v : hs1) v = (uint8_t)(123 + (rnd() % 5));
            DevBuf<uint8_t> dw0(hw0), dw1(hw1), ds0(hs0), ds1(hs1);

            for (int M : {1, 4, 8}) {
                const int T = M * top_k;
                std::vector<uint8_t> ha((size_t)T * K);
                for (auto& v : ha) {
                    uint8_t c = (uint8_t)(rnd() & 0xffu);
                    if ((c & 0x7fu) == 0x7fu) c = 0x38u;
                    v = c;
                }
                auto has = flash_rf32((size_t)T * n_grp, 0.004f, 0.03f);
                std::vector<int32_t> hoff(ne + 1, 0), hsor(T, -1);
                int cur = 0;
                for (int e = 0; e < ne; ++e) {
                    hoff[e] = cur;
                    const int take = (e < T) ? ((e == 0 && T >= 3) ? 2 : 1) : 0;
                    for (int c = 0; c < take && cur < T; ++c) {
                        hsor[cur] = ((cur * 3) % M) * top_k + (cur % top_k);
                        ++cur;
                    }
                }
                while (cur < T) { hsor[cur] = cur; ++cur; }
                hoff[ne] = cur;

                DevBuf<uint8_t> da(ha);
                DevBuf<float> das(has);
                DevBuf<int32_t> dsor(hsor), doff(hoff);
                DevBuf<uint16_t> dy0((size_t)T * N), dy1((size_t)T * N);
                for (int ch : {0, 1}) {
                    RadTensor ts[] = {
                        mk_t(da.ptr, RAD_F8E4M3, {T, K}), mk_t(das.ptr, RAD_F32, {T, n_grp}),
                        mk_t(dw0.ptr, RAD_FP4E2M1, {n0, N, K}), mk_t(ds0.ptr, RAD_E8M0, {n0, N, n_grp}),
                        mk_t(dsor.ptr, RAD_I32, {T}), mk_t(doff.ptr, RAD_I32, {ne + 1}),
                        mk_t(dw1.ptr, RAD_FP4E2M1, {n1, N, K}), mk_t(ds1.ptr, RAD_E8M0, {n1, N, n_grp}),
                        mk_t(ch ? dy1.ptr : dy0.ptr, RAD_BF16, {T, N}),
                    };
                    RadParam ps[] = {
                        RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                        RAD_INT("n_expert", ne), RAD_INT("top_k", top_k),
                        RAD_STR("dtype", "mxfp4a8"), RAD_INT("chain", ch),
                    };
                    RadArgs a{ ts, 9, ps, 7, nullptr, 0, nullptr };
                    check(k_dn->launch(&a, nullptr) == RAD_OK, "r2 mxfp4 down K=1024/4096 launch");
                }
                HIPCHECK(hipDeviceSynchronize());
                auto gy0 = dy0.to_host(), gy1 = dy1.to_host();
                const bool ch_eq = (gy0 == gy1);
                float max_rel = 0.0f;
                for (int e = 0; e < ne; ++e) {
                    const auto& hw = (e & 1) ? hw1 : hw0;
                    const auto& hs = (e & 1) ? hs1 : hs0;
                    const int ei = e >> 1;
                    for (int r = hoff[e]; r < hoff[e + 1]; ++r) {
                        for (int col = 0; col < N; col += 16) {
                            double acc = 0.0;
                            for (int g = 0; g < n_grp; ++g) {
                                const float sa = has[(size_t)r * n_grp + g];
                                const float ws = e8m0_f(hs[((size_t)ei * N + col) * n_grp + g]);
                                double gs = 0.0;
                                for (int j = 0; j < 32; ++j) {
                                    const uint8_t pb = hw[((size_t)ei * N + col) * (K / 2) + g * 16 + j / 2];
                                    const int nib = (j & 1) ? (pb >> 4) : (pb & 0xf);
                                    gs += (double)fp8_to_f(ha[(size_t)r * K + g * 32 + j]) * (double)kE2M1[nib];
                                }
                                acc += gs * (double)(ws * sa);
                            }
                            const float got = bf2f(gy0[(size_t)r * N + col]);
                            max_rel = std::max(max_rel, std::fabs(got - (float)acc) /
                                                        std::max(1.0f, std::fabs((float)acc)));
                        }
                    }
                }
                check(ch_eq && max_rel < 2e-2f, "r2 mxfp4 down stream K=1024/4096 parity & chain");
                std::printf("  ok r2_mxfp4_down_k%d (M=%d,E=8,k=2)   max_e=%.2e ch_eq=%d\n",
                            K, M, max_rel, (int)ch_eq);
            }
        }
    }

    /* 2. sdsa_sparse_prep (Nano idx_k=3072/h=4, Flash idx_k=5632/h=8, odd h=3; gate on/off). */
    const RadKernelInfo* k_ssp = find_kernel(n_k, ka, "nemo_sdsa_sparse_prep");
    check(k_ssp != nullptr, "nemo_sdsa_sparse_prep row present");
    if (k_ssp) {
        auto ceil_pow2_ref = [](float x) -> float {
            uint32_t u = 0;
            std::memcpy(&u, &x, 4);
            u = (u + 0x7FFFFFu) & 0x7F800000u;
            float out = 0.0f;
            std::memcpy(&out, &u, 4);
            return out;
        };
        struct SspCase { int M; int idx_k; int heads; bool with_gate; };
        const SspCase cases[] = {
            { 4, 3072, 4, true  },
            { 4, 3072, 4, false },
            { 4, 5632, 8, true  },
            { 3, 3072, 3, true  },
        };
        void* inst = nullptr;
        check(k_ssp->init(nullptr, 0, 0, 1, &inst) == RAD_OK && inst != nullptr,
              "sdsa_sparse_prep init");
        for (const SspCase& tc : cases) {
            const int M = tc.M, hd = 256, idx_n = 128, idx_k = tc.idx_k, heads = tc.heads;
            const int kw_cols = idx_n + heads, bs = 16, pages = 8;
            const float eps = 1e-6f;
            std::vector<uint16_t> hkvin((size_t)M * 512), hx((size_t)M * idx_k);
            std::vector<uint16_t> hwkw((size_t)kw_cols * idx_k);
            std::vector<float> hknw(idx_n), hknb(idx_n);
            for (auto& v : hkvin) v = f2bf(rndf(-2.0f, 2.0f));
            for (auto& v : hx)    v = f2bf(rndf(-0.5f, 0.5f));
            for (auto& v : hwkw)  v = f2bf(rndf(-0.2f, 0.2f));
            for (int i = 0; i < idx_n; ++i) { hknw[i] = rndf(0.5f, 1.5f); hknb[i] = rndf(-0.2f, 0.2f); }
            std::vector<int32_t> hcsm(M), hism(M);
            for (int m = 0; m < M; ++m) { hcsm[m] = 16 + m; hism[m] = 32 + m; }

            DevBuf<uint16_t> dkvin(hkvin), dx(hx), dwkw(hwkw), dkwt((size_t)M * kw_cols);
            DevBuf<float>    dknw(hknw), dknb(hknb), dgate((size_t)M * heads);
            DevBuf<int32_t>  dcsm(hcsm), dism(hism);
            DevBuf<uint8_t>  dckv((size_t)pages * bs * 528), dikv((size_t)pages * bs * 132);

            std::vector<uint8_t>  ck0, ck1, ik0, ik1;
            std::vector<uint16_t> kw0, kw1;
            std::vector<float>    g0, g1;
            for (int ch : {0, 1}) {
                std::vector<uint8_t> zc(dckv.count, 0), zi(dikv.count, 0);
                std::vector<uint16_t> zkw(dkwt.count, 0);
                std::vector<float> zg(dgate.count, 0.0f);
                dckv.from_host(zc); dikv.from_host(zi); dkwt.from_host(zkw); dgate.from_host(zg);
                RadTensor ts[11] = {
                    mk_t(dkvin.ptr, RAD_BF16, {M, 512}),
                    mk_t(dcsm.ptr,  RAD_I32,  {M}),
                    mk_t(dckv.ptr,  RAD_U8,   {pages, 1, bs, 528}),
                    mk_t(dx.ptr,    RAD_BF16, {M, idx_k}),
                    mk_t(dwkw.ptr,  RAD_BF16, {kw_cols, idx_k}),
                    mk_t(dknw.ptr,  RAD_F32,  {idx_n}),
                    mk_t(dknb.ptr,  RAD_F32,  {idx_n}),
                    mk_t(dism.ptr,  RAD_I32,  {M}),
                    mk_t(dikv.ptr,  RAD_U8,   {pages, 1, bs, 132}),
                    mk_t(dkwt.ptr,  RAD_BF16, {M, kw_cols}),
                    tc.with_gate ? mk_t(dgate.ptr, RAD_F32, {M, heads}) : mk_none(),
                };
                RadParam ps[9] = {
                    RAD_INT("M", M), RAD_INT("head_dim", hd), RAD_INT("idx_n", idx_n),
                    RAD_INT("idx_k", idx_k), RAD_INT("heads", heads), RAD_INT("block_size", bs),
                    RAD_F64("eps", eps), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
                };
                RadArgs a{ ts, 11, ps, 9, nullptr, 0, inst };
                check(k_ssp->launch(&a, nullptr) == RAD_OK, "sdsa_sparse_prep launch");
                HIPCHECK(hipDeviceSynchronize());
                if (ch == 0) {
                    ck0 = dckv.to_host(); ik0 = dikv.to_host(); kw0 = dkwt.to_host(); g0 = dgate.to_host();
                } else {
                    ck1 = dckv.to_host(); ik1 = dikv.to_host(); kw1 = dkwt.to_host(); g1 = dgate.to_host();
                }
            }
            const bool ch_eq = (ck0 == ck1 && ik0 == ik1 && kw0 == kw1 && (!tc.with_gate || g0 == g1));
            float max_kw_rel = 0.0f;
            bool gate_exact = true;
            bool scale_ok = true;
            for (int m = 0; m < M; ++m) {
                for (int c = 0; c < kw_cols; ++c) {
                    double acc = 0.0;
                    for (int k = 0; k < idx_k; ++k) {
                        acc += (double)bf2f(hx[(size_t)m * idx_k + k]) *
                               (double)bf2f(hwkw[(size_t)c * idx_k + k]);
                    }
                    const float got = bf2f(kw0[(size_t)m * kw_cols + c]);
                    max_kw_rel = std::max(max_kw_rel, std::fabs(got - (float)acc) /
                                                      std::max(1.0f, std::fabs((float)acc)));
                }
                if (tc.with_gate) {
                    for (int h = 0; h < heads; ++h) {
                        const float expect = bf2f(kw0[(size_t)m * kw_cols + idx_n + h]);
                        if (g0[(size_t)m * heads + h] != expect) gate_exact = false;
                    }
                }
                /* Verify core_kv scale for wave 0 (K0[0..127]) and idx_kv scale after LayerNorm. */
                float camax = 0.0f;
                for (int c = 0; c < 128; ++c)
                    camax = std::max(camax, std::fabs(bf2f(hkvin[(size_t)m * 512 + c])));
                const float exp_csc = ceil_pow2_ref(camax / 448.0f);
                float got_csc = 0.0f;
                std::memcpy(&got_csc, ck0.data() + ((size_t)1 * bs + m) * 528 + 512, 4);
                if (got_csc != exp_csc) scale_ok = false;

                double mean = 0.0;
                for (int c = 0; c < idx_n; ++c) mean += (double)bf2f(kw0[(size_t)m * kw_cols + c]);
                mean /= (double)idx_n;
                double var = 0.0;
                for (int c = 0; c < idx_n; ++c) {
                    const double d = (double)bf2f(kw0[(size_t)m * kw_cols + c]) - mean;
                    var += d * d;
                }
                const float inv_std = 1.0f / std::sqrt((float)(var / (double)idx_n) + eps);
                float iamax = 0.0f;
                for (int c = 0; c < idx_n; ++c) {
                    const float y = ((bf2f(kw0[(size_t)m * kw_cols + c]) - (float)mean) * inv_std) *
                                    hknw[c] + hknb[c];
                    iamax = std::max(iamax, std::fabs(bf2f(f2bf(y))));
                }
                const float exp_isc = ceil_pow2_ref(iamax / 448.0f);
                float got_isc = 0.0f;
                std::memcpy(&got_isc, ik0.data() + ((size_t)2 * bs + m) * 132 + 128, 4);
                if (!(got_isc > 0.0f &&
                      (got_isc == exp_isc || got_isc == exp_isc * 2.0f || got_isc * 2.0f == exp_isc)))
                    scale_ok = false;
            }
            check(ch_eq && max_kw_rel < 2e-2f && gate_exact && scale_ok,
                  "sdsa_sparse_prep parity & chain");
            std::printf("  ok sdsa_sparse_prep (M=%d,k=%d,h=%d,g=%d) kw_e=%.2e gate=%d sc=%d ch=%d\n",
                        M, idx_k, heads, (int)tc.with_gate, max_kw_rel,
                        (int)gate_exact, (int)scale_ok, (int)ch_eq);
        }
        k_ssp->fini(inst);
    }

    /* 3. 2-rank AR + WHT6 pre-wait link_wake / PREWAIT_FLUSH parity check (ch=0 == ch=1, rk0 == rk1). */
    int ndev = 0;
    HIPCHECK(hipGetDeviceCount(&ndev));
    if (gpu_test_allow_ranks(2, ndev, "r2_ar2_prewait")) {
        hipStream_t st[2];
        HIPCHECK(hipStreamCreateWithFlags(&st[0], hipStreamNonBlocking));
        HIPCHECK(hipStreamCreateWithFlags(&st[1], hipStreamNonBlocking));
        const char* ar_names[2] = {
            "nemo_ar_wres_write_read_i8g256",
            "nemo_ar_wres_write_read_i8g256_host"
        };
        for (int hm = 0; hm < 2; ++hm) {
            const RadKernelInfo* k = find_kernel(n_k, ka, ar_names[hm]);
            if (!k) continue;
            const int M = 4, n = 3072, ns = 3, grp = 256;
            const long long tg = 79100LL + hm;
            RadParam ip[] = {
                RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                RAD_INT("streams", ns), RAD_INT("group", grp), RAD_INT("tp_group", tg),
                RAD_INT("p2p", hm ? 0 : 1),
            };
            void* inst[2] = { nullptr, nullptr };
            int rc[2] = { -1, -1 };
            std::thread ti0([&] { rc[0] = k->init(ip, 7, 0, 2, &inst[0]); });
            std::thread ti1([&] { rc[1] = k->init(ip, 7, 1, 2, &inst[1]); });
            ti0.join(); ti1.join();
            check(rc[0] == RAD_OK && rc[1] == RAD_OK && inst[0] && inst[1],
                  "r2 ar2_prewait wres init");
            if (rc[0] == RAD_OK && rc[1] == RAD_OK) {
                std::vector<uint16_t> hu0((size_t)M * n), hu1((size_t)M * n), hS((size_t)M * ns * n);
                for (auto& v : hu0) v = f2bf(rndf(-0.5f, 0.5f));
                for (auto& v : hu1) v = f2bf(rndf(-0.5f, 0.5f));
                for (auto& v : hS)  v = f2bf(rndf(-0.5f, 0.5f));
                auto hwl = flash_rf32(ns, -0.5f, 0.5f), hrl = flash_rf32(ns, -0.5f, 0.5f);
                auto hr1 = flash_rf32(ns, -0.5f, 0.5f), hw1 = flash_rf32(n, 0.5f, 1.5f);
                DevBuf<uint16_t> du0(hu0), du1(hu1), dS0(hS), dS1(hS);
                DevBuf<float> dwl(hwl), drl(hrl), dr1(hr1), dw1(hw1);
                DevBuf<int8_t> dq0((size_t)M * n), dq1((size_t)M * n);
                DevBuf<float>  ds0((size_t)M * (n / grp)), ds1((size_t)M * (n / grp));
                std::vector<int8_t> q_r0_c0, q_r1_c0, q_r0_c1, q_r1_c1;
                std::vector<uint16_t> S_r0_c0, S_r1_c0, S_r0_c1, S_r1_c1;
                for (int ch : {0, 1}) {
                    dS0.from_host(hS); dS1.from_host(hS);
                    RadTensor t0[10] = {
                        mk_t(du0.ptr, RAD_BF16, {M, n}), mk_none(),
                        mk_t(dwl.ptr, RAD_F32, {ns}), mk_t(drl.ptr, RAD_F32, {ns}),
                        mk_t(dS0.ptr, RAD_BF16, {M, ns * n}),
                        mk_t(dr1.ptr, RAD_F32, {ns}), mk_t(dw1.ptr, RAD_F32, {n}),
                        mk_t(dq0.ptr, RAD_I8, {M, n}), mk_t(ds0.ptr, RAD_F32, {M, n / grp}), mk_none(),
                    };
                    RadTensor t1[10] = {
                        mk_t(du1.ptr, RAD_BF16, {M, n}), mk_none(),
                        mk_t(dwl.ptr, RAD_F32, {ns}), mk_t(drl.ptr, RAD_F32, {ns}),
                        mk_t(dS1.ptr, RAD_BF16, {M, ns * n}),
                        mk_t(dr1.ptr, RAD_F32, {ns}), mk_t(dw1.ptr, RAD_F32, {n}),
                        mk_t(dq1.ptr, RAD_I8, {M, n}), mk_t(ds1.ptr, RAD_F32, {M, n / grp}), mk_none(),
                    };
                    RadParam lp[] = {
                        RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                        RAD_INT("streams", ns), RAD_INT("group", grp),
                        RAD_F64("max_forget", 0.1), RAD_F64("eps", 1e-5),
                        RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
                    };
                    RadArgs a0{ t0, 10, lp, 9, nullptr, 0, inst[0] };
                    RadArgs a1{ t1, 10, lp, 9, nullptr, 0, inst[1] };
                    int l0 = RAD_OK, l1 = RAD_OK;
                    std::thread tl0([&] { l0 = k->launch(&a0, (RadStream)st[0]); });
                    std::thread tl1([&] { l1 = k->launch(&a1, (RadStream)st[1]); });
                    tl0.join(); tl1.join();
                    HIPCHECK(hipStreamSynchronize(st[0]));
                    HIPCHECK(hipStreamSynchronize(st[1]));
                    check(l0 == RAD_OK && l1 == RAD_OK, "r2 ar2_prewait wres launch");
                    if (ch == 0) {
                        q_r0_c0 = dq0.to_host(); q_r1_c0 = dq1.to_host();
                        S_r0_c0 = dS0.to_host(); S_r1_c0 = dS1.to_host();
                    } else {
                        q_r0_c1 = dq0.to_host(); q_r1_c1 = dq1.to_host();
                        S_r0_c1 = dS0.to_host(); S_r1_c1 = dS1.to_host();
                    }
                }
                const bool ch_eq = (q_r0_c0 == q_r0_c1 && S_r0_c0 == S_r0_c1);
                const bool rk_eq = (q_r0_c0 == q_r1_c0 && S_r0_c0 == S_r1_c0 &&
                                    q_r0_c1 == q_r1_c1 && S_r0_c1 == S_r1_c1);
                check(ch_eq && rk_eq, "r2 ar2_prewait wres chain & rank parity");
                std::printf("  ok r2_ar2_prewait_wres (host=%d)     ch_eq=%d rk_eq=%d\n",
                            hm, (int)ch_eq, (int)rk_eq);
                k->fini(inst[0]); k->fini(inst[1]);
            }
        }
        const char* w6_names[2] = {
            "nemo_ar_rmsnorm_had_quant_i8g_wht6_2rank_n768",
            "nemo_ar_rmsnorm_had_quant_i8g_wht6_2rank_n768_host"
        };
        for (int hm = 0; hm < 2; ++hm) {
            const RadKernelInfo* k = find_kernel(n_k, ka, w6_names[hm]);
            if (!k) continue;
            const int M = 4, n = 768, grp = 128;
            const long long tg = 79200LL + hm;
            RadParam ip[] = {
                RAD_INT("world_size", 2), RAD_INT("M", M), RAD_INT("n", n),
                RAD_INT("group", grp), RAD_INT("tp_group", tg), RAD_INT("p2p", hm ? 0 : 1),
            };
            void* inst[2] = { nullptr, nullptr };
            int rc[2] = { -1, -1 };
            std::thread ti0([&] { rc[0] = k->init(ip, 6, 0, 2, &inst[0]); });
            std::thread ti1([&] { rc[1] = k->init(ip, 6, 1, 2, &inst[1]); });
            ti0.join(); ti1.join();
            check(rc[0] == RAD_OK && rc[1] == RAD_OK && inst[0] && inst[1],
                  "r2 ar2_prewait wht6 init");
            if (rc[0] == RAD_OK && rc[1] == RAD_OK) {
                std::vector<uint16_t> hx0((size_t)M * n), hx1((size_t)M * n);
                for (auto& v : hx0) v = f2bf(rndf(-0.5f, 0.5f));
                for (auto& v : hx1) v = f2bf(rndf(-0.5f, 0.5f));
                auto hw = flash_rf32(n, 0.5f, 1.5f);
                DevBuf<uint16_t> dx0(hx0), dx1(hx1);
                DevBuf<float> dw(hw);
                DevBuf<int8_t> dq0((size_t)M * n), dq1((size_t)M * n);
                DevBuf<float>  ds0((size_t)M * (n / grp)), ds1((size_t)M * (n / grp));
                std::vector<int8_t> q_r0_c0, q_r1_c0, q_r0_c1, q_r1_c1;
                for (int ch : {0, 1}) {
                    dx0.from_host(hx0); dx1.from_host(hx1);
                    RadTensor t0[6] = {
                        mk_t(dx0.ptr, RAD_BF16, {M, n}), mk_none(), mk_t(dw.ptr, RAD_F32, {n}),
                        mk_t(dq0.ptr, RAD_I8, {M, n}), mk_t(ds0.ptr, RAD_F32, {M, n / grp}), mk_none(),
                    };
                    RadTensor t1[6] = {
                        mk_t(dx1.ptr, RAD_BF16, {M, n}), mk_none(), mk_t(dw.ptr, RAD_F32, {n}),
                        mk_t(dq1.ptr, RAD_I8, {M, n}), mk_t(ds1.ptr, RAD_F32, {M, n / grp}), mk_none(),
                    };
                    RadParam lp[] = {
                        RAD_INT("M", M), RAD_INT("n", n), RAD_F64("eps", 1e-6),
                        RAD_INT("group", grp), RAD_INT("world_size", 2),
                        RAD_STR("dtype", "bf16"), RAD_INT("wire", 6), RAD_INT("overlap", 0),
                        RAD_INT("chain", ch),
                    };
                    RadArgs a0{ t0, 6, lp, 9, nullptr, 0, inst[0] };
                    RadArgs a1{ t1, 6, lp, 9, nullptr, 0, inst[1] };
                    int l0 = RAD_OK, l1 = RAD_OK;
                    std::thread tl0([&] { l0 = k->launch(&a0, (RadStream)st[0]); });
                    std::thread tl1([&] { l1 = k->launch(&a1, (RadStream)st[1]); });
                    tl0.join(); tl1.join();
                    HIPCHECK(hipStreamSynchronize(st[0]));
                    HIPCHECK(hipStreamSynchronize(st[1]));
                    check(l0 == RAD_OK && l1 == RAD_OK, "r2 ar2_prewait wht6 launch");
                    if (ch == 0) { q_r0_c0 = dq0.to_host(); q_r1_c0 = dq1.to_host(); }
                    else         { q_r0_c1 = dq0.to_host(); q_r1_c1 = dq1.to_host(); }
                }
                const bool ch_eq = (q_r0_c0 == q_r0_c1);
                const bool rk_eq = (q_r0_c0 == q_r1_c0 && q_r0_c1 == q_r1_c1);
                check(ch_eq && rk_eq, "r2 ar2_prewait wht6 chain & rank parity");
                std::printf("  ok r2_ar2_prewait_wht6 (host=%d)     ch_eq=%d rk_eq=%d\n",
                            hm, (int)ch_eq, (int)rk_eq);
                k->fini(inst[0]); k->fini(inst[1]);
            }
        }
        HIPCHECK(hipStreamDestroy(st[0]));
        HIPCHECK(hipStreamDestroy(st[1]));
    }
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s /path/to/libr4d_nemochonk.so "
                     "[--bench-gemm-f32] [--stock <path.so> | --stock-dir <dir>]\n",
                     argv[0]);
        return 2;
    }
    bool bench_gemm_only = false;
    std::vector<std::string> cli_stock;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-gemm-f32") == 0) {
            bench_gemm_only = true;
        } else if ((std::strcmp(argv[i], "--stock") == 0 ||
                    std::strcmp(argv[i], "--stock-dir") == 0) && i + 1 < argc) {
            cli_stock.push_back(argv[++i]);
        } else {
            cli_stock.push_back(argv[i]);
        }
    }
    const char* env_bg = std::getenv("RADIANCE_NEMO_BENCH_GEMM_F32");
    const bool env_bench_gemm = (env_bg && env_bg[0] == '1' && !env_bg[1]);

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

    if (bench_gemm_only) {
        if (auto* k = find_kernel(n, ka, "nemo_gemm_nt_f32_bf16_wmma")) {
            test_gemm_nt_f32(k);
            bench_gemm_nt_f32_ab(k, cli_stock, argv[1]);
        }
        dlclose(h);
        if (g_fails) {
            std::fprintf(stderr, "libr4d_nemochonk_gpu_test (--bench-gemm-f32): %d failure(s)\n", g_fails);
            return 1;
        }
        std::printf("libr4d_nemochonk_gpu_test (--bench-gemm-f32): PASS\n");
        return 0;
    }

    if (auto* k = find_kernel(n, ka, "nemo_gemm_nt_f32_bf16_wmma")) {
        test_gemm_nt_f32(k);
        if (env_bench_gemm) bench_gemm_nt_f32_ab(k, cli_stock, argv[1]);
    }
    if (auto* k = find_kernel(n, ka, "nemo_gdp_post_had_quant_i8g256")) test_gdp_post_i8g(k);
    if (auto* k1 = find_kernel(n, ka, "nemo_relu2_clamped_had_quant_i8g256"))
        test_relu2_fused(k1);
    if (auto* k1 = find_kernel(n, ka, "nemo_wres_read_norm_had_quant_i8g256"))
        if (auto* k2 = find_kernel(n, ka, "nemo_wres_read2_norm_had_quant_i8g256"))
            test_wres_fused(k1, k2);
    if (auto* kw1 = find_kernel(n, ka, "nemo_wres_write_read_i8g256"))
        if (auto* kw2 = find_kernel(n, ka, "nemo_wres_write_read2_i8g256"))
            if (auto* kwro = find_kernel(n, ka, "nemo_wres_write_readout_rmsnorm"))
                test_wres_write_read_local(kw1, kw2, kwro);
    if (auto* k = find_kernel(n, ka, "nemo_router_sigmoid_gemm_topk_scatter_f32")) test_router_fused(k);
    if (auto* k = find_kernel(n, ka, "nemo_router_sigmoid_gemm_topk_scatter_f32"))
        if (auto* t = find_kernel(n, ka, "nemo_router_sigmoid_topk_f32")) test_router_fused_order(k, t);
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
    int ndev = 0;
    HIPCHECK(hipGetDeviceCount(&ndev));
    std::printf("libr4d_nemochonk_gpu_test: running on %d visible GPU(s)...\n", ndev);
    if (gpu_test_allow_ranks(2, ndev, "mtp_ar_fused")) {
        if (auto* k1 = find_kernel(n, ka, "nemo_mtp_ar_enorm_hnorm_i8g256"))
            if (auto* k2 = find_kernel(n, ka, "nemo_mtp_ar_join_dual_norm_i8g256"))
                if (auto* k3 = find_kernel(n, ka, "nemo_mtp_ar_add2_rmsnorm_quant_i8"))
                    test_mtp_ar_fused(k1, k2, k3);
    }
    if (gpu_test_allow_ranks(2, ndev, "r5_ar_fusions")) {
        if (auto* kro = find_kernel(n, ka, "nemo_ar_wres_write_readout_rmsnorm"))
            if (auto* keh = find_kernel(n, ka, "nemo_mtp_ar_enorm_hnorm_i8g256"))
                test_r5_ar_fusions(kro, keh);
    }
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
            if (auto* ksdp = find_kernel(n, ka, "nemo_sdsa_dense_prep"))
                if (auto* kr128 = find_kernel(n, ka, "nemo_rmsnorm_had_quant_i8g128_n3072"))
                    if (auto* kr256 = find_kernel(n, ka, "nemo_rmsnorm_had_quant_i8g256_n3072"))
                        test_r6_kernels(kh128, kh256, ksdp, kr128, kr256);
#ifndef _WIN32
    if (gpu_test_allow_ranks(2, ndev, "ar_host_twins")) {
        if (auto* kwr = find_kernel(n, ka, "nemo_ar_wres_write_2rank_bf16_host"))
            if (auto* kwrr = find_kernel(n, ka, "nemo_ar_wres_write_read_i8g256_host"))
                if (auto* klat = find_kernel(n, ka, "nemo_ar_moe_gather_rmsnorm_i8g256_host"))
                    if (auto* kehh = find_kernel(n, ka, "nemo_mtp_ar_enorm_hnorm_i8g256_host"))
                        test_ar_host_twins(kwr, kwrr, klat, kehh);
    }
#endif
    if (auto* ki8 = find_kernel(n, ka, "nemo_gemm_i8a8_kpar2_n3072"))
        test_gemm_i8a8_kpar2(ki8);
    if (find_kernel(n, ka, "nemo_gemm_i8a8_kpar2_ext_p1"))
        test_gemm_i8a8_kpar2_ext(n, ka);
    if (find_kernel(n, ka, "nemo_gemm_i8a8_relu2_had_i8g_n2048"))
        test_gemm_relu2_had_i8g(n, ka);
#ifndef _WIN32
    if (auto* kpk = find_kernel(n, ka, "nemo_ar_wres_write_read_moe_gather_i8g"))
        if (auto* kpkh = find_kernel(n, ka, "nemo_ar_wres_write_read_moe_gather_i8g_host"))
            if (auto* kqx = find_kernel(n, ka, "nemo_sdsa_tp2_q_exchange_bf16"))
                if (auto* kqxh = find_kernel(n, ka, "nemo_sdsa_tp2_q_exchange_bf16_host"))
                    if (auto* kox = find_kernel(n, ka, "nemo_sdsa_tp2_o_exchange_i8g"))
                        if (auto* koxh = find_kernel(n, ka, "nemo_sdsa_tp2_o_exchange_i8g_host"))
                            if (auto* kdn = find_kernel(n, ka, "nemo_moe_mxfp4_down_decode"))
                                test_stufe2_collectives_and_zskip(kpk, kpkh, kqx, kqxh, kox, koxh, kdn);
    if (gpu_test_allow_ranks(2, ndev, "r10_ar_wht6")) {
        if (auto* k1_256 = find_kernel(n, ka, "nemo_ar_wres_write_read_wht6_i8g256"))
            test_r10_ar_wht6(
                k1_256, find_kernel(n, ka, "nemo_ar_wres_write_read_wht6_i8g256_host"),
                find_kernel(n, ka, "nemo_ar_wres_write_read_wht6_i8g128"),
                find_kernel(n, ka, "nemo_ar_wres_write_read_wht6_i8g128_host"),
                find_kernel(n, ka, "nemo_ar_wres_write_read2_wht6_i8g256"),
                find_kernel(n, ka, "nemo_ar_wres_write_read2_wht6_i8g256_host"),
                find_kernel(n, ka, "nemo_ar_wres_write_read2_wht6_i8g128"),
                find_kernel(n, ka, "nemo_ar_wres_write_read2_wht6_i8g128_host"),
                find_kernel(n, ka, "nemo_ar_wres_write_readout_wht6_rmsnorm"),
                find_kernel(n, ka, "nemo_ar_wres_write_readout_wht6_rmsnorm_host"));
    }
#else
    /* Brilliance: tests 19 and r10_ar_wht6 are more 2-rank loopbacks on one GPU (the packed 3840
     * all-reduce, the SDSA exchanges and the WHT6 wide-residual all-reduce, P2P and _host), skipped
     * on Windows for the reason above. */
    std::printf("SKIP stufe2_collectives_and_zskip, r10_ar_wht6: 2-rank loopback on one GPU (Windows)\n");
    (void)&test_stufe2_collectives_and_zskip; (void)&test_r10_ar_wht6;
#endif
    if (auto* kmqa = find_kernel(n, ka, "nemo_mqa_attn_sparse_stock_bq2_h256_fp8ds"))
        test_r10_mqa_sparse_oq(kmqa);
    if (auto* kdsa = find_kernel(n, ka, "nemo_dsa_token_score_fp8_h4_fast"))
        test_r10_dsa_score_fast(kdsa);

    /* Flash-422B GPU verification suite (kept separate after Nano-95B tests). */
    test_flash422b_mqa_sparse_odd(
        find_kernel(n, ka, "nemo_mqa_attn_sparse_bq2_h256_fp8ds"),
        find_kernel(n, ka, "nemo_mqa_attn_sparse_stock_bq2_h256_fp8ds"),
        find_kernel(n, ka, "nemo_mqa_attn_sparse_bq4_h256_fp8ds"),
        find_kernel(n, ka, "nemo_mqa_attn_sparse_stock_bq4_h256_fp8ds"));
    test_flash422b_gdp(find_kernel(n, ka, "nemo_gdp_update_rsplit_k128"));
    test_flash422b_router(
        find_kernel(n, ka, "nemo_router_sigmoid_topk_f32"),
        find_kernel(n, ka, "nemo_router_sigmoid_topk_scatter_f32"),
        find_kernel(n, ka, "nemo_router_sigmoid_gemm_topk_scatter_f32"));
    test_flash422b_dsa_score_h8(find_kernel(n, ka, "nemo_dsa_token_score_fp8_h8_fast"));
    test_flash422b_mxfp4_k1536(find_kernel(n, ka, "nemo_moe_mxfp4_up_relu2_fp8"));
    test_flash422b_mxfp4_down_k1792(find_kernel(n, ka, "nemo_moe_mxfp4_down_decode"));
    test_flash422b_local_n5632(n, ka);
    test_flash422b_kpar2_and_relu2(n, ka);
    test_flash422b_nrank_host_twins(n, ka);
    test_flash422b_mqa_sparse_h32(
        find_kernel(n, ka, "nemo_mqa_attn_sparse_h32_bq2_h256_fp8ds"),
        find_kernel(n, ka, "nemo_mqa_attn_sparse_stock_h32_bq2_h256_fp8ds"));
    test_flash422b_gdp_fused22_and_chunk(
        find_kernel(n, ka, "nemo_gdp_update_rsplit_k128"),
        find_kernel(n, ka, "nemo_gdp_chunk_k128_c64_bf16"));
    test_gemm_i8a8_kpar2_iq8r_parity(n, ka);
    {
        std::printf("[TEST] nemo_gemm_i8a8_prefill (g=128 & IQ8R g=256, PWA=1 & PWA=2, 2-op BF16 fold)...\n");
        struct PfCase { const char* row; int M, N, K, grp; };
        const PfCase cases[] = {
            { "nemo_gemm_i8a8_prefill_g128",   65,  512,  768, 128 }, /* PWA=1 small grid + tail M */
            { "nemo_gemm_i8a8_prefill_g128",  260, 2048, 3072, 128 }, /* PWA=1 -> PWA=2 crossover + tail M */
            { "nemo_gemm_i8a8_prefill_iq8r",   96, 1024, 3072, 256 }, /* IQ8R PWA=1 small grid */
            { "nemo_gemm_i8a8_prefill_iq8r",  512, 3072, 3072, 256 }, /* IQ8R PWA=2 full 128x128 grid */
        };
        for (const PfCase& c : cases) {
            const RadKernelInfo* k = find_kernel(n, ka, c.row);
            check(k != nullptr, c.row);
            if (!k) continue;
            const int nkb = c.K / c.grp;
            RadEncoding enc{};
            rad_enc_clear(&enc);
            rad_enc_copy_str(enc.scheme, "affine");
            rad_enc_copy_str(enc.transform, "fwht128");
            rad_enc_add_plane(&enc, "codes", RAD_I8, 1, 1);
            if (c.grp == 256) {
                rad_enc_add_plane(&enc, "scale", RAD_U8, 1, 256);
                rad_enc_add_plane(&enc, "scale.1", RAD_BF16, 1, 0);
            } else {
                rad_enc_add_plane(&enc, "scale", RAD_BF16, 1, 128);
            }
            std::vector<int8_t> hw((size_t)c.N * c.K), ha((size_t)c.M * c.K);
            std::vector<uint8_t> hs_u8((size_t)c.N * nkb);
            std::vector<uint16_t> hs_bf((size_t)c.N * (c.grp == 256 ? 1 : nkb));
            std::vector<float> ws_eff((size_t)c.N * nkb);
            auto has = flash_rf32((size_t)c.M * nkb, 0.005f, 0.025f);
            for (auto& v : hw) v = (int8_t)std::clamp((int)std::lrintf(rndf(-90.0f, 90.0f)), -127, 127);
            for (auto& v : ha) v = (int8_t)std::clamp((int)std::lrintf(rndf(-90.0f, 90.0f)), -127, 127);
            if (c.grp == 256) {
                for (size_t i = 0; i < hs_u8.size(); ++i) hs_u8[i] = (uint8_t)(1 + (int)(i % 63));
                for (size_t i = 0; i < hs_bf.size(); ++i) hs_bf[i] = f2bf(rndf(0.0002f, 0.0008f));
                for (int r = 0; r < c.N; ++r)
                    for (int g = 0; g < nkb; ++g)
                        ws_eff[(size_t)r * nkb + g] = bf2f(f2bf((float)hs_u8[(size_t)r * nkb + g] * bf2f(hs_bf[r])));
            } else {
                for (size_t i = 0; i < hs_bf.size(); ++i) {
                    hs_bf[i] = f2bf(rndf(0.002f, 0.015f));
                    ws_eff[i] = bf2f(hs_bf[i]);
                }
            }
            RadParam lp[] = { RAD_INT("N", c.N), RAD_INT("K", c.K), RAD_INT("group", c.grp), RAD_STR("dtype", "i8a8h") };
            const int sel_w = 0, sel_s[2] = { 1, 2 };
            RadTensor pl_w = mk_t(hw.data(), RAD_I8, {c.N, c.K});
            RadTensor pl_s[2] = {
                mk_t(c.grp == 256 ? (void*)hs_u8.data() : (void*)hs_bf.data(),
                     c.grp == 256 ? RAD_U8 : RAD_BF16, {c.N, nkb}),
                mk_t(hs_bf.data(), RAD_BF16, {c.N, 1}),
            };
            RadLayout lw{}, ls{};
            check(k->layout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, &lw) == RAD_OK, "prefill layout w");
            check(k->layout(lp, 4, 3, &enc, sel_s, pl_s, c.grp == 256 ? 2 : 1, &ls) == RAD_OK, "prefill layout s");
            std::vector<uint8_t> pw((size_t)lw.bytes);
            std::vector<uint16_t> ps((size_t)(ls.bytes / 2));
            check(k->relayout(lp, 4, 2, &enc, &sel_w, &pl_w, 1, pw.data(), lw.bytes) == RAD_OK, "prefill rel w");
            check(k->relayout(lp, 4, 3, &enc, sel_s, pl_s, c.grp == 256 ? 2 : 1, ps.data(), ls.bytes) == RAD_OK, "prefill rel s");
            DevBuf<uint8_t> dw(pw);
            DevBuf<uint16_t> dws(ps), dy((size_t)c.M * c.N);
            DevBuf<int8_t> da(ha);
            DevBuf<float> das(has);
            RadTensor ts[] = {
                mk_t(da.ptr, RAD_I8, {c.M, c.K}), mk_t(das.ptr, RAD_F32, {c.M, nkb}),
                mk_t(dw.ptr, RAD_I8, {c.N, c.K}), mk_t(dws.ptr, RAD_BF16, {c.N, nkb}),
                mk_t(dy.ptr, RAD_BF16, {c.M, c.N}),
            };
            RadParam pr[] = {
                RAD_INT("M", c.M), RAD_INT("N", c.N), RAD_INT("K", c.K),
                RAD_INT("group", c.grp), RAD_STR("dtype", "i8a8h"),
            };
            RadArgs a{ ts, 5, pr, 5, nullptr, 0, nullptr };
            check(k->launch(&a, nullptr) == RAD_OK, "prefill launch");
            HIPCHECK(hipDeviceSynchronize());
            auto gy = dy.to_host();
            float max_rel = 0.0f;
            const int m_chk[3] = { 0, c.M / 2, c.M - 1 };
            const int r_offs[5] = { 0, 7, 15, 64, 127 };
            for (int m : m_chk) {
                for (int r0 = 0; r0 < c.N; r0 += 128) {
                    for (int off : r_offs) {
                        const int r = r0 + off;
                        if (r >= c.N) continue;
                        double acc64 = 0.0;
                        for (int g = 0; g < nkb; ++g) {
                            int32_t isum = 0;
                            for (int j = 0; j < c.grp; ++j)
                                isum += (int32_t)hw[(size_t)r * c.K + g * c.grp + j] *
                                        (int32_t)ha[(size_t)m * c.K + g * c.grp + j];
                            acc64 += (double)isum * (double)ws_eff[(size_t)r * nkb + g] *
                                     (double)has[(size_t)m * nkb + g];
                        }
                        const float got = bf2f(gy[(size_t)m * c.N + r]);
                        max_rel = std::max(max_rel, std::fabs(got - (float)acc64) /
                                                    std::max(1.0f, std::fabs((float)acc64)));
                    }
                }
            }
            check(max_rel < 5e-3f, "prefill max_rel < 5e-3");
            std::printf("  ok %-28s M=%4d N=%4d K=%4d g=%3d max_rel=%.2e\n",
                        c.row, c.M, c.N, c.K, c.grp, max_rel);
        }
    }
    test_kpar2_bench(n, ka);
    test_nano_wave_n1_n2(n, ka);
    test_r2_pr4a(n, ka);

    dlclose(h);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_nemochonk_gpu_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("libr4d_nemochonk_gpu_test: ALL PASS\n");
    return 0;
}
