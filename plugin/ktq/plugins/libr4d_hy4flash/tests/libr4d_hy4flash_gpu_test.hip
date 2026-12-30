// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* Check INT8 index queries, cast plus top-k, sparse page selection and both
 * INT8 KV stores on the gfx12 device, including chained and unchained paths. */
#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <rad_plugin.h>

#include "r4d_row_i8_geom.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <thread>
#include <tuple>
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

uint64_t g_rng = 0xD1B54A32D192ED03ull;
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

void host_fwht_128(float* v) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const float a = v[j];
                const float b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
}

int64_t floor_mod(int64_t a, int64_t b) {
    const int64_t r = a % b;
    return r < 0 ? r + b : r;
}

int host_imrope_comp(int pair_idx, int sh, int sw) {
    if (pair_idx % 3 == 1 && pair_idx < 3 * sh) return 1;
    if (pair_idx % 3 == 2 && pair_idx < 3 * sw) return 2;
    return 0;
}

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T) + 64));
        if (n) HIPCHECK(hipMemset(ptr, 0, n * sizeof(T)));
    }
    explicit DevBuf(const std::vector<T>& h) : count(h.size()) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(h.size(), 1) * sizeof(T) + 64));
        if (!h.empty()) HIPCHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    ~DevBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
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

RadTensor mk_t_pitch2(void* data, uint32_t dt, int64_t d0, int64_t d1, int64_t s0) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = d0;
    t.shape[1] = d1;
    t.stride[0] = s0;
    t.stride[1] = 1;
    return t;
}



struct Hy4Kernels {
    void* handle = nullptr;
    const RadKernelInfo* dsa_query_i8 = nullptr;
    const RadKernelInfo* hy4_kv_store_i8 = nullptr;
    const RadKernelInfo* hy4_kv_store_streamed_i8 = nullptr;
    const RadKernelInfo* hy4_qsa_select_bf16 = nullptr;
    const RadKernelInfo* cast_rowtopk_f32 = nullptr;
};

Hy4Kernels load_plugin(const char* path) {
    Hy4Kernels k{};
    k.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!k.handle) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
        std::exit(2);
    }
    auto kc = reinterpret_cast<int (*)()>(dlsym(k.handle, "rad_kernel_count"));
    auto ka = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(k.handle, "rad_kernel_at"));
    auto ch = reinterpret_cast<int (*)(int)>(dlsym(k.handle, "rad_kernel_chain"));
    auto open_fn = reinterpret_cast<int (*)()>(dlsym(k.handle, "rad_plugin_open"));
    check(kc && ka && ch && open_fn, "required ABI symbols present");
    if (open_fn) check(open_fn() == RAD_OK, "rad_plugin_open == RAD_OK on gfx12");

    auto check_bind = [&](const RadKernelInfo* row, int idx, const char* name,
                          const RadKernelInfo*& dst, int expect_chain) {
        if (std::strcmp(row->name, name) == 0) {
            dst = row;
            check(ch(idx) == expect_chain, "rad_kernel_chain matches expected for kernel");
        }
    };

    const int n = kc ? kc() : 0;
    check(n == 5, "libr4d_hy4flash exposes five delta rows");
    int shadow_stock = 0;
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* row = ka(i);
        if (!row || !row->name) continue;
        if (std::strcmp(row->name, "dsa_score_fp8") == 0 ||
            std::strcmp(row->name, "engram_ids_i32") == 0 ||
            std::strcmp(row->name, "ihc_pre_bf16") == 0 ||
            std::strcmp(row->name, "hy4_host_embed_lookup_q") == 0 ||
            std::strcmp(row->name, "embed_lookup_q_bf16") == 0 ||
            std::strcmp(row->name, "ar_rmsnorm_ihc_junction_4rank_lane") == 0) {
            ++shadow_stock;
        }
        check_bind(row, i, "dsa_query_i8", k.dsa_query_i8, 0);
        check_bind(row, i, "hy4_kv_store_i8", k.hy4_kv_store_i8, 2);
        check_bind(row, i, "hy4_kv_store_streamed_i8", k.hy4_kv_store_streamed_i8, 2);
        check_bind(row, i, "hy4_qsa_select_bf16", k.hy4_qsa_select_bf16, 2);
        check_bind(row, i, "cast_rowtopk_f32", k.cast_rowtopk_f32, 2);
    }
    check(shadow_stock == 0, "no stock rows");
    check(k.dsa_query_i8 && k.hy4_kv_store_i8 && k.hy4_kv_store_streamed_i8 &&
          k.hy4_qsa_select_bf16 && k.cast_rowtopk_f32, "all five rows resolved");
    return k;
}


/* ================================================================ 2. moe_gather_inv_i8g */

void test_dsa_query_i8_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] dsa_query_i8 (standard [M, 128] + multi-head [T, 64*128] flatten)...\n");
    if (!hk.dsa_query_i8) return;
    struct Case { int T; int H; };
    const Case cases[] = { { 17, 1 }, { 6, 64 }, { 27, 64 } };
    for (const Case& c : cases) {
        const int M = c.T * c.H;
        std::vector<uint16_t> h_x((size_t)M * 128);
        for (auto& v : h_x) v = f2bf(rndf(-3.0f, 3.0f));
        std::vector<int8_t> ref_q((size_t)M * 128);
        std::vector<float> ref_s((size_t)M);
        for (int r = 0; r < M; ++r) {
            float v[128];
            for (int d = 0; d < 128; ++d) v[d] = bf2f(h_x[(size_t)r * 128 + d]);
            host_fwht_128(v);
            float am = 1e-4f;
            for (int d = 0; d < 128; ++d) {
                v[d] *= 0.08838834764831845f;
                am = std::max(am, std::fabs(v[d]));
            }
            const float sc = am * (1.0f / 127.0f);
            ref_s[(size_t)r] = sc;
            const float inv = 1.0f / sc;
            for (int d = 0; d < 128; ++d) {
                const float clamped = std::min(std::max(v[d] * inv, -127.0f), 127.0f);
                ref_q[(size_t)r * 128 + d] = (int8_t)std::lrintf(clamped);
            }
        }
        DevBuf<uint16_t> d_x(h_x);
        DevBuf<int8_t> d_q((size_t)M * 128), d_q_ch((size_t)M * 128);
        DevBuf<float> d_s((size_t)M), d_s_ch((size_t)M);
        RadTensor ts[] = {
            mk_t(d_x.ptr, RAD_BF16, { c.T, c.H * 128 }),
            mk_t(d_q.ptr, RAD_I8, { M, 128 }),
            mk_t(d_s.ptr, RAD_F32, { M, 1 }),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", 128), RAD_STR("dtype", "bf16"), RAD_INT("chain", 0) };
        RadArgs a{ ts, 3, ps, 4, nullptr, 0 };
        check(hk.dsa_query_i8->launch(&a, nullptr) == RAD_OK, "dsa_query_i8 launch ok");
        RadTensor ts_ch[] = {
            mk_t(d_x.ptr, RAD_BF16, { c.T, c.H * 128 }),
            mk_t(d_q_ch.ptr, RAD_I8, { M, 128 }),
            mk_t(d_s_ch.ptr, RAD_F32, { M, 1 }),
        };
        RadParam ps_ch[] = { RAD_INT("M", M), RAD_INT("n", 128), RAD_STR("dtype", "bf16"), RAD_INT("chain", 1) };
        RadArgs a_ch{ ts_ch, 3, ps_ch, 4, nullptr, 0 };
        check(hk.dsa_query_i8->launch(&a_ch, nullptr) == RAD_OK, "dsa_query_i8 chain=1 launch ok");
        HIPCHECK(hipDeviceSynchronize());
        auto got_q = d_q.to_host();
        auto got_s = d_s.to_host();
        check(got_q == d_q_ch.to_host() && got_s == d_s_ch.to_host(),
              "dsa_query_i8 chain=0 == chain=1 bit-exact");
        int max_qdiff = 0;
        float max_srel = 0.0f;
        for (int r = 0; r < M; ++r) {
            const float rel = std::fabs(got_s[(size_t)r] - ref_s[(size_t)r]) /
                              std::max(1e-6f, std::fabs(ref_s[(size_t)r]));
            if (rel > max_srel) max_srel = rel;
            for (int d = 0; d < 128; ++d) {
                const int diff = std::abs((int)got_q[(size_t)r * 128 + d] - (int)ref_q[(size_t)r * 128 + d]);
                if (diff > max_qdiff) max_qdiff = diff;
            }
        }
        check(max_qdiff <= 1 && max_srel < 1e-4f, "dsa_query_i8 matches CPU FWHT+i8 reference");
        std::printf("  ok dsa_query_i8 T=%d H=%d M=%d (max_qdiff=%d max_srel=%.2e)\n",
                    c.T, c.H, M, max_qdiff, max_srel);
    }
}


void test_cast_rowtopk_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] cast_rowtopk_f32 (M=1..16, R=8/24, chain parity + ref)...\n");
    for (auto [M, N, R] : {
             std::tuple<int,int,int>{1,  1024, 8},
             std::tuple<int,int,int>{8,  2048, 24},
         }) {
        std::vector<float> h_x((size_t)M * N);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = rndf(-10.0f, 10.0f);
        DevBuf<float> d_x(h_x);
        DevBuf<int32_t> d_i0((size_t)M * R), d_i1((size_t)M * R);
        DevBuf<float> d_v0((size_t)M * R), d_v1((size_t)M * R);

        RadParam ps_base[5] = {
            RAD_INT("M", M), RAD_INT("N", N), RAD_INT("R", R),
            RAD_STR("dtype", "f32"), RAD_INT("chain", 0),
        };
        RadArgs a_sc{ nullptr, 0, ps_base, 4, nullptr, 0 };
        const int64_t sb = hk.cast_rowtopk_f32->scratch ? hk.cast_rowtopk_f32->scratch(&a_sc) : 0;
        DevBuf<uint8_t> d_scr((size_t)std::max<int64_t>(sb, 64));

        for (int ch : { 0, 1 }) {
            RadTensor ts[3] = {
                mk_t(d_x.ptr, RAD_F32, { M, N }),
                mk_t(ch ? d_i1.ptr : d_i0.ptr, RAD_I32, { M, R }),
                mk_t(ch ? d_v1.ptr : d_v0.ptr, RAD_F32, { M, R }),
            };
            RadParam ps[5] = {
                RAD_INT("M", M), RAD_INT("N", N), RAD_INT("R", R),
                RAD_STR("dtype", "f32"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 3, ps, 5, sb > 0 ? d_scr.ptr : nullptr, std::max<int64_t>(sb, 0) };
            check(hk.cast_rowtopk_f32->launch(&a, nullptr) == RAD_OK,
                  "cast_rowtopk_f32 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        const auto i0 = d_i0.to_host(), i1 = d_i1.to_host();
        const auto v0 = d_v0.to_host(), v1 = d_v1.to_host();
        check(i0 == i1 && v0 == v1, "cast_rowtopk_f32 chain=0 == chain=1 bit-exact");

        /* Verify descending bf16-rounded top-R values against CPU sort. */
        bool ok_ref = true;
        for (int m = 0; m < M; ++m) {
            std::vector<std::pair<float, int>> row((size_t)N);
            for (int j = 0; j < N; ++j) row[(size_t)j] = { bf2f(f2bf(h_x[(size_t)m * N + j])), j };
            std::stable_sort(row.begin(), row.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (int r = 0; r < R; ++r) {
                if (i0[(size_t)m * R + r] != row[(size_t)r].second ||
                    v0[(size_t)m * R + r] != row[(size_t)r].first) {
                    ok_ref = false;
                }
            }
        }
        check(ok_ref, "cast_rowtopk_f32 matches CPU bf16-rounded top-R reference");
        std::printf("  ok cast_rowtopk_f32 M=%d N=%d R=%d\n", M, N, R);
    }
}

uint32_t host_qsa_key(float v, int page, bool sgn) {
    if (!sgn) {
        if (page < 0 || !(v > -1e30f)) return 0u;
        const float clamped = v > 0.0f ? v : 0.0f;
        uint32_t u = 0;
        std::memcpy(&u, &clamped, sizeof(u));
        return u + 1u;
    }
    if (page < 0 || !std::isfinite(v)) return 0u;
    uint32_t bits = 0;
    if (v != 0.0f) std::memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

void ref_qsa_select(
    const float* score, const int32_t* bt, const int32_t* nc, const int32_t* pos,
    const int32_t* cu, int M, int nb, int topk, int ratio, int nseq, bool sgn, int ownq,
    std::vector<int32_t>& sel_out, std::vector<int32_t>& nsel_out, std::vector<int32_t>& su_out)
{
    sel_out.assign((size_t)M * (topk + 1), -1);
    nsel_out.assign((size_t)M, 0);
    su_out.assign((size_t)M, 0);
    for (int m = 0; m < M; ++m) {
        int seq = 0;
        for (int s = 0; s < nseq; ++s) {
            if (m >= cu[s] && m < cu[s + 1]) { seq = s; break; }
        }
        const int p = pos[m];
        const int own_lim = (p + 1 - ownq) / ratio;
        const int n = std::min(std::min(nc[seq], nb), own_lim);
        const float* sc = score + (size_t)m * nb;
        const int32_t* tb = bt + (size_t)seq * nb;
        int32_t* ou = sel_out.data() + (size_t)m * (topk + 1);

        struct Entry { uint32_t key; int b; int32_t page; };
        std::vector<Entry> live;
        for (int b = 0; b < n; ++b) {
            const uint32_t k = host_qsa_key(sc[b], tb[b], sgn);
            if (k != 0u) live.push_back({ k, b, tb[b] });
        }
        int out = 0;
        if (n <= topk || (int)live.size() <= topk) {
            for (const auto& e : live) ou[out++] = e.page;
        } else {
            std::vector<Entry> sorted = live;
            std::sort(sorted.begin(), sorted.end(), [](const Entry& a, const Entry& b) {
                if (a.key != b.key) return a.key > b.key;
                return a.b < b.b;
            });
            const uint32_t T = sorted[(size_t)topk - 1].key;
            int n_hi = 0;
            for (const auto& e : live) {
                if (e.key > T) ou[n_hi++] = e.page;
            }
            const int need = topk - n_hi;
            int taken_eq = 0;
            for (const auto& e : live) {
                if (e.key == T && taken_eq < need) ou[n_hi + taken_eq++] = e.page;
            }
            out = topk;
        }
        const int32_t part = ownq ? (p / ratio < nb ? tb[p / ratio] : -1)
                                  : (n < nb && (p + 1) % ratio != 0 ? tb[n] : -1);
        if (part >= 0) ou[out++] = part;
        nsel_out[(size_t)m] = out;
        su_out[(size_t)m] = (out == 0) ? 0 : (out - 1) * ratio + (p % ratio) + 1;
    }
}

void test_qsa_select_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] hy4_qsa_select_bf16 (signed/unsigned, own=0/1, chain parity, wide M=65)...\n");
    struct Case { int M, nseq, nb, topk, ratio, sgn, own; };
    const Case cases[] = {
        { 4,  2, 24, 6, 4, 1, 1 },
        { 4,  2, 24, 6, 4, 0, 0 },
        { 65, 1, 40, 8, 4, 1, 1 },
    };
    for (const Case& c : cases) {
        std::vector<float> score((size_t)c.M * c.nb);
        for (int m = 0; m < c.M; ++m) {
            for (int b = 0; b < c.nb; ++b) {
                score[(size_t)m * c.nb + b] = c.sgn ? rndf(-3.0f, 3.0f) : rndf(0.0f, 4.0f);
            }
            /* Inject exact ties and -inf sentinel to exercise deterministic tie-breaking. */
            if (c.nb >= 10) {
                score[(size_t)m * c.nb + 2] = 1.5f;
                score[(size_t)m * c.nb + 5] = 1.5f;
                score[(size_t)m * c.nb + 8] = 1.5f;
                score[(size_t)m * c.nb + 3] = -INFINITY;
            }
        }
        std::vector<int32_t> bt((size_t)c.nseq * c.nb);
        for (int s = 0; s < c.nseq; ++s) {
            for (int b = 0; b < c.nb; ++b) {
                bt[(size_t)s * c.nb + b] = (b == 6) ? -1 : (100 * s + b + 1);
            }
        }
        std::vector<int32_t> nc(c.nseq, c.nb);
        std::vector<int32_t> cu(c.nseq + 1, 0);
        if (c.nseq == 2) {
            cu = { 0, 2, c.M };
            nc = { 20, 22 };
        } else {
            cu = { 0, c.M };
            nc = { c.nb };
        }
        std::vector<int32_t> pos(c.M);
        for (int m = 0; m < c.M; ++m) {
            if (c.M == 4) {
                /* Mix block boundary ((p+1)%4 == 0 -> p=31, 63) and mid-block (p=30, 50). */
                const int preset[4] = { 31, 30, 63, 50 };
                pos[m] = preset[m];
            } else {
                pos[m] = (m < 4) ? (4 * m + 2) : (c.nb * c.ratio - 1 - (m % 8));
            }
        }

        std::vector<int32_t> ref_sel, ref_nsel, ref_su;
        ref_qsa_select(score.data(), bt.data(), nc.data(), pos.data(), cu.data(),
                       c.M, c.nb, c.topk, c.ratio, c.nseq, c.sgn != 0, c.own,
                       ref_sel, ref_nsel, ref_su);

        DevBuf<float> d_sc(score);
        DevBuf<int32_t> d_bt(bt), d_nc(nc), d_pos(pos), d_cu(cu);
        DevBuf<int32_t> d_sel0((size_t)c.M * (c.topk + 1)), d_sel1((size_t)c.M * (c.topk + 1));
        DevBuf<int32_t> d_ns0(c.M), d_ns1(c.M), d_su0(c.M), d_su1(c.M);

        for (int ch : { 0, 1 }) {
            RadTensor ts[8] = {
                mk_t(d_sc.ptr, RAD_F32, { c.M, c.nb }),
                mk_t(d_bt.ptr, RAD_I32, { c.nseq, c.nb }),
                mk_t(d_nc.ptr, RAD_I32, { c.nseq }),
                mk_t(d_pos.ptr, RAD_I32, { c.M }),
                mk_t(d_cu.ptr, RAD_I32, { c.nseq + 1 }),
                mk_t(ch ? d_sel1.ptr : d_sel0.ptr, RAD_I32, { c.M, c.topk + 1 }),
                mk_t(ch ? d_ns1.ptr : d_ns0.ptr, RAD_I32, { c.M }),
                mk_t(ch ? d_su1.ptr : d_su0.ptr, RAD_I32, { c.M }),
            };
            RadParam ps[] = {
                RAD_INT("M", c.M), RAD_INT("blocks", c.nb), RAD_INT("topk", c.topk),
                RAD_INT("ratio", c.ratio), RAD_INT("seqs", c.nseq),
                RAD_INT("signed", c.sgn), RAD_INT("own", c.own), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 8, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
            check(hk.hy4_qsa_select_bf16->launch(&a, nullptr) == RAD_OK,
                  "hy4_qsa_select_bf16 launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());

        const auto sel0 = d_sel0.to_host(), sel1 = d_sel1.to_host();
        const auto ns0 = d_ns0.to_host(), ns1 = d_ns1.to_host();
        const auto su0 = d_su0.to_host(), su1 = d_su1.to_host();
        check(sel0 == sel1 && ns0 == ns1 && su0 == su1,
              "hy4_qsa_select_bf16 chain=0 == chain=1 bit-exact");
        check(sel0 == ref_sel && ns0 == ref_nsel && su0 == ref_su,
              "hy4_qsa_select_bf16 matches CPU reference");
        std::printf("  ok hy4_qsa_select_bf16 M=%d nb=%d topk=%d sgn=%d own=%d\n",
                    c.M, c.nb, c.topk, c.sgn, c.own);
    }
}

void ref_row_i8_encode(const uint16_t* k_row, const uint16_t* v_row, int hd, int L, int R,
                       uint8_t* dst) {
    float* scs = (float*)(dst + r4d_row_i8::scales_offset(L));
    auto col_bf = [&](int c) -> uint16_t { return c < hd ? k_row[c] : v_row[c - hd]; };
    for (int b = 0; b < L / 128; ++b) {
        float v[128];
        for (int j = 0; j < 128; ++j) v[j] = bf2f(col_bf(b * 128 + j));
        host_fwht_128(v);
        float amax = 0.0f;
        for (int j = 0; j < 128; ++j) amax = std::max(amax, std::fabs(v[j]));
        if (amax > 0.0f) {
            const float qsc = amax * (1.0f / 127.0f);
            scs[b] = qsc * r4d_row_i8::kRotScale;
            for (int j = 0; j < 128; ++j) {
                const float q = std::min(std::max(v[j] / qsc, -127.0f), 127.0f);
                dst[b * 128 + j] = (uint8_t)(int8_t)(int)std::nearbyintf(q);
            }
        } else {
            scs[b] = 1.0f;
            std::memset(dst + b * 128, 0, 128);
        }
    }
    uint16_t* rope = (uint16_t*)(dst + r4d_row_i8::rope_offset(L));
    for (int i = 0; i < R; ++i) rope[i] = col_bf(L + i);
}

void test_hy4_kv_store_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] hy4_kv_store_i8 + hy4_kv_store_streamed_i8 (chain parity + ref)...\n");
    constexpr int M = 5, hd = 288, R = 64, L = 2 * hd - R, bs = 16, n_blocks = 3;
    const int rb = r4d_row_i8::row_bytes(L, R);
    std::vector<uint16_t> h_k((size_t)M * hd), h_v((size_t)M * hd);
    for (auto& x : h_k) x = f2bf(rndf(-1.2f, 1.2f));
    for (auto& x : h_v) x = f2bf(rndf(-1.2f, 1.2f));
    const std::vector<int32_t> slots = { 0, 17, -1, 31, 32 };

    std::vector<uint8_t> ref_kv((size_t)n_blocks * bs * rb, 0);
    for (int t = 0; t < M; ++t) {
        if (slots[t] < 0) continue;
        const size_t dst_off = (size_t)slots[t] * rb;
        ref_row_i8_encode(h_k.data() + (size_t)t * hd, h_v.data() + (size_t)t * hd,
                          hd, L, R, ref_kv.data() + dst_off);
    }

    DevBuf<uint16_t> d_k(h_k), d_v(h_v);
    DevBuf<int32_t> d_sl(slots);
    DevBuf<uint8_t> d_kv0((size_t)n_blocks * bs * rb), d_kv1((size_t)n_blocks * bs * rb);

    for (int ch : { 0, 1 }) {
        RadTensor ts[4] = {
            mk_t(d_k.ptr, RAD_BF16, { M, 1, hd }),
            mk_t(d_v.ptr, RAD_BF16, { M, 1, hd }),
            mk_t(d_sl.ptr, RAD_I32, { M }),
            mk_t(ch ? d_kv1.ptr : d_kv0.ptr, RAD_I8, { n_blocks, 1, bs, rb }),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("head_dim", hd), RAD_INT("n_head_kv", 1),
            RAD_INT("block_size", bs), RAD_STR("kv_dtype", "i8"), RAD_INT("rope_dim", R),
            RAD_INT("chain", ch),
        };
        RadArgs a{ ts, 4, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
        check(hk.hy4_kv_store_i8->launch(&a, nullptr) == RAD_OK, "hy4_kv_store_i8 launch ok");
    }
    HIPCHECK(hipDeviceSynchronize());

    const auto kv0 = d_kv0.to_host(), kv1 = d_kv1.to_host();
    check(kv0 == kv1, "hy4_kv_store_i8 chain=0 == chain=1 bit-exact");
    int max_cdiff = 0;
    float max_sdiff = 0.0f;
    bool rope_exact = true;
    for (int t = 0; t < M; ++t) {
        if (slots[t] < 0) continue;
        const size_t base = (size_t)slots[t] * rb;
        for (int d = 0; d < L; ++d) {
            max_cdiff = std::max(max_cdiff, std::abs((int)(int8_t)kv0[base + d] -
                                                     (int)(int8_t)ref_kv[base + d]));
        }
        const float* got_s = (const float*)(kv0.data() + base + r4d_row_i8::scales_offset(L));
        const float* ref_s = (const float*)(ref_kv.data() + base + r4d_row_i8::scales_offset(L));
        for (int b = 0; b < L / 128; ++b)
            max_sdiff = std::max(max_sdiff, std::fabs(got_s[b] - ref_s[b]));
        if (std::memcmp(kv0.data() + base + r4d_row_i8::rope_offset(L),
                        ref_kv.data() + base + r4d_row_i8::rope_offset(L),
                        (size_t)R * sizeof(uint16_t)) != 0) {
            rope_exact = false;
        }
    }
    check(max_cdiff <= 2 && max_sdiff <= 1e-4f && rope_exact,
          "hy4_kv_store_i8 matches CPU FWHT+i8+rope reference");
    std::printf("  ok hy4_kv_store_i8 M=%d cdiff=%d sdiff=%.2e\n", M, max_cdiff, max_sdiff);

    /* Streamed twin: 3 logical host blocks, 2 device ring slots (blk 0 -> ring 1, blk 1 -> -1, blk 2 -> ring 0). */
    constexpr int ring_slots = 2;
    const std::vector<int32_t> res = { 1, -1, 0 };
    const size_t brow = (size_t)bs * rb;
    DevBuf<int32_t> d_res(res);
    DevBuf<uint8_t> d_rk0((size_t)ring_slots * brow), d_rk1((size_t)ring_slots * brow);
    DevBuf<uint8_t> d_hm0((size_t)n_blocks * brow), d_hm1((size_t)n_blocks * brow);

    for (int ch : { 0, 1 }) {
        RadTensor ts[6] = {
            mk_t(d_k.ptr, RAD_BF16, { M, 1, hd }),
            mk_t(d_v.ptr, RAD_BF16, { M, 1, hd }),
            mk_t(d_sl.ptr, RAD_I32, { M }),
            mk_t(ch ? d_rk1.ptr : d_rk0.ptr, RAD_I8, { ring_slots, 1, bs, rb }),
            mk_t(d_res.ptr, RAD_I32, { n_blocks }),
            mk_t(ch ? d_hm1.ptr : d_hm0.ptr, RAD_U8, { n_blocks, (int64_t)brow }),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("head_dim", hd), RAD_INT("n_head_kv", 1),
            RAD_INT("block_size", bs), RAD_STR("kv_dtype", "i8"), RAD_INT("rope_dim", R),
            RAD_INT("chain", ch),
        };
        RadArgs a{ ts, 6, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
        check(hk.hy4_kv_store_streamed_i8->launch(&a, nullptr) == RAD_OK,
              "hy4_kv_store_streamed_i8 launch ok");
    }
    HIPCHECK(hipDeviceSynchronize());

    const auto rk0 = d_rk0.to_host(), rk1 = d_rk1.to_host();
    const auto hm0 = d_hm0.to_host(), hm1 = d_hm1.to_host();
    check(rk0 == rk1 && hm0 == hm1, "hy4_kv_store_streamed_i8 chain=0 == chain=1 bit-exact");
    check(hm0 == kv0, "hy4_kv_store_streamed_i8 host mirror matches non-streamed bit-for-bit");
    check(std::memcmp(rk0.data() + 1 * brow, kv0.data() + 0 * brow, brow) == 0 &&
          std::memcmp(rk0.data() + 0 * brow, kv0.data() + 2 * brow, brow) == 0,
          "hy4_kv_store_streamed_i8 ring slots match resident blocks");

    /* 7-operand slot_block claim: blk 0 (off=0) and blk 1 (off=0) claim identity slots 0 and 1. */
    const std::vector<int32_t> claim_slots = { 0, 1, -1, 16, 17 };
    DevBuf<int32_t> d_csl(claim_slots);
    DevBuf<int32_t> d_cres(std::vector<int32_t>(n_blocks, -1));
    DevBuf<int32_t> d_csb(std::vector<int32_t>(ring_slots, -1));
    DevBuf<uint8_t> d_crk((size_t)ring_slots * brow), d_chm((size_t)n_blocks * brow);
    {
        RadTensor ts[7] = {
            mk_t(d_k.ptr, RAD_BF16, { M, 1, hd }),
            mk_t(d_v.ptr, RAD_BF16, { M, 1, hd }),
            mk_t(d_csl.ptr, RAD_I32, { M }),
            mk_t(d_crk.ptr, RAD_I8, { ring_slots, 1, bs, rb }),
            mk_t(d_cres.ptr, RAD_I32, { n_blocks }),
            mk_t(d_chm.ptr, RAD_U8, { n_blocks, (int64_t)brow }),
            mk_t(d_csb.ptr, RAD_I32, { ring_slots }),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("head_dim", hd), RAD_INT("n_head_kv", 1),
            RAD_INT("block_size", bs), RAD_STR("kv_dtype", "i8"), RAD_INT("rope_dim", R),
            RAD_INT("chain", 1),
        };
        RadArgs a{ ts, 7, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
        check(hk.hy4_kv_store_streamed_i8->launch(&a, nullptr) == RAD_OK,
              "hy4_kv_store_streamed_i8 7-opd slot_block claim launch ok");
    }
    HIPCHECK(hipDeviceSynchronize());
    const auto cres = d_cres.to_host(), csb = d_csb.to_host();
    check(cres[0] == 0 && cres[1] == 1 && cres[2] == -1 && csb[0] == 0 && csb[1] == 1,
          "hy4_kv_store_streamed_i8 slot_block claims identity slots 0 and 1");
    std::printf("  ok hy4_kv_store_streamed_i8 host mirror + ring residency + slot_block claim parity\n");
}

void test_refusals(const Hy4Kernels& hk) {
    std::printf("[GPU] libr4d_hy4flash launch-shim refusals...\n");
    RadArgs empty{};
    check(hk.dsa_query_i8->launch(&empty, nullptr) == RAD_E_INVAL, "dsa_query_i8 empty args refused");
    check(hk.hy4_kv_store_i8->launch(&empty, nullptr) == RAD_E_INVAL, "hy4_kv_store_i8 empty args refused");
    check(hk.hy4_kv_store_streamed_i8->launch(&empty, nullptr) == RAD_E_INVAL, "hy4_kv_store_streamed_i8 empty args refused");
    check(hk.hy4_qsa_select_bf16->launch(&empty, nullptr) == RAD_E_INVAL, "hy4_qsa_select_bf16 empty args refused");
    const int cast_rc = hk.cast_rowtopk_f32->launch(&empty, nullptr);
    check(cast_rc == RAD_E_INVAL || cast_rc == RAD_E_SHAPE, "cast_rowtopk_f32 empty args refused");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_hy4flash.so\n", argv[0]);
        return 2;
    }

    int ndev = 0;
    HIPCHECK(hipGetDeviceCount(&ndev));
    if (ndev <= 0) {
        std::fprintf(stderr, "No HIP devices visible\n");
        return 2;
    }
    hipDeviceProp_t prop{};
    HIPCHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (%s)\n", prop.name, prop.gcnArchName);

    const Hy4Kernels hk = load_plugin(argv[1]);
    test_dsa_query_i8_suite(hk);
    test_cast_rowtopk_suite(hk);
    test_qsa_select_suite(hk);
    test_hy4_kv_store_suite(hk);
    test_refusals(hk);

    dlclose(hk.handle);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_hy4flash_gpu_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("libr4d_hy4flash_gpu_test: all checks passed\n");
    return 0;
}
