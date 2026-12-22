// Adapted from zzpanic/gguf-on-radiance v0.1.1 tests/rerank_ref_test.{cpp,py}
// (Apache-2.0). Keep the kernel-order reference and an independent double dot
// product in the same process. Device tests reuse the validated cases.
#pragma once
#include "q4g_rerank.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace rerank {
using namespace q4g_rr;

template <int T>
static void run(const std::vector<uint16_t>& x, const std::vector<uint8_t>& w, std::vector<int32_t>& idx,
                std::vector<float>& val, long long K, long long V, int R, int M, long long voff) {
    int lg = 0;
    while ((1 << lg) < R) ++lg;
    const int G = 256 >> lg;
    const long long rb = K / Blk<T>::QK * Blk<T>::BB;
    std::vector<float> red(256);
    for (int m = 0; m < M; ++m) {
        int sid[RMAX];
        float sval[RMAX];
        for (int c = 0; c < R; ++c) sid[c] = idx[(size_t)m * R + c];        /* read before any write */
        for (int tid = 0; tid < 256; ++tid) {
            const int g = tid >> (8 - lg), lane = tid & (G - 1);
            float acc = 0.f;
            if (g < R && in_rows(sid[g], voff, V)) {
                const uint8_t* row = w.data() + (sid[g] - voff) * rb;
                for (long long j = lane; j < K; j += G) {
                    const float p = bf16_to_f32(x[(size_t)m * K + j]) * row_elem<T>(row, (int)j);
                    acc = acc + p;
                }
            }
            red[tid] = acc;
        }
        for (int s = G >> 1; s > 0; s >>= 1) {
            std::vector<float> nxt = red;                                    /* one barrier step */
            for (int tid = 0; tid < 256; ++tid)
                if ((tid & (G - 1)) < s) nxt[tid] = red[tid] + red[tid + s];
            red.swap(nxt);
        }
        for (int c = 0; c < R; ++c) {
            if (in_rows(sid[c], voff, V)) {
                sval[c] = red[c * G];
            } else {
                sid[c] = -1;
                sval[c] = -std::numeric_limits<float>::infinity();
            }
        }
        sort_pairs(sid, sval, R);
        for (int c = 0; c < R; ++c) {
            idx[(size_t)m * R + c] = sid[c];
            val[(size_t)m * R + c] = sval[c];
        }
    }
}

struct Case {
    int k, v, r, m, offset, row_bytes;
    const char* kernel;
    std::vector<uint16_t> x;
    std::vector<uint8_t> w;
    std::vector<int32_t> input, ids;
    std::vector<float> values;

    [[noreturn]] void fail(const char* reason, int index) const {
        std::fprintf(stderr, "%s K=%d V=%d R=%d M=%d offset=%d index=%d: %s\n",
                     kernel, k, v, r, m, offset, index, reason);
        std::exit(1);
    }
};

// Generate the logical weights before encoding them. The double oracle never
// calls the plugin's block decoder, BF16 conversion, validity test or sort.
template<int T>
Case make_case(int k, int v, int r, int m, int offset = 0, std::vector<int32_t> ids = {}) {
    constexpr bool q6 = T == Q6_K;
    constexpr int qk = Blk<T>::QK, bytes = Blk<T>::BB;
    const int rb = k / qk * bytes;
    Case c{k, v, r, m, offset, rb, q6 ? "q4g_logit_rerank_q6_K" :
           T == Q5_K ? "q4g_logit_rerank_q5_K" : T == IQ4_XS ? "q4g_logit_rerank_iq4_xs" :
           "q4g_logit_rerank_q8_0",
           {}, {}, {}, {}, {}};
    std::mt19937 rng(7 + k + 17 * r + m);
    std::vector<float> x(m * k), w(v * k);
    for (float& a : x) {
        a = (int(rng() % 257) - 128) / 128.f; // exactly representable in BF16
        uint32_t bits;
        std::memcpy(&bits, &a, sizeof bits);
        c.x.push_back(uint16_t(bits >> 16));
    }
    c.w.resize(v * rb);
    for (int block = 0; block < v * k / qk; ++block) {
        auto* b = c.w.data() + block * bytes;
        const int mantissa = int(rng() % 1024);
        const uint16_t half = uint16_t((q6 ? 0x1000 : 0x1400) + mantissa);
        const float scale = (1.f + mantissa / 1024.f) / (q6 ? 2048.f : 1024.f);
        std::memcpy(b + (q6 ? 208 : 0), &half, 2);
        // Use exact binary scales so the independently generated reference
        // does not depend on rounding of a long float reduction.
        if constexpr (T == Q5_K || T == IQ4_XS) {
            const uint16_t d = 0x1400; // 1/1024
            std::memcpy(b, &d, 2);
            if constexpr (T == Q5_K) std::memcpy(b + 2, &d, 2);
            for (int g = 0; g < 8; ++g) {
                const int sc = int(rng() % 64), mn = int(rng() % 64);
                if constexpr (T == Q5_K) {
                    if (g < 4) {
                        b[4 + g] = uint8_t(sc);
                        b[8 + g] = uint8_t(mn);
                    } else {
                        b[g] |= uint8_t((sc >> 4) << 6);
                        b[g + 4] |= uint8_t((mn >> 4) << 6);
                        b[8 + g] = uint8_t((sc & 15) | ((mn & 15) << 4));
                    }
                } else {
                    b[2 + g / 4] |= uint8_t((sc >> 4) << (2 * (g % 4)));
                    b[4 + g / 2] |= uint8_t((sc & 15) << (4 * (g % 2)));
                }
                for (int j = 0; j < 32; ++j) {
                    const int code = int(rng() % (T == Q5_K ? 32 : 16));
                    int value;
                    if constexpr (T == Q5_K) {
                        b[48 + 32 * (g / 2) + j] |= uint8_t((code & 15) << (4 * (g % 2)));
                        b[16 + j] |= uint8_t((code >> 4) << g);
                        value = sc * code - mn;
                    } else {
                        constexpr int levels[] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
                        b[8 + 16 * g + j % 16] |= uint8_t(code << (4 * (j / 16)));
                        value = (sc - 32) * levels[code];
                    }
                    w[block * qk + 32 * g + j] = value / 1024.f;
                }
            }
            continue;
        }
        int sc = 1;
        for (int i = 0; i < qk; ++i) {
            int q;
            if constexpr (q6) {
                if (i % 16 == 0) {
                    sc = int(rng() % 121) - 60;
                    b[192 + i / 16] = uint8_t(sc);
                }
                const int code = int(rng() % 64);
                b[(i / 128) * 64 + i % 64] |= uint8_t((code & 15) << (4 * ((i / 64) % 2)));
                b[128 + (i / 128) * 32 + i % 32] |= uint8_t((code >> 4) << (2 * ((i / 32) % 4)));
                q = code - 32;
            } else {
                q = int(rng() % 256) - 128;
                b[2 + i] = uint8_t(q);
            }
            w[block * qk + i] = scale * sc * q;
        }
    }
    const bool tied = !ids.empty() && offset == 0;
    if (ids.empty()) {
        std::vector<int32_t> pool(v);
        std::iota(pool.begin(), pool.end(), offset);
        for (int t = 0; t < m; ++t) {
            std::shuffle(pool.begin(), pool.end(), rng);
            ids.insert(ids.end(), pool.begin(), pool.begin() + r);
        }
    } else if (tied) {
        // Equal scores for distinct ids, submitted in descending id order.
        std::copy_n(c.w.data() + 3 * rb, rb, c.w.data() + 10 * rb);
        std::copy_n(w.data() + 3 * k, k, w.data() + 10 * k);
    }
    c.input = c.ids = ids;
    c.values.resize(m * r);
    run<T>(c.x, c.w, c.ids, c.values, k, v, r, m, offset);

    for (int t = 0; t < m; ++t) {
        std::vector<int32_t> remaining(ids.begin() + t * r, ids.begin() + (t + 1) * r);
        for (auto& id : remaining)
            if (id < offset || id >= offset + v) id = -1;
        for (int i = t * r; i < (t + 1) * r; ++i) {
            const int id = c.ids[i];
            const float score = c.values[i];
            const auto it = std::find(remaining.begin(), remaining.end(), id);
            if (it == remaining.end()) c.fail("lost or unexpected candidate", i);
            remaining.erase(it);
            if (i > t * r && (score > c.values[i - 1] ||
                (score == c.values[i - 1] && id < c.ids[i - 1]))) c.fail("incorrect rank or tie", i);
            if (id == -1) {
                if (score != -std::numeric_limits<float>::infinity()) c.fail("incorrect pad", i);
                continue;
            }
            double dot = 0;
            for (int j = 0; j < k; ++j) dot += double(x[t * k + j]) * w[(id - offset) * k + j];
            if (!std::isfinite(score) || std::abs(score - dot) >= 5e-5 * std::max(1., std::abs(dot))) {
                std::fprintf(stderr, "id=%d got=%.9g expected=%.12g\n", id, score, dot);
                c.fail("double dot mismatch", i);
            }
        }
    }
    if (tied) {
        const auto lo = std::find(c.ids.begin(), c.ids.end(), 3);
        const auto hi = std::find(c.ids.begin(), c.ids.end(), 10);
        if (lo >= hi || hi == c.ids.end() || c.values[lo - c.ids.begin()] != c.values[hi - c.ids.begin()])
            c.fail("identical rows must tie with lower id first", 0);
    }
    return c;
}

template<int T, class Check>
void cases(Check check) {
    for (int k : {512, 2560}) {
        for (int r : {1, 5, 8, 32}) check(make_case<T>(k, 300, r, r == 5 ? 2 : 1));
        check(make_case<T>(k, 300, 8, 3));
    }
    check(make_case<T>(512, 64, 8, 1, 0, {10, 3, -1, 70, 5, 1003, 7, 2}));
    check(make_case<T>(512, 32, 4, 1, 32, {40, 5, 63, 64}));
    check(make_case<T>(512, 32, 5, 2, 32, {32, 63, 32, -1, 31, -1, 31, 0, 64, 90}));
}

template<class Check>
void all_cases(Check check) {
    cases<Q6_K>(check);
    cases<Q8_0>(check);
    cases<Q5_K>(check);
    cases<IQ4_XS>(check);
}
} // namespace rerank
