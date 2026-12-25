// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* heph_args_test.cpp -- the argument side of libr4d_heph without a card: launches as the core makes them (M = the upper bound of the row band, operands cut to the step's rows), for every
 * number of rows to 130 and some above in bands that end on, just above and far above it, both ops, half and whole expert widths. The launchers are replaced by a record of what they are given. */
#include "heph_dev.h"
#include "rad_plugin.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

static HephMeta g_m; static int g_calls = 0, g_kind = 0;      /* kind: 1 up, 2 down, 3 up prefill, 4 down prefill */
static int took(int kind, const HephMeta& m) { g_m = m; g_kind = kind; ++g_calls; return RAD_OK; }
int heph_launch_up(const uint16_t* x, const int32_t*, const int32_t*, uint8_t*, float*, const HephMeta& m, bool, void*) { return x ? took(1, m) : RAD_E_INVAL; }
int heph_launch_down(const uint8_t*, const float*, const int32_t*, const int32_t*, uint16_t*, const HephMeta& m, bool, void*) { return took(2, m); }
int heph_launch_prefill(bool up, const uint8_t* a, const float*, const int32_t*, const int32_t*, void*, float*, const HephMeta& m, void*) { return a ? took(up ? 3 : 4, m) : RAD_E_INVAL; }
extern "C" const RadKernelInfo* rad_kernel_at(int i);

alignas(256) static char mem[256];
static RadTensor tensor(uint32_t dt, std::initializer_list<int64_t> s) { RadTensor t{}; t.data = mem; t.dtype = dt; t.rank = (uint32_t)s.size(); int i = 0; for (int64_t x : s) t.shape[i++] = x; int64_t a = 1; for (int k = (int)t.rank - 1; k >= 0; --k) { t.stride[k] = a; a *= t.shape[k]; } return t; }

/* slots: the length of `sorted` */
static int launch(bool up, int rows, int band, int F, int slots) {
    const int ne = 512, tk = 10, r4 = 12, N = up ? F : 768, K = up ? 768 : F, T = rows * tk, w0 = up ? (int)HEPH_UP_W0 : (int)HEPH_DN_W0;
    std::vector<RadTensor> t(up ? (int)HEPH_UP_N : (int)HEPH_DN_N);
    if (up) {
        if (rows <= HEPH_X_ROWS) t[HEPH_UP_X] = tensor(RAD_BF16, { rows, K }); else { t[HEPH_UP_A] = tensor(RAD_F8E4M3, { rows, K }); t[HEPH_UP_AS] = tensor(RAD_F32, { rows, K / 32 }); }
        t[HEPH_UP_Q] = tensor(RAD_F8E4M3, { T, N }); t[HEPH_UP_S] = tensor(RAD_F32, { T, N / 32 });
    } else { t[HEPH_DN_A] = tensor(RAD_F8E4M3, { T, K }); t[HEPH_DN_AS] = tensor(RAD_F32, { T, K / 32 }); t[HEPH_DN_Y] = tensor(RAD_BF16, { T, N }); }
    t[up ? (int)HEPH_UP_SORTED : (int)HEPH_DN_SORTED] = tensor(RAD_I32, { slots }); t[up ? (int)HEPH_UP_OFFSET : (int)HEPH_DN_OFFSET] = tensor(RAD_I32, { ne + 1 });
    for (int b = 0; b < HEPH_TABLES; ++b) { t[w0 + 2 * b] = tensor(RAD_U32, { ne / HEPH_TABLES, N, heph_row_words(K, r4) }); t[w0 + 2 * b + 1] = tensor(RAD_U8, { ne / HEPH_TABLES, N, heph_exp_bytes(K) }); t[w0 + 2 * b].stride[0] = t[w0 + 2 * b + 1].stride[0] = 0; }
    std::vector<RadParam> p = { RAD_INT("M", band), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("n_expert", ne), RAD_INT("top_k", tk), RAD_INT("ring", up ? HEPH_UP_RING : HEPH_DOWN_RING), RAD_F64("limit", 16), RAD_INT("round", 1), RAD_INT("chain", 1) };
    static const char* const kR4[HEPH_TABLES] = { "r4", "r4_1", "r4_2", "r4_3", "r4_4", "r4_5", "r4_6", "r4_7" }; for (const char* k : kR4) p.push_back(RAD_INT(k, r4));
    RadArgs a{}; a.t = t.data(); a.n_t = (int)t.size(); a.p = p.data(); a.n_p = (int)p.size(); g_calls = 0;
    return rad_kernel_at(up ? 0 : 1)->launch(&a, nullptr);
}

int main() {
    long n = 0, bad = 0; std::vector<int> rows; for (int m = 1; m <= 130; ++m) rows.push_back(m); for (int m : { 300, 2048, 4096 }) rows.push_back(m);
    for (int up = 0; up < 2; ++up) for (int F : { 2048, 4096 }) for (int m : rows) for (int band : { m, m + 1, 16, 64, 4096 }) {
        if (band < m) continue;
        const int rc = launch(up, m, band, F, m * 10), kind = m <= HEPH_X_ROWS ? (up ? 1 : 2) : (up ? 3 : 4); ++n;
        const bool ok = rc == RAD_OK && g_calls == 1 && g_kind == kind && g_m.M == m && g_m.T == m * 10 && g_m.N == (up ? F : 768) && g_m.K == (up ? 768 : F);
        if (!ok && ++bad <= 5) std::fprintf(stderr, "%s, width %d, %d rows in the band to %d: rc %d, kernel %d (expected %d), M %d, T %d\n", up ? "up" : "down", F, m, band, rc, g_kind, kind, g_m.M, g_m.T);
    }
    for (int up = 0; up < 2; ++up) { n += 2; bad += launch(up, 17, 16, 2048, 170) == RAD_OK; bad += launch(up, 4, 16, 2048, 39) == RAD_OK; }      /* more rows than the band; not top_k a row */
    std::printf("%s: %ld launches, %ld wrong\n", bad ? "FAIL" : "PASS", n, bad); return bad != 0;
}
