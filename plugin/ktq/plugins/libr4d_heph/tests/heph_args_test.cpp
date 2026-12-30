// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* heph_args_test.cpp -- the argument side of ktqi_heph without a card: launches as the core makes them (M = the upper bound of the row band, operands cut to the step's rows), for every
 * number of rows to 130 and some above in bands that end on, just above and far above it, both ops, whole, half and quarter expert widths. And the down op's layout hook: the exponents of a quarter come out of the segment they lie in. The launchers are replaced by a record of what they are given. */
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
extern "C" const RadPluginInfo* rad_plugin_info(void);

alignas(256) static char mem[256];
static RadTensor tensor(uint32_t dt, std::initializer_list<int64_t> s) { RadTensor t{}; t.data = mem; t.dtype = dt; t.rank = (uint32_t)s.size(); int i = 0; for (int64_t x : s) t.shape[i++] = x; int64_t a = 1; for (int k = (int)t.rank - 1; k >= 0; --k) { t.stride[k] = a; a *= t.shape[k]; } return t; }

/* slots: the length of `sorted`. relaid: the exponents as the core describes them to a launch when the layout hook has cut them: in their declared shape, the segment's */
static int launch(bool up, int rows, int band, int F, int slots, bool relaid = false, int D = 768, int src_F = HEPH_SEG) {
    const int ne = 512, tk = 10, r4 = 12, N = up ? F : D, K = up ? D : F, T = rows * tk, w0 = up ? (int)HEPH_UP_W0 : (int)HEPH_DN_W0;
    std::vector<RadTensor> t(up ? (int)HEPH_UP_N : (int)HEPH_DN_N);
    if (up) {
        if (rows <= HEPH_X_ROWS) t[HEPH_UP_X] = tensor(RAD_BF16, { rows, K }); else { t[HEPH_UP_A] = tensor(RAD_F8E4M3, { rows, K }); t[HEPH_UP_AS] = tensor(RAD_F32, { rows, K / 32 }); }
        t[HEPH_UP_Q] = tensor(RAD_F8E4M3, { T, N }); t[HEPH_UP_S] = tensor(RAD_F32, { T, N / 32 });
    } else { t[HEPH_DN_A] = tensor(RAD_F8E4M3, { T, K }); t[HEPH_DN_AS] = tensor(RAD_F32, { T, K / 32 }); t[HEPH_DN_Y] = tensor(RAD_BF16, { T, N }); }
    t[up ? (int)HEPH_UP_SORTED : (int)HEPH_DN_SORTED] = tensor(RAD_I32, { slots }); t[up ? (int)HEPH_UP_OFFSET : (int)HEPH_DN_OFFSET] = tensor(RAD_I32, { ne + 1 });
    for (int b = 0; b < HEPH_TABLES; ++b) { t[w0 + 2 * b] = tensor(RAD_U32, { ne / HEPH_TABLES, N, heph_row_words(K, r4) }); t[w0 + 2 * b + 1] = tensor(RAD_U8, { ne / HEPH_TABLES, N, heph_exp_bytes(K) }); if (relaid) t[w0 + 2 * b + 1] = tensor(RAD_U8, { ne / HEPH_TABLES, N, heph_exp_bytes(src_F) }); t[w0 + 2 * b].stride[0] = t[w0 + 2 * b + 1].stride[0] = 0; }
    std::vector<RadParam> p = { RAD_INT("M", band), RAD_INT("N", N), RAD_INT("K", K), RAD_INT("n_expert", ne), RAD_INT("top_k", tk), RAD_INT("ring", up ? HEPH_UP_RING : HEPH_DOWN_RING), RAD_F64("limit", 16), RAD_INT("round", 1), RAD_INT("chain", 1) };
    static const char* const kR4[HEPH_TABLES] = { "r4", "r4_1", "r4_2", "r4_3", "r4_4", "r4_5", "r4_6", "r4_7" }; for (const char* k : kR4) p.push_back(RAD_INT(k, r4));
    RadArgs a{}; a.t = t.data(); a.n_t = (int)t.size(); a.p = p.data(); a.n_p = (int)p.size(); g_calls = 0;
    return rad_kernel_at(up ? 0 : 1)->launch(&a, nullptr);
}

/* what the loader does for a quarter of a weight of 4096 columns and straddling slices of 7168 columns */
static int64_t pieces() {
    enum { R = 768, C = 4096 };
    static uint8_t e8[R * C / 32], ex[R * 34], seg[R * 17], got[R * 9], want[R * 9];
    int64_t bad = 0; RadEncoding enc;
    for (int i = 0; i < R * C / 32; ++i) e8[i] = (uint8_t)(100 + (i * 7 + i / 5) % 4);
    if (heph_pack_exps(R, C, e8, ex) || heph_encoding_make(12, 2, R, C, &enc) != RAD_OK) return 1;
    int sel = -1, lab = -1; for (int i = 0; i < (int)enc.n_planes; ++i) { if (!std::strcmp(enc.plane[i].role, "exps")) sel = i; if (!std::strcmp(enc.plane[i].role, "labels")) lab = i; }
    const RadKernelInfo* k = rad_kernel_at(1);
    for (int rank = 0; rank < 4; ++rank) {
        const int c0 = rank * 1024;
        for (int r = 0; r < R; ++r) std::memcpy(seg + r * 17, ex + r * 34 + c0 / 2048 * 17, 17);
        RadTensor t = tensor(RAD_U8, { R, 17 }); t.data = seg; RadLayout l{};
        const RadParam p[] = { RAD_INT("K", 1024), RAD_INT("col", c0 % 2048) }, off[] = { RAD_INT("K", 1024), RAD_INT("col", 512) }, half[] = { RAD_INT("K", 2048) };
        bad += k->layout(p, 2, HEPH_DN_W0 + 5, &enc, &sel, &t, 1, &l) != RAD_OK || l.shape[0] != R || l.shape[1] != 9 || l.bytes != R * 9;
        bad += k->relayout(p, 2, HEPH_DN_W0 + 5, &enc, &sel, &t, 1, got, sizeof got) != RAD_OK || heph_exps_slice(R, C, c0, 1024, ex, want) || std::memcmp(got, want, sizeof got);
        bad += k->layout(p, 2, HEPH_DN_W0 + 4, &enc, &lab, &t, 1, &l) != RAD_E_UNSUPPORTED;      /* labels, and exponents of whole segments, stay as they are */
        bad += k->layout(half, 1, HEPH_DN_W0 + 5, &enc, &sel, &t, 1, &l) != RAD_E_UNSUPPORTED;
        bad += k->layout(off, 2, HEPH_DN_W0 + 5, &enc, &sel, &t, 1, &l) != RAD_E_SHAPE;
    }
    /* Flash-422B 7168 straddling slices across 2048 segment boundaries with jumped segment bases (e.g. 90 vs 140 vs 255). */
    enum { RF = 32, CF = 7168 };
    std::vector<uint8_t> fe8(RF * CF / 32), fex(RF * 60);
    for (int r = 0; r < RF; ++r)
        for (int g = 0; g < CF / 32; ++g) {
            const int fseg = g / 64;
            const int B = (fseg == 3 && r == 7) ? 255 : (80 + 25 * fseg);
            fe8[r * (CF / 32) + g] = (uint8_t)(B == 255 ? 255 : B - (g % 4));
        }
    RadEncoding fenc{};
    if (heph_pack_exps(RF, CF, fe8.data(), fex.data()) || heph_encoding_make(12, 2, RF, CF, &fenc) != RAD_OK) return bad + 1;
    RadTensor ft = tensor(RAD_U8, { RF, 60 }); ft.data = fex.data();
    for (int ws : { 2, 4, 8 }) {
        const int K = CF / ws, want_eb = (int)heph_dev_exp_bytes(K), dseg = (int)heph_dev_seg(K);
        for (int rank = 0; rank < ws; ++rank) {
            const int c0 = rank * K;
            const RadParam fp[] = { RAD_INT("K", K), RAD_INT("col", c0) };
            RadLayout fl{};
            std::vector<uint8_t> fgot(RF * want_eb);
            if (k->layout(fp, 2, HEPH_DN_W0 + 1, &fenc, &sel, &ft, 1, &fl) != RAD_OK || fl.shape[1] != want_eb) { ++bad; continue; }
            if (k->relayout(fp, 2, HEPH_DN_W0 + 1, &fenc, &sel, &ft, 1, fgot.data(), (int64_t)fgot.size()) != RAD_OK) { ++bad; continue; }
            for (int r = 0; r < RF; ++r)
                for (int g = 0; g < K / 32; ++g) {
                    const uint8_t* sp = &fgot[r * want_eb + (g / (dseg / 32)) * (1 + dseg / 128)];
                    const int j = g % (dseg / 32);
                    const uint8_t dec = (uint8_t)(sp[0] - ((sp[1 + j / 4] >> (2 * (j % 4))) & 3));
                    if (dec != fe8[r * (CF / 32) + c0 / 32 + g]) ++bad;
                }
        }
    }
    return bad;
}

int main() {
    if (std::strcmp(rad_plugin_info()->name, "libr4d_heph")) { std::fprintf(stderr, "FAIL: the plugin's name is not its file's: %s\n", rad_plugin_info()->name); return 1; }
    int64_t n = 0, bad = 0; std::vector<int> rows; for (int m = 1; m <= 130; ++m) rows.push_back(m); for (int m : { 300, 2048, 4096 }) rows.push_back(m);
    for (int up = 0; up < 2; ++up) for (int F : { 1024, 2048, 4096 }) for (int m : rows) for (int band : { m, m + 1, 16, 64, 4096 }) {
        if (band < m) continue;
        const int rc = launch(up, m, band, F, m * 10), kind = m <= HEPH_X_ROWS ? (up ? 1 : 2) : (up ? 3 : 4); ++n;
        const bool ok = rc == RAD_OK && g_calls == 1 && g_kind == kind && g_m.M == m && g_m.T == m * 10 && g_m.N == (up ? F : 768) && g_m.K == (up ? 768 : F);
        if (!ok && ++bad <= 5) std::fprintf(stderr, "%s, width %d, %d rows in the band to %d: rc %d, kernel %d (expected %d), M %d, T %d\n", up ? "up" : "down", F, m, band, rc, g_kind, kind, g_m.M, g_m.T);
    }
    for (int up = 0; up < 2; ++up) for (int F : { 896, 1792, 3584, 7168 }) for (int m : { 1, 8, 32, 64, 65, 300, 2048 }) {
        const int rc = launch(up, m, 4096, F, m * 10, false, 1536), kind = m <= HEPH_X_ROWS ? (up ? 1 : 2) : (up ? 3 : 4); ++n;
        const bool ok = rc == RAD_OK && g_calls == 1 && g_kind == kind && g_m.N == (up ? F : 1536) && g_m.K == (up ? 1536 : F);
        if (!ok && ++bad <= 5) std::fprintf(stderr, "flash %s, width %d, %d rows: rc %d\n", up ? "up" : "down", F, m, rc);
    }
    for (int up = 0; up < 2; ++up) { n += 2; bad += launch(up, 17, 16, 2048, 170) == RAD_OK; bad += launch(up, 4, 16, 2048, 39) == RAD_OK; }      /* more rows than the band; not top_k a row */
    n += 2; bad += launch(false, 4, 16, 3072, 40) == RAD_OK; bad += launch(true, 4, 16, 2048, 40, false, 1024) == RAD_OK;      /* no kernel of that width */
    for (int m : { 1, 64, 65, 2051 }) {
        n += 1; bad += launch(false, m, 4096, 1024, m * 10, true) != RAD_OK || g_calls != 1 || g_m.erow != 9;
        n += 1; bad += launch(false, m, 4096, 1792, m * 10, true, 1536, 7168) != RAD_OK || g_calls != 1 || g_m.erow != 21;
        n += 1; bad += launch(false, m, 4096, 3584, m * 10, true, 1536, 7168) != RAD_OK || g_calls != 1 || g_m.erow != 42;
        n += 1; bad += launch(false, m, 4096, 896,  m * 10, true, 1536, 7168) != RAD_OK || g_calls != 1 || g_m.erow != 14;
    }
    const int64_t cut = pieces(); if (cut) std::fprintf(stderr, "layout hook: %lld wrong\n", cut); bad += cut;
    std::printf("%s: %lld launches, %lld wrong\n", bad ? "FAIL" : "PASS", n, bad); return bad != 0;
}
