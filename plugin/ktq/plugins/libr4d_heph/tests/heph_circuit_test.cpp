// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* heph_circuit_test.cpp -- the kernels' decoder (heph_circuit.h) on the host against the reference decoder (heph_record.h): random labels at every rate and ring, nibbles and E4M3 bytes. */
#include "heph_circuit.h"

#include <cmath>
#include <vector>

static uint64_t rs = 88172645463325252ull;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static float e4m3(uint8_t b) { const int e = b >> 3 & 15, m = b & 7; const float v = e ? std::ldexp(1 + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6); return b >> 7 ? -v : v; }

template <int R4> static int64_t rate() {
    using namespace heph;
    static const float V[8] = { 0, .5f, 1, 1.5f, 2, 3, 4, 6 };
    const int rows = 256, cols = 768;
    int64_t bad = 0;
    std::vector<uint8_t> lab(rows * cols), ref(rows * cols / 2);
    std::vector<uint32_t> w(rows * heph_row_words(cols, R4));
    const HephCode* c = heph_code_of(R4);
    if (c) { for (int i = 0; i < rows * cols; ++i) { const HephPhase& h = c->ph[(i & 3) % c->phases]; lab[i] = rnd() & ((1u << (h.coded + h.free)) - 1); } heph_pack_labels(c, rows, cols, lab.data(), w.data()); }
    else for (auto& x : w) x = rnd();
    for (int ring : { 1, 2, 4 }) {
        if (heph_decode(c, c ? ring : 1, rows, cols, w.data(), nullptr, ref.data(), nullptr)) return -1;
        auto load = [&](int r, int b, uint32_t* o) { memcpy(o, (const char*)&w[r * heph_row_words(cols, R4)] + Rate<R4>::at(b), 4 * Rate<R4>::W); ends<R4>(o, b & 1); };
        for (int r = 0; r < rows; ++r) for (int b = 0; b < cols / 64; ++b) {
            uint32_t x[8], y[8], q[4] = {}, nb[8], by[16];
            load(r, b, x); load(r % ring ? r - 1 : r + ring - 1, b, y);
            if constexpr (R4 < HEPH_RAW) tail<R4>(y, q);
            block_nibbles<R4>(x, q, nb); block_bytes<R4>(x, q, by);
            bad += memcmp(nb, &ref[r * (cols / 2) + b * 32], 32) != 0;
            for (int k = 0; k < 64; ++k) {
                const int n = ref[r * (cols / 2) + b * 32 + k / 2] >> 4 * (k & 1) & 15, kk = k & 31;
                const uint8_t v = by[8 * (k >> 5) + 2 * (kk >> 3) + (kk & 1)] >> 8 * ((kk & 7) >> 1);
                bad += e4m3(v) * 64 != (n & 8 ? -V[n & 7] : V[n & 7]) || (v >> 7) != (n >> 3);
            }
        }
        if (!c) break;
    }
    printf("K %-5g %lld wrong\n", R4 / 4.0, bad);
    return bad;
}
int main() {
    const int64_t bad = rate<8>() | rate<9>() | rate<10>() | rate<11>() | rate<12>() | rate<13>() | rate<14>() | rate<15>() | rate<16>();
    puts(bad ? "FAIL" : "PASS");
    return bad != 0;
}
