// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* heph_circuit.h -- a block of the HEPH record (common/heph/heph_record.h) decoded 32 positions at a time: the code's circuit as word operations. Host and device.
 *
 * Word h of a block holds positions 2 i + h in bit i, so a tap d positions back on the trellis is a bit of word (h - d) & 1, moved up by (d - h + that word) / 2 places; the bits moved in come
 * from the same word of the ring's block before. Everything about a code is known at compile time (heph_code_table), so a block costs its rotates, XORs and gates and no table. */
#pragma once
#include "heph_record.h"

#include <type_traits>
#include <utility>

#if defined(__HIPCC__) || defined(__HIP__)
#define HEPH_HD __host__ __device__ __forceinline__
#else
#define HEPH_HD inline
#endif

namespace heph {

HEPH_HD uint32_t bfi(uint32_t m, uint32_t a, uint32_t b) { return (m & a) | (~m & b); }
/* (hi : lo) >> s, 0 < s < 32 */
HEPH_HD uint32_t funnel(uint32_t hi, uint32_t lo, int s) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_alignbit(hi, lo, s);
#else
    return lo >> s | hi << (32 - s);
#endif
}
HEPH_HD uint32_t rol(uint32_t x, int s) { s &= 31; return s ? funnel(x, x, 32 - s) : x; }
/* and-not, or-not: one bitfield insert with a constant, which the compiler does not find */
HEPH_HD uint32_t andn(uint32_t a, uint32_t b) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t r; asm("v_bfi_b32 %0, %1, 0, %2" : "=v"(r) : "v"(b), "v"(a)); return r;
#else
    return a & ~b;
#endif
}
HEPH_HD uint32_t orn(uint32_t a, uint32_t b) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t r; asm("v_bfi_b32 %0, %1, %2, -1" : "=v"(r) : "v"(b), "v"(a)); return r;
#else
    return a | ~b;
#endif
}

template <int N> using Int = std::integral_constant<int, N>;
template <class F, int... I> HEPH_HD void each(F&& f, std::integer_sequence<int, I...>) { (f(Int<I>{}), ...); }
template <int N, class F> HEPH_HD void each(F&& f) { each(static_cast<F&&>(f), std::make_integer_sequence<int, N>{}); }

/* A block's words in a rate's order. TAIL: the words the next block of the ring needs of it. */
struct Layout { uint8_t at[8]; int words, tail, half; };
constexpr Layout layout(int r4) { Layout l{}; if (r4 < HEPH_RAW) l.words = heph_layout(heph_code_of(r4), l.at, &l.tail, &l.half); else l.words = 8; return l; }

template <int R4> struct Rate {
    static constexpr int  W = heph_block_words(R4), PAIR = 4 * R4;      /* words a block; bytes a pair of blocks */
    static constexpr bool RAW = R4 == HEPH_RAW, HALF = R4 % 2 != 0;
    static constexpr int  TAIL = layout(R4).tail;
    HEPH_HD static int at(int b) { return HALF ? (b >> 1) * PAIR + (b & 1) * 4 * (R4 / 2) : b * 4 * W; }   /* byte of block b in its row */
};

/* the word that holds (role, h), -1 if none */
constexpr int word_of(int r4, int role, int h) { const Layout l = layout(r4); for (int i = 0; i < l.words; ++i) if (l.at[i] == role * 2 + h) return i; return -1; }
/* taps of parity i in word h, as a mask over (distance * 2 + coded bit). Both phases of the word share their taps, but for those on a coded bit that only one of them can see: the half word reads 0 there. */
constexpr uint32_t taps(int r4, int h, int i) {
    const HephCode* c = heph_code_of(r4);
    uint32_t m = 0;
    for (int q = h; q < 4; q += 2) {
        const HephPhase& p = c->ph[q % c->phases];
        for (int bit = 0, d = 0; bit < HEPH_STATE_BITS; ++d)
            for (int j = 0; j < c->ph[(q - d + 16) % c->phases].coded && bit < HEPH_STATE_BITS; ++j, ++bit) if (p.x[i] >> bit & 1) m |= 1u << (2 * d + j);
    }
    return m;
}
/* a word serves two phases with one circuit: same gates, outputs and free taps, and a history tap that one phase lacks must be on a bit its position does not have */
constexpr bool one_circuit(int r4) {
    const HephCode* c = heph_code_of(r4);
    for (int h = 0; h < 2; ++h) {
        const HephPhase &a = c->ph[h % c->phases], &b = c->ph[(h + 2) % c->phases];
        if (a.nx != b.nx || a.ng != b.ng || a.free != b.free) return false;
        for (int i = 0; i < a.ng; ++i) for (int j = 0; j < 4; ++j) if (a.g[i][j] != b.g[i][j]) return false;
        for (int i = 0; i < 4; ++i) if (a.o[i] != b.o[i]) return false;
        for (int i = 0; i < a.nx; ++i) {
            if (a.x[i] >> HEPH_STATE_BITS != b.x[i] >> HEPH_STATE_BITS) return false;
            const uint32_t t = taps(r4, h, i);
            for (int q = h; q < 4; q += 2) {
                uint32_t own = 0;
                for (int bit = 0, d = 0; bit < HEPH_STATE_BITS; ++d) for (int j = 0; j < c->ph[(q - d + 16) % c->phases].coded && bit < HEPH_STATE_BITS; ++j, ++bit) if (c->ph[q % c->phases].x[i] >> bit & 1) own |= 1u << (2 * d + j);
                for (int k = 0; k < 24; ++k) if ((t & ~own) >> k & 1 && c->ph[(q - k / 2 + 16) % c->phases].coded > k % 2) return false;
            }
        }
    }
    return true;
}

/* r: the block's words, q: the tail of the ring's block before (tail()). c[h][0 .. 3]: the code nibble's four bits of the positions of word h */
template <int R4> HEPH_HD void planes(const uint32_t* r, const uint32_t* q, uint32_t (&c)[2][4]) {
    static_assert(one_circuit(R4));
    using L = Rate<R4>;
    each<2>([&](auto H) {
        constexpr int h = decltype(H)::value;
        constexpr HephPhase P = heph_code_of(R4)->ph[h % heph_code_of(R4)->phases];
        uint32_t v[16];
        each<P.nx>([&](auto I) {
            constexpr int i = decltype(I)::value;
            constexpr uint32_t t = taps(R4, h, i);
            uint32_t x = 0;
            each<24>([&](auto T) {
                constexpr int d = decltype(T)::value / 2, j = decltype(T)::value % 2;
                if constexpr (t >> (2 * d + j) & 1) {
                    constexpr int src = (h + d) & 1, k = (d - h + src) / 2, w = word_of(R4, j, src), tw = w < L::TAIL ? w : L::TAIL - 1;   /* the half word is the block's last and the tail's last */
                    static_assert(w >= 0);
                    if constexpr (k == 0) x ^= r[w]; else x ^= funnel(r[w], q[tw], 32 - k);
                }
            });
            each<P.free>([&](auto J) { constexpr int j = decltype(J)::value; if constexpr (P.x[i] >> (HEPH_STATE_BITS + j) & 1) x ^= r[word_of(R4, 2 + j, h)]; });
            v[i] = x;
        });
        each<P.free>([&](auto J) { constexpr int j = decltype(J)::value; v[P.nx + j] = r[word_of(R4, 2 + j, h)]; });
        each<P.ng>([&](auto G) {
            constexpr int g = decltype(G)::value, op = P.g[g][0];
            const uint32_t a = v[P.g[g][1]], b = v[P.g[g][2]], e = v[P.g[g][3]];
            uint32_t& o = v[P.nx + P.free + g];
            if constexpr (op == HEPH_AND) o = a & b;
            else if constexpr (op == HEPH_ANDN) o = andn(a, b);
            else if constexpr (op == HEPH_OR) o = a | b;
            else if constexpr (op == HEPH_ORN) o = orn(a, b);
            else if constexpr (op == HEPH_XOR) o = a ^ b;
            else if constexpr (op == HEPH_MUX) o = bfi(a, b, e);
            else if constexpr (op == HEPH_AO) o = (a & b) | e;
            else if constexpr (op == HEPH_OR3) o = a | b | e;
            else o = a ^ b ^ e;
        });
        each<4>([&](auto O) { constexpr int o = decltype(O)::value; c[h][o] = v[P.o[o]]; });
    });
}
/* the tail words of a block */
template <int R4> HEPH_HD void tail(const uint32_t* r, uint32_t* q) { using L = Rate<R4>; each<L::TAIL>([&](auto I) { constexpr int i = decltype(I)::value; q[i] = r[L::HALF && i == L::TAIL - 1 ? L::W - 1 : i]; }); }
/* a block of a half-word rate as it lies in memory: an odd block's first and last word change places, and the last one's bits are the shared word's own half */
template <int R4> HEPH_HD void ends(uint32_t* r, int odd) { if constexpr (Rate<R4>::HALF) { const uint32_t a = r[0], e = r[Rate<R4>::W - 1]; r[0] = odd ? e : a; r[Rate<R4>::W - 1] = (odd ? a << 1 : e) & 0xAAAAAAAAu; } }

/* The kernels multiply in v_dot4_f32_fp8_fp8: a byte with the magnitude index at bits 2 .. 4 and the sign at bit 7 reads as E4M3 as the code's value x 2^-6 (the subnormals cover 0 and 0.5), so
 * no table is needed; the 2^6 goes into the group's exponent.
 * Word 2 q + o of a 32-column group holds columns 8 q + o + {0, 2, 4, 6}. The activations are put in that order once a row. */
constexpr int kByteShift = 6;
/* A group from its four code planes: bit p of a plane is column 8 (p % 4) + p / 4. x holds a at bit p and b at p + 1, y holds c at p + 2 and d at p + 5, for even p in x[0] / y[0] and odd p in x[1] / y[1]
 * (no two fields meet); word k takes the positions 8 B + k, moved to bit 2 of byte B. 30 operations. */
HEPH_HD void group_bytes(const uint32_t (&c)[4], uint32_t* w) {
    const uint32_t E = 0x55555555u, O = 0xAAAAAAAAu, b1 = rol(c[1], 1), c2 = rol(c[2], 2), d5 = rol(c[3], 5);
    const uint32_t x[2] = { bfi(E, c[0], b1), bfi(O, c[0], b1) }, y[2] = { bfi(E, c2, d5), bfi(O, c2, d5) };
    each<8>([&](auto K) { constexpr int k = decltype(K)::value; constexpr uint32_t m = k == 7 ? 0x81818181u : 0x03030303u << k; w[2 * (k & 3) + (k >> 2)] = rol(bfi(m, x[k & 1], y[k & 1]), 34 - k) & 0x9C9C9C9Cu; });
}
/* the same from eight packed nibbles */
HEPH_HD void nibble_bytes(uint32_t v, uint32_t& even, uint32_t& odd) { even = bfi(0x80808080u, v << 4, v << 2) & 0x9C9C9C9Cu; odd = bfi(0x80808080u, v, v >> 2) & 0x9C9C9C9Cu; }
/* 4 code planes of 32 positions -> 4 words of packed nibbles, columns in order */
HEPH_HD void group_nibbles(const uint32_t (&c)[4], uint32_t* w) {
    const uint32_t x0 = bfi(0x55555555u, c[0], c[1] << 1), x1 = bfi(0x55555555u, c[0] >> 1, c[1]), y0 = bfi(0x55555555u, c[2], c[3] << 1), y1 = bfi(0x55555555u, c[2] >> 1, c[3]);
    w[0] = bfi(0x33333333u, x0, y0 << 2); w[2] = bfi(0x33333333u, x0 >> 2, y0); w[1] = bfi(0x33333333u, x1, y1 << 2); w[3] = bfi(0x33333333u, x1 >> 2, y1);
}
/* 64 weights, words r as loaded: 16 words of bytes / 8 words of nibbles */
template <int R4> HEPH_HD void block_bytes(const uint32_t* r, const uint32_t* q, uint32_t* w) {
    if constexpr (R4 == HEPH_RAW) each<8>([&](auto I) { constexpr int i = decltype(I)::value; nibble_bytes(r[i], w[2 * i], w[2 * i + 1]); });
    else { uint32_t c[2][4]; planes<R4>(r, q, c); group_bytes(c[0], w); group_bytes(c[1], w + 8); }
}
template <int R4> HEPH_HD void block_nibbles(const uint32_t* r, const uint32_t* q, uint32_t* w) {
    if constexpr (R4 == HEPH_RAW) each<8>([&](auto I) { constexpr int i = decltype(I)::value; w[i] = r[i]; });
    else { uint32_t c[2][4]; planes<R4>(r, q, c); group_nibbles(c[0], w); group_nibbles(c[1], w + 4); }
}

}  // namespace heph
