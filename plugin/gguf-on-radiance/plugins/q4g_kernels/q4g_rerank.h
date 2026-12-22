/* q4g_rerank.h -- logit_rerank over a GGUF head (q6_K, q8_0, q5_K or iq4_xs blocks): the parts the device kernel
 * (q4g_kernels.hip) and the host test (tests/rerank_ref_test.cpp) share.
 *
 * Stock logit_rerank (rad_op_schemas.h) rescores the R candidate ids a coarse top-R proposed
 * against the full head and re-sorts on those values; its rows read int8, IQR or bf16 heads. A GGUF
 * trunk's head is llama.cpp blocks, so the MTP block declared no rerank over it and drafted the
 * 2-bit head's raw top-1. This is the same op over the blocks the trunk's logits_gemm_ggml reads.
 *
 * Values: each element by llama.cpp's dequantize_row_* formula in f32 (d * scale * q), the dot
 * product accumulated in f32. Ties break on the LOWER id; an id outside [vocab_off, vocab_off +
 * n_vocab) or negative is a pad: id -1, value -inf, sorted last (row_topk_merge drops id -1). */
#pragma once
#include <stdint.h>

#if defined(__HIPCC__) || defined(__HIP__)
#define Q4G_HD __host__ __device__ __forceinline__
#else
#define Q4G_HD inline
#endif

namespace q4g_rr {

enum Type { Q6_K = 0, Q8_0 = 1, Q5_K = 2, IQ4_XS = 3 };
enum { RMAX = 32 };     /* the widest R a row takes (the MTP head's kDraftTopR is 8) */

template <int T> struct Blk;
template <> struct Blk<Q6_K> { static constexpr int QK = 256, BB = 210; };   /* ql[128] qh[64] sc[16] d */
template <> struct Blk<Q8_0> { static constexpr int QK = 32, BB = 34; };     /* d qs[32] */
template <> struct Blk<Q5_K> { static constexpr int QK = 256, BB = 176; };   /* d dmin sc[12] qh[32] qs[128] */
template <> struct Blk<IQ4_XS> { static constexpr int QK = 256, BB = 136; }; /* d scales_h scales_l[4] qs[128] */

Q4G_HD float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu;
    uint32_t b;
    if (e == 0) {
        if (m == 0) {
            b = s;
        } else {                                   /* subnormal: normalise */
            uint32_t mm = m, ee = 113;
            while (!(mm & 0x400u)) { mm <<= 1; --ee; }
            b = s | (ee << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        b = s | 0x7f800000u | (m << 13);
    } else {
        b = s | ((e + 112) << 23) | (m << 13);
    }
    union { uint32_t u; float f; } c;
    c.u = b;
    return c.f;
}

Q4G_HD float bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } c;
    c.u = (uint32_t)h << 16;
    return c.f;
}

/* Element i (0 .. QK-1) of the block at `b`. q6_K: in each half of 128, quarter t of 32 takes its
 * low four bits from ql[64n + l (+32 for odd t)] (low nibble for t < 2, high for t >= 2) and its
 * top two from qh[32n + l] >> 2t; the scale is sc[8n + l/16 + 2t] (dequantize_row_q6_K). */
template <int T> Q4G_HD float elem(const uint8_t* b, int i);
template <> Q4G_HD float elem<Q6_K>(const uint8_t* b, int i) {
    const int n = i >> 7, r = i & 127, t = r >> 5, l = r & 31;
    const uint8_t ql = b[64 * n + l + ((t & 1) << 5)];
    const int lo = t < 2 ? (ql & 0xf) : (ql >> 4);
    const int hi = (b[128 + 32 * n + l] >> (2 * t)) & 3;
    const int q = (lo | (hi << 4)) - 32;
    const int sc = (int)(int8_t)b[192 + 8 * n + (l >> 4) + 2 * t];
    const float d = f16_to_f32((uint16_t)(b[208] | (b[209] << 8)));
    return d * (float)sc * (float)q;
}
template <> Q4G_HD float elem<Q8_0>(const uint8_t* b, int i) {
    const float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
    return d * (float)(int8_t)b[2 + i];
}

/* q5_K: sub-block j of 32 in chunk c = j / 2 of 64, low nibbles then high; the fifth bit is bit j of qh[l]
 * (dequantize_row_q5_K: y = (d sc) q - dmin m, the scales as get_scale_min_k4 unpacks them). */
template <> Q4G_HD float elem<Q5_K>(const uint8_t* b, int i) {
    const int j = i >> 5, l = i & 31;
    const uint8_t* sc = b + 4;
    const uint8_t ql = b[48 + 32 * (j >> 1) + l];
    const int q = ((j & 1) ? (ql >> 4) : (ql & 0xf)) | (((b[16 + l] >> j) & 1) << 4);
    const int s = j < 4 ? (sc[j] & 63) : ((sc[j + 4] & 0xf) | ((sc[j - 4] >> 6) << 4));
    const int m = j < 4 ? (sc[j + 4] & 63) : ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    const float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8))), dm = f16_to_f32((uint16_t)(b[2] | (b[3] << 8)));
    return d * (float)s * (float)q - dm * (float)m;
}
/* iq4_xs: d (ls - 32) kvalues[nibble], one six-bit ls each 32 values (dequantize_row_iq4_xs). The sixteen levels are
 * packed in two constants, so the device reads no table. */
template <> Q4G_HD float elem<IQ4_XS>(const uint8_t* b, int i) {
    const int ib = i >> 5, l = i & 31;
    const uint8_t by = b[8 + 16 * ib + (l & 15)];
    const int n = l < 16 ? (by & 0xf) : (by >> 4);
    const uint64_t lv = n < 8 ? 0xF6EADDCFBFAD9881ull : 0x7159453526190D01ull;   /* -127 .. -10, 1 .. 113 */
    const int k = (int)(int8_t)(uint8_t)(lv >> (8 * (n & 7)));
    const int lo = (b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf, hi = ((b[2] | (b[3] << 8)) >> (2 * ib)) & 3;
    const float d = f16_to_f32((uint16_t)(b[0] | (b[1] << 8)));
    return d * (float)((lo | (hi << 4)) - 32) * (float)k;
}

/* Value j (0 .. K-1) of a row stored as K / QK blocks back to back. */
template <int T> Q4G_HD float row_elem(const uint8_t* row, int j) {
    return elem<T>(row + (int64_t)(j / Blk<T>::QK) * Blk<T>::BB, j % Blk<T>::QK);
}

Q4G_HD bool in_rows(int id, long long voff, long long V) {
    return id >= 0 && (long long)id >= voff && (long long)id < voff + V;
}

/* (val desc, id asc), pads (id -1) last whatever their value: the order row_topk reports. */
Q4G_HD bool before(int ia, float va, int ib, float vb) {
    if ((ia < 0) != (ib < 0)) return ib < 0;
    if (ia < 0) return false;
    if (va != vb) return va > vb;
    return ia < ib;
}

/* Insertion sort of R (id, value) pairs in place; R <= RMAX. Stable, so equal pads keep order. */
Q4G_HD void sort_pairs(int* id, float* val, int R) {
    for (int a = 1; a < R; ++a) {
        const int ci = id[a];
        const float cv = val[a];
        int b = a - 1;
        while (b >= 0 && before(ci, cv, id[b], val[b])) {
            id[b + 1] = id[b];
            val[b + 1] = val[b];
            --b;
        }
        id[b + 1] = ci;
        val[b + 1] = cv;
    }
}

}  // namespace q4g_rr
