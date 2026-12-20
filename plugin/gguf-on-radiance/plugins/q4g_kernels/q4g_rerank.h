/* q4g_rerank.h -- logit_rerank over a GGUF head (q6_K or q8_0 blocks): the parts the device kernel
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

enum Type { Q6_K = 0, Q8_0 = 1 };
enum { RMAX = 32 };     /* the widest R a row takes (the MTP head's kDraftTopR is 8) */

template <int T> struct Blk;
template <> struct Blk<Q6_K> { static constexpr int QK = 256, BB = 210; };   /* ql[128] qh[64] sc[16] d */
template <> struct Blk<Q8_0> { static constexpr int QK = 32, BB = 34; };     /* d qs[32] */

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
