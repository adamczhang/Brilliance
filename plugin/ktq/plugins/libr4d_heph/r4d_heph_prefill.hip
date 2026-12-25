// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Derived from StillDeadcode/radiance libr4d/r4d_moe_mxfp4.hip (v2.12.1, the wide prefill form), cut to one geometry and given HEPH weights.
/* r4d_heph_prefill.hip -- the routed expert GEMMs of prefill chunks (above 64 rows) on HEPH weights. Jobs of BM rows of one expert, blocks of 128 columns, eight waves as WR row waves times WC column
 * waves; the job's activations and weights are staged in LDS 128 of K at a time, the next stage loading while the current one computes. A thread stages one 64-weight block a stage and decodes it on
 * the way into LDS; from there on it is radiance's kernel, operation for operation, so an expert's outputs are those of its MXFP4 form.
 * A job of TURNS x BM rows keeps its staged weights for TURNS bands of BM rows, whose activations take turns in one place of the LDS: the weights are read, decoded and staged once for all of them, and the
 * LDS stays that of a job of BM rows. A job whose rows end in the first band skips the others.
 * One launch a run of one rate. The last zeroes the rows past the last expert's. */
#include "heph_decode.hip.h"
#include "r4d_q8.h"
#include "x_few.h"
#include "x_dual.h"

namespace {

typedef int   i2v __attribute__((ext_vector_type(2)));
typedef float f8v __attribute__((ext_vector_type(8)));
typedef unsigned short hs2 __attribute__((ext_vector_type(2)));
constexpr int kCols = 128, kStage = 128, kPitch = kStage + 8;      /* the padded pitch puts the sixteen rows of a fragment on different LDS banks */

/* the eight E2M1 magnitudes times 2^-d as E4M3 bytes (exact to d = 8) */
__device__ __constant__ uint32_t kMag[9][2] = { { 0x3c383000u, 0x4c484440u }, { 0x34302800u, 0x44403c38u }, { 0x2c282000u, 0x3c383430u }, { 0x24201800u, 0x34302c28u }, { 0x1c181000u, 0x2c282420u },
                                                { 0x14100800u, 0x24201c18u }, { 0x0c080400u, 0x1c181410u }, { 0x06040200u, 0x14100c08u }, { 0x03020100u, 0x0c080604u } };

__device__ __forceinline__ hu4 ldg16(const uint8_t* p) { return *(HEPH_G(hu4))p; }
__device__ __forceinline__ f8v zero8() { return f8v{ 0, 0, 0, 0, 0, 0, 0, 0 }; }
__device__ __forceinline__ f8v mma(i2v a, i2v b, f8v c) { return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c); }
__device__ __forceinline__ i2v frag(const uint8_t* lds, int row0, int k0, int lane) { const uint2 v = *(const uint2*)(lds + (row0 + (lane & 15)) * kPitch + k0 + (lane >> 4) * 8); return i2v{ (int)v.x, (int)v.y }; }
/* Four E4M3 bytes from the codes at bits 0 .. 2 (magnitude) and 7 (sign) of t's bytes, magnitudes from a row of kMag */
__device__ __forceinline__ uint32_t code_e4m3(uint32_t t, uint2 mag) { return bfi(0x80808080u, t, __builtin_amdgcn_perm(mag.y, mag.x, t & 0x07070707u)); }
/* A group of 32 weights as E4M3 bytes. Word 2 q + o holds columns 8 q + o + {0, 2, 4, 6}, as in the decode kernels; the staged activations lie in the same order (kEven, kOdd). */
constexpr uint32_t kEven = 0x06040200u, kOdd = 0x07050301u;
__device__ __forceinline__ void raw_e4m3(const uint32_t* r, uint2 mag, uint32_t* w) {
    each<4>([&](auto I) { constexpr int i = decltype(I)::value; w[2 * i] = bfi(0x80808080u, r[i] << 4, __builtin_amdgcn_perm(mag.y, mag.x, r[i] & 0x07070707u)); w[2 * i + 1] = bfi(0x80808080u, r[i], __builtin_amdgcn_perm(mag.y, mag.x, r[i] >> 4 & 0x07070707u)); });
}
/* From the code planes: bit p of a plane is column 8 (p % 4) + p / 4. n[k] holds the codes of the positions p = k mod 4, magnitude at bits p .. p + 2 and sign at p + 7 (no two meet), so a turn by k or k + 4 puts
 * the codes of positions 8 B + k (+ 4) at bits 0 .. 2 and 7 of byte B. 42 operations with the magnitudes. */
__device__ __forceinline__ void planes_e4m3(const uint32_t (&c)[4], uint2 mag, uint32_t* w) {
    const uint32_t E = 0x55555555u, O = 0xAAAAAAAAu, b1 = rol(c[1], 1), c2 = rol(c[2], 2), d7 = rol(c[3], 7);
    const uint32_t x[2] = { bfi(E, c[0], b1), bfi(O, c[0], b1) }, y[2] = { bfi(E, c2, d7), bfi(O, c2, d7) };
    uint32_t n[4];
    each<4>([&](auto K) { constexpr int k = decltype(K)::value; constexpr uint32_t m = k == 3 ? 0x99999999u : 0x33333333u << k; n[k] = bfi(m, x[k & 1], y[k & 1]); });
    each<8>([&](auto K) { constexpr int k = decltype(K)::value; w[2 * (k & 3) + (k >> 2)] = code_e4m3(rol(n[k & 3], 32 - k), mag); });
}
__device__ __forceinline__ float tanh_limit(float v, float limit, float neg_k, float small) {
    const float e = __builtin_amdgcn_exp2f(v * neg_k), big = fmaf(-limit, e, limit) * __builtin_amdgcn_rcpf(1.0f + e);
    return v < small ? v : big;
}
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

/* clamped relu^2 and the E4M3 codes of a job's outputs, from bf16 rows in LDS that are already clamped at 0 (dword d of row r lies at d ^ (r & 1) << 3 ^ (r & 8) << 1) */
__device__ __forceinline__ void relu2_out(const uint32_t* ob, int rows, int first, int col0, uint8_t* q_out, float* s_out, const HephMeta& m) {
    const int tid = threadIdx.x, sg = tid >> 2, sl = tid & 3;
    const float neg_k = m.inv_limit != 0.0f ? m.inv_limit * -2.8853900817779268147f : -2.8853900817779268147f / m.limit, small = 0.004f * m.limit;
    for (int idx = sg; idx < rows * (kCols / 32); idx += 64) {
        const int r = idx / (kCols / 32), g = idx % (kCols / 32), n0 = col0 + g * 32;
        if (n0 >= m.N) continue;
        const hu4 in = *reinterpret_cast<const hu4*>(ob + r * (kCols / 2) + ((g * 16 + sl * 4) ^ (r & 1) << 3 ^ (r & 8) << 1));
        const int64_t row = first + r;
        uint2* const dst = reinterpret_cast<uint2*>(q_out + row * m.yr + n0 + sl * 8);
        if (__builtin_amdgcn_ballot_w32((in[0] | in[1] | in[2] | in[3]) != 0u) == 0u) {
            if (sl == 0) s_out[row * m.qsr + (n0 >> 5)] = 1.0f;
            *dst = uint2{ 0u, 0u };
            continue;
        }
        float v[8] = { bf_lo(in[0]), bf_hi(in[0]), bf_lo(in[1]), bf_hi(in[1]), bf_lo(in[2]), bf_hi(in[2]), bf_lo(in[3]), bf_hi(in[3]) };
        for (int h = 0; h < 8; h += 4) {
#pragma unroll
            for (int k = h; k < h + 4; ++k) v[k] = tanh_limit(v[k], m.limit, neg_k, small);
            if (m.round)
#pragma unroll
                for (int k = h; k < h + 4; ++k) v[k] = bf_hi(bf16_hi_rne(v[k]));
#pragma unroll
            for (int k = h; k < h + 4; ++k) v[k] = bf_hi(bf16_hi_rne(v[k] * v[k]));
            sched_barrier();
        }
        float am = fmaxf(fmaxf(fmaxf(fmaxf(v[0], v[1]), v[2]), fmaxf(fmaxf(v[3], v[4]), v[5])), fmaxf(v[6], v[7]));
        am = fmaxf(am, r4d_xor_lane<2>(am));
        am = fmaxf(am, r4d_xor_lane<1>(am));
        const float sc = am > 0.0f ? ue8m0_ceil(am * (1.0f / 448.0f)) : 1.0f, inv = ue8m0_inv(sc);
        if (sl == 0) s_out[row * m.qsr + (n0 >> 5)] = sc;
        *dst = uint2{ q8_pack4<false>(v[0], v[1], v[2], v[3], inv), q8_pack4<false>(v[4], v[5], v[6], v[7], inv) };
    }
}

/* CT column blocks a workgroup, one after the other; TR row tiles a wave; TURNS bands of BM rows a job */
template <int BM, int CT, int TR, int TURNS> struct Tile {
    static constexpr int WR = BM / (16 * TR), WC = 8 / WR, TC = kCols / (16 * WC), TA = 256 / BM, AN = 8 / TA;      /* row waves, column waves, 16-column tiles a wave, threads an activation row, their loads */
    static constexpr int IN = (BM + kCols) * kPitch, OUT = BM * 2 * kCols, STAGE = IN > OUT ? IN : OUT, LDS = STAGE + 4 * kCols + 128 + 16 * BM + 4 * BM * TURNS, ALLOC = (LDS + 511) & ~511;
    static constexpr int WAVES = 2 * (131072 / ALLOC > 8 ? 8 : 131072 / ALLOC);      /* the waves a SIMD the LDS admits */
};
template <int BM, int CT, int TR, int TURNS, bool UP, int R4>
__global__ __launch_bounds__(256) R4D_WAVES((Tile<BM, CT, TR, TURNS>::WAVES)) void heph_prefill_kernel(const uint8_t* a, const float* as, const int* sorted, const int* offset, void* y_out, float* s_out,
                                                                                               int run, int experts, int last, HephMeta m) {
    using G = Tile<BM, CT, TR, TURNS>;
    constexpr int WC = G::WC, TC = G::TC, TA = G::TA, JM = BM * TURNS, SHIFT = __builtin_ctz(JM);
    union Stage { struct { uint8_t a[BM * kPitch], b[kCols * kPitch]; } in; uint8_t out[BM * 2 * kCols]; };
    __shared__ __align__(16) Stage s_t;
    __shared__ __align__(16) float s_ws[kCols];
    __shared__ uint32_t s_mag[32];
    __shared__ __align__(16) float s_as[4 * BM];
    __shared__ int s_src[JM];
    const int tid = threadIdx.x, lane = tid & 31, wave = uni(tid >> 5);
    const int off0 = offset[0], colb = blockIdx.x * (kCols * CT), job = blockIdx.y, jobs = (int)((uint32_t)(offset[experts] - off0) >> SHIFT) + experts;
    if (job >= jobs) {
        const int r0 = offset[experts] + (job - jobs) * JM, rows = last ? min(r0 + JM, m.T) - r0 : 0, cols = min(colb + kCols * CT, m.N) - colb;
        if constexpr (UP) {
            for (int i = tid; i < rows * (cols / 8); i += 256) *reinterpret_cast<uint2*>((uint8_t*)y_out + (int64_t)(r0 + i / (cols / 8)) * m.yr + colb + i % (cols / 8) * 8) = uint2{ 0u, 0u };
            for (int i = tid; i < rows * (cols / 32); i += 256) s_out[(int64_t)(r0 + i / (cols / 32)) * m.qsr + (colb >> 5) + i % (cols / 32)] = 1.0f;
        } else
            for (int i = tid; i < rows * (cols / 8); i += 256) *reinterpret_cast<hu4*>((uint16_t*)y_out + (int64_t)(r0 + i / (cols / 8)) * m.yr + colb + i % (cols / 8) * 8) = hu4{ 0, 0, 0, 0 };
        return;
    }
    int lo = 0, hi = experts;
    while (lo + 1 < hi) { const int mid = (lo + hi) >> 1; if ((int)((uint32_t)(offset[mid] - off0) >> SHIFT) + mid <= job) lo = mid; else hi = mid; }
    const int off_lo = offset[lo], first = uni(off_lo + (job - ((int)((uint32_t)(off_lo - off0) >> SHIFT) + lo)) * JM), end = uni(min(first + JM, offset[lo + 1]));
    if (first >= end) return;
    lo = uni(lo) + m.lo[run];
    const int wrow = m.wrow[run];
    const uint8_t *w = entry(m.w, m.wstep, m.at, lo), *ws = entry(m.e, m.estep, m.at, lo);
    if (tid < JM) {
        const int r = first + tid, flat = r < end ? sorted[r] : -1, ar = flat < 0 ? -1 : UP ? flat / m.topk : r;
        s_src[tid] = ar < (UP ? m.M : m.T) ? ar : -1;
    }
    if (tid < 18) s_mag[tid] = (&kMag[0][0])[tid];
    lds_barrier();
    if (end - first <= kFewRows && (UP || m.K == 2048)) {      /* a nearly empty job: its weights decoded in registers, no stages */
        const int n = end - first, tiles = min(CT, (m.N - colb) / kCols);
        const uint8_t *const wc = w + (int64_t)colb * wrow, *const ec = ws + (int64_t)colb * m.erow;
        if constexpr (UP) {
            uint32_t *const ob = reinterpret_cast<uint32_t*>(s_t.out), *const act = ob + 1024;      /* the outputs of two blocks take 2 KB */
            float* const scl = reinterpret_cast<float*>(act + 4 * 192);
            few_up_stage(a, as, m.ar, m.asr, s_src, n, act, scl);
            lds_barrier();
            with_rows<kFewRows>(n, [&](auto NR) { few_up<decltype(NR)::value, R4>(wc, ec, wrow, m.erow, s_src, act, scl, ob, tiles); });
            lds_barrier();
            for (int t = 0; t < tiles; ++t) relu2_out(ob + t * 256, n, first, colb + t * kCols, reinterpret_cast<uint8_t*>(y_out), s_out, m);
        } else
            with_rows<kFewRows>(n, [&](auto NR) { few_down<decltype(NR)::value, R4>(wc, ec, wrow, m.erow, a + (int64_t)first * m.ar, as + (int64_t)first * m.asr, m.ar, m.asr, s_src, reinterpret_cast<uint16_t*>(y_out) + (int64_t)first * m.yr + colb, m.yr, tiles); });
        return;
    }
    /* a thread's activation loads share one row, its weight block one column; lanes 0 .. 15 of a half wave take 16 neighbouring columns at one place of K, so their LDS writes hit different banks */
    const int arow = tid / TA, a0 = tid % TA, wcol = tid / 32 * 16 + (tid & 15), wb = tid >> 4 & 1;
    const int a_to = arow * kPitch + a0 * 16;
    const int rows = end - first;
    const bool wide = !UP && m.K > HEPH_SEG;      /* more than one exponent byte a weight row (up's K is 768) */
    /* A band of at most 32 rows in a form of four row waves: two row waves by four column waves of two tiles instead, so that eight waves have products and not four (to 16 rows four and not two), half as many each */
    struct Band { bool a_valid, s_valid, a_load, a_store, s_load, few, live[TR], any; int wave_row, colw; uint32_t ap, asp; } bd[TURNS];
    each<TURNS>([&](auto Q) {
        constexpr int q = decltype(Q)::value;
        Band& d = bd[q];
        const int a_src = s_src[q * BM + arow], s_row = tid < BM ? s_src[q * BM + (tid & (BM - 1))] : -1, left = rows - q * BM;
        d.few = G::WR == 4 && left <= 32;
        const int wc = d.few ? 4 : WC;
        d.wave_row = wave / wc; d.colw = wave % wc * (kCols / wc);
        d.a_valid = a_src >= 0; d.s_valid = s_row >= 0;
        d.ap = (uint32_t)max(a_src, 0) * (uint32_t)m.ar + a0 * 16;      /* 32-bit offsets on shared bases: a register each less, and the wide form has none to spare */
        d.asp = (uint32_t)max(s_row, 0) * (uint32_t)m.asr * 4;
        d.a_load = wave * (32 / TA) < left; d.a_store = wave * (32 / TA) < ((left + 15) & ~15); d.s_load = wave * 32 < left;
        d.any = false;
#pragma unroll
        for (int t = 0; t < TR; ++t) { d.live[t] = first + q * BM + (t * G::WR + d.wave_row) * 16 < end; d.any = d.any || d.live[t]; }
    });
    const uint8_t *w0c = w, *e0c = ws;
    uint32_t wp = 0, ep = 0;
    auto columns = [&](int col0) { wp = (uint32_t)(wcol * wrow + Rate<R4>::at(wb)); ep = (uint32_t)(wcol * m.erow); w0c = w + (int64_t)col0 * wrow; e0c = ws + (int64_t)col0 * m.erow; };
    hu4 ra[G::AN];      /* one band's activations in flight at a time */
    float4 rs = make_float4(0.f, 0.f, 0.f, 0.f);
    Block<R4> rw;
    hs2 rx = { 0, 0 };      /* the exponents in one register: the segment's byte, the stage's 2-bit fields */
    auto load_a = [&](const Band& d, int k0) {
        const uint8_t *ab = a + k0, *sb = (const uint8_t*)as + (k0 >> 5) * 4;
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (TURNS > 1) asm volatile("" : "+s"(ab), "+s"(sb));      /* scalar bases and 32-bit offsets: the compiler otherwise keeps 64-bit addresses for every band */
#endif
        if (d.a_load)
#pragma unroll
            for (int i = 0; i < G::AN; ++i) ra[i] = ldg16(ab + i * TA * 16 + d.ap);
        if (d.s_load) { const hu4 v = *(HEPH_G(hu4))(sb + d.asp); rs = make_float4(__uint_as_float(v[0]), __uint_as_float(v[1]), __uint_as_float(v[2]), __uint_as_float(v[3])); }
    };
    auto load = [&](int k0) {
        load_block<R4>(w0c + Rate<R4>::at(k0 >> 6) + wp, rw, wb);
        const uint8_t* const p = e0c + (k0 / HEPH_SEG) * (1 + HEPH_SEG / 128) + ep;
        rx[0] = *(HEPH_G(uint8_t))p; rx[1] = *(HEPH_G(uint8_t))(p + 1 + (k0 % HEPH_SEG >> 7));
    };
    auto store_a = [&](auto Q) {
        const Band& d = bd[decltype(Q)::value];
        if (d.a_store) {
            /* byte selectors: the weights' order of columns, or zeros for a row without a source. Made anew each stage in the wide form and in the one with two bands, which have no registers for them. */
            uint32_t ke = kEven, ko = kOdd;
#if defined(__HIP_DEVICE_COMPILE__)
            if constexpr (TR > 1 || TURNS > 1) asm volatile("" : "+s"(ke), "+s"(ko));
#endif
            const uint32_t a_even = d.a_valid ? ke : 0x0C0C0C0Cu, a_odd = d.a_valid ? ko : 0x0C0C0C0Cu;
#pragma unroll
            for (int i = 0; i < G::AN; ++i) {
                const hu4 v = ra[i];
                *reinterpret_cast<hu4*>(s_t.in.a + a_to + i * TA * 16) = hu4{ __builtin_amdgcn_perm(v[1], v[0], a_even), __builtin_amdgcn_perm(v[1], v[0], a_odd), __builtin_amdgcn_perm(v[3], v[2], a_even), __builtin_amdgcn_perm(v[3], v[2], a_odd) };
            }
        }
        if (d.s_load && tid < BM) {
            const float4 v = d.s_valid ? rs : make_float4(0.f, 0.f, 0.f, 0.f);
            s_as[tid] = v.x; s_as[BM + tid] = v.y; s_as[2 * BM + tid] = v.z; s_as[3 * BM + tid] = v.w;
        }
    };
    auto store = [&](int k) {
        store_a(Int<0>{});
        uint32_t c[2][4], q[4];
        tail_of_row_before<R4, UP ? HEPH_UP_RING : HEPH_DOWN_RING, 1>(rw, q);
        if constexpr (R4 != HEPH_RAW) planes<R4>(rw.v, q, c);
        /* A column's groups lie at most 3 steps below their segment's exponent byte: that difference goes into the staged E4M3 codes, exactly, and the byte is the one weight scale of the segment. It is the
         * largest of its groups', so 255 (NaN) is NaN for the whole row. A row of one segment gets its scale at the end of the block (finish), a wider one stage by stage. */
        const uint32_t eb = rx[0], ef = rx[1];
        if (wb == 0 && (k == 0 || wide)) s_ws[wcol] = __uint_as_float(eb == 255u ? kNaN : eb ? eb << 23 : 0x00400000u);
        const uint32_t steps = ef << 3 >> 4 * wb;      /* this block's two steps, as byte offsets of rows of s_mag */
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * wb + h;
            const uint2 mag = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(s_mag) + (steps >> 2 * h & 0x18u));
            uint32_t b[8];
            if constexpr (R4 == HEPH_RAW) raw_e4m3(rw.v + 4 * h, mag, b); else planes_e4m3(c[h], mag, b);
#pragma unroll
            for (int t = 0; t < 4; ++t) *reinterpret_cast<uint2*>(s_t.in.b + wcol * kPitch + g * 32 + 8 * t) = uint2{ b[2 * t], b[2 * t + 1] };
            sched_barrier();
        }
    };
    f8v sums[TURNS][TR][TC];
    auto clear = [&]() {
        each<TURNS>([&](auto Q) {
#pragma unroll
            for (int t = 0; t < TR; ++t)
#pragma unroll
                for (int c = 0; c < TC; ++c) sums[decltype(Q)::value][t][c] = zero8();
        });
    };
    clear();
    auto compute_as = [&](auto Q, auto TILES, auto COLS) {
        constexpr int NT = decltype(TILES)::value, NC = decltype(COLS)::value;      /* of this deal */
        int wave_row = bd[decltype(Q)::value].wave_row, colw = bd[decltype(Q)::value].colw;
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (TURNS > 1) asm volatile("" : "+s"(wave_row), "+s"(colw));      /* the LDS addresses made anew each stage: kept for every band and deal they are ten registers too many */
#endif
        f8v (&total)[TR][TC] = sums[decltype(Q)::value];
        const bool (&live)[TR] = bd[decltype(Q)::value].live;
        /* the sums without the weights' scale over the whole row, or (rows of several segments) over one stage: two loops, not a branch in one */
        auto groups = [&](auto WIDE) {
            constexpr bool by_stage = decltype(WIDE)::value != 0;
            if constexpr (by_stage) asm volatile("// scaled by stage"); else asm volatile("// scaled at the end");      /* so that nothing both begin with moves in front of the branch */
            f8v acc[NT][NC];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                i2v fb0[NC], fb1[NC];
                if constexpr (NT > 1)
#pragma unroll
                    for (int c = 0; c < NC; ++c) { fb0[c] = frag(s_t.in.b, colw + c * 16, g * 32, lane); fb1[c] = frag(s_t.in.b, colw + c * 16, g * 32 + 16, lane); }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if constexpr (NT > 1) if (!live[t]) continue;
                    const int row0 = (t * G::WR + wave_row) * 16;
                    const float* const sar = s_as + g * BM + row0 + (lane >> 4) * 8;
                    const float4 s0 = *reinterpret_cast<const float4*>(sar), s1 = *reinterpret_cast<const float4*>(sar + 4);
                    const i2v fa0 = frag(s_t.in.a, row0, g * 32, lane), fa1 = frag(s_t.in.a, row0, g * 32 + 16, lane);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if constexpr (NT == 1) { fb0[c] = frag(s_t.in.b, colw + c * 16, g * 32, lane); fb1[c] = frag(s_t.in.b, colw + c * 16, g * 32 + 16, lane); }
                        const f8v raw = mma(fa1, fb1[c], mma(fa0, fb0[c], zero8()));
                        f8v& sum = by_stage ? acc[t][c] : total[t][c];
                        if constexpr (by_stage) if (g == 0) sum = zero8();
                        dual_fma8(sum, raw, dual4{ s0.x, s0.y, s0.z, s0.w }, dual4{ s1.x, s1.y, s1.z, s1.w });
                        asm volatile("" : "+v"(sum));      /* a tile's sums stay with its products: the compiler otherwise runs all products first, and spills */
                        if (NC == 4 ? (c & 1) == 1 : G::WAVES >= 10) sched_barrier();
                    }
                    if constexpr (NC == 2 && G::WAVES < 10) sched_barrier();
                }
            }
            if constexpr (by_stage)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float ws1 = s_ws[colw + c * 16 + (lane & 15)];
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if constexpr (NT > 1) if (!live[t]) continue;
#pragma unroll
                        for (int r = 0; r < 8; ++r) total[t][c][r] = fmaf(acc[t][c][r], ws1, total[t][c][r]);
                    }
                }
        };
        if constexpr (!UP) in_place_either(wide, [&]() { groups(Int<1>{}); }, [&]() { groups(Int<0>{}); });
        else groups(Int<0>{});
    };
    auto compute = [&](auto Q) {
        if constexpr (G::WR == 4) in_place_either(bd[decltype(Q)::value].few, [&]() { compute_as(Q, Int<1>{}, Int<2>{}); }, [&]() { compute_as(Q, Int<TR>{}, Int<TC>{}); });
        else compute_as(Q, Int<TR>{}, Int<TC>{});
    };
    auto finish = [&](auto Q, int col0) {
        constexpr int q0 = decltype(Q)::value * BM;
        f8v (&total)[TR][TC] = sums[decltype(Q)::value];
        const bool (&live)[TR] = bd[decltype(Q)::value].live;
        const bool few = bd[decltype(Q)::value].few;
        const int wave_row = bd[decltype(Q)::value].wave_row, colw = bd[decltype(Q)::value].colw;
        const int left = min(rows - q0, BM), first_q = first + q0;
        uint32_t* const ob = reinterpret_cast<uint32_t*>(s_t.out);
        if (bd[decltype(Q)::value].any) {
            const int c = lane & 15, h = lane >> 4, sw = (c & 1) << 3 ^ h << 4;
#pragma unroll
            for (int t = 0; t < TR; ++t) {
                if constexpr (TR > 1) if (!live[t]) continue;
                const int rb = (t * G::WR + wave_row) * 16 + h * 8;
                /* of rows 2 p and 2 p + 1 an even lane writes the first and an odd one the second, both columns of the pair: byte selectors of (own, received), zeros for a row without a source */
                uint32_t sel[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) sel[p] = s_src[q0 + rb + 2 * p + (c & 1)] >= 0 ? ((c & 1) ? 0x03020706u : 0x07060302u) : 0x0C0C0C0Cu;
#pragma unroll
                for (int k = 0; k < TC; ++k) {
                    if (few && k >= 2) continue;
                    const int d = ((colw >> 1) + k * 8 + (c >> 1)) ^ sw;
                    const float ws1 = wide ? 1.0f : s_ws[colw + k * 16 + c];
                    float own[4], got[4];
                    uint32_t nan = 0u;      /* the lanes that hold one */
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float f0 = total[t][k][2 * p] * ws1, f1 = total[t][k][2 * p + 1] * ws1;
                        own[p] = (c & 1) ? f1 : f0; got[p] = r4d_xor_lane<1>((c & 1) ? f0 : f1);
                        nan |= __builtin_amdgcn_ballot_w32(__builtin_isunordered(own[p], got[p]));
                    }
                    auto clamp = [](float v) { return UP ? __uint_as_float((uint32_t)max(__builtin_bit_cast(int, v), 0)) : v; };      /* on the bits: fmaxf takes two operations */
                    float x[4], y[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) { x[p] = clamp(own[p]); y[p] = clamp(got[p]); }
                    if (nan != 0u)      /* hardly ever: a NaN passes the clamp, as the one NaN that the rounding below leaves alone */
#pragma unroll
                        for (int p = 0; p < 4; ++p) { x[p] = own[p] != own[p] ? __uint_as_float(kNaN) : x[p]; y[p] = got[p] != got[p] ? __uint_as_float(kNaN) : y[p]; }
#pragma unroll
                    for (int p = 0; p < 4; ++p) ob[(rb + 2 * p + (c & 1)) * (kCols / 2) + d] = __builtin_amdgcn_perm(bf16_hi_rne(y[p]), bf16_hi_rne(x[p]), sel[p]);
                    sched_barrier();
                }
            }
        }
        lds_barrier();
        if constexpr (UP) relu2_out(ob, left, first_q, col0, reinterpret_cast<uint8_t*>(y_out), s_out, m);
        else
            for (int j = tid; j < left * (kCols / 8); j += 256) {
                const int r = j / (kCols / 8), c8 = j % (kCols / 8) * 8;
                *reinterpret_cast<hu4*>(reinterpret_cast<uint16_t*>(y_out) + (int64_t)(first_q + r) * m.yr + col0 + c8) = *reinterpret_cast<const hu4*>(ob + r * (kCols / 2) + ((c8 >> 1) ^ (r & 1) << 3 ^ (r & 8) << 1));
            }
    };
    const int stages = m.K / kStage, tiles = min(CT, (m.N - colb) / kCols), S = tiles * stages;
    /* the bands after the first, one after the other: f(band) where the job has rows in it */
    auto others = [&](auto&& f) { each<TURNS - 1>([&](auto I) { constexpr int q = decltype(I)::value + 1; if (rows > q * BM) f(Int<q>{}); }); };
    columns(colb);
    load_a(bd[0], 0);
    load(0);
    for (int s = 0, k = 0, c = 0; s < S; ++s) {
        const bool done = k + 1 == stages, more = s + 1 < S;
        const int here = k * kStage, next = done ? 0 : here + kStage;
        /* after band q's activations are in LDS its registers take the next band's of this stage, or the first band's of the next: they load while band q is computed. One load with a chosen address: with two,
         * the compiler copies the registers where the paths meet, and waits for the load to do so */
        auto load_after = [&](auto Q) {
            constexpr int q = decltype(Q)::value + 1;
            if constexpr (q < TURNS) {
                const bool same = rows > q * BM;
                const Band &x = bd[q], &y = bd[0];
                Band d = y;
                d.ap = same ? x.ap : y.ap; d.asp = same ? x.asp : y.asp; d.a_load = same ? x.a_load : y.a_load; d.s_load = same ? x.s_load : y.s_load;
                load_a(d, same ? here : next);
            } else if (more) load_a(bd[0], next);
        };
        store(k);
        lds_barrier();
        load_after(Int<0>{});
        /* with several bands also after the last stage (its own column's first stage again, unused): the number of loads behind the activations' is then the same on every path, and a band waits for its own loads
         * only, not for the next stage's weights */
        if (done && more) columns(colb + (c + 1) * kCols);
        if (TURNS > 1 || more) load(next);
        if (bd[0].any) compute(Int<0>{});
        lds_barrier();
        others([&](auto Q) {
            store_a(Q);
            lds_barrier();
            load_after(Q);
            if (bd[decltype(Q)::value].any) compute(Q);
            lds_barrier();
        });
        if (done) {
            finish(Int<0>{}, colb + c * kCols);
            others([&](auto Q) { lds_barrier(); finish(Q, colb + c * kCols); });
            if (more) { lds_barrier(); clear(); }
            ++c; k = 0;
        } else ++k;
    }
}

template <bool UP, int R4> int launch(const uint8_t* a, const float* as, const int32_t* sorted, const int32_t* offset, void* y, float* s, const HephMeta& m, int b, hipStream_t st) {
    const int n = m.lo[b + 1] - m.lo[b], rows = m.T / m.experts, last = b + 1 == m.runs;
#define HEPH_PF(BM, CT, TR, TURNS) R4D_EMIT(st, (heph_prefill_kernel<BM, CT, TR, TURNS, UP, R4>), dim3((unsigned)((m.N + kCols * CT - 1) / (kCols * CT)), (unsigned)((m.T + BM * TURNS - 1) / (BM * TURNS) + n)), dim3(256), 0, \
                                     a, as, sorted, offset + m.lo[b], y, s, b, n, last, m)
    if constexpr (!(UP && R4 >= 15)) if (rows >= 64) return HEPH_PF(128, 1, 2, 1);      /* up at K 3.75 and 4 needs one register more than there are in 128-row jobs */
    if (rows >= 24) return HEPH_PF(64, (UP ? 2 : 1), 1, 2);      /* a second band costs no second read and decode of the weights */
    return HEPH_PF(32, (UP ? 2 : 1), 1, 1);
#undef HEPH_PF
}
}  // namespace

int heph_launch_prefill(bool up, const uint8_t* a, const float* as, const int32_t* sorted, const int32_t* offset, void* y, float* s, const HephMeta& m, void* stream) {
    for (int b = 0; b < m.runs; ++b) {
        int rc = RAD_E_UNSUPPORTED;
#define X(R) if (m.r4[b] == R) rc = up ? launch<true, R>(a, as, sorted, offset, y, s, m, b, (hipStream_t)stream) : launch<false, R>(a, as, sorted, offset, y, s, m, b, (hipStream_t)stream);
        HEPH_PREFILL_RATES(X)
#undef X
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}
