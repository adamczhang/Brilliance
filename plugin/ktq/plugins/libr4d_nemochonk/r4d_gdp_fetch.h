// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_gdp_fetch.h: what a decode step reads, asked for ahead and side by side. A step is short, and most of its reads used to stand in loops or behind branches that waited for the read before:
 * the step's integers one after another, the records a key a trip, the gate weights 8 x lanes columns a trip, the rows a token a trip. Here a fetch only asks (nothing in it waits for memory),
 * into registers of its own; the sums, roundings and stores are those of the loops it replaces. What lies past the end is asked for at a clamped address rather than behind a branch, and not used.
 * Included by r4d_gdp_update_rsplit.hip, inside its namespace. */

typedef r4d_u32x4 gdp_u32x4_a4 __attribute__((aligned(4)));      /* records start at any float */

typedef uint32_t gdp_u32_a2 __attribute__((aligned(2)));         /* two bf16 of a row */

/* the compiler may not work on a fetched value ahead of this point (it would wait for it there) */
__device__ __forceinline__ void gdp_arrive(uint32_t& a) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(a));
#else
    (void)a;
#endif
}
__device__ __forceinline__ void gdp_arrive(uint2& a) { uint32_t x = a.x, y = a.y; gdp_arrive(x); gdp_arrive(y); a = make_uint2(x, y); }

/* the launch arguments' cache lines, all together: the code reads them where it needs them, and each first touch is a trip */
__device__ __forceinline__ void gdp_args_ahead(const NemoGdpFusedKarg k) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef const __attribute__((address_space(4))) uint32_t* W;
    const W p = (W)k;
    static_assert(sizeof(NemoGdpFusedArgs) > 5 * 64 && sizeof(NemoGdpFusedArgs) <= 6 * 64, "a word a 64-byte line");
    asm volatile("" : : "s"(p[0]), "s"(p[16]), "s"(p[32]), "s"(p[48]), "s"(p[64]), "s"(p[80]));
#else
    (void)k;
#endif
}
/* the integers and scalars of sequence s, head h, side by side */
struct GdpHead { int b0, e0, acc, init, idx0, idx3, cslot; float alog, dtb; };
__device__ __forceinline__ GdpHead gdp_head(const NemoGdpFusedKarg k, int h, int s) {
    const int *const cu = k->cu + s, *const acc = k->acc, *const init = k->init, *const cidx = k->cidx, *const sx = k->sidx + (int64_t)s * k->is0;
    const int a = *(acc ? acc + s : cu), i = *(init ? init + s : cu), c = *(cidx ? cidx + s : cu);
    const int anchor = k->anchor, iw = k->iw, is1 = k->is1;
    GdpHead r;
    r.b0 = cu[0]; r.e0 = cu[1]; r.idx0 = sx[0]; r.idx3 = sx[((anchor != 0) & (iw > 3)) * 3LL * is1]; r.alog = k->alog[h]; r.dtb = k->dtb[h];
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : : "s"(a), "s"(i), "s"(c), "s"(r.b0), "s"(r.e0), "s"(r.idx0), "s"(r.idx3), "s"(r.alog), "s"(r.dtb));      /* one trip: none of them moves behind a branch */
#endif
    r.acc = acc ? a : 1; r.init = init ? i : 1; r.cslot = cidx ? c : s;
    return r;
}
/* the same with `meanwhile`, loads that need none of the integers, between asking for them and waiting for them. An offset a lane, 0 for all, keeps the loads in vector registers: of a uniform load the
 * compiler makes a scalar on the spot, and waits. */
template <class F>
__device__ __forceinline__ GdpHead gdp_head_with(const NemoGdpFusedKarg k, int h, int s, F&& meanwhile) {
    int z = 0;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : "+v"(z));
#endif
    const int *const cu = k->cu + s, *const acc = k->acc, *const init = k->init, *const cidx = k->cidx, *const sx = k->sidx + (int64_t)s * k->is0;
    const int64_t i3 = ((k->anchor != 0) & (k->iw > 3)) * 3LL * k->is1;
    const int b0 = cu[z], e0 = cu[z + 1], a = (acc ? acc + s : cu)[z], i = (init ? init + s : cu)[z], c = (cidx ? cidx + s : cu)[z], x0 = sx[z], x3 = sx[i3 + z];
    const float al = k->alog[h + z], dt = k->dtb[h + z];
    meanwhile();
    sched_barrier();      /* no readfirstlane, which waits, in front of them */
    GdpHead r;
    r.b0 = __builtin_amdgcn_readfirstlane(b0); r.e0 = __builtin_amdgcn_readfirstlane(e0); r.idx0 = __builtin_amdgcn_readfirstlane(x0); r.idx3 = __builtin_amdgcn_readfirstlane(x3);
    r.acc = acc ? __builtin_amdgcn_readfirstlane(a) : 1; r.init = init ? __builtin_amdgcn_readfirstlane(i) : 1; r.cslot = cidx ? __builtin_amdgcn_readfirstlane(c) : s;
    r.alog = al; r.dtb = dt;
    return r;
}

/* records [i0, i0 + rc) of a head: keys 16 bytes a lane and load, values (the workgroup's own `rows` from v0 on) the same, decay or beta one float a lane */
template <int CHUNK, int J, int ROWS, int THR> struct GdpRepIn {
    static constexpr int NK = (CHUNK * J * (kGkd / 4) + THR - 1) / THR, NV = (CHUNK * J * (ROWS / 4) + THR - 1) / THR;
    r4d_u32x4 k[NK], v[NV]; float s;
};
template <int HN, int CHUNK, int J, int ROWS, int THR>
__device__ __forceinline__ void gdp_rep_fetch(GdpRepIn<CHUNK, J, ROWS, THR>& d, const float* fb, int R, int i0, int rc, int n, int v0, int tid) {
    typedef GdpRepIn<CHUNK, J, ROWS, THR> In;
    constexpr int KQ = kGkd / 4, VQ = ROWS / 4;
    const int nk = rc * n;
    auto rec = [&](int cj) __attribute__((always_inline)) { const int ci = gdp_divn<HN>(cj, n); return fb + (int64_t)(i0 + ci) * R + 1 + (int64_t)(cj - ci * n) * (kGkd + 64 + 1); };
    auto ask = [&](int i) __attribute__((always_inline)) {
        if (i < In::NK) { const int q = min(tid + THR * i, nk * KQ - 1); d.k[i] = *(const gdp_u32x4_a4*)(rec(q / KQ) + (q & (KQ - 1)) * 4); }
        if (i < In::NV) { const int q = min(tid + THR * i, nk * VQ - 1); d.v[i] = *(const gdp_u32x4_a4*)(rec(q / VQ) + kGkd + v0 + (q & (VQ - 1)) * 4); }
    };
    ask(0);
    if (THR < nk * KQ)
#pragma unroll
        for (int i = 1; i < In::NK; ++i) ask(i);
    const float *const pb = rec(min(tid, nk - 1)) + kGkd + 64, *const pg = fb + (int64_t)(i0 + min(max(tid - 32, 0), rc - 1)) * R;
    d.s = *(tid < 32 ? pb : pg);
}
template <int HN, class REP, int CHUNK, int J, int ROWS, int THR>
__device__ __forceinline__ void gdp_rep_stage(REP& m, const GdpRepIn<CHUNK, J, ROWS, THR>& d, int rc, int n, int tid) {
    typedef GdpRepIn<CHUNK, J, ROWS, THR> In;
    constexpr int KQ = kGkd / 4, VQ = ROWS / 4;
    const int nk = rc * n;
#pragma unroll
    for (int i = 0; i < In::NK; ++i)
        if (THR * i < nk * KQ) { const int q = tid + THR * i; if (q < nk * KQ) { const int cj = q / KQ, ci = gdp_divn<HN>(cj, n); *(r4d_u32x4*)&m.kn[ci][cj - ci * n][(q & (KQ - 1)) * 4] = d.k[i]; } }
#pragma unroll
    for (int i = 0; i < In::NV; ++i)
        if (THR * i < nk * VQ) { const int q = tid + THR * i; if (q < nk * VQ) { const int cj = q / VQ, ci = gdp_divn<HN>(cj, n); *(gdp_u32x4_a4*)&m.vv[ci][cj - ci * n][(q & (VQ - 1)) * 4] = d.v[i]; } }
    if (tid < nk) { const int ci = gdp_divn<HN>(tid, n); m.bt[ci][tid - ci * n] = d.s; }
    if (tid >= 32 && tid < 32 + rc) m.alpha[tid - 32] = gdp_expf(d.s);
}

/* the gate projections of up to B tokens: a lane has 8 columns every 8 x THR, all of them asked for at once. For K_in up to 3,072 and a multiple of a wave's 256. */
constexpr int kGdpAbIn = 3072;
__device__ __forceinline__ bool gdp_ab_fits(const NemoGdpFusedKarg k) { return k->ab_aligned && k->K_in <= kGdpAbIn && (k->K_in & 255) == 0; }
template <int B, int THR> struct GdpAbIn {
    static constexpr int IT = (kGdpAbIn + THR * 8 - 1) / (THR * 8);
    r4d_u32x4 w[IT][4], x[IT][B];
};
/* W, X: the weights, the rows */
template <int B, int THR, bool W = true, bool X = true>
__device__ __forceinline__ void gdp_ab_fetch(GdpAbIn<B, THR>& d, const NemoGdpFusedKarg k, int h, int b0, int nb, int w, int tid) {
    const uint16_t *const x = k->in_x + (int64_t)b0 * k->in_xp + tid * 8, *const wa = k->ab_w + (int64_t)h * k->ab_wp + tid * 8, *const wb = k->ab_w + (int64_t)(k->H + h * 3) * k->ab_wp + tid * 8;
    const int64_t xp = k->in_xp, wp = k->ab_wp; const int K = k->K_in;
#pragma unroll
    for (int i = 0; i < GdpAbIn<B, THR>::IT; ++i)
        if (w * 256 + i * THR * 8 < K) {
            const int o = i * THR * 8;
            if constexpr (W) {
                d.w[i][0] = *(const r4d_u32x4*)(wa + o);
#pragma unroll
                for (int j = 0; j < 3; ++j) d.w[i][1 + j] = *(const r4d_u32x4*)(wb + j * wp + o);
            }
            if constexpr (!X) continue;
            d.x[i][0] = *(const r4d_u32x4*)(x + o);
            if (nb > 1)
#pragma unroll
                for (int c = 1; c < B; ++c) d.x[i][c] = *(const r4d_u32x4*)(x + min(c, nb - 1) * xp + o);
        }
}
template <int B, int THR, class TMP>
__device__ __forceinline__ void gdp_ab_sum(TMP& tmp, GdpAbIn<B, THR>& d, int K, int nb, int w, int lane) {
    constexpr int IT = GdpAbIn<B, THR>::IT;
    float acc[B][4];
#pragma unroll
    for (int c = 0; c < B; ++c)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[c][r] = 0.f;
#pragma nounroll
    for (int i = 0; i < IT; ++i) {      /* always the first registers, the others move up: one copy of the sums in the instruction cache */
        if (w * 256 + i * THR * 8 >= K) break;
#pragma unroll
        for (int c = 0; c < B; ++c)
            if (c < nb) {
                const r4d_u32x4 xv = d.x[0][c];
                const float xf0 = bf16w_lo(xv[0]), xf1 = bf16w_hi(xv[0]), xf2 = bf16w_lo(xv[1]), xf3 = bf16w_hi(xv[1]);
                const float xf4 = bf16w_lo(xv[2]), xf5 = bf16w_hi(xv[2]), xf6 = bf16w_lo(xv[3]), xf7 = bf16w_hi(xv[3]);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const r4d_u32x4 wv = d.w[0][r];
                    float p0 = __builtin_fmaf(xf0, bf16w_lo(wv[0]), acc[c][r]);
                    float p1 = xf1 * bf16w_hi(wv[0]);
                    p0 = __builtin_fmaf(xf2, bf16w_lo(wv[1]), p0);
                    p1 = __builtin_fmaf(xf3, bf16w_hi(wv[1]), p1);
                    p0 = __builtin_fmaf(xf4, bf16w_lo(wv[2]), p0);
                    p1 = __builtin_fmaf(xf5, bf16w_hi(wv[2]), p1);
                    p0 = __builtin_fmaf(xf6, bf16w_lo(wv[3]), p0);
                    p1 = __builtin_fmaf(xf7, bf16w_hi(wv[3]), p1);
                    acc[c][r] = p0 + p1;
                }
            }
        if (w * 256 + (i + 1) * THR * 8 >= K) break;
#pragma unroll
        for (int m = 0; m + 1 < IT; ++m) {
#pragma unroll
            for (int r = 0; r < 4; ++r) d.w[m][r] = d.w[m + 1][r];
#pragma unroll
            for (int c = 0; c < B; ++c) if (c < nb) d.x[m][c] = d.x[m + 1][c];
        }
    }
#pragma unroll
    for (int c = 0; c < B; ++c)
        if (c < nb)
#pragma unroll
            for (int r = 0; r < 4; ++r) { const float ws = r4d_wave_sum(acc[c][r]); if (lane == 0) tmp[c][r][w] = ws; }
}

#include "r4d_gdp_window.h"

/* PW: the window by whole channels (r4d_gdp_window.h) */
/* one key's or query's convolution, 4 channels a lane: weights, the three rows in front (from the window at a step's start, else the rows themselves) and the chunk's rows */
template <int CH, bool PW = false> struct GdpQkIn { uint2 cw[4], tk[CH], old[3]; uint32_t win[3][4]; uint2 wp[4]; };
template <int CH, bool W = true, bool PW = false>
__device__ __forceinline__ void gdp_qk_fetch(GdpQkIn<CH, PW>& d, const NemoGdpFusedKarg k, int v_idx, int n, int h, int lane, int cslot, int coff, int b0, int t0, int ct) {
    const int d0 = lane * 4, ch = (v_idx < n ? (k->H * kGkd + (h * n + v_idx) * kGkd) : (h * kGkd)) + d0;
    const int64_t pitch = v_idx < n ? k->kp : k->qp;
    const uint16_t *const src = (v_idx < n ? k->k + (int64_t)(h * n + v_idx) * kGkd : k->q + (int64_t)h * kGkd) + d0 + (int64_t)(b0 + t0) * pitch, *const cw = k->cw + (int64_t)ch * k->cw_ld;
    const int64_t ld = k->cw_ld;
    if constexpr (W)
#pragma unroll
        for (int i = 0; i < 4; ++i) d.cw[i] = *(const uint2*)(cw + i * ld);
    if (PW && t0 == 0) {
        const uint16_t* const cs = k->cstate + (int64_t)cslot * k->cs0 + (int64_t)ch * k->cs1 + gdp_win_from(coff, k->cslen);
        const int64_t cs1 = k->cs1;
#pragma unroll
        for (int i = 0; i < 4; ++i) d.wp[i] = *(const gdp_u32x2_a2*)(cs + i * cs1);
    } else if (t0 == 0) {
        const uint16_t* const cs = k->cstate + (int64_t)cslot * k->cs0 + (int64_t)ch * k->cs1 + (int64_t)coff * k->cs2;
        const int64_t cs1 = k->cs1, cs2 = k->cs2;
#pragma unroll
        for (int r = 0; r < 3; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) d.win[r][i] = ldg_u16(cs + i * cs1 + r * cs2);      /* a register each: joining two would wait for them */
    } else {
#pragma unroll
        for (int r = 0; r < 3; ++r) d.old[r] = *(const uint2*)(src + (r - 3) * pitch);
    }
#pragma unroll
    for (int t = 0; t < CH; ++t) d.tk[t] = *(const uint2*)(src + min(t, ct - 1) * pitch);
}
template <int CH, bool PW>
__device__ __forceinline__ void gdp_qk_arrive(GdpQkIn<CH, PW>& d, bool window, bool clear, int coff = 0, int cslen = 0) {
    if (PW && window) {
#pragma unroll
        for (int i = 0; i < 4; ++i) d.wp[i] = gdp_win_front(d.wp[i], coff, cslen);
        d.old[0] = make_uint2(gdp_lo_lo(d.wp[0].x, d.wp[1].x), gdp_lo_lo(d.wp[2].x, d.wp[3].x));
        d.old[1] = make_uint2(gdp_hi_hi(d.wp[0].x, d.wp[1].x), gdp_hi_hi(d.wp[2].x, d.wp[3].x));
        d.old[2] = make_uint2(gdp_lo_lo(d.wp[0].y, d.wp[1].y), gdp_lo_lo(d.wp[2].y, d.wp[3].y));
    }
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (!PW && window) {
#pragma unroll
            for (int i = 0; i < 4; ++i) gdp_arrive(d.win[r][i]);
            d.old[r] = make_uint2(d.win[r][0] | (d.win[r][1] << 16), d.win[r][2] | (d.win[r][3] << 16));
        }
        if (clear) d.old[r] = make_uint2(0u, 0u);
    }
}
/* one value vector's convolution, C channels a lane (1 or 2) */
template <int CH, int C, bool PW = false> struct GdpVIn { uint2 cw[C]; uint32_t old[3][C], tk[CH]; uint2 wp[C]; };
template <int CH, int C, bool W = true, bool PW = false>
__device__ __forceinline__ void gdp_v_fetch(GdpVIn<CH, C, PW>& d, const NemoGdpFusedKarg k, int vj_idx, int ve, int n, int h, int cslot, int coff, int b0, int t0, int ct) {
    const int ch = k->H * (1 + n) * kGkd + h * n * 64 + vj_idx * 64 + ve;
    const int64_t pitch = k->vp, cs1 = k->cs1, cs2 = k->cs2;
    const uint16_t *const src = k->v + (int64_t)(h * n + vj_idx) * 64 + ve + (int64_t)(b0 + t0) * pitch, *const cs = k->cstate + (int64_t)cslot * k->cs0 + (int64_t)ch * cs1 + (int64_t)coff * cs2;
    if constexpr (W)
#pragma unroll
        for (int i = 0; i < C; ++i) d.cw[i] = *(const uint2*)(k->cw + (int64_t)(ch + i) * k->cw_ld);
    if (PW && t0 == 0) {
        const uint16_t* const cp = k->cstate + (int64_t)cslot * k->cs0 + (int64_t)ch * cs1 + gdp_win_from(coff, k->cslen);
#pragma unroll
        for (int i = 0; i < C; ++i) d.wp[i] = *(const gdp_u32x2_a2*)(cp + i * cs1);
    } else
#pragma unroll
    for (int r = 0; r < 3; ++r)
#pragma unroll
        for (int i = 0; i < C; ++i) d.old[r][i] = ldg_u16(t0 == 0 ? cs + i * cs1 + r * cs2 : src + (r - 3) * pitch + i);
#pragma unroll
    for (int t = 0; t < CH; ++t) {
        const uint16_t* const p = src + min(t, ct - 1) * pitch;
        if constexpr (C == 2) d.tk[t] = *(const gdp_u32_a2*)p; else d.tk[t] = ldg_u16(p);
    }
}
/* its three rows in front, two channels in a word where a lane has two */
template <int CH, int C, bool PW>
__device__ __forceinline__ void gdp_v_arrive(GdpVIn<CH, C, PW>& d, bool window, int coff, int cslen) {
    if (!PW || !window) return;
#pragma unroll
    for (int i = 0; i < C; ++i) d.wp[i] = gdp_win_front(d.wp[i], coff, cslen);
#pragma unroll
    for (int i = 0; i < C; ++i) { d.old[0][i] = d.wp[i].x & 0xffffu; d.old[1][i] = d.wp[i].x >> 16; d.old[2][i] = d.wp[i].y & 0xffffu; }
}
/* a row of its window, two channels in a word where a lane has two */
template <int C> __device__ __forceinline__ uint32_t gdp_v_pack(uint32_t (&u)[C]) {
#pragma unroll
    for (int i = 0; i < C; ++i) gdp_arrive(u[i]);
    if constexpr (C == 2) return u[0] | (u[1] << 16); else return u[0];
}
