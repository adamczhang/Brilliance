// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_gdp_scan3.h: the scan over a prompt's blocks for three reflections a token (HN == 3), as nemo_gdp_scan_v16_kernel: the same sums, roundings and scratch, another way to fetch.
 *   - A block's global loads are straight-line code: every lane loads every register, at an address clamped into the block, and what lies past the end is masked when it is staged. In the other form
 *     loads sit under branches and their registers are zeroed first; the compiler then waits for ALL loads in flight, once in the middle of the fetch and once in front of each block: two trips to memory a block.
 *   - DEPTH blocks are asked for ahead of the one that runs. Each has registers of its own and the loop holds a copy of the body for each: a register in flight is never copied.
 *   - The factors Tw and Pt never go through LDS: a lane loads the fragments its own products take, 16 bytes each, straight into registers. The inner index of those products runs in the order the
 *     scratch has (lane 0 .. 15 columns 0 .. 7 of 16, lane 16 .. 31 columns 8 .. 15), for the factor and for x alike, so nothing is shuffled.
 *   - Three barriers a block: staged | phase 1 | phase 2. Phase 3 takes the keys from registers (read in phase 1) and U' from memory of its own, so a wave that is through stages the next block at once.
 *   - HALVES = 2: a workgroup of 512 lanes takes 32 value rows. The halves work as two workgroups of 16 rows would, but keys, queries and factors are loaded and staged once for both.
 *   - nemo_gdp_scan3_prep_kernel: a long prompt goes in parts, and the next part's prep runs beside the scan of this one.
 * Included by r4d_gdp_chunk_nemo.hip, inside its namespace. */

template <int HALVES>
struct alignas(16) ScanSmem3 {
    static constexpr int kQhRows = 22;      /* tokens that can end in a block of 64 reflections */
    uint16_t kr[kGcl][kGkp16];
    uint16_t hi[HALVES][kGvs16][kGkp16], lo[HALVES][kGvs16][kGkp16];
    uint16_t xh[HALVES][kGvs16][kGwtp16], xl[HALVES][kGvs16][kGwtp16];      /* xh: first the values, each replaced by the lane that read it */
    uint16_t uhi[HALVES][kGvs16][kGwtp16], ulo[HALVES][kGvs16][kGwtp16];    /* phase 3 reads them while others stage the next block: shares its place with nothing */
    float egr[kGcl], egq[kGqr], egl, pad_;
    float qh_tmp[HALVES][kQhRows][18];
};
static_assert(sizeof(ScanSmem3<1>) <= 43520, "three workgroups a WGP");
static_assert(sizeof(ScanSmem3<2>) <= 65536, "the limit of a workgroup");

typedef const __attribute__((address_space(1))) char* gdp3_mem;      /* card memory: a pointer the compiler cannot follow would be loaded through the slower flat instructions */
#define GDP3_AT(T, p) (*(const __attribute__((address_space(1))) T*)(p))

/* the registers one block's loads arrive in */
template <int HALVES>
struct ScanLoads {
    r4d_u32x4 k[4 / HALVES], p[8], m[8];      /* p: phase 1's left or right operand, 16 rows of keys (waves 0 .. 3) or of queries; m: high and low half of the factor, 16 inner columns after 16 */
    uint32_t v[4];
    float e;
};

/* which product of phase 2 a wave of a half computes: 0 .. 3 = 16 rows of Tw, 4 and 5 = 16 rows of Pt, -1 = none */
__device__ __forceinline__ int gdp3_role(int w) { return w == 0 ? 0 : w == 6 ? 1 : w == 2 ? 2 : w == 3 ? 3 : w == 4 || w == 5 ? w : -1; }

/* where a lane's fragments lie in a block's factors as nemo_gdp_prep_kernel<3> packs them, in bf16 from the start of the block's Tw (roles 0 .. 3) or Pt: columns 8 hi .. + 7 of the high half, of its
 * third 16 columns (Tw's rows 32 .. 47 have them elsewhere), of the low half. The next 16 columns follow 16 values on. row: of Tw or of Pt. The same for every block. */
struct FactorAt { int h, h2, l, row; bool pt; };
__device__ __forceinline__ FactorAt gdp3_factor_at(int role, int lo, int hi) {
    const int c = 8 * hi;
    int h = 0, l = 0, row = lo;
    if (role == 0) { h = lo * 32;         l = h + 16; }
    if (role == 1) { h = 512 + lo * 64;   l = h + 32;  row = 16 + lo; }
    if (role == 2) { h = 1536 + lo * 32;  l = 2064 + lo * 64; row = 32 + lo; }
    if (role == 3) { h = 3072 + lo * 128; l = h + 64;  row = 48 + lo; }
    if (role == 4) { h = lo * 96;         l = h + 48; }
    if (role == 5) { h = 1536 + lo * 128; l = h + 64;  row = 16 + lo; }
    const int h2 = role == 2 ? 2048 + lo * 64 : h + 32;
    return { h + c, h2 + c, l + c, row, role >= 4 };
}

/* 16 bytes of an LDS row: columns 8 hi .. 8 hi + 7, the order of gdp3_factor_at */
__device__ __forceinline__ v8bf gdp3_frag(const char* sb, unsigned off) {
    const uint2* pw = (const uint2*)(sb + off);
    union { uint2 w[2]; v8bf f; } u;
    u.w[0] = pw[0];
    u.w[1] = pw[1];
    return u.f;
}

/* factor (registers) times x (LDS) over KSTEPS x 16 inner columns, high x high, high x low, low x high; X_FIRST: x is the left operand */
template <int KSTEPS, bool X_FIRST>
__device__ __forceinline__ void gdp3_mma_factor(const char* sbase, const r4d_u32x4 (&m)[8], unsigned oXh, unsigned oXl, v8f& a0, v8f& a1, v8f& a2) {
    LDSOPAQUE(oXh); LDSOPAQUE(oXl);
    sched_barrier();
#pragma unroll
    for (int ks = 0; ks < KSTEPS; ++ks) {
        const unsigned ko = (unsigned)(ks * 32);
        const v8bf fh = __builtin_bit_cast(v8bf, m[2 * ks]), fl = __builtin_bit_cast(v8bf, m[2 * ks + 1]);
        const v8bf xh = gdp3_frag(sbase, oXh + ko), xl = gdp3_frag(sbase, oXl + ko);
        a0 = X_FIRST ? mma(xh, fh, a0) : mma(fh, xh, a0);
        a1 = X_FIRST ? mma(xl, fh, a1) : mma(fh, xl, a1);
        a2 = X_FIRST ? mma(xh, fl, a2) : mma(fl, xh, a2);
    }
    __builtin_amdgcn_sched_group_barrier(0x100, 2 * KSTEPS, 0);
    __builtin_amdgcn_sched_group_barrier(0x008, 3 * KSTEPS, 0);
    sched_barrier();
}

/* fragTO_b32 in two parts: the loads, and the transposition behind them */
__device__ __forceinline__ v8bf gdp3_transpose(const uint32_t (&d)[4], bool odd) {
    const uint32_t a0 = __builtin_amdgcn_perm(d[1], d[0], 0x05040100u), b0 = __builtin_amdgcn_perm(d[1], d[0], 0x07060302u);
    const uint32_t a1 = __builtin_amdgcn_perm(d[3], d[2], 0x05040100u), b1 = __builtin_amdgcn_perm(d[3], d[2], 0x07060302u);
    const uint32_t r0 = r4d_xor_lane_u32<1>(odd ? a0 : b0), r1 = r4d_xor_lane_u32<1>(odd ? a1 : b1);
    const r4d_u32x4 w = { odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1 };
    return __builtin_bit_cast(v8bf, w);
}

/* blocks from .. to - 1 of the prompt (to may lie past its end); from > 0: the launch before left the state of block from - 1 in its slot */
template <int DEPTH, int HALVES>
__device__ __forceinline__ void nemo_gdp_scan3_body(ScanSmem3<HALVES>& sm, const int h, const int slice, const int s, const NemoGdpChunkArgs& g, const GdpScr& sc, const int from, const int to) {
    constexpr int kQhRows = ScanSmem3<HALVES>::kQhRows, kThr = 256 * HALVES;
    const char* const sbase = (const char*)&sm;
    const int all = (int)threadIdx.x, half = HALVES == 2 ? all >> 8 : 0, tid = all & 255;      /* tid: the lane within its half */
    const int sl = slice * HALVES + half, w = tid >> 5, lane = tid & 31, lo = lane & 15, hi = lane >> 4;
    const int b0 = g.cu[s], e0 = g.cu[s + 1];
    if (e0 <= b0 || g.iw < 1) return;
    const int slot = g.sidx[(int64_t)s * g.is0];
    if (slot < 0) {
        if (from > 0) return;
        for (int idx = tid; idx < (e0 - b0) * kGvs16; idx += 256)
            g.o[(int64_t)(b0 + idx / kGvs16) * g.op + (int64_t)h * g.V + sl * kGvs16 + idx % kGvs16] = 0;
        return;
    }
    if (slot >= g.slots) return;
    const bool warm = from > 0 || !g.init || g.init[s] != 0;
    const int64_t sbase_st = (int64_t)slot * g.ss0 + (int64_t)h * g.ss1;

    v8f St;
    if (warm) {
        const float* sp = g.state + sbase_st + (int64_t)(sl * kGvs16 + lo) * kGkd + w * 16 + 8 * hi;
        const float4 a = *(const float4*)sp, b = *(const float4*)(sp + 4);
        St[0] = a.x; St[1] = a.y; St[2] = a.z; St[3] = a.w;
        St[4] = b.x; St[5] = b.y; St[6] = b.z; St[7] = b.w;
    } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) St[r] = 0.f;
    }

    const int steps = (e0 - b0) * 3, first = from * kGcl, end = to < (1 << 20) ? min(steps, to * kGcl) : steps, last = ((end - 1) / kGcl) * kGcl;
    const int64_t srow0 = (int64_t)h * sc.S + (int64_t)b0 * 3;
    const int role = gdp3_role(w);
    const FactorAt at = gdp3_factor_at(role, lo, hi);
    const r4d_u32x4 z4 = { 0u, 0u, 0u, 0u };
    struct Geo { int Lc, tok, nq; };
    auto geo = [&](int c0) __attribute__((always_inline)) -> Geo {
        const int Lc = min(steps - c0, kGcl), c0_div = divn_c<3>(c0), qbase = 2 - (c0 - c0_div * 3);
        return { Lc, b0 + c0_div, divn_c<3>(Lc - 1 - qbase) + 1 };      /* the last reflection ends a token, so nq >= 1 */
    };
    /* A load's address is a base that all lanes share, made anew for each block in scalar registers, and a lane's 32-bit offset in bytes: with 64-bit addresses per lane a block's fetches took more vector instructions than its
     * products. Hidden from the compiler, which otherwise folds the base into the lane's part. */
    auto base = [&](const void* x) __attribute__((always_inline)) -> gdp3_mem {
        gdp3_mem c = (gdp3_mem)x;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+s"(c));
#endif
        return c;
    };
    const unsigned kpb = (unsigned)g.kp * 2u, qpb = (unsigned)g.qp * 2u, vpb = (unsigned)g.vp * 2u;
    /* keys, queries, values, scales of block c0: asked for only, nothing here waits */
    auto fetch = [&](int c0, ScanLoads<HALVES>& d) __attribute__((always_inline)) {
        const Geo b = geo(c0);
        const int c0_div = b.tok - b0, c0_mod = c0 - 3 * c0_div;      /* of the block's first reflection: its token, its place there */
        const uint16_t *const kb0 = g.k + (int64_t)b.tok * g.kp + (int64_t)(h * 3) * kGkd, *const qb0 = g.q + (int64_t)b.tok * g.qp + (int64_t)h * kGkd;
        const gdp3_mem kb = base(kb0);
        const gdp3_mem vb = base(g.v + (int64_t)b.tok * g.vp + (int64_t)(h * 3) * g.V);
        auto third = [](int x) __attribute__((always_inline)) { return (int)((unsigned)(x * 171) >> 9); };      /* x / 3 below 512 */
#pragma unroll
        for (int i = 0; i < 4 / HALVES; ++i) {
            const int x = c0_mod + min((all >> 4) + 16 * HALVES * i, b.Lc - 1), tq = third(x);
            d.k[i] = GDP3_AT(r4d_u32x4, kb + ((unsigned)tq * kpb + (unsigned)((x - tq * 3) * (kGkd * 2) + (all & 15) * 16)));
        }
        /* A row past the block's end is its last one again: what comes of it only meets zeroed keys (phase 3's, from LDS) or unused outputs. */
        const bool keys = __builtin_amdgcn_readfirstlane(w) < 4;
        const int xp = c0_mod + min(w * 16 + lo, b.Lc - 1), tp = third(xp);
        const unsigned at_p = keys ? (unsigned)tp * kpb + (unsigned)((xp - tp * 3) * (kGkd * 2) + 16 * hi)
                                   : (unsigned)min((w & 1) * 16 + lo, b.nq - 1) * qpb + (unsigned)((w >> 1 & 1) * kGkd + 16 * hi);
        const gdp3_mem pb = base(keys ? (const void*)kb0 : (const void*)qb0);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) d.p[ks] = GDP3_AT(r4d_u32x4, pb + at_p + (keys ? 32 * ks : 32 * (ks & 3)));
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int x = c0_mod + min((tid >> 4) * 4 + r, b.Lc - 1), tq = third(x);
            d.v[r] = GDP3_AT(uint16_t, vb + ((unsigned)tq * vpb + (unsigned)(((x - tq * 3) * g.V + sl * kGvs16 + lo) * 2)));
        }
        const float* const fac = (const float*)(sc.fac + srow0 + c0);
        const float* const ep = tid < kGcl ? fac + 2 * min(tid, b.Lc - 1)
                              : tid < kGcl + kGqr ? sc.eq + (int64_t)h * sc.T + b.tok + min(tid - kGcl, b.nq - 1) : fac + 1;
        d.e = *ep;
    };
    const bool pt = __builtin_amdgcn_readfirstlane(role) >= 4;
    auto fetch_factors = [&](int c0, ScanLoads<HALVES>& d) __attribute__((always_inline)) {
        const Geo b = geo(c0);
        /* A row past the block's end: the block's first bytes, which only ever meet zeroed keys or unused outputs. Columns a wave has no use for lie behind its own, inside the block's scratch. */
        const gdp3_mem fb = base(pt ? sc.pt + ((int64_t)h * sc.T + b.tok) * 128 : sc.tw + (srow0 + c0) * 128);
        const bool in = at.row < (pt ? b.nq : b.Lc);
        const unsigned ph = in ? at.h * 2 : 0, ph2 = in ? at.h2 * 2 : 0, pl = in ? at.l * 2 : 0;
        const unsigned step = in ? 32u : 0u;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            d.m[2 * ks]     = GDP3_AT(r4d_u32x4, ks == 2 ? fb + ph2 : fb + ph + step * ks);
            d.m[2 * ks + 1] = GDP3_AT(r4d_u32x4, fb + pl + step * ks);
        }
    };

    /* one block; d holds its loads, and is asked to hold those of block `next` as soon as they are staged */
    auto block = [&](int c0, int next, ScanLoads<HALVES>& d) __attribute__((always_inline)) {
        const Geo b = geo(c0);
        const int ahead = min(next, last);
        split8_v8f_u2(St, &sm.hi[half][lo][w * 16 + 8 * hi], &sm.lo[half][lo][w * 16 + 8 * hi]);
#pragma unroll
        for (int i = 0; i < 4 / HALVES; ++i) {
            const int row = (all >> 4) + 16 * HALVES * i;
            st_u4_u2(&sm.kr[row][(all & 15) * 8], row < b.Lc ? d.k[i] : z4);
        }
        *(uint2*)&sm.xh[half][lo][(tid >> 4) * 4] = make_uint2(d.v[0] | (d.v[1] << 16), d.v[2] | (d.v[3] << 16));
        if (all < kGcl)                     sm.egr[tid]        = d.e;
        else if (all < kGcl + kGqr)         sm.egq[tid - kGcl] = d.e;
        else if (all == kGcl + kGqr)        sm.egl             = d.e;
        lds_barrier();
        const float el = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, sm.egl)));

        /* the keys as phase 3 takes them, on their way to registers beside phase 1's own (HALVES == 2);
         * HALVES == 1 reloads each 16-row slice from sm.kr in phase 3 to stay <= 192 VGPRs with 0 spills. */
        const bool odd = (lo & 1) != 0;
        const unsigned oKr_base = (unsigned)((const char*)&sm.kr[0][0] - sbase) +
                                  (unsigned)(((4 * hi + (odd ? 8 : 0)) * kGkp16 + w * 16 + (lo & ~1)) * 2);
        uint32_t kt[HALVES == 2 ? 4 : 1][4];
        if constexpr (HALVES == 2) {
            unsigned oKr = oKr_base;
            LDSOPAQUE(oKr);
#pragma unroll
            for (int i = 0; i < 16; ++i) kt[i >> 2][i & 3] = *(const uint32_t*)(sbase + oKr + (unsigned)(((i >> 2) * 16 + (i & 3)) * kGkp16 * 2));
        }

        /* a lane's 16 bytes of 16 columns lie side by side, in the state's halves in LDS as in the keys and queries, which come straight from memory */
        auto frag_off = [&](const uint16_t* buf) __attribute__((always_inline)) { return (unsigned)((const char*)buf - sbase) + (unsigned)((lo * kGkp16 + 8 * hi) * 2); };
        /* Phase 1: R -> x^T (w 0-3) || split-K q.H0 (w 4-7). */
        v8f qh = {};
        if (w < 4) {
            unsigned oBh = frag_off(&sm.hi[half][0][0]), oBl = frag_off(&sm.lo[half][0][0]);
            LDSOPAQUE(oBh); LDSOPAQUE(oBl);
            v8f acc = {}, acl = {};
            sched_barrier();
#pragma unroll
            for (int ks = 0; ks < kGkd / 16; ++ks) {
                const unsigned ko = (unsigned)(ks * 32);
                const v8bf a = __builtin_bit_cast(v8bf, d.p[ks]);
                acc = mma(a, gdp3_frag(sbase, oBh + ko), acc);
                acl = mma(a, gdp3_frag(sbase, oBl + ko), acl);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
            }
            sched_barrier();
            acc += acl;
            const int i0 = w * 16 + 8 * hi;
            const uint2 va = *(const uint2*)&sm.xh[half][lo][i0], vb = *(const uint2*)&sm.xh[half][lo][i0 + 4];
            const float vv[8] = { bf16w_lo(va.x), bf16w_hi(va.x), bf16w_lo(va.y), bf16w_hi(va.y), bf16w_lo(vb.x), bf16w_hi(vb.x), bf16w_lo(vb.y), bf16w_hi(vb.y) };
            v8f xv;
#pragma unroll
            for (int r = 0; r < 8; ++r) xv[r] = vv[r] - sm.egr[i0 + r] * acc[r];
            split8_v8f_u2(xv, &sm.xh[half][lo][i0], &sm.xl[half][lo][i0]);
        } else {
            const int qt = w & 1, khalf = w >= 6 ? 1 : 0;
            const unsigned kbase_b = (unsigned)(khalf * 4 * 32);
            unsigned oAh = frag_off(&sm.hi[half][0][0]) + kbase_b, oAl = frag_off(&sm.lo[half][0][0]) + kbase_b;
            LDSOPAQUE(oAh); LDSOPAQUE(oAl);
            v8f acc = {}, acl = {};
            sched_barrier();
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const unsigned ko = (unsigned)(ks * 32);
                const v8bf q = __builtin_bit_cast(v8bf, d.p[ks]);
                acc = mma(gdp3_frag(sbase, oAh + ko), q, acc);
                acl = mma(gdp3_frag(sbase, oAl + ko), q, acl);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
            }
            sched_barrier();
            acc += acl;
            const int qi = qt * 16 + lo;
            const float eq = sm.egq[qi];
#pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] *= eq;
            if (khalf == 0) {
                qh = acc;
            } else if (qi < kQhRows) {
                float* dst = &sm.qh_tmp[half][qi][8 * hi];
                *(float2*)(dst + 0) = make_float2(acc[0], acc[1]);
                *(float2*)(dst + 2) = make_float2(acc[2], acc[3]);
                *(float2*)(dst + 4) = make_float2(acc[4], acc[5]);
                *(float2*)(dst + 6) = make_float2(acc[6], acc[7]);
            }
        }
        lds_barrier();

        if constexpr (HALVES == 2) fetch(ahead, d);      /* p and the others are free now */

        /* Phase 2: Tw x -> U'^T || Pt x -> o. */
        unsigned oXh = (unsigned)((const char*)&sm.xh[half][0][0] - sbase) + (unsigned)((lo * kGwtp16 + 8 * hi) * 2);
        unsigned oXl = (unsigned)((const char*)&sm.xl[half][0][0] - sbase) + (unsigned)((lo * kGwtp16 + 8 * hi) * 2);
        if (role >= 0 && role < 4) {
            if (role * 16 < b.Lc) {
                v8f a0 = {}, a1 = {}, a2 = {};
                if (role == 3)      gdp3_mma_factor<4, false>(sbase, d.m, oXh, oXl, a0, a1, a2);
                else if (role == 2) gdp3_mma_factor<3, false>(sbase, d.m, oXh, oXl, a0, a1, a2);
                else if (role == 1) gdp3_mma_factor<2, false>(sbase, d.m, oXh, oXl, a0, a1, a2);
                else                gdp3_mma_factor<1, false>(sbase, d.m, oXh, oXl, a0, a1, a2);
                split8_v8f_u2(a0 + (a1 + a2), &sm.uhi[half][lo][role * 16 + 8 * hi], &sm.ulo[half][lo][role * 16 + 8 * hi]);
            } else {
                st_u4_u2(&sm.uhi[half][lo][role * 16 + 8 * hi], z4);
                st_u4_u2(&sm.ulo[half][lo][role * 16 + 8 * hi], z4);
            }
        } else if (w == 4 || w == 5) {
            const int q_off = w == 5 ? 16 : 0;
            if (q_off < b.nq) {
                const int qi = q_off + lo;
                v8f oa = {}, o1 = {}, o2 = {};
                if (qi < b.nq) {
                    const float* src = &sm.qh_tmp[half][qi][8 * hi];
                    const float2 t0 = *(const float2*)(src + 0), t1 = *(const float2*)(src + 2), t2 = *(const float2*)(src + 4), t3 = *(const float2*)(src + 6);
                    oa[0] = qh[0] + t0.x; oa[1] = qh[1] + t0.y; oa[2] = qh[2] + t1.x; oa[3] = qh[3] + t1.y;
                    oa[4] = qh[4] + t2.x; oa[5] = qh[5] + t2.y; oa[6] = qh[6] + t3.x; oa[7] = qh[7] + t3.y;
                }
                if (w == 4) gdp3_mma_factor<3, true>(sbase, d.m, oXh, oXl, oa, o1, o2);
                else        gdp3_mma_factor<4, true>(sbase, d.m, oXh, oXl, oa, o1, o2);
                oa += o1 + o2;
                if (qi < b.nq) {
                    uint16_t* dst = g.o + (int64_t)(b.tok + qi) * g.op + (int64_t)h * g.V + sl * kGvs16 + 8 * hi;
                    if (g.o_aligned) {
                        *(r4d_u32x4*)dst = r4d_u32x4{ bf16x2_rne_nan(oa[0], oa[1]), bf16x2_rne_nan(oa[2], oa[3]), bf16x2_rne_nan(oa[4], oa[5]), bf16x2_rne_nan(oa[6], oa[7]) };
                    } else {
#pragma unroll
                        for (int r = 0; r < 8; ++r) dst[r] = (uint16_t)(bf16_hi_rne_nan(oa[r]) >> 16);
                    }
                }
            }
        }
        lds_barrier();
        if constexpr (HALVES == 1) fetch(ahead, d);
        fetch_factors(ahead, d);

        /* Phase 3: state update. */
        {
#pragma unroll
            for (int r = 0; r < 8; ++r) St[r] *= el;
            unsigned oUh = lds_row_off(sbase, &sm.uhi[half][0][0], kGwtp16, 0, lane);
            unsigned oUl = lds_row_off(sbase, &sm.ulo[half][0][0], kGwtp16, 0, lane);
            LDSOPAQUE(oUh); LDSOPAQUE(oUl);
            v8f Sl = {};
            sched_barrier();
#pragma unroll
            for (int ks = 0; ks < kGcl / 16; ++ks) {
                const unsigned ko = (unsigned)(ks * 32);
                v8bf a;
                if constexpr (HALVES == 2) {
                    a = gdp3_transpose(kt[ks], odd);
                } else {
                    uint32_t k_cur[4];
                    unsigned oKr = oKr_base;
                    LDSOPAQUE(oKr);
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        k_cur[r] = *(const uint32_t*)(sbase + oKr + (unsigned)((ks * 16 + r) * kGkp16 * 2));
                    a = gdp3_transpose(k_cur, odd);
                }
                St = mma(a, fragO(sbase, oUh + ko), St);
                Sl = mma(a, fragO(sbase, oUl + ko), Sl);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 2, 0);
            }
            sched_barrier();
            St += Sl;
        }
    };

    ScanLoads<HALVES> da;
    /* in the order the loop has them: mixed up in front of it, the compiler would count the scales as the newest loads and let every block wait for the factors before it stages */
    fetch(first, da);
    sched_barrier();
    fetch_factors(first, da);
    if constexpr (DEPTH == 1) {
        for (int c0 = first; c0 < end; c0 += kGcl) {
            block(c0, c0 + kGcl, da);
        }
    } else {
        /* Pairs of blocks, without a way out between the two: with one the compiler would count, at the top of a pair, with the loads of one block in flight instead of two, and wait for the rest.
         * So of an odd number of blocks the first runs by itself, in front of the loop. */
        ScanLoads<HALVES> db;
        int c0 = first;
        if ((((last - first) / kGcl) & 1) == 0) {
            block(first, first + kGcl, da);
            c0 = first + kGcl;
        }
        fetch(min(c0 + kGcl, last), db);
        sched_barrier();
        fetch_factors(min(c0 + kGcl, last), db);
        for (; c0 < end; c0 += 2 * kGcl) {
            block(c0, c0 + 2 * kGcl, da);
            block(c0 + kGcl, c0 + 3 * kGcl, db);
        }
    }

    float* sp = g.state + sbase_st + (int64_t)(sl * kGvs16 + lo) * kGkd + w * 16 + 8 * hi;
    *(float4*)sp       = make_float4(St[0], St[1], St[2], St[3]);
    *(float4*)(sp + 4) = make_float4(St[4], St[5], St[6], St[7]);
}

template <int DEPTH, int HALVES>
__global__ __launch_bounds__(256 * HALVES) __attribute__((amdgpu_waves_per_eu(8)))
void nemo_gdp_scan3_kernel(NemoGdpChunkArgs g, GdpScr sc, int from, int to) {
    extern __shared__ __align__(16) unsigned char sm_raw[];
    auto& sm = *reinterpret_cast<ScanSmem3<HALVES>*>(sm_raw);
    const int lin = (int)__builtin_amdgcn_readfirstlane(blockIdx.x);
    const int nsl = g.V / (HALVES * kGvs16);
    const int h   = lin % g.H;
    const int rem = lin / g.H;
    const int sl  = rem % nsl;
    const int s   = rem / nsl;
    nemo_gdp_scan3_body<DEPTH, HALVES>(sm, h, sl, s, g, sc, from, to);
}

/* One launch, two kinds of workgroups (one sequence, an even number of heads): the first H V / 32 scan blocks from .. to - 1; the others prepare blocks to .. next - 1, a block of two heads each, for the launch after this
 * one. The scan is a chain: it leaves a quarter of the card's WGPs empty and mostly waits on the others, and the prep runs there. Neither reads what the other writes. Eight waves a SIMD: two workgroups a WGP. */
struct alignas(16) ScanPrepSmem {
    union { ScanSmem3<2> scan; PrepSmem prep[2]; };
};
static_assert(sizeof(ScanPrepSmem) <= 65536, "two workgroups a WGP");
constexpr int kGpart = 48;      /* blocks a part: keys, queries and factors of two parts are 50 MB at 12 heads, which the caches hold until the scan reads them */
constexpr int kGpartShort = 32, kGpartsShort = 112;      /* prompts of up to so many blocks (some 2,400 tokens): smaller parts, since the first one's prep has nothing beside it (1,024 to 1,400 tokens -6 %, 2,048 -2 %) */

__global__ __launch_bounds__(512) R4D_WAVES(8)
void nemo_gdp_scan3_prep_kernel(NemoGdpChunkArgs g, GdpScr sc, int from, int to, int next) {
    __shared__ ScanPrepSmem sm;
    const int at = (int)blockIdx.x, scans = g.H * (g.V / (2 * kGvs16));
    if (at < scans) {
        nemo_gdp_scan3_body<1, 2>(sm.scan, at % g.H, at / g.H, 0, g, sc, from, to);
    } else {
        const int i = at - scans, two = g.H / 2, blk = to + i / two, half = (int)threadIdx.x >> 8;
        if (blk < next) nemo_gdp_prep_body<3>(sm.prep[half], blk, 2 * (i % two) + half, (int)threadIdx.x & 255, g, sc);
    }
}
