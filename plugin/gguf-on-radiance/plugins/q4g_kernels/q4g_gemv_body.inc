// MODIFIED for Brilliance: plain launches only.
/* gg_gemv_kernel's body (q4g_kernels.hip), included in that kernel with XF = kXfNone and in gg_gemv_x_kernel
 * (G3's folds) with its XF. Kept in the kernel itself rather than a shared inline function so the base kernels
 * compile to the instructions they had: the same function, its argument the same by-value kernel argument. */
    using Q = Gg<T>;
    constexpr int XK = XF & kXfKind;                /* the fold (gg_xf8) */
    constexpr bool NT = (XF & kXfNt) != 0;          /* B8: the hinted weight reads */
    constexpr int XS = XK == kXfPair ? kXfNone : XK;  /* the staging (B13 stages plainly) */
    static_assert(XK != kXfPair || !MOE, "B13: dense rows only");
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    __shared__ int s_nlive;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    if constexpr ((PF & 1) == 0) gg_load_table<T>(gg_smem);
    const void* tab = gg_smem;
    int* live = (int*)(gg_smem + A.live_off);
    float* xs = (float*)(gg_smem + A.x_off);
    constexpr int RG = GW * RPW;                    /* GW: the kernel's waves a block (B18) */
    const int nrg = (A.N + RG - 1) / RG;
    const int UK = A.K / Q::QK * Q::UPB;              /* units a row */
    const int XRC = A.KC + A.KC / 8;                  /* floats a chunked row */
    int n_items = A.ipe;
    /* B6 bit 0: the first pass's table, staged activations and this wave's first weight load group, all loaded
     * before any is stored, then one barrier (below). The loop then skips that pass's staging. */
    uint32_t pre[kGgUF<T, RPW>][RPW][Q::NR];
    bool have_pre = false, have_x = false;
    if constexpr ((PF & 1) != 0) {
        static_assert(!MOE, "B6: dense rows only");
        int pb = (int)blockIdx.x;                     /* the block's first work item */
        const uint8_t* pw = A.w;
        if constexpr (XK == kXfPair)
            if (pb >= A.ipe) { pb -= A.ipe; pw = static_cast<const GgFoldArgs&>(A).w2; }
        const int rg0 = pb * A.rgpi, n0 = rg0 * RG + wave * RPW;
        const int mc = min(A.XM, A.M);                /* the first pass: p0 = 0 */
        const bool whole = mc <= A.XLM;
        const int k1 = whole ? A.K : min(A.KC, A.K);  /* its staged values: all of K, or its first chunk */
        const bool run = pb < n_items && rg0 < nrg;   /* block-uniform */
        /* Every load issued (a row past N reads row 0), none behind a branch, so the stores below wait only for
         * the table and the activations, not for the weights. */
        const r4d_u32x4 tv = gg_table_ld<T>();
        uint32_t xq[kGgPreX][4];
        gg_stage_ld<XS>(A, mc, k1, xq);
        {
            bool ok[RPW];
            const uint8_t* wr[RPW];
            gg_rowptr<T, RPW>(A, pw, n0, ok, wr);
            gg_ldgrp_all<T, RPW, NT>(wr, lane, k1 / Q::QK * Q::UPB, pre);
        }
        have_pre = run && n0 < A.N;
        gg_table_st<T>(gg_smem, tv);
        if (run) gg_stage_st(xs, mc, k1, whole ? A.XR : XRC, xq);
        have_x = run;
    }
    if constexpr (MOE) {
        /* The experts with rows, in ascending order. */
        if (wave == 0) {
            int cnt = 0;
            for (int e0 = 0; e0 < A.n_expert; e0 += 32) {
                const int e = e0 + lane;
                int s = 0, t = 0;
                if (e < A.n_expert) gg_range(A.off, e, A.n_expert, A.M, &s, &t);
                const bool nz = e < A.n_expert && t > s;
                const uint32_t bal = gg_ballot32(nz);
                if (nz) live[cnt + __builtin_popcount(bal & ((1u << lane) - 1u))] = e;
                cnt += __builtin_popcount(bal);
            }
            if (lane == 0) s_nlive = cnt;
        }
        __syncthreads();
        n_items = s_nlive * A.ipe;
    } else if constexpr ((PF & 1) != 0) {
        lds_barrier();                                /* LDS only: the weight loads stay in flight */
    } else {
        __syncthreads();
    }
    if constexpr (XK == kXfPair) n_items = 2 * A.ipe;
    int cur_e = -1, cur_p = -1;                       /* the rows the LDS buffer holds whole */
    if constexpr ((PF & 1) != 0)
        if (have_x && min(A.XM, A.M) <= A.XLM) { cur_e = 0; cur_p = 0; have_x = false; }
    for (int it = (int)blockIdx.x; it < n_items; it += (int)gridDim.x) {
        int e = 0, ri = it, rs = 0, re = A.M;
        const uint8_t* wb = A.w;
        [[maybe_unused]] void* yb = A.y;
        if constexpr (XK == kXfPair)
            if (it >= A.ipe) { ri = it - A.ipe; wb = static_cast<const GgFoldArgs&>(A).w2; yb = static_cast<const GgFoldArgs&>(A).y2; }
        if constexpr (MOE) {
            e = live[it / A.ipe];
            ri = it - (it / A.ipe) * A.ipe;
            gg_range(A.off, e, A.n_expert, A.M, &rs, &re);
            wb = A.wtab ? A.wtab[e] : A.w + (long long)e * A.w_es;
        }
        const int rg0 = ri * A.rgpi, rg1 = min(rg0 + A.rgpi, nrg);
        for (int p0 = rs; p0 < re; p0 += A.XM) {
            const int mc = min(A.XM, re - p0);
            const bool whole = mc <= A.XLM;            /* block-uniform */
            if (whole && (cur_e != e || cur_p != p0)) {
                lds_barrier();
                gg_stage<MOE, XS, GW * 32>(A, xs, p0, mc, 0, A.K, A.XR);
                lds_barrier();
                cur_e = e;
                cur_p = p0;
            }
            /* The pass's live rows (a dropped slot writes zeros), read once, not a row group. */
            uint32_t livem = (1u << mc) - 1u;
            if constexpr (MOE) {
                livem = 0;
                for (int m = 0; m < mc; ++m)
                    if (gg_moe_tok(A.sorted, p0 + m, A.top_k, A.a_sorted, A.AR) >= 0) livem |= 1u << m;
            }
            for (int rg = rg0; rg < rg1; ++rg) {
                const int n0 = rg * RG + wave * RPW;
                const bool active = n0 < A.N;          /* wave-uniform */
                float acc[RPW][kGgXM];
#pragma unroll
                for (int r = 0; r < RPW; ++r)
#pragma unroll
                    for (int m = 0; m < kGgXM; ++m) acc[r][m] = 0.0f;
                if (whole) {
                    if constexpr (PF != 0) {
                        if (active) gg_row_pf<T, RPW, PF, NT>(A, wb, xs, A.XR, 0, 0, UK, n0, mc, lane, tab, acc, pre, have_pre);
                        have_pre = false;
                    } else {
                        if (active) gg_row<T, RPW, NT>(A, wb, xs, A.XR, 0, 0, UK, n0, mc, lane, tab, acc);
                    }
                } else {
                    /* The pass's rows do not fit whole: K in chunks, restaged a row group (every
                     * wave takes part in the barriers). */
                    for (int k0 = 0; k0 < A.K; k0 += A.KC) {
                        const int k1 = min(k0 + A.KC, A.K);
                        if constexpr (PF != 0) {
                            if (!have_x) {                 /* have_x: this chunk was staged before the loop */
                                lds_barrier();
                                gg_stage<MOE, XS, GW * 32>(A, xs, p0, mc, k0, k1, XRC);
                                lds_barrier();
                            }
                            have_x = false;
                            if (active)
                                gg_row_pf<T, RPW, PF, NT>(A, wb, xs, XRC, k0, k0 / Q::QK * Q::UPB, k1 / Q::QK * Q::UPB,
                                                      n0, mc, lane, tab, acc, pre, have_pre);
                            have_pre = false;
                        } else {
                            lds_barrier();
                            gg_stage<MOE, XS, GW * 32>(A, xs, p0, mc, k0, k1, XRC);
                            lds_barrier();
                            if (active)
                                gg_row<T, RPW, NT>(A, wb, xs, XRC, k0, k0 / Q::QK * Q::UPB, k1 / Q::QK * Q::UPB,
                                               n0, mc, lane, tab, acc);
                        }
                    }
                    cur_e = -1;
                }
                if (!active) continue;
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const int n = n0 + r;
                    if (n >= A.N) continue;
#pragma unroll
                    for (int m = 0; m < kGgXM; ++m) {
                        if (m >= mc) continue;
                        const float v = r4d_wave_sum(acc[r][m]);
                        if constexpr (XK == kXfPair) {
                            if (lane == 0)
                                gg_put((OT*)yb + (long long)(p0 + m) * A.y_ld + n, ((livem >> m) & 1u) ? v : 0.0f);
                        } else {
                            if (lane == 0)
                                gg_put((OT*)A.y + (long long)(p0 + m) * A.y_ld + n, ((livem >> m) & 1u) ? v : 0.0f);
                        }
                    }
                }
            }
        }
    }
