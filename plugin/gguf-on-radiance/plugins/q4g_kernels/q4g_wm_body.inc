/* gg_wm_kernel's body (q4g_wmma.hip), included in that kernel (SGB 0) and in gg_wm_sgb_kernel (SGB 1 or 2, the step
 * schedules). Kept in the kernel itself, as q4g_gemv_body.inc is, so the base kernel keeps its name and its code. */
    using W = Wq<T>;
    using Pf = typename W::Pf;
    constexpr int BM = 16 * MT;
    constexpr int XE = BM * kWmXP;                                  /* bf16 a staged slab */
    constexpr int XGE = W::XG > 0 ? kWmS / W::XG * BM : 0;          /* floats a slab's group sums */
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    __shared__ int s_e, s_r0, s_r1, s_nmt, s_any;
    __shared__ int s_tok[BM];
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    int e = 0, r0, r1;
    if constexpr (MOE) {
        /* Slot blockIdx.x -> (expert, its tile), as gg_tiled_kernel. (Chunk-major -- a tile's 256-row
         * chunks together -- wins the all-VRAM bench but costs the real serve ~1.5x: the tiered
         * experts' weights stream better spread across the dispatch.) */
        if (wave == 0) {
            if (lane == 0) s_e = -1;
            const uint32_t slot = blockIdx.x;
            uint32_t base = 0;
            for (int e0 = 0; e0 < A.n_expert; e0 += 32) {
                const int ee = e0 + lane;
                int s = 0, t = 0;
                if (ee < A.n_expert) gg_range(A.off, ee, A.n_expert, A.M, &s, &t);
                const uint32_t tiles = (uint32_t)((t - s + BM - 1) / BM);
                const uint32_t inc = r4d_wave_prefix_u32(tiles, lane);
                const uint32_t tot = (uint32_t)__builtin_amdgcn_readlane((int)inc, 31);
                if (slot < base + tot) {
                    if (slot >= base + inc - tiles && slot < base + inc) {
                        s_e = ee;
                        s_r0 = s + (int)(slot - (base + inc - tiles)) * BM;
                        s_r1 = min(s_r0 + BM, t);
                    }
                    break;
                }
                base += tot;
            }
        }
        __syncthreads();
        e = s_e;
        if (e < 0) return;
        r0 = s_r0;
        r1 = s_r1;
    } else {
        r0 = (int)blockIdx.x * BM;
        r1 = min(r0 + BM, A.M);
    }
    if (tid == 0) {
        s_nmt = 0;
        s_any = 0;
    }
    if (tid < BM) {
        const int i = r0 + tid;
        int tk = -1;
        if (i < r1) {
            if constexpr (MOE) tk = gg_moe_tok(A.sorted, i, A.top_k, A.a_sorted, A.AR);
            else tk = i;
        }
        s_tok[tid] = tk;
    }
    __syncthreads();
    if (tid < BM && s_tok[tid] >= 0) {
        atomicMax(&s_nmt, tid / 16 + 1);
        atomicMax(&s_any, s_tok[tid]);
    }
    __syncthreads();
    const int nmt = __builtin_amdgcn_readfirstlane(s_nmt);   /* 16-row tiles up to the last live row */
    const int n0 = (int)blockIdx.y * kWmBN;
    if (nmt == 0) {
        for (int i = tid; i < (r1 - r0) * kWmBN; i += 256) {
            const int n = n0 + (i & (kWmBN - 1));
            if (n < A.N) gg_put((OT*)A.y + (long long)(r0 + i / kWmBN) * A.y_ld + n, 0.0f);
        }
        return;
    }
    W::table(gg_smem);
    /* Two staged slabs (slab s in buffer s & 1) and, XG > 0, their rows' group sums times XGK,
     * [group][row]. One barrier a slab: slab s + 1 is stored into the other buffer once slab s is
     * computed, and the barrier after it both publishes it and frees buffer s & 1. */
    uint16_t* Xs = (uint16_t*)(void*)(gg_smem + W::TB);
    float* Xg = (float*)(void*)(gg_smem + W::TB + 2 * XE * 2);
    const uint8_t* wb = A.w;
    if constexpr (MOE) wb = A.wtab ? A.wtab[e] : A.w + (long long)e * A.w_es;
    const int h = lane >> 4, c16 = lane & 15;
    const uint8_t* wr[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int n = n0 + wave * 32 + nt * 16 + c16;
        wr[nt] = wb + (long long)(n < A.N ? n : A.N - 1) * A.w_ld;
    }
    /* Activation staging: MT 16-byte chunks a thread a slab (row q >> 4, values 8 (q & 15)); the
     * sixteen chunks of a row are sixteen consecutive lanes, so a group's sum is a shuffle away.
     * A dead row stages a live row (rows are independent; its outputs are written as zeros), so
     * every load is unconditional. */
    const int tany = s_any;
    const uint16_t* xsrc[MT];
    int xdo[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int q = tid + 256 * i, row = q >> 4, kc = (q & 15) * 8;
        const int tk = s_tok[row];
        xsrc[i] = A.x + (long long)(tk >= 0 ? tk : tany) * A.x_ld + kc;
        xdo[i] = row * kWmXP + kc;
    }
    r4d_u32x4 xr[MT];
    auto xload = [&](int s) {
#pragma unroll
        for (int i = 0; i < MT; ++i) xr[i] = *(gg_gu128)(const void*)(xsrc[i] + s * kWmS);
    };
    auto xstore = [&](int b) {
        uint16_t* xs = Xs + b * XE;
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            *(r4d_u32x4*)(void*)(xs + xdo[i]) = xr[i];
            if constexpr (W::XG > 0) {
                const int q = tid + 256 * i;
                float sm = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) sm += bf16w_lo(xr[i][k]) + bf16w_hi(xr[i][k]);
                /* Lane-pair (quad) sums by DPP, not an LDS bpermute queued behind the slab's LDS
                 * traffic; every lane of the group then holds the same sum (a + b == b + a) and
                 * stores it. */
                sm += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sm), 0xB1, 0xF, 0xF, false));
                if constexpr (W::XG == 32)
                    sm += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(sm), 0x4E, 0xF, 0xF, false));
                Xg[b * XGE + ((q & 15) * 8 / W::XG) * BM + (q >> 4)] = W::XGK * sm;
            }
        }
    };
    const int S = A.K / kWmS;
    /* Weight rows prefetched into L2 three slabs ahead (s_prefetch_data, no VGPRs): every second
     * slab each wave touches its 32 rows' bytes of slabs s + 3, s + 4 (PFL + 1 lines of 128 B), so
     * the register loads a slab ahead hit L2 instead of waiting out DRAM. */
    const uint8_t* prow = gg_sptr(wb + (long long)(n0 + __builtin_amdgcn_readfirstlane(wave) * 32) * A.w_ld);
    const int prmax = __builtin_amdgcn_readfirstlane(A.N - 1 - (n0 + wave * 32));   /* rows past N: the last */
    const long long psb = A.w_ld / S;                                             /* bytes a slab a row */
    const int pfl = (int)min(31LL, (2 * psb + 127) / 128);
    auto prefetch = [&](int s) {
        const uint8_t* p = prow + (long long)min(s + 3, S - 1) * psb;
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
            __builtin_amdgcn_s_prefetch_data(p, pfl);
            if (i < prmax) p += A.w_ld;
        }
    };
    const uint16_t* xa = Xs + c16 * kWmXP;
    const float* xgl = Xg + 8 * h;
    /* The whole K loop for NM live 16-row tiles (NM a constant: no branch splits a step, and its
     * LDS reads issue ahead of the WMMAs). GUARD (Q5_K): one loop for every live count, a tile at
     * a time behind a guard (its branch-free bodies spill). */
    auto run = [&](auto nmc) {
        constexpr int NM = decltype(nmc)::value;
        auto live = [&](int mt) { return !W::GUARD || mt < nmt; };
        gg_v8f acc[NM][2];
#pragma unroll
        for (int i = 0; i < NM; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) acc[i][j] = (gg_v8f)(0.0f);
        /* Raw weight words: the EARLY ones in two sets (slab s computes from set s & 1 while set
         * (s + 1) & 1 loads), the ROLL types' others in one set reloaded in place. */
        uint32_t rE[2][2][W::RAW], rR[2][W::RAW];
        xload(0);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            uint32_t t[W::RAW];
            W::load(wr[nt], 0, h, t);
#pragma unroll
            for (int k = 0; k < W::RAW; ++k) {
                if ((W::EARLY >> k) & 1u) rE[0][nt][k] = t[k];
                else rR[nt][k] = t[k];
            }
        }
        xstore(0);
        xload(1);
        /* B fragments run a K step ahead: step J computes step J + 1's (step 7 the next slab's step
         * 0) after issuing its own WMMAs, which hide the table reads (issued at the step's start)
         * and give the WMMAs' results time before the scale fmas. */
        r4d_u32x4 bf[2][2];
        Pf pf[2];
        lds_barrier();   /* the table (and slab 0) complete before step 0's table reads */
        {
            uint32_t rc[2][W::RAW];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int k = 0; k < W::RAW; ++k) rc[nt][k] = ((W::EARLY >> k) & 1u) ? rE[0][nt][k] : rR[nt][k];
            if constexpr (W::PIPE) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) W::template pre<0>(rc[nt], h, gg_smem, pf[nt]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) bf[0][nt] = W::template bfrag<0>(rc[nt], h, pf[nt], 0);
            }
        }
        /* Slab s from buffer / raw set PB = s & 1. Step J: (a) step J + 1's A fragments and table
         * reads, (b) its WMMAs, (c) step J + 1's chain inits (CINIT), (d) step J + 1's B fragments,
         * (e) its scale fmas, then the ROLL reloads. */
        auto slab = [&](auto pc, int s) {
            constexpr int PB = decltype(pc)::value;
            uint32_t rc[2][W::RAW];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int k = 0; k < W::RAW; ++k) rc[nt][k] = ((W::EARLY >> k) & 1u) ? rE[PB][nt][k] : rR[nt][k];
            /* Every load is unconditional (past the end they reread the last slab): a load skipped
             * on some path leaves the wait-count pass assuming the worst, a wait for the loads just
             * issued. */
            const int sn = s + 1 < S ? s + 1 : s;
            if constexpr (PB == 0) prefetch(s);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                uint32_t t[W::RAW];
                W::load(wr[nt], sn, h, t);   /* the non-early words' loads are dead */
#pragma unroll
                for (int k = 0; k < W::RAW; ++k)
                    if ((W::EARLY >> k) & 1u) rE[PB ^ 1][nt][k] = t[k];
            }
            const uint16_t* xb = xa + PB * XE;
            const float* xg = xgl + PB * XGE;
            gg_v8f P[NM][2];
            r4d_u32x4 af[2][NM];
            gg_v8f ci[NM];
#pragma unroll
            for (int mt = 0; mt < NM; ++mt) {
                if (live(mt)) {
                    af[0][mt] = *(const r4d_u32x4*)(const void*)(xb + mt * 16 * kWmXP + W::xoff(0, h));
                    if constexpr (W::CINIT && W::PIPE) ci[mt] = *(const gg_v8f*)(const void*)(xg + mt * 16);
                }
            }
            gg_for<8>([&](auto jc) {
                constexpr int J = decltype(jc)::value, C = J & 1;
                /* (a) */
                if constexpr (!W::PIPE) {   /* (Pf is empty) */
                    if constexpr (J < 7) {
#pragma unroll
                        for (int mt = 0; mt < NM; ++mt)
                            if (live(mt))
                                af[C ^ 1][mt] = *(const r4d_u32x4*)(const void*)(xb + mt * 16 * kWmXP + W::xoff(J + 1, h));
                    }
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) bf[C][nt] = W::template bfrag<J>(rc[nt], h, pf[nt], s);
                } else if constexpr (J < 7) {
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
                        if (live(mt))
                            af[C ^ 1][mt] = *(const r4d_u32x4*)(const void*)(xb + mt * 16 * kWmXP + W::xoff(J + 1, h));
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) W::template pre<J + 1>(rc[nt], h, gg_smem, pf[nt]);
                } else {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                        for (int k = 0; k < W::RAW; ++k) rc[nt][k] = ((W::EARLY >> k) & 1u) ? rE[PB ^ 1][nt][k] : rR[nt][k];
                        W::template pre<0>(rc[nt], h, gg_smem, pf[nt]);
                    }
                }
                gg_v8f g8[NM];
                if constexpr (W::MINS && W::PIPE && J % W::SPG == W::SPG - 1) {
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
                        if (live(mt)) g8[mt] = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM + mt * 16);
                }
                /* (b) */
#pragma unroll
                for (int mt = 0; mt < NM; ++mt) {
                    if (live(mt)) {
                        if constexpr (J % W::SPG == 0) {
                            gg_v8f c0 = (gg_v8f)(0.0f);
                            if constexpr (W::CINIT && W::PIPE) c0 = ci[mt];
                            else if constexpr (W::CINIT) c0 = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM + mt * 16);
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt) P[mt][nt] = gg_wmma(af[C][mt], bf[C][nt], c0);
                        } else {
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt) P[mt][nt] = gg_wmma(af[C][mt], bf[C][nt], P[mt][nt]);
                        }
                    }
                }
                /* (c) */
                if constexpr (W::CINIT && W::PIPE && J < 7 && (J + 1) % W::SPG == 0) {
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
                        if (live(mt)) ci[mt] = *(const gg_v8f*)(const void*)(xg + ((J + 1) * 16 / W::XG) * BM + mt * 16);
                }
                /* (d) */
                if constexpr (W::PIPE) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                        bf[C ^ 1][nt] = W::template bfrag<(J + 1) & 7>(rc[nt], h, pf[nt], J < 7 ? s : sn);
                }
                /* (e) */
                if constexpr (J % W::SPG == W::SPG - 1) {
                    float sc[2], mn[2];
                    if constexpr (J < 7 || !W::PIPE) {
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            sc[nt] = W::scale(rc[nt], J / W::SPG, s);
                            if constexpr (W::MINS) mn[nt] = W::mins(rc[nt], J / W::SPG, s);
                        }
                    } else {   /* rc is the next slab's now: this slab's words */
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            uint32_t ro[W::RAW];
#pragma unroll
                            for (int k = 0; k < W::RAW; ++k) ro[k] = ((W::EARLY >> k) & 1u) ? rE[PB][nt][k] : rR[nt][k];
                            sc[nt] = W::scale(ro, J / W::SPG, s);
                            if constexpr (W::MINS) mn[nt] = W::mins(ro, J / W::SPG, s);
                        }
                    }
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt) {
                        if (live(mt)) {
                            if constexpr (W::MINS && !W::PIPE) g8[mt] = *(const gg_v8f*)(const void*)(xg + (J * 16 / W::XG) * BM + mt * 16);
#pragma unroll
                            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                                for (int q = 0; q < 8; ++q) {
                                    acc[mt][nt][q] = __builtin_fmaf(P[mt][nt][q], sc[nt], acc[mt][nt][q]);
                                    if constexpr (W::MINS) acc[mt][nt][q] = __builtin_fmaf(g8[mt][q], mn[nt], acc[mt][nt][q]);
                                }
                        }
                    }
                    /* The step's sums here (each value its own VGPR, so they stay in-place v_fmac /
                     * dual-issue), not sunk past the slab with every P kept live. */
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt)
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) gg_pin8(acc[mt][nt]);
                }
                if constexpr (W::ROLL) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) W::template reload<J>(wr[nt], sn, h, rR[nt]);
                }
                /* Mid-slab: stage slab s + 1 into the other buffer (its loads, issued mid-slab s - 1,
                 * had a slab to land) and start slab s + 2's; the slab's remaining steps hide it. The
                 * barrier after the slab both publishes s + 1 and frees this buffer (the last slab
                 * stages a buffer nobody reads). */
                if constexpr (J == 3) {
                    xstore(PB ^ 1);
                    xload(s + 2 < S ? s + 2 : S - 1);
                }
                /* A step's reads issue together, but no further ahead: hoisting the next steps'
                 * fragments spills the wide-block types. */
                if constexpr (SGB != 0) {
                    gg_for<NM>([&](auto) {
                        __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);       /* one LDS read */
                        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);       /* a WMMA */
                        if constexpr (SGB == 2) __builtin_amdgcn_sched_group_barrier(0x002, 4, 0);   /* VALU */
                        __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);       /* the tile's second WMMA */
                        if constexpr (SGB == 2) __builtin_amdgcn_sched_group_barrier(0x002, 4, 0);
                    });
                }
                __builtin_amdgcn_sched_barrier(0);
            });
            lds_barrier();
        };
        for (int s = 0; s + 1 < S; s += 2) {
            slab(std::integral_constant<int, 0>{}, s);
            slab(std::integral_constant<int, 1>{}, s + 1);
        }
        if (S & 1) slab(std::integral_constant<int, 0>{}, S - 1);   /* K = 640: five slabs */
        gg_for<MT>([&](auto mc) {
            constexpr int mt = decltype(mc)::value;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n = n0 + wave * 32 + nt * 16 + c16;
                if (n >= A.N) continue;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int lr = mt * 16 + 8 * h + q, row = r0 + lr;
                    if (row >= r1) continue;
                    float v = 0.0f;
                    if constexpr (mt < NM) v = s_tok[lr] >= 0 ? acc[mt][nt][q] : 0.0f;
                    gg_put((OT*)A.y + (long long)row * A.y_ld + n, v);
                }
            }
        });
    };
    if constexpr (W::GUARD) {
        run(std::integral_constant<int, MT>{});
    } else {
        gg_for<MT>([&](auto ic) {
            constexpr int NM = decltype(ic)::value + 1;
            if (nmt == NM) run(std::integral_constant<int, NM>{});
        });
    }
