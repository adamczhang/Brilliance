// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* r4d_heph_decode.hip -- the routed expert GEMMs of decode and verify steps (up to 64 rows) on HEPH weights, decoded in registers inside the loop.
 *
 * At these heights a step touches most of its experts for one to four rows, and reading their weights is what takes the time. So up to four rows of an expert share one read and one decode of its weights,
 * the work is cut over persistent waves by cost (weights + rows) instead of by columns, a wave always has its next weights in flight, and neither loop has a barrier.
 * Weights meet the activations as E4M3 bytes in v_dot4_f32_fp8_fp8 (heph_circuit.h), so nothing is converted to a wider type.
 *
 * Both write every row in [0, T): rows of slots without an expert here (past the last expert's, or a negative entry of `sorted`) are zero. */
#include "heph_decode.hip.h"

namespace {

/* ---- up: x [M, 768] bf16; a wave quantises the rows of its own part, a group of 32 at a time, into its own corner of LDS, beside the trip of the part's first weights; weights [N, 768]; clamped relu^2; E4M3 out under a scale a 32 columns.
 * A wave takes 32 columns at a time, 8 of them in flight: 4 lanes a column, lane s on blocks s, s + 4 and s + 8 of its row. A block's registers get their next load right after use. */
template <int R4> struct UpSet { Block<R4> r[3]; uint32_t e[2]; };

template <int MAXM, class RATES, class CH>
__global__ __launch_bounds__(256) R4D_WAVES(8) void heph_up_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, uint8_t* __restrict__ q_out,
                                                                  float* __restrict__ s_out, HephMeta m) {
    if constexpr (CH::on) r4d_chain_wait();
    read_ahead(off, m);
    constexpr int RM = 4, GROUPS = HEPH_UP_K / 32, SETS = 3;
    __shared__ __align__(16) uint32_t s_a[8][RM][HEPH_UP_K / 4];      /* [wave]: no wave reads another's, so no barrier */
    __shared__ __align__(8) float s_as[8][RM][GROUPS];
    constexpr int kGone = 255, SLOTS = MAXM * 32 / 256, TOKS = MAXM <= 32 ? MAXM * 32 : 1984;      /* top_k <= 32. All LDS stays within 32 KB: 4 workgroups a WGP, and the compiler keeps to 192 registers */
    __shared__ uint8_t s_tok[TOKS];      /* a slot's row of x, kGone without an expert */
    __shared__ Live s_l;
    const int tid = (int)threadIdx.x, lane = tid & 31, sub8 = tid & 7;
    const Offs offs = load_offsets(off, m.experts);
    /* the slots beside the offsets: a part then knows its rows of x before it asks for weights. live_list's barriers come after the stores. */
    int sl[SLOTS];
    each<SLOTS>([&](auto K) { constexpr int k = decltype(K)::value; sl[k] = 0; if (tid + 256 * k < m.T) sl[k] = vload(&sorted[tid + 256 * k]); });
    const float per = __builtin_amdgcn_rcpf((float)m.topk);      /* (s + 1/2) / top_k is 1/64 or more from an integer: the product rounds down to s / top_k */
    auto row_of = [&](int s) { return s < 0 ? kGone : (int)(((float)s + 0.5f) * per); };
    each<SLOTS>([&](auto K) { constexpr int k = decltype(K)::value; if (tid + 256 * k < min(m.T, TOKS)) s_tok[tid + 256 * k] = (uint8_t)row_of(sl[k]); });
    const uint32_t psel = (sub8 & 1) ? 0x07050301u : 0x02000604u;      /* activation bytes in the order of heph_circuit.h */
    const int live = live_list(offs, s_l, m.experts), first = uni(s_l.first), end = uni(s_l.end), units = m.N >> 5;
    const int wave = uni((int)blockIdx.x * 8 + (tid >> 5)), waves = (int)gridDim.x * 8;
    const Split<RATES::B> split(s_l, m, live, first, end, units);
    At A, Z;
    split.cut(s_l, m, wave, waves, A, Z);
    const int sub4 = lane & 3, col8 = lane >> 2, outcol = 8 * sub4 + col8, wv8 = tid >> 5;
    for (int i = A.i, u0 = A.u; i < Z.i || (i == Z.i && u0 < Z.u); ++i, u0 = 0) {
        const int u1 = i == Z.i ? Z.u : units, e = uni((int)s_l.exp[i]), ra = uni((int)s_l.r0[i]), rb = uni((int)s_l.r1[i]), bk = RATES::B == 1 ? 0 : split.run(i), wrow = m.wrow[bk], n_cg = (u1 - u0) * 4;
        const uint8_t* const wbase = entry(m.w, m.wstep, m.at, e) + (int64_t)(u0 * 32) * wrow;
        const uint8_t* const ebase = entry(m.e, m.estep, m.at, e) + (int64_t)(u0 * 32) * m.erow;
        RATES::with(m.r4[bk], [&](auto RR) {
            constexpr int R4 = decltype(RR)::value;
            const uint32_t wv = (uint32_t)(col8 * wrow + Rate<R4>::at(sub4)), ev = (uint32_t)(col8 * m.erow);
            auto fetch = [&](UpSet<R4>& b, int cg, int t) { cg = min(cg, n_cg - 1); load_block<R4>(wbase + (uint32_t)(cg * 8 * wrow) + Rate<R4>::at(4 * t) + wv, b.r[t], sub4 & 1); };
            auto fetch_exps = [&](UpSet<R4>& b, int cg) {      /* 7 bytes a row: 0 .. 3 and 3 .. 6 */
                typedef uint32_t a1 __attribute__((aligned(1)));
                const uint8_t* const p = ebase + (uint32_t)(min(cg, n_cg - 1) * 8 * m.erow) + ev;
                b.e[0] = *(HEPH_G(a1))p; b.e[1] = *(HEPH_G(a1))(p + 3);
            };
            for (int rs = ra; rs < rb; rs += RM) with_rows<RM>(min(RM, rb - rs), [&](auto NRR) {
                constexpr int NR = decltype(NRR)::value;
                /* the part's rows of x go out ahead of its first weights: loads come back in order, so x is there first and is quantised during the weights' trip */
                constexpr int PASSES = GROUPS / 4;
                const uint32_t* ap[NR]; const float* sp[NR]; float keep[NR]; bool gone[NR]; hu2 xu[NR * PASSES];
                each<NR>([&](auto I) {
                    constexpr int r = decltype(I)::value;
                    int tok;
                    if (TOKS == MAXM * 32 || rs + r < TOKS) tok = uni((int)s_tok[rs + r]); else tok = uni(row_of(vload(&sorted[rs + r])));      /* the last slots of 63 and 64 rows at top_k 32 */
                    gone[r] = tok == kGone; ap[r] = &s_a[wv8][r][16 * sub4]; sp[r] = &s_as[wv8][r][2 * sub4]; keep[r] = 0.0f;
                    const uint16_t* const xr = x + (int64_t)(tok == kGone ? 0 : tok) * m.ar;
                    each<PASSES>([&](auto P) { constexpr int p = decltype(P)::value; xu[r * PASSES + p] = *(HEPH_G(hu2))(xr + (uint32_t)(lane * 4) + 128 * p); });
                });
                lds_fence();      /* keeps that order */
                UpSet<R4> S;
                each<SETS>([&](auto T) { fetch(S, 0, decltype(T)::value); });
                fetch_exps(S, 0);
                /* 8 lanes a group, 4 groups a pass; the registers move up instead of the loops being unrolled: code size */
#pragma clang loop unroll(disable)
                for (int r = 0; r < NR; ++r) {
#pragma clang loop unroll(disable)
                    for (int p = 0; p < PASSES; ++p) {
                        const int g = 4 * p + (lane >> 3);
                        const float v0 = bf16_to_f32((uint16_t)xu[0][0]), v1 = bf16_to_f32((uint16_t)(xu[0][0] >> 16)), v2 = bf16_to_f32((uint16_t)xu[0][1]), v3 = bf16_to_f32((uint16_t)(xu[0][1] >> 16));
                        const float mx = r4d_xor_max<8>(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)))), sc = mx > 0.0f ? ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
                        if (sub8 == 0) s_as[wv8][r][g] = sc;
                        const uint32_t pk = fp8_4(v0, v1, v2, v3, ue8m0_inv(sc)), ot = r4d_xor_lane_u32<1>(pk);
                        s_a[wv8][r][8 * g + sub8] = __builtin_amdgcn_perm(pk, ot, psel);
                        each<PASSES - 1>([&](auto P) { constexpr int k = decltype(P)::value; xu[k] = xu[k + 1]; });
                    }
                    each<(NR - 1) * PASSES>([&](auto P) { constexpr int k = decltype(P)::value; xu[k] = xu[k + PASSES]; });
                }
                for (int cg = 0; cg < n_cg; ++cg) {
                    float acc[NR];
                    each<NR>([&](auto I) { acc[decltype(I)::value] = 0.0f; });
                    const uint32_t eb = S.e[0] & 0xffu, f01 = __builtin_amdgcn_perm(S.e[1], S.e[0], 0x05030201u) >> (4 * sub4), f2 = (S.e[1] >> 16) >> (4 * sub4);
                    const bool nan = eb == 255u;
                    each<SETS>([&](auto T) {
                        constexpr int t = decltype(T)::value;
                        uint32_t w[16], q[4];
                        tail_of_row_before<R4, HEPH_UP_RING, 4>(S.r[t], q);
                        block_bytes<R4>(S.r[t].v, q, w);
                        fetch(S, cg + 1, t);
                        if constexpr (t == 0) fetch_exps(S, cg + 1);
                        const uint32_t f = t == 2 ? f2 : f01 >> (16 * (t & 1));
                        const int ex[2] = { (int)eb - 127 + kByteShift - (int)(f & 3u), (int)eb - 127 + kByteShift - (int)(f >> 2 & 3u) };
                        each<NR>([&](auto I) {
                            constexpr int r = decltype(I)::value;
                            if constexpr (r % 2 == 0) lds_fence();      /* or the compiler reads every row's activations of three blocks first, and spills */
                            const float2 as = *(const float2*)(sp[r] + 8 * t);
                            each<2>([&](auto H) {
                                constexpr int h = decltype(H)::value;
                                const uint4 a0 = *(const uint4*)(ap[r] + 64 * t + 8 * h), a1 = *(const uint4*)(ap[r] + 64 * t + 8 * h + 4);
                                const uint32_t* const v = w + 8 * h;
                                float g = dot4(v[0], a0.x, 0.0f);
                                g = dot4(v[1], a0.y, g); g = dot4(v[2], a0.z, g); g = dot4(v[3], a0.w, g);
                                g = dot4(v[4], a1.x, g); g = dot4(v[5], a1.y, g); g = dot4(v[6], a1.z, g); g = dot4(v[7], a1.w, g);
                                acc[r] = fmaf(__builtin_amdgcn_ldexpf(g, ex[h]), h ? as.y : as.x, acc[r]);
                            });
                        });
                    });
                    const int cgl = cg & 3;
                    each<NR>([&](auto I) { constexpr int r = decltype(I)::value; float v = r4d_dpp_xor_add<0x161>(acc[r]); v = r4d_dpp_xor_add<0x162>(v); if (sub4 == cgl) keep[r] = nan ? __uint_as_float(kNaN) : v; });
                    if (cgl == 3) {
                        const int n0 = 32 * (u0 + (cg >> 2));
                        each<NR>([&](auto I) {
                            constexpr int r = decltype(I)::value;
                            const float fv = gone[r] ? 0.0f : bf16r(relu2_clamped(bf16r(keep[r]), m.limit, m.inv_limit, m.round)), mx = r4d_wave_max(fabsf(fv)), sc = mx > 0.0f ? ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
                            ((HEPH_GW(uint8_t))q_out)[(int64_t)(rs + r) * m.yr + n0 + outcol] = fp8_1(fv, ue8m0_inv(sc));
                            if (lane == 0) ((HEPH_GW(float))s_out)[(int64_t)(rs + r) * m.qsr + (n0 >> 5)] = sc;
                        });
                    }
                }
            });
        });
    }
    /* rows past the last expert's */
    const int q16 = m.N >> 4;
    for (int j = wave * 32 + lane; j < (m.T - end) * q16; j += waves * 32) *(HEPH_GW(hu4))(q_out + (int64_t)(end + j / q16) * m.yr + j % q16 * 16) = hu4{ 0, 0, 0, 0 };
    for (int j = wave * 32 + lane; j < (m.T - end) * units; j += waves * 32) ((HEPH_GW(float))s_out)[(int64_t)(end + j / units) * m.qsr + j % units] = 1.0f;
    if constexpr (CH::on) r4d_chain_done();
}

/* ---- down: weights [N, K], K = 2048 BL. A lane owns block `lane` of a column (and block lane + 32 at K 4096), so a wave holds a whole column; the rows' activations stay in registers over a run of columns.
 * Two columns, one ring, a turn, and the next two in flight. */
template <int R4> struct Column { Block<R4> r; uint32_t e, f; };      /* the segment's exponent byte, the 2-bit fields of this lane's block and its neighbour */

/* Lanes with bit X clear end with u + u[lane ^ X], the others with v + v[lane ^ X]. */
template <int X> __device__ __forceinline__ float merge(bool hi, float u, float v) {
    const float a = hi ? v : u, b = hi ? u : v;
    return a + __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, b), 0x160 | X, 0xF, 0xF, true));
}

template <int BL, class RATES, class CH>
__global__ __launch_bounds__(256) R4D_WAVES(8) void heph_down_kernel(const uint8_t* __restrict__ aq, const float* __restrict__ as, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
                                                                    uint16_t* __restrict__ y, HephMeta m) {
    if constexpr (CH::on) r4d_chain_wait();
    read_ahead(off, m);
    constexpr int RM = BL == 1 ? 4 : 2, PR = HEPH_DOWN_RING;
    __shared__ Live s_l;
    const int tid = (int)threadIdx.x, lane = tid & 31, live = live_list(load_offsets(off, m.experts), s_l, m.experts), first = uni(s_l.first), end = uni(s_l.end), units = m.N / PR;
    const int wave = uni((int)blockIdx.x * 8 + (tid >> 5)), waves = (int)gridDim.x * 8;
    const Split<RATES::B> split(s_l, m, live, first, end, units);
    At A, Z;
    split.cut(s_l, m, wave, waves, A, Z);
    for (int i = A.i, u0 = A.u; i < Z.i || (i == Z.i && u0 < Z.u); ++i, u0 = 0) {
        const int u1 = i == Z.i ? Z.u : units, e = uni((int)s_l.exp[i]), ra = uni((int)s_l.r0[i]), rb = uni((int)s_l.r1[i]), bk = RATES::B == 1 ? 0 : split.run(i), wrow = m.wrow[bk], col0 = PR * u0, cols = PR * (u1 - u0);
        const uint8_t* const wbase = entry(m.w, m.wstep, m.at, e) + (int64_t)col0 * wrow;
        const uint8_t* const ebase = entry(m.e, m.estep, m.at, e) + (int64_t)col0 * m.erow;
        RATES::with(m.r4[bk], [&](auto RR) {
            constexpr int R4 = decltype(RR)::value;
            typedef Column<R4> Col;
            const uint32_t wv = (uint32_t)Rate<R4>::at(lane), fsh = 4 * (lane & 1);
            auto fetch = [&](Col (&b)[BL], int c) {
                c = min(c, cols - 1);
                each<BL>([&](auto L) {
                    constexpr int l = decltype(L)::value;
                    load_block<R4>(wbase + (uint32_t)(c * wrow) + Rate<R4>::at(32 * l) + wv, b[l].r, lane & 1);
                    const uint8_t* const p = ebase + (uint32_t)(c * m.erow) + l * (1 + HEPH_SEG / 128);
                    b[l].e = *(HEPH_G(uint8_t))p; b[l].f = *(HEPH_G(uint8_t))(p + 1 + (lane >> 1));
                });
            };
            for (int rs = ra; rs < rb; rs += RM) with_rows<RM>(min(RM, rb - rs), [&](auto NRR) {
                constexpr int NR = decltype(NRR)::value;
                Col b[PR][BL];
                each<PR>([&](auto Q) { fetch(b[decltype(Q)::value], decltype(Q)::value); });
                uint32_t a[NR][BL][16]; float sa[NR][BL][2]; bool gone[NR];
                {
                    hu4 raw[NR][BL][4]; int slot[NR];
                    each<NR>([&](auto I) {
                        constexpr int r = decltype(I)::value;
                        each<BL>([&](auto L) {
                            constexpr int l = decltype(L)::value;
                            const uint8_t* const ar = aq + (int64_t)(rs + r) * m.ar + 2048 * l + (uint32_t)(lane * 64);
                            each<4>([&](auto G) { raw[r][l][decltype(G)::value] = *(HEPH_G(hu4))(ar + 16 * decltype(G)::value); });
                            const hf2 s2 = *(HEPH_G(hf2))(as + (int64_t)(rs + r) * m.asr + 64 * l + (uint32_t)(lane * 2));
                            sa[r][l][0] = s2[0]; sa[r][l][1] = s2[1];
                        });
                        slot[r] = vload(&sorted[rs + r]);
                    });
                    each<NR>([&](auto I) {
                        constexpr int r = decltype(I)::value;
                        gone[r] = uni(slot[r]) < 0;
                        each<BL>([&](auto L) {
                            constexpr int l = decltype(L)::value;
                            each<8>([&](auto Q) { constexpr int q = decltype(Q)::value; const uint32_t lo = raw[r][l][q >> 1][2 * (q & 1)], hi = raw[r][l][q >> 1][2 * (q & 1) + 1]; a[r][l][2 * q] = __builtin_amdgcn_perm(hi, lo, 0x06040200u); a[r][l][2 * q + 1] = __builtin_amdgcn_perm(hi, lo, 0x07050301u); });
                        });
                    });
                }
                for (int c0 = 0; c0 < cols; c0 += PR) {
                    uint32_t qt[PR][BL][4]; float acc[PR][NR]; bool nan[PR];
                    if constexpr (R4 != HEPH_RAW) each<PR>([&](auto Q) { constexpr int q = decltype(Q)::value; each<BL>([&](auto L) { constexpr int l = decltype(L)::value; tail<R4>(b[q ^ 1][l].r.v, qt[q][l]); }); });
                    each<PR>([&](auto Q) {
                        constexpr int q = decltype(Q)::value;
                        nan[q] = false;
                        each<NR>([&](auto I) { acc[q][decltype(I)::value] = 0.0f; });
                        each<BL>([&](auto L) {
                            constexpr int l = decltype(L)::value;
                            uint32_t w[16];
                            block_bytes<R4>(b[q][l].r.v, qt[q][l], w);
                            const uint32_t f = b[q][l].f >> fsh;
                            const int eb = (int)b[q][l].e - 127 + kByteShift, ex[2] = { eb - (int)(f & 3u), eb - (int)(f >> 2 & 3u) };
                            nan[q] = nan[q] || b[q][l].e == 255u;
                            each<NR>([&](auto I) {
                                constexpr int r = decltype(I)::value;
                                each<2>([&](auto H) {
                                    constexpr int h = decltype(H)::value;
                                    float g = 0.0f;
                                    each<8>([&](auto K) { constexpr int k = decltype(K)::value; g = dot4(w[8 * h + k], a[r][l][8 * h + k], g); });
                                    acc[q][r] = fmaf(__builtin_amdgcn_ldexpf(g, ex[h]), sa[r][l][h], acc[q][r]);
                                });
                            });
                        });
                        fetch(b[q], c0 + q + PR);
                        if constexpr (BL == 2 && R4 == 15) lds_fence();      /* K 3.75 at 4,096 columns spills otherwise */
                    });
                    /* the sums over the wave, two columns and up to four rows at once: a lane keeps one of the 2 NR sums */
                    float v[4] = { 0, 0, 0, 0 }, z;
                    each<NR>([&](auto I) { constexpr int r = decltype(I)::value; v[r] = merge<1>(lane & 1, acc[0][r], acc[1][r]); });
                    if constexpr (NR == 1) { z = r4d_dpp_xor_add<0x162>(v[0]); z = r4d_dpp_xor_add<0x164>(z); }
                    else if constexpr (NR == 2) { z = merge<2>(lane & 2, v[0], v[1]); z = r4d_dpp_xor_add<0x164>(z); }
                    else { const float t = merge<2>(lane & 2, v[0], v[1]), u = merge<2>(lane & 2, v[2], v[3]); z = merge<4>(lane & 4, t, u); }
                    z = r4d_dpp_xor_add<0x168>(z); z += swap16_fi(z);
                    if ((lane & 1) ? nan[1] : nan[0]) z = __uint_as_float(kNaN);
                    const int row = (lane >> 1) & 3;
                    uint32_t dead = 0;
                    each<NR>([&](auto I) { constexpr int r = decltype(I)::value; dead |= (uint32_t)gone[r] << r; });
                    const uint16_t o = (dead >> row & 1u) ? 0 : (uint16_t)(bf16_hi_rne_nan(z) >> 16);
                    if (lane < 2 * NR) ((HEPH_GW(uint16_t))y)[(int64_t)(rs + row) * m.yr + col0 + c0 + (lane & 1)] = o;
                }
            });
        });
    }
    const int q8 = m.N >> 2;
    for (int j = wave * 32 + lane; j < (m.T - end) * q8; j += waves * 32) *(HEPH_GW(hu2))(y + (int64_t)(end + j / q8) * m.yr + j % q8 * 4) = hu2{ 0, 0 };
    if constexpr (CH::on) r4d_chain_done();
}

template <class RATES> bool serves(const HephMeta& m) { for (int b = 0; b < m.runs; ++b) if (!RATES::has(m.r4[b])) return false; return RATES::B > 1 || m.runs == 1; }

/* Persistent workgroups of 8 waves: 3 a WGP. A chained launch keeps to 384 waves where the engine's old limit is asked for. */
int env_int(const char* name, int dflt) { const char* e = getenv(name); return e && *e ? atoi(e) : dflt; }
int groups(int most, bool* chain) {
    static const int unbounded = env_int("RADIANCE_CHAIN_UNBOUNDED", 1);
    if (*chain && !unbounded) *chain = most <= 48;
    return most;
}
}  // namespace

int heph_launch_up(const uint16_t* x, const int32_t* sorted, const int32_t* offset, uint8_t* q, float* s, const HephMeta& m, bool chain, void* stream) {
    const hipStream_t st = (hipStream_t)stream;
    const unsigned gw = (unsigned)groups(96, &chain);      /* LDS: within 32 KB at every M */
#define HEPH_UP(MM, CH, ...) R4D_EMIT(st, (heph_up_kernel<MM, Rates<__VA_ARGS__>, CH>), dim3(gw), dim3(256), 0, x, sorted, offset, q, s, m)
#define X(...) if (serves<Rates<__VA_ARGS__>>(m)) { if (m.M <= 32) return chain ? HEPH_UP(32, r4dchain, __VA_ARGS__) : HEPH_UP(32, R4dUnchained, __VA_ARGS__); return chain ? HEPH_UP(64, r4dchain, __VA_ARGS__) : HEPH_UP(64, R4dUnchained, __VA_ARGS__); }
    HEPH_UP_SETS(X)
#undef X
    return RAD_E_UNSUPPORTED;
}

int heph_launch_down(const uint8_t* a, const float* as, const int32_t* sorted, const int32_t* offset, uint16_t* y, const HephMeta& m, bool chain, void* stream) {
    const hipStream_t st = (hipStream_t)stream;
    const unsigned gw = (unsigned)groups(96, &chain);
#define HEPH_DOWN(BL, CH, ...) R4D_EMIT(st, (heph_down_kernel<BL, Rates<__VA_ARGS__>, CH>), dim3(gw), dim3(256), 0, a, as, sorted, offset, y, m)
#define X(...) if (serves<Rates<__VA_ARGS__>>(m)) { if (m.K == 2048) return chain ? HEPH_DOWN(1, r4dchain, __VA_ARGS__) : HEPH_DOWN(1, R4dUnchained, __VA_ARGS__); return chain ? HEPH_DOWN(2, r4dchain, __VA_ARGS__) : HEPH_DOWN(2, R4dUnchained, __VA_ARGS__); }
    HEPH_DOWN_SETS(X)
#undef X
    return RAD_E_UNSUPPORTED;
}
