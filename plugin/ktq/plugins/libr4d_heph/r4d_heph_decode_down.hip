// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_heph_decode_down.hip -- Nano-95B K in {1024, 2048, 4096} routed expert down GEMM for decode and verify steps. */
#include "heph_decode.hip.h"
#include "heph_row_loops.h"
#include "heph_share.h"

namespace {

template <int BL, int SIDE, int FORM, class RATES, class CH>
__global__ __launch_bounds__(256) R4D_WAVES(8) void heph_down_kernel(const uint8_t* __restrict__ aq, const float* __restrict__ as, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
                                                                    uint16_t* __restrict__ y, HephMeta m) {
    if constexpr (CH::on) r4d_chain_wait();
    read_ahead(off, m);
    constexpr bool SHARE = FORM == 2, ONCE = SHARE || (FORM == 1 && once_from_9<RATES>());
    constexpr int RM = BL == 1 ? 4 : 2, PR = HEPH_DOWN_RING, TURN = PR * SIDE, LANES = 32 / SIDE, kClaim = 2, kBlock = 16;
    static_assert(BL == 1 || SIDE == 1);
    static_assert(LANES >= 8, "the sums of four rows of two columns take 8 lanes");
    __shared__ Live s_l;
    __shared__ Parts s_p;
    const int tid = (int)threadIdx.x, lane = tid & 31, live = live_list(load_offsets(off, m.experts), s_l, m.experts), first = uni(s_l.first), end = uni(s_l.end), units = m.N / TURN;
    const int wave = uni(SHARE ? (tid >> 5) * (int)gridDim.x + (int)blockIdx.x : (int)blockIdx.x * 8 + (tid >> 5)), waves = (int)gridDim.x * 8;
    const Split<RATES::B> split(s_l, m, live, first, end, units);
    At A, Z;
    split.cut(s_l, m, wave, waves, A, Z);
    auto part = [&](int i, int u0, int u1, Share* share) {
        const int e = uni((int)s_l.exp[i]), ra = uni((int)s_l.r0[i]), rb = uni((int)s_l.r1[i]), bk = RATES::B == 1 ? 0 : split.run(i), wrow = m.wrow[bk], col0 = TURN * u0, block = lane % LANES, side = lane / LANES * PR;
        int cols = TURN * (u1 - u0);
        const uint8_t* const wbase = entry(m.w, m.wstep, m.at, e) + (int64_t)col0 * wrow;
        const uint8_t* const ebase = entry(m.e, m.estep, m.at, e) + (int64_t)col0 * m.erow;
        RATES::with(m.r4[bk], [&](auto RR) {
            constexpr int R4 = decltype(RR)::value;
            typedef Column<R4> Col;
            const uint32_t wv = (uint32_t)(side * wrow + Rate<R4>::at(block)), ev = (uint32_t)(side * m.erow), fsh = 4 * (lane & 1);
            auto fetch = [&](auto O, Col (&b)[BL], int c) {
                c = min(c, cols - 1 - (TURN - PR));
                each<BL>([&](auto L) {
                    constexpr int l = decltype(L)::value;
                    load_block<R4, decltype(O)::value != 0>(wbase + (uint32_t)(c * wrow) + Rate<R4>::at(32 * l) + wv, b[l].r, lane & 1);
                    const uint8_t* const p = ebase + (uint32_t)(c * m.erow) + l * (1 + HEPH_SEG / 128) + ev;
                    b[l].e = *(HEPH_G(uint8_t))p; b[l].f = *(HEPH_G(uint8_t))(p + 1 + (block >> 1));
                });
            };
            for (int rs = ra; rs < rb; rs += RM) with_rows<RM>(min(RM, rb - rs), [&](auto NRR) {
                constexpr int NR = decltype(NRR)::value;
                typedef Int<(ONCE && NR < RM)> Once;
                Col b[PR][BL];
                each<PR>([&](auto Q) { fetch(Once{}, b[decltype(Q)::value], decltype(Q)::value); });
                uint32_t a[NR][BL][16]; float sa[NR][BL][2]; bool gone[NR];
                {
                    hu4 raw[NR][BL][4]; int slot[NR];
                    each<NR>([&](auto I) {
                        constexpr int r = decltype(I)::value;
                        each<BL>([&](auto L) {
                            constexpr int l = decltype(L)::value;
                            const uint8_t* const ar = aq + (int64_t)(rs + r) * m.ar + 2048 * l + (uint32_t)(block * 64);
                            each<4>([&](auto G) { raw[r][l][decltype(G)::value] = *(HEPH_G(hu4))(ar + 16 * decltype(G)::value); });
                            const hf2 s2 = *(HEPH_G(hf2))(as + (int64_t)(rs + r) * m.asr + 64 * l + (uint32_t)(block * 2));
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
                for (int c0 = 0; c0 < cols; c0 += TURN) {
                    if constexpr (SHARE) if (c0 + TURN >= cols && share->own && rb - ra <= RM && u1 < units) {
                        int at;
                        const int got = share->take(min(kClaim, units - u1), at);
                        u1 += got; cols += TURN * got;
                    }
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
                        fetch(Once{}, b[q], c0 + q + TURN);
                        if constexpr (BL == 2 && R4 == 15) lds_fence();
                    });
                    float v[4] = { 0, 0, 0, 0 }, z;
                    each<NR>([&](auto I) { constexpr int r = decltype(I)::value; v[r] = merge<1>(lane & 1, acc[0][r], acc[1][r]); });
                    if constexpr (NR == 1) { z = r4d_dpp_xor_add<0x162>(v[0]); z = r4d_dpp_xor_add<0x164>(z); }
                    else if constexpr (NR == 2) { z = merge<2>(lane & 2, v[0], v[1]); z = r4d_dpp_xor_add<0x164>(z); }
                    else { const float t = merge<2>(lane & 2, v[0], v[1]), u = merge<2>(lane & 2, v[2], v[3]); z = merge<4>(lane & 4, t, u); }
                    if constexpr (LANES > 8) z = r4d_dpp_xor_add<0x168>(z);
                    if constexpr (LANES > 16) z += swap16_fi(z);
                    if ((lane & 1) ? nan[1] : nan[0]) z = __uint_as_float(kNaN);
                    const int row = (lane >> 1) & 3;
                    uint32_t dead = 0;
                    each<NR>([&](auto I) { constexpr int r = decltype(I)::value; dead |= (uint32_t)gone[r] << r; });
                    const uint16_t o = (dead >> row & 1u) ? 0 : (uint16_t)(bf16_hi_rne_nan(z) >> 16);
                    if (block < 2 * NR) ((HEPH_GW(uint16_t))y)[(int64_t)(rs + row) * m.yr + col0 + c0 + side + (lane & 1)] = o;
                }
            });
        });
        return u1;
    };
    if constexpr (SHARE) {
        Share share(s_p, tid >> 5, A.i * units + A.u, Z.i * units + Z.u);
        int at = 0, have = 0;
        for (int n = live * units; n > 0; --n) {
            if (have == 0 && share.own) have = share.take(kClaim, at);
            for (int k = 0; k < 2 && have == 0; ++k) have = share.help(at);
            if (have == 0) break;
            const int i = quotient(at, units), u0 = at - i * units;
            int to = units, more;
            if (uni((int)s_l.r1[i] - (int)s_l.r0[i]) > RM) {
                to = min(u0 + kBlock, units);
                if (share.own && u0 + have < to) have += share.take(to - u0 - have, more);
            }
            const int u1 = part(i, u0, min(u0 + have, to), &share);
            have = max(have - (u1 - u0), 0); at += u1 - u0;
        }
    } else
        for (int i = A.i, u0 = A.u; i < Z.i || (i == Z.i && u0 < Z.u); ++i, u0 = 0) part(i, u0, i == Z.i ? Z.u : units, nullptr);
    const int q8 = m.N >> 2;
    for (int j = wave * 32 + lane; j < (m.T - end) * q8; j += waves * 32) *(HEPH_GW(hu2))(y + (int64_t)(end + j / q8) * m.yr + j % q8 * 4) = hu2{ 0, 0 };
    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

int heph_launch_down(const uint8_t* a, const float* as, const int32_t* sorted, const int32_t* offset, uint16_t* y, const HephMeta& m, bool chain, void* stream) {
    if (m.K == 896 || m.K == 1792 || m.K == 3584) return heph_launch_down_flex(a, as, sorted, offset, y, m, chain, stream);
    if (m.K == 7168) return heph_launch_down_7168(a, as, sorted, offset, y, m, chain, stream);
    const hipStream_t st = (hipStream_t)stream;
    const unsigned gw = (unsigned)heph_decode_groups(96, &chain);
#define HEPH_DOWN(BL, SIDE, FORM, CH, ...) R4D_EMIT(st, (heph_down_kernel<BL, SIDE, FORM, Rates<__VA_ARGS__>, CH>), dim3(gw), dim3(256), 0, a, as, sorted, offset, y, m)
#define HEPH_DOWN_CH(BL, SIDE, FORM, ...) (chain ? HEPH_DOWN(BL, SIDE, FORM, r4dchain, __VA_ARGS__) : HEPH_DOWN(BL, SIDE, FORM, R4dUnchained, __VA_ARGS__))
#define HEPH_DOWN_ROWS(SIDE, ...) { if (m.M > share_above<Rates<__VA_ARGS__>>()) return HEPH_DOWN_CH(1, SIDE, 2, __VA_ARGS__); return m.M > 8 && once_from_9<Rates<__VA_ARGS__>>() ? HEPH_DOWN_CH(1, SIDE, 1, __VA_ARGS__) : HEPH_DOWN_CH(1, SIDE, 0, __VA_ARGS__); }
#define X(...) if (serves<Rates<__VA_ARGS__>>(m)) { \
    if (m.K == 4096) return HEPH_DOWN_CH(2, 1, 0, __VA_ARGS__); \
    if (m.K == 1024) HEPH_DOWN_ROWS(2, __VA_ARGS__) \
    if (m.K == 2048) HEPH_DOWN_ROWS(1, __VA_ARGS__) \
}
    HEPH_DOWN_SETS(X)
#undef X
#undef HEPH_DOWN_ROWS
#undef HEPH_DOWN_CH
#undef HEPH_DOWN
    return RAD_E_UNSUPPORTED;
}
