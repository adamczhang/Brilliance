// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_heph_decode_flash_flex.hip -- Flash-422B width-sliced K in {896, 1792, 3584} routed expert down GEMM (e2s2048 and subsegment exps). */
#include "heph_decode.hip.h"
#include "heph_row_loops.h"
#include "heph_share.h"

namespace {

template <int K_COLS, int FORM, class RATES, class CH>
__global__ __launch_bounds__(256) R4D_WAVES(8) void heph_down_flex_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const int32_t* __restrict__ sorted,
    const int32_t* __restrict__ off, uint16_t* __restrict__ y, HephMeta m) {
    if constexpr (CH::on) r4d_chain_wait();
    read_ahead(off, m);
    constexpr int SIDE = K_COLS == 896 ? 2 : 1, BL = K_COLS > 2048 ? 2 : 1, NBLK = K_COLS / 64;
    constexpr bool SHARE = FORM == 2, ONCE = SHARE || (FORM == 1 && once_from_9<RATES>());
    constexpr int RM = BL == 1 ? 4 : 2, PR = HEPH_DOWN_RING, TURN = PR * SIDE, LANES = 32 / SIDE, kClaim = 2, kBlock = 16;
    __shared__ Live s_l;
    __shared__ Parts s_p;
    const int tid = (int)threadIdx.x, lane = tid & 31, live = live_list(load_offsets(off, m.experts), s_l, m.experts), first = uni(s_l.first), end = uni(s_l.end), units = m.N / TURN;
    const int wave = uni(SHARE ? (tid >> 5) * (int)gridDim.x + (int)blockIdx.x : (int)blockIdx.x * 8 + (tid >> 5)), waves = (int)gridDim.x * 8;
    const Split<RATES::B> split(s_l, m, live, first, end, units);
    At A, Z;
    split.cut(s_l, m, wave, waves, A, Z);
    const bool subseg = m.erow != (int)heph_exp_bytes(K_COLS);
    const int seg_sh = subseg ? ((K_COLS % 256 == 0) ? 2 : 1) : 5, seg_b = 1 + (1 << (seg_sh - 1)), seg_mask = (1 << seg_sh) - 1;
    const uint32_t side_m = SIDE == 1 ? 0xffffffffu : (lane < 16 ? 0x0000ffffu : 0xffff0000u);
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
                    const int blk = 32 * l + block;
                    if (blk < NBLK) {
                        load_block<R4, decltype(O)::value != 0>(wbase + (uint32_t)(c * wrow) + Rate<R4>::at(32 * l) + wv, b[l].r, lane & 1);
                        const uint8_t* const p = ebase + (uint32_t)(c * m.erow + (blk >> seg_sh) * seg_b) + ev;
                        b[l].e = *(HEPH_G(uint8_t))p; b[l].f = *(HEPH_G(uint8_t))(p + 1 + ((blk & seg_mask) >> 1));
                    } else {
                        b[l] = Col{};
                    }
                });
            };
            for (int rs = ra; rs < rb; rs += RM) with_rows<RM>(min(RM, rb - rs), [&](auto NRR) {
                constexpr int NR = decltype(NRR)::value;
                typedef Int<(ONCE && NR < RM)> Once;
                Col b[PR][BL];
                each<PR>([&](auto Q) { fetch(Once{}, b[decltype(Q)::value], decltype(Q)::value); });
                uint32_t a[NR][BL][16]; float sa[NR][BL][2]; bool gone[NR];
                {
                    int slot[NR];
                    each<NR>([&](auto I) {
                        constexpr int r = decltype(I)::value;
                        slot[r] = vload(&sorted[rs + r]);
                        gone[r] = uni(slot[r]) < 0;
                        each<BL>([&](auto L) {
                            constexpr int l = decltype(L)::value;
                            if (32 * l + block < NBLK) {
                                const uint8_t* const ar = aq + (int64_t)(rs + r) * m.ar + 2048 * l + (uint32_t)(block * 64);
                                hu4 raw[4];
                                each<4>([&](auto G) { raw[decltype(G)::value] = *(HEPH_G(hu4))(ar + 16 * decltype(G)::value); });
                                const hf2 s2 = *(HEPH_G(hf2))(as + (int64_t)(rs + r) * m.asr + 64 * l + (uint32_t)(block * 2));
                                sa[r][l][0] = s2[0]; sa[r][l][1] = s2[1];
                                each<8>([&](auto Q) { constexpr int q = decltype(Q)::value; const uint32_t lo = raw[q >> 1][2 * (q & 1)], hi = raw[q >> 1][2 * (q & 1) + 1]; a[r][l][2 * q] = __builtin_amdgcn_perm(hi, lo, 0x06040200u); a[r][l][2 * q + 1] = __builtin_amdgcn_perm(hi, lo, 0x07050301u); });
                            } else {
                                sa[r][l][0] = 0.0f; sa[r][l][1] = 0.0f;
                                each<16>([&](auto Q) { a[r][l][decltype(Q)::value] = 0u; });
                            }
                        });
                    });
                }
#pragma clang loop unroll(disable)
                for (int c0 = 0; c0 < cols; c0 += TURN) {
                    if constexpr (SHARE) if (c0 + TURN >= cols && share->own && rb - ra <= RM && u1 < units) {
                        int at;
                        const int got = share->take(min(kClaim, units - u1), at);
                        u1 += got; cols += TURN * got;
                    }
                    uint32_t qt[PR][BL][4]; float acc[PR][NR]; bool nan[PR]; int sh[PR];
                    if constexpr (R4 != HEPH_RAW) each<PR>([&](auto Q) { constexpr int q = decltype(Q)::value; each<BL>([&](auto L) { constexpr int l = decltype(L)::value; tail<R4>(b[q ^ 1][l].r.v, qt[q][l]); }); });
                    each<PR>([&](auto Q) {
                        constexpr int q = decltype(Q)::value;
                        nan[q] = false;
                        bool hi_e = false;
                        each<BL>([&](auto L) {
                            constexpr int l = decltype(L)::value;
                            if (32 * l + block < NBLK) hi_e = hi_e || (b[q][l].e >= 240u && b[q][l].e < 255u);
                        });
                        sh[q] = ((__ballot(hi_e) & side_m) != 0u) ? 20 : 0;
                        each<NR>([&](auto I) { acc[q][decltype(I)::value] = 0.0f; });
                        each<BL>([&](auto L) {
                            constexpr int l = decltype(L)::value;
                            if (32 * l + block < NBLK) {
                                uint32_t w[16];
                                block_bytes<R4>(b[q][l].r.v, qt[q][l], w);
                                const uint32_t f = b[q][l].f >> fsh;
                                const int eb = (int)b[q][l].e - 127 + kByteShift - sh[q], ex[2] = { eb - (int)(f & 3u), eb - (int)(f >> 2 & 3u) };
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
                            }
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
                    const int zsh = (lane & 1) ? sh[1] : sh[0];
                    if (zsh) z = __builtin_amdgcn_ldexpf(z, zsh);
                    const bool nan0 = (__ballot(nan[0]) & side_m) != 0u, nan1 = (__ballot(nan[1]) & side_m) != 0u;
                    if ((lane & 1) ? nan1 : nan0) z = __uint_as_float(kNaN);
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

int heph_launch_down_flex(const uint8_t* a, const float* as, const int32_t* sorted, const int32_t* offset, uint16_t* y, const HephMeta& m, bool chain, void* stream) {
    const hipStream_t st = (hipStream_t)stream;
    const unsigned gw = (unsigned)heph_decode_groups(96, &chain);
#define HEPH_FLEX(KC, FORM, CH, ...) R4D_EMIT(st, (heph_down_flex_kernel<KC, FORM, Rates<__VA_ARGS__>, CH>), dim3(gw), dim3(256), 0, a, as, sorted, offset, y, m)
#define HEPH_FLEX_CH(KC, FORM, ...) (chain ? HEPH_FLEX(KC, FORM, r4dchain, __VA_ARGS__) : HEPH_FLEX(KC, FORM, R4dUnchained, __VA_ARGS__))
#define HEPH_FLEX_ROWS(KC, ...) { if ((KC) <= 2048 && m.M > share_above<Rates<__VA_ARGS__>>()) return HEPH_FLEX_CH(KC, 2, __VA_ARGS__); return (KC) <= 2048 && m.M > 8 && once_from_9<Rates<__VA_ARGS__>>() ? HEPH_FLEX_CH(KC, 1, __VA_ARGS__) : HEPH_FLEX_CH(KC, 0, __VA_ARGS__); }
#define X(...) if (serves<Rates<__VA_ARGS__>>(m)) { \
    if (m.K == 896)  HEPH_FLEX_ROWS(896, __VA_ARGS__) \
    if (m.K == 1792) HEPH_FLEX_ROWS(1792, __VA_ARGS__) \
    if (m.K == 3584) return HEPH_FLEX_CH(3584, 0, __VA_ARGS__); \
}
    HEPH_DOWN_SETS(X)
#undef X
#undef HEPH_FLEX_ROWS
#undef HEPH_FLEX_CH
#undef HEPH_FLEX
    return RAD_E_UNSUPPORTED;
}
