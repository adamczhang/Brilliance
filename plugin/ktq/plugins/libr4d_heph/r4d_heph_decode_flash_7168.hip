// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_heph_decode_flash_7168.hip -- Flash-422B whole-expert K = 7168 routed expert down GEMM: four 2048-col segment passes over 32-col output tiles, coalesced 32-lane stores. */
#include "heph_decode.hip.h"
#include "heph_row_loops.h"
#include "heph_share.h"

namespace {

template <class RATES, class CH>
__global__ __launch_bounds__(256) R4D_WAVES(8) void heph_down_7168_kernel(
    const uint8_t* __restrict__ aq, const float* __restrict__ as, const int32_t* __restrict__ sorted,
    const int32_t* __restrict__ off, uint16_t* __restrict__ y, HephMeta m) {
    if constexpr (CH::on) r4d_chain_wait();
    read_ahead(off, m);
    constexpr int NBLK = 7168 / 64, RM = 2, PR = HEPH_DOWN_RING;
    __shared__ Live s_l;
    const int tid = (int)threadIdx.x, lane = tid & 31, live = live_list(load_offsets(off, m.experts), s_l, m.experts), first = uni(s_l.first), end = uni(s_l.end), units = m.N / PR;
    const int wave = uni((int)blockIdx.x * 8 + (tid >> 5)), waves = (int)gridDim.x * 8;
    const Split<RATES::B> split(s_l, m, live, first, end, units);
    At A, Z;
    split.cut(s_l, m, wave, waves, A, Z);
    for (int i = A.i, u0 = A.u; i < Z.i || (i == Z.i && u0 < Z.u); ++i, u0 = 0) {
        const int u1 = i == Z.i ? Z.u : units;
        const int e = uni((int)s_l.exp[i]), ra = uni((int)s_l.r0[i]), rb = uni((int)s_l.r1[i]), bk = RATES::B == 1 ? 0 : split.run(i), wrow = m.wrow[bk], col0 = PR * u0, cols = PR * (u1 - u0);
        const uint8_t* const wbase = entry(m.w, m.wstep, m.at, e) + (int64_t)col0 * wrow;
        const uint8_t* const ebase = entry(m.e, m.estep, m.at, e) + (int64_t)col0 * m.erow;
        RATES::with(m.r4[bk], [&](auto RR) {
            constexpr int R4 = decltype(RR)::value;
            typedef Column<R4> Col;
            const uint32_t fsh = 4 * (lane & 1);
            for (int rs = ra; rs < rb; rs += RM) with_rows<RM>(min(RM, rb - rs), [&](auto NRR) {
                constexpr int NR = decltype(NRR)::value;
                bool gone[NR];
                each<NR>([&](auto I) { constexpr int r = decltype(I)::value; gone[r] = uni(vload(&sorted[rs + r])) < 0; });
#pragma clang loop unroll(disable)
                for (int c_tile = 0; c_tile < cols; c_tile += 32) {
                    const int tile_cols = min(32, cols - c_tile);
                    float tile_z[NR];
                    each<NR>([&](auto I) { tile_z[decltype(I)::value] = 0.0f; });
                    uint32_t tile_nan = 0u;
#pragma clang loop unroll(disable)
                    for (int pass = 0; pass < 4; ++pass) {
                        const int blk = pass * 32 + lane;
                        auto fetch = [&](Col& b, int c) {
                            c = min(c, c_tile + tile_cols - 1);
                            if (blk < NBLK) {
                                load_block<R4, false>(wbase + (uint32_t)(c * wrow) + Rate<R4>::at(blk), b.r, lane & 1);
                                const uint8_t* const p = ebase + (uint32_t)(c * m.erow + pass * (1 + HEPH_SEG / 128));
                                b.e = *(HEPH_G(uint8_t))p; b.f = *(HEPH_G(uint8_t))(p + 1 + (lane >> 1));
                            } else {
                                b = Col{};
                            }
                        };
                        Col b[PR];
                        each<PR>([&](auto Q) { fetch(b[decltype(Q)::value], c_tile + decltype(Q)::value); });
                        uint32_t a[NR][16]; float sa[NR][2];
                        each<NR>([&](auto I) {
                            constexpr int r = decltype(I)::value;
                            if (blk < NBLK) {
                                const uint8_t* const ar = aq + (int64_t)(rs + r) * m.ar + (uint32_t)(blk * 64);
                                hu4 raw[4];
                                each<4>([&](auto G) { raw[decltype(G)::value] = *(HEPH_G(hu4))(ar + 16 * decltype(G)::value); });
                                const hf2 s2 = *(HEPH_G(hf2))(as + (int64_t)(rs + r) * m.asr + (uint32_t)(blk * 2));
                                sa[r][0] = s2[0]; sa[r][1] = s2[1];
                                each<8>([&](auto Q) { constexpr int q = decltype(Q)::value; const uint32_t lo = raw[q >> 1][2 * (q & 1)], hi = raw[q >> 1][2 * (q & 1) + 1]; a[r][2 * q] = __builtin_amdgcn_perm(hi, lo, 0x06040200u); a[r][2 * q + 1] = __builtin_amdgcn_perm(hi, lo, 0x07050301u); });
                            } else {
                                sa[r][0] = 0.0f; sa[r][1] = 0.0f;
                                each<16>([&](auto Q) { a[r][decltype(Q)::value] = 0u; });
                            }
                        });
#pragma clang loop unroll(disable)
                        for (int t = 0; t < tile_cols; t += PR) {
                            uint32_t qt[PR][4]; float acc[PR][NR]; bool nan[PR];
                            if constexpr (R4 != HEPH_RAW) each<PR>([&](auto Q) { constexpr int q = decltype(Q)::value; tail<R4>(b[q ^ 1].r.v, qt[q]); });
                            each<PR>([&](auto Q) {
                                constexpr int q = decltype(Q)::value;
                                nan[q] = false;
                                each<NR>([&](auto I) { acc[q][decltype(I)::value] = 0.0f; });
                                if (blk < NBLK) {
                                    uint32_t w[16];
                                    block_bytes<R4>(b[q].r.v, qt[q], w);
                                    const uint32_t f = b[q].f >> fsh;
                                    const int eb = (int)b[q].e - 127 + kByteShift, ex[2] = { eb - (int)(f & 3u), eb - (int)(f >> 2 & 3u) };
                                    nan[q] = nan[q] || b[q].e == 255u;
                                    each<NR>([&](auto I) {
                                        constexpr int r = decltype(I)::value;
                                        each<2>([&](auto H) {
                                            constexpr int h = decltype(H)::value;
                                            float g = 0.0f;
                                            each<8>([&](auto K) { constexpr int k = decltype(K)::value; g = dot4(w[8 * h + k], a[r][8 * h + k], g); });
                                            acc[q][r] = fmaf(__builtin_amdgcn_ldexpf(g, ex[h]), sa[r][h], acc[q][r]);
                                        });
                                    });
                                }
                                fetch(b[q], c_tile + t + PR + q);
                            });
                            float v[2] = { 0, 0 }, z;
                            each<NR>([&](auto I) { constexpr int r = decltype(I)::value; v[r] = merge<1>(lane & 1, acc[0][r], acc[1][r]); });
                            if constexpr (NR == 1) { z = r4d_dpp_xor_add<0x162>(v[0]); z = r4d_dpp_xor_add<0x164>(z); }
                            else { z = merge<2>(lane & 2, v[0], v[1]); z = r4d_dpp_xor_add<0x164>(z); }
                            z = r4d_dpp_xor_add<0x168>(z);
                            z += swap16_fi(z);
                            if (__ballot(nan[0]) != 0u) tile_nan |= (1u << t);
                            if (__ballot(nan[1]) != 0u) tile_nan |= (1u << (t + 1));
                            auto rdlane_f = [](float x, int l) { return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), l)); };
                            const float z00 = rdlane_f(z, 0), z01 = rdlane_f(z, 1);
                            const float z10 = rdlane_f(z, 2), z11 = rdlane_f(z, 3);
                            if ((lane & ~1) == t) {
                                tile_z[0] += (lane & 1) ? z01 : z00;
                                if constexpr (NR > 1) tile_z[1] += (lane & 1) ? z11 : z10;
                            }
                        }
                    }
                    if (lane < tile_cols) {
                        const bool my_nan = (tile_nan >> lane) & 1u;
                        each<NR>([&](auto I) {
                            constexpr int r = decltype(I)::value;
                            const float fv = my_nan ? __uint_as_float(kNaN) : tile_z[r];
                            const uint16_t o = gone[r] ? 0 : (uint16_t)(bf16_hi_rne_nan(fv) >> 16);
                            ((HEPH_GW(uint16_t))y)[(int64_t)(rs + r) * m.yr + col0 + c_tile + lane] = o;
                        });
                    }
                }
            });
        });
    }
    const int q8 = m.N >> 2;
    for (int j = wave * 32 + lane; j < (m.T - end) * q8; j += waves * 32) *(HEPH_GW(hu2))(y + (int64_t)(end + j / q8) * m.yr + j % q8 * 4) = hu2{ 0, 0 };
    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

int heph_launch_down_7168(const uint8_t* a, const float* as, const int32_t* sorted, const int32_t* offset, uint16_t* y, const HephMeta& m, bool chain, void* stream) {
    const hipStream_t st = (hipStream_t)stream;
    const unsigned gw = (unsigned)heph_decode_groups(96, &chain);
#define HEPH_7168_CH(...) (chain ? R4D_EMIT(st, (heph_down_7168_kernel<Rates<__VA_ARGS__>, r4dchain>), dim3(gw), dim3(256), 0, a, as, sorted, offset, y, m) : R4D_EMIT(st, (heph_down_7168_kernel<Rates<__VA_ARGS__>, R4dUnchained>), dim3(gw), dim3(256), 0, a, as, sorted, offset, y, m))
#define X(...) if (serves<Rates<__VA_ARGS__>>(m)) return HEPH_7168_CH(__VA_ARGS__);
    HEPH_DOWN_SETS(X)
#undef X
#undef HEPH_7168_CH
    return RAD_E_UNSUPPORTED;
}
