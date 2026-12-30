// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_heph_decode_flash_up.hip -- Flash-422B K = 1536 routed expert up GEMM for decode and verify steps. */
#include "heph_decode.hip.h"
#include "heph_row_loops.h"
#include "heph_share.h"

namespace {

/* 8 waves, RM = 2 rows in LDS (24 KB + 3 KB <= 32 KB: 4 WGs/WGP), two 768-column halves piped through one UpSet<R4>. */
template <int MAXM, class RATES, class CH>
__global__ __launch_bounds__(256) R4D_WAVES(8) HEPH_CODE_AT(256) void heph_up_1536_kernel(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    uint8_t* __restrict__ q_out, float* __restrict__ s_out, HephMeta m) {
    if constexpr (CH::on) r4d_chain_wait();
    read_ahead(off, m);
    constexpr int RM = 2, GROUPS = HEPH_UP_K_FLASH / 32, SETS = 3, PASSES_HALF = 6;
    constexpr bool LINES = MAXM > 8, SHARE = LINES && (MAXM > 32 ? !RATES::has(12) : !(RATES::has(8) || RATES::has(9) || RATES::has(10) || RATES::has(11) || RATES::has(12) || RATES::has(16)));
    __shared__ __align__(16) uint32_t s_a[8][RM][HEPH_UP_K_FLASH / 4];
    __shared__ __align__(8) float s_as[8][RM][GROUPS];
    constexpr int kGone = 255, SLOTS = MAXM * 32 / 256, TOKS = MAXM <= 32 ? MAXM * 32 : 1888;
    __shared__ uint8_t s_tok[TOKS];
    __shared__ Live s_l;
    __shared__ Parts s_p;
    const int tid = (int)threadIdx.x, lane = tid & 31, sub8 = tid & 7;
    const Offs offs = load_offsets(off, m.experts);
    int sl[SLOTS];
    each<SLOTS>([&](auto K) { constexpr int k = decltype(K)::value; sl[k] = 0; if (tid + 256 * k < m.T) sl[k] = vload(&sorted[tid + 256 * k]); });
    const float per = __builtin_amdgcn_rcpf((float)m.topk);
    auto row_of = [&](int s) { return s < 0 ? kGone : (int)(((float)s + 0.5f) * per); };
    each<SLOTS>([&](auto K) { constexpr int k = decltype(K)::value; if (tid + 256 * k < min(m.T, TOKS)) s_tok[tid + 256 * k] = (uint8_t)row_of(sl[k]); });
    const uint32_t psel = (sub8 & 1) ? 0x07050301u : 0x02000604u;
    const int live = live_list(offs, s_l, m.experts), first = uni(s_l.first), end = uni(s_l.end), units = m.N >> 5;
    const int wave = uni(SHARE ? (tid >> 5) * (int)gridDim.x + (int)blockIdx.x : (int)blockIdx.x * 8 + (tid >> 5)), waves = (int)gridDim.x * 8;
    const Split<RATES::B> split(s_l, m, live, first, end, units);
    At A, Z;
    split.cut(s_l, m, wave, waves, A, Z);
    const int sub4 = lane & 3, col8 = lane >> 2, outcol = 8 * sub4 + col8, wv8 = tid >> 5;
    auto part = [&](int i, int u0, int u1, Share* share) {
        const int e = uni((int)s_l.exp[i]), ra = uni((int)s_l.r0[i]), rb = uni((int)s_l.r1[i]), bk = RATES::B == 1 ? 0 : split.run(i), wrow = m.wrow[bk];
        const uint8_t* const wbase = entry(m.w, m.wstep, m.at, e) + (int64_t)(u0 * 32) * wrow;
        const uint8_t* const ebase = entry(m.e, m.estep, m.at, e) + (int64_t)(u0 * 32) * m.erow;
        RATES::with(m.r4[bk], [&](auto RR) {
            constexpr int R4 = decltype(RR)::value;
            const uint32_t wv = (uint32_t)(col8 * wrow + Rate<R4>::at(sub4)), ev = (uint32_t)(col8 * m.erow);
            int ce = (u1 - u0) * 4;
            auto fetch_half = [&](UpSet<R4>& b, int cg, int half, int t) {
                cg = min(cg, ce - 1);
                load_block<R4>(wbase + (uint32_t)(cg * 8 * wrow) + Rate<R4>::at(12 * half + 4 * t) + wv, b.r[t], sub4 & 1);
            };
            auto fetch_exps_half = [&](uint32_t (&eh)[2], uint32_t& eb_out, int cg, int half) {
                typedef uint32_t a1 __attribute__((aligned(1)));
                const uint8_t* const p = ebase + (uint32_t)(min(cg, ce - 1) * 8 * m.erow) + ev;
                eb_out = *(HEPH_G(uint8_t))p;
                eh[0] = *(HEPH_G(a1))(p + 6 * half);
                eh[1] = *(HEPH_G(a1))(p + 3 + 6 * half);
            };
            for (int rs = ra; rs < rb; rs += RM) with_rows<RM>(min(RM, rb - rs), [&](auto NRR) {
                constexpr int NR = decltype(NRR)::value;
                const uint32_t* ap[NR]; const float* sp[NR]; float keep[NR]; bool gone[NR];
#pragma clang loop unroll(disable)
                for (int r = 0; r < NR; ++r) {
                    const int tok = (TOKS == MAXM * 32 || rs + r < TOKS) ? uni((int)s_tok[rs + r]) : uni(row_of(vload(&sorted[rs + r])));
                    gone[r] = tok == kGone; ap[r] = &s_a[wv8][r][16 * sub4]; sp[r] = &s_as[wv8][r][2 * sub4]; keep[r] = 0.0f;
                    const uint16_t* const xr = x + (int64_t)(tok == kGone ? 0 : tok) * m.ar;
#pragma clang loop unroll(disable)
                    for (int half = 0; half < 2; ++half) {
                        hu2 xu[PASSES_HALF];
                        each<PASSES_HALF>([&](auto P) { constexpr int p = decltype(P)::value; xu[p] = *(HEPH_G(hu2))(xr + 768 * half + (uint32_t)(lane * 4) + 128 * p); });
#pragma clang loop unroll(disable)
                        for (int p = 0; p < PASSES_HALF; ++p) {
                            const int g = 24 * half + 4 * p + (lane >> 3);
                            const float v0 = bf16_to_f32((uint16_t)xu[0][0]), v1 = bf16_to_f32((uint16_t)(xu[0][0] >> 16)), v2 = bf16_to_f32((uint16_t)xu[0][1]), v3 = bf16_to_f32((uint16_t)(xu[0][1] >> 16));
                            const float mx = r4d_xor_max<8>(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)))), sc = mx > 0.0f ? ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
                            if (sub8 == 0) s_as[wv8][r][g] = sc;
                            const uint32_t pk = fp8_4(v0, v1, v2, v3, ue8m0_inv(sc)), ot = r4d_xor_lane_u32<1>(pk);
                            s_a[wv8][r][8 * g + sub8] = __builtin_amdgcn_perm(pk, ot, psel);
                            each<PASSES_HALF - 1>([&](auto P) { constexpr int k = decltype(P)::value; xu[k] = xu[k + 1]; });
                        }
                    }
                }
                lds_fence();
                UpSet<R4> S;
                uint32_t eh[2] = { 0, 0 }, eb = 0;
                each<SETS>([&](auto T) { fetch_half(S, 0, 0, decltype(T)::value); });
                fetch_exps_half(eh, eb, 0, 0);
                uint32_t hq[NR]; float hs[NR];
                if constexpr (LINES) each<NR>([&](auto I) { hq[decltype(I)::value] = 0; hs[decltype(I)::value] = 0.0f; });
#pragma clang loop unroll(disable)
                for (int cg = 0; cg < ce; ++cg) {
                    if constexpr (SHARE) if (cg + 1 == ce && share->own && rb - ra <= RM && u1 < units) {
                        int at;
                        if (share->take(1, at)) { ++u1; ce += 4; }
                    }
                    float acc[NR];
                    each<NR>([&](auto I) { acc[decltype(I)::value] = 0.0f; });
                    const uint32_t cur_eb = eb;
                    const bool nan = cur_eb == 255u;
                    each<2>([&](auto HF) {
                        constexpr int half = decltype(HF)::value;
                        const uint32_t f01 = __builtin_amdgcn_perm(eh[1], eh[0], 0x05030201u) >> (4 * sub4), f2 = (eh[1] >> 16) >> (4 * sub4);
                        const int next_cg = half ? cg + 1 : cg, next_half = half ^ 1;
                        each<SETS>([&](auto T) {
                            constexpr int t = decltype(T)::value;
                            uint32_t w[16], q[4];
                            tail_of_row_before<R4, HEPH_UP_RING, 4>(S.r[t], q);
                            block_bytes<R4>(S.r[t].v, q, w);
                            fetch_half(S, next_cg, next_half, t);
                            if constexpr (t == 0) fetch_exps_half(eh, eb, next_cg, next_half);
                            const uint32_t f = t == 2 ? f2 : f01 >> (16 * (t & 1));
                            const int ex[2] = { (int)cur_eb - 127 + kByteShift - (int)(f & 3u), (int)cur_eb - 127 + kByteShift - (int)(f >> 2 & 3u) };
                            each<NR>([&](auto I) {
                                constexpr int r = decltype(I)::value;
                                lds_fence();
                                const float2 as = *(const float2*)(sp[r] + 24 * half + 8 * t);
                                each<2>([&](auto H) {
                                    constexpr int h = decltype(H)::value;
                                    const uint4 a0 = *(const uint4*)(ap[r] + 192 * half + 64 * t + 8 * h), a1 = *(const uint4*)(ap[r] + 192 * half + 64 * t + 8 * h + 4);
                                    const uint32_t* const v = w + 8 * h;
                                    float g = dot4(v[0], a0.x, 0.0f);
                                    g = dot4(v[1], a0.y, g); g = dot4(v[2], a0.z, g); g = dot4(v[3], a0.w, g);
                                    g = dot4(v[4], a1.x, g); g = dot4(v[5], a1.y, g); g = dot4(v[6], a1.z, g); g = dot4(v[7], a1.w, g);
                                    acc[r] = fmaf(__builtin_amdgcn_ldexpf(g, ex[h]), h ? as.y : as.x, acc[r]);
                                });
                            });
                        });
                    });
                    const int cgl = cg & 3;
                    each<NR>([&](auto I) { constexpr int r = decltype(I)::value; float v = r4d_dpp_xor_add<0x161>(acc[r]); v = r4d_dpp_xor_add<0x162>(v); if (sub4 == cgl) keep[r] = nan ? __uint_as_float(kNaN) : v; });
                    if (cgl == 3) {
                        const int u = u0 + (cg >> 2), n0 = 32 * u;
                        each<NR>([&](auto I) {
                            constexpr int r = decltype(I)::value;
                            const float fv = gone[r] ? 0.0f : bf16r(relu2_clamped(bf16r(keep[r]), m.limit, m.inv_limit, m.round)), mx = r4d_wave_max(fabsf(fv)), sc = mx > 0.0f ? ue8m0_ceil(mx * (1.0f / 448.0f)) : 1.0f;
                            const uint8_t o = fp8_1(fv, ue8m0_inv(sc));
                            if constexpr (LINES) { hq[r] = hq[r] >> 8 | (uint32_t)o << 24; if (lane == (u & 31)) hs[r] = sc; }
                            else {
                                ((HEPH_GW(uint8_t))q_out)[(int64_t)(rs + r) * m.yr + n0 + outcol] = o;
                                if (lane == 0) ((HEPH_GW(float))s_out)[(int64_t)(rs + r) * m.qsr + (n0 >> 5)] = sc;
                            }
                        });
                        if constexpr (LINES) {
                            const int lo = u0;
                            const bool last = cg + 1 == ce;
                            if ((u & 3) == 3 || last) {
#pragma clang loop unroll(disable)
                                for (int v = u; v >= max(lo, u & ~3); --v) each<NR>([&](auto I) { constexpr int r = decltype(I)::value; ((HEPH_GW(uint8_t))q_out)[(int64_t)(rs + r) * m.yr + 32 * v + outcol] = (uint8_t)(hq[r] >> 24); hq[r] <<= 8; });
                            }
                            if ((u & 31) == 31 || last) {
                                const int v = (u & ~31) + lane;
                                if (v >= lo && v <= u) each<NR>([&](auto I) { constexpr int r = decltype(I)::value; ((HEPH_GW(float))s_out)[(int64_t)(rs + r) * m.qsr + v] = hs[r]; });
                            }
                        }
                    }
                }
            });
        });
        return u1;
    };
    if constexpr (SHARE) {
        Share share(s_p, wv8, A.i * units + A.u, Z.i * units + Z.u);
        int at = 0, have = 0;
        for (int n = live * units; n > 0; --n) {
            if (have == 0 && share.own) have = share.take(1, at);
            for (int k = 0; k < 2 && have == 0; ++k) have = share.help(at);
            if (have == 0) break;
            const int i = quotient(at, units), u0 = at - i * units;
            int to = units, more;
            if (uni((int)s_l.r1[i] - (int)s_l.r0[i]) > RM) {
                to = (u0 | 3) + 1;
                if (share.own && u0 + have < to) have += share.take(to - u0 - have, more);
            }
            const int u1 = part(i, u0, min(u0 + have, to), &share);
            have = max(have - (u1 - u0), 0); at += u1 - u0;
        }
    } else
        for (int i = A.i, u0 = A.u; i < Z.i || (i == Z.i && u0 < Z.u); ++i, u0 = 0) {
            const int u1 = i == Z.i ? Z.u : units; const bool blocks = LINES && uni((int)s_l.r1[i] - (int)s_l.r0[i]) > RM;
            for (int u = u0, to; u < u1; u = to) { to = blocks ? min((u | 3) + 1, u1) : u1; part(i, u, to, nullptr); }
        }
    const int q16 = m.N >> 4;
    for (int j = wave * 32 + lane; j < (m.T - end) * q16; j += waves * 32) *(HEPH_GW(hu4))(q_out + (int64_t)(end + j / q16) * m.yr + j % q16 * 16) = hu4{ 0, 0, 0, 0 };
    for (int j = wave * 32 + lane; j < (m.T - end) * units; j += waves * 32) ((HEPH_GW(float))s_out)[(int64_t)(end + j / units) * m.qsr + j % units] = 1.0f;
    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

int heph_launch_up_1536(const uint16_t* x, const int32_t* sorted, const int32_t* offset, uint8_t* q, float* s, const HephMeta& m, bool chain, void* stream) {
    const hipStream_t st = (hipStream_t)stream;
    const unsigned gw = (unsigned)heph_decode_groups(96, &chain);
#define HEPH_UP1536(MM, CH, ...) R4D_EMIT(st, (heph_up_1536_kernel<MM, Rates<__VA_ARGS__>, CH>), dim3(gw), dim3(256), 0, x, sorted, offset, q, s, m)
#define X(...) if (serves<Rates<__VA_ARGS__>>(m)) { if (m.M <= 8) return chain ? HEPH_UP1536(8, r4dchain, __VA_ARGS__) : HEPH_UP1536(8, R4dUnchained, __VA_ARGS__); if (m.M <= 32) return chain ? HEPH_UP1536(32, r4dchain, __VA_ARGS__) : HEPH_UP1536(32, R4dUnchained, __VA_ARGS__); return chain ? HEPH_UP1536(64, r4dchain, __VA_ARGS__) : HEPH_UP1536(64, R4dUnchained, __VA_ARGS__); }
    HEPH_UP_SETS(X)
#undef X
#undef HEPH_UP1536
    return RAD_E_UNSUPPORTED;
}
