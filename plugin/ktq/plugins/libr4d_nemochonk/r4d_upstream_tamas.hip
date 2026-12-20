// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 C_Tamas
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_upstream_tamas.hip -- Upstream decode/verify kernel ports from StillDeadcode/radiance:
 *   - PR #1455 (C_Tamas): verify_had_rows (wave-local Hadamard-128 INT8 quant, extended to g=256)
 *   - PR #1456 (C_Tamas): dsp8_merge (1-wave M=1 R=8 row_topk_merge) and proposal_wave
 *                         (parallelized M=1 mtp_couple_propose)
 */

#include <hip/hip_runtime.h>
#include <rad_spechub.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_plugin.h"

namespace {

/* ====================================================== 1. verify_had_rows (PR #1455) */

/* Hadamard-128 INT8: one 32-lane wave per independent 128-wide block. Whole groups only.
 * No cross-wave reduction and no changed normalization or integer rounding. */
template <class Chain, int Waves>
__global__ __launch_bounds__(32 * Waves)
void verify_had_rows(const uint16_t* __restrict__ x, uint8_t* __restrict__ q,
                     float* __restrict__ s, uint32_t nkb, uint32_t x_ld,
                     uint32_t q_ld, uint32_t s_ld) {
    if constexpr (Chain::on) r4d_chain_wait_vec();
    const uint32_t row = blockIdx.x, lane = threadIdx.x & 31u;
    const uint32_t kb  = blockIdx.y * (uint32_t)Waves + (threadIdx.x >> 5u);
    if (kb < nkb) {
        const uint32_t c0 = kb * 128u + lane * 4u;
        const uint2 p = *(const uint2*)(x + (size_t)row * x_ld + c0);
        float v[4] = { __uint_as_float(p.x << 16), __uint_as_float(p.x & 0xffff0000u),
                       __uint_as_float(p.y << 16), __uint_as_float(p.y & 0xffff0000u) };
        r4d_fwht_wave<128>(v, (int)lane);
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if (lane == 0u) s[(size_t)row * s_ld + kb] = sc;
        const float inv = 1.0f / sc;
        uint32_t out = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int code = (int)rintf(fminf(fmaxf(v[j] * inv, -127.0f), 127.0f));
            out |= ((uint32_t)code & 0xffu) << (8 * j);
        }
        *(uint32_t*)(q + (size_t)row * q_ld + c0) = out;
    }
    if constexpr (Chain::on) r4d_chain_done();
}

/* Zero-LDS wave-local Hadamard-128 x2 INT8 for group=256 (two 16-lane sub-waves x 8 elems/lane). */
__device__ __forceinline__ void verify_fwht128_8(float (&v)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    r4d_fwht_xstage<8, 1>(v, lane);
    r4d_fwht_xstage<8, 2>(v, lane);
    r4d_fwht_xstage<8, 4>(v, lane);
    r4d_fwht_xstage<8, 8>(v, lane);
}

template <class Chain, int Waves>
__global__ __launch_bounds__(32 * Waves)
void verify_had_rows_g256(const uint16_t* __restrict__ x, uint8_t* __restrict__ q,
                          float* __restrict__ s, uint32_t nkb, uint32_t x_ld,
                          uint32_t q_ld, uint32_t s_ld) {
    if constexpr (Chain::on) r4d_chain_wait_vec();
    const uint32_t row = blockIdx.x, lane = threadIdx.x & 31u;
    const uint32_t kb  = blockIdx.y * (uint32_t)Waves + (threadIdx.x >> 5u);
    if (kb < nkb) {
        const uint32_t c0 = kb * 256u + lane * 8u;
        const uint16_t* const xp = x + (size_t)row * x_ld + c0;
        const uint2 p0 = *(const uint2*)(xp);
        const uint2 p1 = *(const uint2*)(xp + 4u);
        float v[8] = {
            __uint_as_float(p0.x << 16), __uint_as_float(p0.x & 0xffff0000u),
            __uint_as_float(p0.y << 16), __uint_as_float(p0.y & 0xffff0000u),
            __uint_as_float(p1.x << 16), __uint_as_float(p1.x & 0xffff0000u),
            __uint_as_float(p1.y << 16), __uint_as_float(p1.y & 0xffff0000u),
        };
        verify_fwht128_8(v, (int)lane);
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(v[j]));
        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if (lane == 0u) s[(size_t)row * s_ld + kb] = sc;
        const float inv = 1.0f / sc;
        uint32_t out0 = 0u, out1 = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c_lo = (int)rintf(fminf(fmaxf(v[j]     * inv, -127.0f), 127.0f));
            const int c_hi = (int)rintf(fminf(fmaxf(v[j + 4] * inv, -127.0f), 127.0f));
            out0 |= ((uint32_t)c_lo & 0xffu) << (8 * j);
            out1 |= ((uint32_t)c_hi & 0xffu) << (8 * j);
        }
        uint8_t* const qp = q + (size_t)row * q_ld + c0;
        *(uint32_t*)(qp)      = out0;
        *(uint32_t*)(qp + 4u) = out1;
    }
    if constexpr (Chain::on) r4d_chain_done();
}

template <int Waves, bool G256>
int verify_had_send(bool ch, const RadTensor* x, const RadTensor* q, const RadTensor* sc,
                    uint32_t M, uint32_t nkb, uint32_t xp, uint32_t qp, uint32_t sp,
                    RadStream stream) {
    const dim3 grid(M, (nkb + (uint32_t)Waves - 1u) / (uint32_t)Waves);
    const dim3 block(32u * (uint32_t)Waves);
    if constexpr (G256) {
        if (ch)
            return R4D_EMIT(stream, (verify_had_rows_g256<r4dchain, Waves>), grid, block, 0,
                            (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data,
                            nkb, xp, qp, sp);
        return R4D_EMIT(stream, (verify_had_rows_g256<R4dUnchained, Waves>), grid, block, 0,
                        (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data,
                        nkb, xp, qp, sp);
    } else {
        if (ch)
            return R4D_EMIT(stream, (verify_had_rows<r4dchain, Waves>), grid, block, 0,
                            (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data,
                            nkb, xp, qp, sp);
        return R4D_EMIT(stream, (verify_had_rows<R4dUnchained, Waves>), grid, block, 0,
                        (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data,
                        nkb, xp, qp, sp);
    }
}

/* ========================================================= 2. dsp8_merge (PR #1456) */

__device__ __forceinline__ unsigned long long tk_key_f32(float v, unsigned id) {
    unsigned u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned)(0xFFFFFFFFu - id);
}

__device__ __forceinline__ float tk_val(unsigned long long k) {
    unsigned u = (unsigned)(k >> 32);
    u = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return __uint_as_float(u);
}

__device__ __forceinline__ int tk_idx(unsigned long long k) {
    return (int)(0xFFFFFFFFu - (unsigned)(k & 0xFFFFFFFFull));
}

template <int N>
__device__ __forceinline__ unsigned long long tk_xor_max(unsigned long long m) {
    const unsigned long long p = r4d_xor_lane_u64<N>(m);
    return p > m ? p : m;
}

template <int PT>
__device__ __forceinline__ void tk_insert(unsigned long long* t, unsigned long long k) {
    if (k > t[PT - 1]) {
        unsigned long long c = k;
#pragma unroll
        for (int q = 0; q < PT; ++q) {
            const unsigned long long hi = t[q] > c ? t[q] : c;
            c = t[q] > c ? c : t[q];
            t[q] = hi;
        }
    }
}

template <int PT>
__device__ __forceinline__ unsigned long long tk_round(unsigned long long* t) {
    unsigned long long m = t[0];
    m = tk_xor_max<16>(m);
    m = tk_xor_max<8>(m);
    m = tk_xor_max<4>(m);
    m = tk_xor_max<2>(m);
    m = tk_xor_max<1>(m);
    if (m && t[0] == m) {
#pragma unroll
        for (int q = 0; q < PT - 1; ++q) t[q] = t[q + 1];
        t[PT - 1] = 0ull;
    }
    return m;
}

/* Up to eight shards of eight candidates span at most two slots in each lane.
 * Keep the original wave rounds, including the simultaneous retirement
 * of identical winners held by multiple lanes on duplicate-id inputs. */
template <class CH>
__global__ __launch_bounds__(32)
void dsp8_merge(unsigned count, const float* __restrict__ G,
                float* __restrict__ OV, int* __restrict__ OI) {
    if constexpr (CH::on) r4d_chain_wait_vec();
    const unsigned lane = threadIdx.x;
    unsigned long long t[2] = { 0ull, 0ull };
    for (unsigned i = lane; i < count; i += 32u) {
        int id;
        __builtin_memcpy(&id, G + 2u * i, sizeof(int));
        if (id >= 0) tk_insert<2>(t, tk_key_f32(G[2u * i + 1u], (unsigned)id));
    }
    unsigned long long out = 0ull;
#pragma unroll
    for (unsigned i = 0; i < 8u; ++i) {
        const auto k = tk_round<2>(t);
        if (i == lane) out = k;
    }
    if (lane < 8u) {
        OI[lane] = out ? tk_idx(out) : -1;
        OV[lane] = out ? tk_val(out) : -INFINITY;
    }
    if constexpr (CH::on) r4d_chain_done();
}

/* ====================================================== 3. proposal_wave (PR #1456) */

/* Keep every ordered floating-point operation of the reference proposal.
 * Parallelize the eight independent exponentials and divisions around the
 * two fixed-order sums. Keep runtime-indexed arrays out of private scratch. */
struct DspProposal {
    RadMtpCoupleState state;
    int32_t ids[8], live_ids[8];
    float logits[8], live_logits[8];
    double weights[8], probability[8], denom;
    float top;
    int live;
};

__device__ __forceinline__ void dsp_prep(DspProposal& b, const RadMtpCoupleDraw& draw, int32_t card,
                                         int round, int64_t vocab) {
    auto& s = b.state;
    s.draw   = draw;
    s.pos    = 0;
    s.status = 0;
    s.round  = round;
    s.x      = b.ids[0];
    s.count  = 0;
    s.nkids  = 0;
    s.scheme = 0;
    s.blk    = 0;
    s.pad_   = 0;
    for (int j = 0; j < 8; ++j) {
        s.ids[j] = -1;
        s.q[j]   = 0.;
    }
    b.live = 0;
    if ((draw.mode & 0xffu) != 1u) return;
    s.status = -1;
    if (draw.card != card) return;
    int n = 0;
    float top = -INFINITY;
    for (int j = 0; j < 8; ++j) {
        const int id = b.ids[j];
        if (id < 0) continue;
        const float v = b.logits[j];
        if (id >= vocab || v != v || v == INFINITY) return;
        if (v == -INFINITY) continue;
        for (int k = 0; k < n; ++k)
            if (b.live_ids[k] == id) return;
        b.live_ids[n]    = id;
        b.live_logits[n++] = v;
        if (v > top) top = v;
    }
    b.live = n;
    b.top  = top;
}

__device__ __forceinline__ void dsp_normalize(DspProposal& b) {
    double sum = 0.;
    for (int j = 0; j < b.live; ++j) sum += b.weights[j];
    b.denom = sum;
}

__device__ __forceinline__ void dsp_choose(DspProposal& b) {
    auto& s = b.state;
    for (int j = 0; j < b.live; ++j) {
        const double q = b.probability[j];
        if (q > 0.) {
            s.ids[s.count] = b.live_ids[j];
            s.q[s.count++] = q;
        }
    }
    if (s.count > 0) {
        const double u =
            rad_spechub_uniform(s.draw.seed, s.draw.base, RAD_MTP_COUPLE_KEY_DRAFT + (uint64_t)s.round);
        s.x = s.ids[rad_mtp_couple_pick(s, u)];
        s.status = 1;
    }
}

template <class CH>
__global__ __launch_bounds__(64)
void proposal_wave(int32_t* idx, const float* val, const int32_t* card,
                   const uint32_t* draw, uint32_t* state, int64_t vocab,
                   int64_t st_round, int round, float q_temp,
                   int32_t* tokens, int32_t* prev) {
    if constexpr (CH::on) r4d_chain_wait();
    const unsigned t = threadIdx.x;
    __shared__ DspProposal b;
    if (t < 8u) {
        const float value = val[t];
        const auto mode = reinterpret_cast<const RadMtpCoupleDraw*>(draw)->mode;
        q_temp = rad_mtp_couple_eff_temp(mode, q_temp);
        b.ids[t]    = idx[t];
        b.logits[t] = q_temp == 1.f ? value : value / q_temp;
    }
    lds_barrier();
    if (t == 0u) dsp_prep(b, *reinterpret_cast<const RadMtpCoupleDraw*>(draw), *card, round, vocab);
    lds_barrier();
    if (t < (unsigned)b.live) b.weights[t] = ::exp((double)b.live_logits[t] - b.top);
    lds_barrier();
    if (t == 0u) dsp_normalize(b);
    lds_barrier();
    if (t < (unsigned)b.live) b.probability[t] = b.weights[t] / b.denom;
    lds_barrier();
    if (t == 0u) {
        dsp_choose(b);
        if (b.state.status == 1) idx[0] = b.state.x;
        if (tokens) *tokens = b.state.x;
        if (prev)   *prev   = b.state.x;
    }
    lds_barrier();
    for (unsigned j = t; j < (unsigned)RAD_MTP_COUPLE_STATE_WORDS; j += 64u)
        state[(round - 1) * st_round + j] = reinterpret_cast<const uint32_t*>(&b.state)[j];
    if constexpr (CH::on) r4d_chain_done();
}

}  /* namespace */

extern "C" int r4d_rad_nemo_verify_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R4D_NO(RAD_E_INVAL);
    const RadTensor* x  = r4d_opt(a, 0);
    const RadTensor* q  = r4d_opt(a, 1);
    const RadTensor* sc = r4d_opt(a, 2);
    if (!x || !q || !sc || !x->data || !q->data || !sc->data) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const long long grp = r4d_geti_or(a, "group", 128);
    if (grp != 128 && grp != 256) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, K = 0;
    if (r4d_rows_of(x, &M, &K) != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    const long long n_param = r4d_geti_or(a, "n", K);
    if (n_param != K || K < grp || (K % grp) != 0) return R4D_NO(RAD_E_SHAPE);
    M = std::min<long long>(M, r4d_geti_or(a, "M", M));
    if (M < 1 || M > 64) return R4D_NO(RAD_E_SHAPE);

    long long qM = 0, qK = 0, sM = 0, sK = 0;
    if (r4d_rows_of(q, &qM, &qK) != RAD_OK || r4d_rows_of(sc, &sM, &sK) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);
    const long long nkb = K / grp;
    if (qM < M || qK != K || sM < M || sK != nkb) return R4D_NO(RAD_E_SHAPE);

    long long xr = 0, qr = 0, sr = 0;
    const long long xp = r4d_rows_pitch(x, K, &xr);
    const long long qp = r4d_rows_pitch(q, K, &qr);
    const long long sp = r4d_rows_pitch(sc, nkb, &sr);
    if (xp < K || qp < K || sp < nkb || xp > 65536 || qp > 65536 || sp > 65536 ||
        xr < M || qr < M || sr < M)
        return R4D_NO(RAD_E_STRIDE);
    if ((xp & 3) || (qp & 3) || !r4d_aligned(x->data, 8) || !r4d_aligned(q->data, 4) ||
        !r4d_aligned(sc->data, 4))
        return R4D_NO(RAD_E_ALIGN);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    if (grp == 256) {
        if (M <= 8) return verify_had_send<1, true>(ch, x, q, sc, (uint32_t)M, (uint32_t)nkb,
                                                    (uint32_t)xp, (uint32_t)qp, (uint32_t)sp, stream);
        return verify_had_send<2, true>(ch, x, q, sc, (uint32_t)M, (uint32_t)nkb,
                                        (uint32_t)xp, (uint32_t)qp, (uint32_t)sp, stream);
    }
    if (M <= 8) return verify_had_send<1, false>(ch, x, q, sc, (uint32_t)M, (uint32_t)nkb,
                                                 (uint32_t)xp, (uint32_t)qp, (uint32_t)sp, stream);
    return verify_had_send<2, false>(ch, x, q, sc, (uint32_t)M, (uint32_t)nkb,
                                     (uint32_t)xp, (uint32_t)qp, (uint32_t)sp, stream);
}

extern "C" int r4d_rad_nemo_dsp8_merge(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R4D_NO(RAD_E_INVAL);
    const RadTensor* g   = r4d_opt(a, 0);
    const RadTensor* idx = r4d_opt(a, 1);
    const RadTensor* val = r4d_opt(a, 2);
    if (!g || !idx || !val || !g->data || !idx->data || !val->data) return R4D_NO(RAD_E_INVAL);
    if (g->dtype != RAD_F32 || idx->dtype != RAD_I32 || val->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const long long M = r4d_geti_or(a, "M", g->rank >= 1 ? (long long)g->shape[0] : 0);
    const long long R = r4d_geti_or(a, "R", 0);
    const long long W = r4d_geti_or(a, "world_size", 0);
    if (M != 1 || R != 8 || W < 1 || W > 8) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(g) || !r4d_contig(idx) || !r4d_contig(val)) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(g) < W * R * 2 || r4d_numel(idx) < R || r4d_numel(val) < R)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    if (ch)
        return R4D_EMIT(stream, (dsp8_merge<r4dchain>), dim3(1), dim3(32), 0,
                        (unsigned)(W * R), (const float*)g->data,
                        (float*)val->data, (int*)idx->data);
    return R4D_EMIT(stream, (dsp8_merge<R4dUnchained>), dim3(1), dim3(32), 0,
                    (unsigned)(W * R), (const float*)g->data,
                    (float*)val->data, (int*)idx->data);
}

extern "C" int r4d_rad_nemo_proposal_wave(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tidx  = r4d_opt(a, 0);
    const RadTensor* tval  = r4d_opt(a, 1);
    const RadTensor* tcard = r4d_opt(a, 2);
    const RadTensor* tdraw = r4d_opt(a, 3);
    const RadTensor* tst   = r4d_opt(a, 4);
    const RadTensor* ttok  = (a->n_t > 5) ? r4d_opt(a, 5) : nullptr;
    const RadTensor* tprev = (a->n_t > 6) ? r4d_opt(a, 6) : nullptr;
    if (!tidx || !tval || !tcard || !tdraw || !tst ||
        !tidx->data || !tval->data || !tcard->data || !tdraw->data || !tst->data)
        return R4D_NO(RAD_E_INVAL);
    if (tidx->dtype != RAD_I32 || tval->dtype != RAD_F32 || tcard->dtype != RAD_I32 ||
        tdraw->dtype != RAD_U32 || tst->dtype != RAD_U32 ||
        (ttok && ttok->data && ttok->dtype != RAD_I32) ||
        (tprev && tprev->data && tprev->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);

    const long long M          = r4d_geti_or(a, "M", (long long)tidx->shape[0]);
    const long long vocab      = r4d_geti_or(a, "n_vocab", 0);
    const long long round      = r4d_geti_or(a, "round", 0);
    const long long max_rounds = r4d_geti_or(a, "max_rounds", 0);
    const float q_temp         = (float)r4d_getf(a, "q_temp", 1.0);
    if (M != 1 || vocab < 1 || round < 1 || max_rounds < round ||
        max_rounds > RAD_MTP_COUPLE_MAX_ROUNDS || !(q_temp > 0.0f) || q_temp > 1e6f)
        return R4D_NO(RAD_E_SHAPE);
    if (tidx->rank != 2 || tidx->shape[0] < 1 || tidx->shape[1] != 8 || tidx->stride[1] != 1 ||
        tval->rank != 2 || tval->shape[0] < 1 || tval->shape[1] != 8 || tval->stride[1] != 1 ||
        tcard->rank < 1 || tcard->shape[0] < 1 ||
        tdraw->rank != 2 || tdraw->shape[0] < 1 ||
        tdraw->shape[1] != (int64_t)RAD_MTP_COUPLE_DRAW_WORDS || tdraw->stride[1] != 1 ||
        tst->rank != 3 || tst->shape[0] < max_rounds || tst->shape[1] < 1 ||
        tst->shape[2] != (int64_t)RAD_MTP_COUPLE_STATE_WORDS || tst->stride[2] != 1)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)tdraw->data & 7u) || ((uintptr_t)tst->data & 7u) || (tst->stride[0] & 1))
        return R4D_NO(RAD_E_ALIGN);

    int32_t* const tok_ptr  = (ttok && ttok->data)   ? (int32_t*)ttok->data  : nullptr;
    int32_t* const prev_ptr = (tprev && tprev->data) ? (int32_t*)tprev->data : nullptr;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    if (ch)
        return R4D_EMIT(stream, (proposal_wave<r4dchain>), dim3(1), dim3(64), 0,
                        (int32_t*)tidx->data, (const float*)tval->data,
                        (const int32_t*)tcard->data, (const uint32_t*)tdraw->data,
                        (uint32_t*)tst->data, (int64_t)vocab, (int64_t)tst->stride[0],
                        (int)round, q_temp, tok_ptr, prev_ptr);
    return R4D_EMIT(stream, (proposal_wave<R4dUnchained>), dim3(1), dim3(64), 0,
                    (int32_t*)tidx->data, (const float*)tval->data,
                    (const int32_t*)tcard->data, (const uint32_t*)tdraw->data,
                    (uint32_t*)tst->data, (int64_t)vocab, (int64_t)tst->stride[0],
                    (int)round, q_temp, tok_ptr, prev_ptr);
}
