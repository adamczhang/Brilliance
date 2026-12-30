// Per-(row, 128-column) symmetric E4M3 quantisation of a bf16 activation, and the int8 forms of
// the same quantiser (quant_act_i8g, had_quant_act_i8g). The scales are computed on the fly: a GEMM
// cannot compute one without a reduction across every M block.
//
// Output is plain row-major, unlike r4d_quant_act_i8 (which writes gemm_w4a8_nt_m64's register
// fragment order): the 8-bit GEMMs stage both operands through the same `stage8` copy and fragment
// read, and row-major lets the activation be the B operand of the narrow tile.
//
// The group is fixed at 128 (unlike R4D_GEMM_W4A8_GROUP); another group would make a GEMM's fold
// read the wrong scale. No LDS: the input is already row-major per token.
//
// Not obvious:
//   - The scale is `amax / 448` (E4M3's largest finite value), a dequant multiplier, so a GEMM's
//     fold only multiplies.
//   - A zero block gets scale 1 and quantises to zeros.
//   - The clamp is required: `amax * (1/scale)` can land an ulp above 448, and v_cvt_pk_fp8_f32
//     returns NaN for out-of-range input instead of saturating, so every block's maximum would
//     become NaN.
//
// Returns a negative code rather than throwing, for the reason given in r4d_gemm_i8a8.hip.

#include "r4d.h"
#include "r4d_emit.h"
#include "r4d_quant_args.h"
#include "r4d_fp8_wmma.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"
#include "r4d_chain.h"

namespace {

constexpr uint32_t kWave = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kThreadsSmall = 128;
constexpr uint32_t kWaves = kThreads / kWave;
constexpr uint32_t kGroup = 128;

typedef __attribute__((address_space(1))) const r4d_u32x4* qa_gu4;

struct QaFastDiv {
    uint32_t d, mul, sh;
};

inline QaFastDiv qa_make_div(uint32_t d) {
    if (d <= 1u) return QaFastDiv{ 1u, 0u, 0u };
    if ((d & (d - 1u)) == 0u) return QaFastDiv{ d, 0u, (uint32_t)__builtin_ctz(d) };
    const uint32_t l = (uint32_t)(32 - __builtin_clz(d - 1u));
    const uint32_t m = (uint32_t)((((1ULL << l) - (uint64_t)d) << 32) / (uint64_t)d) + 1u;
    return QaFastDiv{ d, m, l - 1u };
}

__device__ __forceinline__ void qa_divmod(uint64_t g0, uint64_t total_groups, QaFastDiv fd,
                                          uint32_t& row, uint32_t& kb) {
    if (fd.mul == 0u) {
        row = (uint32_t)(g0 >> fd.sh);
        kb = (uint32_t)(g0 & (uint64_t)(fd.d - 1u));
    } else if (total_groups <= 0xffffffffULL) {
        const uint32_t x = (uint32_t)g0;
        const uint32_t t = __umulhi(x, fd.mul);
        const uint32_t q = (t + ((x - t) >> 1)) >> fd.sh;
        row = q;
        kb = x - q * fd.d;
    } else {
        row = (uint32_t)(g0 / (uint64_t)fd.d);
        kb = (uint32_t)(g0 - (uint64_t)row * (uint64_t)fd.d);
    }
}

// One block per row; a wave owns one 128-column group, a lane four consecutive columns (one dword
// store, 128 contiguous bytes per wave, two v_cvt_pk_fp8_f32), and a block's waves run the groups
// of its row kWaves at a time.
//
// A launch whose wavefront count lands on a multiple of the card's 2048 wavefronts is about five
// times slower per byte (r4d_common.h), and a launch of M blocks has 8*M of them: at M 256 and its
// multiples the whole grid is in that window. The launcher pads the row count with
// r4d_cliff_rows, and the kernel returns at once in a row that is not there - still reaching
// r4d_chain_done, which is what the chained form's target counts (r4d_chain.h). Measured on
// gfx1201 (kbench, 5 rounds): K 3072 M 256 21.2 -> 6.4 us, M 512 25.4 -> 9.0, K 1536 M 256
// 21.2 -> 3.8.
//
// Spreading a row's groups over several blocks (one group a wave, three blocks for the 24 groups of
// a K 3072 row) was measured and not taken: it is faster under kbench alone (a K 16384 row at M 1
// 7.7 -> 2.4 us) but costs 0.3 us a launch in the served chain, where 213 of them run a decode
// pass against a 2.7-3.3 us launch, and the class went 635 -> 700 us (K-22).
//
// ROT applies r4d_fwht_wave<128> in registers between the load and the absmax; the mapping (four
// values per lane) is the one it expects, so no LDS or barrier is needed, and the absmax sees the
// rotated values. The sqrt(128) factor of the unnormalised transform is not removed here:
// <Hw, Ha> = 128 <w, a>, and r4d_layout.cpp folds that into the stored weight scale at convert.
//
// I8 is the same quantiser at int8 codes (quant_act_i8g, had_quant_act_i8g): scale amax/127,
// round-to-nearest-even into -127..127, same row-major layout and per-(row, 128) scales.
//
// CHAIN brackets the body with the chained launch's wait and add (r4d_chain.h); a block of a row
// the launch padded in does nothing but reach r4d_chain_done. quant_act_fp8_kernel and
// r4dchain_quant_act_fp8 below are the plain and chained forms.
//
// SUB is the 128-column blocks one scale covers: 1, or 2 for IQ8R's 256-wide group (int8 only),
// where a wave owns both blocks of a group, rotates each on its own (the rotation stays 128 wide)
// and takes the amax over the pair. `nkb` counts scale groups.
__device__ __forceinline__ float ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f; /* FLT_MIN -> normal exponent >= 1 */
    const uint32_t bits = __float_as_uint(raw);
    uint32_t e = (bits + 0x7fffffu) & 0x7f800000u;
    if (e > 0x7f000000u) e = 0x7f000000u; /* max finite E8M0 exponent 254 (2^127) */
    return __uint_as_float(e);
}

__device__ __forceinline__ float ue8m0_inv(float sc) {
    const uint32_t sb = __float_as_uint(sc);
    return __uint_as_float(sb == 0x7f000000u ? 0x00400000u : (0x7f000000u - sb));
}

template <bool ROT, bool I8 = false, bool CHAIN = false, uint32_t SUB = 1, bool UE8M0 = false>
__device__ __forceinline__ void quant_act_fp8_body(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t M, uint32_t K, uint32_t nkb, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld) {
    static_assert(SUB == 1 || (SUB == 2 && I8), "a 256 group is the int8 quantiser's");
    if (CHAIN) r4d_chain_wait_vec();
    const uint32_t row = blockIdx.x;
    if (row < M) {
        const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
        const size_t xrow = (size_t)row * x_ld;
        const size_t qrow = (size_t)row * q_ld;
        const bool x_vec_al = (((uintptr_t)(x + xrow) & 7u) == 0u);

        for (uint32_t kb = wave; kb < nkb; kb += kWaves) {
            float v[SUB][4];
            float m = 0.0f;
#pragma unroll
            for (uint32_t h = 0; h < SUB; ++h) {
                const uint32_t c0 = (kb * SUB + h) * kGroup + lane * 4u;
                if (x_vec_al && c0 + 4u <= K) {
                    const uint2 xv = *reinterpret_cast<const uint2*>(x + xrow + c0);
                    v[h][0] = bf16w_lo(xv.x);
                    v[h][1] = bf16w_hi(xv.x);
                    v[h][2] = bf16w_lo(xv.y);
                    v[h][3] = bf16w_hi(xv.y);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t c = c0 + (uint32_t)j;
                        v[h][j] = c < K ? __uint_as_float((uint32_t)x[xrow + c] << 16) : 0.0f;
                    }
                }
                // The rotated launcher requires K % 128 == 0: a partial block would rotate real values
                // with padding zeros, and the weight has no matching block.
                if constexpr (ROT) r4d_fwht_wave<(int)kGroup>(v[h], (int)lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[h][j]));
            }
            m = r4d_wave_max(m);
            constexpr float kTop = I8 ? 127.0f : 448.0f;
            float sc = m > 0.0f
                ? (UE8M0 ? ue8m0_ceil(m * (1.0f / kTop)) : m * (1.0f / kTop))
                : 1.0f;
            float inv = 0.0f;
            if (!(sc > 0.0f) || !isfinite(sc)) {
                sc = 1.0f;
                inv = 0.0f;
            } else {
                inv = UE8M0 ? ue8m0_inv(sc) : (1.0f / sc);
            }
            if (lane == 0) s[(size_t)row * s_ld + kb] = sc;
#pragma unroll
            for (uint32_t h = 0; h < SUB; ++h) {
                const uint32_t c0 = (kb * SUB + h) * kGroup + lane * 4u;
                int pk = 0;
                if constexpr (I8) {
                    uint32_t b = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int c = (int)rintf(fminf(fmaxf(v[h][j] * inv, -127.0f), 127.0f));
                        b |= ((uint32_t)c & 0xFFu) << (8 * j);
                    }
                    pk = (int)b;
                } else {
                    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[h][0] * inv, -448.0f), 448.0f),
                                                         fminf(fmaxf(v[h][1] * inv, -448.0f), 448.0f),
                                                         pk, false);
                    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[h][2] * inv, -448.0f), 448.0f),
                                                         fminf(fmaxf(v[h][3] * inv, -448.0f), 448.0f),
                                                         pk, true);
                }
                // A ragged last group is written zero-padded; the GEMM's bounds guard keeps the
                // padding out of the accumulators. The caller must own K rounded up to 4 bytes of `q`.
                if (c0 < K) *(uint32_t*)(q + qrow + c0) = (uint32_t)pk;
            }
        }
    }
    if (CHAIN) r4d_chain_done();
}

// Per-32 E4M3 quantiser (fallback for ragged K % 32 != 0 or 4-byte aligned pitches): four 8-lane
// sub-groups per wave so every active wave keeps all 32 lanes converging on sub-group DPP reductions.
template <bool UE8M0, bool CHAIN>
__device__ __forceinline__ void quant_act_fp8_g32_body(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t M, uint32_t K, uint32_t nkb, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld) {
    if (CHAIN) r4d_chain_wait_vec();
    const uint32_t row = blockIdx.x;
    if (row < M) {
        const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
        const uint32_t sub = lane >> 3, slane = lane & 7u;
        const size_t xrow = (size_t)row * x_ld;
        const size_t qrow = (size_t)row * q_ld;
        const bool x_vec_al = (((uintptr_t)(x + xrow) & 7u) == 0u);

        for (uint32_t wbase = wave * 4u; wbase < nkb; wbase += kWaves * 4u) {
            const uint32_t kb = wbase + sub;
            const uint32_t c0 = kb * 32u + slane * 4u;
            float v[4];
            if (x_vec_al && c0 + 4u <= K) {
                const uint2 xv = *reinterpret_cast<const uint2*>(x + xrow + c0);
                v[0] = bf16w_lo(xv.x);
                v[1] = bf16w_hi(xv.x);
                v[2] = bf16w_lo(xv.y);
                v[3] = bf16w_hi(xv.y);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t c = c0 + (uint32_t)j;
                    v[j] = c < K ? __uint_as_float((uint32_t)x[xrow + c] << 16) : 0.0f;
                }
            }
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = fmaxf(m, r4d_xor_lane<4>(m));
            m = fmaxf(m, r4d_xor_lane<2>(m));
            m = fmaxf(m, r4d_xor_lane<1>(m));
            const float sc = m > 0.0f
                ? (UE8M0 ? ue8m0_ceil(m * (1.0f / 448.0f)) : m * (1.0f / 448.0f))
                : 1.0f;
            if (slane == 0 && kb < nkb) s[(size_t)row * s_ld + kb] = sc;
            const float inv = UE8M0 ? ue8m0_inv(sc) : (1.0f / sc);
            int pk = 0;
            pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f),
                                                 fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk, false);
            pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f),
                                                 fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk, true);
            if (c0 < K) *(uint32_t*)(q + qrow + c0) = (uint32_t)pk;
        }
    }
    if (CHAIN) r4d_chain_done();
}

// Fast per-32 E4M3 quantiser (K % 32 == 0, 16-byte aligned bf16 loads, 8-byte FP8 stores):
// four lanes per 32-column group, eight groups per wave32, flat grid over (row, group_32) so
// narrow K (e.g. latent 768 = 24 groups = 3 waves) wastes zero waves and reduces amax in two
// DPP XOR steps.
template <bool UE8M0, bool CHAIN, uint32_t THR>
__device__ __forceinline__ void quant_act_fp8_g32_v8_body(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t M, QaFastDiv nkb_div, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld) {
    if (CHAIN) r4d_chain_wait_vec();
    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t sub = lane >> 2;
    const uint32_t slane = lane & 3u;
    constexpr uint32_t kGpb = (THR / kWave) * 8u;
    const uint64_t total_groups = (uint64_t)M * (uint64_t)nkb_div.d;

    for (uint64_t g0 = (uint64_t)blockIdx.x * kGpb + (uint64_t)(wave * 8u + sub);
         g0 < total_groups; g0 += (uint64_t)gridDim.x * kGpb) {
        uint32_t row, kb;
        qa_divmod(g0, total_groups, nkb_div, row, kb);
        const uint32_t c0 = kb * 32u + slane * 8u;
        const r4d_u32x4 xv = *(qa_gu4)(const void*)(x + (size_t)row * x_ld + c0);
        float v[8];
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            v[2 * q4] = bf16w_lo(xv[q4]);
            v[2 * q4 + 1] = bf16w_hi(xv[q4]);
        }
        const float m0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        const float m1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
        float m = fmaxf(m0, m1);
        m = fmaxf(m, r4d_xor_lane<2>(m));
        m = fmaxf(m, r4d_xor_lane<1>(m));
        const float sc = m > 0.0f
            ? (UE8M0 ? ue8m0_ceil(m * (1.0f / 448.0f)) : m * (1.0f / 448.0f))
            : 1.0f;
        if (slane == 0u) s[(size_t)row * s_ld + kb] = sc;
        const float inv = UE8M0 ? ue8m0_inv(sc) : (1.0f / sc);
        int pk0 = 0, pk1 = 0;
        pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f),
                                              fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk0, false);
        pk0 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f),
                                              fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk0, true);
        pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[4] * inv, -448.0f), 448.0f),
                                              fminf(fmaxf(v[5] * inv, -448.0f), 448.0f), pk1, false);
        pk1 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[6] * inv, -448.0f), 448.0f),
                                              fminf(fmaxf(v[7] * inv, -448.0f), 448.0f), pk1, true);
        *reinterpret_cast<uint2*>(q + (size_t)row * q_ld + c0) =
            make_uint2((uint32_t)pk0, (uint32_t)pk1);
    }
    if (CHAIN) r4d_chain_done();
}

#define R4D_QAF_PARAMS const uint16_t* __restrict__ x, uint8_t* __restrict__ q,                  \
    float* __restrict__ s, uint32_t M, uint32_t K, uint32_t nkb, uint32_t x_ld, uint32_t q_ld,   \
    uint32_t s_ld
#define R4D_QAF32_V8_PARAMS const uint16_t* __restrict__ x, uint8_t* __restrict__ q,             \
    float* __restrict__ s, uint32_t M, QaFastDiv nkb_div, uint32_t x_ld, uint32_t q_ld,          \
    uint32_t s_ld

// Hy4.1 W4A8. A block owns a full latent row or one sorted (token, expert) product.
// Reduce across waves before emitting any codes, then broadcast the one dequant multiplier
// into every scale slot the grouped GEMM reads. No rotation or power-of-two rounding.
__global__ __launch_bounds__(kThreads) void quant_act_fp8_token_kernel(R4D_QAF_PARAMS) {
    const uint32_t r = blockIdx.x, t = threadIdx.x, lane = t % kWave;
    if (r >= M) return;
    const uint16_t* xr = x + (size_t)r * x_ld;
    __shared__ float maxima[kWaves];
    float m = 0.0f;
    for (uint32_t i = t; i < K; i += kThreads)
        m = fmaxf(m, fabsf(__uint_as_float((uint32_t)xr[i] << 16)));
    m = r4d_wave_max(m);
    if (!lane) maxima[t / kWave] = m;
    __syncthreads();
    m = r4d_wave_max(lane < kWaves ? maxima[lane] : 0.0f);
    const float scale = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
    for (uint32_t i = t; i < nkb; i += kThreads) s[(size_t)r * s_ld + i] = scale;
    const float inv = 1.0f / scale;
    for (uint32_t i = t * 4; i < K; i += kThreads * 4) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __uint_as_float((uint32_t)xr[i + j] << 16);
        *(uint32_t*)(q + (size_t)r * q_ld + i) = q8_pack4<false>(v[0], v[1], v[2], v[3], inv);
    }
}

template <bool ROT, bool I8 = false, uint32_t SUB = 1, bool UE8M0 = false>
__global__ __launch_bounds__(kThreads) void quant_act_fp8_kernel(R4D_QAF_PARAMS) {
    quant_act_fp8_body<ROT, I8, false, SUB, UE8M0>(x, q, s, M, K, nkb, x_ld, q_ld, s_ld);
}
template <bool ROT, bool I8 = false, uint32_t SUB = 1, bool UE8M0 = false>
__global__ __launch_bounds__(kThreads) void r4dchain_quant_act_fp8(R4D_QAF_PARAMS) {
    quant_act_fp8_body<ROT, I8, true, SUB, UE8M0>(x, q, s, M, K, nkb, x_ld, q_ld, s_ld);
}
template <bool UE8M0>
__global__ __launch_bounds__(kThreads) void quant_act_fp8_g32_kernel(R4D_QAF_PARAMS) {
    quant_act_fp8_g32_body<UE8M0, false>(x, q, s, M, K, nkb, x_ld, q_ld, s_ld);
}
template <bool UE8M0>
__global__ __launch_bounds__(kThreads) void r4dchain_quant_act_fp8_g32(R4D_QAF_PARAMS) {
    quant_act_fp8_g32_body<UE8M0, true>(x, q, s, M, K, nkb, x_ld, q_ld, s_ld);
}
template <bool UE8M0, uint32_t THR>
__global__ __launch_bounds__(THR) void quant_act_fp8_g32_v8_kernel(R4D_QAF32_V8_PARAMS) {
    quant_act_fp8_g32_v8_body<UE8M0, false, THR>(x, q, s, M, nkb_div, x_ld, q_ld, s_ld);
}
template <bool UE8M0, uint32_t THR>
__global__ __launch_bounds__(THR) void r4dchain_quant_act_fp8_g32_v8(R4D_QAF32_V8_PARAMS) {
    quant_act_fp8_g32_v8_body<UE8M0, true, THR>(x, q, s, M, nkb_div, x_ld, q_ld, s_ld);
}
#undef R4D_QAF32_V8_PARAMS
#undef R4D_QAF_PARAMS

// Hadamard-128 INT8: one 32-lane wave per independent block. Whole groups only.
// No cross-wave reduction and no changed normalization or integer rounding.
template <class Chain, int Waves>
__global__ __launch_bounds__(32 * Waves) void verify_had_rows(const uint16_t* __restrict__ x,
                                                              uint8_t* __restrict__ q,
                                                              float* __restrict__ s, uint32_t nkb,
                                                              uint32_t x_ld, uint32_t q_ld,
                                                              uint32_t s_ld) {
    if (Chain::on) r4d_chain_wait_vec();
    const uint32_t row = blockIdx.x, lane = threadIdx.x & 31u;
    const uint32_t kb = blockIdx.y * Waves + (threadIdx.x >> 5u);
    if (kb < nkb) {
        const uint32_t c0 = kb * 128u + lane * 4u;
        const uint2 p = *(const uint2*)(x + row * x_ld + c0);
        float v[4] = {__uint_as_float(p.x << 16), __uint_as_float(p.x & 0xffff0000u),
                      __uint_as_float(p.y << 16), __uint_as_float(p.y & 0xffff0000u)};
        r4d_fwht_wave<128>(v, int(lane));
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; j++)
            m = fmaxf(m, fabsf(v[j]));
        m = r4d_wave_max(m);
        float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        if (lane == 0) s[row * s_ld + kb] = sc;
        float inv = 1.0f / sc;
        uint32_t out = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int code = (int)rintf(fminf(fmaxf(v[j] * inv, -127.0f), 127.0f));
            out |= (uint32_t(code) & 0xffu) << (8 * j);
        }
        *(uint32_t*)(q + row * q_ld + c0) = out;
    }
    if (Chain::on) r4d_chain_done();
}
template <class Chain, int Waves>
int verify_had_emit(const RadTensor* x, const RadTensor* q, const RadTensor* sc, uint32_t nkb,
                    uint32_t xp, uint32_t qp, uint32_t sp, RadStream stream) {
    return R4D_EMIT(stream, (verify_had_rows<Chain, Waves>),
                    dim3(uint32_t(q->shape[0]), (nkb + Waves - 1u) / Waves), dim3(32u * Waves), 0,
                    (const uint16_t*)x->data, (uint8_t*)q->data, (float*)sc->data, nkb, xp, qp, sp);
}
template <int Waves>
int verify_had_send(bool ch, const RadTensor* x, const RadTensor* q, const RadTensor* sc, uint32_t nkb,
                    uint32_t xp, uint32_t qp, uint32_t sp, RadStream stream) {
    if (ch) return verify_had_emit<r4dchain, Waves>(x, q, sc, nkb, xp, qp, sp, stream);
    return verify_had_emit<R4dUnchained, Waves>(x, q, sc, nkb, xp, qp, sp, stream);
}

}  // namespace

extern "C" int r4d_quant_act_fp8_group(void) { return (int)kGroup; }

//   a  [M][K]                bf16, `x_ld` elements a row (0 = K)
//   q  [M][K]                E4M3, `q_ld` bytes a row (0 = K), rounded up to 4
//   s  [M][ceil(K/grp)]      f32,  `s_ld` elements a row (0 = ceil(K/grp))
//
// `rot` runs the 128-wide Hadamard first and additionally requires K % 128 == 0 (see the kernel).
// `wide` (int8 only): one scale per 256 columns (IQ8R), K a multiple of 256, `s` [M][K/256].
// `g32` (E4M3 only): group size 32 (ERNIE-5.5 mxfp8); `ue8m0`: power-of-two ceil scaling.
static int quant_act_fp8_launch(long long a, long long q, long long s, int M, int K,
                                int x_ld, int q_ld, int s_ld, RadStream stream, bool rot,
                                bool i8 = false, bool chain = false, bool wide = false,
                                bool g32 = false, bool ue8m0 = false) {
    int emit_rc = RAD_OK;
    if (!a || !q || !s) return -1;
    if (M <= 0 || K <= 0) return -2;
    if (K % 4) return -3;              // a lane owns four columns; see the kernel
    if (rot && (K % (int)kGroup)) return -5;
    if (wide && (!i8 || K % (2 * (int)kGroup))) return -5;
    if (g32 && (rot || i8 || wide)) return -5;
    if (!x_ld) x_ld = K;
    if (!q_ld) q_ld = K;
    const int grp = g32 ? 32 : (wide ? 2 * (int)kGroup : (int)kGroup);
    const int nkb = (K + grp - 1) / grp;
    if (!s_ld) s_ld = nkb;
    /* The chained form at decode heights (and PLE batches up to 512 rows). */
    const bool ch = chain && M <= 512;
    const uint32_t gx_row = r4d_cliff_rows((uint32_t)M, 1u, kWaves);
#define R4D_QA(ROT_, I8_, SUB_, UE_)                                                               \
    (ch ? R4D_EMIT(stream, (r4dchain_quant_act_fp8<ROT_, I8_, SUB_, UE_>), dim3(gx_row),           \
                   dim3(kThreads), 0, (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)M,     \
                   (uint32_t)K, (uint32_t)nkb, (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld)     \
        : R4D_EMIT(stream, (quant_act_fp8_kernel<ROT_, I8_, SUB_, UE_>), dim3(gx_row),             \
                   dim3(kThreads), 0, (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)M,     \
                   (uint32_t)K, (uint32_t)nkb, (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld))
#define R4D_QA32(UE_)                                                                              \
    (ch ? R4D_EMIT(stream, (r4dchain_quant_act_fp8_g32<UE_>), dim3(gx_row),                        \
                   dim3(kThreads), 0, (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)M,     \
                   (uint32_t)K, (uint32_t)nkb, (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld)     \
        : R4D_EMIT(stream, (quant_act_fp8_g32_kernel<UE_>), dim3(gx_row),                          \
                   dim3(kThreads), 0, (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)M,     \
                   (uint32_t)K, (uint32_t)nkb, (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld))
#define R4D_QA32_V8(UE_, THR_, GX_)                                                                \
    (ch ? R4D_EMIT(stream, (r4dchain_quant_act_fp8_g32_v8<UE_, THR_>), dim3(GX_), dim3(THR_), 0,   \
                   (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)M, nkb_div,               \
                   (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld)                                 \
        : R4D_EMIT(stream, (quant_act_fp8_g32_v8_kernel<UE_, THR_>), dim3(GX_), dim3(THR_), 0,     \
                   (const uint16_t*)a, (uint8_t*)q, (float*)s, (uint32_t)M, nkb_div,               \
                   (uint32_t)x_ld, (uint32_t)q_ld, (uint32_t)s_ld))
    if (g32) {
        const bool v8 = (K & 31) == 0 && (x_ld & 7) == 0 && (((uintptr_t)a & 15u) == 0u) &&
                        (q_ld & 7) == 0 && (((uintptr_t)q & 7u) == 0u);
        if (v8) {
            const QaFastDiv nkb_div = qa_make_div((uint32_t)nkb);
            const uint64_t total_groups = (uint64_t)M * (uint64_t)nkb;
            if (total_groups <= 2048ULL) {
                constexpr uint32_t kGpbS = (kThreadsSmall / kWave) * 8u;
                const uint32_t blks = (uint32_t)((total_groups + kGpbS - 1u) / kGpbS);
                const uint32_t gx = r4d_cliff_rows(blks < 1u ? 1u : blks, 1u, kThreadsSmall / kWave);
                emit_rc = ue8m0 ? R4D_QA32_V8(true, kThreadsSmall, gx)
                                : R4D_QA32_V8(false, kThreadsSmall, gx);
            } else {
                constexpr uint32_t kGpbL = (kThreads / kWave) * 8u;
                const uint64_t blks64 = (total_groups + kGpbL - 1u) / kGpbL;
                const uint32_t blks = (uint32_t)(blks64 > 32768ULL ? 32768ULL : blks64);
                const uint32_t gx = r4d_cliff_rows(blks < 1u ? 1u : blks, 1u, kWaves);
                emit_rc = ue8m0 ? R4D_QA32_V8(true, kThreads, gx)
                                : R4D_QA32_V8(false, kThreads, gx);
            }
        } else {
            emit_rc = ue8m0 ? R4D_QA32(true) : R4D_QA32(false);
        }
    } else if (wide) {
        if (ue8m0) return -5;
        emit_rc = rot ? R4D_QA(true, true, 2u, false) : R4D_QA(false, true, 2u, false);
    } else if (i8) {
        if (ue8m0) return -5;
        emit_rc = rot ? R4D_QA(true, true, 1u, false) : R4D_QA(false, true, 1u, false);
    } else if (rot) {
        if (ue8m0) return -5;
        emit_rc = R4D_QA(true, false, 1u, false);
    } else {
        emit_rc = ue8m0 ? R4D_QA(false, false, 1u, true) : R4D_QA(false, false, 1u, false);
    }
#undef R4D_QA32_V8
#undef R4D_QA32
#undef R4D_QA
    if (emit_rc != RAD_OK) return -4;
    return (hipGetLastError() != hipSuccess) ? -4 : 0;
}

extern "C" int r4d_quant_act_fp8(long long a, long long q, long long s, int M, int K,
                                 int x_ld, int q_ld, int s_ld, long long stream) {
    return quant_act_fp8_launch(a, q, s, M, K, x_ld, q_ld, s_ld,
                                (RadStream)(uintptr_t)stream, false);
}

// ============================================================== the plugin ABI entry points
//
// The shared operand reader is r4d_quant_args.h; see libr4d/r4d_args.h.
/* ================================================================== the fp8 activation quantiser */

static int rad_quant_act_fp8(const RadArgs* a, RadStream stream, bool rot, bool i8 = false) {
    const RadTensor* x  = r4d_opt(a, QF_X);
    const RadTensor* q  = r4d_opt(a, QF_Q);
    const RadTensor* sc = r4d_opt(a, QF_S);
    if (!x || !q || !sc) return R4D_NO(RAD_E_INVAL);
    /* Rows are dim 0 and everything after is the row, as r4d_row_pitch reads it. A GDN block's
     * out-projection input is [tokens, heads, width] (the scan kernels require that rank) and its
     * K is heads*width; one row per head would put scales on a grid the GEMM does not read.
     * `q` and `sc` are written for the GEMM and stay rank 2. */
    if (x->rank < 2 || q->rank != 2 || sc->rank != 2) return R4D_NO(RAD_E_SHAPE);
    const long long M = x->shape[0], K = r4d_numel(x) / (x->shape[0] > 0 ? x->shape[0] : 1);
    /* The group is fixed by the weight's scale grid: 128, 32 (E4M3 mxfp8), or 256 (IQ8R int8).
     * Any other declared group is refused. */
    const long long g0 = r4d_quant_act_fp8_group();
    const long long grp = r4d_geti_or(a, "group", g0);
    const bool wide = i8 && grp == R4D_I8_GROUP_WIDE;
    const bool g32 = !rot && !i8 && grp == 32;
    if (grp != g0 && !wide && !g32) return R4D_NO(RAD_E_SHAPE);
    const long long nkb = (K + grp - 1) / grp;
    if (q->shape[0] != M || q->shape[1] != K) return R4D_NO(RAD_E_SHAPE);
    if (sc->shape[0] != M || sc->shape[1] != nkb) return R4D_NO(RAD_E_SHAPE);
    const long long xp = r4d_row_pitch(x), qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    if (xp < 0 || qp < 0 || sp < 0) return R4D_NO(RAD_E_STRIDE);
    const bool ue8m0 = !i8 && r4d_geti_or(a, "ue8m0", 0) != 0;
    if (rot && i8 && !wide && !g32 && grp == 128 &&
        ((M >= 3 && M <= 6 && (K == 1280 || K == 2048 || K == 4096 || K == 5120 || K == 8192)) ||
         (M == 36 && K == 2304)) &&
        xp >= K && xp <= 65536 && !(xp % 4) && qp >= K && qp <= 65536 && !(qp % 4) && sp >= nkb &&
        sp <= 65536 && x->data && q->data && sc->data && r4d_aligned(x->data, 8) &&
        r4d_aligned(q->data, 4) && r4d_aligned(sc->data, 4)) {
        const bool ch = r4d_geti_or(a, "chain", 0) != 0;
        const int route = (M == 36 && K == 2304)                                                 ? 3
                          : (M == 6 && K == 4096)                                                ? 1
                          : ((M == 5 || M == 6) && K == 8192) || (K == 5120 && M >= 3 && M <= 6) ? 2
                                                                                                 : 0;
        if (route == 1) return verify_had_send<8>(ch, x, q, sc, nkb, xp, qp, sp, stream);
        if (route == 2) return verify_had_send<4>(ch, x, q, sc, nkb, xp, qp, sp, stream);
        if (route == 3) return verify_had_send<2>(ch, x, q, sc, nkb, xp, qp, sp, stream);
    }
    const int e = quant_act_fp8_launch(r4d_addr(x), r4d_addr(q), r4d_addr(sc), (int)M, (int)K,
                                       (int)xp, (int)qp, (int)sp, stream, rot, i8,
                                       r4d_geti_or(a, "chain", 0) != 0, wide, g32, ue8m0);
    return e == 0 ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r4d_rad_quant_act_fp8(const RadArgs* a, RadStream stream) {
    return rad_quant_act_fp8(a, stream, false);
}

extern "C" int r4d_rad_quant_act_fp8_token(const RadArgs* a, RadStream stream) {
    const RadTensor *x = r4d_opt(a, QF_X), *q = r4d_opt(a, QF_Q), *s = r4d_opt(a, QF_S);
    if (!x || !q || !s) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || s->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    const long long M = r4d_dim(x, 0), K = r4d_dim(x, 1);
    if (x->rank != 2 || M <= 0 || M > 0x7fffffffLL || K <= 0 || K > 0x7fffffffLL ||
        K % kGroup || r4d_geti_or(a, "group", 0) != kGroup || r4d_geti_or(a, "n", 0) != K ||
        q->rank != 2 || q->shape[0] != M || q->shape[1] != K ||
        s->rank != 2 || s->shape[0] != M || s->shape[1] != K / kGroup)
        return R4D_NO(RAD_E_SHAPE);
    const long long xp = r4d_row_pitch(x), qp = r4d_row_pitch(q), sp = r4d_row_pitch(s);
    if (xp < K || qp < K || sp < K / kGroup || xp > UINT32_MAX || qp > UINT32_MAX ||
        sp > UINT32_MAX || qp % 4) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(x->data, 2) || !r4d_aligned(q->data, 4) || !r4d_aligned(s->data, 4))
        return R4D_NO(RAD_E_ALIGN);
    return R4D_EMIT(stream, quant_act_fp8_token_kernel, dim3(r4d_cliff_rows((uint32_t)M, 1u, kWaves)),
                    dim3(kThreads), 0, (const uint16_t*)x->data, (uint8_t*)q->data, (float*)s->data,
                    M, K, K / kGroup, xp, qp, sp);
}

/* The int8 pair, for the int8 trunk GEMMs (gemm_i8a8_*). Separate ops for the same reason as the
 * rotated form: different numbers in a buffer of the same shape. */
extern "C" int r4d_rad_quant_act_i8g(const RadArgs* a, RadStream stream) {
    return rad_quant_act_fp8(a, stream, false, true);
}

extern "C" int r4d_rad_had_quant_act_i8g(const RadArgs* a, RadStream stream) {
    return rad_quant_act_fp8(a, stream, true, true);
}

/* The rotated E4M3 pair: the activation of the rotated codebook experts (w4nl64a8h, w5nl64a8h,
 * w6nl64a8h, ...) where no fused producer writes it, e.g. behind a clamped SwiGLU or a latent
 * projection. */
extern "C" int r4d_rad_had_quant_act_fp8(const RadArgs* a, RadStream stream) {
    return rad_quant_act_fp8(a, stream, true);
}

// ============================================================== quant_cols_fp8
// E4M3 codes with one scale per column over every row: an attention's V for its fp8 P.V. The
// formula is quant_act_fp8's (scale amax / 448, 1 for an all-zero column, codes of x / scale
// clamped to +-448) with the group running down a column. A column's scale needs every row, so
// two passes over the rows, split into kColChunks chunks:
//   1. column amax partials, a workgroup a block of columns and a chunk of rows, the bf16
//      magnitudes compared as integers (their order is the values');
//   2. a workgroup the same block and chunk: the scales from the chunks' partials, then the codes,
//      the chunk's rows walked from its end, which the first pass read last and the last-level
//      cache still holds.
// A thread owns eight columns: one 16-byte load and one 8-byte store a row.
namespace {

constexpr int kColChunks  = 32;
constexpr int kColThreads = 128;

typedef unsigned short r4d_u16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ r4d_u16x2 col_mag(uint32_t w) {
    return __builtin_bit_cast(r4d_u16x2, w & 0x7fff7fffu);
}

__global__ __launch_bounds__(kColThreads) void quant_cols_amax_kernel(
    const uint16_t* __restrict__ x, int M, int n, int x_ld, float* __restrict__ part) {
    const int c8 = blockIdx.x * kColThreads + threadIdx.x;
    if (c8 * 8 >= n) return;
    const int r0 = (int)((long long)M * blockIdx.y / kColChunks);
    const int r1 = (int)((long long)M * (blockIdx.y + 1) / kColChunks);
    const uint16_t* p = x + (long long)c8 * 8;
    r4d_u16x2 m[4] = { { 0, 0 }, { 0, 0 }, { 0, 0 }, { 0, 0 } };
    int r = r0;
    for (; r + 8 <= r1; r += 8) {
        uint4 u[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) u[k] = *(const uint4*)(p + (long long)(r + k) * x_ld);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            m[0] = __builtin_elementwise_max(m[0], col_mag(u[k].x));
            m[1] = __builtin_elementwise_max(m[1], col_mag(u[k].y));
            m[2] = __builtin_elementwise_max(m[2], col_mag(u[k].z));
            m[3] = __builtin_elementwise_max(m[3], col_mag(u[k].w));
        }
    }
    for (; r < r1; ++r) {
        const uint4 u = *(const uint4*)(p + (long long)r * x_ld);
        m[0] = __builtin_elementwise_max(m[0], col_mag(u.x));
        m[1] = __builtin_elementwise_max(m[1], col_mag(u.y));
        m[2] = __builtin_elementwise_max(m[2], col_mag(u.z));
        m[3] = __builtin_elementwise_max(m[3], col_mag(u.w));
    }
    float* d = part + (long long)blockIdx.y * n + c8 * 8;
    *(float4*)d = make_float4(bf16_to_f32(m[0].x), bf16_to_f32(m[0].y), bf16_to_f32(m[1].x),
                              bf16_to_f32(m[1].y));
    *(float4*)(d + 4) = make_float4(bf16_to_f32(m[2].x), bf16_to_f32(m[2].y),
                                    bf16_to_f32(m[3].x), bf16_to_f32(m[3].y));
}

template <bool HI>
__device__ __forceinline__ int col_code2(float a, float b, float ia, float ib, int old) {
    return __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a * ia, -448.0f), 448.0f),
                                           fminf(fmaxf(b * ib, -448.0f), 448.0f), old, HI);
}

__global__ __launch_bounds__(kColThreads) void quant_cols_code_kernel(
    const uint16_t* __restrict__ x, int M, int n, int x_ld, const float* __restrict__ part,
    uint8_t* __restrict__ y, int y_ld, float* __restrict__ scale) {
    const int c8 = blockIdx.x * kColThreads + threadIdx.x;
    if (c8 * 8 >= n) return;
    float am[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int ch = 0; ch < kColChunks; ++ch) {
        const float4 a = *(const float4*)(part + (long long)ch * n + c8 * 8);
        const float4 b = *(const float4*)(part + (long long)ch * n + c8 * 8 + 4);
        am[0] = fmaxf(am[0], a.x); am[1] = fmaxf(am[1], a.y);
        am[2] = fmaxf(am[2], a.z); am[3] = fmaxf(am[3], a.w);
        am[4] = fmaxf(am[4], b.x); am[5] = fmaxf(am[5], b.y);
        am[6] = fmaxf(am[6], b.z); am[7] = fmaxf(am[7], b.w);
    }
    float sc[8], inv[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        sc[e] = am[e] > 0.0f ? am[e] * (1.0f / 448.0f) : 1.0f;
        inv[e] = 1.0f / sc[e];
    }
    if (blockIdx.y == 0) {
        *(float4*)(scale + c8 * 8) = make_float4(sc[0], sc[1], sc[2], sc[3]);
        *(float4*)(scale + c8 * 8 + 4) = make_float4(sc[4], sc[5], sc[6], sc[7]);
    }
    const int r0 = (int)((long long)M * blockIdx.y / kColChunks);
    const int r1 = (int)((long long)M * (blockIdx.y + 1) / kColChunks);
    const uint16_t* p = x + (long long)c8 * 8;
    uint8_t* q = y + (long long)c8 * 8;
    auto code = [&](uint4 u) {
        int lo = col_code2<false>(bf16w_lo(u.x), bf16w_hi(u.x), inv[0], inv[1], 0);
        lo = col_code2<true>(bf16w_lo(u.y), bf16w_hi(u.y), inv[2], inv[3], lo);
        int hi = col_code2<false>(bf16w_lo(u.z), bf16w_hi(u.z), inv[4], inv[5], 0);
        hi = col_code2<true>(bf16w_lo(u.w), bf16w_hi(u.w), inv[6], inv[7], hi);
        return make_uint2((uint32_t)lo, (uint32_t)hi);
    };
    int r = r1;
    for (; r - 8 >= r0; r -= 8) {
        uint4 u[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) u[k] = *(const uint4*)(p + (long long)(r - 1 - k) * x_ld);
        #pragma unroll
        for (int k = 0; k < 8; ++k) *(uint2*)(q + (long long)(r - 1 - k) * y_ld) = code(u[k]);
    }
    for (; r > r0; --r)
        *(uint2*)(q + (long long)(r - 1) * y_ld) = code(*(const uint4*)(p + (long long)(r - 1) * x_ld));
}

}  // namespace

/* The partial maxima of every chunk, kColChunks rows of n floats. */
extern "C" int64_t r4d_rad_quant_cols_fp8_scratch(const RadArgs* a) {
    const long long n = r4d_geti_or(a, "n", 0);
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    return (int64_t)kColChunks * n * (int64_t)sizeof(float);
}

extern "C" int r4d_rad_quant_cols_fp8(const RadArgs* a, RadStream stream) {
    const RadTensor *x = r4d_opt(a, 0), *y = r4d_opt(a, 1), *sc = r4d_opt(a, 2);
    if (!x || !y || !sc) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0);
    if (n <= 0 || n % 8) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, my = 0;
    const long long xl = r4d_rows_pitch(x, n, &M), yl = r4d_rows_pitch(y, n, &my);
    if (xl < 0 || yl < 0 || (xl & 7) || (yl & 7) || ((uintptr_t)x->data & 15) ||
        ((uintptr_t)y->data & 7) || !r4d_contig(sc) || ((uintptr_t)sc->data & 15))
        return R4D_NO(RAD_E_STRIDE);
    if (my < M || r4d_numel(sc) < n || M > 0x7fffffffLL || n > 0x7fffffffLL)
        return R4D_NO(RAD_E_SHAPE);
    if (!a->scratch || ((uintptr_t)a->scratch & 15) ||
        a->scratch_bytes < (int64_t)kColChunks * n * (int64_t)sizeof(float))
        return R4D_NO(RAD_E_SCRATCH);
    const dim3 grid((unsigned)((n / 8 + kColThreads - 1) / kColThreads), (unsigned)kColChunks);
    hipLaunchKernelGGL(quant_cols_amax_kernel, grid, dim3(kColThreads), 0, (hipStream_t)stream,
                       (const uint16_t*)x->data, (int)M, (int)n, (int)xl, (float*)a->scratch);
    hipLaunchKernelGGL(quant_cols_code_kernel, grid, dim3(kColThreads), 0, (hipStream_t)stream,
                       (const uint16_t*)x->data, (int)M, (int)n, (int)xl,
                       (const float*)a->scratch, (uint8_t*)y->data, (int)yl, (float*)sc->data);
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

// ============================================================== quant_act_fp8 at a narrow group
// The same quantiser as above (scale amax/448 in f32, 1 for an all-zero group, codes of
// clamp(x * (1/scale), +-448) to nearest even) for a group narrower than the weight block: a
// group of codes that feeds no GEMM. Hy4-flash's Engram rows go through an E4M3 round trip one
// head (96 values) a group, as the checkpoint's FP8 table was trained to read them. The rows are
// the FLAT groups of contiguous tensors: x read as [rows, n] whatever its declared rank ([T,
// heads * hd] against q's [T * heads, hd]), so one group never straddles two rows.
//
// A wave a (row, group), a lane four consecutive columns (group <= 128, a multiple of 4), eight
// waves a workgroup. Unused lanes hold zeros, which the amax ignores.
namespace {

__device__ __forceinline__ void quant_act_fp8_grp_body(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t rows, uint32_t n, uint32_t g, uint32_t nkb) {
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const size_t unit = (size_t)blockIdx.x * kWaves + wave;
    if (unit >= (size_t)rows * nkb) return;          // a whole wave leaves together
    const uint32_t row = (uint32_t)(unit / nkb), kb = (uint32_t)(unit % nkb);
    const uint32_t k0 = kb * g, k1 = min(k0 + g, n);
    const uint32_t c0 = k0 + lane * 4u;
    const bool mine = lane * 4u < g && c0 < k1;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t c = c0 + (uint32_t)j;
        v[j] = mine && c < k1 ? __uint_as_float((uint32_t)x[(size_t)row * n + c] << 16) : 0.0f;
    }
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
    m = r4d_wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
    if (lane == 0) s[(size_t)row * nkb + kb] = sc;
    const float inv = 1.0f / sc;
    if (!mine) return;
    int pk = 0;
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk, true);
    uint8_t* qr = q + (size_t)row * n;
    if (c0 + 4u <= k1) {
        *(uint32_t*)(qr + c0) = (uint32_t)pk;         // n % 4 == 0: the dword is aligned
    } else {
        for (uint32_t j = 0; c0 + j < k1; ++j) qr[c0 + j] = (uint8_t)((uint32_t)pk >> (8 * j));
    }
}

// CH `r4dchain`: the chained forms of this pair (r4d_chain.h); the body keeps its early returns.
template <class CH>
__global__ __launch_bounds__(kThreads) void quant_act_fp8_grp_kernel(
    const uint16_t* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t rows, uint32_t n, uint32_t g, uint32_t nkb) {
    if (CH::on) r4d_chain_wait();
    quant_act_fp8_grp_body(x, q, s, rows, n, g, nkb);
    if (CH::on) r4d_chain_done();
}

// dequant over E4M3 (or int8, quant_act_i8g's) codes: y = bf16(code * scale), one f32 scale per
// (row, group). The round trip's second half; exact up to the one rounding to bf16. Flat
// contiguous rows as above.
__device__ __forceinline__ float dq_code(uint8_t b, bool i8) {
    return i8 ? (float)(int8_t)b : r4d_fp8::e4m3(b);
}
template <bool I8, class CH>
__global__ __launch_bounds__(kThreads) void dequant_fp8_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ s, uint16_t* __restrict__ y,
    size_t total, uint32_t n, uint32_t g, uint32_t nkb) {
    if (CH::on) r4d_chain_wait();
    for (size_t i = (size_t)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (size_t)gridDim.x * kThreads) {
        const size_t row = i / n;
        const uint32_t c = (uint32_t)(i % n);
        const float v = dq_code(q[i], I8) * s[row * nkb + c / g];
        y[i] = f32_to_bf16(v);
    }
    if (CH::on) r4d_chain_done();
}

}  // namespace

/* `n` is the group's row (rows = numel(q) / n); x, q and scale contiguous. */
extern "C" int r4d_rad_quant_act_fp8_grp(const RadArgs* a, RadStream stream) {
    const RadTensor* x  = r4d_opt(a, QF_X);
    const RadTensor* q  = r4d_opt(a, QF_Q);
    const RadTensor* sc = r4d_opt(a, QF_S);
    if (!x || !q || !sc) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (q->dtype != RAD_F8E4M3) return R4D_NO(RAD_E_DTYPE);
    if (sc->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(x) || !r4d_contig(q) || !r4d_contig(sc)) return R4D_NO(RAD_E_STRIDE);
    const long long n = r4d_geti_or(a, "n", 0), g = r4d_geti_or(a, "group", 0);
    if (n <= 0 || n % 4 || g <= 0 || g % 4 || g > (long long)kGroup) return R4D_NO(RAD_E_SHAPE);
    const long long rows = r4d_numel(q) / n, nkb = (n + g - 1) / g;
    if (rows <= 0 || r4d_numel(x) < rows * n || r4d_numel(sc) < rows * nkb)
        return R4D_NO(RAD_E_SHAPE);
    const long long units = rows * nkb;
    const long long blocks = (units + kWaves - 1) / kWaves;
    if (blocks > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && rows <= 1024;   /* decode rows times heads */
    hipLaunchKernelGGL(ch ? quant_act_fp8_grp_kernel<r4dchain> : quant_act_fp8_grp_kernel<R4dUnchained>,
                       dim3((uint32_t)blocks), dim3(kThreads), 0,
                       (hipStream_t)stream, (const uint16_t*)x->data, (uint8_t*)q->data,
                       (float*)sc->data, (uint32_t)rows, (uint32_t)n, (uint32_t)g,
                       (uint32_t)nkb);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

enum { DQ_Q = 0, DQ_S = 1, DQ_Y = 2 };

extern "C" int r4d_rad_dequant_fp8(const RadArgs* a, RadStream stream) {
    const RadTensor* q  = r4d_opt(a, DQ_Q);
    const RadTensor* sc = r4d_opt(a, DQ_S);
    const RadTensor* y  = r4d_opt(a, DQ_Y);
    if (!q || !sc || !y) return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    if (sc->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(q) || !r4d_contig(sc) || !r4d_contig(y)) return R4D_NO(RAD_E_STRIDE);
    const long long n = r4d_geti_or(a, "n", 0);
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    /* libref's rule: the rows are y's, the group count the scale's extent a row; `group` 0
     * derives the group from it. */
    const long long rows = r4d_numel(y) / n;
    if (rows <= 0 || r4d_numel(q) < rows * n) return R4D_NO(RAD_E_SHAPE);
    const long long ngrp = r4d_numel(sc) / rows > 0 ? r4d_numel(sc) / rows : 1;
    long long g = r4d_geti_or(a, "group", 0);
    if (g <= 0) g = (n + ngrp - 1) / ngrp;
    if ((n + g - 1) / g != ngrp) return R4D_NO(RAD_E_SHAPE);
    const size_t total = (size_t)rows * (size_t)n;
    const size_t want = (total + kThreads - 1) / kThreads;
    const uint32_t grid = (uint32_t)(want < 65536 ? want : 65536);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && rows <= 1024;
    hipLaunchKernelGGL(q->dtype == RAD_I8
                           ? (ch ? dequant_fp8_kernel<true, r4dchain> : dequant_fp8_kernel<true, R4dUnchained>)
                           : (ch ? dequant_fp8_kernel<false, r4dchain> : dequant_fp8_kernel<false, R4dUnchained>),
                       dim3(grid), dim3(kThreads), 0, (hipStream_t)stream,
                       (const uint8_t*)q->data, (const float*)sc->data, (uint16_t*)y->data, total,
                       (uint32_t)n, (uint32_t)g, (uint32_t)ngrp);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

// Native Hy4.1 logit corrections use signed unrotated nibbles with BF16
// scales, unlike the dense W4A8 row with F16 scales and an INT8 input.
// Each lane owns four consecutive columns. One wave produces one dot.
namespace {
__global__ void dfly_i4fp8(const uint32_t* x, const float* xs, const uint16_t* w,
                           const uint16_t* ws, uint16_t* y, int n, int k) {
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 8 + threadIdx.x / 32;
    const int row = blockIdx.y;
    const int groups = k / 128;
    float sum = 0;
    for (int g = 0; g < groups; ++g) {
        const int ga = row * groups + g;
        const int gw = col * groups + g;
        const int a = (int)x[ga * 32 + lane];
        const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(a, false);
        const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(a, true);
        const int b = w[gw * 32 + lane] ^ 0x8888;
        const float dot = lo[0] * ((b & 15) - 8) + lo[1] * (((b >> 4) & 15) - 8) +
                          hi[0] * (((b >> 8) & 15) - 8) + hi[1] * ((b >> 12) - 8);
        sum += dot * (xs[ga] * bf16_to_f32(ws[gw]));
    }
    for (int step = 16; step; step >>= 1) sum += __shfl_down(sum, step, 32);
    if (!lane) y[row * n + col] = f32_to_bf16(sum);
}
} // namespace

extern "C" int r4d_rad_dfly_i4fp8(const RadArgs* a, RadStream stream) {
    const RadTensor *x = r4d_opt(a, 0), *xs = r4d_opt(a, 1), *w = r4d_opt(a, 2),
                    *ws = r4d_opt(a, 3), *y = r4d_opt(a, 4);
    if (!x || !xs || !w || !ws || !y) return R4D_NO(RAD_E_INVAL);
    const long long m = r4d_dim(x, 0), n = r4d_geti_or(a, "N", 0), k = r4d_geti_or(a, "K", 0);
    if (m <= 0 || m > 65535 || n <= 0 || k <= 0 || k % 128 || n % 16 ||
        n > INT32_MAX / k || m > INT32_MAX / k || m > INT32_MAX / n ||
        r4d_geti_or(a, "group", 0) != 128) return R4D_NO(RAD_E_SHAPE);
    auto ok = [](const RadTensor* t, uint32_t dt, long long rows, long long cols, int alignment) {
        return t->data && t->dtype == dt && t->rank == 2 && t->shape[0] == rows &&
               t->shape[1] == cols && r4d_contig(t) && r4d_aligned(t->data, alignment);
    };
    if (!ok(x, RAD_F8E4M3, m, k, 4) || !ok(xs, RAD_F32, m, k / 128, 4) ||
        !ok(w, RAD_I4, n, k, 2) || !ok(ws, RAD_BF16, n, k / 128, 2) ||
        !ok(y, RAD_BF16, m, n, 2)) return R4D_NO(RAD_E_SHAPE);
    return R4D_EMIT(stream, dfly_i4fp8, dim3((unsigned)n / 8, (unsigned)m), dim3(256), 0,
                    (const uint32_t*)x->data, (const float*)xs->data, (const uint16_t*)w->data,
                    (const uint16_t*)ws->data, (uint16_t*)y->data, (int)n, (int)k);
}
