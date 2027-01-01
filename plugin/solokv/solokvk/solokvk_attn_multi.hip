#include "solokvk.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdlib>
#include <vector>

/* Multi-row SoloKV attention: shared paged slot for the past + the current step's own K/V rows.
 *
 * Used for verify/MTP (one query row per draft token) and for prefill / continuation chunks: a
 * chunk of Q rows of one sequence reads the tokens before the chunk from the shared solo-kv slot
 * through the absorbed scores (q_eff . C_rope + q_tilde . C_abs) and attends causally (or by the
 * verify tree's spec_parent ancestry) to the chunk's own native K/V rows. The past partial is
 * projected to native HD space inside the split kernel, so the merge kernel and the scratch only
 * carry [rows, H, splits, HD + 2] floats, not [rows, H, splits, d_abs + 2] (which at 2048 rows
 * would be hundreds of MiB). q_eff is computed per block, so the [rows, H, r_dim + d_abs] qfull
 * plane is gone too. */
namespace {
constexpr int G = 2, HD = 256, DR = 64, DN = 192;
constexpr int H = 16, INR = G * DR, INN = G * DN, INV = G * HD;
constexpr int R = 4;
constexpr int NTHR = 256;
constexpr int QMAX = 4096;
constexpr int align16c(int v) { return (v + 15) & ~15; }
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float f16_to_f32(uint16_t b) {
    return __half2float(__ushort_as_half(b));
}
__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xfu, m = b & 7u;
    float f;
    if (e == 0) f = (float)m * (1.0f / 512.0f);
    else if (e == 15 && m == 7) f = __uint_as_float(0x7fc00000u);
    else f = (1.0f + (float)m / 8.0f) * exp2f((float)((int)e - 7));
    return s ? -f : f;
}
/* gfx11 (wave32) dense 16x16x16 f16 WMMA builtin helpers. The hardware operand layout is:
 * A lane l holds row (l % 16), 16 K values; B lane l holds column (l % 16), 16 K values; lanes
 * 16-31 must repeat lanes 0-15. The f32 accumulator C[row][col] lives in lane
 * (row % 2) * 16 + col, register row / 2. Validated against a host GEMM in _logs/wmma_f16_probe.hip
 * (max|diff| = 4.8e-7). */
typedef short v16i16 __attribute__((ext_vector_type(16)));
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f32 __attribute__((ext_vector_type(8)));
typedef int v4i32_i8 __attribute__((ext_vector_type(4)));
typedef int v8i32_i8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v16i16 wmma_load16(const uint16_t* p) {
    union { v16i16 v; uint32_t w[8]; } u;
    const uint4 lo = *reinterpret_cast<const uint4*>(p);
    const uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
    u.w[0] = lo.x; u.w[1] = lo.y; u.w[2] = lo.z; u.w[3] = lo.w;
    u.w[4] = hi.x; u.w[5] = hi.y; u.w[6] = hi.z; u.w[7] = hi.w;
    return u.v;
}
__device__ __forceinline__ v16i16 wmma_zero16() {
    v16i16 z;
    #pragma unroll
    for (int i = 0; i < 16; ++i) z[i] = 0;
    return z;
}
__device__ __forceinline__ v8f32 wmma_f16(v16i16 a, v16i16 b, v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(v16h, a),
                                                      __builtin_bit_cast(v16h, b), c);
}
__device__ __forceinline__ v8f32 wmma_bf16(v16i16 a, v16i16 b, v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
/* gfx11's V_WMMA_I32_16X16X16_IU8. The gfx12-suffixed builtin in libr4d is a different
 * target; the plain builtin is the one r3dh_gemm_i8a8 and halo_attn_gen use on RDNA3. */
__device__ __forceinline__ v8i32_i8 wmma_i8(v4i32_i8 a, v4i32_i8 b, v8i32_i8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
/* Packed int8 dot-4 for the int4 cbar PV path. Both byte vectors here only hold 0..127
 * (quantised softmax weights)*scale and 0..15 (int4 nibbles), so signedness does not
 * matter; the final -8*sum(q) restores the nibble-8 offset. */
__device__ __forceinline__ int dp4a_i8(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(false, a, false, b, c, false);
}
template <int RD, int DA, int QR, int QA>
__device__ __forceinline__ float decode_dim(const uint8_t* rp, int d, const float* lut) {
    constexpr int CRB = QR == 0 ? RD * 2 : (QR == 1 ? RD : RD / 2);
    constexpr int CAB = QA == 0 ? DA * 2 : (QA == 1 ? DA : DA / 2);
    constexpr int CRSB = QR == 0 ? 0 : (QR == 1 ? 2 : (RD / 64) * 2);
    constexpr int OFF_CA = align16c(CRB);
    constexpr int OFF_CRS = align16c(OFF_CA + CAB);
    constexpr int OFF_CAS = align16c(OFF_CRS + CRSB);
    if (d < RD) {
        if (QR == 0) return bf2f(ld_u16(rp + 2 * d));
        if (QR == 1) return lut[rp[d]] * f16_to_f32(ld_u16(rp + OFF_CRS));
        const int g = d / 64, k = d % 64;
        const uint8_t byte = rp[g * 32 + (k < 32 ? k : k - 32)];
        const int nib = k < 32 ? (byte & 15) : (byte >> 4);
        return (float)(nib - 8) * f16_to_f32(ld_u16(rp + OFF_CRS + 2 * g));
    }
    const int a = d - RD;
    if (QA == 0) return bf2f(ld_u16(rp + OFF_CA + 2 * a));
    if (QA == 1) return lut[rp[OFF_CA + a]] * f16_to_f32(ld_u16(rp + OFF_CAS));
    const int g = a / 64, k = a % 64;
    const uint8_t byte = rp[OFF_CA + g * 32 + (k < 32 ? k : k - 32)];
    const int nib = k < 32 ? (byte & 15) : (byte >> 4);
    return (float)(nib - 8) * f16_to_f32(ld_u16(rp + OFF_CAS + 2 * g));
}
/* Four consecutive tier dims decoded at once. The callers give d0 a multiple of 4 and
 * RD a multiple of 4, so a group of four stays inside one rope/abs slice; the fp8 slice reads
 * one 32-bit word, bf16 one 64-bit word, int4 four adjacent bytes (low or high nibbles of one
 * 32-element half). Falls back to decode_dim at a 32-element half or 64-group boundary. */
template <int RD, int DA, int QR, int QA>
__device__ __forceinline__ void decode4(const uint8_t* rp, int d0, const float* lut, float* out) {
    constexpr int CRB = QR == 0 ? RD * 2 : (QR == 1 ? RD : RD / 2);
    constexpr int CAB = QA == 0 ? DA * 2 : (QA == 1 ? DA : DA / 2);
    constexpr int CRSB = QR == 0 ? 0 : (QR == 1 ? 2 : (RD / 64) * 2);
    constexpr int OFF_CA = align16c(CRB);
    constexpr int OFF_CRS = align16c(OFF_CA + CAB);
    constexpr int OFF_CAS = align16c(OFF_CRS + CRSB);
    const bool in_rope = d0 + 4 <= RD;
    const bool in_abs = d0 >= RD;
    if (in_rope) {
        if (QR == 0) {
            const uint2 w = *reinterpret_cast<const uint2*>(rp + 2 * d0);
            out[0] = bf2f((uint16_t)(w.x & 0xffffu));
            out[1] = bf2f((uint16_t)(w.x >> 16));
            out[2] = bf2f((uint16_t)(w.y & 0xffffu));
            out[3] = bf2f((uint16_t)(w.y >> 16));
        } else if (QR == 1) {
            const uint32_t w = *reinterpret_cast<const uint32_t*>(rp + d0);
            const float sc = f16_to_f32(ld_u16(rp + OFF_CRS));
            out[0] = lut[(w >> 0) & 0xffu] * sc;
            out[1] = lut[(w >> 8) & 0xffu] * sc;
            out[2] = lut[(w >> 16) & 0xffu] * sc;
            out[3] = lut[(w >> 24) & 0xffu] * sc;
        } else {
            const int g = d0 / 64, k = d0 % 64;
            if (k <= 28 || (k >= 32 && k <= 60)) {
                const uint8_t* bp = rp + g * 32 + (k < 32 ? k : k - 32);
                const float sc = f16_to_f32(ld_u16(rp + OFF_CRS + 2 * g));
                if (k < 32) {
                    for (int i = 0; i < 4; ++i) out[i] = (float)((bp[i] & 15) - 8) * sc;
                } else {
                    for (int i = 0; i < 4; ++i) out[i] = (float)(((bp[i] >> 4) & 15) - 8) * sc;
                }
            } else {
                for (int i = 0; i < 4; ++i) out[i] = decode_dim<RD, DA, QR, QA>(rp, d0 + i, lut);
            }
        }
    } else if (in_abs) {
        const int a = d0 - RD;
        if (QA == 0) {
            const uint2 w = *reinterpret_cast<const uint2*>(rp + OFF_CA + 2 * a);
            out[0] = bf2f((uint16_t)(w.x & 0xffffu));
            out[1] = bf2f((uint16_t)(w.x >> 16));
            out[2] = bf2f((uint16_t)(w.y & 0xffffu));
            out[3] = bf2f((uint16_t)(w.y >> 16));
        } else if (QA == 1) {
            const uint32_t w = *reinterpret_cast<const uint32_t*>(rp + OFF_CA + a);
            const float sc = f16_to_f32(ld_u16(rp + OFF_CAS));
            out[0] = lut[(w >> 0) & 0xffu] * sc;
            out[1] = lut[(w >> 8) & 0xffu] * sc;
            out[2] = lut[(w >> 16) & 0xffu] * sc;
            out[3] = lut[(w >> 24) & 0xffu] * sc;
        } else {
            const int g = a / 64, k = a % 64;
            if (k <= 28 || (k >= 32 && k <= 60)) {
                const uint8_t* bp = rp + OFF_CA + g * 32 + (k < 32 ? k : k - 32);
                const float sc = f16_to_f32(ld_u16(rp + OFF_CAS + 2 * g));
                if (k < 32) {
                    for (int i = 0; i < 4; ++i) out[i] = (float)((bp[i] & 15) - 8) * sc;
                } else {
                    for (int i = 0; i < 4; ++i) out[i] = (float)(((bp[i] >> 4) & 15) - 8) * sc;
                }
            } else {
                for (int i = 0; i < 4; ++i) out[i] = decode_dim<RD, DA, QR, QA>(rp, d0 + i, lut);
            }
        }
    } else {
        for (int i = 0; i < 4; ++i) out[i] = decode_dim<RD, DA, QR, QA>(rp, d0 + i, lut);
    }
}
/* Sorted logical-page membership (selected complete pages in block order, then the tail page). */
__device__ __forceinline__ bool page_in_sel(const int32_t* sr, int n, int32_t b) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) >> 1;
        const int32_t v = sr[mid];
        if (v == b) return true;
        if (v < 0 || v > b) hi = mid - 1;
        else lo = mid + 1;
    }
    return false;
}

/* Heads-shared past scan: one block per (split, query row, KV group), 512 threads. All 8 query
 * heads of the KV group reuse the tier rows decoded once into shared memory (the old grid had one
 * block per query head and decoded the same rows 8 times). The partial layout is unchanged:
 * [M, H, splits, HD + 2] floats, already projected to native HD. */
/* Absorbed query plane for the small-M (verify/decode) band: computed once per (row, head) so the
 * split dimension can rise without every block recomputing q_eff from the raw query. */
template <int RD, int DA>
__global__ void qfull_multi_kernel(const uint16_t* q, const uint16_t* dkr0, const uint16_t* dkn0,
                                   const float* far0, float* qfull, long long q_ld, float scale) {
    constexpr int D = RD + DA;
    constexpr int DPT = D / NTHR;
    const int m = (int)blockIdx.x, h = (int)blockIdx.y, tid = (int)threadIdx.x;
    const int g = h / (H / G);
    const float fs = expf(fminf(fmaxf(far0[g], -1.5f), 1.5f)) * scale;
    const uint16_t* qr = q + (size_t)m * q_ld + (size_t)h * HD;
    const uint16_t* qn = qr + DR;
    const uint16_t* dkr = dkr0 + (size_t)g * DR * RD;
    const uint16_t* dkn = dkn0 + (size_t)g * DN * DA;
    float* out = qfull + ((size_t)m * H + h) * D;
    const int d0 = tid * DPT;
    if (d0 < RD) {
        for (int i = 0; i < DPT; ++i) {
            const int r = d0 + i;
            float s = 0.f;
            for (int d = 0; d < DR; ++d) s += bf2f(qr[d]) * bf2f(dkr[(size_t)d * RD + r]);
            out[r] = s * fs;
        }
    } else {
        for (int i = 0; i < DPT; ++i) {
            const int a = d0 - RD + i;
            float s = 0.f;
            for (int d = 0; d < DN; ++d) s += bf2f(qn[d]) * bf2f(dkn[(size_t)d * DA + a]);
            out[RD + a] = s * fs;
        }
    }
}

/* q_eff = q_nope x d_k_nope on bf16 WMMA. One block owns a slice of the DA output dims for
 * (row m, KV group g); 8 query heads are the 8 live rows of the 16-row A tile. */
template <int RD, int DA>
__global__ void qfull_wmma_da_kernel(const uint16_t* q, const uint16_t* dkn0,
                                     const float* far0, float* qfull, long long q_ld,
                                     float scale) {
    constexpr int K = DN, D = RD + DA, SQP = K + 8;
    constexpr int TILES = DA / 16, BLOCKS = 8;
    const int m = (int)blockIdx.y, g = (int)blockIdx.z, bx = (int)blockIdx.x;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int col = lane & 15, half = lane >> 4;
    __shared__ uint16_t sq[8 * SQP];
    for (int idx = tid; idx < 8 * K; idx += 512) {
        const int row = idx / K, d = idx % K;
        sq[row * SQP + d] = q[(size_t)m * q_ld + (size_t)(g * 8 + row) * HD + DR + d];
    }
    __syncthreads();
    const float fs = expf(fminf(fmaxf(far0[g], -1.5f), 1.5f)) * scale;
    const uint16_t* dkn = dkn0 + (size_t)g * DN * DA;
    const int tpb = (TILES + BLOCKS - 1) / BLOCKS;
    const int t0 = bx * tpb, t1 = (t0 + tpb < TILES) ? t0 + tpb : TILES;
    for (int tile = t0 + warp; tile < t1; tile += 16) {
        const int dim = tile * 16 + col;
        v8f32 c = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int k = 0; k < K; k += 16) {
            const int row = lane & 15;
            const v16i16 ai = (row < 8)
                ? wmma_load16(sq + (size_t)row * SQP + k)
                : wmma_zero16();
            v16i16 bi;
            #pragma unroll
            for (int e = 0; e < 16; ++e) bi[e] = (short)dkn[(size_t)(k + e) * DA + dim];
            c = wmma_bf16(ai, bi, c);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int head = 2 * r + half;
            qfull[((size_t)m * H + (size_t)(g * 8 + head)) * D + RD + dim] = c[r] * fs;
        }
    }
}

/* q_rope x d_k_rope: 8 heads x 64 -> 192 (or 64) output dims. */
template <int RD, int DA>
__global__ void qfull_wmma_rd_kernel(const uint16_t* q, const uint16_t* dkr0,
                                     const float* far0, float* qfull, long long q_ld,
                                     float scale) {
    constexpr int K = DR, D = RD + DA, SQP = K + 8;
    constexpr int TILES = RD / 16;
    const int m = (int)blockIdx.y, g = (int)blockIdx.z;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int col = lane & 15, half = lane >> 4;
    __shared__ uint16_t sq[8 * SQP];
    for (int idx = tid; idx < 8 * K; idx += 512) {
        const int row = idx / K, d = idx % K;
        sq[row * SQP + d] = q[(size_t)m * q_ld + (size_t)(g * 8 + row) * HD + d];
    }
    __syncthreads();
    const float fs = expf(fminf(fmaxf(far0[g], -1.5f), 1.5f)) * scale;
    const uint16_t* dkr = dkr0 + (size_t)g * DR * RD;
    for (int tile = warp; tile < TILES; tile += 16) {
        const int dim = tile * 16 + col;
        v8f32 c = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int k = 0; k < K; k += 16) {
            const int row = lane & 15;
            const v16i16 ai = (row < 8)
                ? wmma_load16(sq + (size_t)row * SQP + k)
                : wmma_zero16();
            v16i16 bi;
            #pragma unroll
            for (int e = 0; e < 16; ++e) bi[e] = (short)dkr[(size_t)(k + e) * RD + dim];
            c = wmma_bf16(ai, bi, c);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int head = 2 * r + half;
            qfull[((size_t)m * H + (size_t)(g * 8 + head)) * D + dim] = c[r] * fs;
        }
    }
}

template <int RD, int DA>
int launch_qfull_wmma(const SolokvQfullWmmaCall& c, hipStream_t s) {
    qfull_wmma_da_kernel<RD, DA><<<dim3(8, (unsigned)c.M, G), 512, 0, s>>>(
        c.q, c.d_k_nope, c.far, c.qfull, c.q_ld, c.scale);
    qfull_wmma_rd_kernel<RD, DA><<<dim3(1, (unsigned)c.M, G), 512, 0, s>>>(
        c.q, c.d_k_rope, c.far, c.qfull, c.q_ld, c.scale);
    return RAD_OK;
}

template <int RD, int DA, int QR, int QA, int NH, int THR, bool CBAR, bool QF>
__global__ void split_multi_kernel(const uint16_t* q, const uint8_t* kv, const int32_t* bt,
                                   const int32_t* seqused, const int32_t* cu, float* part,
                                   long long max_blocks, long long block_size,
                                   long long kv_blocks, long long kv_block_stride,
                                   long long kv_row_stride, int splits, int n_seq, int uqlen,
                                   const int32_t* sel, const int32_t* nsel, long long sel_pitch,
                                   const uint16_t* dkr0, const uint16_t* dkn0,
                                   const uint16_t* dv0, const float* far0, long long q_ld,
                                   float scale, const float* qf, float theta, float rope_scale) {
    constexpr int D = RD + DA;
    constexpr int DPT = D / THR;          /* THR=512: 4/2; THR=256: 8/4 */
    constexpr int NW = THR / 32;          /* warps in the block */
    /* NH=8: one KV group per block (blockIdx.z = group). NH=16: both KV groups in one block
     * (blockIdx.z = 0), so the tier rows are decoded once for all 16 query heads. */
    const int hbase = (NH == 16) ? 0 : (int)blockIdx.z * 8;
    const int sp = (int)blockIdx.x, m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int seq, qstart, qlen;
    if (cu) {
        seq = 0;
        while (seq + 1 < n_seq && cu[seq + 1] <= m) ++seq;
        qstart = cu[seq];
        qlen = cu[seq + 1] - qstart;
    } else {
        qlen = uqlen > 0 ? uqlen : 1;
        seq = m / qlen;
        qstart = seq * qlen;
    }
    long long T = (long long)seqused[seq] - qlen;
    const long long max_b = max_blocks * block_size;
    if (T < 0) T = 0;
    if (T > max_b) T = max_b;
    if (T == 0) {
        constexpr int STR = CBAR ? DA + 2 : HD + 2;
        constexpr int SZ  = CBAR ? DA : HD;
        #pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
            float* pm = part + (((size_t)m * H + (hbase + hh)) * splits + sp) * STR;
            for (int a = tid; a < SZ; a += THR) pm[a] = 0.f;
            if (tid == 0) { pm[SZ] = -INFINITY; pm[SZ + 1] = 0.f; }
        }
        return;
    }
    const int32_t* selrow = sel ? sel + (size_t)m * sel_pitch : nullptr;
    long long tmax = T;
    if (sel) {
        int n = nsel[m];
        if (n < 0) n = 0;
        if ((long long)n > sel_pitch) n = (int)sel_pitch;
        tmax = (long long)n * block_size;
    }
    const int tps = (int)((tmax + splits - 1) / splits);
    const long long t_lo = (long long)sp * tps;
    const long long t_hi = ((long long)(sp + 1) * tps < tmax) ? (long long)(sp + 1) * tps : tmax;
    const int d0 = tid * DPT;
    const bool has_abs = d0 >= RD;
    __shared__ float srow[R][D];
    __shared__ float red[NW][NH][R];
    __shared__ float sc[NH][R];
    __shared__ float sfull[D];
    __shared__ float lut[256];
    __shared__ float skr[R * DR];
    __shared__ float srope[NH * R];
    __shared__ float sqr[NH * DR];
    __shared__ int spos[R];
    __shared__ double somega[DR / 2];
    const uint16_t* dkr_rot = dkr0 + (size_t)blockIdx.z * DR * RD;
    const float fsh_rot = expf(fminf(fmaxf(far0[blockIdx.z], -1.5f), 1.5f)) * scale;
    if (tid < DR / 2)
        somega[tid] = (theta > 0.f) ? pow((double)theta, -2.0 * (double)tid / (double)DR) : 1.0;
    for (int idx = tid; idx < NH * DR; idx += THR) {
        const int hh = idx / DR, d = idx % DR;
        sqr[hh * DR + d] = bf2f(q[(size_t)m * q_ld + (size_t)(hbase + hh) * HD + d]);
    }
    if (tid < 256) lut[tid] = e4m3_to_f32((uint8_t)tid);
    float qreg[NH][DPT];
    if constexpr (QF) {
        #pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
            const float* qsrc = qf + ((size_t)m * H + (hbase + hh)) * D + d0;
            #pragma unroll
            for (int i = 0; i < DPT; ++i) qreg[hh][i] = (d0 >= RD) ? qsrc[i] : 0.f;
        }
    } else {
        #pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
            const int gh = (NH == 16) ? (hh / 8) : (int)blockIdx.z;
            const float fsh = expf(fminf(fmaxf(far0[gh], -1.5f), 1.5f)) * scale;
            const uint16_t* dkr = dkr0 + (size_t)gh * DR * RD;
            const uint16_t* dkn = dkn0 + (size_t)gh * DN * DA;
            const uint16_t* qr = q + (size_t)m * q_ld + (size_t)(hbase + hh) * HD;
            const uint16_t* qn = qr + DR;
            if (d0 >= RD) {
                #pragma unroll
                for (int i = 0; i < DPT; ++i) {
                    const int a = d0 - RD + i;
                    float s = 0.f;
                    for (int d = 0; d < DN; ++d) s += bf2f(qn[d]) * bf2f(dkn[(size_t)d * DA + a]);
                    qreg[hh][i] = s * fsh;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < DPT; ++i) qreg[hh][i] = 0.f;
            }
        }
    }
    /* Score dots run as fp16x2 f32-accumulate (v_dot2, amd_mixed_dot): half the score ALU work
     * and fewer registers than f32 qreg; the inputs are rounded to half (10-bit mantissa, more
     * precise than the bf16 tensor-core dots the official kernel uses). The cbar/softmax state
     * stays f32 and keeps using the f32 srow. */
    __half2 qh[NH][DPT / 2];
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh)
        #pragma unroll
        for (int p = 0; p < DPT / 2; ++p)
            qh[hh][p] = __floats2half2_rn(qreg[hh][2 * p], qreg[hh][2 * p + 1]);
    float cbar[NH][DPT];
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh)
        #pragma unroll
        for (int i = 0; i < DPT; ++i) cbar[hh][i] = 0.f;
    float ml[NH], ll[NH];
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh) { ml[hh] = -INFINITY; ll[hh] = 0.f; }
    const int* btrow = bt + (size_t)seq * max_blocks;
    __syncthreads();
    for (long long t = t_lo; t < t_hi; t += R) {
        const int nr = (int)((t + R <= t_hi) ? R : (t_hi - t));
        bool valid[R];
        const uint8_t* rp[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            valid[r] = false;
            rp[r] = nullptr;
            spos[r] = 0;
            if (r < nr) {
                const long long tt = t + r;
                const int32_t ent = selrow ? selrow[(size_t)(tt / block_size)]
                                           : (int32_t)(tt / block_size);
                const long long j = tt % block_size;
                bool keep = ent >= 0;
                if (keep && sel) {
                    long long v = T - (long long)ent * block_size;
                    if (v < 0) v = 0;
                    if (v > block_size) v = block_size;
                    keep = j < v;
                }
                const int page = keep ? btrow[(size_t)ent] : -1;
                if (page >= 0 && page < kv_blocks) {
                    rp[r] = kv + (size_t)page * kv_block_stride + (size_t)j * kv_row_stride;
                    valid[r] = true;
                    spos[r] = (int)((long long)ent * block_size + j);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!valid[r]) continue;
            if constexpr (DPT == 4) {
                float tmp[4];
                decode4<RD, DA, QR, QA>(rp[r], d0, lut, tmp);
                #pragma unroll
                for (int i = 0; i < 4; ++i) srow[r][d0 + i] = tmp[i];
            } else {
                #pragma unroll
                for (int i = 0; i < DPT; ++i)
                    srow[r][d0 + i] = decode_dim<RD, DA, QR, QA>(rp[r], d0 + i, lut);
            }
        }
        __syncthreads();
        if (tid < R * DR) {
            const int kk = tid / DR, d = tid % DR;
            float s = 0.f;
            for (int rr = 0; rr < RD; ++rr)
                s += srow[kk][rr] * bf2f(dkr_rot[(size_t)d * RD + rr]);
            skr[kk * DR + d] = s;
        }
        __syncthreads();
        if (tid < R * (DR / 2)) {
            const int kk = tid / (DR / 2), i = tid % (DR / 2);
            float y1 = skr[kk * DR + i], y2 = skr[kk * DR + i + DR / 2];
            if (theta > 0.f) {
                const double rs = (rope_scale != 0.f) ? (double)rope_scale : 1.0;
                const double ang = fmod((double)spos[kk] / rs * somega[i],
                                        6.283185307179586476925286766559);
                float sn, cs;
                sincosf((float)ang, &sn, &cs);
                const float t1 = y1 * cs - y2 * sn;
                const float t2 = y1 * sn + y2 * cs;
                y1 = t1; y2 = t2;
            }
            skr[kk * DR + i] = y1;
            skr[kk * DR + i + DR / 2] = y2;
        }
        __syncthreads();
        if (tid < NH * R) {
            const int hh = tid / R, kk = tid % R;
            float s = 0.f;
            for (int d = 0; d < DR; ++d) s += sqr[hh * DR + d] * skr[kk * DR + d];
            srope[hh * R + kk] = s * fsh_rot;
        }
        __syncthreads();
        __half2 sh[R][DPT / 2];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int p = 0; p < DPT / 2; ++p)
                sh[r][p] = __floats2half2_rn(srow[r][d0 + 2 * p], srow[r][d0 + 2 * p + 1]);
        #pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float acc = 0.f;
                #pragma unroll
                for (int p = 0; p < DPT / 2; ++p)
                    acc = amd_mixed_dot(qh[hh][p], sh[r][p], acc, false);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    acc += __shfl_down_sync(0xffffffffffffffffull, acc, off);
                if (lane == 0) red[warp][hh][r] = acc;
            }
        }
        __syncthreads();
        if (tid < NH * R) {
            const int hh = tid / R, r = tid % R;
            float v = 0.f;
            #pragma unroll
            for (int w = 0; w < NW; ++w) v += red[w][hh][r];
            sc[hh][r] = (r < nr && valid[r]) ? v + srope[hh * R + r] : -INFINITY;
        }
        __syncthreads();
        #pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
            float mn = ml[hh];
            #pragma unroll
            for (int r = 0; r < R; ++r) mn = fmaxf(mn, sc[hh][r]);
            const float fac = (ml[hh] == -INFINITY) ? 0.f : expf(ml[hh] - mn);
            float wsum = 0.f;
            float wr[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                wr[r] = (r < nr && sc[hh][r] != -INFINITY) ? expf(sc[hh][r] - mn) : 0.f;
                wsum += wr[r];
            }
            ll[hh] = ll[hh] * fac + wsum;
            ml[hh] = mn;
            if (has_abs) {
                #pragma unroll
                for (int i = 0; i < DPT; ++i) cbar[hh][i] *= fac;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (wr[r] == 0.f) continue;
                    const float w = wr[r];
                    #pragma unroll
                    for (int i = 0; i < DPT; ++i) cbar[hh][i] += w * srow[r][d0 + i];
                }
            }
        }
        __syncthreads();
    }
    if constexpr (CBAR) {
        /* Small-M band: keep the past cbar in C_abs space; the merge kernel sums the splits and
         * projects once per head, so raising the split count does not multiply the D_v work. */
        #pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
            float* pm = part + (((size_t)m * H + (hbase + hh)) * splits + sp) * (DA + 2);
            if (has_abs) {
                const int a0 = d0 - RD;
                #pragma unroll
                for (int i = 0; i < DPT; ++i) pm[a0 + i] = cbar[hh][i];
            }
            if (tid == 0) { pm[DA] = ml[hh]; pm[DA + 1] = ll[hh]; }
        }
    } else {
        #pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
            const int gh = (NH == 16) ? (hh / 8) : (int)blockIdx.z;
            if (has_abs) {
                #pragma unroll
                for (int i = 0; i < DPT; ++i) sfull[d0 + i] = cbar[hh][i];
            }
            __syncthreads();
            float* pm = part + (((size_t)m * H + (hbase + hh)) * splits + sp) * (HD + 2);
            if (tid < HD) {
                const uint16_t* dvr = dv0 + ((size_t)gh * HD + (size_t)tid) * DA;
                float s = 0.f;
                for (int a = 0; a < DA; a += 4) {
                    const uint2 w = *reinterpret_cast<const uint2*>(dvr + a);
                    s += sfull[RD + a] * bf2f((uint16_t)(w.x & 0xffffu));
                    s += sfull[RD + a + 1] * bf2f((uint16_t)(w.x >> 16));
                    s += sfull[RD + a + 2] * bf2f((uint16_t)(w.y & 0xffffu));
                    s += sfull[RD + a + 3] * bf2f((uint16_t)(w.y >> 16));
                }
                pm[tid] = s;
            }
            if (tid == 0) { pm[HD] = ml[hh]; pm[HD + 1] = ll[hh]; }
            __syncthreads();
        }
    }
}

/* Matrix-unit (WMMA) variant of the prefill-band absorbed shared-slot scan (the M > qfull_rows
 * band, CBAR=false): one block per (query row, KV group), 512 threads. The row's 8 absorbed query
 * heads are stored as an f16 [8, D] plane in shared; each 16-key tile is decoded into an f16
 * [16, CHUNK] window (CHUNK = D for the extreme tier, 512 for the 2048-dim tiers); every warp
 * computes a partial 16x16 score tile over a slice of the D chunks with the gfx11 f16 WMMA
 * builtin (8 heads padded to 16 rows, 16 keys as columns), and the partials are reduced to an
 * [8, 16] f32 score tile. The softmax weights are computed once by 8 threads (the scalar kernel
 * recomputed them in every thread), and cbar is accumulated from an exact f32 re-decode of the
 * thread's DPT dims (same precision as the scalar srow). The [M, H, 1, HD + 2] partial layout
 * and the final D_v projection are identical to split_multi_kernel (CBAR=false), so the same
 * combine_multi_kernel merges fresh and past. */
template <int RD, int DA, int QR, int QA>
__global__ void wmma_multi_kernel(const uint16_t* q, const uint8_t* kv, const int32_t* bt,
                                  const int32_t* seqused, const int32_t* cu, float* part,
                                  long long max_blocks, long long block_size,
                                  long long kv_blocks, long long kv_block_stride,
                                  long long kv_row_stride, int n_seq, int uqlen,
                                  const int32_t* sel, const int32_t* nsel, long long sel_pitch,
                                  const uint16_t* dkr0, const uint16_t* dkn0,
                                  const uint16_t* dv0, const float* far0, long long q_ld,
                                  float scale, float theta, float rope_scale) {
    constexpr int D = RD + DA;
    constexpr int DPT = D / 512;
    constexpr int CHUNK = (D <= 1024) ? D : 512;
    constexpr int Q4 = CHUNK / 4;
    constexpr int KSTEP = 512 / Q4;
    constexpr int NWIN = D / CHUNK;
    constexpr int NW = 16;
    /* 8-f16 (16-byte) padding keeps each uint4 row load 16-byte aligned while rotating the bank
     * of consecutive rows by 4 banks, so the 8 query rows / 16 key rows spread over all banks
     * (the natural row stride was a multiple of 128 bytes and hit one bank for every row). */
    constexpr int SBP = CHUNK + 8;
    constexpr int SQP = D + 8;
    constexpr int TPW = D / 256;   /* output dim tiles (16 dims) per warp: (D / 16) / 16 */
    constexpr int PPS = 16 + 8;    /* f16 row stride of the P and transposed V tiles */
    const int m = (int)blockIdx.x, g = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hbase = g * 8;
    int seq, qstart, qlen;
    if (cu) {
        seq = 0;
        while (seq + 1 < n_seq && cu[seq + 1] <= m) ++seq;
        qstart = cu[seq];
        qlen = cu[seq + 1] - qstart;
    } else {
        qlen = uqlen > 0 ? uqlen : 1;
        seq = m / qlen;
        qstart = seq * qlen;
    }
    long long T = (long long)seqused[seq] - qlen;
    const long long max_b = max_blocks * block_size;
    if (T < 0) T = 0;
    if (T > max_b) T = max_b;
    if (T == 0) {
        #pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            float* pm = part + ((size_t)m * H + (hbase + hh)) * (HD + 2);
            for (int a = tid; a < HD; a += 512) pm[a] = 0.f;
            if (tid == 0) { pm[HD] = -INFINITY; pm[HD + 1] = 0.f; }
        }
        return;
    }
    const int32_t* selrow = sel ? sel + (size_t)m * sel_pitch : nullptr;
    long long tmax = T;
    if (sel) {
        int n = nsel[m];
        if (n < 0) n = 0;
        if ((long long)n > sel_pitch) n = (int)sel_pitch;
        tmax = (long long)n * block_size;
    }
    const int d0 = tid * DPT;
    const bool has_abs = d0 >= RD;
    union WmTile {
        uint16_t sb[16 * SBP];
        float sfull[D];
    };
    __shared__ WmTile wt;
    __shared__ uint16_t sq[8 * SQP];
    __shared__ float spart[NW * 8 * 16];
    __shared__ uint16_t spw[16 * PPS];
    __shared__ float sc[8 * 16];
    __shared__ float sw[8 * 16];
    __shared__ float sml[8], sll[8], sfac[8];
    __shared__ float lut[256];
    __shared__ const uint8_t* srp[16];
    __shared__ int svalid[16];
    __shared__ int spos[16];
    __shared__ float srope[8 * 16];
    const uint16_t* dkr_rot = dkr0 + (size_t)g * DR * RD;
    const float fsh_rot = expf(fminf(fmaxf(far0[g], -1.5f), 1.5f)) * scale;
    const double omega_d = (theta > 0.f)
        ? pow((double)theta, -2.0 * (double)(tid & 31) / (double)DR) : 1.0;
    if (tid < 256) lut[tid] = e4m3_to_f32((uint8_t)tid);
    if (tid < 8) { sml[tid] = -INFINITY; sll[tid] = 0.f; }
    /* Absorbed query plane, rounded to f16 once per (row, head, dim). */
    {
        const float fsh = expf(fminf(fmaxf(far0[g], -1.5f), 1.5f)) * scale;
        const uint16_t* dkr = dkr0 + (size_t)g * DR * RD;
        const uint16_t* dkn = dkn0 + (size_t)g * DN * DA;
        #pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            const uint16_t* qr = q + (size_t)m * q_ld + (size_t)(hbase + hh) * HD;
            const uint16_t* qn = qr + DR;
            if (d0 < RD) {
                #pragma unroll
                for (int i = 0; i < DPT; ++i) {
                    const int r = d0 + i;
                    float s = 0.f;
                    for (int d = 0; d < DR; ++d) s += bf2f(qr[d]) * bf2f(dkr[(size_t)d * RD + r]);
                    sq[hh * SQP + r] = __half_as_ushort(__float2half_rn(s * fsh));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < DPT; ++i) {
                    const int a = d0 - RD + i;
                    float s = 0.f;
                    for (int d = 0; d < DN; ++d) s += bf2f(qn[d]) * bf2f(dkn[(size_t)d * DA + a]);
                    sq[hh * SQP + RD + a] = __half_as_ushort(__float2half_rn(s * fsh));
                }
            }
        }
    }
    constexpr int CBK = (NWIN == 1) ? TPW : 1;
    constexpr int CBH = (NWIN == 1) ? 1 : 8;
    constexpr int CBD = (NWIN == 1) ? 1 : DPT;
    float cb[CBK][4];
    #pragma unroll
    for (int k = 0; k < CBK; ++k)
        #pragma unroll
        for (int r = 0; r < 4; ++r) cb[k][r] = 0.f;
    float cbar[CBH][CBD];
    #pragma unroll
    for (int hh = 0; hh < CBH; ++hh)
        #pragma unroll
        for (int i = 0; i < CBD; ++i) cbar[hh][i] = 0.f;
    __syncthreads();
    const int32_t* btrow = bt + (size_t)seq * max_blocks;
    for (long long t0 = 0; t0 < tmax; t0 += 16) {
        if (tid < 16) {
            const long long tt = t0 + tid;
            bool ok = tt < tmax;
            int32_t ent = -1;
            long long j = 0;
            if (ok) {
                ent = selrow ? selrow[(size_t)(tt / block_size)] : (int32_t)(tt / block_size);
                j = tt % block_size;
                if (ent < 0) ok = false;
            }
            int page = -1;
            if (ok) {
                if (sel) {
                    long long v = T - (long long)ent * block_size;
                    if (v < 0) v = 0;
                    if (v > block_size) v = block_size;
                    if (j >= v) ok = false;
                }
                if (ok) {
                    page = btrow[(size_t)ent];
                    if (page < 0 || page >= kv_blocks) ok = false;
                }
            }
            svalid[tid] = ok ? 1 : 0;
            spos[tid] = ok ? (int)((long long)ent * block_size + j) : 0;
            srp[tid] = ok ? kv + (size_t)page * kv_block_stride + (size_t)j * kv_row_stride
                          : nullptr;
        }
        __syncthreads();
        v8f32 cacc = {0,0,0,0,0,0,0,0};
        for (int win = 0; win < NWIN; ++win) {
            const int dim_base = win * CHUNK;
            {
                const int g4 = tid % Q4;
                const int kstart = tid / Q4;
                const int d = dim_base + g4 * 4;
                for (int j = kstart; j < 16; j += KSTEP) {
                    const uint8_t* rp = srp[j];
                    uint16_t* dst = wt.sb + (size_t)j * SBP + g4 * 4;
                    if (rp) {
                        float tmp[4];
                        decode4<RD, DA, QR, QA>(rp, d, lut, tmp);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            dst[i] = __half_as_ushort(__float2half_rn(tmp[i]));
                    } else {
                        dst[0] = dst[1] = dst[2] = dst[3] = 0;
                    }
                }
            }
            __syncthreads();
            for (int c = warp; c < CHUNK / 16; c += NW) {
                if (win == 0 && c * 16 < RD) continue;   /* rope K is reconstructed below */
                const int row = lane & 15;
                v16i16 ai = (row < 8) ? wmma_load16(sq + (size_t)row * SQP + dim_base + c * 16)
                                      : wmma_zero16();
                v16i16 bi = wmma_load16(wt.sb + (size_t)(lane & 15) * SBP + c * 16);
                cacc = wmma_f16(ai, bi, cacc);
            }
            __syncthreads();
            if (win == 0) {
                const int key = tid >> 5, i = tid & 31;
                float k1 = 0.f, k2 = 0.f;
                for (int r = 0; r < RD; ++r) {
                    const float cv = f16_to_f32(wt.sb[(size_t)key * SBP + r]);
                    k1 += cv * bf2f(dkr_rot[(size_t)i * RD + r]);
                    k2 += cv * bf2f(dkr_rot[(size_t)(i + 32) * RD + r]);
                }
                float y1 = k1, y2 = k2;
                if (theta > 0.f) {
                    const double pos = (double)spos[key];
                    const double rs = (rope_scale != 0.f) ? (double)rope_scale : 1.0;
                    const double ang = fmod(pos / rs * omega_d, 6.283185307179586476925286766559);
                    float sn, cs;
                    sincosf((float)ang, &sn, &cs);
                    y1 = k1 * cs - k2 * sn;
                    y2 = k1 * sn + k2 * cs;
                }
                const uint16_t* qrow = q + (size_t)m * q_ld;
                #pragma unroll
                for (int hh = 0; hh < 8; ++hh) {
                    const uint16_t* qrh = qrow + (size_t)(hbase + hh) * HD;
                    float s = bf2f(qrh[i]) * y1 + bf2f(qrh[i + 32]) * y2;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        s += __shfl_down_sync(0xffffffffffffffffull, s, off);
                    if (lane == 0) srope[hh * 16 + key] = s * fsh_rot;
                }
                __syncthreads();
            }
        }
        {
            const int key = lane & 15, half = lane >> 4;
            float* sp = spart + (size_t)warp * 128;
            #pragma unroll
            for (int r = 0; r < 4; ++r) sp[(2 * r + half) * 16 + key] = cacc[r];
        }
        __syncthreads();
        if (tid < 128) {
            const int head = tid >> 4, key = tid & 15;
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < NW; ++w) s += spart[(size_t)w * 128 + head * 16 + key];
            sc[head * 16 + key] = svalid[key] ? s + srope[head * 16 + key] : -INFINITY;
        }
        __syncthreads();
        if (tid < 8) {
            const int hh = tid;
            float* scrow = sc + hh * 16;
            const float oldm = sml[hh], oldl = sll[hh];
            float tmx = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 16; ++j) tmx = fmaxf(tmx, scrow[j]);
            float newm = oldm, fac = 1.f, sum = 0.f;
            if (tmx != -INFINITY) {
                newm = fmaxf(oldm, tmx);
                fac = (oldm == -INFINITY) ? 0.f : expf(oldm - newm);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float s = scrow[j];
                    const float w = (s == -INFINITY) ? 0.f : expf(s - newm);
                    sw[hh * 16 + j] = w;
                    sum += w;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) sw[hh * 16 + j] = 0.f;
            }
            sll[hh] = oldl * fac + sum;
            sml[hh] = newm;
            sfac[hh] = fac;
        }
        __syncthreads();
        /* P x V on the matrix unit for the single-window tier (the decoded f16 key rows are
         * still in shared): P (f16, 8 heads padded to 16 rows) times the decoded rows. Each
         * warp owns TPW output tiles of 16 dims and keeps only the four live rows of each
         * 16x16 accumulator; the softmax factor rescales them before the WMMA adds the tile.
         * For the multi-window tiers the scalar cbar path was faster (its extra transposed
         * window buffer and register state cost more than the tensor-core value product saved),
         * so it stays scalar there. */
        if constexpr (NWIN == 1) {
            if (tid < 256) {
                const int row = tid >> 4, key = tid & 15;
                spw[row * PPS + key] =
                    (row < 8) ? __half_as_ushort(__float2half_rn(sw[row * 16 + key])) : 0;
            }
            __syncthreads();
            const v16i16 ai = wmma_load16(spw + (size_t)(lane & 15) * PPS);
            #pragma unroll
            for (int k = 0; k < TPW; ++k) {
                const int dim = (warp + 16 * k) * 16 + (lane & 15);
                v16i16 bi;
                #pragma unroll
                for (int e = 0; e < 16; ++e) bi[e] = (short)wt.sb[(size_t)e * SBP + dim];
                v8f32 ac = {cb[k][0], cb[k][1], cb[k][2], cb[k][3], 0, 0, 0, 0};
                #pragma unroll
                for (int r = 0; r < 4; ++r) ac[r] *= sfac[2 * r + (lane >> 4)];
                ac = wmma_f16(ai, bi, ac);
                cb[k][0] = ac[0]; cb[k][1] = ac[1]; cb[k][2] = ac[2]; cb[k][3] = ac[3];
            }
        } else if (has_abs) {
            #pragma unroll
            for (int hh = 0; hh < 8; ++hh) {
                const float fac = sfac[hh];
                #pragma unroll
                for (int i = 0; i < DPT; ++i) cbar[hh][i] *= fac;
            }
            for (int j = 0; j < 16; ++j) {
                if (!svalid[j]) continue;
                float tmp[DPT];
                if constexpr (DPT == 4) {
                    decode4<RD, DA, QR, QA>(srp[j], d0, lut, tmp);
                } else {
                    #pragma unroll
                    for (int i = 0; i < DPT; ++i)
                        tmp[i] = decode_dim<RD, DA, QR, QA>(srp[j], d0 + i, lut);
                }
                #pragma unroll
                for (int hh = 0; hh < 8; ++hh) {
                    const float w = sw[hh * 16 + j];
                    if (w != 0.f) {
                        #pragma unroll
                        for (int i = 0; i < DPT; ++i) cbar[hh][i] += w * tmp[i];
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        if constexpr (NWIN == 1) {
            const int half = hh & 1, rr = hh >> 1;
            if ((lane >> 4) == half) {
                #pragma unroll
                for (int k = 0; k < TPW; ++k) {
                    const int dim = (warp + 16 * k) * 16 + (lane & 15);
                    wt.sfull[dim] = cb[k][rr];
                }
            }
        } else if (has_abs) {
            #pragma unroll
            for (int i = 0; i < DPT; ++i) wt.sfull[d0 + i] = cbar[hh][i];
        }
        __syncthreads();
        float* pm = part + ((size_t)m * H + (hbase + hh)) * (HD + 2);
        if (tid < HD) {
            const uint16_t* dvr = dv0 + ((size_t)g * HD + (size_t)tid) * DA;
            float s = 0.f;
            for (int a = 0; a < DA; a += 4) {
                const uint2 wv = *reinterpret_cast<const uint2*>(dvr + a);
                s += wt.sfull[RD + a] * bf2f((uint16_t)(wv.x & 0xffffu));
                s += wt.sfull[RD + a + 1] * bf2f((uint16_t)(wv.x >> 16));
                s += wt.sfull[RD + a + 2] * bf2f((uint16_t)(wv.y & 0xffffu));
                s += wt.sfull[RD + a + 3] * bf2f((uint16_t)(wv.y >> 16));
            }
            pm[tid] = s;
        }
        if (tid == 0) { pm[HD] = sml[hh]; pm[HD + 1] = sll[hh]; }
        __syncthreads();
    }
}

/* Prefill specialization of the absorbed scan: both KV groups share the same latent tier row.
 * Current wmma_multi_kernel launches one CTA per (query, group), decodes the latent row twice
 * and fills only 8 of the 16 WMMA rows. This variant keeps one CTA per query, computes q_eff for
 * all 16 heads, fills all 16 WMMA rows and decodes each selected K/V tile once. The two groups
 * differ only in the q_eff projection matrices and in the final D_v projection. Decode keeps the
 * small-M split-K/cbar path; this kernel is reached only through the opt-in merge-groups gate. */
template <int RD, int DA, int QR, int QA>
__global__ void wmma_multi_merge_kernel(const uint16_t* q, const uint8_t* kv, const int32_t* bt,
                                        const int32_t* seqused, const int32_t* cu, float* part,
                                        long long max_blocks, long long block_size,
                                        long long kv_blocks, long long kv_block_stride,
                                        long long kv_row_stride, int n_seq, int uqlen,
                                        const int32_t* sel, const int32_t* nsel,
                                        long long sel_pitch, const uint16_t* dkr0,
                                        const uint16_t* dkn0, const uint16_t* dv0,
                                        const float* far0, long long q_ld, float scale,
                                        float theta, float rope_scale) {
    constexpr int D = RD + DA;
    constexpr int THR = 1024, NW = 32, DPT = D / THR;
    constexpr int CHUNK = 512, Q4 = CHUNK / 4, KSTEP = THR / Q4;
    constexpr int NWIN = D / CHUNK;
    constexpr int SBP = CHUNK + 8;
    constexpr int PPS = 16 + 8;
    static_assert(D % CHUNK == 0, "merge kernel expects 512-dim latent windows");
    const int m = (int)blockIdx.x, tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int seq, qstart, qlen;
    if (cu) {
        seq = 0;
        while (seq + 1 < n_seq && cu[seq + 1] <= m) ++seq;
        qstart = cu[seq];
        qlen = cu[seq + 1] - qstart;
    } else {
        qlen = uqlen > 0 ? uqlen : 1;
        seq = m / qlen;
        qstart = seq * qlen;
    }
    long long T = (long long)seqused[seq] - qlen;
    const long long max_b = max_blocks * block_size;
    if (T < 0) T = 0;
    if (T > max_b) T = max_b;
    if (T == 0) {
        #pragma unroll
        for (int hh = 0; hh < H; ++hh) {
            float* pm = part + ((size_t)m * H + hh) * (HD + 2);
            for (int a = tid; a < HD; a += THR) pm[a] = 0.f;
            if (tid == 0) { pm[HD] = -INFINITY; pm[HD + 1] = 0.f; }
        }
        return;
    }
    const int32_t* selrow = sel ? sel + (size_t)m * sel_pitch : nullptr;
    long long tmax = T;
    if (sel) {
        int n = nsel[m];
        if (n < 0) n = 0;
        if ((long long)n > sel_pitch) n = (int)sel_pitch;
        tmax = (long long)n * block_size;
    }
    const int d0 = tid * DPT;
    const bool has_abs = d0 >= RD;
    union WmTile {
        uint16_t sb[16 * SBP];
        float sfull[D];
    };
    __shared__ WmTile wt;
    __shared__ uint16_t sqin[H * HD];
    __shared__ float spart[NW * 16 * 16];
    __shared__ uint16_t spw[16 * PPS];
    __shared__ float sc[16 * 16];
    __shared__ float sw[16 * 16];
    __shared__ float sml[16], sll[16], sfac[16];
    __shared__ float lut[256];
    __shared__ const uint8_t* srp[16];
    __shared__ int svalid[16];
    __shared__ int spos[16];
    __shared__ float srope[16 * 16];
    const double omega_d = (theta > 0.f)
        ? pow((double)theta, -2.0 * (double)(tid & 31) / (double)DR) : 1.0;
    if (tid < 256) lut[tid] = e4m3_to_f32((uint8_t)tid);
    if (tid < 16) { sml[tid] = -INFINITY; sll[tid] = 0.f; }
    for (int idx = tid; idx < H * HD; idx += THR) sqin[idx] = q[(size_t)m * q_ld + idx];
    v16i16 qreg[NWIN];
    #pragma unroll
    for (int win = 0; win < NWIN; ++win)
        #pragma unroll
        for (int e = 0; e < 16; ++e) qreg[win][e] = 0;
    __syncthreads();
    /* q_eff for the 16 heads. Lane r of every warp owns head r for that warp's dimension tile;
     * lanes 16-31 only mirror them for the WMMA A fragment. */
    if (lane < 16) {
        const int head = lane, gh = head >> 3;
        const uint16_t* qr = sqin + (size_t)head * HD;
        const float fsh = expf(fminf(fmaxf(far0[gh], -1.5f), 1.5f)) * scale;
        const uint16_t* dkr = dkr0 + (size_t)gh * DR * RD;
        const uint16_t* dkn = dkn0 + (size_t)gh * DN * DA;
        #pragma unroll
        for (int win = 0; win < NWIN; ++win) {
            const int dim0 = win * CHUNK + warp * 16;
            float acc[16];
            #pragma unroll
            for (int o = 0; o < 16; ++o) acc[o] = 0.f;
            if (dim0 < RD) {
                for (int d = 0; d < DR; ++d) {
                    const float qv = bf2f(qr[d]);
                    #pragma unroll
                    for (int o = 0; o < 16; ++o)
                        acc[o] += qv * bf2f(dkr[(size_t)d * RD + dim0 + o]);
                }
            } else {
                const int a0 = dim0 - RD;
                for (int d = 0; d < DN; ++d) {
                    const float qv = bf2f(qr[DR + d]);
                    #pragma unroll
                    for (int o = 0; o < 16; ++o)
                        acc[o] += qv * bf2f(dkn[(size_t)d * DA + a0 + o]);
                }
            }
            #pragma unroll
            for (int o = 0; o < 16; ++o)
                qreg[win][o] = (short)__half_as_ushort(__float2half_rn(acc[o] * fsh));
        }
    }
    v8f32 pv[NWIN];
    #pragma unroll
    for (int win = 0; win < NWIN; ++win)
        #pragma unroll
        for (int r = 0; r < 8; ++r) pv[win][r] = 0.f;
    const int32_t* btrow = bt + (size_t)seq * max_blocks;
    for (long long t0 = 0; t0 < tmax; t0 += 16) {
        if (tid < 16) {
            const long long tt = t0 + tid;
            bool ok = tt < tmax;
            int32_t ent = -1;
            long long j = 0;
            if (ok) {
                ent = selrow ? selrow[(size_t)(tt / block_size)] : (int32_t)(tt / block_size);
                j = tt % block_size;
                if (ent < 0) ok = false;
            }
            int page = -1;
            if (ok) {
                if (sel) {
                    long long v = T - (long long)ent * block_size;
                    if (v < 0) v = 0;
                    if (v > block_size) v = block_size;
                    if (j >= v) ok = false;
                }
                if (ok) {
                    page = btrow[(size_t)ent];
                    if (page < 0 || page >= kv_blocks) ok = false;
                }
            }
            svalid[tid] = ok ? 1 : 0;
            spos[tid] = ok ? (int)((long long)ent * block_size + j) : 0;
            srp[tid] = ok ? kv + (size_t)page * kv_block_stride + (size_t)j * kv_row_stride
                          : nullptr;
        }
        __syncthreads();
        v8f32 cacc = {0,0,0,0,0,0,0,0};
        for (int win = 0; win < NWIN; ++win) {
            const int dim_base = win * CHUNK;
            {
                const int g4 = tid % Q4, kstart = tid / Q4;
                const int d = dim_base + g4 * 4;
                for (int j = kstart; j < 16; j += KSTEP) {
                    const uint8_t* rp = srp[j];
                    uint16_t* dst = wt.sb + (size_t)j * SBP + g4 * 4;
                    if (rp) {
                        float tmp[4];
                        decode4<RD, DA, QR, QA>(rp, d, lut, tmp);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            dst[i] = __half_as_ushort(__float2half_rn(tmp[i]));
                    } else {
                        dst[0] = dst[1] = dst[2] = dst[3] = 0;
                    }
                }
            }
            __syncthreads();
            if (!(win == 0 && warp * 16 < RD)) {
                v16i16 ai;
                #pragma unroll
                for (int e = 0; e < 16; ++e) {
                    int v = (int)(uint16_t)qreg[win][e];
                    v = __shfl_sync(0xffffffffffffffffull, v, lane & 15);
                    ai[e] = (short)v;
                }
                const v16i16 bi =
                    wmma_load16(wt.sb + (size_t)(lane & 15) * SBP + (size_t)warp * 16);
                cacc = wmma_f16(ai, bi, cacc);
            }
            __syncthreads();
            if (win == 0) {
                if (warp < 16) {
                    const int key = warp, i = lane;
                    const uint16_t* qrow = q + (size_t)m * q_ld;
                    #pragma unroll
                    for (int gp = 0; gp < 2; ++gp) {
                        const uint16_t* dkr = dkr0 + (size_t)gp * DR * RD;
                        const float fsh = expf(fminf(fmaxf(far0[gp], -1.5f), 1.5f)) * scale;
                        float k1 = 0.f, k2 = 0.f;
                        for (int r = 0; r < RD; ++r) {
                            const float cv = f16_to_f32(wt.sb[(size_t)key * SBP + r]);
                            k1 += cv * bf2f(dkr[(size_t)i * RD + r]);
                            k2 += cv * bf2f(dkr[(size_t)(i + 32) * RD + r]);
                        }
                        float y1 = k1, y2 = k2;
                        if (theta > 0.f) {
                            const double pos = (double)spos[key];
                            const double rs = (rope_scale != 0.f) ? (double)rope_scale : 1.0;
                            const double ang = fmod(pos / rs * omega_d,
                                                    6.283185307179586476925286766559);
                            float sn, cs;
                            sincosf((float)ang, &sn, &cs);
                            y1 = k1 * cs - k2 * sn;
                            y2 = k1 * sn + k2 * cs;
                        }
                        #pragma unroll
                        for (int hh = 0; hh < 8; ++hh) {
                            const int head = gp * 8 + hh;
                            const uint16_t* qrh = qrow + (size_t)head * HD;
                            float s = bf2f(qrh[i]) * y1 + bf2f(qrh[i + 32]) * y2;
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1)
                                s += __shfl_down_sync(0xffffffffffffffffull, s, off);
                            if (lane == 0) srope[head * 16 + key] = s * fsh;
                        }
                    }
                }
                __syncthreads();
            }
        }
        {
            const int key = lane & 15, half = lane >> 4;
            float* sp = spart + (size_t)warp * 256;
            #pragma unroll
            for (int r = 0; r < 8; ++r) sp[(2 * r + half) * 16 + key] = cacc[r];
        }
        __syncthreads();
        if (tid < 256) {
            const int head = tid >> 4, key = tid & 15;
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < NW; ++w) s += spart[(size_t)w * 256 + head * 16 + key];
            sc[head * 16 + key] = svalid[key] ? s + srope[head * 16 + key] : -INFINITY;
        }
        __syncthreads();
        if (tid < 16) {
            const int hh = tid;
            float* scrow = sc + hh * 16;
            const float oldm = sml[hh], oldl = sll[hh];
            float tmx = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 16; ++j) tmx = fmaxf(tmx, scrow[j]);
            float newm = oldm, fac = 1.f, sum = 0.f;
            if (tmx != -INFINITY) {
                newm = fmaxf(oldm, tmx);
                fac = (oldm == -INFINITY) ? 0.f : expf(oldm - newm);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float s = scrow[j];
                    const float w = (s == -INFINITY) ? 0.f : expf(s - newm);
                    sw[hh * 16 + j] = w;
                    sum += w;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) sw[hh * 16 + j] = 0.f;
            }
            sll[hh] = oldl * fac + sum;
            sml[hh] = newm;
            sfac[hh] = fac;
        }
        __syncthreads();
        if (tid < 256) {
            const int row = tid >> 4, key = tid & 15;
            spw[row * PPS + key] =
                __half_as_ushort(__float2half_rn(sw[row * 16 + key]));
        }
        __syncthreads();
        /* P x V on the matrix unit with all 16 rows live. The last score window is still in wt,
         * so consume it first and decode the remaining windows afterwards. */
        for (int kk = 0; kk < NWIN; ++kk) {
            const int win = (kk == 0) ? (NWIN - 1) : (kk - 1);
            if (kk > 0) {
                const int dim_base = win * CHUNK;
                const int g4 = tid % Q4, kstart = tid / Q4;
                const int d = dim_base + g4 * 4;
                for (int j = kstart; j < 16; j += KSTEP) {
                    const uint8_t* rp = srp[j];
                    uint16_t* dst = wt.sb + (size_t)j * SBP + g4 * 4;
                    if (rp) {
                        float tmp[4];
                        decode4<RD, DA, QR, QA>(rp, d, lut, tmp);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            dst[i] = __half_as_ushort(__float2half_rn(tmp[i]));
                    } else {
                        dst[0] = dst[1] = dst[2] = dst[3] = 0;
                    }
                }
                __syncthreads();
            }
            {
                const v16i16 ai = wmma_load16(spw + (size_t)(lane & 15) * PPS);
                const int dim = warp * 16 + (lane & 15);
                v16i16 bi;
                #pragma unroll
                for (int e = 0; e < 16; ++e)
                    bi[e] = (short)wt.sb[(size_t)e * SBP + dim];
                v8f32 ac = pv[win];
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    ac[r] *= sfac[2 * r + (lane >> 4)];
                pv[win] = wmma_f16(ai, bi, ac);
            }
            __syncthreads();
        }
        __syncthreads();
    }
    const int head0 = tid >> 8, hd = tid & 255;
    float pacc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int win = 0; win < NWIN; ++win) {
        {
            const int half = lane >> 4, col = lane & 15;
            float* lat = spart;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int head = 2 * r + half;
                lat[(size_t)head * CHUNK + warp * 16 + col] = pv[win][r];
            }
        }
        __syncthreads();
        const int dstart = (win * CHUNK < RD) ? (RD - win * CHUNK) : 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int head = head0 + 4 * k;
            const int gh = head >> 3;
            const uint16_t* dvr = dv0 + ((size_t)gh * HD + hd) * DA;
            const float* lat = spart + (size_t)head * CHUNK;
            float s = pacc[k];
            for (int d = dstart; d < CHUNK; d += 4) {
                const uint2 wv = *reinterpret_cast<const uint2*>(dvr + (win * CHUNK + d - RD));
                s += lat[d] * bf2f((uint16_t)(wv.x & 0xffffu));
                s += lat[d + 1] * bf2f((uint16_t)(wv.x >> 16));
                s += lat[d + 2] * bf2f((uint16_t)(wv.y & 0xffffu));
                s += lat[d + 3] * bf2f((uint16_t)(wv.y >> 16));
            }
            pacc[k] = s;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int head = head0 + 4 * k;
        part[((size_t)m * H + head) * (HD + 2) + hd] = pacc[k];
    }
    if (tid < 16) {
        float* pm = part + ((size_t)m * H + tid) * (HD + 2);
        pm[HD] = sml[tid];
        pm[HD + 1] = sll[tid];
    }
}

/* Fresh-window flash attention: the current step's own K/V rows (causal, or the verify tree's
 * spec_parent ancestry, always filtered by the QSA page selection when one is given). One block
 * per query row, one warp per query head (16 warps = 512 threads); each lane holds 8 of the 256
 * head dims. The KV head is shared by the 8 query heads of its GQA group, so the K/V rows are
 * read once per warp from L1/L2 while the reductions stay inside the warp. */
constexpr int FTHR = 512;
__global__ void fresh_multi_kernel(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                                   float* fout, float* fml, const int32_t* cu,
                                   const int32_t* spec_parent, const int32_t* sel,
                                   const int32_t* nsel, const int32_t* seqused, int n_seq,
                                   int uqlen, long long q_ld, long long k_ld, long long v_ld,
                                   float scale, long long sel_pitch, long long block_size) {
    const int m = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int h = tid >> 5, lane = tid & 31;
    const int g = h / (H / G);
    const int d0 = lane * 8;
    int seq, qstart, qlen;
    if (cu) {
        seq = 0;
        while (seq + 1 < n_seq && cu[seq + 1] <= m) ++seq;
        qstart = cu[seq];
        qlen = cu[seq + 1] - qstart;
    } else {
        qlen = uqlen > 0 ? uqlen : 1;
        seq = m / qlen;
        qstart = seq * qlen;
    }
    if (qlen > QMAX) qlen = QMAX;
    const int local = m - qstart;
    const uint16_t* qr = q + (size_t)m * q_ld + (size_t)h * HD + d0;
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = bf2f(qr[i]);
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    float mrun = -INFINITY, lrun = 0.f;
    const long long P = (long long)seqused[seq] - qlen;
    const int32_t* sr = sel ? sel + (size_t)m * sel_pitch : nullptr;
    int ns = 0;
    if (sel) {
        ns = nsel[m];
        if (ns < 0) ns = 0;
        if ((long long)ns > sel_pitch) ns = (int)sel_pitch;
    }
    for (int j = 0; j <= local; ++j) {
        bool al = true;
        if (spec_parent && spec_parent[m] != -2 && j != local) {
            al = false;
            int p = spec_parent[m];
            while (p >= 0) {
                if (p == j) { al = true; break; }
                p = spec_parent[qstart + p];
            }
        }
        if (al && sel) {
            const long long b = (P + j) / block_size;
            al = page_in_sel(sr, ns, (int32_t)b);
        }
        if (!al) continue;
        const uint16_t* kj = k + (size_t)(qstart + j) * k_ld + (size_t)g * HD + d0;
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s += qv[i] * bf2f(kj[i]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_down_sync(0xffffffffffffffffull, s, off);
        s = __shfl_sync(0xffffffffffffffffull, s, 0) * scale;
        const float mn = fmaxf(mrun, s);
        const float fac = (mrun == -INFINITY) ? 0.f : expf(mrun - mn);
        const float w = expf(s - mn);
        lrun = lrun * fac + w;
        mrun = mn;
        const uint16_t* vj = v + (size_t)(qstart + j) * v_ld + (size_t)g * HD + d0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * fac + w * bf2f(vj[i]);
    }
    float* fo = fout + ((size_t)m * H + h) * HD + d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) fo[i] = acc[i];
    if (lane == 0) {
        float* fl = fml + ((size_t)m * H + h) * 2;
        fl[0] = mrun;
        fl[1] = lrun;
    }
}

/* Matrix-unit (WMMA) fresh-window attention: the current step's own K/V rows. One block per
 * query row, 512 threads (16 warps). Scores: for each 16-key tile each KV group gets a 16x16x16
 * f16 WMMA over the 256 head dims (8 query heads padded to 16 rows), the 16 warps splitting the
 * 16 K chunks of 16 dims. P x V: each warp owns two 16x16 f32 accumulator tiles (one for each
 * KV group's 256 dims); the P weights are an f16 [16 heads, 16 keys] shared tile and the V B
 * fragment is read transposed from the decoded tile in shared. The causal / spec_parent / QSA
 * page mask, the online max/sum state and the [M,H,HD] + [M,H,2] outputs are identical to
 * fresh_multi_kernel (combine_multi_kernel merges fresh and the past partials unchanged). */
__global__ void fresh_wmma_kernel(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                                  float* fout, float* fml, const int32_t* cu,
                                  const int32_t* spec_parent, const int32_t* sel,
                                  const int32_t* nsel, const int32_t* seqused, int n_seq,
                                  int uqlen, long long q_ld, long long k_ld, long long v_ld,
                                  float scale, long long sel_pitch, long long block_size) {
    constexpr int QP = HD + 8, KP = HD + 8, VP = HD + 8, PP = 16 + 8;
    const int m = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    int seq, qstart, qlen;
    if (cu) {
        seq = 0;
        while (seq + 1 < n_seq && cu[seq + 1] <= m) ++seq;
        qstart = cu[seq];
        qlen = cu[seq + 1] - qstart;
    } else {
        qlen = uqlen > 0 ? uqlen : 1;
        seq = m / qlen;
        qstart = seq * qlen;
    }
    if (qlen > QMAX) qlen = QMAX;
    const int local = m - qstart;
    const long long P = (long long)seqused[seq] - qlen;
    const int32_t* sr = sel ? sel + (size_t)m * sel_pitch : nullptr;
    int ns = 0;
    if (sel) {
        ns = nsel[m];
        if (ns < 0) ns = 0;
        if ((long long)ns > sel_pitch) ns = (int)sel_pitch;
    }
    union FwTile {
        uint16_t sk[2 * 16 * KP];
        float spart[16 * 16 * 16];
    };
    __shared__ FwTile ut;
    __shared__ uint16_t sq[16 * QP];
    __shared__ __align__(16) uint16_t sv[2 * 16 * VP];
    __shared__ uint16_t sp[16 * PP];
    __shared__ float ssc[16 * 16];
    __shared__ float sm[16], sl[16], sfac[16];
    __shared__ int sallow[16];
    for (int idx = tid; idx < 16 * HD; idx += 512) {
        const int h = idx / HD, d = idx % HD;
        sq[h * QP + d] =
            __half_as_ushort(__float2half_rn(bf2f(q[(size_t)m * q_ld + (size_t)h * HD + d])));
    }
    if (tid < 16) { sm[tid] = -INFINITY; sl[tid] = 0.f; }
    __syncthreads();
    v8f32 acc0 = {0,0,0,0,0,0,0,0}, acc1 = {0,0,0,0,0,0,0,0};
    for (int j0 = 0; j0 <= local; j0 += 16) {
        if (tid < 16) {
            const int j = j0 + tid;
            bool al = j <= local;
            if (al) {
                if (spec_parent && spec_parent[m] != -2 && j != local) {
                    al = false;
                    int p = spec_parent[m];
                    while (p >= 0) { if (p == j) { al = true; break; } p = spec_parent[qstart + p]; }
                }
                if (al && sel) {
                    const long long pg = (P + j) / block_size;
                    al = page_in_sel(sr, ns, (int32_t)pg);
                }
            }
            sallow[tid] = al ? 1 : 0;
        }
        {
            const int g = tid >> 8;
            const int key = (tid >> 4) & 15;
            const int chunk = tid & 15;
            const int j = j0 + key;
            const bool ok = j < qlen;
            uint16_t* kd = ut.sk + (size_t)(g * 16 + key) * KP + chunk * 16;
            uint16_t* vd = sv + (size_t)(g * 16 + key) * VP + chunk * 16;
            const uint16_t* ks = ok ? k + (size_t)(qstart + j) * k_ld + (size_t)g * HD + chunk * 16
                                    : nullptr;
            const uint16_t* vs = ok ? v + (size_t)(qstart + j) * v_ld + (size_t)g * HD + chunk * 16
                                    : nullptr;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                kd[i] = ok ? __half_as_ushort(__float2half_rn(bf2f(ks[i]))) : 0;
                vd[i] = ok ? __half_as_ushort(__float2half_rn(bf2f(vs[i]))) : 0;
            }
        }
        __syncthreads();
        {
            const int c = warp;
            const int row = lane & 15, key = lane & 15, half = lane >> 4;
            v8f32 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                v16i16 ai = (row < 8)
                    ? wmma_load16(sq + (size_t)(g * 8 + row) * QP + c * 16)
                    : wmma_zero16();
                v16i16 bi = wmma_load16(ut.sk + (size_t)(g * 16 + key) * KP + c * 16);
                if (g == 0) c0 = wmma_f16(ai, bi, c0); else c1 = wmma_f16(ai, bi, c1);
            }
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                ut.spart[(size_t)(warp * 16 + (0 * 8 + 2 * r + half)) * 16 + key] = c0[r];
                ut.spart[(size_t)(warp * 16 + (1 * 8 + 2 * r + half)) * 16 + key] = c1[r];
            }
        }
        __syncthreads();
        if (tid < 256) {
            const int head = tid >> 4, key = tid & 15;
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) s += ut.spart[(size_t)(w * 16 + head) * 16 + key];
            ssc[head * 16 + key] = sallow[key] ? s * scale : -INFINITY;
        }
        __syncthreads();
        {
            const int h = warp;
            const int key = lane & 15;
            float tv = ssc[h * 16 + key];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                tv = fmaxf(tv, __shfl_xor_sync(0xffffffffull, tv, off));
            const float tmx = tv;
            const float oldm = sm[h];
            float newm = oldm, fac = 1.f, wval = 0.f;
            if (tmx != -INFINITY) {
                newm = fmaxf(oldm, tmx);
                fac = (oldm == -INFINITY) ? 0.f : expf(oldm - newm);
                const float s2 = ssc[h * 16 + key];
                wval = (s2 == -INFINITY) ? 0.f : expf(s2 - newm);
            }
            if (lane < 16) sp[h * PP + lane] = __half_as_ushort(__float2half_rn(wval));
            float wsum = wval;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                wsum += __shfl_xor_sync(0xffffffffull, wsum, off);
            if (lane == 0) { sm[h] = newm; sl[h] = sl[h] * fac + wsum; sfac[h] = fac; }
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int tile = warp + t * 16;
            const int dim = tile * 16 + (lane & 15);
            const int vg = dim >> 8, vd = dim & 255;
            v16i16 bi;
            #pragma unroll
            for (int e = 0; e < 16; ++e) bi[e] = (short)sv[(size_t)(vg * 16 + e) * VP + vd];
            v16i16 ai = wmma_load16(sp + (size_t)(lane & 15) * PP);
            v8f32 ac;
            if (t == 0) ac = acc0; else ac = acc1;
            #pragma unroll
            for (int r = 0; r < 8; ++r) ac[r] *= sfac[2 * r + (lane >> 4)];
            ac = wmma_f16(ai, bi, ac);
            if (t == 0) acc0 = ac; else acc1 = ac;
        }
        __syncthreads();
    }
    {
        const int col = lane & 15, half = lane >> 4;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int head = 2 * r + half;
            fout[((size_t)m * H + head) * HD + warp * 16 + col] = acc0[r];
        }
        #pragma unroll
        for (int r = 4; r < 8; ++r) {
            const int head = 2 * r + half;
            fout[((size_t)m * H + head) * HD + warp * 16 + col] = acc1[r];
        }
    }
    if (tid < 16) {
        float* fl = fml + ((size_t)m * H + tid) * 2;
        fl[0] = sm[tid];
        fl[1] = sl[tid];
    }
}

/* Tensor-core variant of the small-M absorbed decode/verify band: same qfull plane and
 * [M, H, splits, DA + 2] cbar partial layout as split_multi_kernel's CBAR mode (paged = 0) and
 * solokv_attn_paged's split_kernel (paged = 1), so the existing combine kernels are unchanged.
 * Scores are f16 16x16x16 WMMA (8 heads padded to 16 rows, 16 keys); cbar is a WMMA P x V in
 * the same layout as the prefill band (the single-window tier reads the f16 rows still in
 * shared; the multi-window tiers re-decode the abs dims transposed into an f16 [dims, keys]
 * window). Gated by RADIANCE_SOLOKV_WMMA_DECODE=1 (default off, to be measured). */
template <int RD, int DA, int QR, int QA>
__global__ void wmma_cbar_kernel(const float* qfull, const uint8_t* kv, const int32_t* bt,
                                 const int32_t* seqused, const int32_t* cu, float* part,
                                 long long max_blocks, long long block_size,
                                 long long kv_blocks, long long kv_block_stride,
                                 long long kv_row_stride, int splits, int d_splits, int n_seq,
                                 int uqlen,
                                 int past, int paged, const int32_t* sel, const int32_t* nsel,
                                 long long sel_pitch, int use_dp4a,
                                 const uint16_t* q, const uint16_t* dkr0, const float* far0,
                                 long long q_ld, float scale, float theta, float rope_scale) {
    constexpr int D = RD + DA;
    constexpr int DPT = D / 512;
    constexpr int CHUNK = (D <= 1024) ? D : 512;
    constexpr int Q4 = CHUNK / 4;
    constexpr int KSTEP = 512 / Q4;
    constexpr int NWIN = D / CHUNK;
    constexpr int NW = 16;
    constexpr int SBP = CHUNK + 8;
    constexpr int SQP = D + 8;
    constexpr int TPW = D / 256;
    constexpr int PPS = 16 + 8;
    constexpr int NTILES = D / 16;
    constexpr int CRB_L = QR == 0 ? RD * 2 : (QR == 1 ? RD : RD / 2);
    constexpr int CAB_L = QA == 0 ? DA * 2 : (QA == 1 ? DA : DA / 2);
    constexpr int CRSB_L = QR == 0 ? 0 : (QR == 1 ? 2 : (RD / 64) * 2);
    constexpr int OFF_CA_L = align16c(CRB_L);
    constexpr int OFF_CRS_L = align16c(OFF_CA_L + CAB_L);
    constexpr int OFF_CAS_L = align16c(OFF_CRS_L + CRSB_L);
    constexpr int NPG = DA / 64;
    const int bx = (int)blockIdx.x;
    const int sp = bx % splits, dsp = bx / splits;
    const int m = (int)blockIdx.y, g = (int)blockIdx.z;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hbase = g * 8;
    /* The PV latent dimension is tiled over d_splits contiguous groups of 16 output dims. The
     * blocks of one T split write disjoint cbar ranges into the same partial row, so the part
     * layout and both combine kernels stay unchanged; only dsp == 0 writes m/l. */
    const int tile_lo = (dsp * NTILES) / d_splits;
    const int tile_hi = ((dsp + 1) * NTILES) / d_splits;
    const int d_lo = tile_lo * 16, d_hi = tile_hi * 16;
    const int abs_lo = d_lo > RD ? d_lo : RD;
    const int abs_hi = d_hi < RD + DA ? d_hi : RD + DA;
    const int ca_lo = abs_lo - RD, ca_hi = abs_hi - RD;
    const int g_lo = ca_lo / 64, g_hi = (ca_hi + 63) / 64;
    int seq, qstart, qlen;
    long long T;
    const int32_t* btrow;
    if (paged) {
        seq = m;
        qstart = 0;
        qlen = 0;
        btrow = bt + (size_t)m * max_blocks;
        T = (long long)seqused[m] - past;
    } else {
        if (cu) {
            seq = 0;
            while (seq + 1 < n_seq && cu[seq + 1] <= m) ++seq;
            qstart = cu[seq];
            qlen = cu[seq + 1] - qstart;
        } else {
            qlen = uqlen > 0 ? uqlen : 1;
            seq = m / qlen;
            qstart = seq * qlen;
        }
        btrow = bt + (size_t)seq * max_blocks;
        T = (long long)seqused[seq] - qlen;
    }
    const long long max_b = max_blocks * block_size;
    if (T < 0) T = 0;
    if (T > max_b) T = max_b;
    const int32_t* selrow = sel ? sel + (size_t)m * sel_pitch : nullptr;
    long long tmax = T;
    if (paged) {
        if (sel) {
            int n = nsel[m];
            if (n < 0) n = 0;
            if ((long long)n > sel_pitch) n = (int)sel_pitch;
            if (n <= 0) {
                tmax = 0;
            } else {
                const int32_t bl = selrow[n - 1];
                long long v = 0;
                if (bl >= 0) {
                    v = T - (long long)bl * block_size;
                    if (v < 0) v = 0;
                    if (v > block_size) v = block_size;
                }
                tmax = (long long)(n - 1) * block_size + v;
            }
        }
    } else if (sel) {
        int n = nsel[m];
        if (n < 0) n = 0;
        if ((long long)n > sel_pitch) n = (int)sel_pitch;
        tmax = (long long)n * block_size;
    }
    constexpr int STR = DA + 2;
    if (tmax <= 0) {
        #pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            float* pm = part + (((size_t)m * H + (hbase + hh)) * splits + sp) * STR;
            for (int a = ca_lo + tid; a < ca_hi; a += 512) pm[a] = 0.f;
            if (tid == 0 && dsp == 0) { pm[DA] = -INFINITY; pm[DA + 1] = 0.f; }
        }
        return;
    }
    const int tps = (int)((tmax + splits - 1) / splits);
    const long long t_lo = (long long)sp * tps;
    const long long t_hi = ((long long)(sp + 1) * tps < tmax) ? (long long)(sp + 1) * tps : tmax;
    if (t_lo >= t_hi) {
        #pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            float* pm = part + (((size_t)m * H + (hbase + hh)) * splits + sp) * STR;
            for (int a = ca_lo + tid; a < ca_hi; a += 512) pm[a] = 0.f;
            if (tid == 0 && dsp == 0) { pm[DA] = -INFINITY; pm[DA + 1] = 0.f; }
        }
        return;
    }
    union WcTile {
        uint16_t sb[16 * SBP];
        float spf[(NWIN > 1) ? NW * 8 * 16 : 1];
    };
    __shared__ WcTile wt;
    __shared__ uint16_t sq[8 * SQP];
    __shared__ float spart[(NWIN == 1) ? NW * 8 * 16 : 1];
    __shared__ uint16_t spw[16 * PPS];
    __shared__ float sc[8 * 16];
    __shared__ float sw[8 * 16];
    __shared__ float sml[8], sll[8], sfac[8];
    __shared__ float lut[256];
    __shared__ const uint8_t* srp[16];
    __shared__ int svalid[16];
    __shared__ int spos[16];
    __shared__ float srope[8 * 16];
    __shared__ int sqp[NPG * 32], ssumq[NPG * 8];
    __shared__ float spsc[NPG * 8];
    if (tid < 256) lut[tid] = e4m3_to_f32((uint8_t)tid);
    if (tid < 8) { sml[tid] = -INFINITY; sll[tid] = 0.f; }
    for (int idx = tid; idx < 8 * D; idx += 512) {
        const int hh = idx / D, d = idx % D;
        sq[hh * SQP + d] = __half_as_ushort(
            __float2half_rn(qfull[((size_t)m * H + (hbase + hh)) * D + d]));
    }
    constexpr int CBK = (NWIN == 1) ? TPW : 1;
    constexpr int CBH = (NWIN == 1) ? 1 : 8;
    constexpr int CBD = (NWIN == 1) ? 1 : DPT;
    float cb[CBK][4];
    #pragma unroll
    for (int k = 0; k < CBK; ++k)
        #pragma unroll
        for (int r = 0; r < 4; ++r) cb[k][r] = 0.f;
    float cbar[CBH][CBD];
    #pragma unroll
    for (int hh = 0; hh < CBH; ++hh)
        #pragma unroll
        for (int i = 0; i < CBD; ++i) cbar[hh][i] = 0.f;
    __syncthreads();
    const int d0 = tid * DPT;
    const bool has_abs = d0 >= RD && d0 >= d_lo && d0 < d_hi;
    const uint16_t* qrow = q + (size_t)m * q_ld;
    const uint16_t* dkr = dkr0 + (size_t)g * DR * RD;
    const float fs = expf(fminf(fmaxf(far0[g], -1.5f), 1.5f)) * scale;
    const double omega_d = (theta > 0.f)
        ? pow((double)theta, -2.0 * (double)(tid & 31) / (double)DR) : 1.0;
    for (long long t0 = t_lo; t0 < t_hi; t0 += 16) {
        if (tid < 16) {
            const long long tt = t0 + tid;
            bool ok = tt < t_hi;
            int32_t ent = -1;
            long long j = 0;
            if (ok) {
                ent = selrow ? selrow[(size_t)(tt / block_size)] : (int32_t)(tt / block_size);
                j = tt % block_size;
                if (ent < 0) ok = false;
            }
            int page = -1;
            if (ok) {
                if (!paged && sel) {
                    long long v = T - (long long)ent * block_size;
                    if (v < 0) v = 0;
                    if (v > block_size) v = block_size;
                    if (j >= v) ok = false;
                }
                if (ok) {
                    page = btrow[(size_t)ent];
                    if (page < 0 || page >= kv_blocks) ok = false;
                }
            }
            svalid[tid] = ok ? 1 : 0;
            spos[tid] = ok ? (int)((long long)ent * block_size + j) : 0;
            srp[tid] = ok ? kv + (size_t)page * kv_block_stride + (size_t)j * kv_row_stride
                          : nullptr;
        }
        __syncthreads();
        v8f32 cacc = {0,0,0,0,0,0,0,0};
        for (int win = 0; win < NWIN; ++win) {
            const int dim_base = win * CHUNK;
            {
                const int g4 = tid % Q4;
                const int kstart = tid / Q4;
                const int d = dim_base + g4 * 4;
                for (int j = kstart; j < 16; j += KSTEP) {
                    const uint8_t* rp = srp[j];
                    uint16_t* dst = wt.sb + (size_t)j * SBP + g4 * 4;
                    if (rp) {
                        float tmp[4];
                        decode4<RD, DA, QR, QA>(rp, d, lut, tmp);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            dst[i] = __half_as_ushort(__float2half_rn(tmp[i]));
                    } else {
                        dst[0] = dst[1] = dst[2] = dst[3] = 0;
                    }
                }
            }
            __syncthreads();
            for (int c = warp; c < CHUNK / 16; c += NW) {
                if (win == 0 && c * 16 < RD) continue;   /* rope K is reconstructed below */
                const int row = lane & 15;
                const v16i16 ai = (row < 8)
                    ? wmma_load16(sq + (size_t)row * SQP + dim_base + c * 16)
                    : wmma_zero16();
                const v16i16 bi = wmma_load16(wt.sb + (size_t)(lane & 15) * SBP + c * 16);
                cacc = wmma_f16(ai, bi, cacc);
            }
            __syncthreads();
            if (win == 0) {
                /* Pre-RoPE C_rope holds the latent: reconstruct k_pre = D_k_rope C_rope (64 dims
                 * per group), rotate by the history position, and score it with the query's own
                 * rotated rope half. The pair (i, i+32) is owned by lane i of the key's warp, so
                 * the 64-dim score reduces across the warp without round-tripping through the
                 * fp16 score tile (which would overflow on large C). C_abs keeps the absorbed
                 * WMMA score above. */
                const int key = tid >> 5, i = tid & 31;
                float k1 = 0.f, k2 = 0.f;
                for (int r = 0; r < RD; ++r) {
                    const float cv = f16_to_f32(wt.sb[(size_t)key * SBP + r]);
                    k1 += cv * bf2f(dkr[(size_t)i * RD + r]);
                    k2 += cv * bf2f(dkr[(size_t)(i + 32) * RD + r]);
                }
                float y1 = k1, y2 = k2;
                if (theta > 0.f) {
                    const double pos = (double)spos[key];
                    const double rs = (rope_scale != 0.f) ? (double)rope_scale : 1.0;
                    const double ang = fmod(pos / rs * omega_d, 6.283185307179586476925286766559);
                    float sn, cs;
                    sincosf((float)ang, &sn, &cs);
                    y1 = k1 * cs - k2 * sn;
                    y2 = k1 * sn + k2 * cs;
                }
                #pragma unroll
                for (int hh = 0; hh < 8; ++hh) {
                    const uint16_t* qrh = qrow + (size_t)(hbase + hh) * HD;
                    float s = bf2f(qrh[i]) * y1 + bf2f(qrh[i + 32]) * y2;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        s += __shfl_down_sync(0xffffffffffffffffull, s, off);
                    if (lane == 0) srope[hh * 16 + key] = s * fs;
                }
                __syncthreads();
            }
        }
        {
            const int key = lane & 15, half = lane >> 4;
            if constexpr (NWIN == 1) {
                float* sp = spart + (size_t)warp * 128;
                #pragma unroll
                for (int r = 0; r < 4; ++r) sp[(2 * r + half) * 16 + key] = cacc[r];
            } else {
                float* sp = wt.spf + (size_t)warp * 128;
                #pragma unroll
                for (int r = 0; r < 4; ++r) sp[(2 * r + half) * 16 + key] = cacc[r];
            }
        }
        __syncthreads();
        if (tid < 128) {
            const int head = tid >> 4, key = tid & 15;
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < NW; ++w) {
                if constexpr (NWIN == 1)
                    s += spart[(size_t)w * 128 + head * 16 + key];
                else
                    s += wt.spf[(size_t)w * 128 + head * 16 + key];
            }
            sc[head * 16 + key] = svalid[key] ? s + srope[head * 16 + key] : -INFINITY;
        }
        __syncthreads();
        if (tid < 8) {
            const int hh = tid;
            float* scrow = sc + hh * 16;
            const float oldm = sml[hh], oldl = sll[hh];
            float tmx = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 16; ++j) tmx = fmaxf(tmx, scrow[j]);
            float newm = oldm, fac = 1.f, sum = 0.f;
            if (tmx != -INFINITY) {
                newm = fmaxf(oldm, tmx);
                fac = (oldm == -INFINITY) ? 0.f : expf(oldm - newm);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float s = scrow[j];
                    const float w = (s == -INFINITY) ? 0.f : expf(s - newm);
                    sw[hh * 16 + j] = w;
                    sum += w;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) sw[hh * 16 + j] = 0.f;
            }
            sll[hh] = oldl * fac + sum;
            sml[hh] = newm;
            sfac[hh] = fac;
        }
        __syncthreads();
        if constexpr (NWIN > 1 && QA == 2) {
            if (use_dp4a && tid >= 256) {
                const int ng = g_hi - g_lo;
                const int qidx = tid - 256;
                if (ng > 0 && qidx < ng * 8) {
                    const int gg = g_lo + qidx / 8, hh = qidx % 8;
                    float pv[16];
                    float mx = 0.f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float w = sw[hh * 16 + j];
                        float v = 0.f;
                        if (w > 0.f && svalid[j])
                            v = w * f16_to_f32(ld_u16(srp[j] + OFF_CAS_L + 2 * gg));
                        pv[j] = v;
                        mx = fmaxf(mx, v);
                    }
                    const float sc = mx > 0.f ? mx / 127.f : 0.f;
                    const float inv = sc > 0.f ? 1.f / sc : 0.f;
                    int q[4] = {0, 0, 0, 0};
                    int sq = 0;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int qi = (int)rintf(fminf(fmaxf(pv[j] * inv, 0.f), 127.f));
                        sq += qi;
                        q[j >> 2] |= qi << (8 * (j & 3));
                    }
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) sqp[(gg * 8 + hh) * 4 + k] = q[k];
                    ssumq[gg * 8 + hh] = sq;
                    spsc[gg * 8 + hh] = sc;
                }
            }
        }
        if (tid < 256) {
            const int row = tid >> 4, key = tid & 15;
            spw[row * PPS + key] =
                (row < 8) ? __half_as_ushort(__float2half_rn(sw[row * 16 + key])) : 0;
        }
        __syncthreads();
        if constexpr (NWIN == 1) {
            const v16i16 ai = wmma_load16(spw + (size_t)(lane & 15) * PPS);
            #pragma unroll
            for (int k = 0; k < TPW; ++k) {
                const int t = warp + 16 * k;
                if (t < tile_lo || t >= tile_hi) continue;
                const int dim = (warp + 16 * k) * 16 + (lane & 15);
                v16i16 bi;
                #pragma unroll
                for (int e = 0; e < 16; ++e) bi[e] = (short)wt.sb[(size_t)e * SBP + dim];
                v8f32 ac = {cb[k][0], cb[k][1], cb[k][2], cb[k][3], 0, 0, 0, 0};
                #pragma unroll
                for (int r = 0; r < 4; ++r) ac[r] *= sfac[2 * r + (lane >> 4)];
                ac = wmma_f16(ai, bi, ac);
                cb[k][0] = ac[0]; cb[k][1] = ac[1]; cb[k][2] = ac[2]; cb[k][3] = ac[3];
            }
        } else if (has_abs) {
            #pragma unroll
            for (int hh = 0; hh < 8; ++hh) {
                const float fac = sfac[hh];
                #pragma unroll
                for (int i = 0; i < DPT; ++i) cbar[hh][i] *= fac;
            }
            bool i8_done = false;
            if constexpr (NWIN > 1 && QA == 2) {
                if (use_dp4a) {
                    const int a0 = d0 - RD;
                    const int gg = a0 / 64, kk = a0 % 64;
                    const int hi = (kk >= 32) ? 4 : 0;
                    const int boff = OFF_CA_L + gg * 32 + (kk & 31);
                    int npk[4][4];
                    #pragma unroll
                    for (int j4 = 0; j4 < 4; ++j4) {
                        uint32_t y[4];
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const int j = j4 * 4 + t;
                            uint32_t v = 0;
                            if (svalid[j]) {
                                const uint32_t x =
                                    *reinterpret_cast<const uint32_t*>(srp[j] + boff);
                                v = (x >> hi) & 0x0F0F0F0Fu;
                            }
                            y[t] = v;
                        }
                        const uint32_t t0 = __builtin_amdgcn_perm(y[1], y[0], 0x05010400u);
                        const uint32_t t1 = __builtin_amdgcn_perm(y[3], y[2], 0x05010400u);
                        const uint32_t t2 = __builtin_amdgcn_perm(y[1], y[0], 0x07030602u);
                        const uint32_t t3 = __builtin_amdgcn_perm(y[3], y[2], 0x07030602u);
                        npk[0][j4] = (int)__builtin_amdgcn_perm(t1, t0, 0x05040100u);
                        npk[1][j4] = (int)__builtin_amdgcn_perm(t1, t0, 0x07060302u);
                        npk[2][j4] = (int)__builtin_amdgcn_perm(t3, t2, 0x05040100u);
                        npk[3][j4] = (int)__builtin_amdgcn_perm(t3, t2, 0x07060302u);
                    }
                    #pragma unroll
                    for (int hh = 0; hh < 8; ++hh) {
                        const int qb = (gg * 8 + hh) * 4;
                        const int q0 = sqp[qb], q1 = sqp[qb + 1];
                        const int q2 = sqp[qb + 2], q3 = sqp[qb + 3];
                        const int sumq = ssumq[gg * 8 + hh];
                        const float sc = spsc[gg * 8 + hh];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int acc = 0;
                            acc = dp4a_i8(q0, npk[i][0], acc);
                            acc = dp4a_i8(q1, npk[i][1], acc);
                            acc = dp4a_i8(q2, npk[i][2], acc);
                            acc = dp4a_i8(q3, npk[i][3], acc);
                            cbar[hh][i] += (float)(acc - 8 * sumq) * sc;
                        }
                    }
                    i8_done = true;
                }
            }
            if (!i8_done) {
                for (int j = 0; j < 16; ++j) {
                    if (!svalid[j]) continue;
                    float tmp[DPT];
                    if constexpr (DPT == 4) {
                        decode4<RD, DA, QR, QA>(srp[j], d0, lut, tmp);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < DPT; ++i)
                            tmp[i] = decode_dim<RD, DA, QR, QA>(srp[j], d0 + i, lut);
                    }
                    #pragma unroll
                    for (int hh = 0; hh < 8; ++hh) {
                        const float w = sw[hh * 16 + j];
                        if (w != 0.f) {
                            #pragma unroll
                            for (int i = 0; i < DPT; ++i) cbar[hh][i] += w * tmp[i];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        float* pm = part + (((size_t)m * H + (hbase + hh)) * splits + sp) * STR;
        if constexpr (NWIN == 1) {
            const int half = hh & 1, rr = hh >> 1;
            if ((lane >> 4) == half) {
                #pragma unroll
                for (int k = 0; k < TPW; ++k) {
                    const int dim = (warp + 16 * k) * 16 + (lane & 15);
                    if (dim >= abs_lo && dim < abs_hi) pm[dim - RD] = cb[k][rr];
                }
            }
        } else if (has_abs) {
            #pragma unroll
            for (int i = 0; i < DPT; ++i) pm[d0 - RD + i] = cbar[hh][i];
        }
        if (tid == 0 && dsp == 0) { pm[DA] = sml[hh]; pm[DA + 1] = sll[hh]; }
    }
}

/* Native-space prefill (official dual-path, prefill half). The absorbed multi kernel above
 * computes q_eff . C in the compressed D = RD + DA space; that is 4-8x the arithmetic of the
 * native HD=256 attention and is only needed for S=1 decode/MTP. For prefill chunks this pair
 * of kernels reconstructs native K/V from the shared latent rows and runs ordinary HD=256 flash
 * attention, exactly like the official Flash-QSA prefill. Step 1 reconstructs a window of past
 * positions [h0, h0+hlen) of the shared slot with the per-layer folded matrices (bf16 WMMA
 * GEMMs over 16 positions at a time); step 2 is the bf16 flash attention over that window
 * (selected + valid positions only) followed, in the final launch, by the current chunk's own
 * k/v rows with the causal / spec_parent / QSA mask. The online-softmax state (M, L and the f32
 * accumulator) lives in the multi op's fout/fml scratch across history windows; the final
 * launch writes the normalized bf16 output. */
template <int RD, int DA, int QR, int QA>
__global__ void reconstruct_kv_kernel(const uint8_t* kv, const int32_t* btrow, long long T,
                                      long long block_size, long long kv_blocks,
                                      long long kv_block_stride, long long kv_row_stride,
                                      long long h0, int hlen,
                                      const uint16_t* dkr0, const uint16_t* dkn0,
                                      const uint16_t* dv0, const float* far0,
                                      uint16_t* kout, uint16_t* vout, uint8_t* vld) {
    constexpr int KCH = 64, CBP = KCH + 8;
    const int g = (int)blockIdx.y;
    const int base = (int)blockIdx.x * 16;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ const uint8_t* srp[16];
    __shared__ int sok[16];
    __shared__ uint16_t cb[16 * CBP];
    __shared__ float lut[256];
    if (tid < 256) lut[tid] = e4m3_to_f32((uint8_t)tid);
    if (tid < 16) {
        const long long tt = h0 + base + tid;
        bool ok = tt < T;
        int page = -1;
        long long j = 0;
        if (ok) {
            const long long ent = tt / block_size;
            j = tt % block_size;
            if (ent < 0 || ent > 0x3fffffffLL) ok = false;
            else page = btrow[(size_t)ent];
            if (page < 0 || page >= kv_blocks) ok = false;
        }
        sok[tid] = ok ? 1 : 0;
        srp[tid] = ok ? kv + (size_t)page * kv_block_stride + (size_t)j * kv_row_stride : nullptr;
        if (base + tid < hlen) vld[base + tid] = ok ? 1 : 0;
    }
    __syncthreads();
    const float ef = expf(fminf(fmaxf(far0[g], -1.5f), 1.5f));
    const uint16_t* dkr = dkr0 + (size_t)g * DR * RD;
    const uint16_t* dkn = dkn0 + (size_t)g * DN * DA;
    const uint16_t* dv = dv0 + (size_t)g * HD * DA;
    const int pr = lane & 15, half = lane >> 4;
    v8f32 accK = {0,0,0,0,0,0,0,0}, accV = {0,0,0,0,0,0,0,0}, accR = {0,0,0,0,0,0,0,0};
    for (int k0 = 0; k0 < DA; k0 += KCH) {
        if (tid < 256) {
            const int pos = tid >> 4, grp = tid & 15;
            uint16_t* dst = cb + (size_t)pos * CBP + grp * 4;
            const uint8_t* rp = srp[pos];
            if (rp) {
                float tmp[4];
                decode4<RD, DA, QR, QA>(rp, RD + k0 + grp * 4, lut, tmp);
                #pragma unroll
                for (int i = 0; i < 4; ++i) dst[i] = f2bf(tmp[i]);
            } else {
                dst[0] = dst[1] = dst[2] = dst[3] = 0;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int kk = k0 + st * 16;
            const v16i16 a = wmma_load16(cb + (size_t)pr * CBP + st * 16);
            if (warp < 12) {
                const v16i16 b = wmma_load16(dkn + (size_t)(warp * 16 + (lane & 15)) * DA + kk);
                accK = wmma_bf16(a, b, accK);
            }
            {
                const v16i16 b = wmma_load16(dv + (size_t)(warp * 16 + (lane & 15)) * DA + kk);
                accV = wmma_bf16(a, b, accV);
            }
        }
        __syncthreads();
    }
    for (int r0 = 0; r0 < RD; r0 += KCH) {
        if (tid < 256) {
            const int pos = tid >> 4, grp = tid & 15;
            uint16_t* dst = cb + (size_t)pos * CBP + grp * 4;
            const uint8_t* rp = srp[pos];
            if (rp) {
                float tmp[4];
                decode4<RD, DA, QR, QA>(rp, r0 + grp * 4, lut, tmp);
                #pragma unroll
                for (int i = 0; i < 4; ++i) dst[i] = f2bf(tmp[i]);
            } else {
                dst[0] = dst[1] = dst[2] = dst[3] = 0;
            }
        }
        __syncthreads();
        if (warp < 4) {
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                const int kk = r0 + st * 16;
                const v16i16 a = wmma_load16(cb + (size_t)pr * CBP + st * 16);
                const v16i16 b = wmma_load16(dkr + (size_t)(warp * 16 + (lane & 15)) * RD + kk);
                accR = wmma_bf16(a, b, accR);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int pl = 2 * r + half;
        const int pos = base + pl;
        if (pos < hlen) {
            const int od = warp * 16 + (lane & 15);
            const bool ok = sok[pl] != 0;
            const size_t row = (size_t)pos * (G * HD) + (size_t)g * HD;
            vout[row + od] = ok ? f2bf(accV[r]) : 0;
            if (warp < 12) kout[row + DR + od] = ok ? f2bf(ef * accK[r]) : 0;
            if (warp < 4) kout[row + od] = ok ? f2bf(ef * accR[r]) : 0;
        }
    }
}

/* Two 16-position tiles per block: the per-layer D_k/D_v weight fragments are loaded once and
 * reused across both tiles, and all 512 threads decode a 32-position C tile. This halves the
 * weight B-loads and the block count relative to the 16-position kernel. */
template <int RD, int DA, int QR, int QA>
__global__ void reconstruct_kv_kernel32(const uint8_t* kv, const int32_t* btrow, long long T,
                                        long long block_size, long long kv_blocks,
                                        long long kv_block_stride, long long kv_row_stride,
                                        long long h0, int hlen,
                                        const uint16_t* dkr0, const uint16_t* dkn0,
                                        const uint16_t* dv0, const float* far0,
                                        float theta, float rope_scale,
                                        uint16_t* kout, uint16_t* vout, uint8_t* vld) {
    constexpr int KCH = 64, CBP = KCH + 8, MP = 2, NP = 16 * MP;
    const int g = (int)blockIdx.y;
    const int base = (int)blockIdx.x * NP;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ const uint8_t* srp[NP];
    __shared__ int sok[NP];
    __shared__ uint16_t cb[NP * CBP];
    __shared__ float lut[256];
    __shared__ float kr[NP * 64];
    if (tid < 256) lut[tid] = e4m3_to_f32((uint8_t)tid);
    if (tid < NP) {
        const long long tt = h0 + base + tid;
        bool ok = tt < T;
        int page = -1;
        long long j = 0;
        if (ok) {
            const long long ent = tt / block_size;
            j = tt % block_size;
            if (ent < 0 || ent > 0x3fffffffLL) ok = false;
            else page = btrow[(size_t)ent];
            if (page < 0 || page >= kv_blocks) ok = false;
        }
        sok[tid] = ok ? 1 : 0;
        srp[tid] = ok ? kv + (size_t)page * kv_block_stride + (size_t)j * kv_row_stride : nullptr;
        if (base + tid < hlen) vld[base + tid] = ok ? 1 : 0;
    }
    __syncthreads();
    const float ef = expf(fminf(fmaxf(far0[g], -1.5f), 1.5f));
    const uint16_t* dkr = dkr0 + (size_t)g * DR * RD;
    const uint16_t* dkn = dkn0 + (size_t)g * DN * DA;
    const uint16_t* dv = dv0 + (size_t)g * HD * DA;
    const int pr = lane & 15, half = lane >> 4;
    v8f32 accK[MP], accV[MP], accR[MP];
    #pragma unroll
    for (int mt = 0; mt < MP; ++mt) {
        accK[mt] = (v8f32){0,0,0,0,0,0,0,0};
        accV[mt] = (v8f32){0,0,0,0,0,0,0,0};
        accR[mt] = (v8f32){0,0,0,0,0,0,0,0};
    }
    for (int k0 = 0; k0 < DA; k0 += KCH) {
        {
            const int pos = tid >> 4, grp = tid & 15;
            uint16_t* dst = cb + (size_t)pos * CBP + grp * 4;
            const uint8_t* rp = srp[pos];
            if (rp) {
                float tmp[4];
                decode4<RD, DA, QR, QA>(rp, RD + k0 + grp * 4, lut, tmp);
                #pragma unroll
                for (int i = 0; i < 4; ++i) dst[i] = f2bf(tmp[i]);
            } else {
                dst[0] = dst[1] = dst[2] = dst[3] = 0;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int kk = k0 + st * 16;
            const v16i16 bv = wmma_load16(dv + (size_t)(warp * 16 + (lane & 15)) * DA + kk);
            v16i16 bk;
            if (warp < 12) bk = wmma_load16(dkn + (size_t)(warp * 16 + (lane & 15)) * DA + kk);
            #pragma unroll
            for (int mt = 0; mt < MP; ++mt) {
                const v16i16 a = wmma_load16(cb + (size_t)(mt * 16 + pr) * CBP + st * 16);
                if (warp < 12) accK[mt] = wmma_bf16(a, bk, accK[mt]);
                accV[mt] = wmma_bf16(a, bv, accV[mt]);
            }
        }
        __syncthreads();
    }
    for (int r0 = 0; r0 < RD; r0 += KCH) {
        {
            const int pos = tid >> 4, grp = tid & 15;
            uint16_t* dst = cb + (size_t)pos * CBP + grp * 4;
            const uint8_t* rp = srp[pos];
            if (rp) {
                float tmp[4];
                decode4<RD, DA, QR, QA>(rp, r0 + grp * 4, lut, tmp);
                #pragma unroll
                for (int i = 0; i < 4; ++i) dst[i] = f2bf(tmp[i]);
            } else {
                dst[0] = dst[1] = dst[2] = dst[3] = 0;
            }
        }
        __syncthreads();
        if (warp < 4) {
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                const int kk = r0 + st * 16;
                const v16i16 br = wmma_load16(dkr + (size_t)(warp * 16 + (lane & 15)) * RD + kk);
                #pragma unroll
                for (int mt = 0; mt < MP; ++mt) {
                    const v16i16 a = wmma_load16(cb + (size_t)(mt * 16 + pr) * CBP + st * 16);
                    accR[mt] = wmma_bf16(a, br, accR[mt]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mt = 0; mt < MP; ++mt) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int pl = 2 * r + half;
            const int od = warp * 16 + (lane & 15);
            if (warp < 4) kr[(mt * 16 + pl) * 64 + od] = ef * accR[mt][r];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < MP; ++mt) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int pl = 2 * r + half;
            const int pos = base + mt * 16 + pl;
            if (pos < hlen) {
                const int od = warp * 16 + (lane & 15);
                const bool ok = sok[mt * 16 + pl] != 0;
                const size_t row = (size_t)pos * (G * HD) + (size_t)g * HD;
                vout[row + od] = ok ? f2bf(accV[mt][r]) : 0;
                if (warp < 12) kout[row + DR + od] = ok ? f2bf(ef * accK[mt][r]) : 0;
            }
        }
    }
    /* NeoX RoPE on the reconstructed rope dims: pair i with i+32, angle pos/rope_scale *
     * theta^(-2i/64). The official E_k/D_k matrices are fitted pre-RoPE, so this rotation is
     * what turns D_k C_rope(pos) back into the key at the historical position. */
    for (int p = tid; p < NP * 32; p += 512) {
        const int pl = p >> 5, i = p & 31;
        const int pos = base + pl;
        if (pos >= hlen) continue;
        const bool ok = sok[pl] != 0;
        const size_t row = (size_t)pos * (G * HD) + (size_t)g * HD;
        if (!ok) {
            kout[row + i] = 0;
            kout[row + i + 32] = 0;
            continue;
        }
        const float x0 = kr[pl * 64 + i], x1 = kr[pl * 64 + 32 + i];
        float y0 = x0, y1 = x1;
        if (theta > 0.f) {
            /* Double-precision phase: float angles lose ~0.03 rad at 500K positions for the
             * low-frequency pairs, which corrupts long-context recall. */
            const double inv = pow((double)theta, -2.0 * (double)i / 64.0);
            const double rs = (rope_scale != 0.f) ? (double)rope_scale : 1.0;
            /* The row is window-relative, but the rotation uses the absolute history position. */
            const double apos = (double)(h0 + (long long)pos);
            const double ang = fmod(apos / rs * inv, 6.283185307179586476925286766559);
            float sn, cs;
            sincosf((float)ang, &sn, &cs);
            y0 = x0 * cs - x1 * sn;
            y1 = x0 * sn + x1 * cs;
        }
        kout[row + i] = f2bf(y0);
        kout[row + i + 32] = f2bf(y1);
    }
}

__global__ void quantize_k8_kernel(const uint16_t* ksrc, long long row_stride, int nrows,
                                   int8_t* k8, float* ksc) {
    const int row = (int)blockIdx.x;
    if (row >= nrows) return;
    const int g = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
    const uint16_t* src = ksrc + (size_t)row * row_stride + (size_t)g * HD + lane * 8;
    float v[8];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = bf2f(src[i]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffull, amax, off));
    const float sc = amax > 0.f ? amax / 127.f : 1.f;
    if (lane == 0) ksc[(size_t)row * G + g] = sc;
    const float inv = 1.f / sc;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = (int)rintf(fminf(fmaxf(v[i] * inv, -127.f), 127.f));
        k8[((size_t)row * G + g) * HD + lane * 8 + i] = (int8_t)q;
    }
}

template <bool I8>
__global__ void native_prefill_kernel(const uint16_t* q, const uint16_t* kcur,
                                      const uint16_t* vcur, const uint16_t* khist,
                                      const uint16_t* vhist, const uint8_t* hvalid, int hlen,
                                      const int8_t* kh8, const float* khsc, const int8_t* kc8,
                                      const float* kcsc,
                                      long long hbase, long long past_len, const int32_t* cu,
                                      const int32_t* spec_parent, const int32_t* sel,
                                      const int32_t* nsel, const int32_t* seqused, int n_seq,
                                      int uqlen, long long q_ld, long long k_ld, long long v_ld,
                                      float scale, long long sel_pitch, long long block_size,
                                      uint16_t* out, float* fout, float* fml, int first,
                                      int final, int target_seq, int allow_sparse) {
    constexpr int QP = HD + 8, KP = HD + 8, VP = HD + 8, PP = 16 + 8;
    constexpr int Q8P = HD + 16, K8P = HD + 16;
    const int m = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int col = lane & 15, half = lane >> 4;
    int seq, qstart, qlen;
    if (cu) {
        seq = 0;
        while (seq + 1 < n_seq && cu[seq + 1] <= m) ++seq;
        qstart = cu[seq];
        qlen = cu[seq + 1] - qstart;
    } else {
        qlen = uqlen > 0 ? uqlen : 1;
        seq = m / qlen;
        qstart = seq * qlen;
    }
    if (target_seq >= 0 && seq != target_seq) return;
    if (qlen > QMAX) qlen = QMAX;
    const int local = m - qstart;
    const long long P = (long long)seqused[seq] - qlen;
    const int32_t* sr = sel ? sel + (size_t)m * sel_pitch : nullptr;
    int ns = 0;
    if (sel) {
        ns = nsel[m];
        if (ns < 0) ns = 0;
        if ((long long)ns > sel_pitch) ns = (int)sel_pitch;
    }
    union QTile {
        uint16_t sq[16 * QP];
        int8_t q8[16 * Q8P];
    };
    __shared__ __align__(16) QTile qt;
    union NpTile {
        uint16_t sk[2 * 16 * KP];
        float spart[16 * 16 * 16];
    };
    __shared__ __align__(16) NpTile ut;
    __shared__ uint16_t sv[2 * 16 * VP];
    __shared__ uint16_t sp[16 * PP];
    __shared__ float ssc[16 * 16];
    __shared__ float sm[16], sl[16], sfac[16];
    __shared__ int sallow[16];
    __shared__ int ssel[1024], sseln;
    __shared__ float qsc8[16], ksc8[2 * 16];
    if constexpr (I8) {
        const int h = warp;
        const uint16_t* qrow = q + (size_t)m * q_ld + (size_t)h * HD + lane * 8;
        float v[8];
        float amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = bf2f(qrow[i]);
            amax = fmaxf(amax, fabsf(v[i]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffull, amax, off));
        const float sc = amax > 0.f ? amax / 127.f : 1.f;
        const float inv = 1.f / sc;
        if (lane == 0) qsc8[h] = sc;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q8 = (int)rintf(fminf(fmaxf(v[i] * inv, -127.f), 127.f));
            qt.q8[h * Q8P + lane * 8 + i] = (int8_t)q8;
        }
    } else {
        for (int idx = tid; idx < 16 * HD; idx += 512) {
            const int h = idx / HD, d = idx % HD;
            qt.sq[h * QP + d] = q[(size_t)m * q_ld + (size_t)h * HD + d];
        }
    }
    if (tid < 16) {
        if (first) { sm[tid] = -INFINITY; sl[tid] = 0.f; }
        else {
            const float* st = fml + ((size_t)m * H + tid) * 2;
            sm[tid] = st[0];
            sl[tid] = st[1];
        }
    }
    __syncthreads();
    v8f32 acc0 = {0,0,0,0,0,0,0,0}, acc1 = {0,0,0,0,0,0,0,0};
    if (!first) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int head = 2 * r + half;
            acc0[r] = fout[((size_t)m * H + head) * HD + warp * 16 + col];
            acc1[r + 4] = fout[((size_t)m * H + head + 8) * HD + warp * 16 + col];
        }
    }
    /* Sparse prefill (the official fused Flash-QSA behaviour): walk only the selected history
     * blocks. Four 4-token selected pages are packed into one 16-key WMMA tile (16/block_size
     * pages per tile), so unlike the first sparse cut the tile is fully populated and unselected
     * history is neither loaded nor multiplied. Below the QSA exactness bound sel is null and the
     * dense loop is unchanged. */
    const bool sparse_hist = allow_sparse && sel && block_size > 0 && block_size <= 16 &&
                             ns <= 1024;
    const int bsz = (int)block_size;
    const int pages_per_tile = sparse_hist ? ((16 / bsz) > 0 ? (16 / bsz) : 1) : 0;
    if (sparse_hist) {
        if (tid == 0) {
            int cnt = 0;
            for (int j = 0; j < ns; ++j) {
                const long long a = (long long)sr[j] * block_size;
                if (a >= hbase && a < hbase + hlen && a < past_len) {
                    if (cnt < 1024) ssel[cnt++] = (int)(a - hbase);
                }
            }
            sseln = cnt;
        }
        __syncthreads();
    }
    const int n_tile_iter = sparse_hist ? ((sseln + pages_per_tile - 1) / pages_per_tile)
                                        : (int)((hlen + 15) / 16);
    for (int it = 0; it < n_tile_iter; ++it) {
        const long long p0 = (long long)it * 16;
        auto keypos = [&](int key) -> long long {
            if (!sparse_hist) return p0 + key;
            const int pg = key / bsz;
            if (pg >= pages_per_tile) return -1;
            const int idx = it * pages_per_tile + pg;
            if (idx >= sseln) return -1;
            return (long long)ssel[idx] + (key - pg * bsz);
        };
        if (tid < 16) {
            const int key = (int)tid;
            const long long kp = keypos(key);
            bool al = (kp >= 0) && (kp < (long long)hlen) &&
                      (hbase + kp < past_len) && hvalid[kp] != 0;
            if (al && sel && !sparse_hist)
                al = page_in_sel(sr, ns, (int32_t)((hbase + kp) / block_size));
            sallow[key] = al ? 1 : 0;
        }
        {
            const int g = tid >> 8, key = (tid >> 4) & 15, chunk = tid & 15;
            const long long kp = keypos(key);
            const long long pli = kp;
            const bool ok = (kp >= 0) && (kp < (long long)hlen);
            uint16_t* kd = ut.sk + (size_t)(g * 16 + key) * KP + chunk * 16;
            uint16_t* vd = sv + (size_t)(g * 16 + key) * VP + chunk * 16;
            const uint16_t* ks = ok ? khist + (size_t)pli * (G * HD) + (size_t)g * HD + chunk * 16
                                    : nullptr;
            const uint16_t* vs = ok ? vhist + (size_t)pli * (G * HD) + (size_t)g * HD + chunk * 16
                                    : nullptr;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if constexpr (!I8) kd[i] = ok ? ks[i] : 0;
                vd[i] = ok ? vs[i] : 0;
            }
        }
        if constexpr (I8) {
            if (tid < 32) {
                const int g = tid >> 4, key = tid & 15;
                const long long pos = keypos(key);
                ksc8[tid] = (pos >= 0 && pos < (long long)hlen)
                                ? khsc[(size_t)pos * G + g] : 1.f;
            }
        }
        __syncthreads();
        {
            const int c = warp;
            const int row = lane & 15, key = lane & 15;
            if constexpr (I8) {
                v8i32_i8 c0i = {0,0,0,0,0,0,0,0}, c1i = {0,0,0,0,0,0,0,0};
                const long long kp8 = keypos(key);
                const int8_t* kb8 = kh8 + (size_t)(kp8 >= 0 ? kp8 : 0) * (G * HD) +
                                    (size_t)c * 16;
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    v4i32_i8 ai8 = (v4i32_i8){0,0,0,0};
                    if (row < 8) {
                        const uint4 qv = *reinterpret_cast<const uint4*>(
                            qt.q8 + (size_t)(g * 8 + row) * Q8P + c * 16);
                        ai8[0] = (int)qv.x; ai8[1] = (int)qv.y;
                        ai8[2] = (int)qv.z; ai8[3] = (int)qv.w;
                    }
                    const uint4 kv = *reinterpret_cast<const uint4*>(
                        kb8 + (size_t)g * HD);
                    v4i32_i8 bi8;
                    bi8[0] = (int)kv.x; bi8[1] = (int)kv.y;
                    bi8[2] = (int)kv.z; bi8[3] = (int)kv.w;
                    if (g == 0) c0i = wmma_i8(ai8, bi8, c0i);
                    else c1i = wmma_i8(ai8, bi8, c1i);
                }
                __syncthreads();
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    ut.spart[(size_t)(warp * 16 + (0 * 8 + 2 * r + half)) * 16 + key] =
                        (float)c0i[r];
                    ut.spart[(size_t)(warp * 16 + (1 * 8 + 2 * r + half)) * 16 + key] =
                        (float)c1i[r];
                }
            } else {
                v8f32 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const v16i16 ai = (row < 8)
                        ? wmma_load16(qt.sq + (size_t)(g * 8 + row) * QP + c * 16)
                        : wmma_zero16();
                    const v16i16 bi = wmma_load16(ut.sk + (size_t)(g * 16 + key) * KP + c * 16);
                    if (g == 0) c0 = wmma_bf16(ai, bi, c0); else c1 = wmma_bf16(ai, bi, c1);
                }
                __syncthreads();
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    ut.spart[(size_t)(warp * 16 + (0 * 8 + 2 * r + half)) * 16 + key] = c0[r];
                    ut.spart[(size_t)(warp * 16 + (1 * 8 + 2 * r + half)) * 16 + key] = c1[r];
                }
            }
        }
        __syncthreads();
        if (tid < 256) {
            const int head = tid >> 4, key = tid & 15;
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) s += ut.spart[(size_t)(w * 16 + head) * 16 + key];
            if constexpr (I8) s *= qsc8[head] * ksc8[(head >> 3) * 16 + key];
            ssc[head * 16 + key] = sallow[key] ? s * scale : -INFINITY;
        }
        __syncthreads();
        {
            const int h = warp;
            const int key = lane & 15;
            float tv = ssc[h * 16 + key];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                tv = fmaxf(tv, __shfl_xor_sync(0xffffffffull, tv, off));
            const float tmx = tv;
            const float oldm = sm[h];
            float newm = oldm, fac = 1.f, wval = 0.f;
            if (tmx != -INFINITY) {
                newm = fmaxf(oldm, tmx);
                fac = (oldm == -INFINITY) ? 0.f : expf(oldm - newm);
                const float s2 = ssc[h * 16 + key];
                wval = (s2 == -INFINITY) ? 0.f : expf(s2 - newm);
            }
            if (lane < 16) sp[h * PP + lane] = f2bf(wval);
            float wsum = wval;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                wsum += __shfl_xor_sync(0xffffffffull, wsum, off);
            if (lane == 0) { sm[h] = newm; sl[h] = sl[h] * fac + wsum; sfac[h] = fac; }
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int tile = warp + t * 16;
            const int dim = tile * 16 + col;
            const int vg = dim >> 8, vd = dim & 255;
            v16i16 bi;
            #pragma unroll
            for (int e = 0; e < 16; ++e) bi[e] = (short)sv[(size_t)(vg * 16 + e) * VP + vd];
            const v16i16 ai = wmma_load16(sp + (size_t)(lane & 15) * PP);
            v8f32 ac = (t == 0) ? acc0 : acc1;
            #pragma unroll
            for (int r = 0; r < 8; ++r) ac[r] *= sfac[2 * r + half];
            ac = wmma_bf16(ai, bi, ac);
            if (t == 0) acc0 = ac; else acc1 = ac;
        }
        __syncthreads();
    }
    if (final) {
        /* Current-chunk exact attention: apply the same QSA page sparsity and page packing as
         * the history pass. Pages are logical pages overlapping the visible current range
         * [P, P+local]; unselected current pages are not loaded or multiplied. */
        const bool sparse_cur = allow_sparse && sel && block_size > 0 && block_size <= 16 &&
                                ns <= 1024;
        if (sparse_cur) {
            if (tid == 0) {
                int cnt = 0;
                for (int jj = 0; jj < ns; ++jj) {
                    const long long pg = (long long)sr[jj];
                    const long long b0 = pg * block_size;
                    const long long b1 = b0 + block_size - 1;
                    if (b1 >= P && b0 <= P + local) {
                        if (cnt < 1024) ssel[cnt++] = (int)(b0 - P);
                    }
                }
                sseln = cnt;
            }
            __syncthreads();
        }
        const int pages_per_tile_cur = sparse_cur ? ((16 / bsz) > 0 ? (16 / bsz) : 1) : 0;
        const int n_tile_iter_cur = sparse_cur
            ? ((sseln + pages_per_tile_cur - 1) / pages_per_tile_cur)
            : (local / 16 + 1);
        for (int it = 0; it < n_tile_iter_cur; ++it) {
            const int j0 = it * 16;
            auto keypos = [&](int key) -> long long {
                if (!sparse_cur) return (long long)j0 + key;
                const int pg = key / bsz;
                if (pg >= pages_per_tile_cur) return -1;
                const int idx = it * pages_per_tile_cur + pg;
                if (idx >= sseln) return -1;
                return (long long)ssel[idx] + (key - pg * bsz);
            };
            if (tid < 16) {
                const int key = (int)tid;
                const long long jl = keypos(key);
                const int j = (int)jl;
                bool al = (jl >= 0) && (jl <= local);
                if (al) {
                    if (spec_parent && spec_parent[m] != -2 && j != local) {
                        al = false;
                        int p = spec_parent[m];
                        while (p >= 0) { if (p == j) { al = true; break; } p = spec_parent[qstart + p]; }
                    }
                    if (al && sel && !sparse_cur) {
                        const long long pg = (P + jl) / block_size;
                        al = page_in_sel(sr, ns, (int32_t)pg);
                    }
                }
                sallow[tid] = al ? 1 : 0;
            }
            {
                const int g = tid >> 8, key = (tid >> 4) & 15, chunk = tid & 15;
                const long long jl = keypos(key);
                const int j = (int)jl;
                const bool ok = (jl >= 0) && (jl < qlen);
                uint16_t* kd = ut.sk + (size_t)(g * 16 + key) * KP + chunk * 16;
                uint16_t* vd = sv + (size_t)(g * 16 + key) * VP + chunk * 16;
                const uint16_t* ks = ok
                    ? kcur + (size_t)(qstart + j) * k_ld + (size_t)g * HD + chunk * 16 : nullptr;
                const uint16_t* vs = ok
                    ? vcur + (size_t)(qstart + j) * v_ld + (size_t)g * HD + chunk * 16 : nullptr;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if constexpr (!I8) kd[i] = ok ? ks[i] : 0;
                    vd[i] = ok ? vs[i] : 0;
                }
            }
            if constexpr (I8) {
                if (tid < 32) {
                    const int g = tid >> 4, key = tid & 15;
                    const long long jl = keypos(key);
                    ksc8[tid] = (jl >= 0 && jl < qlen)
                                    ? kcsc[(size_t)jl * G + g] : 1.f;
                }
            }
            __syncthreads();
            {
                const int c = warp;
                const int row = lane & 15, key = lane & 15;
            if constexpr (I8) {
                v8i32_i8 c0i = {0,0,0,0,0,0,0,0}, c1i = {0,0,0,0,0,0,0,0};
                const long long jl = keypos(key);
                const int8_t* kb8 = kc8 + (size_t)(jl >= 0 ? jl : 0) * (G * HD) +
                                    (size_t)c * 16;
                    #pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        v4i32_i8 ai8 = (v4i32_i8){0,0,0,0};
                        if (row < 8) {
                            const uint4 qv = *reinterpret_cast<const uint4*>(
                                qt.q8 + (size_t)(g * 8 + row) * Q8P + c * 16);
                            ai8[0] = (int)qv.x; ai8[1] = (int)qv.y;
                            ai8[2] = (int)qv.z; ai8[3] = (int)qv.w;
                        }
                        const uint4 kv = *reinterpret_cast<const uint4*>(
                            kb8 + (size_t)g * HD);
                        v4i32_i8 bi8;
                        bi8[0] = (int)kv.x; bi8[1] = (int)kv.y;
                        bi8[2] = (int)kv.z; bi8[3] = (int)kv.w;
                        if (g == 0) c0i = wmma_i8(ai8, bi8, c0i);
                        else c1i = wmma_i8(ai8, bi8, c1i);
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        ut.spart[(size_t)(warp * 16 + (0 * 8 + 2 * r + half)) * 16 + key] =
                            (float)c0i[r];
                        ut.spart[(size_t)(warp * 16 + (1 * 8 + 2 * r + half)) * 16 + key] =
                            (float)c1i[r];
                    }
                } else {
                    v8f32 c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
                    #pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const v16i16 ai = (row < 8)
                            ? wmma_load16(qt.sq + (size_t)(g * 8 + row) * QP + c * 16)
                            : wmma_zero16();
                        const v16i16 bi = wmma_load16(ut.sk + (size_t)(g * 16 + key) * KP + c * 16);
                        if (g == 0) c0 = wmma_bf16(ai, bi, c0); else c1 = wmma_bf16(ai, bi, c1);
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        ut.spart[(size_t)(warp * 16 + (0 * 8 + 2 * r + half)) * 16 + key] = c0[r];
                        ut.spart[(size_t)(warp * 16 + (1 * 8 + 2 * r + half)) * 16 + key] = c1[r];
                    }
                }
            }
            __syncthreads();
            if (tid < 256) {
                const int head = tid >> 4, key = tid & 15;
                float s = 0.f;
                #pragma unroll
                for (int w = 0; w < 16; ++w) s += ut.spart[(size_t)(w * 16 + head) * 16 + key];
                if constexpr (I8) s *= qsc8[head] * ksc8[(head >> 3) * 16 + key];
                ssc[head * 16 + key] = sallow[key] ? s * scale : -INFINITY;
            }
            __syncthreads();
            {
                const int h = warp;
                const int key = lane & 15;
                float tv = ssc[h * 16 + key];
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1)
                    tv = fmaxf(tv, __shfl_xor_sync(0xffffffffull, tv, off));
                const float tmx = tv;
                const float oldm = sm[h];
                float newm = oldm, fac = 1.f, wval = 0.f;
                if (tmx != -INFINITY) {
                    newm = fmaxf(oldm, tmx);
                    fac = (oldm == -INFINITY) ? 0.f : expf(oldm - newm);
                    const float s2 = ssc[h * 16 + key];
                    wval = (s2 == -INFINITY) ? 0.f : expf(s2 - newm);
                }
                if (lane < 16) sp[h * PP + lane] = f2bf(wval);
                float wsum = wval;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1)
                    wsum += __shfl_xor_sync(0xffffffffull, wsum, off);
                if (lane == 0) { sm[h] = newm; sl[h] = sl[h] * fac + wsum; sfac[h] = fac; }
            }
            __syncthreads();
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int tile = warp + t * 16;
                const int dim = tile * 16 + col;
                const int vg = dim >> 8, vd = dim & 255;
                v16i16 bi;
                #pragma unroll
                for (int e = 0; e < 16; ++e) bi[e] = (short)sv[(size_t)(vg * 16 + e) * VP + vd];
                const v16i16 ai = wmma_load16(sp + (size_t)(lane & 15) * PP);
                v8f32 ac = (t == 0) ? acc0 : acc1;
                #pragma unroll
                for (int r = 0; r < 8; ++r) ac[r] *= sfac[2 * r + half];
                ac = wmma_bf16(ai, bi, ac);
                if (t == 0) acc0 = ac; else acc1 = ac;
            }
            __syncthreads();
        }
    }
    if (final) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int head = 2 * r + half;
            const float l = sl[head];
            out[((size_t)m * H + head) * HD + warp * 16 + col] = f2bf(l > 0.f ? acc0[r] / l : 0.f);
            const int head2 = 2 * (r + 4) + half;
            const float l2 = sl[head2];
            out[((size_t)m * H + head2) * HD + warp * 16 + col] =
                f2bf(l2 > 0.f ? acc1[r + 4] / l2 : 0.f);
        }
    } else {
        if (tid < 16) {
            float* st = fml + ((size_t)m * H + tid) * 2;
            st[0] = sm[tid];
            st[1] = sl[tid];
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int head = 2 * r + half;
            fout[((size_t)m * H + head) * HD + warp * 16 + col] = acc0[r];
            const int head2 = 2 * (r + 4) + half;
            fout[((size_t)m * H + head2) * HD + warp * 16 + col] = acc1[r + 4];
        }
    }
}

/* Paired-query history pass. Two adjacent query tokens share one block and one loaded K/V
 * tile, filling all 16 rows of the bf16 WMMA (rows 0-7 = query 0's 8 heads of KV group g,
 * rows 8-15 = query 1's heads of the same group). The two QSA page lists are merged into a
 * union; bit 0/1 of sselm selects which query attends to each page. K/V is loaded once per
 * union tile and group instead of once per query. Only the history window (final == 0) is
 * served here; the current-chunk pass remains the single-query kernel, and its fout/fml
 * layout is preserved exactly. This kernel requires n_seq == 1, sel/nsel non-null, and a
 * page size in [1, 16]; the host falls back to native_prefill_kernel otherwise. */
__global__ void paired_history_prefill_kernel(const uint16_t* q, const uint16_t* khist,
                                              const uint16_t* vhist, const uint8_t* hvalid,
                                              int hlen, long long hbase, long long past_len,
                                              const int32_t* sel, const int32_t* nsel, int M,
                                              long long q_ld, float scale,
                                              long long sel_pitch, long long block_size,
                                              float* fout, float* fml, int first) {
    constexpr int QP = HD + 8, KP = HD + 8, VP = HD + 8, PP = 16 + 8;
    constexpr int SELCAP = 1032;
    const int m0 = (int)blockIdx.x * 2, m1 = m0 + 1;
    const bool q1_ok = m1 < M;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int col = lane & 15, half = lane >> 4;
    const int bsz = (int)block_size;
    __shared__ __align__(16) uint16_t sq[2 * 16 * QP];
    __shared__ __align__(16) uint16_t sk1[16 * KP];
    __shared__ __align__(16) uint16_t sv1[16 * VP];
    __shared__ __align__(16) float spart[16 * 16 * 16];
    __shared__ float ssc[16 * 16];
    __shared__ uint16_t sp[16 * PP];
    __shared__ float sm[2][16], sl[2][16], sfac[2][16];
    __shared__ int sallow[2][16];
    __shared__ int ssel[SELCAP], sselm[SELCAP], sseln, sseln0;

    const int32_t* sr0 = sel + (size_t)m0 * sel_pitch;
    int n0 = nsel[m0];
    if (n0 < 0) n0 = 0;
    if ((long long)n0 > sel_pitch) n0 = (int)sel_pitch;
    const int32_t* sr1 = q1_ok ? sel + (size_t)m1 * sel_pitch : nullptr;
    int n1 = q1_ok ? nsel[m1] : 0;
    if (n1 < 0) n1 = 0;
    if ((long long)n1 > sel_pitch) n1 = (int)sel_pitch;

    /* Merge the two (possibly unsorted) selected page lists. QSA selection is a radix select,
     * not a sort, so do not rely on page order. Query 0's pages are compacted serially (at
     * most topk+1 entries); query 1's entries are deduplicated against them in parallel. */
    if (tid == 0) {
        int cnt = 0;
        for (int j = 0; j < n0; ++j) {
            const long long a = (long long)sr0[j] * block_size;
            if (a >= hbase && a < hbase + hlen && a < past_len && cnt < SELCAP) {
                ssel[cnt] = (int)(a - hbase);
                sselm[cnt] = 1;
                ++cnt;
            }
        }
        sseln0 = cnt;
        sseln = cnt;
    }
    __syncthreads();
    if (q1_ok) {
        for (int j = tid; j < n1; j += 512) {
            const long long a = (long long)sr1[j] * block_size;
            if (a < hbase || a >= hbase + hlen || a >= past_len) continue;
            const int off = (int)(a - hbase);
            int found = -1;
            for (int i = 0; i < sseln0; ++i) {
                if (ssel[i] == off) { found = i; break; }
            }
            if (found >= 0) {
                atomicOr(&sselm[found], 2);
            } else {
                const int slot = atomicAdd(&sseln, 1);
                if (slot < SELCAP) {
                    ssel[slot] = off;
                    sselm[slot] = 2;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0 && sseln > SELCAP) sseln = SELCAP;
    __syncthreads();

    for (int idx = tid; idx < 2 * 16 * HD; idx += 512) {
        const int qq = idx / (16 * HD), r = idx % (16 * HD);
        const int h = r / HD, d = r % HD, mq = m0 + qq;
        sq[(size_t)(qq * 16 + h) * QP + d] =
            (mq < M) ? q[(size_t)mq * q_ld + (size_t)h * HD + d] : (uint16_t)0;
    }
    if (tid < 32) {
        const int qq = tid >> 4, h = tid & 15, mq = m0 + qq;
        if (first || mq >= M) {
            sm[qq][h] = -INFINITY;
            sl[qq][h] = 0.f;
        } else {
            const float* st = fml + ((size_t)mq * H + h) * 2;
            sm[qq][h] = st[0];
            sl[qq][h] = st[1];
        }
        sfac[qq][h] = 1.f;
    }
    __syncthreads();
    v8f32 acc[2];
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        acc[g] = (v8f32){0,0,0,0,0,0,0,0};
        if (!first) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = 2 * r + half, qq = row >> 3, hh = row & 7, mq = m0 + qq;
                if (mq < M) {
                    acc[g][r] = fout[((size_t)mq * H + (g * 8 + hh)) * HD +
                                     warp * 16 + col];
                }
            }
        }
    }

    const int pages_per_tile = (16 / bsz) > 0 ? (16 / bsz) : 1;
    const int n_tile_iter = (sseln + pages_per_tile - 1) / pages_per_tile;
    for (int it = 0; it < n_tile_iter; ++it) {
        if (tid < 16) {
            const int key = (int)tid;
            const int pg = key / bsz, idx = it * pages_per_tile + pg;
            long long kp = -1;
            if (pg < pages_per_tile && idx < sseln)
                kp = (long long)ssel[idx] + (key - pg * bsz);
            const bool valid = kp >= 0 && kp < (long long)hlen &&
                               (hbase + kp < past_len) && hvalid[kp] != 0;
            const int mk = (pg < pages_per_tile && idx < sseln) ? sselm[idx] : 0;
            sallow[0][key] = (valid && (mk & 1)) ? 1 : 0;
            sallow[1][key] = (q1_ok && valid && (mk & 2)) ? 1 : 0;
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            {
                const int key = tid >> 5, seg = tid & 31;
                const int pg = key / bsz, idx = it * pages_per_tile + pg;
                long long kp = -1;
                if (pg < pages_per_tile && idx < sseln)
                    kp = (long long)ssel[idx] + (key - pg * bsz);
                const bool ok = kp >= 0 && kp < (long long)hlen;
                const uint16_t* ks = ok
                    ? khist + (size_t)kp * (G * HD) + (size_t)g * HD + seg * 8 : nullptr;
                const uint16_t* vs = ok
                    ? vhist + (size_t)kp * (G * HD) + (size_t)g * HD + seg * 8 : nullptr;
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                const uint4 kv = ok ? *reinterpret_cast<const uint4*>(ks) : z4;
                const uint4 vv = ok ? *reinterpret_cast<const uint4*>(vs) : z4;
                *reinterpret_cast<uint4*>(sk1 + (size_t)key * KP + seg * 8) = kv;
                *reinterpret_cast<uint4*>(sv1 + (size_t)key * VP + seg * 8) = vv;
            }
            __syncthreads();
            {
                const int c = warp, row = lane & 15, key = lane & 15;
                const int qq = row >> 3, hh = row & 7;
                const v16i16 ai = wmma_load16(
                    sq + (size_t)(qq * 16 + g * 8 + hh) * QP + c * 16);
                const v16i16 bi = wmma_load16(sk1 + (size_t)key * KP + c * 16);
                const v8f32 cv = wmma_bf16(ai, bi, (v8f32){0,0,0,0,0,0,0,0});
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int orow = 2 * r + half;
                    spart[(size_t)(warp * 16 + orow) * 16 + key] = cv[r];
                }
            }
            __syncthreads();
            if (tid < 256) {
                const int row = tid >> 4, key = tid & 15, qq = row >> 3;
                float s = 0.f;
                #pragma unroll
                for (int w = 0; w < 16; ++w)
                    s += spart[(size_t)(w * 16 + row) * 16 + key];
                ssc[row * 16 + key] = sallow[qq][key] ? s * scale : -INFINITY;
            }
            __syncthreads();
            {
                const int row = warp, qq = row >> 3, hh = row & 7, key = lane & 15;
                float tv = ssc[row * 16 + key];
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1)
                    tv = fmaxf(tv, __shfl_xor_sync(0xffffffffull, tv, off));
                const float tmx = tv;
                const float oldm = sm[qq][hh];
                float newm = oldm, fac = 1.f, wval = 0.f;
                if (tmx != -INFINITY) {
                    newm = fmaxf(oldm, tmx);
                    fac = (oldm == -INFINITY) ? 0.f : expf(oldm - newm);
                    const float s2 = ssc[row * 16 + key];
                    wval = (s2 == -INFINITY) ? 0.f : expf(s2 - newm);
                }
                if (lane < 16) sp[row * PP + lane] = f2bf(wval);
                float wsum = wval;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1)
                    wsum += __shfl_xor_sync(0xffffffffull, wsum, off);
                if (lane == 0) {
                    const int head = g * 8 + hh;
                    sm[qq][head] = newm;
                    sl[qq][head] = sl[qq][head] * fac + wsum;
                    sfac[qq][head] = fac;
                }
            }
            __syncthreads();
            {
                /* One 16-column tile per warp covers all 256 output dims of this KV group.
                 * The old single-query kernel needed two tiles because it carried both KV
                 * groups in two accumulators; here each group fills a full 16-head tile. */
                const int vd = warp * 16 + col;
                v16i16 bi;
                #pragma unroll
                for (int e = 0; e < 16; ++e) bi[e] = (short)sv1[(size_t)e * VP + vd];
                const v16i16 ai = wmma_load16(sp + (size_t)(lane & 15) * PP);
                v8f32 ac = acc[g];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = 2 * r + half, qq = row >> 3, hh = row & 7;
                    ac[r] *= sfac[qq][g * 8 + hh];
                }
                ac = wmma_bf16(ai, bi, ac);
                acc[g] = ac;
            }
            __syncthreads();
        }
    }

    if (tid < 32) {
        const int qq = tid >> 4, h = tid & 15, mq = m0 + qq;
        if (mq < M) {
            float* st = fml + ((size_t)mq * H + h) * 2;
            st[0] = sm[qq][h];
            st[1] = sl[qq][h];
        }
    }
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = 2 * r + half, qq = row >> 3, hh = row & 7, mq = m0 + qq;
            if (mq < M)
                fout[((size_t)mq * H + (g * 8 + hh)) * HD + warp * 16 + col] = acc[g][r];
        }
    }
}

__global__ void combine_multi_kernel(const float* part, const float* fout, const float* fml,
                                     uint16_t* out, int splits) {
    const int m = (int)blockIdx.x, h = (int)blockIdx.y, tid = (int)threadIdx.x;
    __shared__ float w_s[64];
    __shared__ float w_c, s_inv;
    const float* base = part + ((size_t)m * H + h) * splits * (HD + 2);
    if (tid == 0) {
        const float mc = fml[((size_t)m * H + h) * 2];
        const float lc = fml[((size_t)m * H + h) * 2 + 1];
        float mx = mc;
        for (int s = 0; s < splits; ++s) mx = fmaxf(mx, base[(size_t)s * (HD + 2) + HD]);
        if (mx == -INFINITY) {
            for (int s = 0; s < splits; ++s) w_s[s] = 0.f;
            w_c = 0.f;
            s_inv = 0.f;
        } else {
            float L = 0.f;
            w_c = (mc == -INFINITY) ? 0.f : expf(mc - mx);
            if (mc != -INFINITY) L += w_c * lc;
            for (int s = 0; s < splits; ++s) {
                const float ms = base[(size_t)s * (HD + 2) + HD];
                const float ws = (ms == -INFINITY) ? 0.f : expf(ms - mx);
                w_s[s] = ws;
                L += ws * base[(size_t)s * (HD + 2) + HD + 1];
            }
            s_inv = (L > 0.f) ? 1.f / L : 0.f;
        }
    }
    __syncthreads();
    if (tid < HD) {
        float acc = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float ws = w_s[s];
            if (ws != 0.f) acc += ws * base[(size_t)s * (HD + 2) + tid];
        }
        if (w_c != 0.f) acc += w_c * fout[((size_t)m * H + h) * HD + tid];
        out[((size_t)m * H + h) * HD + tid] = f2bf(acc * s_inv);
    }
}

/* Merge cbar-space past partials and the fresh-window result for the small-M band. */
template <int DA>
__global__ void combine_multi_cbar_kernel(const float* part, const float* fout, const float* fml,
                                          const uint16_t* dv0, uint16_t* out, int splits) {
    const int m = (int)blockIdx.x, h = (int)blockIdx.y, tid = (int)threadIdx.x;
    const int g = h / (H / G);
    __shared__ float w_s[64];
    __shared__ float w_c, s_inv;
    __shared__ float cbar[DA];
    const float* base0 = part + ((size_t)m * H + h) * splits * (DA + 2);
    if (tid == 0) {
        const float mc = fml[((size_t)m * H + h) * 2];
        const float lc = fml[((size_t)m * H + h) * 2 + 1];
        float mx = mc;
        for (int s = 0; s < splits; ++s) mx = fmaxf(mx, base0[(size_t)s * (DA + 2) + DA]);
        if (mx == -INFINITY) {
            for (int s = 0; s < splits; ++s) w_s[s] = 0.f;
            w_c = 0.f;
            s_inv = 0.f;
        } else {
            float L = 0.f;
            w_c = (mc == -INFINITY) ? 0.f : expf(mc - mx);
            if (mc != -INFINITY) L += w_c * lc;
            for (int s = 0; s < splits; ++s) {
                const float ms = base0[(size_t)s * (DA + 2) + DA];
                const float ws = (ms == -INFINITY) ? 0.f : expf(ms - mx);
                w_s[s] = ws;
                L += ws * base0[(size_t)s * (DA + 2) + DA + 1];
            }
            s_inv = (L > 0.f) ? 1.f / L : 0.f;
        }
    }
    __syncthreads();
    for (int a = tid; a < DA; a += NTHR) {
        float acc = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float ws = w_s[s];
            if (ws != 0.f) acc += ws * base0[(size_t)s * (DA + 2) + a];
        }
        cbar[a] = acc;
    }
    __syncthreads();
    if (tid < HD) {
        const uint16_t* dvr = dv0 + ((size_t)g * HD + (size_t)tid) * DA;
        float s = 0.f;
        for (int a = 0; a < DA; a += 4) {
            const uint2 w = *reinterpret_cast<const uint2*>(dvr + a);
            s += cbar[a] * bf2f((uint16_t)(w.x & 0xffffu));
            s += cbar[a + 1] * bf2f((uint16_t)(w.x >> 16));
            s += cbar[a + 2] * bf2f((uint16_t)(w.y & 0xffffu));
            s += cbar[a + 3] * bf2f((uint16_t)(w.y >> 16));
        }
        if (w_c != 0.f) s += w_c * fout[((size_t)m * H + h) * HD + tid];
        out[((size_t)m * H + h) * HD + tid] = f2bf(s * s_inv);
    }
}

/* Tensor-core version of the small-M CBAR merge: one block per (row, KV group), 16 warps.
 * The eight query heads of the group are combined over the T splits into a bf16 [8, DA] tile,
 * then one 16x16x16 bf16 WMMA pass over DA projects all eight heads to the 256 native output
 * dims (warp w owns output dims w*16..w*16+15). The fresh-window m/l pair is folded into the
 * per-head softmax weights exactly as in combine_multi_cbar_kernel. */
template <int DA>
__global__ void combine_multi_cbar_wmma_kernel(const float* part, const float* fout,
                                               const float* fml, const uint16_t* dv0,
                                               uint16_t* out, int splits) {
    constexpr int SDA = ((DA + 15) / 16) * 16;
    const int m = (int)blockIdx.x, g = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, half = lane >> 4;
    __shared__ float s_ws[8][64];
    __shared__ float s_wc[8], s_inv[8];
    __shared__ uint16_t sC[8 * SDA];
    if (tid < 8) {
        const int hh = tid, h = g * 8 + hh;
        const float* base0 = part + ((size_t)m * H + h) * splits * (DA + 2);
        const float mc = fml[((size_t)m * H + h) * 2];
        const float lc = fml[((size_t)m * H + h) * 2 + 1];
        float mx = mc;
        for (int s = 0; s < splits; ++s) mx = fmaxf(mx, base0[(size_t)s * (DA + 2) + DA]);
        if (mx == -INFINITY) {
            for (int s = 0; s < splits; ++s) s_ws[hh][s] = 0.f;
            s_wc[hh] = 0.f;
            s_inv[hh] = 0.f;
        } else {
            float L = 0.f;
            const float wc = (mc == -INFINITY) ? 0.f : expf(mc - mx);
            if (mc != -INFINITY) L += wc * lc;
            for (int s = 0; s < splits; ++s) {
                const float ms = base0[(size_t)s * (DA + 2) + DA];
                const float ws = (ms == -INFINITY) ? 0.f : expf(ms - mx);
                s_ws[hh][s] = ws;
                L += ws * base0[(size_t)s * (DA + 2) + DA + 1];
            }
            s_wc[hh] = wc;
            s_inv[hh] = (L > 0.f) ? 1.f / L : 0.f;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < 8 * DA; idx += 512) {
        const int hh = idx / DA, a = idx % DA;
        const float* base = part + ((size_t)m * H + (g * 8 + hh)) * splits * (DA + 2);
        float acc = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float ws = s_ws[hh][s];
            if (ws != 0.f) acc += ws * base[(size_t)s * (DA + 2) + a];
        }
        sC[hh * SDA + a] = __half_as_ushort(__float2half_rn(acc));
    }
    __syncthreads();
    v8f32 ac = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll 1
    for (int k = 0; k < DA; k += 16) {
        const int row = lane & 15;
        const v16i16 ai = (row < 8) ? wmma_load16(sC + row * SDA + k) : wmma_zero16();
        v16i16 bi;
        const uint16_t* dvr = dv0 + ((size_t)g * HD + warp * 16 + (lane & 15)) * DA + k;
        #pragma unroll
        for (int e = 0; e < 16; ++e)
            bi[e] = (short)__half_as_ushort(__float2half_rn(bf2f(dvr[e])));
        ac = wmma_f16(ai, bi, ac);
    }
    const int dim = warp * 16 + (lane & 15);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int hh = 2 * r + half;
        float s = ac[r];
        if (s_wc[hh] != 0.f) s += s_wc[hh] * fout[((size_t)m * H + g * 8 + hh) * HD + dim];
        out[((size_t)m * H + g * 8 + hh) * HD + dim] = f2bf(s * s_inv[hh]);
    }
}

/* Multi-row verify combine, opt-in (RADIANCE_SOLOKV_WMMA_COMBINE_VERIFY=1):
 * kernel 1 merges the T-split cbar partials once into f32 rows in the qfull scratch;
 * kernel 2 runs the D_v projection on f16 WMMA, splitting each f32 cbar value into a
 * hi+lo f16 pair (two WMMAs) so the verify precision stays close to the scalar f32 path
 * while D_v is read once per 16-head row tile instead of once per (row, head). */
template <int DA>
__global__ void combine_merge_cbar_kernel(const float* part, const float* fml,
                                          float* merged, int splits) {
    const int m = (int)blockIdx.x, h = (int)blockIdx.y, tid = (int)threadIdx.x;
    __shared__ float w_s[64];
    const float* base0 = part + ((size_t)m * H + h) * splits * (DA + 2);
    if (tid == 0) {
        float mx = fml[((size_t)m * H + h) * 2];
        for (int s = 0; s < splits; ++s) mx = fmaxf(mx, base0[(size_t)s * (DA + 2) + DA]);
        for (int s = 0; s < splits; ++s) {
            const float ms = base0[(size_t)s * (DA + 2) + DA];
            w_s[s] = (mx == -INFINITY || ms == -INFINITY) ? 0.f : expf(ms - mx);
        }
    }
    __syncthreads();
    float* dst = merged + ((size_t)m * H + h) * DA;
    for (int a = tid; a < DA; a += 512) {
        float acc = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float ws = w_s[s];
            if (ws != 0.f) acc += ws * base0[(size_t)s * (DA + 2) + a];
        }
        dst[a] = acc;
    }
}

template <int DA>
__global__ void combine_multi_cbar_wmma_proj_kernel(const float* merged, const float* fout,
                                                    const float* fml, const float* part,
                                                    const uint16_t* dv0, uint16_t* out,
                                                    int splits, int rows_m) {
    const int db = (int)blockIdx.x, rt = (int)blockIdx.y, g = (int)blockIdx.z;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, half = lane >> 4;
    const int dim = db * 32 + warp * 16 + (lane & 15);
    __shared__ float s_wc[16], s_inv[16];
    if (tid < 16) {
        const int gm = rt * 16 + tid;
        if (gm < rows_m * 8) {
            const int m = gm >> 3, hh = gm & 7, h = g * 8 + hh;
            const float* base0 = part + ((size_t)m * H + h) * splits * (DA + 2);
            const float mc = fml[((size_t)m * H + h) * 2];
            const float lc = fml[((size_t)m * H + h) * 2 + 1];
            float mx = mc;
            for (int s = 0; s < splits; ++s) mx = fmaxf(mx, base0[(size_t)s * (DA + 2) + DA]);
            if (mx == -INFINITY) {
                s_wc[tid] = 0.f;
                s_inv[tid] = 0.f;
            } else {
                float L = 0.f;
                const float wc = (mc == -INFINITY) ? 0.f : expf(mc - mx);
                if (mc != -INFINITY) L += wc * lc;
                for (int s = 0; s < splits; ++s) {
                    const float ms = base0[(size_t)s * (DA + 2) + DA];
                    const float ws = (ms == -INFINITY) ? 0.f : expf(ms - mx);
                    L += ws * base0[(size_t)s * (DA + 2) + DA + 1];
                }
                s_wc[tid] = wc;
                s_inv[tid] = (L > 0.f) ? 1.f / L : 0.f;
            }
        } else {
            s_wc[tid] = 0.f;
            s_inv[tid] = 0.f;
        }
    }
    __syncthreads();
    const int row_lane = lane & 15;
    const int gm_lane = rt * 16 + row_lane;
    const bool lane_valid = gm_lane < rows_m * 8;
    const int m_lane = gm_lane >> 3, hh_lane = gm_lane & 7;
    const float* arow = merged + (size_t)(m_lane * H + g * 8 + hh_lane) * DA;
    const uint16_t* dvr = dv0 + (size_t)(g * HD + dim) * DA;
    v8f32 ac = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll 1
    for (int k = 0; k < DA; k += 16) {
        v16i16 ahi = {0}, alo = {0};
        if (lane_valid) {
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float v = arow[k + e];
                const uint16_t hi = __half_as_ushort(__float2half_rn(v));
                ahi[e] = (short)hi;
                alo[e] = (short)__half_as_ushort(__float2half_rn(v - f16_to_f32(hi)));
            }
        }
        v16i16 bi;
        #pragma unroll
        for (int e = 0; e < 16; ++e)
            bi[e] = (short)__half_as_ushort(__float2half_rn(bf2f(dvr[e + k])));
        ac = wmma_f16(ahi, bi, ac);
        ac = wmma_f16(alo, bi, ac);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int row = 2 * r + half;
        const int gm = rt * 16 + row;
        if (gm < rows_m * 8) {
            const int m = gm >> 3, hh = gm & 7;
            float s = ac[r];
            if (s_wc[row] != 0.f)
                s += s_wc[row] * fout[((size_t)m * H + (g * 8 + hh)) * HD + dim];
            out[((size_t)m * H + (g * 8 + hh)) * HD + dim] = f2bf(s * s_inv[row]);
        }
    }
}

template <int RD, int DA, int QR, int QA>
int launch_multi(const SolokvAttnMultiCall& c, hipStream_t s) {
    constexpr int D = RD + DA;
    const int splits = c.splits;
    const char* wm = std::getenv("RADIANCE_SOLOKV_WMMA");
    const bool use_wmma = !wm || wm[0] != '0';
    float* base_scratch = (float*)c.scratch;
    float* qf = nullptr;
    float* cbpart = nullptr;
    size_t off = 0;
    if (c.qfull_rows > 0) {
        qf = base_scratch + off;
        off += (size_t)c.qfull_rows * H * D;
        cbpart = base_scratch + off;
        off += (size_t)c.qfull_rows * H * c.split_cap * (DA + 2);
    }
    float* hdpart = base_scratch + off;
    off += (size_t)c.max_rows * H * (HD + 2);
    float* fout = base_scratch + off;
    off += (size_t)c.max_rows * H * HD;
    float* fml = base_scratch + off;
    if (c.cbar_mode) {
        const char* qfw = std::getenv("RADIANCE_SOLOKV_WMMA_QFULL");
        const char* qwm = std::getenv("RADIANCE_SOLOKV_WMMA");
        const bool use_qf = (!qfw || qfw[0] != '0') && (!qwm || qwm[0] != '0');
        if (use_qf) {
            SolokvQfullWmmaCall qc{};
            qc.q = c.q; qc.d_k_rope = c.d_k_rope; qc.d_k_nope = c.d_k_nope;
            qc.far = c.far; qc.qfull = qf; qc.q_ld = c.q_ld; qc.scale = c.scale;
            qc.M = (int)c.M; qc.r_dim = c.r_dim; qc.d_abs = c.d_abs;
            solokvk_qfull_wmma_launch(&qc, (void*)s);
        } else {
            qfull_multi_kernel<RD, DA><<<dim3((unsigned)c.M, H), NTHR, 0, s>>>(
                c.q, c.d_k_rope, c.d_k_nope, c.far, qf, (long long)c.q_ld, c.scale);
        }
        const char* wd = std::getenv("RADIANCE_SOLOKV_WMMA_DECODE");
        if ((QR != 0 || QA != 0) && (!wd || wd[0] != '0')) {
            SolokvWmmaCbarCall wc{};
            wc.qfull = qf; wc.kv = c.kv; wc.bt = c.block_table; wc.seqused = c.seqused;
            wc.cu = c.cu_seqlens; wc.part = cbpart;
            wc.q = c.q; wc.d_k_rope = c.d_k_rope; wc.far = c.far;
            wc.q_ld = c.q_ld; wc.scale = c.scale; wc.theta = c.theta; wc.rope_scale = c.rope_scale;
            wc.max_blocks = c.max_blocks; wc.block_size = c.block_size;
            wc.kv_blocks = c.kv_blocks; wc.kv_block_stride = c.kv_block_stride;
            wc.kv_row_stride = c.kv_row_stride; wc.splits = splits;
            wc.n_seq = (int)c.n_seq; wc.uqlen = (int)c.uniform_qlen;
            wc.past = 0; wc.paged = 0;
            wc.sel = c.sel; wc.nsel = c.nsel; wc.sel_pitch = c.sel_pitch;
            wc.r_dim = c.r_dim; wc.d_abs = c.d_abs;
            wc.q_rope = c.q_rope; wc.q_abs = c.q_abs; wc.M = (int)c.M;
            solokvk_wmma_cbar_launch(&wc, (void*)s);
        } else {
            split_multi_kernel<RD, DA, QR, QA, 8, 512, true, true>
                <<<dim3((unsigned)splits, (unsigned)c.M, G), 512, 0, s>>>(
                    c.q, c.kv, c.block_table, c.seqused, c.cu_seqlens, cbpart,
                    (long long)c.max_blocks, (long long)c.block_size, (long long)c.kv_blocks,
                    (long long)c.kv_block_stride, (long long)c.kv_row_stride, splits,
                    (int)c.n_seq, (int)c.uniform_qlen, c.sel, c.nsel, (long long)c.sel_pitch,
                    c.d_k_rope, c.d_k_nope, c.d_v, c.far, (long long)c.q_ld, c.scale, qf,
                    c.theta, c.rope_scale);
        }
        if (use_wmma)
            fresh_wmma_kernel<<<(unsigned)c.M, FTHR, 0, s>>>(
                c.q, c.k, c.v, fout, fml, c.cu_seqlens, c.spec_parent, c.sel, c.nsel, c.seqused,
                (int)c.n_seq, (int)c.uniform_qlen, (long long)c.q_ld, (long long)c.k_ld,
                (long long)c.v_ld, c.scale, (long long)c.sel_pitch, (long long)c.block_size);
        else
            fresh_multi_kernel<<<(unsigned)c.M, FTHR, 0, s>>>(
                c.q, c.k, c.v, fout, fml, c.cu_seqlens, c.spec_parent, c.sel, c.nsel, c.seqused,
                (int)c.n_seq, (int)c.uniform_qlen, (long long)c.q_ld, (long long)c.k_ld,
                (long long)c.v_ld, c.scale, (long long)c.sel_pitch, (long long)c.block_size);
        const char* wcenv = std::getenv("RADIANCE_SOLOKV_WMMA_COMBINE");
        const bool wmma_combine = !wcenv || wcenv[0] != '0';
        const bool verify_wmma = [] {
            const char* e = std::getenv("RADIANCE_SOLOKV_WMMA_COMBINE_VERIFY");
            return e && e[0] == '1';
        }();
        const bool can_merge = qf && (size_t)c.qfull_rows * H * D * 4 >=
                                       (size_t)c.M * H * DA * 4;
        if (((QR != 0 || QA != 0) && (!wd || wd[0] != '0')) && wmma_combine && verify_wmma && splits <= 64 && c.M > 1 &&
            can_merge) {
            combine_merge_cbar_kernel<DA><<<dim3((unsigned)c.M, H), 512, 0, s>>>(
                cbpart, fml, qf, splits);
            combine_multi_cbar_wmma_proj_kernel<DA>
                <<<dim3((unsigned)(HD / 32), (unsigned)((c.M * 8 + 15) / 16), (unsigned)G),
                    64, 0, s>>>(qf, fout, fml, cbpart, c.d_v, c.out,
                                splits, (int)c.M);
        } else if (((QR != 0 || QA != 0) && (!wd || wd[0] != '0')) && wmma_combine && splits <= 64 && c.M == 1) {
                combine_multi_cbar_wmma_kernel<DA><<<dim3(1u, (unsigned)G), 512, 0, s>>>(
                    cbpart, fout, fml, c.d_v, c.out, splits);
        } else {
            combine_multi_cbar_kernel<DA><<<dim3((unsigned)c.M, H), NTHR, 0, s>>>(
                cbpart, fout, fml, c.d_v, c.out, splits);
        }
    } else {
        const bool merge_groups = [] {
            const char* e = std::getenv("RADIANCE_SOLOKV_ABSORBED_MERGE_GROUPS");
            return e && e[0] == '1';
        }();
        if (merge_groups && use_wmma) {
            /* Prefill specialization: both KV groups share the same latent tier rows, so decode
             * them once for all 16 query heads in one block instead of running one block per
             * group. The WMMA path fills all 16 rows and shares the K/V decode. Decode keeps
             * its small-M split-K/cbar path. */
            wmma_multi_merge_kernel<RD, DA, QR, QA>
                <<<(unsigned)c.M, 1024, 0, s>>>(
                    c.q, c.kv, c.block_table, c.seqused, c.cu_seqlens, hdpart,
                    (long long)c.max_blocks, (long long)c.block_size,
                    (long long)c.kv_blocks, (long long)c.kv_block_stride,
                    (long long)c.kv_row_stride, (int)c.n_seq, (int)c.uniform_qlen,
                    c.sel, c.nsel, (long long)c.sel_pitch, c.d_k_rope, c.d_k_nope,
                    c.d_v, c.far, (long long)c.q_ld, c.scale, c.theta, c.rope_scale);
        } else if (use_wmma) {
            wmma_multi_kernel<RD, DA, QR, QA><<<dim3((unsigned)c.M, G), 512, 0, s>>>(
                c.q, c.kv, c.block_table, c.seqused, c.cu_seqlens, hdpart,
                (long long)c.max_blocks, (long long)c.block_size, (long long)c.kv_blocks,
                (long long)c.kv_block_stride, (long long)c.kv_row_stride,
                (int)c.n_seq, (int)c.uniform_qlen, c.sel, c.nsel, (long long)c.sel_pitch,
                c.d_k_rope, c.d_k_nope, c.d_v, c.far, (long long)c.q_ld, c.scale,
                c.theta, c.rope_scale);
        } else {
            split_multi_kernel<RD, DA, QR, QA, 8, 512, false, false>
                <<<dim3(1u, (unsigned)c.M, G), 512, 0, s>>>(
                    c.q, c.kv, c.block_table, c.seqused, c.cu_seqlens, hdpart,
                    (long long)c.max_blocks, (long long)c.block_size, (long long)c.kv_blocks,
                    (long long)c.kv_block_stride, (long long)c.kv_row_stride, 1,
                    (int)c.n_seq, (int)c.uniform_qlen, c.sel, c.nsel,
                    (long long)c.sel_pitch, c.d_k_rope, c.d_k_nope, c.d_v, c.far,
                    (long long)c.q_ld, c.scale, nullptr, c.theta, c.rope_scale);
        }
        if (use_wmma)
            fresh_wmma_kernel<<<(unsigned)c.M, FTHR, 0, s>>>(
                c.q, c.k, c.v, fout, fml, c.cu_seqlens, c.spec_parent, c.sel, c.nsel, c.seqused,
                (int)c.n_seq, (int)c.uniform_qlen, (long long)c.q_ld, (long long)c.k_ld,
                (long long)c.v_ld, c.scale, (long long)c.sel_pitch, (long long)c.block_size);
        else
            fresh_multi_kernel<<<(unsigned)c.M, FTHR, 0, s>>>(
                c.q, c.k, c.v, fout, fml, c.cu_seqlens, c.spec_parent, c.sel, c.nsel, c.seqused,
                (int)c.n_seq, (int)c.uniform_qlen, (long long)c.q_ld, (long long)c.k_ld,
                (long long)c.v_ld, c.scale, (long long)c.sel_pitch, (long long)c.block_size);
        combine_multi_kernel<<<dim3((unsigned)c.M, H), NTHR, 0, s>>>(hdpart, fout, fml, c.out, 1);
    }
    return RAD_OK;
}

/* Native-space prefill dispatcher (official dual-path prefill half). Reconstructs the shared
 * slot's past rows to native bf16 K/V in 16K-position windows (reusing the past-partial
 * scratch, so no extra VRAM) and runs the HD=256 flash kernel over each window, then the
 * current chunk as the final step. Falls back to the absorbed multi kernel when the env switch
 * or the scratch geometry says no. */
template <int RD, int DA, int QR, int QA>
int launch_prefill_native(const SolokvAttnMultiCall& c, hipStream_t s) {
    constexpr int D = RD + DA;
    const char* e1 = std::getenv("RADIANCE_SOLOKV_NATIVE_PREFILL");
    const char* e2 = std::getenv("RADIANCE_SOLOKV_WMMA");
    if ((e1 && e1[0] == '0') || (e2 && e2[0] == '0') || c.n_seq < 1)
        return launch_multi<RD, DA, QR, QA>(c, s);
    float* base = (float*)c.scratch;
    size_t off = 0;
    if (c.qfull_rows > 0) {
        off += (size_t)c.qfull_rows * H * D;
        off += (size_t)c.qfull_rows * H * c.split_cap * (DA + 2);
    }
    float* hdpart = base + off;
    off += (size_t)c.max_rows * H * (HD + 2);
    float* fout = base + off;
    off += (size_t)c.max_rows * H * HD;
    float* fml = base + off;
    constexpr long long HIST = 16384;
    const size_t hist_bytes = (size_t)c.max_rows * H * (HD + 2) * 4;
    if (hist_bytes < (size_t)HIST * G * HD * 2 * 2 + (size_t)HIST)
        return launch_multi<RD, DA, QR, QA>(c, s);
    uint16_t* kbuf = (uint16_t*)hdpart;
    uint16_t* vbuf = kbuf + (size_t)HIST * G * HD;
    uint8_t* vld = (uint8_t*)(vbuf + (size_t)HIST * G * HD);
    const long long max_b = (long long)c.max_blocks * c.block_size;
    /* seqused and cu_seqlens are device operands. The native launcher needs each sequence's
     * q_len and past length on the host to choose its history-window grid and launches, so copy
     * the small index arrays back once per call; never dereference the device pointers here. */
    std::vector<int32_t> hsu((size_t)c.n_seq);
    if (hipMemcpy(hsu.data(), c.seqused, hsu.size() * sizeof(int32_t),
                  hipMemcpyDeviceToHost) != hipSuccess)
        return launch_multi<RD, DA, QR, QA>(c, s);
    std::vector<int32_t> hcu;
    if (c.cu_seqlens) {
        hcu.resize((size_t)c.n_seq + 1);
        if (hipMemcpy(hcu.data(), c.cu_seqlens, hcu.size() * sizeof(int32_t),
                      hipMemcpyDeviceToHost) != hipSuccess)
            return launch_multi<RD, DA, QR, QA>(c, s);
    }
    const size_t qfull_bytes =
        c.qfull_rows > 0
            ? (size_t)c.qfull_rows * H * D * 4 +
                  (size_t)c.qfull_rows * H * c.split_cap * (DA + 2) * 4
            : 0;
    const size_t need_i8 = (size_t)HIST * G * HD + (size_t)HIST * G * 4 +
                           (size_t)c.max_rows * G * HD + (size_t)c.max_rows * G * 4;
    const bool use_i8 = [&] {
        const char* e = std::getenv("RADIANCE_SOLOKV_WMMA_I8");
        return e && e[0] == '1' && qfull_bytes >= need_i8;
    }();
    int8_t* kh8 = nullptr;
    float* khsc = nullptr;
    int8_t* kc8 = nullptr;
    float* kcsc = nullptr;
    if (use_i8) {
        kh8 = (int8_t*)base;
        khsc = (float*)(kh8 + (size_t)HIST * G * HD);
        kc8 = (int8_t*)(khsc + (size_t)HIST * G);
        kcsc = (float*)(kc8 + (size_t)c.max_rows * G * HD);
    }
    const int use_sparse = [] {
        const char* e = std::getenv("RADIANCE_SOLOKV_SPARSE_PREFILL");
        return !(e && e[0] == '0');
    }();
    const bool skip_recon = [] {
        const char* e = std::getenv("RADIANCE_SOLOKV_SKIP_RECON");
        return e && e[0] == '1';
    }();
    const bool skip_hist_flash = [] {
        const char* e = std::getenv("RADIANCE_SOLOKV_SKIP_HIST_FLASH");
        return e && e[0] == '1';
    }();
    const bool use_pair = [] {
        const char* e = std::getenv("RADIANCE_SOLOKV_PAIR_PREFILL");
        return !(e && e[0] == '0');
    }();
    const bool pair_hist = !use_i8 && use_sparse && use_pair && c.n_seq == 1 &&
                           c.sel && c.nsel && c.block_size > 0 && c.block_size <= 16;
    auto launch_flash = [&](int hlen_arg, long long hbase_arg, long long past_arg,
                            int first_arg, int final_arg, int seq_arg) {
        if (skip_hist_flash && final_arg == 0) return;
        if (!final_arg && pair_hist) {
            paired_history_prefill_kernel<<<(unsigned)((c.M + 1) / 2), 512, 0, s>>>(
                c.q, kbuf, vbuf, vld, hlen_arg, hbase_arg, past_arg, c.sel, c.nsel,
                (int)c.M, (long long)c.q_ld, c.scale, (long long)c.sel_pitch,
                (long long)c.block_size, fout, fml, first_arg);
            return;
        }
        if (use_i8)
            native_prefill_kernel<true><<<(unsigned)c.M, 512, 0, s>>>(
                c.q, c.k, c.v, kbuf, vbuf, vld, hlen_arg, kh8, khsc, kc8, kcsc,
                hbase_arg, past_arg, c.cu_seqlens,
                c.spec_parent, c.sel, c.nsel, c.seqused, (int)c.n_seq, (int)c.uniform_qlen,
                (long long)c.q_ld, (long long)c.k_ld, (long long)c.v_ld, c.scale,
                (long long)c.sel_pitch, (long long)c.block_size, c.out, fout, fml,
                first_arg, final_arg, seq_arg, use_sparse);
        else
            native_prefill_kernel<false><<<(unsigned)c.M, 512, 0, s>>>(
                c.q, c.k, c.v, kbuf, vbuf, vld, hlen_arg, nullptr, nullptr, nullptr, nullptr,
                hbase_arg, past_arg, c.cu_seqlens,
                c.spec_parent, c.sel, c.nsel, c.seqused, (int)c.n_seq, (int)c.uniform_qlen,
                (long long)c.q_ld, (long long)c.k_ld, (long long)c.v_ld, c.scale,
                (long long)c.sel_pitch, (long long)c.block_size, c.out, fout, fml,
                first_arg, final_arg, seq_arg, use_sparse);
    };
    /* One native pass per sequence: each sequence has its own shared-slot block table and its
     * own past length, and the 16K history window buffer is reused between sequences. The
     * flash kernel skips rows of the other sequences (target_seq), so mixed prefill/decode
     * batches and multi-sequence prefills are all served without changing the output layout. */
    for (int seq = 0; seq < (int)c.n_seq; ++seq) {
        long long qlen, q0;
        if (!hcu.empty()) {
            q0 = hcu[(size_t)seq];
            qlen = (long long)hcu[(size_t)seq + 1] - q0;
        } else {
            qlen = (long long)c.uniform_qlen;
            q0 = (long long)seq * qlen;
        }
        if (qlen <= 0) continue;
        if (use_i8 && qlen <= c.max_rows)
            quantize_k8_kernel<<<(unsigned)qlen, 64, 0, s>>>(
                c.k + (size_t)q0 * c.k_ld, c.k_ld, (int)qlen, kc8, kcsc);
        long long T = (long long)hsu[(size_t)seq] - qlen;
        if (T < 0) T = 0;
        if (T > max_b) T = max_b;
        const int32_t* btrow = c.block_table + (size_t)seq * c.max_blocks;
        /* The first launch of this sequence (the first history window, or the final current-chunk
         * launch when T == 0) must initialize the online-softmax state; every later window folds
         * into it.  Starting at 0 left the first window reading uninitialised scratch state. */
        int first = 1;
        for (long long h0 = 0; h0 < T; h0 += HIST) {
            const long long hlen = (T - h0 < HIST) ? (T - h0) : HIST;
            if (!skip_recon) {
                reconstruct_kv_kernel32<RD, DA, QR, QA>
                    <<<dim3((unsigned)((hlen + 31) / 32), G), 512, 0, s>>>(
                        c.kv, btrow, T, (long long)c.block_size, (long long)c.kv_blocks,
                        (long long)c.kv_block_stride, (long long)c.kv_row_stride, h0,
                        (int)hlen, c.d_k_rope, c.d_k_nope, c.d_v, c.far, c.theta, c.rope_scale,
                        kbuf, vbuf, vld);
                if (use_i8)
                    quantize_k8_kernel<<<(unsigned)hlen, 64, 0, s>>>(
                        kbuf, (long long)G * HD, (int)hlen, kh8, khsc);
            }
            launch_flash((int)hlen, h0, T, first, 0, seq);
            first = 0;
        }
        launch_flash(0, 0, T, first, 1, seq);
    }
    return RAD_OK;
}
template <int RD, int DA, int QR, int QA>
int launch_wmma_cbar(const SolokvWmmaCbarCall& c, hipStream_t s) {
    /* Optional split of the PV latent dimension (the official decode's d_abs tiles). The part
     * layout and combine kernels are unchanged: blocks of one T split write disjoint cbar
     * ranges and only the first d block writes m/l. Default 1 (off); 2..4 are experimental. */
    int ds = 1;
    if (const char* e = std::getenv("RADIANCE_SOLOKV_WMMA_PV_D")) {
        ds = std::atoi(e);
        if (ds < 1) ds = 1;
        if (ds > 4) ds = 4;
    }
    const int use_dp4a = [] {
        const char* e = std::getenv("RADIANCE_SOLOKV_DP4A_PV");
        return (e && e[0] == '1') ? 1 : 0;
    }();
    wmma_cbar_kernel<RD, DA, QR, QA>
        <<<dim3((unsigned)(c.splits * ds), (unsigned)c.M, G), 512, 0, s>>>(
            c.qfull, c.kv, c.bt, c.seqused, c.cu, c.part, (long long)c.max_blocks,
            (long long)c.block_size, (long long)c.kv_blocks, (long long)c.kv_block_stride,
            (long long)c.kv_row_stride, c.splits, ds, c.n_seq, c.uqlen, c.past, c.paged, c.sel,
            c.nsel, (long long)c.sel_pitch, use_dp4a, c.q, c.d_k_rope, c.far,
            (long long)c.q_ld, c.scale, c.theta, c.rope_scale);
    return RAD_OK;
}
}  // namespace


extern "C" int solokvk_dev_attn_multi(const RadArgs* a, RadStream stream) {
    SolokvAttnMultiCall c{};
    const int rc = solokvk_attn_multi_args(a, &c);
    if (rc != RAD_OK) return rc;
    hipStream_t s = (hipStream_t)stream;
    if (c.r_dim == 192 && c.d_abs == 1856) {
        if (c.q_rope == 0 && c.q_abs == 0) return launch_multi<192, 1856, 0, 0>(c, s);
        if (c.q_rope == 0 && c.q_abs == 1) return launch_multi<192, 1856, 0, 1>(c, s);
        if (c.q_rope == 1 && c.q_abs == 2) return launch_multi<192, 1856, 1, 2>(c, s);
    } else if (c.r_dim == 64 && c.d_abs == 960) {
        if (c.q_rope == 1 && c.q_abs == 2) return launch_multi<64, 960, 1, 2>(c, s);
    }
    return RAD_E_UNSUPPORTED;
}

extern "C" int solokvk_dev_attn_prefill(const RadArgs* a, RadStream stream) {
    SolokvAttnMultiCall c{};
    const int rc = solokvk_attn_multi_args(a, &c);
    if (rc != RAD_OK) return rc;
    hipStream_t s = (hipStream_t)stream;
    if (c.r_dim == 192 && c.d_abs == 1856) {
        if (c.q_rope == 0 && c.q_abs == 0) return launch_prefill_native<192, 1856, 0, 0>(c, s);
        if (c.q_rope == 0 && c.q_abs == 1) return launch_prefill_native<192, 1856, 0, 1>(c, s);
        if (c.q_rope == 1 && c.q_abs == 2) return launch_prefill_native<192, 1856, 1, 2>(c, s);
    } else if (c.r_dim == 64 && c.d_abs == 960) {
        if (c.q_rope == 1 && c.q_abs == 2) return launch_prefill_native<64, 960, 1, 2>(c, s);
    }
    return RAD_E_UNSUPPORTED;
}

int solokvk_wmma_cbar_launch(const SolokvWmmaCbarCall* c, void* stream) {
    if (!c) return RAD_E_INVAL;
    hipStream_t s = (hipStream_t)stream;
    if (c->r_dim == 192 && c->d_abs == 1856) {
        if (c->q_rope == 0 && c->q_abs == 0) return launch_wmma_cbar<192, 1856, 0, 0>(*c, s);
        if (c->q_rope == 0 && c->q_abs == 1) return launch_wmma_cbar<192, 1856, 0, 1>(*c, s);
        if (c->q_rope == 1 && c->q_abs == 2) return launch_wmma_cbar<192, 1856, 1, 2>(*c, s);
    } else if (c->r_dim == 64 && c->d_abs == 960) {
        if (c->q_rope == 1 && c->q_abs == 2) return launch_wmma_cbar<64, 960, 1, 2>(*c, s);
    }
    return RAD_E_UNSUPPORTED;
}

int solokvk_qfull_wmma_launch(const SolokvQfullWmmaCall* c, void* stream) {
    if (!c) return RAD_E_INVAL;
    hipStream_t s = (hipStream_t)stream;
    if (c->r_dim == 192 && c->d_abs == 1856) return launch_qfull_wmma<192, 1856>(*c, s);
    if (c->r_dim == 64 && c->d_abs == 960) return launch_qfull_wmma<64, 960>(*c, s);
    return RAD_E_UNSUPPORTED;
}

__global__ void dbg_rows_kernel(const uint8_t* kv, const int32_t* bt, uint8_t* out,
                                long long M, long long max_blocks, long long bs,
                                long long kv_blocks, long long block_stride,
                                long long row_stride, long long row_bytes, int by_slot) {
    const int m = (int)blockIdx.x, tid = (int)threadIdx.x;
    long long bl = m / bs, j = m % bs;
    int page = -1;
    if (by_slot) {
        const int s = bt[m];
        if (s >= 0) { bl = s / bs; j = s % bs; page = (int)bl; }
    } else {
        page = bl < max_blocks ? bt[(size_t)bl] : -1;
    }
    uint8_t* dst = out + (size_t)m * row_bytes;
    for (long long i = tid; i < row_bytes; i += blockDim.x) {
        uint8_t v = 0;
        if (page >= 0 && page < kv_blocks)
            v = kv[(size_t)page * block_stride + (size_t)j * row_stride + i];
        dst[i] = v;
    }
}
extern "C" int solokvk_dev_dbg_rows(const RadArgs* a, RadStream stream) {
    SolokvDbgCall c{};
    const int rc = solokvk_dbg_args(a, &c);
    if (rc != RAD_OK) return rc;
    dbg_rows_kernel<<<(unsigned)c.M, NTHR, 0, (hipStream_t)stream>>>(
        c.kv, c.block_table, c.out, (long long)c.M, (long long)c.max_blocks,
        (long long)c.block_size, (long long)c.kv_blocks, (long long)c.kv_block_stride,
        (long long)c.kv_row_stride, (long long)c.row_bytes, c.by_slot);
    return RAD_OK;
}
__global__ void iota_kernel(int32_t* out, long long rows, long long cols, long long stride) {
    const long long r = blockIdx.x;
    if (r >= rows) return;
    for (long long c = threadIdx.x; c < cols; c += blockDim.x)
        out[r * stride + c] = (int32_t)c;
}
extern "C" int solokvk_dev_iota(const RadArgs* a, RadStream stream) {
    SolokvIotaCall c{};
    const int rc = solokvk_iota_args(a, &c);
    if (rc != RAD_OK) return rc;
    iota_kernel<<<(unsigned)c.rows, 256, 0, (hipStream_t)stream>>>(c.out, (long long)c.rows,
                                                                   (long long)c.cols,
                                                                   (long long)c.stride);
    return RAD_OK;
}
