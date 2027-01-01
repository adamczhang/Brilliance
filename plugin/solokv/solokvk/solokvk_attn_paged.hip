#include "solokvk.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdlib>

/* SoloKV paged decode attention over the tier-quantised shared slot. The structure follows
 * libr3d's split decode rows (split-KV grid, in-kernel seqused split, combine merge); the slot
 * row is the tier's aligned uint8 layout (official SoloKVPagedLayout):
 *   bf16   : [C_rope bf16 | C_abs bf16]                                                r=192 a=1856
 *   fp8    : [C_rope bf16 | C_abs fp8_e4m3 | pad | C_abs f16 scale]                     r=192 a=1856
 *   int4   : [C_rope fp8 | C_abs int4_g64 | pad | C_rope f16 | pad | C_abs f16[29]]     r=192 a=1856
 *   extreme: same int4 layout with r=64, a=960 (row 592 B)
 * The split kernel decodes a tile of rows into shared f32 (one LUT for e4m3), then runs the
 * q_eff/q_tilde dot products and the cbar accumulation in registers. */
namespace {
constexpr int G = 2, HD = 256, DR = 64, DN = 192;
constexpr int H = 16, INR = G * DR, INN = G * DN, INV = G * HD;
constexpr int R = 4;
constexpr int NTHR = 256;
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
/* E4M3 (fn) decode, matching torch float8_e4m3fn / Triton float8e4nv. */
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xfu, m = b & 7u;
    float f;
    if (e == 0) f = (float)m * (1.0f / 512.0f);
    else if (e == 15 && m == 7) f = __uint_as_float(0x7fc00000u);
    else f = (1.0f + (float)m / 8.0f) * exp2f((float)((int)e - 7));
    return s ? -f : f;
}
/* Sorted logical-page membership (the translated QSA selection is ascending: selected complete
 * pages in block order, then the tail page). Unmatched entries (-1) sort as absent. */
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

typedef short v16i16 __attribute__((ext_vector_type(16)));
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f32 __attribute__((ext_vector_type(8)));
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
__device__ __forceinline__ v8f32 wmma_bf16(v16i16 a, v16i16 b, v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
__device__ __forceinline__ v8f32 wmma_f16(v16i16 a, v16i16 b, v8f32 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(v16h, a),
                                                      __builtin_bit_cast(v16h, b), c);
}

template <int RD, int DA>
__global__ void qfull_kernel(const uint16_t* q, const uint16_t* dkr0, const uint16_t* dkn0,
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

/* One latent dim of a packed tier row. Template constants give the slice quantisation and the
 * official 16-byte aligned offsets; `lut` is the per-block e4m3 table (unused for bf16 slices). */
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

/* QSA selection for the shared slot: the selection lists the attention group's physical pages in
 * logical block order. This maps each entry to the logical block id with a shared-memory hash of
 * the selected pages, matched against the attention group's block table in parallel (so the
 * kernel never assumes the two groups' physical ids agree). The attention kernels then index the
 * shared slot's own block table with the logical ids and know which page rows are shared past
 * rows. One block per query row; uniform hash with linear probing (load <= 513/2048). */
__global__ void sel_map_kernel(const int32_t* sel, const int32_t* nsel, const int32_t* bt,
                               const int32_t* seqused, const int32_t* cu, int32_t* out,
                               long long max_blocks, long long sel_pitch, long long n_seq,
                               long long uqlen, long long block_size) {
    const int m = (int)blockIdx.x, tid = (int)threadIdx.x;
    __shared__ int32_t hkey[2048], hval[2048];
    int seq, qlen;
    if (cu) {
        seq = 0;
        while (seq + 1 < n_seq && cu[seq + 1] <= m) ++seq;
        qlen = cu[seq + 1] - cu[seq];
    } else {
        qlen = uqlen > 0 ? (int)uqlen : 1;
        seq = m / qlen;
    }
    (void)qlen;
    int n = nsel[m];
    if (n < 0) n = 0;
    if ((long long)n > sel_pitch) n = (int)sel_pitch;
    const int32_t* sr = sel + (size_t)m * sel_pitch;
    int32_t* orow = out + (size_t)m * sel_pitch;
    for (long long j = tid; j < sel_pitch; j += NTHR) orow[j] = -1;
    for (int j = tid; j < 2048; j += NTHR) { hkey[j] = -1; hval[j] = -1; }
    __syncthreads();
    for (int j = tid; j < n; j += NTHR) {
        const uint32_t p = (uint32_t)sr[j];
        uint32_t h = (p * 2654435761u) >> 21;
        for (;;) {
            const int old = atomicCAS(&hkey[h], -1, (int)p);
            if (old == -1 || old == (int)p) { hval[h] = j; break; }
            h = (h + 1u) & 2047u;
        }
    }
    __syncthreads();
    const int64_t used = seq < n_seq ? (int64_t)seqused[seq] : 0;
    long long nb = (used + block_size - 1) / block_size;
    if (nb > max_blocks) nb = max_blocks;
    if (nb < 1) nb = 1;
    const int32_t* brow = bt + (size_t)seq * max_blocks;
    for (long long l = tid; l < nb; l += NTHR) {
        const int p = brow[l];
        if (p < 0) continue;
        uint32_t h = ((uint32_t)p * 2654435761u) >> 21;
        for (;;) {
            const int k = hkey[h];
            if (k == -1) break;
            if (k == p) {
                const int e = hval[h];
                if (e >= 0 && e < n) orow[e] = (int32_t)l;
                break;
            }
            h = (h + 1u) & 2047u;
        }
    }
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
/* Heads-shared single-row decode: grid (splits, M rows, G KV groups), 512 threads. The 8 query
 * heads of a KV group reuse the tier rows decoded once per tile (previously one block per head
 * decoded the same rows 8 times). Partial rows stay in C_abs space [M, H, splits, d_abs + 2];
 * combine_kernel projects and merges the exact self term as before. */
template <int RD, int DA, int QR, int QA>
__global__ void split_kernel(const float* qfull, const uint8_t* kv, const int32_t* bt,
                             const int32_t* seqused, float* part, long long max_blocks,
                             long long block_size, long long kv_blocks,
                             long long kv_block_stride, long long kv_row_stride, int splits,
                             int past, const int32_t* sel, const int32_t* nsel,
                             long long sel_pitch, const uint16_t* q,
                             const uint16_t* dkr0, const float* far0, long long q_ld,
                             float scale, float theta, float rope_scale) {
    constexpr int D = RD + DA;
    constexpr int DPT = D / 512;
    constexpr int NH = 8;
    const int sp = (int)blockIdx.x, m = (int)blockIdx.y, g = (int)blockIdx.z;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hbase = g * NH;
    long long T = (long long)seqused[m] - past;
    const long long max_b = max_blocks * block_size;
    if (T < 0) T = 0;
    if (T > max_b) T = max_b;
    const int32_t* selrow = sel ? sel + (size_t)m * sel_pitch : nullptr;
    if (sel) {
        int n = nsel[m];
        if (n < 0) n = 0;
        if ((long long)n > sel_pitch) n = (int)sel_pitch;
        if (n <= 0) {
            T = 0;
        } else {
            const int32_t bl = selrow[n - 1];
            long long v = 0;
            if (bl >= 0) {
                v = T - (long long)bl * block_size;
                if (v < 0) v = 0;
                if (v > block_size) v = block_size;
            }
            T = (long long)(n - 1) * block_size + v;
        }
    }
    if (T == 0) {
        #pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
            float* pm = part + (((size_t)m * H + (hbase + hh)) * splits + sp) * (DA + 2);
            for (int a = tid; a < DA; a += 512) pm[a] = 0.f;
            if (tid == 0) { pm[DA] = -INFINITY; pm[DA + 1] = 0.f; }
        }
        return;
    }
    const int tps = (int)((T + splits - 1) / splits);
    const long long t_lo = (long long)sp * tps;
    const long long t_hi = ((long long)(sp + 1) * tps < T) ? (long long)(sp + 1) * tps : T;
    const int d0 = tid * DPT;
    const bool has_abs = d0 >= RD;
    __shared__ float srow[R][D];
    __shared__ float red[16][NH][R];
    __shared__ float sc[NH][R];
    __shared__ float lut[256];
    __shared__ float skr[R * DR];
    __shared__ float srope[NH * R];
    __shared__ float sqr[NH * DR];
    __shared__ int spos[R];
    __shared__ double somega[DR / 2];
    const uint16_t* dkr = dkr0 + (size_t)g * DR * RD;
    const float fsh = expf(fminf(fmaxf(far0[g], -1.5f), 1.5f)) * scale;
    if (tid < DR / 2)
        somega[tid] = (theta > 0.f) ? pow((double)theta, -2.0 * (double)tid / (double)DR) : 1.0;
    for (int idx = tid; idx < NH * DR; idx += 512) {
        const int hh = idx / DR, d = idx % DR;
        sqr[hh * DR + d] = bf2f(q[(size_t)m * q_ld + (size_t)(hbase + hh) * HD + d]);
    }
    if (tid < 256) lut[tid] = e4m3_to_f32((uint8_t)tid);
    float qreg[NH][DPT];
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh) {
        const float* qs = qfull + ((size_t)m * H + (hbase + hh)) * D + d0;
        #pragma unroll
        for (int i = 0; i < DPT; ++i) qreg[hh][i] = (d0 >= RD) ? qs[i] : 0.f;
    }
    /* fp16x2 f32-accumulate score dots (amd_mixed_dot / v_dot2): see the multi kernel note. */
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
    const int* btrow = bt + (size_t)m * max_blocks;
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
                const int page = ent >= 0 ? btrow[(size_t)ent] : -1;
                if (page >= 0 && page < kv_blocks) {
                    rp[r] = kv + (size_t)page * kv_block_stride +
                            (size_t)(tt % block_size) * kv_row_stride;
                    valid[r] = true;
                    spos[r] = (int)((long long)ent * block_size + tt % block_size);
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
                s += srow[kk][rr] * bf2f(dkr[(size_t)d * RD + rr]);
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
            srope[hh * R + kk] = s * fsh;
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
            for (int w = 0; w < 16; ++w) v += red[w][hh][r];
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
}

/* BF16 tier, heads-shared: same structure as the tiered split_kernel above, but the row is the
 * contiguous 2048 bf16 [C_rope | C_abs] layout, so each thread reads its 4 dims with one 64-bit
 * load per row (8-byte aligned) and writes the f32 values to the shared row. Grid
 * (splits, M rows, G KV groups), 512 threads; partials [M, H, splits, d_abs + 2]. */
template <int RD, int DA>
__global__ void split_kernel_bf16(const float* qfull, const uint8_t* kv, const int32_t* bt,
                                  const int32_t* seqused, float* part, long long max_blocks,
                                  long long block_size, long long kv_blocks,
                                  long long kv_block_stride, long long kv_row_stride, int splits,
                                  int past, const int32_t* sel, const int32_t* nsel,
                                  long long sel_pitch, const uint16_t* q,
                                  const uint16_t* dkr0, const float* far0, long long q_ld,
                                  float scale, float theta, float rope_scale) {
    static_assert(RD + DA == 2048, "the BF16 tier row is 2048 bf16");
    constexpr int D = RD + DA;
    constexpr int DPT = D / 512;
    constexpr int NH = 8;
    const int sp = (int)blockIdx.x, m = (int)blockIdx.y, g = (int)blockIdx.z;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int hbase = g * NH;
    long long T = (long long)seqused[m] - past;
    const long long max_b = max_blocks * block_size;
    if (T < 0) T = 0;
    if (T > max_b) T = max_b;
    const int32_t* selrow = sel ? sel + (size_t)m * sel_pitch : nullptr;
    if (sel) {
        int n = nsel[m];
        if (n < 0) n = 0;
        if ((long long)n > sel_pitch) n = (int)sel_pitch;
        if (n <= 0) {
            T = 0;
        } else {
            const int32_t bl = selrow[n - 1];
            long long v = 0;
            if (bl >= 0) {
                v = T - (long long)bl * block_size;
                if (v < 0) v = 0;
                if (v > block_size) v = block_size;
            }
            T = (long long)(n - 1) * block_size + v;
        }
    }
    if (T == 0) {
        #pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
            float* pm = part + (((size_t)m * H + (hbase + hh)) * splits + sp) * (DA + 2);
            for (int a = tid; a < DA; a += 512) pm[a] = 0.f;
            if (tid == 0) { pm[DA] = -INFINITY; pm[DA + 1] = 0.f; }
        }
        return;
    }
    const int tps = (int)((T + splits - 1) / splits);
    const long long t_lo = (long long)sp * tps;
    const long long t_hi = ((long long)(sp + 1) * tps < T) ? (long long)(sp + 1) * tps : T;
    const int d0 = tid * DPT;
    const bool has_abs = d0 >= RD;
    __shared__ float srow[R][D];
    __shared__ float red[16][NH][R];
    __shared__ float sc[NH][R];
    __shared__ float skr[R * DR];
    __shared__ float srope[NH * R];
    __shared__ float sqr[NH * DR];
    __shared__ int spos[R];
    __shared__ double somega[DR / 2];
    const uint16_t* dkr = dkr0 + (size_t)g * DR * RD;
    const float fsh = expf(fminf(fmaxf(far0[g], -1.5f), 1.5f)) * scale;
    if (tid < DR / 2)
        somega[tid] = (theta > 0.f) ? pow((double)theta, -2.0 * (double)tid / (double)DR) : 1.0;
    for (int idx = tid; idx < NH * DR; idx += 512) {
        const int hh = idx / DR, d = idx % DR;
        sqr[hh * DR + d] = bf2f(q[(size_t)m * q_ld + (size_t)(hbase + hh) * HD + d]);
    }
    float qreg[NH][DPT];
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh) {
        const float* qs = qfull + ((size_t)m * H + (hbase + hh)) * D + d0;
        #pragma unroll
        for (int i = 0; i < DPT; ++i) qreg[hh][i] = (d0 >= RD) ? qs[i] : 0.f;
    }
    float cbar[NH][DPT];
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh)
        #pragma unroll
        for (int i = 0; i < DPT; ++i) cbar[hh][i] = 0.f;
    float ml[NH], ll[NH];
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh) { ml[hh] = -INFINITY; ll[hh] = 0.f; }
    const int* btrow = bt + (size_t)m * max_blocks;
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
                const int page = ent >= 0 ? btrow[(size_t)ent] : -1;
                if (page >= 0 && page < kv_blocks) {
                    rp[r] = kv + (size_t)page * kv_block_stride +
                            (size_t)(tt % block_size) * kv_row_stride;
                    valid[r] = true;
                    spos[r] = (int)((long long)ent * block_size + tt % block_size);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (!valid[r]) continue;
            const uint2 w = *reinterpret_cast<const uint2*>(rp[r] + 2 * d0);
            srow[r][d0 + 0] = bf2f((uint16_t)(w.x & 0xffffu));
            srow[r][d0 + 1] = bf2f((uint16_t)(w.x >> 16));
            srow[r][d0 + 2] = bf2f((uint16_t)(w.y & 0xffffu));
            srow[r][d0 + 3] = bf2f((uint16_t)(w.y >> 16));
        }
        __syncthreads();
        /* Rope part: reconstruct k_pre = D_k_rope C_rope for the 4 keys, rotate by the history
         * position, then score with the query's rotated rope half. */
        if (tid < R * DR) {
            const int kk = tid / DR, d = tid % DR;
            float s = 0.f;
            for (int rr = 0; rr < RD; ++rr)
                s += srow[kk][rr] * bf2f(dkr[(size_t)d * RD + rr]);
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
            srope[hh * R + kk] = s * fsh;
        }
        __syncthreads();
        #pragma unroll
        for (int hh = 0; hh < NH; ++hh) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float acc = 0.f;
                #pragma unroll
                for (int i = 0; i < DPT; ++i) acc += qreg[hh][i] * srow[r][d0 + i];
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
            for (int w = 0; w < 16; ++w) v += red[w][hh][r];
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
}

template <int DA>
__global__ void combine_kernel(const float* part, const uint16_t* q, const uint16_t* k,
                               const uint16_t* v, const uint16_t* dv0, uint16_t* out,
                               long long q_ld, long long k_ld, long long v_ld, int splits,
                               float scale, const int32_t* sel, const int32_t* nsel,
                               const int32_t* seqused, long long sel_pitch,
                               long long block_size, int past) {
    const int m = (int)blockIdx.x, h = (int)blockIdx.y, tid = (int)threadIdx.x;
    const int g = h / (H / G);
    __shared__ float w_s[64];
    __shared__ float cbar[DA];
    __shared__ float s_selfw, s_inv;
    if (tid == 0) {
        const float* base0 = part + ((size_t)m * H + h) * splits * (DA + 2);
        const uint16_t* qr = q + (size_t)m * q_ld + (size_t)h * HD;
        const uint16_t* kr = k + (size_t)m * k_ld + (size_t)g * HD;
        float ss = 0.f;
        /* the exact self score is the full head_dim dot product: q_rot*.(k_rot* + k_nope*), as\n         * the official SoloKVEngine computes for its decode step (engine.py: s_self over hd). */
        for (int d = 0; d < HD; ++d) ss += bf2f(qr[d]) * bf2f(kr[d]);
        ss *= scale;
        bool self_ok = true;
        if (sel) {
            /* QSA: the current token is visible exactly when its page was selected (the tail
             * page is always appended; on a block boundary the own complete page competes and
             * may be dropped). */
            const long long pl = (long long)seqused[m] - past;
            const long long b = pl / block_size;
            int n = nsel[m];
            if (n < 0) n = 0;
            if ((long long)n > sel_pitch) n = (int)sel_pitch;
            const int32_t* sr = sel + (size_t)m * sel_pitch;
            self_ok = page_in_sel(sr, n, (int32_t)b);
        }
        float mx = self_ok ? ss : -INFINITY;
        for (int s = 0; s < splits; ++s) {
            const float ms = base0[(size_t)s * (DA + 2) + DA];
            mx = fmaxf(mx, ms);
        }
        if (mx == -INFINITY) {
            for (int s = 0; s < splits; ++s) w_s[s] = 0.f;
            s_selfw = 0.f;
            s_inv = 0.f;
        } else {
            float ls = 0.f;
            for (int s = 0; s < splits; ++s) {
                const float ms = base0[(size_t)s * (DA + 2) + DA];
                const float ws = (ms == -INFINITY) ? 0.f : expf(ms - mx);
                w_s[s] = ws;
                ls += ws * base0[(size_t)s * (DA + 2) + DA + 1];
            }
            s_selfw = self_ok ? expf(ss - mx) : 0.f;
            ls += s_selfw;
            s_inv = (ls > 0.f) ? 1.f / ls : 0.f;
        }
    }
    __syncthreads();
    const float* base = part + ((size_t)m * H + h) * splits * (DA + 2);
    for (int a = tid; a < DA; a += NTHR) {
        float acc = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float ws = w_s[s];
            if (ws != 0.f) acc += ws * base[(size_t)s * (DA + 2) + a];
        }
        cbar[a] = acc;
    }
    __syncthreads();
    const uint16_t* dvr = dv0 + ((size_t)g * HD + (size_t)tid) * DA;
    float s = 0.f;
    for (int a = 0; a < DA; a += 4) {
        const uint2 w = *reinterpret_cast<const uint2*>(dvr + a);
        s += cbar[a] * bf2f((uint16_t)(w.x & 0xffffu));
        s += cbar[a + 1] * bf2f((uint16_t)(w.x >> 16));
        s += cbar[a + 2] * bf2f((uint16_t)(w.y & 0xffffu));
        s += cbar[a + 3] * bf2f((uint16_t)(w.y >> 16));
    }
    const uint16_t* vsl = v + (size_t)m * v_ld + (size_t)g * HD;
    s = (float)((double)s * (double)s_inv +
                (double)s_selfw * (double)s_inv * (double)bf2f(vsl[tid]));
    out[((size_t)m * H + h) * HD + tid] = f2bf(s);
}

/* Tensor-core merge for the standalone paged decode: one block per (row, KV group), 8 heads
 * combined over the T splits into a bf16 [8, DA] tile, then bf16 WMMA projects it with D_v to
 * all 256 native output dims. The exact self token (q.k over HD, gated by the QSA page mask)
 * is added with the same per-head weights as combine_kernel. */
template <int DA>
__global__ void combine_wmma_kernel(const float* part, const uint16_t* q, const uint16_t* k,
                                    const uint16_t* v, const uint16_t* dv0, uint16_t* out,
                                    long long q_ld, long long k_ld, long long v_ld, int splits,
                                    float scale, const int32_t* sel, const int32_t* nsel,
                                    const int32_t* seqused, long long sel_pitch,
                                    long long block_size, int past) {
    constexpr int SDA = ((DA + 15) / 16) * 16;
    const int m = (int)blockIdx.x, g = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, half = lane >> 4;
    __shared__ float s_ws[8][64];
    __shared__ float s_selfw[8], s_inv[8];
    __shared__ uint16_t sC[8 * SDA];
    if (tid < 8) {
        const int hh = tid, h = g * 8 + hh;
        const uint16_t* qr = q + (size_t)m * q_ld + (size_t)h * HD;
        const uint16_t* kr = k + (size_t)m * k_ld + (size_t)g * HD;
        float ss = 0.f;
        for (int d = 0; d < HD; ++d) ss += bf2f(qr[d]) * bf2f(kr[d]);
        ss *= scale;
        bool self_ok = true;
        if (sel) {
            const long long pl = (long long)seqused[m] - past;
            const long long b = pl / block_size;
            int n = nsel[m];
            if (n < 0) n = 0;
            if ((long long)n > sel_pitch) n = (int)sel_pitch;
            self_ok = page_in_sel(sel + (size_t)m * sel_pitch, n, (int32_t)b);
        }
        const float* base0 = part + ((size_t)m * H + h) * splits * (DA + 2);
        float mx = self_ok ? ss : -INFINITY;
        for (int s = 0; s < splits; ++s) mx = fmaxf(mx, base0[(size_t)s * (DA + 2) + DA]);
        if (mx == -INFINITY) {
            for (int s = 0; s < splits; ++s) s_ws[hh][s] = 0.f;
            s_selfw[hh] = 0.f;
            s_inv[hh] = 0.f;
        } else {
            float L = 0.f;
            for (int s = 0; s < splits; ++s) {
                const float ms = base0[(size_t)s * (DA + 2) + DA];
                const float ws = (ms == -INFINITY) ? 0.f : expf(ms - mx);
                s_ws[hh][s] = ws;
                L += ws * base0[(size_t)s * (DA + 2) + DA + 1];
            }
            s_selfw[hh] = self_ok ? expf(ss - mx) : 0.f;
            L += s_selfw[hh];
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
    const uint16_t* vsl = v + (size_t)m * v_ld + (size_t)g * HD;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int hh = 2 * r + half;
        float s = ac[r];
        if (s_selfw[hh] != 0.f) s += s_selfw[hh] * bf2f(vsl[dim]);
        out[((size_t)m * H + g * 8 + hh) * HD + dim] = f2bf(s * s_inv[hh]);
    }
}

template <int RD, int DA, int QR, int QA>
int launch_paged(const SolokvAttnPagedCall& c, hipStream_t s) {
    constexpr int D = RD + DA;
    const int splits = c.splits;
    float* qfull = (float*)c.scratch;
    float* part = qfull + (size_t)c.M * H * D;
    const char* qfw = std::getenv("RADIANCE_SOLOKV_WMMA_QFULL");
    const char* qwm = std::getenv("RADIANCE_SOLOKV_WMMA");
    const bool use_qf = (!qfw || qfw[0] != '0') && (!qwm || qwm[0] != '0');
    if (use_qf) {
        SolokvQfullWmmaCall qc{};
        qc.q = c.q; qc.d_k_rope = c.d_k_rope; qc.d_k_nope = c.d_k_nope;
        qc.far = c.far; qc.qfull = qfull; qc.q_ld = c.q_ld; qc.scale = c.scale;
        qc.M = (int)c.M; qc.r_dim = c.r_dim; qc.d_abs = c.d_abs;
        solokvk_qfull_wmma_launch(&qc, (void*)s);
    } else {
        qfull_kernel<RD, DA><<<dim3((unsigned)c.M, H), NTHR, 0, s>>>(
            c.q, c.d_k_rope, c.d_k_nope, c.far, qfull, (long long)c.q_ld, c.scale);
    }
    const char* wd = std::getenv("RADIANCE_SOLOKV_WMMA_DECODE");
    const bool wmma_decode = (QR != 0 || QA != 0) && (!wd || wd[0] != '0');
    if (wmma_decode) {
        SolokvWmmaCbarCall wc{};
        wc.qfull = qfull; wc.kv = c.kv; wc.bt = c.block_table; wc.seqused = c.seqused;
        wc.cu = nullptr; wc.part = part;
        wc.q = c.q; wc.d_k_rope = c.d_k_rope; wc.far = c.far;
        wc.q_ld = c.q_ld; wc.scale = c.scale; wc.theta = c.theta; wc.rope_scale = c.rope_scale;
        wc.max_blocks = c.max_blocks; wc.block_size = c.block_size;
        wc.kv_blocks = c.kv_blocks; wc.kv_block_stride = c.kv_block_stride;
        wc.kv_row_stride = c.kv_row_stride; wc.splits = splits;
        wc.n_seq = 1; wc.uqlen = 1;
        wc.past = c.past; wc.paged = 1;
        wc.sel = c.sel; wc.nsel = c.nsel; wc.sel_pitch = c.sel_pitch;
        wc.r_dim = c.r_dim; wc.d_abs = c.d_abs;
        wc.q_rope = c.q_rope; wc.q_abs = c.q_abs; wc.M = (int)c.M;
        solokvk_wmma_cbar_launch(&wc, (void*)s);
    } else if constexpr (QR == 0 && QA == 0 && RD + DA == 2048) {
        split_kernel_bf16<RD, DA><<<dim3((unsigned)splits, (unsigned)c.M, G), 512, 0, s>>>(
            qfull, c.kv, c.block_table, c.seqused, part, (long long)c.max_blocks,
            (long long)c.block_size, (long long)c.kv_blocks, (long long)c.kv_block_stride,
            (long long)c.kv_row_stride, splits, c.past, c.sel, c.nsel, (long long)c.sel_pitch,
            c.q, c.d_k_rope, c.far, (long long)c.q_ld, c.scale, c.theta, c.rope_scale);
    } else {
        split_kernel<RD, DA, QR, QA><<<dim3((unsigned)splits, (unsigned)c.M, G), 512, 0, s>>>(
            qfull, c.kv, c.block_table, c.seqused, part, (long long)c.max_blocks,
            (long long)c.block_size, (long long)c.kv_blocks, (long long)c.kv_block_stride,
            (long long)c.kv_row_stride, splits, c.past, c.sel, c.nsel, (long long)c.sel_pitch,
            c.q, c.d_k_rope, c.far, (long long)c.q_ld, c.scale, c.theta, c.rope_scale);
    }
    const char* wcenv = std::getenv("RADIANCE_SOLOKV_WMMA_COMBINE");
    const bool wmma_combine = !wcenv || wcenv[0] != '0';
    if (wmma_decode && wmma_combine && c.M == 1 && splits <= 64)
        combine_wmma_kernel<DA><<<dim3((unsigned)c.M, G), 512, 0, s>>>(
            part, c.q, c.k, c.v, c.d_v, c.out, (long long)c.q_ld, (long long)c.k_ld,
            (long long)c.v_ld, splits, c.scale, c.sel, c.nsel, c.seqused,
            (long long)c.sel_pitch, (long long)c.block_size, c.past);
    else
        combine_kernel<DA><<<dim3((unsigned)c.M, H), NTHR, 0, s>>>(
            part, c.q, c.k, c.v, c.d_v, c.out, (long long)c.q_ld, (long long)c.k_ld,
            (long long)c.v_ld, splits, c.scale, c.sel, c.nsel, c.seqused, (long long)c.sel_pitch,
            (long long)c.block_size, c.past);
    return RAD_OK;
}
}  // namespace

extern "C" int solokvk_dev_sel_map(const RadArgs* a, RadStream stream) {
    SolokvSelMapCall c{};
    const int rc = solokvk_sel_map_args(a, &c);
    if (rc != RAD_OK) return rc;
    sel_map_kernel<<<(unsigned)c.M, NTHR, 0, (hipStream_t)stream>>>(
        c.sel, c.nsel, c.block_table, c.seqused, c.cu_seqlens, c.out, (long long)c.max_blocks,
        (long long)c.sel_pitch, (long long)c.n_seq, (long long)c.uniform_qlen,
        (long long)c.block_size);
    return RAD_OK;
}

extern "C" int solokvk_dev_attn_paged(const RadArgs* a, RadStream stream) {
    SolokvAttnPagedCall c{};
    const int rc = solokvk_attn_paged_args(a, &c);
    if (rc != RAD_OK) return rc;
    hipStream_t s = (hipStream_t)stream;
    if (c.r_dim == 192 && c.d_abs == 1856) {
        if (c.q_rope == 0 && c.q_abs == 0) return launch_paged<192, 1856, 0, 0>(c, s);
        if (c.q_rope == 0 && c.q_abs == 1) return launch_paged<192, 1856, 0, 1>(c, s);
        if (c.q_rope == 1 && c.q_abs == 2) return launch_paged<192, 1856, 1, 2>(c, s);
    } else if (c.r_dim == 64 && c.d_abs == 960) {
        if (c.q_rope == 1 && c.q_abs == 2) return launch_paged<64, 960, 1, 2>(c, s);
    }
    return RAD_E_UNSUPPORTED;
}
