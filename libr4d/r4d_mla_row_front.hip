/* r4d_mla_row_front.hip -- Brilliance (Hy4-flash port): mla_row_norm_rope_store, the latent cache
 * row's norm, rotary and store in one launch (see the kernel's comment below).
 *
 * Radiance 2.5.0 moved libr4d's rmsnorm, rope and kv_store kernels to libgeneric. This op is
 * Brilliance's own and calls those kernels' device bodies, so it keeps libr4d's copies of them here,
 * byte for byte as main's r4d_model_bf16.hip had them at the 2.5.0 merge, and its row stays in
 * libr4d (r4d_rows.cpp). */
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_common.h"
#include "rad_yarn.h"
#include "r4d_chain.h"
#include "r4d_row_i8.h"   // the int8 latent row (X-07, RadianceHy4Flash)

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

constexpr uint32_t kWave    = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / kWave;

// Sum across the block, broadcast to every thread: one LDS round trip after the wave reduction.
template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

__device__ __forceinline__ float act_f32(uint16_t v) { return bf16_to_f32(v); }
__device__ __forceinline__ float act_f32(float v) { return v; }

// The body; rmsnorm_kernel and its chained form wrap it below (the cliff rows return early).
template <bool WF32, uint32_t THR, typename TX = uint16_t>
__device__ __forceinline__ void rmsnorm_body(
    const TX* __restrict__ x, const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t n, float eps, float wadd, float mult, uint32_t x_ld, uint32_t y_ld, uint32_t M) {
    __shared__ float lds[THR / kWave];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;   // a row the launch added past the full-card cliff (r4d_cliff_rows)
    const TX* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;

    float ss = r4d_lanes_sumsq(xr, n, [](TX h) { return act_f32(h); });
    ss = block_sum<THR / kWave>(ss, lds);
    const float s = rsqrtf(ss / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += THR) {
        const float g = !w ? 1.0f : WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        yr[i] = f32_to_bf16(act_f32(xr[i]) * s * (g + wadd) * mult);
    }
}

__device__ __forceinline__ int rope_comp(int mode, uint32_t i, const int* sec, int n_sec,
                                         uint32_t* j) {
    *j = i;
    if (mode == 3) {
        if (i % 3 == 1 && (int)i < 3 * sec[1]) return 1;
        if (i % 3 == 2 && (int)i < 3 * sec[2]) return 2;
        return 0;
    }
    int c = 0, start = 0;
    while (c + 1 < n_sec && (int)i >= start + sec[c]) { start += sec[c]; ++c; }
    *j = i - (uint32_t)start;
    return c;
}


#define R4D_ROPE_PARAMS                                                                          \
    uint16_t* __restrict__ qkv, const int32_t* __restrict__ pos, uint32_t head_dim,              \
    uint32_t n_rope_heads, uint32_t rot, uint32_t nfreq, int den, int gptj, float theta,         \
    float rscale, uint32_t row_pitch, int mode, int s0, int s1, int s2, int n_sec,               \
    uint32_t plane, RadYarn yarn, RadLlama3 l3, uint32_t rot_off, int inverse
#define R4D_ROPE_ARGS                                                                            \
    qkv, pos, head_dim, n_rope_heads, rot, nfreq, den, gptj, theta, rscale, row_pitch, mode, s0, \
    s1, s2, n_sec, plane, yarn, l3, rot_off, inverse
__device__ __forceinline__ void rope_body(R4D_ROPE_PARAMS) {
    const uint32_t m = blockIdx.x;
    const uint32_t half = rot / 2;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = (float)pos[m] / div;
    const int sec[3] = { s0, s1, s2 };

    for (uint32_t t = threadIdx.x + blockIdx.y * kThreads; t < n_rope_heads * half;
         t += kThreads * gridDim.y) {
        const uint32_t h = t / half, i = t % half;
        uint16_t* __restrict__ hd = qkv + (size_t)m * row_pitch + (size_t)h * head_dim + rot_off;
        float inv = 1.0f / powf(theta, (float)(2 * i) / (float)den);
        float p = p0;
        if (plane) {
            uint32_t j = i;
            const int c = rope_comp(mode, i, sec, n_sec, &j);
            p = (float)pos[(size_t)c * plane + m] / div;
            if (mode == 4)
                inv = 1.0f / powf(theta, (float)(2 * j) / (float)(2 * sec[c]));
        }
        inv = yarn.frequency(inv, (int)i);
        inv = l3.frequency(inv);
        /* The proportional ladder rotates the whole head with every frequency past nfreq zero
         * (HF's _compute_proportional_rope_parameters): pair i is (i, i + head_dim/2), and pairs
         * past nfreq turn by 0 (cos 1, sin 0), returning the value exactly. */
        if (i >= nfreq) inv = 0.0f;
        const float ang = p * inv;
        float c, s;
        sincosf(ang, &s, &c);
        if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
        if (inverse) s = -s;
        const uint32_t i0 = gptj ? 2 * i : i;
        const uint32_t i1 = gptj ? 2 * i + 1 : i + half;
        const float x0 = bf16_to_f32(hd[i0]), x1 = bf16_to_f32(hd[i1]);
        hd[i0] = f32_to_bf16(x0 * c - x1 * s);
        hd[i1] = f32_to_bf16(x0 * s + x1 * c);
    }
}

#define R4D_KVS_PARAMS                                                                           \
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,                              \
    const int32_t* __restrict__ slot, uint16_t* __restrict__ kv, uint32_t head_dim,              \
    uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks, uint32_t k_ld, uint32_t v_ld
__device__ __forceinline__ void kv_store_body(R4D_KVS_PARAMS) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const size_t slot_base = ((size_t)blk * kv_heads * block_size + (size_t)off) * 2 * head_dim;
    const size_t head_step = (size_t)block_size * 2 * head_dim;

    for (uint32_t j = threadIdx.x; j < kv_heads * head_dim; j += kThreads) {
        const uint32_t h = j / head_dim, d = j % head_dim;
        uint16_t* __restrict__ c = kv + slot_base + (size_t)h * head_step;
        c[d]            = k[(size_t)t * k_ld + j];
        c[head_dim + d] = v[(size_t)t * v_ld + j];
    }
}

// ---------------------------------------------------------------------------- mla_row_norm_rope_store
// Hy4-flash's latent cache row, [latent | rotary key] of L + R columns a token: the norm of the first
// L, the rotary of the last R (one head, gptj pairs, plain or imrope positions) and the store of the
// row as one KV head of (L + R) / 2 (its first half the key slot, the rest the value slot), in one
// workgroup a token. The three bodies are the standalone kernels' own (rmsnorm_body at n = L in place,
// rope_body at one head of R, kv_store_body), called in order with a barrier between: every
// column goes through the same expressions in the same order, so the row and the cache slot are the
// chain's bytes. The norm's sum is the 256-lane partition whatever the width (r4d_common.h), which
// is why this block's 256 threads fold what the standalone launch's 1024 or 512 do.
struct MlaRowFront {
    uint16_t* row;            // [M][pitch], L + R columns used
    const void* gain;         // L, f32 or bf16 (WF32)
    const int32_t* pos;
    const int32_t* slot;
    uint16_t* kv;
    uint32_t L, R, pitch, block_size, n_blocks, plane;
    float eps, theta, rscale;
    int mode, gptj, s0, s1, s2, n_sec;
    /* X-07 (RadianceHy4Flash, Code000): the cache's row is the rotated int8 latent form
     * (r4d_row_i8.h) rather than K then V as bf16. 0 -- the zero-initialised default of every
     * existing caller -- keeps the bf16 row. */
    int i8;
};
static_assert(sizeof(MlaRowFront) == 104, "MlaRowFront has padding");
template <bool WF32, class CH>
__global__ __launch_bounds__(kThreads) void mla_row_front_kernel(MlaRowFront p) {
    if (CH::on) r4d_chain_wait();
    rmsnorm_body<WF32, kThreads>(p.row, p.gain, p.row, p.L, p.eps, 0.0f, 1.0f, p.pitch, p.pitch,
                                 gridDim.x);
    __syncthreads();
    rope_body(p.row + p.L, p.pos, p.R, 1u, p.R, p.R / 2, (int)p.R, p.gptj, p.theta, p.rscale,
              p.pitch, p.mode, p.s0, p.s1, p.s2, p.n_sec, p.plane, RadYarn{}, RadLlama3{}, 0u, 0);
    __syncthreads();
    const uint32_t half = (p.L + p.R) / 2;
    if (!p.i8) {
        kv_store_body(p.row, p.row + half, p.slot, p.kv, half, 1u, p.block_size, p.n_blocks,
                      p.pitch, p.pitch);
    } else {
        /* X-07: the int8 row, quantised from the bf16 columns the norm and the rotary have just
         * written to the row, so this store, kv_store and kv_store_streamed write the same bytes
         * (r4d_row_i8.h); the rope columns go in unquantised. kv_store_body's rule: a negative slot
         * is padding and stores nothing. The slot is uniform over the block. */
        const uint32_t m = blockIdx.x;
        const int32_t sl = p.slot[m];
        if (sl >= 0 && (uint32_t)sl / p.block_size < p.n_blocks) {
            const size_t base = (size_t)((uint32_t)sl / p.block_size) * p.block_size +
                                (uint32_t)sl % p.block_size;
            uint8_t* __restrict__ c8 =
                (uint8_t*)p.kv + base * (size_t)r4d_row_i8::row_bytes((int)p.L, (int)p.R);
            const uint16_t* yr = p.row + (size_t)m * p.pitch;
            r4d_row_i8::quant_row<kThreads>(yr, c8 + r4d_row_i8::codes_offset(),
                                           (float*)(c8 + r4d_row_i8::scales_offset((int)p.L)),
                                           p.L);
            uint16_t* __restrict__ d = (uint16_t*)(c8 + r4d_row_i8::rope_offset((int)p.L));
            for (uint32_t i = threadIdx.x; i < p.R; i += kThreads) d[i] = yr[p.L + i];
        }
    }
    if (CH::on) r4d_chain_done();
}

static inline int dt_bf16(const RadTensor* t) {
    return (t && t->dtype == RAD_BF16) ? RAD_OK : RAD_E_DTYPE;
}
static inline int dt_i32(const RadTensor* t) {
    return (t && (t->dtype == RAD_I32 || t->dtype == RAD_U32)) ? RAD_OK : RAD_E_DTYPE;
}

}  // namespace

#define R4D_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return R4D_NO(_s); } while (0)

/* mla_row_norm_rope_store: operands row [M, L + R] (inout, the rows at one pitch), w (L), positions,
 * slot_mapping, kv_cache [blocks, 1, block_size, L + R]. The chain it replaces is rmsnorm over the row's
 * first L columns, rope (gptj or imrope_gptj) over its last R, kv_store of the row's halves
 * (docs/OPS.md); there is no `replaces` hook, since the chain's operands are column slices of one
 * buffer, which a hook's wiring cannot name. r4d_selftest compares it with the three rows. */
extern "C" int r4d_rad_mla_row_norm_rope_store(const RadArgs* a, RadStream s) {
    const RadTensor* row = r4d_opt(a, 0);
    const RadTensor* w   = r4d_opt(a, 1);
    const RadTensor* pos = r4d_opt(a, 2);
    const RadTensor* sm  = r4d_opt(a, 3);
    const RadTensor* kv  = r4d_opt(a, 4);
    if (!row || !w || !pos || !sm || !kv) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(row));
    R4D_NEED(dt_i32(pos));
    R4D_NEED(dt_i32(sm));
    /* The cache is the bf16 row K then V, or -- X-07 -- the int8 latent row (r4d_row_i8.h). */
    if (kv->dtype != RAD_BF16 && kv->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    const bool kvi8 = kv->dtype == RAD_I8;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(w) || !r4d_contig(sm) || !r4d_contig(kv)) return R4D_NO(RAD_E_STRIDE);
    if (pos->rank == 2 ? pos->stride[1] != 1 : pos->stride[0] != 1) return R4D_NO(RAD_E_STRIDE);

    const long long L = r4d_geti_or(a, "latent", 0), R = r4d_geti_or(a, "rope_dim", 0),
                    bs = r4d_geti_or(a, "block_size", 0);
    if (L < 8 || R < 2 || (R & 1) || ((L + R) & 1) || bs < 1 || r4d_numel(w) < L)
        return R4D_NO(RAD_E_SHAPE);
    const char* mode = r4d_gets(a, "mode");
    int gptj = 1, mc = 0;
    if (!mode) return R4D_NO(RAD_E_SCHEMA);
    if (!std::strcmp(mode, "gptj")) mc = 0;
    else if (!std::strcmp(mode, "imrope_gptj")) mc = 3;
    else return R4D_NO(RAD_E_UNSUPPORTED);
    int sec[3] = { 0, 0, 0 }, n_sec = 0;
    for (const char* v = r4d_gets(a, "sections"); v && *v;) {
        char* e = nullptr;
        const long long x = std::strtol(v, &e, 10);
        if (e == v) break;
        if (x <= 0 || n_sec >= 3) return R4D_NO(RAD_E_SHAPE);
        sec[n_sec++] = (int)x;
        v = e;
    }
    long long M = 0;
    const long long pitch = r4d_rows_pitch(row, L + R, &M);
    if (pitch < 0) return R4D_NO(RAD_E_STRIDE);
    const long long T = r4d_numel(sm);
    if (T < 1 || M < T || T > 65535) return R4D_NO(RAD_E_SHAPE);
    const bool multi = pos->rank >= 2;
    const long long Mp = multi ? pos->shape[1] : r4d_numel(pos);
    if (Mp < T) return R4D_NO(RAD_E_SHAPE);
    int plane = 0;
    if (multi) {
        if (mc != 3 || n_sec != 3 || pos->shape[0] < 3) return R4D_NO(RAD_E_SHAPE);
        plane = (int)(pos->stride[0] >= pos->shape[1] ? pos->stride[0] : pos->shape[1]);
    }
    if (kv->rank != 4 || kv->shape[1] != 1 || kv->shape[2] != bs) return R4D_NO(RAD_E_SHAPE);
    /* The bf16 row is the row's L + R columns; the int8 row is codes, scales and the rope columns
     * as they are, so its extent is another number and its row must start 16-byte aligned. */
    if (kvi8) {
        if (L % (long long)r4d_row_i8::kBlock ||
            kv->shape[3] != r4d_row_i8::row_bytes((int)L, (int)R))
            return R4D_NO(RAD_E_SHAPE);
        if (!r4d_aligned(kv->data, 16)) return R4D_NO(RAD_E_ALIGN);
    } else if (kv->shape[3] != L + R) return R4D_NO(RAD_E_SHAPE);
    const double theta = r4d_getf(a, "theta", 10000.0), eps = r4d_getf(a, "eps", 1e-6),
                 scale = r4d_getf(a, "scale", 1.0);
    if (!(theta > 0.0) || !(eps >= 0.0) || !(scale > 0.0)) return R4D_NO(RAD_E_INVAL);
    if (!r4d_aligned(row->data, 2)) return R4D_NO(RAD_E_ALIGN);

    MlaRowFront p{};
    p.row = (uint16_t*)row->data; p.gain = w->data; p.pos = (const int32_t*)pos->data;
    p.slot = (const int32_t*)sm->data; p.kv = (uint16_t*)kv->data;
    p.L = (uint32_t)L; p.R = (uint32_t)R; p.pitch = (uint32_t)pitch;
    p.block_size = (uint32_t)bs; p.n_blocks = (uint32_t)kv->shape[0]; p.plane = (uint32_t)plane;
    p.eps = (float)eps; p.theta = (float)theta; p.rscale = (float)scale;
    p.mode = mc; p.gptj = gptj; p.s0 = sec[0]; p.s1 = sec[1]; p.s2 = sec[2]; p.n_sec = n_sec;
    p.i8 = kvi8 ? 1 : 0;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && T <= 64;
#define R4D_MRF(WF_, CH_)                                                                          \
    R4D_EMIT(s, (mla_row_front_kernel<WF_, CH_>), dim3((uint32_t)T), dim3(kThreads), 0, p)
    const bool wf = w->dtype == RAD_F32;
    return (wf ? (ch ? R4D_MRF(true, r4dchain) : R4D_MRF(true, R4dUnchained))
               : (ch ? R4D_MRF(false, r4dchain) : R4D_MRF(false, R4dUnchained)))
                   == RAD_OK ? RAD_OK : RAD_E_DEVICE;
#undef R4D_MRF
}
