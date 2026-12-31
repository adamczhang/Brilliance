#include "solokvk.h"
#include <hip/hip_runtime.h>

namespace {
constexpr int G = 2, HD = 256, DR = 64, DN = 192, RR = 192, DA = 1856, W = RR + DA;
constexpr int H = 16, INR = G * DR, INN = G * DN, INV = G * HD;
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__global__ void attn_kernel(const uint16_t* q0, const uint16_t* k0, const uint16_t* v0,
                            const uint16_t* cache, const uint16_t* dkr0, const uint16_t* dkn0,
                            const uint16_t* dv0, const float* far0, uint16_t* out, long long T,
                            long long q_ld, long long k_ld, long long v_ld, float scale) {
    const int row = (int)blockIdx.y, h = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int g = h / (H / G);
    __shared__ float qeff[RR], qt[DA], cbar[DA], red[256];
    __shared__ float sm, sl, scorr, sw;
    const float fs = expf(fminf(fmaxf(far0[g], -1.5f), 1.5f));
    /* q and k are the arch's own buffers: per head, rope DR then nope DN. */
    const uint16_t* qr = q0 + (size_t)row * q_ld + (size_t)h * HD;
    const uint16_t* qn = qr + DR;
    const uint16_t* dkr = dkr0 + (size_t)g * DR * RR;
    const uint16_t* dkn = dkn0 + (size_t)g * DN * DA;
    for (int r = tid; r < RR; r += blockDim.x) {
        float s = 0.f;
        for (int d = 0; d < DR; ++d) s += bf2f(qr[d]) * bf2f(dkr[d * RR + r]);
        qeff[r] = s * scale * fs;
    }
    for (int a = tid; a < DA; a += blockDim.x) {
        float s = 0.f;
        for (int d = 0; d < DN; ++d) s += bf2f(qn[d]) * bf2f(dkn[d * DA + a]);
        qt[a] = s * scale * fs;
        cbar[a] = 0.f;
    }
    if (tid == 0) { sm = -INFINITY; sl = 0.f; }
    __syncthreads();
    for (long long t = 0; t < T; ++t) {
        const uint16_t* cr = cache + (size_t)t * W;
        float part = 0.f;
        for (int r = tid; r < RR; r += blockDim.x) part += qeff[r] * bf2f(cr[r]);
        for (int a = tid; a < DA; a += blockDim.x) part += qt[a] * bf2f(cr[RR + a]);
        red[tid] = part;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) red[tid] += red[tid + st];
            __syncthreads();
        }
        if (tid == 0) {
            const float sc = red[0];
            const float mn = fmaxf(sm, sc);
            scorr = sm == -INFINITY ? 0.f : expf(sm - mn);
            sw = expf(sc - mn);
            sl = sl * scorr + sw;
            sm = mn;
        }
        __syncthreads();
        for (int a = tid; a < DA; a += blockDim.x)
            cbar[a] = cbar[a] * scorr + sw * bf2f(cr[RR + a]);
        __syncthreads();
    }
    if (tid == 0) {
        const uint16_t* krs = k0 + (size_t)row * k_ld + (size_t)g * HD;
        float s = 0.f;
        /* full head_dim self score, as the official engine's s_self (q_rot* . k_full*) */
        for (int d = 0; d < HD; ++d) s += bf2f(qr[d]) * bf2f(krs[d]);
        s *= scale;
        const float mn = fmaxf(sm, s);
        scorr = sm == -INFINITY ? 0.f : expf(sm - mn);
        sw = expf(s - mn);
        sl = sl * scorr + sw;
        sm = mn;
    }
    __syncthreads();
    for (int a = tid; a < DA; a += blockDim.x) cbar[a] *= scorr;
    __syncthreads();
    const double inv = 1.0 / (double)(sl > 0.f ? sl : 1.f);
    const uint16_t* dvl = dv0 + (size_t)g * HD * DA;
    const uint16_t* vsl = v0 + (size_t)row * v_ld + (size_t)g * HD;
    for (int d = tid; d < HD; d += blockDim.x) {
        float s = 0.f;
        const uint16_t* dvr = dvl + (size_t)d * DA;
        for (int a = 0; a < DA; ++a) s += cbar[a] * bf2f(dvr[a]);
        s = (float)((double)s * inv + (double)sw * inv * bf2f(vsl[d]));
        out[((size_t)row * H + h) * HD + d] = f2bf(s);
    }
}
}  // namespace

extern "C" int solokvk_dev_attn(const RadArgs* a, RadStream stream) {
    SolokvAttnCall c{};
    const int rc = solokvk_attn_args(a, &c);
    if (rc != RAD_OK) return rc;
    attn_kernel<<<dim3(H, (unsigned)c.M), 256, 0, (hipStream_t)stream>>>(
        c.q, c.k, c.v, c.cache, c.d_k_rope, c.d_k_nope, c.d_v, c.far, c.out, (long long)c.T,
        (long long)c.q_ld, (long long)c.k_ld, (long long)c.v_ld, c.scale);
    return RAD_OK;
}
