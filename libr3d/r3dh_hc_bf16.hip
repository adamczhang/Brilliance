// r3dh_hc_bf16.hip -- the gated residual (hyper-connections): hc_enter and hc_write.
//
// Qwen4-Exp carries a residual stream `hc` times the model width, with no pre-norm and no residual
// add: every block reads a data-dependent mix of the hc sub-streams and writes its output back into
// all of them with hc data-dependent gains. Schema: docs/OPS.md; composition:
// arch/common/rad_block_hc.h.
//
// `hc_enter` starts the stream (the embedding lookup's result copied into every sub-stream), and
// `hc_write` adds a block's gated product back into every sub-stream, in place on the unnormed
// stream. `hc_project` is the control vector's projection over the streams.
//
// Returns a negative code instead of throwing, for the reason given in r3dh_gemm_fp8a8.hip.
#include "r3dh_chain.h"
#include "r3dh.h"
#include "r3dh_args.h"
#include "r3dh_emit.h"
#include "r3dh_common.h"
#include "r3dh_gdn_args.h"
#include "r3dh_gdn_wmma.h"
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kHcMax   = 8;      // streams; the reference refuses hc <= 1 and nothing needs > 8

/* ============================================================== hc_enter
 *
 * h[c][i] = x[i] for every stream. One launch per step; its own op because the embedding lookup's
 * weight is [vocab, n] and a wide output would need a different weight shape. */
__global__ __launch_bounds__(kThreads)
void hc_enter_kernel(const unsigned short* __restrict__ x, unsigned short* __restrict__ h,
                     long long rows, long long n, int hc, long long xrow, long long hrow) {
    const long long r = blockIdx.x;
    if (r >= rows) return;
    const unsigned short* xp = x + r * xrow;
    unsigned short*       hp = h + r * hrow;
    for (long long i = (long long)blockIdx.y * kThreads + threadIdx.x; i < n; i += (long long)gridDim.y * kThreads) {
        const unsigned short v = xp[i];
        for (int c = 0; c < hc; ++c) hp[(long long)c * n + i] = v;
    }
}

/* ============================================================== hc_write
 *
 * h[c][i] += inj[c] * y[i], in place on the unnormed stream: the read's normalisation feeds the
 * block input and gates only, never the residual. */
__device__ __forceinline__ void hc_write_kernel_body(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                     unsigned short* __restrict__ h,
                     long long rows, long long n, int hc, long long yrow, long long irow, long long hrow) {
    const long long r = blockIdx.x;
    if (r >= rows) return;
    /* Gains go through LDS, not a register array: with a runtime `hc`, `g[c]` would be a dynamic
     * private index, which the compiler spills to scratch. */
    __shared__ float s_g[kHcMax];
    if ((int)threadIdx.x < hc) s_g[threadIdx.x] = bf2f(inj[r * irow + threadIdx.x]);
    __syncthreads();
    const unsigned short* yp = y + r * yrow;
    unsigned short*       hp = h + r * hrow;
    for (long long i = (long long)blockIdx.y * kThreads + threadIdx.x; i < n; i += (long long)gridDim.y * kThreads) {
        const float v = bf2f(yp[i]);
        for (int c = 0; c < hc; ++c) {
            unsigned short* p = hp + (long long)c * n + i;
            *p = f2bf(bf2f(*p) + s_g[c] * v);
        }
    }
}

/* hc_write_kernel's chained form (r3dh_chain.h): the body above, bracketed so every block waits once and adds once. */
template <class CH = HaloUnchained>
__global__ __launch_bounds__(kThreads)
void hc_write_kernel(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                     unsigned short* __restrict__ h,
                     long long rows, long long n, int hc, long long yrow, long long irow, long long hrow) {
    if (CH::on) r3dh_chain_wait();
    hc_write_kernel_body(y, inj, h, rows, n, hc, yrow, irow, hrow);
    if (CH::on) r3dh_chain_done();
}

/* Vectorized hc_enter / hc_write for hc == 4, 16-byte aligned rows, n multiple of 8:
 * zero LDS, zero __syncthreads(), 8x fewer blocks, 100% 16-byte coalesced uint4 loads/stores,
 * bit-identical f2bf(bf2f(*p) + g * v) arithmetic. */
__global__ __launch_bounds__(kThreads)
void hc_enter_vec4_kernel(const uint4* __restrict__ x, uint4* __restrict__ h,
                          long long rows, long long n8, long long xrow8, long long hrow8) {
    const long long r = blockIdx.x;
    if (r >= rows) return;
    const long long i = (long long)blockIdx.y * kThreads + threadIdx.x;
    if (i >= n8) return;
    const uint4 v = x[r * xrow8 + i];
    uint4* hp = h + r * hrow8 + i;
    hp[0 * n8] = v;
    hp[1 * n8] = v;
    hp[2 * n8] = v;
    hp[3 * n8] = v;
}

template <class CH = HaloUnchained>
__global__ __launch_bounds__(kThreads)
void hc_write_vec4_kernel(const uint4* __restrict__ y, const unsigned short* __restrict__ inj,
                          uint4* __restrict__ h,
                          long long rows, long long n8, long long yrow8, long long irow, long long hrow8) {
    if (CH::on) r3dh_chain_wait();
    const long long r = blockIdx.x;
    if (r < rows) {
        const long long i = (long long)blockIdx.y * kThreads + threadIdx.x;
        if (i < n8) {
            const unsigned short* ir = inj + r * irow;
            const float g[4] = { bf2f(ir[0]), bf2f(ir[1]), bf2f(ir[2]), bf2f(ir[3]) };
            const uint4 yv = y[r * yrow8 + i];
            const float yf[8] = {
                bf2f((unsigned short)(yv.x & 0xffffu)), bf2f((unsigned short)(yv.x >> 16)),
                bf2f((unsigned short)(yv.y & 0xffffu)), bf2f((unsigned short)(yv.y >> 16)),
                bf2f((unsigned short)(yv.z & 0xffffu)), bf2f((unsigned short)(yv.z >> 16)),
                bf2f((unsigned short)(yv.w & 0xffffu)), bf2f((unsigned short)(yv.w >> 16)),
            };
            uint4* hp = h + r * hrow8 + i;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float gc = g[c];
                const uint4 hv = hp[(long long)c * n8];
                const unsigned lo0 = f2bf(bf2f((unsigned short)(hv.x & 0xffffu)) + gc * yf[0]);
                const unsigned hi0 = f2bf(bf2f((unsigned short)(hv.x >> 16))      + gc * yf[1]);
                const unsigned lo1 = f2bf(bf2f((unsigned short)(hv.y & 0xffffu)) + gc * yf[2]);
                const unsigned hi1 = f2bf(bf2f((unsigned short)(hv.y >> 16))      + gc * yf[3]);
                const unsigned lo2 = f2bf(bf2f((unsigned short)(hv.z & 0xffffu)) + gc * yf[4]);
                const unsigned hi2 = f2bf(bf2f((unsigned short)(hv.z >> 16))      + gc * yf[5]);
                const unsigned lo3 = f2bf(bf2f((unsigned short)(hv.w & 0xffffu)) + gc * yf[6]);
                const unsigned hi3 = f2bf(bf2f((unsigned short)(hv.w >> 16))      + gc * yf[7]);
                hp[(long long)c * n8] = make_uint4(
                    lo0 | (hi0 << 16), lo1 | (hi1 << 16),
                    lo2 | (hi2 << 16), lo3 | (hi3 << 16));
            }
        }
    }
    if (CH::on) r3dh_chain_done();
}

/* ============================================================== hc_project
 *
 * The control vector (core/cvec.h): h[s] -= scale * (h[s] . v) * v for each of the hc streams of a
 * row whose `on` flag is 1 -- llama.cpp's `--cvec-mode project`, issued after a layer's write into
 * the stream. ONE direction for every stream: the dot is per stream, against the same v. One
 * workgroup per (row, stream), and a zero flag is not read and not written, so an unprojected
 * request's stream is the stock model's.
 *
 * A nonzero flag also names the row's direction and mode: positive `sw` projects along the n
 * floats at `v + (sw - 1)` (1 is `v` itself), negative `sw` adds `scale * d` with `d` at
 * `v + (-sw - 1)` (-1 is `v` itself). With control-vector slots each row of one launch reads its
 * own slot's block of the table, and projection and additive rows may share one launch. */
__global__ __launch_bounds__(kThreads)
void hc_project_kernel(unsigned short* __restrict__ h, const float* __restrict__ v,
                       const int32_t* __restrict__ on, long long rows, long long n, long long hrow, long long vsep,
                       float scale) {
    const long long r = blockIdx.x;
    if (r >= rows) return;
    const int32_t sw = on[r];
    if (sw == 0) return;                   /* a row's switch: the whole workgroup takes it */
    unsigned short* hp = h + r * hrow + (long long)blockIdx.y * n;
    if (sw < 0) {
        const float* __restrict__ d = v + (-(long long)sw - 1) + (long long)blockIdx.y * vsep;
        for (long long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + scale * d[i]);
        return;
    }
    const float* __restrict__ d = v + ((long long)sw - 1) + (long long)blockIdx.y * vsep; /* this row's direction */

    float acc = 0.0f;
    for (long long i = threadIdx.x; i < n; i += kThreads) acc += bf2f(hp[i]) * d[i];
    /* A wave sums itself and the waves meet in LDS, at kWave 32: the shuttle is the wave's own
     * width here, not the 64 a 64-wide __shfl_down would assume but gfx12 does not run. */
    __shared__ float s_g[kWaves];
    const float w = r3dh_wave_sum(acc);
    if ((threadIdx.x % kWave) == 0) s_g[threadIdx.x / kWave] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        for (int k = 0; k < kWaves; ++k) g += s_g[k];
        s_g[0] = g * scale;
    }
    __syncthreads();

    const float g = s_g[0];
    for (long long i = threadIdx.x; i < n; i += kThreads) hp[i] = f2bf(bf2f(hp[i]) - g * d[i]);
}
}  // namespace

enum { HCE_X = 0, HCE_H };
enum { HCW_Y = 0, HCW_INJ, HCW_H };

static int hc_common(const RadArgs* a, const RadTensor* h, long long* rows, long long* n,
                     long long* hc, long long* hrow, long long hc_min = 2) {
    *n  = r3dh_geti_or(a, "n", 0);
    *hc = r3dh_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc < hc_min || *hc > kHcMax) return R3DH_NO(RAD_E_SHAPE);
    const long long HN = *n * *hc;
    *hrow = r3dh_rows_pitch(h, HN, rows);
    if (*hrow < 0 || *rows <= 0) return R3DH_NO(RAD_E_STRIDE);
    return RAD_OK;
}

extern "C" int r3d_rad_hc_enter(const RadArgs* a, RadStream s) {
    const RadTensor* x = r3dh_opt(a, HCE_X);
    const RadTensor* h = r3dh_opt(a, HCE_H);
    if (!x || !h) return R3DH_NO(RAD_E_INVAL);
    R3DH_DT(x, RAD_BF16); R3DH_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long xrows = 0;
    const long long xrow = r3dh_rows_pitch(x, n, &xrows);
    if (xrow < 0 || xrows < rows) return R3DH_NO(RAD_E_STRIDE);

    static const bool vec_on = [] {
        const char* e = std::getenv("RADIANCE_R3D_HC_WRITE_VEC");
        return !(e && e[0] == '0' && !e[1]);
    }();
    if (vec_on && hc == 4 && (n & 7) == 0 && (xrow & 7) == 0 && (hrow & 7) == 0 &&
        (((uintptr_t)x->data | (uintptr_t)h->data) & 15u) == 0) {
        const long long n8 = n >> 3;
        const unsigned blocks = (unsigned)((n8 + kThreads - 1) / kThreads);
        hipLaunchKernelGGL(hc_enter_vec4_kernel, dim3((unsigned)rows, blocks), dim3(kThreads), 0,
                           (hipStream_t)s, (const uint4*)x->data, (uint4*)h->data,
                           rows, n8, xrow >> 3, hrow >> 3);
        return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
    }

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(hc_enter_kernel, dim3((unsigned)rows, blocks), dim3(kThreads), 0,
                       (hipStream_t)s, (const unsigned short*)x->data, (unsigned short*)h->data,
                       (long long)rows, (long long)n, (int)hc, (long long)xrow, (long long)hrow);
    return hipGetLastError() == hipSuccess ? RAD_OK : R3DH_NO(RAD_E_DEVICE);
}

extern "C" int r3d_rad_hc_write(const RadArgs* a, RadStream stream) {
    const RadTensor* y   = r3dh_opt(a, HCW_Y);
    const RadTensor* inj = r3dh_opt(a, HCW_INJ);
    const RadTensor* h   = r3dh_opt(a, HCW_H);
    if (!y || !inj || !h) return R3DH_NO(RAD_E_INVAL);
    R3DH_DT(y, RAD_BF16); R3DH_DT(inj, RAD_BF16); R3DH_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long yrows = 0, irows = 0;
    const long long yrow = r3dh_rows_pitch(y, n, &yrows);
    const long long irow = r3dh_rows_pitch(inj, hc, &irows);
    if (yrow < 0 || irow < 0 || yrows < rows || irows < rows) return R3DH_NO(RAD_E_STRIDE);

    static const bool vec_on = [] {
        const char* e = std::getenv("RADIANCE_R3D_HC_WRITE_VEC");
        return !(e && e[0] == '0' && !e[1]);
    }();
    if (vec_on && hc == 4 && (n & 7) == 0 && (yrow & 7) == 0 && (hrow & 7) == 0 &&
        (((uintptr_t)y->data | (uintptr_t)h->data) & 15u) == 0) {
        const long long n8 = n >> 3;
        const unsigned blocks = (unsigned)((n8 + kThreads - 1) / kThreads);
#define R3DH_HCW4(CH)                                                                             \
        R3DH_EMIT(stream, hc_write_vec4_kernel<CH>, dim3((unsigned)rows, blocks), dim3(kThreads), 0, \
                  (const uint4*)y->data, (const unsigned short*)inj->data,                        \
                  (uint4*)h->data, rows, n8, yrow >> 3, irow, hrow >> 3)
        const int erc = r3dh_geti_or(a, "chain", 0) != 0 && rows <= 64 ? R3DH_HCW4(r4dchain)
                                                                       : R3DH_HCW4(HaloUnchained);
#undef R3DH_HCW4
        return erc;
    }

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    /* The chained form (r3dh_chain.h) where the row resolved with `chain`. */
#define R3DH_HCW(CH)                                                                              \
    R3DH_EMIT(stream, hc_write_kernel<CH>, dim3((unsigned)rows, blocks), dim3(kThreads), 0,       \
              (const unsigned short*)y->data, (const unsigned short*)inj->data,                   \
              (unsigned short*)h->data, (long long)rows, (long long)n, (int)hc, (long long)yrow, (long long)irow,      \
              (long long)hrow)
    const int erc = r3dh_geti_or(a, "chain", 0) != 0 && rows <= 64 ? R3DH_HCW(r4dchain)
                                                                  : R3DH_HCW(HaloUnchained);
#undef R3DH_HCW
    return erc;
}

enum { HCP_H = 0, HCP_V, HCP_ON };

/* The control vector's projection. `v` is one layer's unit direction, [n], used for EVERY stream
 * (the dot is per stream against the same direction): a [hc, n] table is refused here rather than
 * read as one direction a stream, which is what a per-stream offset would silently do. */
extern "C" int r3d_rad_hc_project(const RadArgs* a, RadStream stream) {
    const RadTensor* h  = r3dh_opt(a, HCP_H);
    const RadTensor* v  = r3dh_opt(a, HCP_V);
    const RadTensor* on = r3dh_opt(a, HCP_ON);
    if (!h || !v || !on) return R3DH_NO(RAD_E_INVAL);
    R3DH_DT(h, RAD_BF16); R3DH_DT(v, RAD_F32); R3DH_DT(on, RAD_I32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const long long vsep = r3dh_geti_or(a, "vsep", 0);
    if (vsep != 0 && vsep != n) return R3DH_NO(RAD_E_SHAPE);
    long long vrows = 0, onrows = 0;
    if (r3dh_rows_pitch(v, n, &vrows) < 0 || (vsep == 0 ? vrows != 1 : vrows < hc))
        return R3DH_NO(RAD_E_STRIDE);
    if (r3dh_rows_pitch(on, 1, &onrows) < 0 || onrows < rows) return R3DH_NO(RAD_E_STRIDE);

    return R3DH_EMIT(stream, hc_project_kernel, dim3((unsigned)rows, (unsigned)hc), dim3(kThreads),
                    0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (long long)rows, (long long)n, (long long)hrow, (long long)vsep,
                    (float)r3dh_getf(a, "scale", 1.0));
}
