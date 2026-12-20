// MODIFIED for Brilliance: 64-bit HC indexing and launch slots on LLP64, no launch chaining or Windows device trap.
/* q4g_hc.hip -- hc_read and hc_write_read for bf16 mixing matrices at the decode band (1..8 rows), as
 * plugin rows behind the switch Q4G_HC (q4g_plugin.cpp). Off (0, the default) the rows are not
 * declared and Radiance serves these ops as before.
 *
 * MODIFIED from Radiance 2.9.0's libr4d/r4d_hc_bf16.hip (tag v2.9.0, commit acd90986; rotated-only outputs as in v2.10.0, 666dc202, Apache-2.0,
 * LICENSE.radiance): only the bf16 per-row decode path is kept (the E4M3, tiled, prefill and G/S
 * forms are left out), the kernels carry a q4g_ prefix, and the forms below are added. The kept
 * bodies are Radiance's text with the E4M3 branches removed; their comments are Radiance's.
 *
 *   Q4G_HC=1  HC0: the copy. Radiance's launch decisions at rows <= 8 (kernel A or A with the write,
 *             then the fused up-mix, or the unfused fallbacks), so the bytes are Radiance's.
 *   Q4G_HC=2  HC1: as HC0, with kernel A's preloaded prologue (every load of h, the gain and, for
 *             hc_write_read, y issued at once) at hc 4, n 2560 for bf16 too. Radiance has it only
 *             for E4M3, whose N is stored in natural order; here N goes to the transposed layout
 *             (wave_dot_swz) one element at a time. Same values in the same order.
 *   Q4G_HC=3  HC2: as HC1, and kernels A and B as one grid (q4g_hc_read_fused_kernel) at 1..
 *             Q4G_HC_FMAX rows (default 7), lowrank 320: B blocks wait on a ticket-ordered counter
 *             as Radiance's E4M3 fused grid does, and each B wave loads its eight rows of W_up
 *             before the wait. Same bodies and order, so the same bytes.
 *
 * The arrival and ticket counters are hc_mix_ctr's per-stream block, copied: a self-resetting
 * counter cannot live in the engine's scratch, which is neither zeroed nor kept between launches. */
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <utility>
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "q4g_rows.h"

// Match the upstream exact build. Keep -ffp-contract=off on the target too.
#if defined(__FAST_MATH__) || defined(Q4G_FMA) || defined(Q4G_I8)
#error "q4g requires exact arithmetic without fast math, Q4G_FMA or Q4G_I8"
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace {

/* ---- r4d_gdn_args.h (Radiance 2.9.0) */
static inline int r4d_dt(const RadTensor* t, uint32_t want) {
    if (!t) return RAD_OK;                       /* an absent optional operand has no dtype */
    return t->dtype == want ? RAD_OK : RAD_E_DTYPE;
}
#define R4D_DT(t, want)                                                                            \
    do { const int _d = r4d_dt((t), (want)); if (_d != RAD_OK) return R4D_NO(_d); } while (0)

/* ---- r4d_gdn_wmma.h (Radiance 2.9.0): the bf16 conversions. */
// Software f32 -> bf16 (gfx1201 has no convert). Round-half-away (u + 0x8000) is one add where
// RTNE needs bfe + add3 + shift; they differ only when the discarded bits are exactly 0x8000.
__device__ __forceinline__ unsigned short f2bf(float f) {
  return (unsigned short)((__builtin_bit_cast(unsigned, f) + 0x8000u) >> 16);
}
// Pack two floats into one dword of bf16 in 3 instructions (2 adds + v_perm_b32)
// instead of 2 converts plus a shift/or.
__device__ __forceinline__ unsigned f2bf2(float a, float b) {
  unsigned ua = __builtin_bit_cast(unsigned, a) + 0x8000u;
  unsigned ub = __builtin_bit_cast(unsigned, b) + 0x8000u;
  return __builtin_amdgcn_perm(ub, ua, 0x07060302u);   // {b_hi16, a_hi16}
}
__device__ __forceinline__ float bf2f(unsigned short h) {
  return __builtin_bit_cast(float, (unsigned)h << 16);
}

/* ---- r4d_hc_bf16.hip (Radiance 2.9.0) from here, bf16 only. */
constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kHcMax   = 8;      // streams; the reference refuses hc <= 1 and nothing needs > 8
constexpr int kDownTAMax = 64;   // columns of W_down a workgroup owns, at most
constexpr int kUpRows  = 64;     // rows of W_up a workgroup owns
constexpr int kWantWG  = 64;     // workgroups worth launching, when the CU count cannot be read

/* Returns WGPs, not CUs: `hipDeviceProp_t::multiProcessorCount` reports WGPs on RDNA, two CUs
 * each (the R9700 has 64 CUs in 32 WGPs). Left as is on purpose: it is a floor on workgroups worth
 * launching, and here grids of 40, 80 and 160 perform the same. */
static inline int want_wg() {
    static const int v = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return kWantWG;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return kWantWG;
        return pr.multiProcessorCount > 0 ? pr.multiProcessorCount : kWantWG;
    }();
    return v;
}

constexpr int kUpTB    = 128;    // CHANNELS a workgroup owns -- and one fp8 scale group
constexpr int kFp8Grp  = 128;
constexpr int kDotU    = 4;      // 512-byte loads a wave keeps in flight over a long long weight row

__device__ __forceinline__ float sigmoidf_(float v) { return 1.0f / (1.0f + __expf(-v)); }
__device__ __forceinline__ float siluf_(float v)    { return v * sigmoidf_(v); }
__device__ __forceinline__ float nbf(float v)       { return bf2f(f2bf(v)); }

/* bf16 in whole registers (pairs packed with f2bf2, same rounding as f2bf; lone bf16 loaded
 * zero-extended), the same bits. */
__device__ __forceinline__ uint4 f2bf8(const float (&f)[8]) {
    return make_uint4(f2bf2(f[0], f[1]), f2bf2(f[2], f[3]), f2bf2(f[4], f[5]), f2bf2(f[6], f[7]));
}
/* Read through a global pointer; through a generic one the load is still flat_load_d16_b16. */
typedef __attribute__((address_space(1))) const unsigned short* hc_gu16;
__device__ __forceinline__ uint32_t bfw(const unsigned short* p) { return *(hc_gu16)p; }
__device__ __forceinline__ float    bfw_f(uint32_t w)            { return __uint_as_float(w << 16); }

/* On the VALU, not the LDS crossbar (r4d_common.h). Bit-identical: same lanes, same order. */
__device__ __forceinline__ float wave_sum(float v) { return r4d_wave_sum(v); }

/* A barrier that orders LDS only (global loads stay in flight across it). */
__device__ __forceinline__ void hc_lds_barrier() {
    // Brilliance's gfx12 barrier waits for LDS stores before the workgroup rendezvous.
    lds_barrier();
}

/* ============================================================== hc_write
 *
 * h[c][i] += inj[c] * y[i], in place on the unnormed stream: the read's normalisation feeds the
 * block input and gates only, never the residual. */
#define HC_WRITE_PARAMS                                                                            \
    const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,                  \
    unsigned short* __restrict__ h, long long rows, long long n, int hc, long long yrow, long long irow, long long hrow
__device__ __forceinline__ void hc_write_body(HC_WRITE_PARAMS) {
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

__global__ __launch_bounds__(kThreads)
void q4g_hc_write_kernel(HC_WRITE_PARAMS) {
    hc_write_body(y, inj, h, rows, n, hc, yrow, irow, hrow);
}
#undef HC_WRITE_PARAMS

/* A wave's dot product of the LDS vector with a contiguous bf16 row, using 512-byte loads but
 * summing in the scalar form's order: the wide load is staged through LDS and each lane reads back
 * its strided subset, ascending (lane L sums j = L, L+32, ...). `stage` is this wave's own
 * 256-entry slot, so no barrier is needed: a wave's LDS operations complete in order.
 *
 * An unaligned row (base or `HN % 8`) falls back to the scalar loop. */
__device__ __forceinline__ float sv_at(const unsigned short* p, long long i) { return bf2f(p[i]); }
__device__ __forceinline__ float sv_at(const float* p, long long i) { return p[i]; }

/* `kU` is how many loads a wave keeps in flight. Bit-identical: the summation order is unchanged,
 * only arrival time moves. */
template <int kU, typename SV>
__device__ __forceinline__ float wave_dot_lds(const SV* __restrict__ sv,
                                              const unsigned short* __restrict__ wr, long long HN,
                                              int lane, unsigned short* stage) {
    constexpr long long kPer = kWave * 8;
    float acc = 0.0f;
    long long  j = 0;
    if (((uintptr_t)wr & 15u) == 0u) {
        if (kU > 1) {
            for (; j + kPer * kU <= HN; j += kPer * kU) {
                uint4 v[kU > 1 ? kU : 1];
#pragma unroll
                for (int u = 0; u < kU; ++u)
                    v[u] = *(const uint4*)(wr + j + (long long)u * kPer + lane * 8);
#pragma unroll
                for (int u = 0; u < kU; ++u) {
                    *(uint4*)(stage + lane * 8) = v[u];
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int jj = lane + t * kWave;
                        acc += sv_at(sv, j + (long long)u * kPer + jj) * bf2f(stage[jj]);
                    }
                }
            }
        }
        for (; j + kPer <= HN; j += kPer) {
            *(uint4*)(stage + lane * 8) = *(const uint4*)(wr + j + lane * 8);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jj = lane + t * kWave;
                acc += sv_at(sv, j + jj) * bf2f(stage[jj]);
            }
        }
    }
    for (long long i = j + lane; i < HN; i += kWave) acc += sv_at(sv, i) * bf2f(wr[i]);
    return acc;
}

/* Swizzled form: N is held in LDS transposed within each 256-element chunk (logical p at physical
 * (p % 32) * 8 + (p / 32)), and the weight is transposed by the load (global_load_tr_b128), so lane
 * L multiplies elements L, L+32, ... L+224 in ascending order. Requires n % 256 == 0 so a chunk
 * never straddles a sub-stream (the `swz` flag). Bit-identical to wave_dot_lds. */
template <int kU>
__device__ __forceinline__ float wave_dot_swz(const unsigned short* __restrict__ sv,
                                              const unsigned short* __restrict__ wr, long long HN,
                                              int lane) {
    constexpr long long kPer = kWave * 8;
    const long long woff = 8 * (long long)(lane / 8) + 32 * (long long)(lane % 8);
    float acc = 0.0f;
    long long  j = 0;
    for (; j + kPer * kU <= HN; j += kPer * kU) {
        uint4 v[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u)
            v[u] = __builtin_bit_cast(uint4, load_tr_b128(wr + j + (long long)u * kPer + woff));
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const uint4 g = *(const uint4*)(sv + j + (long long)u * kPer + lane * 8);
            const unsigned short* gp = (const unsigned short*)&g;
            const unsigned short* wp = (const unsigned short*)&v[u];
#pragma unroll
            for (int t = 0; t < 8; ++t) acc += bf2f(gp[t]) * bf2f(wp[t]);
        }
    }
    for (; j + kPer <= HN; j += kPer) {
        const uint4 g = *(const uint4*)(sv + j + lane * 8);
        const unsigned short* gp = (const unsigned short*)&g;
        const uint4 w = __builtin_bit_cast(uint4, load_tr_b128(wr + j + woff));
        const unsigned short* wp = (const unsigned short*)&w;
#pragma unroll
        for (int t = 0; t < 8; ++t) acc += bf2f(gp[t]) * bf2f(wp[t]);
    }
    return acc;
}

/* Kernel A's static LDS beside N (reduction planes and staging slots). N's dynamic allocation must
 * fit in the rest of 64 KiB, so the launcher bounds hc * n with this; the kernel asserts it. */
constexpr long long kHcReadAStaticLds = (long long)(kWaves * kHcMax + kHcMax) * (long long)sizeof(float)
                                 + (long long)kWaves * kWave * 8 * (long long)sizeof(unsigned short);

/* ============================================================== hc_read, kernel A
 *
 * The grouped norm, then `d = silu(W_down @ N / hc)` for this workgroup's `ta` columns. One
 * workgroup also produces the hc inject gains and publishes the per-stream norm scales for kernel
 * B, which reads only its own 128 channels of `h` and so cannot recompute them.
 *
 * HCP and PER, when nonzero, are hc and n / kThreads known at compile time (4 and 10 at
 * Flash-Next's shape). Thread t's elements of `h` are then t + e * kThreads for e < HCP * PER, the
 * stream being e / PER, so every one of them and of the norm weight can be loaded before the first
 * is used. The sums and N take the same values in the same order, so the output is bit-identical
 * to the loops below.
 *
 * q4g (HC1): Radiance builds the preloaded forms for E4M3 only, whose dot reads N in natural order.
 * Here they also serve bf16: with `swz`, element e of thread tid (logical offset tid in the chunk
 * starting at e * kThreads) is stored at the transposed position (tid % 32) * 8 + tid / 32 of that
 * chunk, which is where the plain path's 16-byte stores put it. */
template <int HCP = 0, int PER = 0, bool WR = false>
__device__ __forceinline__ void hc_read_a_body(const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const unsigned short* __restrict__ down,
                      const unsigned short* __restrict__ injw,
                      unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                      float* __restrict__ scaleout,
                      long long rows, long long n, int hc, long long lr, long long ta, long long hrow, long long irow,
                      float eps, float wadd, unsigned bx, unsigned by,
                      unsigned xpub,
                      const unsigned short* yv = nullptr, const unsigned short* injp = nullptr,
                      unsigned short* hw = nullptr, long long yrow = 0, long long iprow = 0) {
    /* 16-byte aligned, for the 16-byte LDS reads of the dots. */
    extern __shared__ __attribute__((aligned(16))) unsigned short sN[];   /* [hc * n], transposed per 256-element chunk */
    __shared__ float s_part[kWaves][kHcMax];
    __shared__ float s_scale[kHcMax];
    /* One 256-entry staging slot per wave (4 KiB); no barrier, a wave uses only its own. */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];
    static_assert(sizeof(s_part) + sizeof(s_scale) + sizeof(s_stage) == kHcReadAStaticLds,
                  "the launcher sizes N's allocation against this kernel's static LDS");

    constexpr long long kPer = kWave * 8;

    const long long r  = by;
    if (r >= rows) return;
    const long long HN = (long long)hc * n;
    /* The inject gains get a block of their own for load balance: the grid is one wider and the
     * last block owns no columns. */
    const bool pub = (bx == xpub);
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const unsigned short* hp = h + r * hrow;

    /* The transposed layout follows from the shape: the chunk must sit inside one sub-stream
     * (n % 256) and every 16-byte group be aligned in LDS and in `h`; otherwise the plain layout,
     * with the same N. */
    const bool swz = (n % kPer == 0) && (((uintptr_t)hp   & 15u) == 0u)
                  && (((uintptr_t)down & 15u) == 0u)
                  && (!injw || ((uintptr_t)injw & 15u) == 0u);
    /* q4g (HC1): where the preloaded forms put element e of this thread in LDS. */
    const int  tpos = swz ? (tid & (kWave - 1)) * 8 + tid / kWave : tid;

    if constexpr (HCP > 0 && WR) {
        /* hc_write_read, preloaded: the WR prologue below with every load of h, y and the gain
         * issued at once. Same expressions in the same per-thread order, so bit-identical to it. */
        constexpr int kE = HCP * PER;
        if (tid < HCP) s_scale[tid] = bf2f(injp[r * iprow + tid]);
        const unsigned short* yp = yv + r * yrow;
        unsigned short* hs = hw + r * HN;
        uint32_t hv[kE], yw[PER];
        float    wv[kE];
#pragma unroll
        for (int p = 0; p < PER; ++p) yw[p] = bfw(yp + tid + (long long)p * kThreads);
#pragma unroll
        for (int e = 0; e < kE; ++e) {
            hv[e] = bfw(hp + tid + (long long)e * kThreads);
            wv[e] = w[tid + (long long)e * kThreads];
        }
        __syncthreads();
        float g[HCP];
#pragma unroll
        for (int c = 0; c < HCP; ++c) g[c] = s_scale[c];
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int e = c * PER + p;
                const unsigned short hb = f2bf(bfw_f(hv[e]) + g[c] * bfw_f(yw[p]));
                hv[e] = hb;
                if (pub) hs[tid + (long long)e * kThreads] = hb;
                const float v = bf2f(hb);
                acc += v * v;
            }
            acc = wave_sum(acc);
            if (lane == 0) s_part[wave][c] = acc;
        }
        __syncthreads();
        if (tid < HCP) {
            float ss = 0.0f;
            for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
            s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
            if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            const float sc = s_scale[c];
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int e = c * PER + p;
                sN[tpos + (long long)e * kThreads] = f2bf(bf2f((unsigned short)hv[e]) * sc * (wv[e] + wadd));
            }
        }
        __syncthreads();
    } else if constexpr (HCP > 0) {
        /* The preloaded form (see the kernel's note). */
        constexpr int kE = HCP * PER;
        uint32_t hv[kE];
        float    wv[kE];
#pragma unroll
        for (int e = 0; e < kE; ++e) {
            hv[e] = bfw(hp + tid + (long long)e * kThreads);
            wv[e] = w[tid + (long long)e * kThreads];
        }
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int p = 0; p < PER; ++p) { const float v = bfw_f(hv[c * PER + p]); acc += v * v; }
            acc = wave_sum(acc);
            if (lane == 0) s_part[wave][c] = acc;
        }
        __syncthreads();
        if (tid < HCP) {
            float ss = 0.0f;
            for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
            s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
            if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            const float sc = s_scale[c];
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int e = c * PER + p;
                sN[tpos + (long long)e * kThreads] = f2bf(bfw_f(hv[e]) * sc * (wv[e] + wadd));
            }
        }
        __syncthreads();
    } else if constexpr (WR) {
    /* hc_write_read: the previous connection's write, h' = h + inj_prev * y rounded as
     * hc_write_kernel rounds it, staged in sN; the sums of squares come from h' in the plain
     * prologue's per-thread order and N from sN in place, so N is bit-identical to a separate write
     * and read. The publishing block also stores h' to `hw` (the read's `u` scratch), and kernel B,
     * whose blocks partition the stream, reads h' there and writes it to `h`. The gains borrow
     * s_scale, rewritten only after a barrier. */
    if (tid < hc) s_scale[tid] = bf2f(injp[r * iprow + tid]);
    __syncthreads();
    const unsigned short* yp = yv + r * yrow;
    unsigned short* hs = hw + r * HN;
    constexpr int kPreW = 8;
    for (int c = 0; c < hc; ++c) {
        const long long  cb = (long long)c * n;
        const float gc = s_scale[c];
        float acc = 0.0f;
        long long  i = tid;
        for (; i + (long long)(kPreW - 1) * kThreads < n; i += (long long)kPreW * kThreads) {
            uint32_t hv[kPreW], yw[kPreW];
#pragma unroll
            for (int p = 0; p < kPreW; ++p) {
                hv[p] = bfw(hp + cb + i + (long long)p * kThreads);
                yw[p] = bfw(yp + i + (long long)p * kThreads);
            }
#pragma unroll
            for (int p = 0; p < kPreW; ++p) {
                const unsigned short hb = f2bf(bfw_f(hv[p]) + gc * bfw_f(yw[p]));
                sN[cb + i + (long long)p * kThreads] = hb;
                if (pub) hs[cb + i + (long long)p * kThreads] = hb;
                const float v = bf2f(hb);
                acc += v * v;
            }
        }
        for (; i < n; i += kThreads) {
            const unsigned short hb = f2bf(bf2f(hp[cb + i]) + gc * bf2f(yp[i]));
            sN[cb + i] = hb;
            if (pub) hs[cb + i] = hb;
            const float v = bf2f(hb);
            acc += v * v;
        }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][c] = acc;
    }
    __syncthreads();
    if (tid < hc) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
        if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
    }
    __syncthreads();
    /* N in place: transposed per 256-element chunk when `swz` holds, natural order otherwise. */
    for (int c = 0; c < hc; ++c) {
        const long long  cb = (long long)c * n;
        const float sc = s_scale[c];
        if (swz) {
            for (long long base = 0; base < n; base += (long long)kThreads * 8) {
                const long long q = base + (long long)tid * 8;
                uint4 packed = make_uint4(0u, 0u, 0u, 0u);
                if (q < n) {
                    const long long ch = cb + (q & ~(kPer - 1));
                    float out[8];
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const long long li = ch + lane + (long long)t * kWave;
                        out[t] = bf2f(sN[li]) * sc * (w[li] + wadd);
                    }
                    packed = f2bf8(out);
                }
                hc_lds_barrier();
                if (q < n) *(uint4*)(sN + cb + q) = packed;
            }
        } else {
            long long i = tid;
            for (; i + (long long)(kPreW - 1) * kThreads < n; i += (long long)kPreW * kThreads) {
                float wv[kPreW];
#pragma unroll
                for (int p = 0; p < kPreW; ++p) wv[p] = w[cb + i + (long long)p * kThreads];
#pragma unroll
                for (int p = 0; p < kPreW; ++p) {
                    const long long e = cb + i + (long long)p * kThreads;
                    sN[e] = f2bf(bf2f(sN[e]) * sc * (wv[p] + wadd));
                }
            }
            for (; i < n; i += kThreads)
                sN[cb + i] = f2bf(bf2f(sN[cb + i]) * sc * (w[cb + i] + wadd));
        }
    }
    __syncthreads();
    } else {
    constexpr int kPreSs = 8;      // n / kThreads is 10 a stream at this shape, and 12 spills
    for (int c = 0; c < hc; ++c) {
        const long long cb = (long long)c * n;
        float acc = 0.0f;
        long long  i = tid;
        for (; i + (long long)(kPreSs - 1) * kThreads < n; i += (long long)kPreSs * kThreads) {
            uint32_t hv[kPreSs];
#pragma unroll
            for (int p = 0; p < kPreSs; ++p) hv[p] = bfw(hp + cb + i + (long long)p * kThreads);
#pragma unroll
            for (int p = 0; p < kPreSs; ++p) { const float v = bfw_f(hv[p]); acc += v * v; }
        }
        for (; i < n; i += kThreads) { const float v = bf2f(hp[cb + i]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][c] = acc;
    }
    __syncthreads();
    if (tid < hc) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
        /* One workgroup publishes; the others compute the identical value. */
        if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
    }
    __syncthreads();

    /* ---- N into LDS, narrowed to bf16 where the reference narrows it. */
    for (int c = 0; c < hc; ++c) {
        const long long  cb = (long long)c * n;
        const float sc = s_scale[c];
        if (swz) {
            /* A thread owns one (chunk, lane) group: logical elements `lane + 32t`, one 16-byte
             * store at physical `q`. */
            for (long long base = 0; base < n; base += (long long)kThreads * 8) {
                const long long q = base + (long long)tid * 8;
                if (q >= n) break;
                const long long ch = cb + (q & ~(kPer - 1));
                float out[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const long long li = ch + lane + (long long)t * kWave;
                    out[t] = bfw_f(bfw(hp + li)) * sc * (w[li] + wadd);
                }
                *(uint4*)(sN + cb + q) = f2bf8(out);
            }
        } else {
            constexpr int kPreScale = 8;
            long long i = tid;
            for (; i + (long long)(kPreScale - 1) * kThreads < n; i += (long long)kPreScale * kThreads) {
                float          wv[kPreScale];
                uint32_t       hv[kPreScale];
#pragma unroll
                for (int p = 0; p < kPreScale; ++p) {
                    wv[p] = w[cb + i + (long long)p * kThreads];
                    hv[p] = bfw(hp + cb + i + (long long)p * kThreads);
                }
#pragma unroll
                for (int p = 0; p < kPreScale; ++p)
                    sN[cb + i + (long long)p * kThreads] = f2bf(bfw_f(hv[p]) * sc * (wv[p] + wadd));
            }
            for (; i < n; i += kThreads)
                sN[cb + i] = f2bf(bf2f(hp[cb + i]) * sc * (w[cb + i] + wadd));
        }
    }
    __syncthreads();
    }

    /* ---- this workgroup's columns of W_down, one wave per column. */
    const float inv_hc = 1.0f / (float)hc;
    const long long  k0 = (long long)bx * ta;
    for (long long k = k0 + wave; k < k0 + ta && k < lr; k += kWaves) {
        const unsigned short* wr = down + k * HN;
        float acc = swz ? wave_dot_swz<kDotU>(sN, wr, HN, lane)
                        : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
        acc = wave_sum(acc);
        if (lane == 0) dout[r * lr + k] = f2bf(siluf_(acc * inv_hc));
    }

    /* ---- the inject gains, on the block that owns no columns and already holds N. */
    if (pub && injw && inj) {
        for (int c = wave; c < hc; c += kWaves) {
            const unsigned short* wr = injw + (long long)c * HN;
            float acc = swz ? wave_dot_swz<kDotU>(sN, wr, HN, lane)
                            : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
            acc = wave_sum(acc);
            if (lane == 0) inj[r * irow + c] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
}

/* Radiance's bf16 form keeps the full waves-per-EU range. */
template <int HCP = 0, int PER = 0>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(1, 16)))
void q4g_hc_read_a_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const unsigned short* __restrict__ down,
                          const unsigned short* __restrict__ injw,
                          unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                          float* __restrict__ scaleout,
                          long long rows, long long n, int hc, long long lr, long long ta, long long hrow, long long irow,
                          float eps, float wadd) {
    hc_read_a_body<HCP, PER>(h, w, down, injw, dout, inj, scaleout, rows, n, hc, lr, ta,
                             hrow, irow, eps, wadd, blockIdx.y, blockIdx.x, gridDim.y - 1u);
}

/* Kernel A with the previous connection's hc_write in front (hc_write_read): reads `h`, stores
 * h' to `hstash` [rows, hc * n] for kernel B. */
template <int HCP = 0, int PER = 0>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(1, 16)))
void q4g_hc_read_aw_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                           const unsigned short* __restrict__ down,
                           const unsigned short* __restrict__ injw,
                           unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                           float* __restrict__ scaleout,
                           long long rows, long long n, int hc, long long lr, long long ta, long long hrow, long long irow,
                           float eps, float wadd, const unsigned short* yv,
                           const unsigned short* __restrict__ injp, unsigned short* hstash, long long yrow,
                           long long iprow) {
    hc_read_a_body<HCP, PER, true>(h, w, down, injw, dout, inj, scaleout, rows, n, hc, lr,
                                   ta, hrow, irow, eps, wadd, blockIdx.y, blockIdx.x,
                                   gridDim.y - 1u, yv, injp, hstash, yrow, iprow);
}

/* ============================================================== hc_read, kernel B1
 *
 * `u = sigmoid(W_up @ d)`, one wave per row of W_up (the unfused fallback). RG rows share one
 * block and one pass over the weight. Bit-identical to wave_dot_lds: only the loop nest changes
 * (rows move innermost). */
template <int RG>
__device__ __forceinline__ void wave_dot_lds_rows(const float* __restrict__ sv, long long sv_ld,
                                                  const unsigned short* __restrict__ wr, long long HN,
                                                  int lane, unsigned short* stage,
                                                  float* __restrict__ acc) {
    constexpr long long kPer = kWave * 8;
#pragma unroll
    for (int r = 0; r < RG; ++r) acc[r] = 0.0f;
    long long j = 0;
    if (((uintptr_t)wr & 15u) == 0u) {
        for (; j + kPer <= HN; j += kPer) {
            *(uint4*)(stage + lane * 8) = *(const uint4*)(wr + j + lane * 8);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int   jj = lane + t * kWave;
                const float wv = bf2f(stage[jj]);
#pragma unroll
                for (int r = 0; r < RG; ++r) acc[r] += sv_at(sv, (long long)r * sv_ld + j + jj) * wv;
            }
        }
    }
    for (long long i = j + lane; i < HN; i += kWave) {
        const float wv = bf2f(wr[i]);
#pragma unroll
        for (int r = 0; r < RG; ++r) acc[r] += sv_at(sv, (long long)r * sv_ld + i) * wv;
    }
}

template <int RG>
__global__ __launch_bounds__(kThreads)
void q4g_hc_up_kernel(const unsigned short* __restrict__ up, const unsigned short* __restrict__ dbuf,
                      unsigned short* __restrict__ ubuf, long long rows, long long hn, long long lr) {
    extern __shared__ __attribute__((aligned(16))) float sd[];   /* [RG * lr] */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];   /* wave_dot_lds, one slot a wave */
    const long long r0 = (long long)blockIdx.y * RG;
    if (r0 >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;

    /* A dead row of the tail group is zero-filled, so its dot is defined; its store is dropped. */
    for (long long k = tid; k < (long long)RG * lr; k += kThreads) {
        const long long r = k / lr;
        sd[k] = (r0 + r < rows) ? bf2f(dbuf[(r0 + r) * lr + (k - r * lr)]) : 0.0f;
    }
    __syncthreads();

    const long long j0 = (long long)blockIdx.x * kUpRows;
    for (long long t = wave; t < kUpRows; t += kWaves) {
        const long long j = j0 + t;
        if (j >= hn) break;
        float acc[RG];
        wave_dot_lds_rows<RG>(sd, lr, up + j * lr, lr, lane, s_stage[wave], acc);
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const float a = wave_sum(acc[r]);
            /* Narrowed as in the reference, where the sigmoid output is bf16 before the multiply. */
            if (lane == 0 && r0 + r < rows) ubuf[(r0 + r) * hn + j] = f2bf(sigmoidf_(a));
        }
    }
}

/* Rotated codes of one 128-channel group, for a consumer whose weight carries a 128-wide Hadamard:
 * quantised exactly as the rotated quant_act_fp8 kernel does (I8: had_quant_act_i8g's codes). */
template <bool I8>
__device__ __forceinline__ void hc_rot_group(float* v, int lane, unsigned char* qg, float* sg) {
    r4d_fwht_wave<kUpTB>(v, lane);
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
    m = r4d_wave_max(m);
    constexpr float kTop = I8 ? 127.0f : 448.0f;
    const float sc = m > 0.0f ? m * (1.0f / kTop) : 1.0f;
    if (lane == 0) *sg = sc;
    const float inv = 1.0f / sc;
    if constexpr (I8) {
        unsigned b = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            b |= ((unsigned)(int)rintf(fminf(fmaxf(v[j] * inv, -127.0f), 127.0f)) & 0xFFu) << (8 * j);
        *(unsigned*)(qg + lane * 4) = b;
        return;
    }
    int pk = 0;
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk, true);
    *(unsigned*)(qg + lane * 4) = (unsigned)pk;
}

/* The fused form's wait: its B blocks hold here until every A block has published `d` and the
 * scales. Tickets, A blocks done, B blocks past the wait (Radiance keeps its form G's tile counters
 * behind these; the block is sized the same). */
constexpr unsigned kHcGTilesMax = 192;   /* tiles x row groups */
constexpr unsigned kHcSyncCtr = 3 + kHcGTilesMax;

__device__ __forceinline__ void hc_role_wait(unsigned int* __restrict__ sync, unsigned na,
                                             unsigned nb_all) {
    if (threadIdx.x == 0) {
#ifndef _WIN32
        const unsigned long long t0 = wall_clock64();
#endif
        /* Relaxed while polling, acquired once after: an acquire load also invalidates the
         * vector caches, and a poll of them would keep emptying them under the A blocks. */
        while (__hip_atomic_load(&sync[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < na) {
            __builtin_amdgcn_s_sleep(1);
            // As in Brilliance libr4d, leave a stalled grid to TDR. A device trap can hang HIP on Windows.
#ifndef _WIN32
            if (wall_clock64() - t0 > 50000000ull) __builtin_trap();
#endif
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (__hip_atomic_fetch_add(&sync[2], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u
            == nb_all) {
            __hip_atomic_store(&sync[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    /* Every wave, not only thread 0's: a workgroup's waves can sit on both CUs of a WGP, each
     * with its own vector cache, and `d` must be read past it. Invalidate the scalar data cache
     * as well (a wave-uniform `scalein` load may be an s_load). */
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    // Fused grid only. Drain the scalar invalidate before any subsequent scalar load.
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
}

/* ============================================================== hc_read, kernels B and B2 as one
 *
 * This workgroup owns 64 / hc channels in all hc sub-streams (the same 64 rows of W_up, as hc runs
 * of 64 / hc rows), so `u` stays in LDS. An arrival counter replaces the whole 128-channel scale
 * group: the last workgroup covering a group of a row group quantises it from the bf16 `x` the
 * others wrote. Bit-identical to the pair: the same per-row dots and narrowing as hc_up, the mean
 * over c ascending as in hc_mix, and codes from the same bf16 values and amax.
 *
 * WAIT is the fused form's: `d` and kernel A's scales are read only after hc_role_wait.
 * q4g (HC2), PRE: lowrank 320 and a 16-byte aligned W_up. Each wave loads its eight rows of W_up
 * (one 16-byte load and two tail elements a lane a row) before the wait, and sums them after it
 * exactly as wave_dot_lds_rows sums a 320-element aligned row: the 256-element chunk through the
 * wave's staging slot, then elements 256 + lane and 288 + lane. */
constexpr int kPreRows = kUpRows / kWaves;      /* rows of W_up a wave sums */
template <int RG, bool I8 = false, bool WAIT = false, bool PRE = false>
__device__ __forceinline__ void hc_up_mix_body(const unsigned short* __restrict__ up,
                      const unsigned short* __restrict__ dbuf,
                      const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const float* __restrict__ scalein,
                      unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                      float* __restrict__ qs, unsigned char* __restrict__ rq,
                      float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                      long long rows, long long n, int hc, long long lr, long long hrow, long long xrow,
                      long long qrow, long long srow, long long rqrow, long long rsrow, float wadd, unsigned bx, unsigned by,
                      unsigned int* __restrict__ sync = nullptr, unsigned na = 0, unsigned nb_all = 0,
                      unsigned short* __restrict__ hout = nullptr, long long horow = 0) {
    static_assert(!PRE || WAIT, "the W_up preload is the fused form's");
    constexpr int kBR = kUpRows;                    /* rows of W_up this workgroup owns */
    extern __shared__ __attribute__((aligned(16))) float sd[];   /* [RG * lr] */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];   /* wave_dot_lds, one slot a wave */
    __shared__ unsigned short s_u[RG * kBR];
    const long long r0 = (long long)by * RG;
    if (r0 >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int  ipb = kBR / hc;                      /* channels this workgroup owns */
    const long long i0  = (long long)bx * ipb;

    /* Every load this kernel makes before its first barrier, issued together: `d` first, then,
     * when one mix item a thread covers the block's (always at hc 4), the hc values N of its
     * channel from `h`, the norm gain and kernel A's scales. Only the issue order moves. */
    constexpr int kDStage = 2;
    const bool dpre = lr <= (long long)kDStage * kThreads;
    unsigned short dv[RG][kDStage];
    if (dpre && !WAIT) {
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const bool live = r0 + r < rows;
#pragma unroll
            for (int s = 0; s < kDStage; ++s) {
                const long long k = tid + (long long)s * kThreads;
                dv[r][s] = (live && k < lr) ? dbuf[(r0 + r) * lr + k] : (unsigned short)0;
            }
        }
    }
    /* q4g (HC2): this wave's rows of W_up, which do not depend on kernel A. */
    /* A clang vector, not HIP's uint4 struct: a struct copy is a memcpy, which keeps the array
     * in scratch; a vector load and store keep it in registers. */
    typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
    u32x4    pw[PRE ? kPreRows : 1];
    uint32_t pt0[PRE ? kPreRows : 1], pt1[PRE ? kPreRows : 1];
    if constexpr (PRE) {
#pragma unroll
        for (int m = 0; m < kPreRows; ++m) {
            const int  t  = wave + kWaves * m;
            const long long j  = (long long)(t / ipb) * n + i0 + t % ipb;
            const unsigned short* wr = up + j * lr;
            pw[m]  = *(const u32x4*)(wr + lane * 8);
            pt0[m] = bfw(wr + 256 + lane);
            pt1[m] = bfw(wr + 288 + lane);
        }
    }
    const bool one = RG * ipb <= kThreads;
    float Npre[kHcMax];
    if constexpr (WAIT) {
        /* The fused form: `h` and the gain here, kernel A's half after it. */
        float hv[kHcMax], wv[kHcMax];
        const int  rl = one && tid < RG * ipb ? tid / ipb : 0, ii = tid - rl * ipb;
        const long long r  = r0 + rl < rows ? r0 + rl : rows - 1;
        if (one && tid < RG * ipb) {
#pragma unroll
            for (int c = 0; c < kHcMax; ++c) {
                if (c >= hc) break;
                const long long j = (long long)c * n + i0 + ii;
                if (!hout) hv[c] = bf2f(h[r * hrow + j]);
                wv[c] = w[j];
            }
        }
        hc_role_wait(sync, na, nb_all);
        /* hc_write_read: `h` is the stash, written by kernel A, so it is read past the wait. */
        if (hout && one && tid < RG * ipb) {
#pragma unroll
            for (int c = 0; c < kHcMax; ++c) {
                if (c >= hc) break;
                const long long j = (long long)c * n + i0 + ii;
                const unsigned short hb = h[r * hrow + j];
                if (r0 + rl < rows) hout[r * horow + j] = hb;
                hv[c] = bf2f(hb);
            }
        }
        if (dpre) {
#pragma unroll
            for (int rr = 0; rr < RG; ++rr) {
                const bool live = r0 + rr < rows;
#pragma unroll
                for (int s2 = 0; s2 < kDStage; ++s2) {
                    const long long k = tid + (long long)s2 * kThreads;
                    dv[rr][s2] = (live && k < lr) ? dbuf[(r0 + rr) * lr + k] : (unsigned short)0;
                }
            }
        }
        if (one && tid < RG * ipb) {
#pragma unroll
            for (int c = 0; c < kHcMax; ++c) {
                if (c >= hc) break;
                Npre[c] = nbf(hv[c] * scalein[r * kHcMax + c] * (wv[c] + wadd));
            }
        }
    } else if (one && tid < RG * ipb) {
        const int  rl = tid / ipb, ii = tid - rl * ipb;
        const long long r  = r0 + rl < rows ? r0 + rl : rows - 1;
        const long long i  = i0 + ii;
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) {
            if (c >= hc) break;
            const long long j = (long long)c * n + i;
            const unsigned short hb = h[r * hrow + j];
            /* hc_write_read: `h` is kernel A's h', and this block is the one reading this element. */
            if (hout && r0 + rl < rows) hout[r * horow + j] = hb;
            Npre[c] = nbf(bf2f(hb) * scalein[r * kHcMax + c] * (w[j] + wadd));
        }
    }

    /* `d` as floats. */
    if (dpre) {
#pragma unroll
        for (int r = 0; r < RG; ++r)
#pragma unroll
            for (int s = 0; s < kDStage; ++s) {
                const long long k = tid + (long long)s * kThreads;
                if (k >= lr) continue;
                sd[(long long)r * lr + k] = bf2f(dv[r][s]);
            }
    } else {
        /* Row by row rather than `k / lr`, a 64-bit division per element. */
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const bool live = r0 + r < rows;
            for (long long k = tid; k < lr; k += kThreads) {
                const unsigned short v = live ? dbuf[(r0 + r) * lr + k] : (unsigned short)0;
                sd[(long long)r * lr + k] = bf2f(v);
            }
        }
    }
    __syncthreads();

    /* Row t of this workgroup's slice of W_up is sub-stream t / ipb of channel i0 + t % ipb. */
    if constexpr (PRE) {
        unsigned short* const stage = s_stage[wave];
#pragma unroll
        for (int m = 0; m < kPreRows; ++m) {
            const int t = wave + kWaves * m;
            float acc[RG];
#pragma unroll
            for (int r = 0; r < RG; ++r) acc[r] = 0.0f;
            *(u32x4*)(stage + lane * 8) = pw[m];
#pragma unroll
            for (int tt = 0; tt < 8; ++tt) {
                const int   jj = lane + tt * kWave;
                const float wv = bf2f(stage[jj]);
#pragma unroll
                for (int r = 0; r < RG; ++r) acc[r] += sv_at(sd, (long long)r * lr + jj) * wv;
            }
            {
                const float wv = bfw_f(pt0[m]);
#pragma unroll
                for (int r = 0; r < RG; ++r) acc[r] += sv_at(sd, (long long)r * lr + 256 + lane) * wv;
            }
            {
                const float wv = bfw_f(pt1[m]);
#pragma unroll
                for (int r = 0; r < RG; ++r) acc[r] += sv_at(sd, (long long)r * lr + 288 + lane) * wv;
            }
#pragma unroll
            for (int r = 0; r < RG; ++r) {
                const float a = wave_sum(acc[r]);
                if (lane == 0) s_u[r * kBR + t] = f2bf(sigmoidf_(a));
            }
        }
    } else {
        for (int t = wave; t < kUpRows; t += kWaves) {
            const long long j = (long long)(t / ipb) * n + i0 + t % ipb;
            float acc[RG];
            wave_dot_lds_rows<RG>(sd, lr, up + j * lr, lr, lane, s_stage[wave], acc);
#pragma unroll
            for (int r = 0; r < RG; ++r) {
                const float a = wave_sum(acc[r]);
                if (lane == 0) s_u[r * kBR + t] = f2bf(sigmoidf_(a));
            }
        }
    }
    __syncthreads();

    const float inv_hc = 1.0f / (float)hc;
    if (one) {
        if (tid < RG * ipb) {
            const int  rl = tid / ipb, ii = tid - rl * ipb;
            const long long r  = r0 + rl;
            if (r < rows) {
                float acc = 0.0f;
#pragma unroll
                for (int c = 0; c < kHcMax; ++c) {
                    if (c >= hc) break;
                    acc += bf2f(s_u[rl * kBR + c * ipb + ii]) * Npre[c];
                }
                acc *= inv_hc;
                x[r * xrow + i0 + ii] = f2bf(acc);
            }
        }
    } else
    for (int idx = tid; idx < RG * ipb; idx += kThreads) {
        const int  rl = idx / ipb, ii = idx - rl * ipb;
        const long long r  = r0 + rl;
        if (r >= rows) continue;
        const long long i = i0 + ii;
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const long long j = (long long)c * n + i;
            const unsigned short hb = h[r * hrow + j];
            if (hout) hout[r * horow + j] = hb;
            const float Nv = nbf(bf2f(hb) * scalein[r * kHcMax + c]
                                 * (w[j] + wadd));
            acc += bf2f(s_u[rl * kBR + c * ipb + ii]) * Nv;
        }
        acc *= inv_hc;
        x[r * xrow + i] = f2bf(acc);
    }
    if ((!q && !rq) || !ctr) return;

    /* The group's last workgroup quantises it: kUpTB / ipb of them cover one group of a row group. */
    const int nb = kUpTB / ipb;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = by * (unsigned)(n / kUpTB) + (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)nb) return;
    if (tid == 0)
        __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();

    /* One wave per row (RG <= wave count); a lane takes four of the group's 128 channels, one
     * packed dword of codes. */
    if (wave >= RG) return;
    const long long r = r0 + wave;
    if (r >= rows) return;
    const long long base = (i0 / kUpTB) * kUpTB;
    const unsigned short* const xr = x + r * xrow + base;
    static_assert(kUpTB == 4 * kWave, "a lane holds four channels of the group");
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = bf2f(xr[lane * 4 + j]);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = r4d_wave_max(m);
    const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    const float inv = 1.0f / sc;
    if (q) {
        if (lane == 0) qs[r * srow + base / kUpTB] = sc;
        const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
        *(unsigned*)(q + r * qrow + base + lane * 4) = (unsigned)pk;
    }
    if (rq) hc_rot_group<I8>(v, lane, rq + r * rqrow + base, rqs + r * rsrow + base / kUpTB);
}

template <int RG, bool I8 = false>
__global__ __launch_bounds__(kThreads)
void q4g_hc_up_mix_kernel(const unsigned short* __restrict__ up,
                          const unsigned short* __restrict__ dbuf,
                          const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const float* __restrict__ scalein,
                          unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                          float* __restrict__ qs, unsigned char* __restrict__ rq,
                          float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                          long long rows, long long n, int hc, long long lr, long long hrow, long long xrow,
                          long long qrow, long long srow, long long rqrow, long long rsrow, float wadd,
                          unsigned short* __restrict__ hout, long long horow) {
    hc_up_mix_body<RG, I8>(up, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n,
                           hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd, blockIdx.x,
                           blockIdx.y, nullptr, 0u, 0u, hout, horow);
}

/* ============================================================== q4g (HC2): kernels A and B as one grid
 *
 * Radiance's hc_read_fused_kernel, which it builds for E4M3 only, for bf16: a workgroup takes a
 * ticket; the first na tickets run kernel A's body (one (column block, row) each) and count
 * themselves done on sync[1]; the rest run the up-mix body, which waits in hc_role_wait until all
 * na are done. A ticket is taken only by a running workgroup, so every A ticket belongs to a
 * workgroup already on the card when any B workgroup starts to wait: no co-residency is assumed
 * and none can deadlock. The last B block past the wait clears the three counters for the next
 * launch on this stream. Bit-identical to the two launches: the same bodies, the same per-block
 * work. Radiance pins its E4M3 grid at nine waves an EU; this one is left unconstrained, as the
 * bf16 kernels are. */
template <int RG, bool I8, int HCP, int PER, bool WR>
__global__ __launch_bounds__(kThreads)
void q4g_hc_read_fused_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                              const unsigned short* __restrict__ down,
                              const unsigned short* __restrict__ injw,
                              unsigned short* __restrict__ dbuf, unsigned short* __restrict__ inj,
                              float* __restrict__ scale, long long ta, long long irow, float eps,
                              const unsigned short* __restrict__ up,
                              unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                              float* __restrict__ qs, unsigned char* __restrict__ rq,
                              float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                              long long rows, long long n, int hc, long long lr, long long hrow, long long xrow,
                              long long qrow, long long srow, long long rqrow, long long rsrow, float wadd,
                              unsigned int* __restrict__ sync,
                              unsigned na, unsigned gxa, unsigned gxb, unsigned nb_all,
                              const unsigned short* yv, const unsigned short* injp,
                              unsigned short* hstash, long long yrow, long long iprow) {
    __shared__ unsigned s_ticket;
    if (threadIdx.x == 0)
        s_ticket = __hip_atomic_fetch_add(&sync[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const unsigned tk = s_ticket;
    if (tk < na) {
        hc_read_a_body<HCP, PER, WR>(h, w, down, injw, dbuf, inj, scale, rows, n, hc,
                                     lr, ta, hrow, irow, eps, wadd, tk % gxa, tk / gxa,
                                     gxa - 1u, yv, injp, hstash, yrow, iprow);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0)
            __hip_atomic_fetch_add(&sync[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        const unsigned b = tk - na;
        /* hc_write_read: h' is in the stash (kernel A's publishing block wrote it before the
         * wait releases); this block reads its partition there and writes it back to `h`. */
        hc_up_mix_body<RG, I8, true, true>(up, dbuf, WR ? hstash : h, w, scale, x, q, qs,
                                           rq, rqs, ctr, rows, n, hc, lr,
                                           WR ? (long long)hc * n : hrow, xrow, qrow, srow, rqrow,
                                           rsrow, wadd, b % gxb, b / gxb, sync, na, nb_all,
                                           WR ? (unsigned short*)h : nullptr, hrow);
    }
}

/* ============================================================== hc_read, kernel B2 (fallback)
 *
 * `x = mean_c( u[c] * N[c] )` for this workgroup's 128 channels, plus their fp8 codes: 128 is one
 * scale group, so the amax needs no second pass. */
template <bool I8 = false>
__global__ __launch_bounds__(kThreads)
void q4g_hc_mix_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                       const unsigned short* __restrict__ ubuf, const float* __restrict__ scalein,
                       unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                       float* __restrict__ qs, unsigned char* __restrict__ rq,
                       float* __restrict__ rqs,
                       long long rows, long long n, int hc, long long hrow, long long xrow,
                       long long qrow, long long srow, long long rqrow, long long rsrow, float wadd) {
    __shared__ float s_x[kUpTB];
    __shared__ float s_amax[kWaves];

    const long long r = blockIdx.x;
    if (r >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long long i0  = (long long)blockIdx.y * kUpTB;
    const long long hn  = (long long)hc * n;

    const float inv_hc = 1.0f / (float)hc;
    if (tid < kUpTB) {
        const long long i = i0 + tid;
        float acc = 0.0f;
        if (i < n) {
            for (int c = 0; c < hc; ++c) {
                const long long j = (long long)c * n + i;
                const float Nv = nbf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c]
                                     * (w[j] + wadd));
                acc += bf2f(ubuf[r * hn + j]) * Nv;
            }
            acc *= inv_hc;
            x[r * xrow + i] = f2bf(acc);
        }
        s_x[tid] = acc;
    }
    if (!q && !rq) return;
    __syncthreads();
    if (q) {

        /* Quantise what was written: `s_x` is narrowed to bf16 first, as the reference reads it back. */
        float m = 0.0f;
        for (int t = tid; t < kUpTB; t += kThreads) m = fmaxf(m, fabsf(nbf(s_x[t])));
        m = r4d_wave_max(m);
        if (lane == 0) s_amax[wave] = m;
        __syncthreads();
        float amax = 0.0f;
        for (int k = 0; k < kWaves; ++k) amax = fmaxf(amax, s_amax[k]);
        const float sc  = amax > 0.0f ? amax * (1.0f / q8_top<I8>()) : 1.0f;
        const float inv = 1.0f / sc;
        if (tid == 0) qs[r * srow + blockIdx.y] = sc;
        if (tid < kUpTB / 4) {
            const long long c0 = i0 + (long long)tid * 4;
            float v[4];
            for (int j = 0; j < 4; ++j) v[j] = (c0 + j) < n ? nbf(s_x[tid * 4 + j]) : 0.0f;
            const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
            if (c0 < n) *(unsigned*)(q + r * qrow + c0) = (unsigned)pk;
        }
    }
    /* The rotated codes from the same narrowed values; the launch requires whole groups. */
    if (rq && wave == 0) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = nbf(s_x[lane * 4 + j]);
        hc_rot_group<I8>(v, lane, rq + r * rqrow + i0, rqs + r * rsrow + blockIdx.y);
    }
}

/* ============================================================== launches */

/* Row group size: the row count, up to eight, bounded by LDS (RG rows of `d` beside 4 KiB of
 * staging). */
static inline long long hc_up_rg(long long rows, long long lr) {
    constexpr long long kLdsCap = 60 * 1024;          /* leave the 4 KiB of staging slots room */
    long long rg = rows < 8 ? (rows > 1 ? (long long)rows : 1) : 8;
    while (rg > 1 && (long long)rg * lr * (long long)sizeof(float) > kLdsCap) --rg;
    return rg;
}

static inline int hc_up_launch(const unsigned short* up, const unsigned short* dbuf,
                               unsigned short* ubuf, long long rows, long long HN, long long lr,
                               RadStream stream) {
    int emit_rc = RAD_OK;
    const long long rg = hc_up_rg(rows, lr);
    const dim3 grid((unsigned)((HN + kUpRows - 1) / kUpRows),
                    (unsigned)((rows + rg - 1) / rg));
    const unsigned lds = (unsigned)(rg * lr * sizeof(float));
#define HC_UP1_CASE(RG_)                                                                           \
    emit_rc = R4D_EMIT(stream, (q4g_hc_up_kernel<RG_>), grid, dim3(kThreads), lds, up,             \
                       dbuf, ubuf, (long long)rows, (long long)HN, (long long)lr)
    switch (rg) {
        case 8:  HC_UP1_CASE(8); break;
        case 7:  HC_UP1_CASE(7); break;
        case 6:  HC_UP1_CASE(6); break;
        case 5:  HC_UP1_CASE(5); break;
        case 4:  HC_UP1_CASE(4); break;
        case 3:  HC_UP1_CASE(3); break;
        case 2:  HC_UP1_CASE(2); break;
        default: HC_UP1_CASE(1); break;
    }
#undef HC_UP1_CASE
    return emit_rc;
}

/* q4g_hc_up_mix_kernel's launch: hc_up's row group; counter slots are (rows / rg) row groups of
 * n / kUpTB scale groups. */
static inline int hc_up_mix_launch(const unsigned short* up, bool i8,
                                   const unsigned short* dbuf,
                                   const unsigned short* h, const float* w, const float* scale,
                                   unsigned short* x, unsigned char* q, float* qs,
                                   unsigned char* rq, float* rqs,
                                   unsigned int* ctr, long long rows, long long n, int hc,
                                   long long lr, long long hrow, long long xrow, long long qrow,
                                   long long srow, long long rqrow, long long rsrow, float wadd,
                                   RadStream stream, unsigned short* hout,
                                   long long horow) {
    int emit_rc = RAD_OK;
    const long long rg = hc_up_rg(rows, lr);
    const dim3 grid((unsigned)(n / (kUpRows / hc)), (unsigned)((rows + rg - 1) / rg));
    const unsigned lds = (unsigned)(rg * lr * sizeof(float));
#define HC_UPMIX_E(RG_, I8_)                                                                       \
    emit_rc = R4D_EMIT(stream, (q4g_hc_up_mix_kernel<RG_, I8_>), grid,                             \
                       dim3(kThreads), lds, up, dbuf, h, w, scale, x, q, qs, rq, rqs, ctr,         \
                       (long long)rows, (long long)n, hc, (long long)lr, (long long)hrow, (long long)xrow, (long long)qrow, \
                       (long long)srow, (long long)rqrow, (long long)rsrow, wadd, hout, (long long)horow)
#define HC_UPMIX_CASE(RG_)                                                                         \
    do { if (i8) HC_UPMIX_E(RG_, true); else HC_UPMIX_E(RG_, false); } while (0)
    switch (rg) {
        case 8:  HC_UPMIX_CASE(8); break;
        case 7:  HC_UPMIX_CASE(7); break;
        case 6:  HC_UPMIX_CASE(6); break;
        case 5:  HC_UPMIX_CASE(5); break;
        case 4:  HC_UPMIX_CASE(4); break;
        case 3:  HC_UPMIX_CASE(3); break;
        case 2:  HC_UPMIX_CASE(2); break;
        default: HC_UPMIX_CASE(1); break;
    }
#undef HC_UPMIX_CASE
#undef HC_UPMIX_E
    return emit_rc;
}

/* The mix finisher's arrival counters (and the fused grid's tickets behind them), one block per
 * stream: a self-resetting counter is sound only while two launches of its kernel cannot overlap,
 * which one stream guarantees. Allocation failure is not an error; the caller runs the unfused
 * pair. */
constexpr unsigned kMaxMixCtr = 2048;

unsigned int* hc_mix_ctr(RadStream s) {
    static std::mutex m[16];
    constexpr int kSlots = 64;
    struct Slot { std::atomic<RadStream> key{nullptr}; std::atomic<unsigned int*> ctr{nullptr}; };
    static Slot slot[16][kSlots];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return nullptr;
    for (int i = 0; i < kSlots; ++i) {
        unsigned int* const p = slot[dev][i].ctr.load(std::memory_order_acquire);
        if (p && slot[dev][i].key.load(std::memory_order_relaxed) == s) return p;
    }
    std::lock_guard<std::mutex> lk(m[dev]);
    for (int i = 0; i < kSlots; ++i) {
        unsigned int* const p = slot[dev][i].ctr.load(std::memory_order_relaxed);
        if (p && slot[dev][i].key.load(std::memory_order_relaxed) == s) return p;
    }
    int fi = -1;
    for (int i = 0; i < kSlots; ++i)
        if (slot[dev][i].ctr.load(std::memory_order_relaxed) == nullptr) { fi = i; break; }
    if (fi < 0) return nullptr;
    void* p = nullptr;
    if (hipMalloc(&p, (size_t)(kMaxMixCtr + kHcSyncCtr) * sizeof(unsigned int)) != hipSuccess)
        return nullptr;
    /* Zero before any launch reads it, and wait: under HIP's own runtime hipMemset runs on the
     * null stream, which a non-blocking stream does not wait for. */
    if (hipMemset(p, 0, (size_t)(kMaxMixCtr + kHcSyncCtr) * sizeof(unsigned int)) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(p);
        return nullptr;
    }
    slot[dev][fi].key.store(s, std::memory_order_relaxed);
    slot[dev][fi].ctr.store((unsigned int*)p, std::memory_order_release);
    return (unsigned int*)p;
}

enum { HCR_H = 0, HCR_W, HCR_DOWN, HCR_UP, HCR_INJW, HCR_X, HCR_INJ, HCR_Q, HCR_S, HCR_RQ, HCR_RS };
enum { HCR_INJP = HCR_RS + 1 };

/* LDS for kernel A's bf16 N beside its static planes. */
static const long long kHcLdsMaxHN = (65536 - kHcReadAStaticLds) / (long long)sizeof(unsigned short);
/* The band these rows declare (q4g_plugin.cpp): Radiance's per-row decode kernels serve it, 1..8 rows in Radiance.
 * Q4G_HC_ROWS (q4g_rows.h, default 8, at most the build's Q4G_HC_MAXM) widens it to 16 for steps of several
 * sequences: rows 9..16 run the same per-row kernel A and the up-mix in a second row group of up to 8 rows
 * (hc_up_rg), so each row keeps the sums it has at 8 rows or fewer (tests/hc_bench.cpp checks every row against a
 * launch of that row alone). Above the cap Radiance's own rows serve, which switch to their tiled forms at 9 rows. */
static const long long kQ4gHcMaxRows = q4g_hc_rows_cap();

/* Read once at load. */
static const int g_level = [] {
    const char* e = std::getenv("Q4G_HC");
    const int v = e && *e ? std::atoi(e) : 0;
    return v < 0 ? 0 : v > 3 ? 3 : v;
}();
static const int g_fmax = [] {
    const char* e = std::getenv("Q4G_HC_FMAX");
    const int v = e && *e ? std::atoi(e) : 7;
    return v < 0 ? 0 : v > (int)kQ4gHcMaxRows ? (int)kQ4gHcMaxRows : v;
}();

static int hc_common(const RadArgs* a, const RadTensor* h, long long* rows, long long* n,
                     long long* hc, long long* hrow, long long hc_min = 2) {
    *n  = r4d_geti_or(a, "n", 0);
    *hc = r4d_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc < hc_min || *hc > kHcMax) return R4D_NO(RAD_E_SHAPE);
    const long long HN = *n * *hc;
    *hrow = r4d_rows_pitch(h, HN, rows);
    if (*hrow < 0 || *rows <= 0) return R4D_NO(RAD_E_STRIDE);
    return RAD_OK;
}

/* Radiance's hc_read_impl at the rows it sends to the per-row kernels for bf16 (1..8), with the
 * q4g forms. `injp`: hc_write_read's previous gains, with `x` holding the previous block's output
 * on entry; null for a plain read. */
static int hc_read_impl(const RadArgs* a, RadStream s, const RadTensor* injp) {
    int emit_rc = RAD_OK;
    const int  level = g_level < 1 ? 1 : g_level;
    const RadTensor* h    = r4d_opt(a, HCR_H);
    const RadTensor* w    = r4d_opt(a, HCR_W);
    const RadTensor* down = r4d_opt(a, HCR_DOWN);
    const RadTensor* up   = r4d_opt(a, HCR_UP);
    const RadTensor* injw = r4d_opt(a, HCR_INJW);
    const RadTensor* x    = r4d_opt(a, HCR_X);
    const RadTensor* inj  = r4d_opt(a, HCR_INJ);
    const RadTensor* q    = r4d_opt(a, HCR_Q);
    const RadTensor* qs   = r4d_opt(a, HCR_S);
    const RadTensor* rq   = r4d_opt(a, HCR_RQ);
    const RadTensor* rqs  = r4d_opt(a, HCR_RS);
    if (!h || !w || !down || !up || !x) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(w, RAD_F32);
    R4D_DT(down, RAD_BF16); R4D_DT(up, RAD_BF16);
    R4D_DT(x, RAD_BF16);
    if ((injw != nullptr) != (inj != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (injw) { R4D_DT(injw, RAD_BF16); R4D_DT(inj, RAD_BF16); }
    if ((q != nullptr) != (qs != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (q && q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    if (q) R4D_DT(qs, RAD_F32);
    if ((rq != nullptr) != (rqs != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (rq && rq->dtype != RAD_F8E4M3 && rq->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    /* Radiance 2.10.0 asks for the rotated codes alone (no q) where the connection feeds only them. */
    const bool i8 = q ? (q->dtype == RAD_I8) : (rq && rq->dtype == RAD_I8);
    const bool any_q = q != nullptr || rq != nullptr;
    if (rq) {
        if (q && rq->dtype != q->dtype) return R4D_NO(RAD_E_DTYPE);
        R4D_DT(rqs, RAD_F32);
    }

    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    if (rows > kQ4gHcMaxRows) return R4D_NO(RAD_E_SHAPE);   /* the tiled forms are Radiance's */
    const long long HN = n * hc;
    if (HN > kHcLdsMaxHN) return R4D_NO(RAD_E_SHAPE);
    if (n % kUpTB) return R4D_NO(RAD_E_SHAPE);

    const long long lr = r4d_geti_or(a, "lowrank", 0);
    if (lr <= 0) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(down) < lr * HN || r4d_numel(up) < HN * lr) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(w) < HN) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(w) || !r4d_contig(down) || !r4d_contig(up)) return R4D_NO(RAD_E_STRIDE);
    if (injw && (!r4d_contig(injw) || r4d_numel(injw) < hc * HN)) return R4D_NO(RAD_E_STRIDE);

    long long xrows = 0, irows = 0;
    const long long xrow = r4d_rows_pitch(x, n, &xrows);
    if (xrow < 0 || xrows < rows) return R4D_NO(RAD_E_STRIDE);
    long long irow = hc;
    if (inj) {
        irow = r4d_rows_pitch(inj, hc, &irows);
        if (irow < 0 || irows < rows) return R4D_NO(RAD_E_STRIDE);
    }

    long long qrow = 0, srow = 0;
    if (q) {
        const long long group = r4d_geti_or(a, "group", 0);
        if (group != kFp8Grp) return R4D_NO(RAD_E_SHAPE);
        long long qrows = 0, srows = 0;
        qrow = r4d_rows_pitch(q, n, &qrows);
        srow = r4d_rows_pitch(qs, n / kFp8Grp, &srows);
        if (qrow < 0 || srow < 0 || qrows < rows || srows < rows) return R4D_NO(RAD_E_STRIDE);
    }
    long long rqrow = 0, rsrow = 0;
    if (rq) {
        if (r4d_geti_or(a, "group", 0) != kFp8Grp) return R4D_NO(RAD_E_SHAPE);
        long long qrows = 0, srows = 0;
        rqrow = r4d_rows_pitch(rq, n, &qrows);
        rsrow = r4d_rows_pitch(rqs, n / kFp8Grp, &srows);
        if (rqrow < 0 || rsrow < 0 || qrows < rows || srows < rows) return R4D_NO(RAD_E_STRIDE);
        if ((((uintptr_t)rq->data | (uintptr_t)rqrow) & 3u) != 0u) return R4D_NO(RAD_E_STRIDE);
    }

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);

    /* `d`, the scales and `u` at Radiance's offsets for the band's M (q4g_hc_read_scratch). */
    const long long Mband = r4d_geti_or(a, "M", 0);
    if (Mband <= 0) return R4D_NO(RAD_E_SHAPE);
    if (rows > Mband) return R4D_NO(RAD_E_SHAPE);
    const long long ubytes = Mband * HN * 2;
    const long long fixed  = Mband * (lr * 2 + (long long)kHcMax * 4) + ubytes;
    if (!a->scratch || a->scratch_bytes < fixed) return R4D_NO(RAD_E_SCRATCH);
    unsigned short* dbuf  = (unsigned short*)a->scratch;
    float*          scale = (float*)((unsigned char*)a->scratch + Mband * lr * 2);
    unsigned short* ubuf  = (unsigned short*)((unsigned char*)a->scratch
                                              + Mband * (lr * 2 + kHcMax * 4));
    const unsigned short* const upd = (const unsigned short*)up->data;

    /* hc_write_read: the write rides kernel A (q4g_hc_read_aw_kernel) when kernel B is the fused
     * up-mix, which writes h' back; otherwise q4g_hc_write_kernel runs in front. */
    bool aw = false;
    long long iprow = 0;
    if (injp) {
        R4D_DT(injp, RAD_BF16);
        long long iprows = 0;
        iprow = r4d_rows_pitch(injp, hc, &iprows);
        if (iprow < 0 || iprows < rows) return R4D_NO(RAD_E_STRIDE);
        const long long ipb_ = (kUpRows % hc) == 0 ? kUpRows / hc : 0;
        const long long rg_  = hc_up_rg(rows, lr);
        aw = inj && inj->data != injp->data && x->data != h->data
             && ipb_ > 0 && (kUpTB % ipb_) == 0 && (n % ipb_) == 0
             && ((rows + rg_ - 1) / rg_) * (n / kUpTB) <= (long long)kMaxMixCtr
             && (!any_q || hc_mix_ctr(s) != nullptr) && ubytes >= rows * HN * 2;
        if (!aw) {
            const unsigned wb = (unsigned)((n + kThreads - 1) / kThreads);
            emit_rc = R4D_EMIT(s, q4g_hc_write_kernel, dim3((unsigned)rows, wb), dim3(kThreads), 0,
                               (const unsigned short*)x->data, (const unsigned short*)injp->data,
                               (unsigned short*)h->data, rows, n, (int)hc, xrow, iprow, hrow);
            if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
        }
    }

    long long ta = kDownTAMax;
    /* Target two workgroups per WGP, i.e. one per CU (Radiance's ladder, unchanged). */
    while (ta > 4 && ((lr + ta - 1) / ta) * rows < 2 * want_wg()) ta >>= 1;
    if (rows >= 4 && lr <= 256 && ta == 16) ta = 24;

    /* HC1: kernel A preloaded at hc 4, n 2560. */
    const bool pre = level >= 2 && hc == 4 && n == 10LL * kThreads;

    /* HC2: kernels A and B as one grid where the row group is the whole step, the up-mix fuses and
     * the W_up preload's shape holds (lowrank 320, W_up 16-byte aligned). */
    if (level >= 3 && pre && rows <= g_fmax && lr == 320 && ((uintptr_t)upd & 15u) == 0u) {
        const long long rgf = hc_up_rg(rows, lr);
        const long long ipf = (long long)kUpRows / hc;
        const long long lds = HN * 2 > rgf * lr * 4 ? HN * 2 : rgf * lr * 4;
        unsigned int* fctr = (rgf >= rows && kUpTB % ipf == 0 && n % ipf == 0
                              && lds + kHcReadAStaticLds + kWaves * kWave * 8 * 2
                                 + kUpRows * 8 * 2 + 256 <= 65536)
                                 ? hc_mix_ctr(s) : nullptr;
        if (fctr) {
            const unsigned gxa = (unsigned)((lr + ta - 1) / ta) + 1u;
            const unsigned na  = gxa * (unsigned)rows;
            const unsigned gxb = (unsigned)(n / ipf);
            const unsigned nbf_ = gxb;          /* one row group */
#define HC_FUSED_E(RG_, I8_, WR_)                                                                  \
            emit_rc = R4D_EMIT(s, (q4g_hc_read_fused_kernel<RG_, I8_, 4, 10, WR_>),                \
                dim3(na + nbf_), dim3(kThreads), (unsigned)lds,                                    \
                (const unsigned short*)h->data, (const float*)w->data,                             \
                (const unsigned short*)down->data,                                                 \
                injw ? (const unsigned short*)injw->data : nullptr, dbuf,                          \
                inj ? (unsigned short*)inj->data : nullptr, scale, (long long)ta, (long long)irow, eps, \
                upd, (unsigned short*)x->data,                                                     \
                q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,             \
                rq ? (unsigned char*)rq->data : nullptr, rq ? (float*)rqs->data : nullptr,         \
                any_q ? fctr : nullptr, (long long)rows, (long long)n, (int)hc, (long long)lr,     \
                (long long)hrow, (long long)xrow, (long long)qrow, (long long)srow, (long long)rqrow, \
                (long long)rsrow, wadd, fctr + kMaxMixCtr, na, gxa, gxb, nbf_,                     \
                WR_ ? (const unsigned short*)x->data : nullptr,                                    \
                WR_ ? (const unsigned short*)injp->data : nullptr, WR_ ? ubuf : nullptr,           \
                WR_ ? (long long)xrow : 0LL, WR_ ? (long long)iprow : 0LL)
#define HC_FUSED_W(RG_, I8_)                                                                       \
            do { if (aw) HC_FUSED_E(RG_, I8_, true);                                               \
                 else    HC_FUSED_E(RG_, I8_, false); } while (0)
#define HC_FUSED_CASE(RG_)                                                                         \
            do { if (i8) HC_FUSED_W(RG_, true); else HC_FUSED_W(RG_, false); } while (0)
            switch (rgf) {
                case 8:  HC_FUSED_CASE(8); break;
                case 7:  HC_FUSED_CASE(7); break;
                case 6:  HC_FUSED_CASE(6); break;
                case 5:  HC_FUSED_CASE(5); break;
                case 4:  HC_FUSED_CASE(4); break;
                case 3:  HC_FUSED_CASE(3); break;
                case 2:  HC_FUSED_CASE(2); break;
                default: HC_FUSED_CASE(1); break;
            }
#undef HC_FUSED_CASE
#undef HC_FUSED_W
#undef HC_FUSED_E
            if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
            return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
        }
    }

#define HC_READ_A(KERNEL_)                                                                         \
    R4D_EMIT(s, KERNEL_, dim3((unsigned)rows, (unsigned)((lr + ta - 1) / ta) + 1u),                \
             dim3(kThreads), (unsigned)(HN * sizeof(unsigned short)),                              \
             (const unsigned short*)h->data, (const float*)w->data,                                \
             (const unsigned short*)down->data,                                                    \
             injw ? (const unsigned short*)injw->data : nullptr, dbuf,                             \
             inj ? (unsigned short*)inj->data : nullptr, scale, (long long)rows, (long long)n, (int)hc, \
             (long long)lr, (long long)ta, (long long)hrow, (long long)irow, eps, wadd)
#define HC_READ_AW(KERNEL_)                                                                        \
    R4D_EMIT(s, KERNEL_, dim3((unsigned)rows, (unsigned)((lr + ta - 1) / ta) + 1u),                \
             dim3(kThreads), (unsigned)(HN * sizeof(unsigned short)),                              \
             (const unsigned short*)h->data, (const float*)w->data,                                \
             (const unsigned short*)down->data,                                                    \
             injw ? (const unsigned short*)injw->data : nullptr, dbuf,                             \
             inj ? (unsigned short*)inj->data : nullptr, scale, (long long)rows, (long long)n,     \
             (int)hc, (long long)lr, (long long)ta, (long long)hrow, (long long)irow, eps, wadd,   \
             (const unsigned short*)x->data, (const unsigned short*)injp->data, ubuf,              \
             (long long)xrow, (long long)iprow)
    if (aw) {
        if (pre) emit_rc = HC_READ_AW((q4g_hc_read_aw_kernel<4, 10>));
        else     emit_rc = HC_READ_AW((q4g_hc_read_aw_kernel<>));
    } else if (pre) emit_rc = HC_READ_A((q4g_hc_read_a_kernel<4, 10>));
    else            emit_rc = HC_READ_A((q4g_hc_read_a_kernel<>));
#undef HC_READ_AW
#undef HC_READ_A
    if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
    if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);

    /* Up product and mix in one launch whenever hc divides a workgroup's 64 rows and the
     * finisher's counters fit (always, at this model's hc 4). */
    const long long ipb   = (hc > 0 && (kUpRows % hc) == 0) ? kUpRows / hc : 0;
    const long long slots = ((rows + hc_up_rg(rows, lr) - 1) / hc_up_rg(rows, lr)) * (n / kUpTB);
    unsigned int* mctr = nullptr;
    bool fused = ipb > 0 && (kUpTB % ipb) == 0 && (n % ipb) == 0 && slots <= (long long)kMaxMixCtr;
    if (fused && any_q) {
        mctr = hc_mix_ctr(s);
        fused = (mctr != nullptr);
    }
    if (fused)
        emit_rc = hc_up_mix_launch(upd, i8, dbuf,
                                   aw ? ubuf : (const unsigned short*)h->data,
                                   (const float*)w->data,
                                   scale, (unsigned short*)x->data,
                                   q ? (unsigned char*)q->data : nullptr,
                                   q ? (float*)qs->data : nullptr,
                                   rq ? (unsigned char*)rq->data : nullptr,
                                   rq ? (float*)rqs->data : nullptr, mctr, rows, n, (int)hc, lr,
                                   aw ? HN : hrow, xrow, qrow, srow, rqrow, rsrow, wadd, s,
                                   aw ? (unsigned short*)h->data : nullptr, hrow);
    else if (aw)
        return R4D_NO(RAD_E_INVAL);   /* h' would not reach `h`: the decision above is out of step */
    else
        emit_rc = hc_up_launch(upd, dbuf, ubuf, rows, HN, lr, s);
    if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
    if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);

    if (!fused) {
#define HC_MIX_EMIT(I8_)                                                                           \
        R4D_EMIT(s, q4g_hc_mix_kernel<I8_>,                                                        \
                 dim3((unsigned)rows, (unsigned)(n / kUpTB)),                                      \
                 dim3(kThreads), 0,                                                                \
                 (const unsigned short*)h->data, (const float*)w->data, ubuf, scale,               \
                 (unsigned short*)x->data, q ? (unsigned char*)q->data : nullptr,                  \
                 q ? (float*)qs->data : nullptr,                                                   \
                 rq ? (unsigned char*)rq->data : nullptr,                                          \
                 rq ? (float*)rqs->data : nullptr,                                                 \
                 (long long)rows, (long long)n, (int)hc, (long long)hrow, (long long)xrow,         \
                 (long long)qrow, (long long)srow, (long long)rqrow, (long long)rsrow, wadd)
        emit_rc = i8 ? HC_MIX_EMIT(true) : HC_MIX_EMIT(false);
#undef HC_MIX_EMIT
    }

    if (emit_rc != RAD_OK) return emit_rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

}  // namespace

/* `d` [M, lowrank] bf16, the per-stream norm scales [M, 8] f32 and `u` [M, hc*n] bf16, at
 * Radiance's offsets. Radiance's hook adds the tiled forms' split-K partials and PF2 planes; the
 * rows here never reach those forms. */
extern "C" int64_t q4g_hc_read_scratch(const RadArgs* a) {
    const long long M  = r4d_geti_or(a, "M", 0);
    const long long lr = r4d_geti_or(a, "lowrank", 0);
    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (M <= 0 || lr <= 0 || n <= 0 || hc <= 0) return R4D_NO(RAD_E_SHAPE);
    return M * ((long long)lr * 2 + (long long)kHcMax * 4) + M * hc * n * 2;
}
extern "C" int q4g_hc_read(const RadArgs* a, RadStream s) { return hc_read_impl(a, s, nullptr); }
extern "C" int q4g_hc_write_read(const RadArgs* a, RadStream s) {
    const RadTensor* injp = r4d_opt(a, HCR_INJP);
    if (!injp) return R4D_NO(RAD_E_INVAL);
    return hc_read_impl(a, s, injp);
}
/* The switch as read at load (0 off, 1 HC0, 2 HC1, 3 HC2); q4g_plugin.cpp declares the rows from it
 * and says so once on stderr. */
extern "C" int q4g_hc_level(void) {
    static const int v = [] {
        if (g_level > 0)
            std::fprintf(stderr, "q4g_kernels: hc_read and hc_write_read rows on at 1..%lld rows, "
                                 "Q4G_HC=%d (%s), fused grid to %d rows\n",
                         kQ4gHcMaxRows, g_level,
                         g_level == 1 ? "HC0 copy" : g_level == 2 ? "HC1 preload" : "HC2 fused",
                         g_level >= 3 ? g_fmax : 0);
        return g_level;
    }();
    return v;
}
