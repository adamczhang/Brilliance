#include "solokvk.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

/* Paged slot writer / packer, following the official SoloKV paged pack-scatter kernel:
 *   - stage_r [M, r_dim], stage_a [M, d_abs] are the BF16-rounded run-time encodings;
 *   - the tier's quantisation (q_rope / q_abs: 0 bf16, 1 fp8_e4m3, 2 int4_g64) packs them into
 *     the aligned uint8 slot row of the KV group (offsets computed on the host per the official
 *     SoloKVPagedLayout: rope data, abs data, rope scales, abs scales, each 16-byte aligned);
 *   - fp8 slices carry one f16 scale per slice (amax/448); int4 slices are per-64 groups with
 *     f16 scales (amax/7), nibbles low=element g*64+i, high=element g*64+32+i (q = rint(v/s)+8).
 * The current token lane and the CSR-style slot map are the same as the earlier BF16 writer. */
namespace {
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ uint16_t f32_to_f16(float x) {
    __half h = __float2half_rn(x);
    return __half_as_ushort(h);
}
__device__ __forceinline__ float f16_to_f32(uint16_t b) {
    return __half2float(__ushort_as_half(b));
}
/* E4M3 (fn, saturating, no infinity) with round-to-nearest-even, as torch's float8_e4m3fn /
 * Triton's float8e4nv cast. Same values the official pack kernel writes. */
__device__ __forceinline__ uint8_t f32_to_e4m3(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    const uint32_t s = (u >> 31) & 1u;
    uint32_t a = u & 0x7fffffffu;
    if (a == 0) return (uint8_t)(s << 7);
    if (a > 0x7f800000u) return (uint8_t)((s << 7) | 0x7f);   /* NaN */
    const float av = __uint_as_float(a);
    if (av >= 448.0f) return (uint8_t)((s << 7) | 0x7e);     /* saturate */
    if (av < 0x1p-6f) {                                      /* subnormal */
        const int t = (int)rintf(av * 512.0f);
        if (t >= 8) return (uint8_t)((s << 7) | 0x08);
        return (uint8_t)((s << 7) | (uint32_t)t);
    }
    int e = (int)((a >> 23) & 0xff) - 127;
    uint32_t m = (a & 0x7fffffu) | 0x800000u;                /* 24-bit significand */
    uint32_t mant = m >> 20;                                 /* 1 + 3 bits */
    const uint32_t rem = m & ((1u << 20) - 1u), half = 1u << 19;
    if (rem > half || (rem == half && (mant & 1u))) ++mant;
    if (mant & 0x10u) { mant >>= 1; ++e; }
    const int ef = e + 7;
    if (ef <= 0) return (uint8_t)((s << 7) | 0x08);          /* rounded up to smallest normal */
    if (ef >= 16) return (uint8_t)((s << 7) | 0x7e);
    return (uint8_t)((s << 7) | ((uint32_t)ef << 3) | (mant & 7u));
}
__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffull, v, off));
    return v;
}
__device__ __forceinline__ void store_u16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xff);
    p[1] = (uint8_t)(v >> 8);
}

__global__ void pack_kernel(const uint16_t* sr, const uint16_t* sa, uint8_t* kv,
                            const int32_t* slot, long long blocks, long long block_size,
                            long long block_stride, long long row_stride, int r_dim, int d_abs,
                            int qr, int qa, int off_cr, int off_ca, int off_crs, int off_cas) {
    const int m = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    __shared__ float s_w[8];
    const long long s = slot[m];
    if (s < 0) return;
    const long long b = s / block_size, o = s % block_size;
    if (b >= blocks) return;
    uint8_t* dst = kv + b * block_stride + o * row_stride;
    const uint16_t* rrow = sr + (size_t)m * r_dim;
    const uint16_t* arow = sa + (size_t)m * d_abs;

    /* ---- C_rope [r_dim] ---- */
    if (qr == 0) {
        const int base = tid * 8;
        for (int i = base; i + 8 <= r_dim; i += blockDim.x * 8)
            *reinterpret_cast<uint4*>(dst + off_cr + 2 * i) =
                *reinterpret_cast<const uint4*>(rrow + i);
        if (base < r_dim && base + 8 > r_dim)
            for (int j = base; j < r_dim; ++j) store_u16(dst + off_cr + 2 * j, rrow[j]);
    } else if (qr == 1) {
        float amax = 0.f;
        for (int i = tid; i < r_dim; i += blockDim.x) amax = fmaxf(amax, fabsf(bf2f(rrow[i])));
        amax = warp_max(amax);
        if (lane == 0) s_w[warp] = amax;
        __syncthreads();
        float bmax = s_w[0];
        for (int w = 1; w < 8; ++w) bmax = fmaxf(bmax, s_w[w]);
        bmax = fmaxf(bmax, 1e-8f);
        const uint16_t sc = f32_to_f16(bmax / 448.0f);
        if (tid == 0) store_u16(dst + off_crs, sc);
        const float inv = 1.0f / fmaxf(f16_to_f32(sc), 1e-12f);
        for (int i = tid; i < r_dim; i += blockDim.x)
            dst[off_cr + i] = f32_to_e4m3(bf2f(rrow[i]) * inv);
        __syncthreads();
    } else {
        for (int g = warp; g < r_dim / 64; g += 8) {
            const int base = g * 64;
            const float v0 = bf2f(rrow[base + lane]), v1 = bf2f(rrow[base + 32 + lane]);
            float amax = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
            amax = fmaxf(amax, 1e-8f);
            const uint16_t sc = f32_to_f16(amax / 7.0f);
            if (lane == 0) store_u16(dst + off_crs + 2 * g, sc);
            const float inv = 1.0f / fmaxf(f16_to_f32(sc), 1e-12f);
            int q0 = (int)rintf(v0 * inv), q1 = (int)rintf(v1 * inv);
            q0 = (q0 < -7 ? -7 : (q0 > 7 ? 7 : q0)) + 8;
            q1 = (q1 < -7 ? -7 : (q1 > 7 ? 7 : q1)) + 8;
            dst[off_cr + g * 32 + lane] = (uint8_t)(q0 | (q1 << 4));
        }
    }

    /* ---- C_abs [d_abs] ---- */
    if (qa == 0) {
        const int base = tid * 8;
        for (int i = base; i + 8 <= d_abs; i += blockDim.x * 8)
            *reinterpret_cast<uint4*>(dst + off_ca + 2 * i) =
                *reinterpret_cast<const uint4*>(arow + i);
        if (base < d_abs && base + 8 > d_abs)
            for (int j = base; j < d_abs; ++j) store_u16(dst + off_ca + 2 * j, arow[j]);
    } else if (qa == 1) {
        float amax = 0.f;
        for (int i = tid; i < d_abs; i += blockDim.x) amax = fmaxf(amax, fabsf(bf2f(arow[i])));
        amax = warp_max(amax);
        if (lane == 0) s_w[warp] = amax;
        __syncthreads();
        float bmax = s_w[0];
        for (int w = 1; w < 8; ++w) bmax = fmaxf(bmax, s_w[w]);
        bmax = fmaxf(bmax, 1e-8f);
        const uint16_t sc = f32_to_f16(bmax / 448.0f);
        if (tid == 0) store_u16(dst + off_cas, sc);
        const float inv = 1.0f / fmaxf(f16_to_f32(sc), 1e-12f);
        for (int i = tid; i < d_abs; i += blockDim.x)
            dst[off_ca + i] = f32_to_e4m3(bf2f(arow[i]) * inv);
        __syncthreads();
    } else {
        for (int g = warp; g < d_abs / 64; g += 8) {
            const int base = g * 64;
            const float v0 = bf2f(arow[base + lane]), v1 = bf2f(arow[base + 32 + lane]);
            float amax = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
            amax = fmaxf(amax, 1e-8f);
            const uint16_t sc = f32_to_f16(amax / 7.0f);
            if (lane == 0) store_u16(dst + off_cas + 2 * g, sc);
            const float inv = 1.0f / fmaxf(f16_to_f32(sc), 1e-12f);
            int q0 = (int)rintf(v0 * inv), q1 = (int)rintf(v1 * inv);
            q0 = (q0 < -7 ? -7 : (q0 > 7 ? 7 : q0)) + 8;
            q1 = (q1 < -7 ? -7 : (q1 > 7 ? 7 : q1)) + 8;
            dst[off_ca + g * 32 + lane] = (uint8_t)(q0 | (q1 << 4));
        }
    }
    (void)f2bf;
}
}  // namespace

extern "C" int solokvk_dev_write_paged(const RadArgs* a, RadStream stream) {
    SolokvWritePagedCall c{};
    const int rc = solokvk_write_paged_args(a, &c);
    if (rc != RAD_OK) return rc;
    pack_kernel<<<(unsigned)c.M, 256, 0, (hipStream_t)stream>>>(
        c.stage_r, c.stage_a, c.kv, c.slot, (long long)c.kv_blocks, (long long)c.block_size,
        (long long)c.kv_block_stride, (long long)c.kv_row_stride, (int)c.r_dim, (int)c.d_abs,
        c.q_rope, c.q_abs, c.off_cr, c.off_ca, c.off_crs, c.off_cas);
    return RAD_OK;
}
