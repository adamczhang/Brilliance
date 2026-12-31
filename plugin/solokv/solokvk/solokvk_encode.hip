#include "solokvk.h"
#include <hip/hip_runtime.h>

namespace {
constexpr int G = 2, HD = 256, DR = 64, DN = 192;
constexpr int INR = G * DR, INN = G * DN, INV = G * HD;
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
/* One full-attention layer's contribution to the shared slot: E_k_rope [r_dim, INR],
 * E_k_nope [d_abs, INN], E_v [d_abs, INV] are the tier's BF16 projections; the stage buffers
 * are the BF16-rounded running sums. r_dim and d_abs are the tier geometry (192/1856 for three
 * tiers, 64/960 for extreme) and come from the stage shapes. */
__global__ void encode_kernel(const uint16_t* k, const uint16_t* v, const uint16_t* ekr,
                              const uint16_t* ekn, const uint16_t* ev, uint16_t* sr,
                              uint16_t* sa, int reset, int r_dim, int d_abs) {
    const int m = (int)blockIdx.x, t = (int)threadIdx.x;
    const uint16_t* km = k + (size_t)m * G * HD;
    const uint16_t* vm = v + (size_t)m * G * HD;
    for (int o = t; o < r_dim; o += blockDim.x) {
        const uint16_t* e = ekr + (size_t)o * INR;
        float s = 0.f;
        for (int g = 0; g < G; ++g)
            for (int d = 0; d < DR; ++d) s += bf2f(km[g * HD + d]) * bf2f(e[g * DR + d]);
        const float c = bf2f(f2bf(s));
        const float prev = reset ? 0.f : bf2f(sr[(size_t)m * r_dim + o]);
        sr[(size_t)m * r_dim + o] = f2bf(prev + c);
    }
    for (int o = t; o < d_abs; o += blockDim.x) {
        const uint16_t* en = ekn + (size_t)o * INN;
        const uint16_t* evv = ev + (size_t)o * INV;
        float s = 0.f;
        for (int g = 0; g < G; ++g) {
            for (int d = 0; d < DN; ++d) s += bf2f(km[g * HD + DR + d]) * bf2f(en[g * DN + d]);
            for (int d = 0; d < HD; ++d) s += bf2f(vm[g * HD + d]) * bf2f(evv[g * HD + d]);
        }
        const float c = bf2f(f2bf(s));
        const float prev = reset ? 0.f : bf2f(sa[(size_t)m * d_abs + o]);
        sa[(size_t)m * d_abs + o] = f2bf(prev + c);
    }
}
}  // namespace

extern "C" int solokvk_dev_encode(const RadArgs* a, RadStream stream) {
    SolokvEncodeCall c{};
    const int rc = solokvk_encode_args(a, &c);
    if (rc != RAD_OK) return rc;
    encode_kernel<<<(unsigned)c.M, 256, 0, (hipStream_t)stream>>>(
        c.k, c.v, c.ek_rope, c.ek_nope, c.ev, c.stage_r, c.stage_a, c.reset, (int)c.r_dim,
        (int)c.d_abs);
    return RAD_OK;
}
