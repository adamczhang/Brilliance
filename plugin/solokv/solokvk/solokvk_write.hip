#include "solokvk.h"
#include <hip/hip_runtime.h>

namespace {
__device__ __forceinline__ uint16_t f2bf(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__global__ void write_kernel(const float* sr, const float* sa, uint16_t* cache,
                             long long row0, int r_dim, int d_abs) {
    const int m = (int)blockIdx.x, t = (int)threadIdx.x;
    const int W = r_dim + d_abs;
    uint16_t* dst = cache + (size_t)(row0 + m) * W;
    for (int r = t; r < r_dim; r += blockDim.x) dst[r] = f2bf(sr[(size_t)m * r_dim + r]);
    for (int a = t; a < d_abs; a += blockDim.x) dst[r_dim + a] = f2bf(sa[(size_t)m * d_abs + a]);
}
}

extern "C" int solokvk_dev_write(const RadArgs* a, RadStream stream) {
    SolokvWriteCall c{};
    const int rc = solokvk_write_args(a, &c);
    if (rc != RAD_OK) return rc;
    write_kernel<<<(unsigned)c.M, 256, 0, (hipStream_t)stream>>>(
        c.stage_r, c.stage_a, c.cache, (long long)c.row0, (int)c.r_dim, (int)c.d_abs);
    return RAD_OK;
}
