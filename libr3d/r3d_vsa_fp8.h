/* FP8 codecs used by the R3D-owned VSA shim.
 *
 * R4D already defines bf16 helpers with the same names as r3d_codecs.h, so this
 * shim cannot include the whole R3D codec header.  These exact E4M3FN routines
 * are still exposed as a small host/device header so the all-256-code
 * regression can test the helper the shim actually calls. */
#ifndef R3D_VSA_FP8_H
#define R3D_VSA_FP8_H

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#define R3D_VSA_HD __device__ __host__ __forceinline__
#else
#define R3D_VSA_HD inline
#endif

namespace r3d_vsa_fp8_detail {
R3D_VSA_HD uint32_t bits(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(uint32_t, f);
#else
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
#endif
}
R3D_VSA_HD float from_bits(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, u);
#else
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}
}  // namespace r3d_vsa_fp8_detail

R3D_VSA_HD float r3d_vsa_e4m3(uint32_t b) {
    using namespace r3d_vsa_fp8_detail;
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t mag = b & 0x7fu;
    if (mag == 0x7fu) return from_bits(sign | 0x7fc00000u);   /* E4M3FN NaN */
    if (mag < 8u) return from_bits(sign | bits((float)mag * (1.0f / 512.0f)));
    const uint32_t e = mag >> 3;
    return from_bits(sign | ((e + 120u) << 23) | ((mag & 7u) << 20));
}

R3D_VSA_HD uint32_t r3d_vsa_e4m3_pack(float f) {
    using namespace r3d_vsa_fp8_detail;
    const uint32_t u = bits(f);
    const uint32_t s = (u >> 24) & 0x80u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return s | 0x7fu;
    if (a >= 0x43e00000u) return s | 0x7eu;
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return s | q;
    }
    uint32_t q = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    int ee = e + 7;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return s | 0x7eu;
    return s | ((uint32_t)ee << 3) | q;
}

#endif  /* R3D_VSA_FP8_H */
