/* R3D-owned shim for R4D's attn_kv_sink_h256 kernel.
 *
 * R4D's kernel is written in gfx12 WMMA fragment terms (8 x 16-bit per lane for
 * A/B, k = 8*half + e; D key = 8*half + e).  The shim keeps R4D's algorithm
 * unchanged and supplies the two WMMA calls in terms of gfx11 WMMA: convert the
 * gfx12 A/B fragments to the gfx11 16-wide replicated fragments, run the gfx11
 * WMMA, then convert the gfx11 D layout back to gfx12's.  This is a real gfx11
 * WMMA path, not a scalar fallback, and libr4d is not modified.
 */
#include <hip/hip_runtime.h>
#include <cstdint>

typedef short    r3d_kv_v8s  __attribute__((ext_vector_type(8)));
typedef float    r3d_kv_v8f  __attribute__((ext_vector_type(8)));
typedef _Float16 r3d_kv_v8h  __attribute__((ext_vector_type(8)));
typedef __bf16   r3d_kv_v16bf __attribute__((ext_vector_type(16)));
typedef __fp16   r3d_kv_v16hf __attribute__((ext_vector_type(16)));

__device__ __forceinline__ uint32_t r3d_kv_peer32(uint32_t v) {
    const int lane = (int)(threadIdx.x & 31u);
    return (uint32_t)__builtin_amdgcn_ds_bpermute((lane ^ 16) * 4, (int)v);
}

__device__ __forceinline__ float r3d_kv_peerf(float v) {
    return __builtin_bit_cast(float, r3d_kv_peer32(__builtin_bit_cast(uint32_t, v)));
}

union r3d_kv_u16b { uint32_t u[8]; r3d_kv_v16bf f; };
union r3d_kv_u16h { uint32_t u[8]; r3d_kv_v16hf f; };

__device__ __forceinline__ r3d_kv_v8f r3d_kv_wmma_bf16(r3d_kv_v8s a, r3d_kv_v8s b,
                                                        r3d_kv_v8f c) {
    const int lane = (int)(threadIdx.x & 31u);
    const uint4 ao = __builtin_bit_cast(uint4, a);
    const uint4 bo = __builtin_bit_cast(uint4, b);
    const uint4 ap = {r3d_kv_peer32(ao.x), r3d_kv_peer32(ao.y),
                      r3d_kv_peer32(ao.z), r3d_kv_peer32(ao.w)};
    const uint4 bp = {r3d_kv_peer32(bo.x), r3d_kv_peer32(bo.y),
                      r3d_kv_peer32(bo.z), r3d_kv_peer32(bo.w)};
    r3d_kv_u16b ua, ub;
    if (lane < 16) {
        ua.u[0] = ao.x; ua.u[1] = ao.y; ua.u[2] = ao.z; ua.u[3] = ao.w;
        ua.u[4] = ap.x; ua.u[5] = ap.y; ua.u[6] = ap.z; ua.u[7] = ap.w;
        ub.u[0] = bo.x; ub.u[1] = bo.y; ub.u[2] = bo.z; ub.u[3] = bo.w;
        ub.u[4] = bp.x; ub.u[5] = bp.y; ub.u[6] = bp.z; ub.u[7] = bp.w;
    } else {
        ua.u[0] = ap.x; ua.u[1] = ap.y; ua.u[2] = ap.z; ua.u[3] = ap.w;
        ua.u[4] = ao.x; ua.u[5] = ao.y; ua.u[6] = ao.z; ua.u[7] = ao.w;
        ub.u[0] = bp.x; ub.u[1] = bp.y; ub.u[2] = bp.z; ub.u[3] = bp.w;
        ub.u[4] = bo.x; ub.u[5] = bo.y; ub.u[6] = bo.z; ub.u[7] = bo.w;
    }
    const r3d_kv_v8f zero = (r3d_kv_v8f){0, 0, 0, 0, 0, 0, 0, 0};
    const r3d_kv_v8f d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ua.f, ub.f, zero);
    /* ds_bpermute is a wave operation; read all peers before the lane-half branch. */
    const r3d_kv_v8f p = {r3d_kv_peerf(d[0]), r3d_kv_peerf(d[1]),
                          r3d_kv_peerf(d[2]), r3d_kv_peerf(d[3]),
                          r3d_kv_peerf(d[4]), r3d_kv_peerf(d[5]),
                          r3d_kv_peerf(d[6]), r3d_kv_peerf(d[7])};
    r3d_kv_v8f o;
    if (lane < 16) {
        o[0] = d[0]; o[1] = p[0];
        o[2] = d[1]; o[3] = p[1];
        o[4] = d[2]; o[5] = p[2];
        o[6] = d[3]; o[7] = p[3];
    } else {
        o[0] = p[4]; o[1] = d[4];
        o[2] = p[5]; o[3] = d[5];
        o[4] = p[6]; o[5] = d[6];
        o[6] = p[7]; o[7] = d[7];
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] += c[e];
    return o;
}

__device__ __forceinline__ r3d_kv_v8f r3d_kv_wmma_f16(r3d_kv_v8h a, r3d_kv_v8h b,
                                                       r3d_kv_v8f c) {
    const int lane = (int)(threadIdx.x & 31u);
    const uint4 ao = __builtin_bit_cast(uint4, a);
    const uint4 bo = __builtin_bit_cast(uint4, b);
    const uint4 ap = {r3d_kv_peer32(ao.x), r3d_kv_peer32(ao.y),
                      r3d_kv_peer32(ao.z), r3d_kv_peer32(ao.w)};
    const uint4 bp = {r3d_kv_peer32(bo.x), r3d_kv_peer32(bo.y),
                      r3d_kv_peer32(bo.z), r3d_kv_peer32(bo.w)};
    r3d_kv_u16h ua, ub;
    if (lane < 16) {
        ua.u[0] = ao.x; ua.u[1] = ao.y; ua.u[2] = ao.z; ua.u[3] = ao.w;
        ua.u[4] = ap.x; ua.u[5] = ap.y; ua.u[6] = ap.z; ua.u[7] = ap.w;
        ub.u[0] = bo.x; ub.u[1] = bo.y; ub.u[2] = bo.z; ub.u[3] = bo.w;
        ub.u[4] = bp.x; ub.u[5] = bp.y; ub.u[6] = bp.z; ub.u[7] = bp.w;
    } else {
        ua.u[0] = ap.x; ua.u[1] = ap.y; ua.u[2] = ap.z; ua.u[3] = ap.w;
        ua.u[4] = ao.x; ua.u[5] = ao.y; ua.u[6] = ao.z; ua.u[7] = ao.w;
        ub.u[0] = bp.x; ub.u[1] = bp.y; ub.u[2] = bp.z; ub.u[3] = bp.w;
        ub.u[4] = bo.x; ub.u[5] = bo.y; ub.u[6] = bo.z; ub.u[7] = bo.w;
    }
    const r3d_kv_v8f zero = (r3d_kv_v8f){0, 0, 0, 0, 0, 0, 0, 0};
    const r3d_kv_v8f d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ua.f, ub.f, zero);
    const r3d_kv_v8f p = {r3d_kv_peerf(d[0]), r3d_kv_peerf(d[1]),
                          r3d_kv_peerf(d[2]), r3d_kv_peerf(d[3]),
                          r3d_kv_peerf(d[4]), r3d_kv_peerf(d[5]),
                          r3d_kv_peerf(d[6]), r3d_kv_peerf(d[7])};
    r3d_kv_v8f o;
    if (lane < 16) {
        o[0] = d[0]; o[1] = p[0];
        o[2] = d[1]; o[3] = p[1];
        o[4] = d[2]; o[5] = p[2];
        o[6] = d[3]; o[7] = p[3];
    } else {
        o[0] = p[4]; o[1] = d[4];
        o[2] = p[5]; o[3] = d[5];
        o[4] = p[6]; o[5] = d[6];
        o[6] = p[7]; o[7] = d[7];
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] += c[e];
    return o;
}

#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12 r3d_kv_wmma_bf16
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12  r3d_kv_wmma_f16
#include "../libr4d/r4d_attn_kv_sink_h256.hip"
#undef __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12
#undef __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12
