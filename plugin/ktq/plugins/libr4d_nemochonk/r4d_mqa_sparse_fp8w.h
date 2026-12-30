// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_mqa_sparse_fp8w.h: a step of 16 keys of the prompt's sparse attention at 16 heads on the 8-bit WMMAs. Included by r4d_mqa_sparse_pair_h256.hip, inside its namespace.
 *   - K and V lie in the cache as E4M3 bytes and go into v_wmma_f32_16x16x16_fp8_fp8 as they are. Before, each byte was widened to bf16 first: some 300 of a step's 440 vector instructions.
 *   - The other factor, the query or p, has 8 significant bits (bf16) and goes in as the sum of two E4M3 numbers, its upper four bits and the rest: two 8-bit WMMAs for one bf16 WMMA, and one of those takes twice as long.
 *     E4M3 reaches from 2^-9 to 448, so the query is scaled by a power of two to a largest value of 128 to 256 in each head, and p to at most 256. What falls below 2^-10 there is less than 2^-17 of the largest factor.
 *   - A key's scales reach the lanes by DPP (row_share, a modifier of the multiplication) and not by ds_bpermute: the lanes of the upper half load the scales of the key 8 further on. */

typedef int fp8frag __attribute__((ext_vector_type(2)));
typedef float r4d_f32x4 __attribute__((ext_vector_type(4)));      /* float4 is a class: the host's pass cannot read one through an address space */

__device__ __forceinline__ v8f mma_fp8(fp8frag a, fp8frag b, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c); }

template <class F> __device__ __forceinline__ void each8(F f) {
    f(std::integral_constant<int, 0>{}); f(std::integral_constant<int, 1>{}); f(std::integral_constant<int, 2>{}); f(std::integral_constant<int, 3>{});
    f(std::integral_constant<int, 4>{}); f(std::integral_constant<int, 5>{}); f(std::integral_constant<int, 6>{}); f(std::integral_constant<int, 7>{});
}

/* lane E's value in each row of sixteen lanes */
template <int E> __device__ __forceinline__ float row_share(float v) { return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x150 | E, 0xf, 0xf, true)); }

/* log2 of a normal number: the library's has three instructions more, for denormals */
__device__ __forceinline__ float fp8_log2(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_logf(x);
#else
    return log2f(x);
#endif
}
/* a register nobody has written: both halves are about to be */
__device__ __forceinline__ int fp8_blank() {
    int x;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "=v"(x));      /* volatile: else all of them become one register, copied for each */
#else
    x = 0;
#endif
    return x;
}
/* The compiler folds a row_share into its use only if it finds the use within 20 instructions, and left alone it puts all shares of a step in front. This keeps each with its own. */
__device__ __forceinline__ void row_share_near(float& out, float& a, float& b, float& c) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(out), "+v"(a), "+v"(b), "+v"(c));
#endif
}
/* x (four values of at most 448) as hi + lo in E4M3: exact where x has 8 significant bits and lo is no smaller than 2^-9 */
__device__ __forceinline__ void split_fp8x4(float x0, float x1, float x2, float x3, int& hi, int& lo) {
    const float h0 = __uint_as_float(__float_as_uint(x0) & 0xFFF00000u), h1 = __uint_as_float(__float_as_uint(x1) & 0xFFF00000u);
    const float h2 = __uint_as_float(__float_as_uint(x2) & 0xFFF00000u), h3 = __uint_as_float(__float_as_uint(x3) & 0xFFF00000u);
    hi = __builtin_amdgcn_cvt_pk_fp8_f32(h2, h3, __builtin_amdgcn_cvt_pk_fp8_f32(h0, h1, fp8_blank(), false), true);
    lo = __builtin_amdgcn_cvt_pk_fp8_f32(x2 - h2, x3 - h3, __builtin_amdgcn_cvt_pk_fp8_f32(x0 - h0, x1 - h1, fp8_blank(), false), true);
}

/* A head whose largest logit grows has all it has summed scaled down, some 130 instructions for the whole row's sums. So its reference goes this far (in log2) above the new largest one, and the many small steps after it need
 * nothing. The largest p is then 2^-kRoom and not 1, and p keeps kRoom bits fewer below it. */
constexpr float kRoom = 1.0f;

constexpr int kQReg8 = 1;      /* of a query's 16 fragments those in registers (<= 192 VGPR CWSR budget); the others lie in LDS, sq[g - kQReg8][lane] = hi, lo */

/* A head's query as 16 fragments of 16 columns, hi and lo. A lane has columns 32 p + 16 h + 0 .. 15 in fragments 2 p and 2 p + 1: the order in which it loads K, 16 bytes at a time. -> what takes the scaling out again */
__device__ __forceinline__ float fp8_query(const uint16_t* qp, int lane, int h, fp8frag (&qh)[kQReg8], fp8frag (&ql)[kQReg8], uint32_t (*sq)[32][4]) {
    r4d_u32x4 u[16];
#pragma unroll
    for (int g = 0; g < 16; ++g) u[g] = *(const r4d_u32x4*)(qp + (g >> 1) * 32 + 16 * h + (g & 1) * 8);
    float m = 0.0f;
#pragma unroll
    for (int g = 0; g < 16; ++g)
#pragma unroll
        for (int w = 0; w < 4; ++w) m = fmaxf(m, fmaxf(fabsf(bf16w_lo(u[g][w])), fabsf(bf16w_hi(u[g][w]))));
    m = fmaxf(m, swap16_fi(m));
    const uint32_t e = min(max(__float_as_uint(m) >> 23, 8u), 253u);
    const float up = __uint_as_float((261u - e) << 23);
#pragma unroll
    for (int g = 0; g < 16; ++g) {
        int h0, h1, l0, l1;
        split_fp8x4(bf16w_lo(u[g][0]) * up, bf16w_hi(u[g][0]) * up, bf16w_lo(u[g][1]) * up, bf16w_hi(u[g][1]) * up, h0, l0);
        split_fp8x4(bf16w_lo(u[g][2]) * up, bf16w_hi(u[g][2]) * up, bf16w_lo(u[g][3]) * up, bf16w_hi(u[g][3]) * up, h1, l1);
        if (g < kQReg8) {
            qh[g] = fp8frag{ h0, h1 };
            ql[g] = fp8frag{ l0, l1 };
        } else {
            *(uint4*)&sq[g - kQReg8][lane][0] = make_uint4((uint32_t)h0, (uint32_t)h1, (uint32_t)l0, (uint32_t)l1);
        }
        sched_barrier();
    }
    return __uint_as_float((e - 7u) << 23);
}

/* the row's sums: acc 256 times that of p V, l that of p, both over 2^m_ref (one a head) */
struct Fp8Row { v8f acc[16]; float m_ref, l; };

/* An address all lanes share, in scalar registers, plus a lane's 32-bit offset: one register a lane and no 64-bit sums. Hidden from the compiler, which otherwise joins the two early. */
typedef __attribute__((address_space(1))) const uint8_t* fp8_mem;
__device__ __forceinline__ fp8_mem fp8_shared(const void* p) {
    fp8_mem c = (fp8_mem)p;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+s"(c));
#endif
    return c;
}
__device__ __forceinline__ uint32_t fp8_mul24(uint32_t a, uint32_t b) { return (a & 0xffffffu) * (b & 0xffffffu); }      /* both below 2^24: the quick multiplier */

/* raw: the slots of keys k0 + (c ^ 8 h), -1 = none. NEAR: the whole cache lies within 4 GB of its start (the launcher has looked) */
template <bool NEAR>
__device__ __forceinline__ void mqa_step_16keys_fp8w(const MqaArgs& a, int raw, const fp8frag (&qh)[kQReg8], const fp8frag (&ql)[kQReg8], const uint32_t (*sq)[32][4], float qscale, Fp8Row& R, int lane, int c, int h) {
    const bool ok = raw >= 0 && raw < a.max_slots;
    const int sl = ok ? raw : 0;
    fp8_mem kp, vp, sp;      /* NEAR: the shared start; else a lane's own addresses */
    uint32_t ko = 0, vo_ = 0, so = 0;
    if constexpr (NEAR) {
        const uint32_t ox = fp8_mul24((uint32_t)sl >> 4, (uint32_t)a.kv_p) + fp8_mul24((uint32_t)sl & 15u, (uint32_t)a.kv_t), oy = r4d_xor_lane_u32<8>(ox);
        kp = vp = sp = fp8_shared(a.kv);
        ko = (h ? oy : ox) + 16 * h;                             /* key c */
        vo_ = ((c & 8) ? oy + 16 : ox) + kD;                     /* key 8 h + (c & 7) */
        so = ox + 2 * kD;
    } else {
        const unsigned long long ox = (unsigned long long)(sl >> 4) * (unsigned long long)a.kv_p + (unsigned long long)(sl & 15) * (unsigned long long)a.kv_t;
        const unsigned long long oy = r4d_xor_lane_u64<8>(ox);
        const fp8_mem kv = (fp8_mem)a.kv;
        kp = kv + (h ? oy : ox) + 16 * h;
        vp = kv + ((c & 8) ? oy : ox) + kD + ((c & 8) ? 16 : 0);
        sp = kv + ox + 2 * kD;
    }
    const r4d_f32x4 sc = *(__attribute__((address_space(1))) const r4d_f32x4*)(sp + so);

    constexpr int kV = 2;       /* loads of V in flight (keeps VGPRs <= 192 with 0 spills) */
    v8s tr[kV];
    v8f s[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {       /* columns 0 .. 127, 128 .. 255: a K scale each */
        r4d_u32x4 k[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) k[p] = *(__attribute__((address_space(1))) const r4d_u32x4*)(kp + ko + 32 * (4 * i + p));
        sched_barrier();
        s[i] = (v8f){ 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
#pragma unroll
        for (int g = 8 * i; g < 8 * i + 8; ++g) {
            const r4d_u32x4 w = k[(g - 8 * i) >> 1];
            const fp8frag kf = { (int)w[(g & 1) * 2], (int)w[(g & 1) * 2 + 1] };
            fp8frag q0, q1;
            if (g < kQReg8) {
                q0 = qh[g]; q1 = ql[g];
            } else {
                const uint4 v = *(const uint4*)&sq[g - kQReg8][lane][0];
                q0 = fp8frag{ (int)v.x, (int)v.y }; q1 = fp8frag{ (int)v.z, (int)v.w };
            }
            s[i] = mma_fp8(kf, q0, s[i]);
            s[i] = mma_fp8(kf, q1, s[i]);
        }
        s[i] = wmma_exec_guard(s[i]);
        sched_barrier();
        if (i == 1) {
#pragma unroll
            for (int p = 0; p < kV; ++p) tr[p] = load_tr_b128((const void*)(vp + vo_ + 32 * p));
            sched_barrier();
        }
    }

    /* a key counts by p times its larger V scale vm: log2 vm goes into the logit, and what E4M3 has to hold is at most 1 whatever the scales are; p itself, for the sum, is that over vm */
    const float vm = fmaxf(fmaxf(sc.z, sc.w), 0x1p-60f), rv = __builtin_amdgcn_rcpf(vm), r256 = 256.0f * rv, z = sc.z * r256, w = sc.w * r256, bias = ok ? fp8_log2(vm) : -INFINITY;
    /* the logits less `ref` */
    auto logits = [&](float ref, v8f& u) __attribute__((always_inline)) {
        float kx = sc.x, ky = sc.y, kb = bias;
        each8([&](auto E) {
            constexpr int e = decltype(E)::value;
            float x = __builtin_fmaf(__builtin_fmaf(row_share<e>(ky), s[1][e], row_share<e>(kx) * s[0][e]), qscale, row_share<e>(kb) - ref);
            row_share_near(x, kx, ky, kb);
            u[e] = x;
        });
        float top = u[0];
#pragma unroll
        for (int e = 1; e < 8; ++e) top = fmaxf(top, u[e]);
        return top;
    };
    v8f u;
    if (wave_any(logits(R.m_ref, u) > 0.0f)) {
        const float top = logits(0.0f, u), t = fmaxf(top, swap16_fi(top)), mnew = t > R.m_ref ? t + kRoom : R.m_ref, alpha = ex2(R.m_ref - mnew);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
            for (int e = 0; e < 8; ++e) R.acc[dt][e] *= alpha;
        R.l *= alpha;
        R.m_ref = mnew;
#pragma unroll
        for (int e = 0; e < 8; ++e) u[e] -= mnew;
    }
    float p0[8], p1[8];
    float kr = rv, kz = z, kw = w;
    each8([&](auto E) { constexpr int e = decltype(E)::value; const float p = ex2(u[e]); R.l += row_share<e>(kr) * p; p0[e] = row_share<e>(kz) * p; p1[e] = row_share<e>(kw) * p; row_share_near(R.l, kr, kz, kw); });
    fp8frag ph[2], pl[2];
    int x0, x1, y0, y1;
    split_fp8x4(p0[0], p0[1], p0[2], p0[3], x0, y0);
    split_fp8x4(p0[4], p0[5], p0[6], p0[7], x1, y1);
    ph[0] = fp8frag{ x0, x1 }; pl[0] = fp8frag{ y0, y1 };
    split_fp8x4(p1[0], p1[1], p1[2], p1[3], x0, y0);
    split_fp8x4(p1[4], p1[5], p1[6], p1[7], x1, y1);
    ph[1] = fp8frag{ x0, x1 }; pl[1] = fp8frag{ y0, y1 };
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        union { v8s v; uint32_t w[4]; } t;
        t.v = tr[p % kV];
        const fp8frag ve = { (int)__builtin_amdgcn_perm(t.w[1], t.w[0], 0x06040200u), (int)__builtin_amdgcn_perm(t.w[3], t.w[2], 0x06040200u) };
        const fp8frag vo = { (int)__builtin_amdgcn_perm(t.w[1], t.w[0], 0x07050301u), (int)__builtin_amdgcn_perm(t.w[3], t.w[2], 0x07050301u) };
        if (p + kV < 8) tr[p % kV] = load_tr_b128((const void*)(vp + vo_ + 32 * (p + kV)));
        const int i = p >> 2;
        R.acc[2 * p]     = mma_fp8(ve, ph[i], R.acc[2 * p]);
        R.acc[2 * p + 1] = mma_fp8(vo, ph[i], R.acc[2 * p + 1]);
        R.acc[2 * p]     = mma_fp8(ve, pl[i], R.acc[2 * p]);
        R.acc[2 * p + 1] = mma_fp8(vo, pl[i], R.acc[2 * p + 1]);
        sched_barrier();
    }
}
