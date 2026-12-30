// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 C_Tamas
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* heph_decode.hip.h -- device helpers of the HEPH expert kernels: loads of the record, the activation arithmetic (as libr4d_nemochonk's r4d_moe_mxfp4_decode.hip, so an expert's outputs do not depend on
 * how its weights are stored) and the division of a step's work over the waves. */
#pragma once
#include <hip/hip_runtime.h>

#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "heph_circuit.h"
#include "heph_dev.h"

namespace {
using namespace heph;

#define HEPH_G(T) const __attribute__((address_space(1))) T*
#define HEPH_GW(T) __attribute__((address_space(1))) T*
typedef unsigned hu2 __attribute__((ext_vector_type(2)));
typedef unsigned hu3 __attribute__((ext_vector_type(3)));
typedef unsigned hu4 __attribute__((ext_vector_type(4)));
typedef float    hf2 __attribute__((ext_vector_type(2)));

/* A kernel's code starts at a multiple of n bytes. The same machine code of `up` for few rows took 2 to 5 % longer at one token when it lay across a 64 KB boundary (same bytes at another address, seen over some 400 builds):
 * the launch then waits for a second page of code on its way. With n >= the kernel's size, 64 KB a multiple of n, it never does. Device only: the host's stubs need no place of their own. */
#if defined(__HIP_DEVICE_COMPILE__)
#define HEPH_CODE_AT(n) __attribute__((aligned(n)))
#else
#define HEPH_CODE_AT(n)
#endif
/* ---- values every lane of a wave shares */
__device__ __forceinline__ int uni(int v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ __forceinline__ const uint8_t* uni(const uint8_t* p) { const uint64_t v = (uint64_t)p; return (const uint8_t*)((uint64_t)(uint32_t)uni((int)(v >> 32)) << 32 | (uint32_t)uni((int)v)); }
/* a load that stays a vector load where every lane reads one address: behind a chained wait the scalar cache may hold an older value */
__device__ __forceinline__ int vload(const int32_t* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
/* expert e's plane from its table; e is the same in every lane */
__device__ __forceinline__ const uint8_t* entry(const void* const* base, const int* step, const int* at, int e) {
    int t = 0;
#pragma unroll
    for (int k = 1; k < HEPH_TABLES; ++k) t += e >= at[k];
    const int i = e - at[t], st = step[t];
    return st ? (const uint8_t*)base[t] + (int64_t)i * st : uni((const uint8_t*)__hip_atomic_load((const uint64_t*)base[t] + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
}

/* All of the launch's geometry asked for at once, a word a 64-byte line, before anything else waits for memory. The compiler reads a field of `m` where it is first used, and those places wait for one
 * another (offsets, division, rows' strides, tables): without this the lines come one after the other, each a trip of its own; with it the later reads find them in the scalar cache. No code but the loads. */
__device__ __forceinline__ void read_ahead(const int32_t* off, const HephMeta& m) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(sizeof(HephMeta) > 5 * 64 && sizeof(HephMeta) <= 6 * 64, "a word a line; off and experts lie on the first and the last");
    const char* const p = (const char*)&m;
    asm volatile("" : : "s"(off), "s"(m.experts), "s"(*(const uint32_t*)(p + 64)), "s"(*(const uint32_t*)(p + 128)), "s"(*(const uint32_t*)(p + 192)), "s"(*(const uint32_t*)(p + 256)), "s"(*(const uint32_t*)(p + 320)));
#else
    (void)off; (void)m;
#endif
}

/* ---- the record */
template <int R4> struct Block { uint32_t v[Rate<R4>::W]; };
/* ONCE: no later pass of this launch reads these bytes again. The load carries the non-temporal hint, so that its line is the first to leave L2 and not one of outputs that is half written or of activations that other waves
 * still read. A hint only. Not for exponents: a line of theirs serves several turns. A macro, because a template argument would drop the pointer type's own alignment. */
#if defined(__HIP_DEVICE_COMPILE__)
#define HEPH_LOAD(once, p) ((once) ? __builtin_nontemporal_load(p) : *(p))
#else
#define HEPH_LOAD(once, p) (*(p))
#endif
template <int R4, bool ONCE = false> __device__ __forceinline__ void load_block(const uint8_t* p, Block<R4>& r, int odd) {
    constexpr int W = Rate<R4>::W;
    typedef hu4 a4 __attribute__((aligned(4))); typedef hu2 a2 __attribute__((aligned(4))); typedef hu3 a3 __attribute__((aligned(4)));
    const a4 q = HEPH_LOAD(ONCE, (HEPH_G(a4))p);
    r.v[0] = q[0]; r.v[1] = q[1]; r.v[2] = q[2]; r.v[3] = q[3];
    if constexpr (W == 5) r.v[4] = HEPH_LOAD(ONCE, (HEPH_G(uint32_t))(p + 16));
    if constexpr (W == 6) { const a2 t = HEPH_LOAD(ONCE, (HEPH_G(a2))(p + 16)); r.v[4] = t[0]; r.v[5] = t[1]; }
    if constexpr (W == 7) { const a3 t = HEPH_LOAD(ONCE, (HEPH_G(a3))(p + 16)); r.v[4] = t[0]; r.v[5] = t[1]; r.v[6] = t[2]; }
    if constexpr (W == 8) { const a4 t = HEPH_LOAD(ONCE, (HEPH_G(a4))(p + 16)); r.v[4] = t[0]; r.v[5] = t[1]; r.v[6] = t[2]; r.v[7] = t[3]; }
    ends<R4>(r.v, odd);
}
/* The tail of the row before on the ring, from the lane that holds it. The rings of RING rows lie X lanes a row: X = 4, rings of four over 16 lanes; X = 1, rings of four or two over 4 or 2 lanes. */
template <int R4, int RING, int X> __device__ __forceinline__ void tail_of_row_before(const Block<R4>& r, uint32_t* q) {
    if constexpr (R4 != HEPH_RAW) {
        static_assert(X == 1 ? RING == 2 || RING == 4 : X == 4 && RING == 4);
        constexpr int ctl = X == 4 ? 0x124 /* row rotate by 4 */ : RING == 4 ? 0x93 /* quad 3 0 1 2 */ : 0xB1 /* quad 1 0 3 2 */;
        tail<R4>(r.v, q);
        each<Rate<R4>::TAIL>([&](auto I) { constexpr int i = decltype(I)::value; q[i] = __builtin_amdgcn_update_dpp(q[i], q[i], ctl, 0xF, 0xF, true); });
    }
}
__device__ __forceinline__ float dot4(uint32_t w, uint32_t a, float acc) { return __builtin_amdgcn_dot4_f32_fp8_fp8(w, a, acc); }
constexpr uint32_t kNaN = 0x7FC00000u;

/* ---- activations */
__device__ __forceinline__ float bf16r(float f) { return bf16_to_f32((uint16_t)(bf16_hi_rne_nan(f) >> 16)); }
__device__ __forceinline__ float ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = __float_as_uint(raw);
    uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
    if (e > 0x7f000000u) e = 0x7f000000u;
    return __uint_as_float(e);
}
__device__ __forceinline__ float ue8m0_inv(float sc) { return __uint_as_float(0x7f000000u - __float_as_uint(sc)); }
__device__ __forceinline__ float relu2_clamped(float v, float limit, float inv_limit, int round) {
    if (v <= 0.0f) return 0.0f;
    const float x = inv_limit != 0.0f ? v * inv_limit : v / limit;
    float t;
    if (x < 0.004f) t = x;
    else { const float e = __builtin_amdgcn_exp2f(x * -2.8853900817779268147f); t = (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e); }
    t *= limit;
    if (round) t = bf16r(t);
    if (!(t >= 0.0f) && !(t != t)) t = 0.0f;
    return t * t;
}
__device__ __forceinline__ uint8_t fp8_1(float v, float inv) { return (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v * inv, -448.0f), 448.0f), 0.0f, 0, false) & 0xff); }
__device__ __forceinline__ uint32_t fp8_4(float a, float b, float c, float d, float inv) {
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(a * inv, -448.0f), 448.0f), fminf(fmaxf(b * inv, -448.0f), 448.0f), 0, false);
    return (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(c * inv, -448.0f), 448.0f), fminf(fmaxf(d * inv, -448.0f), 448.0f), pk, true);
}

/* ---- the live experts of a step and the division of the work */
constexpr int kExperts = 512;
struct Live { int16_t exp[kExperts], r0[kExperts], r1[kExperts]; uint16_t cnt[16]; int first, end; };
struct Offs { hu2 o[2]; };
/* asked for before other work, so that they are there when live_list needs them */
__device__ __forceinline__ Offs load_offsets(const int32_t* off, int experts) {
    typedef hu2 a4 __attribute__((aligned(4)));
    Offs r;
    const int tid = (int)threadIdx.x;
    each<2>([&](auto K) { constexpr int k = decltype(K)::value; r.o[k] = hu2{ 0, 0 }; if (tid + 256 * k < experts) r.o[k] = *(HEPH_G(a4))(off + tid + 256 * k); });
    return r;
}
/* the experts with rows and their first / end rows, in order; one round for up to 512. Returns how many. l.first, l.end: the offsets of expert 0 and past the last one, from the lanes that hold them. */
__device__ __forceinline__ int live_list(const Offs& r, Live& l, int experts) {
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    uint32_t mask[2];
    each<2>([&](auto K) { constexpr int k = decltype(K)::value; mask[k] = (uint32_t)__ballot((int)r.o[k][1] > (int)r.o[k][0]); if (lane == 0) l.cnt[8 * k + wave] = (uint16_t)__builtin_popcount(mask[k]); });
    if (tid == 0) l.first = (int)r.o[0][0];
    each<2>([&](auto K) { constexpr int k = decltype(K)::value; if (tid + 256 * k == experts - 1) l.end = (int)r.o[k][1]; });
    lds_barrier();
    /* the counts' running sum over lanes 0 .. 15, a count a lane (lanes 16 .. 31 the same again) */
    int sum = l.cnt[lane & 15];
    each<4>([&](auto I) { sum += __builtin_amdgcn_update_dpp(0, sum, 0x110 + (1 << decltype(I)::value) /* row_shr 1, 2, 4, 8 */, 0xF, 0xF, true); });
    const int n = __builtin_amdgcn_readlane(sum, 15), uw = uni(wave);
    const int at[2] = { __builtin_amdgcn_readlane(sum, uw) - __builtin_popcount(mask[0]), __builtin_amdgcn_readlane(sum, uw + 8) - __builtin_popcount(mask[1]) };
    each<2>([&](auto K) { constexpr int k = decltype(K)::value; if ((int)r.o[k][1] > (int)r.o[k][0]) { const int d = at[k] + __builtin_popcount(mask[k] & ((1u << lane) - 1u)); l.exp[d] = (int16_t)(tid + 256 * k); l.r0[d] = (int16_t)r.o[k][0]; l.r1[d] = (int16_t)r.o[k][1]; } });
    lds_barrier();
    return n;
}
/* how many i in [0, n) have f(i), true up to some i and false from there */
template <class F> __device__ __forceinline__ int count_while(int n, F&& f) {
    const int lane = (int)threadIdx.x & 31, p = 16 * lane, c = __builtin_popcount((uint32_t)__ballot(p < n && f(p < n ? p : 0)));
    if (c == 0) return 0;
    const int q = 16 * (c - 1) + lane;
    return uni(16 * (c - 1) + __builtin_popcount((uint32_t)__ballot(lane < 16 && q < n && f(q < n ? q : 0))));
}
/* num / den for 0 <= num, 0 < den and a quotient below 2^16: the float product is less than 2^-19 (relative) short and never above, so the integer is right or one too small */
__device__ __forceinline__ int quotient(int num, int den) {
    const int q = (int)((float)num * (__builtin_amdgcn_rcpf((float)den) * 0x1.ffffep-1f));
    return q + ((q + 1) * den <= num);
}
/* Work = (live expert, unit of its columns). A unit of an expert with r rows costs cost[run] + rcost r; the rows before an expert are its first row, so the running cost needs no sum. The waves get equal shares. */
struct At { int i, u; };
template <int B> struct Split {
    int start[B], base[B], n, rows, off0, units, total;      /* run b's first live expert, the cost of all live experts before it */
    __device__ __forceinline__ Split(const Live& l, const HephMeta& m, int live, int first, int end, int un) : n(live), rows(end - first), off0(first), units(un) {
        start[0] = base[0] = 0;
        for (int b = 1; b < B; ++b) { start[b] = b < m.runs ? count_while(n, [&](int i) { return (int)l.exp[i] < m.lo[b]; }) : n; base[b] = base[b - 1] + m.cost[b - 1] * (start[b] - start[b - 1]); }
        total = (base[B - 1] + m.cost[B - 1] * (n - start[B - 1]) + m.rcost * rows) * units;
    }
    __device__ __forceinline__ int before(const Live& l, const HephMeta& m, int i) const {
        int c = base[0] + m.cost[0] * i;
        for (int b = 1; b < B; ++b) if (i >= start[b]) c = base[b] + m.cost[b] * (i - start[b]);
        return (c + m.rcost * ((int)l.r0[i] - off0)) * units;
    }
    __device__ __forceinline__ int run(int i) const { int b = 0; for (int k = 1; k < B; ++k) b += i >= start[k]; return b; }
    /* wave w's share of W: from A to Z, cut points total / W apart and the first total % W shares one longer. Both ends in one search: every 16th expert against both, then lanes 0 .. 15 look for A, 16 .. 31 for Z;
     * the lane that holds an end's expert has its cost and rows too. The last wave's Z is (n - 1, units). */
    __device__ __forceinline__ void cut(const Live& l, const HephMeta& m, int w, int W, At& A, At& Z) const {
        A = Z = { 0, 0 };
        if (n == 0) return;
        const int lane = (int)threadIdx.x & 31, q = (int)((unsigned)total / (unsigned)W), r = total - q * W, ta = q * w + min(w, r), tz = q * (w + 1) + min(w + 1, r);
        const int p = 16 * lane, bp = before(l, m, p < n ? p : 0);
        const int ia = 16 * (__builtin_popcount((uint32_t)__ballot(p < n && bp <= ta)) - 1), iz = 16 * (__builtin_popcount((uint32_t)__ballot(p < n && bp <= tz)) - 1);
        const int i = (lane < 16 ? ia : iz) + (lane & 15), k = i < n ? i : 0, b = before(l, m, k), rk = (int)l.r1[k] - (int)l.r0[k];
        const uint32_t le = (uint32_t)__ballot(i < n && b <= (lane < 16 ? ta : tz));
        const int la = __builtin_popcount(le & 0xffffu) - 1, lz = __builtin_popcount(le >> 16) - 1;
        A.i = ia + la; Z.i = iz + lz;
        A.u = quotient(ta - __builtin_amdgcn_readlane(b, la), m.cost[B == 1 ? 0 : run(A.i)] + m.rcost * __builtin_amdgcn_readlane(rk, la));
        Z.u = quotient(tz - __builtin_amdgcn_readlane(b, 16 + lz), m.cost[B == 1 ? 0 : run(Z.i)] + m.rcost * __builtin_amdgcn_readlane(rk, 16 + lz));
    }
};
template <int RM, class F> __device__ __forceinline__ void with_rows(int n, F&& f) {
    if constexpr (RM >= 4) if (n >= 4) { f(Int<4>{}); return; }
    if constexpr (RM >= 3) if (n == 3) { f(Int<3>{}); return; }
    if constexpr (RM >= 2) if (n >= 2) { f(Int<2>{}); return; }
    f(Int<1>{});
}
/* a kernel's rates, and the loop for the rate at hand */
template <int... R> struct Rates {
    static constexpr int B = sizeof...(R) == 1 ? 1 : HEPH_RUNS;
    __host__ __device__ static constexpr bool has(int r4) { return ((R == r4) || ...); }
    template <class F> __device__ __forceinline__ static void with(int r4, F&& f) { if constexpr (sizeof...(R) == 1) (f(Int<R>{}), ...); else ((r4 == R ? (f(Int<R>{}), 0) : 0), ...); }
};
__device__ __forceinline__ void lds_fence() { asm volatile("" ::: "memory"); }

template <int R4> struct UpSet { Block<R4> r[3]; uint32_t e[2]; };
template <int R4> struct Column { Block<R4> r; uint32_t e, f; };

template <int X> __device__ __forceinline__ float merge(bool hi, float u, float v) {
    const float a = hi ? v : u, b = hi ? u : v;
    return a + __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, b), 0x160 | X, 0xF, 0xF, true));
}

template <class RATES> constexpr int share_above() { return RATES::has(8) || RATES::has(9) || RATES::has(10) || RATES::has(12) ? 32 : 20; }
template <class RATES> constexpr bool once_from_9() { return !(RATES::has(13) || RATES::has(15)); }
template <class RATES> inline bool serves(const HephMeta& m) { for (int b = 0; b < m.runs; ++b) if (!RATES::has(m.r4[b])) return false; return RATES::B > 1 || m.runs == 1; }

inline int heph_env_int(const char* name, int dflt) { const char* e = getenv(name); return e && *e ? atoi(e) : dflt; }
inline int heph_decode_groups(int most, bool* chain) {
    static const int unbounded = heph_env_int("RADIANCE_CHAIN_UNBOUNDED", 1);
    if (*chain && !unbounded) *chain = most <= 48;
    return most;
}

}  // namespace
