// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: pointer-sized fields are int64_t).
// Derived from StillDeadcode/radiance kernels/libr4d, modified for KTQ.
// r4d_ar_seq.h -- device-resident sequence counters, wrap-safe waits, link wake, and P2P push
// verification for 2-rank exact all-reduce junctions in OOT libr4d plugins.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "r4d_common.h"
#include "r4d_ar_abort.h"

__device__ __forceinline__ void r4d_lds_barrier() {
    lds_barrier();
}

__device__ __forceinline__ void r4d_ar_seq_take_bn(unsigned int* __restrict__ ctrs, unsigned int nbw,
                                                   unsigned int b, unsigned int nb,
                                                   unsigned int& s_seq, unsigned int& s_slot,
                                                   unsigned int steps = 1u) {
    const unsigned int tid = threadIdx.x, nt = blockDim.x;
    unsigned int* const par = ctrs + nbw;
    const unsigned int pt = nt > 32u ? 32u : 0u;
    if (tid == 0) s_seq = atomicAdd(&ctrs[b], steps) + 1u;
    if (tid == pt) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (unsigned int j = b + (tid + 1u) * nb; j < nbw; j += nt * nb) atomicAdd(&par[j], 1u);
    r4d_lds_barrier();
}

__device__ __forceinline__ void r4d_ar_seq_take(unsigned int* __restrict__ ctrs, unsigned int nbw,
                                                unsigned int& s_seq, unsigned int& s_slot,
                                                unsigned int steps = 1u) {
    r4d_ar_seq_take_bn(ctrs, nbw, blockIdx.x, gridDim.x, s_seq, s_slot, steps);
}

#define R4D_ARCHK_SALT       0x6C8E9CF5u
#ifndef R4D_ARCHK_U16
#define R4D_ARCHK_U16        0x80000000u
#endif
#define R4D_ARCHK_DEADLINE   200000000ull
#define R4D_AR_FLAG_DEADLINE 3000000000ull
#define R4D_AR_SPIN_MAX      4000000000ULL
#define R4D_AR_SPIN_DEADLINE 400000000ull

__device__ __forceinline__ bool r4d_ar_spin_late(unsigned long long z, unsigned long long& t0) {
    if ((z & 0xffffull) != 0ull) return false;
    const unsigned long long now = wall_clock64();
    if (t0 == 0ull) { t0 = now; return false; }
    return now - t0 > R4D_AR_FLAG_DEADLINE;
}

__device__ __forceinline__ bool r4d_ar_spin_tick(unsigned long long& z,
                                                  unsigned long long& t0) {
    ++z;
    if ((z & 63ull) != 0ull) return false;
    const unsigned long long now = wall_clock64();
    if (t0 == 0ull) { t0 = now; return false; }
    return now - t0 > R4D_AR_SPIN_DEADLINE;
}

__device__ __forceinline__ unsigned int r4d_archk_mix(unsigned int v, unsigned int e) {
    unsigned int x = v ^ (e * 0x9E3779B9u);
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ unsigned int r4d_archk_u4(int4 v, unsigned int e) {
    return r4d_archk_mix((unsigned int)v.x, e) + r4d_archk_mix((unsigned int)v.y, e + 1u) +
           r4d_archk_mix((unsigned int)v.z, e + 2u) + r4d_archk_mix((unsigned int)v.w, e + 3u);
}

__device__ __forceinline__ unsigned int r4d_archk_u4(uint4 v, unsigned int e) {
    return r4d_archk_mix(v.x, e) + r4d_archk_mix(v.y, e + 1u) +
           r4d_archk_mix(v.z, e + 2u) + r4d_archk_mix(v.w, e + 3u);
}

__device__ __forceinline__ unsigned int* r4d_archk_word(unsigned int* flags, unsigned int nbw,
                                                        unsigned int slot, unsigned int b) {
    return flags + nbw + slot * nbw + b;
}

__device__ __forceinline__ unsigned int r4d_archk_wave_sum(unsigned int h) {
    h += r4d_xor_lane_u32<16>(h);
    h += r4d_xor_lane_u32<8>(h);
    h += r4d_xor_lane_u32<4>(h);
    h += r4d_xor_lane_u32<2>(h);
    h += r4d_xor_lane_u32<1>(h);
    return h;
}

/* Early PCIe link wake into the reserved wake word behind flags + check words (peer_flags[3*nbw]). */
__device__ __forceinline__ void r4d_ar_link_wake(unsigned int* peer_flags, unsigned int nbw) {
    if (threadIdx.x == 0)
        __hip_atomic_store(&peer_flags[3u * nbw], blockIdx.x, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
}

/* ABI 53 collective early link-gate release (rad_kernel_collective() == 2):
 * Read the engine's host-resident 64-bit link gate word once on kernel start (overlapping the
 * push), then decrement it atomically at system scope once the last block observes peer arrival. */
__device__ __forceinline__ long long r4d_ar_link_word(const long long* gate, unsigned int tid) {
    return gate && tid == 0u
        ? __hip_atomic_load(gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
        : 0LL;
}

__device__ __forceinline__ void r4d_ar_link_landed(long long* gate, long long word,
                                                   unsigned int* ctr, unsigned int nb,
                                                   unsigned int tid) {
    if (!gate || tid != 0u) return;
    const unsigned int prev = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_AGENT);
    if (prev + 1u != nb) return;
    __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (word & 1LL)
        __hip_atomic_fetch_add(gate, -1LL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void r4d_archk_put(unsigned int h, unsigned int* peer_flags,
                                              unsigned int nbw, unsigned int slot,
                                              unsigned int b, unsigned int seq,
                                              bool release = false) {
    __shared__ unsigned int s_ckp[32];
    const unsigned int tid = threadIdx.x, nt = blockDim.x;
    h = r4d_archk_wave_sum(h);
    if ((tid & 31u) == 0u) s_ckp[tid >> 5] = h;
    __syncthreads();
    if (tid == 0) {
        unsigned int t = 0u;
        for (unsigned int w = 0; w < (nt + 31u) / 32u; ++w) t += s_ckp[w];
        unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, b);
        if (release)
            __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_SYSTEM);
        else
            __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

template <typename F>
__device__ __forceinline__ void r4d_archk_wait(unsigned int* my_flags, unsigned int nbw,
                                               unsigned int slot, unsigned int b,
                                               unsigned int seq, const F& rehash) {
    __shared__ unsigned int s_ckw[32];
    __shared__ unsigned int s_ckok;
    const unsigned int tid = threadIdx.x, nt = blockDim.x;
    const unsigned long long t0 = tid == 0 ? wall_clock64() : 0ull;
    bool expired = false;
    for (;;) {
        const unsigned int want = tid == 0
            ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, b),
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        unsigned int h = 0u;
        rehash(h);
        h = r4d_archk_wave_sum(h);
        if ((tid & 31u) == 0u) s_ckw[tid >> 5] = h;
        __syncthreads();
        if (tid == 0) {
            unsigned int t = 0u;
            for (unsigned int w = 0; w < (nt + 31u) / 32u; ++w) t += s_ckw[w];
            const bool ok = t + seq * R4D_ARCHK_SALT == want ||
                            ktq_ar::aborted(my_flags + 3u * nbw + 1u);
            if (!ok) {
                if (expired) ktq_ar::deadline();
                expired = wall_clock64() - t0 > R4D_ARCHK_DEADLINE;
            }
            s_ckok = ok ? 1u : 0u;
        }
        __syncthreads();
        if (s_ckok) return;
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
    }
}

/* Fast P2P word handshake (LDS-only barriers, relaxed flag poll, register-held peer word). */
template <typename P, typename PRE, typename F>
__device__ __forceinline__ void r4d_ar_word_handshake_prefetch(
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int nbw,
    unsigned int slot, unsigned int b, unsigned int seq,
    const P& push, const PRE& prefetch, const F& rehash) {
    __shared__ unsigned int s_wput[32];
    __shared__ unsigned int s_wchk[32];
    __shared__ unsigned int s_wok;
    const unsigned int tid = threadIdx.x, nt = blockDim.x, nw = (nt + 31u) / 32u;

    unsigned int hck = 0u;
    push(hck);
    hck = r4d_archk_wave_sum(hck);
    if ((tid & 31u) == 0u) s_wput[tid >> 5] = hck;
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
    r4d_lds_barrier();
    if (tid == 0) {
        unsigned int t = 0u;
        for (unsigned int w = 0; w < nw; ++w) t += s_wput[w];
        unsigned int* const cw = r4d_archk_word(peer_flags, nbw, slot, b);
        __hip_atomic_store(cw, t + seq * R4D_ARCHK_SALT, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&peer_flags[b], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    /* Overlap local HBM reads (for example residual x) with the PCIe round-trip. */
    prefetch();
    if (tid == 0) {
        unsigned long long z = 0, t0 = 0ull;
        while (ktq_ar::waiting(__hip_atomic_load(&my_flags[b], __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_SYSTEM), seq,
                               my_flags + 3u * nbw + 1u)) {
            if (++z > R4D_AR_SPIN_MAX || r4d_ar_spin_late(z, t0)) ktq_ar::deadline();
        }
    }
    r4d_lds_barrier();
    const unsigned long long t0 = tid == 0 ? wall_clock64() : 0ull;
    for (;;) {
        const unsigned int want = tid == 0
            ? __hip_atomic_load(r4d_archk_word(my_flags, nbw, slot, b),
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
            : 0u;
        unsigned int h = 0u;
        rehash(h);
        h = r4d_archk_wave_sum(h);
        if ((tid & 31u) == 0u) s_wchk[tid >> 5] = h;
        r4d_lds_barrier();
        if (tid == 0) {
            unsigned int t = 0u;
            for (unsigned int w = 0; w < nw; ++w) t += s_wchk[w];
            const bool ok = t + seq * R4D_ARCHK_SALT == want ||
                            ktq_ar::aborted(my_flags + 3u * nbw + 1u);
            if (!ok && wall_clock64() - t0 > R4D_ARCHK_DEADLINE) ktq_ar::deadline();
            s_wok = ok ? 1u : 0u;
        }
        r4d_lds_barrier();
        if (s_wok) return;
        r4d_lds_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        __builtin_amdgcn_s_sleep(2);
    }
}

template <typename P, typename F>
__device__ __forceinline__ void r4d_ar_word_handshake(unsigned int* peer_flags,
                                                      unsigned int* my_flags, unsigned int nbw,
                                                      unsigned int slot, unsigned int b,
                                                      unsigned int seq, const P& push,
                                                      const F& rehash) {
    r4d_ar_word_handshake_prefetch(peer_flags, my_flags, nbw, slot, b, seq,
                                   push, []() {}, rehash);
}

template <typename V>
__device__ __forceinline__ V r4d_archk_keep(const V* p, int64_t md) {
    const V v = *p;
    if (md) *reinterpret_cast<V*>(reinterpret_cast<uintptr_t>(p) + md) = v;
    return v;
}

template <typename V>
__device__ __forceinline__ const V* r4d_archk_moved(const V* p, int64_t md) {
    return reinterpret_cast<const V*>(reinterpret_cast<uintptr_t>(p) + md);
}

__device__ __forceinline__ int64_t r4d_archk_md(int64_t stage, const void* my_scratch) {
    return stage ? stage - (int64_t)reinterpret_cast<uintptr_t>(my_scratch) : 0;
}
