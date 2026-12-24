// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Modified for Brilliance on Windows (LLP64: `long` is int64_t).
/* r4d_ar_wres_write.hip: Chained TP2 exact-wire BF16 collective fusions for NemoChonk (gfx1201).
 *
 *   - ar_wres_write: adds optional partial `u2` locally in BF16, reduces across 2 ranks
 *     (P2P word-handshake or host-mailbox), and updates all streams of `s` in place:
 *       uv = reduce(u2 ? rnd(u + u2) : u)
 *       s[k] = rne(rnd(s[k] * gamma_k) + uv * beta_k)
 *   - ar_wres_write_read[_read2]_norm_had_quant_i8g and ar_wres_write_readout_rmsnorm:
 *     add optional `u2` either before AR (`reduce_u2=1`) or after AR (`reduce_u2=0`), update `s`,
 *     and emit the next block's 1- or 2-port activations or final readout from registers.
 *   - ar_moe_gather_rmsnorm_had_quant_i8g and MTP AR junction kernels:
 *     fuse TP2 all-reduce with latent MoE gather or MTP norm/quant steps.
 *
 * The P2P kernels preload `s` and `u2` into registers before the handshake to hide HBM latency.
 */

#include <hip/hip_runtime.h>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "r4d_ar_seq.h"
#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"
#include "../../common/r4d/r4d_ppc_section.h"  /* Brilliance: the meeting under one process per card */

namespace {

constexpr int  kMaxStreams   = 8;
constexpr int  kArMaxBlocks  = 64;     /* covers M <= 128 on P2P reg path (2 rows/block) */
constexpr int  kArFlagBlocks = 256;    /* block capacity of the flag and counter arrays (WHT6 prefill grids) */
constexpr int64_t kWakeBytes    = 64;
constexpr uint32_t kRegThreads = 768;  /* 2 rows x 384 words (n = 3072) */
constexpr uint32_t kLoopThreads = 256;

inline int64_t align16(int64_t v) { return (v + 15L) & ~15L; }
inline int64_t seq_words(int64_t nbw) { return 2L * nbw + 32L; }

#define NEMO_HIPOK(e) do { hipError_t _e = (e); if (_e != hipSuccess) \
    throw std::runtime_error(std::string("hip: ") + hipGetErrorString(_e)); } while (0)

int64_t nemo_ipc_alloc(int64_t size, int finegrained) {
    void* p = nullptr;
    if (finegrained) NEMO_HIPOK(hipExtMallocWithFlags(&p, size, hipDeviceMallocFinegrained));
    else             NEMO_HIPOK(hipMalloc(&p, size));
    NEMO_HIPOK(hipMemset(p, 0, size));
    NEMO_HIPOK(hipStreamSynchronize(nullptr));
    return (int64_t)(uintptr_t)p;
}
void nemo_ipc_free(int64_t p) { if (p) (void)hipFree((void*)(uintptr_t)p); }

int64_t nemo_host_alloc(int64_t size) {
    void* p = nullptr;
    NEMO_HIPOK(hipHostMalloc(&p, size, hipHostMallocCoherent | hipHostMallocMapped |
                                       hipHostMallocPortable));
    std::memset(p, 0, (size_t)size);
    void* d = nullptr;
    const hipError_t e = hipHostGetDevicePointer(&d, p, 0);
    if (e != hipSuccess || d != p) {
        (void)hipHostFree(p);
        throw std::runtime_error("host mailbox: device pointer mismatch");
    }
    return (int64_t)(uintptr_t)p;
}
void nemo_host_free(int64_t p) { if (p) (void)hipHostFree((void*)(uintptr_t)p); }

void nemo_enable_peer(int peer) {
    const hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
    if (e == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); return; }
    if (e != hipSuccess)
        throw std::runtime_error(std::string("enable_peer: ") + hipGetErrorString(e));
}

struct NemoArInst {
    long long group       = 0;
    int       rank        = 0;
    int       world       = 2;
    int       host        = 0;
    int64_t      max_numel   = 0;
    int64_t      slot_bytes  = 0;
    int64_t      slot16      = 0;
    int       max_blocks  = kArMaxBlocks;
    int       flag_blocks = kArFlagBlocks;
    int64_t      my_scratch  = 0;
    int64_t      my_flags    = 0;
    int64_t      my_seq      = 0;
    int64_t      my_stage    = 0;
#if defined(KTQ_PPC_SECTIONS)
    ktq_ppc::Meeting* sec    = nullptr;   /* owns my_scratch and my_flags when set */
#endif
    int64_t      peer_scratch = 0;
    int64_t      peer_flags  = 0;
    int64_t      wht6_loc    = 0;
    std::mutex wht6_mu;
};

struct Rendezvous {
    std::mutex              m;
    std::condition_variable cv;
    int  arrived    = 0;
    int  epoch      = 0;
    int64_t scratch[2] = { 0, 0 };
    int64_t flags[2]   = { 0, 0 };
    int  dev[2]     = { 0, 0 };
};

struct RvKey {
    long long group     = 0;
    int       world     = 2;
    long long max_numel = 0;
    int       host      = 0;
    bool operator<(const RvKey& o) const {
        if (group != o.group) return group < o.group;
        if (world != o.world) return world < o.world;
        if (max_numel != o.max_numel) return max_numel < o.max_numel;
        return host < o.host;
    }
};

std::mutex                                    g_rv_mu;
std::map<RvKey, std::unique_ptr<Rendezvous>>  g_rvs;

Rendezvous& rv_for(const RvKey& key) {
    std::lock_guard<std::mutex> lk(g_rv_mu);
    auto& r = g_rvs[key];
    if (!r) r.reset(new Rendezvous());
    return *r;
}

int rv_barrier(Rendezvous& rv) {
    std::unique_lock<std::mutex> lk(rv.m);
    const int e = rv.epoch;
    if (++rv.arrived == 2) {
        rv.arrived = 0;
        rv.epoch++;
        rv.cv.notify_all();
        return RAD_OK;
    }
    const bool ok = rv.cv.wait_for(lk, std::chrono::seconds(60),
                                   [&] { return rv.epoch != e; });
    if (!ok) --rv.arrived;
    return ok ? RAD_OK : RAD_E_STATE;
}

void free_inst(NemoArInst* in) {
    if (!in) return;
#if defined(KTQ_PPC_SECTIONS)
    if (in->sec) {
        ktq_ppc::leave(in->sec);
        in->sec = nullptr;
        in->my_scratch = in->my_flags = 0;
    }
#endif
    if (in->host) {
        nemo_host_free(in->my_scratch);
        nemo_host_free(in->my_flags);
    } else {
        nemo_ipc_free(in->my_scratch);
        nemo_ipc_free(in->my_flags);
    }
    nemo_ipc_free(in->my_seq);
    nemo_ipc_free(in->my_stage);
    nemo_ipc_free(in->wht6_loc);
    in->my_scratch = in->my_flags = in->my_seq = in->my_stage = in->wht6_loc = 0;
}

int build_inst(NemoArInst* in, long long group, int rank, long long max_numel, int host) {
    if (rank < 0 || rank >= 2 || max_numel <= 0) return RAD_E_INVAL;
    in->group      = group;
    in->rank       = rank;
    in->world      = 2;
    in->host       = host;
    in->max_numel  = (int64_t)max_numel;
    in->slot_bytes = align16((int64_t)max_numel * 2L);
    in->slot16     = in->slot_bytes / 16L;
    in->max_blocks = kArMaxBlocks;

#if defined(KTQ_PPC_SECTIONS)
    /* Brilliance: one process per card. The peers are other processes, so the ranks meet in a named
     * section (r4d_ppc_section.h) in place of the table of pointers below. */
    if (ktq_ppc::on()) {
        if (!host) {
            std::fprintf(stderr, "[libr4d_nemochonk] process-per-card: a two-rank collective over peer access cannot hold "
                         "between processes; set p2p: off or auto\n");
            return RAD_E_UNSUPPORTED;
        }
        const int64_t fl = (int64_t)(3 * in->flag_blocks) * 4L + kWakeBytes;
        try {
            in->my_stage = nemo_ipc_alloc(2L * in->slot_bytes, 0);
            in->my_seq   = nemo_ipc_alloc(seq_words(in->flag_blocks) * 4L, 0);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[libr4d_nemochonk] ar_wres_write init failed: %s\n", e.what());
            return RAD_E_DEVICE;
        }
        const int jrc = ktq_ppc::join(&in->sec, "libr4d_nemochonk", "wres", group, in->world, rank, max_numel,
                                      2L * in->slot_bytes, fl, in->flag_blocks, ktq_ppc::hip_registrar());
        if (jrc != RAD_OK) return jrc;
        in->my_scratch   = in->sec->scratch(rank);
        in->my_flags     = in->sec->flags(rank);
        in->peer_scratch = in->sec->scratch(1 - rank);
        in->peer_flags   = in->sec->flags(1 - rank);
        return RAD_OK;
    }
#endif

    int dev = 0;
    try {
        if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
        const int64_t flag_bytes = (int64_t)(3 * in->flag_blocks) * 4L + kWakeBytes;
        if (host) {
            in->my_scratch = nemo_host_alloc(2L * in->slot_bytes);
            in->my_flags   = nemo_host_alloc(flag_bytes);
            in->my_stage   = nemo_ipc_alloc(2L * in->slot_bytes, 0);
        } else {
            in->my_scratch = nemo_ipc_alloc(2L * in->slot_bytes, 1);
            in->my_flags   = nemo_ipc_alloc(flag_bytes, 1);
        }
        in->my_seq = nemo_ipc_alloc(seq_words(in->flag_blocks) * 4L, 0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[libr4d_nemochonk] ar_wres_write init failed: %s\n", e.what());
        return RAD_E_DEVICE;
    }

    Rendezvous& rv = rv_for(RvKey{ group, in->world, max_numel, host });
    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.scratch[rank] = in->my_scratch;
        rv.flags[rank]   = in->my_flags;
        rv.dev[rank]     = dev;
    }
    auto clear_rv = [&]() {
        std::lock_guard<std::mutex> lk(rv.m);
        if (rv.scratch[rank] == in->my_scratch) rv.scratch[rank] = 0;
        if (rv.flags[rank] == in->my_flags)     rv.flags[rank] = 0;
    };
    int rc = rv_barrier(rv);
    if (rc != RAD_OK) { clear_rv(); return rc; }

    const int peer = 1 - rank;
    if (!rv.scratch[peer] || !rv.flags[peer]) { clear_rv(); return RAD_E_STATE; }
    in->peer_scratch = rv.scratch[peer];
    in->peer_flags   = rv.flags[peer];
    if (!host && rv.dev[peer] != dev) {
        try { nemo_enable_peer(rv.dev[peer]); }
        catch (const std::exception& e) {
            std::fprintf(stderr, "[libr4d_nemochonk] enable_peer failed: %s\n", e.what());
            clear_rv();
            return RAD_E_DEVICE;
        }
    }
    rc = rv_barrier(rv);
    if (rc != RAD_OK) clear_rv();
    return rc;
}

struct CacheKey {
    long long group;
    int       rank;
    long long numel;
    int       host;
    bool operator==(const CacheKey& o) const {
        return group == o.group && rank == o.rank && numel == o.numel && host == o.host;
    }
};
struct CacheSlot {
    CacheKey    key;
    NemoArInst* in = nullptr;
    int         refs = 0;
};
std::mutex             g_cache_mu;
std::vector<CacheSlot> g_cache;

int acquire_inst(const CacheKey& k, NemoArInst** out) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache) {
            if (s.key == k && s.in) { ++s.refs; *out = s.in; return RAD_OK; }
        }
    }
    NemoArInst* in = new (std::nothrow) NemoArInst();
    if (!in) return RAD_E_NOMEM;
    const int rc = build_inst(in, k.group, k.rank, k.numel, k.host);
    if (rc != RAD_OK) { free_inst(in); delete in; return rc; }
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        g_cache.push_back(CacheSlot{ k, in, 1 });
    }
    *out = in;
    return RAD_OK;
}

void release_inst(NemoArInst* in) {
    if (!in) return;
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (size_t i = 0; i < g_cache.size(); ++i) {
            if (g_cache[i].in != in) continue;
            if (--g_cache[i].refs > 0) return;
            g_cache.erase(g_cache.begin() + (int64_t)i);
            break;
        }
    }
    free_inst(in);
    delete in;
}

long long pgeti_hi(const RadParam* p, int n_p, const char* k, long long dflt) {
    if (!p || !k) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (std::strcmp(p[i].key, k) != 0) continue;
        if (p[i].kind == RAD_P_INT)   return p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return p[i].ihi;
    }
    return dflt;
}

/* ---------------------------------------------------------------------- device arithmetic */

__device__ __forceinline__ uint16_t rne_bf16(float f) {
    return (uint16_t)(bf16_hi_rne_nan(f) >> 16);
}
__device__ __forceinline__ float bf_f32(uint16_t h) {
    return bf16_to_f32(h);
}
__device__ __forceinline__ float rnd_bf16(float f) {
    return bf_f32(rne_bf16(f));
}
#ifndef RAD_LINK_ENDED
#define RAD_LINK_ENDED 1
#endif

static int64_t nemo_link_gate(const RadArgs* a) {
    long long g = 0;
    return rad_args_geti(a, "link_gate", &g) ? (int64_t)g : 0L;
}

uint32_t nemo_overlap_blocks() {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("RADIANCE_NEMO_AR_OVERLAP_BLOCKS");
        if (!s || !*s) return 8u;
        const int64_t x = std::strtol(s, nullptr, 10);
        if (x < 1L) return 1u;
        if (x > 32L) return 32u;
        return (uint32_t)x;
    }();
    return v;
}

bool nemo_chain_unbounded() {
    static const bool on = []() {
        const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

__device__ __forceinline__ long long nemo_ar_link_word(const long long* gate, unsigned int tid) {
    return gate && tid == 0
        ? __hip_atomic_load(gate, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)
        : 0LL;
}

__device__ __forceinline__ void nemo_ar_link_landed(long long* gate, long long word,
                                                    unsigned int* ctr, unsigned int nb,
                                                    unsigned int tid) {
    if (!gate || tid != 0) return;
    const unsigned int prev = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_AGENT);
    if (prev + 1u != nb) return;
    __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (word & 1LL)
        __hip_atomic_fetch_add(gate, -1LL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ float sigm_f32(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f) && __has_builtin(__builtin_amdgcn_rcpf)
    return __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-x * 1.4426950408889634074f));
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}
__device__ __forceinline__ float coef_f32(const void* p, int is_bf16, int64_t st, int k) {
    return is_bf16 ? bf_f32(((const uint16_t*)p)[(int64_t)k * st])
                   : ((const float*)p)[(int64_t)k * st];
}

__device__ __forceinline__ int4 fold2_bf16(const int4 a, const int4 b) {
    const uint32_t wa[4] = { (uint32_t)a.x, (uint32_t)a.y, (uint32_t)a.z, (uint32_t)a.w };
    const uint32_t wb[4] = { (uint32_t)b.x, (uint32_t)b.y, (uint32_t)b.z, (uint32_t)b.w };
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        o[k] = bf16_pack_hi(bf16_hi_rne_nan(bf16w_lo(wa[k]) + bf16w_lo(wb[k])),
                            bf16_hi_rne_nan(bf16w_hi(wa[k]) + bf16w_hi(wb[k])));
    }
    return make_int4((int)o[0], (int)o[1], (int)o[2], (int)o[3]);
}

__device__ __forceinline__ void apply_wres_word8(
    const int4 u_sum, bool has_u2, const uint4 u2_pre,
    uint16_t* srow, uint32_t col, uint32_t n, int ns,
    const uint4 (&s_pre)[4], const float (&gamma)[kMaxStreams], const float (&beta)[kMaxStreams])
{
    const uint32_t wa[4] = { (uint32_t)u_sum.x, (uint32_t)u_sum.y,
                             (uint32_t)u_sum.z, (uint32_t)u_sum.w };
    float uv[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uv[2 * q]     = bf_f32((uint16_t)wa[q]);
        uv[2 * q + 1] = bf_f32((uint16_t)(wa[q] >> 16));
    }
    if (has_u2) {
        const uint32_t wb[4] = { u2_pre.x, u2_pre.y, u2_pre.z, u2_pre.w };
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uv[2 * q]     = rnd_bf16(uv[2 * q]     + bf_f32((uint16_t)wb[q]));
            uv[2 * q + 1] = rnd_bf16(uv[2 * q + 1] + bf_f32((uint16_t)(wb[q] >> 16)));
        }
    }
    for (int k = 0; k < ns; ++k) {
        const uint4 in = (k < 4) ? s_pre[k] : *(const uint4*)(srow + (int64_t)k * n + col);
        const uint32_t w[4] = { in.x, in.y, in.z, in.w };
        const float g = gamma[k], b = beta[k];
        uint32_t o[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float k0 = rnd_bf16(bf_f32((uint16_t)w[q]) * g);
            const float k1 = rnd_bf16(bf_f32((uint16_t)(w[q] >> 16)) * g);
            o[q] = (uint32_t)rne_bf16(k0 + uv[2 * q] * b)
                 | ((uint32_t)rne_bf16(k1 + uv[2 * q + 1] * b) << 16);
        }
        *(uint4*)(srow + (int64_t)k * n + col) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

/* Register-preloaded 2-rank P2P AR and wres_write (n = 3072, wpr = 384, rpb = 2 rows/block).
 * Each thread owns one 16B word and preloads u, u2, and s before the P2P handshake. */
template <class CH>
__global__ __launch_bounds__(kRegThreads)
void ar_wres_write_2rank_reg_kernel(
    uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void* __restrict__ wl,
    const void* __restrict__ rl,
    uint16_t* __restrict__ S,
    uint32_t M, uint32_t n, int ns, uint32_t rpb,
    int64_t u2_ld, int64_t s_ld,
    int w_bf16, int64_t w_st, int r_bf16, int64_t r_st, float mf, int reduce_u2,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw)
{
    if constexpr (CH::on) r4d_chain_wait_vec();
    r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams];

    const uint32_t bk   = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wpr  = n >> 3;
    const uint32_t row0 = bk * rpb;

    if (tid < (uint32_t)ns) {
        s_beta[tid]  = rnd_bf16(2.0f * sigm_f32(coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * sigm_f32(-coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = rnd_bf16(1.0f - fg);
    }

    const uint32_t nrow    = (row0 < M) ? ((M - row0 < rpb) ? (M - row0) : rpb) : 0u;
    const uint32_t local_r = tid / wpr;
    const uint32_t q       = tid - local_r * wpr;
    const bool     live    = (local_r < nrow);
    const uint32_t row     = row0 + (live ? local_r : 0u);
    const uint32_t qq      = live ? q : 0u;
    const uint32_t k       = row * wpr + qq;

    int4* const u4 = reinterpret_cast<int4*>(u);
    uint16_t* const srow = S + (int64_t)row * s_ld;

    /* Preload u, optional u2, and up to 4 streams of S BEFORE PCIe handshake. */
    int4 v = live ? u4[k] : make_int4(0, 0, 0, 0);
    uint4 u2_pre = (live && u2) ? *(const uint4*)(u2 + (int64_t)row * u2_ld + 8u * qq)
                                : make_uint4(0u, 0u, 0u, 0u);
    if (live && u2 && reduce_u2)
        v = fold2_bf16(v, make_int4((int)u2_pre.x, (int)u2_pre.y, (int)u2_pre.z, (int)u2_pre.w));
    uint4 s_pre[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (live && s < ns) s_pre[s] = *(const uint4*)(srow + (int64_t)s * n + 8u * qq);
        else                s_pre[s] = make_uint4(0u, 0u, 0u, 0u);
    }

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms = my_base   + (size_t)s_slot * slot_stride16;

    int4 m = make_int4(0, 0, 0, 0);
    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, bk, sq,
        [&](unsigned int& hh) {
            if (live) { ps[k] = v; hh = r4d_archk_u4(v, 4u * k); }
        },
        [&](unsigned int& hh) {
            if (live) { m = ms[k]; hh += r4d_archk_u4(m, 4u * k); }
        });

    if (live) {
        float beta[kMaxStreams], gamma[kMaxStreams];
#pragma unroll
        for (int s = 0; s < kMaxStreams; ++s) {
            beta[s]  = (s < ns) ? s_beta[s]  : 0.0f;
            gamma[s] = (s < ns) ? s_gamma[s] : 0.0f;
        }
        const int4 u_sum = fold2_bf16(v, m);
        apply_wres_word8(u_sum, u2 != nullptr && !reduce_u2, u2_pre, srow, 8u * qq, n, ns, s_pre,
                         gamma, beta);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* General 2-rank AR + wres_write fallback (host mailbox or arbitrary M / n). */
template <class CH>
__global__ __launch_bounds__(kLoopThreads)
void ar_wres_write_2rank_loop_kernel(
    uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void* __restrict__ wl,
    const void* __restrict__ rl,
    uint16_t* __restrict__ S,
    uint32_t M, uint32_t n, int ns,
    int64_t u2_ld, int64_t s_ld,
    int w_bf16, int64_t w_st, int r_bf16, int64_t r_st, float mf, int reduce_u2,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage)
{
    if constexpr (CH::on) r4d_chain_wait();
    if (!stage) r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams];

    const uint32_t bk  = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wpr = n >> 3;
    const uint32_t total_words = M * wpr;

    if (tid < (uint32_t)ns) {
        s_beta[tid]  = rnd_bf16(2.0f * sigm_f32(coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * sigm_f32(-coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = rnd_bf16(1.0f - fg);
    }

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4*       ms = my_base   + (size_t)s_slot * slot_stride16;
    const int64_t        md = r4d_archk_md(stage, my_base);

    const uint32_t k0 = (uint32_t)(((uint64_t)bk * total_words) / gridDim.x);
    const uint32_t k1 = (uint32_t)(((uint64_t)(bk + 1u) * total_words) / gridDim.x);
    int4* const u4 = reinterpret_cast<int4*>(u);

    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, bk, sq,
        [&](unsigned int& hh) {
            for (uint32_t k = k0 + tid; k < k1; k += kLoopThreads) {
                int4 v = u4[k];
                if (u2 && reduce_u2) {
                    const uint32_t row = k / wpr;
                    const uint32_t qq  = k - row * wpr;
                    const uint4 u2p = *(const uint4*)(u2 + (int64_t)row * u2_ld + 8u * qq);
                    v = fold2_bf16(v, make_int4((int)u2p.x, (int)u2p.y, (int)u2p.z, (int)u2p.w));
                }
                ps[k] = v;
                hh += r4d_archk_u4(v, 4u * k);
            }
        },
        [&](unsigned int& hh) {
            if (md) {
                int4* const dst = reinterpret_cast<int4*>(stage + (size_t)s_slot * slot_stride16 * 16);
                for (uint32_t k = k0 + tid; k < k1; k += kLoopThreads) {
                    const int4 m = ms[k];
                    dst[k] = m;
                    hh += r4d_archk_u4(m, 4u * k);
                }
            } else {
                for (uint32_t k = k0 + tid; k < k1; k += kLoopThreads)
                    hh += r4d_archk_u4(ms[k], 4u * k);
            }
        });

    const int4* const msrc = md ? reinterpret_cast<const int4*>(stage + (size_t)s_slot * slot_stride16 * 16) : ms;
    float beta[kMaxStreams], gamma[kMaxStreams];
#pragma unroll
    for (int s = 0; s < kMaxStreams; ++s) {
        beta[s]  = (s < ns) ? s_beta[s]  : 0.0f;
        gamma[s] = (s < ns) ? s_gamma[s] : 0.0f;
    }
    for (uint32_t k = k0 + tid; k < k1; k += kLoopThreads) {
        const uint32_t row = k / wpr;
        const uint32_t qq  = k - row * wpr;
        uint16_t* const srow = S + (int64_t)row * s_ld;
        const uint4 u2_pre = u2 ? *(const uint4*)(u2 + (int64_t)row * u2_ld + 8u * qq)
                                : make_uint4(0u, 0u, 0u, 0u);
        int4 v = u4[k];
        if (u2 && reduce_u2)
            v = fold2_bf16(v, make_int4((int)u2_pre.x, (int)u2_pre.y, (int)u2_pre.z, (int)u2_pre.w));
        const int4 u_sum = fold2_bf16(v, msrc[k]);
        uint4 s_pre[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s < ns) s_pre[s] = *(const uint4*)(srow + (int64_t)s * n + 8u * qq);
            else        s_pre[s] = make_uint4(0u, 0u, 0u, 0u);
        }
        apply_wres_word8(u_sum, u2 != nullptr && !reduce_u2, u2_pre, srow, 8u * qq, n, ns, s_pre,
                         gamma, beta);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================================== fused AR + write + read(2) */

constexpr uint32_t kJuncThreads = 384; /* 12 wave32s = 3072 / 8 elements/thread -> 1 row/block */
constexpr int      kJuncWaves   = 12;

__device__ __forceinline__ float j_wave_sum_f(float v) {
    v = r4d_dpp_xor_add<0x161>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x168>(v);
    v += swap16(v);
    return v;
}
__device__ __forceinline__ float j_halfwave_max_f(float v) {
    return r4d_xor_max<16>(v);
}
__device__ __forceinline__ float j_wave_max_f(float v) {
    return r4d_wave_max(v);
}
/* Exact 128-wide Walsh-Hadamard transform over 16 sub-lanes x 8 consecutive elements/lane.
 * Same stage order (bit 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6) as fwht128_4 -> bit-identical FP32. */
__device__ __forceinline__ void j_fwht128_8(float (&v)[8], int lane) {
    /* Bit 0 (stride 1). */
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    /* Bit 1 (stride 2). */
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    /* Bit 2 (stride 4). */
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    /* Bits 3..6 (strides 8, 16, 32, 64 -> sub-lane XOR masks 1, 2, 4, 8 stay inside half-wave). */
    r4d_fwht_xstage<8, 1>(v, lane);
    r4d_fwht_xstage<8, 2>(v, lane);
    r4d_fwht_xstage<8, 4>(v, lane);
    r4d_fwht_xstage<8, 8>(v, lane);
}

template <int SUB>
__device__ __forceinline__ void j_emit_port_g(
    const float (&rd)[8], float rs, float4 g0, float4 g1,
    int8_t* __restrict__ q8, float* __restrict__ s8, uint16_t* __restrict__ xo,
    uint32_t row, uint32_t tid, int wave, int lane,
    uint32_t col_off, uint32_t grp_off, int64_t q_ld, int64_t sc_ld, int64_t x_ld)
{
    const uint32_t c0 = tid * 8u;
    const float gw[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };

    float v[8];
    uint16_t ob[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t hb = rne_bf16((rd[j] * rs) * gw[j]);
        ob[j] = hb;
        v[j]  = bf_f32(hb);
    }
    if (xo) {
        const uint4 ou = make_uint4(
            (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
            (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
            (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
            (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
        *(uint4*)(xo + (int64_t)row * x_ld + c0) = ou;
    }

    j_fwht128_8(v, lane);
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[j]));
    if constexpr (SUB == 2) {
        mx = j_wave_max_f(mx);
    } else {
        mx = j_halfwave_max_f(mx);
    }
    const float sc  = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
    const float inv = 1.0f / sc;
    if constexpr (SUB == 2) {
        if (lane == 0) s8[(int64_t)row * sc_ld + grp_off + wave] = sc;
    } else {
        if ((lane & 15) == 0) s8[(int64_t)row * sc_ld + grp_off + wave * 2 + (lane >> 4)] = sc;
    }
    const uint32_t pk0 = q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
    const uint32_t pk1 = q8_pack4<true>(v[4], v[5], v[6], v[7], inv);
    *(uint2*)(q8 + (int64_t)row * q_ld + col_off + c0) = make_uint2(pk0, pk1);
}

/* Fused TP2 exact-wire AR + optional u2 add + wres_write + 1- or 2-port read/RMSNorm/FWHT128/i8g.
 * 1 block = 1 row (384 threads = 12 wave32s, 8 elems/thread, n = 3072). Eliminates 68 kernel
 * launches and 68 HBM write+read round-trips of 3-stream S per decode/verify step. */
template <int PORTS, int SUB, int FIXED_NS, class CH>
__global__ __launch_bounds__(kJuncThreads)
void ar_wres_write_read_i8g_kernel(
    uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void* __restrict__ wl,
    const void* __restrict__ rl,
    uint16_t* __restrict__ S,
    const void* __restrict__ r1_l, const float* __restrict__ w1_g,
    const void* __restrict__ r2_l, const float* __restrict__ w2_g,
    int8_t* __restrict__ q8_1, float* __restrict__ s8_1, uint16_t* __restrict__ x_1,
    int8_t* __restrict__ q8_2, float* __restrict__ s8_2, uint16_t* __restrict__ x_2,
    int ns, int64_t u2_ld, int64_t s_ld,
    int64_t q1_ld, int64_t sc1_ld, int64_t x1_ld,
    int64_t q2_ld, int64_t sc2_ld, int64_t x2_ld,
    int w_bf16, int64_t w_st, int r_bf16, int64_t r_st, float mf,
    int r1_bf16, int64_t r1_st, int r2_bf16, int64_t r2_st, float eps, int reduce_u2,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage,
    long long* link_gate, unsigned int* gate_ctr)
{
    if constexpr (CH::on) r4d_chain_wait_vec();
    if (!stage) r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams];
    __shared__ float s_f1[kMaxStreams], s_f2[kMaxStreams];
    __shared__ float s_ss1[kJuncWaves];
    __shared__ float s_ss2[kJuncWaves];

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    constexpr uint32_t kN = 3072u;
    constexpr uint32_t kWpr = kN >> 3; /* 384 */
    const long long gword = nemo_ar_link_word(link_gate, tid);

    if (tid < (uint32_t)ns) {
        s_beta[tid]  = rnd_bf16(2.0f * sigm_f32(coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * sigm_f32(-coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = rnd_bf16(1.0f - fg);
        s_f1[tid]    = rnd_bf16(sigm_f32(coef_f32(r1_l, r1_bf16, r1_st, (int)tid)));
        if constexpr (PORTS == 2)
            s_f2[tid] = rnd_bf16(sigm_f32(coef_f32(r2_l, r2_bf16, r2_st, (int)tid)));
    }

    const uint32_t k = row * kWpr + tid;
    int4* const u4 = reinterpret_cast<int4*>(u);
    uint16_t* const srow = S + (int64_t)row * s_ld;

    /* Preload u, optional u2, S[0..ns-1], and norm gain(s) BEFORE PCIe P2P handshake. */
    int4 v = u4[k];
    const uint4 u2_pre = u2 ? *(const uint4*)(u2 + (int64_t)row * u2_ld + 8u * tid)
                            : make_uint4(0u, 0u, 0u, 0u);
    if (u2 && reduce_u2)
        v = fold2_bf16(v, make_int4((int)u2_pre.x, (int)u2_pre.y, (int)u2_pre.z, (int)u2_pre.w));
    const float4 g1_0 = *(const float4*)(w1_g + 8u * tid);
    const float4 g1_1 = *(const float4*)(w1_g + 8u * tid + 4u);
    float4 g2_0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 g2_1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (PORTS == 2) {
        g2_0 = *(const float4*)(w2_g + 8u * tid);
        g2_1 = *(const float4*)(w2_g + 8u * tid + 4u);
    }
    constexpr int kPreN = FIXED_NS > 0 ? FIXED_NS : 4;
    uint4 s_pre[kPreN];
#pragma unroll
    for (int s = 0; s < kPreN; ++s) {
        if (FIXED_NS > 0 || s < ns) s_pre[s] = *(const uint4*)(srow + (int64_t)s * kN + 8u * tid);
        else                        s_pre[s] = make_uint4(0u, 0u, 0u, 0u);
    }

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms = my_base   + (size_t)s_slot * slot_stride16;

    int4 m = make_int4(0, 0, 0, 0);
    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, row, sq,
        [&](unsigned int& hh) { ps[k] = v; hh = r4d_archk_u4(v, 4u * k); },
        [&](unsigned int& hh) {
            m = ms[k];
            hh += r4d_archk_u4(m, 4u * k);
        });
    nemo_ar_link_landed(link_gate, gword, gate_ctr, gridDim.x, tid);

    /* Fold AR sum + optional u2, write updated S, and accumulate read port(s) in registers. */
    const int4 u_sum = fold2_bf16(v, m);
    const uint32_t wa[4] = { (uint32_t)u_sum.x, (uint32_t)u_sum.y,
                             (uint32_t)u_sum.z, (uint32_t)u_sum.w };
    float uv[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uv[2 * q]     = bf_f32((uint16_t)wa[q]);
        uv[2 * q + 1] = bf_f32((uint16_t)(wa[q] >> 16));
    }
    if (u2 && !reduce_u2) {
        const uint32_t wb[4] = { u2_pre.x, u2_pre.y, u2_pre.z, u2_pre.w };
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uv[2 * q]     = rnd_bf16(uv[2 * q]     + bf_f32((uint16_t)wb[q]));
            uv[2 * q + 1] = rnd_bf16(uv[2 * q + 1] + bf_f32((uint16_t)(wb[q] >> 16)));
        }
    }

    float a1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float a2[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const int n_loop = FIXED_NS > 0 ? FIXED_NS : ns;
#pragma unroll
    for (int s = 0; s < (FIXED_NS > 0 ? FIXED_NS : 1); ++s) {
        if constexpr (FIXED_NS > 0) {
            const uint4 in = s_pre[s];
            const uint32_t sw[4] = { in.x, in.y, in.z, in.w };
            const float gm = s_gamma[s], bt = s_beta[s];
            const float f1 = s_f1[s];
            const float f2 = (PORTS == 2) ? s_f2[s] : 0.0f;
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float k0 = rnd_bf16(bf_f32((uint16_t)sw[q]) * gm);
                const float k1 = rnd_bf16(bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                const uint16_t h0 = rne_bf16(k0 + uv[2 * q] * bt);
                const uint16_t h1 = rne_bf16(k1 + uv[2 * q + 1] * bt);
                o[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                const float sv0 = bf_f32(h0);
                const float sv1 = bf_f32(h1);
                a1[2 * q]     += f1 * sv0;
                a1[2 * q + 1] += f1 * sv1;
                if constexpr (PORTS == 2) {
                    a2[2 * q]     += f2 * sv0;
                    a2[2 * q + 1] += f2 * sv1;
                }
            }
            *(uint4*)(srow + (int64_t)s * kN + 8u * tid) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
    if constexpr (FIXED_NS == 0) {
        for (int s = 0; s < n_loop; ++s) {
            const uint4 in = (s < 4) ? s_pre[s] : *(const uint4*)(srow + (int64_t)s * kN + 8u * tid);
            const uint32_t sw[4] = { in.x, in.y, in.z, in.w };
            const float gm = s_gamma[s], bt = s_beta[s];
            const float f1 = s_f1[s];
            const float f2 = (PORTS == 2) ? s_f2[s] : 0.0f;
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float k0 = rnd_bf16(bf_f32((uint16_t)sw[q]) * gm);
                const float k1 = rnd_bf16(bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                const uint16_t h0 = rne_bf16(k0 + uv[2 * q] * bt);
                const uint16_t h1 = rne_bf16(k1 + uv[2 * q + 1] * bt);
                o[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                const float sv0 = bf_f32(h0);
                const float sv1 = bf_f32(h1);
                a1[2 * q]     += f1 * sv0;
                a1[2 * q + 1] += f1 * sv1;
                if constexpr (PORTS == 2) {
                    a2[2 * q]     += f2 * sv0;
                    a2[2 * q + 1] += f2 * sv1;
                }
            }
            *(uint4*)(srow + (int64_t)s * kN + 8u * tid) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }

    float rd1[8], rd2[8];
    float ss1 = 0.0f, ss2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v1 = rnd_bf16(a1[j]);
        rd1[j] = v1;
        ss1 = fmaf(v1, v1, ss1);
        if constexpr (PORTS == 2) {
            const float v2 = rnd_bf16(a2[j]);
            rd2[j] = v2;
            ss2 = fmaf(v2, v2, ss2);
        }
    }

    ss1 = j_wave_sum_f(ss1);
    if constexpr (PORTS == 2) ss2 = j_wave_sum_f(ss2);
    if (lane == 0) {
        s_ss1[wave] = ss1;
        if constexpr (PORTS == 2) s_ss2[wave] = ss2;
    }
    lds_barrier();
    float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
    for (int w = 0; w < kJuncWaves; ++w) {
        t1 += s_ss1[w];
        if constexpr (PORTS == 2) t2 += s_ss2[w];
    }
    const float rs1 = rsqrtf(t1 * (1.0f / (float)kN) + eps);
    j_emit_port_g<SUB>(rd1, rs1, g1_0, g1_1, q8_1, s8_1, x_1, row, tid, wave, lane,
                       0u, 0u, q1_ld, sc1_ld, x1_ld);
    if constexpr (PORTS == 2) {
        const float rs2 = rsqrtf(t2 * (1.0f / (float)kN) + eps);
        j_emit_port_g<SUB>(rd2, rs2, g2_0, g2_1, q8_2, s8_2, x_2, row, tid, wave, lane,
                           0u, 0u, q2_ld, sc2_ld, x2_ld);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* Fused TP2 exact-wire AR + optional u2 add + wres_write + WideReadout + final RMSNorm (n=3072).
 * Eliminates final wres_read + rmsnorm launches and 3-stream S round-trip on block 39. */
template <int FIXED_NS, class CH>
__global__ __launch_bounds__(kJuncThreads)
void ar_wres_write_readout_rmsnorm_kernel(
    uint16_t* __restrict__ u,
    const uint16_t* __restrict__ u2,
    const void* __restrict__ wl,
    const void* __restrict__ rl,
    uint16_t* __restrict__ S,
    const void* __restrict__ ro_l,
    const float* __restrict__ wo_g,
    uint16_t* __restrict__ y,
    int ns, int64_t u2_ld, int64_t s_ld, int64_t y_ld,
    int w_bf16, int64_t w_st, int r_bf16, int64_t r_st, float mf,
    int ro_bf16, int64_t ro_st, float eps, int reduce_u2,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage,
    long long* link_gate, unsigned int* gate_ctr)
{
    if constexpr (CH::on) r4d_chain_wait_vec();
    if (!stage) r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_beta[kMaxStreams], s_gamma[kMaxStreams], s_fo[kMaxStreams];
    __shared__ float s_ss[kJuncWaves];

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    constexpr uint32_t kN   = 3072u;
    constexpr uint32_t kWpr = kN >> 3;
    const long long gword = nemo_ar_link_word(link_gate, tid);

    if (tid < (uint32_t)ns) {
        s_beta[tid]  = rnd_bf16(2.0f * sigm_f32(coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * sigm_f32(-coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = rnd_bf16(1.0f - fg);
        s_fo[tid]    = rnd_bf16(sigm_f32(coef_f32(ro_l, ro_bf16, ro_st, (int)tid)));
    }

    const uint32_t k = row * kWpr + tid;
    int4* const u4 = reinterpret_cast<int4*>(u);
    uint16_t* const srow = S + (int64_t)row * s_ld;

    int4 v = u4[k];
    const uint4 u2_pre = u2 ? *(const uint4*)(u2 + (int64_t)row * u2_ld + 8u * tid)
                            : make_uint4(0u, 0u, 0u, 0u);
    if (u2 && reduce_u2)
        v = fold2_bf16(v, make_int4((int)u2_pre.x, (int)u2_pre.y, (int)u2_pre.z, (int)u2_pre.w));
    const float4 g0 = *(const float4*)(wo_g + 8u * tid);
    const float4 g1 = *(const float4*)(wo_g + 8u * tid + 4u);
    constexpr int kPreN = FIXED_NS > 0 ? FIXED_NS : 4;
    uint4 s_pre[kPreN];
#pragma unroll
    for (int s = 0; s < kPreN; ++s) {
        if (FIXED_NS > 0 || s < ns) s_pre[s] = *(const uint4*)(srow + (int64_t)s * kN + 8u * tid);
        else                        s_pre[s] = make_uint4(0u, 0u, 0u, 0u);
    }

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms = my_base   + (size_t)s_slot * slot_stride16;

    int4 m = make_int4(0, 0, 0, 0);
    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, row, sq,
        [&](unsigned int& hh) { ps[k] = v; hh = r4d_archk_u4(v, 4u * k); },
        [&](unsigned int& hh) {
            m = ms[k];
            hh += r4d_archk_u4(m, 4u * k);
        });
    nemo_ar_link_landed(link_gate, gword, gate_ctr, gridDim.x, tid);

    const int4 u_sum = fold2_bf16(v, m);
    const uint32_t wa[4] = { (uint32_t)u_sum.x, (uint32_t)u_sum.y,
                             (uint32_t)u_sum.z, (uint32_t)u_sum.w };
    float uv[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        uv[2 * q]     = bf_f32((uint16_t)wa[q]);
        uv[2 * q + 1] = bf_f32((uint16_t)(wa[q] >> 16));
    }
    if (u2 && !reduce_u2) {
        const uint32_t wb[4] = { u2_pre.x, u2_pre.y, u2_pre.z, u2_pre.w };
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uv[2 * q]     = rnd_bf16(uv[2 * q]     + bf_f32((uint16_t)wb[q]));
            uv[2 * q + 1] = rnd_bf16(uv[2 * q + 1] + bf_f32((uint16_t)(wb[q] >> 16)));
        }
    }

    float a1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if constexpr (FIXED_NS > 0) {
#pragma unroll
        for (int s = 0; s < FIXED_NS; ++s) {
            const uint4 in = s_pre[s];
            const uint32_t sw[4] = { in.x, in.y, in.z, in.w };
            const float gm = s_gamma[s], bt = s_beta[s], fo = s_fo[s];
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float k0 = rnd_bf16(bf_f32((uint16_t)sw[q]) * gm);
                const float k1 = rnd_bf16(bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                const uint16_t h0 = rne_bf16(k0 + uv[2 * q] * bt);
                const uint16_t h1 = rne_bf16(k1 + uv[2 * q + 1] * bt);
                o[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                a1[2 * q]     += fo * bf_f32(h0);
                a1[2 * q + 1] += fo * bf_f32(h1);
            }
            *(uint4*)(srow + (int64_t)s * kN + 8u * tid) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    } else {
        for (int s = 0; s < ns; ++s) {
            const uint4 in = (s < 4) ? s_pre[s] : *(const uint4*)(srow + (int64_t)s * kN + 8u * tid);
            const uint32_t sw[4] = { in.x, in.y, in.z, in.w };
            const float gm = s_gamma[s], bt = s_beta[s], fo = s_fo[s];
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float k0 = rnd_bf16(bf_f32((uint16_t)sw[q]) * gm);
                const float k1 = rnd_bf16(bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                const uint16_t h0 = rne_bf16(k0 + uv[2 * q] * bt);
                const uint16_t h1 = rne_bf16(k1 + uv[2 * q + 1] * bt);
                o[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                a1[2 * q]     += fo * bf_f32(h0);
                a1[2 * q + 1] += fo * bf_f32(h1);
            }
            *(uint4*)(srow + (int64_t)s * kN + 8u * tid) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }

    float rd[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float rv = rnd_bf16(a1[j]);
        rd[j] = rv;
        ss = fmaf(rv, rv, ss);
    }
    ss = j_wave_sum_f(ss);
    if (lane == 0) s_ss[wave] = ss;
    lds_barrier();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kJuncWaves; ++w) tot += s_ss[w];
    const float rs = rsqrtf(tot * (1.0f / (float)kN) + eps);
    const float gw[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
    uint16_t ob[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) ob[j] = rne_bf16((rd[j] * rs) * gw[j]);
    *(uint4*)(y + (int64_t)row * y_ld + 8u * tid) = make_uint4(
        (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
        (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
        (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
        (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));

    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================= fused MoE gather + TP2 AR + RMSNorm + i8g */

constexpr uint32_t kLatN       = 768u;
constexpr uint32_t kLatWpr     = kLatN >> 3; /* 96 = 3 wave32s/row (exact 256-elem/wave) */
constexpr uint32_t kLatMaxTopK = 32u;

/* Fuses moe_gather + TP2 exact-wire P2P all-reduce + RMSNorm + FWHT128 + symmetric int8 quant
 * at n = 768 (NemoChonk latent MoE). Deterministic k-order LDS slot map (zero atomics), 1 block
 * and 1 PCIe P2P handshake for ALL decode/verify heights M = 1..8 (RPB=4 at M<=4, RPB=8 at 5..8),
 * fully chained (eliminating 28 moe_gather launches + 28 unchained AR chain breaks per step). */
template <uint32_t RPB, int SUB, class CH>
__global__ __launch_bounds__(RPB * kLatWpr)
void ar_moe_gather_rmsnorm_had_quant_i8g_kernel(
    const uint16_t* __restrict__ edn,
    const float*    __restrict__ ew,
    const int32_t*  __restrict__ sorted,
    const float*    __restrict__ gain,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint16_t*       __restrict__ xo,
    uint32_t M, uint32_t top_k, float eps,
    int64_t edn_ld, int64_t ew_ld, int64_t q_ld, int64_t sc_ld, int64_t xo_ld,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage,
    long long* link_gate, unsigned int* gate_ctr)
{
    if constexpr (CH::on) r4d_chain_wait_vec();
    if (!stage) r4d_ar_link_wake(peer_flags, nbw);

    constexpr uint32_t NT = RPB * kLatWpr;
    __shared__ unsigned int s_seq, s_slot_p2p;
    __shared__ int32_t s_slot[RPB][kLatMaxTopK];
    __shared__ float   s_wt[RPB][kLatMaxTopK];
    __shared__ float   s_ss[RPB][3];

    const uint32_t bk   = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t row0 = bk * RPB;
    const uint32_t nrow = (row0 < M) ? ((M - row0 < RPB) ? (M - row0) : RPB) : 0u;
    const long long gword = nemo_ar_link_word(link_gate, tid);

    /* 1. Build deterministic per-row [k] -> sorted slot map in LDS (no atomics). */
    const uint32_t init_n = nrow * top_k;
    for (uint32_t i = tid; i < init_n; i += NT) {
        const uint32_t lr = i / top_k;
        const uint32_t k  = i - lr * top_k;
        s_slot[lr][k] = -1;
        s_wt[lr][k]   = 0.0f;
    }
    lds_barrier();

    const uint32_t total_slots = M * top_k;
    for (uint32_t s = tid; s < total_slots; s += NT) {
        const int32_t tk = sorted[s];
        if (tk >= 0 && (uint32_t)tk < total_slots) {
            const uint32_t r = (uint32_t)tk / top_k;
            if (r >= row0 && r < row0 + nrow) {
                const uint32_t lr = r - row0;
                const uint32_t k  = (uint32_t)tk - r * top_k;
                s_slot[lr][k] = (int32_t)s;
                s_wt[lr][k]   = ew[(int64_t)r * ew_ld + (int64_t)k];
            }
        }
    }
    lds_barrier();

    /* 2. Local weighted gather in exact k-order (matches moe_gather BF16 rounding),
     *    and preload gain vector BEFORE the PCIe handshake to hide HBM latency. */
    const uint32_t lr      = tid / kLatWpr;
    const uint32_t q       = tid - lr * kLatWpr;
    const uint32_t subwave = q >> 5;
    const int      lane    = (int)(tid & 31u);
    const bool     live    = (lr < nrow);
    const uint32_t row     = row0 + (live ? lr : 0u);
    const uint32_t qq      = live ? q : 0u;

    int4 v = make_int4(0, 0, 0, 0);
    float4 g0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 g1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t k = 0; k < top_k; ++k) {
            const int32_t sl = s_slot[lr][k];
            if (sl >= 0) {
                const float wt = s_wt[lr][k];
                const uint4 ev = *(const uint4*)(edn + (int64_t)sl * edn_ld + 8u * qq);
                acc[0] = fmaf(bf_f32((uint16_t)ev.x),         wt, acc[0]);
                acc[1] = fmaf(bf_f32((uint16_t)(ev.x >> 16)), wt, acc[1]);
                acc[2] = fmaf(bf_f32((uint16_t)ev.y),         wt, acc[2]);
                acc[3] = fmaf(bf_f32((uint16_t)(ev.y >> 16)), wt, acc[3]);
                acc[4] = fmaf(bf_f32((uint16_t)ev.z),         wt, acc[4]);
                acc[5] = fmaf(bf_f32((uint16_t)(ev.z >> 16)), wt, acc[5]);
                acc[6] = fmaf(bf_f32((uint16_t)ev.w),         wt, acc[6]);
                acc[7] = fmaf(bf_f32((uint16_t)(ev.w >> 16)), wt, acc[7]);
            }
        }
        const uint32_t p0 = (uint32_t)rne_bf16(acc[0]) | ((uint32_t)rne_bf16(acc[1]) << 16);
        const uint32_t p1 = (uint32_t)rne_bf16(acc[2]) | ((uint32_t)rne_bf16(acc[3]) << 16);
        const uint32_t p2 = (uint32_t)rne_bf16(acc[4]) | ((uint32_t)rne_bf16(acc[5]) << 16);
        const uint32_t p3 = (uint32_t)rne_bf16(acc[6]) | ((uint32_t)rne_bf16(acc[7]) << 16);
        v = make_int4((int)p0, (int)p1, (int)p2, (int)p3);
        g0 = *(const float4*)(gain + 8u * qq);
        g1 = *(const float4*)(gain + 8u * qq + 4u);
    }

    /* 3. TP2 exact-wire P2P exchange (1 handshake for up to RPB rows). */
    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot_p2p);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot_p2p * slot_stride16;
    const int4* const ms = my_base   + (size_t)s_slot_p2p * slot_stride16;
    const uint32_t    ki = row * kLatWpr + qq;

    int4 m = make_int4(0, 0, 0, 0);
    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot_p2p, bk, sq,
        [&](unsigned int& hh) {
            if (live) { ps[ki] = v; hh = r4d_archk_u4(v, 4u * ki); }
        },
        [&](unsigned int& hh) {
            if (live) {
                m = ms[ki];
                hh += r4d_archk_u4(m, 4u * ki);
            }
        });
    nemo_ar_link_landed(link_gate, gword, gate_ctr, gridDim.x, tid);

    /* 4. Exact BF16 fold -> RMSNorm(n=768) -> FWHT128 -> symmetric int8 quant (g=256/128). */
    float rd[8];
    float ss = 0.0f;
    if (live) {
        const int4 u_sum = fold2_bf16(v, m);
        const uint32_t wa[4] = { (uint32_t)u_sum.x, (uint32_t)u_sum.y,
                                 (uint32_t)u_sum.z, (uint32_t)u_sum.w };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float f0 = bf_f32((uint16_t)wa[j]);
            const float f1 = bf_f32((uint16_t)(wa[j] >> 16));
            rd[2 * j]     = f0;
            rd[2 * j + 1] = f1;
            ss = fmaf(f0, f0, ss);
            ss = fmaf(f1, f1, ss);
        }
    }
    ss = j_wave_sum_f(ss);
    if (live && lane == 0) s_ss[lr][subwave] = ss;
    lds_barrier();

    if (live) {
        const float tot = s_ss[lr][0] + s_ss[lr][1] + s_ss[lr][2];
        const float rs  = rsqrtf(tot * (1.0f / (float)kLatN) + eps);
        const float gw[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
        float fv[8];
        uint16_t ob[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t hb = rne_bf16((rd[j] * rs) * gw[j]);
            ob[j] = hb;
            fv[j] = bf_f32(hb);
        }
        if (xo) {
            const uint4 ou = make_uint4(
                (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
                (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
                (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
                (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));
            *(uint4*)(xo + (int64_t)row * xo_ld + 8u * qq) = ou;
        }
        j_fwht128_8(fv, lane);
        float mx = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(fv[j]));
        if constexpr (SUB == 2) mx = j_wave_max_f(mx);
        else                    mx = j_halfwave_max_f(mx);
        const float sc   = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 1.0f;
        const float qinv = 1.0f / sc;
        if constexpr (SUB == 2) {
            if (lane == 0) s8[(int64_t)row * sc_ld + subwave] = sc;
        } else {
            if ((lane & 15) == 0) s8[(int64_t)row * sc_ld + subwave * 2u + (uint32_t)(lane >> 4)] = sc;
        }
        const uint32_t pk0 = q8_pack4<true>(fv[0], fv[1], fv[2], fv[3], qinv);
        const uint32_t pk1 = q8_pack4<true>(fv[4], fv[5], fv[6], fv[7], qinv);
        *(uint2*)(q8 + (int64_t)row * q_ld + 8u * qq) = make_uint2(pk0, pk1);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================= fused TP2 MTP AR + junction kernels */

/* 1. TP2 exact-wire P2P AR(emb) + RMSNorm(en) || RMSNorm(hid; hn) + concat + FWHT128 + i8g.
 * grid(2, M), block(384): blockIdx.x == 0 runs P2P handshake on emb[row] (bk = row),
 * blockIdx.x == 1 norms replicated hid[row] in parallel with zero P2P traffic. */
template <int SUB, class CH>
__global__ __launch_bounds__(kJuncThreads)
void mtp_ar_enorm_hnorm_had_quant_i8g_kernel(
    const uint16_t* __restrict__ emb,
    const uint16_t* __restrict__ hid,
    const float*    __restrict__ en,
    const float*    __restrict__ hn,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    int64_t emb_ld, int64_t hid_ld, int64_t q_ld, int64_t sc_ld, float eps, int fixed_half,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage)
{
    if constexpr (CH::on) r4d_chain_wait_vec();

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_ss[kJuncWaves];

    const uint32_t row  = blockIdx.x;
    const uint32_t half = (fixed_half >= 0) ? (uint32_t)fixed_half : blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    constexpr uint32_t kN   = 3072u;
    constexpr uint32_t kWpr = kN >> 3; /* 384 */

    const float* const gain = half ? hn : en;
    const float4 g0 = *(const float4*)(gain + 8u * tid);
    const float4 g1 = *(const float4*)(gain + 8u * tid + 4u);

    uint32_t w[4];
    if (half == 0u || fixed_half >= 0) {
        if (!stage) r4d_ar_link_wake(peer_flags, nbw);
        const uint4 ev = *(const uint4*)(emb + (int64_t)row * emb_ld + 8u * tid);
        uint4 hv = make_uint4(0u, 0u, 0u, 0u);
        if (half != 0u) hv = *(const uint4*)(hid + (int64_t)row * hid_ld + 8u * tid);
        const int4 v = make_int4((int)ev.x, (int)ev.y, (int)ev.z, (int)ev.w);
        r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
        const unsigned int sq = s_seq;
        int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
        const int4* const ms = my_base   + (size_t)s_slot * slot_stride16;
        const uint32_t    ki = row * kWpr + tid;
        int4 m = make_int4(0, 0, 0, 0);
        r4d_ar_word_handshake(
            peer_flags, my_flags, nbw, s_slot, row, sq,
            [&](unsigned int& hh) { ps[ki] = v; hh = r4d_archk_u4(v, 4u * ki); },
            [&](unsigned int& hh) {
                m = ms[ki];
                hh += r4d_archk_u4(m, 4u * ki);
            });
        if (half == 0u) {
            const int4 sum = fold2_bf16(v, m);
            w[0] = (uint32_t)sum.x; w[1] = (uint32_t)sum.y;
            w[2] = (uint32_t)sum.z; w[3] = (uint32_t)sum.w;
        } else {
            w[0] = hv.x; w[1] = hv.y; w[2] = hv.z; w[3] = hv.w;
        }
    } else {
        const uint4 hv = *(const uint4*)(hid + (int64_t)row * hid_ld + 8u * tid);
        w[0] = hv.x; w[1] = hv.y; w[2] = hv.z; w[3] = hv.w;
    }

    float x[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = bf_f32((uint16_t)w[i]);
        const float b = bf_f32((uint16_t)(w[i] >> 16));
        x[2 * i]     = a;
        x[2 * i + 1] = b;
        ss = fmaf(a, a, ss);
        ss = fmaf(b, b, ss);
    }
    ss = j_wave_sum_f(ss);
    if (lane == 0) s_ss[wave] = ss;
    lds_barrier();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < kJuncWaves; ++i) tot += s_ss[i];
    const float rs = rsqrtf(tot * (1.0f / (float)kN) + eps);

    const uint32_t col_off = half ? kN : 0u;
    const uint32_t grp_off = half ? (SUB == 2 ? (uint32_t)kJuncWaves : (uint32_t)(2 * kJuncWaves)) : 0u;
    j_emit_port_g<SUB>(x, rs, g0, g1, q8, s8, nullptr, row, tid, wave, lane,
                       col_off, grp_off, q_ld, sc_ld, 0);

    if constexpr (CH::on) r4d_chain_done();
}

/* 1b. TP2 exact-wire P2P AR(x0) in-place + RMSNorm(an) + FWHT128 + i8g (for col-sharded eh_proj). */
template <int SUB, class CH>
__global__ __launch_bounds__(kJuncThreads)
void mtp_ar_x0_rmsnorm_had_quant_i8g_kernel(
    uint16_t*       __restrict__ x0,
    const float*    __restrict__ an,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint16_t*       __restrict__ xo,
    int64_t x0_ld, int64_t q_ld, int64_t sc_ld, int64_t xo_ld, float eps,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage)
{
    if constexpr (CH::on) r4d_chain_wait_vec();
    if (!stage) r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_ss[kJuncWaves];

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    constexpr uint32_t kN   = 3072u;
    constexpr uint32_t kWpr = kN >> 3;

    const uint4 xv = *(const uint4*)(x0 + (int64_t)row * x0_ld + 8u * tid);
    const float4 g0 = *(const float4*)(an + 8u * tid);
    const float4 g1 = *(const float4*)(an + 8u * tid + 4u);

    const int4 v = make_int4((int)xv.x, (int)xv.y, (int)xv.z, (int)xv.w);
    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms = my_base   + (size_t)s_slot * slot_stride16;
    const uint32_t    ki = row * kWpr + tid;

    int4 m = make_int4(0, 0, 0, 0);
    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, row, sq,
        [&](unsigned int& hh) { ps[ki] = v; hh = r4d_archk_u4(v, 4u * ki); },
        [&](unsigned int& hh) {
            m = ms[ki];
            hh += r4d_archk_u4(m, 4u * ki);
        });
    const int4 sum = fold2_bf16(v, m);
    *(int4*)(x0 + (int64_t)row * x0_ld + 8u * tid) = sum;

    const uint32_t sw[4] = { (uint32_t)sum.x, (uint32_t)sum.y,
                             (uint32_t)sum.z, (uint32_t)sum.w };
    float x[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = bf_f32((uint16_t)sw[i]);
        const float b = bf_f32((uint16_t)(sw[i] >> 16));
        x[2 * i]     = a;
        x[2 * i + 1] = b;
        ss = fmaf(a, a, ss);
        ss = fmaf(b, b, ss);
    }
    ss = j_wave_sum_f(ss);
    if (lane == 0) s_ss[wave] = ss;
    lds_barrier();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < kJuncWaves; ++i) tot += s_ss[i];
    const float rs = rsqrtf(tot * (1.0f / (float)kN) + eps);

    j_emit_port_g<SUB>(x, rs, g0, g1, q8, s8, xo, row, tid, wave, lane,
                       0u, 0u, q_ld, sc_ld, xo_ld);

    if constexpr (CH::on) r4d_chain_done();
}

/* 2. TP2 exact-wire P2P AR(br[src]) + optional gather + r1=x0+br + dual RMSNorm/FWHT128/i8g.
 * On history pass (ids != nullptr), gathers & all-reduces ONLY the L proposal rows (<= 64). */
template <int SUB, class CH>
__global__ __launch_bounds__(kJuncThreads)
void mtp_ar_join_dual_norm_had_quant_i8g_kernel(
    const uint16_t* __restrict__ x0,
    const uint16_t* __restrict__ br,
    const int32_t*  __restrict__ ids,
    const float*    __restrict__ fn,
    const float*    __restrict__ sn,
    uint16_t*       __restrict__ r1,
    int8_t*         __restrict__ fq8,
    float*          __restrict__ fs8,
    uint16_t*       __restrict__ fx,
    int8_t*         __restrict__ rq8,
    float*          __restrict__ rs8,
    uint16_t*       __restrict__ rx,
    int64_t x0_ld, int64_t br_ld, int64_t r1_ld,
    int64_t fq_ld, int64_t fs_ld, int64_t fx_ld,
    int64_t rq_ld, int64_t rs_ld, int64_t rx_ld, float eps,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage)
{
    if constexpr (CH::on) r4d_chain_wait_vec();
    if (!stage) r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_ss_r[kJuncWaves];
    __shared__ float s_ss_x[kJuncWaves];

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    constexpr uint32_t kN   = 3072u;
    constexpr uint32_t kWpr = kN >> 3; /* 384 */
    const uint32_t src  = ids ? (uint32_t)__hip_atomic_load(&ids[row], __ATOMIC_RELAXED,
                                                            __HIP_MEMORY_SCOPE_AGENT)
                              : row;

    /* Preload x0[src], partial br[src], fn, sn BEFORE PCIe handshake. */
    const uint4 xv = *(const uint4*)(x0 + (int64_t)src * x0_ld + 8u * tid);
    const uint4 bv = *(const uint4*)(br + (int64_t)src * br_ld + 8u * tid);
    const float4 gf0 = *(const float4*)(fn + 8u * tid);
    const float4 gf1 = *(const float4*)(fn + 8u * tid + 4u);
    const float4 gs0 = *(const float4*)(sn + 8u * tid);
    const float4 gs1 = *(const float4*)(sn + 8u * tid + 4u);

    const int4 v = make_int4((int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w);
    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms = my_base   + (size_t)s_slot * slot_stride16;
    const uint32_t    ki = row * kWpr + tid;

    int4 m = make_int4(0, 0, 0, 0);
    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, row, sq,
        [&](unsigned int& hh) { ps[ki] = v; hh = r4d_archk_u4(v, 4u * ki); },
        [&](unsigned int& hh) {
            m = ms[ki];
            hh += r4d_archk_u4(m, 4u * ki);
        });
    const int4 bsum = fold2_bf16(v, m);
    const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
    const uint32_t bw[4] = { (uint32_t)bsum.x, (uint32_t)bsum.y,
                             (uint32_t)bsum.z, (uint32_t)bsum.w };

    float xf[8], rf[8];
    uint32_t ro[4];
    float ssr = 0.0f, ssx = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float x_lo = bf_f32((uint16_t)xw[i]);
        const float x_hi = bf_f32((uint16_t)(xw[i] >> 16));
        const float b_lo = bf_f32((uint16_t)bw[i]);
        const float b_hi = bf_f32((uint16_t)(bw[i] >> 16));
        const uint16_t r_lo = rne_bf16(x_lo + b_lo);
        const uint16_t r_hi = rne_bf16(x_hi + b_hi);
        ro[i] = (uint32_t)r_lo | ((uint32_t)r_hi << 16);
        const float rv0 = bf_f32(r_lo);
        const float rv1 = bf_f32(r_hi);
        xf[2 * i]     = x_lo;
        xf[2 * i + 1] = x_hi;
        rf[2 * i]     = rv0;
        rf[2 * i + 1] = rv1;
        ssx = fmaf(x_lo, x_lo, ssx);
        ssx = fmaf(x_hi, x_hi, ssx);
        ssr = fmaf(rv0, rv0, ssr);
        ssr = fmaf(rv1, rv1, ssr);
    }
    *(uint4*)(r1 + (int64_t)row * r1_ld + 8u * tid) = make_uint4(ro[0], ro[1], ro[2], ro[3]);

    ssr = j_wave_sum_f(ssr);
    ssx = j_wave_sum_f(ssx);
    if (lane == 0) {
        s_ss_r[wave] = ssr;
        s_ss_x[wave] = ssx;
    }
    lds_barrier();

    float tr = 0.0f, tx = 0.0f;
#pragma unroll
    for (int i = 0; i < kJuncWaves; ++i) {
        tr += s_ss_r[i];
        tx += s_ss_x[i];
    }
    const float inv_r = rsqrtf(tr * (1.0f / (float)kN) + eps);
    const float inv_x = rsqrtf(tx * (1.0f / (float)kN) + eps);

    j_emit_port_g<SUB>(rf, inv_r, gf0, gf1, fq8, fs8, fx, row, tid, wave, lane,
                       0u, 0u, fq_ld, fs_ld, fx_ld);
    j_emit_port_g<SUB>(xf, inv_x, gs0, gs1, rq8, rs8, rx, row, tid, wave, lane,
                       0u, 0u, rq_ld, rs_ld, rx_ld);

    if constexpr (CH::on) r4d_chain_done();
}

/* 3. TP2 exact-wire P2P AR(sout) + rout add + r1 add + RMSNorm(norm) -> hidden + quant_act_i8
 * (step-order dq, per-row ds, per-128-group dsum) for 2-bit DraftHeadQ2 in ONE chained launch. */
template <class CH>
__global__ __launch_bounds__(kJuncThreads)
void mtp_ar_add2_rmsnorm_quant_i8_kernel(
    const uint16_t* __restrict__ sout,
    const uint16_t* __restrict__ rout,
    const uint16_t* __restrict__ r1,
    const float*    __restrict__ norm,
    uint16_t*       __restrict__ hid,
    int8_t*         __restrict__ dq,
    float*          __restrict__ ds,
    float*          __restrict__ dsum,
    int64_t sout_ld, int64_t rout_ld, int64_t r1_ld,
    int64_t hid_ld, int64_t dq_ld, int64_t ds_ld, int64_t dsum_ld, float eps, int reduce_u2,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage)
{
    if constexpr (CH::on) r4d_chain_wait();
    if (!stage) r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_ss[kJuncWaves];
    __shared__ float s_mx[kJuncWaves];

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    constexpr uint32_t kN   = 3072u;
    constexpr uint32_t kWpr = kN >> 3; /* 384 */

    /* Preload partial sout, replicated rout, r1, and norm gain BEFORE PCIe P2P handshake. */
    const uint4 sv = *(const uint4*)(sout + (int64_t)row * sout_ld + 8u * tid);
    const uint4 uv = *(const uint4*)(rout + (int64_t)row * rout_ld + 8u * tid);
    const uint4 rv = *(const uint4*)(r1   + (int64_t)row * r1_ld   + 8u * tid);
    const float4 g0 = *(const float4*)(norm + 8u * tid);
    const float4 g1 = *(const float4*)(norm + 8u * tid + 4u);

    int4 v = make_int4((int)sv.x, (int)sv.y, (int)sv.z, (int)sv.w);
    if (reduce_u2)
        v = fold2_bf16(v, make_int4((int)uv.x, (int)uv.y, (int)uv.z, (int)uv.w));
    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms = my_base   + (size_t)s_slot * slot_stride16;
    const uint32_t    ki = row * kWpr + tid;

    int4 m = make_int4(0, 0, 0, 0);
    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot, row, sq,
        [&](unsigned int& hh) { ps[ki] = v; hh = r4d_archk_u4(v, 4u * ki); },
        [&](unsigned int& hh) {
            m = ms[ki];
            hh += r4d_archk_u4(m, 4u * ki);
        });
    const int4 sh = fold2_bf16(v, m);
    const uint32_t sw[4] = { (uint32_t)sh.x, (uint32_t)sh.y, (uint32_t)sh.z, (uint32_t)sh.w };
    const uint32_t uw[4] = { uv.x, uv.y, uv.z, uv.w };
    const uint32_t rw[4] = { rv.x, rv.y, rv.z, rv.w };

    /* Exact match to op_add(rout, sh) -> bf16 + add_rmsnorm(r1, branch) -> bf16. */
    float x[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float br0 = reduce_u2 ? bf_f32((uint16_t)sw[i])
                                    : rnd_bf16(bf_f32((uint16_t)uw[i]) + bf_f32((uint16_t)sw[i]));
        const float br1 = reduce_u2 ? bf_f32((uint16_t)(sw[i] >> 16))
                                    : rnd_bf16(bf_f32((uint16_t)(uw[i] >> 16)) + bf_f32((uint16_t)(sw[i] >> 16)));
        const float h0  = rnd_bf16(bf_f32((uint16_t)rw[i]) + br0);
        const float h1  = rnd_bf16(bf_f32((uint16_t)(rw[i] >> 16)) + br1);
        x[2 * i]     = h0;
        x[2 * i + 1] = h1;
        ss = fmaf(h0, h0, ss);
        ss = fmaf(h1, h1, ss);
    }
    ss = j_wave_sum_f(ss);
    if (lane == 0) s_ss[wave] = ss;
    lds_barrier();

    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < kJuncWaves; ++i) tot += s_ss[i];
    const float rs = rsqrtf(tot * (1.0f / (float)kN) + eps);

    const float gw[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
    float hv[8];
    uint16_t ob[8];
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t hb = rne_bf16((x[j] * rs) * gw[j]);
        ob[j] = hb;
        const float f = bf_f32(hb);
        hv[j] = f;
        mx = fmaxf(mx, fabsf(f));
    }
    *(uint4*)(hid + (int64_t)row * hid_ld + 8u * tid) = make_uint4(
        (uint32_t)ob[0] | ((uint32_t)ob[1] << 16),
        (uint32_t)ob[2] | ((uint32_t)ob[3] << 16),
        (uint32_t)ob[4] | ((uint32_t)ob[5] << 16),
        (uint32_t)ob[6] | ((uint32_t)ob[7] << 16));

    mx = j_wave_max_f(mx);
    if (lane == 0) s_mx[wave] = mx;
    lds_barrier();

    float rmx = 0.0f;
#pragma unroll
    for (int i = 0; i < kJuncWaves; ++i) rmx = fmaxf(rmx, s_mx[i]);
    const float sc  = fmaxf(rmx, 1e-8f) * (1.0f / 127.0f);
    const float inv = 1.0f / sc;
    if (tid == 0u) ds[(int64_t)row * ds_ld] = sc;

    const uint32_t pk0 = q8_pack4<true>(hv[0], hv[1], hv[2], hv[3], inv);
    const uint32_t pk1 = q8_pack4<true>(hv[4], hv[5], hv[6], hv[7], inv);

    /* quant_act_i8 step order: swap middle dwords of every 16-byte step across lane^1. */
    const uint32_t odd = tid & 1u;
    const uint32_t peer_word = r4d_xor_lane_u32<1>(odd ? pk0 : pk1);
    const uint32_t out0 = odd ? peer_word : pk0;
    const uint32_t out1 = odd ? pk1 : peer_word;
    *(uint2*)(dq + (int64_t)row * dq_ld + 8u * tid) = make_uint2(out0, out1);

    /* Per-128-column (16-lane half-wave) int8 code sum -> dsum[g * dsum_ld + row]. */
    if (dsum) {
        int32_t s8 = (int32_t)(int8_t)(pk0 & 0xffu)
                   + (int32_t)(int8_t)((pk0 >> 8) & 0xffu)
                   + (int32_t)(int8_t)((pk0 >> 16) & 0xffu)
                   + (int32_t)(int8_t)((pk0 >> 24) & 0xffu)
                   + (int32_t)(int8_t)(pk1 & 0xffu)
                   + (int32_t)(int8_t)((pk1 >> 8) & 0xffu)
                   + (int32_t)(int8_t)((pk1 >> 16) & 0xffu)
                   + (int32_t)(int8_t)((pk1 >> 24) & 0xffu);
        s8 += (int32_t)r4d_xor_lane_u32<1>((uint32_t)s8);
        s8 += (int32_t)r4d_xor_lane_u32<2>((uint32_t)s8);
        s8 += (int32_t)r4d_xor_lane_u32<4>((uint32_t)s8);
        s8 += (int32_t)r4d_xor_lane_u32<8>((uint32_t)s8);
        if ((lane & 15) == 0) {
            const uint32_t grp_idx = (uint32_t)(wave * 2 + (lane >> 4));
            dsum[(int64_t)grp_idx * dsum_ld + (int64_t)row] = (float)s8;
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

constexpr uint32_t kPackWpr1   = 384u; /* 3072 / 8 = 12 waves */
constexpr uint32_t kPackWprLat = 96u;  /* 768  / 8 = 3 waves */
constexpr uint32_t kPackThr    = kPackWpr1 + kPackWprLat; /* 480 threads = 15 waves */

/* Packed 3840-element (3072 mixer + 768 shortcut routed-MoE latent) single-collective TP2 P2P /
 * host-mailbox AR + wide-residual write + 1-port read/RMSNorm/FWHT128/i8g + MoE gather +
 * latent RMSNorm/FWHT128/i8g in ONE chained launch (1 block = 1 row, 480 threads = 15 waves). */
template <int SUB1, int SUB_LAT, int FIXED_NS, class CH>
__global__ __launch_bounds__(kPackThr)
void ar_wres_write_read_moe_gather_i8g_kernel(
    const uint16_t* __restrict__ u,
    const void*     __restrict__ wl,
    const void*     __restrict__ rl,
    uint16_t*       __restrict__ S,
    const void*     __restrict__ r1_l,
    const float*    __restrict__ w1_g,
    int8_t*         __restrict__ q8_1,
    float*          __restrict__ s8_1,
    uint16_t*       __restrict__ x_1,
    const uint16_t* __restrict__ edn,
    const float*    __restrict__ ew,
    const int32_t*  __restrict__ sorted,
    const float*    __restrict__ w_lnorm,
    int8_t*         __restrict__ ln_q8,
    float*          __restrict__ ln_s8,
    uint32_t M, uint32_t top_k, int ns,
    int64_t u_ld, int64_t s_ld, int64_t q1_ld, int64_t sc1_ld, int64_t x1_ld,
    int64_t edn_ld, int64_t ew_ld, int64_t lnq_ld, int64_t lns_ld,
    int w_bf16, int64_t w_st, int r_bf16, int64_t r_st, float mf,
    int r1_bf16, int64_t r1_st, float eps, float lat_eps,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage,
    long long* link_gate, unsigned int* gate_ctr)
{
    if constexpr (CH::on) r4d_chain_wait_vec();
    if (!stage) r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot_p2p;
    __shared__ float   s_beta[kMaxStreams], s_gamma[kMaxStreams], s_f1[kMaxStreams];
    __shared__ int32_t s_slot[kLatMaxTopK];
    __shared__ float   s_wt[kLatMaxTopK];
    __shared__ float   s_ss1[12];
    __shared__ float   s_ss_lat[3];

    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    constexpr uint32_t kN = 3072u;

    const long long gword = nemo_ar_link_word(link_gate, tid);

    /* Overlap static/row global preloads with s_slot clear and sorted[] scan. */
    constexpr int kPreN = FIXED_NS > 0 ? FIXED_NS : 4;
    uint4 s_pre[kPreN];
#pragma unroll
    for (int s = 0; s < kPreN; ++s) s_pre[s] = make_uint4(0u, 0u, 0u, 0u);

    int4 v = make_int4(0, 0, 0, 0);
    float4 g0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 g1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint16_t* const srow = S + (int64_t)row * s_ld;

    if (tid < kPackWpr1) {
        const uint4 uv4 = *(const uint4*)(u + (int64_t)row * u_ld + 8u * tid);
        v  = make_int4((int)uv4.x, (int)uv4.y, (int)uv4.z, (int)uv4.w);
        g0 = *(const float4*)(w1_g + 8u * tid);
        g1 = *(const float4*)(w1_g + 8u * tid + 4u);
#pragma unroll
        for (int s = 0; s < kPreN; ++s) {
            if (FIXED_NS > 0 || s < ns)
                s_pre[s] = *(const uint4*)(srow + (int64_t)s * kN + 8u * tid);
        }
    } else {
        const uint32_t q = tid - kPackWpr1;
        g0 = *(const float4*)(w_lnorm + 8u * q);
        g1 = *(const float4*)(w_lnorm + 8u * q + 4u);
    }

    if (tid < (uint32_t)ns) {
        s_beta[tid]  = rnd_bf16(2.0f * sigm_f32(coef_f32(wl, w_bf16, w_st, (int)tid)));
        const float fg = mf * sigm_f32(-coef_f32(rl, r_bf16, r_st, (int)tid));
        s_gamma[tid] = rnd_bf16(1.0f - fg);
        s_f1[tid]    = rnd_bf16(sigm_f32(coef_f32(r1_l, r1_bf16, r1_st, (int)tid)));
    }
    if (tid < top_k) {
        s_slot[tid] = -1;
        s_wt[tid]   = 0.0f;
    }
    lds_barrier();

    const uint32_t total_slots = M * top_k;
    const uint32_t tk_lo = row * top_k;
    const uint32_t tk_hi = tk_lo + top_k;
    for (uint32_t s = tid; s < total_slots; s += kPackThr) {
        const int32_t tk = sorted[s];
        if (tk >= (int32_t)tk_lo && tk < (int32_t)tk_hi) {
            const uint32_t k = (uint32_t)tk - tk_lo;
            s_slot[k] = (int32_t)s;
            s_wt[k]   = ew[(int64_t)row * ew_ld + (int64_t)k];
        }
    }
    lds_barrier();

    if (tid >= kPackWpr1) {
        const uint32_t q = tid - kPackWpr1;
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t k = 0; k < top_k; ++k) {
            const int32_t sl = s_slot[k];
            if (sl >= 0) {
                const float wt = s_wt[k];
                const uint4 ev = *(const uint4*)(edn + (int64_t)sl * edn_ld + 8u * q);
                acc[0] = fmaf(bf_f32((uint16_t)ev.x),         wt, acc[0]);
                acc[1] = fmaf(bf_f32((uint16_t)(ev.x >> 16)), wt, acc[1]);
                acc[2] = fmaf(bf_f32((uint16_t)ev.y),         wt, acc[2]);
                acc[3] = fmaf(bf_f32((uint16_t)(ev.y >> 16)), wt, acc[3]);
                acc[4] = fmaf(bf_f32((uint16_t)ev.z),         wt, acc[4]);
                acc[5] = fmaf(bf_f32((uint16_t)(ev.z >> 16)), wt, acc[5]);
                acc[6] = fmaf(bf_f32((uint16_t)ev.w),         wt, acc[6]);
                acc[7] = fmaf(bf_f32((uint16_t)(ev.w >> 16)), wt, acc[7]);
            }
        }
        const uint32_t p0 = (uint32_t)rne_bf16(acc[0]) | ((uint32_t)rne_bf16(acc[1]) << 16);
        const uint32_t p1 = (uint32_t)rne_bf16(acc[2]) | ((uint32_t)rne_bf16(acc[3]) << 16);
        const uint32_t p2 = (uint32_t)rne_bf16(acc[4]) | ((uint32_t)rne_bf16(acc[5]) << 16);
        const uint32_t p3 = (uint32_t)rne_bf16(acc[6]) | ((uint32_t)rne_bf16(acc[7]) << 16);
        v  = make_int4((int)p0, (int)p1, (int)p2, (int)p3);
    }

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot_p2p);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot_p2p * slot_stride16;
    const int4* const ms = my_base   + (size_t)s_slot_p2p * slot_stride16;
    const uint32_t    ki = row * kPackThr + tid;

    int4 m = make_int4(0, 0, 0, 0);
    r4d_ar_word_handshake(
        peer_flags, my_flags, nbw, s_slot_p2p, row, sq,
        [&](unsigned int& hh) { ps[ki] = v; hh = r4d_archk_u4(v, 4u * ki); },
        [&](unsigned int& hh) {
            m = ms[ki];
            hh += r4d_archk_u4(m, 4u * ki);
        });
    nemo_ar_link_landed(link_gate, gword, gate_ctr, gridDim.x, tid);

    const int4 sum = fold2_bf16(v, m);
    const uint32_t wa[4] = { (uint32_t)sum.x, (uint32_t)sum.y,
                             (uint32_t)sum.z, (uint32_t)sum.w };
    float rd[8];
    float ss = 0.0f;

    if (tid < kPackWpr1) {
        float uv[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uv[2 * q]     = bf_f32((uint16_t)wa[q]);
            uv[2 * q + 1] = bf_f32((uint16_t)(wa[q] >> 16));
        }
        float a1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        if constexpr (FIXED_NS > 0) {
#pragma unroll
            for (int s = 0; s < FIXED_NS; ++s) {
                const uint4 in = s_pre[s];
                const uint32_t sw[4] = { in.x, in.y, in.z, in.w };
                const float gm = s_gamma[s], bt = s_beta[s], f1 = s_f1[s];
                uint32_t o[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float k0 = rnd_bf16(bf_f32((uint16_t)sw[q]) * gm);
                    const float k1 = rnd_bf16(bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                    const uint16_t h0 = rne_bf16(k0 + uv[2 * q] * bt);
                    const uint16_t h1 = rne_bf16(k1 + uv[2 * q + 1] * bt);
                    o[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    a1[2 * q]     += f1 * bf_f32(h0);
                    a1[2 * q + 1] += f1 * bf_f32(h1);
                }
                *(uint4*)(srow + (int64_t)s * kN + 8u * tid) = make_uint4(o[0], o[1], o[2], o[3]);
            }
        } else {
            for (int s = 0; s < ns; ++s) {
                const uint4 in = (s < 4) ? s_pre[s]
                                         : *(const uint4*)(srow + (int64_t)s * kN + 8u * tid);
                const uint32_t sw[4] = { in.x, in.y, in.z, in.w };
                const float gm = s_gamma[s], bt = s_beta[s], f1 = s_f1[s];
                uint32_t o[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float k0 = rnd_bf16(bf_f32((uint16_t)sw[q]) * gm);
                    const float k1 = rnd_bf16(bf_f32((uint16_t)(sw[q] >> 16)) * gm);
                    const uint16_t h0 = rne_bf16(k0 + uv[2 * q] * bt);
                    const uint16_t h1 = rne_bf16(k1 + uv[2 * q + 1] * bt);
                    o[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    a1[2 * q]     += f1 * bf_f32(h0);
                    a1[2 * q + 1] += f1 * bf_f32(h1);
                }
                *(uint4*)(srow + (int64_t)s * kN + 8u * tid) = make_uint4(o[0], o[1], o[2], o[3]);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v1 = rnd_bf16(a1[j]);
            rd[j] = v1;
            ss = fmaf(v1, v1, ss);
        }
        ss = j_wave_sum_f(ss);
        if (lane == 0) s_ss1[wave] = ss;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float f0 = bf_f32((uint16_t)wa[j]);
            const float f1 = bf_f32((uint16_t)(wa[j] >> 16));
            rd[2 * j]     = f0;
            rd[2 * j + 1] = f1;
            ss = fmaf(f0, f0, ss);
            ss = fmaf(f1, f1, ss);
        }
        ss = j_wave_sum_f(ss);
        if (lane == 0) s_ss_lat[wave - 12] = ss;
    }
    lds_barrier();

    if (tid < kPackWpr1) {
        float t1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 12; ++w) t1 += s_ss1[w];
        const float rs1 = rsqrtf(t1 * (1.0f / (float)kN) + eps);
        j_emit_port_g<SUB1>(rd, rs1, g0, g1, q8_1, s8_1, x_1, row, tid, wave, lane,
                            0u, 0u, q1_ld, sc1_ld, x1_ld);
    } else {
        const uint32_t q = tid - kPackWpr1;
        const int subwave = wave - 12;
        const float tlat = s_ss_lat[0] + s_ss_lat[1] + s_ss_lat[2];
        const float rslat = rsqrtf(tlat * (1.0f / (float)kLatN) + lat_eps);
        j_emit_port_g<SUB_LAT>(rd, rslat, g0, g1, ln_q8, ln_s8, nullptr, row, q, subwave, lane,
                               0u, 0u, lnq_ld, lns_ld, 0);
    }

    if constexpr (CH::on) r4d_chain_done();
}

/* ================================================= TP2 SDSA query-row exchange collectives */

template <class CH>
__global__ __launch_bounds__(kLoopThreads)
void sdsa_tp2_q_exchange_kernel(
    const uint16_t* __restrict__ q_in,
    uint16_t*       __restrict__ q_sh,
    uint32_t my_r0, uint32_t my_rn,
    uint32_t peer_r0, uint32_t peer_rn,
    uint32_t local_q, int rank,
    int64_t qin_ld, int64_t qsh_ld,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int cap_nbw, int64_t stage)
{
    if constexpr (CH::on) r4d_chain_wait_vec();
    if (!stage) r4d_ar_link_wake(peer_flags, cap_nbw);

    __shared__ unsigned int s_seq, s_slot;
    const uint32_t bk  = blockIdx.x;
    const uint32_t nb  = gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wpr = local_q >> 3;

    const uint32_t loc_beg = (uint32_t)(((uint64_t)bk * my_rn) / nb);
    const uint32_t loc_end = (uint32_t)(((uint64_t)(bk + 1u) * my_rn) / nb);
    const uint32_t snd_beg = (uint32_t)(((uint64_t)bk * peer_rn) / nb);
    const uint32_t snd_end = (uint32_t)(((uint64_t)(bk + 1u) * peer_rn) / nb);

    const int64_t my_col_off = (int64_t)rank * (int64_t)local_q;
    for (uint32_t r = loc_beg; r < loc_end; ++r) {
        const int4* const src = (const int4*)(q_in + (int64_t)(my_r0 + r) * qin_ld);
        int4*       const dst = (int4*)(q_sh + (int64_t)r * qsh_ld + my_col_off);
        for (uint32_t w = tid; w < wpr; w += kLoopThreads) dst[w] = src[w];
    }

    r4d_ar_seq_take(seq_ctrs, cap_nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms = my_base   + (size_t)s_slot * slot_stride16;

    const uint32_t snd_base_w = snd_beg * wpr;
    const uint32_t snd_nw     = (snd_end - snd_beg) * wpr;
    const uint32_t rcv_base_w = loc_beg * wpr;
    const uint32_t rcv_nw     = (loc_end - loc_beg) * wpr;
    const int64_t peer_col_off   = (int64_t)(1 - rank) * (int64_t)local_q;

    r4d_ar_word_handshake(
        peer_flags, my_flags, cap_nbw, s_slot, bk, sq,
        [&](unsigned int& hh) {
            for (uint32_t i = tid; i < snd_nw; i += kLoopThreads) {
                const uint32_t rr = snd_beg + (i / wpr);
                const uint32_t cc = i - (rr - snd_beg) * wpr;
                const int4 v = ((const int4*)(q_in + (int64_t)(peer_r0 + rr) * qin_ld))[cc];
                const uint32_t ki = snd_base_w + i;
                ps[ki] = v;
                hh += r4d_archk_u4(v, 4u * ki);
            }
        },
        [&](unsigned int& hh) {
            for (uint32_t i = tid; i < rcv_nw; i += kLoopThreads) {
                const uint32_t rr = loc_beg + (i / wpr);
                const uint32_t cc = i - (rr - loc_beg) * wpr;
                const uint32_t ki = rcv_base_w + i;
                const int4 m = ms[ki];
                ((int4*)(q_sh + (int64_t)rr * qsh_ld + peer_col_off))[cc] = m;
                hh += r4d_archk_u4(m, 4u * ki);
            }
        });

    if constexpr (CH::on) r4d_chain_done();
}

template <class CH>
__global__ __launch_bounds__(kLoopThreads)
void sdsa_tp2_o_exchange_i8g_kernel(
    const int8_t* __restrict__ o_sh_q8,
    const float*  __restrict__ o_sh_s8,
    int8_t*       __restrict__ attn_q8,
    float*        __restrict__ attn_s8,
    uint32_t my_r0, uint32_t my_rn,
    uint32_t peer_r0, uint32_t peer_rn,
    uint32_t local_q, uint32_t ng, int rank,
    int64_t oq_ld, int64_t os_ld, int64_t aq_ld, int64_t as_ld,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int cap_nbw, int64_t stage)
{
    if constexpr (CH::on) r4d_chain_wait_vec();
    if (!stage) r4d_ar_link_wake(peer_flags, cap_nbw);

    __shared__ unsigned int s_seq, s_slot;
    const uint32_t bk   = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t qwpr = local_q >> 4; /* 16 i8 bytes per int4 */
    const uint32_t swpr = ng >> 2;      /* 4 f32 scales per int4 */
    const uint32_t rwords = qwpr + swpr;

    const uint32_t loc_beg = (uint32_t)(((uint64_t)bk * my_rn) / nb);
    const uint32_t loc_end = (uint32_t)(((uint64_t)(bk + 1u) * my_rn) / nb);
    const uint32_t rcv_beg = (uint32_t)(((uint64_t)bk * peer_rn) / nb);
    const uint32_t rcv_end = (uint32_t)(((uint64_t)(bk + 1u) * peer_rn) / nb);

    const int64_t my_qoff = (int64_t)rank * (int64_t)local_q;
    const int64_t my_soff = (int64_t)rank * (int64_t)ng;
    for (uint32_t r = loc_beg; r < loc_end; ++r) {
        const int4* const sq = (const int4*)(o_sh_q8 + (int64_t)r * oq_ld + my_qoff);
        int4*       const dq = (int4*)(attn_q8 + (int64_t)(my_r0 + r) * aq_ld);
        for (uint32_t w = tid; w < qwpr; w += kLoopThreads) dq[w] = sq[w];

        const int4* const ss = (const int4*)(o_sh_s8 + (int64_t)r * os_ld + my_soff);
        int4*       const ds = (int4*)(attn_s8 + (int64_t)(my_r0 + r) * as_ld);
        for (uint32_t w = tid; w < swpr; w += kLoopThreads) ds[w] = ss[w];
    }

    r4d_ar_seq_take(seq_ctrs, cap_nbw, s_seq, s_slot);
    const unsigned int sq = s_seq;
    int4*       const ps = peer_base + (size_t)s_slot * slot_stride16;
    const int4* const ms = my_base   + (size_t)s_slot * slot_stride16;

    const uint32_t snd_base_w = loc_beg * rwords;
    const uint32_t snd_nw     = (loc_end - loc_beg) * rwords;
    const uint32_t rcv_base_w = rcv_beg * rwords;
    const uint32_t rcv_nw     = (rcv_end - rcv_beg) * rwords;
    const int64_t peer_qoff      = (int64_t)(1 - rank) * (int64_t)local_q;
    const int64_t peer_soff      = (int64_t)(1 - rank) * (int64_t)ng;

    r4d_ar_word_handshake(
        peer_flags, my_flags, cap_nbw, s_slot, bk, sq,
        [&](unsigned int& hh) {
            for (uint32_t i = tid; i < snd_nw; i += kLoopThreads) {
                const uint32_t dr = i / rwords;
                const uint32_t cc = i - dr * rwords;
                const uint32_t rr = loc_beg + dr;
                int4 v;
                if (cc < qwpr) {
                    v = ((const int4*)(o_sh_q8 + (int64_t)rr * oq_ld + peer_qoff))[cc];
                } else {
                    v = ((const int4*)(o_sh_s8 + (int64_t)rr * os_ld + peer_soff))[cc - qwpr];
                }
                const uint32_t ki = snd_base_w + i;
                ps[ki] = v;
                hh += r4d_archk_u4(v, 4u * ki);
            }
        },
        [&](unsigned int& hh) {
            for (uint32_t i = tid; i < rcv_nw; i += kLoopThreads) {
                const uint32_t dr = i / rwords;
                const uint32_t cc = i - dr * rwords;
                const uint32_t rr = peer_r0 + rcv_beg + dr;
                const uint32_t ki = rcv_base_w + i;
                const int4 m = ms[ki];
                if (cc < qwpr) {
                    ((int4*)(attn_q8 + (int64_t)rr * aq_ld))[cc] = m;
                } else {
                    ((int4*)(attn_s8 + (int64_t)rr * as_ld))[cc - qwpr] = m;
                }
                hh += r4d_archk_u4(m, 4u * ki);
            }
        });

    if constexpr (CH::on) r4d_chain_done();
}

/* Fused TP2 exact-wire AR + optional residual add + RMSNorm + FWHT128 + per-group int8 quant
 * at n = 768 (3 waves = 96 threads, supports overlap=1 CU cap and ABI 52 RAD_LINK_ENDED). */
template <bool WF32, int SUB, class CH>
__global__ __launch_bounds__(kLatWpr)
void ar_2rank_rmsnorm_had_quant_i8g_kernel(
    uint16_t*       __restrict__ x,
    uint16_t*       __restrict__ res,
    const void*     __restrict__ w,
    int8_t*         __restrict__ q8,
    float*          __restrict__ s8,
    uint16_t*       __restrict__ ob,
    uint32_t M, uint32_t max_chunk_rows,
    int64_t x_ld, int64_t res_ld, int64_t q_ld, int64_t sc_ld, int64_t ob_ld,
    float eps, float wadd,
    int4* peer_base, const int4* my_base,
    unsigned int* peer_flags, unsigned int* my_flags,
    unsigned int* seq_ctrs, int slot_stride16, unsigned int nbw, int64_t stage,
    long long* link_gate, unsigned int* gate_ctr)
{
    if constexpr (CH::on) r4d_chain_wait_vec();
    if (!stage) r4d_ar_link_wake(peer_flags, nbw);

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_ss[3];

    const uint32_t bk   = blockIdx.x;
    const uint32_t nb   = gridDim.x;
    const uint32_t tid  = threadIdx.x;
    const int      wave = (int)(tid >> 5);
    const int      lane = (int)(tid & 31u);
    const uint32_t c0   = tid * 8u;
    const long long gword = nemo_ar_link_word(link_gate, tid);

    float4 g0, g1;
    if constexpr (WF32) {
        const float4 w0 = *(const float4*)((const float*)w + c0);
        const float4 w1 = *(const float4*)((const float*)w + c0 + 4u);
        g0 = make_float4(w0.x + wadd, w0.y + wadd, w0.z + wadd, w0.w + wadd);
        g1 = make_float4(w1.x + wadd, w1.y + wadd, w1.z + wadd, w1.w + wadd);
    } else {
        const uint4 gv = *(const uint4*)((const uint16_t*)w + c0);
        g0 = make_float4(bf_f32((uint16_t)gv.x) + wadd,
                         bf_f32((uint16_t)(gv.x >> 16)) + wadd,
                         bf_f32((uint16_t)gv.y) + wadd,
                         bf_f32((uint16_t)(gv.y >> 16)) + wadd);
        g1 = make_float4(bf_f32((uint16_t)gv.z) + wadd,
                         bf_f32((uint16_t)(gv.z >> 16)) + wadd,
                         bf_f32((uint16_t)gv.w) + wadd,
                         bf_f32((uint16_t)(gv.w >> 16)) + wadd);
    }

    for (uint32_t c_base = 0u; c_base < M; c_base += max_chunk_rows) {
        const uint32_t C  = min(max_chunk_rows, M - c_base);
        const uint32_t r0 = (uint32_t)(((uint64_t)bk * C) / nb);
        const uint32_t r1 = (uint32_t)(((uint64_t)(bk + 1u) * C) / nb);
        const bool single = (r1 - r0 == 1u);

        r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
        const unsigned int sq = s_seq;
        int4*       const ps = peer_base + (size_t)s_slot * (size_t)slot_stride16;
        const int4* const ms = my_base   + (size_t)s_slot * (size_t)slot_stride16;
        const int64_t        md = r4d_archk_md(stage, my_base);

        int so0 = 0, so1 = 0, so2 = 0, so3 = 0;
        int po0 = 0, po1 = 0, po2 = 0, po3 = 0;
        r4d_ar_word_handshake(
            peer_flags, my_flags, nbw, s_slot, bk, sq,
            [&](unsigned int& hh) {
                for (uint32_t lr = r0; lr < r1; ++lr) {
                    const uint32_t row = c_base + lr;
                    const int4 v = *(const int4*)(x + (int64_t)row * x_ld + c0);
                    if (single) { so0 = v.x; so1 = v.y; so2 = v.z; so3 = v.w; }
                    const uint32_t ki = lr * kLatWpr + tid;
                    ps[ki] = v;
                    hh += r4d_archk_u4(v, 4u * ki);
                }
            },
            [&](unsigned int& hh) {
                for (uint32_t lr = r0; lr < r1; ++lr) {
                    const uint32_t ki = lr * kLatWpr + tid;
                    const int4 m = r4d_archk_keep(&ms[ki], md);
                    if (single) { po0 = m.x; po1 = m.y; po2 = m.z; po3 = m.w; }
                    hh += r4d_archk_u4(m, 4u * ki);
                }
            });
        if (c_base + max_chunk_rows >= M)
            nemo_ar_link_landed(link_gate, gword, gate_ctr, nb, tid);

        const int4* const msrc = md ? r4d_archk_moved(ms, md) : ms;

        for (uint32_t lr = r0; lr < r1; ++lr) {
            const uint32_t row = c_base + lr;
            const uint32_t ki  = lr * kLatWpr + tid;
            const int4 self_v  = single ? make_int4(so0, so1, so2, so3) : *(const int4*)(x + (int64_t)row * x_ld + c0);
            const int4 peer_v  = single ? make_int4(po0, po1, po2, po3) : msrc[ki];
            const int4 u_sum   = fold2_bf16(self_v, peer_v);
            *(int4*)(x + (int64_t)row * x_ld + c0) = u_sum;

            const uint32_t wa[4] = { (uint32_t)u_sum.x, (uint32_t)u_sum.y,
                                     (uint32_t)u_sum.z, (uint32_t)u_sum.w };
            float rd[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                rd[2 * q]     = bf_f32((uint16_t)wa[q]);
                rd[2 * q + 1] = bf_f32((uint16_t)(wa[q] >> 16));
            }
            if (res) {
                uint16_t* const rr = res + (int64_t)row * res_ld + c0;
                const uint4 rv = *(const uint4*)rr;
                const uint32_t rw[4] = { rv.x, rv.y, rv.z, rv.w };
                uint32_t ro[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint16_t h0 = rne_bf16(bf_f32((uint16_t)rw[q]) + rd[2 * q]);
                    const uint16_t h1 = rne_bf16(bf_f32((uint16_t)(rw[q] >> 16)) + rd[2 * q + 1]);
                    ro[q] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    rd[2 * q]     = bf_f32(h0);
                    rd[2 * q + 1] = bf_f32(h1);
                }
                *(uint4*)rr = make_uint4(ro[0], ro[1], ro[2], ro[3]);
            }

            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) ss = fmaf(rd[j], rd[j], ss);
            ss = j_wave_sum_f(ss);
            if (lane == 0) s_ss[wave] = ss;
            lds_barrier();
            const float tot = s_ss[0] + s_ss[1] + s_ss[2];
            const float rs  = rsqrtf(tot * (1.0f / (float)kLatN) + eps);
            j_emit_port_g<SUB>(rd, rs, g0, g1, q8, s8, ob, row, tid, wave, lane,
                               0u, 0u, q_ld, sc_ld, ob_ld);
            if (lr + 1u < r1) lds_barrier();
        }
        if (c_base + max_chunk_rows < M) lds_barrier();
    }

    if constexpr (CH::on) r4d_chain_done();
}

int coef_ok(const RadTensor* t, int ns, int* is_bf16, int64_t* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r4d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = (t->dtype == RAD_BF16);
    *st = (t->rank >= 1 && t->stride[t->rank - 1] > 0) ? (int64_t)t->stride[t->rank - 1] : 1L;
    return RAD_OK;
}

int init_ar_wres_write(const RadParam* p, int n_p, int rank, int world_size,
                       void** out_inst, int host) {
    if (!out_inst) return RAD_E_INVAL;
    const long long world   = pgeti_hi(p, n_p, "world_size", world_size);
    const long long max_m   = pgeti_hi(p, n_p, "M", 0);
    const long long n       = pgeti_hi(p, n_p, "n", 0);
    const long long n_lat   = pgeti_hi(p, n_p, "n_lat", 0);
    const long long local_q = pgeti_hi(p, n_p, "local_q", 0);
    const long long group   = pgeti_hi(p, n_p, "tp_group", 0);
    if (world != 2 || world_size != 2 || rank < 0 || rank >= 2 || max_m <= 0)
        return RAD_E_UNSUPPORTED;

    long long max_numel = 0;
    if (n > 0) {
        max_numel = max_m * (n + (n_lat > 0 ? n_lat : 0));
    } else if (local_q > 0) {
        max_numel = ((max_m + 1) / 2) * local_q;
    }
    if (max_numel <= 0) return RAD_E_UNSUPPORTED;

    NemoArInst* in = nullptr;
    const int rc = acquire_inst(CacheKey{ group, rank, max_numel, host }, &in);
    if (rc != RAD_OK) return rc;
    *out_inst = in;
    return RAD_OK;
}

}  /* namespace */

#if defined(KTQ_PPC_SECTIONS)
/* Brilliance: the job's abort ends this library's waits, the n-rank ones included
 * (win/device/transport.cpp). */
extern "C" int rad_ppc_open_gates(void) { return ktq_ppc::open_gates(); }
#endif

extern "C" int r4d_rad_nemo_ar_wres_write_init(const RadParam* p, int n_p,
                                               int rank, int world_size, void** out_inst) {
    const int host = (pgeti_hi(p, n_p, "p2p", 1) == 0) ? 1 : 0;
    return init_ar_wres_write(p, n_p, rank, world_size, out_inst, host);
}

extern "C" int r4d_rad_nemo_ar_wres_write_host_init(const RadParam* p, int n_p,
                                                    int rank, int world_size, void** out_inst) {
    return init_ar_wres_write(p, n_p, rank, world_size, out_inst, 1);
}

extern "C" void r4d_rad_nemo_ar_wres_write_fini(void* inst) {
    release_inst(static_cast<NemoArInst*>(inst));
}

extern "C" int r4d_nemo_ar_wht6_access(void* inst, NemoArWht6Handles* out) {
    NemoArInst* in = static_cast<NemoArInst*>(inst);
    if (!in || !out || !in->peer_scratch || !in->my_scratch ||
        !in->peer_flags || !in->my_flags || !in->my_seq)
        return R4D_NO(RAD_E_STATE);
    const int64_t wht6_slot = in->slot_bytes;
    const int64_t scale_off = align16((wht6_slot * 7L) / 8L);
    if (wht6_slot < 1200L || scale_off <= 0 || scale_off >= wht6_slot) return R4D_NO(RAD_E_STATE);
    {
        std::lock_guard<std::mutex> lk(in->wht6_mu);
        if (!in->wht6_loc) {
            try {
                in->wht6_loc = nemo_ipc_alloc(2L * wht6_slot, 0);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[libr4d_nemochonk] wht6 loc_pack alloc failed: %s\n", e.what());
                return R4D_NO(RAD_E_NOMEM);
            }
        }
    }
    out->peer_scratch    = reinterpret_cast<void*>(in->peer_scratch);
    out->my_scratch      = reinterpret_cast<const void*>(in->my_scratch);
    out->loc_pack        = reinterpret_cast<void*>(in->wht6_loc);
    out->peer_flags      = reinterpret_cast<unsigned int*>(in->peer_flags);
    out->my_flags        = reinterpret_cast<unsigned int*>(in->my_flags);
    out->seq_ctrs        = reinterpret_cast<unsigned int*>(in->my_seq);
    out->stage           = in->my_stage;
    out->max_numel       = in->max_numel;
    out->slot_bytes      = wht6_slot;
    out->scale_off_bytes = scale_off;
    out->max_blocks      = in->flag_blocks;
    out->host            = in->host;
    return RAD_OK;
}

extern "C" int r4d_rad_nemo_ar_wres_write(const RadArgs* a, RadStream s) {
    NemoArInst* in = static_cast<NemoArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);

    const RadTensor* tu  = r4d_opt(a, 0);
    const RadTensor* tu2 = r4d_opt(a, 1);
    const RadTensor* twl = r4d_opt(a, 2);
    const RadTensor* trl = r4d_opt(a, 3);
    const RadTensor* ts  = r4d_opt(a, 4);
    if (!tu || !twl || !trl || !ts || !tu->data || !twl->data || !trl->data || !ts->data)
        return R4D_NO(RAD_E_INVAL);
    if (tu->dtype != RAD_BF16 || ts->dtype != RAD_BF16 ||
        (tu2 && tu2->data && tu2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)tu->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", (int64_t)tu->shape[1]);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const float mf = (float)r4d_getf(a, "max_forget", 0.1);
    /* Stock v2.11.0 ar_wres_write adds optional u2 locally in bf16 before the 2-rank exact AR. */
    const int  red_u2 = (tu2 && tu2->data) ? 1 : 0;

    if (M < 1 || n < 8 || (n & 7) != 0 || ns < 1 || ns > kMaxStreams) return R4D_NO(RAD_E_SHAPE);
    if (M * n > in->max_numel) return R4D_NO(RAD_E_SHAPE);
    /* u must be unpitched contiguous [M, n] for 16B P2P word exchange. */
    if (tu->rank != 2 || tu->stride[1] != 1 || tu->stride[0] != n || ((uintptr_t)tu->data & 15u))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ts->rank != 2 || ts->stride[1] != 1 || (int64_t)ts->shape[1] < (int64_t)ns * n ||
        ((uintptr_t)ts->data & 15u) || (ts->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const uint16_t* u2ptr = (tu2 && tu2->data) ? (const uint16_t*)tu2->data : nullptr;
    int64_t u2_ld = 0;
    if (u2ptr) {
        if (tu2->rank != 2 || tu2->stride[1] != 1 || (int64_t)tu2->shape[1] < n ||
            ((uintptr_t)u2ptr & 15u) || (tu2->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        u2_ld = (int64_t)tu2->stride[0];
    }

    int w_bf16 = 0, r_bf16 = 0; int64_t w_st = 1, r_st = 1;
    if (coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;

    int4*       const pb = reinterpret_cast<int4*>(in->peer_scratch);
    const int4* const mb = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq = reinterpret_cast<unsigned int*>(in->my_seq);

    /* Fast P2P register-preloaded path when P2P is active, n/8 divides kRegThreads, and blocks fit. */
    const uint32_t wpr = (uint32_t)(n >> 3);
    const uint32_t rpb = (wpr > 0 && wpr <= kRegThreads) ? (kRegThreads / wpr) : 0u;
    const uint32_t reg_blocks = (rpb > 0u) ? (((uint32_t)M + rpb - 1u) / rpb) : 0u;
    const uint32_t cap_nbw = (uint32_t)in->flag_blocks;
    if (!in->host && rpb > 0u && reg_blocks >= 1u && reg_blocks <= (uint32_t)in->max_blocks) {
        const uint32_t blk_t = rpb * wpr;
        if (ch)
            return R4D_EMIT(st, (ar_wres_write_2rank_reg_kernel<r4dchain>),
                            dim3(reg_blocks), dim3(blk_t), 0,
                            (uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,
                            (uint32_t)M, (uint32_t)n, ns, rpb, u2_ld, (int64_t)ts->stride[0],
                            w_bf16, w_st, r_bf16, r_st, mf, red_u2,
                            pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw);
        return R4D_EMIT(st, (ar_wres_write_2rank_reg_kernel<R4dUnchained>),
                        dim3(reg_blocks), dim3(blk_t), 0,
                        (uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,
                        (uint32_t)M, (uint32_t)n, ns, rpb, u2_ld, (int64_t)ts->stride[0],
                        w_bf16, w_st, r_bf16, r_st, mf, red_u2,
                        pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw);
    }

    const uint32_t total_w = (uint32_t)(M * wpr);
    uint32_t nbw = (total_w + kLoopThreads - 1u) / kLoopThreads;
    if (nbw < 1u) nbw = 1u;
    if (nbw > (uint32_t)in->max_blocks) nbw = (uint32_t)in->max_blocks;
    if (ch)
        return R4D_EMIT(st, (ar_wres_write_2rank_loop_kernel<r4dchain>),
                        dim3(nbw), dim3(kLoopThreads), 0,
                        (uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,
                        (uint32_t)M, (uint32_t)n, ns, u2_ld, (int64_t)ts->stride[0],
                        w_bf16, w_st, r_bf16, r_st, mf, red_u2,
                        pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage);
    return R4D_EMIT(st, (ar_wres_write_2rank_loop_kernel<R4dUnchained>),
                    dim3(nbw), dim3(kLoopThreads), 0,
                    (uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,
                    (uint32_t)M, (uint32_t)n, ns, u2_ld, (int64_t)ts->stride[0],
                    w_bf16, w_st, r_bf16, r_st, mf, red_u2,
                    pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage);
}

static int ar_wres_write_read_impl(const RadArgs* a, RadStream s, int ports) {
    NemoArInst* in = static_cast<NemoArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);

    const RadTensor* tu   = r4d_opt(a, 0);
    const RadTensor* tu2  = r4d_opt(a, 1);
    const RadTensor* twl  = r4d_opt(a, 2);
    const RadTensor* trl  = r4d_opt(a, 3);
    const RadTensor* ts   = r4d_opt(a, 4);
    const RadTensor* tr1  = r4d_opt(a, 5);
    const RadTensor* tw1  = r4d_opt(a, 6);
    const RadTensor* tr2  = (ports == 2) ? r4d_opt(a, 7)  : nullptr;
    const RadTensor* tw2  = (ports == 2) ? r4d_opt(a, 8)  : nullptr;
    const RadTensor* tq1  = (ports == 2) ? r4d_opt(a, 9)  : r4d_opt(a, 7);
    const RadTensor* tc1  = (ports == 2) ? r4d_opt(a, 10) : r4d_opt(a, 8);
    const RadTensor* tx1  = (ports == 2) ? r4d_opt(a, 11) : r4d_opt(a, 9);
    const RadTensor* tq2  = (ports == 2) ? r4d_opt(a, 12) : nullptr;
    const RadTensor* tc2  = (ports == 2) ? r4d_opt(a, 13) : nullptr;
    const RadTensor* tx2  = (ports == 2) ? r4d_opt(a, 14) : nullptr;

    if (!tu || !twl || !trl || !ts || !tr1 || !tw1 || !tq1 || !tc1 ||
        !tu->data || !twl->data || !trl->data || !ts->data ||
        !tr1->data || !tw1->data || !tq1->data || !tc1->data)
        return R4D_NO(RAD_E_INVAL);
    if (ports == 2 && (!tr2 || !tw2 || !tq2 || !tc2 ||
                       !tr2->data || !tw2->data || !tq2->data || !tc2->data))
        return R4D_NO(RAD_E_INVAL);
    if (tu->dtype != RAD_BF16 || ts->dtype != RAD_BF16 || tw1->dtype != RAD_F32 ||
        tq1->dtype != RAD_I8 || tc1->dtype != RAD_F32 ||
        (tu2 && tu2->data && tu2->dtype != RAD_BF16) ||
        (tx1 && tx1->data && tx1->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (ports == 2 && (tw2->dtype != RAD_F32 || tq2->dtype != RAD_I8 || tc2->dtype != RAD_F32 ||
                       (tx2 && tx2->data && tx2->dtype != RAD_BF16)))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)tu->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", (int64_t)tu->shape[1]);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float mf = (float)r4d_getf(a, "max_forget", 0.1);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int red_u2 = (int)(r4d_geti_or(a, "reduce_u2", 0) != 0);

    if (M < 1 || M > in->max_blocks || n != 3072 || ns < 1 || ns > kMaxStreams ||
        (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);
    if (M * n > in->max_numel) return R4D_NO(RAD_E_SHAPE);
    if (tu->rank != 2 || tu->stride[1] != 1 || tu->stride[0] != n || ((uintptr_t)tu->data & 15u))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ts->rank != 2 || ts->stride[1] != 1 || (int64_t)ts->shape[1] < (int64_t)ns * n ||
        ((uintptr_t)ts->data & 15u) || (ts->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (tq1->rank != 2 || tc1->rank != 2 || tq1->stride[1] != 1 || tc1->stride[1] != 1 ||
        (int64_t)tq1->shape[1] < n || (int64_t)tc1->shape[1] < n / grp || r4d_numel(tw1) < n ||
        ((uintptr_t)tw1->data & 15u) || ((uintptr_t)tq1->data & 7u) || (tq1->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ports == 2 && (tq2->rank != 2 || tc2->rank != 2 || tq2->stride[1] != 1 || tc2->stride[1] != 1 ||
                       (int64_t)tq2->shape[1] < n || (int64_t)tc2->shape[1] < n / grp || r4d_numel(tw2) < n ||
                       ((uintptr_t)tw2->data & 15u) || ((uintptr_t)tq2->data & 7u) || (tq2->stride[0] & 7)))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const uint16_t* u2ptr = (tu2 && tu2->data) ? (const uint16_t*)tu2->data : nullptr;
    int64_t u2_ld = 0;
    if (u2ptr) {
        if (tu2->rank != 2 || tu2->stride[1] != 1 || (int64_t)tu2->shape[1] < n ||
            ((uintptr_t)u2ptr & 15u) || (tu2->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        u2_ld = (int64_t)tu2->stride[0];
    }
    uint16_t* x1ptr = (tx1 && tx1->data) ? (uint16_t*)tx1->data : nullptr;
    int64_t x1_ld = 0;
    if (x1ptr) {
        if (tx1->rank != 2 || tx1->stride[1] != 1 || (int64_t)tx1->shape[1] < n ||
            ((uintptr_t)x1ptr & 15u) || (tx1->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        x1_ld = (int64_t)tx1->stride[0];
    }
    uint16_t* x2ptr = (tx2 && tx2->data) ? (uint16_t*)tx2->data : nullptr;
    int64_t x2_ld = 0;
    if (x2ptr) {
        if (tx2->rank != 2 || tx2->stride[1] != 1 || (int64_t)tx2->shape[1] < n ||
            ((uintptr_t)x2ptr & 15u) || (tx2->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        x2_ld = (int64_t)tx2->stride[0];
    }

    int w_bf16 = 0, r_bf16 = 0, r1_bf16 = 0, r2_bf16 = 0;
    int64_t w_st = 1, r_st = 1, r1_st = 1, r2_st = 1;
    if (coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        coef_ok(tr1, ns, &r1_bf16, &r1_st) != RAD_OK ||
        (ports == 2 && coef_ok(tr2, ns, &r2_bf16, &r2_st) != RAD_OK))
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;
    int4*         const pb  = reinterpret_cast<int4*>(in->peer_scratch);
    const int4*   const mb  = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf  = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const uint32_t nblk = (uint32_t)M;
    const uint32_t cap_nbw = (uint32_t)in->flag_blocks;
    const int64_t gate = nemo_link_gate(a);
    const int64_t early = in->host ? 0L : gate;
    long long* const lg_ptr = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (sq + 2u * cap_nbw) : nullptr;

#define JUNC_EMIT(P, SUB, FNS, CH)                                                                 \
    R4D_EMIT(st, (ar_wres_write_read_i8g_kernel<P, SUB, FNS, CH>), dim3(nblk), dim3(kJuncThreads), 0, \
             (uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,                \
             tr1->data, (const float*)tw1->data,                                                   \
             (ports == 2) ? tr2->data : nullptr,                                                   \
             (ports == 2) ? (const float*)tw2->data : nullptr,                                     \
             (int8_t*)tq1->data, (float*)tc1->data, x1ptr,                                         \
             (ports == 2) ? (int8_t*)tq2->data : nullptr,                                          \
             (ports == 2) ? (float*)tc2->data : nullptr, x2ptr,                                    \
             ns, u2_ld, (int64_t)ts->stride[0],                                                       \
             (int64_t)tq1->stride[0], (int64_t)tc1->stride[0], x1_ld,                                    \
             (ports == 2) ? (int64_t)tq2->stride[0] : 0L,                                             \
             (ports == 2) ? (int64_t)tc2->stride[0] : 0L, x2_ld,                                      \
             w_bf16, w_st, r_bf16, r_st, mf, r1_bf16, r1_st, r2_bf16, r2_st, eps, red_u2,           \
             pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage, lg_ptr, gc_ptr)

    int rc = RAD_OK;
    if (ns == 3) {
        if (ports == 2) {
            if (grp == 256) rc = ch ? JUNC_EMIT(2, 2, 3, r4dchain) : JUNC_EMIT(2, 2, 3, R4dUnchained);
            else            rc = ch ? JUNC_EMIT(2, 1, 3, r4dchain) : JUNC_EMIT(2, 1, 3, R4dUnchained);
        } else {
            if (grp == 256) rc = ch ? JUNC_EMIT(1, 2, 3, r4dchain) : JUNC_EMIT(1, 2, 3, R4dUnchained);
            else            rc = ch ? JUNC_EMIT(1, 1, 3, r4dchain) : JUNC_EMIT(1, 1, 3, R4dUnchained);
        }
    } else if (ports == 2) {
        if (grp == 256) rc = ch ? JUNC_EMIT(2, 2, 0, r4dchain) : JUNC_EMIT(2, 2, 0, R4dUnchained);
        else            rc = ch ? JUNC_EMIT(2, 1, 0, r4dchain) : JUNC_EMIT(2, 1, 0, R4dUnchained);
    } else {
        if (grp == 256) rc = ch ? JUNC_EMIT(1, 2, 0, r4dchain) : JUNC_EMIT(1, 2, 0, R4dUnchained);
        else            rc = ch ? JUNC_EMIT(1, 1, 0, r4dchain) : JUNC_EMIT(1, 1, 0, R4dUnchained);
    }
#undef JUNC_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_nemo_ar_wres_write_read_i8g(const RadArgs* a, RadStream s) {
    return ar_wres_write_read_impl(a, s, 1);
}

extern "C" int r4d_rad_nemo_ar_wres_write_read2_i8g(const RadArgs* a, RadStream s) {
    return ar_wres_write_read_impl(a, s, 2);
}

extern "C" int r4d_rad_nemo_ar_wres_write_readout_rmsnorm(const RadArgs* a, RadStream s) {
    NemoArInst* in = static_cast<NemoArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 8) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tu   = r4d_opt(a, 0);
    const RadTensor* tu2  = r4d_opt(a, 1);
    const RadTensor* twl  = r4d_opt(a, 2);
    const RadTensor* trl  = r4d_opt(a, 3);
    const RadTensor* ts   = r4d_opt(a, 4);
    const RadTensor* tro  = r4d_opt(a, 5);
    const RadTensor* two  = r4d_opt(a, 6);
    const RadTensor* ty   = r4d_opt(a, 7);
    if (!tu || !twl || !trl || !ts || !tro || !two || !ty ||
        !tu->data || !twl->data || !trl->data || !ts->data ||
        !tro->data || !two->data || !ty->data)
        return R4D_NO(RAD_E_INVAL);
    if (tu->dtype != RAD_BF16 || ts->dtype != RAD_BF16 || two->dtype != RAD_F32 ||
        ty->dtype != RAD_BF16 || (tu2 && tu2->data && tu2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)tu->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n   = (int64_t)r4d_geti_or(a, "n", (int64_t)tu->shape[1]);
    const int  ns  = (int)r4d_geti_or(a, "streams", 3);
    const float mf = (float)r4d_getf(a, "max_forget", 0.1);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int red_u2 = (int)(r4d_geti_or(a, "reduce_u2", 0) != 0);
    if (M < 1 || M > in->max_blocks || n != 3072 || ns < 1 || ns > kMaxStreams ||
        M * n > in->max_numel)
        return R4D_NO(RAD_E_SHAPE);
    if (tu->rank != 2 || tu->stride[1] != 1 || tu->stride[0] != n || ((uintptr_t)tu->data & 15u))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ts->rank != 2 || ts->stride[1] != 1 || (int64_t)ts->shape[1] < (int64_t)ns * n ||
        ((uintptr_t)ts->data & 15u) || (ts->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ty->rank != 2 || ty->stride[1] != 1 || (int64_t)ty->shape[0] < M || (int64_t)ty->shape[1] < n ||
        ((uintptr_t)ty->data & 15u) || (ty->stride[0] & 7) ||
        r4d_numel(two) < n || ((uintptr_t)two->data & 15u))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const uint16_t* u2ptr = (tu2 && tu2->data) ? (const uint16_t*)tu2->data : nullptr;
    int64_t u2_ld = 0;
    if (u2ptr) {
        if (tu2->rank != 2 || tu2->stride[1] != 1 || (int64_t)tu2->shape[1] < n ||
            ((uintptr_t)u2ptr & 15u) || (tu2->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        u2_ld = (int64_t)tu2->stride[0];
    }

    int w_bf16 = 0, r_bf16 = 0, ro_bf16 = 0;
    int64_t w_st = 1, r_st = 1, ro_st = 1;
    if (coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        coef_ok(tro, ns, &ro_bf16, &ro_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;
    int4*         const pb  = reinterpret_cast<int4*>(in->peer_scratch);
    const int4*   const mb  = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf  = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const uint32_t cap_nbw  = (uint32_t)in->flag_blocks;
    const int64_t gate = nemo_link_gate(a);
    const int64_t early = in->host ? 0L : gate;
    long long* const lg_ptr = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (sq + 2u * cap_nbw) : nullptr;

#define RO_EMIT(FNS, CH)                                                                           \
    R4D_EMIT(st, (ar_wres_write_readout_rmsnorm_kernel<FNS, CH>), dim3((unsigned)M),               \
             dim3(kJuncThreads), 0,                                                                \
             (uint16_t*)tu->data, u2ptr, twl->data, trl->data, (uint16_t*)ts->data,                \
             tro->data, (const float*)two->data, (uint16_t*)ty->data,                              \
             ns, u2_ld, (int64_t)ts->stride[0], (int64_t)ty->stride[0],                                  \
             w_bf16, w_st, r_bf16, r_st, mf, ro_bf16, ro_st, eps, red_u2,                          \
             pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage, lg_ptr, gc_ptr)
    const int rc = (ns == 3)
        ? (ch ? RO_EMIT(3, r4dchain) : RO_EMIT(3, R4dUnchained))
        : (ch ? RO_EMIT(0, r4dchain) : RO_EMIT(0, R4dUnchained));
#undef RO_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_nemo_ar_moe_gather_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    NemoArInst* in = static_cast<NemoArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);

    const RadTensor* tedn = r4d_opt(a, 0);
    const RadTensor* tew  = r4d_opt(a, 1);
    const RadTensor* tsor = r4d_opt(a, 2);
    const RadTensor* tw   = r4d_opt(a, 3);
    const RadTensor* tq   = r4d_opt(a, 4);
    const RadTensor* ts8  = r4d_opt(a, 5);
    const RadTensor* txo  = r4d_opt(a, 6);
    if (!tedn || !tew || !tsor || !tw || !tq || !ts8 ||
        !tedn->data || !tew->data || !tsor->data || !tw->data || !tq->data || !ts8->data)
        return R4D_NO(RAD_E_INVAL);
    if (tedn->dtype != RAD_BF16 || tew->dtype != RAD_F32 || tsor->dtype != RAD_I32 ||
        tw->dtype != RAD_F32 || tq->dtype != RAD_I8 || ts8->dtype != RAD_F32 ||
        (txo && txo->data && txo->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t n     = (int64_t)r4d_geti_or(a, "n", (int64_t)kLatN);
    const int64_t top_k = (int64_t)r4d_geti_or(a, "top_k", 10);
    const int64_t grp   = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps  = (float)r4d_getf(a, "eps", 1e-5);
    if (n != (int64_t)kLatN || top_k < 1 || top_k > (int64_t)kLatMaxTopK || (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);

    if (tew->rank != 2 || tew->stride[1] != 1 || (int64_t)tew->shape[1] < top_k)
        return R4D_NO(RAD_E_SHAPE);
    const int64_t M_ew = (int64_t)tew->shape[0];
    const int64_t M    = std::min<int64_t>(M_ew, (int64_t)r4d_geti_or(a, "M", M_ew));
    if (M < 1 || M > 64 || M * n > in->max_numel) return R4D_NO(RAD_E_SHAPE);

    if (tedn->rank != 2 || tedn->stride[1] != 1 || (int64_t)tedn->shape[0] < M * top_k ||
        (int64_t)tedn->shape[1] < n || ((uintptr_t)tedn->data & 15u) || (tedn->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (tsor->rank != 1 || tsor->stride[0] != 1 || (int64_t)tsor->shape[0] < M * top_k)
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (r4d_numel(tw) < n || ((uintptr_t)tw->data & 15u))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (tq->rank != 2 || ts8->rank != 2 || tq->stride[1] != 1 || ts8->stride[1] != 1 ||
        (int64_t)tq->shape[0] < M || (int64_t)tq->shape[1] < n ||
        (int64_t)ts8->shape[0] < M || (int64_t)ts8->shape[1] < n / grp ||
        ((uintptr_t)tq->data & 7u) || (tq->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);

    uint16_t* xoptr = (txo && txo->data) ? (uint16_t*)txo->data : nullptr;
    int64_t xo_ld = 0;
    if (xoptr) {
        if (txo->rank != 2 || txo->stride[1] != 1 || (int64_t)txo->shape[0] < M ||
            (int64_t)txo->shape[1] < n || ((uintptr_t)xoptr & 15u) || (txo->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        xo_ld = (int64_t)txo->stride[0];
    }

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;
    int4*         const pb  = reinterpret_cast<int4*>(in->peer_scratch);
    const int4*   const mb  = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf  = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const uint32_t cap_nbw  = (uint32_t)in->flag_blocks;
    const int64_t gate  = nemo_link_gate(a);
    const int64_t early = in->host ? 0L : gate;
    long long* const lg_ptr    = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (sq + 2u * cap_nbw) : nullptr;

    const bool use_rpb8 = (M >= 5);
    const uint32_t rpb  = use_rpb8 ? 8u : 4u;
    const uint32_t nblk = (uint32_t)((M + (int64_t)rpb - 1L) / (int64_t)rpb);
    if (nblk < 1u || nblk > (uint32_t)in->max_blocks) return R4D_NO(RAD_E_SHAPE);

    int rc = RAD_OK;
#define LAT_EMIT(RPB_, SUB_, CH_)                                                                 \
    rc = R4D_EMIT(st, (ar_moe_gather_rmsnorm_had_quant_i8g_kernel<RPB_, SUB_, CH_>),              \
                  dim3(nblk), dim3((RPB_) * kLatWpr), 0,                                          \
                  (const uint16_t*)tedn->data, (const float*)tew->data,                           \
                  (const int32_t*)tsor->data, (const float*)tw->data,                             \
                  (int8_t*)tq->data, (float*)ts8->data, xoptr,                                    \
                  (uint32_t)M, (uint32_t)top_k, eps,                                              \
                  (int64_t)tedn->stride[0], (int64_t)tew->stride[0],                                    \
                  (int64_t)tq->stride[0], (int64_t)ts8->stride[0], xo_ld,                               \
                  pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage, lg_ptr, gc_ptr)

    if (use_rpb8) {
        if (grp == 256) { if (ch) LAT_EMIT(8, 2, r4dchain); else LAT_EMIT(8, 2, R4dUnchained); }
        else            { if (ch) LAT_EMIT(8, 1, r4dchain); else LAT_EMIT(8, 1, R4dUnchained); }
    } else {
        if (grp == 256) { if (ch) LAT_EMIT(4, 2, r4dchain); else LAT_EMIT(4, 2, R4dUnchained); }
        else            { if (ch) LAT_EMIT(4, 1, r4dchain); else LAT_EMIT(4, 1, R4dUnchained); }
    }
#undef LAT_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_nemo_ar_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    NemoArInst* in = static_cast<NemoArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);

    const RadTensor* tx  = r4d_opt(a, 0);
    const RadTensor* trs = r4d_opt(a, 1);
    const RadTensor* tw  = r4d_opt(a, 2);
    const RadTensor* tq  = r4d_opt(a, 3);
    const RadTensor* ts8 = r4d_opt(a, 4);
    const RadTensor* tob = (a->n_t > 5) ? r4d_opt(a, 5) : nullptr;
    if (!tx || !tw || !tq || !ts8 || !tx->data || !tw->data || !tq->data || !ts8->data)
        return R4D_NO(RAD_E_INVAL);
    if (tx->dtype != RAD_BF16 || (tw->dtype != RAD_F32 && tw->dtype != RAD_BF16) ||
        tq->dtype != RAD_I8 || ts8->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    uint16_t* res_ptr = (trs && trs->data) ? (uint16_t*)trs->data : nullptr;
    if (res_ptr && trs->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    uint16_t* ob_ptr = (tob && tob->data) ? (uint16_t*)tob->data : nullptr;
    if (ob_ptr && tob->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    if (r4d_geti_or(a, "wire", 0) != 0) return R4D_NO(RAD_E_UNSUPPORTED);
    if (r4d_geti_or(a, "world_size", in->world) != in->world) return R4D_NO(RAD_E_SHAPE);
    if (const char* dt = r4d_gets(a, "dtype"))
        if (*dt && std::strcmp(dt, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const int64_t n     = (int64_t)r4d_geti_or(a, "n", (int64_t)kLatN);
    const int64_t grp   = (int64_t)r4d_geti_or(a, "group", 128);
    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    if (n != (int64_t)kLatN || (grp != 128 && grp != 256)) return R4D_NO(RAD_E_SHAPE);

    if (tx->rank != 2 || tq->rank != 2 || ts8->rank != 2 ||
        tx->stride[1] != 1 || tq->stride[1] != 1 || ts8->stride[1] != 1 ||
        (int64_t)tx->shape[1] < n || (int64_t)tq->shape[1] < n || (int64_t)ts8->shape[1] < n / grp ||
        r4d_numel(tw) < n || !r4d_contig(tw))
        return R4D_NO(RAD_E_SHAPE);
    const int64_t M_x = (int64_t)tx->shape[0];
    const int64_t M   = std::min<int64_t>(M_x, (int64_t)r4d_geti_or(a, "M", M_x));
    if (M < 1 || M > 65535 || (int64_t)tq->shape[0] < M || (int64_t)ts8->shape[0] < M)
        return R4D_NO(RAD_E_SHAPE);
    if (((uintptr_t)tx->data & 15u) || (tx->stride[0] & 7) ||
        ((uintptr_t)tw->data & 15u) || ((uintptr_t)tq->data & 7u) || (tq->stride[0] & 7))
        return R4D_NO(RAD_E_ALIGN);

    int64_t res_ld = 0L;
    if (res_ptr) {
        if (trs->rank != 2 || trs->stride[1] != 1 || (int64_t)trs->shape[0] < M ||
            (int64_t)trs->shape[1] < n)
            return R4D_NO(RAD_E_SHAPE);
        if (((uintptr_t)res_ptr & 15u) || (trs->stride[0] & 7)) return R4D_NO(RAD_E_ALIGN);
        res_ld = (int64_t)trs->stride[0];
    }
    int64_t ob_ld = 0L;
    if (ob_ptr) {
        if (tob->rank != 2 || tob->stride[1] != 1 || (int64_t)tob->shape[0] < M ||
            (int64_t)tob->shape[1] < n)
            return R4D_NO(RAD_E_SHAPE);
        if (((uintptr_t)ob_ptr & 15u) || (tob->stride[0] & 7)) return R4D_NO(RAD_E_ALIGN);
        ob_ld = (int64_t)tob->stride[0];
    }

    const int64_t max_chunk_rows = in->slot16 / (int64_t)kLatWpr;
    if (max_chunk_rows < 1L) return R4D_NO(RAD_E_SCRATCH);

    const int overlap      = (r4d_geti_or(a, "overlap", 0) != 0) ? 1 : 0;
    const uint32_t cap_nbw = (uint32_t)in->flag_blocks;
    uint32_t max_nb        = (uint32_t)in->max_blocks;
    if (overlap && max_nb > nemo_overlap_blocks()) max_nb = nemo_overlap_blocks();
    const uint32_t first_c = (uint32_t)std::min<int64_t>(M, max_chunk_rows);
    const uint32_t nblk    = std::min<uint32_t>(first_c, std::max<uint32_t>(1u, max_nb));
    const bool ch          = (r4d_geti_or(a, "chain", 0) != 0) &&
                             (nemo_chain_unbounded() || nblk * 3u <= 384u);
    const bool wf32        = (tw->dtype == RAD_F32);
    const hipStream_t st   = (hipStream_t)s;

    int4*         const pb  = reinterpret_cast<int4*>(in->peer_scratch);
    const int4*   const mb  = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf  = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const int64_t gate  = nemo_link_gate(a);
    const int64_t early = in->host ? 0L : gate;
    long long* const lg_ptr    = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (sq + 2u * cap_nbw) : nullptr;

    int rc = RAD_OK;
#define AR2_RMSHQ_EMIT(WF_, SUB_, CH_) \
    rc = R4D_EMIT(st, (ar_2rank_rmsnorm_had_quant_i8g_kernel<WF_, SUB_, CH_>), \
                  dim3(nblk), dim3(kLatWpr), 0, \
                  (uint16_t*)tx->data, res_ptr, tw->data, \
                  (int8_t*)tq->data, (float*)ts8->data, ob_ptr, \
                  (uint32_t)M, (uint32_t)max_chunk_rows, \
                  (int64_t)tx->stride[0], res_ld, \
                  (int64_t)tq->stride[0], (int64_t)ts8->stride[0], ob_ld, \
                  eps, wadd, pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, \
                  in->my_stage, lg_ptr, gc_ptr)
#define AR2_RMSHQ_C(WF_, SUB_) \
    do { if (ch) AR2_RMSHQ_EMIT(WF_, SUB_, r4dchain); \
         else    AR2_RMSHQ_EMIT(WF_, SUB_, R4dUnchained); } while (0)
    if (wf32) {
        if (grp == 256) AR2_RMSHQ_C(true, 2);
        else            AR2_RMSHQ_C(true, 1);
    } else {
        if (grp == 256) AR2_RMSHQ_C(false, 2);
        else            AR2_RMSHQ_C(false, 1);
    }
#undef AR2_RMSHQ_C
#undef AR2_RMSHQ_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_nemo_mtp_ar_enorm_hnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    NemoArInst* in = static_cast<NemoArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 6) return R4D_NO(RAD_E_INVAL);
    const RadTensor* temb = r4d_opt(a, 0);
    const RadTensor* thid = r4d_opt(a, 1);
    const RadTensor* ten  = r4d_opt(a, 2);
    const RadTensor* thn  = r4d_opt(a, 3);
    const RadTensor* tq   = r4d_opt(a, 4);
    const RadTensor* ts   = r4d_opt(a, 5);
    if (!temb || !thid || !ten || !thn || !tq || !ts ||
        !temb->data || !thid->data || !ten->data || !thn->data || !tq->data || !ts->data)
        return R4D_NO(RAD_E_INVAL);
    if (temb->dtype != RAD_BF16 || thid->dtype != RAD_BF16 ||
        ten->dtype != RAD_F32 || thn->dtype != RAD_F32 ||
        tq->dtype != RAD_I8 || ts->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const int64_t n   = (int64_t)r4d_geti_or(a, "n", 3072);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int shard_rank = (int)r4d_geti_or(a, "shard_rank", -1);
    const int64_t M   = std::min<int64_t>((int64_t)temb->shape[0], (int64_t)r4d_geti_or(a, "M", (int64_t)temb->shape[0]));
    if (n != 3072 || (grp != 128 && grp != 256) || shard_rank < -1 || shard_rank > 1 ||
        M < 1 || M > in->max_blocks || M * n > in->max_numel)
        return R4D_NO(RAD_E_SHAPE);
    if (temb->rank != 2 || thid->rank != 2 || tq->rank != 2 || ts->rank != 2 ||
        temb->stride[1] != 1 || thid->stride[1] != 1 || tq->stride[1] != 1 || ts->stride[1] != 1 ||
        (int64_t)temb->shape[1] < n || (int64_t)thid->shape[1] < n ||
        (int64_t)tq->shape[1] < 2 * n || (int64_t)ts->shape[1] < (2 * n) / grp ||
        r4d_numel(ten) < n || r4d_numel(thn) < n ||
        ((uintptr_t)temb->data & 15u) || ((uintptr_t)thid->data & 15u) ||
        ((uintptr_t)ten->data & 15u) || ((uintptr_t)thn->data & 15u) ||
        ((uintptr_t)tq->data & 7u) || (temb->stride[0] & 7) || (thid->stride[0] & 7) ||
        (tq->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;
    int4*         const pb  = reinterpret_cast<int4*>(in->peer_scratch);
    const int4*   const mb  = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf  = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const uint32_t cap_nbw  = (uint32_t)in->flag_blocks;
    const dim3 grid((unsigned)M, (shard_rank >= 0) ? 1u : 2u);

#define MTP_AR_EH_EMIT(SUB_, CH_) \
    R4D_EMIT(st, (mtp_ar_enorm_hnorm_had_quant_i8g_kernel<SUB_, CH_>), grid, dim3(kJuncThreads), 0, \
             (const uint16_t*)temb->data, (const uint16_t*)thid->data, \
             (const float*)ten->data, (const float*)thn->data, \
             (int8_t*)tq->data, (float*)ts->data, \
             (int64_t)temb->stride[0], (int64_t)thid->stride[0], (int64_t)tq->stride[0], (int64_t)ts->stride[0], \
             eps, shard_rank, \
             pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage)
    if (grp == 256) return ch ? MTP_AR_EH_EMIT(2, r4dchain) : MTP_AR_EH_EMIT(2, R4dUnchained);
    return ch ? MTP_AR_EH_EMIT(1, r4dchain) : MTP_AR_EH_EMIT(1, R4dUnchained);
#undef MTP_AR_EH_EMIT
}

extern "C" int r4d_rad_nemo_mtp_ar_x0_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream s) {
    NemoArInst* in = static_cast<NemoArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 4) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx0 = r4d_opt(a, 0);
    const RadTensor* tan = r4d_opt(a, 1);
    const RadTensor* tq  = r4d_opt(a, 2);
    const RadTensor* ts  = r4d_opt(a, 3);
    const RadTensor* txo = r4d_opt(a, 4);
    if (!tx0 || !tan || !tq || !ts || !tx0->data || !tan->data || !tq->data || !ts->data)
        return R4D_NO(RAD_E_INVAL);
    if (tx0->dtype != RAD_BF16 || tan->dtype != RAD_F32 ||
        tq->dtype != RAD_I8 || ts->dtype != RAD_F32 ||
        (txo && txo->data && txo->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t n   = (int64_t)r4d_geti_or(a, "n", 3072);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int64_t M   = std::min<int64_t>((int64_t)tx0->shape[0], (int64_t)r4d_geti_or(a, "M", (int64_t)tx0->shape[0]));
    if (n != 3072 || (grp != 128 && grp != 256) || M < 1 || M > in->max_blocks || M * n > in->max_numel)
        return R4D_NO(RAD_E_SHAPE);
    if (tx0->rank != 2 || tq->rank != 2 || ts->rank != 2 ||
        tx0->stride[1] != 1 || tq->stride[1] != 1 || ts->stride[1] != 1 ||
        (int64_t)tx0->shape[1] < n || (int64_t)tq->shape[1] < n || (int64_t)ts->shape[1] < n / grp ||
        r4d_numel(tan) < n || ((uintptr_t)tx0->data & 15u) || ((uintptr_t)tan->data & 15u) ||
        ((uintptr_t)tq->data & 7u) || (tx0->stride[0] & 7) || (tq->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);

    uint16_t* xoptr = (txo && txo->data) ? (uint16_t*)txo->data : nullptr;
    int64_t xo_ld = 0;
    if (xoptr) {
        if (txo->rank != 2 || txo->stride[1] != 1 || (int64_t)txo->shape[0] < M ||
            (int64_t)txo->shape[1] < n || ((uintptr_t)xoptr & 15u) || (txo->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        xo_ld = (int64_t)txo->stride[0];
    }

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;
    int4*         const pb  = reinterpret_cast<int4*>(in->peer_scratch);
    const int4*   const mb  = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf  = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const uint32_t cap_nbw  = (uint32_t)in->flag_blocks;

#define MTP_AR_X0_EMIT(SUB_, CH_) \
    R4D_EMIT(st, (mtp_ar_x0_rmsnorm_had_quant_i8g_kernel<SUB_, CH_>), dim3((unsigned)M), \
             dim3(kJuncThreads), 0, \
             (uint16_t*)tx0->data, (const float*)tan->data, \
             (int8_t*)tq->data, (float*)ts->data, xoptr, \
             (int64_t)tx0->stride[0], (int64_t)tq->stride[0], (int64_t)ts->stride[0], xo_ld, eps, \
             pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage)
    if (grp == 256) return ch ? MTP_AR_X0_EMIT(2, r4dchain) : MTP_AR_X0_EMIT(2, R4dUnchained);
    return ch ? MTP_AR_X0_EMIT(1, r4dchain) : MTP_AR_X0_EMIT(1, R4dUnchained);
#undef MTP_AR_X0_EMIT
}

extern "C" int r4d_rad_nemo_mtp_ar_join_dual_norm_had_quant_i8g(const RadArgs* a, RadStream s) {
    NemoArInst* in = static_cast<NemoArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 12) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tx0  = r4d_opt(a, 0);
    const RadTensor* tbr  = r4d_opt(a, 1);
    const RadTensor* tids = r4d_opt(a, 2);
    const RadTensor* tfn  = r4d_opt(a, 3);
    const RadTensor* tsn  = r4d_opt(a, 4);
    const RadTensor* tr1  = r4d_opt(a, 5);
    const RadTensor* tfq  = r4d_opt(a, 6);
    const RadTensor* tfs  = r4d_opt(a, 7);
    const RadTensor* tfx  = r4d_opt(a, 8);
    const RadTensor* trq  = r4d_opt(a, 9);
    const RadTensor* trs  = r4d_opt(a, 10);
    const RadTensor* trx  = r4d_opt(a, 11);
    if (!tx0 || !tbr || !tfn || !tsn || !tr1 || !tfq || !tfs || !trq || !trs ||
        !tx0->data || !tbr->data || !tfn->data || !tsn->data || !tr1->data ||
        !tfq->data || !tfs->data || !trq->data || !trs->data)
        return R4D_NO(RAD_E_INVAL);
    if (tx0->dtype != RAD_BF16 || tbr->dtype != RAD_BF16 || tr1->dtype != RAD_BF16 ||
        tfn->dtype != RAD_F32 || tsn->dtype != RAD_F32 ||
        tfq->dtype != RAD_I8 || tfs->dtype != RAD_F32 ||
        trq->dtype != RAD_I8 || trs->dtype != RAD_F32 ||
        (tids && tids->data && tids->dtype != RAD_I32) ||
        (tfx && tfx->data && tfx->dtype != RAD_BF16) ||
        (trx && trx->data && trx->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t n   = (int64_t)r4d_geti_or(a, "n", 3072);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int64_t M_r1 = (int64_t)tr1->shape[0];
    const int64_t M    = std::min<int64_t>(M_r1, (int64_t)r4d_geti_or(a, "M", M_r1));
    if (n != 3072 || (grp != 128 && grp != 256) || M < 1 || M > in->max_blocks || M * n > in->max_numel)
        return R4D_NO(RAD_E_SHAPE);
    if (tx0->rank != 2 || tbr->rank != 2 || tr1->rank != 2 ||
        tfq->rank != 2 || tfs->rank != 2 || trq->rank != 2 || trs->rank != 2 ||
        tx0->stride[1] != 1 || tbr->stride[1] != 1 || tr1->stride[1] != 1 ||
        tfq->stride[1] != 1 || tfs->stride[1] != 1 || trq->stride[1] != 1 || trs->stride[1] != 1 ||
        (int64_t)tx0->shape[1] < n || (int64_t)tbr->shape[1] < n || (int64_t)tr1->shape[1] < n ||
        (int64_t)tfq->shape[1] < n || (int64_t)tfs->shape[1] < n / grp ||
        (int64_t)trq->shape[1] < n || (int64_t)trs->shape[1] < n / grp ||
        r4d_numel(tfn) < n || r4d_numel(tsn) < n ||
        ((uintptr_t)tx0->data & 15u) || ((uintptr_t)tbr->data & 15u) || ((uintptr_t)tr1->data & 15u) ||
        ((uintptr_t)tfn->data & 15u) || ((uintptr_t)tsn->data & 15u) ||
        ((uintptr_t)tfq->data & 7u) || ((uintptr_t)trq->data & 7u) ||
        (tx0->stride[0] & 7) || (tbr->stride[0] & 7) || (tr1->stride[0] & 7) ||
        (tfq->stride[0] & 7) || (trq->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);

    uint16_t* fx_p = (tfx && tfx->data) ? (uint16_t*)tfx->data : nullptr;
    int64_t fx_ld = 0;
    if (fx_p) {
        if (tfx->rank != 2 || tfx->stride[1] != 1 || (int64_t)tfx->shape[1] < n ||
            ((uintptr_t)fx_p & 15u) || (tfx->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        fx_ld = (int64_t)tfx->stride[0];
    }
    uint16_t* rx_p = (trx && trx->data) ? (uint16_t*)trx->data : nullptr;
    int64_t rx_ld = 0;
    if (rx_p) {
        if (trx->rank != 2 || trx->stride[1] != 1 || (int64_t)trx->shape[1] < n ||
            ((uintptr_t)rx_p & 15u) || (trx->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        rx_ld = (int64_t)trx->stride[0];
    }
    const int32_t* ids_p = (tids && tids->data) ? (const int32_t*)tids->data : nullptr;
    if (ids_p && (r4d_numel(tids) < M || !r4d_contig(tids))) return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;
    int4*         const pb  = reinterpret_cast<int4*>(in->peer_scratch);
    const int4*   const mb  = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf  = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const uint32_t cap_nbw  = (uint32_t)in->flag_blocks;

#define MTP_AR_JN_EMIT(SUB_, CH_) \
    R4D_EMIT(st, (mtp_ar_join_dual_norm_had_quant_i8g_kernel<SUB_, CH_>), dim3((unsigned)M), \
             dim3(kJuncThreads), 0, \
             (const uint16_t*)tx0->data, (const uint16_t*)tbr->data, ids_p, \
             (const float*)tfn->data, (const float*)tsn->data, \
             (uint16_t*)tr1->data, \
             (int8_t*)tfq->data, (float*)tfs->data, fx_p, \
             (int8_t*)trq->data, (float*)trs->data, rx_p, \
             (int64_t)tx0->stride[0], (int64_t)tbr->stride[0], (int64_t)tr1->stride[0], \
             (int64_t)tfq->stride[0], (int64_t)tfs->stride[0], fx_ld, \
             (int64_t)trq->stride[0], (int64_t)trs->stride[0], rx_ld, eps, \
             pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage)
    if (grp == 256) return ch ? MTP_AR_JN_EMIT(2, r4dchain) : MTP_AR_JN_EMIT(2, R4dUnchained);
    return ch ? MTP_AR_JN_EMIT(1, r4dchain) : MTP_AR_JN_EMIT(1, R4dUnchained);
#undef MTP_AR_JN_EMIT
}

extern "C" int r4d_rad_nemo_mtp_ar_add2_rmsnorm_quant_i8(const RadArgs* a, RadStream s) {
    NemoArInst* in = static_cast<NemoArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 8) return R4D_NO(RAD_E_INVAL);
    const RadTensor* tsout = r4d_opt(a, 0);
    const RadTensor* trout = r4d_opt(a, 1);
    const RadTensor* tr1   = r4d_opt(a, 2);
    const RadTensor* tnorm = r4d_opt(a, 3);
    const RadTensor* thid  = r4d_opt(a, 4);
    const RadTensor* tdq   = r4d_opt(a, 5);
    const RadTensor* tds   = r4d_opt(a, 6);
    const RadTensor* tdsum = r4d_opt(a, 7);
    if (!tsout || !trout || !tr1 || !tnorm || !thid || !tdq || !tds ||
        !tsout->data || !trout->data || !tr1->data || !tnorm->data ||
        !thid->data || !tdq->data || !tds->data)
        return R4D_NO(RAD_E_INVAL);
    if (tsout->dtype != RAD_BF16 || trout->dtype != RAD_BF16 || tr1->dtype != RAD_BF16 ||
        tnorm->dtype != RAD_F32 || thid->dtype != RAD_BF16 ||
        tdq->dtype != RAD_I8 || tds->dtype != RAD_F32 ||
        (tdsum && tdsum->data && tdsum->dtype != RAD_F32))
        return R4D_NO(RAD_E_DTYPE);

    const int64_t n   = (int64_t)r4d_geti_or(a, "n", 3072);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 128);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int red_u2 = (int)(r4d_geti_or(a, "reduce_u2", 0) != 0);
    const int64_t M_s = (int64_t)tsout->shape[0];
    const int64_t M   = std::min<int64_t>(M_s, (int64_t)r4d_geti_or(a, "M", M_s));
    if (n != 3072 || grp != 128 || M < 1 || M > in->max_blocks || M * n > in->max_numel)
        return R4D_NO(RAD_E_SHAPE);
    if (tsout->rank != 2 || trout->rank != 2 || tr1->rank != 2 || thid->rank != 2 ||
        tdq->rank != 2 || tds->rank < 1 ||
        tsout->stride[1] != 1 || trout->stride[1] != 1 || tr1->stride[1] != 1 ||
        thid->stride[1] != 1 || tdq->stride[1] != 1 ||
        (int64_t)tsout->shape[1] < n || (int64_t)trout->shape[1] < n || (int64_t)tr1->shape[1] < n ||
        (int64_t)thid->shape[1] < n || (int64_t)tdq->shape[1] < n ||
        (int64_t)tds->shape[0] < M || r4d_numel(tnorm) < n ||
        ((uintptr_t)tsout->data & 15u) || ((uintptr_t)trout->data & 15u) ||
        ((uintptr_t)tr1->data & 15u) || ((uintptr_t)tnorm->data & 15u) ||
        ((uintptr_t)thid->data & 15u) || ((uintptr_t)tdq->data & 7u) ||
        (tsout->stride[0] & 7) || (trout->stride[0] & 7) || (tr1->stride[0] & 7) ||
        (thid->stride[0] & 7) || (tdq->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);

    float* dsum_p = (tdsum && tdsum->data) ? (float*)tdsum->data : nullptr;
    int64_t dsum_ld = 0;
    if (dsum_p) {
        if (tdsum->rank != 2 || tdsum->stride[1] != 1 ||
            (int64_t)tdsum->shape[0] < n / grp || (int64_t)tdsum->shape[1] < M)
            return R4D_NO(RAD_E_UNSUPPORTED);
        dsum_ld = (int64_t)tdsum->stride[0];
    }
    const int64_t ds_ld = (tds->rank >= 2) ? (int64_t)tds->stride[0] : 1L;

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;
    int4*         const pb  = reinterpret_cast<int4*>(in->peer_scratch);
    const int4*   const mb  = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf  = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const uint32_t cap_nbw  = (uint32_t)in->flag_blocks;

#define MTP_AR_HD_EMIT(CH_) \
    R4D_EMIT(st, (mtp_ar_add2_rmsnorm_quant_i8_kernel<CH_>), dim3((unsigned)M), \
             dim3(kJuncThreads), 0, \
             (const uint16_t*)tsout->data, (const uint16_t*)trout->data, \
             (const uint16_t*)tr1->data, (const float*)tnorm->data, \
             (uint16_t*)thid->data, (int8_t*)tdq->data, (float*)tds->data, dsum_p, \
             (int64_t)tsout->stride[0], (int64_t)trout->stride[0], (int64_t)tr1->stride[0], \
             (int64_t)thid->stride[0], (int64_t)tdq->stride[0], ds_ld, dsum_ld, eps, red_u2, \
             pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage)
    return ch ? MTP_AR_HD_EMIT(r4dchain) : MTP_AR_HD_EMIT(R4dUnchained);
#undef MTP_AR_HD_EMIT
}

extern "C" int r4d_rad_nemo_ar_wres_write_read_moe_gather_i8g(const RadArgs* a, RadStream s) {
    NemoArInst* in = static_cast<NemoArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 15) return R4D_NO(RAD_E_INVAL);

    const RadTensor* tu    = r4d_opt(a, 0);
    const RadTensor* twl   = r4d_opt(a, 1);
    const RadTensor* trl   = r4d_opt(a, 2);
    const RadTensor* ts    = r4d_opt(a, 3);
    const RadTensor* tr1   = r4d_opt(a, 4);
    const RadTensor* tw1   = r4d_opt(a, 5);
    const RadTensor* tq1   = r4d_opt(a, 6);
    const RadTensor* tc1   = r4d_opt(a, 7);
    const RadTensor* tx1   = r4d_opt(a, 8);
    const RadTensor* tedn  = r4d_opt(a, 9);
    const RadTensor* tew   = r4d_opt(a, 10);
    const RadTensor* tsor  = r4d_opt(a, 11);
    const RadTensor* twln  = r4d_opt(a, 12);
    const RadTensor* tlnq  = r4d_opt(a, 13);
    const RadTensor* tlns  = r4d_opt(a, 14);

    if (!tu || !twl || !trl || !ts || !tr1 || !tw1 || !tq1 || !tc1 ||
        !tedn || !tew || !tsor || !twln || !tlnq || !tlns ||
        !tu->data || !twl->data || !trl->data || !ts->data || !tr1->data || !tw1->data ||
        !tq1->data || !tc1->data || !tedn->data || !tew->data || !tsor->data ||
        !twln->data || !tlnq->data || !tlns->data)
        return R4D_NO(RAD_E_INVAL);

    if (tu->dtype != RAD_BF16 || ts->dtype != RAD_BF16 || tw1->dtype != RAD_F32 ||
        tq1->dtype != RAD_I8 || tc1->dtype != RAD_F32 ||
        (tx1 && tx1->data && tx1->dtype != RAD_BF16) ||
        tedn->dtype != RAD_BF16 || tew->dtype != RAD_F32 || tsor->dtype != RAD_I32 ||
        twln->dtype != RAD_F32 || tlnq->dtype != RAD_I8 || tlns->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t     = (int64_t)tu->shape[0];
    const int64_t M       = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t n       = (int64_t)r4d_geti_or(a, "n", 3072);
    const int64_t n_lat   = (int64_t)r4d_geti_or(a, "n_lat", 768);
    const int64_t top_k   = (int64_t)r4d_geti_or(a, "top_k", 10);
    const int  ns      = (int)r4d_geti_or(a, "streams", 3);
    const int64_t grp     = (int64_t)r4d_geti_or(a, "group", 256);
    const int64_t lat_grp = (int64_t)r4d_geti_or(a, "lat_group", 256);
    const float mf     = (float)r4d_getf(a, "max_forget", 0.1);
    const float eps    = (float)r4d_getf(a, "eps", 1e-5);
    const float leps   = (float)r4d_getf(a, "lat_eps", 1e-5);

    if (M < 1 || M > in->max_blocks || n != 3072 || n_lat != 768 ||
        top_k < 1 || top_k > (int64_t)kLatMaxTopK || ns < 1 || ns > kMaxStreams ||
        (grp != 128 && grp != 256) || (lat_grp != 128 && lat_grp != 256))
        return R4D_NO(RAD_E_SHAPE);
    if (M * (n + n_lat) > in->max_numel) return R4D_NO(RAD_E_SHAPE);

    if (tu->rank != 2 || tu->stride[1] != 1 || (int64_t)tu->shape[1] < n ||
        ((uintptr_t)tu->data & 15u) || (tu->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (ts->rank != 2 || ts->stride[1] != 1 || (int64_t)ts->shape[0] < M ||
        (int64_t)ts->shape[1] < (int64_t)ns * n || ((uintptr_t)ts->data & 15u) || (ts->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (tq1->rank != 2 || tc1->rank != 2 || tq1->stride[1] != 1 || tc1->stride[1] != 1 ||
        (int64_t)tq1->shape[0] < M || (int64_t)tq1->shape[1] < n ||
        (int64_t)tc1->shape[0] < M || (int64_t)tc1->shape[1] < n / grp ||
        r4d_numel(tw1) < n || ((uintptr_t)tw1->data & 15u) ||
        ((uintptr_t)tq1->data & 7u) || (tq1->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);

    uint16_t* x1ptr = (tx1 && tx1->data) ? (uint16_t*)tx1->data : nullptr;
    int64_t x1_ld = 0;
    if (x1ptr) {
        if (tx1->rank != 2 || tx1->stride[1] != 1 || (int64_t)tx1->shape[0] < M ||
            (int64_t)tx1->shape[1] < n || ((uintptr_t)x1ptr & 15u) || (tx1->stride[0] & 7))
            return R4D_NO(RAD_E_UNSUPPORTED);
        x1_ld = (int64_t)tx1->stride[0];
    }

    if (tedn->rank != 2 || tedn->stride[1] != 1 || (int64_t)tedn->shape[0] < M * top_k ||
        (int64_t)tedn->shape[1] < n_lat || ((uintptr_t)tedn->data & 15u) || (tedn->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (tew->rank != 2 || tew->stride[1] != 1 || (int64_t)tew->shape[0] < M ||
        (int64_t)tew->shape[1] < top_k)
        return R4D_NO(RAD_E_SHAPE);
    if (tsor->rank != 1 || tsor->stride[0] != 1 || (int64_t)tsor->shape[0] < M * top_k)
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (r4d_numel(twln) < n_lat || ((uintptr_t)twln->data & 15u))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (tlnq->rank != 2 || tlns->rank != 2 || tlnq->stride[1] != 1 || tlns->stride[1] != 1 ||
        (int64_t)tlnq->shape[0] < M || (int64_t)tlnq->shape[1] < n_lat ||
        (int64_t)tlns->shape[0] < M || (int64_t)tlns->shape[1] < n_lat / lat_grp ||
        ((uintptr_t)tlnq->data & 7u) || (tlnq->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);

    int w_bf16 = 0, r_bf16 = 0, r1_bf16 = 0;
    int64_t w_st = 1, r_st = 1, r1_st = 1;
    if (coef_ok(twl, ns, &w_bf16, &w_st) != RAD_OK ||
        coef_ok(trl, ns, &r_bf16, &r_st) != RAD_OK ||
        coef_ok(tr1, ns, &r1_bf16, &r1_st) != RAD_OK)
        return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;
    int4*         const pb  = reinterpret_cast<int4*>(in->peer_scratch);
    const int4*   const mb  = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf  = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const uint32_t cap_nbw  = (uint32_t)in->flag_blocks;
    const int64_t gate = nemo_link_gate(a);
    const int64_t early = in->host ? 0L : gate;
    long long* const lg_ptr = early ? reinterpret_cast<long long*>(early) : nullptr;
    unsigned int* const gc_ptr = early ? (sq + 2u * cap_nbw) : nullptr;

#define PACK3840_EMIT(S1_, SL_, FNS_, CH_)                                                         \
    R4D_EMIT(st, (ar_wres_write_read_moe_gather_i8g_kernel<S1_, SL_, FNS_, CH_>),                  \
             dim3((unsigned)M), dim3(kPackThr), 0,                                                 \
             (const uint16_t*)tu->data, twl->data, trl->data, (uint16_t*)ts->data,                 \
             tr1->data, (const float*)tw1->data,                                                   \
             (int8_t*)tq1->data, (float*)tc1->data, x1ptr,                                         \
             (const uint16_t*)tedn->data, (const float*)tew->data, (const int32_t*)tsor->data,     \
             (const float*)twln->data, (int8_t*)tlnq->data, (float*)tlns->data,                    \
             (uint32_t)M, (uint32_t)top_k, ns,                                                     \
             (int64_t)tu->stride[0], (int64_t)ts->stride[0],                                             \
             (int64_t)tq1->stride[0], (int64_t)tc1->stride[0], x1_ld,                                    \
             (int64_t)tedn->stride[0], (int64_t)tew->stride[0],                                          \
             (int64_t)tlnq->stride[0], (int64_t)tlns->stride[0],                                         \
             w_bf16, w_st, r_bf16, r_st, mf, r1_bf16, r1_st, eps, leps,                            \
             pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage, lg_ptr, gc_ptr)

#define PACK3840_FNS(S1_, SL_, FNS_)                                                               \
    (ch ? PACK3840_EMIT(S1_, SL_, FNS_, r4dchain) : PACK3840_EMIT(S1_, SL_, FNS_, R4dUnchained))
#define PACK3840_SL(S1_, SL_) ((ns == 3) ? PACK3840_FNS(S1_, SL_, 3) : PACK3840_FNS(S1_, SL_, 0))
    const int rc = (grp == 256)
        ? ((lat_grp == 256) ? PACK3840_SL(2, 2) : PACK3840_SL(2, 1))
        : ((lat_grp == 256) ? PACK3840_SL(1, 2) : PACK3840_SL(1, 1));
#undef PACK3840_SL
#undef PACK3840_FNS
#undef PACK3840_EMIT
    if (rc != RAD_OK) return rc;
    return early ? RAD_LINK_ENDED : RAD_OK;
}

extern "C" int r4d_rad_nemo_sdsa_tp2_q_exchange(const RadArgs* a, RadStream s) {
    NemoArInst* in = static_cast<NemoArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 2) return R4D_NO(RAD_E_INVAL);

    const RadTensor* tqin = r4d_opt(a, 0);
    const RadTensor* tqsh = r4d_opt(a, 1);
    if (!tqin || !tqsh || !tqin->data || !tqsh->data) return R4D_NO(RAD_E_INVAL);
    if (tqin->dtype != RAD_BF16 || tqsh->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)tqin->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t lq  = (int64_t)r4d_geti_or(a, "local_q", 2048);
    if (M < 2 || lq < 1024 || (lq % 1024) != 0) return R4D_NO(RAD_E_SHAPE);

    const int64_t mid     = M / 2;
    const int64_t my_r0   = (in->rank == 0) ? 0 : mid;
    const int64_t my_rn   = (in->rank == 0) ? mid : (M - mid);
    const int64_t peer_r0 = (in->rank == 0) ? mid : 0;
    const int64_t peer_rn = (in->rank == 0) ? (M - mid) : mid;
    const int64_t wpr     = lq >> 3;
    if (my_rn * wpr > in->slot16 || peer_rn * wpr > in->slot16) return R4D_NO(RAD_E_SHAPE);

    if (tqin->rank != 2 || tqin->stride[1] != 1 || (int64_t)tqin->shape[0] < M ||
        (int64_t)tqin->shape[1] < lq || ((uintptr_t)tqin->data & 15u) || (tqin->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);
    if (tqsh->rank != 2 || tqsh->stride[1] != 1 || (int64_t)tqsh->shape[0] < my_rn ||
        (int64_t)tqsh->shape[1] < 2 * lq || ((uintptr_t)tqsh->data & 15u) || (tqsh->stride[0] & 7))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;
    int4*         const pb  = reinterpret_cast<int4*>(in->peer_scratch);
    const int4*   const mb  = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf  = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const uint32_t cap_nbw  = (uint32_t)in->flag_blocks;
    const uint32_t nb       = std::min<uint32_t>((uint32_t)in->max_blocks, (uint32_t)mid);

#define SDSA_QEX_EMIT(CH_)                                                                         \
    R4D_EMIT(st, (sdsa_tp2_q_exchange_kernel<CH_>), dim3(nb), dim3(kLoopThreads), 0,               \
             (const uint16_t*)tqin->data, (uint16_t*)tqsh->data,                                   \
             (uint32_t)my_r0, (uint32_t)my_rn, (uint32_t)peer_r0, (uint32_t)peer_rn,               \
             (uint32_t)lq, in->rank, (int64_t)tqin->stride[0], (int64_t)tqsh->stride[0],                 \
             pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage)
    return ch ? SDSA_QEX_EMIT(r4dchain) : SDSA_QEX_EMIT(R4dUnchained);
#undef SDSA_QEX_EMIT
}

extern "C" int r4d_rad_nemo_sdsa_tp2_o_exchange_i8g(const RadArgs* a, RadStream s) {
    NemoArInst* in = static_cast<NemoArInst*>(a->instance);
    if (!in || !in->peer_scratch || !in->my_scratch) return R4D_NO(RAD_E_STATE);
    if (a->n_t < 4) return R4D_NO(RAD_E_INVAL);

    const RadTensor* toq = r4d_opt(a, 0);
    const RadTensor* tos = r4d_opt(a, 1);
    const RadTensor* taq = r4d_opt(a, 2);
    const RadTensor* tas = r4d_opt(a, 3);
    if (!toq || !tos || !taq || !tas || !toq->data || !tos->data || !taq->data || !tas->data)
        return R4D_NO(RAD_E_INVAL);
    if (toq->dtype != RAD_I8 || tos->dtype != RAD_F32 ||
        taq->dtype != RAD_I8 || tas->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    const int64_t M_t = (int64_t)taq->shape[0];
    const int64_t M   = std::min<int64_t>(M_t, (int64_t)r4d_geti_or(a, "M", M_t));
    const int64_t lq  = (int64_t)r4d_geti_or(a, "local_q", 2048);
    const int64_t grp = (int64_t)r4d_geti_or(a, "group", 256);
    if (M < 2 || lq < 1024 || (lq % 1024) != 0 || (grp != 128 && grp != 256))
        return R4D_NO(RAD_E_SHAPE);

    const int64_t ng      = lq / grp;
    const int64_t mid     = M / 2;
    const int64_t my_r0   = (in->rank == 0) ? 0 : mid;
    const int64_t my_rn   = (in->rank == 0) ? mid : (M - mid);
    const int64_t peer_r0 = (in->rank == 0) ? mid : 0;
    const int64_t peer_rn = (in->rank == 0) ? (M - mid) : mid;
    const int64_t rwords  = (lq >> 4) + (ng >> 2);
    if ((ng & 3) != 0 || my_rn * rwords > in->slot16 || peer_rn * rwords > in->slot16)
        return R4D_NO(RAD_E_SHAPE);

    if (toq->rank != 2 || tos->rank != 2 || taq->rank != 2 || tas->rank != 2 ||
        toq->stride[1] != 1 || tos->stride[1] != 1 || taq->stride[1] != 1 || tas->stride[1] != 1 ||
        (int64_t)toq->shape[0] < my_rn || (int64_t)toq->shape[1] < 2 * lq ||
        (int64_t)tos->shape[0] < my_rn || (int64_t)tos->shape[1] < 2 * ng ||
        (int64_t)taq->shape[0] < M || (int64_t)taq->shape[1] < lq ||
        (int64_t)tas->shape[0] < M || (int64_t)tas->shape[1] < ng ||
        ((uintptr_t)toq->data & 15u) || ((uintptr_t)tos->data & 15u) ||
        ((uintptr_t)taq->data & 15u) || ((uintptr_t)tas->data & 15u) ||
        (toq->stride[0] & 15) || (tos->stride[0] & 3) ||
        (taq->stride[0] & 15) || (tas->stride[0] & 3))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    const hipStream_t st = (hipStream_t)s;
    int4*         const pb  = reinterpret_cast<int4*>(in->peer_scratch);
    const int4*   const mb  = reinterpret_cast<const int4*>(in->my_scratch);
    unsigned int* const pf  = reinterpret_cast<unsigned int*>(in->peer_flags);
    unsigned int* const mfl = reinterpret_cast<unsigned int*>(in->my_flags);
    unsigned int* const sq  = reinterpret_cast<unsigned int*>(in->my_seq);
    const uint32_t cap_nbw  = (uint32_t)in->flag_blocks;
    const uint32_t nb       = std::min<uint32_t>((uint32_t)in->max_blocks, (uint32_t)mid);

#define SDSA_OEX_EMIT(CH_)                                                                         \
    R4D_EMIT(st, (sdsa_tp2_o_exchange_i8g_kernel<CH_>), dim3(nb), dim3(kLoopThreads), 0,           \
             (const int8_t*)toq->data, (const float*)tos->data,                                    \
             (int8_t*)taq->data, (float*)tas->data,                                                \
             (uint32_t)my_r0, (uint32_t)my_rn, (uint32_t)peer_r0, (uint32_t)peer_rn,               \
             (uint32_t)lq, (uint32_t)ng, in->rank,                                                 \
             (int64_t)toq->stride[0], (int64_t)tos->stride[0],                                           \
             (int64_t)taq->stride[0], (int64_t)tas->stride[0],                                           \
             pb, mb, pf, mfl, sq, (int)in->slot16, cap_nbw, in->my_stage)
    return ch ? SDSA_OEX_EMIT(r4dchain) : SDSA_OEX_EMIT(R4dUnchained);
#undef SDSA_OEX_EMIT
}
